#import "transformer/gpu/metal_backend.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdlib.h>
#include <string.h>

struct TlabMetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> softmax_pso;
    id<MTLComputePipelineState> matmul_pso;
};

TlabMetalContext* tlab_metal_create(void) {
    TlabMetalContext* ctx = calloc(1, sizeof(TlabMetalContext));
    if (!ctx) {
        return NULL;
    }
    ctx->device = MTLCreateSystemDefaultDevice();
    if (ctx->device) {
        ctx->queue = [ctx->device newCommandQueue];
    }
    return ctx;
}

void tlab_metal_destroy(TlabMetalContext* ctx) {
    if (!ctx) {
        return;
    }
    ctx->softmax_pso = nil;
    ctx->matmul_pso = nil;
    ctx->library = nil;
    ctx->queue = nil;
    ctx->device = nil;
    free(ctx);
}

int tlab_metal_available(const TlabMetalContext* ctx) {
    return ctx && ctx->device && ctx->queue;
}

void tlab_metal_device_name(const TlabMetalContext* ctx, char* buf, size_t buflen) {
    if (!buf || buflen == 0) {
        return;
    }
    if (!tlab_metal_available(ctx)) {
        strncpy(buf, "unavailable", buflen - 1);
        buf[buflen - 1] = '\0';
        return;
    }
    strncpy(buf, [ctx->device.name UTF8String], buflen - 1);
    buf[buflen - 1] = '\0';
}

int tlab_metal_load_library(TlabMetalContext* ctx, const char* metallib_path) {
    if (!tlab_metal_available(ctx) || !metallib_path) {
        return 0;
    }
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
    ctx->library = [ctx->device newLibraryWithURL:url error:&error];
    if (!ctx->library) {
        return 0;
    }
    id<MTLFunction> softmax_fn = [ctx->library newFunctionWithName:@"softmax_rows"];
    id<MTLFunction> matmul_fn = [ctx->library newFunctionWithName:@"matmul_naive"];
    if (!softmax_fn || !matmul_fn) {
        return 0;
    }
    ctx->softmax_pso =
        [ctx->device newComputePipelineStateWithFunction:softmax_fn error:&error];
    ctx->matmul_pso =
        [ctx->device newComputePipelineStateWithFunction:matmul_fn error:&error];
    return ctx->softmax_pso && ctx->matmul_pso;
}

static id<MTLBuffer> make_buf(id<MTLDevice> device, const float* data, size_t count) {
    return [device newBufferWithBytes:data
                               length:count * sizeof(float)
                              options:MTLResourceStorageModeShared];
}

int tlab_metal_softmax(TlabMetalContext* ctx, const float* input, float* output,
                       uint32_t rows, uint32_t cols) {
    if (!tlab_metal_available(ctx) || !ctx->softmax_pso) {
        return -1;
    }
    const size_t n = (size_t)rows * (size_t)cols;
    id<MTLBuffer> in_buf = make_buf(ctx->device, input, n);
    id<MTLBuffer> out_buf =
        [ctx->device newBufferWithLength:n * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> cols_buf =
        [ctx->device newBufferWithBytes:&cols
                                 length:sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx->softmax_pso];
    [enc setBuffer:in_buf offset:0 atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    [enc setBuffer:cols_buf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    memcpy(output, [out_buf contents], n * sizeof(float));
    return 0;
}

int tlab_metal_matmul(TlabMetalContext* ctx, const float* a, const float* b, float* c,
                      uint32_t M, uint32_t N, uint32_t K) {
    if (!tlab_metal_available(ctx) || !ctx->matmul_pso) {
        return -1;
    }
    id<MTLBuffer> A = make_buf(ctx->device, a, (size_t)M * K);
    id<MTLBuffer> B = make_buf(ctx->device, b, (size_t)K * N);
    id<MTLBuffer> C =
        [ctx->device newBufferWithLength:(size_t)M * N * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> Mbuf =
        [ctx->device newBufferWithBytes:&M length:sizeof(uint32_t)
                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> Nbuf =
        [ctx->device newBufferWithBytes:&N length:sizeof(uint32_t)
                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> Kbuf =
        [ctx->device newBufferWithBytes:&K length:sizeof(uint32_t)
                               options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx->matmul_pso];
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:C offset:0 atIndex:2];
    [enc setBuffer:Mbuf offset:0 atIndex:3];
    [enc setBuffer:Nbuf offset:0 atIndex:4];
    [enc setBuffer:Kbuf offset:0 atIndex:5];
    const NSUInteger tw = ctx->matmul_pso.threadExecutionWidth;
    NSUInteger th = ctx->matmul_pso.maxTotalThreadsPerThreadgroup / tw;
    if (th == 0) {
        th = 1;
    }
    [enc dispatchThreads:MTLSizeMake(N, M, 1)
        threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    memcpy(c, [C contents], (size_t)M * N * sizeof(float));
    return 0;
}
