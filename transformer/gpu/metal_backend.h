#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TlabMetalContext TlabMetalContext;

TlabMetalContext* tlab_metal_create(void);
void tlab_metal_destroy(TlabMetalContext* ctx);
int tlab_metal_available(const TlabMetalContext* ctx);
/* Writes up to buflen-1 chars; always NUL-terminates. */
void tlab_metal_device_name(const TlabMetalContext* ctx, char* buf, size_t buflen);
int tlab_metal_load_library(TlabMetalContext* ctx, const char* metallib_path);

/* Softmax over last dim: input/output are rows*cols floats. Returns 0 on success. */
int tlab_metal_softmax(TlabMetalContext* ctx, const float* input, float* output,
                       uint32_t rows, uint32_t cols);

/* C[M,N] = A[M,K] * B[K,N]. Returns 0 on success. */
int tlab_metal_matmul(TlabMetalContext* ctx, const float* a, const float* b, float* c,
                      uint32_t M, uint32_t N, uint32_t K);

#ifdef __cplusplus
}
#endif
