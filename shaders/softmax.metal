#include <metal_stdlib>
using namespace metal;

// Softmax over the last dimension of a [rows, cols] float matrix.
kernel void softmax_rows(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    uint row [[thread_position_in_grid]])
{
    const device float* in_row = input + row * cols;
    device float* out_row = output + row * cols;

    float max_val = in_row[0];
    for (uint c = 1; c < cols; ++c) {
        max_val = max(max_val, in_row[c]);
    }

    float sum = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        const float e = exp(in_row[c] - max_val);
        out_row[c] = e;
        sum += e;
    }

    const float inv = 1.0f / sum;
    for (uint c = 0; c < cols; ++c) {
        out_row[c] *= inv;
    }
}
