#include <ATen/core/TransformationHelper.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

// PyTorch's contiguous FP32 exponential launch for the reference RTX 4090. The
// virtual thread index is the Philox subsequence. Physical SM count on the
// executing Ada GPU does not change this grid.
__global__ void fill_noise(float *output, int size, uint64_t seed, uint64_t offset) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, thread, offset, &state);
    for (int first = thread; first < size; first += 4 * stride) {
        const float4 r = curand_uniform4(&state);
        const float values[] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int index = first + lane * stride;
            if (index < size)
                output[index] = at::transformation::exponential<float>(values[lane], 1.0f);
        }
    }
}

extern "C" int fill_qwen_noise(float *output, int size, uint64_t seed, uint64_t offset,
                               cudaStream_t stream) {
    if (size != 248320 || offset % 4 != 0)
        return cudaErrorInvalidValue;
    // min(ceil(248320 / 256), 128 SMs * (1536 threads per SM / 256)) = 768.
    fill_noise<<<768, 256, 0, stream>>>(output, size, seed, offset);
    return cudaGetLastError();
}
