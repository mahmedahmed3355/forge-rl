#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void vec_add(const float* A, const float* B, float* C, int n);

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\\n", cudaGetErrorString(e)); return 2; } \
} while (0)

int main() {
    const int sizes[] = {0, 1, 2, 31, 255, 256, 257, 1023, 1024, 1025, 1 << 20};
    for (int n : sizes) {
        std::vector<float> a(n), b(n), c(n, -999.0f);
        for (int i = 0; i < n; ++i) {
            a[i] = std::sin(float(i) * 0.13f);
            b[i] = std::cos(float(i) * 0.07f);
        }
        float *da = nullptr, *db = nullptr, *dc = nullptr;
        if (n > 0) {
            CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dc, 0, n * sizeof(float)));
            vec_add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                const float expected = a[i] + b[i];
                if (!std::isfinite(c[i]) || std::fabs(c[i] - expected) > 1e-5f) {
                    std::fprintf(stderr, "Mismatch n=%d i=%d got=%g expected=%g\\n", n, i, c[i], expected);
                    return 1;
                }
            }
        }
        cudaFree(da); cudaFree(db); cudaFree(dc);
    }
    std::puts("1.0");
    return 0;
}
