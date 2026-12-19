# Vector addition kernel

Implement a CUDA kernel `vec_add` that computes `C[i] = A[i] + B[i]` for `n` elements,
correct for every `n` (including `n` not divisible by the block size).

Return only the contents of a file `vec_add.cu` that defines:

```cpp
__global__ void vec_add(const float* A, const float* B, float* C, int n);
```
