#!/usr/bin/env bash
set -euo pipefail
cat > vec_add.cu <<'EOF'
__global__ void vec_add(const float* A, const float* B, float* C, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) C[idx] = A[idx] + B[idx];
}
EOF
