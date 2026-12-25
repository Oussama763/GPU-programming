#include <cstdio>
#include <vector>

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's element
    if (i < n) c[i] = a[i] + b[i];                   // the last block may overshoot
}

int main() {
    const int n = 1'000'000, block = 256;
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n);

    float *da, *db, *dc;                             // device pointers
    cudaMalloc(&da, bytes); cudaMalloc(&db, bytes); cudaMalloc(&dc, bytes);
    cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice);

    vec_add<<<(n + block - 1) / block, block>>>(da, db, dc, n);   // round up

    cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost);      // waits for the kernel
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    printf("c[0] = %.1f, c[n-1] = %.1f\n", c[0], c[n - 1]);       // 3.0 and 3.0
    cudaFree(da); cudaFree(db); cudaFree(dc);
}
