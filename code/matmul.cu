#include <cstdio>
#include <vector>

// One thread computes one element of C.
__global__ void matmul(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;                                // stays in a register
    for (int k = 0; k < n; k++)
        sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

int main() {
    const int n = 1024;
    const size_t bytes = n * n * sizeof(float);
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (int i = 0; i < n * n; i++) { A[i] = i % 7; B[i] = i % 5; }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;                         // timestamps taken on the GPU
    cudaEventCreate(&start); cudaEventCreate(&stop);
    dim3 block(16, 16), grid((n + 15) / 16, (n + 15) / 16);

    cudaEventRecord(start);
    matmul<<<grid, block>>>(dA, dB, dC, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);
    printf("%.3f ms, %.1f GFLOP/s, check %.0f\n", ms, 2.0 * n * n * n / (ms * 1e6), C[n + 1]);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
