#include <cstdio>
#include <vector>

constexpr int BLOCK = 256;   // must be a power of two

__global__ void reduce_sum(const float* in, float* total, int n) {
    __shared__ float s[BLOCK];                       // one copy per block, on chip
    int t = threadIdx.x;
    int i = blockIdx.x * BLOCK + t;
    s[t] = i < n ? in[i] : 0.0f;
    __syncthreads();                                 // everyone has written s

    for (int half = BLOCK / 2; half > 0; half /= 2) {
        if (t < half) s[t] += s[t + half];           // fold the top half onto the bottom
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);              // one atomic per block
}

int main() {
    const int n = 1'000'000;
    std::vector<float> x(n, 1.0f);
    float *dx, *dtotal, total = 0.0f;
    cudaMalloc(&dx, n * sizeof(float));
    cudaMalloc(&dtotal, sizeof(float));
    cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dtotal, 0, sizeof(float));

    reduce_sum<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(dx, dtotal, n);

    cudaMemcpy(&total, dtotal, sizeof(float), cudaMemcpyDeviceToHost);
    printf("sum = %.0f (expected %d)\n", total, n);
    cudaFree(dx); cudaFree(dtotal);
}
