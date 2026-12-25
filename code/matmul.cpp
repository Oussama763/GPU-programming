#include <chrono>
#include <cstdio>
#include <vector>

using Matrix = std::vector<float>;   // row-major: element (i, j) is at i * n + j

void matmul_ijk(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
}

int main() {
    const int n = 1024;
    Matrix A(n * n), B(n * n), C(n * n, 0.0f);
    for (int i = 0; i < n * n; i++) { A[i] = i % 7; B[i] = i % 5; }

    auto start = std::chrono::steady_clock::now();
    matmul_ijk(A, B, C, n);
    std::chrono::duration<double> t = std::chrono::steady_clock::now() - start;

    // Each of the n^3 steps is one multiply and one add.
    printf("%.3f s, %.2f GFLOP/s, check %.0f\n",
           t.count(), 2.0 * n * n * n / t.count() / 1e9, C[n + 1]);
}
