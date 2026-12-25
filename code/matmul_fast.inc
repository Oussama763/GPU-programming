void matmul_fast(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    const int bs = 64;                        // tune this
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += bs)        // each thread owns whole rows of C
        for (int kk = 0; kk < n; kk += bs)
            for (int i = ii; i < std::min(ii + bs, n); i++)
                for (int k = kk; k < std::min(kk + bs, n); k++) {
                    float a = A[i * n + k];
                    for (int j = 0; j < n; j++)
                        C[i * n + j] += a * B[k * n + j];
                }
}
