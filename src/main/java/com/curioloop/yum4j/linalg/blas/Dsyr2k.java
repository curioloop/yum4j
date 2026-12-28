/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

/**
 * BLAS DSYR2K: Symmetric rank-2k update.
 * C := alpha*A*B^T + alpha*B*A^T + beta*C
 * 
 */
interface Dsyr2k {

    int THRESHOLD = 64;

    /**
     * DSYR2K performs the symmetric rank-2k update with offsets.
     * C := alpha*A*B^T + alpha*B*A^T + beta*C
     *
     * @param uplo  'U' for upper triangular, 'L' for lower triangular
     * @param trans 'N' for NoTrans (A*B^T), 'T' for Trans (A^T*B)
     * @param n     order of matrix C
     * @param k     number of columns of matrices A and B
     * @param alpha scalar
     * @param A     matrix (n x k for NoTrans, k x n for Trans)
     * @param aOff  offset into A
     * @param lda   leading dimension of A
     * @param B     matrix (n x k for NoTrans, k x n for Trans)
     * @param bOff  offset into B
     * @param ldb   leading dimension of B
     * @param beta  scalar
     * @param C     symmetric matrix (n x n, row-major), overwritten
     * @param cOff  offset into C
     * @param ldc   leading dimension of C
     */
    static void dsyr2k(BLAS.Uplo uplo, BLAS.Trans trans, int n, int k, double alpha,
                       double[] A, int aOff, int lda, double[] B, int bOff, int ldb,
                       double beta, double[] C, int cOff, int ldc) {
        if (n == 0 || (alpha == 0.0 && beta == 1.0)) {
            return;
        }

        boolean upper = uplo == BLAS.Uplo.Upper;
        boolean noTrans = trans == BLAS.Trans.NoTrans;

        if (beta != 1.0) {
            scaleTriangular(C, cOff, ldc, n, beta, upper);
        }

        if (alpha == 0.0) {
            return;
        }

        if (noTrans) {
            syr2kNoTrans(n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
        } else {
            syr2kTrans(n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
        }
    }

    static void syr2kNoTrans(int n, int k, double alpha,
                             double[] A, int aOff, int lda,
                             double[] B, int bOff, int ldb,
                             double[] C, int cOff, int ldc, boolean upper) {
        if (k <= THRESHOLD) {
            syr2kNoTransBase(n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
            return;
        }
        int mid = k / 2;
        syr2kNoTrans(n, mid, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
        syr2kNoTrans(n, k - mid, alpha, A, aOff + mid, lda, B, bOff + mid, ldb, C, cOff, ldc, upper);
    }

    static void syr2kNoTransBase(int n, int k, double alpha,
                                 double[] A, int aOff, int lda,
                                 double[] B, int bOff, int ldb,
                                 double[] C, int cOff, int ldc, boolean upper) {
        for (int i = 0; i < n; i++) {
            int ai = aOff + i * lda, bi = bOff + i * ldb, ci = cOff + i * ldc;
            int j = upper ? i : 0, end = upper ? n : i + 1;
            for (; j + 3 < end; j += 4) {
                int aj = aOff + j * lda, bj = bOff + j * ldb;
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (int p = 0; p < k; p++) {
                    double x = A[ai + p], y = B[bi + p];
                    s0 = Math.fma(x, B[bj + p], s0);
                    s1 = Math.fma(x, B[bj + ldb + p], s1);
                    s2 = Math.fma(x, B[bj + 2 * ldb + p], s2);
                    s3 = Math.fma(x, B[bj + 3 * ldb + p], s3);
                    t0 = Math.fma(y, A[aj + p], t0);
                    t1 = Math.fma(y, A[aj + lda + p], t1);
                    t2 = Math.fma(y, A[aj + 2 * lda + p], t2);
                    t3 = Math.fma(y, A[aj + 3 * lda + p], t3);
                }
                C[ci + j] += alpha * (s0 + t0);
                C[ci + j + 1] += alpha * (s1 + t1);
                C[ci + j + 2] += alpha * (s2 + t2);
                C[ci + j + 3] += alpha * (s3 + t3);
            }
            for (; j < end; j++) {
                int aj = aOff + j * lda, bj = bOff + j * ldb;
                double s = 0, t = 0;
                for (int p = 0; p < k; p++) {
                    s = Math.fma(A[ai + p], B[bj + p], s);
                    t = Math.fma(B[bi + p], A[aj + p], t);
                }
                C[ci + j] += alpha * (s + t);
            }
        }
    }

    static void syr2kTrans(int n, int k, double alpha,
                           double[] A, int aOff, int lda,
                           double[] B, int bOff, int ldb,
                           double[] C, int cOff, int ldc, boolean upper) {
        if (k <= THRESHOLD) {
            syr2kTransBase(n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
            return;
        }
        int mid = k / 2;
        syr2kTrans(n, mid, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, upper);
        syr2kTrans(n, k - mid, alpha, A, aOff + mid * lda, lda, B, bOff + mid * ldb, ldb, C, cOff, ldc, upper);
    }

    static void syr2kTransBase(int n, int k, double alpha,
                               double[] A, int aOff, int lda,
                               double[] B, int bOff, int ldb,
                               double[] C, int cOff, int ldc, boolean upper) {
        int p = 0;
        for (; p + 1 < k; p += 2) {
            int a0 = aOff + p * lda, b0 = bOff + p * ldb;
            int a1 = a0 + lda, b1 = b0 + ldb;
            for (int i = 0; i < n; i++) {
                double x0 = alpha * A[a0 + i], y0 = alpha * B[b0 + i];
                double x1 = alpha * A[a1 + i], y1 = alpha * B[b1 + i];
                int ci = cOff + i * ldc, end = upper ? n : i + 1;
                for (int j = upper ? i : 0; j < end; j++) {
                    double v = Math.fma(x0, B[b0 + j], C[ci + j]);
                    v = Math.fma(y0, A[a0 + j], v);
                    v = Math.fma(x1, B[b1 + j], v);
                    C[ci + j] = Math.fma(y1, A[a1 + j], v);
                }
            }
        }
        if (p < k) {
            int ap = aOff + p * lda, bp = bOff + p * ldb;
            for (int i = 0; i < n; i++) {
                double x = alpha * A[ap + i], y = alpha * B[bp + i];
                int ci = cOff + i * ldc, end = upper ? n : i + 1;
                for (int j = upper ? i : 0; j < end; j++) {
                    double v = Math.fma(x, B[bp + j], C[ci + j]);
                    C[ci + j] = Math.fma(y, A[ap + j], v);
                }
            }
        }
    }

    static void scaleTriangular(double[] C, int cOff, int ldc, int n, double beta, boolean upper) {
        if (beta == 0.0) {
            if (upper) {
                for (int i = 0; i < n; i++) {
                    int rowOff = cOff + i * ldc;
                    for (int j = i; j < n; j++) {
                        C[rowOff + j] = 0.0;
                    }
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int rowOff = cOff + i * ldc;
                    for (int j = 0; j <= i; j++) {
                        C[rowOff + j] = 0.0;
                    }
                }
            }
        } else {
            if (upper) {
                for (int i = 0; i < n; i++) {
                    int rowOff = cOff + i * ldc;
                    for (int j = i; j < n; j++) {
                        C[rowOff + j] *= beta;
                    }
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int rowOff = cOff + i * ldc;
                    for (int j = 0; j <= i; j++) {
                        C[rowOff + j] *= beta;
                    }
                }
            }
        }
    }
}
