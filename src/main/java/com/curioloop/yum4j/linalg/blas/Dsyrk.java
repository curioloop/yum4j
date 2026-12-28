/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

/**
 * DSYRK performs symmetric rank-k update.
 * 
 * <p>Operations:</p>
 * <ul>
 *   <li>C := alpha*A*Aᵀ + beta*C (trans='N')</li>
 *   <li>C := alpha*Aᵀ*A + beta*C (trans='T')</li>
 * </ul>
 * 
 * <p>Only the upper or lower triangular part of C is updated.</p>
 * 
 * <p>Uses pairwise summation (divide-and-conquer) for improved numerical
 * stability, reducing floating-point error from O(k) to O(log k).</p>
 * 
 * <p>Reference: BLAS Level 3 DSYRK</p>
 */
interface Dsyrk {

    int THRESHOLD = 64;

    /**
     * Performs symmetric rank-k update: C := alpha*op(A)*op(A)ᵀ + beta*C
     * 
     * @param uplo 'U' for upper triangular, 'L' for lower triangular
     * @param trans 'N' for C := alpha*A*Aᵀ + beta*C, 'T' for C := alpha*Aᵀ*A + beta*C
     * @param n order of matrix C
     * @param k number of columns of A (if trans='N') or rows of A (if trans='T')
     * @param alpha scalar multiplier
     * @param A matrix A
     * @param aOff offset into A
     * @param lda leading dimension of A
     * @param beta scalar multiplier for C
     * @param C symmetric matrix C (only upper or lower part updated)
     * @param cOff offset into C
     * @param ldc leading dimension of C
     */
    static void dsyrk(BLAS.Uplo uplo, BLAS.Trans trans, int n, int k, double alpha,
                      double[] A, int aOff, int lda, double beta,
                      double[] C, int cOff, int ldc) {
        if (n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0)) return;

        boolean upper = uplo == BLAS.Uplo.Upper;
        boolean noTrans = trans == BLAS.Trans.NoTrans;

        // Scale C by beta
        if (beta != 1.0) {
            scaleTriangular(C, cOff, ldc, n, beta, upper);
        }

        if (alpha == 0.0) return;

        if (noTrans) {
            // C := alpha*A*Aᵀ + C
            // A is n × k, C is n × n
            syrkNoTrans(n, k, alpha, A, aOff, lda, C, cOff, ldc, upper);
        } else {
            // C := alpha*Aᵀ*A + C
            // A is k × n, C is n × n
            syrkTrans(n, k, alpha, A, aOff, lda, C, cOff, ldc, upper);
        }
    }

    /**
     * C := alpha*A*Aᵀ + C (A is n × k)
     * 
     * <p>Uses pairwise summation (divide-and-conquer on k columns) for improved
     * numerical stability while maintaining cache-friendly row access pattern.</p>
     */
    static void syrkNoTrans(int n, int k, double alpha,
                            double[] A, int aOff, int lda,
                            double[] C, int cOff, int ldc, boolean upper) {
        if (k <= 0) return;
        syrkNoTransImpl(n, k, alpha, A, aOff, lda, C, cOff, ldc, upper, 0);
    }

    /**
     * Pairwise summation implementation for syrkNoTrans.
     * Divides k columns recursively to reduce floating-point error from O(k) to O(log k).
     * 
     * @param kStart starting column index in A
     */
    static void syrkNoTransImpl(int n, int k, double alpha,
                                double[] A, int aOff, int lda,
                                double[] C, int cOff, int ldc, boolean upper, int kStart) {
        if (k <= THRESHOLD) {
            // Independent output columns share the input row without reordering each dot product.
            for (int i = 0; i < n; i++) {
                int ai = aOff + i * lda + kStart, ci = cOff + i * ldc;
                int j = upper ? i : 0, end = upper ? n : i + 1;
                for (; j + 3 < end; j += 4) {
                    int aj = aOff + j * lda + kStart;
                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int p = 0; p < k; p++) {
                        double x = A[ai + p];
                        s0 = Math.fma(x, A[aj + p], s0);
                        s1 = Math.fma(x, A[aj + lda + p], s1);
                        s2 = Math.fma(x, A[aj + 2 * lda + p], s2);
                        s3 = Math.fma(x, A[aj + 3 * lda + p], s3);
                    }
                    C[ci + j] += alpha * s0;
                    C[ci + j + 1] += alpha * s1;
                    C[ci + j + 2] += alpha * s2;
                    C[ci + j + 3] += alpha * s3;
                }
                for (; j < end; j++) {
                    int aj = aOff + j * lda + kStart;
                    double sum = 0;
                    for (int p = 0; p < k; p++) sum = Math.fma(A[ai + p], A[aj + p], sum);
                    C[ci + j] += alpha * sum;
                }
            }
            return;
        }
        // Divide: split k columns in half for pairwise summation
        int mid = k / 2;
        syrkNoTransImpl(n, mid, alpha, A, aOff, lda, C, cOff, ldc, upper, kStart);
        syrkNoTransImpl(n, k - mid, alpha, A, aOff, lda, C, cOff, ldc, upper, kStart + mid);
    }

    /**
     * C := alpha*Aᵀ*A + C (A is k × n)
     * 
     * <p>Uses pairwise summation (divide-and-conquer on k rows) for improved
     * numerical stability while maintaining cache-friendly row access pattern.</p>
     */
    static void syrkTrans(int n, int k, double alpha,
                          double[] A, int aOff, int lda,
                          double[] C, int cOff, int ldc, boolean upper) {
        if (k <= 0) return;
        syrkTransImpl(n, k, alpha, A, aOff, lda, C, cOff, ldc, upper);
    }

    /**
     * Pairwise summation implementation for syrkTrans.
     * Divides k rows recursively to reduce floating-point error from O(k) to O(log k).
     */
    static void syrkTransImpl(int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] C, int cOff, int ldc, boolean upper) {
        if (k <= THRESHOLD) {
            int p = 0;
            for (; p + 3 < k; p += 4) {
                int a0 = aOff + p * lda, a1 = a0 + lda, a2 = a1 + lda, a3 = a2 + lda;
                for (int i = 0; i < n; i++) {
                    int ci = cOff + i * ldc, end = upper ? n : i + 1;
                    double x0 = alpha * A[a0 + i], x1 = alpha * A[a1 + i];
                    double x2 = alpha * A[a2 + i], x3 = alpha * A[a3 + i];
                    for (int j = upper ? i : 0; j < end; j++) {
                        double v = Math.fma(x0, A[a0 + j], C[ci + j]);
                        v = Math.fma(x1, A[a1 + j], v);
                        v = Math.fma(x2, A[a2 + j], v);
                        C[ci + j] = Math.fma(x3, A[a3 + j], v);
                    }
                }
            }
            for (; p < k; p++) {
                int row = aOff + p * lda;
                for (int i = 0; i < n; i++) {
                    double x = alpha * A[row + i];
                    int ci = cOff + i * ldc, end = upper ? n : i + 1;
                    for (int j = upper ? i : 0; j < end; j++) {
                        C[ci + j] = Math.fma(x, A[row + j], C[ci + j]);
                    }
                }
            }
            return;
        }
        // Divide: split k rows in half for pairwise summation
        int mid = k / 2;
        syrkTransImpl(n, mid, alpha, A, aOff, lda, C, cOff, ldc, upper);
        syrkTransImpl(n, k - mid, alpha, A, aOff + mid * lda, lda, C, cOff, ldc, upper);
    }

    /**
     * Scales the triangular part of C by beta.
     */
    static void scaleTriangular(double[] C, int cOff, int ldc, int n, double beta, boolean upper) {
        if (beta == 0.0) {
            // Zero out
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
            // Scale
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
