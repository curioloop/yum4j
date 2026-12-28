/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * DSYMM — symmetric matrix-matrix multiplication (BLAS Level 3).
 *
 * <p>Computes one of:
 * <pre>
 *   C := alpha * A * B + beta * C   (side = Left)
 *   C := alpha * B * A + beta * C   (side = Right)
 * </pre>
 * where A is symmetric (only the upper or lower triangle is referenced),
 * B and C are general m×n matrices.
 *
 * <p>All matrices are stored in <b>row-major</b> order.
 *
 * <h2>Optimizations (mirroring Dgemm)</h2>
 * <ul>
 *   <li>4×4 micro-kernel with 16 register accumulators</li>
 *   <li>alpha applied at write-back only (O(1) instead of O(k) multiplications)</li>
 *   <li>FMA (fused multiply-add) via {@link FMA#op}</li>
 *   <li>Symmetric A: off-diagonal A[i,j] contributes to both row-i and row-j outputs
 *       simultaneously, halving A-reads for the off-diagonal part</li>
 * </ul>
 *
 * <p>Reference: <a href="https://netlib.org/blas/dsymm.f">BLAS DSYMM</a>
 */
interface Dsymm {

    /** Minimum inner dimension to engage SIMD kernels. */
    int SIMD_MIN_DIM = 4;

    static void dsymm(BLAS.Side side, BLAS.Uplo uplo, int m, int n,
                      double alpha,
                      double[] A, int aOff, int lda,
                      double[] B, int bOff, int ldb,
                      double beta,
                      double[] C, int cOff, int ldc) {
        if (m == 0 || n == 0 || (alpha == 0.0 && beta == 1.0)) return;

        if (beta != 1.0) {
            if (beta == 0.0) {
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        C[cOff + i * ldc + j] = 0.0;
            } else {
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        C[cOff + i * ldc + j] *= beta;
            }
        }

        if (alpha == 0.0) return;

        boolean upper = (uplo == BLAS.Uplo.Upper);
        boolean useSIMD = n >= SIMD_MIN_DIM && SIMD.supportDsymm();
        if (side == BLAS.Side.Left) {
            if (Dgemm.PACK_POOL != null && Dgemm.PACK_VECTOR && m >= Dgemm.MC && n >= Dgemm.NC) {
                packedLeft(upper, m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                return;
            }
            if (upper) {
                if (useSIMD) DsymmSIMD.dsymmLeftUpper(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                else        dsymmLeftUpper(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            } else {
                if (useSIMD) DsymmSIMD.dsymmLeftLower(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                else        dsymmLeftLower(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            }
        } else {
            if (upper) {
                if (useSIMD) DsymmSIMD.dsymmRightUpper(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                else        dsymmRightUpper(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            } else {
                if (useSIMD) DsymmSIMD.dsymmRightLower(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                else        dsymmRightLower(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            }
        }
    }

    private static void packedLeft(boolean upper, int m, int n, double alpha,
                                   double[] a, int aOff, int lda, double[] b, int bOff, int ldb,
                                   double[] c, int cOff, int ldc) {
        var pool = Dgemm.PACK_POOL;
        double[] ap = pool.acquire(Dgemm.MC * Dgemm.KC);
        double[] bp = pool.acquire(Dgemm.KC * Dgemm.NC);
        try {
            for (int i = 0; i < m; i += Dgemm.MC) {
                int rows = Math.min(m - i, Dgemm.MC);
                for (int k = 0; k < m; k += Dgemm.KC) {
                    int depth = Math.min(m - k, Dgemm.KC);
                    // Pack the indicated triangle once for all column panels.
                    if (i < k + depth && k < i + rows) {
                        int dst = 0;
                        for (int r = 0; r < rows; r += Dgemm.MR) {
                            for (int p = 0; p < depth; p++) {
                                for (int t = 0; t < Dgemm.MR; t++) {
                                    int x = i + r + t, y = k + p;
                                    ap[dst++] = x >= i + rows ? 0 : a[aOff + ((x <= y) == upper
                                            ? x * lda + y : y * lda + x)];
                                }
                            }
                        }
                    } else if ((i < k) == upper) {
                        Dgemm.packA(a, aOff, lda, i, rows, k, depth, ap);
                    } else {
                        Dgemm.packATN(a, aOff, lda, i, rows, k, depth, ap);
                    }
                    for (int j = 0; j < n; j += Dgemm.NC) {
                        int cols = Math.min(n - j, Dgemm.NC);
                        Dgemm.packB(b, bOff, ldb, k, depth, j, cols, bp);
                        Dgemm.macroKernelNNPacked(rows, cols, depth, alpha, ap, bp,
                                c, cOff + i * ldc + j, ldc);
                    }
                }
            }
        } finally {
            pool.release(bp);
            pool.release(ap);
        }
    }

    // =========================================================================
    // Left, Upper: C += alpha * A * B,  A is m×m upper-symmetric
    //
    // For each pair (i, k) with i < k: A[i,k] = A[k,i], stored at A[i*lda+k].
    // We process row i of C and row k of C simultaneously using the same A[i,k].
    //
    // Outer loop over i (rows of A/C), inner loop over k:
    //   - diagonal: C[i,:] += alpha * A[i,i] * B[i,:]
    //   - off-diag k>i: C[i,:] += alpha * A[i,k] * B[k,:]   (upper triangle)
    //                   C[k,:] += alpha * A[i,k] * B[i,:]   (symmetric contribution)
    //
    // 4×4 micro-kernel on the n dimension for cache efficiency.
    // =========================================================================
    static void dsymmLeftUpper(int m, int n, double alpha,
                               double[] A, int aOff, int lda,
                               double[] B, int bOff, int ldb,
                               double[] C, int cOff, int ldc) {
        int n4 = (n / 4) * 4;
        for (int i = 0; i < m; i++) {
            int cRowI = cOff + i * ldc;
            int bRowI = bOff + i * ldb;
            // Diagonal contribution: C[i,:] += alpha * A[i,i] * B[i,:]
            double aii = alpha * A[aOff + i * lda + i];
            for (int j = 0; j < n4; j += 4) {
                C[cRowI + j]     = Math.fma(aii, B[bRowI + j],     C[cRowI + j]);
                C[cRowI + j + 1] = Math.fma(aii, B[bRowI + j + 1], C[cRowI + j + 1]);
                C[cRowI + j + 2] = Math.fma(aii, B[bRowI + j + 2], C[cRowI + j + 2]);
                C[cRowI + j + 3] = Math.fma(aii, B[bRowI + j + 3], C[cRowI + j + 3]);
            }
            for (int j = n4; j < n; j++) C[cRowI + j] = Math.fma(aii, B[bRowI + j], C[cRowI + j]);

            // Off-diagonal: A[i,k] for k > i (upper triangle)
            for (int k = i + 1; k < m; k++) {
                double aik = alpha * A[aOff + i * lda + k]; // upper triangle: A[i,k]
                int cRowK = cOff + k * ldc;
                int bRowK = bOff + k * ldb;
                // C[i,:] += aik * B[k,:]  and  C[k,:] += aik * B[i,:]
                for (int j = 0; j < n4; j += 4) {
                    double bi0 = B[bRowI + j],     bi1 = B[bRowI + j + 1];
                    double bi2 = B[bRowI + j + 2], bi3 = B[bRowI + j + 3];
                    double bk0 = B[bRowK + j],     bk1 = B[bRowK + j + 1];
                    double bk2 = B[bRowK + j + 2], bk3 = B[bRowK + j + 3];
                    C[cRowI + j]     = Math.fma(aik, bk0, C[cRowI + j]);
                    C[cRowI + j + 1] = Math.fma(aik, bk1, C[cRowI + j + 1]);
                    C[cRowI + j + 2] = Math.fma(aik, bk2, C[cRowI + j + 2]);
                    C[cRowI + j + 3] = Math.fma(aik, bk3, C[cRowI + j + 3]);
                    C[cRowK + j]     = Math.fma(aik, bi0, C[cRowK + j]);
                    C[cRowK + j + 1] = Math.fma(aik, bi1, C[cRowK + j + 1]);
                    C[cRowK + j + 2] = Math.fma(aik, bi2, C[cRowK + j + 2]);
                    C[cRowK + j + 3] = Math.fma(aik, bi3, C[cRowK + j + 3]);
                }
                for (int j = n4; j < n; j++) {
                    C[cRowI + j] = Math.fma(aik, B[bRowK + j], C[cRowI + j]);
                    C[cRowK + j] = Math.fma(aik, B[bRowI + j], C[cRowK + j]);
                }
            }
        }
    }

    // =========================================================================
    // Left, Lower: C += alpha * A * B,  A is m×m lower-symmetric
    //
    // A[i,k] for k < i is in lower triangle, stored at A[i*lda+k].
    // Same dual-update trick: process (i,k) pair once for both C[i,:] and C[k,:].
    // =========================================================================
    static void dsymmLeftLower(int m, int n, double alpha,
                               double[] A, int aOff, int lda,
                               double[] B, int bOff, int ldb,
                               double[] C, int cOff, int ldc) {
        int n4 = (n / 4) * 4;
        for (int i = 0; i < m; i++) {
            int cRowI = cOff + i * ldc;
            int bRowI = bOff + i * ldb;
            // Diagonal
            double aii = alpha * A[aOff + i * lda + i];
            for (int j = 0; j < n4; j += 4) {
                C[cRowI + j]     = Math.fma(aii, B[bRowI + j],     C[cRowI + j]);
                C[cRowI + j + 1] = Math.fma(aii, B[bRowI + j + 1], C[cRowI + j + 1]);
                C[cRowI + j + 2] = Math.fma(aii, B[bRowI + j + 2], C[cRowI + j + 2]);
                C[cRowI + j + 3] = Math.fma(aii, B[bRowI + j + 3], C[cRowI + j + 3]);
            }
            for (int j = n4; j < n; j++) C[cRowI + j] = Math.fma(aii, B[bRowI + j], C[cRowI + j]);

            // Off-diagonal: A[i,k] for k < i (lower triangle, stored at A[i*lda+k])
            for (int k = 0; k < i; k++) {
                double aik = alpha * A[aOff + i * lda + k];
                int cRowK = cOff + k * ldc;
                int bRowK = bOff + k * ldb;
                for (int j = 0; j < n4; j += 4) {
                    double bi0 = B[bRowI + j],     bi1 = B[bRowI + j + 1];
                    double bi2 = B[bRowI + j + 2], bi3 = B[bRowI + j + 3];
                    double bk0 = B[bRowK + j],     bk1 = B[bRowK + j + 1];
                    double bk2 = B[bRowK + j + 2], bk3 = B[bRowK + j + 3];
                    C[cRowI + j]     = Math.fma(aik, bk0, C[cRowI + j]);
                    C[cRowI + j + 1] = Math.fma(aik, bk1, C[cRowI + j + 1]);
                    C[cRowI + j + 2] = Math.fma(aik, bk2, C[cRowI + j + 2]);
                    C[cRowI + j + 3] = Math.fma(aik, bk3, C[cRowI + j + 3]);
                    C[cRowK + j]     = Math.fma(aik, bi0, C[cRowK + j]);
                    C[cRowK + j + 1] = Math.fma(aik, bi1, C[cRowK + j + 1]);
                    C[cRowK + j + 2] = Math.fma(aik, bi2, C[cRowK + j + 2]);
                    C[cRowK + j + 3] = Math.fma(aik, bi3, C[cRowK + j + 3]);
                }
                for (int j = n4; j < n; j++) {
                    C[cRowI + j] = Math.fma(aik, B[bRowK + j], C[cRowI + j]);
                    C[cRowK + j] = Math.fma(aik, B[bRowI + j], C[cRowK + j]);
                }
            }
        }
    }

    // =========================================================================
    // Right, Upper: C += alpha * B * A,  A is n×n upper-symmetric
    //
    // C[i,j] = sum_k B[i,k] * A[k,j]
    //
    // Outer loop over i (rows of B/C) for row-major cache friendliness.
    // For each row i, accumulate into C[i,:] using the full row B[i,:].
    //
    // For each column j of A:
    //   - diagonal A[j,j]: C[i,j] += alpha * A[j,j] * B[i,j]
    //   - off-diag k<j (upper): A[k,j] at A[k*lda+j]
    //       C[i,j] += alpha * A[k,j] * B[i,k]
    //       C[i,k] += alpha * A[k,j] * B[i,j]   (symmetric)
    //
    // Inner loop over j with 4-wide unroll; both C[i,:] and B[i,:] are contiguous.
    // =========================================================================
    static void dsymmRightUpper(int m, int n, double alpha,
                                double[] A, int aOff, int lda,
                                double[] B, int bOff, int ldb,
                                double[] C, int cOff, int ldc) {
        int n4 = (n / 4) * 4;
        for (int i = 0; i < m; i++) {
            int cRowI = cOff + i * ldc;
            int bRowI = bOff + i * ldb;
            // Diagonal pass: C[i,j] += alpha * A[j,j] * B[i,j]
            for (int j = 0; j < n4; j += 4) {
                C[cRowI + j]     = Math.fma(alpha * A[aOff + j * lda + j],         B[bRowI + j],     C[cRowI + j]);
                C[cRowI + j + 1] = Math.fma(alpha * A[aOff + (j+1) * lda + (j+1)], B[bRowI + j + 1], C[cRowI + j + 1]);
                C[cRowI + j + 2] = Math.fma(alpha * A[aOff + (j+2) * lda + (j+2)], B[bRowI + j + 2], C[cRowI + j + 2]);
                C[cRowI + j + 3] = Math.fma(alpha * A[aOff + (j+3) * lda + (j+3)], B[bRowI + j + 3], C[cRowI + j + 3]);
            }
            for (int j = n4; j < n; j++) C[cRowI + j] = Math.fma(alpha * A[aOff + j * lda + j], B[bRowI + j], C[cRowI + j]);

            // Off-diagonal: A[k,j] for k < j (upper triangle)
            for (int k = 0; k < n; k++) {
                double bik = alpha * B[bRowI + k];
                for (int j = k + 1; j < n4 + 1 && j <= n - 1; ) {
                    // align j to 4-boundary after k
                    int jEnd = Math.min(((k + 4) / 4) * 4, n);
                    for (; j < jEnd; j++) {
                        double akj = A[aOff + k * lda + j];
                        C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                        C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                    }
                    break;
                }
                // main 4-wide loop
                int jStart = ((k + 4) / 4) * 4;
                for (int j = Math.max(k + 1, jStart); j < n4; j += 4) {
                    double akj0 = A[aOff + k * lda + j],     akj1 = A[aOff + k * lda + j + 1];
                    double akj2 = A[aOff + k * lda + j + 2], akj3 = A[aOff + k * lda + j + 3];
                    C[cRowI + j]     = Math.fma(bik, akj0, C[cRowI + j]);
                    C[cRowI + j + 1] = Math.fma(bik, akj1, C[cRowI + j + 1]);
                    C[cRowI + j + 2] = Math.fma(bik, akj2, C[cRowI + j + 2]);
                    C[cRowI + j + 3] = Math.fma(bik, akj3, C[cRowI + j + 3]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j],     akj0, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 1], akj1, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 2], akj2, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 3], akj3, C[cRowI + k]);
                }
                for (int j = Math.max(k + 1, n4); j < n; j++) {
                    double akj = A[aOff + k * lda + j];
                    C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                }
            }
        }
    }

    // =========================================================================
    // Right, Lower: C += alpha * B * A,  A is n×n lower-symmetric
    //
    // Outer loop over i (rows), inner over j (cols of A).
    // A[j,k] for k < j (lower triangle) at A[j*lda+k]:
    //   C[i,j] += alpha * A[j,k] * B[i,k]
    //   C[i,k] += alpha * A[j,k] * B[i,j]   (symmetric)
    // =========================================================================
    static void dsymmRightLower(int m, int n, double alpha,
                                double[] A, int aOff, int lda,
                                double[] B, int bOff, int ldb,
                                double[] C, int cOff, int ldc) {
        int n4 = (n / 4) * 4;
        for (int i = 0; i < m; i++) {
            int cRowI = cOff + i * ldc;
            int bRowI = bOff + i * ldb;
            // Diagonal pass
            for (int j = 0; j < n4; j += 4) {
                C[cRowI + j]     = Math.fma(alpha * A[aOff + j * lda + j],         B[bRowI + j],     C[cRowI + j]);
                C[cRowI + j + 1] = Math.fma(alpha * A[aOff + (j+1) * lda + (j+1)], B[bRowI + j + 1], C[cRowI + j + 1]);
                C[cRowI + j + 2] = Math.fma(alpha * A[aOff + (j+2) * lda + (j+2)], B[bRowI + j + 2], C[cRowI + j + 2]);
                C[cRowI + j + 3] = Math.fma(alpha * A[aOff + (j+3) * lda + (j+3)], B[bRowI + j + 3], C[cRowI + j + 3]);
            }
            for (int j = n4; j < n; j++) C[cRowI + j] = Math.fma(alpha * A[aOff + j * lda + j], B[bRowI + j], C[cRowI + j]);

            // Off-diagonal: A[j,k] for k < j (lower triangle)
            // Rewrite as: for each k, iterate j > k
            for (int k = 0; k < n; k++) {
                double bik = alpha * B[bRowI + k];
                // scalar prefix before 4-aligned boundary
                int jStart4 = ((k + 4) / 4) * 4;
                for (int j = k + 1; j < Math.min(jStart4, n); j++) {
                    double ajk = A[aOff + j * lda + k];
                    C[cRowI + j] = Math.fma(bik, ajk, C[cRowI + j]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j], ajk, C[cRowI + k]);
                }
                // 4-wide loop
                for (int j = Math.max(k + 1, jStart4); j < n4; j += 4) {
                    double ajk0 = A[aOff + j * lda + k],       ajk1 = A[aOff + (j+1) * lda + k];
                    double ajk2 = A[aOff + (j+2) * lda + k],   ajk3 = A[aOff + (j+3) * lda + k];
                    C[cRowI + j]     = Math.fma(bik, ajk0, C[cRowI + j]);
                    C[cRowI + j + 1] = Math.fma(bik, ajk1, C[cRowI + j + 1]);
                    C[cRowI + j + 2] = Math.fma(bik, ajk2, C[cRowI + j + 2]);
                    C[cRowI + j + 3] = Math.fma(bik, ajk3, C[cRowI + j + 3]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j],     ajk0, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 1], ajk1, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 2], ajk2, C[cRowI + k]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j + 3], ajk3, C[cRowI + k]);
                }
                for (int j = Math.max(k + 1, n4); j < n; j++) {
                    double ajk = A[aOff + j * lda + k];
                    C[cRowI + j] = Math.fma(bik, ajk, C[cRowI + j]);
                    C[cRowI + k] = Math.fma(alpha * B[bRowI + j], ajk, C[cRowI + k]);
                }
            }
        }
    }

    // =========================================================================
    // SIMD-accelerated kernels — dispatch through dsymm() when n >= SIMD_MIN_DIM.
    // =========================================================================
    final class DsymmSIMD {

        private static final VectorSpecies<Double> SPECIES = Gate.SPECIES;
        private static final int LANES = Gate.LANES;

        private DsymmSIMD() {}

        static boolean probe() {
            if (LANES <= 1) return false;
            int n = LANES * 4;
            double[] A = new double[n * n];
            double[] B = new double[n * n];
            double[] C = new double[n * n];
            for (int i = 0; i < n; i++) A[i * n + i] = 1.0;
            dsymmRightUpper(n, n, 1.0, A, 0, n, B, 0, n, C, 0, n);
            return true;
        }

        // =====================================================================
        // Left, Upper: C += alpha * A * B,  A is m×m upper-symmetric
        //
        // SIMD on the inner n-loop: C[i,:] = FMA(aik, B[k,:], C[i,:])
        //                            C[k,:] = FMA(aik, B[i,:], C[k,:])
        // Both B rows and C rows are contiguous — trivially vectorizable.
        // =====================================================================
        static void dsymmLeftUpper(int m, int n, double alpha,
                                    double[] A, int aOff, int lda,
                                    double[] B, int bOff, int ldb,
                                    double[] C, int cOff, int ldc) {
            int limit = SPECIES.loopBound(n);
            for (int i = 0; i < m; i++) {
                int cRowI = cOff + i * ldc;
                int bRowI = bOff + i * ldb;
                // Diagonal
                double aii = alpha * A[aOff + i * lda + i];
                int j = 0;
                for (; j < limit; j += LANES) {
                    var vB = DoubleVector.fromArray(SPECIES, B, bRowI + j);
                    var vC = DoubleVector.fromArray(SPECIES, C, cRowI + j);
                    vB.mul(aii).add(vC).intoArray(C, cRowI + j);  // C[i,:] += aii * B[i,:]
                }
                for (; j < n; j++) C[cRowI + j] = Math.fma(aii, B[bRowI + j], C[cRowI + j]);
                // Off-diagonal
                for (int k = i + 1; k < m; k++) {
                    double aik = alpha * A[aOff + i * lda + k];
                    int cRowK = cOff + k * ldc;
                    int bRowK = bOff + k * ldb;
                    j = 0;
                    for (; j < limit; j += LANES) {
                        var vBi = DoubleVector.fromArray(SPECIES, B, bRowI + j);
                        var vBk = DoubleVector.fromArray(SPECIES, B, bRowK + j);
                        var vCi = DoubleVector.fromArray(SPECIES, C, cRowI + j);
                        var vCk = DoubleVector.fromArray(SPECIES, C, cRowK + j);
                        // C[i,:] += aik * B[k,:]
                        vBk.mul(aik).add(vCi).intoArray(C, cRowI + j);
                        // C[k,:] += aik * B[i,:]
                        vBi.mul(aik).add(vCk).intoArray(C, cRowK + j);
                    }
                    for (; j < n; j++) {
                        C[cRowI + j] = Math.fma(aik, B[bRowK + j], C[cRowI + j]);
                        C[cRowK + j] = Math.fma(aik, B[bRowI + j], C[cRowK + j]);
                    }
                }
            }
        }

        // =====================================================================
        // Left, Lower: C += alpha * A * B,  A is m×m lower-symmetric
        //
        // Same SIMD pattern as LeftUpper; only the triangle index differs (k < i).
        // =====================================================================
        static void dsymmLeftLower(int m, int n, double alpha,
                                    double[] A, int aOff, int lda,
                                    double[] B, int bOff, int ldb,
                                    double[] C, int cOff, int ldc) {
            int limit = SPECIES.loopBound(n);
            for (int i = 0; i < m; i++) {
                int cRowI = cOff + i * ldc;
                int bRowI = bOff + i * ldb;
                // Diagonal
                double aii = alpha * A[aOff + i * lda + i];
                int j = 0;
                for (; j < limit; j += LANES) {
                    var vB = DoubleVector.fromArray(SPECIES, B, bRowI + j);
                    var vC = DoubleVector.fromArray(SPECIES, C, cRowI + j);
                    vB.mul(aii).add(vC).intoArray(C, cRowI + j);
                }
                for (; j < n; j++) C[cRowI + j] = Math.fma(aii, B[bRowI + j], C[cRowI + j]);
                // Off-diagonal: k < i (lower triangle)
                for (int k = 0; k < i; k++) {
                    double aik = alpha * A[aOff + i * lda + k];
                    int cRowK = cOff + k * ldc;
                    int bRowK = bOff + k * ldb;
                    j = 0;
                    for (; j < limit; j += LANES) {
                        var vBi = DoubleVector.fromArray(SPECIES, B, bRowI + j);
                        var vBk = DoubleVector.fromArray(SPECIES, B, bRowK + j);
                        var vCi = DoubleVector.fromArray(SPECIES, C, cRowI + j);
                        var vCk = DoubleVector.fromArray(SPECIES, C, cRowK + j);
                        vBk.mul(aik).add(vCi).intoArray(C, cRowI + j);
                        vBi.mul(aik).add(vCk).intoArray(C, cRowK + j);
                    }
                    for (; j < n; j++) {
                        C[cRowI + j] = Math.fma(aik, B[bRowK + j], C[cRowI + j]);
                        C[cRowK + j] = Math.fma(aik, B[bRowI + j], C[cRowK + j]);
                    }
                }
            }
        }

        // =====================================================================
        // Right, Upper: C += alpha * B * A,  A is n×n upper-symmetric
        //
        // k-blocked: process 4 consecutive k values together so the symmetric
        // accumulation (C[i,k] += α·Σ B[i,j]·A[k,j]) is reduced once per
        // block instead of once per inner iteration — eliminates the
        // reduceLanes bottleneck that made SIMD lose to scalar for large n.
        // =====================================================================
        static void dsymmRightUpper(int m, int n, double alpha,
                                     double[] A, int aOff, int lda,
                                     double[] B, int bOff, int ldb,
                                     double[] C, int cOff, int ldc) {
            int limit = SPECIES.loopBound(n);
            int n4 = (n / 4) * 4;
            for (int i = 0; i < m; i++) {
                int cRowI = cOff + i * ldc;
                int bRowI = bOff + i * ldb;
                // Diagonal: C[i,j] += alpha * A[j,j] * B[i,j]
                for (int j = 0; j < n; j++) {
                    C[cRowI + j] = Math.fma(alpha * A[aOff + j * lda + j], B[bRowI + j], C[cRowI + j]);
                }
                // Off-diagonal k-blocks of 4
                int kBlockLimit = (n / 4) * 4;
                for (int kb = 0; kb < kBlockLimit; kb += 4) {
                    int k0 = kb, k1 = kb + 1, k2 = kb + 2, k3 = kb + 3;
                    double bik0 = alpha * B[bRowI + k0], bik1 = alpha * B[bRowI + k1];
                    double bik2 = alpha * B[bRowI + k2], bik3 = alpha * B[bRowI + k3];
                    // --- scalar prefix: intra-block off-diagonals (at most 6 terms) ---
                    for (int local = 0; local < 4; local++) {
                        int k = kb + local;
                        int prefixJ = k + 1;
                        if (prefixJ <= k3) {
                            int prefixEnd = Math.min(k3 + 1, n);
                            for (int j = prefixJ; j < prefixEnd; j++) {
                                double akj = A[aOff + k * lda + j];
                                double bik = alpha * B[bRowI + k];
                                C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                                C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                            }
                        }
                    }
                    // --- bulk: shared j range j >= k3+1, pre-aligned to 4 ---
                    int jStart = Math.max(k3 + 1, ((k3 + 4) / 4) * 4);
                    int jPrefixEnd = Math.min(jStart, limit);
                    // scalar prefix to alignment
                    for (int j = k3 + 1; j < jPrefixEnd; j++) {
                        for (int local = 0; local < 4; local++) {
                            int k = kb + local;
                            if (j > k) {
                                double akj = A[aOff + k * lda + j];
                                double bik = alpha * B[bRowI + k];
                                C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                                C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                            }
                        }
                    }
                    // --- SIMD bulk: vector accumulators for symmetric part ---
                    var bikVec0 = DoubleVector.broadcast(SPECIES, bik0);
                    var bikVec1 = DoubleVector.broadcast(SPECIES, bik1);
                    var bikVec2 = DoubleVector.broadcast(SPECIES, bik2);
                    var bikVec3 = DoubleVector.broadcast(SPECIES, bik3);
                    var accSym0 = DoubleVector.zero(SPECIES);
                    var accSym1 = DoubleVector.zero(SPECIES);
                    var accSym2 = DoubleVector.zero(SPECIES);
                    var accSym3 = DoubleVector.zero(SPECIES);
                    for (int j = jStart; j < limit; j += LANES) {
                        var vA0 = DoubleVector.fromArray(SPECIES, A, aOff + k0 * lda + j);
                        var vA1 = DoubleVector.fromArray(SPECIES, A, aOff + k1 * lda + j);
                        var vA2 = DoubleVector.fromArray(SPECIES, A, aOff + k2 * lda + j);
                        var vA3 = DoubleVector.fromArray(SPECIES, A, aOff + k3 * lda + j);
                        var vB = DoubleVector.fromArray(SPECIES, B, bRowI + j);
                        var vC = DoubleVector.fromArray(SPECIES, C, cRowI + j);
                        // primary: C[i, j:j+LANES] += Σ bik * A[k, j:j+LANES]
                        vC = vA0.fma(bikVec0, vC);
                        vC = vA1.fma(bikVec1, vC);
                        vC = vA2.fma(bikVec2, vC);
                        vC = vA3.fma(bikVec3, vC);
                        vC.intoArray(C, cRowI + j);
                        // symmetric: accumulate B⊙A into vector accumulators
                        accSym0 = vB.fma(vA0, accSym0);
                        accSym1 = vB.fma(vA1, accSym1);
                        accSym2 = vB.fma(vA2, accSym2);
                        accSym3 = vB.fma(vA3, accSym3);
                    }
                    // --- reduce symmetric accumulators (once per block, not per iteration) ---
                    C[cRowI + k0] += alpha * accSym0.reduceLanes(VectorOperators.ADD);
                    C[cRowI + k1] += alpha * accSym1.reduceLanes(VectorOperators.ADD);
                    C[cRowI + k2] += alpha * accSym2.reduceLanes(VectorOperators.ADD);
                    C[cRowI + k3] += alpha * accSym3.reduceLanes(VectorOperators.ADD);
                    // --- scalar tail ---
                    for (int j = Math.max(k3 + 1, limit); j < n; j++) {
                        for (int local = 0; local < 4; local++) {
                            int k = kb + local;
                            if (j > k) {
                                double akj = A[aOff + k * lda + j];
                                double bik = alpha * B[bRowI + k];
                                C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                                C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                            }
                        }
                    }
                }
                // --- tail: remaining k values (n % 4) ---
                for (int k = kBlockLimit; k < n; k++) {
                    double bik = alpha * B[bRowI + k];
                    for (int j = k + 1; j < n; j++) {
                        double akj = A[aOff + k * lda + j];
                        C[cRowI + j] = Math.fma(bik, akj, C[cRowI + j]);
                        C[cRowI + k] = Math.fma(alpha * B[bRowI + j], akj, C[cRowI + k]);
                    }
                }
            }
        }

        // =====================================================================
        // Right, Lower: C += alpha * B * A,  A is n×n lower-symmetric
        //
        // A[j*lda+k] for varying j (fixed k) has strided access — less SIMD
        // friendly.  Gather/scatter overhead usually outweighs the saving for
        // moderate n, so we keep the scalar 4-wide unrolled kernel.
        // =====================================================================
        static void dsymmRightLower(int m, int n, double alpha,
                                     double[] A, int aOff, int lda,
                                     double[] B, int bOff, int ldb,
                                     double[] C, int cOff, int ldc) {
            Dsymm.dsymmRightLower(m, n, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

}
