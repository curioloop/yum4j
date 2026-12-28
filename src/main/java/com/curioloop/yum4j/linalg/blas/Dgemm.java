/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import com.curioloop.yum4j.math.ArrayPool;
import jdk.incubator.vector.DoubleVector;

/**
 * DGEMM performs matrix-matrix multiplication.
 * 
 * <p>BLAS Level-3 operation: C := alpha*op(A)*op(B) + beta*C</p>
 * 
 * <p>Reference: LAPACK/BLAS DGEMM</p>
 * 
 * <h2>Numerical Considerations</h2>
 * <ul>
 *   <li>Uses blocked algorithm for cache efficiency</li>
 *   <li>Separates code paths for each transpose combination to avoid branches in hot loops</li>
 *   <li>No special overflow/underflow protection</li>
 * </ul>
 * 
 * <h2>Micro-Kernel</h2>
 * <p>Uses 4×4 micro-kernel with 16 accumulators, optimal for:</p>
 * <ul>
 *   <li>x86_64 with AVX2 (matches OpenBLAS/BLIS pattern)</li>
 *   <li>ARM64 with NEON (matches ARM Compute Library)</li>
 * </ul>
 * 
 * <p>Reference kernel sizes from high-performance libraries:</p>
 * <pre>
 *   OpenBLAS/BLIS (AVX2):   6×8
 *   BLIS/MKL (AVX512):      8×16
 *   ARM Compute (NEON):     4×4
 *   Eigen (generic):        4×4
 * </pre>
 */
public interface Dgemm {

    /**
     * Asymmetric block sizes tuned for L1 cache (32KB typical).
     * 
     * <p>Cache analysis:</p>
     * <ul>
     *   <li>A block: BLOCK_M × BLOCK_K × 8B</li>
     *   <li>B block: BLOCK_K × BLOCK_N × 8B</li>
     *   <li>C block: BLOCK_M × BLOCK_N × 8B</li>
     * </ul>
     * 
     * <p>With BLOCK_M=64, BLOCK_N=64, BLOCK_K=128:</p>
     * <ul>
     *   <li>A: 64 × 128 × 8 = 64KB (streamed, not fully resident)</li>
     *   <li>B: 128 × 64 × 8 = 64KB (streamed, not fully resident)</li>
     *   <li>C: 64 × 64 × 8 = 32KB (fully resident in registers during micro-kernel)</li>
     * </ul>
     * 
     * <p>Note: K dimension can be larger because it's streamed through,
     * while M and N need to be smaller for C to stay resident.</p>
     */
    int BLOCK_M = 64;
    int BLOCK_N = 64;
    int BLOCK_K = 128;  // K can be larger - it's streamed, not fully cached

    /**
     * Performs matrix-matrix multiplication with general matrices.
     *
     * <p>Operation: C := alpha*op(A)*op(B) + beta*C</p>
     * 
     * <p>Branches on transpose parameters once, then dispatches to specialized
     * implementations to avoid branches in hot loops.</p>
     */
    static void dgemm(BLAS.Trans transA, BLAS.Trans transB, int m, int n, int k,
                      double alpha, double[] A, int aOff, int lda,
                      double[] B, int bOff, int ldb,
                      double beta, double[] C, int cOff, int ldc) {
        
        // Normalize transpose parameters
        boolean transAFlag = transA == BLAS.Trans.Trans || transA == BLAS.Trans.Conj;
        boolean transBFlag = transB == BLAS.Trans.Trans || transB == BLAS.Trans.Conj;
        
        // Quick returns
        if (m <= 0 || n <= 0 || ((alpha == 0.0 || k <= 0) && beta == 1.0)) {
            return;
        }

        // Scale C by beta
        scaleC(C, cOff, ldc, m, n, beta);

        if (alpha == 0.0 || k <= 0) {
            return;
        }

        // Dispatch to specialized implementation based on transpose flags
        // This separates the code paths to avoid branches in hot loops
        if (!transAFlag && !transBFlag) {
            // C := alpha * A * B (most common case)
            dgemmNN(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (transAFlag && !transBFlag) {
            // C := alpha * A^T * B
            dgemmTN(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (!transAFlag && transBFlag) {
            // C := alpha * A * B^T
            dgemmNT(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else {
            // C := alpha * A^T * B^T
            dgemmTT(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

    /**
     * Scales matrix C by beta.
     */
    static void scaleC(double[] C, int cOff, int ldc, int m, int n, double beta) {
        
        if (beta == 0.0) {
            int span = m * n;
            if ((m == 1 || ldc == n) && span >= 3072) {
                java.util.Arrays.fill(C, cOff, cOff + span, 0.0);
                return;
            }
            for (int i = 0; i < m; i++) {
                int cRow = cOff + i * ldc;
                for (int j = 0; j < n; j++) {
                    C[cRow + j] = 0.0;
                }
            }
        } else if (beta != 1.0) {
            for (int i = 0; i < m; i++) {
                int cRow = cOff + i * ldc;
                for (int j = 0; j < n; j++) {
                    C[cRow + j] *= beta;
                }
            }
        }
    }

    /**
     * C := alpha * A * B + C (no transpose)
     * Most common case, heavily optimized.
     * 
     * Uses j-i-k loop order with register blocking for better cache efficiency:
     * - C is written once per block (good spatial locality)
     * - A is read sequentially within rows
     * - B is read sequentially within rows
     */
    static void dgemmNN(int m, int n, int k, double alpha,
                        double[] A, int aOff, int lda,
                        double[] B, int bOff, int ldb,
                        double[] C, int cOff, int ldc) {
        
        // Choose algorithm based on sizes (use max block dimension as threshold)
        int maxBlock = Math.max(BLOCK_M, Math.max(BLOCK_N, BLOCK_K));
        if ((m < maxBlock && n < maxBlock && k < maxBlock) || preferThinKDirect(m, n, k)) {
            dgemmNNDirect(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (PACK_POOL != null && sizeGatePass(m, n, k)) {
            dgemmNNPacked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, PACK_POOL);
        } else {
            dgemmNNBlocked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

    /**
     * C := alpha * A^T * B + C (A transpose)
     * Uses blocked algorithm with index transformation for A.
     */
    static void dgemmTN(int m, int n, int k, double alpha,
                        double[] A, int aOff, int lda,
                        double[] B, int bOff, int ldb,
                        double[] C, int cOff, int ldc) {

        if (preferTNDirect(m, n, k)) {
            dgemmTNDirect(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (PACK_POOL != null && sizeGatePass(m, n, k)) {
            dgemmTNPacked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, PACK_POOL);
        } else {
            dgemmTNBlocked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

    /**
     * C := alpha * A * B^T + C (B transpose)
     * Uses blocked algorithm with index transformation for B.
     */
    static void dgemmNT(int m, int n, int k, double alpha,
                        double[] A, int aOff, int lda,
                        double[] B, int bOff, int ldb,
                        double[] C, int cOff, int ldc) {
        
        int maxBlock = Math.max(BLOCK_M, Math.max(BLOCK_N, BLOCK_K));
        if ((m < maxBlock && n < maxBlock && k < maxBlock) || preferThinKDirect(m, n, k)) {
            dgemmNTDirect(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (PACK_POOL != null && PACK_VECTOR && m >= MC && n >= NC && k >= KC) {
            packed(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, PACK_POOL, false, true);
        } else {
            dgemmNTBlocked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

    /**
     * C := alpha * A^T * B^T + C (both transpose)
     * Uses blocked algorithm with index transformation for both A and B.
     */
    static void dgemmTT(int m, int n, int k, double alpha,
                        double[] A, int aOff, int lda,
                        double[] B, int bOff, int ldb,
                        double[] C, int cOff, int ldc) {
        
        int maxBlock = Math.max(BLOCK_M, Math.max(BLOCK_N, BLOCK_K));
        if (m < maxBlock && n < maxBlock && k < maxBlock) {
            dgemmTTDirect(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        } else if (PACK_POOL != null && PACK_VECTOR && m >= MC && n >= NC && k >= KC) {
            packed(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, PACK_POOL, true, true);
        } else {
            dgemmTTBlocked(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
        }
    }

    /**
     * Thin-k direct gate for the NN/NT caller surfaces.
     *
     * <p>Optimization target: Dgebrd/Dlabrd-style trailing A22 updates, where k is small
     * and the live rectangles are much wider/taller than the generic small-matrix regime.</p>
     */
    static boolean preferThinKDirect(int m, int n, int k) {
        return k <= BLOCK_K / 2 && m <= BLOCK_M * 7 && n <= BLOCK_N * 5;
    }

    /**
     * TN direct gate for the transpose-left caller surfaces.
     *
     * <p>Optimization targets:</p>
     * <ul>
     *   <li>genuinely small TN tiles,</li>
     *   <li>skinny-RHS transpose updates from Dtrtrs/Dtrsm-style callers,</li>
     *   <li>square TN gram products such as the OLS QR {@code R^T R} path.</li>
     * </ul>
     *
     * <p>Keep this gate narrow. Broader TN direct expansion was explored against Dpotrf-style
     * callers and did not produce stable full-caller wins.</p>
     */
    static boolean preferTNDirect(int m, int n, int k) {
        if (m <= BLOCK_M && n <= BLOCK_N && k <= BLOCK_K / 2) {
            return true;
        }
        if (m == n && n == k && k >= 96 && k <= 160) {
            return true;
        }
        return k <= BLOCK_K / 2 && m <= BLOCK_M * 2 && n <= 48;
    }

    /**
     * Direct NN multiplication for small matrices (no blocking).
     * Uses 4×4 micro-kernel for optimal register utilization.
     */
    static void dgemmNNDirect(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        dgemmNNDirect4x4(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
    }

    /**
     * 4×4 micro-kernel: processes 4 rows × 4 columns per iteration.
     * Optimal for x86_64 (AVX2) and ARM64 (NEON) architectures.
     * 
     * <p>Reference: This matches the kernel size used by OpenBLAS/BLIS (4-6 rows)
     * and ARM Compute Library (4×4 for NEON).</p>
     * 
     * <p>Key optimization: alpha is applied at write-back, not in the k-loop.</p>
     */
    static void dgemmNNDirect4x4(int m, int n, int k, double alpha,
                                 double[] A, int aOff, int lda,
                                 double[] B, int bOff, int ldb,
                                 double[] C, int cOff, int ldc) {
        
        // Process in 4x4 micro-blocks for SIMD-optimal register utilization
        int m4 = (m / 4) * 4;
        int n4 = (n / 4) * 4;
        
        // Main 4x4 micro-kernel
        for (int i = 0; i < m4; i += 4) {
            int aRow0 = aOff + i * lda;
            int aRow1 = aOff + (i + 1) * lda;
            int aRow2 = aOff + (i + 2) * lda;
            int aRow3 = aOff + (i + 3) * lda;
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = 0; j < n4; j += 4) {
                // 16 accumulators for 4×4 micro-kernel
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = 0; l < k; l++) {
                    // No alpha here - move out of k-loop for O(k) -> O(1) reduction
                    double a0l = A[aRow0 + l];
                    double a1l = A[aRow1 + l];
                    double a2l = A[aRow2 + l];
                    double a3l = A[aRow3 + l];
                    int bRow = bOff + l * ldb;
                    double bj0 = B[bRow + j];
                    double bj1 = B[bRow + j + 1];
                    double bj2 = B[bRow + j + 2];
                    double bj3 = B[bRow + j + 3];
                    
                    c00 = Math.fma(a0l, bj0, c00);     c01 = Math.fma(a0l, bj1, c01);
                    c02 = Math.fma(a0l, bj2, c02); c03 = Math.fma(a0l, bj3, c03);
                    
                    c10 = Math.fma(a1l, bj0, c10);     c11 = Math.fma(a1l, bj1, c11);
                    c12 = Math.fma(a1l, bj2, c12); c13 = Math.fma(a1l, bj3, c13);
                    
                    c20 = Math.fma(a2l, bj0, c20);     c21 = Math.fma(a2l, bj1, c21);
                    c22 = Math.fma(a2l, bj2, c22); c23 = Math.fma(a2l, bj3, c23);
                    
                    c30 = Math.fma(a3l, bj0, c30);     c31 = Math.fma(a3l, bj1, c31);
                    c32 = Math.fma(a3l, bj2, c32); c33 = Math.fma(a3l, bj3, c33);
                }
                
                // Apply alpha at write-back (once per accumulator, not k times)
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            // Handle remainder columns (n % 4) for 4 rows
            for (int j = n4; j < n; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = 0; l < k; l++) {
                    int bRow = bOff + l * ldb;
                    s0 += A[aRow0 + l] * B[bRow + j];
                    s1 += A[aRow1 + l] * B[bRow + j];
                    s2 += A[aRow2 + l] * B[bRow + j];
                    s3 += A[aRow3 + l] * B[bRow + j];
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        // Handle remainder rows (m % 4) using 2×4 or 1×4 kernel
        if (m4 < m) {
            int mRem = m - m4;
            
            if (mRem >= 2) {
                // Use 2×4 for remaining rows
                int i = m4;
                int aRow0 = aOff + i * lda;
                int aRow1 = aOff + (i + 1) * lda;
                int cRow0 = cOff + i * ldc;
                int cRow1 = cOff + (i + 1) * ldc;
                
                for (int j = 0; j < n4; j += 4) {
                    double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                    double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                    
                    for (int l = 0; l < k; l++) {
                        // No alpha here
                        double a0l = A[aRow0 + l];
                        double a1l = A[aRow1 + l];
                        int bRow = bOff + l * ldb;
                        double bj0 = B[bRow + j];
                        double bj1 = B[bRow + j + 1];
                        double bj2 = B[bRow + j + 2];
                        double bj3 = B[bRow + j + 3];
                        
                        c00 = Math.fma(a0l, bj0, c00);     c01 = Math.fma(a0l, bj1, c01);
                        c02 = Math.fma(a0l, bj2, c02); c03 = Math.fma(a0l, bj3, c03);
                        c10 = Math.fma(a1l, bj0, c10);     c11 = Math.fma(a1l, bj1, c11);
                        c12 = Math.fma(a1l, bj2, c12); c13 = Math.fma(a1l, bj3, c13);
                    }
                    
                    // Apply alpha at write-back
                    C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                    C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                    C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                    C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                }
                
                for (int j = n4; j < n; j++) {
                    double s0 = 0.0, s1 = 0.0;
                    for (int l = 0; l < k; l++) {
                        int bRow = bOff + l * ldb;
                        s0 += A[aRow0 + l] * B[bRow + j];
                        s1 += A[aRow1 + l] * B[bRow + j];
                    }
                    C[cRow0 + j] += alpha * s0;
                    C[cRow1 + j] += alpha * s1;
                }
                
                m4 += 2;
            }
            
            // Handle final single row if any
            if (m4 < m) {
                int i = m4;
                int aRow = aOff + i * lda;
                int cRow = cOff + i * ldc;
                
                for (int j = 0; j < n4; j += 4) {
                    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                    
                    for (int l = 0; l < k; l++) {
                        // No alpha here
                        double ail = A[aRow + l];
                        int bRow = bOff + l * ldb;
                        c0 = Math.fma(ail, B[bRow + j], c0);
                        c1 = Math.fma(ail, B[bRow + j + 1], c1);
                        c2 = Math.fma(ail, B[bRow + j + 2], c2);
                        c3 = Math.fma(ail, B[bRow + j + 3], c3);
                    }
                    
                    // Apply alpha at write-back
                    C[cRow + j] += alpha * c0;
                    C[cRow + j + 1] += alpha * c1;
                    C[cRow + j + 2] += alpha * c2;
                    C[cRow + j + 3] += alpha * c3;
                }
                
                for (int j = n4; j < n; j++) {
                    double sum = 0.0;
                    for (int l = 0; l < k; l++) {
                        sum += A[aRow + l] * B[bOff + l * ldb + j];
                    }
                    C[cRow + j] += alpha * sum;
                }
            }
        }
    }

    /**
     * Blocked NN multiplication for large matrices.
     * Uses asymmetric blocking tuned for L1 cache.
     * 
     * <p>BLIS-style optimization: write-back is deferred until all k-blocks are processed.</p>
     */
    static void dgemmNNBlocked(int m, int n, int k, double alpha,
                               double[] A, int aOff, int lda,
                               double[] B, int bOff, int ldb,
                               double[] C, int cOff, int ldc) {
        if (k <= BLOCK_K / 2) {
            dgemmNNBlockedThinK(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            return;
        }
        
        // Outer blocking for L2 cache (2x inner block size)
        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;
        
        // BLIS-style: i-j-kk loop order to defer C write-back
        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);
            
            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                
                // Process this (ii, jj) block across ALL k-blocks with deferred write-back
                dgemmNNBlockBlis(ii, iMax, jj, jMax, k, alpha,
                                 A, aOff, lda, B, bOff, ldb, C, cOff, ldc, BLOCK_K);
            }
        }
    }

    static void dgemmNNBlockedThinK(int m, int n, int k, double alpha,
                                    double[] A, int aOff, int lda,
                                    double[] B, int bOff, int ldb,
                                    double[] C, int cOff, int ldc) {

        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;

        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);

            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                dgemmNNMicroBlis4x4(ii, iMax, jj, jMax, k, alpha,
                    A, aOff, lda, B, bOff, ldb, C, cOff, ldc, k);
            }
        }
    }

    /**
     * BLIS-style block processing: accumulates across all k-blocks, writes to C once.
     * 
     * <p>Key optimization: instead of writing to C for each k-block, we keep
     * accumulators in registers for the entire k dimension, then write once.</p>
     * 
     * <p>Uses inner blocking for m and n dimensions to fit in registers.</p>
     */
    static void dgemmNNBlockBlis(int iStart, int iEnd, int jStart, int jEnd, int kTotal,
                                  double alpha, double[] A, int aOff, int lda,
                                  double[] B, int bOff, int ldb,
                                  double[] C, int cOff, int ldc, int kBlockSize) {
        
        // Inner blocking for m and n dimensions (register-level)
        for (int ii = iStart; ii < iEnd; ii += BLOCK_M) {
            int iMax = Math.min(ii + BLOCK_M, iEnd);
            
            for (int jj = jStart; jj < jEnd; jj += BLOCK_N) {
                int jMax = Math.min(jj + BLOCK_N, jEnd);
                
                // Process this micro-block with deferred write-back
                dgemmNNMicroBlis4x4(ii, iMax, jj, jMax, kTotal, alpha,
                                     A, aOff, lda, B, bOff, ldb, C, cOff, ldc, kBlockSize);
            }
        }
    }

    /**
     * 4×4 block kernel for x86_64 (AVX2) and ARM64 (NEON).
     * Key optimization: alpha is applied at write-back, not in the k-loop.
     */
    static void dgemmNNBlockOptimized4x4(int iStart, int iEnd, int jStart, int jEnd, int kStart, int kEnd,
                                          double alpha, double[] A, int aOff, int lda,
                                          double[] B, int bOff, int ldb,
                                          double[] C, int cOff, int ldc) {
        
        // Align to 4×4 micro-kernel boundaries
        int i4End = iStart + ((iEnd - iStart) / 4) * 4;
        int j4End = jStart + ((jEnd - jStart) / 4) * 4;
        
        // Main 4×4 micro-kernel
        for (int i = iStart; i < i4End; i += 4) {
            int aRow0 = aOff + i * lda;
            int aRow1 = aOff + (i + 1) * lda;
            int aRow2 = aOff + (i + 2) * lda;
            int aRow3 = aOff + (i + 3) * lda;
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                // 16 accumulators for 4×4 block
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int k = kStart; k < kEnd; k++) {
                    // No alpha here - move out of k-loop
                    double a0k = A[aRow0 + k];
                    double a1k = A[aRow1 + k];
                    double a2k = A[aRow2 + k];
                    double a3k = A[aRow3 + k];
                    int bRow = bOff + k * ldb;
                    double bj0 = B[bRow + j];
                    double bj1 = B[bRow + j + 1];
                    double bj2 = B[bRow + j + 2];
                    double bj3 = B[bRow + j + 3];
                    
                    c00 = Math.fma(a0k, bj0, c00);     c01 = Math.fma(a0k, bj1, c01);
                    c02 = Math.fma(a0k, bj2, c02); c03 = Math.fma(a0k, bj3, c03);
                    
                    c10 = Math.fma(a1k, bj0, c10);     c11 = Math.fma(a1k, bj1, c11);
                    c12 = Math.fma(a1k, bj2, c12); c13 = Math.fma(a1k, bj3, c13);
                    
                    c20 = Math.fma(a2k, bj0, c20);     c21 = Math.fma(a2k, bj1, c21);
                    c22 = Math.fma(a2k, bj2, c22); c23 = Math.fma(a2k, bj3, c23);
                    
                    c30 = Math.fma(a3k, bj0, c30);     c31 = Math.fma(a3k, bj1, c31);
                    c32 = Math.fma(a3k, bj2, c32); c33 = Math.fma(a3k, bj3, c33);
                }
                
                // Apply alpha at write-back
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            // Remainder columns for 4 rows
            for (int j = j4End; j < jEnd; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int k = kStart; k < kEnd; k++) {
                    int bRow = bOff + k * ldb;
                    s0 += A[aRow0 + k] * B[bRow + j];
                    s1 += A[aRow1 + k] * B[bRow + j];
                    s2 += A[aRow2 + k] * B[bRow + j];
                    s3 += A[aRow3 + k] * B[bRow + j];
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        // Remainder rows (process 2 or 1 at a time)
        for (int i = i4End; i < iEnd; i++) {
            int aRow = aOff + i * lda;
            int cRow = cOff + i * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                
                for (int k = kStart; k < kEnd; k++) {
                    // No alpha here
                    double aik = A[aRow + k];
                    int bRow = bOff + k * ldb;
                    c0 = Math.fma(aik, B[bRow + j], c0);
                    c1 = Math.fma(aik, B[bRow + j + 1], c1);
                    c2 = Math.fma(aik, B[bRow + j + 2], c2);
                    c3 = Math.fma(aik, B[bRow + j + 3], c3);
                }
                
                // Apply alpha at write-back
                C[cRow + j] += alpha * c0;
                C[cRow + j + 1] += alpha * c1;
                C[cRow + j + 2] += alpha * c2;
                C[cRow + j + 3] += alpha * c3;
            }
            
            for (int j = j4End; j < jEnd; j++) {
                double sum = 0.0;
                for (int k = kStart; k < kEnd; k++) {
                    sum += A[aRow + k] * B[bOff + k * ldb + j];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    /**
     * BLIS-style 4×4 micro-kernel: accumulates across ALL k-blocks, writes to C ONCE.
     * 
     * <p>This is the key BLIS optimization: instead of writing to C for each k-block,
     * we keep accumulators in registers for the entire k dimension.</p>
     * 
     * <p>Benefits:</p>
     * <ul>
     *   <li>Reduces C memory writes from O(k/kBlockSize) to O(1) per micro-block</li>
     *   <li>Better register utilization - accumulators stay hot in registers</li>
     *   <li>Improved cache efficiency - C is read once, written once</li>
     * </ul>
     */
    static void dgemmNNMicroBlis4x4(int iStart, int iEnd, int jStart, int jEnd, int kTotal,
                                     double alpha, double[] A, int aOff, int lda,
                                     double[] B, int bOff, int ldb,
                                     double[] C, int cOff, int ldc, int kBlockSize) {
        
        // Align to 4×4 micro-kernel boundaries
        int i4End = iStart + ((iEnd - iStart) / 4) * 4;
        int j4End = jStart + ((jEnd - jStart) / 4) * 4;
        
        // Main 4×4 micro-kernel with BLIS-style deferred write-back
        for (int i = iStart; i < i4End; i += 4) {
            int aRow0 = aOff + i * lda;
            int aRow1 = aOff + (i + 1) * lda;
            int aRow2 = aOff + (i + 2) * lda;
            int aRow3 = aOff + (i + 3) * lda;
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                // Accumulators for A*B product only (C already has beta applied via scaleC)
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                // Accumulate across ALL k-blocks (no write to C!)
                for (int kk = 0; kk < kTotal; kk += kBlockSize) {
                    int kEnd = Math.min(kk + kBlockSize, kTotal);
                    
                    for (int k = kk; k < kEnd; k++) {
                        double a0k = A[aRow0 + k];
                        double a1k = A[aRow1 + k];
                        double a2k = A[aRow2 + k];
                        double a3k = A[aRow3 + k];
                        int bRow = bOff + k * ldb;
                        double bj0 = B[bRow + j];
                        double bj1 = B[bRow + j + 1];
                        double bj2 = B[bRow + j + 2];
                        double bj3 = B[bRow + j + 3];
                        
                        c00 = Math.fma(a0k, bj0, c00);     c01 = Math.fma(a0k, bj1, c01);
                        c02 = Math.fma(a0k, bj2, c02); c03 = Math.fma(a0k, bj3, c03);
                        
                        c10 = Math.fma(a1k, bj0, c10);     c11 = Math.fma(a1k, bj1, c11);
                        c12 = Math.fma(a1k, bj2, c12); c13 = Math.fma(a1k, bj3, c13);
                        
                        c20 = Math.fma(a2k, bj0, c20);     c21 = Math.fma(a2k, bj1, c21);
                        c22 = Math.fma(a2k, bj2, c22); c23 = Math.fma(a2k, bj3, c23);
                        
                        c30 = Math.fma(a3k, bj0, c30);     c31 = Math.fma(a3k, bj1, c31);
                        c32 = Math.fma(a3k, bj2, c32); c33 = Math.fma(a3k, bj3, c33);
                    }
                }
                
                // Write back to C ONCE: C = C + alpha * (A*B)
                // Note: C already has beta applied via scaleC() at the start
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            // Remainder columns for 4 rows
            for (int j = j4End; j < jEnd; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                
                for (int k = 0; k < kTotal; k++) {
                    int bRow = bOff + k * ldb;
                    s0 += A[aRow0 + k] * B[bRow + j];
                    s1 += A[aRow1 + k] * B[bRow + j];
                    s2 += A[aRow2 + k] * B[bRow + j];
                    s3 += A[aRow3 + k] * B[bRow + j];
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        // Remainder rows
        for (int i = i4End; i < iEnd; i++) {
            int aRow = aOff + i * lda;
            int cRow = cOff + i * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
                
                for (int k = 0; k < kTotal; k++) {
                    double aik = A[aRow + k];
                    int bRow = bOff + k * ldb;
                    c0 = Math.fma(aik, B[bRow + j], c0);
                    c1 = Math.fma(aik, B[bRow + j + 1], c1);
                    c2 = Math.fma(aik, B[bRow + j + 2], c2);
                    c3 = Math.fma(aik, B[bRow + j + 3], c3);
                }
                
                C[cRow + j] += alpha * c0;
                C[cRow + j + 1] += alpha * c1;
                C[cRow + j + 2] += alpha * c2;
                C[cRow + j + 3] += alpha * c3;
            }
            
            for (int j = j4End; j < jEnd; j++) {
                double sum = 0.0;
                for (int k = 0; k < kTotal; k++) {
                    sum += A[aRow + k] * B[bOff + k * ldb + j];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    /**
     * Legacy block method for compatibility.
     */
    static void dgemmNNBlock(int iStart, int iEnd, int jStart, int jEnd, int kStart, int kMax,
                             double alpha, double[] A, int aOff, int lda,
                             double[] B, int bOff, int ldb,
                             double[] C, int cOff, int ldc) {
        dgemmNNBlockOptimized4x4(iStart, iEnd, jStart, jEnd, kStart, kMax,
                                  alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
    }

    // ==================== TN (A^T * B) Implementation ====================

    /**
     * Direct TN kernel for small matrices: C := alpha * A^T * B + C.
     * A is accessed column-major: A[l*lda + i] instead of A[i*lda + l].
     */
    static void dgemmTNDirect(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int m4 = (m / 4) * 4;
        int n4 = (n / 4) * 4;
        
        for (int i = 0; i < m4; i += 4) {
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = 0; j < n4; j += 4) {
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = 0; l < k; l++) {
                    // A^T: access column l, rows i to i+3
                    double a0l = A[aOff + l * lda + i];
                    double a1l = A[aOff + l * lda + i + 1];
                    double a2l = A[aOff + l * lda + i + 2];
                    double a3l = A[aOff + l * lda + i + 3];
                    int bRow = bOff + l * ldb;
                    double bj0 = B[bRow + j];
                    double bj1 = B[bRow + j + 1];
                    double bj2 = B[bRow + j + 2];
                    double bj3 = B[bRow + j + 3];
                    
                    c00 = Math.fma(a0l, bj0, c00);     c01 = Math.fma(a0l, bj1, c01);
                    c02 = Math.fma(a0l, bj2, c02); c03 = Math.fma(a0l, bj3, c03);
                    
                    c10 = Math.fma(a1l, bj0, c10);     c11 = Math.fma(a1l, bj1, c11);
                    c12 = Math.fma(a1l, bj2, c12); c13 = Math.fma(a1l, bj3, c13);
                    
                    c20 = Math.fma(a2l, bj0, c20);     c21 = Math.fma(a2l, bj1, c21);
                    c22 = Math.fma(a2l, bj2, c22); c23 = Math.fma(a2l, bj3, c23);
                    
                    c30 = Math.fma(a3l, bj0, c30);     c31 = Math.fma(a3l, bj1, c31);
                    c32 = Math.fma(a3l, bj2, c32); c33 = Math.fma(a3l, bj3, c33);
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            // Remainder columns
            for (int j = n4; j < n; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = 0; l < k; l++) {
                    int bRow = bOff + l * ldb;
                    s0 += A[aOff + l * lda + i] * B[bRow + j];
                    s1 += A[aOff + l * lda + i + 1] * B[bRow + j];
                    s2 += A[aOff + l * lda + i + 2] * B[bRow + j];
                    s3 += A[aOff + l * lda + i + 3] * B[bRow + j];
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        // Remainder rows
        for (int i = m4; i < m; i++) {
            int cRow = cOff + i * ldc;
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int l = 0; l < k; l++) {
                    sum += A[aOff + l * lda + i] * B[bOff + l * ldb + j];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    /**
     * Blocked TN kernel: C := alpha * A^T * B + C.
     */
    static void dgemmTNBlocked(int m, int n, int k, double alpha,
                                double[] A, int aOff, int lda,
                                double[] B, int bOff, int ldb,
                                double[] C, int cOff, int ldc) {
        
        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;
        
        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);
            
            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                
                for (int kk = 0; kk < k; kk += BLOCK_K) {
                    int kEnd = Math.min(kk + BLOCK_K, k);
                    
                    for (int i = ii; i < iMax; i += BLOCK_M) {
                        int iEnd2 = Math.min(i + BLOCK_M, iMax);
                        
                        for (int j = jj; j < jMax; j += BLOCK_N) {
                            int jEnd2 = Math.min(j + BLOCK_N, jMax);
                            
                            dgemmTNBlock(i, iEnd2, j, jEnd2, kk, kEnd, alpha,
                                         A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                        }
                    }
                }
            }
        }
    }

    static void dgemmTNBlock(int iStart, int iEnd, int jStart, int jEnd, int kStart, int kEnd,
                              double alpha, double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int i4End = iStart + ((iEnd - iStart) / 4) * 4;
        int j4End = jStart + ((jEnd - jStart) / 4) * 4;
        
        for (int i = iStart; i < i4End; i += 4) {
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = kStart; l < kEnd; l++) {
                    double a0l = A[aOff + l * lda + i];
                    double a1l = A[aOff + l * lda + i + 1];
                    double a2l = A[aOff + l * lda + i + 2];
                    double a3l = A[aOff + l * lda + i + 3];
                    int bRow = bOff + l * ldb;
                    double bj0 = B[bRow + j];
                    double bj1 = B[bRow + j + 1];
                    double bj2 = B[bRow + j + 2];
                    double bj3 = B[bRow + j + 3];
                    
                    c00 = Math.fma(a0l, bj0, c00);     c01 = Math.fma(a0l, bj1, c01);
                    c02 = Math.fma(a0l, bj2, c02); c03 = Math.fma(a0l, bj3, c03);
                    c10 = Math.fma(a1l, bj0, c10);     c11 = Math.fma(a1l, bj1, c11);
                    c12 = Math.fma(a1l, bj2, c12); c13 = Math.fma(a1l, bj3, c13);
                    c20 = Math.fma(a2l, bj0, c20);     c21 = Math.fma(a2l, bj1, c21);
                    c22 = Math.fma(a2l, bj2, c22); c23 = Math.fma(a2l, bj3, c23);
                    c30 = Math.fma(a3l, bj0, c30);     c31 = Math.fma(a3l, bj1, c31);
                    c32 = Math.fma(a3l, bj2, c32); c33 = Math.fma(a3l, bj3, c33);
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            for (int j = j4End; j < jEnd; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    int bRow = bOff + l * ldb;
                    s0 += A[aOff + l * lda + i] * B[bRow + j];
                    s1 += A[aOff + l * lda + i + 1] * B[bRow + j];
                    s2 += A[aOff + l * lda + i + 2] * B[bRow + j];
                    s3 += A[aOff + l * lda + i + 3] * B[bRow + j];
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        for (int i = i4End; i < iEnd; i++) {
            int cRow = cOff + i * ldc;
            for (int j = jStart; j < jEnd; j++) {
                double sum = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    sum += A[aOff + l * lda + i] * B[bOff + l * ldb + j];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    // ==================== NT (A * B^T) Implementation ====================

    /**
     * Direct NT kernel: C := alpha * A * B^T + C.
     * B is accessed column-major: B[j*ldb + l] instead of B[l*ldb + j].
     */
    static void dgemmNTDirect(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int m4 = (m / 4) * 4;
        int n4 = (n / 4) * 4;
        
        for (int i = 0; i < m4; i += 4) {
            int aRow0 = aOff + i * lda;
            int aRow1 = aOff + (i + 1) * lda;
            int aRow2 = aOff + (i + 2) * lda;
            int aRow3 = aOff + (i + 3) * lda;
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = 0; j < n4; j += 4) {
                int bCol0 = bOff + j * ldb;
                int bCol1 = bCol0 + ldb;
                int bCol2 = bCol1 + ldb;
                int bCol3 = bCol2 + ldb;
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = 0; l < k; l++) {
                    double a0l = A[aRow0 + l];
                    double a1l = A[aRow1 + l];
                    double a2l = A[aRow2 + l];
                    double a3l = A[aRow3 + l];

                    double bj0 = B[bCol0 + l];
                    double bj1 = B[bCol1 + l];
                    double bj2 = B[bCol2 + l];
                    double bj3 = B[bCol3 + l];

                    c00 = Math.fma(a0l, bj0, c00);  c01 = Math.fma(a0l, bj1, c01);
                    c02 = Math.fma(a0l, bj2, c02);  c03 = Math.fma(a0l, bj3, c03);
                    c10 = Math.fma(a1l, bj0, c10);  c11 = Math.fma(a1l, bj1, c11);
                    c12 = Math.fma(a1l, bj2, c12);  c13 = Math.fma(a1l, bj3, c13);
                    c20 = Math.fma(a2l, bj0, c20);  c21 = Math.fma(a2l, bj1, c21);
                    c22 = Math.fma(a2l, bj2, c22);  c23 = Math.fma(a2l, bj3, c23);
                    c30 = Math.fma(a3l, bj0, c30);  c31 = Math.fma(a3l, bj1, c31);
                    c32 = Math.fma(a3l, bj2, c32);  c33 = Math.fma(a3l, bj3, c33);
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            for (int j = n4; j < n; j++) {
                int bCol = bOff + j * ldb;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = 0; l < k; l++) {
                    double bj = B[bCol + l];
                    s0 = Math.fma(A[aRow0 + l], bj, s0);
                    s1 = Math.fma(A[aRow1 + l], bj, s1);
                    s2 = Math.fma(A[aRow2 + l], bj, s2);
                    s3 = Math.fma(A[aRow3 + l], bj, s3);
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        for (int i = m4; i < m; i++) {
            int aRow = aOff + i * lda;
            int cRow = cOff + i * ldc;
            for (int j = 0; j < n; j++) {
                int bCol = bOff + j * ldb;
                double sum = 0.0;
                for (int l = 0; l < k; l++) {
                    sum = Math.fma(A[aRow + l], B[bCol + l], sum);
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    /**
     * Blocked NT kernel: C := alpha * A * B^T + C.
     */
    static void dgemmNTBlocked(int m, int n, int k, double alpha,
                                double[] A, int aOff, int lda,
                                double[] B, int bOff, int ldb,
                                double[] C, int cOff, int ldc) {
        if (k <= BLOCK_K / 2) {
            dgemmNTBlockedThinK(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            return;
        }
        
        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;
        
        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);
            
            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                
                for (int kk = 0; kk < k; kk += BLOCK_K) {
                    int kEnd = Math.min(kk + BLOCK_K, k);
                    
                    for (int i = ii; i < iMax; i += BLOCK_M) {
                        int iEnd2 = Math.min(i + BLOCK_M, iMax);
                        
                        for (int j = jj; j < jMax; j += BLOCK_N) {
                            int jEnd2 = Math.min(j + BLOCK_N, jMax);
                            
                            dgemmNTBlock(i, iEnd2, j, jEnd2, kk, kEnd, alpha,
                                         A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                        }
                    }
                }
            }
        }
    }

    static void dgemmNTBlockedThinK(int m, int n, int k, double alpha,
                                    double[] A, int aOff, int lda,
                                    double[] B, int bOff, int ldb,
                                    double[] C, int cOff, int ldc) {

        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;

        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);

            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                dgemmNTBlock(ii, iMax, jj, jMax, 0, k, alpha,
                    A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
            }
        }
    }

    static void dgemmNTBlock(int iStart, int iEnd, int jStart, int jEnd, int kStart, int kEnd,
                              double alpha, double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int i4End = iStart + ((iEnd - iStart) / 4) * 4;
        int j4End = jStart + ((jEnd - jStart) / 4) * 4;
        
        for (int i = iStart; i < i4End; i += 4) {
            int aRow0 = aOff + i * lda;
            int aRow1 = aOff + (i + 1) * lda;
            int aRow2 = aOff + (i + 2) * lda;
            int aRow3 = aOff + (i + 3) * lda;
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                int bCol0 = bOff + j * ldb;
                int bCol1 = bCol0 + ldb;
                int bCol2 = bCol1 + ldb;
                int bCol3 = bCol2 + ldb;
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = kStart; l < kEnd; l++) {
                    double a0l = A[aRow0 + l];
                    double a1l = A[aRow1 + l];
                    double a2l = A[aRow2 + l];
                    double a3l = A[aRow3 + l];
                    double bj0 = B[bCol0 + l];
                    double bj1 = B[bCol1 + l];
                    double bj2 = B[bCol2 + l];
                    double bj3 = B[bCol3 + l];
                    
                    c00 = Math.fma(a0l, bj0, c00);  c01 = Math.fma(a0l, bj1, c01);
                    c02 = Math.fma(a0l, bj2, c02); c03 = Math.fma(a0l, bj3, c03);
                    c10 = Math.fma(a1l, bj0, c10);  c11 = Math.fma(a1l, bj1, c11);
                    c12 = Math.fma(a1l, bj2, c12); c13 = Math.fma(a1l, bj3, c13);
                    c20 = Math.fma(a2l, bj0, c20);  c21 = Math.fma(a2l, bj1, c21);
                    c22 = Math.fma(a2l, bj2, c22); c23 = Math.fma(a2l, bj3, c23);
                    c30 = Math.fma(a3l, bj0, c30);  c31 = Math.fma(a3l, bj1, c31);
                    c32 = Math.fma(a3l, bj2, c32); c33 = Math.fma(a3l, bj3, c33);
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            for (int j = j4End; j < jEnd; j++) {
                int bCol = bOff + j * ldb;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    double bj = B[bCol + l];
                    s0 += A[aRow0 + l] * bj;
                    s1 += A[aRow1 + l] * bj;
                    s2 += A[aRow2 + l] * bj;
                    s3 += A[aRow3 + l] * bj;
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        for (int i = i4End; i < iEnd; i++) {
            int aRow = aOff + i * lda;
            int cRow = cOff + i * ldc;
            for (int j = jStart; j < jEnd; j++) {
                int bCol = bOff + j * ldb;
                double sum = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    sum += A[aRow + l] * B[bCol + l];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    // ==================== TT (A^T * B^T) Implementation ====================

    /**
     * Direct TT kernel: C := alpha * A^T * B^T + C.
     */
    static void dgemmTTDirect(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int m4 = (m / 4) * 4;
        int n4 = (n / 4) * 4;
        
        for (int i = 0; i < m4; i += 4) {
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = 0; j < n4; j += 4) {
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = 0; l < k; l++) {
                    // A^T: A[l*lda + i], B^T: B[j*ldb + l]
                    double a0l = A[aOff + l * lda + i];
                    double a1l = A[aOff + l * lda + i + 1];
                    double a2l = A[aOff + l * lda + i + 2];
                    double a3l = A[aOff + l * lda + i + 3];
                    
                    double bj0 = B[bOff + j * ldb + l];
                    double bj1 = B[bOff + (j + 1) * ldb + l];
                    double bj2 = B[bOff + (j + 2) * ldb + l];
                    double bj3 = B[bOff + (j + 3) * ldb + l];
                    
                    c00 += a0l * bj0; c01 += a0l * bj1; c02 += a0l * bj2; c03 += a0l * bj3;
                    c10 += a1l * bj0; c11 += a1l * bj1; c12 += a1l * bj2; c13 += a1l * bj3;
                    c20 += a2l * bj0; c21 += a2l * bj1; c22 += a2l * bj2; c23 += a2l * bj3;
                    c30 += a3l * bj0; c31 += a3l * bj1; c32 += a3l * bj2; c33 += a3l * bj3;
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            for (int j = n4; j < n; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = 0; l < k; l++) {
                    double bj = B[bOff + j * ldb + l];
                    s0 += A[aOff + l * lda + i] * bj;
                    s1 += A[aOff + l * lda + i + 1] * bj;
                    s2 += A[aOff + l * lda + i + 2] * bj;
                    s3 += A[aOff + l * lda + i + 3] * bj;
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        for (int i = m4; i < m; i++) {
            int cRow = cOff + i * ldc;
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int l = 0; l < k; l++) {
                    sum += A[aOff + l * lda + i] * B[bOff + j * ldb + l];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    /**
     * Blocked TT kernel: C := alpha * A^T * B^T + C.
     */
    static void dgemmTTBlocked(int m, int n, int k, double alpha,
                                double[] A, int aOff, int lda,
                                double[] B, int bOff, int ldb,
                                double[] C, int cOff, int ldc) {
        
        final int OUTER_M = BLOCK_M * 2;
        final int OUTER_N = BLOCK_N * 2;
        
        for (int ii = 0; ii < m; ii += OUTER_M) {
            int iMax = Math.min(ii + OUTER_M, m);
            
            for (int jj = 0; jj < n; jj += OUTER_N) {
                int jMax = Math.min(jj + OUTER_N, n);
                
                for (int kk = 0; kk < k; kk += BLOCK_K) {
                    int kEnd = Math.min(kk + BLOCK_K, k);
                    
                    for (int i = ii; i < iMax; i += BLOCK_M) {
                        int iEnd2 = Math.min(i + BLOCK_M, iMax);
                        
                        for (int j = jj; j < jMax; j += BLOCK_N) {
                            int jEnd2 = Math.min(j + BLOCK_N, jMax);
                            
                            dgemmTTBlock(i, iEnd2, j, jEnd2, kk, kEnd, alpha,
                                         A, aOff, lda, B, bOff, ldb, C, cOff, ldc);
                        }
                    }
                }
            }
        }
    }

    static void dgemmTTBlock(int iStart, int iEnd, int jStart, int jEnd, int kStart, int kEnd,
                              double alpha, double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc) {
        
        int i4End = iStart + ((iEnd - iStart) / 4) * 4;
        int j4End = jStart + ((jEnd - jStart) / 4) * 4;
        
        for (int i = iStart; i < i4End; i += 4) {
            int cRow0 = cOff + i * ldc;
            int cRow1 = cOff + (i + 1) * ldc;
            int cRow2 = cOff + (i + 2) * ldc;
            int cRow3 = cOff + (i + 3) * ldc;
            
            for (int j = jStart; j < j4End; j += 4) {
                double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
                double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
                double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
                double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
                
                for (int l = kStart; l < kEnd; l++) {
                    double a0l = A[aOff + l * lda + i];
                    double a1l = A[aOff + l * lda + i + 1];
                    double a2l = A[aOff + l * lda + i + 2];
                    double a3l = A[aOff + l * lda + i + 3];
                    
                    double bj0 = B[bOff + j * ldb + l];
                    double bj1 = B[bOff + (j + 1) * ldb + l];
                    double bj2 = B[bOff + (j + 2) * ldb + l];
                    double bj3 = B[bOff + (j + 3) * ldb + l];
                    
                    c00 += a0l * bj0; c01 += a0l * bj1; c02 += a0l * bj2; c03 += a0l * bj3;
                    c10 += a1l * bj0; c11 += a1l * bj1; c12 += a1l * bj2; c13 += a1l * bj3;
                    c20 += a2l * bj0; c21 += a2l * bj1; c22 += a2l * bj2; c23 += a2l * bj3;
                    c30 += a3l * bj0; c31 += a3l * bj1; c32 += a3l * bj2; c33 += a3l * bj3;
                }
                
                C[cRow0 + j] += alpha * c00;     C[cRow0 + j + 1] += alpha * c01;
                C[cRow0 + j + 2] += alpha * c02; C[cRow0 + j + 3] += alpha * c03;
                C[cRow1 + j] += alpha * c10;     C[cRow1 + j + 1] += alpha * c11;
                C[cRow1 + j + 2] += alpha * c12; C[cRow1 + j + 3] += alpha * c13;
                C[cRow2 + j] += alpha * c20;     C[cRow2 + j + 1] += alpha * c21;
                C[cRow2 + j + 2] += alpha * c22; C[cRow2 + j + 3] += alpha * c23;
                C[cRow3 + j] += alpha * c30;     C[cRow3 + j + 1] += alpha * c31;
                C[cRow3 + j + 2] += alpha * c32; C[cRow3 + j + 3] += alpha * c33;
            }
            
            for (int j = j4End; j < jEnd; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    double bj = B[bOff + j * ldb + l];
                    s0 += A[aOff + l * lda + i] * bj;
                    s1 += A[aOff + l * lda + i + 1] * bj;
                    s2 += A[aOff + l * lda + i + 2] * bj;
                    s3 += A[aOff + l * lda + i + 3] * bj;
                }
                C[cRow0 + j] += alpha * s0;
                C[cRow1 + j] += alpha * s1;
                C[cRow2 + j] += alpha * s2;
                C[cRow3 + j] += alpha * s3;
            }
        }
        
        for (int i = i4End; i < iEnd; i++) {
            int cRow = cOff + i * ldc;
            for (int j = jStart; j < jEnd; j++) {
                double sum = 0.0;
                for (int l = kStart; l < kEnd; l++) {
                    sum += A[aOff + l * lda + i] * B[bOff + j * ldb + l];
                }
                C[cRow + j] += alpha * sum;
            }
        }
    }

    // ==================== Packed NN (A*B) Implementation ====================
    //
    // Optional GotoBLAS/BLIS-style packing for the NN path. A's mc×kc panel and
    // B's kc×nc panel are copied into contiguous buffers so the MR×NR micro-kernel
    // reads both operands sequentially, cutting cache/TLB misses on large matrices.
    //
    // The optimization is gated on a DGEMM-owned ArrayPool (PACK_POOL). When the
    // switch yum4j.gemm.pack=false, PACK_POOL is null and this path is never taken
    // (the reference dgemmNNBlocked path runs, bit-for-bit unchanged).

    int PACK_LANES = DoubleVector.SPECIES_PREFERRED.length();
    boolean PACK_VECTOR = Gate.ENABLED && PACK_LANES > 1 && BLOCK_N % PACK_LANES == 0;

    /** Four rows and two vectors per row keep eight independent FMA chains. */
    int MR = 4;
    int NR = PACK_VECTOR ? 2 * PACK_LANES : 4;
    /** A panel row block (Apack rows). */
    int MC = BLOCK_M * 2;   // 128
    /** B panel column block (Bpack cols). */
    int NC = BLOCK_N * 2;   // 128
    /** Contraction block (Apack cols / Bpack rows). */
    int KC = BLOCK_K;       // 128

    /** Default size thresholds for packing. */
    int PACK_MIN_M = MC;
    int PACK_MIN_N = NC;
    int PACK_MIN_K = BLOCK_K;

    /**
     * DGEMM-owned packing pool. Created once at class init iff packing is enabled;
     * {@code null} disables the packed path entirely (no pool, no allocation).
     *
     * <p>This is a dedicated {@link ArrayPool.OfDouble}, NOT the shared
     * {@link ArrayPool#doubles()} singleton, so packing buffers never contend with
     * other subsystems for pool slots.</p>
     */
    ArrayPool.OfDouble PACK_POOL =
            parsePackEnabled(System.getProperty("yum4j.gemm.pack", "auto"))
                    ? new ArrayPool.OfDouble()
                    : null;

    /**
     * Parses the {@code yum4j.gemm.pack} switch. {@code false} (case-insensitive)
     * disables packing; {@code true}, {@code auto}, {@code null}, or any other value
     * enables it (still subject to the size gate). Never throws.
     */
    static boolean parsePackEnabled(String raw) {
        return raw == null || !"false".equalsIgnoreCase(raw.trim());
    }

    /** Size gate predicate: whether the matrix is large enough to benefit from packing. */
    static boolean sizeGatePass(int m, int n, int k) {
        if (k < PACK_MIN_K) return false;
        if (m >= PACK_MIN_M && n >= PACK_MIN_N) return true;
        // Long rectangular products amortize packing even with only half a panel.
        return m >= BLOCK_M && n >= BLOCK_N
                && (m >= 8 * MC || n >= 8 * NC || k >= 8 * KC);
    }

    /**
     * Packs B(pc:pc+kc, jc:jc+nc) into Bpack using NR-wide column slivers, k-major:
     * {@code Bpack[jp*(kc*NR) + l*NR + jr]}. Tail columns (nc not a multiple of NR)
     * are zero-filled so the micro-kernel can always run full NR width.
     */
    static void packB(double[] B, int bOff, int ldb,
                      int pc, int kc, int jc, int nc, double[] Bpack) {
        int idx = 0;
        for (int j0 = 0; j0 < nc; j0 += NR) {
            int cols = Math.min(NR, nc - j0);
            for (int l = 0; l < kc; l++) {
                int bRow = bOff + (pc + l) * ldb + (jc + j0);
                for (int jr = 0; jr < cols; jr++) {
                    Bpack[idx++] = B[bRow + jr];
                }
                for (int jr = cols; jr < NR; jr++) {
                    Bpack[idx++] = 0.0;
                }
            }
        }
    }

    /**
     * Packs A(ic:ic+mc, pc:pc+kc) into Apack using MR-tall row slivers, k-major:
     * {@code Apack[ip*(kc*MR) + l*MR + ir]}. Tail rows (mc not a multiple of MR)
     * are zero-filled so the micro-kernel can always run full MR height.
     */
    static void packA(double[] A, int aOff, int lda,
                      int ic, int mc, int pc, int kc, double[] Apack) {
        packRows(A, aOff, lda, ic, mc, pc, kc, MR, Apack);
    }

    // A and transposed B gather the same row slices, at MR and NR respectively.
    private static void packRows(double[] A, int aOff, int lda, int ic, int mc,
                                 int pc, int kc, int width, double[] Apack) {
        int idx = 0;
        for (int i0 = 0; i0 < mc; i0 += width) {
            int rows = Math.min(width, mc - i0);
            for (int l = 0; l < kc; l++) {
                int col = pc + l;
                for (int ir = 0; ir < rows; ir++) {
                    Apack[idx++] = A[aOff + (ic + i0 + ir) * lda + col];
                }
                for (int ir = rows; ir < width; ir++) {
                    Apack[idx++] = 0.0;
                }
            }
        }
    }

    /**
     * MR×NR packed micro-kernel: C(block) += alpha * (Apanel · Bpanel), accumulated
     * over the full kc of the packed panels. Both operands are read sequentially.
     * alpha is applied once at write-back. Only the valid mrEff×nrEff sub-tile is
     * written back (padded lanes carry zeros and are skipped).
     */
    static void microKernelNNPacked(int kc, double alpha,
                                    double[] Apack, int apOff,
                                    double[] Bpack, int bpOff,
                                    double[] C, int cOff, int ldc,
                                    int mrEff, int nrEff) {
        if (PACK_VECTOR && mrEff == MR && nrEff == NR) {
            packedVector(kc, alpha, Apack, apOff, Bpack, bpOff, C, cOff, ldc);
            return;
        }
        // Split wide edges into four-column slices, retaining the packed B stride.
        for (int j = 0; j < nrEff; j += 4) {
            packedScalar4x4(kc, alpha, Apack, apOff, Bpack, bpOff + j,
                    C, cOff + j, ldc, mrEff, Math.min(4, nrEff - j));
        }
    }

    private static void packedScalar4x4(int kc, double alpha,
                                        double[] Apack, int apOff, double[] Bpack, int bpOff,
                                        double[] C, int cOff, int ldc, int mrEff, int nrEff) {
        double c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        double c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        double c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        double c30 = 0, c31 = 0, c32 = 0, c33 = 0;
        int ap = apOff, bp = bpOff;
        for (int l = 0; l < kc; l++) {
            double a0 = Apack[ap], a1 = Apack[ap + 1], a2 = Apack[ap + 2], a3 = Apack[ap + 3];
            double b0 = Bpack[bp], b1 = Bpack[bp + 1], b2 = Bpack[bp + 2], b3 = Bpack[bp + 3];
            c00 = Math.fma(a0, b0, c00); c01 = Math.fma(a0, b1, c01); c02 = Math.fma(a0, b2, c02); c03 = Math.fma(a0, b3, c03);
            c10 = Math.fma(a1, b0, c10); c11 = Math.fma(a1, b1, c11); c12 = Math.fma(a1, b2, c12); c13 = Math.fma(a1, b3, c13);
            c20 = Math.fma(a2, b0, c20); c21 = Math.fma(a2, b1, c21); c22 = Math.fma(a2, b2, c22); c23 = Math.fma(a2, b3, c23);
            c30 = Math.fma(a3, b0, c30); c31 = Math.fma(a3, b1, c31); c32 = Math.fma(a3, b2, c32); c33 = Math.fma(a3, b3, c33);
            ap += MR;
            bp += NR;
        }

        if (mrEff == 4 && nrEff == 4) {
            int r0 = cOff, r1 = cOff + ldc, r2 = cOff + 2 * ldc, r3 = cOff + 3 * ldc;
            C[r0] += alpha * c00; C[r0 + 1] += alpha * c01; C[r0 + 2] += alpha * c02; C[r0 + 3] += alpha * c03;
            C[r1] += alpha * c10; C[r1 + 1] += alpha * c11; C[r1 + 2] += alpha * c12; C[r1 + 3] += alpha * c13;
            C[r2] += alpha * c20; C[r2 + 1] += alpha * c21; C[r2 + 2] += alpha * c22; C[r2 + 3] += alpha * c23;
            C[r3] += alpha * c30; C[r3 + 1] += alpha * c31; C[r3 + 2] += alpha * c32; C[r3 + 3] += alpha * c33;
            return;
        }

        // Edge tile: write only the valid rows/cols, no temporary array.
        storeRowNNPacked(C, cOff, nrEff, alpha, c00, c01, c02, c03);
        if (mrEff > 1) storeRowNNPacked(C, cOff + ldc, nrEff, alpha, c10, c11, c12, c13);
        if (mrEff > 2) storeRowNNPacked(C, cOff + 2 * ldc, nrEff, alpha, c20, c21, c22, c23);
        if (mrEff > 3) storeRowNNPacked(C, cOff + 3 * ldc, nrEff, alpha, c30, c31, c32, c33);
    }

    /** Writes up to {@code nrEff} (&le;4) column values of one C row: C[off+j] += alpha*cj. */
    static void storeRowNNPacked(double[] C, int off, int nrEff, double alpha,
                                 double c0, double c1, double c2, double c3) {
        C[off] += alpha * c0;
        if (nrEff > 1) C[off + 1] += alpha * c1;
        if (nrEff > 2) C[off + 2] += alpha * c2;
        if (nrEff > 3) C[off + 3] += alpha * c3;
    }

    private static void packedVector(int k, double alpha, double[] a, int ap, double[] b, int bp,
                                     double[] c, int cp, int ldc) {
        var species = DoubleVector.SPECIES_PREFERRED;
        DoubleVector zero = DoubleVector.zero(species);
        DoubleVector c00 = zero, c01 = zero, c10 = zero, c11 = zero;
        DoubleVector c20 = zero, c21 = zero, c30 = zero, c31 = zero;
        for (int i = 0; i < k; i++, ap += MR, bp += NR) {
            var b0 = DoubleVector.fromArray(species, b, bp);
            var b1 = DoubleVector.fromArray(species, b, bp + PACK_LANES);
            var a0 = DoubleVector.broadcast(species, a[ap]);
            var a1 = DoubleVector.broadcast(species, a[ap + 1]);
            var a2 = DoubleVector.broadcast(species, a[ap + 2]);
            var a3 = DoubleVector.broadcast(species, a[ap + 3]);
            c00 = a0.fma(b0, c00); c01 = a0.fma(b1, c01);
            c10 = a1.fma(b0, c10); c11 = a1.fma(b1, c11);
            c20 = a2.fma(b0, c20); c21 = a2.fma(b1, c21);
            c30 = a3.fma(b0, c30); c31 = a3.fma(b1, c31);
        }
        addPackedRow(c, cp, alpha, c00, c01);
        addPackedRow(c, cp + ldc, alpha, c10, c11);
        addPackedRow(c, cp + 2 * ldc, alpha, c20, c21);
        addPackedRow(c, cp + 3 * ldc, alpha, c30, c31);
    }

    private static void addPackedRow(double[] c, int off, double alpha, DoubleVector lo, DoubleVector hi) {
        var species = DoubleVector.SPECIES_PREFERRED;
        DoubleVector.fromArray(species, c, off).add(lo.mul(alpha)).intoArray(c, off);
        int high = off + PACK_LANES;
        DoubleVector.fromArray(species, c, high).add(hi.mul(alpha)).intoArray(c, high);
    }

    /**
     * Macro-kernel: sweeps the packed mc×nc block in MR×NR micro-tiles, dispatching
     * each to {@link #microKernelNNPacked}. Panel offsets index into the k-major
     * packed buffers with stride kc.
     */
    static void macroKernelNNPacked(int mc, int nc, int kc, double alpha,
                                    double[] Apack, double[] Bpack,
                                    double[] C, int cBlkOff, int ldc) {
        for (int jr = 0; jr < nc; jr += NR) {
            int nrEff = Math.min(NR, nc - jr);
            int bpOff = (jr / NR) * (kc * NR);
            for (int ir = 0; ir < mc; ir += MR) {
                int mrEff = Math.min(MR, mc - ir);
                int apOff = (ir / MR) * (kc * MR);
                microKernelNNPacked(kc, alpha, Apack, apOff, Bpack, bpOff,
                        C, cBlkOff + ir * ldc + jr, ldc, mrEff, nrEff);
            }
        }
    }

    /**
     * Packed NN GEMM: C += alpha * A * B (beta already applied to C by scaleC).
     *
     * <p>Five-loop GotoBLAS structure {@code jc → pc → ic}. Because the contraction
     * block loop (pc) is outer to the row-block loop (ic), each C sub-block is
     * updated with {@code +=} once per kc-block, keeping the k reduction in natural
     * increasing order (grouped by kc). Apack/Bpack are borrowed from the given
     * pool and returned in a finally block.</p>
     *
     * @param pool DGEMM-owned packing pool (caller guarantees non-null)
     */
    static void dgemmNNPacked(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc,
                              ArrayPool.OfDouble pool) {
        packed(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, pool, false, false);
    }

    private static void packed(int m, int n, int k, double alpha,
                               double[] A, int aOff, int lda, double[] B, int bOff, int ldb,
                               double[] C, int cOff, int ldc, ArrayPool.OfDouble pool,
                               boolean transA, boolean transB) {
        double[] Apack = pool.acquire(MC * KC);
        double[] Bpack = pool.acquire(KC * NC);
        try {
            for (int jc = 0; jc < n; jc += NC) {
                int ncEff = Math.min(NC, n - jc);
                for (int pc = 0; pc < k; pc += KC) {
                    int kcEff = Math.min(KC, k - pc);
                    if (transB) packRows(B, bOff, ldb, jc, ncEff, pc, kcEff, NR, Bpack);
                    else packB(B, bOff, ldb, pc, kcEff, jc, ncEff, Bpack);
                    for (int ic = 0; ic < m; ic += MC) {
                        int mcEff = Math.min(MC, m - ic);
                        if (transA) packATN(A, aOff, lda, ic, mcEff, pc, kcEff, Apack);
                        else packA(A, aOff, lda, ic, mcEff, pc, kcEff, Apack);
                        macroKernelNNPacked(mcEff, ncEff, kcEff, alpha,
                                Apack, Bpack, C, cOff + ic * ldc + jc, ldc);
                    }
                }
            }
        } finally {
            pool.release(Bpack);
            pool.release(Apack);
        }
    }

    // ==================== Packed TN (A^T*B) Implementation ====================
    //
    // In the TN path A is read column-major (A[aOff + l*lda + i], stride lda along
    // the contraction axis), which is exactly the access pattern that packing A
    // fixes. B is read row-major, identical to NN. The packed buffer layout is the
    // same as NN, so the NN macro-/micro-kernels are reused verbatim; only the A
    // source-gather pattern differs, captured in packATN.

    /**
     * Packs A^T(ic:ic+mc, pc:pc+kc) into Apack using MR-tall row slivers, k-major:
     * {@code Apack[ip*(kc*MR) + l*MR + ir]}, where the logical element A^T(i,l) is
     * sourced from {@code A[aOff + (pc+l)*lda + (ic+i)]} (A stored column-major w.r.t.
     * the transpose). Tail rows are zero-filled.
     */
    static void packATN(double[] A, int aOff, int lda,
                        int ic, int mc, int pc, int kc, double[] Apack) {
        int idx = 0;
        for (int i0 = 0; i0 < mc; i0 += MR) {
            int rows = Math.min(MR, mc - i0);
            for (int l = 0; l < kc; l++) {
                int srcRow = aOff + (pc + l) * lda + (ic + i0);
                for (int ir = 0; ir < rows; ir++) {
                    Apack[idx++] = A[srcRow + ir];
                }
                for (int ir = rows; ir < MR; ir++) {
                    Apack[idx++] = 0.0;
                }
            }
        }
    }

    /**
     * Packed TN GEMM: C += alpha * A^T * B (beta already applied to C by scaleC).
     *
     * <p>Same five-loop {@code jc → pc → ic} structure and numerical grouping as
     * {@link #dgemmNNPacked}; differs only in gathering A via {@link #packATN}. The
     * NN macro-/micro-kernels are reused because the packed layout is identical.</p>
     *
     * @param pool DGEMM-owned packing pool (caller guarantees non-null)
     */
    static void dgemmTNPacked(int m, int n, int k, double alpha,
                              double[] A, int aOff, int lda,
                              double[] B, int bOff, int ldb,
                              double[] C, int cOff, int ldc,
                              ArrayPool.OfDouble pool) {
        packed(m, n, k, alpha, A, aOff, lda, B, bOff, ldb, C, cOff, ldc, pool, true, false);
    }

}
