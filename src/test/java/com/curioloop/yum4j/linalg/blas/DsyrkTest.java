/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DsyrkTest {

    @Test
    void rankUpdatesMatchScalarReferenceAcrossSplitAndUnrolledTails() {
        var random = new java.util.Random(73);
        int n = 13, k = 69, ldc = n + 5;
        for (var trans : new BLAS.Trans[]{BLAS.Trans.NoTrans, BLAS.Trans.Trans}) {
            boolean normal = trans == BLAS.Trans.NoTrans;
            int rows = normal ? n : k, lda = (normal ? k : n) + 3, ldb = lda + 1;
            double[] a = random.doubles(rows * lda, -1, 1).toArray();
            double[] b = random.doubles(rows * ldb, -1, 1).toArray();
            for (var uplo : new BLAS.Uplo[]{BLAS.Uplo.Upper, BLAS.Uplo.Lower}) {
                double[] c = random.doubles(n * ldc, -1, 1).toArray();
                double[] d = c.clone(), expectedC = c.clone(), expectedD = c.clone();
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        if (uplo == BLAS.Uplo.Upper ? j < i : j > i) continue;
                        double s = 0, t = 0;
                        for (int p = 0; p < k; p++) {
                            double ai = a[1 + (normal ? i * lda + p : p * lda + i)];
                            double aj = a[1 + (normal ? j * lda + p : p * lda + j)];
                            double bi = b[2 + (normal ? i * ldb + p : p * ldb + i)];
                            double bj = b[2 + (normal ? j * ldb + p : p * ldb + j)];
                            s += ai * aj;
                            t += ai * bj + bi * aj;
                        }
                        int pos = 3 + i * ldc + j;
                        expectedC[pos] = 0.5 * c[pos] - 0.75 * s;
                        expectedD[pos] = 0.5 * d[pos] - 0.75 * t;
                    }
                }
                BLAS.dsyrk(uplo, trans, n, k, -0.75, a, 1, lda, 0.5, c, 3, ldc);
                BLAS.dsyr2k(uplo, trans, n, k, -0.75, a, 1, lda, b, 2, ldb, 0.5, d, 3, ldc);
                assertArrayEquals(expectedC, c, TOL);
                assertArrayEquals(expectedD, d, TOL);
            }
        }
    }

    private static final double TOL = 1e-10;

    @Test
    void testUpper() {
        double[] A = {
            1, 2, 3,
            0, 4, 5,
            0, 0, 6
        };
        double[] C = new double[9];

        Dsyrk.dsyrk(BLAS.Uplo.Upper, BLAS.Trans.NoTrans, 3, 3, 1.0, A, 0, 3, 0.0, C, 0, 3);

        assertTrue(Double.isFinite(C[0]));
    }

    @Test
    void testLower() {
        double[] A = {
            1, 0, 0,
            2, 4, 0,
            3, 5, 6
        };
        double[] C = new double[9];

        Dsyrk.dsyrk(BLAS.Uplo.Lower, BLAS.Trans.NoTrans, 3, 3, 1.0, A, 0, 3, 0.0, C, 0, 3);

        assertTrue(Double.isFinite(C[0]));
    }

    @Test
    void testEmpty() {
        Dsyrk.dsyrk(BLAS.Uplo.Upper, BLAS.Trans.NoTrans, 0, 0, 1.0, new double[0], 0, 0, 0.0, new double[0], 0, 0);
    }
}
