package com.curioloop.yum4j.linalg.blas;

import org.junit.jupiter.api.Test;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class DsymmTest {
    @Test
    void leftProductReadsOnlyStoredTriangleAcrossPanelBoundaries() {
        int m = 139, n = 133, lda = m + 3, ldb = n + 4, ldc = n + 5;
        var random = new Random(42);
        double[] a = random.doubles(m * lda, -1, 1).toArray();
        double[] b = random.doubles(m * ldb, -1, 1).toArray();
        for (var uplo : new BLAS.Uplo[]{BLAS.Uplo.Upper, BLAS.Uplo.Lower}) {
            double[] stored = a.clone(), full = a.clone();
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < m; j++) {
                    if (uplo == BLAS.Uplo.Upper ? i > j : i < j) {
                        stored[1 + i * lda + j] = Double.NaN;
                        full[1 + i * lda + j] = a[1 + j * lda + i];
                    }
                }
            }
            double[] c = random.doubles(m * ldc, -1, 1).toArray();
            double[] expected = c.clone();
            BlasTestSupport.scalarDgemm(BLAS.Trans.NoTrans, BLAS.Trans.NoTrans, m, n, m,
                    -0.75, full, 1, lda, b, 2, ldb, 0.5, expected, 3, ldc);
            BLAS.dsymm(BLAS.Side.Left, uplo, m, n, -0.75, stored, 1, lda, b, 2, ldb, 0.5, c, 3, ldc);
            assertArrayEquals(expected, c, 1e-11);
        }
    }
}
