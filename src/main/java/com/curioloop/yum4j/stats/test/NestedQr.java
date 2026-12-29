package com.curioloop.yum4j.stats.test;

import com.curioloop.yum4j.linalg.blas.BLAS;

/** Unpivoted QR of [X | y] preserves every leading-column regression. */
record NestedQr(double[] r, int rows, int columns) {

    /** Consumes the augmented matrix. A null result requests the original PINV fit. */
    static NestedQr factor(double[] augmented, int rows, int columns) {
        if (rows <= columns) return null;
        int stride = columns + 1;
        double[] work = new double[3 * columns];
        BLAS.dgeqr2(rows, stride, augmented, 0, stride, new double[stride], 0, work, 0);
        for (int j = 0; j < stride; j++) {
            double diagonal = augmented[j * stride + j];
            if (diagonal == 0 || !Double.isFinite(diagonal)) return null;
        }
        double rcond = BLAS.dtrcon(BLAS.Norm.One, BLAS.Uplo.Upper, BLAS.Diag.NonUnit,
                columns, augmented, stride, work, new int[columns]);
        if (!(rcond > Math.sqrt(Math.ulp(1.0)))) return null;

        NestedQr qr = new NestedQr(augmented, rows, columns);
        double ssr = qr.ssr(columns);
        if (!Double.isFinite(ssr) || !(ssr > Math.ulp(1.0) * qr.ssr(0))) return null;
        return qr;
    }

    double projection(int index) {
        return r[index * (columns + 1) + columns];
    }

    // The final diagonal stores the full-model residual norm. Omitting a
    // suffix of X adds the squared response projections on that suffix.
    double ssr(int prefix) {
        double sum = 0;
        for (int i = columns; i >= prefix; i--) {
            double z = projection(i);
            sum = Math.fma(z, z, sum);
        }
        return sum;
    }

    static double logLike(int rows, double ssr) {
        double half = rows / 2.0;
        return -half * Math.log(ssr) - half * (1.0 + Math.log(Math.PI / half));
    }
}
