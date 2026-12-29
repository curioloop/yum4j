package com.curioloop.yum4j.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SpecialFunctionBatchTest {
    @Test
    void splitSquarePreservesTailAccuracy() {
        // Boost.Math with MPFR (65 decimal digits), rounded to binary64.
        double cdf = 1.4923074106924484e-269;
        double ratio = 1.2625309555498194e-45;
        assertEquals(cdf, Normal.cdf(-35.05761894373087), cdf * 1.2e-13);
        assertEquals(ratio, Beta.ibeta(10000, 0.5, 0.99), ratio * 2.5e-14);
        assertEquals(704.5445693691662, Gamma.gammaQInv(0.5, Double.MIN_NORMAL));
    }

    @Test
    void betaPreservesOrientationAndEndpointsInPlace() {
        double[] xs = {0, 1e-12, 0.03, 0.31, 0.5, 0.71, 0.98, Math.nextDown(1.0), 1};
        for (double a : new double[]{0, 0.5, 1, 3.5, 40, 145.5}) {
            for (double b : new double[]{0.5, 1, 20, 51.25}) {
                double[] result = xs.clone();
                Beta.ibeta(a, b, result, result);
                for (int i = 0; i < xs.length; i++) assertEquals(Beta.ibeta(a, b, xs[i]), result[i]);
            }
        }
    }

    @Test
    void gammaPreservesSeriesFractionAndTemmeRoutes() {
        double[] xs = {0, 1e-20, 0.01, 0.75, 2, 8, 99, 175, 240, 1200, Double.POSITIVE_INFINITY};
        for (double shape : new double[]{0.25, 2, 3.5, 6.25, 100.5, 224}) {
            double[] result = xs.clone();
            Gamma.gammaP(shape, result, result);
            for (int i = 0; i < xs.length; i++) assertEquals(Gamma.gammaP(shape, xs[i]), result[i]);
        }
    }

    @Test
    void normalSupportsAliasingAndRejectsInvalidInput() {
        double[] x = {-9, -1, 0, 1, 6, Double.NaN, Double.POSITIVE_INFINITY};
        double[] out = new double[x.length + 1];
        Normal.cdf(x, out);
        for (int i = 0; i < x.length; i++) assertEquals(Normal.cdf(x[i]), out[i]);
        double[] p = {1e-100, 0.1, 0.5, 0.9, Math.nextDown(1.0)};
        double[] inverse = p.clone();
        Normal.inv(inverse, inverse);
        for (int i = 0; i < p.length; i++) assertEquals(Normal.inv(p[i]), inverse[i]);
        assertThrows(IllegalArgumentException.class, () -> Normal.cdf(x, new double[1]));
        assertThrows(ArithmeticException.class, () -> Normal.inv(new double[]{1}, out));
        assertThrows(IllegalArgumentException.class, () -> Gamma.gammaP(1, new double[]{-1}, out));
        assertThrows(IllegalArgumentException.class, () -> Beta.ibeta(0, 0, p, out));
    }
}
