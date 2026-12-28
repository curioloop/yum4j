/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class Dnrm2Test {

    private static final double TOL = 1e-10;

    @Test
    void contiguousNormHandlesExtremeScalesAndVectorTail() {
        double[] x = new double[133];
        x[0] = x[132] = Double.NaN;
        assertEquals(0.0, BLAS.dnrm2(131, x, 1, 1));
        x[1] = Double.MIN_VALUE;
        assertEquals(Double.MIN_VALUE, BLAS.dnrm2(131, x, 1, 1));
        for (double scale : new double[]{1e-300, 1e-160, 1.0, 1e160, 1e300}) {
            x[1] = -3 * scale;
            x[131] = 4 * scale;
            assertEquals(5, BLAS.dnrm2(131, x, 1, 1) / scale, 1e-14);
        }
        x[3] = Double.POSITIVE_INFINITY;
        assertEquals(Double.POSITIVE_INFINITY, BLAS.dnrm2(131, x, 1, 1));
        x[44] = Double.NaN;
        assertTrue(Double.isNaN(BLAS.dnrm2(131, x, 1, 1)));
    }

    @Test
    void testBasic() {
        double[] x = {3, 4};
        double norm = Dnrm2.dnrm2(2, x, 0, 1);
        assertEquals(5.0, norm, TOL);
    }

    @Test
    void testZero() {
        double[] x = {0, 0, 0};
        double norm = Dnrm2.dnrm2(3, x, 0, 1);
        assertEquals(0.0, norm, TOL);
    }

    @Test
    void testSingleElement() {
        double[] x = {5};
        double norm = Dnrm2.dnrm2(1, x, 0, 1);
        assertEquals(5.0, norm, TOL);
    }

    @Test
    void testEmpty() {
        double norm = Dnrm2.dnrm2(0, new double[0], 0, 1);
        assertEquals(0.0, norm, TOL);
    }

    @Test
    void testNegative() {
        double[] x = {-3, -4};
        double norm = Dnrm2.dnrm2(2, x, 0, 1);
        assertEquals(5.0, norm, TOL);
    }
}
