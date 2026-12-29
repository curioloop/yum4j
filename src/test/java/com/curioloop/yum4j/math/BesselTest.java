package com.curioloop.yum4j.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BesselTest {

    @Test
    void smallArgumentSeriesRetainsSubnormalOrderDependence() {
        // Boost.Multiprecision, 50 decimal digits.
        assertEquals(2.9324965293607127e-309, Bessel.i(170.75, Math.nextUp(2.0)), 4 * Double.MIN_VALUE);
        assertEquals(7.043495969366197e-303, Bessel.i(650, Math.nextDown(162.5)), 4e-316);
        assertEquals(5.000000000000405e-310, Bessel.i(Math.nextDown(1.0), 1e-309), Double.MIN_VALUE);
    }

    @Test
    void zeroBoundarySemanticsMatchTheRealSurface() {
        assertClose(1.0, Bessel.i(0.0, 0.0), 0.0);
        assertClose(1.0, Bessel.iExponentiallyWeighted(0.0, 0.0), 0.0);
        assertClose(0.0, Bessel.i(2.0, 0.0), 0.0);
        assertClose(0.0, Bessel.iExponentiallyWeighted(2.0, 0.0), 0.0);
        assertTrue(Double.isInfinite(Bessel.k(0.0, 0.0)));
        assertTrue(Double.isInfinite(Bessel.kExponentiallyWeighted(0.0, 0.0)));
    }

    @Test
    void halfIntegerClosedFormsHoldOnTheRealSurface() {
        double x = 2.0;
        assertClose(Math.sqrt(2.0 / (Math.PI * x)) * Math.sin(x), Bessel.j(0.5, x), 5.0e-13);
        assertClose(-Math.sqrt(2.0 / (Math.PI * x)) * Math.cos(x), Bessel.y(0.5, x), 5.0e-13);
        assertClose(Math.sqrt(2.0 / (Math.PI * x)) * Math.sinh(x), Bessel.i(0.5, x), 5.0e-13);
        assertClose(Math.sqrt(Math.PI / (2.0 * x)) * Math.exp(-x), Bessel.k(0.5, x), 5.0e-13);
    }

    @Test
    void weightedVariantsMatchTheDeclaredExponentialWeight() {
        double nu = 0.75;
        double x = 2.0;
        assertClose(Math.exp(-x) * Bessel.i(nu, x), Bessel.iExponentiallyWeighted(nu, x), 5.0e-13);
        assertClose(Math.exp(-x) * Bessel.k(nu, x), Bessel.kExponentiallyWeighted(nu, x), 5.0e-13);
    }

    @Test
    void integerOrdersReflectOnNegativeArgumentsForJAndI() {
        assertClose(Bessel.j(2.0, 3.0), Bessel.j(2.0, -3.0), 5.0e-13);
        assertClose(-Bessel.j(1.0, 3.0), Bessel.j(1.0, -3.0), 5.0e-13);
        assertClose(Bessel.i(2.0, 3.0), Bessel.i(2.0, -3.0), 5.0e-13);
        assertClose(-Bessel.i(1.0, 3.0), Bessel.i(1.0, -3.0), 5.0e-13);
    }

    @Test
    void integerOrderKEvennessRemainsFinite() {
        assertTrue(Double.isFinite(Bessel.k(0.0, 2.0)));
        assertTrue(Double.isFinite(Bessel.k(1.0, 2.0)));
        assertClose(Bessel.k(1.0, 2.0), Bessel.k(-1.0, 2.0), 0.0);
    }

    @Test
    void unsupportedDomainsAreRejected() {
        assertThrows(IllegalArgumentException.class, () -> Bessel.j(0.75, -1.0));
        assertThrows(IllegalArgumentException.class, () -> Bessel.i(0.75, -1.0));
        assertThrows(IllegalArgumentException.class, () -> Bessel.y(0.75, 0.0));
        assertThrows(IllegalArgumentException.class, () -> Bessel.k(0.75, 0.0));
        assertTrue(Double.isInfinite(Bessel.k(0.0, 0.0)));
    }

    @Test
    void cylindricalDerivativesFollowRecurrenceRelations() {
        double nu = 1.25;
        double x = 2.5;
        assertClose(0.5 * (Bessel.j(nu - 1.0, x) - Bessel.j(nu + 1.0, x)), Bessel.jPrime(nu, x), 5.0e-13);
        assertClose(0.5 * (Bessel.y(nu - 1.0, x) - Bessel.y(nu + 1.0, x)), Bessel.yPrime(nu, x), 5.0e-13);
        assertClose(0.5 * (Bessel.i(nu - 1.0, x) + Bessel.i(nu + 1.0, x)), Bessel.iPrime(nu, x), 5.0e-13);
        assertClose(-0.5 * (Bessel.k(nu - 1.0, x) + Bessel.k(nu + 1.0, x)), Bessel.kPrime(nu, x), 5.0e-13);
    }

    @Test
    void modifiedDerivativesMatchAdjacentOrdersAcrossTemmeAndCf2() {
        for (double nu : new double[]{0.125, 0.5, 0.75, 4.375, 12.0}) {
            for (double x : new double[]{0.25, 2.0, Math.nextUp(2.0), 20.0}) {
                double ip = 0.5 * (Bessel.i(nu - 1.0, x) + Bessel.i(nu + 1.0, x));
                double kp = -0.5 * (Bessel.k(nu - 1.0, x) + Bessel.k(nu + 1.0, x));
                assertEquals(ip, Bessel.iPrime(nu, x), 5e-14 * Math.abs(ip));
                assertEquals(kp, Bessel.kPrime(nu, x), 5e-14 * Math.abs(kp));
                assertEquals(kp, Bessel.kPrime(-nu, x), 5e-14 * Math.abs(kp));
            }
        }
    }

    @Test
    void kPrimeRemainsFiniteWhenTheNextOrderOverflows() {
        // K'1(x) ~ -1/x², but K2(x) ~ 2/x² exceeds the double range here.
        assertEquals(-1e308, Bessel.kPrime(1.0, 1e-154), 2e292);
        assertEquals(-1.5853309190424044e308, Bessel.kPrime(0.5, 2.5e-206), 5e294);
        assertEquals(Double.NEGATIVE_INFINITY, Bessel.kPrime(0.5, 2e-206));
        assertEquals(-5.730380799916235e-310, Bessel.kPrime(0.125, 709), 2 * Double.MIN_VALUE);
    }

    @Test
    void modifiedFunctionsRecoverAfterTheLowOrderSeedsWouldUnderflow() {
        // Boost.Multiprecision cpp_bin_float_50 at the exact binary64 inputs.
        assertEquals(6.364820070777238e295, Bessel.i(300, 745), 2e282);
        assertEquals(9.781278430747562e-300, Bessel.k(300, 745), 3e-313);
        assertEquals(6.857809205857477e295, Bessel.iPrime(-300, 745), 2e282);
        assertEquals(-1.0550187735916198e-299, Bessel.kPrime(300, 745), 4e-313);
        assertEquals(0.004076791850025899, Bessel.iPrime(10000.5, 6627.5), 1e-15);
        assertEquals(-0.03349911422458927, Bessel.kPrime(-10000.5, 6627.5), 1e-14);
    }

    @Test
    void modifiedDerivativesPreserveOrderBitsAndSignsNearCancellation() {
        assertEquals(9.999999992883834e296, Bessel.iPrime(1e-12, 1e-309), 2e283);
        assertEquals(-0.13986588220715578, Bessel.kPrime(1e-4, 2), 5e-15);
        assertEquals(0.003931737013679143, Bessel.iPrime(Math.nextDown(-3.0), 0.25), 1e-16);
        assertEquals(-1.280281383711157e-16, Bessel.iPrime(-0.5, 0.7717023192091041), 2e-31);
        assertEquals(5.993052991091903e-17, Bessel.iPrime(-0.5, 0.7717023192091043), 1e-31);
    }

    @Test
    void sphericalBesselClosedFormsHold() {
        double x = 2.0;
        assertClose(Math.sin(x) / x, Bessel.sphBessel(0, x), 5.0e-13);
        assertClose(Math.sin(x) / (x * x) - Math.cos(x) / x, Bessel.sphBessel(1, x), 5.0e-13);
        assertClose(-Math.cos(x) / x, Bessel.sphNeumann(0, x), 5.0e-13);
        assertClose(-Math.cos(x) / (x * x) - Math.sin(x) / x, Bessel.sphNeumann(1, x), 5.0e-13);
    }

    @Test
    void sphericalDerivativesFollowRecurrenceRelations() {
        int order = 2;
        double x = 3.0;
        assertClose((order / x) * Bessel.sphBessel(order, x) - Bessel.sphBessel(order + 1, x),
            Bessel.sphBesselPrime(order, x), 5.0e-13);
        assertClose((order / x) * Bessel.sphNeumann(order, x) - Bessel.sphNeumann(order + 1, x),
            Bessel.sphNeumannPrime(order, x), 5.0e-13);
    }

    @Test
    void halfIntegerZerosMatchClosedForms() {
        assertClose(Math.PI, Bessel.jZero(0.5, 1), 5.0e-13);
        assertClose(2.0 * Math.PI, Bessel.jZero(0.5, 2), 5.0e-13);
        assertClose(Math.PI / 2.0, Bessel.yZero(0.5, 1), 5.0e-13);
        assertClose(3.0 * Math.PI / 2.0, Bessel.yZero(0.5, 2), 5.0e-13);
        assertClose(0.0, Bessel.jZero(1.0, 0), 0.0);
        assertClose(0.0, Bessel.yZero(-0.5, 0), 0.0);
    }

    @Test
    void cylindricalZerosAreStrictlyIncreasingAndRooted() {
        double nu = 0.75;
        double j1 = Bessel.jZero(nu, 1);
        double j2 = Bessel.jZero(nu, 2);
        double y1 = Bessel.yZero(nu, 1);
        double y2 = Bessel.yZero(nu, 2);

        assertTrue(j1 > 0.0 && j2 > j1);
        assertTrue(y1 > 0.0 && y2 > y1);
        assertTrue(Math.abs(Bessel.j(nu, j1)) <= 1.0e-10);
        assertTrue(Math.abs(Bessel.j(nu, j2)) <= 1.0e-10);
        assertTrue(Math.abs(Bessel.y(nu, y1)) <= 1.0e-10);
        assertTrue(Math.abs(Bessel.y(nu, y2)) <= 1.0e-10);
    }

    private static void assertClose(double expected, double actual, double tolerance) {
        double scale = Math.max(1.0, Math.abs(expected));
        double error = Math.abs(actual - expected);
        assertTrue(error <= tolerance * scale,
            "mismatch: expected=" + expected + ", actual=" + actual + ", error=" + error);
    }
}