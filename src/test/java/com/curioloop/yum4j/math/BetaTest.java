package com.curioloop.yum4j.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BetaTest {

    @Test
    void densityDoesNotUnderflowBeforeDivision() {
        double x = Double.MIN_VALUE;
        assertEquals(0.5, Beta.ibetaDerivative(1, 0.5, x));
        assertEquals(0.5 / Math.sqrt(x), Beta.ibetaDerivative(0.5, 1, x));
        assertEquals(1.5 * Math.sqrt(x), Beta.ibetaDerivative(1.5, 1, x));
        // Boost.Multiprecision MPFR, 65 decimal digits.
        assertEquals(6.404353148018359e-160, Beta.ibetaDerivative(1.5, 40, x), 3e-174);
        assertEquals(1.7678438019003812e-315, Beta.ibetaDerivative(200, 100.5, 0.01), Double.MIN_VALUE);
    }

    @Test
    void tailsKeepTheirSignificantDigitsAtBothEndpoints() {
        assertEquals(0.0005962745897174353, Beta.ibeta(0.01, 4.5, Double.MIN_VALUE), 3e-18);
        assertEquals(0.99999999329212075, Beta.ibeta(0.5, 0.5, Math.nextDown(1.0)), Math.ulp(1.0));
        assertEquals(0.99999999993633804, Beta.ibetac(0.5, 0.5, 1e-20), Math.ulp(1.0));
        assertEquals(Double.MIN_VALUE, Beta.beta(1, 0.5, Double.MIN_VALUE));
        assertEquals(8.8637179885892147e-312, Beta.beta(512.25, 0.5, 0.25), Double.MIN_VALUE);
        assertEquals(7.3749e-320, Beta.ibeta(2390.6371514797065, 12.477851190060049, 0.718313644019504),
                Double.MIN_VALUE);
    }

    @Test
    void inverseRetainsSmallCoordinateWhenOtherRoundsToOne() {
        assertEquals(1e-100, Beta.ibetacInvComplement(1, 1, 1e-100)._2());
        double tiny = 2.0949755601395278e-37;
        assertEquals(tiny, Beta.ibetaInv(2.75, 2.75, 1e-100), 4e-51);
        Double2 pair = Beta.ibetacInvComplement(2.75, 2.75, 1e-100);
        assertEquals(1, pair._1());
        assertEquals(tiny, pair._2(), 4e-51);
        assertEquals(1, Beta.ibetacInv(2.75, 4.5, 1e-100));
        assertEquals(0, Beta.ibetaInv(0.01, 40, 1e-6));
        assertEquals(0, Beta.ibetaInv(0.0001, 3.5, 0.8));
        assertEquals(3.98945607969096e-317, Beta.ibetaInv(0.0001, 10, 0.93), Double.MIN_VALUE);
        assertEquals(1.4357547668146625e-320, Beta.ibetaInv(0.5, 0.75, 1e-160), Double.MIN_VALUE);
        assertEquals(8.9657448189521804e-05, Beta.ibetaInv(100, 200, Double.MIN_VALUE), 3e-18);
        assertEquals(0.47676235990896104, Beta.ibetaInv(1000, 0.5, Double.MIN_VALUE), 2e-15);
        assertEquals(0.48015386358772605, Beta.ibetaInv(1000, 0.01, Double.MIN_VALUE), 2e-15);
        assertEquals(0.00044982285622155265, Beta.ibetaInv(100, 40, 1e-300), 1e-17);
        assertEquals(0.5, Beta.ibetaInv(0.01, 0.01, 0.5));
        assertEquals(0.50000000000000566, Beta.ibetaInv(0.01, 0.01, Math.nextUp(0.5)), Math.ulp(0.5));
        assertEquals(0.49999999999999439, Beta.ibetacInv(0.01, 0.01, Math.nextUp(0.5)), Math.ulp(0.5));
    }

    @Test
    void completeAndIncompleteClosedFormsMatch() {
        assertEquals(Math.PI, Beta.beta(0.5, 0.5), 1.0e-15);
        assertEquals(1.0 / 12.0, Beta.beta(2.0, 3.0), 1.0e-15);

        assertEquals(0.21875, Beta.beta(1.0, 2.0, 0.25), 1.0e-15);
        assertEquals(0.28125, Beta.betac(1.0, 2.0, 0.25), 1.0e-15);
        assertEquals(0.5, Beta.beta(1.0, 2.0, 0.25) + Beta.betac(1.0, 2.0, 0.25), 1.0e-15);

        assertEquals(0.26171875, Beta.ibeta(2.0, 3.0, 0.25), 1.0e-14);
        assertEquals(0.73828125, Beta.ibetac(2.0, 3.0, 0.25), 1.0e-14);
        assertEquals(1.6875, Beta.ibetaDerivative(2.0, 3.0, 0.25), 1.0e-13);
    }

    @Test
    void normalizedBoundarySemanticsMatchBoostSpecialCases() {
        assertEquals(1.0, Beta.ibeta(0.0, 2.0, 0.5), 0.0);
        assertEquals(0.0, Beta.ibetac(0.0, 2.0, 0.5), 0.0);
        assertEquals(0.0, Beta.ibeta(3.0, 0.0, 0.5), 0.0);
        assertEquals(1.0, Beta.ibetac(3.0, 0.0, 0.5), 0.0);

        assertThrows(IllegalArgumentException.class, () -> Beta.ibeta(0.0, 0.0, 0.5));
        assertThrows(IllegalArgumentException.class, () -> Beta.beta(0.0, 1.0));
        assertThrows(IllegalArgumentException.class, () -> Beta.beta(1.0, 1.0, -0.1));
        assertThrows(IllegalArgumentException.class, () -> Beta.ibetaInv(1.0, 1.0, -0.1));
    }

    @Test
    void inverseOnXRoundTrips() {
        assertInverseRoundTrip(0.5, 0.5, 0.1);
        assertInverseRoundTrip(2.0, 3.0, 0.25);
        assertInverseRoundTrip(2.0, 3.0, 0.75);
        assertInverseRoundTrip(5.0, 1.5, 0.3);
        assertInverseRoundTrip(0.75, 2.5, 0.2);
    }

    @Test
    void inverseOnXRoundTripsAcrossBoostBoundaryCases() {
        assertInverseRoundTripAtX(3.0, 0.5, 1.0e-4, 5.0e-8);
        assertInverseRoundTripAtX(8.0, 2.0, 0.43868454635, 5.0e-10);
        assertInverseRoundTripAtX(8.0, 2.0, 0.5097693167348519, 5.0e-10);
        assertInverseRoundTripAtX(0.6, 7.5, 1.0e-6, 5.0e-8);
        assertInverseRoundTripAtX(11.0, 0.7, 0.999999, 5.0e-8);
    }

    @Test
    void inverseOnParametersRoundTrips() {
        double x = 0.25;
        double p = Beta.ibeta(2.0, 3.0, x);
        double q = Beta.ibetac(2.0, 3.0, x);

        assertEquals(2.0, Beta.ibetaInva(3.0, x, p), 1.0e-8);
        assertEquals(2.0, Beta.ibetacInva(3.0, x, q), 1.0e-8);
        assertEquals(3.0, Beta.ibetaInvb(2.0, x, p), 1.0e-8);
        assertEquals(3.0, Beta.ibetacInvb(2.0, x, q), 1.0e-8);
    }

    @Test
    void inverseOnParametersRoundTripAcrossBoostBoundaryCases() {
        assertParameterRoundTrip(22.0, 4.5, 0.94, 5.0e-5);
        assertParameterRoundTrip(0.85, 22.0, 0.06, 5.0e-5);
        assertParameterRoundTrip(3.0, 0.5, 1.0e-4, 5.0e-4);
        assertParameterRoundTrip(8.6, 6.25, 0.63, 5.0e-6);
    }

    @Test
    void inverseOnXCompanionPairApisMatchScalarAndPartition() {
        assertInverseRoundTripWithComplementPair(0.75, 2.5, 0.2, 5.0e-13);
        assertInverseRoundTripWithComplementPair(8.0, 2.0, 0.43868454635, 5.0e-10);
        assertInverseRoundTripWithComplementPair(11.0, 0.7, 0.999999, 5.0e-8);

        double p = 0.3;
        assertEquals(Beta.ibetaInv(2.0, 3.0, p), Beta.ibetaInvComplement(2.0, 3.0, p)._1(), 0.0);
        double q = 0.7;
        assertEquals(Beta.ibetacInv(2.0, 3.0, q), Beta.ibetacInvComplement(2.0, 3.0, q)._1(), 0.0);
    }

    @Test
    void inverseOnXCompanionPairApisHonorBoundaries() {
        Double2 fromPZero = Beta.ibetaInvComplement(2.0, 3.0, 0.0);
        assertEquals(0.0, fromPZero._1(), 0.0);
        assertEquals(1.0, fromPZero._2(), 0.0);

        Double2 fromPOne = Beta.ibetaInvComplement(2.0, 3.0, 1.0);
        assertEquals(1.0, fromPOne._1(), 0.0);
        assertEquals(0.0, fromPOne._2(), 0.0);

        Double2 fromQZero = Beta.ibetacInvComplement(2.0, 3.0, 0.0);
        assertEquals(1.0, fromQZero._1(), 0.0);
        assertEquals(0.0, fromQZero._2(), 0.0);

        Double2 fromQOne = Beta.ibetacInvComplement(2.0, 3.0, 1.0);
        assertEquals(0.0, fromQOne._1(), 0.0);
        assertEquals(1.0, fromQOne._2(), 0.0);
    }

    private static void assertInverseRoundTrip(double a, double b, double probability) {
        double x = Beta.ibetaInv(a, b, probability);
        double q = 1.0 - probability;

        assertEquals(probability, Beta.ibeta(a, b, x), 1.0e-10);
        assertEquals(q, Beta.ibetac(a, b, x), 1.0e-10);

        double xc = Beta.ibetacInv(a, b, q);
        assertEquals(probability, Beta.ibeta(a, b, xc), 1.0e-10);
        assertEquals(q, Beta.ibetac(a, b, xc), 1.0e-10);
    }

    private static void assertInverseRoundTripAtX(double a, double b, double x, double tolerance) {
        double p = Beta.ibeta(a, b, x);
        double q = Beta.ibetac(a, b, x);

        assertEquals(x, Beta.ibetaInv(a, b, p), tolerance);
        assertEquals(x, Beta.ibetacInv(a, b, q), tolerance);
    }

    private static void assertParameterRoundTrip(double a, double b, double x, double tolerance) {
        double p = Beta.ibeta(a, b, x);
        double q = Beta.ibetac(a, b, x);

        assertEquals(a, Beta.ibetaInva(b, x, p), tolerance);
        assertEquals(a, Beta.ibetacInva(b, x, q), tolerance);
        assertEquals(b, Beta.ibetaInvb(a, x, p), tolerance);
        assertEquals(b, Beta.ibetacInvb(a, x, q), tolerance);
    }

    private static void assertInverseRoundTripWithComplementPair(double a, double b, double x, double tolerance) {
        double p = Beta.ibeta(a, b, x);
        double q = Beta.ibetac(a, b, x);

        Double2 fromP = Beta.ibetaInvComplement(a, b, p);
        assertEquals(x, fromP._1(), tolerance);
        assertEquals(1.0 - x, fromP._2(), tolerance);
        assertTrue(Math.abs((fromP._1() + fromP._2()) - 1.0) <= 2.0 * tolerance);

        Double2 fromQ = Beta.ibetacInvComplement(a, b, q);
        assertEquals(x, fromQ._1(), tolerance);
        assertEquals(1.0 - x, fromQ._2(), tolerance);
        assertTrue(Math.abs((fromQ._1() + fromQ._2()) - 1.0) <= 2.0 * tolerance);
    }
}