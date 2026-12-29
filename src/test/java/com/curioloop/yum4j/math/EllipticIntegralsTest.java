package com.curioloop.yum4j.math;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EllipticIntegralsTest {

    @Test
    void zeroModulusReducesFirstAndSecondKindsToElementaryIntegrals() {
        double phi = 1.1;
        assertEquals(0.5 * Math.PI, EllipticIntegrals.completeFirstKind(0.0), 1.0e-15);
        assertEquals(0.5 * Math.PI, EllipticIntegrals.completeSecondKind(0.0), 1.0e-15);
        assertEquals(phi, EllipticIntegrals.incompleteFirstKind(0.0, phi), 1.0e-13);
        assertEquals(phi, EllipticIntegrals.incompleteSecondKind(0.0, phi), 1.0e-13);
    }

    @Test
    void thirdKindReducesToFirstKindWhenCharacteristicIsZero() {
        double k = 0.65;
        double phi = 1.0;
        assertClose(EllipticIntegrals.completeFirstKind(k), EllipticIntegrals.completeThirdKind(k, 0.0), 1.0e-13);
        assertClose(EllipticIntegrals.incompleteFirstKind(k, phi), EllipticIntegrals.incompleteThirdKind(k, 0.0, phi), 1.0e-13);
    }

    @Test
    void completeValuesMatchHalfPiIncompleteValues() {
        double k = 0.55;
        double nu = 0.25;
        assertClose(EllipticIntegrals.completeFirstKind(k), EllipticIntegrals.incompleteFirstKind(k, 0.5 * Math.PI), 1.0e-13);
        assertClose(EllipticIntegrals.completeSecondKind(k), EllipticIntegrals.incompleteSecondKind(k, 0.5 * Math.PI), 1.0e-13);
        assertClose(EllipticIntegrals.completeThirdKind(k, nu), EllipticIntegrals.incompleteThirdKind(k, nu, 0.5 * Math.PI), 1.0e-13);
    }

    @Test
    void incompleteSurfacePreservesOddSymmetryAndPiShift() {
        double k = 0.7;
        double nu = -0.2;
        double phi = 0.8;

        assertClose(-EllipticIntegrals.incompleteFirstKind(k, phi), EllipticIntegrals.incompleteFirstKind(k, -phi), 1.0e-13);
        assertClose(-EllipticIntegrals.incompleteSecondKind(k, phi), EllipticIntegrals.incompleteSecondKind(k, -phi), 1.0e-13);
        assertClose(-EllipticIntegrals.incompleteThirdKind(k, nu, phi), EllipticIntegrals.incompleteThirdKind(k, nu, -phi), 1.0e-13);

        assertClose(
            2.0 * EllipticIntegrals.completeFirstKind(k) + EllipticIntegrals.incompleteFirstKind(k, phi),
            EllipticIntegrals.incompleteFirstKind(k, phi + Math.PI),
            1.0e-13
        );
        assertClose(
            2.0 * EllipticIntegrals.completeSecondKind(k) + EllipticIntegrals.incompleteSecondKind(k, phi),
            EllipticIntegrals.incompleteSecondKind(k, phi + Math.PI),
            1.0e-13
        );
        assertClose(
            2.0 * EllipticIntegrals.completeThirdKind(k, nu) + EllipticIntegrals.incompleteThirdKind(k, nu, phi),
            EllipticIntegrals.incompleteThirdKind(k, nu, phi + Math.PI),
            1.0e-13
        );
    }

    @Test
    void nearlySingularEndpointsKeepTheComplementaryTerms() {
        double k = Math.nextDown(1.0);
        double phi = 0.5 * Math.PI - 1e-9;
        assertClose(19.408121055678468, EllipticIntegrals.completeFirstKind(k), 5e-15);
        assertClose(1.000000000000002, EllipticIntegrals.completeSecondKind(k), 5e-15);
        assertClose(7074237752028448.0, EllipticIntegrals.completeThirdKind(k, k), 5e-15);
        assertClose(19.34106245213557, EllipticIntegrals.incompleteFirstKind(k, phi), 5e-15);
        assertClose(1.000000000000002, EllipticIntegrals.incompleteSecondKind(k, phi), 5e-15);
        assertClose(6472030212460048.0, EllipticIntegrals.incompleteThirdKind(k, k, phi), 5e-15);
    }

    @Test
    void thirdKindAcceptsOnlyAmplitudesBeforeTheFirstPole() {
        double phi = Math.nextDown(0.5 * Math.PI);
        assertClose(Math.tan(phi), EllipticIntegrals.incompleteThirdKind(0.0, 1.0, phi), 5e-15);
        assertClose(1.203288130042039, EllipticIntegrals.incompleteThirdKind(0.65, 1.25, 0.8), 5e-15);
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.incompleteThirdKind(0.5, 1.0, Math.PI / 2));
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.incompleteThirdKind(0.5, 1.25, -Math.PI));
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.incompleteThirdKind(0.5, Double.NaN, 0.0));
    }

    @Test
    void largeNegativeCharacteristicAvoidsSubtractiveCancellation() {
        assertClose(0.4551155504111888, EllipticIntegrals.completeThirdKind(0.75, -13.0), 5e-15);
        assertClose(0.36289646286045274, EllipticIntegrals.incompleteThirdKind(0.75, -13.0, 0.8), 5e-15);
        for (double a : new double[] {1e16, Double.MAX_VALUE}) {
            double expected = Math.PI / (2.0 * Math.sqrt(1.0 + a));
            assertEquals(expected, EllipticIntegrals.completeThirdKind(0.0, -a), 5e-15 * expected);
        }
    }

    @Test
    void periodicReductionKeepsTheResidualOfRoundedPiMultiples() {
        double k = Math.nextDown(1.0);
        assertClose(19.408121051569237, EllipticIntegrals.incompleteFirstKind(k, Math.PI / 2), 5e-15);
        assertClose(21222713145047315.0, EllipticIntegrals.incompleteThirdKind(k, k, 1.5 * Math.PI), 5e-15);
        assertEquals(1.5789617649914753e-18, EllipticIntegrals.incompleteThirdKind(k, -1e36, Math.PI), 1e-32);
        assertEquals(4.7092797748218784e-18,
            EllipticIntegrals.incompleteThirdKind(k, -1e36, Math.nextUp(Math.PI)), 3e-32);
    }

    @Test
    void thirdKindDistinguishesAdjacentInputsAtThePole() {
        double k = Math.nextDown(1.0);
        double phi = Math.PI / 4;
        assertClose(26.49649322499047, EllipticIntegrals.incompleteThirdKind(k, 2.0, phi), 5e-15);
        assertThrows(IllegalArgumentException.class,
            () -> EllipticIntegrals.incompleteThirdKind(k, 2.0, Math.nextUp(phi)));
    }

    @Test
    void transformedCharacteristicRemainsRepresentableAtExtremeScale() {
        double k = Math.nextDown(1.0);
        assertEquals(1.1715534224554049e-154, EllipticIntegrals.completeThirdKind(k, -Double.MAX_VALUE), 6e-169);
        assertEquals(6.936008867596672e-155,
            EllipticIntegrals.incompleteThirdKind(k, -Double.MAX_VALUE, 1e-154), 4e-169);
        assertEquals(-Double.MIN_VALUE, EllipticIntegrals.incompleteThirdKind(k, -2.0, -Double.MIN_VALUE));
    }

    @Test
    void invalidInputsAreRejected() {
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.completeFirstKind(1.0));
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.incompleteFirstKind(0.5, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.completeThirdKind(0.5, 1.0));
        assertThrows(IllegalArgumentException.class, () -> EllipticIntegrals.incompleteThirdKind(0.5, 1.25, 1.2));
    }

    @Test
    void resultsRemainFiniteAcrossRepresentativeInteriorPoints() {
        assertTrue(Double.isFinite(EllipticIntegrals.completeFirstKind(0.8)));
        assertTrue(Double.isFinite(EllipticIntegrals.completeSecondKind(0.8)));
        assertTrue(Double.isFinite(EllipticIntegrals.completeThirdKind(0.8, -0.3)));
        assertTrue(Double.isFinite(EllipticIntegrals.incompleteThirdKind(0.8, 0.6, 0.7)));
    }

    private static void assertClose(double expected, double actual, double tolerance) {
        double scale = Math.max(1.0, Math.abs(expected));
        double error = Math.abs(actual - expected);
        assertTrue(error <= tolerance * scale,
            "mismatch: expected=" + expected + ", actual=" + actual + ", error=" + error);
    }
}