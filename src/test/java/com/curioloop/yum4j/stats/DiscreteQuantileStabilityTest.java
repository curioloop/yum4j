package com.curioloop.yum4j.stats;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DiscreteQuantileStabilityTest {

    @Test
    void smallTailsBracketTheFirstQualifyingCount() {
        for (DiscreteDistribution d : new DiscreteDistribution[]{
            new GeometricDistribution(1e-16),
            new NegativeBinomialDistribution(80, 0.3),
            new PoissonDistribution(120),
            new BinomialDistribution(400, 0.4),
            new HypergeometricDistribution(1000, 1000, 2000),
            new HypergeometricDistribution(100, 100, 10000),
            new CategoricalDistribution(new double[]{1e-30, 1, 1e-30}),
            new DiscreteUniformDistribution(-100, 200)
        }) {
            for (double p : new double[]{1e-15, 1e-20, 1e-60}) {
                double x = d.quantile(p);
                assertTrue(d.cdf(x) >= p && d.cdf(x - 1) < p, () -> d + " lower " + p + " at " + x);
                double y = d.quantileUpperTail(p);
                double previous = Math.min(y - 1, Math.nextDown(y));
                assertTrue(d.ccdf(y) <= p && d.ccdf(previous) > p, () -> d + " upper " + p + " at " + y);
            }
        }
    }

    @Test
    void hypergeometricTiesDoNotAbsorbAdjacentProbabilities() {
        HypergeometricDistribution d = new HypergeometricDistribution(5, 20, 100);
        // (C(20,4) C(80,1) + C(20,5)) / C(100,5)
        double q = 403104.0 / 75287520.0;
        assertEquals(q, d.ccdf(3));
        assertEquals(3, d.quantileUpperTail(q));
        assertEquals(4, d.quantileUpperTail(Math.nextDown(q)));
        HypergeometricDistribution reflected = new HypergeometricDistribution(5, 80, 100);
        assertEquals(q, reflected.cdf(1));
        assertEquals(1, reflected.quantile(q));
        assertEquals(2, reflected.quantile(Math.nextUp(q)));
    }

    @Test
    void geometricUpperTailPreservesExactBinaryJumps() {
        GeometricDistribution d = new GeometricDistribution(0.5);
        assertEquals(2, d.quantileUpperTail(0.125));
        assertEquals(3, d.quantileUpperTail(Math.nextDown(0.125)));
        assertEquals(99, d.quantileUpperTail(0x1p-100));
    }

    @Test
    void nearUnitProbabilityIsCheckedAgainstTheSmallTail() {
        GeometricDistribution d = new GeometricDistribution(0.1);
        double p = Math.nextDown(1.0);
        double x = d.quantile(p);
        assertTrue(d.ccdf(x) <= 1 - p && d.ccdf(x - 1) > 1 - p);
    }

    @Test
    void exactTiesAndAdjacentProbabilitiesRespectZeroMassGaps() {
        CategoricalDistribution d = new CategoricalDistribution(new double[]{0, 1e-20, 0, 1, 0, 1e-20, 0});
        assertEquals(1, d.quantile(0));
        assertEquals(1, d.quantileUpperTail(1));
        assertEquals(6, d.quantileUpperTail(0));
        assertEquals(1, d.quantile(1e-20));
        assertEquals(3, d.quantile(Math.nextUp(1e-20)));
        assertEquals(3, d.quantileUpperTail(1e-20));
        assertEquals(5, d.quantileUpperTail(Math.nextDown(1e-20)));
    }

    @Test
    void uniformTiesAvoidMultiplicationAndSubtractionRounding() {
        DiscreteUniformDistribution d = new DiscreteUniformDistribution(-50, 50);
        assertEquals(-44, d.quantile(0.07));
        assertEquals(42, d.quantileUpperTail(0.07));
        assertEquals(43, d.quantileUpperTail(Math.nextDown(0.07)));
        assertEquals(0.07, d.ccdf(42));
    }

    @Test
    void wideSupportAndExtremeWeightsKeepFiniteProbabilities() {
        var uniform = new DiscreteUniformDistribution(Long.MIN_VALUE, Long.MAX_VALUE);
        assertEquals(0x1p-64, uniform.pdf(0));
        assertEquals(-1.0, uniform.mean());
        assertEquals(0.5, uniform.ccdf(0));
        assertThrows(ArithmeticException.class, uniform::span);
        for (double v : new double[]{Double.MAX_VALUE, Double.MIN_VALUE}) {
            var d = new CategoricalDistribution(new double[]{v, v});
            assertEquals(0.5, d.cdf(0));
            assertEquals(0.5, d.ccdf(0));
        }
    }

    @Test
    void geometricQuantilesAreNotLimitedToLongCounts() {
        var d = new GeometricDistribution(1e-25);
        assertEquals(-Math.log(1e-20) / 1e-25, d.quantileUpperTail(1e-20), 1e12);
        assertEquals(Math.log(Double.MIN_VALUE), d.logCcdf(d.quantileUpperTail(Double.MIN_VALUE)), 3e-13);
    }

    @Test
    void poissonCanonicalConstructorEnforcesItsCachedLogarithm() {
        assertEquals(new PoissonDistribution(3), new PoissonDistribution(3, Math.log(3)));
        assertThrows(IllegalArgumentException.class, () -> new PoissonDistribution(3, 1));
        assertThrows(IllegalArgumentException.class, () -> new PoissonDistribution(3, Double.NaN));
        for (double lambda : new double[]{0, -1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> new PoissonDistribution(lambda, Math.log(lambda)));
        }
    }
}
