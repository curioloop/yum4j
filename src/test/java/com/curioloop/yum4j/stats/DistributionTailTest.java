package com.curioloop.yum4j.stats;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DistributionTailTest {
    @Test
    void normalHazardSurvivesSimultaneousDensityAndTailUnderflow() {
        var normal = new NormalDistribution();
        assertEquals(40.02496884720726, Distributions.hazard(normal, 40), 2e-14);
        assertEquals(1e20, Distributions.hazard(normal, 1e20), 4e4);
        assertEquals(804.6084420137538, Distributions.chf(normal, 40), 2e-13);
        assertEquals(normal.logCdf(-40), Distributions.logCdf(Distributions.complement(normal, 40)));
        assertEquals(-normal.ccdf(10), normal.logCdf(10), 1e-37);
        assertEquals(Double.NEGATIVE_INFINITY, normal.logCdf(Double.NEGATIVE_INFINITY));
    }

    @Test
    void analyticLogTailsDoNotRequireRepresentableProbabilities() {
        assertEquals(-1000, new ExponentialDistribution(2).logCcdf(500));
        assertEquals(-1000, new LogisticDistribution().logCdf(-1000));
        assertEquals(-1000, new LogisticDistribution().logCcdf(1000));
        assertEquals(-1000, new GammaDistribution(1).logCcdf(1000), 1e-12);
        assertEquals(-1000, new ChiSquareDistribution(2).logCcdf(2000), 1e-12);
        assertEquals(Math.log(1001) - 1000, new GammaDistribution(2).logCcdf(1000), 1e-12);
        assertEquals(2000 * Math.log(0.5), new BetaDistribution(2000, 1).logCdf(0.5), 1e-11);
        assertEquals(2000 * Math.log(0.5), new BetaDistribution(1, 2000).logCcdf(0.5), 1e-11);
        assertEquals(-1000 * Math.log1p(1000), new FisherFDistribution(2, 2000).logCcdf(1e6), 2e-11);
        assertEquals(2, Distributions.hazard(new ExponentialDistribution(2), 500), 1e-12);
        assertEquals(0.5, new WeibullDistribution(0.5, 1e-300).hazard(1e300), 1e-13);
        assertEquals(0.5, new WeibullDistribution(0.5, 1e300).hazard(1e-300), 1e-13);
        assertEquals(-1000, new PoissonDistribution(1000).logCdf(0), 1e-12);
        assertEquals(2000 * Math.log(0.5), new BinomialDistribution(2000, 0.5).logCdf(0), 1e-11);
        assertEquals(2000 * Math.log(0.5), new NegativeBinomialDistribution(1, 0.5).logCcdf(1999), 1e-11);
    }

    @Test
    void rejectInvalidParametersBeforeEvaluation() {
        assertThrows(IllegalArgumentException.class, () -> new NormalDistribution(Double.NaN, 1));
        assertThrows(IllegalArgumentException.class, () -> new NormalDistribution(1, Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> new GammaDistribution(Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> new BetaDistribution(1, Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> new FisherFDistribution(Double.POSITIVE_INFINITY, 2));
        assertThrows(IllegalArgumentException.class, () -> new StudentsTDistribution(Double.NEGATIVE_INFINITY));
        var t = new StudentsTDistribution(Double.POSITIVE_INFINITY);
        assertEquals(new java.util.Random(7).nextGaussian(), t.sample(new java.util.Random(7)));
    }

    @Test
    void negativeSlopeReflectsTheQuantilesAndBothLogTails() {
        var base = new NormalDistribution(1.0, 2.0);
        var reflected = new TransformedDist.LinearDist(base, -2, 3);
        assertEquals(0.95, reflected.cdf(reflected.quantile(0.95)), 1e-15);
        assertEquals(1e-40, reflected.ccdf(reflected.quantileUpperTail(1e-40)), 1e-53);
        assertEquals(base.logCdf(-80), reflected.logCcdf(163));
        assertEquals(base.logCcdf(80), reflected.logCdf(-157));
        assertEquals(Double.NEGATIVE_INFINITY, reflected.quantile(0));
        assertEquals(Double.POSITIVE_INFINITY, reflected.quantileUpperTail(0));
    }
}
