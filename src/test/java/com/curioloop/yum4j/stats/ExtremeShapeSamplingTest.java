package com.curioloop.yum4j.stats;

import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ExtremeShapeSamplingTest {
    private static final int COUNT = 50_000;

    @Test
    void largeBinomialPreservesMeanAndDispersion() {
        checkBinomial(new BinomialDistribution(2000, 0.5));
        checkBinomial(new BinomialDistribution(1000, 0.97));
        checkBinomial(new BinomialDistribution(Integer.MAX_VALUE, 0.25));
        checkBinomial(new BinomialDistribution(Integer.MAX_VALUE, 1e-9));
    }

    private static void checkBinomial(BinomialDistribution distribution) {
        double[] samples = replay(distribution);
        double sum = 0.0;
        double squares = 0.0;
        for (int i = 1; i < samples.length; i += 2) {
            double x = samples[i];
            assertTrue(x >= 0 && x <= distribution.trials() && x == Math.rint(x));
            double z = (x - distribution.mean()) / Math.sqrt(distribution.variance());
            sum += z;
            squares += z * z;
        }
        assertEquals(0.0, sum / COUNT, 0.03);
        assertEquals(1.0, squares / COUNT, 0.05);
    }

    @Test
    void tinyBetaShapesPreserveMassOnBothSidesAndInTheInterior() {
        checkBeta(new BetaDistribution(0.001, 0.001), 0.5, 0.0005, 0.0002);
        checkBeta(new BetaDistribution(0.2, 0.6), 0.25, 0.08333333333333333, 0.003);
        checkBeta(new BetaDistribution(3 * Double.MIN_VALUE, Double.MIN_VALUE), 0.75, 0.0, 0.0);
    }

    private static void checkBeta(BetaDistribution distribution, double mean, double interior, double tolerance) {
        double[] samples = replay(distribution);
        double sum = 0.0;
        double cross = 0.0;
        for (int i = 1; i < samples.length; i += 2) {
            double x = samples[i];
            assertTrue(x >= 0.0 && x <= 1.0);
            sum += x;
            cross += x * (1.0 - x);
        }
        assertEquals(mean, sum / COUNT, 0.015);
        // E[X(1-X)] = alpha*beta / ((alpha+beta)*(alpha+beta+1)).
        assertEquals(interior, cross / COUNT, tolerance);
    }

    @Test
    void hugeBetaShapesDoNotOverflowTheGammaSum() {
        var distribution = new BetaDistribution(Double.MAX_VALUE, Double.MAX_VALUE);
        var rng = new SplittableRandom(85);
        assertEquals(0.5, distribution.sample(rng));
        double[] batch = new double[8];
        distribution.sample(rng, batch.length, batch, 0, 1);
        for (double x : batch) assertEquals(0.5, x);
    }

    private static double[] replay(Distribution distribution) {
        double[] samples = new double[2 * COUNT];
        distribution.sample(new SplittableRandom(42), COUNT, samples, 1, 2);
        var rng = new SplittableRandom(42);
        for (int i = 0; i < samples.length; i += 2) {
            assertEquals(0.0, samples[i]);
            assertEquals(distribution.sample(rng), samples[i + 1]);
        }
        return samples;
    }
}
