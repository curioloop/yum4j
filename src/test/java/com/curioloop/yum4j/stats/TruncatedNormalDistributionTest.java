package com.curioloop.yum4j.stats;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class TruncatedNormalDistributionTest {

    @Test
    void sameTailIntervals() {
        // Reference integrals of exp(-a*t - t*t/2) on [0, 1].
        checkTail(9, 9.109138123669665, 9.108456288012409,
            0.011448805821636248, 0.00923190416247786);
        checkTail(40, 40.02496884720726, 40.02496884720726,
            0.0006226683785913863, 1.7965328361726696e-9);
    }

    private static void checkTail(double a, double density, double mean, double variance, double survival) {
        var right = new TruncatedNormalDistribution(0, 1, a, a + 1);
        var left = new TruncatedNormalDistribution(0, 1, -a - 1, -a);
        assertEquals(density, right.pdf(a), density * 2e-14);
        assertEquals(Math.log(density), left.logPdf(-a), 2e-14);
        assertEquals(mean, right.mean(), 1e-14);
        assertEquals(-mean, left.mean(), 1e-14);
        assertEquals(variance, right.variance(), variance * 1e-13);
        assertEquals(variance, left.variance(), variance * 1e-13);
        assertEquals(survival, right.ccdf(a + 0.5), survival * 2e-14);
        assertEquals(survival, left.cdf(-a - 0.5), survival * 2e-14);
        assertEquals(Math.log1p(-survival), right.logCdf(a + 0.5), survival * 2e-14);
        assertEquals(Math.log(survival), left.logCdf(-a - 0.5), 2e-14);
        for (double p : new double[]{0.01, 0.25, 0.5, 0.999}) {
            assertEquals(p, right.cdf(right.quantile(p)), 5e-13);
            assertEquals(p, left.ccdf(left.quantileUpperTail(p)), 5e-13);
        }
    }

    @Test
    void oneSidedTailsAndEndpoints() {
        var d = new TruncatedNormalDistribution(0, 1, 40, Double.POSITIVE_INFINITY);
        assertEquals(40, d.quantile(0));
        assertEquals(40, d.quantileUpperTail(1));
        assertEquals(Double.POSITIVE_INFINITY, d.quantileUpperTail(0));
        assertEquals(Double.NEGATIVE_INFINITY, d.logCdf(40));
        assertEquals(0, d.logCcdf(40));
        assertEquals(0, d.ccdf(80));
        assertTrue(Double.isFinite(d.logCcdf(80)));
        assertEquals(Math.log(1e-250), d.logCcdf(d.quantileUpperTail(1e-250)), 1e-12);
        var half = new TruncatedNormalDistribution(0, 1, 0, Double.POSITIVE_INFINITY);
        assertEquals(1e-30, half.cdf(half.quantile(1e-30)), 2e-44);
        assertEquals(1 - 2 / Math.PI, half.variance(), 1e-14);
    }

    @Test
    void narrowIntervalsRetainPhysicalWidth() {
        double width = Math.scalb(1.0, -36);
        var d = new TruncatedNormalDistribution(-80, 2, 0, width);
        assertEquals(1 / width, d.pdf(width / 2), 1e-3);
        assertEquals(width * width / 12, d.variance(), 1e-36);
        assertEquals(width * 0.5, d.mean(), 1e-20);
        for (double p : new double[]{1e-12, 0.125, 0.5, 0.9}) {
            assertEquals(p, d.cdf(d.quantile(p)), 1e-14);
            assertEquals(p, d.ccdf(d.quantileUpperTail(p)), 1e-14);
        }
    }

    @Test
    void batchMatchesScalarOnStridedInputs() {
        var d = new TruncatedNormalDistribution(3, 0.3, 15, 15.3);
        double[] x = {0, 15, 0, 15.01, 0, 15.25, 0, 16};
        double[] out = new double[5];
        for (var metric : new Distribution.Metric[]{Distribution.Metric.LOG_PDF, Distribution.Metric.PDF}) {
            d.batch(metric, x, 1, 2, 4, out, 1);
            for (int i = 0; i < 4; i++) {
                double v = x[2 * i + 1];
                assertEquals(metric == Distribution.Metric.PDF ? d.pdf(v) : d.logPdf(v), out[i + 1]);
            }
        }
    }

    @Test
    void reflectedTailSamplingMatchesScalarReplay() {
        var right = new TruncatedNormalDistribution(0, 1, 40, 41);
        var left = new TruncatedNormalDistribution(0, 1, -41, -40);
        var replay = new Random(19);
        double[] samples = new double[128];
        right.sample(new Random(19), samples.length, samples, 0, 1);
        for (double x : samples) {
            assertTrue(x >= 40 && x <= 41);
            assertEquals(x, -left.sample(replay));
        }
    }

    @Test
    void narrowSamplingNeedsFewUniformDraws() {
        for (double center : new double[]{0, 40, -40}) {
            var d = new TruncatedNormalDistribution(0, 1, center - 1e-10, center + 1e-10);
            var rng = new Random(42) {
                int calls;
                @Override public double nextGaussian() { throw new AssertionError(); }
                @Override public double nextDouble() {
                    assertTrue(++calls <= 300);
                    return super.nextDouble();
                }
            };
            double[] out = new double[200];
            d.sample(rng, 100, out, 1, 2);
            var replay = new Random(42);
            for (int i = 1; i < out.length; i += 2) {
                assertEquals(d.sample(replay), out[i]);
                assertTrue(out[i] >= d.a() && out[i] <= d.b());
            }
            assertNotEquals(out[1], out[3]);
        }
    }
}
