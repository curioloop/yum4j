package com.curioloop.yum4j.stats;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.stream.Stream;

import static com.curioloop.yum4j.stats.Distribution.Metric;
import static org.junit.jupiter.api.Assertions.*;

class DistributionBatchParityTest {

    static Stream<Distribution> overrides() {
        return Stream.of(
            new BernoulliDistribution(0.0), new BernoulliDistribution(1.0),
            new BetaDistribution(0.5, 1.0), new BetaDistribution(1.0, 2.0),
            new BetaDistribution(45.5, 78.25), new GammaDistribution(3.75, 1.2),
            new BinomialDistribution(5, 0.2), new BinomialDistribution(5, 1.0),
            new CategoricalDistribution(new double[]{0.1, 0.0, 0.9}),
            new DiracDistribution(1.0), new DiscreteUniformDistribution(-1, 2),
            new ExponentialDistribution(1.5), new FlatNormalDistribution(),
            new GammaDistribution(0.5, 2.0), new GammaDistribution(1.0, 2.0),
            new GammaDistribution(200.0, 1.0), new GeometricDistribution(0.3),
            new HyperexponentialDistribution(new double[]{0, 0.2, 0.8}, new double[]{1, 2, 3}),
            new GeometricDistribution(1.0), new InverseGammaDistribution(200.0, 200.0),
            new LaplaceDistribution(0.5, 1.3), new LogisticDistribution(),
            new LogNormalDistribution(0.5, 1.3), new NormalDistribution(-0.5, 1.3),
            new PoissonDistribution(20.0), new StudentsTDistribution(3.5),
            new UniformDistribution(-1.0, 1.0)
        );
    }

    @ParameterizedTest
    @MethodSource("overrides")
    void stridedBatchMatchesScalarIncludingFirstFailure(Distribution distribution) {
        for (Metric metric : Metric.values()) {
            double[] probes = metric == Metric.QUANTILE || metric == Metric.QUANTILE_UPPER_TAIL
                ? new double[]{-1, 0, 0.25, 1, 2, Double.NaN}
                : new double[]{Double.NEGATIVE_INFINITY, -1000, -1, -0.0, 0, 0.25, 1, 2, 5, 200,
                    Double.POSITIVE_INFINITY, Double.NaN};
            for (double probe : probes) {
                check(distribution, metric, probe);
            }
            double[] untouched = {42};
            distribution.batch(metric, new double[0], 0, 1, 0, untouched, 0);
            assertEquals(42, untouched[0]);
        }
    }

    @Test
    void extremeScalesAndTailsMatchScalar() {
        for (Distribution d : new Distribution[]{
            new LaplaceDistribution(0, Double.MIN_VALUE), new LogisticDistribution(0, Double.MIN_VALUE),
            new NormalDistribution(0, Double.MIN_VALUE), new LogNormalDistribution(0, Double.MIN_VALUE),
            new GammaDistribution(2, Double.MIN_VALUE), new InverseGammaDistribution(2, Double.MIN_VALUE),
            new StudentsTDistribution(Double.POSITIVE_INFINITY), new StudentsTDistribution(1e12),
            new StudentsTDistribution(Double.MIN_VALUE),
            new ExponentialDistribution(1e300), new UniformDistribution(0.0, Double.MIN_VALUE)
        }) {
            for (double x : new double[]{0, Double.MIN_VALUE, 1e-300, 1, Double.MAX_VALUE, Double.NaN}) {
                check(d, Metric.PDF, x);
                check(d, Metric.LOG_PDF, x);
            }
        }
    }

    private static void check(Distribution d, Metric metric, double probe) {
        double[] input = {Double.NaN, metric == Metric.QUANTILE ? 0.5 : 0, Double.NaN, probe, Double.NaN, 1};
        double[] expected = {-1, -2, -3, -4, -5};
        double[] actual = expected.clone();
        String context = d + " " + metric + " probe=" + probe;
        try {
            for (int i = 1; i <= 3; i++) {
                double x = input[2 * i - 1];
                expected[i] = switch (metric) {
                    case PDF -> d.pdf(x);
                    case LOG_PDF -> d.logPdf(x);
                    case CDF -> d.cdf(x);
                    case CCDF -> d.ccdf(x);
                    case QUANTILE -> d.quantile(x);
                    case QUANTILE_UPPER_TAIL -> d.quantileUpperTail(x);
                    case LOG_CDF -> d.logCdf(x);
                    case LOG_CCDF -> d.logCcdf(x);
                };
            }
        } catch (RuntimeException e) {
            assertThrowsExactly(e.getClass(), () -> d.batch(metric, input, 1, 2, 3, actual, 1), context);
            assertArrayEquals(expected, actual, context);
            return;
        }
        d.batch(metric, input, 1, 2, 3, actual, 1);
        assertArrayEquals(expected, actual, context);
    }

    @ParameterizedTest
    @MethodSource("overrides")
    void invalidLayoutFailsBeforeWriting(Distribution d) {
        double[] x = {0.5, 0.5, 0.5};
        double[] out = {-1, -2, -3};
        for (Metric metric : Metric.values()) {
            assertThrows(IllegalArgumentException.class, () -> d.batch(metric, x, 0, 1, -1, out, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> d.batch(metric, x, 0, 1, 3, out, 1));
            assertThrows(IndexOutOfBoundsException.class, () -> d.batch(metric, x, 2, Integer.MAX_VALUE, 3, out, 0));
            assertThrows(IndexOutOfBoundsException.class, () -> d.batch(metric, x, 1, -1, 3, out, 0));
            assertArrayEquals(new double[]{-1, -2, -3}, out);
        }
    }

    @Test
    void supportsInPlaceReverseAndBroadcastTailQueries() {
        var d = new NormalDistribution();
        double[] x = {40, -40};
        double[] out = new double[2];
        d.batch(Metric.LOG_CDF, x, 1, -1, 2, out, 0);
        d.batch(Metric.LOG_CCDF, x, x);
        assertArrayEquals(x, out);
        assertEquals(-804.6084420137538, x[0], 2e-13);
        d.batch(Metric.QUANTILE_UPPER_TAIL, new double[]{1e-100}, 0, 0, 2, out, 0);
        assertEquals(d.quantileUpperTail(1e-100), out[0]);
        assertEquals(out[0], out[1]);
    }

    @Test
    void densitiesSurviveOverflowAndUnderflowOfIndividualFactors() {
        double[] out = new double[1];
        new GammaDistribution(200, 1).batch(Metric.PDF, new double[]{200}, 0, 1, 1, out, 0);
        assertEquals(0.02819772768592082, out[0], 1e-14);
        assertEquals(Double.POSITIVE_INFINITY, new GammaDistribution(0.5, 1).logPdf(0));
        assertEquals(-Math.log(2), new GammaDistribution(1, 2).logPdf(0));
        assertEquals(Double.NEGATIVE_INFINITY, new GammaDistribution(2, 1).logPdf(Double.POSITIVE_INFINITY));
        assertEquals(Math.exp(-400), new LogisticDistribution().pdf(-400));
        assertEquals(Math.exp(-1) * 1e200, new InverseGammaDistribution(1, 1e-200).pdf(1e-200), 1e185);
        assertTrue(new NormalDistribution(0, 1e-300).pdf(4e-299) > 0);
        assertTrue(new ExponentialDistribution(1e300).pdf(8e-298) > 0);
        assertTrue(Double.isFinite(new StudentsTDistribution(1).logPdf(Double.MAX_VALUE)));
        assertTrue(new StudentsTDistribution(0.5).pdf(1e160) > 0);
    }
}
