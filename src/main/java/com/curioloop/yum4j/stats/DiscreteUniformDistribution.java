package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;

import java.util.random.RandomGenerator;

/**
 * Uniform distribution over the integer interval {@code {lo, lo+1, ..., hi - 1}}
 * ({@code lo} inclusive, {@code hi} exclusive). Matches the reference
 * {@code particles.distributions.DiscreteUniform} contract.
 */
public value record DiscreteUniformDistribution(long lo, long hi) implements DiscreteDistribution {

    public DiscreteUniformDistribution {
        if (!(hi > lo)) {
            throw new IllegalArgumentException(
                "require lo < hi: lo=" + lo + ", hi=" + hi
            );
        }
    }

    /** Cardinality of the support. Throws if the count does not fit in a signed long. */
    public long span() {
        return Math.subtractExact(hi, lo);
    }

    @Override
    public Double2 range() {
        return Double2.bound((double) lo, (double) (hi - 1L));
    }

    @Override
    public Double2 support() {
        return Double2.bound((double) lo, (double) (hi - 1L));
    }

    @Override
    public double pdf(double x) {
        if (Double.isNaN(x) || !isIntegralPoint(x)) {
            return 0.0;
        }
        long k = (long) x;
        if (k < lo || k >= hi) {
            return 0.0;
        }
        return 1.0 / count(hi - lo);
    }

    @Override
    public double cdf(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        if (x < lo) {
            return 0.0;
        }
        if (x >= hi - 1L) {
            return 1.0;
        }
        long floor = (long) Math.floor(x);
        return count(floor - lo + 1L) / count(hi - lo);
    }

    @Override
    public double ccdf(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        if (x < lo) return 1.0;
        if (x >= hi - 1L) return 0.0;
        return count(hi - 1L - (long) Math.floor(x)) / count(hi - lo);
    }

    // A count spanning both signs may exceed Long.MAX_VALUE.
    private static double count(long difference) {
        return difference >= 0L ? difference : 0x1.0p63 + (difference & Long.MAX_VALUE);
    }

    @Override
    public double quantile(double probability) {
        return StatisticsQuantileSupport.discreteQuantile(this, probability);
    }

    @Override
    public double quantileUpperTail(double probability) {
        return StatisticsQuantileSupport.discreteUpperTailQuantile(this, probability);
    }

    @Override
    public double mean() {
        if (lo < 0 && hi > 0) return 0.5 * (lo + hi - 1L);
        return 0.5 * ((double) lo + hi - 1.0);
    }

    @Override
    public double variance() {
        double span = count(hi - lo);
        return (span * span - 1.0) / 12.0;
    }

    // ---------------------------------------------------------------
    // Batch / Sampling specialisations
    // ---------------------------------------------------------------

    @Override
    public double logPdf(double x) {
        if (Double.isNaN(x) || !isIntegralPoint(x)) {
            return Double.NEGATIVE_INFINITY;
        }
        long k = (long) x;
        if (k < lo || k >= hi) {
            return Double.NEGATIVE_INFINITY;
        }
        return -Math.log(count(hi - lo));
    }

    @Override
    public void batch(Metric metric, double[] x, int xOff, int xStride, int n,
                            double[] out, int outOff) {
        if (metric == Metric.LOG_PDF) {
            if (n == 0) return;
            Distributions.checkBatch(x, xOff, xStride, n, out, outOff);
            final long low = lo;
            final long high = hi;
            final double logDensity = -Math.log(count(high - low));
            for (int i = 0; i < n; i++) {
                double v = x[xOff + i * xStride];
                double r;
                if (Double.isNaN(v) || !isIntegralPoint(v)) {
                    r = Double.NEGATIVE_INFINITY;
                } else {
                    long k = (long) v;
                    r = (k < low || k >= high) ? Double.NEGATIVE_INFINITY : logDensity;
                }
                out[outOff + i] = r;
            }
        } else {
            DiscreteDistribution.super.batch(metric, x, xOff, xStride, n, out, outOff);
        }
    }

    @Override
    public double sample(RandomGenerator g) {
        return g.nextLong(lo, hi);
    }

    @Override
    public void sample(RandomGenerator g, int n, double[] out, int off, int stride) {
        if (n == 0) return;
        for (int i = 0; i < n; i++) {
            out[off + i * stride] = g.nextLong(lo, hi);
        }
    }

    // ---------------------------------------------------------------

    private static boolean isIntegralPoint(double x) {
        return !Double.isInfinite(x) && x == Math.rint(x);
    }
}
