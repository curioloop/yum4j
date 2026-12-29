package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;

import com.curioloop.yum4j.math.Gamma;

import java.util.random.RandomGenerator;

/** Boost-style inverse gamma distribution with shape and scale parameters. */
public value record InverseGammaDistribution(double shape, double scale) implements ContinuousDistribution {

    public InverseGammaDistribution() {
        this(1.0, 1.0);
    }

    public InverseGammaDistribution {
        validateShape(shape);
        validateScale(scale);
    }

    @Override
    public Double2 range() {
        return Double2.bound(0.0, Double.MAX_VALUE);
    }

    @Override
    public Double2 support() {
        return Double2.bound(0.0, Double.MAX_VALUE);
    }

    @Override
    public double pdf(double x) {
        validateX(x);
        if (x == 0.0 || x == Double.POSITIVE_INFINITY) {
            return 0.0;
        }
        double scaled = scale / x;
        if (Double.isInfinite(scaled)) return 0.0;
        if (scaled < Double.MIN_NORMAL) return Math.exp(logPdf(x));
        // Form the Jacobian without squaring x, which may overflow or underflow.
        double prefix = Gamma.gammaPDerivative(shape, scaled) * scaled;
        return prefix < Double.MIN_NORMAL && x < 1.0 ? Math.exp(logPdf(x)) : prefix / x;
    }

    @Override
    public double cdf(double x) {
        validateX(x);
        if (x == 0.0) {
            return 0.0;
        }
        if (x == Double.POSITIVE_INFINITY) {
            return 1.0;
        }
        return Gamma.gammaQ(shape, scale / x);
    }

    @Override
    public double ccdf(double x) {
        validateX(x);
        if (x == 0.0) {
            return 1.0;
        }
        if (x == Double.POSITIVE_INFINITY) {
            return 0.0;
        }
        return Gamma.gammaP(shape, scale / x);
    }

    @Override
    public double logCdf(double x) {
        validateX(x);
        return x == 0.0 ? Double.NEGATIVE_INFINITY : Gamma.logGammaQ(shape, scale / x);
    }

    @Override
    public double logCcdf(double x) {
        validateX(x);
        return x == 0.0 ? 0.0 : Gamma.logGammaP(shape, scale / x);
    }

    @Override
    public double quantile(double probability) {
        validateProbability(probability);
        if (probability == 0.0) {
            return 0.0;
        }
        if (probability == 1.0) {
            return Double.POSITIVE_INFINITY;
        }
        return scale / Gamma.gammaQInv(shape, probability);
    }

    @Override
    public double quantileUpperTail(double probability) {
        validateProbability(probability);
        if (probability == 1.0) {
            return 0.0;
        }
        if (probability == 0.0) {
            return Double.POSITIVE_INFINITY;
        }
        return scale / Gamma.gammaPInv(shape, probability);
    }

    public double mode() {
        return scale / (shape + 1.0);
    }

    public double median() {
        return quantile(0.5);
    }

    @Override
    public double mean() {
        if (shape <= 1.0) {
            throw new ArithmeticException("Mean is undefined for shape <= 1: " + shape);
        }
        return scale / (shape - 1.0);
    }

    @Override
    public double variance() {
        if (shape <= 2.0) {
            throw new ArithmeticException("Variance is undefined for shape <= 2: " + shape);
        }
        return (scale * scale) / ((shape - 1.0) * (shape - 1.0) * (shape - 2.0));
    }

    public double skewness() {
        if (shape <= 3.0) {
            throw new ArithmeticException("Skewness is undefined for shape <= 3: " + shape);
        }
        return 4.0 * Math.sqrt(shape - 2.0) / (shape - 3.0);
    }

    public double kurtosis() {
        return 3.0 + kurtosisExcess();
    }

    public double kurtosisExcess() {
        if (shape <= 4.0) {
            throw new ArithmeticException("Kurtosis excess is undefined for shape <= 4: " + shape);
        }
        return (30.0 * shape - 66.0) / ((shape - 3.0) * (shape - 4.0));
    }

    // ---- Batch overrides --------------------------------------

    /**
     * Direct-formula log-pdf for InvGamma(alpha = shape, beta = scale):
     * {@code alpha*log(beta) - lgamma(alpha) - (alpha + 1)*log(x) - beta/x}.
     * Returns {@link Double#NEGATIVE_INFINITY} for {@code x <= 0}.
     */
    @Override
    public double logPdf(double x) {
        return logPdf(x, shape * Math.log(scale) - Gamma.lgamma(shape));
    }

    private double logPdf(double x, double logConst) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        if (!(x > 0.0)) {
            return Double.NEGATIVE_INFINITY;
        }
        return logConst - (shape + 1.0) * Math.log(x) - scale / x;
    }

    @Override
    public void batch(Metric metric, double[] x, int xOff, int xStride, int n,
                            double[] out, int outOff) {
        if (n == 0) return;
        switch (metric) {
            case LOG_PDF -> {
                double logConst = shape * Math.log(scale) - Gamma.lgamma(shape);
                for (int i = 0; i < n; i++) {
                    out[outOff + i] = logPdf(x[xOff + i * xStride], logConst);
                }
            }
            default -> ContinuousDistribution.super.batch(metric, x, xOff, xStride, n, out, outOff);
        }
    }

    // ---- Sampling overrides ---------------------------------------

    /**
     * If {@code Y ~ Gamma(shape, 1)} then {@code scale / Y ~ InvGamma(shape, scale)}.
     */
    @Override
    public double sample(RandomGenerator g) {
        return scale / Distribution.nextGamma(g, shape);
    }

    /**
     * Batch: draw {@code n} Gamma(shape, 1) samples into {@code out},
     * then overwrite with {@code scale / y}.
     */
    @Override
    public void sample(RandomGenerator g, int n, double[] out, int off, int stride) {
        if (n == 0) return;
        Distribution.nextGamma(g, shape, n, out, off, stride);
        for (int i = 0; i < n; i++) {
            int idx = off + i * stride;
            out[idx] = scale / out[idx];
        }
    }

    private static void validateShape(double shape) {
        if (!(shape > 0.0) || !Double.isFinite(shape)) {
            throw new IllegalArgumentException("shape must be finite and greater than 0.0: " + shape);
        }
    }

    private static void validateScale(double scale) {
        if (!(scale > 0.0) || !Double.isFinite(scale)) {
            throw new IllegalArgumentException("scale must be finite and greater than 0.0: " + scale);
        }
    }

    private static void validateX(double x) {
        if (Double.isNaN(x) || x < 0.0) {
            throw new IllegalArgumentException("x must be in [0, +infinity): " + x);
        }
    }

    private static void validateProbability(double probability) {
        if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0) {
            throw new IllegalArgumentException("probability must be in [0, 1]: " + probability);
        }
    }
}