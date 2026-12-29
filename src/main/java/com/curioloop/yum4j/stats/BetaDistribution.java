package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;

import com.curioloop.yum4j.math.Beta;

import java.util.random.RandomGenerator;

/**
 * Boost-style beta distribution object with unified PDF/CDF/quantile access.
 */
public value record BetaDistribution(double alpha, double beta) implements ContinuousDistribution {

    public BetaDistribution {
        if (!(alpha > 0.0) || !Double.isFinite(alpha)) {
            throw new IllegalArgumentException("alpha must be finite and greater than 0.0: " + alpha);
        }
        if (!(beta > 0.0) || !Double.isFinite(beta)) {
            throw new IllegalArgumentException("beta must be finite and greater than 0.0: " + beta);
        }
    }

    @Override
    public Double2 range() {
        return Double2.bound(0.0, 1.0);
    }

    @Override
    public Double2 support() {
        return Double2.bound(0.0, 1.0);
    }

    public double pdf(double x) {
        validateX(x);
        if (x == 0.0) {
            if (alpha > 1.0) {
                return 0.0;
            }
            if (alpha == 1.0) {
                return 1.0 / Beta.beta(alpha, beta);
            }
            return Double.POSITIVE_INFINITY;
        }
        if (x == 1.0) {
            if (beta > 1.0) {
                return 0.0;
            }
            if (beta == 1.0) {
                return 1.0 / Beta.beta(alpha, beta);
            }
            return Double.POSITIVE_INFINITY;
        }
        return Beta.ibetaDerivative(alpha, beta, x);
    }

    public double cdf(double x) {
        validateX(x);
        if (x == 0.0) {
            return 0.0;
        }
        if (x == 1.0) {
            return 1.0;
        }
        return Beta.ibeta(alpha, beta, x);
    }

    public double ccdf(double x) {
        validateX(x);
        if (x == 0.0) {
            return 1.0;
        }
        if (x == 1.0) {
            return 0.0;
        }
        return Beta.ibetac(alpha, beta, x);
    }

    @Override
    public double logCdf(double x) {
        return Beta.logIbeta(alpha, beta, x);
    }

    @Override
    public double logCcdf(double x) {
        return Beta.logIbetac(alpha, beta, x);
    }

    public double quantile(double probability) {
        validateProbability(probability);
        if (probability == 0.0) {
            return 0.0;
        }
        if (probability == 1.0) {
            return 1.0;
        }
        return Beta.ibetaInv(alpha, beta, probability);
    }

    public double quantileUpperTail(double probability) {
        validateProbability(probability);
        if (probability == 1.0) {
            return 0.0;
        }
        if (probability == 0.0) {
            return 1.0;
        }
        return Beta.ibetacInv(alpha, beta, probability);
    }

    public double mode() {
        if (alpha <= 1.0 || beta <= 1.0) {
            throw new ArithmeticException(
                "Mode is undefined for alpha <= 1 or beta <= 1: alpha=" + alpha + ", beta=" + beta
            );
        }
        return (alpha - 1.0) / (alpha + beta - 2.0);
    }

    public double median() {
        return quantile(0.5);
    }

    public double mean() {
        return alpha / (alpha + beta);
    }

    public double variance() {
        double sum = alpha + beta;
        return alpha * beta / (sum * sum * (sum + 1.0));
    }

    public double skewness() {
        double sum = alpha + beta;
        return 2.0 * (beta - alpha) * Math.sqrt(sum + 1.0)
            / ((sum + 2.0) * Math.sqrt(alpha * beta));
    }

    public double kurtosis() {
        return 3.0 + kurtosisExcess();
    }

    public double kurtosisExcess() {
        double sum = alpha + beta;
        double numerator = 6.0 * ((alpha - beta) * (alpha - beta) * (sum + 1.0) - alpha * beta * (sum + 2.0));
        double denominator = alpha * beta * (sum + 2.0) * (sum + 3.0);
        return numerator / denominator;
    }

    // ---- Batch overrides --------------------------------------

    /**
     * Direct-formula log-pdf for Beta(alpha, beta):
     * {@code (alpha-1)*log(x) + (beta-1)*log(1-x) - logBeta(alpha, beta)}.
     * Returns {@link Double#NEGATIVE_INFINITY} outside {@code (0, 1)}
     * unless the distribution has finite density there.
     */
    @Override
    public double logPdf(double x) {
        if (!(x > 0.0 && x < 1.0)) return boundaryLogPdf(x);
        return (alpha - 1.0) * Math.log(x) + (beta - 1.0) * Math.log1p(-x) - logBeta();
    }

    @Override
    public void batch(Metric metric, double[] x, int xOff, int xStride, int n,
                            double[] out, int outOff) {
        if (n == 0) return;
        if (metric == Metric.CDF) {
            Beta.ibeta(alpha, beta, x, xOff, xStride, n, out, outOff);
        } else if (metric == Metric.CCDF) {
            Beta.ibetac(alpha, beta, x, xOff, xStride, n, out, outOff);
        } else if (metric == Metric.PDF && alpha >= 1.0 && beta >= 1.0) {
            // Singular endpoint densities are infinite, unlike the math kernel's finite sentinel.
            Beta.ibetaDerivative(alpha, beta, x, xOff, xStride, n, out, outOff);
        } else if (metric == Metric.LOG_PDF && Double.isFinite(alpha + beta)) {
            double minusLogBeta = -logBeta();
            double aM1 = alpha - 1.0;
            double bM1 = beta - 1.0;
            for (int i = 0; i < n; i++) {
                double v = x[xOff + i * xStride];
                out[outOff + i] = v > 0.0 && v < 1.0
                    ? aM1 * Math.log(v) + bM1 * Math.log1p(-v) + minusLogBeta
                    : boundaryLogPdf(v);
            }
        } else {
            ContinuousDistribution.super.batch(metric, x, xOff, xStride, n, out, outOff);
        }
    }

    private double boundaryLogPdf(double v) {
        if (Double.isNaN(v)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        if (v == 0.0) {
            if (alpha > 1.0) return Double.NEGATIVE_INFINITY;
            if (alpha == 1.0) return Math.log(beta);
            return Double.POSITIVE_INFINITY;
        }
        if (v == 1.0) {
            if (beta > 1.0) return Double.NEGATIVE_INFINITY;
            if (beta == 1.0) return Math.log(alpha);
            return Double.POSITIVE_INFINITY;
        }
        return Double.NEGATIVE_INFINITY;
    }

    /** {@code log B(alpha, beta) = lgamma(a) + lgamma(b) - lgamma(a+b)}. */
    private double logBeta() {
        if (alpha == 1.0) return -Math.log(beta);
        if (beta == 1.0) return -Math.log(alpha);
        return Beta.logBeta(alpha, beta);
    }

    // ---- Sampling overrides ---------------------------------------

    /**
     * Uses Jöhnk's sampler when both shapes are below one. Otherwise
     * returns the ratio {@code X / (X + Y)} of independent gamma draws.
     */
    @Override
    public double sample(RandomGenerator g) {
        if (alpha < 1.0 && beta < 1.0) return johnk(g);
        double x = Distribution.nextGamma(g, alpha);
        double y = Distribution.nextGamma(g, beta);
        return gammaRatio(x, y);
    }

    // Jöhnk's rejection sampler. Form the log odds before exponentiation:
    // both powers may round to zero, and even both logs can overflow for
    // subnormal shapes. Factoring out the smaller shape avoids inf - inf.
    private double johnk(RandomGenerator g) {
        for (;;) {
            double u = Math.log1p(-g.nextDouble());
            double v = Math.log1p(-g.nextDouble());
            if (Math.exp(u / alpha) + Math.exp(v / beta) > 1.0) continue;
            double logOdds = alpha <= beta
                ? (u - v * (alpha / beta)) / alpha
                : (u * (beta / alpha) - v) / beta;
            double r = Math.exp(-Math.abs(logOdds));
            return logOdds < 0.0 ? r / (1.0 + r) : 1.0 / (1.0 + r);
        }
    }

    private static double gammaRatio(double x, double y) {
        double sum = x + y;
        if (Double.isFinite(sum)) return x / sum;
        return (0.5 * x) / (0.5 * x + 0.5 * y);
    }

    /**
     * Uses Jöhnk's sampler for two small shapes, otherwise draws two Gamma streams in
     * place: the first Gamma lands in {@code out}, the second is a
     * per-element scalar. This keeps the allocation profile at zero
     * (callers that need a scratch can still pass disjoint storage).
     */
    @Override
    public void sample(RandomGenerator g, int n, double[] out, int off, int stride) {
        if (n == 0) return;
        if (alpha < 1.0 && beta < 1.0) {
            for (int i = 0; i < n; i++) out[off + i * stride] = johnk(g);
            return;
        }
        // Draw X ~ Gamma(alpha) directly into the output buffer.
        Distribution.nextGamma(g, alpha, n, out, off, stride);
        // Overwrite each slot with X / (X + Y), where Y is a fresh
        // Gamma(beta) draw consumed inline.
        for (int i = 0; i < n; i++) {
            int idx = off + i * stride;
            double x = out[idx];
            double y = Distribution.nextGamma(g, beta);
            out[idx] = gammaRatio(x, y);
        }
    }

    private static void validateX(double x) {
        if (Double.isNaN(x) || x < 0.0 || x > 1.0) {
            throw new IllegalArgumentException("x must be in [0, 1]: " + x);
        }
    }

    private static void validateProbability(double probability) {
        if (Double.isNaN(probability) || probability < 0.0 || probability > 1.0) {
            throw new IllegalArgumentException("probability must be in [0, 1]: " + probability);
        }
    }
}