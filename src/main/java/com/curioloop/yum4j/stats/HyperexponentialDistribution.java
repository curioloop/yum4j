package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;

import java.util.Arrays;
import java.util.Objects;

/**
 * Boost-style hyperexponential distribution.
 * The accessors expose internal arrays. Treat them and any arrays passed to the
 * constructor as read-only: rates and already normalised weights are retained.
 */
public value record HyperexponentialDistribution(double[] probabilities, double[] rates) implements ContinuousDistribution {

    public HyperexponentialDistribution() {
        this(new double[]{1.0}, new double[]{1.0});
    }

    public HyperexponentialDistribution(double[] rates) {
        this(equalWeights(Objects.requireNonNull(rates, "rates cannot be null").length), rates);
    }

    public HyperexponentialDistribution(double[] probabilities, double[] rates) {
        Objects.requireNonNull(probabilities, "probabilities cannot be null");
        Objects.requireNonNull(rates, "rates cannot be null");
        if (probabilities.length == 0) {
            throw new IllegalArgumentException("probabilities must not be empty");
        }
        if (probabilities.length != rates.length) {
            throw new IllegalArgumentException(
                "probabilities and rates must have the same length: probabilities=" + probabilities.length
                    + ", rates=" + rates.length
            );
        }
        this.probabilities = normalize(probabilities);
        validateRates(rates);
        this.rates = rates;
    }

    public int numPhases() {
        return rates.length;
    }

    @Override
    public Double2 range() {
        return Double2.bound(0.0, Double.POSITIVE_INFINITY);
    }

    @Override
    public Double2 support() {
        return Double2.bound(Double.MIN_NORMAL, Double.MAX_VALUE);
    }

    @Override
    public double pdf(double x) {
        validateX(x);
        if (x == Double.POSITIVE_INFINITY) {
            return 0.0;
        }
        double result = 0.0;
        for (int index = 0; index < rates.length; index++) {
            result += probabilities[index] * rates[index] * Math.exp(-rates[index] * x);
        }
        return result;
    }

    /**
     * Direct-formula log-pdf via log-sum-exp over the phases:
     * {@code log(Σᵢ pᵢ · λᵢ · exp(-λᵢ · x))} =
     * {@code M + log(Σᵢ exp(log(pᵢ·λᵢ) - λᵢ·x - M))} with
     * {@code M = max_i (log(pᵢ·λᵢ) - λᵢ·x)}.
     *
     * <p>Preserves accuracy in the far right tail where the default
     * {@code Math.log(pdf(x))} underflows to {@code -Infinity}.
     */
    @Override
    public double logPdf(double x) {
        return logMixture(x, true, null, null);
    }

    @Override
    public double logCcdf(double x) {
        double p = cdf(x);
        return p < 0.5 ? Math.log1p(-p) : logMixture(x, false, null, null);
    }

    @Override
    public void batch(Metric metric, double[] x, int xOff, int xStride, int n, double[] out, int outOff) {
        if (metric != Metric.LOG_PDF && metric != Metric.LOG_CCDF) {
            ContinuousDistribution.super.batch(metric, x, xOff, xStride, n, out, outOff);
            return;
        }
        if (n == 0) return;
        Distributions.checkBatch(x, xOff, xStride, n, out, outOff);
        boolean density = metric == Metric.LOG_PDF;
        double[] weights = null;
        double[] terms = null;
        for (int i = 0; i < n; i++) {
            double t = x[xOff + i * xStride];
            if (!density) {
                double p = cdf(t);
                if (p < 0.5) {
                    out[outOff + i] = Math.log1p(-p);
                    continue;
                }
            }
            if (weights == null) {
                weights = new double[rates.length];
                terms = new double[rates.length];
                for (int j = 0; j < rates.length; j++) weights[j] = logWeight(j, density);
            }
            out[outOff + i] = logMixture(t, density, weights, terms);
        }
    }

    private double logWeight(int i, boolean density) {
        return probabilities[i] > 0.0
            ? Math.log(probabilities[i]) + (density ? Math.log(rates[i]) : 0.0)
            : Double.NEGATIVE_INFINITY;
    }

    private double logMixture(double x, boolean density, double[] weights, double[] terms) {
        validateX(x);
        if (x == Double.POSITIVE_INFINITY) {
            return Double.NEGATIVE_INFINITY;
        }
        int k = rates.length;
        if (terms == null) terms = new double[k];
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < k; i++) {
            double term = (weights == null ? logWeight(i, density) : weights[i]) - rates[i] * x;
            terms[i] = term;
            if (term > max) max = term;
        }
        if (max == Double.NEGATIVE_INFINITY) {
            return Double.NEGATIVE_INFINITY;
        }
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            sum += Math.exp(terms[i] - max);
        }
        return max + Math.log(sum);
    }

    @Override
    public double cdf(double x) {
        validateX(x);
        if (x == Double.POSITIVE_INFINITY) {
            return 1.0;
        }
        double result = 0.0;
        for (int index = 0; index < rates.length; index++) {
            result += probabilities[index] * -Math.expm1(-rates[index] * x);
        }
        return result;
    }

    @Override
    public double ccdf(double x) {
        validateX(x);
        if (x == Double.POSITIVE_INFINITY) {
            return 0.0;
        }
        double result = 0.0;
        for (int index = 0; index < rates.length; index++) {
            result += probabilities[index] * Math.exp(-rates[index] * x);
        }
        return result;
    }

    @Override
    public double quantile(double probability) {
        Distributions.validateProbability(probability);
        if (probability == 0.0) {
            return 0.0;
        }
        if (probability == 1.0) {
            return Double.POSITIVE_INFINITY;
        }
        if (rates.length == 1) {
            return exponentialQuantile(rates[0], probability);
        }
        return StatisticsQuantileSupport.continuousQuantile(this, probability, initialQuantileGuess(probability, false));
    }

    @Override
    public double quantileUpperTail(double probability) {
        Distributions.validateProbability(probability);
        if (probability == 1.0) {
            return 0.0;
        }
        if (probability == 0.0) {
            return Double.POSITIVE_INFINITY;
        }
        if (rates.length == 1) {
            return exponentialQuantileUpperTail(rates[0], probability);
        }
        return StatisticsQuantileSupport.continuousUpperTailQuantile(this, probability, initialQuantileGuess(probability, true));
    }

    public double mode() {
        return 0.0;
    }

    public double median() {
        return quantile(0.5);
    }

    @Override
    public double mean() {
        double result = 0.0;
        for (int index = 0; index < rates.length; index++) {
            result += probabilities[index] / rates[index];
        }
        return result;
    }

    @Override
    public double variance() {
        double secondMomentHalf = 0.0;
        for (int index = 0; index < rates.length; index++) {
            secondMomentHalf += probabilities[index] / (rates[index] * rates[index]);
        }
        double mean = mean();
        return 2.0 * secondMomentHalf - mean * mean;
    }

    public double skewness() {
        double s1 = 0.0;
        double s2 = 0.0;
        double s3 = 0.0;
        for (int index = 0; index < rates.length; index++) {
            double probability = probabilities[index];
            double rate = rates[index];
            double rate2 = rate * rate;
            s1 += probability / rate;
            s2 += probability / rate2;
            s3 += probability / (rate2 * rate);
        }
        double s1Squared = s1 * s1;
        double numerator = 6.0 * s3 - (3.0 * (2.0 * s2 - s1Squared) + s1Squared) * s1;
        double denominator = 2.0 * s2 - s1Squared;
        return numerator / Math.pow(denominator, 1.5);
    }

    public double kurtosis() {
        double s1 = 0.0;
        double s2 = 0.0;
        double s3 = 0.0;
        double s4 = 0.0;
        for (int index = 0; index < rates.length; index++) {
            double probability = probabilities[index];
            double rate = rates[index];
            double rate2 = rate * rate;
            double rate3 = rate2 * rate;
            s1 += probability / rate;
            s2 += probability / rate2;
            s3 += probability / rate3;
            s4 += probability / (rate3 * rate);
        }
        double s1Squared = s1 * s1;
        double numerator = 24.0 * s4 - 24.0 * s3 * s1 + 3.0 * (2.0 * (2.0 * s2 - s1Squared) + s1Squared) * s1Squared;
        double denominator = 2.0 * s2 - s1Squared;
        return numerator / (denominator * denominator);
    }

    public double kurtosisExcess() {
        return kurtosis() - 3.0;
    }

    private double initialQuantileGuess(double probability, boolean complement) {
        double guess = 0.0;
        for (int index = 0; index < rates.length; index++) {
            guess += probabilities[index] * (complement
                ? exponentialQuantileUpperTail(rates[index], probability)
                : exponentialQuantile(rates[index], probability));
        }
        return guess;
    }

    private static double exponentialQuantile(double rate, double probability) {
        return -Math.log1p(-probability) / rate;
    }

    private static double exponentialQuantileUpperTail(double rate, double probability) {
        return -Math.log(probability) / rate;
    }

    private static double[] equalWeights(int length) {
        if (length <= 0) {
            throw new IllegalArgumentException("rates must not be empty");
        }
        double[] weights = new double[length];
        Arrays.fill(weights, 1.0 / length);
        return weights;
    }

    private static double[] normalize(double[] weights) {
        double sum = 0.0;
        for (double weight : weights) {
            if (!Double.isFinite(weight) || weight < 0.0) {
                throw new IllegalArgumentException("probabilities must be finite and non-negative: " + weight);
            }
            sum += weight;
        }
        if (!(sum > 0.0) || !Double.isFinite(sum)) {
            throw new IllegalArgumentException("probability weights must have a finite positive sum");
        }

        if (sum == 1.0) return weights;
        // Subtracting the other weights from one can erase a small final phase.
        double[] normalized = new double[weights.length];
        for (int index = 0; index < weights.length; index++) {
            normalized[index] = weights[index] / sum;
        }
        return normalized;
    }

    private static void validateRates(double[] rates) {
        for (double rate : rates) {
            if (!(rate > 0.0) || !Double.isFinite(rate)) {
                throw new IllegalArgumentException("rates must be finite and greater than 0.0: " + rate);
            }
        }
    }

    private static void validateX(double x) {
        if (Double.isNaN(x) || x < 0.0) {
            throw new IllegalArgumentException("x must be in [0, +infinity): " + x);
        }
    }
}