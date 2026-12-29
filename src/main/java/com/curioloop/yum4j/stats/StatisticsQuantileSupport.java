package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;
import com.curioloop.yum4j.math.RootIterators;

final class StatisticsQuantileSupport {

    private static final int ROOT_BITS = 53;
    private static final int ROOT_ITERATIONS = 128;
    private static final int BRACKET_ITERATIONS = 256;

    private StatisticsQuantileSupport() {
    }

    static double continuousQuantile(ContinuousDistribution distribution, double probability, double guess) {
        return continuousQuantile(distribution, probability, guess, false, Double.NaN);
    }

    static double continuousUpperTailQuantile(ContinuousDistribution distribution, double probability, double guess) {
        return continuousQuantile(distribution, probability, guess, true, Double.NaN);
    }

    static double continuousQuantile(ContinuousDistribution distribution, double probability, double guess,
                                     boolean upperTail, double standardDeviation) {
        Distributions.validateProbability(probability);
        Double2 range = distribution.range();
        if (probability == (upperTail ? 1.0 : 0.0)) {
            return lowerQuantileEndpoint(range.lower());
        }
        if (probability == (upperTail ? 0.0 : 1.0)) {
            return upperQuantileEndpoint(range.upper());
        }

        double seed = initialContinuousGuess(distribution, guess, range);
        double residual = quantileValue(distribution, probability, seed, upperTail);
        if (residual == 0.0) {
            return seed;
        }

        double step = initialStep(distribution, seed, range, standardDeviation);
        boolean fromBelow = residual < 0.0;
        double current = seed;
        for (int index = 0; index < BRACKET_ITERATIONS; index++) {
            double next = fromBelow ? nextUpper(current, step, range.upper()) : nextLower(current, step, range.lower());
            double value = quantileValue(distribution, probability, next, upperTail);
            if (fromBelow ? value >= 0.0 : value <= 0.0) {
                if (current == next) {
                    return current;
                }
                // The clamped seed is the last point on the starting side of the bracket.
                return RootIterators.newtonRaphsonIterate(
                    upperTail ? StatisticsQuantileSupport::upperTailEvaluation : StatisticsQuantileSupport::lowerTailEvaluation,
                    distribution, probability, new Double2(residual, distribution.pdf(current)),
                    current, fromBelow ? current : next, fromBelow ? next : current,
                    ROOT_BITS, ROOT_ITERATIONS, upperTail ? "continuousUpperTailQuantile" : "continuousQuantile"
                );
            }
            current = next;
            residual = value;
            step *= 2.0;
        }
        throw new ArithmeticException("Unable to bracket continuous quantile root");
    }

    static boolean atCountOrigin(double probability, boolean upperTail, String distribution) {
        Distributions.validateProbability(probability);
        if (probability == (upperTail ? 0.0 : 1.0)) {
            String method = upperTail ? "quantileUpperTail" : "quantile";
            throw new ArithmeticException(distribution + "." + method + " overflow: probability=" + probability);
        }
        return probability == (upperTail ? 1.0 : 0.0);
    }

    static double discreteQuantile(DiscreteDistribution distribution, double probability) {
        return discreteQuantile(distribution, probability, false);
    }

    static double discreteUpperTailQuantile(DiscreteDistribution distribution, double probability) {
        return discreteQuantile(distribution, probability, true);
    }

    private static double discreteQuantile(DiscreteDistribution distribution, double probability, boolean upperTail) {
        Distributions.validateProbability(probability);
        Double2 range = distribution.range();
        if (probability == (upperTail ? 1.0 : 0.0)) {
            return lowerQuantileEndpoint(range.lower());
        }
        if (probability == (upperTail ? 0.0 : 1.0)) {
            return upperQuantileEndpoint(range.upper());
        }

        Double2 support = distribution.support();
        long lower = ceilToLong(support.lower());
        long upper = initialDiscreteUpperBound(distribution, support);
        while (!reached(distribution, upper, probability, upperTail)) {
            if (upper == Long.MAX_VALUE) {
                return Double.POSITIVE_INFINITY;
            }
            lower = upper + 1L;
            upper = upper >= Long.MAX_VALUE / 2L ? Long.MAX_VALUE : upper * 2L;
        }

        // The upper bound qualifies and all points below lower fail, including
        // on flat stretches. Keep equality on the left of the split.
        while (lower < upper) {
            long midpoint = lower + ((upper - lower) >>> 1);
            if (reached(distribution, midpoint, probability, upperTail)) {
                upper = midpoint;
            } else {
                lower = midpoint + 1L;
            }
        }
        return lower;
    }

    static boolean reached(DiscreteDistribution distribution, double x, double probability, boolean upperTail) {
        if (probability <= 0.5) {
            return upperTail ? distribution.ccdf(x) <= probability : distribution.cdf(x) >= probability;
        }
        double target = 1.0 - probability;
        double tail = upperTail ? distribution.cdf(x) : distribution.ccdf(x);
        if (upperTail ? tail >= target : tail <= target) {
            return true;
        }
        // Independent evaluations can round opposite ways at an exact jump.
        // Never let a rounded, nearly unit CDF mask a far-tail difference.
        return Math.abs(tail - target) <= 16.0 * Math.ulp(target)
            && (upperTail ? distribution.ccdf(x) : distribution.cdf(x)) == probability;
    }

    private static double quantileValue(ContinuousDistribution distribution, double probability,
                                        double x, boolean upperTail) {
        return upperTail ? probability - distribution.ccdf(x) : distribution.cdf(x) - probability;
    }

    private static Double2 lowerTailEvaluation(ContinuousDistribution distribution, double probability, double x) {
        return new Double2(distribution.cdf(x) - probability, distribution.pdf(x));
    }

    private static Double2 upperTailEvaluation(ContinuousDistribution distribution, double probability, double x) {
        return new Double2(probability - distribution.ccdf(x), distribution.pdf(x));
    }

    private static double initialContinuousGuess(ContinuousDistribution distribution,
                                                 double guess,
                                                 Double2 range) {
        if (Double.isFinite(guess) && guess >= range.lower() && guess <= range.upper()) {
            return guess;
        }
        try {
            double mean = distribution.mean();
            if (Double.isFinite(mean) && mean >= range.lower() && mean <= range.upper()) {
                return mean;
            }
        } catch (ArithmeticException ignored) {
        }
        if (Double.isFinite(range.lower()) && Double.isFinite(range.upper())) {
            return 0.5 * (range.lower() + range.upper());
        }
        if (Double.isFinite(range.lower()) && range.lower() >= 0.0) {
            return Math.max(1.0, range.lower());
        }
        if (Double.isFinite(range.upper()) && range.upper() <= 0.0) {
            return Math.min(-1.0, range.upper());
        }
        return 0.0;
    }

    private static double initialStep(ContinuousDistribution distribution,
                                      double seed,
                                      Double2 range,
                                      double standardDeviation) {
        if (Double.isNaN(standardDeviation)) {
            try {
                standardDeviation = distribution.standardDeviation();
            } catch (ArithmeticException ignored) {
            }
        }
        double step = Double.isFinite(standardDeviation) && standardDeviation > 0.0 ? standardDeviation : 1.0;
        if (Double.isFinite(seed)) {
            step = Math.max(step, Math.max(Math.ulp(seed) * 16.0, Math.abs(seed) * 0.25));
        }
        if (Double.isFinite(range.lower()) && Double.isFinite(range.upper())) {
            step = Math.min(step, 0.25 * (range.upper() - range.lower()));
        }
        return Math.max(step, Double.MIN_NORMAL * 16.0);
    }

    private static double nextUpper(double current, double step, double upperBound) {
        if (Double.isFinite(upperBound)) {
            return Math.min(upperBound, current + step);
        }
        double next = current + step;
        if (!Double.isFinite(next)) {
            return Double.MAX_VALUE / 4.0;
        }
        return next;
    }

    private static double nextLower(double current, double step, double lowerBound) {
        if (Double.isFinite(lowerBound)) {
            return Math.max(lowerBound, current - step);
        }
        double next = current - step;
        if (!Double.isFinite(next)) {
            return -Double.MAX_VALUE / 4.0;
        }
        return next;
    }

    private static long initialDiscreteUpperBound(DiscreteDistribution distribution, Double2 support) {
        if (support.upper() < Double.MAX_VALUE) {
            return floorToLong(support.upper());
        }
        long lower = ceilToLong(support.lower());
        long upper = Math.max(1L, lower);
        try {
            double mean = distribution.mean();
            if (Double.isFinite(mean)) {
                upper = Math.max(upper, ceilToLong(mean));
            }
        } catch (ArithmeticException ignored) {
        }
        return upper;
    }

    private static long ceilToLong(double value) {
        if (value <= Long.MIN_VALUE) {
            return Long.MIN_VALUE;
        }
        if (value >= Long.MAX_VALUE) {
            return Long.MAX_VALUE;
        }
        return (long) Math.ceil(value);
    }

    private static long floorToLong(double value) {
        if (value <= Long.MIN_VALUE) {
            return Long.MIN_VALUE;
        }
        if (value >= Long.MAX_VALUE) {
            return Long.MAX_VALUE;
        }
        return (long) Math.floor(value);
    }

    private static double lowerQuantileEndpoint(double lower) {
        return lower == -Double.MAX_VALUE ? Double.NEGATIVE_INFINITY : lower;
    }

    private static double upperQuantileEndpoint(double upper) {
        return upper == Double.MAX_VALUE ? Double.POSITIVE_INFINITY : upper;
    }
}