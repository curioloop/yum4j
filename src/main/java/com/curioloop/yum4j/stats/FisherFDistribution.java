package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;

import com.curioloop.yum4j.math.Beta;

/**
 * Boost-style Fisher F distribution object with unified PDF/CDF/quantile access.
 */
public value record FisherFDistribution(double degreesOfFreedom1, double degreesOfFreedom2)
    implements ContinuousDistribution {

    public FisherFDistribution {
        if (!(degreesOfFreedom1 > 0.0) || !Double.isFinite(degreesOfFreedom1)) {
            throw new IllegalArgumentException(
                "degreesOfFreedom1 must be finite and greater than 0.0: " + degreesOfFreedom1
            );
        }
        if (!(degreesOfFreedom2 > 0.0) || !Double.isFinite(degreesOfFreedom2)) {
            throw new IllegalArgumentException(
                "degreesOfFreedom2 must be finite and greater than 0.0: " + degreesOfFreedom2
            );
        }
    }

    @Override
    public Double2 range() {
        return Double2.bound(0.0, Double.MAX_VALUE);
    }

    @Override
    public Double2 support() {
        return Double2.bound(0.0, Double.MAX_VALUE);
    }

    public double pdf(double x) {
        validateX(x);
        if (Double.isInfinite(x)) {
            return 0.0;
        }
        if (x == 0.0) {
            if (degreesOfFreedom1 > 2.0) {
                return 0.0;
            }
            if (degreesOfFreedom1 == 2.0) {
                return 1.0;
            }
            return Double.POSITIVE_INFINITY;
        }

        double ratio = degreesOfFreedom2 / degreesOfFreedom1;
        boolean swap = x > ratio;
        double t = swap ? ratio / x : x / ratio;
        double y = t / (1.0 + t);
        double density = swap
            ? Beta.ibetaDerivative(0.5 * degreesOfFreedom2, 0.5 * degreesOfFreedom1, y)
            : Beta.ibetaDerivative(0.5 * degreesOfFreedom1, 0.5 * degreesOfFreedom2, y);
        // |dy/dx| = y(1-y)/x. Do not square x in the far right tail.
        double result = swap ? (density * y / (1.0 + t)) / x
            : density / (1.0 + t) / (1.0 + t) / ratio;
        return result > 0.0 && Double.isFinite(result) ? result : Math.exp(logPdf(x));
    }

    /**
     * Direct-formula log-pdf:
     * {@code (d1/2)·log(d1/d2) + (d1/2 - 1)·log(x)
     *        - ((d1+d2)/2)·log1p(d1·x/d2) - logBeta(d1/2, d2/2)}.
     *
     * <p>Preserves accuracy in the far right tail where the
     * {@code (1 + d1·x/d2)^(-(d1+d2)/2)} factor in {@link #pdf(double)}
     * underflows to zero.
     */
    @Override
    public double logPdf(double x) {
        validateX(x);
        if (Double.isInfinite(x)) {
            return Double.NEGATIVE_INFINITY;
        }
        if (x == 0.0) {
            if (degreesOfFreedom1 > 2.0) {
                return Double.NEGATIVE_INFINITY;
            }
            if (degreesOfFreedom1 == 2.0) {
                return 0.0;
            }
            return Double.POSITIVE_INFINITY;
        }
        double half1 = 0.5 * degreesOfFreedom1;
        double half2 = 0.5 * degreesOfFreedom2;
        double logX = Math.log(x);
        double logOdds = logX + (Math.log(degreesOfFreedom1) - Math.log(degreesOfFreedom2));
        double correction = Math.log1p(Math.exp(-Math.abs(logOdds)));
        return (logOdds > 0.0 ? -half2 : half1) * logOdds
            - (half1 + half2) * correction - logX - Beta.logBeta(half1, half2);
    }

    public double cdf(double x) {
        validateX(x);
        if (Double.isInfinite(x)) {
            return 1.0;
        }
        return probability(x, false, false);
    }

    public double ccdf(double x) {
        validateX(x);
        if (Double.isInfinite(x)) {
            return 0.0;
        }
        return probability(x, true, false);
    }

    @Override
    public double logCdf(double x) {
        validateX(x);
        return probability(x, false, true);
    }

    @Override
    public double logCcdf(double x) {
        validateX(x);
        return probability(x, true, true);
    }

    private double probability(double x, boolean upper, boolean log) {
        double ratio = degreesOfFreedom2 / degreesOfFreedom1;
        boolean swap = x > ratio;
        double t = swap ? ratio / x : x / ratio;
        double y = t / (1.0 + t);
        double a = 0.5 * (swap ? degreesOfFreedom2 : degreesOfFreedom1);
        double b = 0.5 * (swap ? degreesOfFreedom1 : degreesOfFreedom2);
        if (log) return swap == upper ? Beta.logIbeta(a, b, y) : Beta.logIbetac(a, b, y);
        return swap == upper ? Beta.ibeta(a, b, y) : Beta.ibetac(a, b, y);
    }

    public double quantile(double probability) {
        validateProbability(probability);
        if (probability == 0.0) {
            return 0.0;
        }
        if (probability == 1.0) {
            return Double.POSITIVE_INFINITY;
        }
        return inverseBetaTransform(Beta.ibetaInvComplement(0.5 * degreesOfFreedom1, 0.5 * degreesOfFreedom2, probability));
    }

    public double quantileUpperTail(double probability) {
        validateProbability(probability);
        if (probability == 1.0) {
            return 0.0;
        }
        if (probability == 0.0) {
            return Double.POSITIVE_INFINITY;
        }
        return inverseBetaTransform(Beta.ibetacInvComplement(0.5 * degreesOfFreedom1, 0.5 * degreesOfFreedom2, probability));
    }

    public double mode() {
        if (degreesOfFreedom1 <= 2.0) {
            throw new ArithmeticException(
                "Mode is undefined for degreesOfFreedom1 <= 2: " + degreesOfFreedom1
            );
        }
        return degreesOfFreedom2 * (degreesOfFreedom1 - 2.0)
            / (degreesOfFreedom1 * (degreesOfFreedom2 + 2.0));
    }

    public double median() {
        return quantile(0.5);
    }

    public double mean() {
        if (degreesOfFreedom2 <= 2.0) {
            throw new ArithmeticException(
                "Mean is undefined for degreesOfFreedom2 <= 2: " + degreesOfFreedom2
            );
        }
        return degreesOfFreedom2 / (degreesOfFreedom2 - 2.0);
    }

    public double variance() {
        if (degreesOfFreedom2 <= 4.0) {
            throw new ArithmeticException(
                "Variance is undefined for degreesOfFreedom2 <= 4: " + degreesOfFreedom2
            );
        }
        return 2.0 * degreesOfFreedom2 * degreesOfFreedom2 * (degreesOfFreedom1 + degreesOfFreedom2 - 2.0)
            / (degreesOfFreedom1
            * (degreesOfFreedom2 - 2.0)
            * (degreesOfFreedom2 - 2.0)
            * (degreesOfFreedom2 - 4.0));
    }

    public double skewness() {
        if (degreesOfFreedom2 <= 6.0) {
            throw new ArithmeticException(
                "Skewness is undefined for degreesOfFreedom2 <= 6: " + degreesOfFreedom2
            );
        }
        return (2.0 * degreesOfFreedom1 + degreesOfFreedom2 - 2.0) * Math.sqrt(8.0 * (degreesOfFreedom2 - 4.0))
            / ((degreesOfFreedom2 - 6.0) * Math.sqrt(degreesOfFreedom1 * (degreesOfFreedom1 + degreesOfFreedom2 - 2.0)));
    }

    public double kurtosis() {
        return 3.0 + kurtosisExcess();
    }

    public double kurtosisExcess() {
        if (degreesOfFreedom2 <= 8.0) {
            throw new ArithmeticException(
                "Kurtosis excess is undefined for degreesOfFreedom2 <= 8: " + degreesOfFreedom2
            );
        }
        double numerator = 12.0 * (degreesOfFreedom1 * (5.0 * degreesOfFreedom2 - 22.0)
            * (degreesOfFreedom1 + degreesOfFreedom2 - 2.0)
            + (degreesOfFreedom2 - 4.0) * (degreesOfFreedom2 - 2.0) * (degreesOfFreedom2 - 2.0));
        double denominator = degreesOfFreedom1
            * (degreesOfFreedom2 - 6.0)
            * (degreesOfFreedom2 - 8.0)
            * (degreesOfFreedom1 + degreesOfFreedom2 - 2.0);
        return numerator / denominator;
    }

    private double inverseBetaTransform(Double2 coordinates) {
        return (degreesOfFreedom2 / degreesOfFreedom1) * coordinates._1() / coordinates._2();
    }

    private static void validateX(double x) {
        if (Double.isNaN(x) || x < 0.0) {
            throw new IllegalArgumentException("x must be in [0, +infinity): " + x);
        }
    }

    private static void validateProbability(double probability) {
        if (Double.isNaN(probability) || probability < 0.0 || probability > 1.0) {
            throw new IllegalArgumentException("probability must be in [0, 1]: " + probability);
        }
    }
}