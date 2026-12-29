package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;
import com.curioloop.yum4j.math.Normal;

import java.util.random.RandomGenerator;

/**
 * {@code Normal(mu, sigma^2)} truncated to the interval {@code [a, b]}.
 * Either bound may be infinite: pass {@link Double#NEGATIVE_INFINITY}
 * for {@code a} to indicate a one-sided {@code (-infinity, b]} interval,
 * and {@link Double#POSITIVE_INFINITY} for {@code b} for {@code [a, +infinity)}.
 *
 * <p>Sampling uses uniform rejection on narrow intervals and otherwise
 * the Robert (1995) rejection algorithm:
 * <ul>
 *   <li>When both bounds are infinite, falls back to a plain
 *       {@link RandomGenerator#nextGaussian()} draw (trivial case).</li>
 *   <li>When {@code alpha <= 0 <= beta} (standardised bounds), uses
 *       standard Normal rejection.</li>
 *   <li>When {@code alpha > 0} (left-truncated far from the mode), uses
 *       an exponential envelope with optimal rate
 *       {@code lambda* = (alpha + sqrt(alpha^2 + 4)) / 2}.</li>
 *   <li>When {@code beta < 0} (right-truncated far below the mode),
 *       reflects the {@code alpha > 0} branch: draws on
 *       {@code [-beta, -alpha]} then negates.</li>
 * </ul>
 */
public value record TruncatedNormalDistribution(double mu, double sigma, double a, double b)
    implements ContinuousDistribution {

    public TruncatedNormalDistribution {
        if (Double.isNaN(mu) || !Double.isFinite(mu)) {
            throw new IllegalArgumentException("mu must be finite: " + mu);
        }
        if (Double.isNaN(sigma) || !(sigma > 0.0) || !Double.isFinite(sigma)) {
            throw new IllegalArgumentException("sigma must be finite and positive: " + sigma);
        }
        if (Double.isNaN(a) || Double.isNaN(b)) {
            throw new IllegalArgumentException(
                "bounds must not be NaN: a=" + a + ", b=" + b
            );
        }
        if (!(a < b)) {
            throw new IllegalArgumentException(
                "require a < b: a=" + a + ", b=" + b
            );
        }
    }

    /** Lower standardised bound {@code (a - mu) / sigma}. */
    private double alpha() {
        return (a - mu) / sigma;
    }

    /** Upper standardised bound {@code (b - mu) / sigma}. */
    private double beta() {
        return (b - mu) / sigma;
    }

    // Gauss-Legendre nodes and weights on [0, 1].
    private static final double[] NODES = {
        .019855071751231884, .10166676129318663, .2372337950418355, .4082826787521751,
        .5917173212478249, .7627662049581645, .8983332387068134, .9801449282487681
    };
    private static final double[] WEIGHTS = {
        .05061426814518813, .11119051722668724, .15685332293894365, .18134189168918099,
        .18134189168918099, .15685332293894365, .11119051722668724, .05061426814518813
    };

    private boolean narrow(double lo, double hi) {
        double width = (hi - lo) / sigma;
        double peak = Math.clamp(mu, lo, hi);
        return width * (1.0 + Math.abs((peak - mu) / sigma)) <= 1.0;
    }

    // Log integral divided by the peak density on [lo, hi], in original units.
    private double logWidth(double lo, double hi) {
        double l = (lo - mu) / sigma;
        double r = (hi - mu) / sigma;
        double width = (hi - lo) / sigma;
        if (narrow(lo, hi)) {
            double peak = Math.clamp(-l, 0.0, width);
            double sum = 0.0;
            for (int i = 0; i < NODES.length; i++) {
                double t = width * NODES[i];
                sum += WEIGHTS[i] * Math.exp(-(t - peak) * (l + 0.5 * (t + peak)));
            }
            return Math.log(hi - lo) + Math.log(sum);
        }
        if (l < 0.0 && r > 0.0) {
            return Math.log(sigma) + Math.log(Normal.cdf(r) - Normal.cdf(l)) - Normal.logPdf(0.0);
        }
        double z = Math.max(l, -r);
        double relative = Math.exp(-width * (z + 0.5 * width));
        return Math.log(sigma) + Math.log(Normal.millsRatio(z) - relative * Normal.millsRatio(Math.max(-l, r)));
    }

    private double logRelativeDensity(double x) {
        double peak = Math.clamp(mu, a, b);
        double dx = (x - peak) / sigma;
        return -dx * ((peak - mu) / sigma + 0.5 * dx);
    }

    @Override
    public Double2 range() {
        return Double2.bound(a, b);
    }

    @Override
    public Double2 support() {
        return Double2.bound(a, b);
    }

    @Override
    public double pdf(double x) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        return Math.exp(logPdf(x));
    }

    @Override
    public double cdf(double x) {
        return probability(x, false, centralMass());
    }

    @Override
    public double ccdf(double x) {
        return probability(x, true, centralMass());
    }

    // A wide interval straddling the mode has an accurately representable
    // mass. Keep a direct path unless the requested numerator cancels.
    private double centralMass() {
        return a <= mu && mu <= b && b - a >= sigma
            ? Normal.cdf(beta()) - Normal.cdf(alpha()) : 0.0;
    }

    private double probability(double x, boolean upper, double mass) {
        if (mass > 0.0 && x > a && x < b) {
            double z = (x - mu) / sigma;
            double tail = upper ? Normal.ccdf(z) : Normal.cdf(z);
            double endpoint = upper ? Normal.ccdf(beta()) : Normal.cdf(alpha());
            if (tail > 2.0 * endpoint) return Math.min(1.0, (tail - endpoint) / mass);
        }
        return Math.exp(logProbability(x, upper));
    }

    @Override
    public double logCdf(double x) {
        return logProbability(x, false);
    }

    @Override
    public double logCcdf(double x) {
        return logProbability(x, true);
    }

    private double logProbability(double x, boolean upper) {
        if (Double.isNaN(x)) {
            throw new IllegalArgumentException("x must not be NaN");
        }
        if (x <= a) return upper ? 0.0 : Double.NEGATIVE_INFINITY;
        if (x >= b) return upper ? Double.NEGATIVE_INFINITY : 0.0;
        // Normalise the two pieces together, retaining even sub-ulp complements.
        double odds = logWidth(x, b) - logWidth(a, x);
        odds += x >= mu ? logRelativeDensity(x) : -logRelativeDensity(x);
        if (upper) odds = -odds;
        return -Math.max(odds, 0.0) - Math.log1p(Math.exp(-Math.abs(odds)));
    }

    @Override
    public double quantile(double probability) {
        return inverse(probability, false);
    }

    @Override
    public double quantileUpperTail(double probability) {
        return inverse(probability, true);
    }

    private double inverse(double p, boolean upper) {
        double left = Normal.cdf(alpha());
        double right = Normal.ccdf(beta());
        return inverse(p, upper, left, right, inverseMass(left, right));
    }

    private double inverseMass(double left, double right) {
        if (narrow(a, b)) return 0.0;
        return alpha() >= 0 ? Normal.ccdf(alpha()) - right : Normal.cdf(beta()) - left;
    }

    private double inverse(double p, boolean upper, double left, double right, double mass) {
        validateProbability(p);
        if (p == 0.0) return upper ? b : a;
        if (p == 1.0) return upper ? a : b;
        if (p > 0.5) {
            p = 1.0 - p;
            upper = !upper;
        }
        // Do not add a tiny probability to a finite endpoint's CDF.
        if (mass > 0.0 && (p >= 1e-6 || Double.isInfinite(upper ? b : a))) {
            double lower = left + (upper ? 1.0 - p : p) * mass;
            double higher = right + (upper ? p : 1.0 - p) * mass;
            if (Math.min(lower, higher) >= Double.MIN_NORMAL) {
                double z = lower <= higher ? Normal.inv(lower) : Normal.invUpperTail(higher);
                return Math.clamp(Math.fma(sigma, z, mu), a, b);
            }
        }
        // Beyond 40 standard deviations from the peak the tail is below MIN_VALUE.
        double peak = Math.clamp(mu, a, b);
        double lo = Math.max(Math.max(a, -Double.MAX_VALUE), Math.fma(-40.0, sigma, peak));
        double hi = Math.min(Math.min(b, Double.MAX_VALUE), Math.fma(40.0, sigma, peak));
        double target = Math.log(p);
        while (true) {
            double x = 0.5 * lo + 0.5 * hi;
            if (x <= lo || x >= hi) return upper ? lo : hi;
            double value = logProbability(x, upper);
            if (value == target) return x;
            if ((value < target) != upper) lo = x;
            else hi = x;
        }
    }

    @Override
    public double mean() {
        return moment(false);
    }

    @Override
    public double variance() {
        return moment(true);
    }

    private double moment(boolean variance) {
        double l = alpha(), r = beta();
        if (l < 0 && r > 0 && !narrow(a, b)) {
            double mass = Normal.cdf(r) - Normal.cdf(l);
            double shift = (Normal.pdf(l) - Normal.pdf(r)) / mass;
            if (!variance) return Math.fma(sigma, shift, mu);
            double left = Double.isInfinite(l) ? 0 : l * Normal.pdf(l);
            double right = Double.isInfinite(r) ? 0 : r * Normal.pdf(r);
            return (1 + (left - right) / mass - shift * shift) * sigma * sigma;
        }
        // Integrate offsets from the nearer endpoint, not differences of large raw moments.
        // Beyond min(10, 50/z) the relative density is at most exp(-50).
        boolean reflect = r < 0;
        double z = reflect ? -r : l;
        double width = (b - a) / sigma;
        double span = Math.min(width, Math.min(10.0, 50.0 / Math.max(1.0, z)));
        int panels = Math.max(1, (int) Math.ceil(span * Math.max(1.0, z)));
        double m0 = 0, m1 = 0, m2 = 0;
        for (int j = 0; j < panels; j++) {
            for (int i = 0; i < NODES.length; i++) {
                double t = (j + NODES[i]) / panels;
                double x = span * t;
                double w = WEIGHTS[i] * Math.exp(-x * (z + 0.5 * x));
                m0 += w;
                m1 += w * t;
                m2 += w * t * t;
            }
        }
        double scale = span == width ? b - a : span * sigma;
        double shift = m1 / m0;
        if (variance) return (m2 / m0 - shift * shift) * scale * scale;
        return Math.fma(reflect ? -scale : scale, shift, reflect ? b : a);
    }

    // ---------------------------------------------------------------
    // Batch / Sampling specialisations
    // ---------------------------------------------------------------

    @Override
    public double logPdf(double x) {
        if (Double.isNaN(x) || x < a || x > b) {
            return Double.NEGATIVE_INFINITY;
        }
        return logRelativeDensity(x) - logWidth(a, b);
    }

    @Override
    public void batch(Metric metric, double[] x, int xOff, int xStride, int n,
                            double[] out, int outOff) {
        if (n == 0) return;
        if (metric == Metric.CDF || metric == Metric.CCDF) {
            double mass = centralMass();
            for (int i = 0; i < n; i++) {
                out[outOff + i] = probability(x[xOff + i * xStride], metric == Metric.CCDF, mass);
            }
        } else if (metric == Metric.QUANTILE) {
            double left = Normal.cdf(alpha());
            double right = Normal.ccdf(beta());
            double mass = inverseMass(left, right);
            for (int i = 0; i < n; i++) {
                out[outOff + i] = inverse(x[xOff + i * xStride], false, left, right, mass);
            }
        } else if (metric == Metric.LOG_PDF || metric == Metric.PDF) {
            final double lo = a;
            final double hi = b;
            final double shift = logWidth(a, b);
            for (int i = 0; i < n; i++) {
                double v = x[xOff + i * xStride];
                double r;
                if (Double.isNaN(v) || v < lo || v > hi) {
                    r = Double.NEGATIVE_INFINITY;
                } else {
                    r = logRelativeDensity(v) - shift;
                }
                if (metric == Metric.PDF && Double.isNaN(v)) {
                    throw new IllegalArgumentException("x must not be NaN");
                }
                out[outOff + i] = metric == Metric.PDF ? Math.exp(r) : r;
            }
        } else {
            ContinuousDistribution.super.batch(metric, x, xOff, xStride, n, out, outOff);
        }
    }

    @Override
    public double sample(RandomGenerator g) {
        if (narrow(a, b)) return drawUniform(g);
        double alpha = alpha();
        double beta = beta();
        double rate = tailRate(alpha, beta);
        return draw(g, alpha, beta, rate);
    }

    @Override
    public void sample(RandomGenerator g, int n, double[] out, int off, int stride) {
        if (n == 0) return;
        if (narrow(a, b)) {
            for (int i = 0; i < n; i++) out[off + i * stride] = drawUniform(g);
            return;
        }
        final double alpha = alpha();
        final double beta = beta();
        final double rate = tailRate(alpha, beta);
        for (int i = 0; i < n; i++) {
            out[off + i * stride] = draw(g, alpha, beta, rate);
        }
    }

    private static double tailRate(double alpha, double beta) {
        double z = Math.max(alpha, -beta);
        return z > 0.0 ? 0.5 * z + Math.hypot(0.5 * z, 1.0) : 0.0;
    }

    private double draw(RandomGenerator g, double alpha, double beta, double rate) {
        if (rate == 0.0) {
            double z;
            do {
                z = g.nextGaussian();
            } while (z < alpha || z > beta);
            return Math.clamp(mu + sigma * z, a, b);
        }
        // Robert's envelope, reflected when beta < 0. Since rate - z = 1/rate,
        // the acceptance test and the sample need only the endpoint offset.
        double width = (b - a) / sigma;
        while (true) {
            double offset = -Math.log(g.nextDouble()) / rate;
            double diff = offset - 1.0 / rate;
            if (g.nextDouble() < Math.exp(-0.5 * diff * diff) && offset <= width) {
                return alpha > 0 ? Math.min(b, Math.fma(sigma, offset, a))
                                 : Math.max(a, Math.fma(-sigma, offset, b));
            }
        }
    }

    private double drawUniform(RandomGenerator g) {
        while (true) {
            double x = Math.fma(b - a, g.nextDouble(), a);
            if (g.nextDouble() <= Math.exp(logRelativeDensity(x))) return x;
        }
    }

    // ---------------------------------------------------------------

    private static void validateProbability(double probability) {
        if (Double.isNaN(probability) || probability < 0.0 || probability > 1.0) {
            throw new IllegalArgumentException("probability must be in [0, 1]: " + probability);
        }
    }
}
