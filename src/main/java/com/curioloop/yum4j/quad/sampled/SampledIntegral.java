/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.sampled;
import java.util.Objects;

import com.curioloop.yum4j.quad.Integral;

import java.util.function.DoubleUnaryOperator;

/**
 * Builder for integrating one-dimensional sampled data, returning a scalar total.
 *
 * <p>Set the data via {@link #samples(double[])} (equally spaced, dx=1),
 * {@link #samples(double[], double)} (equally spaced with given dx), or
 * {@link #samples(double[], double[])} (explicit x-coordinates, must be strictly increasing).
 * Then choose the integration rule and call {@link #integrate()}.</p>
 *
 * <p>Available rules (see {@link SampledRule}):</p>
 * <ul>
 *   <li>TRAPEZOIDAL — composite trapezoidal rule, O(h²) accuracy</li>
 *   <li>SIMPSON     — composite Simpson's rule, O(h⁴) accuracy for odd sample counts;
 *                     uses a corrected end-panel for even counts</li>
 *   <li>ROMBERG     — Richardson-extrapolated trapezoidal rule;
 *                     requires sample count 2^k+1 (equally spaced only)</li>
 * </ul>
 */
public class SampledIntegral implements Integral<Double, Void> {

    private double[] x;      // null → equally spaced
    private double[] y;
    private double dx = 1.0;
    private SampledRule rule = SampledRule.TRAPEZOIDAL;

    // function-based path (zero allocation for TRAPEZOIDAL and SIMPSON)
    private DoubleUnaryOperator function;
    private double fnMin = Double.NaN;
    private double fnMax = Double.NaN;
    private int fnPoints;

    public SampledIntegral() {}

    /** Sets equally spaced sample values with spacing {@code dx = 1}. */
    public SampledIntegral samples(double[] y) {
        return samples(y, 1.0);
    }

    /** Sets equally spaced sample values with the given spacing. */
    public SampledIntegral samples(double[] y, double dx) {
        this.function = null;
        this.y = y;
        this.x = null;
        this.dx = dx;
        return this;
    }

    /** Sets sample values at explicit coordinates (must be strictly increasing). */
    public SampledIntegral samples(double[] x, double[] y) {
        this.function = null;
        this.x = x;
        this.y = y;
        return this;
    }

    /** Sets the integration rule. */
    public SampledIntegral rule(SampledRule rule) {
        Objects.requireNonNull(rule, "rule must not be null");
        this.rule = rule;
        return this;
    }

    /**
     * Sets a function to be sampled at {@code n} equally spaced points over {@code [a, b]}.
     *
     * <p>For TRAPEZOIDAL and SIMPSON rules this path is zero-allocation: the function
     * is evaluated once per point and the running sum is accumulated directly.
     * ROMBERG visits endpoints first, then the new points on each nested grid,
     * keeping one extrapolation row of size O(log n).</p>
     *
     * @param f      integrand
     * @param n      number of evaluation points (≥ 2 for TRAPEZOIDAL, ≥ 3 for SIMPSON/ROMBERG)
     * @param a      lower bound
     * @param b      upper bound
     */
    public SampledIntegral function(DoubleUnaryOperator f, int n, double a, double b) {
        Objects.requireNonNull(f, "function must not be null");
        if (n < 2) throw new IllegalArgumentException("n must be >= 2");
        if (!Double.isFinite(a) || !Double.isFinite(b) || !(a < b))
            throw new IllegalArgumentException("bounds must be finite with a < b");
        this.function = f;
        this.fnPoints = n;
        this.fnMin    = a;
        this.fnMax    = b;
        this.x = null; this.y = null; // clear sampled-data path
        return this;
    }

    @Override
    public Double integrate(Void workspace) {
        if (function != null) return integrateFunction();
        switch (rule) {
            case TRAPEZOIDAL: return x != null ? trapezoidalXY() : trapezoidalY();
            case SIMPSON:     return x != null ? simpsonXY()     : simpsonY();
            case ROMBERG:     return rombergY();
            default: throw new IllegalStateException("Unknown rule: " + rule);
        }
    }

    // -----------------------------------------------------------------------
    // Function-based path (zero allocation for TRAPEZOIDAL and SIMPSON)
    // -----------------------------------------------------------------------

    private double integrateFunction() {
        final int n = fnPoints;
        final double h = (fnMax - fnMin) / (n - 1);
        switch (rule) {
            case TRAPEZOIDAL: return trapezoidalFn(n, h);
            case SIMPSON:     return simpsonFn(n, h);
            case ROMBERG:     return romberg(n - 1, h);
            default: throw new IllegalStateException("Unknown rule: " + rule);
        }
    }

    /**
     * Composite trapezoidal rule on equally spaced function evaluations.
     * Zero allocation: h/2·[f(x₀) + 2f(x₁) + ... + 2f(xₙ₋₂) + f(xₙ₋₁)]
     */
    private double trapezoidalFn(int n, double h) {
        if (n < 2) throw new IllegalArgumentException("trapezoidal requires n >= 2");
        double sum = function.applyAsDouble(fnMin) + function.applyAsDouble(fnMax);
        for (int i = 1; i < n - 1; i++)
            sum += 2.0 * function.applyAsDouble(fnMin + i * h);
        return 0.5 * h * sum;
    }

    /**
     * Composite Simpson's rule on equally spaced function evaluations.
     * Zero allocation: h/3·[f(x₀) + 4f(x₁) + 2f(x₂) + 4f(x₃) + ... + f(xₙ)]
     * Requires n to be odd (even number of intervals); if n is even, n+1 points are used.
     */
    private double simpsonFn(int n, double h) {
        if (n < 3) throw new IllegalArgumentException("simpson requires n >= 3");
        // ensure even number of intervals (odd number of points)
        if ((n & 1) == 0) { n++; h = (fnMax - fnMin) / (n - 1); }
        double sum = function.applyAsDouble(fnMin) + function.applyAsDouble(fnMax);
        for (int i = 1; i < n - 1; i++)
            sum += (i % 2 == 0 ? 2.0 : 4.0) * function.applyAsDouble(fnMin + i * h);
        return h / 3.0 * sum;
    }

    // -----------------------------------------------------------------------
    // Trapezoidal
    // -----------------------------------------------------------------------

    private double trapezoidalY() {
        validateSamples(2, "trapezoidal");
        validateDx();
        double sum = 0.0;
        for (int i = 0; i < y.length - 1; i++) sum += y[i] + y[i + 1];
        return 0.5 * dx * sum;
    }

    private double trapezoidalXY() {
        validateCoordinates(2, "trapezoidal");
        double sum = 0.0;
        for (int i = 0; i < x.length - 1; i++)
            sum += 0.5 * (x[i + 1] - x[i]) * (y[i] + y[i + 1]);
        return sum;
    }

    // -----------------------------------------------------------------------
    // Simpson
    // -----------------------------------------------------------------------

    private double simpsonY() {
        validateSamples(3, "simpson");
        validateDx();
        int n = y.length;
        double integral = 0.0;
        for (int i = 1; i < n - 1; i += 2)
            integral += dx / 3.0 * (y[i - 1] + 4.0 * y[i] + y[i + 1]);
        if ((n & 1) == 0)
            integral += dx * (-y[n - 3] + 8.0 * y[n - 2] + 5.0 * y[n - 1]) / 12.0;
        return integral;
    }

    private double simpsonXY() {
        validateCoordinates(3, "simpson");
        int n = x.length;
        double integral = 0.0;
        for (int i = 1; i < n - 1; i += 2) {
            double h0 = x[i] - x[i-1], h1 = x[i+1] - x[i];
            integral += simpsonPanel(h0, h1, y[i-1], y[i], y[i+1]);
        }
        if ((n & 1) == 0) {
            double h0 = x[n-2]-x[n-3], h1 = x[n-1]-x[n-2];
            integral += simpsonHalf(h1, h0, y[n-1], y[n-2], y[n-3]);
        }
        return integral;
    }

    // Use differences about the middle sample to preserve constants on skew grids.
    static double simpsonPanel(double h0, double h1, double a, double b, double c) {
        return (h0 + h1) * (b + (1.0 / 6) * ((2 - h1/h0) * (a-b) + (2 - h0/h1) * (c-b)));
    }

    // Integrate the first interval; reverse both spacings and samples for the last.
    static double simpsonHalf(double h0, double h1, double a, double b, double c) {
        double r = h0 / (h0 + h1);
        return h0 * (b + (1.0 / 6) * ((3 - r) * (a-b) - r * (h0/h1) * (c-b)));
    }

    // -----------------------------------------------------------------------
    // Romberg
    // -----------------------------------------------------------------------

    private double rombergY() {
        validateSamples(3, "romberg");
        int intervals = y.length - 1;
        double spacing = dx;
        if (x == null) {
            validateDx();
        } else {
            validateCoordinates(3, "romberg");
            spacing = (x[intervals] - x[0]) / intervals;
            double tolerance = 4 * Math.ulp(Math.max(Math.abs(x[0]), Math.abs(x[intervals])));
            for (int i = 1; i < intervals; i++) {
                if (!Double.isFinite(spacing) || Math.abs((x[i] - x[0]) - i * spacing) > tolerance)
                    throw new IllegalArgumentException("Romberg requires equally spaced coordinates");
            }
        }
        return romberg(intervals, spacing);
    }

    private double romberg(int intervals, double spacing) {
        if (intervals < 2 || (intervals & (intervals - 1)) != 0)
            throw new IllegalArgumentException("Romberg requires sample count 2^k + 1");
        int levels = Integer.numberOfTrailingZeros(intervals);
        double[] row = new double[levels + 1];
        double h = spacing * intervals;
        row[0] = 0.5 * h * (function == null ? y[0] + y[intervals]
                : function.applyAsDouble(fnMin) + function.applyAsDouble(fnMin + h));

        int step = intervals;
        for (int level = 1; level <= levels; level++) {
            h *= 0.5; step >>= 1;
            double estimate = 0.0;
            if (function == null) {
                for (int j = step; j < intervals; j += step << 1) estimate += y[j];
            } else {
                for (int j = step; j < intervals; j += step << 1)
                    estimate += function.applyAsDouble(fnMin + j * spacing);
            }
            // Append the new trapezoid, then overwrite the previous row right to left.
            row[level] = h * estimate + 0.5 * row[level-1];
            double factor = 4.0;
            for (int i = level - 1; i >= 0; i--) {
                row[i] = (factor * row[i+1] - row[i]) / (factor - 1.0);
                factor *= 4.0;
            }
        }
        return row[0];
    }

    // -----------------------------------------------------------------------
    // Validation
    // -----------------------------------------------------------------------

    private void validateSamples(int min, String method) {
        if (y == null) throw new IllegalStateException("samples not set; call .samples() before .integrate()");
        if (y.length < min) throw new IllegalArgumentException(method + " requires at least " + min + " samples");
    }

    private void validateDx() {
        if (!(dx > 0.0) || !Double.isFinite(dx)) throw new IllegalArgumentException("dx must be > 0 and finite");
    }

    private void validateCoordinates(int min, String method) {
        if (x == null || y == null) throw new IllegalStateException("samples not set; call .samples(x, y) before .integrate()");
        if (x.length != y.length) throw new IllegalArgumentException("x and y must have the same length");
        if (x.length < min) throw new IllegalArgumentException(method + " requires at least " + min + " samples");
        if (!Double.isFinite(x[0]) || !Double.isFinite(x[x.length-1]))
            throw new IllegalArgumentException("x must be finite");
        for (int i = 1; i < x.length; i++)
            if (!(x[i] > x[i-1])) throw new IllegalArgumentException("x must be strictly increasing");
    }
}
