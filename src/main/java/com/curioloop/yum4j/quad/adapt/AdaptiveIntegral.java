/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.adapt;
import java.util.Objects;

import com.curioloop.yum4j.quad.Checks;
import com.curioloop.yum4j.quad.Integral;
import com.curioloop.yum4j.quad.Quadrature;

import java.util.function.DoubleUnaryOperator;

/**
 * Builder for adaptive Gauss-Kronrod (GK15) quadrature on a finite interval.
 *
 * <p>GK15 bisects the interval with the largest error first; Lobatto refines
 * recursively. Both require the global error estimate to satisfy
 * {@code totalError ≤ max(absTol, relTol·|I|)} before reporting convergence.</p>
 *
 * <p>Optional breakpoints split the domain into segments before adaptation begins,
 * which is useful for integrands with known discontinuities.</p>
 *
 * <p>Minimum required setters: {@code .function()}, {@code .bounds()}, {@code .tolerances()}.</p>
 */
public class AdaptiveIntegral implements Integral<Quadrature, AdaptivePool> {

    private static final double[] NO_BREAKPOINTS = {};

    private DoubleUnaryOperator function;
    private double min = Double.NaN;
    private double max = Double.NaN;
    private double absTol = 1e-10;
    private double relTol = 1e-10;
    private int maxSubdivisions = Checks.DEFAULT_MAX_SUBDIVISIONS;
    private int maxEvaluations = Checks.DEFAULT_MAX_EVALUATIONS;
    private double[] breakpoints = NO_BREAKPOINTS;
    private AdaptiveRule rule = AdaptiveRule.GK15;
    private transient AdaptivePool workspace;

    public AdaptiveIntegral() {}

    public AdaptiveIntegral function(DoubleUnaryOperator function) {
        this.function = function;
        return this;
    }

    /** Sets the integration interval. Both bounds must be finite with {@code min < max}. */
    public AdaptiveIntegral bounds(double min, double max) {
        this.min = min;
        this.max = max;
        return this;
    }

    /**
     * Sets absolute and relative tolerances.
     * Convergence is declared when {@code totalError ≤ max(absTol, relTol·|I|)}.
     * Both must be finite and at least one must be positive.
     */
    public AdaptiveIntegral tolerances(double absTol, double relTol) {
        Checks.validateTolerances(absTol, relTol);
        this.absTol = absTol;
        this.relTol = relTol;
        return this;
    }

    /** Sets the subdivision limit per segment (default {@value Checks#DEFAULT_MAX_SUBDIVISIONS}). */
    public AdaptiveIntegral maxSubdivisions(int maxSubdivisions) {
        if (maxSubdivisions <= 0) throw new IllegalArgumentException("maxSubdivisions must be > 0");
        this.maxSubdivisions = maxSubdivisions;
        return this;
    }

    /** Sets the maximum total function evaluations (default {@value Checks#DEFAULT_MAX_EVALUATIONS}). */
    public AdaptiveIntegral maxEvaluations(int maxEvaluations) {
        if (maxEvaluations <= 0) throw new IllegalArgumentException("maxEvaluations must be > 0");
        this.maxEvaluations = maxEvaluations;
        return this;
    }

    /**
     * Sets interior breakpoints that split the domain before adaptation.
     * The points are copied, sorted and deduplicated here. Each must be
     * strictly inside {@code (min, max)} when the integral is evaluated.
     * Useful for integrands with known discontinuities or sharp features.
     * Lobatto samples each interior boundary from the corresponding side.
     */
    public AdaptiveIntegral breakpoints(double... breakpoints) {
        this.breakpoints = Checks.validateBreakpoints(breakpoints, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY);
        return this;
    }

    /**
     * Sets the underlying quadrature rule (default {@link AdaptiveRule#GK15}).
     *
     * <p>Use {@link AdaptiveRule#GAUSS_LOBATTO} when function evaluations are expensive:
     * the 4-point Gauss-Lobatto rule reuses endpoint values across bisections,
     * requiring 5 new evaluations per bisection instead of 30 for GK15.</p>
     */
    public AdaptiveIntegral rule(AdaptiveRule rule) {
        Objects.requireNonNull(rule, "rule must not be null");
        this.rule = rule;
        return this;
    }

    @Override
    public Quadrature integrate(AdaptivePool workspace) {
        Checks.validateFunction(function);
        Checks.validateFiniteInterval(min, max);
        if (breakpoints.length != 0 && (breakpoints[0] <= min || breakpoints[breakpoints.length - 1] >= max))
            throw new IllegalArgumentException("breakpoints must lie strictly inside (min, max)");
        Checks.validateAdaptiveLimits(maxSubdivisions, maxEvaluations);
        if (workspace == null) {
            if (this.workspace == null) this.workspace = new AdaptivePool();
            workspace = this.workspace;
        }
        AdaptivePool pool = workspace.ensure(maxSubdivisions);
        return integrate(function, min, max, breakpoints, absTol, relTol, maxSubdivisions, maxEvaluations, pool, rule);
    }

    /**
     * Executes adaptive GK15 quadrature, splitting at any provided breakpoints.
     *
     * <p>When breakpoints are present the absolute tolerance is consumed as a running
     * global budget across segments, while the relative tolerance remains unchanged.
     * If a segment fails before the last one, the incomplete integral is reported as NaN.</p>
     *
     * @param f              integrand
     * @param min            lower bound
     * @param max            upper bound
     * @param points         interior breakpoints (may be null or empty)
     * @param absTol         absolute tolerance
     * @param relTol         relative tolerance
     * @param maxSubdivisions maximum sub-intervals per segment
     * @param maxEvaluations  maximum function evaluations across all segments
     * @param pool           reusable workspace
     */
    public static Quadrature integrate(DoubleUnaryOperator f, double min, double max,
                                       double[] points, double absTol, double relTol,
                                       int maxSubdivisions, int maxEvaluations,
                                       AdaptivePool pool) {
        Checks.validateTolerances(absTol, relTol);
        return integrate(f, min, max, Checks.validateBreakpoints(points, min, max),
                absTol, relTol, maxSubdivisions, maxEvaluations, pool, AdaptiveRule.GK15);
    }

    private static Quadrature integrate(DoubleUnaryOperator f, double min, double max,
                                        double[] internalPoints, double absTol, double relTol,
                                        int maxSubdivisions, int maxEvaluations,
                                        AdaptivePool pool, AdaptiveRule rule) {
        if (internalPoints.length == 0 && rule == AdaptiveRule.GK15) {
            Quadrature.Status status = GK15Core.integrate(f, min, max, absTol, relTol,
                    maxSubdivisions, maxEvaluations, pool);
            return new Quadrature(pool.resultValue, pool.resultError, status,
                    pool.resultIterations, pool.resultEvaluations);
        }
        double totalValue = 0.0, totalError = 0.0;
        int totalIterations = 0, totalEvaluations = 0;
        int remainingEvaluations = maxEvaluations;
        int segmentCount = internalPoints.length + 1;
        double remainingAbsTol = absTol;
        double left = min;

        for (int i = 0; i < segmentCount; i++) {
            double right = i == internalPoints.length ? max : internalPoints[i];
            int segmentsLeft = segmentCount - i;
            double segmentAbsTol = absTol > 0.0 ? remainingAbsTol / segmentsLeft : 0.0;
            Quadrature.Status status = rule == AdaptiveRule.GAUSS_LOBATTO
                    ? GaussLobattoCore.integrate(f, left, right, segmentAbsTol, relTol,
                            maxSubdivisions, remainingEvaluations, pool, i > 0, segmentsLeft > 1)
                    : GK15Core.integrate(f, left, right, segmentAbsTol, relTol,
                            maxSubdivisions, remainingEvaluations, pool);

            totalValue      += pool.resultValue;
            totalError      += pool.resultError;
            totalIterations += pool.resultIterations;
            totalEvaluations += pool.resultEvaluations;
            remainingEvaluations  -= pool.resultEvaluations;
            if (absTol > 0.0) {
                remainingAbsTol = Math.max(0.0, remainingAbsTol - Math.max(0.0, pool.resultError));
            }

            if (!status.converged()) {
                if (segmentsLeft > 1)
                    return new Quadrature(Double.NaN, Double.NaN, status, totalIterations, totalEvaluations);
                return new Quadrature(totalValue, totalError, status, totalIterations, totalEvaluations);
            }
            if (!Double.isFinite(totalValue) || !Double.isFinite(totalError))
                return new Quadrature(Double.NaN, Double.NaN, Quadrature.Status.ABNORMAL_TERMINATION,
                        totalIterations, totalEvaluations);
            left = right;
        }
        Quadrature.Status status = totalError <= tolerance(absTol, relTol, totalValue)
                ? Quadrature.Status.CONVERGED
                : Quadrature.Status.ROUND_OFF_DETECTED;
        return new Quadrature(totalValue, totalError, status, totalIterations, totalEvaluations);
    }

    /**
     * Integrates a single segment [min, max] via GK15, writing results into pool.
     * Returns the status; callers read value/error/iterations/evaluations from pool.
     */
    public static Quadrature.Status integrateSegment(DoubleUnaryOperator f, double min, double max,
                                                     double absTol, double relTol,
                                                     int maxSubdivisions, int maxEvaluations,
                                                     AdaptivePool pool) {
        Checks.validateTolerances(absTol, relTol);
        return GK15Core.integrate(f, min, max, absTol, relTol, maxSubdivisions, maxEvaluations, pool);
    }

    private static double tolerance(double absTol, double relTol, double estimate) {
        return Math.max(absTol, relTol * Math.abs(estimate));
    }
}
