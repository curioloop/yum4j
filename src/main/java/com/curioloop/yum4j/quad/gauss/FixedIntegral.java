/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.gauss;
import java.util.Objects;

import com.curioloop.yum4j.quad.Checks;
import com.curioloop.yum4j.quad.Integral;

import java.util.function.DoubleUnaryOperator;

/**
 * Builder for fixed-point Gauss-Legendre quadrature on a finite interval [min, max].
 *
 * <p>Applies the affine map x = c + h·t (c = (min+max)/2, h = (max−min)/2, t ∈ [−1,1])
 * and evaluates the n-point Legendre rule:
 *   ∫_{min}^{max} f(x) dx ≈ h · Σᵢ wᵢ · f(c + h·tᵢ)
 * where tᵢ and wᵢ are the Legendre nodes and weights on [−1,1].</p>
 *
 * <p>Exact for polynomials of degree ≤ 2n−1.  No error estimate is produced.</p>
 *
 * <p>Minimum required setters: {@code .function()}, {@code .bounds()}, {@code .points()}.</p>
 */
public class FixedIntegral implements Integral<Double, GaussPool> {

    private DoubleUnaryOperator function;
    private double min = Double.NaN;
    private double max = Double.NaN;
    private int points;
    private transient GaussPool workspace;

    public FixedIntegral() {}

    public FixedIntegral function(DoubleUnaryOperator function) {
        this.function = function;
        return this;
    }

    public FixedIntegral bounds(double min, double max) {
        this.min = min;
        this.max = max;
        return this;
    }

    /** Sets the number of quadrature points. Exact for polynomials of degree ≤ 2n−1. */
    public FixedIntegral points(int points) {
        Checks.validatePoints(points);
        this.points = points;
        return this;
    }

    /**
     * Sets the quadrature rule. Only {@link GaussRule#legendre()} is accepted
     * for interval-mapped fixed quadrature; any other rule will throw.
     */
    public FixedIntegral rule(GaussRule rule) {
        Objects.requireNonNull(rule, "rule must not be null");
        if (!(rule instanceof com.curioloop.yum4j.quad.gauss.rule.LegendreRule)) {
            throw new IllegalArgumentException(
                    "fixed quadrature requires a plain-measure rule on [-1, 1]; use GaussRule.legendre()");
        }
        return this;
    }

    @Override
    public Double integrate(GaussPool workspace) {
        Checks.validateFunction(function);
        Checks.validateFiniteInterval(min, max);
        requirePoints();
        double[] arena = workspace == null ? GaussTables.lookup(points, GaussRule.legendre()) : null;
        if (arena == null) {
            if (workspace == null) {
                if (this.workspace == null) this.workspace = new GaussPool();
                workspace = this.workspace;
            }
            arena = workspace.ensure(points, GaussRule.legendre()).arena();
        }

        double center = Checks.midpoint(min, max);
        double halfWidth = Checks.halfWidth(min, max);

        double sum = 0.0;
        double compensation = 0.0;
        for (int i = points - 1; i >= 0; --i) {
            double mappedNode = center + halfWidth * arena[i];
            double term = arena[points + i] * function.applyAsDouble(mappedNode);
            double adjusted = term - compensation;
            double updated = sum + adjusted;
            compensation = (updated - sum) - adjusted;
            sum = updated;
        }
        return halfWidth * sum;
    }

    private void requirePoints() {
        if (points <= 0) throw new IllegalStateException(
                "Missing required parameter: points. Call .points(n) before .integrate().");
    }
}
