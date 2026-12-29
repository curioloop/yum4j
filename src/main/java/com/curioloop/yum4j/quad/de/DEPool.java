/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.de;

import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

/**
 * Reusable workspace for double-exponential quadrature tables.
 *
 * <p>Each rule integrates against two logical table segments:</p>
 * <ul>
 *   <li>base — the shared baked Boost-compatible rows shipped in
 *       {@link DoubleExponentialsTables}</li>
 *   <li>refine — the cached extension block for rows generated beyond the baked depth</li>
 * </ul>
 *
 * <p>The pool stores one mutable refine segment at a time together with the currently selected DE
 * rule. The baked base segment stays shared on {@link DEOpts}. The refine cache can point either
 * to a shared immutable default block or to a workspace-owned extension built for deeper custom
 * requests. Reusing the
 * same pool with a different DE rule replaces the previous refine cache.</p>
 *
 * <p>Pass a single {@code DEPool} to repeated {@link DoubleExponentialIntegral#integrate(DEPool)}
 * or low-level {@link DoubleExponentialCore} calls to avoid rebuilding the refined rows on each
 * integration. A pool is for one active solve at a time.</p>
 */
public final class DEPool {

    DEOpts opts;
    DETable refine;
    int refineRows;
    private FiniteMap finite;

    FiniteMap finiteMap() {
        if (finite == null) finite = new FiniteMap();
        return finite;
    }

    static final class FiniteMap implements DoubleBinaryOperator {
        DoubleUnaryOperator unary;
        DoubleBinaryOperator binary;
        double lower, upper, halfWidth, average, lowerRatio, upperRatio;
        boolean smallLeft, smallRight;

        @Override
        public double applyAsDouble(double z, double zc) {
            if (binary != null) {
                double distance = halfWidth * Math.abs(zc);
                return binary.applyAsDouble(z < 0.0 ? lower + distance : upper - distance, distance);
            }
            double x;
            if (z < -0.5) {
                x = smallLeft ? halfWidth * (lowerRatio - zc) : lower - halfWidth * zc;
            } else if (z > 0.5) {
                x = smallRight ? halfWidth * (upperRatio - zc) : upper - halfWidth * zc;
            } else {
                x = average + halfWidth * z;
            }
            return unary.applyAsDouble(x);
        }
    }

    public DEPool() {
    }

    DETable select(DEOpts opts) {
        if (opts == null) {
            throw new IllegalArgumentException("DE rule cannot be null.");
        }
        if (this.opts != opts) {
            this.opts = opts;
            this.refine = null;
            this.refineRows = 0;
        }
        return opts.baseTable();
    }
}