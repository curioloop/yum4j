/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.ode;

import com.curioloop.yum4j.quad.ode.implicit.ImplicitPool;
import com.curioloop.yum4j.quad.ode.rk.RungeKuttaPool;

/**
 * Base workspace class shared by all ODE solvers.
 *
 * <p>Holds the accepted state and derivative separately from trial vectors.
 * The solver may overwrite trial vectors during error estimation, numerical
 * differentiation or interpolation without changing the accepted endpoint.</p>
 *
 * <p>Subclasses ({@link RungeKuttaPool},
 * {@link ImplicitPool}) add method-specific buffers.</p>
 *
 * <p>Workspaces can be pre-allocated and passed to {@link IVPIntegral#integrate(IVPPool)}
 * to avoid repeated allocation when solving many problems of the same size.
 * Returned trajectories own their data. Reuse the pool only after integration
 * returns, never concurrently or from a nested solve in a callback.</p>
 */
public abstract class IVPPool {
    double[] state, derivative;

    /** System dimension (set by {@link #ensureBase}). */
    public int n;

    /** Temporary state vector, length n. Reused across solver internals. */
    public double[] yTmp;

    /** Temporary derivative vector f(t, y), length n. Reused across solver internals. */
    public double[] fTmp;

    // -----------------------------------------------------------------------
    // Live interpolation state
    // -----------------------------------------------------------------------

    /** Start of the previous Radau predictor interval. */
    public double tOld;

    /** End of the previous Radau predictor interval. */
    public double tCur;

    /**
     * Reusable Radau predictor or lazily computed Runge-Kutta coefficients.
     * BDF interpolates directly from its difference table.
     */
    public double[] interpCoeffs;

    /**
     * Ensures base buffers are allocated for a system of dimension {@code n}.
     * Called by subclass {@code ensure(n)} before allocating method-specific buffers.
     *
     * @param n system dimension
     */
    protected void ensureBase(int n) {
        this.n = n;
        // These arrays escape to user callbacks, which may iterate over their entire length.
        if (state == null || state.length != n) {
            state = new double[n];
            derivative = new double[n];
            yTmp = new double[n];
            fTmp = new double[n];
        }
    }
}
