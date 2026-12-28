/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.ode.rk;

import com.curioloop.yum4j.quad.ode.IVPPool;

import java.util.Arrays;

/**
 * Workspace for RK23, RK45 and DOP853. Ordinary steps need only the stage slopes
 * and one state-sized scratch vector. Interpolation storage is allocated on first use.
 */
public class RungeKuttaPool extends IVPPool {
    /**
     * Row-major slopes: {@code K[s*n + i]} is component i of stage s.
     * Rows 0 and {@code stages} hold the start and endpoint derivatives.
     * DOP853 appends its three extra stages after the endpoint row.
     */
    double[] K;

    /**
     * Error scaling vector during trial steps. Once the error test passes, the same
     * storage holds the starting state until all interpolation for this step is done.
     */
    double[] yOld;

    void ensure(int stages, int n) {
        int size = (stages + 1) * n;
        if (K == null || K.length < size) K = new double[size];
        if (yOld == null || yOld.length < n) yOld = new double[n];
    }

    /** Preserve the accepted stage slopes when extending K for the first DOP853 query. */
    void ensureInterpolation(ButcherTableau tab) {
        int size = tab.interpOrder * n;
        if (interpCoeffs == null || interpCoeffs.length < size) interpCoeffs = new double[size];
        int extended = tab.nStagesExtended * n;
        if (K.length < extended) K = Arrays.copyOf(K, extended);
    }
}
