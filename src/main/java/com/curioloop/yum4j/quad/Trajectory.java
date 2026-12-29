/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad;

import com.curioloop.yum4j.quad.ode.IVPIntegral;
import com.curioloop.yum4j.quad.ode.ODEEvent;

/**
 * Result of an ODE initial value problem integration performed by {@link IVPIntegral}.
 *
 * <p>Carries:
 * <ul>
 *   <li>{@link #timeSeries()} — time points and corresponding state vectors.</li>
 *   <li>{@link #denseOutput()} — piecewise polynomial interpolant (non-null only when
 *       {@link IVPIntegral#denseOutput(boolean) denseOutput(true)} was requested).</li>
 *   <li>{@link #events()} — per-detector event records (non-null only when detectors were registered).</li>
 *   <li>Solver statistics: {@link #functionEvaluations()}, {@link #jacobianEvaluations()},
 *       {@link #luDecompositions()}.</li>
 * </ul>
 * </p>
 *
 * <p>Use {@link #status()} for the detailed termination reason.</p>
 */
public value record Trajectory(
    /* Termination status. */
    Status status,
    /* Total number of RHS function evaluations. */
    int functionEvaluations,
    /* Total number of Jacobian evaluations (0 for explicit methods). */
    int jacobianEvaluations,
    /* Total number of LU factorizations (0 for explicit methods). */
    int luDecompositions,
    /* Time-series output (always non-null). */
    TimeSeries timeSeries,
    /*
     * Dense-output interpolant, or {@code null} when not requested or no step was accepted.
     * Request via {@link IVPIntegral#denseOutput(boolean) denseOutput(true)}.
     */
    DenseOutput denseOutput,
    /*
     * Per-detector event records: {@code events[i][j]} is the j-th occurrence of the i-th
     * {@link ODEEvent}.  {@code null} when no detectors were registered.
     */
    EventPoint[][] events) {

    // -----------------------------------------------------------------------
    // Status
    // -----------------------------------------------------------------------

    /**
     * Integration termination status.
     *
     * <p>Statuses with {@link #error()} == false indicate the integration produced
     * a usable result.  {@link #FAILED} indicates a hard numerical failure.</p>
     */
    public enum Status {

        /** Solver successfully reached the end of the integration interval. */
        SUCCESS(0, "Solver successfully reached the end of the integration interval", null),

        /** A terminal event occurred before the end of the interval. */
        EVENT(1, "A terminal event occurred before the end of the interval", null),

        /** Integration step failed due to a tiny step or a non-finite numerical result. */
        FAILED(-1, "Integration step failed: step size too small or non-finite result",
               "Consider relaxing tolerances or checking for stiff behaviour");

        private final int    code;
        private final String description;
        private final String suggestion;

        Status(int code, String description, String suggestion) {
            this.code        = code;
            this.description = description;
            this.suggestion  = suggestion;
        }

        /** Numeric status code ({@code 0} = success, {@code 1} = event, {@code -1} = failed). */
        public int    code()        { return code; }
        /** Human-readable description of this status. */
        public String description() { return description; }
        /** Suggested remediation, or {@code null} when not applicable. */
        public String suggestion()  { return suggestion; }
        /** Returns {@code true} for hard numerical failures ({@code code < 0}). */
        public boolean error()      { return code < 0; }

        /**
         * Returns the status whose code matches {@code code},
         * or {@link #FAILED} if no match is found.
         */
        public static Status of(int code) {
            return switch (code) {
                case 0 -> SUCCESS;
                case 1 -> EVENT;
                default -> FAILED;
            };
        }
    }

    // -----------------------------------------------------------------------
    // TimeSeries
    // -----------------------------------------------------------------------

    /**
     * Time-series output: the sequence of time points and corresponding state vectors
     * produced by the integration.
     *
     * <p>State data is stored column-major so that all values of a single equation
     * across all time points are contiguous in memory:
     * <pre>
     *   y[i * length + j]  =  value of equation i at time point j
     * </pre>
     * This layout matches scipy's {@code sol.y} and is efficient for per-equation analysis.</p>
     */
    public value record TimeSeries(
        /*
         * Time point sequence.
         * Monotonically increasing (forward) or decreasing (backward).
         */
        double[] t,
        /*
         * State data, column-major: {@code y[i*t.length + j]} = value of equation i at time point j.
         * Total length = {@link #dim()} × {@code t.length}.
         */
        double[] y,
        /* Number of equations (state dimension). */
        int dim) {
    }

    // -----------------------------------------------------------------------
    // EventPoint
    // -----------------------------------------------------------------------

    /**
     * Immutable record of a single event occurrence detected during integration.
     *
     * <p>The event time {@link #t()} is located precisely using Brent's method within the
     * step interval where the sign change was detected. The state {@link #y()} is obtained
     * by interpolating the dense output at that time.</p>
     *
     * <p>All detected events are collected in {@link Trajectory#events()}:
     * {@code events[i][j]} is the j-th occurrence of the i-th {@link ODEEvent}.</p>
     */
    public value record EventPoint(
        /* Precisely located event time. */
        double t,
        /* Interpolated state vector at the event time, length n. */
        double[] y) {
    }

    // -----------------------------------------------------------------------
    // DenseOutput
    // -----------------------------------------------------------------------

    /**
     * Piecewise polynomial dense-output interpolant built from per-step coefficient snapshots.
     *
     * <p>Queries binary-search the step endpoints in integration order, then evaluate
     * the method-specific polynomial directly from the saved block. Queries need not
     * coincide with the discrete output points in {@link TimeSeries}.</p>
     *
     * <p>Snapshots are independent of the integration workspace. The valid interval
     * ends at the actual stopping time, including a terminal event.</p>
     *
     * <p>Only available when {@link IVPIntegral#denseOutput(boolean) denseOutput(true)} was set.</p>
     */
    public abstract static class DenseOutput {
        /**
         * Evaluates the interpolated solution at time {@code t}, writing the result into {@code out}.
         * Zero allocation.
         *
         * @param t   query time between the initial and actual stopping times, inclusive
         * @param out output array of length ≥ n, written in-place
         * @throws IllegalArgumentException if {@code t} is out of range or {@code out} is too short
         */
        public abstract void interpolate(double t, double[] out);
    }

}
