/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.ode;

import com.curioloop.yum4j.quad.Integral;
import com.curioloop.yum4j.quad.Trajectory;
import com.curioloop.yum4j.quad.ode.implicit.BDFCore;
import com.curioloop.yum4j.quad.ode.implicit.BDFPool;
import com.curioloop.yum4j.quad.ode.implicit.RadauCore;
import com.curioloop.yum4j.quad.ode.implicit.RadauPool;
import com.curioloop.yum4j.quad.ode.rk.RungeKuttaCore;
import com.curioloop.yum4j.quad.ode.rk.RungeKuttaPool;

import java.util.Objects;

/**
 * Fluent facade for solving ODE initial value problems, corresponding to scipy {@code solve_ivp}.
 *
 * <p>Solves the IVP:
 * <pre>
 *   dy/dt = f(t, y),   y(t₀) = y₀,   t ∈ [t₀, tf]
 * </pre>
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * Trajectory sol = new IVPIntegral(IVPMethod.RK45)
 *     .equation((t, y, dydt) -> { dydt[0] = -y[0]; })
 *     .bounds(0.0, 5.0)
 *     .initialState(1.0)
 *     .tolerances(1e-6, 1e-9)
 *     .integrate();
 *
 * // Access solution
 * double[] t = sol.timeSeries().t();
 * double[] y = sol.timeSeries().y();   // column-major: y[i*m + j] = equation i at time j
 * }</pre>
 *
 * <h2>Method Selection</h2>
 * <ul>
 *   <li>{@link IVPMethod#RK45} (default) — good general-purpose choice for non-stiff problems.</li>
 *   <li>{@link IVPMethod#RK23} — lower-order, faster for loose tolerances.</li>
 *   <li>{@link IVPMethod#DOP853} — high-order, for smooth problems with tight tolerances.</li>
 *   <li>{@link IVPMethod#BDF} / {@link IVPMethod#Radau} — implicit methods for stiff problems.</li>
 * </ul>
 *
 * @see ODE
 * @see Trajectory
 * @see ODEEvent
 */
public class IVPIntegral implements Integral<Trajectory, IVPPool> {

    // -----------------------------------------------------------------------
    // Required parameters
    // -----------------------------------------------------------------------

    private final IVPMethod method;
    private ODE          equation;      // full ODE with optional analytic Jacobian
    private ODE.Equation rhs;  // RHS-only (no Jacobian); set when user passes ODE.Equation
    private double t0 = Double.NaN, tf = Double.NaN;
    private double[] y0;

    // -----------------------------------------------------------------------
    // Optional parameters (with defaults)
    // -----------------------------------------------------------------------

    private double     rtol     = 1e-3;
    private double[]   atol     = {1e-6};
    private double     maxStep  = Double.MAX_VALUE;
    private double     firstStep = Double.NaN;
    private double[]   evalAt;
    private boolean finalOnly;
    private StepHandler stepHandler;
    private boolean    denseOutput = false;
    private ODEEvent[] eventDetectors;

    public IVPIntegral(IVPMethod method) {
        this.method = Objects.requireNonNull(method);
    }

    // -----------------------------------------------------------------------
    // Builder setters
    // -----------------------------------------------------------------------

    /**
     * Sets the ODE system (RHS + optional analytic Jacobian).
     * Use this overload for stiff problems where an analytic Jacobian is available.
     */
    public IVPIntegral equation(ODE f) { this.equation = f; this.rhs = null; return this; }

    /**
     * Sets the ODE right-hand side as a lambda-friendly {@link ODE.Equation}.
     * The Jacobian will be approximated numerically when needed.
     */
    public IVPIntegral equation(ODE.Equation f) {
        this.rhs = f;
        this.equation = null;
        return this;
    }

    /**
     * Sets the integration interval {@code [t₀, tf]}.
     * Use {@code tf < t0} for backward integration.
     */
    public IVPIntegral bounds(double t0, double tf) { this.t0 = t0; this.tf = tf; return this; }

    /**
     * Sets the initial state {@code y(t₀) = y₀}.
     * The array is copied; the original is not modified.
     */
    public IVPIntegral initialState(double... y0) { this.y0 = y0.clone(); return this; }

    /**
     * Sets relative and absolute tolerances.
     * {@code atol} may be a scalar (applied to all components) or a per-component vector of length n.
     * Default: {@code rtol = 1e-3}, {@code atol = 1e-6}.
     */
    public IVPIntegral tolerances(double rtol, double... atol) {
        if (rtol <= 0) throw new IllegalArgumentException("rtol must be positive");
        for (double a : atol) if (a <= 0) throw new IllegalArgumentException("atol must be positive");
        this.rtol = rtol;
        this.atol = atol.clone();
        return this;
    }

    /**
     * Sets the maximum allowed step size.
     * Default: {@code Double.MAX_VALUE} (no limit).
     */
    public IVPIntegral maxStep(double h) { this.maxStep = h; return this; }

    /**
     * Sets the initial step size.
     * Default: {@code NaN} (auto-estimated via Hairer's formula).
     */
    public IVPIntegral firstStep(double h) { this.firstStep = h; return this; }

    /**
     * Sets specific time points at which the solution is evaluated.
     * Must be monotonically increasing (forward) or decreasing (backward),
     * and lie within {@code [t₀, tf]}.
     * The output {@link Trajectory.TimeSeries} contains only the requested points
     * reached before or at termination. A terminal root is not appended to the grid.
     */
    public IVPIntegral evalAt(double[] ts) { this.evalAt = ts == null ? null : ts.clone(); return this; }

    /**
     * Retains a single time and state: the requested endpoint, a terminal root,
     * or the last accepted state on failure (the initial state if no step succeeded).
     * Incompatible with {@link #evalAt(double[])}. Dense output and event records
     * are independent and still retain their own history when requested.
     */
    public IVPIntegral finalOnly() {
        finalOnly = true;
        return this;
    }

    /** Receives accepted step endpoints synchronously, in integration order. */
    @FunctionalInterface
    public interface StepHandler {
        /**
         * @param t endpoint time, clipped to the root for a terminal event
         * @param state borrowed read-only vector; copy it to retain it after this call
         */
        void accept(double t, double[] state);
    }

    /**
     * Streams accepted endpoints, excluding the initial state and rejected trials.
     * Without a grid, the returned time series contains only the last reached state.
     * With {@link #evalAt(double[])}, the grid controls the result, not callback timing.
     */
    public IVPIntegral onStep(StepHandler handler) {
        stepHandler = Objects.requireNonNull(handler);
        return this;
    }

    /**
     * Enables or disables dense output.
     * When enabled and at least one step succeeds, {@link Trajectory#denseOutput()}
     * provides a piecewise polynomial from the initial time to the actual stopping time.
     */
    public IVPIntegral denseOutput(boolean b) { this.denseOutput = b; return this; }

    /**
     * Registers event detectors to monitor during integration.
     * Each detector defines a scalar indicator function whose zero crossings are detected.
     */
    public IVPIntegral detectors(ODEEvent... ds) { this.eventDetectors = ds; return this; }

    // -----------------------------------------------------------------------
    // integrate
    // -----------------------------------------------------------------------

    /** Integrates using a freshly allocated workspace. */
    public Trajectory integrate() { return integrate(null); }

    /**
     * Returns a pre-allocated workspace for the given method.
     * Pass to {@link #integrate(IVPPool)} to avoid repeated allocation across multiple solves.
     *
     * @param method solver method
     * @return a fresh, empty workspace of the appropriate type
     */
    public static IVPPool workspace(IVPMethod method) {
        switch (method) {
            case RK23: case RK45: case DOP853: return new RungeKuttaPool();
            case BDF:   return new BDFPool();
            case Radau: return new RadauPool();
            default: throw new IllegalArgumentException("Unknown method: " + method);
        }
    }

    /**
     * Integrates using the provided workspace (or allocates one if {@code null}).
     *
     * <p>Passing a pre-allocated workspace avoids repeated allocation when solving
     * many problems of the same size and method.</p>
     *
     * @param workspace pre-allocated workspace matching the chosen method, or {@code null}
     * @return integration result
     * @throws IllegalStateException    if required parameters are missing
     * @throws IllegalArgumentException if parameters are invalid
     */
    @Override
    public Trajectory integrate(IVPPool workspace) {
        // Validate parameters
        if (equation == null && rhs == null) throw new IllegalStateException("equation is required");
        if (Double.isNaN(t0) || Double.isNaN(tf)) throw new IllegalStateException("bounds(t0, tf) is required");
        if (y0 == null) throw new IllegalStateException("initialState is required");
        if (y0.length == 0) throw new IllegalArgumentException("initialState must not be empty");
        if (finalOnly && evalAt != null) throw new IllegalArgumentException("finalOnly and evalAt are mutually exclusive");
        if (t0 == tf) throw new IllegalArgumentException("t0 must not equal tf");
        if (rtol <= 0 || atol[0] <= 0) throw new IllegalArgumentException("rtol and atol must be positive");
        if (atol.length != 1 && atol.length != y0.length)
            throw new IllegalArgumentException(
                    "atol length must be 1 (scalar) or match system dimension " + y0.length + ", got " + atol.length);
        validateEvalAt();

        // Create solver
        IVPCore<?> solver = createSolver(workspace);

        // Initialize event handler
        EventHandler eventHandler = (eventDetectors != null && eventDetectors.length > 0)
                ? new EventHandler(eventDetectors, t0, y0) : null;

        int n = y0.length;
        boolean forward = tf > t0;
        StepBuffer steps = evalAt == null && !finalOnly && stepHandler == null ? new StepBuffer(n, false) : null;
        GridOutput grid = evalAt == null ? null : new GridOutput(n, evalAt);
        StepBuffer.History history = null;
        if (steps != null) steps.add(t0, y0);
        if (grid != null && evalAt.length > 0 && evalAt[0] == t0) grid.add(y0);

        int status = 0;
        double end = t0;
        double[] state = solver.y;
        while (forward ? end < tf : end > tf) {
            if (!solver.step()) { status = -1; break; }
            // Locate terminal roots before emitting samples from a step that may overshoot.
            Trajectory.EventPoint terminal = eventHandler == null ? null
                    : eventHandler.process(solver, solver.tOld, solver.t, solver.y);
            end = terminal == null ? solver.t : terminal.t();
            state = terminal == null ? solver.y : terminal.y();
            if (steps != null) steps.add(end, state);
            if (grid != null) {
                while (grid.size < evalAt.length) {
                    double te = evalAt[grid.size];
                    if (forward ? te > end : te < end) break;
                    // An endpoint sample needs no interpolant or extra DOP853 stages.
                    if (te == end) grid.add(state);
                    else {
                        solver.interpolate(te, solver.ws.yTmp);
                        grid.add(solver.ws.yTmp);
                    }
                }
            }
            if (denseOutput) {
                if (history == null) history = new StepBuffer.History(method, solver);
                history.add(solver, end);
            }
            if (stepHandler != null) stepHandler.accept(end, state);
            if (terminal != null) { status = 1; break; }
        }

        Trajectory.TimeSeries ts = steps != null ? steps.build() : grid != null ? grid.build()
                : new Trajectory.TimeSeries(new double[]{end}, state.clone(), n);
        Trajectory.EventPoint[][] events = (eventHandler != null) ? eventHandler.getRecords() : null;
        return new Trajectory(Trajectory.Status.of(status), solver.nfev, solver.njev, solver.nlu, ts, history, events);
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    private void validateEvalAt() {
        if (evalAt == null) return;
        double lo = Math.min(t0, tf), hi = Math.max(t0, tf);
        for (double te : evalAt) {
            if (!(te >= lo && te <= hi)) throw new IllegalArgumentException(
                    "evalAt values must be within [t0, tf]");
        }
        boolean forward = tf > t0;
        for (int i = 1; i < evalAt.length; i++) {
            if (forward && evalAt[i] <= evalAt[i - 1])
                throw new IllegalArgumentException("evalAt must be monotonically increasing");
            if (!forward && evalAt[i] >= evalAt[i - 1])
                throw new IllegalArgumentException("evalAt must be monotonically decreasing");
        }
    }

    private IVPCore<?> createSolver(IVPPool workspace) {
        switch (method) {
            case BDF: {
                BDFPool ws = workspace instanceof BDFPool ? (BDFPool) workspace : new BDFPool();
                return new BDFCore(rhs, equation, t0, y0, tf, rtol, atol, maxStep, firstStep, ws);
            }
            case Radau: {
                RadauPool ws = workspace instanceof RadauPool ? (RadauPool) workspace : new RadauPool();
                return new RadauCore(rhs, equation, t0, y0, tf, rtol, atol, maxStep, firstStep, ws);
            }
            default:
                RungeKuttaPool ws = workspace instanceof RungeKuttaPool ? (RungeKuttaPool) workspace : new RungeKuttaPool();
                ODE.Equation fun = rhs != null ? rhs : (t, y, dydt) -> equation.evaluate(t, y, dydt, null);
                switch (method) {
                    case RK23: return RungeKuttaCore.rk23(fun, t0, y0, tf, rtol, atol, maxStep, firstStep, ws);
                    case RK45: return RungeKuttaCore.rk45(fun, t0, y0, tf, rtol, atol, maxStep, firstStep, ws);
                    case DOP853: return RungeKuttaCore.dop853(fun, t0, y0, tf, rtol, atol, maxStep, firstStep, ws);
                }
                throw new IllegalArgumentException("Unknown method: " + method);
        }
    }

    /**
     * Writes directly into equation-major storage with stride {@code grid.length}.
     * Only early termination requires compacting the rows to the shorter result stride.
     */
    private static final class GridOutput {
        private final int n;
        private final double[] grid, values;
        int size;

        GridOutput(int n, double[] grid) {
            this.n = n;
            this.grid = grid;
            values = new double[Math.multiplyExact(grid.length, n)];
        }

        void add(double[] y) {
            for (int i = 0; i < n; i++) values[i * grid.length + size] = y[i];
            size++;
        }

        Trajectory.TimeSeries build() {
            double[] times = java.util.Arrays.copyOf(grid, size);
            if (size == grid.length) return new Trajectory.TimeSeries(times, values, n);
            double[] compact = new double[n * size];
            for (int i = 0; i < n; i++)
                System.arraycopy(values, i * grid.length, compact, i * size, size);
            return new Trajectory.TimeSeries(times, compact, n);
        }
    }

}
