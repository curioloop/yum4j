package com.curioloop.yum4j.optim.root;
import java.util.Objects;

import com.curioloop.yum4j.optim.Multivariate;
import com.curioloop.yum4j.optim.Optimization;
import com.curioloop.yum4j.optim.RootFinder;

/**
 * Multi-dimensional root finder using Broyden's method ({@code broyden1}).
 *
 * <p>Jacobian-free; maintains a rank-1 inverse-Jacobian approximation.
 * Workspace type: {@link BroydenWorkspace}.</p>
 *
 * <h2>Usage</h2>
 * <pre>{@code
 * Optimization r = RootFinder.broyden((x, f) -> { f[0] = x[0] - 1; f[1] = x[1] - 2; }, 2)
 *     .initialPoint(0.0, 0.0)
 *     .solve();
 * }</pre>
 */
public final class BroydenProblem extends RootFinder<Multivariate.Objective, BroydenWorkspace, BroydenProblem> {

    private double ftol = HYBRSolver.DEFAULT_FTOL;
    private int maxEvaluations = 0;

    public BroydenProblem() {}

    /** Sets the system of equations {@code F(x) = 0}. */
    public BroydenProblem equations(Multivariate.Objective fn, int n) {
        Objects.requireNonNull(fn, "fn must not be null");
        if (n < 1) throw new IllegalArgumentException("n must be >= 1, got " + n);
        this.function = fn;
        this.dimension = n;
        return this;
    }

    /** Sets the function-value tolerance. Convergence when {@code max |F_i(x)| <= ftol}. */
    public BroydenProblem functionTolerance(double ftol) {
        if (!Double.isFinite(ftol) || ftol <= 0) throw new IllegalArgumentException("ftol must be finite and > 0");
        this.ftol = ftol;
        return this;
    }

    public double functionTolerance() { return ftol; }

    /** Sets the maximum number of iterations. */
    public BroydenProblem maxEvaluations(int k) {
        if (k <= 0) throw new IllegalArgumentException("maxEvaluations must be > 0");
        this.maxEvaluations = k;
        return this;
    }

    public int maxEvaluations() { return maxEvaluations; }

    /**
     * Creates a new {@link BroydenWorkspace} for use with {@link #solve(BroydenWorkspace)}.
     * Memory is allocated lazily on the first {@code solve()} call.
     */
    public static BroydenWorkspace workspace() {
        return new BroydenWorkspace();
    }

    @Override
    public Optimization solve(BroydenWorkspace ws) {
        if (function == null)
            throw new IllegalStateException(
                "Missing required parameter: equations. Call .equations(fn, n) before .solve().");
        if (initialPoint == null)
            throw new IllegalStateException(
                "Missing required parameter: initialPoint. Call .initialPoint(x0) before .solve().");
        BroydenWorkspace ws0 = resolveWorkspace(ws, BroydenWorkspace::new);
        ws0.ensure(dimension);
        int maxIter = maxEvaluations > 0 ? maxEvaluations : 100 * (dimension + 1);
        return BroydenSolver.solve(function, initialPoint, ftol, maxIter, ws0);
    }
}
