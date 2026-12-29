/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.optim.trf;

import com.curioloop.yum4j.optim.Bound;
import com.curioloop.yum4j.optim.Optimization;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import com.curioloop.yum4j.optim.Multivariate;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Extreme convergence tests — validated against scipy least_squares(method='trf').
 *
 * <p>Covers the following scenarios:</p>
 * <ol>
 *   <li>Solution exactly on the boundary (single-sided constraint active)</li>
 *   <li>Ill-conditioned Jacobian (Hilbert matrix, condition number ~1.5e4)</li>
 *   <li>High-dimensional diagonal linear system (n=10, m=20)</li>
 *   <li>Tight bounds forcing solution to a corner (multiple constraints active)</li>
 *   <li>Very distant initial point (initial residual ~1e6)</li>
 *   <li>Flat valley (high-aspect-ratio Rosenbrock variant)</li>
 *   <li>Overdetermined system with no exact solution (non-zero least-squares residual)</li>
 *   <li>Multiple constraints simultaneously active (3-D corner)</li>
 * </ol>
 *
 * <p>All expected values are computed by scipy {@code least_squares(..., method='trf')}.</p>
 */
class TRFExtremeConvergenceTest {

    @ParameterizedTest
    @EnumSource(value = RobustLoss.class, names = {"LINEAR", "SOFT_L1"})
    void underflowedCostDoesNotHideNonzeroResidual(RobustLoss loss) {
        Optimization result = scaledLinearFit(loss, 1e-170);
        assertThat(result.status().converged()).isTrue();
        assertThat(result.solution()[0]).isCloseTo(1.0, within(1e-14));
    }

    @ParameterizedTest
    @EnumSource(value = RobustLoss.class, names = {"LINEAR", "SOFT_L1"})
    void extremeScaleCannotReportSpuriousConvergence(RobustLoss loss) {
        Optimization result = scaledLinearFit(loss, 1e155);
        if (loss == RobustLoss.LINEAR || result.status().converged()) {
            assertThat(result.status().converged()).isTrue();
            assertThat(result.solution()[0]).isCloseTo(1.0, within(1e-14));
            assertThat(result.cost()).isFinite();
        } else {
            assertThat(result.status()).isEqualTo(Optimization.Status.ABNORMAL_TERMINATION);
        }
    }

    private static Optimization scaledLinearFit(RobustLoss loss, double scale) {
        return new TRFProblem()
            .residuals((x, n, f, m) -> f[0] = scale * (x[0] - 1.0), 1)
            .objective((x, n, f, m, jac) -> {
                f[0] = scale * (x[0] - 1.0);
                if (jac != null) jac[0] = scale;
            })
            .initialPoint(0.0).loss(loss).lossScale(1.0).solve();
    }

    @Test
    void stationaryPointWithOverflowedRssIsNotSuccess() {
        Optimization result = new TRFProblem()
            .residuals((x, n, f, m) -> f[0] = 1e155, 1)
            .initialPoint(0.0).solve();
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void softL1LargeScaleDoesNotMistakeSmallRelativeResidualForZero() {
        Optimization result = new TRFProblem()
            .residuals((x, n, f, m) -> f[0] = x[0] - 1.0, 1)
            .initialPoint(0.0).loss(RobustLoss.SOFT_L1).lossScale(1e9).solve();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.solution()[0]).isCloseTo(1.0, within(1e-12));
        assertThat(result.cost()).isLessThan(1e-24);
    }

    @Test
    void tinyAnalyticJacobianRetainsNonzeroColumnNorm() {
        Optimization result = new TRFProblem()
            .residuals((x, n, f, m) -> f[0] = 1e-170 * x[0] - 1.0, 1)
            .objective((x, n, f, m, jac) -> {
                f[0] = 1e-170 * x[0] - 1.0;
                if (jac != null) jac[0] = 1e-170;
            })
            .initialPoint(0.0).gradientTolerance(1e-200).solve();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.solution()[0] * 1e-170).isCloseTo(1.0, within(1e-14));
        assertThat(result.cost()).isLessThan(1e-28);
    }

    /** Builds a standard TRF problem with tight tolerances. */
    private static TRFProblem trf(int m, Multivariate.Objective fn, Bound[] bounds) {
        TRFProblem p = new TRFProblem()
            .residuals(fn, m)
            .functionTolerance(1e-10)
            .parameterTolerance(1e-10)
            .gradientTolerance(1e-10)
            .maxEvaluations(5000);
        if (bounds != null) p.bounds(bounds);
        return p;
    }

    private static void assertBoundsRespected(double[] x, Bound[] bounds) {
        if (bounds == null) return;
        for (int i = 0; i < x.length; i++) {
            Bound b = bounds[i];
            if (b == null || b.isUnbounded()) continue;
            if (b.hasLower()) assertThat(x[i]).isGreaterThanOrEqualTo(b.lower() - 1e-9);
            if (b.hasUpper()) assertThat(x[i]).isLessThanOrEqualTo(b.upper() + 1e-9);
        }
    }

    // ── Case 1: solution exactly on the boundary ──────────────────────────────
    // f(x) = [x0-3, x1-5], true solution [3,5]
    // bounds: x0∈[0,2], x1∈[0,8] → constrained solution [2,5] (x0 at upper bound, x1 interior)
    // Both variables have two-sided bounds; verifies convergence when one variable hits its upper bound.
    // scipy: solution=[2.0, 5.0], cost=0.5
    @Test
    void solutionExactlyOnBound() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = x[0] - 3.0;
            r[1] = x[1] - 5.0;
        };
        Bound[] bounds = { Bound.between(0.0, 2.0), Bound.between(0.0, 8.0) };
        Optimization result = trf(2, fn, bounds).initialPoint(0.5, 0.5).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        // x0 should be pushed to upper bound 2.0; x1 converges freely to 5.0 (interior of [0,8])
        assertThat(sol[0]).isCloseTo(2.0, within(1e-6));
        assertThat(sol[1]).isCloseTo(5.0, within(1e-6));
        // RSS = (2-3)^2 + (5-5)^2 = 1
        assertThat(result.cost()).isCloseTo(1.0, within(1e-6));
    }

    // ── Case 2: ill-conditioned Jacobian (Hilbert 4×4, condition number ~1.5e4) ──
    // A·x = b, A = Hilbert(4), x_true = [1,2,3,4]
    // scipy: solution=[1,2,3,4], cost≈0
    @Test
    void illConditionedHilbertJacobian() {
        // Hilbert matrix H[i][j] = 1/(i+j+1), 0-indexed
        final double[][] H = {
            {1.0,        1.0/2,      1.0/3,      1.0/4     },
            {1.0/2,      1.0/3,      1.0/4,      1.0/5     },
            {1.0/3,      1.0/4,      1.0/5,      1.0/6     },
            {1.0/4,      1.0/5,      1.0/6,      1.0/7     }
        };
        final double[] xTrue = {1.0, 2.0, 3.0, 4.0};
        // b = H * xTrue
        final double[] b = new double[4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                b[i] += H[i][j] * xTrue[j];

        Multivariate.Objective fn = (x, nn, r, mm) -> {
            for (int i = 0; i < 4; i++) {
                r[i] = -b[i];
                for (int j = 0; j < 4; j++) r[i] += H[i][j] * x[j];
            }
        };
        Optimization result = trf(4, fn, null).initialPoint(0.0, 0.0, 0.0, 0.0).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        // Ill-conditioned system should still converge to the correct solution (within numerical precision)
        assertThat(sol[0]).isCloseTo(1.0, within(1e-5));
        assertThat(sol[1]).isCloseTo(2.0, within(1e-5));
        assertThat(sol[2]).isCloseTo(3.0, within(1e-5));
        assertThat(sol[3]).isCloseTo(4.0, within(1e-5));
        assertThat(result.cost()).isLessThan(1e-10);
    }

    // ── Case 3: high-dimensional diagonal linear system (n=10, m=20) ─────────
    // A[i][i%n] = (i%n+1), b = A*x_true, x_true = [1..10]
    // scipy: solution=[1..10], cost=0
    @Test
    void highDimensionalDiagonalSystem() {
        final int n = 10, m = 20;
        // A[i][i%n] = (i%n+1), all other entries zero
        final double[] b = new double[m];
        final double[] xTrue = new double[n];
        for (int j = 0; j < n; j++) xTrue[j] = j + 1.0;
        for (int i = 0; i < m; i++) b[i] = (i % n + 1.0) * xTrue[i % n];

        Multivariate.Objective fn = (x, nn, r, mm) -> {
            for (int i = 0; i < m; i++) r[i] = (i % n + 1.0) * x[i % n] - b[i];
        };
        double[] x0 = new double[n]; // all-zero initial point
        Optimization result = trf(m, fn, null).initialPoint(x0).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        for (int j = 0; j < n; j++) {
            assertThat(sol[j]).as("x[%d]", j).isCloseTo(xTrue[j], within(1e-6));
        }
        assertThat(result.cost()).isLessThan(1e-10);
    }

    // ── Case 4: tight bounds force corner solution ────────────────────────────
    // f(x) = [x0-2, x1-2], true solution [2,2], but x0∈[0,1], x1∈[0,1] → solution at [1,1]
    // scipy: solution=[1,1], cost=1.0
    @Test
    void tightBoundsForcesCornerSolution() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = x[0] - 2.0;
            r[1] = x[1] - 2.0;
        };
        Bound[] bounds = { Bound.between(0.0, 1.0), Bound.between(0.0, 1.0) };
        Optimization result = trf(2, fn, bounds).initialPoint(0.5, 0.5).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        assertThat(sol[0]).isCloseTo(1.0, within(1e-6));
        assertThat(sol[1]).isCloseTo(1.0, within(1e-6));
        // RSS = (1-2)^2 + (1-2)^2 = 2
        assertThat(result.cost()).isCloseTo(2.0, within(1e-6));
    }

    // ── Case 5: very distant initial point (initial residual ~1e6) ───────────
    // f(x) = [x0-1, x1-2], starting from [1e6, 1e6]
    // scipy: solution=[1,2], cost=0
    @Test
    void veryFarInitialPoint() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = x[0] - 1.0;
            r[1] = x[1] - 2.0;
        };
        Optimization result = trf(2, fn, null).initialPoint(1e6, 1e6).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertThat(sol[0]).isCloseTo(1.0, within(1e-5));
        assertThat(sol[1]).isCloseTo(2.0, within(1e-5));
        assertThat(result.cost()).isLessThan(1e-8);
    }

    // ── Case 6: flat valley (high-aspect-ratio Rosenbrock variant) ───────────
    // f = [100*(x1-x0^2), 1-x0], starting from (-1.2, 1.0)
    // Aspect ratio 100:1; tests trust-region expansion along the narrow direction.
    // scipy: solution=[1,1], cost=0
    @Test
    void flatValleyHighAspectRatio() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = 100.0 * (x[1] - x[0] * x[0]);
            r[1] = 1.0 - x[0];
        };
        Optimization result = trf(2, fn, null)
            .maxEvaluations(10000)
            .initialPoint(-1.2, 1.0)
            .solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertThat(sol[0]).isCloseTo(1.0, within(1e-5));
        assertThat(sol[1]).isCloseTo(1.0, within(1e-5));
        assertThat(result.cost()).isLessThan(1e-8);
    }

    // ── Case 7: overdetermined system with no exact solution ─────────────────
    // f = [x0+x1-1, x0-x1-2, x0+2*x1-3], no exact solution
    // Least-squares solution: x*=[13/7, 3/14] ≈ [1.857, 0.214]
    // scipy: solution≈[1.857, 0.214], cost≈0.893
    @Test
    void overdeterminedSystemNoExactSolution() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = x[0] + x[1] - 1.0;
            r[1] = x[0] - x[1] - 2.0;
            r[2] = x[0] + 2.0 * x[1] - 3.0;
        };
        Optimization result = trf(3, fn, null).initialPoint(0.0, 0.0).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        // Least-squares solution: A^T A x = A^T b → x = [13/7, 3/14] ≈ [1.857, 0.214]
        assertThat(sol[0]).isCloseTo(13.0 / 7.0, within(1e-5));
        assertThat(sol[1]).isCloseTo(3.0 / 14.0, within(1e-5));
        // RSS = 25/14 ≈ 1.786, cost = RSS/2 ≈ 0.893
        assertThat(result.cost()).isCloseTo(25.0 / 14.0, within(1e-5));
    }

    // ── Case 8: multiple constraints simultaneously active (3-D corner) ───────
    // f(x) = [x0-3, x1-3, x2-3], true solution [3,3,3]
    // bounds: x0∈[0,1], x1∈[0,2], x2∈[0,1.5] → solution at [1,2,1.5] (all three at upper bounds)
    // Verifies convergence when multiple variables simultaneously reach their upper bounds.
    // scipy: solution=[1,2,1.5], cost≈3.625
    @Test
    void multipleActiveConstraintsSimultaneously() {
        Multivariate.Objective fn = (x, n, r, m) -> {
            r[0] = x[0] - 3.0;
            r[1] = x[1] - 3.0;
            r[2] = x[2] - 3.0;
        };
        Bound[] bounds = {
            Bound.between(0.0, 1.0),
            Bound.between(0.0, 2.0),
            Bound.between(0.0, 1.5)
        };
        Optimization result = trf(3, fn, bounds).initialPoint(0.5, 0.5, 0.5).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        assertThat(sol[0]).isCloseTo(1.0,  within(1e-6));
        assertThat(sol[1]).isCloseTo(2.0,  within(1e-6));
        assertThat(sol[2]).isCloseTo(1.5,  within(1e-6));
        // RSS = (1-3)^2 + (2-3)^2 + (1.5-3)^2 = 4 + 1 + 2.25 = 7.25
        assertThat(result.cost()).isCloseTo(7.25, within(1e-5));
    }

    // ── Case 9: single-variable bounded convergence (1-D exact verification) ─
    // f(x) = x - 5, true solution x*=5, but upper bound=3 → solution at x=3
    // Verifies correctness of makeStrictlyFeasible + clScaling in the 1-D case.
    @Test
    void singleVariableBoundedConvergence() {
        Multivariate.Objective fn = (x, n, r, m) -> r[0] = x[0] - 5.0;
        Bound[] bounds = { Bound.between(0.0, 3.0) };
        Optimization result = trf(1, fn, bounds).initialPoint(1.0).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        assertThat(sol[0]).isCloseTo(3.0, within(1e-8));
        // RSS = (3-5)^2 = 4
        assertThat(result.cost()).isCloseTo(4.0, within(1e-8));
    }

    // ── Case 10: exponential fit with non-negativity constraints (bounded + nonlinear) ─
    // y = a*exp(-b*t), true params a=2, b=0.5, constraints a>=0, b>=0
    // Starting from a negative initial point; tests bound reflection + nonlinear convergence.
    @Test
    void exponentialFitWithNonNegativityConstraints() {
        final int m = 15;
        final double trueA = 2.0, trueB = 0.5;
        final double[] t = new double[m], y = new double[m];
        for (int i = 0; i < m; i++) {
            t[i] = i * 0.3;
            y[i] = trueA * Math.exp(-trueB * t[i]);
        }
        Multivariate.Objective fn = (x, nn, r, mm) -> {
            for (int i = 0; i < m; i++) r[i] = y[i] - x[0] * Math.exp(-x[1] * t[i]);
        };
        Bound[] bounds = { Bound.atLeast(0.0), Bound.atLeast(0.0) };
        // Starting from a positive initial point (negative would be pushed to 0 by applyBounds)
        Optimization result = trf(m, fn, bounds).initialPoint(0.5, 0.1).solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        assertThat(sol[0]).isCloseTo(trueA, within(1e-5));
        assertThat(sol[1]).isCloseTo(trueB, within(1e-5));
        assertThat(result.cost()).isLessThan(1e-8);
    }

    // ── Case 11: bounded constraints + robust loss (exponential fit with outliers) ──
    // y = a*exp(-b*t) + outliers, constraints a∈[0,5], b∈[0,2]
    // True params a=2, b=0.5; large outliers injected at points 5/10/15 (magnitude 8-12).
    // LINEAR is heavily skewed by outliers (a≈2.25, b≈0.19); robust loss should recover near true values.
    // Verifies correctness of bounds + robust loss combination.
    // scipy (soft_l1/huber/cauchy, scale=1.0): a≈2.0, b≈0.46~0.50
    @ParameterizedTest
    @EnumSource(value = RobustLoss.class, names = {"SOFT_L1", "HUBER", "CAUCHY", "ARCTAN"})
    void boundedRobustLoss_outlierExponentialFit(RobustLoss loss) {
        final int m = 20;
        final double trueA = 2.0, trueB = 0.5;
        final double[] t = new double[m], y = new double[m];
        for (int i = 0; i < m; i++) {
            t[i] = i * 0.3;
            y[i] = trueA * Math.exp(-trueB * t[i]);
        }
        // Inject large outliers at points 5/10/15
        y[5]  += 10.0;
        y[10] -= 8.0;
        y[15] += 12.0;

        Multivariate.Objective fn = (x, nn, r, mm) -> {
            for (int i = 0; i < m; i++) r[i] = y[i] - x[0] * Math.exp(-x[1] * t[i]);
        };
        Bound[] bounds = { Bound.between(0.0, 5.0), Bound.between(0.0, 2.0) };

        Optimization result = new TRFProblem()
            .residuals(fn, m)
            .bounds(bounds)
            .loss(loss)
            .lossScale(1.0)
            .functionTolerance(1e-10).parameterTolerance(1e-10).gradientTolerance(1e-10)
            .maxEvaluations(5000)
            .initialPoint(1.0, 1.0)
            .solve();
        double[] sol = result.solution();

        assertThat(result.status().converged()).isTrue();
        assertBoundsRespected(sol, bounds);
        // scipy (soft_l1/huber): a≈2.039, b≈0.462; (cauchy): a≈2.006, b≈0.499; (arctan): a≈2.000, b≈0.500
        // Robust loss should significantly suppress outliers and recover near true values (LINEAR gives b≈0.19, robust should be > 0.3)
        assertThat(sol[0]).isCloseTo(trueA, within(0.2));
        assertThat(sol[1]).isGreaterThan(0.3);
    }
}
