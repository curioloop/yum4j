package com.curioloop.yum4j.quad;

import com.curioloop.yum4j.quad.ode.IVPPool;
import com.curioloop.yum4j.quad.ode.ODEEvent;
import com.curioloop.yum4j.quad.ode.ODE;
import com.curioloop.yum4j.quad.ode.IVPIntegral;
import com.curioloop.yum4j.quad.ode.IVPMethod;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Validates ODE IVP solver output correctness, mirroring scipy test_ivp.py.
 */
class IvpSolverTest {

    @Test
    void bdfRefreshesStaleNumericalJacobianOnNewtonFailure() {
        Trajectory result = new IVPIntegral(IVPMethod.BDF)
                .equation((t, y, f) -> f[0] = -Math.sin(t) - 1e5 * t * (y[0] - Math.cos(t)))
                .bounds(0, 1).initialState(1).tolerances(1e-6, 1e-9).integrate();
        assertEquals(Trajectory.Status.SUCCESS, result.status());
        assertTrue(result.jacobianEvaluations() > 1);
        assertTrue(result.functionEvaluations() < 1000);
        double[] t = result.timeSeries().t(), y = result.timeSeries().y();
        assertEquals(1.0, t[t.length - 1]);
        for (int i = 0; i < t.length; i++)
            assertEquals(Math.cos(t[i]), y[i], 2e-6);
    }

    // -----------------------------------------------------------------------
    // Test functions (corresponding to scipy test_ivp.py)
    // -----------------------------------------------------------------------

    // fun_rational: y' = [y1/t, y1*(y0+2*y1-1)/(t*(y0-1))]
    // exact solution: y(t) = [t/(t+10), 10*t/(t+10)^2]
    // y0 = [1/3, 2/9], t in [5,9] or [5,1] (backward)
    static void funRational(double t, double[] y, double[] dydt) {
        dydt[0] = y[1] / t;
        dydt[1] = y[1] * (y[0] + 2 * y[1] - 1) / (t * (y[0] - 1));
    }

    static double[] solRational(double t) {
        return new double[]{t / (t + 10), 10 * t / (t + 10) / (t + 10)};
    }

    // Analytic Jacobian (corresponding to scipy jac_rational)
    static final ODE jacRational = (t, y, dydt, jac) -> {
        funRational(t, y, dydt);
        if (jac != null) {
            jac[0] = 0;
            jac[1] = 1.0 / t;
            jac[2] = -2 * y[1] * y[1] / (t * (y[0] - 1) * (y[0] - 1));
            jac[3] = (y[0] + 4 * y[1] - 1) / (t * (y[0] - 1));
        }
    };

    /**
     * Normalized error norm (scipy compute_error), should be < 5.
     */
    static double computeError(double[] y, double[] yTrue, double rtol, double atol) {
        double sum = 0;
        for (int i = 0; i < y.length; i++) {
            double e = (y[i] - yTrue[i]) / (atol + rtol * Math.abs(yTrue[i]));
            sum += e * e;
        }
        return Math.sqrt(sum / y.length);
    }

    // -----------------------------------------------------------------------
    // 1. Core integration: fun_rational, rtol=1e-3, atol=1e-6 (scipy test_integration)
    //    forward [5,9] and backward [5,1], with/without analytic Jacobian
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(strings = {"RK23","RK45","DOP853","BDF","Radau"})
    void integrationRationalForward(String method) {
        double rtol = 1e-3, atol = 1e-6;
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0)
                .tolerances(rtol, atol).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, method + " forward: should succeed");
        assertEquals(Trajectory.Status.SUCCESS, sol.status());

        // verify error < 5 at each time point (scipy assert_(np.all(e < 5)))
        for (int j = 0; j < sol.timeSeries().t().length; j++) {
            double[] yj = {sol.timeSeries().y()[0 * sol.timeSeries().t().length + j], sol.timeSeries().y()[1 * sol.timeSeries().t().length + j]};
            double[] yTrue = solRational(sol.timeSeries().t()[j]);
            double e = computeError(yj, yTrue, rtol, atol);
            assertTrue(e < 5, method + " forward: error=" + e + " at t=" + sol.timeSeries().t()[j]);
        }
    }

    @ParameterizedTest @ValueSource(strings = {"RK23","RK45","DOP853","BDF","Radau"})
    void integrationRationalBackward(String method) {
        double rtol = 1e-3, atol = 1e-6;
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(IvpSolverTest::funRational)
                .bounds(5.0, 1.0).initialState(y0)
                .tolerances(rtol, atol).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, method + " backward: should succeed");
        assertEquals(Trajectory.Status.SUCCESS, sol.status());

        for (int j = 0; j < sol.timeSeries().t().length; j++) {
            double[] yj = {sol.timeSeries().y()[0 * sol.timeSeries().t().length + j], sol.timeSeries().y()[1 * sol.timeSeries().t().length + j]};
            double[] yTrue = solRational(sol.timeSeries().t()[j]);
            double e = computeError(yj, yTrue, rtol, atol);
            assertTrue(e < 5, method + " backward: error=" + e + " at t=" + sol.timeSeries().t()[j]);
        }
    }

    @ParameterizedTest @ValueSource(strings = {"BDF","Radau"})
    void integrationRationalWithAnalyticJac(String method) {
        double rtol = 1e-3, atol = 1e-6;
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(jacRational)
                .bounds(5.0, 9.0).initialState(y0)
                .tolerances(rtol, atol).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, method + " analytic jac: should succeed");
        assertTrue(sol.jacobianEvaluations() > 0, method + ": njev should be > 0");
        assertTrue(sol.luDecompositions() > 0, method + ": nlu should be > 0");

        for (int j = 0; j < sol.timeSeries().t().length; j++) {
            double[] yj = {sol.timeSeries().y()[0 * sol.timeSeries().t().length + j], sol.timeSeries().y()[1 * sol.timeSeries().t().length + j]};
            double[] yTrue = solRational(sol.timeSeries().t()[j]);
            double e = computeError(yj, yTrue, rtol, atol);
            assertTrue(e < 5, method + " analytic jac: error=" + e + " at t=" + sol.timeSeries().t()[j]);
        }
    }

    // -----------------------------------------------------------------------
    // 2. Dense output: error < 5, sol(t_grid) matches y (scipy test_integration)
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(strings = {"RK23","RK45","DOP853","BDF","Radau"})
    void denseOutputRational(String method) {
        double rtol = 1e-3, atol = 1e-6;
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0)
                .tolerances(rtol, atol).denseOutput(true).integrate();

        assertNotNull(sol.denseOutput(), method + ": interpolator should not be null");

        // verify interpolation accuracy on uniform grid (scipy tc = np.linspace(*t_span))
        double[] out = new double[2];
        for (int i = 0; i <= 20; i++) {
            double tc = 5.0 + i * 4.0 / 20;
            sol.denseOutput().interpolate(tc, out);
            double[] yTrue = solRational(tc);
            double e = computeError(out, yTrue, rtol, atol);
            assertTrue(e < 5, method + ": dense output error=" + e + " at t=" + tc);
        }

        // sol(t_grid) must match y exactly (scipy assert_allclose(res.sol(res.t), res.y, rtol=1e-15))
        for (int j = 0; j < sol.timeSeries().t().length; j++) {
            sol.denseOutput().interpolate(sol.timeSeries().t()[j], out);
            assertEquals(sol.timeSeries().y()[0 * sol.timeSeries().t().length + j], out[0], 1e-10, method + ": sol(t[j]) != y[j] at j=" + j);
            assertEquals(sol.timeSeries().y()[1 * sol.timeSeries().t().length + j], out[1], 1e-10, method + ": sol(t[j]) != y[j] at j=" + j);
        }
    }

    // -----------------------------------------------------------------------
    // 3. Stiff problems: Van der Pol
    // -----------------------------------------------------------------------

    @Test
    void stiffVanDerPolBdf() {
        double mu = 1000.0;
        Trajectory sol = new IVPIntegral(IVPMethod.BDF)
                .equation((t, y, dydt) -> {
                    dydt[0] = y[1];
                    dydt[1] = mu * (1 - y[0] * y[0]) * y[1] - y[0];
                })
                .bounds(0.0, 500.0).initialState(2.0, 0.0)
                .tolerances(1e-3, 1e-6).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, "BDF should succeed on Van der Pol mu=1000");
        assertTrue(Math.abs(sol.timeSeries().y()[0 * sol.timeSeries().t().length + sol.timeSeries().t().length - 1]) <= 2.5, "y should stay bounded");
    }

    @Test
    void stiffVanDerPolRadau() {
        double mu = 10.0;
        Trajectory sol = new IVPIntegral(IVPMethod.Radau)
                .equation((t, y, dydt) -> {
                    dydt[0] = y[1];
                    dydt[1] = mu * (1 - y[0] * y[0]) * y[1] - y[0];
                })
                .bounds(0.0, 10.0).initialState(2.0, 0.0)
                .tolerances(1e-4, 1e-7).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, "Radau should succeed on Van der Pol mu=10");
        assertTrue(Math.abs(sol.timeSeries().y()[0 * sol.timeSeries().t().length + sol.timeSeries().t().length - 1]) <= 2.5, "y should stay bounded");
    }

    // -----------------------------------------------------------------------
    // 4. Event detection (scipy test_events)
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(booleans = {false, true})
    void eventsKeepDetectorOrderAcrossStepsAndAtTermination(boolean backward) {
        double start = backward ? 1 : 0;
        double first = backward ? .8 : .2;
        double last = backward ? .2 : .8;
        var trigger = backward ? ODEEvent.Trigger.FALLING : ODEEvent.Trigger.RISING;
        for (double step : new double[]{.25, 1}) {
            var sol = new IVPIntegral(IVPMethod.RK45).bounds(start, 1 - start).initialState(start)
                    .equation((t, y, dy) -> dy[0] = 1).firstStep(step).maxStep(step)
                    .detectors(new ODEEvent((t, y) -> t - last, trigger, 1),
                            new ODEEvent((t, y) -> t - first, trigger, 0),
                            new ODEEvent((t, y) -> t - (backward ? .1 : .9), trigger, 1))
                    .integrate();
            assertEquals(Trajectory.Status.EVENT, sol.status());
            assertEquals(last, sol.timeSeries().t()[sol.timeSeries().t().length - 1], 1e-14);
            assertEquals(0, sol.events()[2].length);
            for (int i = 0; i < 2; i++) {
                assertEquals(1, sol.events()[i].length);
                assertEquals(i == 0 ? last : first, sol.events()[i][0].t(), 1e-14);
                assertEquals(i == 0 ? last : first, sol.events()[i][0].y()[0], 1e-14);
            }
        }
    }

    @ParameterizedTest @ValueSource(booleans = {false, true})
    void sharedEndpointCountsOncePerDetector(boolean backward) {
        double start = backward ? 1 : 0;
        var problem = new IVPIntegral(IVPMethod.RK23).bounds(start, 1 - start).initialState(start)
                .equation((t, y, dy) -> dy[0] = 1).firstStep(.5).maxStep(.5)
                .detectors(new ODEEvent((t, y) -> t - .5, ODEEvent.Trigger.EITHER, 2),
                        new ODEEvent((t, y) -> t - start, ODEEvent.Trigger.EITHER, 0));
        var sol = problem.integrate();
        assertEquals(Trajectory.Status.SUCCESS, sol.status());
        assertEquals(1, sol.events()[0].length);
        assertEquals(.5, sol.events()[0][0].t());
        assertEquals(1, sol.events()[1].length);
        assertEquals(start, sol.events()[1][0].t());

        double second = backward ? .25 : .75;
        var twice = problem.detectors(new ODEEvent((t, y) -> (t - .5) * (t - second),
                ODEEvent.Trigger.EITHER, 2)).firstStep(.125).maxStep(.125).integrate();
        assertEquals(Trajectory.Status.EVENT, twice.status());
        assertEquals(2, twice.events()[0].length);
        assertEquals(.5, twice.events()[0][0].t());
        assertEquals(second, twice.events()[0][1].t());
    }

    @Test
    void eventProjectileLanding() {
        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation((t, y, dydt) -> { dydt[0] = y[1]; dydt[1] = -9.8; })
                .bounds(0.0, 100.0).initialState(0.0, 50.0)
                .detectors(new ODEEvent((t, y) -> y[0], ODEEvent.Trigger.FALLING, 1))
                .integrate();

        assertEquals(Trajectory.Status.EVENT, sol.status(), "terminal event expected");
        assertNotNull(sol.events());
        assertEquals(1, sol.events()[0].length);
        assertEquals(100.0 / 9.8, sol.events()[0][0].t(), 0.01, "landing time mismatch");
    }

    @Test
    void eventHarmonicOscillatorZeroCrossings() {
        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation((t, y, dydt) -> { dydt[0] = y[1]; dydt[1] = -y[0]; })
                .bounds(0.0, 4 * Math.PI).initialState(0.0, 1.0)
                .detectors(new ODEEvent((t, y) -> y[0], ODEEvent.Trigger.EITHER, 0))
                .integrate();

        assertEquals(Trajectory.Status.SUCCESS, sol.status());
        assertNotNull(sol.events());
        assertTrue(sol.events()[0].length >= 3,
                "expected at least 3 zero crossings, got " + sol.events()[0].length);
        for (Trajectory.EventPoint ev : sol.events()[0]) {
            double tMod = ev.t() % Math.PI;
            assertTrue(Math.min(tMod, Math.PI - tMod) < 0.05,
                    "zero crossing at t=" + ev.t() + " not near k*pi");
        }
    }

    // -----------------------------------------------------------------------
    // 5. evalAt
    // -----------------------------------------------------------------------

    @Test
    void fixedGridCompactsEachEquationAfterEarlyTermination() {
        double[] grid = java.util.stream.IntStream.rangeClosed(0, 200).mapToDouble(i -> i / 10.0).toArray();
        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation((t, y, dy) -> { dy[0] = 1; dy[1] = -2; })
                .bounds(0, 20).initialState(0, 3).evalAt(grid)
                .detectors(new ODEEvent((t, y) -> t - 0.5, ODEEvent.Trigger.EITHER, 1))
                .integrate();
        assertEquals(Trajectory.Status.EVENT, sol.status());
        var series = sol.timeSeries();
        int m = series.t().length;
        assertEquals(6, m);
        assertEquals(2 * m, series.y().length);
        for (int i = 0; i < m; i++) {
            assertEquals(grid[i], series.y()[i], 1e-10);
            assertEquals(3 - 2 * grid[i], series.y()[m + i], 1e-10);
        }
    }

    @ParameterizedTest @ValueSource(strings = {"RK23","RK45","DOP853","BDF","Radau"})
    void backwardHistorySurvivesResizeAndReuse(String method) {
        IVPMethod m = IVPMethod.valueOf(method);
        IVPPool pool = IVPIntegral.workspace(m);
        IVPIntegral problem = new IVPIntegral(m)
                .equation((t, y, dy) -> { dy[0] = -y[0]; dy[1] = -2 * y[1]; })
                .bounds(1, 0).initialState(1, 2).maxStep(1.0 / 256).tolerances(1e-9, 1e-12);
        var full = problem.denseOutput(true).integrate(pool);
        var series = full.timeSeries();
        int count = series.t().length;
        assertTrue(count > 256);
        int[] calls = {0};
        var last = problem.denseOutput(false).onStep((t, y) -> {
            int j = ++calls[0];
            assertEquals(series.t()[j], t);
            assertEquals(series.y()[j], y[0]);
            assertEquals(series.y()[count + j], y[1]);
        }).integrate(pool).timeSeries();
        assertEquals(count - 1, calls[0]);
        assertArrayEquals(new double[]{0}, last.t());
        IVPMethod other = switch (m) {
            case RK23, RK45 -> IVPMethod.DOP853;
            case DOP853 -> IVPMethod.RK23;
            default -> m;
        };
        new IVPIntegral(other).bounds(0, 1).initialState(7).equation((t, y, dy) -> {
            assertEquals(1, y.length);
            assertEquals(1, dy.length);
            dy[0] = -y[0];
        }).denseOutput(true).integrate(pool);
        assertArrayEquals(new double[]{Math.E, 2 * Math.exp(2)}, last.y(), 2e-6);
        double[] out = new double[2];
        for (int j = 0; j <= 101; j++) {
            double t = j / 101.0;
            full.denseOutput().interpolate(t, out);
            assertEquals(Math.exp(1 - t), out[0], 2e-6);
            assertEquals(2 * Math.exp(2 - 2 * t), out[1], 2e-6);
        }
    }

    @Test
    void terminalEventClipsStreamGridAndHistory() {
        double[] streamed = new double[2];
        var sol = new IVPIntegral(IVPMethod.DOP853).bounds(0, 1).firstStep(1)
                .initialState(0).equation((t, y, dy) -> dy[0] = 2 * t)
                .evalAt(new double[]{0, .25, .5, .51, 1}).denseOutput(true)
                .onStep((t, y) -> { streamed[0] = t; streamed[1] = y[0]; })
                .detectors(new ODEEvent((t, y) -> t - .5, ODEEvent.Trigger.EITHER, 1)).integrate();
        assertArrayEquals(new double[]{.5, .25}, streamed, 1e-12);
        assertArrayEquals(new double[]{0, .25, .5}, sol.timeSeries().t());
        assertArrayEquals(new double[]{0, .0625, .25}, sol.timeSeries().y(), 1e-12);
        double[] out = new double[1];
        sol.denseOutput().interpolate(.375, out);
        assertEquals(.375 * .375, out[0], 1e-12);
        assertThrows(IllegalArgumentException.class, () -> sol.denseOutput().interpolate(.51, out));
    }

    @Test
    void dop853OnlyExtendsStepsWithInteriorSamples() {
        int[] calls = {0};
        var problem = new IVPIntegral(IVPMethod.DOP853).bounds(0, 1).firstStep(.25).maxStep(.25)
                .initialState(1).equation((t, y, dy) -> { calls[0]++; dy[0] = -y[0]; });
        var pool = IVPIntegral.workspace(IVPMethod.DOP853);
        var plain = problem.integrate(pool);
        assertEquals(1 + 4 * 12, calls[0]);
        assertEquals(calls[0], plain.functionEvaluations());
        assertNull(pool.interpCoeffs);
        calls[0] = 0;
        var grid = problem.evalAt(new double[]{0, .1, .2, .25, 1}).integrate(pool);
        assertEquals(plain.functionEvaluations() + 3, calls[0]);
        assertEquals(calls[0], grid.functionEvaluations());
        calls[0] = 0;
        var dense = problem.denseOutput(true).integrate(pool);
        assertEquals(plain.functionEvaluations() + 12, calls[0]);
        assertEquals(calls[0], dense.functionEvaluations());
        assertThrows(IllegalArgumentException.class, () -> problem.finalOnly().integrate(pool));
        var last = problem.evalAt(null).denseOutput(false).integrate(pool).timeSeries();
        assertArrayEquals(new double[]{1}, last.t());
        assertArrayEquals(new double[]{plain.timeSeries().y()[4]}, last.y());
    }

    @ParameterizedTest @ValueSource(strings = {"RK23", "RK45", "DOP853"})
    void largeFiniteSlopeDoesNotOverflowInitialNorm(String method) {
        for (double end : new double[]{1, -1}) {
            int[] calls = {0};
            var sol = new IVPIntegral(IVPMethod.valueOf(method)).bounds(0, end).initialState(1, 0)
                    .equation((t, y, dy) -> {
                        if (++calls[0] > 5000) fail("step selection stalled");
                        dy[0] = 1e200;
                        dy[1] = -1e200;
                    }).finalOnly().integrate();
            assertEquals(Trajectory.Status.SUCCESS, sol.status());
            assertArrayEquals(new double[]{end}, sol.timeSeries().t());
            assertArrayEquals(new double[]{end * 1e200, -end * 1e200}, sol.timeSeries().y(), 1e187);
        }
    }

    @ParameterizedTest @ValueSource(strings = {"RK23", "RK45", "DOP853"})
    void nonFiniteInitialStepOrRejectedTrialFailsWithoutLooping(String method) {
        for (double step : new double[]{Double.NaN, .5}) {
            int[] calls = {0};
            var sol = new IVPIntegral(IVPMethod.valueOf(method)).bounds(1, 0).initialState(3)
                    .firstStep(step).equation((t, y, dy) -> {
                        if (++calls[0] > 500) fail("NaN step rejection stalled");
                        dy[0] = t == 1 ? 1 : Double.NaN;
                    }).integrate();
            assertEquals(Trajectory.Status.FAILED, sol.status());
            assertArrayEquals(new double[]{1}, sol.timeSeries().t());
            assertArrayEquals(new double[]{3}, sol.timeSeries().y());
        }
    }

    @Test
    void streamingFailureKeepsOnlyLastAcceptedState() {
        var problem = new IVPIntegral(IVPMethod.RK45).bounds(1, 2).initialState(3)
                .firstStep(.25).maxStep(.25).denseOutput(true)
                .tolerances(1e-10, 1e-12)
                .equation((t, y, dy) -> dy[0] = t <= 1.25 ? 1 : 1e60);
        var failed = problem.onStep((t, y) -> assertEquals(1.25, t)).integrate();
        assertEquals(Trajectory.Status.FAILED, failed.status());
        assertArrayEquals(new double[]{1.25}, failed.timeSeries().t());
        assertArrayEquals(new double[]{3.25}, failed.timeSeries().y(), 1e-12);
        assertThrows(IllegalArgumentException.class, () -> failed.denseOutput().interpolate(1.5, new double[1]));
        var error = new IllegalStateException("consumer stopped");
        assertSame(error, assertThrows(IllegalStateException.class,
                () -> problem.onStep((t, y) -> { throw error; }).integrate()));
    }

    @Test
    void evalAtForward() {
        double rtol = 1e-3, atol = 1e-6;
        double[] ts = {5.0, 6.0, 7.0, 8.0, 9.0};
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0)
                .evalAt(ts).tolerances(rtol, atol).integrate();

        assertEquals(ts.length, sol.timeSeries().t().length);
        for (int i = 0; i < ts.length; i++) {
            assertEquals(ts[i], sol.timeSeries().t()[i], 0.0, "t[" + i + "] mismatch");
            double[] yj = {sol.timeSeries().y()[0 * sol.timeSeries().t().length + i], sol.timeSeries().y()[1 * sol.timeSeries().t().length + i]};
            double[] yTrue = solRational(ts[i]);
            double e = computeError(yj, yTrue, rtol, atol);
            assertTrue(e < 5, "evalAt t=" + ts[i] + " error=" + e);
        }
    }

    @Test
    void evalAtBackward() {
        double rtol = 1e-3, atol = 1e-6;
        double[] ts = {5.0, 4.0, 3.0, 2.0, 1.0};
        double[] y0 = {1.0/3, 2.0/9};

        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation(IvpSolverTest::funRational)
                .bounds(5.0, 1.0).initialState(y0)
                .evalAt(ts).tolerances(rtol, atol).integrate();

        assertEquals(ts.length, sol.timeSeries().t().length);
        for (int i = 0; i < ts.length; i++) {
            assertEquals(ts[i], sol.timeSeries().t()[i], 0.0, "t[" + i + "] mismatch");
            double[] yj = {sol.timeSeries().y()[0 * sol.timeSeries().t().length + i], sol.timeSeries().y()[1 * sol.timeSeries().t().length + i]};
            double[] yTrue = solRational(ts[i]);
            double e = computeError(yj, yTrue, rtol, atol);
            assertTrue(e < 5, "backward evalAt t=" + ts[i] + " error=" + e);
        }
    }

    // -----------------------------------------------------------------------
    // 6. maxStep constraint
    // -----------------------------------------------------------------------

    @Test
    void maxStepConstraintRespected() {
        double maxStep = 0.1;
        Trajectory sol = new IVPIntegral(IVPMethod.RK45)
                .equation((t, y, dydt) -> dydt[0] = -y[0])
                .bounds(0.0, 1.0).initialState(1.0)
                .maxStep(maxStep).integrate();

        assertTrue(sol.timeSeries().t().length >= 10, "with maxStep=0.1, m should be >= 10, got " + sol.timeSeries().t().length);
        for (int i = 1; i < sol.timeSeries().t().length; i++)
            assertTrue(sol.timeSeries().t()[i] - sol.timeSeries().t()[i - 1] <= maxStep + 1e-12,
                    "step " + i + " exceeds maxStep");
    }

    // -----------------------------------------------------------------------
    // 7. Parameter validation
    // -----------------------------------------------------------------------

    @Test void missingEquationThrows() {
        assertThrows(IllegalStateException.class, () ->
                new IVPIntegral(IVPMethod.RK45).bounds(0.0, 1.0).initialState(1.0).integrate());
    }

    @Test void missingBoundsThrows() {
        assertThrows(IllegalStateException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).initialState(1.0).integrate());
    }

    @Test void missingInitialStateThrows() {
        assertThrows(IllegalStateException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).bounds(0.0, 1.0).integrate());
    }

    @Test void t0EqualsTfThrows() {
        assertThrows(IllegalArgumentException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).bounds(1.0, 1.0).initialState(1.0).integrate());
    }

    @Test void nonPositiveRtolThrows() {
        assertThrows(IllegalArgumentException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).bounds(0.0, 1.0).initialState(1.0)
                        .tolerances(0.0, 1e-6).integrate());
    }

    @Test void invalidMethodThrows() {
        assertThrows(IllegalArgumentException.class, () -> IVPMethod.valueOf("EULER"));
    }

    @Test void atolDimensionMismatchThrows() {
        assertThrows(IllegalArgumentException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).bounds(0.0, 1.0)
                        .initialState(1.0, 2.0)       // n=2
                        .tolerances(1e-3, 1e-6, 1e-6, 1e-6)  // atol.length=3, mismatch
                        .integrate());
    }

    @Test void evalAtOutOfRangeThrows() {
        assertThrows(IllegalArgumentException.class, () ->
                new IVPIntegral(IVPMethod.RK45).equation((t, y, d) -> {}).bounds(0.0, 1.0).initialState(1.0)
                        .evalAt(new double[]{0.5, 1.5}).integrate());
    }

    // -----------------------------------------------------------------------
    // 8. Workspace reuse
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(strings = {"RK23","RK45","DOP853","BDF","Radau"})
    void workspaceReuse(String method) {
        double rtol = 1e-3, atol = 1e-6;
        IVPMethod m = IVPMethod.valueOf(method);
        IVPPool ws = IVPIntegral.workspace(m);

        // solve two different initial conditions with the same workspace;
        // results must match independent solves
        double[] y0a = {1.0/3, 2.0/9};
        double[] y0b = {0.5,   0.1  };

        Trajectory solA1 = new IVPIntegral(m).equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0a).tolerances(rtol, atol).integrate(ws);
        Trajectory solA2 = new IVPIntegral(m).equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0a).tolerances(rtol, atol).integrate();

        Trajectory solB1 = new IVPIntegral(m).equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0b).tolerances(rtol, atol).integrate(ws);
        Trajectory solB2 = new IVPIntegral(m).equation(IvpSolverTest::funRational)
                .bounds(5.0, 9.0).initialState(y0b).tolerances(rtol, atol).integrate();

        assertTrue(solA1.status() != Trajectory.Status.FAILED, method + " pool reuse A: should succeed");
        assertTrue(solB1.status() != Trajectory.Status.FAILED, method + " pool reuse B: should succeed");

        assertEquals(solA1.timeSeries().t().length, solA2.timeSeries().t().length, method + " pool reuse A: time points mismatch");
        assertEquals(solB1.timeSeries().t().length, solB2.timeSeries().t().length, method + " pool reuse B: time points mismatch");

        for (int j = 0; j < solA1.timeSeries().t().length; j++) {
            assertEquals(solA1.timeSeries().t()[j], solA2.timeSeries().t()[j], 1e-12, method + " pool reuse A: t[" + j + "] mismatch");
            assertEquals(solA1.timeSeries().y()[j], solA2.timeSeries().y()[j], 1e-12, method + " pool reuse A: y[" + j + "] mismatch");
        }
        for (int j = 0; j < solB1.timeSeries().t().length; j++) {
            assertEquals(solB1.timeSeries().t()[j], solB2.timeSeries().t()[j], 1e-12, method + " pool reuse B: t[" + j + "] mismatch");
            assertEquals(solB1.timeSeries().y()[j], solB2.timeSeries().y()[j], 1e-12, method + " pool reuse B: y[" + j + "] mismatch");
        }
    }

    // -----------------------------------------------------------------------
    // 9. Implicit solver numerical Jacobian via ODE.Equation path
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(strings = {"BDF", "Radau"})
    void implicitNumericJacobianViaEquation(String method) {
        double rtol = 1e-3, atol = 1e-6;
        double[] y0 = {1.0/3, 2.0/9};

        int[] jacCalls = {0};

        // Pass as ODE.Equation (3-arg lambda) — jac branch must never be reached
        jacCalls[0] = 0;
        Trajectory sol = new IVPIntegral(IVPMethod.valueOf(method))
                .equation((ODE.Equation)(t, y, dydt) -> {
                    funRational(t, y, dydt);
                    // jac is not accessible here — if the bug wraps this as ODE
                    // and calls evaluate(t,y,dydt,jac) with non-null jac on the
                    // wrapper, the wrapper ignores jac. We detect the bug via the
                    // second ODE path below instead.
                })
                .bounds(5.0, 9.0).initialState(y0)
                .tolerances(rtol, atol).integrate();

        assertTrue(sol.status() != Trajectory.Status.FAILED, method + ": should succeed");
        assertTrue(sol.jacobianEvaluations() > 0, method + ": njev > 0");
        assertEquals(0, jacCalls[0],
                method + ": jac branch must NOT be called via equation(ODE.Equation)");

        // Pass as full ODE (4-arg lambda) — jac branch must be reached
        jacCalls[0] = 0;
        Trajectory solAna = new IVPIntegral(IVPMethod.valueOf(method))
                .equation((ODE)(t, y, dydt, jac) -> {
                    funRational(t, y, dydt);
                    if (jac != null) jacCalls[0]++;
                })
                .bounds(5.0, 9.0).initialState(y0)
                .tolerances(rtol, atol).integrate();

        assertTrue(solAna.status() != Trajectory.Status.FAILED, method + ": analytic jac should succeed");
        assertTrue(jacCalls[0] > 0,
                method + ": jac branch must be called via equation(ODE)");
    }

    // -----------------------------------------------------------------------
    // 10. Vector atol
    // -----------------------------------------------------------------------

    @ParameterizedTest @ValueSource(strings = {"RK45", "BDF", "Radau"})
    void vectorAtolDifferentPrecisionPerComponent(String method) {
        // Verify that vector atol controls step count:
        // scalar atol=1e-3 (loose) → fewer steps
        // scalar atol=1e-9 (tight) → more steps
        // vector atol=[1e-3, 1e-9] → step count between the two scalars
        double rtol = 1e-3;
        double[] y0 = {1.0, 1.0};
        ODE.Equation eq = (t, y, dydt) -> { dydt[0] = -y[0]; dydt[1] = -y[0]; };

        int stepsLoose = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(eq).bounds(0.0, 1.0).initialState(y0)
                .tolerances(rtol, 1e-3).integrate().timeSeries().t().length;

        int stepsTight = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(eq).bounds(0.0, 1.0).initialState(y0)
                .tolerances(rtol, 1e-9).integrate().timeSeries().t().length;

        int stepsVec = new IVPIntegral(IVPMethod.valueOf(method))
                .equation(eq).bounds(0.0, 1.0).initialState(y0)
                .tolerances(rtol, 1e-3, 1e-9).integrate().timeSeries().t().length;

        // vector atol tightens y1 → at least as many steps as all-loose
        assertTrue(stepsLoose <= stepsVec,
                method + ": vector atol should produce >= steps than loose scalar"
                + " (loose=" + stepsLoose + " vec=" + stepsVec + ")");
        // and fewer steps than all-tight (allow small slack for adaptive step variability)
        assertTrue(stepsVec <= stepsTight + 2,
                method + ": vector atol should produce roughly <= steps than tight scalar"
                + " (vec=" + stepsVec + " tight=" + stepsTight + ")");
    }
}