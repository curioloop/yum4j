package com.curioloop.yum4j.quad;

import com.curioloop.yum4j.quad.ode.IVPIntegral;
import com.curioloop.yum4j.quad.ode.IVPMethod;
import com.curioloop.yum4j.quad.ode.IVPPool;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@State(Scope.Thread)
public class OdeMemoryBenchmark {
    private static IVPIntegral problem(IVPMethod method) {
        return new IVPIntegral(method).equation((t, y, dy) -> {
            for (int i = 0; i < y.length; i++) dy[i] = -(i + 1) * y[i];
        }).bounds(0, 1).initialState(1, 2, 3, 4).firstStep(1.0 / 512).maxStep(1.0 / 512);
    }

    private final IVPPool rk = IVPIntegral.workspace(IVPMethod.RK45);
    private final IVPPool bdf = IVPIntegral.workspace(IVPMethod.BDF);
    private final IVPPool radau = IVPIntegral.workspace(IVPMethod.Radau);
    private final IVPIntegral adaptive = problem(IVPMethod.RK45);
    private final IVPIntegral dop = problem(IVPMethod.DOP853);
    private final IVPIntegral dense = problem(IVPMethod.DOP853).denseOutput(true);
    private final IVPIntegral grid = problem(IVPMethod.DOP853).evalAt(new double[]{0, .123, .567, 1});
    private final IVPIntegral endpoint = problem(IVPMethod.DOP853).evalAt(new double[]{1});
    private final IVPIntegral implicit = problem(IVPMethod.BDF);
    private final IVPIntegral collocation = problem(IVPMethod.Radau);
    private final Trajectory.DenseOutput history = problem(IVPMethod.BDF).denseOutput(true).integrate().denseOutput();
    private final double[] out = new double[4];
    private int index;

    @Benchmark public Trajectory rk45() { return adaptive.integrate(rk); }
    @Benchmark public Trajectory dop853() { return dop.integrate(rk); }
    @Benchmark public Trajectory dopDense() { return dense.integrate(rk); }
    @Benchmark public Trajectory dopGrid() { return grid.integrate(rk); }
    @Benchmark public Trajectory dopEndpoint() { return endpoint.integrate(rk); }
    @Benchmark public Trajectory bdf() { return implicit.integrate(bdf); }
    @Benchmark public Trajectory radau() { return collocation.integrate(radau); }

    @Benchmark public double[] bdfQuery() {
        history.interpolate((++index & 1023) / 1024.0, out);
        return out;
    }

    @State(Scope.Thread)
    public static class Output {
        final IVPIntegral last = problem(IVPMethod.DOP853).finalOnly();
        double sum;
        final IVPIntegral stream = problem(IVPMethod.DOP853).onStep((t, y) -> sum += y[0]);
    }

    @Benchmark public Trajectory finalOnly(Output output) { return output.last.integrate(rk); }

    @Benchmark public double stream(Output output) {
        output.sum = 0;
        output.stream.integrate(rk);
        return output.sum;
    }

    @Benchmark public double collectThenSum() {
        var series = dop.integrate(rk).timeSeries();
        double sum = 0;
        for (int i = 1; i < series.t().length; i++) sum += series.y()[i];
        return sum;
    }
}
