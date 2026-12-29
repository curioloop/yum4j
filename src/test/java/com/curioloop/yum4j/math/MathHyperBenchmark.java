package com.curioloop.yum4j.math;

import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 1, jvmArgsAppend = {"--enable-preview", "--add-modules=jdk.incubator.vector"})
public class MathHyperBenchmark {

    @State(Scope.Thread)
    public static class Route {
        @Param({"alt-13.3.6", "pre-13.3.6", "tricomi", "divergent-fallback", "large-abz", "checked-series"})
        public String name;
        double a, b, z;

        @Setup
        public void setup() {
            double[] args = switch (name) {
                case "alt-13.3.6" -> new double[] {-40.5, -40.25, 0.5};
                case "pre-13.3.6" -> new double[] {0.009, -120.5, -40.0};
                case "tricomi" -> new double[] {-80.5, -55.25, 2.5};
                case "divergent-fallback" -> new double[] {-80.5, -55.25, 20.0};
                case "large-abz" -> new double[] {0.75, 40.0, 80.0};
                case "checked-series" -> new double[] {-80.5, -120.5, 2.5};
                default -> throw new IllegalArgumentException(name);
            };
            a = args[0];
            b = args[1];
            z = args[2];
            if (!name.equals(Hypergeometric.debugOneFOneRealRoute(a, b, z))) {
                throw new IllegalStateException("Unexpected 1F1 route for " + name);
            }
        }
    }

    private final double[] upper = {0.75, 1.25};
    private final double[] lower = {-2.5, 2.5};
    private final double[] error = new double[1];

    @Benchmark
    public double baselineOneFOne(Route r) {
        return Hypergeometric.oneFOne(r.a, r.b, r.z);
    }

    @Benchmark
    public double baselinePFq() {
        return Hypergeometric.pFq(upper, lower, 2.0, error);
    }

    @State(Scope.Thread)
    public static class ScratchState {
        final Hypergeometric.Scratch scratch = new Hypergeometric.Scratch();
    }

    @Benchmark
    public double candidateOneFOne(Route r, ScratchState state) {
        return Hypergeometric.oneFOne(r.a, r.b, r.z, state.scratch);
    }

    @Benchmark
    public double freshPFq() {
        return Hypergeometric.pFq(new Hypergeometric.Scratch(), upper, lower, 2.0, error);
    }

    @Benchmark
    public double candidatePFq(ScratchState state) {
        return Hypergeometric.pFq(state.scratch, upper, lower, 2.0, error);
    }
}
