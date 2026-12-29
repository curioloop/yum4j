package com.curioloop.yum4j.math;

import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;

import java.util.concurrent.TimeUnit;

@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 1, jvmArgsAppend = {"--enable-preview", "--add-modules=jdk.incubator.vector"})
@State(Scope.Thread)
public class MathEllipticBenchmark {

    private double k = 0.75;
    private double nu = 0.35;
    private double phi = 1.1;
    private double shifted = 2.4;

    @Benchmark
    public double completeFirstKind() {
        return EllipticIntegrals.completeFirstKind(k);
    }

    @Benchmark
    public double completeSecondKind() {
        return EllipticIntegrals.completeSecondKind(k);
    }

    @Benchmark
    public double completeThirdKind() {
        return EllipticIntegrals.completeThirdKind(k, nu);
    }

    @Benchmark
    public double incompleteFirstKind() {
        return EllipticIntegrals.incompleteFirstKind(k, phi);
    }

    @Benchmark
    public double incompleteSecondKind() {
        return EllipticIntegrals.incompleteSecondKind(k, phi);
    }

    @Benchmark
    public double incompleteThirdKind() {
        return EllipticIntegrals.incompleteThirdKind(k, nu, phi);
    }

    @Benchmark
    public double periodicThirdKind() {
        return EllipticIntegrals.incompleteThirdKind(k, -nu, shifted);
    }

    @Benchmark
    public double carlsonRg() {
        return CarlsonIntegrals.rg(phi, nu, k);
    }

    @Benchmark
    public double carlsonRjNegativeP() {
        return CarlsonIntegrals.rj(phi, nu, k, -shifted);
    }
}
