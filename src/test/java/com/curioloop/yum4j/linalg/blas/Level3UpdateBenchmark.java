package com.curioloop.yum4j.linalg.blas;

import org.openjdk.jmh.annotations.*;

import java.util.Random;
import java.util.concurrent.TimeUnit;

/** Exercise production dispatch with dense inputs and no allocation in the measured calls. */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 2, jvmArgs = {"--enable-preview", "--add-modules", "jdk.incubator.vector"})
@State(Scope.Thread)
public class Level3UpdateBenchmark {
    @Param({"64", "128", "256"})
    int n;

    @Param({"Upper", "Lower"})
    BLAS.Uplo uplo;

    private double[] a, b, c;

    @Setup
    public void setup() {
        var random = new Random(42);
        a = random.doubles(n * n, -1, 1).toArray();
        b = random.doubles(n * n, -1, 1).toArray();
        c = new double[n * n];
    }

    @Benchmark
    public double[] syrkN() {
        BLAS.dsyrk(uplo, BLAS.Trans.NoTrans, n, n, -0.5, a, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark
    public double[] syrkT() {
        BLAS.dsyrk(uplo, BLAS.Trans.Trans, n, n, -0.5, a, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark
    public double[] syr2kN() {
        BLAS.dsyr2k(uplo, BLAS.Trans.NoTrans, n, n, -0.5, a, 0, n, b, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark
    public double[] syr2kT() {
        BLAS.dsyr2k(uplo, BLAS.Trans.Trans, n, n, -0.5, a, 0, n, b, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark
    public double[] trmm() {
        System.arraycopy(b, 0, c, 0, b.length);
        BLAS.dtrmm(BLAS.Side.Left, uplo, BLAS.Trans.NoTrans, BLAS.Diag.NonUnit,
                n, n, -0.5, a, 0, n, c, 0, n);
        return c;
    }
}
