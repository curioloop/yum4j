package com.curioloop.yum4j.linalg.blas;

import org.openjdk.jmh.annotations.*;

import java.util.Random;
import java.util.concurrent.TimeUnit;

/** End-to-end BLAS dispatch including packing; no per-call input allocation. */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 2, jvmArgs = {"--enable-preview", "--add-modules", "jdk.incubator.vector"})
@State(Scope.Thread)
public class BlasDispatchBenchmark {
    @Param({"128", "256", "513"})
    int n;

    private double[] a, b, c, x, y;

    @Setup
    public void setup() {
        var random = new Random(42);
        a = random.doubles(n * n, -1, 1).toArray();
        b = random.doubles(n * n, -1, 1).toArray();
        c = new double[n * n];
        x = random.doubles(n, -1, 1).toArray();
        y = random.doubles(n, -1, 1).toArray();
        for (int i = 0; i < n; i++) a[i * n + i] = n;
    }

    @Benchmark public double[] gemmNT() { return gemm(BLAS.Trans.NoTrans); }
    @Benchmark public double[] gemmTT() { return gemm(BLAS.Trans.Trans); }

    private double[] gemm(BLAS.Trans trans) {
        BLAS.dgemm(trans, BLAS.Trans.Trans, n, n, n, 0.75, a, 0, n, b, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark public double[] trsmLower() { return trsm(BLAS.Uplo.Lower); }
    @Benchmark public double[] trsmUpper() { return trsm(BLAS.Uplo.Upper); }

    private double[] trsm(BLAS.Uplo uplo) {
        System.arraycopy(b, 0, c, 0, b.length);
        BLAS.dtrsm(BLAS.Side.Left, uplo, BLAS.Trans.NoTrans, BLAS.Diag.NonUnit,
                n, n, 1, a, 0, n, c, 0, n);
        return c;
    }

    @Benchmark public double[] symmLower() { return symm(BLAS.Uplo.Lower); }
    @Benchmark public double[] symmUpper() { return symm(BLAS.Uplo.Upper); }

    private double[] symm(BLAS.Uplo uplo) {
        BLAS.dsymm(BLAS.Side.Left, uplo, n, n, 0.75, a, 0, n, b, 0, n, 1, c, 0, n);
        return c;
    }

    @Benchmark public double[] symvLower() { return symv(BLAS.Uplo.Lower); }
    @Benchmark public double[] symvUpper() { return symv(BLAS.Uplo.Upper); }

    private double[] symv(BLAS.Uplo uplo) {
        BLAS.dsymv(uplo, n, 0.75, a, 0, n, x, 0, 1, 1, y, 0, 1);
        return y;
    }

    @Benchmark
    public double[] gemv() {
        BLAS.dgemv(BLAS.Trans.NoTrans, n, n, 0.75, a, 0, n, x, 0, 1, 1, y, 0, 1);
        return y;
    }

    @Benchmark
    public double[] rot() {
        BLAS.drot(n, x, 0, 1, y, 0, 1, 0.6, 0.8);
        return y;
    }

    @Benchmark
    public double nrm2() {
        return BLAS.dnrm2(n, x, 0, 1);
    }
}
