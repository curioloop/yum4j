package com.curioloop.yum4j.linalg.blas;

import com.curioloop.yum4j.linalg.mat.QR;
import com.curioloop.yum4j.linalg.mat.SVD;
import org.openjdk.jmh.annotations.*;

import java.util.Random;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
public class LapackBlockedBenchmark {
    @Param({"128", "256", "513"})
    public int n;

    private double[] input, a, rhs;
    private int[] pivots;
    private QR qr;
    private SVD svd;

    @Setup
    public void setup() {
        input = new Random(42).doubles(n * n, -1, 1).toArray();
        for (int i = 0; i < n; i++) {
            input[i * n + i] = n;
            for (int j = 0; j < i; j++) input[i * n + j] = input[j * n + i];
        }
        a = new double[input.length];
        rhs = new double[n];
        pivots = new int[n];
        qr = QR.decompose(input.clone(), n, n);
        svd = SVD.decompose(input.clone(), n, n);
        if (!qr.ok() || !svd.ok()) throw new IllegalStateException("Factorization failed");
    }

    private double[] reset() {
        System.arraycopy(input, 0, a, 0, a.length);
        return a;
    }

    @Benchmark public int lu() { return BLAS.dgetrf(n, n, reset(), 0, n, pivots, 0); }
    @Benchmark public int lower() { return BLAS.dpotrf(BLAS.Uplo.Lower, n, reset(), 0, n); }
    @Benchmark public int upper() { return BLAS.dpotrf(BLAS.Uplo.Upper, n, reset(), 0, n); }
    @Benchmark public double[] qrInverse() { return qr.inverse(a); }
    @Benchmark public double[] qrSolve() { return qr.solveMultiple(reset(), n); }

    @Benchmark
    public double[] qrFourRhs() {
        System.arraycopy(input, 0, a, 0, 4 * n);
        return qr.solveMultiple(a, 4);
    }

    @Benchmark
    public double[] svdSolve() {
        System.arraycopy(input, 0, rhs, 0, n);
        return svd.solve(rhs, rhs, n);
    }
}
