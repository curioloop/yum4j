package com.curioloop.yum4j.linalg.blas;

import com.curioloop.yum4j.linalg.mat.QR;
import com.curioloop.yum4j.linalg.mat.SVD;
import org.openjdk.jmh.annotations.*;

import java.util.Random;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
public class LapackKernelBenchmark {
    @Param({"192", "256", "513"})
    public int n;
    private double[] input, a, work, d, e, tauQ, tauP, vt;
    private int[] pivots;
    private final QR.Pool qrPool = QR.workspace();
    private final SVD.Pool svdPool = SVD.workspace();

    @Setup
    public void setup() {
        input = new Random(42).doubles(n * n, -1, 1).toArray();
        a = new double[input.length];
        vt = new double[input.length];
        d = new double[n];
        e = new double[n];
        tauQ = new double[n];
        tauP = new double[n];
        pivots = new int[n];
        double[] query = new double[1];
        BLAS.dgebrd(n, n, a, 0, n, d, 0, e, 0, tauQ, 0, tauP, 0, query, 0, -1);
        work = new double[Math.max(4 * n, (int) query[0])];
    }

    private double[] reset() {
        System.arraycopy(input, 0, a, 0, a.length);
        return a;
    }

    @Benchmark public QR qr() { return QR.decompose(reset(), n, n, qrPool); }
    @Benchmark public QR.Pool qrWorkspace() { return qrPool.ensure(n, n, false); }
    @Benchmark public int lu() { return BLAS.dgetrf(n, n, reset(), 0, n, pivots, 0); }

    @Benchmark
    public int bidiagonal() {
        return BLAS.dgebrd(n, n, reset(), 0, n, d, 0, e, 0, tauQ, 0, tauP, 0, work, 0, work.length);
    }

    @Benchmark
    public double[] rotations() {
        System.arraycopy(input, 0, d, 0, n);
        System.arraycopy(input, n, e, 0, n - 1);
        BLAS.dlaset(BLAS.Uplo.All, n, n, 0, 1, a, 0, n);
        BLAS.dlaset(BLAS.Uplo.All, n, n, 0, 1, vt, 0, n);
        if (!BLAS.dbdsqr(BLAS.Uplo.Upper, n, n, n, 0, d, 0, e, 0,
                vt, 0, n, a, 0, n, null, 0, 1, work, 0)) {
            throw new IllegalStateException("DBDSQR failed to converge");
        }
        return a;
    }

    @Benchmark
    public SVD svd() {
        SVD result = SVD.decompose(reset(), n, n, SVD.SVD_ALL, svdPool);
        if (!result.ok()) throw new IllegalStateException("SVD failed to converge");
        return result;
    }
}
