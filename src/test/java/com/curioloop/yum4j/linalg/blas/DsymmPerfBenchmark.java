/*
 * Copyright (c) 2026 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.runner.Runner;
import org.openjdk.jmh.runner.RunnerException;
import org.openjdk.jmh.runner.options.Options;
import org.openjdk.jmh.runner.options.OptionsBuilder;

import java.util.Random;
import java.util.concurrent.TimeUnit;

/**
 * Tunes {@link Dsymm#SIMD_MIN_DIM} by measuring scalar vs SIMD dsymm
 * across matrix sizes typical of LAPACK blocking and Kalman filtering.
 *
 * <p>Each benchmark pair calls the public API (scalar baseline) and the
 * SIMD-only kernel directly, bypassing the threshold gate.  The crossover
 * point where SIMD wins determines the optimal {@code SIMD_MIN_DIM}.
 *
 * <p>Run with:
 * <pre>
 * mvn -Pjmh test-compile exec:exec@jmh-benchmark -Dbenchmarks=DsymmPerfBenchmark
 * </pre>
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(0)
@State(Scope.Thread)
public class DsymmPerfBenchmark {

    /** Row-major leading dimension shared by all test matrices. */
    private static final int LD = 256;

    // ---- sweep parameters ----

    /** Inner (symmetric) dimension — n in C = α·B·A  or  m in C = α·A·B. */
    @Param({"2", "4", "6", "8", "12", "16", "24", "32", "48", "64", "96", "128"})
    int n;

    /** Outer dimension — m in C = α·B·A  or  n in C = α·A·B. */
    @Param({"8", "32", "128"})
    int mOuter;

    // ---- test data ----

    private double[] A;   // symmetric (n×n for Right, m×m for Left)
    private double[] B;   // general
    private double[] C;   // result – reset per invocation

    private double[] Aleft;  // symmetric for Left case
    private double[] Bleft;
    private double[] Cleft;

    @Setup(Level.Trial)
    public void setup() {
        Random rng = new Random(42L + 137L * n + 31L * mOuter);
        int nMax = Math.max(n, mOuter);
        int total = LD * nMax;
        int aBytes = LD * n;
        int bBytes = mOuter * LD;
        int cBytes = mOuter * LD;

        // Right case: A is n×n symmetric
        A = randomSymmetric(n, LD, rng);
        B = randomMatrix(mOuter, n, LD, rng);
        C = new double[Math.max(cBytes, total)];

        // Left case: A is mOuter×mOuter symmetric, B is mOuter×n
        int mLeft = n;        // swap dimensions for Left case
        int nLeft = mOuter;
        Aleft = randomSymmetric(mLeft, LD, rng);
        Bleft = randomMatrix(mLeft, nLeft, LD, rng);
        Cleft = new double[mLeft * LD];
    }

    // =========================================================================
    // Right, Upper — C += alpha * B * A   (A is n×n upper-symmetric)
    //
    // The most important variant for Kalman filtering: Z*P, T*P_filt.
    // =========================================================================

    @Benchmark
    public double[] rightUpperScalar() {
        zeroC(C, mOuter, LD, n);
        Dsymm.dsymmRightUpper(mOuter, n, 1.5, A, 0, LD, B, 0, LD, C, 0, LD);
        return C;
    }

    @Benchmark
    public double[] rightUpperSIMD() {
        zeroC(C, mOuter, LD, n);
        Dsymm.DsymmSIMD.dsymmRightUpper(mOuter, n, 1.5, A, 0, LD, B, 0, LD, C, 0, LD);
        return C;
    }

    // =========================================================================
    // Left, Upper — C += alpha * A * B   (A is m×m upper-symmetric)
    //
    // Common in LAPACK: Dsygst, Dpotr, Dlauum, OLS.
    // =========================================================================

    @Benchmark
    public double[] leftUpperScalar() {
        int m = n;           // symmetric dimension (swap)
        int nOuter = mOuter;
        zeroC(Cleft, m, LD, nOuter);
        Dsymm.dsymmLeftUpper(m, nOuter, 1.5, Aleft, 0, LD, Bleft, 0, LD, Cleft, 0, LD);
        return Cleft;
    }

    @Benchmark
    public double[] leftUpperSIMD() {
        int m = n;
        int nOuter = mOuter;
        zeroC(Cleft, m, LD, nOuter);
        Dsymm.DsymmSIMD.dsymmLeftUpper(m, nOuter, 1.5, Aleft, 0, LD, Bleft, 0, LD, Cleft, 0, LD);
        return Cleft;
    }

    // =========================================================================
    // helpers
    // =========================================================================

    private static void zeroC(double[] c, int m, int ldc, int n) {
        for (int i = 0; i < m; i++) {
            int row = i * ldc;
            for (int j = 0; j < n; j++) {
                c[row + j] = 0.0;
            }
        }
    }

    static double[] randomSymmetric(int n, int ld, Random rng) {
        double[] a = new double[n * ld];
        // fill upper triangle
        for (int i = 0; i < n; i++) {
            int row = i * ld;
            a[row + i] = 1.0 + rng.nextDouble();  // diagonal dominant
            for (int j = i + 1; j < n; j++) {
                double v = (rng.nextDouble() - 0.5) * 0.3;
                a[row + j] = v;
                a[j * ld + i] = v;  // mirror to lower
            }
        }
        return a;
    }

    static double[] randomMatrix(int m, int n, int ld, Random rng) {
        double[] b = new double[m * ld];
        for (int i = 0; i < m; i++) {
            int row = i * ld;
            for (int j = 0; j < n; j++) {
                b[row + j] = (rng.nextDouble() - 0.5) * 0.5;
            }
        }
        return b;
    }

    // ---- IDE quick-run ----

    public static void main(String[] args) throws RunnerException {
        Options options = new OptionsBuilder()
                .include(DsymmPerfBenchmark.class.getSimpleName())
                .build();
        new Runner(options).run();
    }
}
