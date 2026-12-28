/*
 * Copyright (c) 2026 curioloop. All rights reserved.
 *
 * Micro-benchmark comparing the packed NN DGEMM kernel (dgemmNNPacked) against the
 * reference blocked kernel (dgemmNNBlocked) on square and rectangular matrices.
 *
 * Run with:
 *   mvn -Pjmh -o test-compile exec:exec@jmh-benchmark -Dbenchmarks=PackedDgemmBenchmark
 */
package com.curioloop.yum4j.linalg.blas;

import com.curioloop.yum4j.math.ArrayPool;
import org.openjdk.jmh.annotations.*;

import java.util.Random;
import java.util.concurrent.TimeUnit;

@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 1, jvmArgs = {"--enable-preview", "--add-modules", "jdk.incubator.vector"})
@State(Scope.Benchmark)
public class PackedDgemmBenchmark {

    // Representative sizes at/above the PACK_MIN=128 gate. The 128 threshold aligns
    // with the direct/blocked boundary (maxBlock=128) and was validated by a
    // crossover sweep {96,128,160,192,256,384,512}: packing wins from 128 upward.
    @Param({"128", "256", "512", "1024"})
    int n;

    @Param({"square", "tall", "wide", "longK"})
    String shape;

    int rows, cols, depth;
    double[] A, B, C0;
    ArrayPool.OfDouble pool;

    @Setup(Level.Trial)
    public void setup() {
        Random rng = new Random(42);
        rows = shape.equals("tall") ? 8 * n : shape.equals("square") ? n : 64;
        cols = shape.equals("wide") ? 8 * n : shape.equals("square") ? n : 64;
        depth = shape.equals("longK") ? 8 * n : n;
        A = rng.doubles(rows * depth).toArray();
        B = rng.doubles(depth * cols).toArray();
        C0 = rng.doubles(rows * cols).toArray();
        pool = new ArrayPool.OfDouble();
    }

    @Benchmark
    public double[] packed() {
        double[] c = C0.clone();
        Dgemm.dgemmNNPacked(rows, cols, depth, 1.0, A, 0, depth, B, 0, cols, c, 0, cols, pool);
        return c;
    }

    @Benchmark
    public double[] blocked() {
        double[] c = C0.clone();
        Dgemm.dgemmNNBlocked(rows, cols, depth, 1.0, A, 0, depth, B, 0, cols, c, 0, cols);
        return c;
    }

    @Benchmark
    public double[] packedTN() {
        double[] c = C0.clone();
        Dgemm.dgemmTNPacked(rows, cols, depth, 1.0, A, 0, rows, B, 0, cols, c, 0, cols, pool);
        return c;
    }

    @Benchmark
    public double[] blockedTN() {
        double[] c = C0.clone();
        Dgemm.dgemmTNBlocked(rows, cols, depth, 1.0, A, 0, rows, B, 0, cols, c, 0, cols);
        return c;
    }
}
