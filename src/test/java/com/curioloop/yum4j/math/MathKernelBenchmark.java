package com.curioloop.yum4j.math;

import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

/** Scalar and caller-buffer paths use the same inputs and output stores. */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
public class MathKernelBenchmark {
    private static final int N = 256;
    private final double[] probabilities = new double[N];
    private final double[] points = new double[N];
    private final double[] positive = new double[N];
    private final double[] out = new double[N];
    private double a = 100.5, b = 105.5;
    private double minProbability = Double.MIN_VALUE, smallShape = 0.01, tail = -35.05761894373087;
    private double besselX = Math.nextUp(2.0), kummerZ = -130.15529584693388;

    @Setup
    public void setup() {
        for (int i = 0; i < N; i++) {
            double p = ((i * 73 % N) + 0.5) / N;
            probabilities[i] = p;
            points[i] = 10 * p - 5;
            positive[i] = 10 * p;
        }
    }

    @Benchmark public double gammaTemme() { return Gamma.gammaP(a, a); }
    @Benchmark public double betaLargeInv() { return Beta.ibetaInv(a, b, 0.3); }
    @Benchmark public double betaSymmetricInv() { return Beta.ibetaInv(a, a, 0.3); }
    @Benchmark public double betaAsymmetricInv() { return Beta.ibetaInv(a, 2 * a, 0.3); }

    @Benchmark public double betaDensityTail() { return Beta.ibetaDerivative(1.5, b, minProbability); }
    @Benchmark public double betaInverseTail() { return Beta.ibetaInv(100, 200, minProbability); }
    @Benchmark public double gammaInverseSmallShape() { return Gamma.gammaPInv(smallShape, 0.5); }
    @Benchmark public double normalCdfTail() { return Normal.cdf(tail); }
    @Benchmark public double normalInverseTail() { return Normal.inv(minProbability); }
    @Benchmark public double besselISubnormal() { return Bessel.i(170.75, besselX); }
    @Benchmark public double kummerCancellation() {
        return Hypergeometric.oneFOne(0.007244238157087439, -79.17967003563705, kummerZ);
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] scalarGamma() {
        for (int i = 0; i < N; i++) out[i] = Gamma.gammaP(3.75, positive[i]);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] batchGamma() {
        Gamma.gammaP(3.75, positive, out);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] scalarBeta() {
        for (int i = 0; i < N; i++) out[i] = Beta.ibeta(a, b, probabilities[i]);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] batchBeta() {
        Beta.ibeta(a, b, probabilities, out);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] scalarCdf() {
        for (int i = 0; i < N; i++) out[i] = Normal.cdf(points[i]);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] batchCdf() {
        Normal.cdf(points, out);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] scalarInv() {
        for (int i = 0; i < N; i++) out[i] = Normal.inv(probabilities[i]);
        return out;
    }

    @Benchmark @OperationsPerInvocation(N)
    public double[] batchInv() {
        Normal.inv(probabilities, out);
        return out;
    }

    @State(Scope.Thread)
    public static class Vectors {
        @Param({"32", "257", "4096"}) public int n;
        double[] x, y;

        @Setup public void setup() {
            x = new double[n];
            y = new double[n];
            for (int i = 0; i < n; i++) x[i] = 1 + 0.001 * Math.sin(i);
        }
    }

    @Benchmark public double sum(Vectors v) { return VectorOps.sum(v.x); }
    @Benchmark public double sumSq(Vectors v) { return VectorOps.sumSq(v.x, 0.5); }
    @Benchmark public double[] cumSum(Vectors v) { return VectorOps.cumSum(v.y, v.x); }
    @Benchmark public double[] cumProd(Vectors v) { return VectorOps.cumProd(v.y, v.x); }
}
