package com.curioloop.yum4j.quad.ode.implicit;




/**
 * Radau IIA solver dedicated workspace.
 * Complex stage system uses n x n interleaved complex LU.
 */
public class RadauPool extends ImplicitPool {

    public double[] luReal;    // real eigenvalue system LU, n×n
    public int[]    ipivReal;  // pivots, length n
    public double[] luCplx;    // complex system LU, n×n, interleaved row-major
    public int[]    ipivCplx;  // pivots, length n
    public double[] cplxBuf;   // complex RHS / solution buffer, length 2n

    public double[] Z;         // collocation increments, 3×n, Z[s*n+i]
    public double[] W;         // transformed W, 3×n
    public double[] F;         // stage F values / Newton increments, 3×n
    // rhsReal reuses base class newtonBuf (length n), non-overlapping usage

    // solveCollocationSystem output fields (avoid new double[3] each call)
    public boolean newtonConverged;
    public int     newtonIter;
    public double  newtonRate;

    @Override
    public RadauPool ensure(int n) {
        super.ensure(n);
        if (luReal == null || luReal.length < n * n) luReal = new double[n * n];
        if (ipivReal == null || ipivReal.length < n) ipivReal = new int[n];
        if (luCplx == null || luCplx.length < 2 * n * n) luCplx = new double[2 * n * n];
        if (ipivCplx == null || ipivCplx.length < n) ipivCplx = new int[n];
        if (cplxBuf == null || cplxBuf.length < 2 * n) cplxBuf = new double[2 * n];
        if (Z == null || Z.length < 3 * n) Z = new double[3 * n];
        if (W == null || W.length < 3 * n) W = new double[3 * n];
        if (F == null || F.length < 3 * n) F = new double[3 * n];
        return this;
    }

    /**
     * Evaluates the Radau cubic from the live predictor or a saved history block.
     * At {@code offset}, the n starting values are followed by Q (n×3, row-major).
     * Unlike standard RK interpolation, Q already incorporates the step size.
     */
    public static void evaluate(double t, double[] snapshot, int offset, int n,
                                double tOld, double tCur, double[] out) {
        double h = tCur - tOld;
        double x = (t - tOld) / h;
        double x2 = x * x, x3 = x2 * x;
        for (int i = 0; i < n; i++) {
            int q = offset + n + i * 3;
            out[i] = snapshot[offset + i]
                   + snapshot[q]     * x
                   + snapshot[q + 1] * x2
                   + snapshot[q + 2] * x3;
        }
    }

    /**
     * Radau dense output interpolation (cubic polynomial satisfying collocation conditions).
     * Corresponds to scipy RadauDenseOutput._call_impl:
     *   x = (t - tOld) / h
     *   p = [x, x^2, x^3] (cumprod)
     *   y = Q · p + yOld
     * interpCoeffs stores [yOld[0..n-1], Q[0..n-1][0..2] flat (n×3, row-major)]
     */
    public void interpolate(double t, double[] out) {
        if (interpCoeffs == null) throw new IllegalStateException("No interpolation data");
        evaluate(t, interpCoeffs, 0, n, tOld, tCur, out);
    }
}
