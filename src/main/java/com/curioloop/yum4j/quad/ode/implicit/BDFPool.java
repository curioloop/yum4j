package com.curioloop.yum4j.quad.ode.implicit;

/**
 * Reusable BDF difference table, Newton buffers and LU factors.
 * {@code D[k*n + i]} is component {@code i} of the difference of order {@code k}.
 * The two rows above the active order support error estimation and order selection.
 */
public class BDFPool extends ImplicitPool {
    public static final int MAX_ORDER = 5;

    public double[] D;          // (MAX_ORDER + 3) x n, with the current state in row 0
    public double[] luBuf;      // n x n matrix I - c*J, overwritten by its LU factors
    public int[] ipiv;          // n pivot indices for the Newton solve
    public double[] dBuf;       // accumulated Newton correction, length n
    public double[] psiVec;     // weighted sum of differences for the BDF residual, length n
    public double[] changeDTmp; // scratch for R, then a copy of D[0..order], max(36, 6*n)
    public double[] RU;         // step-size transformation R * U, at most (MAX_ORDER + 1)^2

    @Override
    public BDFPool ensure(int n) {
        super.ensure(n);
        int dSize = (MAX_ORDER + 3) * n;
        if (D == null || D.length < dSize) D = new double[dSize];
        if (luBuf == null || luBuf.length < n * n) luBuf = new double[n * n];
        if (ipiv == null || ipiv.length < n) ipiv = new int[n];
        if (dBuf == null || dBuf.length < n) dBuf = new double[n];
        if (psiVec == null || psiVec.length < n) psiVec = new double[n];
        int szMax = MAX_ORDER + 1;
        int szSq = szMax * szMax;
        // changeD reuses the same buffer for R and the active rows of D.
        int tmpSize = Math.max(szMax * n, szSq);
        if (changeDTmp == null || changeDTmp.length < tmpSize) changeDTmp = new double[tmpSize];
        if (RU == null || RU.length < szSq) RU = new double[szSq];
        return this;
    }
}
