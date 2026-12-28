/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.linalg.blas;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;

/**
 * DNRM2 computes the Euclidean norm of a vector.
 * 
 * <p>Mathematical operation: ‖x‖₂ = √(Σxᵢ²)</p>
 * 
 * <p>Uses LAPACK 3.x three-interval algorithm for robust overflow/underflow protection:</p>
 * <ul>
 *   <li>Small values (|x| &lt; tsml): accumulated in asml with scaling by ssml</li>
 *   <li>Medium values (tsml ≤ |x| ≤ tbig): accumulated directly in amed</li>
 *   <li>Large values (|x| &gt; tbig): accumulated in abig with scaling by sbig</li>
 * </ul>
 * 
 * <p>Reference: LAPACK 3.x DNRM2 (Blue's algorithm variant)</p>
 */
public interface Dnrm2 {

    /** Threshold for small values: 2^(-500) ≈ 3.27e-151 */
    double TSML = Math.pow(2.0, Math.ceil((-1021 - 1) * 0.5));
    
    /** Threshold for large values: 2^(500) ≈ 3.27e+150 */
    double TBIG = Math.pow(2.0, Math.floor((1024 - 53 + 1) * 0.5));
    
    /** Scale factor for small values: 2^(537) */
    double SSML = Math.pow(2.0, -Math.floor((-1021 - 53) * 0.5));
    
    /** Scale factor for large values: 2^(-538) */
    double SBIG = Math.pow(2.0, -Math.ceil((1024 + 53 - 1) * 0.5));

    /**
     * Computes the Euclidean norm of vector x using LAPACK 3.x algorithm.
     * 
     * @param n    number of elements
     * @param x    input vector
     * @param xOff offset in x
     * @param incX storage spacing
     * @return ‖x‖₂
     */
    static double dnrm2(int n, double[] x, int xOff, int incX) {
        if (n <= 0) return 0.0;
        if (n == 1) return Math.abs(x[xOff]);

        if (incX == 1 && n >= 128 && SIMD.supportDdot()) {
            double sum = contiguousSquares(n, x, xOff);
            // Repeat with scaling if squares overflowed or underflow could affect the norm.
            if (sum >= n * TSML * TSML && Double.isFinite(sum)) return Math.sqrt(sum);
        }

        double asml = 0.0;
        double amed = 0.0;
        double abig = 0.0;
        boolean notbig = true;

        int ix = xOff + ((incX > 0) ? 0 : (n - 1) * (-incX));

        for (int i = 0; i < n; i++) {
            double ax = Math.abs(x[ix]);
            
            if (ax > TBIG) {
                double scaled = ax * SBIG;
                abig = Math.fma(scaled, scaled, abig);
                notbig = false;
            } else if (ax < TSML) {
                if (notbig) {
                    double scaled = ax * SSML;
                    asml = Math.fma(scaled, scaled, asml);
                }
            } else {
                amed = Math.fma(ax, ax, amed);
            }
            ix += incX;
        }

        double scl, sumsq;
        if (abig > 0.0) {
            if (amed > 0.0 || Double.isNaN(amed)) {
                abig += (amed * SBIG) * SBIG;
            }
            scl = 1.0 / SBIG;
            sumsq = abig;
        } else if (asml > 0.0) {
            if (amed > 0.0 || Double.isNaN(amed)) {
                double ymin, ymax;
                amed = Math.sqrt(amed);
                asml = Math.sqrt(asml) / SSML;
                if (asml > amed) {
                    ymin = amed;
                    ymax = asml;
                } else {
                    ymin = asml;
                    ymax = amed;
                }
                scl = 1.0;
                double ratio = ymin / ymax;
                sumsq = ymax * ymax * (1.0 + ratio * ratio);
            } else {
                scl = 1.0 / SSML;
                sumsq = asml;
            }
        } else {
            scl = 1.0;
            sumsq = amed;
        }

        return scl * Math.sqrt(sumsq);
    }

    private static double contiguousSquares(int n, double[] x, int off) {
        var species = Gate.SPECIES;
        int width = Gate.LANES;
        var zero = DoubleVector.zero(species);
        DoubleVector s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        int i = 0;
        for (; i <= n - 4 * width; i += 4 * width) {
            var v0 = DoubleVector.fromArray(species, x, off + i);
            var v1 = DoubleVector.fromArray(species, x, off + i + width);
            var v2 = DoubleVector.fromArray(species, x, off + i + 2 * width);
            var v3 = DoubleVector.fromArray(species, x, off + i + 3 * width);
            s0 = v0.fma(v0, s0);
            s1 = v1.fma(v1, s1);
            s2 = v2.fma(v2, s2);
            s3 = v3.fma(v3, s3);
        }
        double sum = s0.add(s1).add(s2.add(s3)).reduceLanes(VectorOperators.ADD);
        for (; i < n; i++) sum = Math.fma(x[off + i], x[off + i], sum);
        return sum;
    }
}
