package com.curioloop.yum4j.stats.tool;

import com.curioloop.yum4j.fft.Transform;
import com.curioloop.yum4j.fft.FftWorkspace;
import com.curioloop.yum4j.math.VectorOps;

import java.util.Arrays;

/**
 * Cross-correlation and convolution utilities.
 *
 * <p>Mirrors the behaviour of {@code numpy.correlate} and
 * {@code scipy.signal.fftconvolve}, providing three output modes:</p>
 * <ul>
 *   <li>{@link Mode#FULL} — full discrete linear cross-correlation, length {@code m+n-1}</li>
 *   <li>{@link Mode#VALID} — only the central part where both sequences fully overlap</li>
 *   <li>{@link Mode#SAME} — same length as the first input, centred</li>
 * </ul>
 *
 * <p>The direct path is O(m·n); the FFT path is O((m+n) log(m+n)) and is
 * preferred for long sequences.</p>
 */
public final class Correlate {

    private Correlate() {}

    /** Output-length mode, matching {@code numpy.correlate} conventions. */
    public enum Mode {
        /** Output length {@code max(m,n) - min(m,n) + 1}. */
        VALID,
        /** Output length {@code m + n - 1}. */
        FULL,
        /** Output length of the first input. */
        SAME
    }

    /**
     * Computes the cross-correlation of {@code a} and {@code b}.
     *
     * <p>Correlation is defined as convolution with {@code b} reversed:
     * {@code corr[k] = Σ a[j] * b[j - k]}.</p>
     *
     * @param a    first input array (not modified)
     * @param b    second input array (not modified)
     * @param mode output length mode
     * @param fft  if {@code true}, use FFT-based convolution (faster for long arrays)
     * @return cross-correlation array
     */
    public static double[] correlate(double[] a, double[] b, Mode mode, boolean fft) {
        return correlate(a, b, mode, fft, null);
    }

    /** Select direct or FFT correlation based on the number of overlapping pairs. */
    public static double[] correlate(double[] a, double[] b, Mode mode) {
        long pairs = switch (mode) {
            case VALID -> Math.min(a.length, b.length) * (Math.abs(a.length - b.length) + 1L);
            case SAME -> (long) a.length * Math.min(a.length, b.length);
            case FULL -> (long) a.length * b.length;
        };
        return correlate(a, b, mode, preferFft(pairs, (long) a.length + b.length - 1));
    }

    static boolean preferFft(long pairs, long length) {
        // Allow for transform setup and scratch allocation near the crossover.
        return pairs > 4L * length * (64 - Long.numberOfLeadingZeros(length));
    }

    /** As above, reusing caller-owned FFT scratch. The result is always independent. */
    public static double[] correlate(double[] a, double[] b, Mode mode, boolean fft, Workspace workspace) {
        if (a.length == 0 || b.length == 0) {
            throw new IllegalArgumentException("input arrays must not be empty");
        }
        if (fft) {
            return fftConvolveReversed(a, b, mode, workspace == null ? new Workspace() : workspace);
        } else {
            return directCorrelate(a, b, mode);
        }
    }

    // ── Direct O(m·n) implementation ──────────────────────────────────

    private static double[] directCorrelate(double[] a, double[] b, Mode mode) {
        int lenA = a.length, lenB = b.length;
        boolean swap = (mode == Mode.VALID && lenA < lenB);
        if (swap) {
            double[] tmp = a; a = b; b = tmp;
            int t = lenA; lenA = lenB; lenB = t;
        }
        double[] out;
        switch (mode) {
            case VALID -> {
                out = new double[lenA - lenB + 1];
                for (int lag = 0; lag <= lenA - lenB; lag++) {
                    out[lag] = VectorOps.dot(a, lag, b, 0, lenB);
                }
                if (swap) reverse(out);
            }
            case FULL -> {
                out = new double[lenA + lenB - 1];
                for (int lag = -(lenB - 1); lag < lenA; lag++) {
                    int iStart = Math.max(0, -lag);
                    int iEnd = Math.min(lenB, lenA - lag);
                    out[lag + lenB - 1] = VectorOps.dot(a, lag + iStart, b, iStart, iEnd - iStart);
                }
            }
            case SAME -> {
                out = new double[lenA];
                int mid = lenB / 2;
                for (int i = 0; i < lenA; i++) {
                    int jStart = Math.max(0, mid - i);
                    int jEnd = Math.min(lenB, lenA + mid - i);
                    out[i] = VectorOps.dot(a, i + jStart - mid, b, jStart, jEnd - jStart);
                }
            }
            default -> throw new IllegalArgumentException("unsupported mode: " + mode);
        }
        return out;
    }

    // ── FFT-based O((m+n) log(m+n)) implementation ────────────────────

    /** Reusable scratch for correlation and autocovariance. Not thread-safe. */
    public static final class Workspace {
        private Transform.PreparedReal plan;
        private FftWorkspace scratch;
        private double[] data, kernel;

        double[] forward(double[] input, int minimum, double mean) {
            int n = Transform.nextFastRealLength(minimum);
            if (plan == null || plan.length() != n) {
                plan = Transform.prepareReal(n);
                scratch = plan.createWorkspace();
                data = new double[n];
                kernel = null;
            }
            if (mean == 0.0) System.arraycopy(input, 0, data, 0, input.length);
            else for (int i = 0; i < input.length; i++) data[i] = input[i] - mean;
            Arrays.fill(data, input.length, n, 0.0);
            plan.r2rFftpack(data, true, true, 1.0, scratch);
            return data;
        }

        void inverse() {
            plan.r2rFftpack(data, false, false, 1.0 / data.length, scratch);
        }
    }

    private static double[] fftConvolveReversed(double[] a, double[] b, Mode mode, Workspace ws) {
        int full = Math.addExact(a.length, b.length - 1);
        double[] x = ws.forward(a, full, 0.0);
        int n = x.length;
        if (ws.kernel == null) ws.kernel = new double[n];
        double[] y = ws.kernel;
        for (int i = 0; i < b.length; i++) y[i] = b[b.length - 1 - i];
        Arrays.fill(y, b.length, n, 0.0);
        ws.plan.r2rFftpack(y, true, true, 1.0, ws.scratch);

        // FFTPACK stores real DC, interleaved complex bins, then real Nyquist for even n.
        x[0] *= y[0];
        for (int i = 1; i < n - 1; i += 2) {
            double re = x[i], im = x[i + 1];
            x[i] = re * y[i] - im * y[i + 1];
            x[i + 1] = re * y[i + 1] + im * y[i];
        }
        if ((n & 1) == 0) x[n - 1] *= y[n - 1];
        ws.inverse();
        int start = (b.length - 1) / 2;
        return switch (mode) {
            case FULL -> Arrays.copyOf(x, full);
            case VALID -> Arrays.copyOfRange(x, Math.min(a.length, b.length) - 1, Math.max(a.length, b.length));
            case SAME -> Arrays.copyOfRange(x, start, start + a.length);
        };
    }

    private static void reverse(double[] a) {
        for (int i = 0, j = a.length - 1; i < j; i++, j--) {
            double t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
