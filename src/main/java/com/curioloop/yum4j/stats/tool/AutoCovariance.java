package com.curioloop.yum4j.stats.tool;

import com.curioloop.yum4j.math.VectorOps;

import java.util.Arrays;

/**
 * Autocovariance function estimator.
 *
 * <p>Mirrors {@code statsmodels.tsa.stattools.acovf} exactly, including all four
 * missing-data strategies and both the direct and FFT computation paths.</p>
 *
 * <h3>Formula</h3>
 * <pre>{@code
 * acovf[k] = (1/d[k]) * Σ (x[t] - x̄)(x[t+k] - x̄)
 * }</pre>
 * where {@code d[k] = n - k} when {@code adjusted=true}, or {@code d[k] = n} otherwise.
 *
 * <h3>Missing-data handling</h3>
 * <ul>
 *   <li>{@link MissingPolicy#NONE} — no NaN checks (fastest)</li>
 *   <li>{@link MissingPolicy#RAISE} — throws {@link IllegalArgumentException} if NaNs present</li>
 *   <li>{@link MissingPolicy#DROP} — removes NaN observations, treats remainder as contiguous</li>
 *   <li>{@link MissingPolicy#CONSERVATIVE} — replaces NaN with 0 before computing, adjusts
 *       denominator by the number of non-missing pairs at each lag</li>
 * </ul>
 */
public final class AutoCovariance {

    private AutoCovariance() {}

    // (MissingPolicy enum has been promoted to a package-level type)

    /**
     * Estimates the autocovariance function of {@code x}.
     *
     * @param x        input time series (not modified)
     * @param adjusted if {@code true}, divide by {@code n-k}; otherwise divide by {@code n}
     * @param demean   if {@code true}, subtract the sample mean before computing
     * @param fft      if {@code true}, use FFT-based computation (preferred for long series)
     * @param missing  strategy for handling NaN values
     * @param nLag     maximum lag to return (inclusive); {@code null} returns all {@code n-1} lags
     * @return array of length {@code nLag+1} (or {@code n}) containing acovf[0..nLag]
     * @throws IllegalArgumentException if {@code x} is empty, {@code nLag >= n}, or NaNs found
     *                                  with {@link MissingPolicy#RAISE}
     */
    public static double[] compute(double[] x, boolean adjusted, boolean demean,
                                   boolean fft, MissingPolicy missing, Integer nLag) {
        return compute(x, adjusted, demean, fft, missing, nLag, null);
    }

    /** Automatically choose dot products or FFT according to the requested lag range. */
    public static double[] compute(double[] x, boolean adjusted, boolean demean,
                                   MissingPolicy missing, Integer nLag) {
        return estimate(x, adjusted, demean, null, missing, nLag, null);
    }

    /** Reuse caller-owned FFT scratch without retaining or modifying the input. */
    public static double[] compute(double[] x, boolean adjusted, boolean demean, boolean fft,
                                   MissingPolicy missing, Integer nLag, Correlate.Workspace workspace) {
        return estimate(x, adjusted, demean, fft || nLag == null, missing, nLag, workspace);
    }

    private static double[] estimate(double[] x, boolean adjusted, boolean demean, Boolean fft,
                                     MissingPolicy missing, Integer nLag, Correlate.Workspace workspace) {
        if (x.length == 0) {
            throw new IllegalArgumentException("input array x cannot be empty");
        }

        // ── Missing-data pre-processing ───────────────────────────────
        boolean hasMissing = (missing != MissingPolicy.NONE) && hasNaN(x);
        if (hasMissing && missing == MissingPolicy.RAISE) {
            throw new IllegalArgumentException("NaN values found in input (MissingPolicy.RAISE)");
        }

        double[] notMaskInt = null; // 1.0 for non-NaN, 0.0 for NaN
        if (hasMissing && missing == MissingPolicy.DROP) {
            x = dropNaN(x);
        } else if (hasMissing) {
            notMaskInt = new double[x.length];
            x = x.clone();
            for (int i = 0; i < x.length; i++) {
                if (Double.isNaN(x[i])) x[i] = 0.0;
                else notMaskInt[i] = 1.0;
            }
        }

        // ── Demean ────────────────────────────────────────────────────
        int n = x.length;
        if (n == 0 && nLag == null) return x; // DROP removed every observation.
        int lagLen = (nLag == null) ? n - 1 : nLag;
        if (lagLen < 0 || lagLen >= n) {
            throw new IllegalArgumentException("nLag must be between 0 and nobs - 1");
        }
        double count = notMaskInt == null ? n : VectorOps.sum(notMaskInt);
        double mean = demean ? VectorOps.sum(x) / count : 0.0;
        if (demean && notMaskInt != null) {
            for (int i = 0; i < n; i++) x[i] = (x[i] - mean) * notMaskInt[i];
            mean = 0.0;
        }

        long pairs = (lagLen + 1L) * (2L * n - lagLen) / 2;
        boolean large = Correlate.preferFft(pairs, (long) n + lagLen);
        boolean useFft = fft == null ? large : fft;
        double[] acov;
        if (useFft) {
            if (workspace == null) workspace = new Correlate.Workspace();
            acov = Arrays.copyOf(fftAcov(x, lagLen, mean, workspace), lagLen + 1);
        } else {
            if (mean != 0.0) {
                if (!hasMissing) x = x.clone();
                VectorOps.addConst(-mean, x);
            }
            acov = new double[lagLen + 1];
            for (int i = 0; i <= lagLen; i++) acov[i] = VectorOps.dot(x, i, x, 0, n - i);
        }
        if (notMaskInt != null && adjusted) {
            // Pair counts are integers; round FFT noise before testing for zero.
            double[] counts = useFft && large ? fftAcov(notMaskInt, lagLen, 0.0, workspace) : null;
            for (int i = 0; i <= lagLen; i++) {
                double div = counts == null ? VectorOps.dot(notMaskInt, i, notMaskInt, 0, n - i)
                        : Math.rint(counts[i]);
                if (div != 0.0) acov[i] /= div;
            }
        } else if (adjusted) {
            for (int i = 0; i <= lagLen; i++) acov[i] /= (n - i);
        } else {
            VectorOps.scal(1.0 / count, acov, 0, lagLen + 1);
        }

        return acov;
    }

    // ── Private helpers ───────────────────────────────────────────────

    private static double[] fftAcov(double[] x, int lagLen, double mean, Correlate.Workspace ws) {
        // n + lagLen prevents circular wraparound at every requested lag.
        double[] buf = ws.forward(x, Math.addExact(x.length, lagLen), mean);
        buf[0] *= buf[0];
        for (int i = 1; i < buf.length - 1; i += 2) {
            buf[i] = buf[i] * buf[i] + buf[i + 1] * buf[i + 1];
            buf[i + 1] = 0.0;
        }
        if ((buf.length & 1) == 0) buf[buf.length - 1] *= buf[buf.length - 1];
        ws.inverse();
        return buf;
    }

    // ── Array utilities ───────────────────────────────────────────────

    static boolean hasNaN(double[] a) {
        for (double v : a) if (Double.isNaN(v)) return true;
        return false;
    }

    static double[] dropNaN(double[] a) {
        int count = 0;
        for (double v : a) if (!Double.isNaN(v)) count++;
        double[] out = new double[count];
        int j = 0;
        for (double v : a) if (!Double.isNaN(v)) out[j++] = v;
        return out;
    }

}
