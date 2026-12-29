package com.curioloop.yum4j.stats.test;

import com.curioloop.yum4j.linalg.Regressor;
import com.curioloop.yum4j.stats.tool.TrendTerms;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static com.curioloop.yum4j.linalg.Regressor.Opts.FITNESS;
import static com.curioloop.yum4j.linalg.Regressor.Opts.INFERENCE;
import static com.curioloop.yum4j.linalg.Regressor.Opts.PINV;
import static org.junit.jupiter.api.Assertions.*;

class NestedLagRegressionTest {

    @Test
    void nestedQrRetainsResidualEnergyForEachPrefix() {
        double[] augmented = {1, -1, 1, 1, -1, 3, 1, 1, 6, 1, 1, 10};
        NestedQr qr = NestedQr.factor(augmented, 4, 2);
        assertNotNull(qr);
        assertEquals(46, qr.ssr(1), 1e-12);
        assertEquals(10, qr.ssr(2), 1e-12);
    }

    @Test
    void grangerRejectsConstantLagEvenWhenResponseIsNoisy() {
        double[] dependent = new Random(23).doubles(64).toArray();
        assertThrows(IllegalArgumentException.class,
                () -> GrangerCausality.test(dependent, new double[64], 2));
    }

    @Test
    void adfMatchesIndependentPinvFitsOnCommonSampleAndRefitsSelectedLag() {
        Random random = new Random(413);
        double[] x = random.doubles(112, -1, 1).toArray();
        for (int i = 3; i < x.length; i++) x[i] += 0.52 * x[i - 3];
        for (TrendTerms trend : new TrendTerms[]{TrendTerms.NONE, TrendTerms.CONSTANT,
                TrendTerms.CONSTANT_TREND, TrendTerms.CONSTANT_TREND_QUADRATIC}) {
            checkAdf(x, trend, 8, 1e-9);
        }
    }

    @Test
    void adfFallsBackForDependentLagColumns() {
        double[] periodic = new double[64];
        for (int i = 0; i < periodic.length; i++) periodic[i] = i % 3;
        checkAdf(periodic, TrendTerms.CONSTANT, 5, 0);
    }

    private static void checkAdf(double[] x, TrendTerms trend, int max, double tolerance) {
        int n = x.length - 1 - max;
        double[] y = new double[n];
        for (int i = 0; i < n; i++) y[i] = x[max + i + 1] - x[max + i];
        for (ADF.AutoLag method : new ADF.AutoLag[]{ADF.AutoLag.AIC, ADF.AutoLag.BIC, ADF.AutoLag.T_STAT}) {
            int selected = 0;
            double best = Double.POSITIVE_INFINITY;
            for (int lag = 0; lag <= max; lag++) {
                double[] rhs = new double[n * (lag + 1)];
                for (int i = 0; i < n; i++) {
                    int t = max + i;
                    rhs[i * (lag + 1)] = x[t];
                    for (int j = 1; j <= lag; j++) rhs[i * (lag + 1) + j] = x[t - j + 1] - x[t - j];
                }
                int k = lag + 1 + trend.term();
                double[] design = TestSupport.addTrend(rhs, n, lag + 1, trend.term(), true);
                if (method == ADF.AutoLag.T_STAT) {
                    double t = Math.abs(Regressor.ols(y, design, n, k, PINV, INFERENCE).tStatistics()[k - 1]);
                    if (lag == 0 || t >= 1.6448536269514722) {
                        best = t;
                        selected = lag;
                    }
                } else {
                    var fit = Regressor.ols(y, design, n, k, PINV, FITNESS);
                    double score = method == ADF.AutoLag.AIC ? fit.aic() : fit.bic();
                    if (score < best) {
                        best = score;
                        selected = lag;
                    }
                }
            }
            ADF actual = ADF.test(x, max, trend, method);
            assertEquals(selected, actual.usedLag());
            assertEquals(best, actual.icBest(), tolerance);
            assertEquals(x.length - 1 - selected, actual.nObs());
            assertEquals(ADF.test(x, selected, trend, ADF.AutoLag.NONE).statistic(), actual.statistic());
        }
    }

    @Test
    void grangerMatchesSeparatePinvFitsIncludingIllConditionedAndDuplicateSeries() {
        Random random = new Random(712);
        double[] dependent = random.doubles(96, -1, 1).toArray();
        double[] other = random.doubles(96, -1, 1).toArray();
        int lag = 4;
        int n = dependent.length - lag;
        for (double scale : new double[]{1.0, 1e-11, 0.0}) {
            double[] causing = new double[dependent.length];
            for (int i = 0; i < causing.length; i++) causing[i] = dependent[i] + scale * other[i];
            double[] y = new double[n];
            double[] restricted = new double[n * (lag + 1)];
            double[] full = new double[n * (2 * lag + 1)];
            for (int i = 0; i < n; i++) {
                y[i] = dependent[i + lag];
                int r = i * (lag + 1), f = i * (2 * lag + 1);
                for (int j = 0; j < lag; j++) {
                    restricted[r + j] = full[f + j] = dependent[i + lag - j - 1];
                    full[f + lag + j] = causing[i + lag - j - 1];
                }
                restricted[r + lag] = full[f + 2 * lag] = 1;
            }
            var small = Regressor.ols(y, restricted, n, lag + 1, PINV, FITNESS);
            var large = Regressor.ols(y, full, n, 2 * lag + 1, PINV, FITNESS);
            var actual = GrangerCausality.test(dependent, causing, new int[]{lag}).lag(lag);
            double tolerance = scale == 1 ? 1e-10 : 0;
            assertEquals(n - large.rank(), actual.ssrFDfDenom());
            assertEquals(TestSupport.restrictedF(small.ssr(), large.ssr(), lag, n, large.rank()),
                    actual.ssrFStat(), tolerance);
            assertEquals(-2 * (small.logLike() - large.logLike()), actual.lrStat(), tolerance);
        }
    }
}
