package com.curioloop.yum4j.stats;

import com.curioloop.yum4j.math.Double2;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class StatisticsQuantileSupportTest {

    @Test
    void newtonReusesLastBracketEvaluationForBothDirectionsAndTails() {
        CountingUniform distribution = new CountingUniform();
        // Three points bracket the root; a single Newton step lands on it.
        assertEquals(0.75, StatisticsQuantileSupport.continuousQuantile(distribution, 0.75, 0.125));
        assertEquals(4, distribution.cdfCalls);
        assertEquals(0.25, StatisticsQuantileSupport.continuousUpperTailQuantile(distribution, 0.75, 0.875));
        assertEquals(4, distribution.ccdfCalls);
        assertEquals(4, distribution.cdfCalls);
    }

    private static final class CountingUniform implements ContinuousDistribution {
        int cdfCalls;
        int ccdfCalls;

        public double cdf(double x) { cdfCalls++; return x; }
        public double ccdf(double x) { ccdfCalls++; return 1.0 - x; }
        public double pdf(double x) { return 1.0; }
        public double quantile(double p) { return p; }
        public double quantileUpperTail(double p) { return 1.0 - p; }
        public double mean() { return 0.5; }
        public double variance() { return 1.0 / 12.0; }
        public Double2 range() { return Double2.bound(0.0, 1.0); }
        public Double2 support() { return range(); }
    }
}
