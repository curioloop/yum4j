/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad.special;

import com.curioloop.yum4j.quad.Integrator;
import com.curioloop.yum4j.quad.Quadrature;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SpecialIntegralTest {

    @Test
    void longFirstCycleResolvesDecayNearLowerBound() {
        for (double omega : new double[]{1e-6, -1e-5, 1e-4}) {
            for (var kernel : new OscillatoryOpts[]{OscillatoryOpts.COS_UPPER, OscillatoryOpts.SIN_UPPER}) {
                Quadrature result = Integrator.oscillatory(kernel)
                        .function(x -> Math.exp(-x)).lowerBound(0.0).omega(omega)
                        .tolerances(1e-12, 1e-12).integrate();
                double expected = (kernel == OscillatoryOpts.COS_UPPER ? 1.0 : omega) / (1.0 + omega * omega);
                assertTrue(result.status().converged(), result::summary);
                assertEquals(expected, result.value(), 1e-12);
            }
        }
    }

    @Test
    void wideCycleResolvesFastDecayAtShiftedBound() {
        double omega = 1e-6;
        double rate = 1000.0;
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-rate * (x - 1))).lowerBound(1.0).omega(omega)
                .integrate();
        double expected = (rate * Math.cos(omega) - omega * Math.sin(omega)) / (rate * rate + omega * omega);
        assertTrue(result.status().converged(), result::summary);
        assertEquals(expected, result.value(), 1e-10);
    }

    @Test
    void longCyclesShareEvaluationBudget() {
        int[] calls = {0};
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> {
                    calls[0]++;
                    return 0.0;
                }).lowerBound(0.0).omega(1e-6).maxEvaluations(44).integrate();
        assertEquals(Quadrature.Status.MAX_EVALUATIONS_REACHED, result.status());
        assertEquals(calls[0], result.evaluations());
        assertTrue(calls[0] <= 44);
    }

    @Test
    void principalValuePreservesOneUlpAsymmetry() {
        double r = 1e100;
        for (int sign : new int[]{1, -1}) {
            Quadrature result = Integrator.principalValue()
                    .function(x -> 1e16).pole(0.0)
                    .bounds(sign > 0 ? -r : -Math.nextUp(r), sign > 0 ? Math.nextUp(r) : r)
                    .integrate();
            assertTrue(result.status().converged(), result::summary);
            assertEquals(sign * 1.942668892225729, result.value(), 1e-15);
        }
    }

    @Test
    void principalValuePreservesPoleShiftBelowDistanceUlp() {
        Quadrature result = Integrator.principalValue()
                .function(x -> 1e16).bounds(-1e100, 1e100).pole(5e83).integrate();
        assertTrue(result.status().converged(), result::summary);
        assertEquals(-1.0, result.value(), 1e-15);
    }

    @Test
    void principalValueCountsPoleAgainstBudget() {
        Quadrature result = Integrator.principalValue().function(x -> 1.0)
                .bounds(-1.0, 1.0).pole(0.0).maxEvaluations(30).integrate();
        assertEquals(Quadrature.Status.MAX_EVALUATIONS_REACHED, result.status());
        assertTrue(result.evaluations() <= 30);
    }

    @Test
    void insufficientBudgetDoesNotStartGaussKronrodRule() {
        var outside = Integrator.principalValue().function(x -> 1.0)
                .bounds(-1.0, 1.0).pole(2.0).maxEvaluations(14).integrate();
        var upper = Integrator.oscillatory(OscillatoryOpts.SIN_UPPER)
                .function(x -> Math.exp(-x)).lowerBound(0.0).omega(1e-6).maxEvaluations(14).integrate();
        for (var result : new Quadrature[]{outside, upper}) {
            assertEquals(Quadrature.Status.MAX_EVALUATIONS_REACHED, result.status());
            assertEquals(0, result.evaluations());
        }
    }
}
