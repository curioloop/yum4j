package com.curioloop.yum4j.optim.subplex;

import com.curioloop.yum4j.optim.Bound;
import com.curioloop.yum4j.optim.Optimization;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SubplexEvaluationBudgetTest {
    @Test
    void singleEvaluationUsesProjectedStart() {
        double[] start = {-3, 4};
        Optimization result = new SubplexProblem()
                .initialPoint(start)
                .bounds(Bound.atLeast(1), Bound.atMost(2))
                .objective((x, n) -> x[0] - x[1])
                .maxEvaluations(1).solve();

        assertArrayEquals(new double[]{1, 2}, result.solution());
        assertEquals(-1, result.cost());
        assertArrayEquals(new double[]{-3, 4}, start);
    }

    @Test
    void partialSimplexReturnsBestEvaluatedVertexAndItsCost() {
        Optimization result = new SubplexProblem()
                .initialPoint(3, 4)
                .initialStep(-1, -1)
                .objective((x, n) -> x[0] * x[0] + x[1] * x[1])
                .maxEvaluations(2).solve();

        assertEquals(Optimization.Status.MAX_EVALUATIONS_REACHED, result.status());
        assertEquals(2, result.evaluations());
        assertArrayEquals(new double[]{2, 4}, result.solution());
        assertEquals(20, result.cost());
    }

    @Test
    void savesImprovingReflectionWithoutEvaluatingExpansion() {
        int[] calls = {0};
        Optimization result = new SubplexProblem()
                .initialPoint(3).initialStep(-1)
                .objective((x, n) -> {
                    calls[0]++;
                    return x[0] * x[0];
                })
                .maxEvaluations(3).solve();

        assertEquals(3, calls[0]);
        assertEquals(Optimization.Status.MAX_EVALUATIONS_REACHED, result.status());
        assertEquals(1, result.solution()[0]);
        assertEquals(1, result.cost());
    }

    @Test
    void exhaustedContractionBudgetDoesNotTriggerShrinkOrConvergence() {
        int[] calls = {0};
        Optimization result = new SubplexProblem()
                .initialPoint(0).initialStep(1)
                .objective((x, n) -> {
                    calls[0]++;
                    return 1;
                })
                .maxEvaluations(4).solve();

        assertEquals(4, calls[0]);
        assertEquals(Optimization.Status.MAX_EVALUATIONS_REACHED, result.status());
    }
}
