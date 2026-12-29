package com.curioloop.yum4j.optim.slsqp;

import com.curioloop.yum4j.optim.Bound;
import com.curioloop.yum4j.optim.Optimization;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SLSQPInitialBoundsTest {
    @Test
    void projectsBeforeObjectiveAndConstraintCallbacks() {
        double[] start = {-3, 4};
        double[] projected = {1, 2};
        Optimization result = new SLSQPProblem()
                .initialPoint(start)
                .bounds(Bound.atLeast(1), Bound.atMost(2))
                .objective((x, n, g) -> {
                    assertArrayEquals(projected, x);
                    if (g != null) {
                        g[0] = 1;
                        g[1] = -1;
                    }
                    return x[0] - x[1];
                })
                .inequalityConstraints((x, n, g) -> {
                    assertArrayEquals(projected, x);
                    if (g != null) {
                        g[0] = 1;
                        g[1] = 1;
                    }
                    return x[0] + x[1];
                })
                .solve();

        assertArrayEquals(projected, result.solution());
        assertEquals(-1, result.cost());
        assertArrayEquals(new double[]{-3, 4}, start);
    }
}
