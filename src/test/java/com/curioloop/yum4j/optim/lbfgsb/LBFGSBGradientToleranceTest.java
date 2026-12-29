package com.curioloop.yum4j.optim.lbfgsb;

import com.curioloop.yum4j.optim.Optimization;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LBFGSBGradientToleranceTest {
    @Test
    void constantOffsetCannotSubstituteForSmallProjectedGradient() {
        for (double offset : new double[]{0, 1e8}) {
            Optimization result = new LBFGSBProblem()
                    .initialPoint(10)
                    .objective((x, n, g) -> {
                        if (g != null) g[0] = x[0];
                        return offset + 0.5 * x[0] * x[0];
                    })
                    .gradientTolerance(1e-5)
                    .functionTolerance(1e-14)
                    .solve();

            assertEquals(Optimization.Status.GRADIENT_TOLERANCE_REACHED, result.status());
            assertEquals(0, result.solution()[0], 1e-5);
        }
    }
}
