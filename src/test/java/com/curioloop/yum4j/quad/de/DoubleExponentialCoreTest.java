package com.curioloop.yum4j.quad.de;

import com.curioloop.yum4j.quad.Quadrature;
import com.curioloop.yum4j.quad.special.EndpointOpts;
import com.curioloop.yum4j.quad.special.EndpointSingularIntegral;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DoubleExponentialCoreTest {

    @Test
    void reusedPoolReleasesFailedCallbackBeforeChangingMode() {
        DEPool pool = new DEPool();
        assertThrows(IllegalStateException.class, () -> DoubleExponentialCore.tanhSinh(
            (x, c) -> { throw new IllegalStateException(); }, 0, 1, 1e-10, 10, 4 * Double.MIN_VALUE, pool));
        assertEquals(6, DoubleExponentialCore.tanhSinh(x -> x, 2, 4, 1e-10, 10, 4 * Double.MIN_VALUE, pool)
            .value(), 1e-12);
    }

    @Test
    void logarithmicTransformTracksBuilderChangesAndCountsPerSolve() {
        DEPool pool = new DEPool();
        int[] calls = {0};
        var p = new EndpointSingularIntegral(EndpointOpts.LOG_LEFT)
            .bounds(0, 1).function(x -> { calls[0]++; return x; });
        for (int i = 0; i < 2; i++) {
            calls[0] = 0;
            Quadrature q = p.integrateLogarithmic(pool);
            assertEquals(-.25, q.value(), 1e-12);
            assertEquals(calls[0], q.evaluations());
        }
        assertEquals(-.75, p.opts(EndpointOpts.LOG_RIGHT).integrateLogarithmic(pool).value(), 1e-12);
        assertEquals(-1, p.function(x -> 1).integrateLogarithmic(pool).value(), 1e-12);
        assertEquals(2 * (Math.log(2) - 1), p.bounds(2, 4).integrateLogarithmic(pool).value(), 1e-12);
        assertEquals(2 * Math.log(2) - 1, p.exponents(0, 1).integrateLogarithmic(pool).value(), 1e-12);
    }

    @Test
    void tanhSinhIntegratesSmoothPolynomial() {
        double value = DoubleExponentialCore.tanhSinh(x -> x * x, 0.0, 2.0, 1.0e-10, 15, 4.0 * Double.MIN_VALUE)
            .value();
        assertEquals(8.0 / 3.0, value, 1.0e-10);
    }

    @Test
    void tanhSinhHandlesEndpointSingularity() {
        double value = DoubleExponentialCore.tanhSinh(
            x -> 1.0 / Math.sqrt(x),
            0.0,
            1.0,
            1.0e-12,
            20,
            4.0 * Double.MIN_VALUE
        ).value();
        assertEquals(2.0, value, 2.0e-8);
    }

    @Test
    void tanhSinhHandlesSemiInfiniteInterval() {
        double value = DoubleExponentialCore.tanhSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            15,
            4.0 * Double.MIN_VALUE
        ).value();
        assertEquals(1.0, value, 1.0e-10);
    }

    @Test
    void tanhSinhHandlesWholeRealLine() {
        double value = DoubleExponentialCore.tanhSinh(
            x -> Math.exp(-x * x),
            Double.NEGATIVE_INFINITY,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            15,
            4.0 * Double.MIN_VALUE
        ).value();
        assertEquals(Math.sqrt(Math.PI), value, 1.0e-10);
    }

    @Test
    void tanhSinhSupportsComplementAwareIntegrands() {
        double value = DoubleExponentialCore.tanhSinh(
            (x, complement) -> 1.0 / Math.sqrt(complement),
            0.0,
            1.0,
            1.0e-10,
            15,
            4.0 * Double.MIN_VALUE
        ).value();
        assertEquals(2.0 * Math.sqrt(2.0), value, 1.0e-8);
    }

    @Test
    void tanhSinhAppliesCustomComplementWithoutChangingCachedRows() {
        DEPool pool = new DEPool();
        Quadrature first = DoubleExponentialCore.tanhSinh(x -> 1.0, 0.0, 1.0, 1.0e-10, 10, 1.0e-15, pool);
        assertEquals(1.0, first.value(), 1.0e-10);
        DETable cached = pool.refine;

        Quadrature pruned = DoubleExponentialCore.tanhSinh(x -> 1.0, 0.0, 1.0, 1.0e-10, 10, 1.0e-4, pool);
        assertEquals(1.0 - 1.0e-4, pruned.value(), 2.0e-6);
        assertSame(cached, pool.refine);
        assertEquals(first.value(),
            DoubleExponentialCore.tanhSinh(x -> 1.0, 0.0, 1.0, 1.0e-10, 10, 1.0e-15, pool).value());
    }

    @Test
    void tanhSinhPreservesMidpointWhenCoarsePairsArePruned() {
        Quadrature result = DoubleExponentialCore.tanhSinh((x, c) -> {
            assertTrue(c >= 1.0);
            assertEquals(Math.min(x - 2.0, 6.0 - x), c, 1.0e-15);
            return 1.0;
        }, 2.0, 6.0, 1.0e-10, 10, 0.5);
        assertEquals(2.0, result.value(), 0.005);
    }

    @Test
    void tanhSinhClampsSubnormalMinComplementToBoostFloor() {
        Quadrature clamped = DoubleExponentialCore.tanhSinh(
            (x, complement) -> 1.0 / Math.sqrt(Math.abs(complement)),
            0.0,
            1.0,
            1.0e-10,
            15,
            4.0 * Double.MIN_VALUE
        );
        Quadrature boostFloor = DoubleExponentialCore.tanhSinh(
            (x, complement) -> 1.0 / Math.sqrt(Math.abs(complement)),
            0.0,
            1.0,
            1.0e-10,
            15,
            DoubleExponentialCore.DEFAULT_MIN_COMPLEMENT
        );
        assertEquals(boostFloor.value(), clamped.value(), 0.0);
        assertEquals(boostFloor.estimatedError(), clamped.estimatedError(), 0.0);
        assertEquals(boostFloor.iterations(), clamped.iterations());
        assertEquals(boostFloor.status(), clamped.status());
    }

    @Test
    void expSinhIntegratesSemiInfiniteExponentialTail() {
        double value = DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            9
        ).value();
        assertEquals(1.0, value, 1.0e-10);
    }

    @Test
    void expSinhRetainsSeparatedPeaksAcrossANegligibleCoarseNode() {
        Quadrature result = DoubleExponentialCore.expSinh(x -> {
            double t = x / 1.0e6;
            return Math.exp(-x) + t * t * t * t * Math.exp(-t) / 24.0e6;
        }, 0.0, Double.POSITIVE_INFINITY, 1.0e-10, 9);
        assertEquals(2.0, result.value(), 1.0e-10);
        assertEquals(Quadrature.Status.CONVERGED, result.status());
    }

    @Test
    void expSinhRetainsBoostBakedRowsWhenRequestedRefinementsAreZero() {
        double value = DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            0
        ).value();
        assertEquals(1.0, value, 1.0e-10);
    }

    @Test
    void expSinhReusesRefineTableFromPool() {
        DEPool pool = new DEPool();

        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            9,
            pool
        );
        DETable cached = pool.refine;

        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            9,
            pool
        );

        assertSame(cached, pool.refine);
    }

    @Test
    void expSinhUsesPoolRefineRowsToLimitCachedRefineDepth() {
        DEPool pool = new DEPool();
        int baseRows = DEOpts.EXP_SINH.baseTable().rowCount();
        int largerMaxRefinements = baseRows + 2;
        int smallerMaxRefinements = baseRows;

        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            largerMaxRefinements,
            pool
        );
        DETable cached = pool.refine;
        int cachedRows = cached.rowCount();

        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            smallerMaxRefinements,
            pool
        );

        assertSame(cached, pool.refine);
        assertEquals(baseRows + 1, pool.refineRows);
        assertEquals(cachedRows, pool.refine.rowCount());
    }

    @Test
    void expSinhRejectsFiniteIntervals() {
        assertThrows(
            IllegalArgumentException.class,
            () -> DoubleExponentialCore.expSinh(x -> x, 0.0, 1.0, 1.0e-8, 9)
        );
    }

    @Test
    void sinhSinhIntegratesGaussianOverWholeRealLine() {
        double value = DoubleExponentialCore.sinhSinh(x -> Math.exp(-x * x), 1.0e-10, 9).value();
        assertEquals(Math.sqrt(Math.PI), value, 1.0e-10);
    }

    @Test
    void sinhSinhRetainsBoostBakedRowsWhenRequestedRefinementsAreZero() {
        double value = DoubleExponentialCore.sinhSinh(x -> Math.exp(-x * x), 1.0e-10, 0).value();
        assertEquals(Math.sqrt(Math.PI), value, 1.0e-10);
    }

    @Test
    void tanhSinhRetainsBoostBakedRowsWhenRequestedRefinementsAreZero() {
        double value = DoubleExponentialCore.tanhSinh(
            x -> x * x,
            0.0,
            2.0,
            1.0e-10,
            0,
            4.0 * Double.MIN_VALUE
        ).value();
        assertEquals(8.0 / 3.0, value, 1.0e-10);
    }

    @Test
    void builderUsesExternalPoolForTanhSinhReuse() {
        DEPool pool = new DEPool();
        DoubleExponentialIntegral integral = new DoubleExponentialIntegral(DEOpts.TANH_SINH)
            .function(x -> x * x)
            .bounds(0.0, 2.0)
            .tolerance(1.0e-10)
            .maxRefinements(12);

        integral.integrate(pool);
        DETable cached = pool.refine;
        integral.integrate(pool);

        assertNotNull(cached);
        assertSame(cached, pool.refine);
    }

    @Test
    void defaultTanhSinhRefineIsSharedAcrossFreshPools() {
        DEPool first = new DEPool();
        DoubleExponentialCore.tanhSinh(
            x -> x * x,
            0.0,
            1.0,
            1.0e-10,
            DoubleExponentialCore.DEFAULT_TANH_SINH_REFINEMENTS,
            DoubleExponentialCore.DEFAULT_MIN_COMPLEMENT,
            first
        );
        DETable cached = first.refine;

        DEPool second = new DEPool();
        DoubleExponentialCore.tanhSinh(
            x -> x * x,
            0.0,
            1.0,
            1.0e-10,
            DoubleExponentialCore.DEFAULT_TANH_SINH_REFINEMENTS,
            DoubleExponentialCore.DEFAULT_MIN_COMPLEMENT,
            second
        );

        assertNotNull(cached);
        assertSame(cached, second.refine);
    }

    @Test
    void defaultExpSinhRefineIsSharedAcrossFreshPools() {
        DEPool first = new DEPool();
        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            DoubleExponentialCore.DEFAULT_HALF_LINE_REFINEMENTS,
            first
        );
        DETable cached = first.refine;

        DEPool second = new DEPool();
        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            DoubleExponentialCore.DEFAULT_HALF_LINE_REFINEMENTS,
            second
        );

        assertNotNull(cached);
        assertSame(cached, second.refine);
    }

    @Test
    void endpointLogarithmicBuilderUsesExplicitDeWorkspace() {
        EndpointSingularIntegral integral = new EndpointSingularIntegral(EndpointOpts.LOG_LEFT)
            .function(x -> 1.0)
            .bounds(0.0, 1.0)
            .exponents(0.0, 0.0)
            .tolerances(1.0e-10, 1.0e-10);
        DEPool pool = new DEPool();

        Quadrature first = integral.integrateLogarithmic(pool);
        DETable cached = pool.refine;
        Quadrature second = integral.integrateLogarithmic(pool);

        assertNotNull(cached);
        assertSame(cached, pool.refine);
        assertEquals(first.value(), second.value(), 0.0);
        assertEquals(first.estimatedError(), second.estimatedError(), 0.0);
        assertEquals(first.status(), second.status());
    }

    @Test
    void poolSwitchesCachedRuleWhenRuleFamilyChanges() {
        DEPool pool = new DEPool();

        DoubleExponentialCore.expSinh(
            x -> Math.exp(-x),
            0.0,
            Double.POSITIVE_INFINITY,
            1.0e-10,
            9,
            pool
        );
        DETable expCached = pool.refine;
        assertSame(DEOpts.EXP_SINH, pool.opts);

        DoubleExponentialIntegral integral = new DoubleExponentialIntegral(DEOpts.TANH_SINH)
            .function(x -> x * x)
            .bounds(0.0, 2.0)
            .tolerance(1.0e-10)
            .maxRefinements(12);

        integral.integrate(pool);

        assertSame(DEOpts.TANH_SINH, pool.opts);
        assertNotSame(expCached, pool.refine);
    }
}