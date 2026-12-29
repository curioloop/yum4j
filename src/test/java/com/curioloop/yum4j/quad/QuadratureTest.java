/*
 * Copyright (c) 2025 curioloop. All rights reserved.
 */
package com.curioloop.yum4j.quad;

import com.curioloop.yum4j.math.Gamma;
import com.curioloop.yum4j.quad.adapt.AdaptivePool;
import com.curioloop.yum4j.quad.adapt.AdaptiveIntegral;
import com.curioloop.yum4j.quad.adapt.AdaptiveRule;
import com.curioloop.yum4j.quad.gauss.FixedIntegral;
import com.curioloop.yum4j.quad.gauss.rule.GeneralizedHermiteRule;
import com.curioloop.yum4j.quad.gauss.rule.GeneralizedLaguerreRule;
import com.curioloop.yum4j.quad.gauss.rule.JacobiRule;
import com.curioloop.yum4j.quad.gauss.GaussRule;
import com.curioloop.yum4j.quad.special.EndpointOpts;
import com.curioloop.yum4j.quad.special.ImproperOpts;
import com.curioloop.yum4j.quad.special.OscillatoryOpts;
import com.curioloop.yum4j.quad.special.OscillatoryPool;
import com.curioloop.yum4j.quad.gauss.GaussPool;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.data.Offset.offset;

class QuadratureTest {

    private static final double EPS = 1e-12;
    private static final double LOOSE = 1e-8;

    @Test
    void standardTablesMatchGeneratedRulesAndRemainPrivate() {
        GaussPool pool = new GaussPool();
        for (GaussRule rule : new GaussRule[]{GaussRule.legendre(), GaussRule.laguerre(), GaussRule.hermite()}) {
            for (int n = 8; n <= 128; n *= 2) {
                pool.ensure(n, rule);
                double[] nodes = pool.nodes(), weights = pool.weights();
                rule.generate(pool);
                assertThat(pool.nodes()).containsExactly(nodes);
                assertThat(pool.weights()).containsExactly(weights);
                pool.arena()[0] = Double.NaN;
                assertThat(new GaussPool().ensure(n, rule).nodeAt(0)).isEqualTo(nodes[0]);
            }
        }
    }

    @Test
    void changingRuleAndOrderResetsTheEigenvectorRow() {
        GaussPool pool = new GaussPool();
        for (int n : new int[]{23, 1, 11, 17}) {
            for (GaussRule rule : new GaussRule[]{GaussRule.jacobi(.5, -.5), GaussRule.hermite(.75)}) {
                GaussPool fresh = new GaussPool().ensure(n, rule);
                assertThat(pool.ensure(n, rule).weights()).containsExactly(fresh.weights());
            }
        }
    }

    @Test
    void preparedBreakpointsSurviveInputMutationAndRecheckBounds() {
        double[] points = {.75, .25, .25};
        var p = Integrator.adaptive().breakpoints(points).function(x -> x < .25 ? 1 : 0).bounds(0, 1);
        points[1] = points[2] = 0;
        assertThat(p.integrate().evaluations()).isEqualTo(45);
        assertThat(p.integrate().value()).isCloseTo(.25, offset(EPS));
        assertThatThrownBy(() -> p.bounds(.25, 1).integrate()).isInstanceOf(IllegalArgumentException.class);
        assertThat(p.bounds(0, 1).breakpoints(.25).integrate().evaluations()).isEqualTo(30);
    }

    @Test
    void asymmetricJacobiHasNonzeroFirstMomentAtZeroExponentSum() {
        for (int n : new int[]{1, 4, 16}) {
            double integral = Integrator.weighted().rule(GaussRule.jacobi(.5, -.5))
                    .points(n).function(x -> x).integrate();
            assertThat(integral).isCloseTo(-Math.PI / 2, offset(EPS));
        }
    }

    @Test
    void adaptiveBudgetsApplyToWholePanelsAcrossBreakpoints() {
        for (AdaptiveRule rule : AdaptiveRule.values()) {
            int[] calls = {0};
            var p = Integrator.adaptive().function(x -> { calls[0]++; return 1; }).bounds(0, 1).rule(rule);
            int cost = rule == AdaptiveRule.GK15 ? 15 : 9;
            for (int limit : new int[]{1, 5, cost - 1, cost}) {
                calls[0] = 0;
                Quadrature result = p.maxEvaluations(limit).integrate();
                assertThat(result.evaluations()).isEqualTo(calls[0]).isLessThanOrEqualTo(limit);
                assertThat(result.status()).isEqualTo(limit == cost ? Quadrature.Status.CONVERGED
                        : Quadrature.Status.MAX_EVALUATIONS_REACHED);
            }
            calls[0] = 0;
            Quadrature split = p.breakpoints(.5).maxEvaluations(2 * cost - 1).integrate();
            assertThat(split.status()).isEqualTo(Quadrature.Status.MAX_EVALUATIONS_REACHED);
            assertThat(split.evaluations()).isEqualTo(calls[0]).isLessThan(2 * cost);
            Quadrature exact = p.maxSubdivisions(1).maxEvaluations(2 * cost).integrate();
            assertThat(exact.status()).isEqualTo(Quadrature.Status.CONVERGED);
            assertThat(exact.evaluations()).isEqualTo(2 * cost);
        }
    }

    @Test
    void lobattoHonorsBreakpointsAndGlobalTolerance() {
        var p = Integrator.adaptive().rule(AdaptiveRule.GAUSS_LOBATTO).bounds(0, 1)
                .function(x -> x >= .001 && x < .002 ? 1 : 0);
        assertThatThrownBy(() -> p.breakpoints(2).integrate()).isInstanceOf(IllegalArgumentException.class);
        Quadrature pulse = p.breakpoints(.001, .002).integrate();
        assertThat(pulse.status().converged()).isTrue();
        assertThat(pulse.value()).isCloseTo(.001, offset(EPS));
        Quadrature wave = p.breakpoints().function(x -> Math.sin(30*x)).tolerances(1e-8, 0).integrate();
        assertThat(wave.status().converged()).isTrue();
        assertThat(wave.estimatedError()).isLessThanOrEqualTo(1e-8);
        assertThat(wave.value()).isCloseTo((1 - Math.cos(30)) / 30, offset(1e-8));
    }

    @Test
    void extremeFiniteIntervalsAndOrdinates() {
        assertThat(Integrator.fixed().bounds(1e308, 1.1e308).points(8).function(x -> x / 1e308)
                .integrate() / 1e307).isCloseTo(1.05, offset(EPS));
        for (AdaptiveRule rule : AdaptiveRule.values()) {
            var p = Integrator.adaptive().rule(rule).bounds(0, .5).function(x -> 1e308);
            Quadrature result = p.integrate();
            assertThat(result.status().converged()).isTrue();
            assertThat(result.value() / 1e308).isCloseTo(.5, offset(EPS));
            assertThat(p.bounds(0, 3).integrate().status().converged()).isFalse();
            assertThatThrownBy(() -> p.tolerances(Double.NaN, 1e-8).integrate())
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Test
    void fixedProblemMatchesStaticFixedQuadrature() {
        FixedIntegral problem = Integrator.fixed().function(x -> x * x * x * x * x).bounds(0.0, 1.0)
                .points(3);

        GaussPool workspace = new GaussPool();
        double integral = problem.integrate(workspace);

        assertThat(integral).isCloseTo(1.0 / 6.0, offset(EPS));
        assertThat(workspace.arena()).isNotNull();
    }

    @Test
    void ruleIntegralProblemMatchesHermiteRule() {
        double integral = Integrator.weighted().function(x -> 1.0)
                .points(1)
                .rule(GaussRule.hermite())
                .integrate();

        assertThat(integral).isCloseTo(Math.sqrt(Math.PI), offset(EPS));
    }

    @Test
    void adaptiveProblemAllocAndSolveReuseWorkspace() {
        AdaptiveIntegral problem = Integrator.adaptive().function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-12, 1e-12);

        AdaptivePool workspace = new AdaptivePool();
        Quadrature result = problem.integrate(workspace);
        double[] arena = workspace.arena();  // arena allocated after first integrate

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(2.0, offset(1e-12));
        // second integrate reuses the same arena
        problem.integrate(workspace);
        assertThat(workspace.arena()).isSameAs(arena);
    }

    @Test
    void typedWorkspacesAreNoLongerLegacyPools() {
        assertThat(new GaussPool()).isNotNull();
        assertThat(new AdaptivePool()).isNotNull();
    }

    @Test
    void principalValueProblemMatchesSymmetricConstantCase() {
        Quadrature result = Integrator.principalValue()
                .function(x -> 1.0).bounds(0.0, 1.0).pole(0.5)
                .tolerances(1e-12, 1e-12)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(0.0, offset(EPS));
    }

    @Test
    void endpointSingularProblemMatchesUnitWeightCase() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(-0.5, 0.0)
                .tolerances(1e-10, 1e-10)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(2.0, offset(1e-8));
    }

    @Test
    void oscillatoryProblemUpperMatchesDecayingExponential() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-2.5 * x)).lowerBound(0.0).omega(2.3)
                .tolerances(1e-10, 1e-10)
                .integrate();

        double expected = 2.5 / (2.5 * 2.5 + 2.3 * 2.3);
        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void oscillatoryUpperAcceptsSpecializedWorkspace() {
        var problem = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-2.5 * x)).lowerBound(0.0).omega(2.3)
                .tolerances(1e-10, 1e-10);
        OscillatoryPool workspace = new OscillatoryPool();

        Quadrature first = problem.integrate(workspace);
        Quadrature second = problem.integrate(workspace);

        double expected = 2.5 / (2.5 * 2.5 + 2.3 * 2.3);
        assertThat(first.status().converged()).isTrue();
        assertThat(second.status().converged()).isTrue();
        assertThat(first.value()).isCloseTo(expected, offset(1e-9));
        assertThat(second.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void fixedProblemRequiresPointsBeforeSolve() {
        FixedIntegral problem = Integrator.fixed().function(Math::sin).bounds(0.0, 1.0);

        assertThatThrownBy(problem::integrate)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("Missing required parameter: points");
    }

    @Test
    void fixedLegendreIsExactForDegreeFivePolynomial() {
        double integral = Integrator.fixed().function(x -> x * x * x * x * x).bounds(0.0, 1.0).points(3).integrate();

        assertThat(integral).isCloseTo(1.0 / 6.0, offset(EPS));
    }

    @Test
    void canonicalLegendreRuleIntegratesOnMinusOneToOne() {
        double integral = Integrator.weighted().function(x -> x * x).points(2).rule(GaussRule.legendre()).integrate();

        assertThat(integral).isCloseTo(2.0 / 3.0, offset(EPS));
    }

    @Test
    void hermiteRuleIntegratesConstantWeightExactly() {
        double integral = Integrator.weighted().function(x -> 1.0).points(1).rule(GaussRule.hermite()).integrate();

        assertThat(integral).isCloseTo(Math.sqrt(Math.PI), offset(EPS));
    }

    @Test
    void laguerreRuleIntegratesLinearMomentExactly() {
        double integral = Integrator.weighted().function(x -> x).points(1).rule(GaussRule.laguerre()).integrate();

        assertThat(integral).isCloseTo(1.0, offset(EPS));
    }

    @Test
    void jacobiRuleIntegratesChebyshevWeightExactly() {
        double integral = Integrator.weighted().function(x -> 1.0).points(1).rule(new JacobiRule(-0.5, -0.5)).integrate();

        assertThat(integral).isCloseTo(Math.PI, offset(EPS));
    }

    @Test
    void jacobiRuleRejectsInvalidExponent() {
        assertThatThrownBy(() -> new JacobiRule(-1.0, 0.0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("alpha must be > -1");
    }

    @Test
    void adaptiveMatchesSineIntegral() {
        Quadrature result = Integrator.adaptive().function(Math::sin).bounds(0.0, Math.PI).tolerances(1e-12, 1e-12).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(2.0, offset(1e-12));
        assertThat(result.estimatedError()).isLessThan(1e-8);
        assertThat(result.evaluations()).isPositive();
    }

    @Test
    void adaptiveImproperUpperMatchesDecayingExponential() {
        Quadrature result = Integrator.improper(ImproperOpts.UPPER)
                .function(x -> Math.exp(-x)).lowerBound(0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(1.0, offset(1e-9));
    }

    @Test
    void adaptiveImproperWholeLineMatchesLorentzianIntegral() {
        Quadrature result = Integrator.improper(ImproperOpts.WHOLE_LINE)
                .function(x -> 1.0 / (1.0 + x * x))
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(Math.PI, offset(1e-9));
    }

    @Test
    void oscillatorySineFiniteMatchesReferenceFormula() {
        double omega = Math.pow(2.0, 3.4);
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.SIN)
                .function(x -> Math.exp(20.0 * (x - 1.0))).lowerBound(0.0).upperBound(1.0).omega(omega)
                .tolerances(1e-11, 1e-11).integrate();

        double expected = (20.0 * Math.sin(omega)
            - omega * Math.cos(omega)
            + omega * Math.exp(-20.0))
            / (400.0 + omega * omega);

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void oscillatoryCosFiniteMatchesReferenceFormula() {
        double omega = 7.5;
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS)
                .function(x -> Math.exp(20.0 * (x - 1.0))).lowerBound(0.0).upperBound(1.0).omega(omega)
                .tolerances(1e-11, 1e-11).integrate();

        double expected = (20.0 * Math.cos(omega)
            + omega * Math.sin(omega)
            - 20.0 * Math.exp(-20.0))
            / (400.0 + omega * omega);

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void oscillatorySineUpperMatchesDecayingExponential() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.SIN_UPPER)
                .function(x -> Math.exp(-4.0 * x)).lowerBound(0.0).omega(3.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(3.0 / 25.0, offset(1e-9));
    }

    @Test
    void oscillatoryCosUpperMatchesDecayingExponential() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-2.5 * x)).lowerBound(0.0).omega(2.3)
                .tolerances(1e-10, 1e-10).integrate();

        double expected = 2.5 / (2.5 * 2.5 + 2.3 * 2.3);
        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void oscillatorySinUpperWithZeroFrequencyIsExactlyZero() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.SIN_UPPER)
                .function(x -> Math.exp(-x)).lowerBound(0.0).omega(0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isZero();
        assertThat(result.evaluations()).isZero();
    }

    @Test
    void oscillatoryUpperReportsCycleLimit() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-0.01 * x)).lowerBound(0.0).omega(1.0)
                .tolerances(1e-12, 1e-12)
                .maxCycles(1)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_CYCLES_REACHED);
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void oscillatoryRejectsNonFiniteFrequency() {
        assertThatThrownBy(() -> Integrator.oscillatory(OscillatoryOpts.COS)
                .function(Math::sin).lowerBound(0.0).upperBound(1.0).omega(Double.NaN)
                .tolerances(1e-8, 1e-8).integrate())
            .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("omega must be finite");
    }

    @Test
    void endpointSingularMatchesSciPyReferenceCase() {
        double a = 1.5;
        Quadrature result = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> 1.0 / (1.0 + x + Math.pow(2.0, -a)))
                .bounds(-1.0, 1.0).exponents(-0.5, -0.5)
                .tolerances(1e-10, 1e-10).integrate();

        double expected = Math.PI / Math.sqrt(Math.pow(1.0 + Math.pow(2.0, -a), 2.0) - 1.0);
        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-8));
    }

    @Test
    void endpointSingularLogLeftMatchesUnitIntervalConstant() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_LEFT)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(0.0, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(-1.0, offset(1e-8));
    }

    @Test
    void endpointSingularLogRightMatchesUnitIntervalConstant() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_RIGHT)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(0.0, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(-1.0, offset(1e-8));
    }

    @Test
    void endpointSingularDoubleLogMatchesKnownIntegral() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_BOTH)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(0.0, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        double expected = 2.0 - Math.PI * Math.PI / 6.0;
        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-8));
    }

    @Test
    void endpointSingularLogLeftHandlesTinyIntervalNearBoundaryExponent() {
        double upper = 1e-8;
        double alpha = -0.5;
        double exponent = alpha + 1.0;
        double expected = Math.exp(exponent * Math.log(upper))
                * (Math.log(upper) / exponent - 1.0 / (exponent * exponent));

        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_LEFT)
                .function(x -> 1.0).bounds(0.0, upper).exponents(alpha, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(Math.abs((result.value() - expected) / expected)).isLessThan(1e-6);
    }

    @Test
    void endpointSingularLogLeftHandlesNearMinusOneExponent() {
        double alpha = -0.999;
        double exponent = alpha + 1.0;
        double expected = -1.0 / (exponent * exponent);

        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_LEFT)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(alpha, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(Math.abs((result.value() - expected) / expected)).isLessThan(5e-7);
    }

    @Test
    void endpointSingularLogRightHandlesNearMinusOneExponent() {
        double beta = -0.999;
        double exponent = beta + 1.0;
        double expected = -1.0 / (exponent * exponent);

        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_RIGHT)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(0.0, beta)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(Math.abs((result.value() - expected) / expected)).isLessThan(5e-7);
    }

    @Test
    void endpointSingularRelativeOnlyLogIntegralDoesNotFalseConverge() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_LEFT)
                .function(x -> 1.0 - 4.0 * x).bounds(0.0, 1.0).exponents(0.0, 0.0)
                .tolerances(0.0, 1e-8).integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_REFINEMENTS_REACHED);
        assertThat(result.status().converged()).isFalse();
        assertThat(result.estimatedError()).isPositive();
        assertThat(result.evaluations()).isPositive();
    }

    @Test
    void endpointSingularSuccessfulLogIntegralReportsEvaluations() {
        Quadrature result = Integrator.endpointSingular(EndpointOpts.LOG_LEFT)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(0.0, 0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(-1.0, offset(1e-8));
        assertThat(result.evaluations()).isPositive();
    }

    @Test
    void endpointSingularRejectsInvalidExponent() {
        assertThatThrownBy(() -> Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(-1.0, 0.0)
                .tolerances(1e-8, 1e-8).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("alpha must be > -1");
    }

    @Test
    void principalValueMatchesSciPyReferenceCase() {
        double a = 0.4;
        Quadrature result = Integrator.principalValue()
                .function(x -> Math.pow(2.0, -a) / ((x - 1.0) * (x - 1.0) + Math.pow(4.0, -a)))
                .bounds(0.0, 5.0).pole(2.0)
                .tolerances(1e-10, 1e-10).integrate();

        double expected = ((Math.pow(2.0, -0.4) * Math.log(1.5)
            - Math.pow(2.0, -1.4) * Math.log((Math.pow(4.0, -a) + 16.0) / (Math.pow(4.0, -a) + 1.0))
            - Math.atan(Math.pow(2.0, a + 2.0))
            - Math.atan(Math.pow(2.0, a)))
            / (Math.pow(4.0, -a) + 1.0));

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(2e-8));
    }

    @Test
    void principalValueOfConstantOnSymmetricIntervalIsZero() {
        Quadrature result = Integrator.principalValue()
                .function(x -> 1.0).bounds(0.0, 1.0).pole(0.5)
                .tolerances(1e-12, 1e-12).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(0.0, offset(EPS));
    }

    @Test
    void principalValueOutsideIntervalMatchesOrdinaryWeightedIntegral() {
        Quadrature result = Integrator.principalValue()
                .function(Math::sin).bounds(0.0, 1.0).pole(2.0)
                .tolerances(1e-12, 1e-12).integrate();
        Quadrature reference = Integrator.adaptive().function(x -> Math.sin(x) / (x - 2.0)).bounds(0.0, 1.0).tolerances(1e-12, 1e-12).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(reference.value(), offset(1e-12));
    }

    @Test
    void principalValueRejectsEndpointPole() {
        assertThatThrownBy(() -> Integrator.principalValue()
                .function(Math::sin).bounds(0.0, 1.0).pole(0.0)
                .tolerances(1e-8, 1e-8).integrate())
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("pole must not coincide");
    }

    @Test
    void principalValueRejectsPoleTooCloseToEndpoint() {
        assertThatThrownBy(() -> Integrator.principalValue()
                .function(x -> 1.0).bounds(0.0, 1.0).pole(Math.nextUp(0.0))
                .tolerances(1e-8, 1e-8).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("too close");
    }

    @Test
    void adaptiveRejectsZeroTolerances() {
        assertThatThrownBy(() -> Integrator.adaptive().function(Math::sin).bounds(0.0, 1.0).tolerances(0.0, 0.0).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("must not both be zero");
    }

    @Test
    void adaptiveReportsSubdivisionLimit() {
        Quadrature result = Integrator.adaptive().function(x -> x < 0.1 ? 0.0 : 1.0).bounds(0.0, 1.0)
                .tolerances(1e-12, 1e-12)
                .maxSubdivisions(1)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_SUBDIVISIONS_REACHED);
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void adaptiveWithBreakpointsHandlesDiscontinuity() {
        Quadrature result = Integrator.adaptive().function(x -> x < 0.0 ? 0.0 : 1.0).bounds(-1.0, 1.0).breakpoints(0.0).tolerances(1e-12, 1e-12).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(1.0, offset(EPS));
    }

    @Test
    void adaptiveBreakpointsRejectOutOfRangePoint() {
        assertThatThrownBy(() -> Integrator.adaptive().function(Math::sin).bounds(0.0, 1.0).breakpoints(1.0).tolerances(1e-8, 1e-8).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("strictly inside");
    }

    @Test
    void improperUpperRejectsNonFiniteLowerBound() {
        assertThatThrownBy(() -> Integrator.improperFixed(ImproperOpts.UPPER)
                .function(x -> Math.exp(-x)).lowerBound(Double.NaN).points(16).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("min must be finite");
    }

    @Test
    void improperUpperMatchesDecayingExponential() {
        double integral = Integrator.improperFixed(ImproperOpts.UPPER)
                .function(x -> Math.exp(-x)).lowerBound(0.0).points(32)
                .integrate().value();

        assertThat(integral).isCloseTo(1.0, offset(LOOSE));
    }

    @Test
    void improperLowerMatchesDecayingExponential() {
        double integral = Integrator.improperFixed(ImproperOpts.LOWER)
                .function(Math::exp).upperBound(0.0).points(32)
                .integrate().value();

        assertThat(integral).isCloseTo(1.0, offset(LOOSE));
    }

    @Test
    void improperWholeLineMatchesLorentzianIntegral() {
        double integral = Integrator.improperFixed(ImproperOpts.WHOLE_LINE)
                .function(x -> 1.0 / (1.0 + x * x)).points(48)
                .integrate().value();

        assertThat(integral).isCloseTo(Math.PI, offset(LOOSE));
    }

    @Test
    void fixedRejectsInfiniteBounds() {
        assertThatThrownBy(() -> Integrator.fixed().function(Math::sin).bounds(0.0, Double.POSITIVE_INFINITY).points(8).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("finite bounds");
    }

    @Test
    void legacyWorkspaceStillBridgesRuleCalls() {
        GaussPool pool = new GaussPool();

        double fixed = Integrator.fixed().function(x -> x * x).bounds(0.0, 1.0).points(8).integrate(pool);
        double weighted = Integrator.weighted().function(x -> x).points(4).rule(GaussRule.laguerre()).integrate(pool);

        assertThat(fixed).isCloseTo(1.0 / 3.0, offset(EPS));
        assertThat(weighted).isCloseTo(1.0, offset(EPS));
    }

    @Test
    void legacyWorkspaceStillBridgesAdaptiveCalls() {
        AdaptivePool pool = new AdaptivePool();

        Quadrature result = Integrator.adaptive().function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-12, 1e-12)
                .integrate(pool);

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(2.0, offset(1e-12));
    }

    @Test
    void rulePoolReusesArenaOnSmallerRequests() {
        GaussPool pool = new GaussPool();

        Integrator.fixed().function(x -> x * x).bounds(0.0, 1.0).points(8).integrate(pool);
        double[] arena = pool.arena();

        Integrator.weighted().function(x -> x).points(4).rule(GaussRule.laguerre()).integrate(pool);

        assertThat(pool.arena()).isSameAs(arena);
        assertThat(pool.arena().length).isGreaterThanOrEqualTo(16);
    }

    @Test
    void adaptivePoolReusesArenaOnRepeatedAdaptiveCalls() {
        AdaptivePool pool = new AdaptivePool();

        Quadrature first = Integrator.adaptive().function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-12, 1e-12).integrate(pool);
        double[] arena = pool.arena();
        Quadrature second = Integrator.adaptive().function(x -> x * x).bounds(0.0, 1.0)
                .tolerances(1e-10, 1e-10).integrate(pool);

        assertThat(first.status().converged()).isTrue();
        assertThat(second.status().converged()).isTrue();
        assertThat(pool.arena()).isSameAs(arena);
        assertThat(pool.arena().length).isGreaterThanOrEqualTo(1024);
    }

    @Test
    void endpointSingularReusesGaussPool() {
        GaussPool pool = new GaussPool();

        Quadrature first = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> 1.0 / (1.0 + x)).bounds(0.0, 1.0).exponents(-0.5, 0.0)
                .tolerances(1e-10, 1e-10).integrate(pool);
        double[] arena = pool.arena();
        Quadrature second = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> 1.0).bounds(0.0, 1.0).exponents(-0.5, 0.0)
                .tolerances(1e-10, 1e-10).integrate(pool);

        assertThat(first.status().converged()).isTrue();
        assertThat(second.status().converged()).isTrue();
        assertThat(second.value()).isCloseTo(2.0, offset(1e-8));
        assertThat(pool.arena()).isSameAs(arena);
    }

    @Test
    void fixedRejectsNullRule() {
        assertThatThrownBy(() -> Integrator.fixed().function(Math::sin).bounds(0.0, 1.0).points(8).rule(null))
                .isInstanceOf(NullPointerException.class)
                .hasMessageContaining("rule must not be null");
    }

    @Test
    void fixedRejectsNaturalDomainRule() {
        assertThatThrownBy(() -> Integrator.fixed().function(Math::sin).bounds(0.0, 1.0).points(8).rule(GaussRule.hermite()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("GaussRule.legendre()");
    }

    // -----------------------------------------------------------------------
    // Generalized Laguerre and Hermite rules
    // -----------------------------------------------------------------------

    @Test
    void generalizedLaguerreZeroMomentMatchesGamma() {
        // ∫₀^∞ x^s·e^{-x} dx = Γ(s+1)  — integrate f(x)=1 with the weight absorbed
        double s = 1.5;
        double expected = Math.exp(Gamma.lgamma(s + 1.0));
        double result = Integrator.weighted()
                .function(x -> 1.0).points(8)
                .rule(new GeneralizedLaguerreRule(s))
                .integrate();
        assertThat(result).isCloseTo(expected, offset(EPS));
    }

    @Test
    void generalizedLaguerreIntegratesExponential() {
        // ∫₀^∞ x^s·e^{-x}·e^{-x} dx = ∫₀^∞ x^s·e^{-2x} dx = Γ(s+1)/2^{s+1}
        double s = 0.5;
        double expected = Math.exp(Gamma.lgamma(s + 1.0))
                         / Math.pow(2.0, s + 1.0);
        double result = Integrator.weighted()
                .function(x -> Math.exp(-x)).points(16)
                .rule(new GeneralizedLaguerreRule(s))
                .integrate();
        assertThat(result).isCloseTo(expected, offset(1e-10));
    }

    @Test
    void generalizedLaguerreS0MatchesStandardLaguerre() {
        // s=0 should match GaussRule.laguerre() exactly
        double r1 = Integrator.weighted().function(x -> x * x).points(4).rule(GaussRule.laguerre()).integrate();
        double r2 = Integrator.weighted().function(x -> x * x).points(4)
                .rule(new GeneralizedLaguerreRule(0.0)).integrate();
        assertThat(r1).isCloseTo(r2, offset(EPS));
    }

    @Test
    void generalizedHermiteZeroMomentMatchesGamma() {
        // ∫₋∞^∞ |x|^{2s}·e^{-x²} dx = Γ(s+1/2)
        double s = 1.0;
        double expected = Math.exp(Gamma.lgamma(s + 0.5));
        double result = Integrator.weighted()
                .function(x -> 1.0).points(8)
                .rule(new GeneralizedHermiteRule(s))
                .integrate();
        assertThat(result).isCloseTo(expected, offset(EPS));
    }

    @Test
    void generalizedHermiteS0MatchesStandardHermite() {
        // s=0 should match GaussRule.hermite() exactly
        double r1 = Integrator.weighted().function(x -> 1.0).points(1).rule(GaussRule.hermite()).integrate();
        double r2 = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(new GeneralizedHermiteRule(0.0)).integrate();
        assertThat(r1).isCloseTo(r2, offset(EPS));
    }

    @Test
    void generalizedLaguerreRejectsInvalidS() {
        assertThatThrownBy(() -> new GeneralizedLaguerreRule(-1.0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("s must be > -1");
    }

    @Test
    void generalizedHermiteRejectsInvalidS() {
        assertThatThrownBy(() -> new GeneralizedHermiteRule(-0.5))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("s must be > -1/2");
    }

    // -----------------------------------------------------------------------
    // Chebyshev and Gegenbauer rules
    // -----------------------------------------------------------------------

    @Test
    void chebyshev1ZeroMomentIsPI() {
        // ∫₋₁^1 1/√(1-x²) dx = π
        double result = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.chebyshev1()).integrate();
        assertThat(result).isCloseTo(Math.PI, offset(EPS));
    }

    @Test
    void chebyshev2ZeroMomentIsHalfPI() {
        // ∫₋₁^1 √(1-x²) dx = π/2
        double result = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.chebyshev2()).integrate();
        assertThat(result).isCloseTo(Math.PI / 2.0, offset(EPS));
    }

    @Test
    void gegenbauerHalfIsLegendre() {
        // λ=1/2: Gegenbauer reduces to Legendre, ∫₋₁^1 f(x) dx
        double r1 = Integrator.weighted().function(x -> x * x).points(2)
                .rule(GaussRule.legendre()).integrate();
        double r2 = Integrator.weighted().function(x -> x * x).points(2)
                .rule(GaussRule.gegenbauer(0.5)).integrate();
        assertThat(r1).isCloseTo(r2, offset(EPS));
    }

    @Test
    void gegenbauerZeroIsChebyshev1() {
        // λ=0: Gegenbauer reduces to Chebyshev 1st kind
        double r1 = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.chebyshev1()).integrate();
        double r2 = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.gegenbauer(0.0)).integrate();
        assertThat(r1).isCloseTo(r2, offset(EPS));
    }

    @Test
    void gegenbauerOneIsChebyshev2() {
        // λ=1: Gegenbauer reduces to Chebyshev 2nd kind
        double r1 = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.chebyshev2()).integrate();
        double r2 = Integrator.weighted().function(x -> 1.0).points(1)
                .rule(GaussRule.gegenbauer(1.0)).integrate();
        assertThat(r1).isCloseTo(r2, offset(EPS));
    }

    // -----------------------------------------------------------------------
    // ImproperIntegral.Adaptive LOWER branch
    // -----------------------------------------------------------------------

    @Test
    void adaptiveImproperLowerMatchesDecayingExponential() {
        // ∫_{-∞}^{0} e^x dx = 1
        Quadrature result = Integrator.improper(ImproperOpts.LOWER)
                .function(Math::exp).upperBound(0.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(1.0, offset(1e-9));
    }

    // -----------------------------------------------------------------------
    // adaptive MAX_EVALUATIONS_REACHED
    // -----------------------------------------------------------------------

    @Test
    void adaptiveReportsEvaluationLimit() {
        // Highly oscillatory integrand forces many evaluations
        Quadrature result = Integrator.adaptive()
                .function(x -> Math.sin(1000.0 * x)).bounds(0.0, 1.0)
                .tolerances(1e-14, 1e-14)
                .maxEvaluations(30)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_EVALUATIONS_REACHED);
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void adaptiveGk15ErrorFloorPreventsFalseConvergenceOnExactConstant() {
        Quadrature result = Integrator.adaptive()
                .function(x -> 1.0).bounds(0.0, 1.0)
                .tolerances(0.0, 1e-20)
                .maxSubdivisions(1)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_SUBDIVISIONS_REACHED);
        assertThat(result.status().converged()).isFalse();
        assertThat(result.estimatedError()).isPositive();
    }

    // -----------------------------------------------------------------------
    // endpointSingular MAX_REFINEMENTS_REACHED
    // -----------------------------------------------------------------------

    @Test
    void endpointSingularReportsRefinementLimit() {
        // Very tight tolerance forces many refinement levels
        Quadrature result = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
                .function(x -> Math.sin(100.0 * x)).bounds(0.0, 1.0).exponents(-0.5, -0.5)
                .tolerances(1e-15, 1e-15)
                .maxRefinements(1)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_REFINEMENTS_REACHED);
        assertThat(result.status().converged()).isFalse();
    }

    // -----------------------------------------------------------------------
    // oscillatory MAX_EVALUATIONS_REACHED
    // -----------------------------------------------------------------------

    @Test
    void oscillatoryUpperReportsEvaluationLimit() {
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(x -> Math.exp(-0.001 * x)).lowerBound(0.0).omega(1.0)
                .tolerances(1e-14, 1e-14)
                .maxEvaluations(30)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.MAX_EVALUATIONS_REACHED);
        assertThat(result.status().converged()).isFalse();
    }

    // -----------------------------------------------------------------------
    // principalValue ABNORMAL_TERMINATION when f(pole) is non-finite
    // -----------------------------------------------------------------------

    @Test
    void principalValueReturnsAbnormalWhenFunctionNonFiniteAtPole() {
        Quadrature result = Integrator.principalValue()
                .function(x -> Double.NaN).bounds(0.0, 1.0).pole(0.5)
                .tolerances(1e-8, 1e-8).integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.ABNORMAL_TERMINATION);
        assertThat(result.status().converged()).isFalse();
    }

    // -----------------------------------------------------------------------
    // Gauss-Lobatto adaptive rule
    // -----------------------------------------------------------------------

    @Test
    void gaussLobattoMatchesSineIntegral() {
        Quadrature result = Integrator.adaptive()
                .function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-10, 1e-10)
                .rule(com.curioloop.yum4j.quad.adapt.AdaptiveRule.GAUSS_LOBATTO)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(2.0, offset(1e-9));
    }

    @Test
    void gaussLobattoUsesFewerEvaluationsPerSubdivision() {
        // For the same number of subdivisions, Gauss-Lobatto needs fewer evaluations
        // per subdivision than GK15 due to endpoint reuse (5 new evals vs 30).
        // We verify this by checking evaluations / subdivisions ratio.
        Quadrature lobatto = Integrator.adaptive()
                .function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-6, 1e-6)
                .rule(com.curioloop.yum4j.quad.adapt.AdaptiveRule.GAUSS_LOBATTO)
                .integrate();

        Quadrature gk15 = Integrator.adaptive()
                .function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-6, 1e-6)
                .integrate();

        // Both should converge
        assertThat(lobatto.status().converged()).isTrue();
        assertThat(gk15.status().converged()).isTrue();

        double lobattoRatio = (double) lobatto.evaluations() / Math.max(1, lobatto.iterations());
        double gk15Ratio    = (double) gk15.evaluations()    / Math.max(1, gk15.iterations());
        assertThat(lobattoRatio).isLessThan(gk15Ratio);
    }

    @Test
    void gaussLobattoEvaluationCountMatchesEndpointReuseAccounting() {
        Quadrature result = Integrator.adaptive()
                .function(Math::sin).bounds(0.0, Math.PI)
                .tolerances(1e-10, 1e-10)
                .rule(com.curioloop.yum4j.quad.adapt.AdaptiveRule.GAUSS_LOBATTO)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.evaluations()).isEqualTo(4 + 5 * result.iterations());
    }

    @Test
    void gaussLobattoReportsRoundOffOnUnresolvableTinyInterval() {
        double min = 1.0;
        double max = Math.nextUp(min);

        Quadrature result = Integrator.adaptive()
                .function(Math::sin).bounds(min, max)
                .tolerances(1e-30, 0.0)
                .rule(com.curioloop.yum4j.quad.adapt.AdaptiveRule.GAUSS_LOBATTO)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.ROUND_OFF_DETECTED);
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void adaptiveGk15ReportsRoundOffOnUnresolvableTinyInterval() {
        double min = 1.0;
        double max = Math.nextUp(min);

        Quadrature result = Integrator.adaptive()
                .function(Math::sin).bounds(min, max)
                .tolerances(0.0, 1e-30)
                .integrate();

        assertThat(result.status()).isEqualTo(Quadrature.Status.ROUND_OFF_DETECTED);
        assertThat(result.status().converged()).isFalse();
    }

    @Test
    void gaussLobattoConvergesOnHighlyOscillatoryFiniteIntegral() {
        double omega = 150.0;
        double expected = (1.0 - Math.cos(omega)) / omega;
        Quadrature result = Integrator.adaptive()
            .function(x -> Math.sin(omega * x)).bounds(0.0, 1.0)
                .tolerances(1e-10, 1e-10)
            .maxSubdivisions(2048)
                .maxEvaluations(8192)
                .rule(com.curioloop.yum4j.quad.adapt.AdaptiveRule.GAUSS_LOBATTO)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-8));
        assertThat(result.estimatedError()).isLessThan(1e-6);
    }

    // -----------------------------------------------------------------------
    // Filon quadrature
    // -----------------------------------------------------------------------

    @Test
    void adaptiveImproperUpperMatchesEulerMascheroniConstant() {
        // ∫₀^∞ -e^{-x}·ln(x) dx = γ ≈ 0.5772156649015329
        double gamma = 0.5772156649015329;
        Quadrature result = Integrator.improper(ImproperOpts.UPPER)
                .function(x -> -Math.exp(-x) * Math.log(x)).lowerBound(0.0)
                .tolerances(1e-8, 1e-8).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(gamma, offset(1e-7));
    }

    // -----------------------------------------------------------------------
    // scipy test_singular: breakpoints at discontinuities
    // -----------------------------------------------------------------------

    @Test
    void adaptiveWithMultipleBreakpointsHandlesPiecewiseFunction() {
        // f(x) = sin(x) for x ∈ (0, 2.5], exp(-x) for x ∈ (2.5, 5], 0 otherwise
        // ∫₀^10 f(x) dx = 1 - cos(2.5) + exp(-2.5) - exp(-5)
        double expected = 1.0 - Math.cos(2.5) + Math.exp(-2.5) - Math.exp(-5.0);
        Quadrature result = Integrator.adaptive()
                .function(x -> {
                    if (x > 0 && x <= 2.5) return Math.sin(x);
                    if (x > 2.5 && x <= 5.0) return Math.exp(-x);
                    return 0.0;
                })
                .bounds(0.0, 10.0)
                .breakpoints(2.5, 5.0)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-8));
    }

    // -----------------------------------------------------------------------
    // scipy test_cosine_weighted_infinite via substitution x→-t
    // -----------------------------------------------------------------------

    @Test
    void oscillatoryCosLowerViaSubstitution() {
        // ∫_{-∞}^{0} e^{2.5x}·cos(2.3x) dx = 2.5/(2.5²+2.3²)
        // via x→-t: ∫_{0}^{+∞} e^{-2.5t}·cos(2.3t) dt  (same value, cos is even)
        double a = 2.5, ome = 2.3;
        double expected = a / (a * a + ome * ome);
        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
                .function(t -> Math.exp(-a * t)).lowerBound(0.0).omega(ome)
                .tolerances(1e-10, 1e-10).integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-9));
    }

    @Test
    void oscillatoryUpperSmallFrequencyConvergesViaDirectFallback() {
        double omega = 1e-3;
        double expected = 1.0 / (1.0 + omega * omega);

        Quadrature result = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
            .function(x -> Math.exp(-x)).lowerBound(0.0).omega(omega)
                .tolerances(1e-10, 1e-10)
                .maxCycles(8)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-7));
    }

    @Test
    void adaptiveManyBreakpointsPreservesAbsoluteBudget() {
        double[] breakpoints = new double[15];
        for (int i = 0; i < breakpoints.length; i++) {
            breakpoints[i] = -1.0 + (i + 1) / 16.0;
        }
        double expected = 1.0 - Math.exp(-1.0);

        Quadrature result = Integrator.adaptive()
                .function(Math::exp).bounds(-1.0, 0.0)
                .breakpoints(breakpoints)
                .tolerances(1e-12, 0.0)
                .integrate();

        assertThat(result.status().converged()).isTrue();
        assertThat(result.value()).isCloseTo(expected, offset(1e-10));
        assertThat(result.estimatedError()).isLessThanOrEqualTo(1e-12);
    }

    // -----------------------------------------------------------------------
    // Filon quadrature
    // -----------------------------------------------------------------------

    @Test
    void filonCosineMatchesAnalyticFormula() {
        // ∫₀^{2π} e^{-0.5x}·cos(t·x) dx = (0.5·(1 - e^{-π}·cos(2πt)) + t·e^{-π}·sin(2πt)) / (0.25 + t²)
        double t = 10.0;
        double expected = (0.5 * (1 - Math.exp(-Math.PI) * Math.cos(2 * Math.PI * t))
                         + t * Math.exp(-Math.PI) * Math.sin(2 * Math.PI * t))
                         / (0.25 + t * t);

        double result = Integrator.filon(com.curioloop.yum4j.quad.sampled.FilonOpts.COS)
                .function(x -> Math.exp(-0.5 * x))
                .bounds(0.0, 2 * Math.PI).frequency(t).intervals(100)
                .integrate();

        assertThat(result).isCloseTo(expected, offset(1e-6));
    }

    @Test
    void filonSineMatchesAnalyticFormula() {
        // ∫₀^{2π} e^{-0.5x}·sin(t·x) dx = (t·(1 - e^{-π}·cos(2πt)) - 0.5·e^{-π}·sin(2πt)) / (0.25 + t²)
        double t = 10.0;
        double expected = (t * (1 - Math.exp(-Math.PI) * Math.cos(2 * Math.PI * t))
                         - 0.5 * Math.exp(-Math.PI) * Math.sin(2 * Math.PI * t))
                         / (0.25 + t * t);

        double result = Integrator.filon(com.curioloop.yum4j.quad.sampled.FilonOpts.SIN)
                .function(x -> Math.exp(-0.5 * x))
                .bounds(0.0, 2 * Math.PI).frequency(t).intervals(100)
                .integrate();

        assertThat(result).isCloseTo(expected, offset(1e-6));
    }

    @Test
    void filonCosineHighFrequencyConverges() {
        // High frequency t=100: Filon should still converge where GK15 would struggle
        double t = 100.0;
        double expected = (0.5 * (1 - Math.exp(-Math.PI) * Math.cos(2 * Math.PI * t))
                         + t * Math.exp(-Math.PI) * Math.sin(2 * Math.PI * t))
                         / (0.25 + t * t);

        double result = Integrator.filon(com.curioloop.yum4j.quad.sampled.FilonOpts.COS)
                .function(x -> Math.exp(-0.5 * x))
                .bounds(0.0, 2 * Math.PI).frequency(t).intervals(200)
                .integrate();

        assertThat(result).isCloseTo(expected, offset(1e-5));
    }

    @Test
    void filonRejectsOddIntervals() {
        assertThatThrownBy(() -> Integrator.filon(com.curioloop.yum4j.quad.sampled.FilonOpts.COS)
                .function(x -> 1.0).bounds(0.0, 1.0).frequency(1.0).intervals(3).integrate())
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("even");
    }
}
