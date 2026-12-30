# YUM4J

**Yet Useful Math for Java.**

YUM4J is a high-performance Java toolkit for numerical modeling and scientific computing, with a deliberately unserious name and a very serious test suite. Its scope extends across optimization, integration, differential equations, regression, decompositions, FFTs, and probability distribution APIs.

Time series analysis and state-space models (including Kalman and particle filters) have moved to [TSA4J](https://github.com/curioloop/tsa4j).

The name is intentionally simple: **Yet Useful Math**. The useful parts include:

- **Solvers**: optimization, root finding, nonlinear least squares, ODE initial value problems
- **Inference**: regression, likelihood-oriented model fitting, statistical output, future probability distributions
- **Transforms**: FFT, real transforms, cosine/sine transforms, spectral utilities

## Features

- **Optimization solvers**: CMA-ES, Differential Evolution, Dual Annealing, Subplex, L-BFGS-B, SLSQP, and Trust Region Reflective nonlinear least squares
- **Root finding**: Brentq (1-D), HYBR and Broyden (N-D) via `RootFinder`
- **Numerical integration**: adaptive GK15, fixed Gauss-Legendre, double-exponential (tanh-sinh / exp-sinh / sinh-sinh), oscillatory, improper, endpoint-singular, Cauchy principal value, Filon, and sampled-data quadrature via `Integrator`
- **ODE solvers**: adaptive explicit RK (RK23, RK45, DOP853) and implicit stiff solvers (BDF, Radau IIA) with dense output, event detection, and workspace reuse via `Integrator.ode()`
- **Statistics and inference**: OLS and WLS with SVD/QR solvers, full statistical output via `Regressor`, and Pearson/Spearman/Kendall correlation tests
- **Matrix decompositions**: LU, QR, LQ, SVD, Cholesky/LDL^T, Schur, Eigen, GEVD, GGEVD, GSVD via `Decomposer`
- **Transforms**: complex FFT, real FFT, DCT, and DST with NumPy-compatible APIs; zero-allocation pool mode for hot paths; pocketfft-based mixed-radix, split-radix, and Bluestein algorithms
- **Reusable workspaces** for low-allocation, high-frequency numerical workloads
- **Numerical differentiation** with multiple gradient/Jacobian methods across accuracy/speed tradeoffs

## Requirements

- [OpenJDK 28 Early Access](https://jdk.java.net/28/) with preview features enabled (`--enable-preview`)
- `jdk.incubator.vector` available for vectorized numerical kernels

## Installation

Maven coordinates:

```xml
<dependency>
    <groupId>com.curioloop</groupId>
    <artifactId>yum4j</artifactId>
    <version>${version}</version>
</dependency>
```

Java APIs use the `com.curioloop.yum4j` package namespace. TSA v2 is intentionally breaking and does not provide a compatibility source set for removed legacy APIs.

## AI Assistant Integration

If you are using an AI coding assistant (e.g. GitHub Copilot, Cursor, Claude), you can provide the full API documentation by referencing `llms.txt` or `llms-full.txt` in the project root.

## Quick Start

### Global Derivative-Free Optimization (CMA-ES)

```java
// Non-convex / multimodal — no gradient required
Optimization result = Minimizer.cmaes()
    .objective((x, n) -> { double s = 0; for (int i = 0; i < n; i++) s += x[i]*x[i]; return s; })
    .initialPoint(1.0, 1.0, 1.0)
    .solve();

// sep-CMA-ES (diagonal mode, O(n) per iteration — good for high-dimensional problems)
Optimization result2 = Minimizer.cmaes()
    .objective(fn)
    .initialPoint(x0)
    .updateMode(UpdateMode.SEP_CMA)
    .maxGenerations(500)
    .solve();

// With IPOP restart and bounds
Optimization result3 = Minimizer.cmaes()
    .objective(fn)
    .initialPoint(x0)
    .initialSigma(0.5)
    .restartMode(RestartMode.ipop(9, 2))
    .maxEvaluations(100000)
    .bounds(Bound.between(-5, 5), Bound.between(-5, 5))
    .solve();
```

### Bounded Global Optimization (Differential Evolution)

```java
// SciPy-style DE with finite bounds, population strategies, and optional polishing
Optimization result = Minimizer.de()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .bounds(Bound.between(-5, 5), Bound.between(-5, 5))
    .strategy(EvolutionStrategy.BEST1BIN)
    .initialization(PopulationInit.LATIN_HYPERCUBE)
    .random(new Random(42))
    .solve();

// Batch-friendly deferred updating with a reusable workspace
DEProblem problem = Minimizer.de()
    .objective(fn)
    .bounds(bounds)
    .deferredUpdating(true)
    .popsize(12);
DEWorkspace workspace = DEProblem.workspace();
Optimization reused = problem.solve(workspace);
```

### Bounded Global Optimization (Dual Annealing)

```java
// Generalized simulated annealing plus optional L-BFGS-B local search
Optimization result = Minimizer.da()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .bounds(Bound.between(-5, 5), Bound.between(-5, 5))
    .initialTemperature(5230.0)
    .visit(2.62)
    .accept(-5.0)
    .random(new Random(42))
    .solve();

// Pure generalized simulated annealing without the local minimizer
Optimization globalOnly = Minimizer.da()
    .objective(fn)
    .bounds(bounds)
    .localSearch(null)
    .solve();
```

### Derivative-Free Optimization (Subplex)

```java
// No gradient required — works for any dimension
Optimization result = Minimizer.subplex()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .initialPoint(1.0, 1.0)
    .solve();

// High-dimensional with bounds
Optimization result = Minimizer.subplex()
    .objective((x, n) -> { double s = 0; for (int i = 0; i < n; i++) s += x[i]*x[i]; return s; })
    .initialPoint(new double[20])
    .bounds(...)
    .functionTolerance(1e-8)
    .maxEvaluations(50000)
    .solve();
```

### Unconstrained Optimization (L-BFGS-B)

```java
Optimization result = Minimizer.lbfgsb()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .initialPoint(1.0, 1.0)
    .solve();

if (result.status().converged()) {
    System.out.println("Solution: " + Arrays.toString(result.solution()));
}
```

### With Analytical Gradient

```java
Optimization result = Minimizer.lbfgsb()
    .objective((x, n, g) -> {
        double f = x[0]*x[0] + x[1]*x[1];
        if (g != null) { g[0] = 2*x[0]; g[1] = 2*x[1]; }
        return f;
    })
    .initialPoint(1.0, 1.0)
    .solve();
```

### Bound Constraints

```java
Optimization result = Minimizer.lbfgsb()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .bounds(Bound.between(0, 10), Bound.between(0, 10))
    .initialPoint(1.0, 1.0)
    .solve();
```

### Constrained Optimization (SLSQP)

```java
// Equality constraint: x[0] + x[1] = 1
// Inequality constraint: x[0] >= 0.5
Optimization result = Minimizer.slsqp()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .equalityConstraints((x, n) -> x[0] + x[1] - 1)
    .inequalityConstraints((x, n) -> x[0] - 0.5)
    .initialPoint(0.5, 0.5)
    .solve();
```

### Nonlinear Least Squares (TRF)

```java
// Fit y = a * exp(-b * t)
double[] tData = {0.0, 1.0, 2.0, 3.0};
double[] yData = {2.0, 1.2, 0.7, 0.4};

Optimization result = Minimizer.trf()
    .residuals((x, n, r, m) -> {
        for (int i = 0; i < tData.length; i++) {
            r[i] = yData[i] - x[0] * Math.exp(-x[1] * tData[i]);
        }
    }, tData.length)
    .bounds(Bound.atLeast(0), Bound.atLeast(0))
    .initialPoint(1.0, 0.5)
    .solve();
```

### Linear Regression (OLS / WLS)

For multiple responses, see [SVD solves and projections](#svd-solves-and-projections).

```java
// OLS with SVD solver (X is overwritten in-place)
OLS r = Regressor.ols(y, X, n, k, Regressor.Opts.PINV, Regressor.Opts.INFERENCE);

// OLS with QR solver (faster when X is full rank)
OLS r = Regressor.ols(y, X, n, k, Regressor.Opts.QR, Regressor.Opts.INFERENCE);

// WLS with per-observation weights (X is overwritten in-place)
WLS r = Regressor.wls(y, X, weights, n, k, Regressor.Opts.PINV, Regressor.Opts.INFERENCE);

// Workspace reuse across multiple fits
OLS.Pool ws = new OLS.Pool();
for (double[] Xi : series) {
    OLS r = Regressor.ols(y, Xi.clone(), n, k, ws, Regressor.Opts.PINV, Regressor.Opts.INFERENCE);
    double[] beta = r.params();
    double   r2   = r.r2(false);
}

// Statistical output
double[] beta = r.params();   // β̂
double[] bse  = r.bse();          // standard errors
double   r2   = r.r2(false);      // R²
double   r2a  = r.r2(true);       // adjusted R²
double   llf  = r.logLike();      // log-likelihood
double   aic  = r.aic();
double   bic  = r.bic();

// Prediction intervals
Prediction pred = r.predict(newX, m, null);
double[][] ci   = pred.confInt(0.05);  // 95% prediction interval
// ci[0] = lower bounds, ci[1] = upper bounds, ci[2] = std errors
```

### Root Finding (1-D Brentq)

```java
// Find root of sin(x) in [3, 4] → π
Optimization result = RootFinder.brentq(Math::sin)
    .bracket(Bound.between(3.0, 4.0))
    .solve();

double root = result.root(); // ≈ π
```

### Root Finding (N-D HYBR / Broyden)

```java
// Powell hybrid method (HYBR)
Optimization result = RootFinder.hybr((x, n, f, m) -> {
        f[0] = x[0]*x[0] - 2;
        f[1] = x[1] - x[0];
    }, 2)
    .initialPoint(1.0, 1.0)
    .solve();

double[] solution = result.solution(); // [√2, √2]

// Broyden (Jacobian-free)
result = RootFinder.broyden((x, n, f, m) -> {
        f[0] = x[0]*x[0] - 2;
        f[1] = x[1] - x[0];
    }, 2)
    .initialPoint(1.0, 1.0)
    .solve();

// Use central differences for Jacobian (HYBR only)
result = RootFinder.hybr(fn, 2)
    .jacobian(NumericalJacobian.CENTRAL)
    .initialPoint(1.0, 1.0)
    .solve();
```

### Workspace Reuse

For high-frequency optimization, reuse workspace to reduce allocation overhead:

```java
LBFGSBProblem problem = Minimizer.lbfgsb()
    .objective((x, n) -> x[0]*x[0] + x[1]*x[1])
    .initialPoint(new double[n]);

LBFGSBWorkspace workspace = LBFGSBProblem.workspace();
for (double[] point : points) {
    Optimization result = problem.initialPoint(point).solve(workspace);
    // process result
}

// Root finding workspace reuse
HYBRProblem finder = RootFinder.hybr(fn, 2).initialPoint(0.0, 0.0);
HYBRWorkspace ws = HYBRProblem.workspace();
for (double[] x0 : initialPoints) {
    Optimization r = finder.initialPoint(x0).solve(ws);
}
```

### Quadrature (Numerical Integration)

```java
import com.curioloop.yum4j.quad.*;
import com.curioloop.yum4j.quad.adapt.*;
import com.curioloop.yum4j.quad.de.*;
import com.curioloop.yum4j.quad.special.*;
import com.curioloop.yum4j.quad.sampled.*;

// Fixed Gauss-Legendre on [a, b]
double v = Integrator.fixed()
        .function(x -> Math.exp(-x * x))
        .bounds(0.0, 1.0)
        .points(8)
        .integrate();

// Adaptive GK15 on [a, b] with error estimate
Quadrature r = Integrator.adaptive()
        .function(Math::sin)
        .bounds(0.0, Math.PI)
        .tolerances(1e-10, 1e-10)
        .integrate();
System.out.printf("value=%.10f  error=%.2e%n", r.value(), r.estimatedError());

// Double-exponential: tanh-sinh on a finite interval
Quadrature rDe = Integrator.doubleExponential(DEOpts.TANH_SINH)
        .function(x -> Math.sqrt(Math.max(0.0, 1.0 - x * x)))
        .bounds(-1.0, 1.0)
        .tolerance(1e-10)
        .integrate();

// Reuse DE workspace across repeated solves
DoubleExponentialIntegral de = Integrator.doubleExponential(DEOpts.EXP_SINH)
        .function(x -> Math.exp(-x))
        .bounds(0.0, Double.POSITIVE_INFINITY)
        .tolerance(1e-10);
DEPool deWs = new DEPool();
Quadrature first = de.integrate(deWs);
Quadrature second = de.bounds(1.0, Double.POSITIVE_INFINITY).integrate(deWs);

// Oscillatory: ∫₀^∞ e^{-x}·cos(2x) dx
Quadrature r2 = Integrator.oscillatory(OscillatoryOpts.COS_UPPER)
        .function(x -> Math.exp(-x))
        .lowerBound(0.0)
        .omega(2.0)
        .tolerances(1e-10, 1e-10)
        .integrate();

// Improper: ∫₀^∞ e^{-x} dx  (adaptive with error control)
Quadrature r3 = Integrator.improper(ImproperOpts.UPPER)
        .function(x -> Math.exp(-x))
        .lowerBound(0.0)
        .tolerances(1e-10, 1e-10)
        .integrate();

// Endpoint-singular: ∫₋₁^1 (1-x)^-0.5 (1+x)^-0.5 f(x) dx
Quadrature r4 = Integrator.endpointSingular(EndpointOpts.ALGEBRAIC)
        .function(x -> 1.0)
        .bounds(-1.0, 1.0)
        .exponents(-0.5, -0.5)
        .tolerances(1e-10, 1e-10)
        .integrate();

// Cauchy principal value: P.V. ∫₀^1 f(x)/(x-0.5) dx
Quadrature r5 = Integrator.principalValue()
        .function(x -> 1.0)
        .bounds(0.0, 1.0)
        .pole(0.5)
        .tolerances(1e-12, 1e-12)
        .integrate();

// Sampled data
double total = Integrator.sampled(SampledRule.SIMPSON).samples(y, dx).integrate();
double[] cumulative = Integrator.cumulative(SampledRule.TRAPEZOIDAL).samples(y, dx).integrate();

// Function-based sampled integration (zero allocation for TRAPEZOIDAL/SIMPSON)
double total2 = Integrator.sampled(SampledRule.SIMPSON)
        .function(Math::sin, 101, 0.0, Math.PI)
        .integrate();

// Filon: highly oscillatory ∫ f(x)·cos(t·x) dx  (efficient for large t)
double filon = Integrator.filon(FilonOpts.COS)
        .function(x -> Math.exp(-0.5 * x))
        .bounds(0.0, 2 * Math.PI)
        .frequency(10.0)
        .intervals(100)
        .integrate();

// Workspace reuse
AdaptiveIntegral problem = Integrator.adaptive()
        .function(Math::sin)
        .bounds(0.0, Math.PI)
        .tolerances(1e-10, 1e-10);
AdaptivePool ws = problem.alloc();
for (double[] bounds : intervals) {
        Quadrature result = problem.bounds(bounds[0], bounds[1]).integrate(ws);
}
```

### ODE Initial Value Problems

```java
import com.curioloop.yum4j.quad.Trajectory;
import com.curioloop.yum4j.quad.ode.*;

// Non-stiff: dy/dt = -y, y(0) = 1  (RK45, default)
Trajectory sol = Integrator.ode(IVPMethod.RK45)
        .equation((t, y, dydt) -> dydt[0] = -y[0])
        .bounds(0.0, 5.0)
        .initialState(1.0)
        .tolerances(1e-6, 1e-9)
        .integrate();

double[] t = sol.timeSeries().t();
double[] y = sol.timeSeries().y();  // column-major: y[i*m + j] = equation i at time j

        // Stiff: Van der Pol μ=1000 (BDF)
        Trajectory stiff = Integrator.ode(IVPMethod.BDF)
                .equation((t, y, dydt) -> {
                    dydt[0] = y[1];
                    dydt[1] = 1000 * (1 - y[0] * y[0]) * y[1] - y[0];
                })
                .bounds(0.0, 500.0).initialState(2.0, 0.0)
                .tolerances(1e-3, 1e-6).integrate();

        // With analytic Jacobian (faster for stiff problems)
        ODE vanderpol = (t, y, dydt, jac) -> {
            dydt[0] = y[1];
            dydt[1] = 1000 * (1 - y[0] * y[0]) * y[1] - y[0];
            if (jac != null) {
                jac[0] = 0;
                jac[1] = 1;
                jac[2] = -2000 * y[0] * y[1] - 1;
                jac[3] = 1000 * (1 - y[0] * y[0]);
            }
        };
        Trajectory sol2 = Integrator.ode(IVPMethod.Radau)
                .equation(vanderpol).bounds(0.0, 10.0).initialState(2.0, 0.0).integrate();

        // Dense output: evaluate up to the actual stopping time.
        Trajectory dense = Integrator.ode(IVPMethod.RK45)
            .equation((t, y, dydt) -> dydt[0] = -y[0])
            .bounds(0.0, 5.0)
            .initialState(1.0)
            .denseOutput(true)
            .integrate();
        double[] out = new double[1];
        dense.denseOutput().interpolate(2.5, out);  // y(2.5)

        // Event detection: stop when y[0] crosses zero (falling)
        Trajectory event = Integrator.ode(IVPMethod.RK45)
                .equation((t, y, dydt) -> {
                    dydt[0] = y[1];
                    dydt[1] = -9.8;
                })
                .bounds(0.0, 100.0).initialState(0.0, 50.0)
                .detectors(new ODEEvent((t, y) -> y[0], ODEEvent.Trigger.FALLING, 1))
                .integrate();
// event.status() == Trajectory.Status.EVENT
// event.events()[0][0].t()  — precise landing time
// event.events()[0][0].y()  — state at landing

        // A fixed evaluation grid preallocates the final equation-major output.
        double[] ts = {1.0, 2.0, 3.0, 4.0, 5.0};
        Trajectory atPoints = Integrator.ode(IVPMethod.RK45)
                .equation((t, y, dydt) -> dydt[0] = -y[0])
                .bounds(0.0, 5.0).initialState(1.0).evalAt(ts).integrate();

        // Vector atol: per-component absolute tolerance (length must be 1 or n)
        Trajectory solVec = Integrator.ode(IVPMethod.RK45)
                .equation((t, y, dydt) -> {
                    dydt[0] = -y[0];
                    dydt[1] = -y[1];
                })
                .bounds(0.0, 1.0).initialState(1.0, 1.0)
                .tolerances(1e-3, 1e-9, 1e-4)   // tight on y[0], loose on y[1]
                .integrate();

// Keep only the final point, or consume each accepted endpoint without storing the trajectory.
Trajectory last = Integrator.ode(IVPMethod.DOP853).equation(fn)
        .bounds(0, 1).initialState(1).finalOnly().integrate();
Trajectory streamed = Integrator.ode(IVPMethod.DOP853).equation(fn)
        .bounds(0, 1).initialState(1).onStep((t, y) -> System.out.println(y[0])).integrate();

// Workspace reuse across multiple solves
IVPPool ws = IVPIntegral.workspace(IVPMethod.RK45);
for (double[] y0 : initialConditions) {
    Trajectory r = Integrator.ode(IVPMethod.RK45)
        .equation(fn)
        .bounds(0.0, 1.0)
        .initialState(y0)
        .integrate(ws);
}
```

By default the time series contains the initial point and all accepted endpoints.
`onStep` skips the initial point and receives a **borrowed, read-only** state; copy it
before retaining it. A terminal root replaces the overshooting endpoint. Both `finalOnly()`
and streaming keep just the last reached point (including on failure), using O(n) output
space for n equations. `evalAt` can accompany streaming to retain a grid instead, but
cannot be combined with `finalOnly()`. Only grid points reached before or at termination are returned.

Dense interpolation and event records are independent opt-ins and retain their own history.
Dense output stores polynomial coefficients in blocks, not the solver's Jacobian or LU
buffers. Returned results remain valid after workspace reuse. Use a separate workspace
for each concurrent or nested solve.

### FFT (Fast Fourier Transform)

```java
import com.curioloop.yum4j.fft.FFT;

// Complex FFT (in-place, interleaved [re, im, re, im, ...])
double[] data = {1, 0, 2, 0, 3, 0, 4, 0};
FFT.fft(data);                   // forward
FFT.ifft(data);                  // inverse (auto 1/N normalisation)

// Real → Complex spectrum
double[] signal = {1, 2, 3, 4, 5, 6, 7, 8};
double[] spectrum = new double[2 * (signal.length / 2 + 1)];
FFT.rfft(signal, spectrum);      // signal is used as scratch

// Complex spectrum → Real
double[] restored = new double[8];
FFT.irfft(spectrum, restored);   // auto 1/N normalisation

// DCT / DST (in-place, orthonormal)
double[] x = {1, 2, 3, 4};
FFT.dct(x);                      // DCT-II (default)
FFT.idct(x);                     // inverse DCT (auto normalisation)
FFT.dct(x, FFT.Type.IV);         // DCT-IV
FFT.dst(x);                      // DST-II
FFT.idst(x);                     // inverse DST

// Zero-allocation hot path with Pool
FFT.CmplxPool pool = FFT.cmplxPool(1024);
for (double[] frame : frames) {
    FFT.fft(frame, pool);        // zero allocation, workspace reused
}

// Real FFT pool
FFT.RealPool rpool = FFT.realPool(4096);
FFT.rfft(signal, spectrum, rpool);
FFT.irfft(spectrum, restored, rpool);

// DCT pool
FFT.DctPool dctPool = FFT.dctPool(256, FFT.Type.II);
FFT.dct(data, dctPool);
FFT.idct(data, dctPool);
```

### Special functions and reusable scratch buffers

The `com.curioloop.yum4j.math` batch overloads write into caller-owned arrays.
The output must be at least as long as the input and may be the same array.
Scalar domain rules apply element by element; an invalid element can leave
earlier results written. Fixed-shape Gamma and Beta batches reuse normalization
terms where the selected algorithm permits it.

```java
double[] x = {0.1, 0.5, 0.9};
double[] out = new double[x.length];
Gamma.gammaP(3.75, x, out);
Beta.ibeta(100.5, 105.5, x, out);
Normal.cdf(x, out);
Normal.inv(out, out);

var scratch = new Hypergeometric.Scratch();
double m = Hypergeometric.oneFOne(1.5, 2.5, 0.75, scratch);
double f = Hypergeometric.pFq(scratch, new double[]{1.5}, new double[]{2.5}, 0.75);
```

Reuse one mutable `Scratch` instance per concurrent caller. It stores arrays, not
function results, and allocates the Bessel buffer only on first use.
No reset is needed after an exception. The overloads without `Scratch` remain
available. Elliptic integrals use Carlson symmetric forms; modified Bessel
derivatives reuse neighboring orders on recurrence paths.

For extreme probabilities, pass the smaller tail directly to `ibetaInv` /
`ibetacInv` or `gammaPInv` / `gammaQInv`. Forming `1 - p` first can round
away the entire tail. `Beta.ibetacInvComplement(a, b, q)` returns both
coordinates, so the small complement remains available even when the
quantile rounds to one. Difficult hypergeometric series can require
adaptive multiprecision evaluation and allocate even with `Scratch`.

### Distribution tails and sampling

Use `ccdf(x)` and `quantileUpperTail(q)` directly instead of subtracting
from one. For discrete distributions and interior probabilities, the upper
quantile is the smallest supported count `k` with `P(X > k) <= q`. This
includes equality at a Bernoulli jump and differs from some Boost fixtures.

For fixed-shape Gamma and Beta distributions, `batch` shares normalisation
terms across strided inputs where the selected algorithm permits it. `CCDF`
evaluates the upper tail directly, without an intermediate CDF array.

```java
var normal = new NormalDistribution();
double logQ = normal.logCcdf(40);              // about -804.60844
double rate = Distributions.hazard(normal, 40); // about 40.02497
double cumulative = Distributions.chf(normal, 40); // -logQ
double k = new PoissonDistribution(3).quantileUpperTail(1e-20); // 30
```

`logCdf` and `logCcdf` use direct log-tail kernels where available.
The default implementations still depend on representable probabilities.
Strided `batch` evaluations follow the scalar boundary and error semantics.
Changes to binomial, beta and truncated-normal sampling can change seeded
sequences relative to earlier releases.

`CategoricalDistribution` and `HyperexponentialDistribution` expose their
internal arrays without copying. Treat constructor arrays and returned arrays
as read-only. Weights are normalised out of place only when their sum differs
from one. Copy explicitly before modifying an array.

`batch(metric, x, out)` evaluates a whole array and supports `x == out`.
The strided overload reads forward, backward or with zero stride (broadcast)
and writes consecutive results. Do not overwrite unread inputs. An invalid
layout fails before any write; a scalar domain error leaves the completed
prefix in place. Use `LOG_CDF`, `LOG_CCDF` and `QUANTILE_UPPER_TAIL` for
tail queries. Unbounded count distributions throw `ArithmeticException`
at lower-tail probability one or upper-tail probability zero.

Statistical test results expose their arrays directly. Treat them as read-only;
copy before editing. Result buffers are separate from internal critical-value
tables and reusable workspaces.

### Correlation and autocovariance

Pearson, Spearman and Kendall return `Correlation` for two series and
`Correlation.Matrix` for a row-major data matrix. Use `statistic()` and
`pValue()` for scalar results, or `statistic(row, column)` and
`pValue(row, column)` for individual matrix entries.

For repeated Spearman and Kendall tests, pass a `Correlation.Scratch` as the
last argument to the full overloads. Use one per thread. It reuses primitive
sorting, ranking and missing-value buffers without retaining the input arrays.
For rolling Pearson, Spearman or Kendall tests on aligned series, use the
window overload instead of copying each slice:

```java
var scratch = new Correlation.Scratch();
for (int start = 0; start <= x.length - width; start++) {
    rho[start] = Correlation.spearman(x, y, start, width, scratch).statistic();
}
```

Omit the FFT flag to select direct or FFT computation based on the input and
requested output sizes. For repeated FFT calls, reuse a workspace per thread.
Returned arrays are independent of the scratch buffers.

```java
import com.curioloop.yum4j.stats.tool.*;

double[] corr = Correlate.correlate(a, b, Correlate.Mode.FULL);
double[] acov = AutoCovariance.compute(a, false, true, MissingPolicy.NONE, 10);
var scratch = new Correlate.Workspace();
double[] same = Correlate.correlate(a, b, Correlate.Mode.SAME, true, scratch);
double[] all = AutoCovariance.compute(a, true, true, true, MissingPolicy.CONSERVATIVE, null, scratch);
```

### BLAS kernel dispatch

Packed DGEMM uses four rows and two JVM-preferred double vectors per row
(4 × 4, 4 × 8 or 4 × 16 for 128, 256 or 512 bits). Partial tiles use scalar
four-column slices. With SIMD enabled, DGEMM NT/TT also use packing when
all three dimensions are at least 128. Left-side DSYMM reuses the same kernel
when both dimensions are at least 128, reading only the stored triangle.
`-Dyum4j.vector=false` disables SIMD; `-Dyum4j.gemm.pack=false` disables packing.
Packed ZGEMM uses two rows and two vectors of complex columns, separating
real and imaginary values only inside the packed B panel. Public complex
arrays remain interleaved. Left-side non-transposed DTRMM reuses the SIMD
row update for wide inputs. DSYRK and DSYR2K group independent columns or
fuse consecutive rank updates without changing each element's FMA order.

Left-side non-transposed upper triangular DTRSM fuses four row updates
for at least 128 right-hand sides. SIMD DGEMV
(non-transposed) and DSYMV process pairs of rows. DROT vectorizes
non-overlapping contiguous ranges of at least 64 elements. Contiguous
DNRM2 vectors of length 128 or more use SIMD sums of squares, falling back
to scaled accumulation for non-finite or very small sums. Vector reductions
may differ from scalar results in the last few bits.

## API Reference

### FFT (facade — NumPy-compatible FFT entry point)

```java
// Transforms (in-place, each has a Pool overload)
FFT.fft(data)                          // complex forward
FFT.ifft(data)                         // complex inverse (1/N)
FFT.rfft(input, output)               // real → complex spectrum
FFT.irfft(input, output)              // complex spectrum → real (1/N)
FFT.dct(data)                          // DCT-II orthonormal
FFT.dct(data, FFT.Type.IV)            // DCT of specified type
FFT.idct(data)                         // inverse DCT (auto type + normalisation)
FFT.dst(data) / FFT.idst(data)        // DST / inverse DST

// Pool factories (not thread-safe, one per thread)
FFT.cmplxPool(length)                  // → CmplxPool
FFT.realPool(length)                   // → RealPool
FFT.dctPool(length, FFT.Type.II)       // → DctPool
FFT.dstPool(length, FFT.Type.II)       // → DstPool

// Pool overloads (zero allocation)
FFT.fft(data, cmplxPool)
FFT.rfft(input, output, realPool)
FFT.dct(data, dctPool)
```

`FFT.Type`: `I`, `II`, `III`, `IV` — DCT/DST type selector.

For advanced usage (custom scaling, sign conventions, multi-dimensional, Hartley, FFTPACK), use `Transform` directly.

### Minimizer (facade — static factory entry point)

```java
Minimizer.cmaes()    // → CMAESProblem (CMA-ES global optimizer)
Minimizer.de()       // → DEProblem (differential evolution global optimizer)
Minimizer.da()       // → DAProblem (dual annealing global optimizer)
Minimizer.subplex()  // → SubplexProblem (Nelder-Mead)
Minimizer.lbfgsb()   // → LBFGSBProblem
Minimizer.slsqp()    // → SLSQPProblem
Minimizer.trf()      // → TRFProblem
```

### RootFinder (facade — static factory entry point)

```java
RootFinder.brentq(DoubleUnaryOperator f)                        // → BrentqProblem
RootFinder.hybr(Multivariate.Objective fn, int n)               // → HYBRProblem
RootFinder.broyden(Multivariate.Objective fn, int n)            // → BroydenProblem
```

### Regressor (facade — linear regression)

```java
Regressor.ols(y, X, n, k, Opts...)           // OLS, must specify a solver and one output opt
Regressor.ols(y, X, n, k, Pool, Opts...)     // OLS with workspace reuse
Regressor.wls(y, X, w, n, k, Opts...)        // WLS, must specify a solver and one output opt
Regressor.wls(y, X, w, n, k, Pool, Opts...)  // WLS with workspace reuse
Regressor.gls(y, X, sigma, n, k, Opts...)    // GLS, must specify a solver and one output opt
Regressor.gls(y, X, sigma, n, k, Pool, Opts...) // GLS with workspace reuse
```

`Opts.QR` — QR factorization (faster, full-rank X); `Opts.PINV` — SVD pseudoinverse (robust, rank-deficient X); `Opts.HAS_CONST` — declare X has a constant column (kConst=1, skip detection); `Opts.NO_CONST` — declare X has no constant column (kConst=0, skip detection). Regressor fits additionally require exactly one output opt: `Opts.PARAMS`, `Opts.FITNESS`, `Opts.ESTIMATION`, or `Opts.INFERENCE`.

**OLS, WLS, and GLS overwrite X in-place.** y is never modified. WLS and GLS keep their whitened endogenous vectors in reusable Pool buffers; full-matrix GLS overwrites sigma with its Cholesky factor.

Key result methods on `Regression` (base of `OLS`/`WLS`/`GLS`):

| Method | Description |
|---|---|
| `params()` | β̂ (length k) |
| `bse()` | standard errors √diag(Cov(β̂)) |
| `paramCov()` | Cov(β̂) = σ̂²·(XᵀX)⁻¹, k×k |
| `ssr()` | sum of squared residuals |
| `scale()` | σ̂² = SSR / (n − rank) |
| `r2(boolean)` | R² (pass `true` for adjusted) |
| `mse()` | double[3] = {MSE_model, MSE_residual, MSE_total} |
| `logLike()` | Gaussian log-likelihood |
| `aic()` / `bic()` | information criteria |
| `fitted(boolean)` | ŷ = Xβ̂ (pass `true` for whitened) |
| `residual(boolean)` | e = y − ŷ (pass `true` for whitened) |
| `predict(newX, m, w)` | `Prediction` with mean(), paramVar(), residualVar() |
| `nObs()` / `nParams()` / `kConst()` | dimensions |
| `rank()` / `condNum()` | numerical rank and condition number |

### Decomposer (facade — matrix decompositions)

```java
// Standard decompositions
LU       lu  = Decomposer.lu(A, n);                          // LU with partial pivoting
QR       qr  = Decomposer.qr(A, m, n);                      // QR for tall/square matrices (m >= n)
LQ       lq  = Decomposer.lq(A, m, n);                      // LQ for wide/square matrices (m <= n)
SVD      svd = Decomposer.svd(A, m, n);                      // SVD, thin U and Vᵀ by default
Cholesky ch  = Decomposer.cholesky(A, n);                    // Cholesky (or LDLᵀ with PIVOTING)
Schur    sc  = Decomposer.schur(A, n);                       // Real Schur: A = Z·T·Zᵀ

// Eigenvalue decompositions
Eigen    eg  = Decomposer.eigen(A, n);                       // General eigen (right vectors)
Eigen    egs = Decomposer.eigen(A, n, Eigen.Opts.SYMMETRIC_LOWER); // Symmetric eigen
GEVD     gv  = Decomposer.gevd(A, B, n);                    // Generalized symmetric-definite
GGEVD    gg  = Decomposer.ggevd(A, B, n);                   // Generalized non-symmetric

// Generalized SVD
GSVD     gs  = Decomposer.gsvd(A, m, n, B, p);              // GSVD of A (m×n) and B (p×n)

// With options
QR  qrp  = Decomposer.qr(A, m, n, QR.Opts.PIVOTING);        // rank-revealing QR for m >= n
SVD svdU = Decomposer.svd(A, m, n, SVD.Opts.FULL_U, SVD.Opts.FULL_V);
GEVD gv2 = Decomposer.gevd(A, B, n, GEVD.Opts.UPPER, GEVD.Opts.TYPE2);

// Workspace reuse
LU.Pool ws = Decomposer.lu(A, n).pool();
for (double[] mat : matrices) {
    LU result = Decomposer.lu(mat, n, ws);
}
```

Do not share a workspace between concurrent solves or reuse it while an
earlier factorization is in use.

For a square non-pivoted QR factorization, `qr.solveMultiple(B, nrhs)`
overwrites the row-major `n × nrhs` matrix with the solutions. It applies
Qᵀ to all columns together and reuses the factorization workspace, as does
`qr.inverse(dst)`.

Repeated QR decompositions with the same dimensions and pivoting mode reuse
the workspace size calculation. Blocked QR stores the compact WY update in
contiguous rows. LU recursively splits panels for `min(m,n) >= 192`, and
lower Cholesky solves four panel rows together.

#### SVD solves and projections

Factor an `m × n` matrix `A` once and reuse the decomposition for multiple
right-hand sides. `B` is an `m × nrhs` row-major matrix. The factorization
overwrites its input, so this example passes a copy of `A`.

```java
SVD svd = Decomposer.svd(A.clone(), m, n);
int rank = svd.rank(); // or svd.rank(rcond) for a custom relative cutoff
double[] X = svd.solveMultiple(B, null, nrhs, rank); // n × nrhs, minimum-norm solutions
double[] fitted = B.clone();
svd.project(fitted, nrhs, rank); // fitted = U_r U_rᵀ B
svd.residualize(B, nrhs, rank);  // B now contains the residuals
```

To match the OLS pseudoinverse cutoff, use
`svd.rank(Math.max(1e-15, Math.max(m, n) * Math.ulp(1.0)))`.
For projections and residuals alone, `Decomposer.svd(A, m, n, SVD.Opts.WANT_U)`
skips the right singular vectors. Solving requires both U and Vᵀ.

`solveMultiple` accepts a reusable output array in place of `null`. It and
both projection methods reuse the SVD workspace for intermediate coefficients.
Single-vector solves with rank ≥ 64 normally use the same workspace, so
`svd.solve(b, b, rank)` needs no input copy when `b` has room for the solution.

Bidiagonal reduction uses
direct reflectors for up to 65,536 entries and otherwise selects blocking
according to the available workspace. SVD applies adjacent right rotations
in row batches without changing the rotation order within a row.

#### Decomposition result methods

| Class | Key result methods |
|---|---|
| `LU` | `toL()`, `toU()`, `toP()`, `solve(b,x)`, `inverse(Ainv)`, `determinant()`, `cond()` |
| `QR` | `toQ()` full `m×m`, `toR()` full `m×n`, `toP()` (pivoted only), `solve(b,x)` for square systems, `leastSquares(b,x)` for tall/square systems, `rank()`, `cond()` |
| `LQ` | `toL()` full `m×n`, `toQ()` full `n×n`, `solve(b,x)` minimum-norm solve for wide/square systems, `leastSquares(b,x)` alias of `solve(b,x)`, `cond()` |
| `SVD` | `toU()`, `toVT()`, `singularValues()`, `solve(b,x)`, `solveMultiple(B,X,nrhs,rank)`, `project(B,nrhs,rank)` and `residualize(B,nrhs,rank)` in place, `rank()`, `cond()` |
| `Cholesky` | `toL()`, `toD()` (LDLᵀ only), `solve(b,x)`, `inverse(Ainv)`, `determinant()`, `cond()` |
| `Schur` | `toT()`, `toZ()`, `toS()`, `eigenvalues()`, `lyapunov(Q)`, `lyapunov(Q,sign)`, `discreteLyapunov(A,Q)` |
| `Eigen` | `toV()`, `toS()`, `eigenvalues()`, `eigenvector(j)`, `cond()` |
| `GEVD` | `toV()`, `toS()`, `eigenvalues()`, `cond()` |
| `GGEVD` | `toVR()`, `toVL()`, `toS()`, `alphar()`, `alphai()`, `beta()` |
| `GSVD` | `toU()`, `toV()`, `toQ()`, `toS()`, `sigma()`, `rank()`, `cond()` |

### Integrator (facade — numerical integration)

```java
Integrator.fixed()                              // → FixedIntegral (Gauss-Legendre on [a,b])
Integrator.weighted()                           // → WeightedIntegral (rule's natural domain)
Integrator.adaptive()                           // → AdaptiveIntegral (adaptive GK15 or Gauss-Lobatto)
Integrator.oscillatory(OscillatoryOpts)         // → OscillatoryIntegral
Integrator.principalValue()                     // → PrincipalValueIntegral (Cauchy P.V.)
Integrator.endpointSingular(EndpointOpts)       // → EndpointSingularIntegral
Integrator.improper(ImproperOpts)               // → ImproperIntegral.Adaptive (with error)
Integrator.improperFixed(ImproperOpts)          // → ImproperIntegral.Fixed (fast, no error)
Integrator.sampled(SampledRule)                 // → SampledIntegral (scalar total)
Integrator.cumulative(SampledRule)              // → CumulativeIntegral (running total array)
Integrator.filon(FilonOpts)                     // → FilonIntegral (highly oscillatory finite interval)
Integrator.ode(IVPMethod)                      // → IVPIntegral (ODE IVP solver)
```

**OscillatoryOpts**: `COS`, `SIN` (finite interval); `COS_UPPER`, `SIN_UPPER` (semi-infinite)

**EndpointOpts**: `ALGEBRAIC` (Gauss-Jacobi); `LOG_LEFT`, `LOG_RIGHT`, `LOG_BOTH` (tanh-sinh)

**ImproperOpts**: `UPPER` (∫ₐ^∞), `LOWER` (∫₋∞^b), `WHOLE_LINE` (∫₋∞^∞)

**FilonOpts**: `COS` (∫ f·cos(tx) dx), `SIN` (∫ f·sin(tx) dx)

**Gaussian rules**: Legendre, Laguerre and Hermite use precomputed nodes and weights for 8, 16, 32, 64 and 128 points. Other orders and parameterized rules are generated on demand. An explicit `GaussPool` owns its writable arrays and reuses the eigensolver scratch space.

**AdaptiveRule**: `GK15` (default, degree 23, 15 initial evaluations, 30 per bisection), `GAUSS_LOBATTO` (degree 5, 4 initial evaluations, 5 per bisection). Both share the evaluation budget across breakpoints. The builder sorts and deduplicates breakpoints once and checks them against the current bounds on each solve. Lobatto samples interior boundaries from each side. Check `status()` before using the result.

**SampledRule**: `TRAPEZOIDAL`, `SIMPSON`, `ROMBERG` (requires 2^k + 1 equally spaced samples, k ≥ 1, not supported for cumulative). Function-based Romberg evaluates the endpoints first, then new nodes at each refinement, visiting each point once with O(log n) storage. Cumulative Simpson uses paired panels and a backward correction for an unpaired final interval. Calling `samples(y)` replaces any prior function or grid and resets the spacing to 1.

**Quadrature result**:
```java
r.value()           // integral estimate
r.estimatedError()  // absolute error bound
r.status()          // Quadrature.Status enum
r.status().converged()       // true if CONVERGED
r.iterations()      // adaptive subdivisions or refinement levels
r.evaluations()     // total function evaluations
```

**Trajectory result** (ODE IVP):
```java
sol.timeSeries().t()          // double[] time points
sol.timeSeries().y()          // double[] state, column-major: y[i*m+j] = equation i at time j
sol.timeSeries().dim()        // number of equations
sol.denseOutput()         // Trajectory.DenseOutput, null if not requested
sol.denseOutput().interpolate(t, out)  // evaluate at arbitrary t (zero allocation)
sol.events()              // Trajectory.EventPoint[][], null if no detectors
sol.events()[i][j].t()    // time of j-th occurrence of i-th event
sol.events()[i][j].y()    // state at that event
sol.status()           // Trajectory.Status: SUCCESS, EVENT, FAILED
!sol.status().error()  // true unless FAILED
sol.functionEvaluations()
sol.jacobianEvaluations()  // 0 for explicit methods
sol.luDecompositions()     // 0 for explicit methods
```

**IVPMethod**:

| Method | Type | Order | Use case |
|--------|------|-------|----------|
| `RK23` | Explicit | 3(2) | Non-stiff, loose tolerances |
| `RK45` | Explicit | 5(4) | Non-stiff, general purpose (default) |
| `DOP853` | Explicit | 8(5,3) | Non-stiff, tight tolerances |
| `BDF` | Implicit | 1–5 | Stiff problems; retries failed Newton iterations with a refreshed numerical Jacobian before reducing the step |
| `Radau` | Implicit | 5 | Stiff problems, high accuracy |

**`tolerances(rtol, atol...)`**: `atol` is scalar (applied to all components) or a per-component vector of length n.

### Bound

```java
Bound.unbounded()           // No constraint
Bound.between(lower, upper) // lower <= x <= upper
Bound.atLeast(lower)        // x >= lower
Bound.atMost(upper)         // x <= upper
Bound.exactly(value)        // x == value
Bound.nonNegative()         // x >= 0
Bound.nonPositive()         // x <= 0
```

### NumericalGradient

Four methods available with different accuracy/performance tradeoffs:

| Method | Formula | Accuracy | Evals/dim |
|--------|---------|----------|-----------|
| `FORWARD` | `(f(x+h) - f(x)) / h` | O(h) | 1 |
| `BACKWARD` | `(f(x) - f(x-h)) / h` | O(h) | 1 |
| `CENTRAL` | `(f(x+h) - f(x-h)) / 2h` | O(h²) | 2 |
| `FIVE_POINT` | `(-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / 12h` | O(h⁴) | 4 |
