# Sensitivity Analysis

In this tutorial, we will showcase how to perform global sensitivity analysis of a model. To get started, let's first pull in our
modified second order ODE Lorenz equation model from before:

```@example sensitivity
using DifferentialEquations, Distributions, EasyModelAnalysis, ModelingToolkit, Plots
using SciMLBase: FullSpecialize, successful_retcode

@independent_variables t
@parameters σ ρ β
@variables x(t) y(t) z(t)
D = Differential(t)

eqs = [D(D(x)) ~ σ * (y - x),
    D(y) ~ x * (ρ - z) - y,
    D(z) ~ x * y - β * z]

@named sys = ODESystem(eqs, t)
sys = structural_simplify(sys)

u0 = [D(x) => 2.0,
    x => 1.0,
    y => 0.0,
    z => 0.0]

p = [σ => 28.0,
    ρ => 10.0,
    β => 8 / 3]

tspan = (0.0, 100.0)
reltol = 1.0e-6
# The initial state is fully specified and independent of the sampled parameters.
prob = ODEProblem{true, FullSpecialize}(
    sys, merge(Dict(u0), Dict(p)), tspan;
    jac = true, build_initializeprob = false, reltol, abstol = reltol / 1000
)
sol = solve(prob)
@assert successful_retcode(sol) # hide
@assert all(isfinite, Array(sol)) # hide
sol # hide
```

On this model, we wish to perform sensitivity analyses. Global sensitivity analysis requires the specification of two things:

 1. Global sensitivity of what? What is the value to be measured from the model that you want to assess the sensitivity of?
 2. Over what space of parameter values? This is a box of potential values for the parameters of the model.

The function `get_sensitivity(prob, t, obs, bounds)` first takes `(t,obs)`, where `t` is the time point to take measurements from
the model and `y` is the desired observable to measure. `bounds` is specified as an array of pairs, which maps parameter symbols
to arrays specifying the lower and upper bounds of its parameter range.

Thus for example, let's calculate the sensitivity of `y(100)` over the parameters `(ρ, β)` where
``\rho \in [0,20]`` and ``\beta \in [0,100]``:

```@example sensitivity
pbounds = [ρ => [0.0, 20.0], β => [0.0, 100.0]]
sensres = EasyModelAnalysis.get_sensitivity(prob, 100.0, y, pbounds; samples = 8192)
@assert all(isfinite, values(sensres)) # hide
using Test # hide
@testset "Sobol indices for y(100)" begin # hide
    @test sensres[:ρ_first_order] > sensres[:β_first_order] # hide
    # Compare against independent RK4 integration and Gauss–Legendre quadrature. # hide
    @test isapprox(sensres[:ρ_first_order], 0.088; atol = 0.05) # hide
    @test isapprox(sensres[:β_first_order], 0.04; atol = 0.025) # hide
    @test sensres[:ρ_β_second_order] > 0.5 # hide
    @test sensres[:ρ_total_order] > sensres[:ρ_first_order] # hide
    @test sensres[:β_total_order] > sensres[:β_first_order] # hide
end # hide
sensres # hide
```

Of the three deterministic Sobol budgets tested (4,096, 8,192, and 16,384 samples), 8,192 was the smallest that
consistently ranked `ρ` above `β` in first order at all three solver relative tolerances (`1e-6`, `5e-7`, and `1e-7`).
At 8,192 samples the first-order estimates deviated by at most 0.036 and 0.011 from the quadrature references
of 0.088 for `ρ` and 0.040 for `β`, and the estimated interaction accounted for more than half the variance in every run.

Let ``Y = y(100)`` be the response when ``\rho`` and ``\beta`` are sampled independently and uniformly from their respective bounds.
Dividing the variance of the conditional mean by the total response variance gives the first-order index for ``\rho``.

```math
S_\rho = \frac{\operatorname{Var}(\mathbb{E}[Y\mid\rho])}{\operatorname{Var}(Y)}.
```

The conditional mean averages over ``\beta`` at each value of ``\rho``. The first-order index for ``\beta`` averages over ``\rho``
in the conditional mean. For the second-order index, subtract both first-order contributions from the joint contribution.

```math
S_{\rho\beta} = \frac{\operatorname{Var}(\mathbb{E}[Y\mid\rho,\beta])}{\operatorname{Var}(Y)} - S_\rho - S_\beta.
```

For the nonlinear additive response ``Y = \rho^2 + \beta^2``, the first-order indices sum to one and the interaction is zero.
With two inputs the joint contribution is one, so the two first-order indices and the pairwise index account for all the variance.
The next expression adds the three estimated contributions.

```@example sensitivity
sensres[:ρ_first_order] + sensres[:β_first_order] + sensres[:ρ_β_second_order]
```

The exact indices sum to one. Estimates from a finite sample can differ from this sum.

The total-order index for a parameter adds its first-order contribution and every interaction that includes it. With two parameters,
each exact total-order index equals its first-order index plus the pairwise interaction. The two estimates in each comparison can
differ because they use separate estimators.

```@example sensitivity
sensres[:ρ_first_order] + sensres[:ρ_β_second_order], sensres[:ρ_total_order]
```

```@example sensitivity
sensres[:β_first_order] + sensres[:ρ_β_second_order], sensres[:β_total_order]
```

Plot the estimated first-, second-, and total-order indices with `create_sensitivity_plot`.

```@example sensitivity
EasyModelAnalysis.create_sensitivity_plot(sensres, pbounds)
```
