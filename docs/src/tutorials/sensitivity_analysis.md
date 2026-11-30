# Sensitivity Analysis

In this tutorial, we will showcase how to perform global sensitivity analysis of a model. To get started, let's first pull in our
modified second order ODE Lorenz equation model from before:

```@example sensitivity
using DifferentialEquations, Distributions, EasyModelAnalysis, ModelingToolkit, Plots
using SciMLBase: successful_retcode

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
prob = ODEProblem(sys, u0, tspan, p, jac = true)
sol = solve(prob)
@assert successful_retcode(sol) # hide
@assert all(isfinite, Array(sol)) # hide
sol # hide
```

On this model, we wish to perform sensitivity analyses. Global sensitivity analysis requires the specification of two things:

 1. Global sensitivity of what? What is the value to be measured from the model that you want to assess the sensitivity of?
 2. Over what space of parameter values? This is a box of potential values for the parameters of the model.

In `get_sensitivity(prob, t, obs, bounds)`, `t` is the observation time and `obs` is the observable.
The bounds map each parameter symbol to its lower and upper limits. Sobol analysis here treats the parameters as
independent and uniformly distributed over those intervals.

Consider the sensitivity of `y(100)` over ``\rho \in [0,20]`` and ``\beta \in [0,100]``.
For this explicit ODE, each trajectory starts from the same specified initial state. Build the sensitivity
problem from the generated ODE function and reuse that state as the parameters vary.

```@example sensitivity
sensitivity_prob = ODEProblem(
    ODEFunction(sys; jac = true), prob.u0, tspan, prob.p;
    reltol = 1.0e-8, abstol = 1.0e-10,
)
pbounds = [ρ => [0.0, 20.0], β => [0.0, 100.0]]
sensres = EasyModelAnalysis.get_sensitivity(sensitivity_prob, 100.0, y, pbounds; samples = 8_192)
@assert all(isfinite, values(sensres)) # hide
reference_indices = ( # hide
    ρ_first_order = 0.088, # hide
    β_first_order = 0.040, # hide
    ρ_β_second_order = 0.872, # hide
    ρ_total_order = 0.960, # hide
    β_total_order = 0.912, # hide
) # hide
@assert sensres[:ρ_first_order] > sensres[:β_first_order] # hide
@assert sensres[:ρ_total_order] > sensres[:β_total_order] # hide
@assert all(isapprox(sensres[key], value; atol = 0.025, rtol = 0) for (key, value) in pairs(reference_indices)) # hide
sensres # hide
```

The example uses 8,192 Sobol samples. For these bounds and `y(100)`, the first- and total-order indices both rank
`ρ` above `β`. All five estimates are checked to within 0.025 of reference indices obtained by integrating the ODE
with fourth-order Runge–Kutta at a time step of 0.002 and using 384 Gauss–Legendre nodes per parameter.
For quantitative conclusions on a new model, check that the estimates stabilize as solver tolerances decrease
and sample counts increase.

Write ``Y = y(100)``. The first-order index for `ρ` is the fraction of output variance explained by its main effect.
At each value of `ρ`, average the output over `β`, then take the variance of those conditional means.

```math
S_\rho = \frac{\operatorname{Var}(\operatorname{E}[Y \mid \rho])}{\operatorname{Var}(Y)}.
```

The second-order index for a pair measures its interaction. Take the normalized variance of the conditional mean
given both parameters and subtract their two first-order contributions.

```math
S_{\rho,\beta} =
\frac{\operatorname{Var}(\operatorname{E}[Y \mid \rho,\beta])}{\operatorname{Var}(Y)}
- S_\rho - S_\beta.
```

Nonlinear main effects can be additive. For example, with independent `ρ` and `β` each uniform on `[0, 1]`,
``Y = \rho^2 + \beta^2`` has two equal first-order indices of 0.5 and a pairwise interaction of zero.
With two parameters, their main effects and pairwise interaction account for all the variance.

```@example sensitivity
sensres[:ρ_first_order] + sensres[:β_first_order] + sensres[:ρ_β_second_order]
```

The exact indices sum to one. Estimates from a finite sample can differ from this sum.

The total-order index of a parameter includes its main effect and every interaction involving that parameter.
It can be estimated directly even for models with many parameters. With two parameters, each exact total-order
index equals its first-order index plus the pairwise interaction. The two estimates in each comparison can differ
because they use separate estimators.

```@example sensitivity
sensres[:ρ_first_order] + sensres[:ρ_β_second_order], sensres[:ρ_total_order]
```

```@example sensitivity
sensres[:β_first_order] + sensres[:ρ_β_second_order], sensres[:β_total_order]
```

Pass the computed indices to `create_sensitivity_plot` to compare the first-, second-, and total-order estimates.

```@example sensitivity
sensitivity_plot = EasyModelAnalysis.create_sensitivity_plot(sensres, pbounds)
@assert length(sensitivity_plot) == 3 # hide
sensitivity_plot # hide
```
