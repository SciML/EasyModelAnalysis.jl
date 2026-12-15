# From a Petri net to an SIR model

A Petri net records which places lose or gain a token when a transition
fires. We can write its continuous mass-action model directly in
ModelingToolkit. For infection, `S + I → I + I` moves one person from
susceptible to infectious. Recovery, `I → R`, moves one person from
infectious to recovered. Here the states are fractions of the population.

```@example sir_petri
using EasyModelAnalysis, ModelingToolkit, Random
using SciMLBase: successful_retcode
Random.seed!(42)
@independent_variables t
Dₜ = Differential(t)
@variables S(t) I(t) R(t)
@parameters inf rec
infection = inf * S * I
recovery = rec * I
eqs = [
    (Dₜ(S) ~ -infection),
    (Dₜ(I) ~ infection - recovery),
    (Dₜ(R) ~ recovery)
]
@mtkcompile sir = System(eqs, t)
```

The two transitions conserve the population. At an interior peak of
infection the two flows balance, so the susceptible fraction should be
close to `rec / inf = 1 / 7`. Check both predictions and mark the peak.

```@example sir_petri
op = [S => 0.9, I => 0.1, R => 0.0, inf => 7.0, rec => 1.0]
prob = ODEProblem(sir, op, (0.0, 10.0))
sol = solve(prob; abstol = 1e-10, reltol = 1e-9)
@assert successful_retcode(sol) && sol.t[end] == 10.0
@assert all(isfinite, Array(sol))
@assert all(x -> isapprox(x, 1.0; atol = 1e-8), sol[S] + sol[I] + sol[R])
tmax, imax = get_max_t(sol, I)
@assert 0 < tmax < 10 && 0.1 < imax < 1
@assert isapprox(sol(tmax; idxs = S), 1 / 7; atol = 1e-4)
plt = plot(sol)
scatter!(plt, [tmax], [imax], label = "Maximum infection", legend = :topright)
```
