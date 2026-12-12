# Scenario 3: Limiting Deaths

How do a latent period and a hospital stay change a six-week forecast?
We use illustrative rates and a population of 100,000, measured in
units of 10,000. These are synthetic projections, not fits to surveillance data.

```@example scenario3
using EasyModelAnalysis, ModelingToolkit, Random
using SciMLBase: successful_retcode
Random.seed!(42)
@independent_variables t
Dₜ = Differential(t)
@variables S(t) E(t) I(t) R(t) H(t) D(t) cases(t) accumulation_I(t)
@parameters expo conv rec hosp death renew
exposure = expo * S * I
```

## Four compartment models

Write each transition as a flow between compartments. In SEIRHD, exposed
people become infectious at rate `conv`. Hospital admission removes people
from circulation, and deaths occur only in hospital. We track both new cases
(entries into `I`) and infectious person-days (the integral of `I`).
Neither counter contributes to population size.

```@example scenario3
latent = [
    (Dₜ(E) ~ exposure - conv * E),
    (Dₜ(cases) ~ conv * E),
    (Dₜ(accumulation_I) ~ I)
]
hospital = [
    (Dₜ(H) ~ hosp * I - death * H),
    (Dₜ(D) ~ death * H)
]
baseline = [
    (Dₜ(S) ~ -exposure),
    (Dₜ(I) ~ conv * E - (rec + hosp) * I),
    (Dₜ(R) ~ rec * I)
]
@mtkcompile seirhd = System([baseline; latent; hospital], t)
```

In SEIRD, deaths occur directly from the infectious compartment.

```@example scenario3
direct = [
    (Dₜ(I) ~ conv * E - (rec + death) * I),
    (Dₜ(D) ~ death * I)
]
@mtkcompile seird = System([latent; direct; (Dₜ(S) ~ -exposure); (Dₜ(R) ~ rec * I)], t)
```

In SIRHD, exposure leads immediately to infection.

```@example scenario3
immediate = [
    (Dₜ(S) ~ -exposure),
    (Dₜ(I) ~ exposure - (rec + hosp) * I),
    (Dₜ(R) ~ rec * I),
    (Dₜ(cases) ~ exposure),
    (Dₜ(accumulation_I) ~ I)
]
@mtkcompile sirhd = System([immediate; hospital], t)
```

A fourth model returns recovered people to the susceptible pool.

```@example scenario3
waning = [
    (Dₜ(S) ~ renew * R - exposure),
    (Dₜ(R) ~ rec * I - renew * R)
]
@mtkcompile seird_renew = System([latent; direct; waning], t)
```

Compare the state sets of the compiled systems. The two counters appear in
every model, so exclude them from the compartment comparison.

```@example scenario3
compartments(sys) = setdiff(Symbol.(unknowns(sys)), Symbol.([cases, accumulation_I]))
common = intersect(compartments(seird), compartments(sirhd))
```

```@example scenario3
@assert length(common) == 4
intersect(common, compartments(seirhd))
```

The two SEIRD variants have the same compartments but different flows.
Only the second has the return rate `renew`.

```@example scenario3
@assert Set(compartments(seird)) == Set(compartments(seird_renew))
added = setdiff(Symbol.(parameters(seird_renew)), Symbol.(parameters(seird)))
@assert Symbol(renew) in added
added
```

## Six-week forecast

```@example scenario3
NN = 10.0
ts = 0:42
tspan = (0.0, 42.0)
rates = [expo => 0.2, conv => 0.2, rec => 0.8, hosp => 0.2, death => 0.1]
u0 = [S => 9.0, E => 0.5, I => 0.1, R => 0.2, H => 0.1, D => 0.1,
    cases => 0.0, accumulation_I => 0.0]
prob = ODEProblem(seirhd, [u0; rates], tspan)
```

```@example scenario3
function checked_solve(problem, states)
    sol = solve(problem; saveat = ts, abstol = 1e-9, reltol = 1e-8)
    @assert successful_retcode(sol) && sol.t == ts
    @assert all(isfinite, Array(sol))
    total = sum(sol[x] for x in states)
    @assert all(x -> isapprox(x, NN; atol = 1e-7), total)
    return sol
end
states = [S, E, I, R, H, D]
sol = checked_solve(prob, states)
plot(sol, idxs = states)
```

### How uncertain are cases and deaths?

Vary the progression rate uniformly and draw 42 trajectories per call.
The pointwise 5th and 95th percentiles illustrate a central 90% interval.
With so few draws the endpoints are noisy, and each call draws a new sample.

```@example scenario3
outputs = [cases, D]
uncertain = [conv => Uniform(0.0, 1.0)]
samples = 42
paths = get_uncertainty_forecast(prob, outputs, ts, uncertain, samples)
@assert length(paths) == samples && all(path -> all(isfinite, path), paths)
first(paths)
```

```@example scenario3
plot_uncertainty_forecast(prob, outputs, ts, uncertain, samples)
```

```@example scenario3
lo, hi = get_uncertainty_forecast_quantiles(prob, outputs, ts, uncertain, samples)
@assert all(isfinite, lo) && all(isfinite, hi) && all(lo .<= hi)
lo[end, :], hi[end, :]
```

```@example scenario3
plot_uncertainty_forecast_quantiles(prob, outputs, ts, uncertain, samples)
```

### Does reducing transmission lower the chance of crossing a death threshold?

Use a cap of 6,000 cumulative deaths (0.6 model units), including the initial
1,000 deaths. Compute the probability of exceeding it without intervention.

```@example scenario3
cap = 0.6
risk = prob_violating_threshold(prob, uncertain, [D > cap])
@assert 0 <= risk <= 1
risk
```

Model a mask mandate as a tenfold reduction in exposure. The complement
of the violation probability is the chance of staying within the cap.

```@example scenario3
masked = remake(prob; p = [expo => 0.02])
masked_risk = prob_violating_threshold(masked, uncertain, [D > cap])
@assert 0 <= masked_risk < risk
1 - masked_risk
```

### What if detection changes?

Now allow recovery and death in both infectious and hospitalized people.
Detection moves an infectious person into hospital, where they no longer
transmit. We assume unlimited hospital capacity.

```@example scenario3
detection = [
    (Dₜ(S) ~ -exposure),
    (Dₜ(I) ~ conv * E - (hosp + rec + death) * I),
    (Dₜ(H) ~ hosp * I - (death + rec) * H),
    (Dₜ(R) ~ rec * (I + H)),
    (Dₜ(D) ~ death * (I + H))
]
@mtkcompile detected = System([latent; detection], t)
probd = ODEProblem(detected, [u0; rates], tspan)
sold = checked_solve(probd, states)
plot(sold, idxs = [I, H, D])
```

Compare person-days and deaths across detection rates, including a 20%
increase from 0.2 to 0.24 per day.

```@example scenario3
detection_rates = [0.0, 0.1, 0.2, 0.24, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
sols = [checked_solve(remake(probd; p = [hosp => x]), states) for x in detection_rates]
person_days = [s[accumulation_I][end] for s in sols]
deaths = [s[D][end] for s in sols]
@assert issorted(person_days; rev = true)
@assert issorted(deaths; rev = true)
plot(detection_rates, [person_days deaths], label = ["Person-days" "Deaths"])
```

```@example scenario3
joint = [hosp => Uniform(0.0, 1.0), conv => Uniform(0.0, 1.0)]
detected_paths = get_uncertainty_forecast(probd, outputs, ts, joint, samples)
@assert all(path -> all(isfinite, path), detected_paths)
plot_uncertainty_forecast(probd, outputs, ts, joint, samples)
```

### How does removing a compartment affect forecasts?

For SIRHD, move the initial exposed population into the infectious
compartment. Since there is no latent period, we vary the exposure rate
instead of the progression rate.

```@example scenario3
sirhd_op = [S => 9.0, I => 0.6, R => 0.2, H => 0.1, D => 0.1, cases => 0.0,
    accumulation_I => 0.0, expo => 0.2, rec => 0.8, hosp => 0.2, death => 0.1]
prob2 = ODEProblem(sirhd, sirhd_op, tspan)
exposure_range = [expo => Uniform(0.1, 0.3)]
paths2 = get_uncertainty_forecast(prob2, outputs, ts, exposure_range, samples)
@assert all(path -> all(isfinite, path), paths2)
first(paths2)
```

```@example scenario3
plot_uncertainty_forecast(prob2, outputs, ts, exposure_range, samples)
```

```@example scenario3
lo2, hi2 = get_uncertainty_forecast_quantiles(prob2, outputs, ts, exposure_range, samples)
@assert all(isfinite, lo2) && all(isfinite, hi2) && all(lo2 .<= hi2)
lo2[end, :], hi2[end, :]
```

```@example scenario3
plot_uncertainty_forecast_quantiles(prob2, outputs, ts, exposure_range, samples)
```

For SEIRD, combine the hospitalized and infectious populations at day zero.
We can again vary the progression rate.

```@example scenario3
seird_op = [S => 9.0, E => 0.5, I => 0.2, R => 0.2, D => 0.1, cases => 0.0,
    accumulation_I => 0.0, expo => 0.2, conv => 0.2, rec => 0.8, death => 0.1]
prob3 = ODEProblem(seird, seird_op, tspan)
paths3 = get_uncertainty_forecast(prob3, outputs, ts, uncertain, samples)
@assert all(path -> all(isfinite, path), paths3)
first(paths3)
```

```@example scenario3
plot_uncertainty_forecast(prob3, outputs, ts, uncertain, samples)
```

```@example scenario3
lo3, hi3 = get_uncertainty_forecast_quantiles(prob3, outputs, ts, uncertain, samples)
@assert all(isfinite, lo3) && all(isfinite, hi3) && all(lo3 .<= hi3)
lo3[end, :], hi3[end, :]
```

```@example scenario3
plot_uncertainty_forecast_quantiles(prob3, outputs, ts, uncertain, samples)
```

Compare the three nominal death curves. Their differences reflect both
model structure and initial allocation. Ranking the models by predictive
accuracy would require held-out observations.

```@example scenario3
sol2 = checked_solve(prob2, [S, I, R, H, D])
sol3 = checked_solve(prob3, [S, E, I, R, D])
plot(ts, [sol[D] sol2[D] sol3[D]], label = ["SEIRHD" "SIRHD" "SEIRD"],
    xlabel = "Day", ylabel = "Cumulative deaths (units of 10,000)")
```
