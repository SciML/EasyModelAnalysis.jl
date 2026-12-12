# Scenario 4: Testing and Return to Campus

Load packages:

```@example scenario4
using DifferentialEquations, EasyModelAnalysis, ModelingToolkit, Plots
using SciMLBase: successful_retcode
using Dates
```

## Assumptions from the Scenario

> University of Michigan (Ann Arbor campus)

```@example scenario4
#=
From: https://obp.umich.edu/wp-content/uploads/pubdata/almanac/Almanac_Ch1_June2022.pdf#:~:text=Based%20on%20the%20November%202021,All%20other%20staff%20total%2015%2C795.
Undergraduate Students ................................ 32,282
Graduate Students ......................................... 15,268
Professional Students...................................... 2,728
Tenured/Tenure-Track Faculty........................ 3,136
Lecturers.......................................................... 1,044
Clinical Faculty ............................................... 2,268
Research Faculty ................................................ 868
Other Academic ................................................. 403
Research Fellows/Post-Doctoral Fellows........ 1,105
Staff............................................................... 15,795
Ann Arbor Campus Total1............................. 74,897
=#

N_ugrad = 32_282
N_grad = 15_268 + 2_728
N_staff = 3_136 + 1_044 + 2_268 + 868 + 403 + 1_105 + 15_795
NN = N_ugrad + N_grad + N_staff
@assert NN == 74_897
NN
```

> Assume the following numbers of true infections at the onset of the term by population type:
> Undergraduate=750
> Graduate/professional=250
> Faculty/staff=100

```@example scenario4
I_ugrad = 750
I_grad = 250
I_staff = 100
```

> Time/Setting: It is late 2021 and you are planning for the Spring 2022 term at the University of Michigan (Ann Arbor campus) beginning in early January 2022. For the purpose of this scenario, consider a four-month period that begins January 1st and ends May 1st.

```@example scenario4
tstart = Date(2022, 01, 01)
tend = Date(2022, 05, 01)
tdays = (tend - tstart).value
@assert tdays == 120
tdays
```

## Generate the model

Testing transfers infectious people (`I`) into isolation (`IS`). They leave
isolation for recovery and do not transmit while isolated. We model the
campus as one mixing population. Since states are head counts, the daily
exposure rate per susceptible person is proportional to the *fraction*
infectious. The integral of `I` counts infectious person-days.

```@example scenario4
@independent_variables t
Dₜ = Differential(t)
@variables S(t) E(t) I(t) IS(t) R(t) D(t) accumulation_I(t)
@parameters expo conv rec test leave death
exposure = expo * S * I / NN
eqs = [
    (Dₜ(S) ~ -exposure),
    (Dₜ(E) ~ exposure - conv * E),
    (Dₜ(I) ~ conv * E - (rec + test + death) * I),
    (Dₜ(IS) ~ test * I - leave * IS),
    (Dₜ(R) ~ rec * I + leave * IS),
    (Dₜ(D) ~ death * I),
    (Dₜ(accumulation_I) ~ I)
]
@mtkcompile campus = System(eqs, t)
```

```@example scenario4
I_total = I_ugrad + I_grad + I_staff
u0init = [S => NN - I_total, E => 0, I => I_total, IS => 0, R => 0, D => 0,
    accumulation_I => 0]
rates = [expo => 0.1, conv => 0.1, rec => 0.8, death => 0.1, test => 0.9, leave => 0.2]
prob = ODEProblem(campus, [u0init; rates], (0.0, Float64(tdays)))
sol = solve(prob)
@assert successful_retcode(sol) && sol.t[end] == tdays
@assert all(isfinite, Array(sol))
total = sol[S] + sol[E] + sol[I] + sol[IS] + sol[R] + sol[D]
@assert all(x -> isapprox(x, NN; atol = 1e-6), total)
plot(sol, idxs = [I, IS, D])
```

## How much testing is needed?

Minimize the constant daily testing rate subject to a capacity of 430
isolation beds. The rate is a proxy for cost. This simplified example
does not optimize separate arrival days or policies for each cohort.

First check the lower bound. At zero testing nobody enters isolation,
and the projected deaths also stay below 430 with these illustrative
rates. A zero cost is therefore feasible for both problems. A policy
that requires positive testing would need an additional public health
target or different assumptions.

The optimizer can stop at its time limit. Check the returned candidate
against the full term and the requested bound, and report the termination
status with the objective and peak. Reaching the time limit does not certify
a global minimum.

```@example scenario4
untested = solve(remake(prob; p = [test => 0.0]))
@assert successful_retcode(untested) && untested.t[end] == tdays
@assert all(isfinite, Array(untested))
@assert maximum(untested[IS]) == 0 && maximum(untested[D]) <= 430

function testing_policy(state, weight)
    policy, trajectory, status = optimal_parameter_threshold(
        prob, state, 430, weight * test, [test], [0.0], [1.0]; maxtime = 10
    )
    @assert status in (:SUCCESS, :XTOL_REACHED, :FTOL_REACHED, :MAXTIME_REACHED)
    @assert successful_retcode(trajectory) && trajectory.t[end] == tdays
    @assert all(isfinite, Array(trajectory))
    objective = weight * policy[test]
    @assert isfinite(objective) && 0 <= policy[test] <= 1
    peak = maximum(trajectory[state])
    @assert peak <= 430
    @show status objective peak
    return trajectory
end

beds = testing_policy(IS, 1.0)
plot(beds, idxs = [IS])
```

For comparison, replace the bed constraint with a separate cap of 430
cumulative deaths. These are different outcomes. In particular, a bed
constraint alone gives no incentive to detect cases.

```@example scenario4
deaths = testing_policy(D, 1.0)
plot(deaths, idxs = [I, IS, D])
```

## What if tests cost more?

At a fixed detection rate, multiplying the unit cost by five rescales the
objective but leaves the feasible set unchanged. To compare tests with
different sensitivities, the detection rate would also have to change.

```@example scenario4
higher_cost = testing_policy(IS, 5.0)
plot(higher_cost, idxs = [IS])
```
