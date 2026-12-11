using EasyModelAnalysis, Test
using DifferentialEquations, ModelingToolkit
using ModelingToolkit: t_nounits as t, D_nounits as D

@parameters σ ρ β
@variables x(t) y(t) z(t)

eqs = [
    D(D(x)) ~ σ * (y - x),
    D(y) ~ x * (ρ - z) - y,
    D(z) ~ x * y - β * z,
]

@mtkbuild sys = ODESystem(eqs, t)

u0 = [
    D(x) => 2.0,
    x => 1.0,
    y => 0.0,
    z => 0.0,
]

p = [
    σ => 28.0,
    ρ => 10.0,
    β => 8 / 3,
]

tspan = (0.0, 100.0)
prob = ODEProblem(sys, u0, tspan, p, jac = true)
sol = solve(prob)

pbounds = [ρ => [0.0, 20.0], β => [0.0, 100.0]]
sensres = EasyModelAnalysis.get_sensitivity(prob, 100.0, y, pbounds)
@test_nowarn create_sensitivity_plot(sensres, pbounds)

@test length(sensres) == 5
@test keys(sensres) ==
    Set((:ρ_first_order, :β_first_order, :ρ_total_order, :β_total_order, :ρ_β_second_order))

sensres_max = get_sensitivity_of_maximum(prob, 100.0, y, pbounds, samples = 50)
@test length(sensres) == 5

@testset "conserved state reduced to an observed variable" begin
    @parameters a = 1.0 b = 1.0
    @variables u(t) = 1.0 c(t) = 2.0
    @named conserved = ODESystem([D(u) ~ -a * u - b, D(c) ~ 0], t, [u, c], [a, b])
    conserved = structural_simplify(conserved)
    cprob = ODEProblem(conserved, [], (0.0, 1.0), [])
    sensres2 = EasyModelAnalysis.get_sensitivity(
        cprob, 1.0, u, [a => [0.5, 1.5], b => [0.5, 1.5]]; samples = 8
    )
    @test length(sensres2) == 5
end

@testset "mutable callback state is local to each trajectory" begin
    @parameters a = 1.0 b = 1.0
    @variables u(t) = 0.0
    @named linear = ODESystem([D(u) ~ a + b], t, [u], [a, b])
    fired = Ref(false)
    kick_once = DiscreteCallback(
        (u, t, integrator) -> t >= 0.5 && !fired[],
        integrator -> (fired[] = true; integrator.u[1] += 1)
    )
    lprob = ODEProblem(
        structural_simplify(linear), [], (0.0, 1.0), [];
        callback = kick_once, tstops = [0.5]
    )
    kicks = Float64[]
    observe(sol) = (push!(kicks, sol.u[end][1] - sol.ps[a] - sol.ps[b]); sol.u[end][1])
    EasyModelAnalysis.get_sensitivity(
        lprob, 1.0, observe, [a => [0.5, 1.5], b => [0.5, 1.5]]; samples = 16
    )
    @test !isempty(kicks)
    @test all(kick -> isapprox(kick, 1; atol = 1.0e-6), kicks)
    @test !fired[]
end
