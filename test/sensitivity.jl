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
@test collect(keys(sensres)) ==
    [:ρ_first_order, :β_first_order, :ρ_total_order, :β_total_order, :ρ_β_second_order]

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
    @test all(isfinite, values(sensres2))
end

@testset "sensitivity trajectories isolate callback state" begin
    @parameters a = 1.0 b = 1.0
    @variables x(t) = 0.0
    @mtkbuild sys = ODESystem([D(x) ~ a + b], t)
    applied = Ref(false)
    function add_once!(integrator)
        if !applied[]
            integrator.u[1] += 1
            applied[] = true
        end
        return nothing
    end
    cb = DiscreteCallback((u, t, integrator) -> t == 0.5, add_once!)
    prob = ODEProblem(sys, [], (0.0, 1.0), []; callback = cb, tstops = [0.5])
    pbounds = [a => [0.5, 1.5], b => [1.0, 2.0]]

    for problem in (prob, remake(prob; callback = CallbackSet(cb)))
        function observe(sol)
            actual = sol(1.0; idxs = x)
            @test actual ≈ sol.ps[a] + sol.ps[b] + 1
            return actual
        end
        EasyModelAnalysis.get_sensitivity(problem, 1.0, observe, pbounds; samples = 8)
        @test !applied[]
    end
end

@testset "sensitivity trajectories isolate initialization state" begin
    cache = Threads.Atomic{Float64}(-1.0)
    initprob = NonlinearProblem((u, p) -> u, nothing, cache)
    function cache_initial_value!(initprob, prob)
        Threads.atomic_cas!(initprob.p, -1.0, prob.p[1] + prob.p[2])
        return nothing
    end
    initialization = SciMLBase.OverrideInitData(
        initprob, cache_initial_value!, prob -> [prob.p[]], nothing
    )
    f = ODEFunction(
        (u, p, t) -> [cache[]];
        sys = SciMLBase.SymbolCache([:x], [:a, :b], :t),
        initialization_data = initialization
    )
    prob = ODEProblem(f, [0.0], (0.0, 1.0), [1.0, 1.0])
    actual = Float64[]
    expected = Float64[]
    function observe(sol)
        value = only(sol(1.0))
        push!(actual, value)
        # The initializer sets x(0) = a + b and the RHS reads that same cache.
        push!(expected, 2 * (sol.ps[:a] + sol.ps[:b]))
        return value
    end
    pbounds = [:a => [0.5, 1.5], :b => [1.0, 2.0]]
    indices = EasyModelAnalysis.get_sensitivity(prob, 1.0, observe, pbounds; samples = 8)

    @test length(actual) > 1
    @test all(isapprox.(actual, expected))
    @test length(indices) == 5
    @test all(isfinite, values(indices))
    @test cache[] == -1.0
    @test prob.u0 == [0.0]
end

@testset "sensitivity preserves custom ModelingToolkit initializer state" begin
    @parameters a = 1.0 b = 1.0
    @variables x(t) = 0.0
    @mtkbuild sys = ODESystem([D(x) ~ a + b], t)
    ode = ODEProblem(sys, [], (0.0, 1.0), [])

    cache = Threads.Atomic{Float64}(-1.0)
    initprob = NonlinearProblem((u, p) -> u, nothing, cache)
    function cache_initial_value!(initprob, prob)
        data = prob.f.initialization_data
        Threads.atomic_cas!(data.metadata, -1.0, prob.ps[a] + prob.ps[b])
        return nothing
    end
    initialization = SciMLBase.OverrideInitData(
        initprob, cache_initial_value!, prob -> [prob.p[]], nothing; metadata = cache
    )
    f = ODEFunction((u, p, t) -> [cache[]]; sys = ode.f.sys, initialization_data = initialization)
    prob = ODEProblem(f, [0.0], (0.0, 1.0), ode.p)
    function observe(sol)
        actual = sol(1.0; idxs = x)
        @test actual ≈ 2 * (sol.ps[a] + sol.ps[b])
        return actual
    end
    indices = EasyModelAnalysis.get_sensitivity(
        prob, 1.0, observe, [a => [0.5, 1.5], b => [1.0, 2.0]]; samples = 8
    )
    @test all(isfinite, values(indices))
    @test cache[] == -1.0
end
