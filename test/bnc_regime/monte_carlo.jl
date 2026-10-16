@testset "Monte Carlo Is The Direct Union Default" begin
    right = get_polyhedron([1.0 0.0], [0.0])
    upper = get_polyhedron([0.0 1.0], [0.0])
    options = (; samples=100_000, rng_seed=42)
    result = calc_R([right, upper, right]; options...)
    @test result.method === :monte_carlo
    @test result.status === :estimated
    @test result.error_kind === :sampling
    @test result.config.samples == 100_000
    @test !hasproperty(result.config, :max_cells)
    @test !hasproperty(result.config, :maxevals)
    @test !hasproperty(result.diagnostics, :union_cells)
    @test result.R ≈ 3 / 4 atol=0.008
    @test result.per_region[1].R == result.per_region[3].R
    @test result.per_region[1].R ≈ 1 / 2 atol=0.008
    @test result.R < sum(v.R for v in values(result.per_region))
    @test result.diagnostics.samples == options.samples
    @test result.diagnostics.allowed_samples == options.samples
    @test result.diagnostics.denominator.value == 1
    @test result.diagnostics.numerator.value == result.R
    @test result.diagnostics.confidence_level == 0.95
    interval = result.diagnostics.confidence_intervals.union
    @test interval[1] <= result.R <= interval[2]
    @test result.error == max(result.R - interval[1], interval[2] - result.R)

    reordered = calc_R([upper, right]; options...)
    @test reordered.R == result.R
    @test reordered.diagnostics.confidence_intervals.union == interval
    @test calc_R(right).config.samples == 100_000
    @test calc_R(right; method=:integration).R ≈ 0.5 atol=1e-12

    # Known Wilson score intervals, including no hits and all hits.
    B = BindingAndCatalysis
    @test B._r_mc_interval(0, 10)[2] ≈ 0.2775327998628892 atol=1e-12
    @test B._r_mc_interval(10, 10)[1] ≈ 0.7224672001371108 atol=1e-12
    @test B._r_mc_interval(5, 10)[1] ≈ 0.2365930905125640 atol=1e-12
end

@testset "Monte Carlo External Domain And Finite Geometry" begin
    analysis = _toy_regime_analysis([[0.0 1.0], [-1.0 0.0]], [[0.0], [0.0]];
        domain_C=[1.0 -1.0], domain_C0=[0.0])
    result = calc_R(analysis; samples=100_000, rng_seed=12)
    exact = calc_R(analysis; method=:integration)
    @test result.R ≈ exact.R atol=0.01
    @test result.diagnostics.denominator.value ≈ 0.5 atol=0.008
    @test result.diagnostics.numerator.value ≈ 0.25 atol=0.008
    @test result.diagnostics.allowed_samples < result.diagnostics.samples
    @test all(v -> isapprox(v.R, 0.25; atol=0.01), values(result.per_region))

    strip = _toy_regime_analysis([[1.0 0.0; -1.0 0.0]], [[0.0, 1.0]])
    @test !first(strip).asymptotic
    angular = calc_R(strip; samples=10_000)
    @test angular.status === :exact_zero
    @test angular.R == angular.error == 0
    @test angular.diagnostics.confidence_intervals.union == (0.0, 0.0)
    finite = calc_R(strip; samples=100_000, box=(-2.0, 2.0), rng_seed=12)
    @test finite.config.asymptotic === false
    @test finite.status === :estimated
    @test finite.R ≈ 0.25 atol=0.008
    @test finite.R ≈ calc_R(strip; box=(-2.0, 2.0), method=:integration).R atol=0.008
    @test calc_R(strip; box=(-2.0, 2.0), asymptotic=true, samples=10_000).R == 0
    @test_throws ArgumentError calc_R(strip; asymptotic=false)
end

@testset "Monte Carlo Equality Pullback And Mixed Constraints" begin
    model = minimal_model()
    # x = y + log10(2), z = 0. This compares a general equality elimination
    # with an explicitly named affine parameterization, including its offset.
    symbols = qK_symbol(model)
    implicit = parameter_constraints(model;
        C=[1.0 -1.0 0.0; 0.0 0.0 1.0; 0.0 1.0 0.0],
        C0=[-log10(2.0), 0.0, 0.0], nullity=2)
    coordinates = parameter_coordinates(model; F=reshape([1.0, 1.0, 0.0], 3, 1),
        F0=[log10(2.0), 0.0, 0.0], reduced_symbols=[symbols[2]])
    explicit = parameter_constraints(coordinates; C=ones(1, 1), C0=[0.0])
    upper = get_polyhedron([-1.0 0.0 0.0], [1.0])
    options = (; samples=100_000, box=(-2.0, 2.0), rng_seed=15)
    a = calc_R(upper; constraints=implicit, options...)
    b = calc_R(upper; constraints=explicit, options...)
    @test a.R == b.R
    @test a.diagnostics.allowed_samples == b.diagnostics.allowed_samples
    @test a.R ≈ (1 - log10(2.0)) / 2 atol=0.008
    @test a.R ≈ calc_R(upper; constraints=explicit, box=(-2.0, 2.0), method=:integration).R atol=0.008

    # Originally distinct closed halfspaces coincide throughout the new axis.
    tied_coordinates = parameter_coordinates(model; F=reshape([0.0, 1.0, 0.0], 3, 1),
        reduced_symbols=[symbols[2]])
    tied = parameter_constraints(tied_coordinates)
    halves = [get_polyhedron([sign 0.0 0.0], [0.0]) for sign in (-1.0, 1.0)]
    overlap = calc_R(halves; constraints=tied, samples=10_000)
    @test overlap.R == 1
    @test all(v -> v.R == 1, values(overlap.per_region))
    @test sum(v.R for v in values(overlap.per_region)) == 2
    @test overlap.R == calc_R(halves; constraints=tied, method=:integration).R

    # A previously non-asymptotic strip becomes the whole independent axis.
    strip = get_polyhedron([1.0 0.0 0.0; -1.0 0.0 0.0], [0.0, 1.0])
    @test calc_R(strip; samples=1_000).R == 0
    @test calc_R(strip; constraints=tied, samples=1_000).R == 1
end

@testset "Monte Carlo Sampling Zeros And Undefined Domains" begin
    needle = get_polyhedron([1.0 0.0; -1.0 1e-6], zeros(2))
    miss = calc_R(needle; samples=16, rng_seed=7)
    @test miss.R == 0
    @test miss.status === :estimated
    @test miss.error > 0
    @test miss.diagnostics.confidence_intervals.union[2] > 0

    # A tiny box-domain intersection is not a geometric zero.
    tiny = _toy_regime_analysis([zeros(0, 2)], [Float64[]];
        domain_C=[1.0 0.0], domain_C0=[-0.99999])
    unresolved = calc_R(tiny; box=(0.0, 1.0), samples=16, rng_seed=7)
    @test unresolved.status === :denominator_unresolved
    @test ismissing(unresolved.R) && ismissing(unresolved.error)
    @test unresolved.diagnostics.allowed_samples == 0
    @test unresolved.diagnostics.denominator.interval[2] > 0
    @test ismissing(unresolved.diagnostics.confidence_intervals.union)
    empty_union = calc_R(tiny; regimes=Int[], box=(0.0, 1.0), samples=16, rng_seed=7)
    @test empty_union.diagnostics.allowed_samples == 0
    @test empty_union.status === :exact_zero
    @test empty_union.R == empty_union.error == 0
    @test empty_union.diagnostics.confidence_intervals.union == (0.0, 0.0)
    @test BindingAndCatalysis._r_mc_estimate(0, 0; complete=false).status === :time_limit

    point = calc_R(zeros(0, 0), Float64[]; samples=10)
    @test point.status === :zero_dimensional
    @test ismissing(point.R)
    bounded = _toy_regime_analysis([zeros(0, 1)], [Float64[]];
        domain_C=reshape([1.0, -1.0], 2, 1), domain_C0=[0.0, 1.0])
    @test calc_R(bounded; samples=10).status === :zero_denominator
    @test calc_R(bounded; box=(-1.0, 2.0), samples=10_000).R == 1
    @test calc_R(bounded; box=(2.0, 3.0), samples=10).status === :empty_domain
    @test_throws ArgumentError calc_R(needle; samples=0)
    @test_throws ArgumentError calc_R(needle; maxevals=100)
    @test_throws ArgumentError calc_R(needle; method=:integration, samples=100)
end

@testset "Monte Carlo Domain Cache And Constraint Versions" begin
    model = minimal_model()
    analysis = analyze_regimes(model)
    options = (; samples=5_000, rng_seed=89)
    old = calc_R(analysis; options...)
    @test calc_R(analysis; options...) === old
    selected = calc_R(analysis; regimes=first(analysis).source_index, options...)
    @test selected.diagnostics.denominator_reused
    @test selected.diagnostics.allowed_samples == old.diagnostics.allowed_samples
    @test selected.diagnostics.denominator == old.diagnostics.denominator
    @test selected.per_region[first(analysis).source_index].R == old.per_region[first(analysis).source_index].R
    independent = calc_R(analyze_regimes(model); options...)
    @test !independent.diagnostics.denominator_reused
    @test independent.R == old.R
    alternate = calc_R(analysis; samples=5_001, rng_seed=89)
    @test !alternate.diagnostics.denominator_reused
    @test calc_R(analysis; method=:integration).method !== :monte_carlo

    timeout_options = (; samples=100, time_limit=eps(Float64))
    timed_out = calc_R(analysis; timeout_options...)
    retried = calc_R(analysis; timeout_options...)
    @test timed_out.status === retried.status === :time_limit
    @test timed_out !== retried
    @test all(key -> key[1] !== :result || key[3].time_limit != eps(Float64), keys(analysis.cache))

    @test_throws ArgumentError update_constraints!(analysis, parameter_constraints(minimal_model()))
    @test calc_R(analysis; options...) === old
    update_constraints!(analysis, parameter_constraints(
        parameter_coordinates(model; groups=[:total => [:tE, :tS]])))
    @test isempty(analysis.cache)
    changed = calc_R(analysis; options...)
    @test changed.analysis_version == old.analysis_version + 1
    @test !changed.diagnostics.denominator_reused
    @test old.coordinates.reduced_symbols == [:tE, :tS, :K]
    @test changed.coordinates.reduced_symbols == [:total, :K]
    @test old.config.method === :monte_carlo
    @test changed.config.method === :monte_carlo

    paths = SIMOPaths(model, :tE)
    path_result = calc_R(paths; samples=20_000)
    @test length(path_result.coordinates.reduced_symbols) == length(qK_symbol(model)) - 1
    @test path_result.R ≈ calc_R(paths; method=:integration).R atol=0.01
end
