# Exact toy supports retain real source identities while isolating parameter
# geometry from the network's own dominance conditions.
function _toy_regime_analysis(Cs, C0s; domain_C=zeros(0, size(first(Cs), 2)), domain_C0=Float64[])
    B = BindingAndCatalysis
    model = minimal_model()
    dimension = size(first(Cs), 2)
    F = Matrix{Float64}(I, length(qK_symbol(model)), length(qK_symbol(model)))[:, 1:dimension]
    coordinates = parameter_coordinates(model; coordinates=:qK, F,
        reduced_symbols=[Symbol(:y, i) for i in 1:dimension])
    constraints = parameter_constraints(coordinates; C=domain_C, C0=domain_C0)
    sources = B.AbstractRegime[get_binding_regimes(model)[1:length(Cs)]...]
    restricted = RestrictedRegime[]
    for (source, C, C0) in zip(sources, Cs, C0s)
        combined_C = vcat(C, domain_C)
        combined_C0 = vcat(C0, domain_C0)
        poly = get_polyhedron(combined_C, combined_C0)
        rr = B._restriction_result(source, constraints,
            combined_C, combined_C0, 0, poly, :ok;
            strict_feasible=true, strict_asymptotic=true)
        push!(restricted, B._with_analysis_version(rr, 1))
    end
    return RegimeAnalysis(model, sources, constraints, restricted,
        getfield(model, :_definition_revision), UInt64(1), Dict{Any, Any}())
end

@testset "Constraint Analysis Geometry And Owned Updates" begin
    model = minimal_model()
    constraints = parameter_constraints(model; inequalities=[(:tE, :>=, :tS)])
    analysis = analyze_regimes(model; constraints)
    @test length(analysis) == length(get_binding_regimes(model))
    @test analysis.constraints !== constraints
    @test analysis.parameter_coordinates.F !== constraints.parameter_coordinates.F
    @test analysis.parameter_coordinates.reduced_symbols == qK_symbol(model)
    @test get_regimes(analysis)[1] === analysis[get_idx(first(get_binding_regimes(model)))]
    old_geometry = first(analysis)
    @test old_geometry.analysis_version == 1

    original_flags = [(source.nullity, source.is_asymptotic) for source in analysis.source_regimes]
    old = calc_R(analysis; method=:deterministic)
    @test old isa RResult
    @test old.R ≈ 1.0 atol=1e-12
    @test old.status === :converged
    @test old.analysis_version == 1
    @test old.coordinates.F !== analysis.parameter_coordinates.F
    @test old.coordinates.F0 !== analysis.parameter_coordinates.F0
    @test calc_R(analysis; method=:deterministic) === old
    @test !isempty(analysis.cache)
    peer = analyze_regimes(model; constraints)
    @test isempty(peer.cache)
    peer_geometry = first(peer)
    peer_result = calc_R(peer; method=:deterministic)
    @test peer_result !== old
    @test peer_result.R == old.R

    identified = parameter_coordinates(model; groups=[:total => [:tE, :tS]])
    update_constraints!(analysis, parameter_constraints(identified))
    @test analysis.version == 2
    @test analysis.parameter_coordinates.reduced_symbols == [:total, :K]
    @test all(rr.ambient_dim == 2 for rr in analysis)
    @test all(rr.analysis_version == 2 for rr in analysis)
    @test old_geometry.analysis_version == 1
    @test isempty(analysis.cache)
    refreshed = calc_R(analysis; method=:deterministic)
    @test refreshed.analysis_version == 2
    @test old.analysis_version == 1
    @test old.coordinates.reduced_symbols == qK_symbol(model)
    @test old.coordinates.F == Matrix{Float64}(I, 3, 3)
    @test old.coordinates.F0 == zeros(3)
    @test peer.version == 1
    @test peer.parameter_coordinates.reduced_symbols == qK_symbol(model)
    @test first(peer) === peer_geometry
    @test calc_R(peer; method=:deterministic) === peer_result
    @test original_flags == [(source.nullity, source.is_asymptotic) for source in analysis.source_regimes]
    promoted = filter(rr -> rr.source_nullity > 0 && rr.full_dim, analysis)
    @test !isempty(promoted)
    @test any(refreshed.per_region[rr.source_index].R > 0 for rr in promoted)

    previous_version = analysis.version
    geometry = first(analysis)
    @test_throws ArgumentError update_constraints!(analysis, parameter_constraints(minimal_model()))
    @test analysis.version == previous_version
    @test first(analysis) === geometry
    @test refreshed === calc_R(analysis; method=:deterministic)

    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:tE], qcat=[:tE], k_sym=[:k1, :k2])
    @test_throws ArgumentError calc_R(analysis; method=:integration)
    @test_throws ArgumentError get_regimes(analysis)
    @test_throws ArgumentError analysis[1]
    @test analysis.coordinate_system === :qK
    @test occursin("stale", sprint(show, analysis))
end

@testset "Conditional Solid Angles And Overlapping Unions" begin
    Cs = [[1.0 0.0], [-1.0 0.0], [1.0 0.0; -1.0 1.0]]
    analysis = _toy_regime_analysis(Cs, [zeros(size(C, 1)) for C in Cs];
        domain_C=[0.0 1.0], domain_C0=[0.0])
    result = calc_R(analysis; method=:deterministic)
    ids = get_idx.(analysis.source_regimes)
    @test result.R ≈ 1.0 atol=1e-12
    @test result.diagnostics.denominator.value ≈ 0.5 atol=1e-12
    @test result.diagnostics.numerator.value ≈ 0.5 atol=1e-12
    @test result.per_region[ids[1]].R ≈ 0.5 atol=1e-12
    @test result.per_region[ids[2]].R ≈ 0.5 atol=1e-12
    @test result.per_region[ids[3]].R ≈ 0.25 atol=1e-12
    @test sum(item.R for item in values(result.per_region)) ≈ 1.25 atol=1e-12
    @test result.diagnostics.per_region[ids[1]].value ≈ 0.25 atol=1e-12
    @test 0 <= result.error < 1e-12
    @test result.error_kind === :roundoff
    subset = calc_R(analysis; regimes=ids[[1, 3]], method=:deterministic)
    @test subset.R ≈ result.per_region[ids[1]].R atol=1e-12
    @test subset.diagnostics.numerator.value ≈ result.diagnostics.per_region[ids[1]].value atol=1e-12
    @test_throws ArgumentError calc_R(analysis; method=:integration, regimes=[9999])

    # Directions without a selected regime still belong to the denominator.
    half = _toy_regime_analysis([[1.0 0.0]], [[0.0]])
    @test calc_R(half; method=:deterministic).R ≈ 0.5 atol=1e-12
    empty_selection = calc_R(analysis; regimes=Int[], method=:deterministic)
    @test isempty(empty_selection.per_region)
    @test empty_selection.R == 0
    @test empty_selection.error == 0
    @test empty_selection.status === :exact_zero
    @test empty_selection.diagnostics.denominator.value ≈ 0.5 atol=1e-12
end

@testset "Affine Box Fractions And Undefined Denominators" begin
    strip = _toy_regime_analysis([[1.0 0.0; -1.0 0.0; 0.0 1.0]], [[0.0, 1.0, 0.0]])
    rr = first(strip)
    @test rr.dim == 2
    @test rr.recession_dim == 1
    @test !rr.asymptotic
    @test rr.strict_asymptotic # Dominance and recession dimension are distinct diagnostics.
    angle = calc_R(strip; method=:deterministic)
    @test angle.R == 0
    @test angle.error == 0
    @test angle.status === :exact_zero
    @test angle.diagnostics.numerator.value == 0
    finite = calc_R(strip; box=(-2.0, 2.0), method=:deterministic)
    @test finite.R == 1 / 8
    @test finite.error == 0
    @test finite.config.asymptotic === false
    @test finite.error_kind === :exact
    @test finite.diagnostics.denominator.value == 1
    @test calc_R(strip; box=(-2.0, 2.0), asymptotic=true, method=:deterministic).R == 0
    @test_throws ArgumentError calc_R(strip; method=:integration, asymptotic=false)

    shifted = _toy_regime_analysis([[1.0 0.0]], [[-1.0]])
    @test calc_R(shifted; method=:integration, box=(-2.0, 2.0)).R == 1 / 4
    @test calc_R(shifted; method=:integration, box=(-2.0, 2.0), asymptotic=true).R == 1 / 2

    bounded = _toy_regime_analysis([zeros(0, 2)], [Float64[]];
        domain_C=[1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0], domain_C0=ones(4))
    undefined = calc_R(bounded; method=:integration)
    @test undefined.status === :zero_denominator
    @test ismissing(undefined.R)
    @test ismissing(undefined.error)
    bounded_fraction = calc_R(bounded; method=:integration, box=(-2.0, 2.0))
    @test bounded_fraction.R == 1
    @test bounded_fraction.diagnostics.denominator.value == 1 / 4

    empty_domain = _toy_regime_analysis([zeros(0, 2)], [Float64[]];
        domain_C=[1.0 0.0; -1.0 0.0], domain_C0=[-1.0, 0.0])
    empty_result = calc_R(empty_domain; method=:integration)
    @test empty_result.status === :infeasible_domain
    @test ismissing(empty_result.R)
    @test ismissing(empty_result.error)

    outside_box = _toy_regime_analysis([zeros(0, 2)], [Float64[]];
        domain_C=[1.0 0.0], domain_C0=[-10.0])
    @test calc_R(outside_box; method=:integration, box=(-1.0, 1.0)).status === :empty_domain
    @test calc_R(outside_box; method=:integration, box=(-1.0, 1.0), asymptotic=true).R == 1
end

@testset "Birth–Death And Standalone Catalysis Analysis" begin
    model = minimal_catalysis_model()
    analysis = analyze_regimes(model)
    catalyst = first(get_catalysis_regimes(model))
    @test parameter_coordinates(catalyst).coordinate_system === :wKk
    standalone = analyze_regimes(catalyst)
    @test standalone.coordinate_system === :wKk
    @test all(get_catalysis_regime(source) === catalyst for source in standalone.source_regimes)
    options = (; method=:integration, reltol=0.025, maxevals=240_000, rng_seed=18)
    selected = calc_R(analysis; regimes=catalyst, options...)
    direct = calc_R(standalone; options...)
    @test !ismissing(selected.R)
    @test selected.R == direct.R
    @test selected.diagnostics.numerator.value == direct.diagnostics.numerator.value
    @test selected.region_ids == direct.region_ids
    @test_throws ArgumentError analyze_regimes(catalyst; coordinates=:qK)
    binding = analyze_regimes(model; coordinates=:qK)
    @test all(source isa BindingAndCatalysis.BindRegime for source in binding.source_regimes)
end

@testset "Structural Rate Ties Retain Geometric Support" begin
    model = minimal_model()
    update_catalysis!(model; Γ=[1 1 -1], Π=[1 0 0; 1 0 0; 0 1 0],
        F=[1 0; 1 0; 0 1], k_sym=[:k, :d], q_picked=[:tE], qcat=[:tE])
    analysis = analyze_regimes(model)
    tied = filter(rr -> rr.feasible && rr.full_dim && rr.boundary_only, analysis)
    @test !isempty(tied)
    options = (; method=:integration, reltol=0.025, maxevals=240_000, rng_seed=46)
    result = calc_R(analysis; options...)
    @test result.R > 0
    @test any(result.per_region[rr.source_index].R > 0 for rr in tied)
    @test all(!rr.strict_feasible for rr in tied)

    # Original strict-feasibility flags cannot prefilter weak parameter support.
    for source in analysis.source_regimes
        source.is_feasible = false
    end
    closed_analysis = analyze_regimes(model)
    @test all(!is_feasible(source) for source in closed_analysis.source_regimes)
    @test calc_R(closed_analysis; options...).R == result.R
end

@testset "Zero Dimensional Parameters And Cache Invalidation" begin
    model = minimal_model()
    fixed = parameter_coordinates(model; coordinates=:qK, F=zeros(3, 0),
        F0=zeros(3), reduced_symbols=Symbol[])
    fixed_analysis = analyze_regimes(model; coordinates=fixed)
    @test all(rr.ambient_dim == 0 for rr in fixed_analysis)
    for options in ((;), (; box=(Float64[], Float64[])))
        fixed_result = calc_R(fixed_analysis; method=:integration, options...)
        @test fixed_result.status === :zero_dimensional
        @test ismissing(fixed_result.R)
        @test ismissing(fixed_result.error)
        @test fixed_result.diagnostics.evaluations == 0
    end

    analysis = analyze_regimes(model)
    box = ([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0])
    measured = calc_R(analysis; method=:integration, box)
    geometry = first(analysis)
    identified = parameter_coordinates(model; groups=[:total => [:tE, :tS]])
    update_constraints!(analysis, parameter_constraints(identified))
    @test analysis.version == 2
    @test first(analysis) !== geometry
    @test isempty(analysis.cache)
    @test measured.analysis_version == geometry.analysis_version == 1
    @test measured.config.box == ((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0))
    @test_throws DimensionMismatch calc_R(analysis; method=:integration, box)
    @test isempty(analysis.cache)
    @test calc_R(analysis; method=:integration, box=(-1.0, 1.0)).analysis_version == 2

    # Caller-owned coordinate names cannot mutate analysis inputs.
    owned = analyze_regimes(model; coordinates=identified)
    names = copy(owned.parameter_coordinates.reduced_symbols)
    identified.reduced_symbols[1] = :edited_outside_analysis
    @test owned.parameter_coordinates.reduced_symbols == names
    @test_throws ArgumentError analyze_regimes(model; coordinates=parameter_coordinates(minimal_model()))
end
