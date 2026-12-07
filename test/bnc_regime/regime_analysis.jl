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

    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:tE], k_sym=[:k1, :k2])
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

@testset "Physical steady-state analysis preserves source IDs" begin
    model = minimal_catalysis_model()
    analysis = analyze_regimes(model)
    cells = get_steady_state_regimes(model)
    @test analysis.coordinate_system === :wKk
    @test analysis.source_regimes == cells
    cell = first(cells)
    standalone = analyze_regimes(cell)
    @test only(standalone).source === cell
    @test standalone.parameter_coordinates.original_symbols == wKk_symbol(model)
    options = (; method=:deterministic, box=(-1,1))
    selected = calc_R(analysis; regimes=cell, options...)
    direct = calc_R(cell; options...)
    @test selected.region_ids == direct.region_ids == [get_idx(cell)]
    @test selected.R ≈ direct.R
    @test calc_R(standalone; options...).R ≈ direct.R
    @test_throws ArgumentError analyze_regimes(cell; coordinates=:qK)
    binding = analyze_regimes(model; coordinates=:qK)
    @test all(source isa BindingAndCatalysis.BindRegime for source in binding.source_regimes)
end

@testset "Permanently tied fluxes have no strict physical cell" begin
    model = minimal_model()
    update_catalysis!(model; Γ=[1 1 -1], Π=[1 0 0; 1 0 0; 0 1 0],
        F=[1 0; 1 0; 0 1], k_sym=[:k, :d], q_picked=[:tE])
    @test isempty(get_steady_state_regimes(model))
    analysis = analyze_regimes(model)
    @test isempty(analysis.source_regimes)
    @test calc_R(analysis; method=:deterministic, box=(-1,1)).R == 0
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

@testset "Constrained Analysis Filtering And Coordinate Access" begin
    model = Bnc(
        N=[1 1 -1 0 0; 1 0 1 -1 0; 1 0 0 1 -1],
        x_sym=[:S, :E, :C1, :C2, :C3], q_sym=[:qS, :qE],
        K_sym=[:K1, :K2, :K3],
    )
    constraints = parameter_constraints(model;
        inequalities=[(:K1, :>=, :K2), (:K2, :>=, :K3)])
    analysis = analyze_regimes(model; constraints)
    all_regimes = get_regimes(analysis)
    @test collect(analysis) == all_regimes
    @test eltype(analysis) === RestrictedRegime
    @test analysis.coordinate_system === :qK
    @test analysis.parameter_coordinates === analysis.constraints.parameter_coordinates
    @test :coordinate_system in propertynames(analysis)
    @test :parameter_coordinates in propertynames(analysis)

    for property in (:feasible, :full_dim, :asymptotic, :strict_feasible,
        :strict_asymptotic, :boundary_only)
        for value in (true, false)
            kwargs = NamedTuple{(property,)}((value,))
            selected = get_regimes(analysis; kwargs...)
            @test selected == filter(rr -> getproperty(rr, property) === value, all_regimes)
        end
    end
    @test get_regimes(analysis; parameter_codim=0) ==
        filter(rr -> rr.feasible && rr.full_dim, all_regimes)
    @test get_regimes(analysis; parameter_codim=(1, 2)) ==
        filter(rr -> 1 <= rr.parameter_codim <= 2, all_regimes)
    @test get_regimes(analysis; parameter_codim=-1) ==
        get_regimes(analysis; feasible=false)
    @test get_regimes(analysis; source_singular=true) ==
        filter(rr -> is_singular(rr.source), all_regimes)
    @test get_regimes(analysis; stable=true) == all_regimes
    @test isempty(get_regimes(analysis; stable=false))

    # Ordered K creates an actual bounded-ratio strip. The predicate must see
    # its constrained asymptotic flag, rather than the original source flag.
    changed = get_regimes(analysis; feasible=true, asymptotic=false,
        filter=rr -> is_asymptotic(rr.source))
    @test !isempty(changed)
    @test all(rr -> rr.recession_dim < rr.dim, changed)
    predicate = rr -> rr.full_dim && rr.asymptotic
    @test get_regimes(analysis; filter=predicate) == filter(predicate, analysis)
    @test get_regimes(analysis; filter=rr -> predicate(rr) && get_idx(rr) == 1) ==
        filter(rr -> predicate(rr) && get_idx(rr) == 1, all_regimes)
    measure = calc_R(analysis; filter=predicate, method=:deterministic, rng_seed=64)
    @test measure.region_ids == sort(get_idx.(get_regimes(analysis; filter=predicate)))
end

@testset "Restricted Snapshot Selection And Ownership" begin
    model = minimal_model()
    analysis = analyze_regimes(model)
    snapshot = first(analysis)
    id = get_idx(snapshot)
    expected = calc_R(analysis; regimes=id, method=:deterministic, rng_seed=51)
    @test calc_R(analysis; regimes=snapshot, method=:deterministic, rng_seed=51) === expected
    @test calc_R(analysis; regimes=[snapshot], method=:deterministic, rng_seed=51) === expected
    @test calc_R(analysis; regimes=(snapshot, id), method=:deterministic, rng_seed=51) === expected
    @test calc_R(analysis; regimes=Set([snapshot]), method=:deterministic, rng_seed=51) === expected

    # The same model, coordinates, source ID, and version do not establish
    # ownership: this must be a snapshot returned by this particular analysis.
    peer = analyze_regimes(model)
    @test peer.version == analysis.version
    @test peer[id].source === snapshot.source
    @test_throws ArgumentError calc_R(analysis; regimes=peer[id], method=:deterministic)
    @test_throws ArgumentError calc_R(analysis; regimes=[peer[id]], method=:deterministic)
    outsider = analyze_regimes(minimal_model())
    @test_throws ArgumentError calc_R(analysis; regimes=first(outsider), method=:deterministic)
    separate = restrict_regime(snapshot.source, analysis.constraints)
    @test_throws ArgumentError calc_R(analysis; regimes=separate, method=:deterministic)

    # Updates invalidate the cache without replaying old requests. The old
    # object remains a snapshot and cannot be silently reused as current data.
    update_constraints!(analysis,
        parameter_constraints(parameter_coordinates(model; groups=[:total => [:tE, :tS]])))
    @test analysis.version == 2
    @test isempty(analysis.cache)
    @test_throws ArgumentError calc_R(analysis; regimes=snapshot, method=:deterministic)
    refreshed = calc_R(analysis; regimes=analysis[id], method=:deterministic, rng_seed=51)
    @test refreshed.region_ids == [id]
    @test refreshed.analysis_version == 2
    @test snapshot.analysis_version == 1
    @test expected.analysis_version == 1
    @test calc_R(peer; regimes=peer[id], method=:deterministic, rng_seed=51).analysis_version == 1
end

@testset "Constrained Predicates Reevaluate After Parameter Identification" begin
    model = minimal_model()
    analysis = analyze_regimes(model)
    full_support = rr -> rr.full_dim
    initial = calc_R(analysis; filter=full_support, method=:deterministic, rng_seed=70)
    explicit_ids = copy(initial.region_ids)
    # Requests selecting the same current IDs share a cached result. A later
    # equality can change a geometry predicate without changing explicit IDs.
    @test calc_R(analysis; regimes=explicit_ids, method=:deterministic, rng_seed=70) === initial
    source_filter = rr -> !is_singular(rr.source) && full_support(rr)
    source_result = calc_R(analysis; filter=source_filter,
        method=:deterministic, rng_seed=70)
    @test source_result.region_ids == explicit_ids
    @test_throws ArgumentError calc_R(analysis; regimes=source -> !is_singular(source))

    update_constraints!(analysis,
        parameter_constraints(parameter_coordinates(model; groups=[:total => [:tE, :tS]])))
    @test isempty(analysis.cache)
    current = calc_R(analysis; filter=full_support, method=:deterministic, rng_seed=70)
    promoted = get_regimes(analysis; full_dim=true, source_singular=true)
    @test !isempty(promoted)
    @test all(rr -> get_idx(rr) in current.region_ids, promoted)
    @test current.region_ids == sort(get_idx.(get_regimes(analysis; full_dim=true)))
    fixed = calc_R(analysis; regimes=explicit_ids, method=:deterministic, rng_seed=70)
    @test fixed.region_ids == explicit_ids
    @test !any(rr -> get_idx(rr) in fixed.region_ids, promoted)
    @test calc_R(analysis; filter=source_filter,
        method=:deterministic, rng_seed=70).region_ids == explicit_ids
    @test all(result -> result.analysis_version == 2,
        Base.filter(result -> result isa RResult, collect(values(analysis.cache))))
end

@testset "Analysis Inputs Preserve Their Scientific Meaning" begin
    model = minimal_model()
    paths = SIMOPaths(model, :tS)
    error = try
        analyze_regimes(paths)
    catch caught
        caught
    end
    @test error isa ArgumentError
    @test occursin("calc_R(paths)", sprint(showerror, error))
    @test_throws ArgumentError analyze_regimes(parameter_coordinates(model))
    binding = first(get_binding_regimes(model))
    one_binding = analyze_regimes(binding)
    @test length(one_binding) == 1
    @test one_binding.coordinate_system === :qK
    @test first(one_binding).source === binding

    model = minimal_catalysis_model()
    analysis = analyze_regimes(model)
    catalysis = get_catalysis_network(model)
    by_data = analyze_regimes(catalysis)
    @test by_data.coordinate_system === :wKk
    @test get_idx.(by_data.source_regimes) == get_idx.(analysis.source_regimes)
    @test_throws ArgumentError analyze_regimes(catalysis; coordinates=:qK)

    source = first(analysis.source_regimes)
    @test only(analyze_regimes(source)).source === source
    @test calc_R(analysis; regimes=analysis[get_idx(source)],
        method=:deterministic, box=(-1,1)).region_ids == [get_idx(source)]
    binding = first(get_binding_regimes(model))
    @test_throws ArgumentError calc_R(analysis; regimes=binding, method=:deterministic)
    @test_throws ArgumentError analyze_regimes(first(get_steady_state_regimes(minimal_catalysis_model()));
        constraints=analysis.constraints)

    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0],
        q_picked=[:tE], k_sym=[:new_birth, :new_death])
    @test_throws ArgumentError analyze_regimes(catalysis)
    @test_throws ArgumentError analyze_regimes(source)
    @test analysis.coordinate_system === :wKk
    @test analysis.parameter_coordinates === analysis.constraints.parameter_coordinates
    @test occursin("stale", sprint(show, analysis))
    @test_throws ArgumentError calc_R(analysis)
    @test_throws ArgumentError get_regimes(analysis; full_dim=true)
    @test_throws ArgumentError collect(analysis)
end

@testset "Physical restrictions validate the saved parameter order" begin
    model = minimal_catalysis_model()
    n = length(wKk_symbol(model))
    identity = parameter_constraints(model)
    impossible = parameter_constraints(model; C=zeros(1, n), C0=[1], nullity=1)
    @test !impossible.compatible

    # The same owner and dimensions can describe different rate coordinates.
    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0],
        q_picked=[:tE], k_sym=[:k2, :k1])
    cells = get_steady_state_regimes(model)
    @test wKk_symbol(model)[end-1:end] == [:k2, :k1]
    @test identity.parameter_coordinates.original_symbols[end-1:end] == [:k1, :k2]
    for saved in (identity, impossible)
        @test_throws ArgumentError restrict_regime(first(cells), saved)
        @test_throws ArgumentError restrict_regimes(cells, saved)
    end
end
