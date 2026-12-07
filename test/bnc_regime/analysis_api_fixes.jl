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
    @test occursin("projected parameter space", sprint(showerror, error))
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
