@testset "Seed Analysis Publishes Per-Vertex Entries" begin
    model = minimal_model()
    find_all_regimes!(model)
    regimes = get_binding_regimes(model)

    idx = findfirst(eachindex(regimes)) do i
        _, pdef = BindingAndCatalysis._get_Nρ_key_and_perm_nullity(
            regimes[i].perm, model.n
        )
        return pdef == 0
    end
    @test !isnothing(idx)

    state = BindingAndCatalysis.SeedAnalysisState(length(regimes), 1)
    first_result = BindingAndCatalysis._ensure_seed_analysis!(
        state, idx, regimes, model.N
    )
    second_result = BindingAndCatalysis._ensure_seed_analysis!(
        state, idx, regimes, model.N
    )

    @test first_result[1] == BindingAndCatalysis._SEED_STATUS_REGULAR
    @test first_result[1:3] == second_result[1:3]
    @test !isnothing(first_result[4])
    @test !isnothing(second_result[4])
    @test first_result[4].deficiency == second_result[4].deficiency == 0
    @test first_result[4].kind == second_result[4].kind
    @test first_result[4].inv === second_result[4].inv
    @test !haskey(state.cache, first_result[3])
end

@testset "Nested Threaded Regime Propagation" begin
    if Threads.nthreads() > 1
        model = sparse_singular_model()
        @test begin
            find_all_regimes!(model)
            n_regimes(model) > 0
        end
    end
end

@testset "Physical regime cache survives dynamic chart initialization" begin
    model = minimal_catalysis_model()
    physical_cell = first(get_bnc_regimes(model))
    physical_cache = model.BncRegimes
    physical_diagnostics = bnc_regime_diagnostics(model)
    @test physical_diagnostics.initialized
    @test isnothing(model.BindRegimes)

    ensure_binding_regimes!(model)
    @test model.BncRegimes === physical_cache
    dynamic_cell = first(get_dynamic_regimes(model))
    @test model.BncRegimes === physical_cache
    @test bnc_regime_diagnostics(model) === physical_diagnostics
    @test dynamic_regime_diagnostics(model).initialized
    @test get_bnc_regime(model, get_idx(physical_cell)) === physical_cell
    @test get_dynamic_regime(model, get_idx(dynamic_cell)) === dynamic_cell
end

@testset "Concurrent Lazy Regime Cache Initialization" begin
    if Threads.nthreads() > 1
        n_tasks = 4

        binding_model = minimal_model()
        # Use byte-addressed Bool vectors: BitVector packs all four flags into
        # one word, so concurrent writes to distinct logical indices race.
        binding_ok = fill(false, n_tasks)
        Threads.@threads for i in 1:n_tasks
            ensure_binding_regimes!(binding_model)
            binding_ok[i] = n_bind_regimes(binding_model) > 0
        end
        @test all(binding_ok)

        graph_model = minimal_catalysis_model()
        graph_ok = fill(false, n_tasks)
        Threads.@threads for i in 1:n_tasks
            graph_ok[i] = !isnothing(get_catalysis_regimes_graph!(graph_model))
        end
        @test all(graph_ok)

        bnc_model = minimal_catalysis_model()
        bnc_ok = fill(false, n_tasks)
        Threads.@threads for i in 1:n_tasks
            ensure_bnc_regimes!(bnc_model)
            bnc_ok[i] = n_bnc_regimes(bnc_model) > 0
        end
        @test all(bnc_ok)
    end
end

@testset "Concurrent physical and dynamic regime catalogs" begin
    if Threads.nthreads() > 1
        # Both catalog builders enter through their public getters on a fresh model.
        model = minimal_catalysis_model()
        ready = Channel{Nothing}(2)
        start = Base.Event()
        function first_cell(get_catalog)
            put!(ready, nothing)
            wait(start)
            return first(get_catalog(model))
        end
        physical_task = Threads.@spawn first_cell(get_bnc_regimes)
        dynamic_task = Threads.@spawn first_cell(get_dynamic_regimes)
        take!(ready)
        take!(ready)
        notify(start)
        physical_cell, dynamic_cell = fetch(physical_task), fetch(dynamic_task)

        # Check the published caches before any getter can rebuild or reattach one.
        @test model.BncRegimes === physical_binding(model).BncRegimes
        @test bnc_regime_diagnostics(model).initialized
        @test dynamic_regime_diagnostics(model).initialized
        @test model.BncRegimes[get_idx(physical_cell)] === physical_cell
        @test get_catalysis_network(model).matched_regimes[get_idx(dynamic_cell)] === dynamic_cell
        @test get_bnc_regime(model, get_idx(physical_cell)) === physical_cell
        @test get_dynamic_regime(model, get_idx(dynamic_cell)) === dynamic_cell
    end
end
