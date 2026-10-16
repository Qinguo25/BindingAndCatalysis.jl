@testset "Legacy And Numeric API Smoke" begin
    model = minimal_model()
    find_all_vertices!(model)

    @test n_vertices(model) == n_regimes(model)
    @test get_vertices_perm_dict(model) == get_bind_regimes_dict(model)
    @test get_vertices(model) == get_regimes(model)
    @test get_vertex(model, 1) === get_regime(model, 1)
    @test get_vertices_graph!(model) === get_regimes_graph!(model)
    @test get_vertices_neighbor_mat(model) == get_regimes_neighbor_mat(model)

    inner = get_one_inner_point(model, 2)
    @test assign_vertex(
        model, inner; input_logspace=true, asymptotic_only=false, return_idx=true
    ) == 2
    @test assign_vertex_qK(
        model, inner; input_logspace=true, asymptotic_only=false, return_idx=true
    ) == 2
    @test assign_vertex_x(
        model,
        qK2x(model, inner; input_logspace=true, output_logspace=true);
        input_logspace=true,
        return_idx=true,
    ) == 2

    jac_qK_x = ∂logqK_∂logx(model; qK=inner, input_logspace=true)
    jac_x_qK = ∂logx_∂logqK(model; qK=inner, input_logspace=true)
    @test logder_qK_x(model; qK=inner, input_logspace=true) == jac_qK_x
    @test logder_x_qK(model; qK=inner, input_logspace=true) ≈ jac_x_qK

    @test locate_sym_x(model, :E) == 1
    @test locate_sym_qK(model, :K) == 3
    @test size(N_generator(2, 4)) == (2, 4)
    @test size(L_generator(2, 4)) == (2, 4)
    @test length(randomize(model, 2)) == 2
    @test_nowarn pythonprint([1, 2, 3])

    @test get_nullities(model) == get_nullity.(get_regimes(model))
    @test length(get_neighbors(model, 1)) == 2
    @test get_function(get_regime(model, 1))(
        inner; input_logspace=true, output_logspace=true
    ) isa AbstractVector
    singular_idx = only(filter(i -> get_nullity(model, i) > 0, get_indices(model)))
    get_regime(model, singular_idx).volume = nothing
    @test summary_vertex(model, singular_idx) === nothing
    @test get_regime(model, singular_idx).volume === nothing
end

@testset "Legacy R Migration" begin
    identity_model = minimal_model()
    selected_sources = get_binding_regimes(identity_model)[[3, 1]]
    selected_result = get_volumes(selected_sources; method=:integration)
    @test selected_result.region_ids == sort(get_idx.(selected_sources))
    @test selected_result.coordinates.reduced_symbols == qK_symbol(identity_model)
    @test selected_result.R ≈ calc_R(selected_sources; method=:integration).R
    foreign_source = first(get_binding_regimes(minimal_model()))
    @test_throws ArgumentError get_volume(identity_model, foreign_source; method=:integration)
    @test_throws ArgumentError get_volumes(identity_model, [foreign_source]; method=:integration)
    halfline = get_polyhedron([1.0;;], [0.0])
    result = calc_volume(halfline; method=:integration)
    @test result isa RResult
    @test result.R ≈ 0.5
    @test result.per_region[1].R ≈ 0.5

    # Legacy entry points follow the formal default when method is omitted.
    default_estimate = calc_volume(halfline; samples=128, rng_seed=7)
    @test default_estimate.config.method === :monte_carlo
    @test default_estimate.config.samples == 128
    @test default_estimate.status === :estimated
    @test default_estimate.R == calc_R(halfline; samples=128, rng_seed=7).R

    # The former :auto spelling keeps its integration meaning explicitly.
    old_auto = calc_R(halfline; method=:auto)
    @test old_auto.config.method === :integration
    @test old_auto.R ≈ 0.5
    legacy_auto = calc_volume(halfline; method=:auto)
    @test legacy_auto.config.method === :integration
    @test legacy_auto.R == old_auto.R
    @test BindingAndCatalysis._legacy_R_method(:monte_carlo) === :monte_carlo
    @test BindingAndCatalysis._legacy_R_method(:deterministic) === :deterministic
    @test BindingAndCatalysis._legacy_R_method(:qmc) === :qmc

    overlap = calc_volume([halfline, halfline]; method=:integration)
    @test overlap.R ≈ 0.5
    @test sum(value.R for value in values(overlap.per_region)) ≈ 1.0
    @test_throws ArgumentError calc_volume([halfline, halfline]; method=:integration, contain_overlap=false)
    @test_throws ArgumentError calc_volume(halfline; method=:integration, asymptotic=false)
    @test_throws ArgumentError calc_volume([1.0;;], [1.0]; method=:integration)
    @test_throws ArgumentError calc_volume(halfline; draws=1000)
    @test_throws ArgumentError calc_volume(halfline; batch_size=1000)
    @test_throws ArgumentError calc_volume(halfline; order=[1])
    @test_throws ArgumentError calc_volume(halfline; method=:integration, rebase_mat=[1.0;;])
    @test_throws ArgumentError BindingAndCatalysis.Volume(0.5, 0.01).var

    finite = calc_volume([1.0;;], [1.0]; method=:integration, sampler=:uniform_box,
        log_lower=-2, log_upper=2)
    @test finite.R ≈ 0.75

    model = minimal_model()
    find_all_regimes!(model)
    @test ParameterChart === ParameterCoordinates
    @test parameter_chart(model).F == parameter_coordinates(model).F
    analysis = analyze_regimes(model)
    @test R_index(analysis; method=:integration, regimes=1).R ≈ calc_R(analysis; method=:integration, regimes=1).R

    regime = get_regime(model, 1)
    old_cache = BindingAndCatalysis.Volume(0.987, 0.012)
    regime.volume = old_cache
    @test get_volume(regime; method=:integration).R ≈ calc_R(regime; method=:integration).R
    @test regime.volume === old_cache
    @test get_volumes(model, [1]; method=:integration).region_ids == [1]

    paths = SIMOPaths(model, 1)
    @test summary(paths) === nothing
    @test !any(paths.path_volume_is_calc)
    path_result = get_volume(paths, 1; method=:integration)
    @test path_result isa RResult
    @test path_result.region_ids == [1]
    @test !any(paths.path_volume_is_calc)

    io = IOBuffer()
    BindingAndCatalysis.print_path([1, 2]; id=1,
        estimate=REstimate(0.5, 1e-6, :ok, :absolute_bound), io)
    output = String(take!(io))
    @test occursin("R: 0.5", output)
    @test occursin("error:", output)
    @test !occursin("Volume", output)
    @test_throws ArgumentError BindingAndCatalysis.print_path([1, 2]; volume=old_cache)
end
