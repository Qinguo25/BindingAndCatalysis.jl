@testset "Rejected Catalysis Updates Preserve The Binding Definition" begin
    model = Bnc(; N=[1 1 -1], x_sym=[:E, :S, :C], q_sym=[:qE, :qS], K_sym=[:K])
    before_L, before_q = copy(model.L), copy(model.q_sym)
    L_alias, q_alias = model.L, model.q_sym
    revision = model._definition_revision

    # q_picked used to reorder the model before the invalid F was rejected.
    @test_throws ArgumentError update_catalysis!(
        model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qS], F=ones(1, 1),
    )
    @test model.L === L_alias
    @test model.q_sym === q_alias
    @test model.L == before_L == L_alias
    @test all(isequal.(model.q_sym, before_q))
    @test all(isequal.(q_alias, before_q))
    @test model.catalysis === nothing
    @test model._definition_revision == revision
end

@testset "Rejected Catalysis Updates Preserve Catalogs Helpers And Analyses" begin
    model = Bnc(; N=[1 1 -1], x_sym=[:E, :S, :C], q_sym=[:qE, :qS], K_sym=[:K])
    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qE])
    match_regimes!(model)
    get_regimes_graph!(model)
    BindingAndCatalysis._integration_helper!(model)
    analysis = analyze_regimes(model; coordinates=:qK)
    estimate = calc_R(analysis; samples=256, rng_seed=39)
    sentinel = Ref(:retained)
    model._diagnostics[:update_sentinel] = sentinel
    before = (
        L=copy(model.L), q_sym=copy(model.q_sym), catalysis=model.catalysis,
        bind=model.BindRegimes, bnc=model.BncRegimes, graph=model.vertices_graph,
        affine=model._vertices_Nρ_inv_dict, affine_ready=model._regimes_affine_ready,
        integration=model.IntegrationHelper, L_helper=model._L_helper,
        direction=model.direction, revision=model._definition_revision,
        diagnostics=copy(model._diagnostics),
    )
    L_alias, q_alias, diagnostics_alias = model.L, model.q_sym, model._diagnostics

    # This error occurs inside conservation-basis repair, after the initial
    # reordering and invalidation. A one-dimensional w block gets two names.
    @test_throws DimensionMismatch update_catalysis!(
        model; Γ=[1 -1; -1 1], Π=[1 0 0; 0 1 0], q_picked=[:qS, :qE],
        w_sym=[:qW1, :qW2],
    )
    @test model.L === L_alias
    @test model.q_sym === q_alias
    @test model._diagnostics === diagnostics_alias
    @test model.L == before.L == L_alias
    @test all(isequal.(model.q_sym, before.q_sym))
    @test all(isequal.(q_alias, before.q_sym))
    @test model.catalysis === before.catalysis
    @test model.BindRegimes === before.bind
    @test model.BncRegimes === before.bnc
    @test model.vertices_graph === before.graph
    @test model._vertices_Nρ_inv_dict === before.affine
    @test model._regimes_affine_ready == before.affine_ready
    @test model.IntegrationHelper === before.integration
    @test model._L_helper === before.L_helper
    @test model.direction == before.direction
    @test model._definition_revision == before.revision
    @test isequal(model._diagnostics, before.diagnostics)
    @test model._diagnostics[:update_sentinel] === sentinel
    @test calc_R(analysis; samples=256, rng_seed=39) === estimate

    # A later valid update still commits the new definition and invalidates the
    # old analysis; rollback does not permanently disable updates.
    @test update_catalysis!(
        model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qS],
    ) === nothing
    @test string(first(model.q_sym)) == "qS"
    @test model.catalysis !== before.catalysis
    @test model._definition_revision > before.revision
    @test_throws ArgumentError calc_R(analysis; samples=256, rng_seed=39)
end
