@testset "Explicit catalytic totals preserve flux signs and user order" begin
    # Full Γ uses the original q order. The second row has the opposite flux.
    model = Bnc(; N=[1 1 -1], L=[1 0 1; 0 1 1], q_sym=[:qE, :qS],
        Γ=[1 -1; -1 1], Π=[1 0 0; 0 1 0], qcat=[:qS], w_sym=[:qTotal])
    @test q_symbol(model) == [:qS, :qTotal]
    @test Matrix(model.L) == [0 1 1; 1 1 2]
    @test Matrix(get_catalysis_network(model).S) == [-1 1]

    # For compressed Γ the row labels, binding indices and chosen order differ.
    model = sparse_singular_model()
    original_q, original_L = q_symbol(model), copy(model.L)
    update_catalysis!(model; Γ=[1 -1 0; -1 1 0; 0 1 -1],
        Π=Matrix{Int}(I, 3, 6), q_picked=[3, 1, 2], qcat=[2, 1], w_sym=[:qTotal])
    @test q_cat_symbol(model) == original_q[[2, 1]]
    @test w_symbol(model) == [:qTotal, original_q[4]]
    @test model.L == vcat(original_L[[2, 1], :],
        original_L[[3], :] + original_L[[1], :], original_L[[4], :])
    @test Matrix(get_catalysis_network(model).S) == [0 1 -1; -1 1 0]

    # The zero row carries q[4] unchanged, exactly as the compressed input did.
    full = sparse_singular_model()
    original_symbols = copy(q_sym(full))
    full_Γ = [-1 1 0; 0 1 -1; 1 -1 0; 0 0 0]
    update_catalysis!(full; Γ=full_Γ, Π=Matrix{Int}(I, 3, 6),
        qcat=[2, 1], w_sym=[:qTotal])
    @test full.L == model.L && q_symbol(full) == q_symbol(model)
    original_dynamics = show_catalysis_dynamics(full; reduced=false)
    @test all(isequal.(original_dynamics, show_catalysis_dynamics(model; reduced=false)))
    @test all(isequal.(getproperty.(original_dynamics, :lhs),
        BindingAndCatalysis._d_dt(original_symbols[[2, 1, 3, 4]])))
    @test iszero(BindingAndCatalysis.Num(original_dynamics[4].rhs))
end

@testset "Catalytic totals must select a basis of labeled Γ rows" begin
    model = sparse_singular_model()
    before = (copy(model.L), q_symbol(model), model._definition_revision)
    Γ = [1 -1 0; -1 1 0; 0 1 -1]
    Π = Matrix{Int}(I, 3, 6)
    q_picked = [1, 2, 3]
    @test_throws ArgumentError update_catalysis!(model; qcat=[1, 3])
    @test_throws ArgumentError update_catalysis!(model; Γ, Π, qcat=[1, 3])
    @test_throws ArgumentError update_catalysis!(model; Γ, Π, q_picked=[1, 1, 3], qcat=[1, 3])
    @test_throws ArgumentError update_catalysis!(model; Γ=vcat(Γ, [0 0 0]), Π, qcat=[1, 4])
    @test_throws DimensionMismatch update_catalysis!(model; Γ, Π, q_picked, qcat=[1, 3], w_sym=[])
    # Rows 1 and 2 are dependent. Row 4 is a binding total outside Γ.
    for qcat in ([1], [1, 1], [1, 2], [1, 4], [1, 5], [:unknown, :other])
        @test_throws ArgumentError update_catalysis!(model; Γ, Π, q_picked, qcat)
    end
    @test (model.L, q_symbol(model), model._definition_revision) == before
    @test model.catalysis === nothing
end

@testset "Rejected Catalysis Updates Preserve The Binding Definition" begin
    model = Bnc(; N=[1 1 -1], x_sym=[:E, :S, :C], q_sym=[:qE, :qS], K_sym=[:K])
    before_L, before_q = copy(model.L), copy(model.q_sym)
    L_alias, q_alias = model.L, model.q_sym
    revision = model._definition_revision

    # q_picked used to reorder the model before the invalid F was rejected.
    @test_throws ArgumentError update_catalysis!(
        model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qS], qcat=[:qS], F=ones(1, 1),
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
    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qE], qcat=[:qE])
    match_regimes!(model)
    dynamic = first(get_dynamic_regimes(model))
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

    # The physical conservation law is valid, but the requested dynamic
    # totals have dependent Γ rows. Neither catalog may change on rejection.
    @test_throws ArgumentError update_catalysis!(
        model; Γ=[1 2; -1 -2], Π=[1 0 0; 0 1 0], q_picked=[:qS, :qE],
        qcat=[:qS, :qE], w_sym=[:qW],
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
    @test get_dynamic_regime(model, get_idx(dynamic)) === dynamic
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
        model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qS], qcat=[:qS],
    ) === nothing
    @test string(first(model.q_sym)) == "qS"
    @test model.catalysis !== before.catalysis
    @test model._definition_revision > before.revision
    @test_throws ArgumentError calc_R(analysis; samples=256, rng_seed=39)
end
