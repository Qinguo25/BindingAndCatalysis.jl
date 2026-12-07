@testset "Compressed reaction rows preserve original totals" begin
    # For compressed Γ the row labels, binding indices and chosen order differ.
    model = sparse_singular_model()
    original_q, original_L = q_symbol(model), copy(model.L)
    update_catalysis!(model; Γ=[1 -1 0; -1 1 0; 0 1 -1],
        Π=Matrix{Int}(I, 3, 6), q_picked=[3, 1, 2], w_sym=[:qTotal])
    @test q_symbol(model) == original_q
    @test model.L == original_L
    @test w_symbol(model) == [:qTotal, original_q[4]]
    # The zero row carries q[4] unchanged, exactly as the compressed input did.
    full = sparse_singular_model()
    original_symbols = copy(q_sym(full))
    full_Γ = [-1 1 0; 0 1 -1; 1 -1 0; 0 0 0]
    update_catalysis!(full; Γ=full_Γ, Π=Matrix{Int}(I, 3, 6),
        w_sym=[:qTotal])
    @test full.L == model.L && q_symbol(full) == q_symbol(model)
    original_dynamics = show_catalysis_dynamics(full)
    @test all(isequal.(original_dynamics, show_catalysis_dynamics(model)))
    sym = BindingAndCatalysis.Symbolics
    dt = sym.Differential(sym.variable(:t))
    @test length(original_dynamics) == length(original_symbols)
    @test all(isequal.(getproperty.(original_dynamics,:lhs), dt.(original_symbols)))
    @test iszero(BindingAndCatalysis.Num(original_dynamics[4].rhs))
    @test get_catalysis_network(full).Γ == get_catalysis_network(model).Γ == full_Γ
end

@testset "Rejected Catalysis Updates Preserve The Binding Definition" begin
    model = Bnc(; N=[1 1 -1], x_sym=[:E, :S, :C], q_sym=[:qE, :qS], K_sym=[:K])
    before_L, before_q = copy(model.L), copy(model.q_sym)
    L_alias, q_alias = model.L, model.q_sym
    revision = model._definition_revision

    # q_picked used to reorder the model before the invalid F was rejected.
    @test_throws ArgumentError update_catalysis!(
        model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:qS], F=ones(1, 1),
    )
    args = (; Γ=[1 -1], q_picked=[:qS])
    @test_throws DimensionMismatch update_catalysis!(model; args..., Π=[1 0;0 1], x_picked=[:E])
    for picked in ([:E,:E], [1,model.n+1])
        @test_throws ArgumentError update_catalysis!(model; args..., Π=[1 0;0 1], x_picked=picked)
    end
    @test_throws ArgumentError get_catalysis_network(model)
    @test model.L === L_alias
    @test model.q_sym === q_alias
    @test model.L == before_L == L_alias
    @test all(isequal.(model.q_sym, before_q))
    @test all(isequal.(q_alias, before_q))
    @test model.catalysis === nothing
    @test model._definition_revision == revision
end

@testset "Active reaction replacement has independent cache lifetimes" begin
    model = minimal_catalysis_model()
    props = (; Γ=[1 -1], Π=[1 0 0;0 1 0], q_picked=[:tE])
    physical = first(get_steady_state_regimes(model))
    binding = first(get_binding_regimes(model))
    graph = get_regimes_graph!(model)
    helper = BindingAndCatalysis._integration_helper!(model)
    analysis = analyze_regimes(model; coordinates=:wKk)
    options = (; samples=256, rng_seed=39)
    estimate = calc_R(analysis; options...)
    old = get_catalysis_network(model)
    @test get_bnc_regimes(old) == get_steady_state_regimes(model)
    for invalid in ((; active_fluxes=[1,1]), (; q_picked=[:tE,:tE]))
        @test_throws ArgumentError update_catalysis!(model; props..., invalid...)
        @test get_catalysis_network(model) === old
        @test get_steady_state_regime(model,physical.idx) === physical
        @test get_binding_regime(model,binding.idx) === binding
        @test get_regimes_graph!(model) === graph
        @test BindingAndCatalysis._integration_helper!(model) === helper
        @test calc_R(analysis; options...) === estimate
    end
    update_catalysis!(model; props..., active_fluxes=Int[])
    @test get_catalysis_network(model) !== old
    @test_throws ArgumentError get_bnc_regimes(old)
    @test q_symbol(model) == [:tE,:tS]
    @test w_symbol(model) == q_symbol(model)
    @test get_binding_regime(model,binding.idx) === binding
    @test get_regimes_graph!(model) === graph
    @test BindingAndCatalysis._integration_helper!(model) === helper
    @test_throws ArgumentError calc_R(analysis; options...)
end
