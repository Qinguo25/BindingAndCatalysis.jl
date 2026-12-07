@testset "Catalysis Symbol Overrides" begin
    model = minimal_model()
    update_catalysis!(
        model;
        Γ=[1 -1; -1 1],
        Π=[1 0 0; 0 1 0],
        q_picked=[:tE, :tS],
        k_sym=[:β, :γ],
        w_sym=[:wtot],
    )

    @test string.(k_sym(model)) == ["β", "γ"]
    @test string.(w_sym(model)) == ["wtot"]
    @test string.(q_sym(model)) == ["tE", "tS"]
end
@testset "Catalysis Default Identity Pi From Picked Species" begin
    model = minimal_model()
    update_catalysis!(
        model; Γ=[1 -1; -1 1], x_picked=[:E, :S], q_picked=[:tE, :tS],
        k_sym=[:β, :γ]
    )

    @test Matrix(get_catalysis_network(model).Π) == [1 0 0; 0 1 0]
    @test q_symbol(model) == [:tE,:tS]
end

@testset "Reaction selection preserves binding totals and dimensions" begin
    model = minimal_catalysis_model()
    @test q_symbol(model) == [:tE,:tS]
    @test wKk_symbol(model) == [:tS,:K,:k1,:k2]
    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0;0 1 0], q_picked=[:tE],
        F=reshape([1,1],2,1), k_sym=[:κ])
    @test wKk_symbol(model) == [:tS,:K,:κ]
    cell = first(get_steady_state_regimes(model))
    @test size(get_C_C0_nullity_xk(cell)[1],2) == model.n + 1
    @test size(get_C_C0_nullity_wKk(cell)[1],2) == 3
end

@testset "Physical selection is the catalytic API" begin
    B = BindingAndCatalysis
    for old in (:BncRegime,:CatalysisRegime,:CatalysisData,:get_dynamic_regime,
        :matching_dynamic_regimes,:dynamic_regime_graph,:get_catalysis_regimes,
        :get_bnc_regimes_graph!,:q_cat_sym,:qcat_traj_cat,:simulate_adaptation)
        @test !isdefined(B,old)
    end
    args = (; N=zeros(Int,0,1), L=ones(Int,1,1), Γ=[1 -1], Π=reshape([0,1],2,1))
    @test_throws MethodError Bnc(; args..., qcat=[1])
    model = Bnc(; args...)
    @test_throws MethodError update_catalysis!(model; Γ=args.Γ, Π=args.Π, qcat=[1])
    cell = only(get_steady_state_regimes(model))
    @test cell isa B.AbstractRegime
    @test isempty(cell.w_perm) && cell.flux_pos == [1] && cell.flux_neg == [2]
    @test get_steady_state_regime(model,cell.idx) === cell
end
