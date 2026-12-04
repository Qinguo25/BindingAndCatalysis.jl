@testset "Selecting catalytic reactions changes the conserved totals" begin
    # A ⇌ B ⇌ C, with v = (kAB*A, kBA*B, kBC*B, kCB*C).
    Γ = [-1 1 0 0; 1 -1 -1 1; 0 0 1 -1]
    Π = [1 0 0; 0 1 0; 0 1 0; 0 0 1]
    fluxes = [:ab, :ba, :bc, :cb]
    rates = [:kAB, :kBA, :kBC, :kCB]
    model = Bnc(; N=zeros(Int, 0, 3), L=Matrix{Int}(I, 3, 3),
        q_sym=[:qA,:qB,:qC], Γ, Π, v_sym=fluxes, k_sym=rates, w_sym=[:total])
    @test get_catalysis_network(model).w_matrix == [1 1 1]
    x = [2.0, 0.0, -1.0]
    k = [-1.0, 1.0, 0.0, 1.0]  # v = (10,10,1,1).
    contains_xk(r, z) = condition_contains(get_C_C0_nullity_xk(r)..., z)
    r = only(filter(r -> contains_xk(r, [x;k]), get_bnc_regimes(model)))
    @test r.w_perm == [1]
    @test wKk_symbol(model) == [:total; rates]
    H, h = get_affine_wKk2x(r)
    @test H * [x[1];k] + Float64.(h) ≈ x

    update_catalysis!(model; Γ, Π, v_sym=fluxes, k_sym=rates,
        active_fluxes=[:ab,:ba], w_sym=[:qAB])
    @test model.L == Matrix{Int}(I,3,3) && q_symbol(model) == [:qA,:qB,:qC]
    @test wKk_symbol(model) == [:qAB,:qC,:kAB,:kBA]
    @test get_catalysis_network(model).w_matrix == [1 1 0; 0 0 1]
    @test Set(Tuple(r.w_perm) for r in get_bnc_regimes(model)) == Set([(1,3),(2,3)])

    # Keep only v3, v4. Both use one shared rate, and v3 has a tenfold offset.
    update_catalysis!(model; Γ, Π, v_sym=fluxes, k_sym=[:unused,:shared],
        F=[1 0; 1 0; 0 1; 0 1], F0=[0,0,1,0],
        active_fluxes=[3,4], w_sym=[:qBC])
    @test v_symbol(model) == [:bc,:cb] && k_symbol(model) == [:shared]
    @test get_catalysis_network(model).active_fluxes == [3,4]
    x = [2.0,0.0,1.0]  # 10*B = C at every value of the shared rate.
    r = only(filter(r -> contains_xk(r, [x;0.0]), get_bnc_regimes(model)))
    @test Set([r.flux_pos; r.flux_neg]) == Set([3,4])
    H, h = get_affine_wKk2x(r)
    by_name = Dict(:qA=>2.0, :qBC=>1.0, :shared=>3.0)
    @test H * [by_name[s] for s in wKk_symbol(model)] + Float64.(h) ≈ x

    update_catalysis!(model; Γ, Π, v_sym=fluxes, active_fluxes=[:ab])
    @test isempty(get_bnc_regimes(model))  # A has only outflow.
    update_catalysis!(model; Γ, Π, active_fluxes=Int[])
    @test wKk_symbol(model) == [:qA,:qB,:qC]
    r = only(get_bnc_regimes(model))
    @test isempty(r.flux_pos) && isempty(r.flux_neg)
    H, h = get_affine_wKk2x(r)
    @test H*x + Float64.(h) ≈ x
    @test isnothing(model.BindRegimes)
end

@testset "Dependent physical rows retain their tropical balances" begin
    Γ = [1 -1 1 0; -1 1 0 -1; 0 0 -1 1]
    model = Bnc(; N=zeros(Int,0,3), L=Matrix{Int}(I,3,3), Γ, Π=zeros(Int,4,3))
    regimes = get_bnc_regimes(model)
    accepts(k) = any(r -> condition_contains(get_C_C0_nullity_xk(r)...,
        [2.0,0.0,-1.0,log10.(k)...]), regimes)
    @test accepts([10,10,1,1])
    @test !accepts([10,10,1,2])  # Only the third row detects v3 ≠ v4.

    # Each total has inflow and outflow, but their derivatives sum to 2v3 > 0.
    impossible = Bnc(; N=zeros(Int,0,2), L=Matrix{Int}(I,2,2),
        Γ=[1 -1 1; -1 1 1], Π=zeros(Int,3,2))
    @test isempty(get_bnc_regimes(impossible))
end

@testset "Steady-state dominance ignores the dynamic total chart" begin
    # qA=A+C and qB=B+C. Only w=qA+qB=A+B+2C gets a dominance choice.
    model = Bnc(; N=[1 1 -1], L=[1 0 1;0 1 1], q_sym=[:qA,:qB], K_sym=[:K],
        Γ=[1 -1;-1 1], Π=zeros(Int,2,3), k_sym=[:kp,:km], w_sym=[:total])
    regimes = get_bnc_regimes(model)
    @test length(regimes) == 3 && isnothing(model.BindRegimes)
    r = only(filter(r -> r.w_perm == [3], regimes))
    # Swapping A and B crosses both q dominance boundaries, within this one cell.
    for x in ([1.0,0.25,0.75], [0.25,1.0,0.75])
        @test condition_contains(get_C_C0_nullity_xk(r)..., [log10.(x);0;0])
    end
    @test is_singular(r)
    @test_throws ArgumentError get_affine_wKk2x(r)
    reduced = get_C_C0_nullity_wKk(r)
    # w≈2C, K=AB/C and kp=km. A and B are underdetermined.
    p = log10.([1.5,1/3,1,1])
    @test condition_contains(reduced..., p)
    p[end] = 1
    @test !condition_contains(reduced..., p)
end
