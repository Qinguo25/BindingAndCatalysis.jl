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

# A+B ⇌ C, qA=A+C and qB=B+C. Of the three catalytic reactions,
# only B → A (2) and A → B (3) are active.
function _physical_exchange_model(qcat)
    return Bnc(; N=[1 1 -1], L=[1 0 1; 0 1 1], x_sym=[:A,:B,:C],
        q_sym=[:qA,:qB], K_sym=[:K], Γ=[-1 1 -1; 1 -1 1],
        Π=[1 0 0; 0 1 0; 1 0 0], v_sym=[:off,:ba,:ab], k_sym=[:ko,:kb,:ka],
        w_sym=[:total], active_fluxes=[2,3], qcat)
end

@testset "Physical steady-state regimes agree across dynamic charts" begin
    baseline = _physical_exchange_model(nothing)
    reference = get_bnc_regimes(baseline)
    @test sort([only(r.w_perm) for r in reference]) == [1,2,3]
    @test n_bnc_regimes(reference) == length(reference)
    for qcat in ([:qA], [:qB])
        model = _physical_exchange_model(qcat)
        cells = get_bnc_regimes(model)
        @test wKk_symbol(model) == [:total,:K,:kb,:ka]
        @test v_symbol(model) == [:ba,:ab]
        @test length(cells) == length(reference)
        for (cell, expected) in zip(cells, reference)
            @test cell.w_perm == expected.w_perm
            @test cell.flux_pos == expected.flux_pos == [2,3]
            @test cell.flux_neg == expected.flux_neg == [3,2]
            @test get_C_C0_nullity_xk(cell) == get_C_C0_nullity_xk(expected)
            @test get_C_C0_nullity_wKk(cell) == get_C_C0_nullity_wKk(expected)
            @test get_affine_wKk2x(cell) == get_affine_wKk2x(expected)
        end
    end
end

@testset "A dose into qA has one physical trajectory in every chart" begin
    # K=1 and ka=kb=1. Initially A=B=C=1, hence qA=qB=2.
    # A dose of one unit into qA raises w from 4 to 5. Thereafter
    # d(qA-qB)/dt = -2(A-B) = -2(qA-qB), with initial difference 1.
    dose_time = 0.5
    for (qcat, initial) in ((nothing, (; q0=[2.,2.], K=[1.])),
                            ([:qA], (; x0=ones(3))),
                            ([:qB], (; q0=[2.,2.], K=[1.])))
        trajectory = simulate_catalysis_trajectory(_physical_exchange_model(qcat);
            initial..., k=ones(2), tspan=(0.,1.), total_steps=[dose_time => [1.,0.]],
            saveat=[0.,0.25,0.75,1.], reltol=1e-8, abstol=1e-10)
        @test trajectory.diagnostics.successful && trajectory.diagnostics.reached_final_time
        at_dose = findall(==(dose_time), trajectory.t)
        @test length(at_dose) == 2
        @test trajectory.t[end] == 1.
        for (j, t) in enumerate(trajectory.t)
            after_dose = j >= last(at_dose)
            w = after_dose ? 5. : 4.
            difference = after_dose ? exp(-2(t-dose_time)) : 0.
            qa, qb = (w+difference)/2, (w-difference)/2
            # Positive binding root of (qA-C)(qB-C)=C.
            c = 2qa*qb / (w+1+sqrt(difference^2+2w+1))
            @test trajectory.q[:,j] ≈ [qa,qb] atol=3e-5
            @test trajectory.x[:,j] ≈ [qa-c,qb-c,c] atol=3e-5
        end
    end
end

@testset "A one-way active reaction integrates with an empty steady catalog" begin
    inputs = (; N=zeros(Int,0,2), L=Matrix{Int}(I,2,2), q_sym=[:qA,:qB],
        Γ=[-1 1;1 -1], Π=[1 0;0 1], k_sym=[:kab,:kba], w_sym=[:qT],
        active_fluxes=[1])
    times = [0.,0.25,0.5]
    expected_a = 2exp.(-times)
    for qcat in (nothing, [:qA])
        model = Bnc(; inputs..., qcat)
        @test isempty(get_bnc_regimes(model))
        @test wKk_symbol(model) == [:qT,:kab]
        trajectory = simulate_catalysis_trajectory(model; q0=[2.,3.], k=[1.],
            tspan=(0.,0.5), saveat=times)
        @test trajectory.diagnostics.successful && trajectory.t == times
        @test trajectory.x[1,:] ≈ expected_a rtol=2e-5
        @test trajectory.x[2,:] ≈ 5 .- expected_a rtol=2e-5
        if !isnothing(qcat)
            reduced = simulate_catalysis_trajectory(model; qcat0=[2.], w=[5.],
                K=Float64[], k=[1.], tspan=(0.,0.5), saveat=times)
            @test reduced.diagnostics.successful && reduced.t == times
            @test vec(reduced.qcat) ≈ expected_a rtol=2e-5
        end
    end
end

@testset "A borrowed physical binding model preserves its parent's catalog" begin
    model = _physical_exchange_model([:qA])
    original = physical_binding(model)
    cell = first(get_bnc_regimes(model))
    original_axis = wKk_symbol(model)
    inactive = (; Γ=[-1 1;1 -1], Π=[1 0 0;0 1 0], active_fluxes=Int[])
    @test_throws ArgumentError update_catalysis!(original; inactive...)
    @test first(get_bnc_regimes(model)) === cell
    @test wKk_symbol(model) == original_axis
    @test size(first(get_affine_wKk2x(cell)), 2) == length(original_axis)

    update_catalysis!(model; inactive..., qcat=Int[])
    @test wKk_symbol(model) == [:qA,:qB,:K]
    @test all(r -> isempty(r.flux_pos) && isempty(r.flux_neg), get_bnc_regimes(model))
    trajectory = simulate_catalysis_trajectory(model; qcat0=[], w=[2.,2.],
        K=[1.], k=Float64[], tspan=(0.,0.5), saveat=[0.,0.5])
    @test trajectory.diagnostics.successful && trajectory.t == [0.,0.5]
    @test size(trajectory.qcat) == size(trajectory.logqcat) == (0,2)
end
