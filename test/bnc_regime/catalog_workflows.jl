@testset "All matching branches in log(w,K,k)" begin
    balance(p; chart=nothing) = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1),
        Γ=[1 1 -1], Π=reshape([0,p,1],3,1), F=reshape([0,0,1],3,1),
        k_sym=[:k], qcat=chart)
    fold = balance(2)
    cells = get_steady_state_regimes(fold)
    @test length(cells) == 2 && cells == get_bnc_regimes(fold)
    @test get_steady_state_regime(fold, last(cells).idx) === last(cells)
    for point in ([1//2], [0])
        @test matching_steady_state_regimes(fold; logwKk=point) == cells
    end
    # Below the fold there is no physical branch, even a rational point
    # arbitrarily close to the wall. An explicit tolerance relaxes the test.
    @test isempty(matching_steady_state_regimes(fold; logwKk=[-1//10^10]))
    @test matching_steady_state_regimes(fold; logwKk=[-1//10^10], tol=1e-8) == cells
    @test assign_bnc_regime_wKk(fold, [0.5]) == first(cells).idx
    @test_throws MethodError matching_steady_state_regimes(fold, [0.5])

    # max(1,x)=k*x has one regular branch and one branch confined to log(k)=0.
    collapsed = balance(1; chart=[1])
    for (catalog, match) in ((get_steady_state_regimes, matching_steady_state_regimes),
                              (get_dynamic_regimes, matching_dynamic_regimes))
        all = catalog(collapsed)
        @test length(all) == 2
        @test match(collapsed; logwKk=[0]) == all
        regular = match(collapsed; logwKk=[0.5])
        @test length(regular) == 1 && match(collapsed; logwKk=[0], max_nullity=0) == regular
        @test isempty(match(collapsed; logwKk=[-0.5]))
        @test_throws DimensionMismatch match(collapsed; logwKk=[1,2])
        @test_throws ArgumentError match(collapsed; logwKk=[NaN])
        @test_throws ArgumentError match(collapsed; logwKk=[0], tol=-1)
    end
    @test_throws MethodError matching_dynamic_regimes(collapsed, [0])
    @test calc_R(fold; regimes=1, box=(-1,1), method=:deterministic).R ≈ 1/2

    # Without free parameters Julia's plain [] is the unique query point.
    for (gamma, count) in (([1 -1], 1), ([1 1], 0))
        fixed = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1), Γ=gamma,
            Π=reshape([0,1],2,1), F=zeros(Int,2,0), qcat=[1])
        physical = matching_steady_state_regimes(fixed; logwKk=[])
        dynamic = matching_dynamic_regimes(fixed; logwKk=[])
        @test physical isa Vector{SteadyStateRegime} && length(physical) == count
        @test dynamic isa Vector{BindingAndCatalysis.BncRegime} && length(dynamic) == count
    end
end

@testset "Coverage uses the selected catalog's numbering" begin
    model = minimal_catalysis_model()
    physical = get_steady_state_regime(model, 1)
    dynamic = get_dynamic_regime(model, 1)
    # Throughout this box C>E, S>C. Physical ID 1 only needs S>C, while
    # dynamic ID 1 additionally requires E>C. The matching dynamic ID is 3.
    center = [1.,0.,3.,0.]
    options = (; box=(center.-0.05,center.+0.05), method=:deterministic)
    @test matching_steady_state_regimes(model; logwKk=center) == [physical]
    d = only(matching_dynamic_regimes(model; logwKk=center))
    @test get_idx(d) == 3
    @test get_dynamic_regime_index(model, get_binding_perm(d), get_catalysis_perm(d)) == get_idx(d)
    @test get_dynamic_regime(model, get_binding_regime(d), get_catalysis_regime(d)) === d
    @test_throws BoundsError get_dynamic_regime_index(model, n_bind_regimes(model) + 1, 1)
    @test n_bnc_regimes(get_dynamic_regimes(model); add_filter=r -> false) == 0
    @test get_neighbor_graph_wKk(dynamic_regime_graph(model)) ==
        get_neighbor_graph_wKk(get_bnc_regimes_graph!(model))
    @test calc_R(model; options...).region_ids == get_idx.(get_steady_state_regimes(model))
    @test calc_R(model; regimes=1, catalog=:steady_state, options...).R == 1
    @test calc_R(model; regimes=[1], catalog=:dynamic, options...).R == 0
    @test calc_R(model; regimes=physical, options...).R == calc_R(physical; options...).R == 1
    @test calc_R(model; regimes=[dynamic], options...).R == calc_R(dynamic; options...).R == 0
    @test calc_R(model; regimes=Int[], options...).R == 0
    @test calc_R(model; regimes=BindingAndCatalysis.BncRegime[], options...).R == 0
    for selector in (1, [1], (1, physical))
        @test_throws ArgumentError calc_R(model; regimes=selector, options...)
    end
    @test_throws ArgumentError calc_R(model; coordinates=:wKk, regimes=[1], options...)
    @test_throws ArgumentError calc_R(model; regimes=dynamic, catalog=:steady_state, options...)
    @test_throws ArgumentError calc_R(model; regimes=physical, catalog=:dynamic, options...)
    @test_throws ArgumentError calc_R(model; regimes=(dynamic,physical), options...)
    @test_throws ArgumentError calc_R(model; catalog=:typo, options...)

    binding = get_binding_regime(model,1)
    measured = calc_R(model; regimes=[binding], box=(-1,1), method=:deterministic)
    @test measured.coordinates.original_symbols == qK_symbol(model)
    @test calc_R(model; regimes=[1], coordinates=:qK, box=(-1,1), method=:deterministic).R == measured.R
    @test_throws ArgumentError calc_R(model; regimes=[1], coordinates=:qK, catalog=:dynamic, options...)

    previous_binding, previous_flux = get_binding_regime(d), get_catalysis_regime(d)
    foreign = minimal_catalysis_model()
    @test_throws ArgumentError get_dynamic_regime_index(model, get_binding_regime(foreign, 1), 1)
    @test_throws ArgumentError get_dynamic_regime_index(model, 1, get_catalysis_regime(foreign, 1))
    update_catalysis!(model; Γ=[1 -1;-1 1], Π=[1 0 0;0 1 0], qcat=[:tS])
    @test_throws ArgumentError get_dynamic_regime_index(model, previous_binding, 1)
    @test_throws ArgumentError get_dynamic_regime_index(model, 1, previous_flux)
    for old in (previous_binding, previous_flux, d)
        @test_throws ArgumentError calc_R(old; regimes=[1], box=(-1,1), method=:deterministic)
    end
end

@testset "Physical labels name original flux columns and total rows" begin
    B = BindingAndCatalysis
    model = Bnc(; N=[1 1 -1], L=[1 0 1;0 1 1], x_sym=[:A,:B,:C], q_sym=[:qA,:qB],
        Γ=[-1 2 -3;1 -2 3], Π=[1 0 0;0 1 0;1 0 0], v_sym=[:skip,:gain,:loss],
        k_sym=[:ks,:kg,:kl], active_fluxes=[2,3], w_sym=[:T])
    cell = only(r for r in get_steady_state_regimes(model) if r.w_perm == [3])
    labels = dominance_labels(cell)
    @test labels.regime_index == cell.idx
    w = only(labels.w)
    @test (Symbol(w.target), Symbol(w.source), w.source_index, w.coefficient) == (:T,:C,3,2)
    @test iszero(B.Symbolics.simplify(w.expression - 2w.source))
    for (entries, names, ids, weights) in ((labels.f_plus, [:gain,:loss], [2,3], [2,3]),
                                           (labels.f_minus, [:loss,:gain], [3,2], [3,2]))
        @test Symbol.(getproperty.(entries,:source)) == names
        @test getproperty.(entries,:source_index) == ids
        @test getproperty.(entries,:coefficient) == weights
        @test getproperty.(entries,:balance_row) == [1,2]
        @test Symbol.(getproperty.(entries,:balance_total)) == [:qA,:qB]
    end
    for canonical in (false,true), log_space in (false,true)
        conditions = get_C_C0_nullity_wKk(cell; remove_h_redundancy=canonical)
        expected = show_condition_poly(conditions...; syms=wKk_sym(cell.network), log_space)
        actual = show_condition_wKk(cell; remove_h_redundancy=canonical, log_space)
        @test !isempty(actual) && isequal(actual, expected)
    end

    # max(1,2x)=kx has a singular branch at k=2. Evaluate the displayed
    # parameter equality on and off the branch.
    weighted = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1), Γ=[1 2 -1],
        Π=reshape([0,1,1],3,1), F=reshape([0,0,1],3,1), k_sym=[:k])
    singular = only(filter(is_singular, get_steady_state_regimes(weighted)))
    eq = only(show_condition_wKk(singular; remove_h_redundancy=true))
    k = only(wKk_sym(singular.network))
    residual(v) = B.Symbolics.substitute(B.Num(eq.lhs - eq.rhs), Dict(k => v))
    @test iszero(residual(2)) && !iszero(residual(1))

    # The saved regime still describes the original qA,qB rows when the
    # owner switches to a chart whose first total is qB and renames the rates.
    conditions = show_condition_wKk(cell)
    update_catalysis!(model; Γ=[1 -1;-1 1], Π=[1 0 0;0 1 0], qcat=[:qB],
        w_sym=[:newT], v_sym=[:newGain,:newLoss], k_sym=[:newKg,:newKl])
    @test isequal(dominance_labels(cell), labels)
    @test isequal(show_condition_wKk(cell), conditions)
end
