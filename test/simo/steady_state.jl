@testset "A SIMO path stays connected across a fold" begin
    # max(1,x²)=kx has two regular rays for k >= 1, meeting at x=k=1.
    inputs = [3]
    model = _scalar_flux_balance([1,1,-1], [0,2,1], reshape([0,0,1], :, 1);
        x_sym=[:X], k_sym=[:k], v_sym=[:supply,:growth,:loss])
    slice = steady_state_simo(model; input=:k, logwKk=inputs)
    @test slice.input_symbol == :k && slice.input_index == 1
    @test slice.x_symbols == [:X] && slice.v_symbols == [:supply,:growth,:loss]
    @test slice.active_fluxes == [1,2,3]
    @test length(slice.segments) == length(slice.monotone_parts) == 2
    @test all(s -> s.interval == (0,Inf), slice.segments)
    @test isempty(slice.degeneracies)
    path, fold = only(slice.paths), only(slice.folds)
    @test Set(path.directions) == Set([-1,1])
    @test !path.closed && fold.input == 0 && fold.path_id == path.id
    @test Set(fold.regimes) == Set(path.regime_ids) == Set(s.regime_id for s in slice.segments)
    @test Set(fold.monotone_part_ids) == Set(p.id for p in slice.monotone_parts)

    z = log10(3)
    result = steady_state_simo_responses(slice, z)
    @test isempty(result.degeneracies)
    low, high = sort(result.responses; by=r -> only(r.logx))
    @test 10.0^only(low.logx) ≈ 1/3 && 10.0^only(high.logx) ≈ 3
    @test Float64.(low.logv) ≈ [0,-2z,0] && Float64.(high.logv) ≈ [0,2z,2z]
    @test low.path_ids == high.path_ids == [path.id]
    @test only(low.monotone_part_ids) != only(high.monotone_part_ids)
    joint = only(steady_state_simo_responses(slice, 0).responses)
    @test all(iszero, joint.logx) && all(iszero, joint.logv)
    @test joint.path_ids == [path.id] && Set(joint.monotone_part_ids) == Set(fold.monotone_part_ids)
    @test Set(joint.regime_ids) == Set(fold.regimes)
    @test isempty(steady_state_simo_responses(slice, -1).responses)

    # Inputs, labels and coefficients are snapshots of the chosen reactions.
    inputs[1] = 9
    update_catalysis!(model; Γ=[1 -1], Π=reshape([0,1],2,1))
    @test only(slice.logwKk) == 3
    @test length(steady_state_simo_responses(slice,z).responses) == 2
end

@testset "Three distinct responses share a twice-folded path" begin
    # k = max(x,x³/100) / max(1,x²) changes direction at x=1 and x=10.
    model = _scalar_flux_balance([1,1,-1,-1], [1,3,0,2], reshape([0,0,1,1], :, 1);
        F0=[0,-2,0,0])
    slice = steady_state_simo(model; input=1, logwKk=[0])
    path = only(slice.paths)
    @test length(slice.monotone_parts) == 3
    @test all(part -> part.path_id == path.id, slice.monotone_parts)
    @test sort([f.input for f in slice.folds]) == [-1,0]
    @test all(f -> f.path_id == path.id, slice.folds)

    result = steady_state_simo_responses(slice, -1//2)
    @test isempty(result.degeneracies)
    @test sort([only(r.logx) for r in result.responses]) == [-1//2,1//2,3//2]
    @test all(r -> r.path_ids == [path.id], result.responses)
    @test Set(only(r.monotone_part_ids) for r in result.responses) ==
        Set(p.id for p in slice.monotone_parts)
end

@testset "Crossings and distinct projected endpoints in catalytic SIMO" begin
    # max(1,x²)=kx³ is a single monotone path switching winners at k=1.
    through = _scalar_flux_balance([1,1,-1], [0,2,3], reshape([0,0,1], :, 1))
    slice = steady_state_simo(through; input=1, logwKk=[0])
    path, part = only(slice.paths), only(slice.monotone_parts)
    left, right = part.regime_ids
    by_id = Dict(s.regime_id => s for s in slice.segments)
    @test path.regime_ids == part.regime_ids || reverse(path.regime_ids) == part.regime_ids
    @test by_id[left].interval == (-Inf,0) && by_id[right].interval == (0,Inf)
    @test isempty(slice.folds) && isempty(slice.degeneracies)
    wall = only(steady_state_simo_responses(slice,0).responses)
    @test wall.path_ids == [part.path_id] == [path.id] && wall.monotone_part_ids == [part.id]
    @test Set(wall.regime_ids) == Set(path.regime_ids)
    @test only(only(steady_state_simo_responses(slice,3).responses).logx) == -1

    # Constant log-flux offsets preserve rational endpoints even when they round
    # to the same Float64.  log(k)=max(1,h+log(x),2log(x)-1) has a collapsed
    # constant branch followed by regular affine pieces.
    h = big(1)//big(2)^60
    model = _scalar_flux_balance([1,1,1,-1], [0,1,2,0], reshape([0,0,0,1], :, 1);
        F0=[1,h, -1,0])
    thin = steady_state_simo(model; input=1, logwKk=[0])
    middle = only(s for s in thin.segments if all(isfinite,s.interval))
    @test middle.interval == (1,1+2h)
    @test Float64(first(middle.interval)) == Float64(last(middle.interval))
    @test only(only(steady_state_simo_responses(thin,1+h).responses).logx) == 1

    # Stoichiometric weight 4 places the fold of max(1,4x²)=kx at k=2.
    weighted = _scalar_flux_balance([1,4,-1], [0,2,1], reshape([0,0,1], :, 1))
    logtwo = exact_log10(2)
    weighted_slice = steady_state_simo(weighted; input=1, logwKk=[logtwo])
    same = only(steady_state_simo_responses(weighted_slice,logtwo).responses)
    @test length(same.monotone_part_ids) == 2
    @test exp10(Float64(only(same.logx))) ≈ 0.5
end

@testset "Parameter overlap, wall overlap and a collapsed state fiber" begin
    # max(b,b*x²)=a*b*x.  At a>1, varying the common rate b sweeps
    # two disjoint lines. The native cells do have a wall, at a=1.
    model = _scalar_flux_balance([1,1,-1], [0,2,1], [0 1;0 1;1 1]; k_sym=[:a,:b])
    disjoint = steady_state_simo(model; input=:b, logwKk=[1,0])
    @test length(disjoint.monotone_parts) == length(disjoint.paths) == 2
    @test isempty(disjoint.folds) && isempty(disjoint.degeneracies)
    @test all(s -> s.interval == (-Inf,Inf), disjoint.segments)
    lo, hi = sort(steady_state_simo_responses(disjoint,2).responses; by=r -> only(r.logx))
    @test only(lo.logx) == -1 && only(hi.logx) == 1
    @test only(lo.path_ids) != only(hi.path_ids)
    @test lo.logv == [2,0,2] && hi.logv == [2,4,4]

    along_wall = steady_state_simo(model; input=:b, logwKk=[0,0])
    @test any(d -> d.kind === :wall_overlap && d.interval == (-Inf,Inf), along_wall.degeneracies)
    @test isempty(along_wall.folds)
    @test !isempty(steady_state_simo_responses(along_wall,2).degeneracies)

    # log(k)=max(-log(x),1,log(x)): the equal endpoints at log(k)=1
    # correspond to x=0.1 and x=10, with an entire vertical fiber between.
    plateau = _scalar_flux_balance([1,1,1,-1], [0,1,2,1], reshape([0,0,0,1], :, 1);
        F0=[0,1,0,0])
    sliced = steady_state_simo(plateau; input=1, logwKk=[0])
    @test length(sliced.monotone_parts) == length(sliced.paths) == 2 && isempty(sliced.folds)
    @test any(d -> d.kind === :singular_regime && d.interval == (1,1), sliced.degeneracies)
    at_plateau = steady_state_simo_responses(sliced,1)
    @test !isempty(at_plateau.degeneracies)
    @test sort([only(r.logx) for r in at_plateau.responses]) == [-1,1]
    @test isempty(steady_state_simo_responses(sliced,2).degeneracies)

    subset = _scalar_flux_balance([1,1,1,-1], [0,1,2,1], reshape([0,0,0,1], :, 1);
        active_fluxes=[1,3,4], v_sym=[:supply,:omitted,:growth,:loss])
    active = steady_state_simo(subset; input=1, logwKk=[0])
    @test active.active_fluxes == [1,3,4] && active.v_symbols == [:supply,:growth,:loss]
    @test only(active.folds).input == 0 && isempty(active.degeneracies)

    # k1 E = k2 S, C = ES/K, and the conserved total is S+C.
    # At equal rates the free-dominant regime gives E=S=w and C=w²/K.
    binding = minimal_catalysis_model()
    @test wKk_symbol(binding) == [:tS,:K,:k1,:k2]
    totals = steady_state_simo(binding; input=:tS, logwKk=[0,0,0,0])
    affinities = steady_state_simo(binding; input=:K, logwKk=[-2,0,0,0])
    @test only(steady_state_simo_responses(totals,-2).responses).logx == [-2,-2,-4]
    @test only(steady_state_simo_responses(affinities,1).responses).logx == [-2,-2,-5]

    @test_throws DimensionMismatch steady_state_simo(model; input=1, logwKk=[0])
    @test_throws ArgumentError steady_state_simo(model; input=:unknown, logwKk=[0,0])
    @test_throws ArgumentError steady_state_simo(model; input=:a, logwKk=[0,Inf])
    @test_throws ArgumentError steady_state_simo_responses(disjoint, NaN)
    @test_throws ArgumentError steady_state_simo(minimal_model(); input=1, logwKk=[0,0,0])
end

@testset "Separate source folds at the same input value" begin
    # Two independent species each satisfy max(1,xᵢ²)=kᵢ*xᵢ.  Fix k₂=10
    # and sweep k₁.  At k₁=1 there are two folds, one on each x₂ sheet.
    paired_model(F) = Bnc(; N=zeros(Int,0,2), L=Matrix{Int}(I,2,2),
        Γ=[1 1 -1 0 0 0; 0 0 0 1 1 -1],
        Π=[0 0;2 0;1 0;0 0;0 2;0 1],
        F, k_sym=[:a,:b])
    model = paired_model([0 0;0 0;1 0;0 0;0 0;0 1])
    slice = steady_state_simo(model; input=:a, logwKk=[0,1])
    @test length(slice.segments) == length(slice.monotone_parts) == 4
    @test length(slice.paths) == length(slice.folds) == 2
    @test all(f -> f.input == 0, slice.folds)
    @test length(unique(f.path_id for f in slice.folds)) == 2
    hits = steady_state_simo_responses(slice,0)
    @test isempty(hits.degeneracies)
    @test sort([r.logx[2] for r in hits.responses]) == [-1,1]
    @test all(r -> iszero(r.logx[1]) && length(r.monotone_part_ids) == 2, hits.responses)

    # A second loss b/a makes the common domain 0 <= log(a) <= log(b).
    # At log(b)=0 the entire intersection with the sweep consists of a point.
    corner = paired_model([0 0;0 0;1 0;0 0;0 0;-1 1])
    touch = steady_state_simo(corner; input=:a, logwKk=[0,0])
    @test isempty(touch.segments) && isempty(touch.paths) && isempty(touch.monotone_parts)
    @test !isempty(touch.points) && all(s -> s.interval == (0,0), touch.points)
    @test any(d -> d.kind === :point_contact, touch.degeneracies)
    center = only(steady_state_simo_responses(touch,0).responses)
    @test center.logx == [0,0] && isempty(center.path_ids) && isempty(center.monotone_part_ids)
    @test isempty(steady_state_simo_responses(touch,-1).responses)
end
