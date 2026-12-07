using Graphs: has_edge, ne, nv

function _scalar_flux_balance(stoichiometry, orders, rates; kwargs...)
    return Bnc(; N=zeros(Int, 0, 1), L=ones(Int, 1, 1),
        Γ=permutedims(stoichiometry), Π=reshape(orders, :, 1), F=rates, kwargs...)
end

@testset "Physical walls distinguish a crossing, a fold, and a collapsed branch" begin
    # max(1,x^p)=k*x^q. The two native rays meet at x=k=1. In log(k)
    # they point in the same direction, opposite directions, or one is constant.
    for (p, q, kind) in ((2, 1, :fold), (2, 3, :through), (1, 1, :collapse))
        model = _scalar_flux_balance([1,1,-1], [0,p,q], reshape([0,0,1], :, 1))
        cells = get_steady_state_regimes(model)
        report = steady_state_regime_graph(model)
        @test report.source_dim == report.target_dim == 1
        @test nv(report.graph) == length(cells) == 2
        @test ne(report.graph) == length(report.walls) == 1
        wall = report.walls[(1,2)]
        @test has_edge(report.graph, 1, 2) && wall.kind === kind
        @test wall.source_dim == wall.wall_image_dim == 0
        image = steady_state_wall_image(report, 2, 1)
        @test [0.0] in image && !([0.5] in image)
        collapsed = [r.idx for r in cells if is_singular(r)]
        @test wall.collapsed_endpoints == collapsed
        @test collect(wall.image_dims) == [r.idx in collapsed ? 0 : 1 for r in cells]
    end

    # Add a second balance b*x=1 to max(1,x²)=a*x. The second species is
    # free, and the two target rays (log a,log b)=(|log x|,-log x)
    # have distinct affine hulls.
    bent = Bnc(; N=zeros(Int,0,2), L=[1 0;0 1],
        Γ=[1 1 -1 0 0;0 0 0 1 -1], Π=[0 0;2 0;1 0;1 0;0 0],
        F=[0 0;0 0;1 0;0 1;0 0])
    wall = only(values(steady_state_regime_graph(bent).walls))
    @test (wall.kind, wall.source_dim, wall.image_dims, wall.wall_image_dim) ==
        (:distinct_hulls,1,(1,1),0)

    # The rate k1*k2 is shared. Its kernel is invisible to (x,v), but in
    # parameter coordinates the wall is the full line log(k1)+log(k2)=0.
    model = _scalar_flux_balance([1,1,-1], [0,2,1], [0 0;0 0;1 1])
    report = steady_state_regime_graph(model)
    wall = only(values(report.walls))
    @test (report.source_dim, report.target_dim) == (1,2)
    @test (wall.kind, wall.source_dim, wall.wall_image_dim, wall.image_dims) == (:fold,0,1,(2,2))
end

@testset "Adjacency uses the native common wall" begin
    # max(1,k*x)=max(x,k) is the union of the axes log(x)=0 and log(k)=0.
    # Every pair of the four rays shares the origin, including pairs that
    # simultaneously change both the winning positive and negative fluxes.
    cross = _scalar_flux_balance([1,1,-1,-1], [0,1,1,0], reshape([0,1,0,1], :, 1))
    cells = get_steady_state_regimes(cross)
    report = steady_state_regime_graph(cross)
    @test Set((only(r.flux_pos),only(r.flux_neg)) for r in cells) ==
        Set([(1,3),(1,4),(2,3),(2,4)])
    expected = Set((i,j) for i in 1:4 for j in (i+1):4)
    @test Set(keys(report.walls)) == expected
    @test all(ij -> has_edge(report.graph, ij...), expected)
    @test all(w -> w.source_dim == w.wall_image_dim == 0, values(report.walls))

    # log(k)=max(-log(x),1,log(x)). Both outer rays project to log(k)>=1,
    # but the segment -1<=log(x)<=1 separates their native closures.
    plateau = _scalar_flux_balance([1,1,1,-1], [0,1,2,1], reshape([0,0,0,1], :, 1);
        F0=[0,1,0,0])
    by_flux = Dict(only(r.flux_pos) => r for r in get_steady_state_regimes(plateau))
    report = steady_state_regime_graph(plateau)
    left, flat, right = (by_flux[i] for i in 1:3)
    @test all(r -> condition_contains(get_C_C0_nullity_wKk(r)..., [2.0]), (left,right))
    @test !has_edge(report.graph, left.idx, right.idx)
    @test_throws ArgumentError steady_state_wall_image(report, left.idx, right.idx)
    image = steady_state_wall_image(report, left.idx, flat.idx)
    @test [1.0] in image && !([0.0] in image)
    @test has_edge(report.graph, left.idx, flat.idx) && has_edge(report.graph, flat.idx, right.idx)
    @test all(w -> w.kind === :collapse && w.collapsed_endpoints == [flat.idx], values(report.walls))

    # Shrinking the plateau preserves its positive width and the same path.
    # With the loss k instead of k*x the two walls have distinct target images.
    ε = 1//10^8
    for loss_order in (1,0)
        thin_plateau = _scalar_flux_balance([1,1,1,-1], [0,1,2,loss_order],
            reshape([0,0,0,1], :, 1); F0=[0,ε,0,0])
        by_flux = Dict(only(r.flux_pos) => r.idx for r in get_steady_state_regimes(thin_plateau))
        report = steady_state_regime_graph(thin_plateau)
        @test Set(keys(by_flux)) == Set(1:3)
        left_id, mid_id, right_id = (by_flux[i] for i in 1:3)
        @test Set(keys(report.walls)) == Set([minmax(left_id,mid_id),minmax(mid_id,right_id)])
        if loss_order == 0
            cell = get_bnc_regime(thin_plateau, mid_id)
            for chart in (:xk,:wKk), canonicalize in (true,false)
                @test dim(get_polyhedron(cell; chart, canonicalize)) == 1
            end
            middle = calc_R(thin_plateau; regimes=[mid_id], box=(-10ε,10ε), method=:deterministic)
            @test middle.R ≈ 1/10
            for (other, expected) in ((left_id,0), (right_id,2ε))
                image = steady_state_wall_image(report, mid_id, other)
                plane = only(hyperplanes(hrep(image)))
                @test plane.β / only(plane.a) ≈ expected atol=Float64(ε)/1000
            end
        end
    end

    # The totals choose (1,2) precisely in 1 < x1/x2 < n/(n-1).
    # For n=2^51 even the rounded base-ten logs of n-1 and n agree.
    for n in (10^9+1,2^51)
        nearly_equal = Bnc(; N=zeros(Int,0,2), L=[1 1;n-1 n],
            Γ=zeros(Int,2,0), Π=zeros(Int,0,2))
        winners = Dict(Tuple(r.w_perm) => r.idx for r in get_steady_state_regimes(nearly_equal))
        @test Set(keys(winners)) == Set([(1,1),(1,2),(2,2)])
        narrow_graph = steady_state_regime_graph(nearly_equal)
        @test Set(keys(narrow_graph.walls)) == Set([minmax(winners[(1,1)],winners[(1,2)]),
            minmax(winners[(1,2)],winners[(2,2)])])
    end

    # Pure fast binding, qA=A+C and qB=B+C. Changing one winner is a
    # facet, while changing both requires the codimension-two tie A=B=C.
    binding = Bnc(; N=[1 1 -1], L=[1 0 1;0 1 1], Γ=[1 -1;-1 1],
        Π=zeros(Int,2,3), active_fluxes=Int[])
    cells = get_steady_state_regimes(binding)
    graph = steady_state_regime_graph(binding).graph
    @test length(cells) == ne(graph) == 4
    @test all(has_edge(graph, a.idx, b.idx) == (count(a.w_perm .!= b.w_perm) == 1)
        for a in cells for b in cells if a.idx < b.idx)

    # Disabling the middle reaction removes the plateau and joins the rays.
    subset = _scalar_flux_balance([1,1,1,-1], [0,1,2,1], reshape([0,0,0,1], :, 1);
        F0=[0,1,0,0], active_fluxes=[1,3,4])
    @test only(values(steady_state_regime_graph(subset).walls)).kind === :fold
    @test Set(only(r.flux_pos) for r in get_steady_state_regimes(subset)) == Set([1,3])

    # max(1,k*x)=max(1,x) includes an open two-dimensional region
    # with both constant terms dominant and a ray x>1, k=1.
    mixed = _scalar_flux_balance([1,1,-1,-1], [0,1,0,1], reshape([0,1,0,0], :, 1))
    report = steady_state_regime_graph(mixed)
    wide, thin = sort(report.cells; by=c -> c.source_dim, rev=true)
    @test (wide.source_dim, thin.source_dim) == (2,1)
    @test wide.retained && !thin.retained && nv(report.graph) == 2 && ne(report.graph) == 0

    irreversible = _scalar_flux_balance([1,-1], [0,1], reshape([1,0], :, 1); active_fluxes=[1])
    empty_graph = steady_state_regime_graph(irreversible)
    @test empty_graph.source_dim == -1 && nv(empty_graph.graph) == 0 && isempty(empty_graph.walls)
end

@testset "Physical R counts overlapping parameter images once on each slice" begin
    # Both branches of max(1,x²)=a*b*x project onto log(a)+log(b)>=0.
    rates = [0 0;0 0;1 1]
    fold = _scalar_flux_balance([1,1,-1], [0,2,1], rates; k_sym=[:a,:b])
    cells = get_steady_state_regimes(fold)
    options = (; box=(-2.0,2.0), method=:deterministic)
    total = calc_R(fold; options...)
    @test total.region_ids == get_idx.(cells)
    @test total.R ≈ 1/2
    @test all(v -> v.R ≈ 1/2, values(total.per_region))
    @test calc_R(cells; options...).R ≈ total.R
    @test calc_R(first(cells); options...).R ≈ total.R
    @test calc_R(fold; regimes=Int[], options...).R == 0

    # Fix log(b)=0 and require log(a)>=-1. The allowed interval is [-1,2]
    # and the event is [0,2], so the conditional fraction is exactly 2/3.
    slice = parameter_constraints(fold; coordinates=:wKk, C=[0 1;1 0], C0=[0,1], nullity=1)
    selected = calc_R(fold; regimes=get_idx.(cells), constraints=slice, options...)
    @test selected.R ≈ 2/3
    @test all(v -> v.R ≈ 2/3, values(selected.per_region))
    @test selected.diagnostics.denominator.value ≈ 3/4

    # Multiplying all fluxes by one free rate extrudes the thin interval
    # in log(a) across the independently wide log(b) box.
    ε = 1//10^8
    thin = _scalar_flux_balance([1,1,1,-1], [0,1,2,0], [0 1;0 1;0 1;1 1];
        F0=[0,ε,0,0], k_sym=[:a,:b])
    middle = only(r for r in get_steady_state_regimes(thin) if r.flux_pos == [2])
    box = ([-10ε,-1],[10ε,1])
    @test calc_R(middle; box, method=:deterministic).R ≈ 1/10
    @test calc_R(middle; box, samples=2048, rng_seed=17).R ≈ 1/10 atol=0.025

    # v1=10v2=v3 fixes log(x1)=1; v4=v5 fixes log(x2)=4/5.
    # The third species wins w. A redundant balance must allow log(w)=2.
    redundant = Bnc(; N=zeros(Int,0,3), L=Matrix{Int}(I,3,3),
        Γ=[1 -10 0 1 -1;-1 9 1 1 -1;0 1 -1 -2 2],
        Π=[1 0 0;0 0 0;0 0 0;0 1 0;0 0 0], F=zeros(Int,5,0), F0=[0,0,1,0,4//5])
    selected = only(r for r in get_steady_state_regimes(redundant)
        if r.flux_pos == [1,3,5] && r.flux_neg == [2,1,4] && r.w_perm == [3])
    @test condition_contains(get_C_C0_nullity_xk(selected)..., [1.,0.8,2.])
    @test condition_contains(get_C_C0_nullity_wKk(selected)..., [2.])
    @test [2.] in get_polyhedron(selected; chart=:wKk)

    # The collapsed branch of max(1,x)=a*b*x has zero area but covers
    # the entire slice log(a)+log(b)=0.
    collapse = _scalar_flux_balance([1,1,-1], [0,1,1], rates; k_sym=[:a,:b])
    flat = only(filter(is_singular, get_steady_state_regimes(collapse)))
    line = parameter_constraints(collapse; coordinates=:wKk,
        C=reshape([1,1], 1, 2), C0=[0], nullity=1)
    @test calc_R(flat; options...).R == 0
    @test calc_R(flat; constraints=line, options...).R == 1
    @test_throws ArgumentError calc_R(flat; constraints=slice, options...)

    # In transformed coordinates a=1+2v, b=3u (all logarithmic), the
    # original constraint 3a=b still selects the whole singular branch.
    ratio = _scalar_flux_balance([1,1,-1], [0,1,1], [0 0;0 0;3 -1]; k_sym=[:a,:b])
    flat = only(filter(is_singular, get_steady_state_regimes(ratio)))
    axes = parameter_coordinates(ratio; coordinates=:wKk, F=[0 2;3 0],
        F0=[1,0], reduced_symbols=[:u,:v])
    transformed = parameter_constraints(axes; symbols=:original, C=[3 -1], C0=[0], nullity=1)
    @test calc_R(flat; constraints=transformed, options...).R == 1

    # A tiny leading coefficient leaves a as the free direction. The cut
    # a>=0.5 takes one quarter of the unit box in either coordinate basis.
    for (basis, b, rhs) in ((:orthonormal,1.,0.), (:free_variables,3.,-1.))
        axes = parameter_constraints(fold; coordinates=:wKk, C=[1e-20 b], C0=[rhs], nullity=1, basis)
        @test calc_R([1 0], [-0.5]; constraints=axes, box=(-1,1), method=:deterministic).R ≈ 1/4
    end

    # A box two Float64 spacings wide still resolves a 1/10 fraction.
    h = Rational{BigInt}(eps(1.0))
    interval = (; box=(1,1+2h))
    @test calc_R(reshape([-1],1,1), [1+h/5]; interval..., method=:deterministic).R ≈ 1/10
    @test calc_R(reshape([-1],1,1), [1+h/5]; interval..., samples=2048, rng_seed=17).R ≈ 1/10 atol=0.025
end
