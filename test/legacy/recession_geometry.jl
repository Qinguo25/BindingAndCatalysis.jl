@testset "Recession geometry of facets" begin
    # Coordinates (t, y, z): a finite-width strip with an independent ray.
    # Integer/rational inputs make the expected dimensions algebraic; the
    # implementation intentionally uses the package's floating CDD backend.
    strip = get_polyhedron([1 -1 0; -1 1 0; 0 0 1], [0, 1, 0])
    geometry = recession_geometry(strip)
    @test geometry == (
        feasible=true, ambient_dim=3, dim=3, recession_dim=2, asymptotic=false
    )

    lower = facet_recession_geometry(strip, [1, -1, 0])
    upper = facet_recession_geometry(strip, [1, -1, 0], -1)
    for facet in (lower, upper)
        @test facet.kind === :width
        @test facet.facet_dim == 2
        @test facet.facet_recession_dim == 2
        @test facet.facet_full_recession
    end
    side = facet_recession_geometry(strip, [0, 0, 1])
    @test side.kind === :recession_boundary
    @test side.facet_dim == 2
    @test side.facet_recession_dim == 1
    @test !side.facet_full_recession
    @test facet_recession_geometry(strip, [1, -1, 0], 1).kind === :empty
    @test facet_recession_geometry(strip, [1, -1, 0], -1 // 2).kind === :not_facet
    @test facet_recession_geometry(strip, zeros(Int, 3)).kind === :not_facet
    @test_throws DimensionMismatch facet_recession_geometry(strip, [1, -1])
    @test_throws ArgumentError facet_recession_geometry(strip, [NaN, 0, 0])

    # Relative facets must be compared to dim(P), not the ambient dimension.
    relative_strip = get_polyhedron([0 0 1; 1 -1 0; -1 1 0], [0, 0, 1], 1)
    @test recession_geometry(relative_strip).dim == 2
    @test recession_geometry(relative_strip).recession_dim == 1
    @test facet_recession_geometry(relative_strip, [0, 0, 1]).kind === :not_facet
    relative_facet = facet_recession_geometry(relative_strip, [1, -1, 0])
    @test relative_facet.kind === :width
    @test relative_facet.facet_dim == 1
    @test relative_facet.facet_recession_dim == 1

    empty_poly = get_polyhedron(zeros(Int, 1, 3), [-1])
    @test recession_geometry(empty_poly) == (
        feasible=false, ambient_dim=3, dim=-1, recession_dim=-1, asymptotic=false
    )

    # A normal facet of a full-recession region is a recession boundary and
    # still has full recession relative to itself.
    quadrant = get_polyhedron([1 0; 0 1], [0, 0])
    quadrant_facet = facet_recession_geometry(quadrant, [1, 0])
    @test quadrant_facet.kind === :recession_boundary
    @test quadrant_facet.facet_full_recession

    # Scanning t retains the strip-width events: their base condition in
    # (y,z) is z >= 0, which has full-dimensional recession.
    lower_poly = intersect(strip, get_polyhedron([1 -1 0], [0], 1))
    lower_base = BindingAndCatalysis._poly_eliminate(lower_poly, BitSet((1,)))
    @test recession_geometry(lower_base).recession_dim == 2
    # Scanning z through the other facet fixes a finite-width strip in
    # held (t,y). It is finite full-dimensional but recession codimension 1.
    side_poly = intersect(strip, get_polyhedron([0 0 1], [0], 1))
    side_base = BindingAndCatalysis._poly_eliminate(side_poly, BitSet((3,)))
    @test recession_geometry(side_base).dim == 2
    @test recession_geometry(side_base).recession_dim == 1
end

@testset "Sequential-binding native edge recession" begin
    # E + S <=> C1; C1 + S <=> C2. In the (C1, C2) regime,
    # qE is dominated by C1 and qS by 2C2. Its finite-width direction is
    # -log10(2) <= log C2 - log C1 <= 0.
    model = Bnc(;
        N=[1 1 -1 0; 0 1 1 -1],
        L=[1 0 1 1; 0 1 1 2],
        x_sym=[:E, :S, :C1, :C2],
        q_sym=[:qE, :qS],
        K_sym=[:K1, :K2],
    )
    graph = get_regimes_graph!(model)
    middle = get_idx(model, [3, 4])
    source_poly = BindingAndCatalysis._graph_source_poly(graph, middle)
    @test recession_geometry(source_poly).dim == 4
    @test recession_geometry(source_poly).recession_dim == 3

    for neighbor_perm in ([3, 3], [4, 4])
        neighbor = get_idx(model, neighbor_perm)
        edge = edge_recession_geometry(graph, middle, neighbor)
        @test edge.chart === :x
        @test edge.source.kind === :width
        @test edge.interface_dim == 3
        @test edge.interface_recession_dim == 3
        @test edge.interface_full_recession
    end
    recession_neighbor = get_idx(model, [1, 4])
    edge = edge_recession_geometry(graph, middle, recession_neighbor)
    @test edge.source.kind === :recession_boundary
    @test edge.interface_dim == 3
    @test edge.interface_recession_dim == 2
    @test !edge.interface_full_recession
    @test_throws ArgumentError edge_recession_geometry(
        graph, middle, recession_neighbor; chart=:qK
    )
    source_cache = Dict{Int, Polyhedron}()
    cached = BindingAndCatalysis._edge_recession_geometry(
        graph, middle, recession_neighbor, :x, source_cache
    )
    @test cached == edge
    @test length(source_cache) == 2
    BindingAndCatalysis._edge_recession_geometry(
        graph, recession_neighbor, middle, :x, source_cache
    )
    @test length(source_cache) == 2

    # Derive the projected event independently in held log(qE,K1,K2).
    # E=C1 gives 0 <= log K2 - log K1 <= log 2 and K2 <= 2qE.
    log2 = log10(2)
    expected_base = get_polyhedron([0 -1 1; 0 1 -1; 1 0 -1], [0, log2, log2])
    projected = BindingAndCatalysis._axis1d_interface_condition(
        model, middle, recession_neighbor, 2
    )
    @test BindingAndCatalysis.same_polyhedron(projected, expected_base)
    @test recession_geometry(projected).dim == 3
    @test recession_geometry(projected).recession_dim == 2

    generic = polyhedra_regime_graph([source_poly])
    @test_throws ArgumentError BindingAndCatalysis._graph_source_poly(generic, 1)
end

@testset "Native catalysis and BNC source charts" begin
    model = minimal_catalysis_model()
    catalysis = get_catalysis_network(model)
    cat_graph = get_catalysis_regimes_graph!(model)
    @test BindingAndCatalysis._native_edge_chart(cat_graph) === :v
    flux_source = BindingAndCatalysis._graph_source_poly(cat_graph, 1)
    state_source = BindingAndCatalysis._graph_source_poly(cat_graph, 1; chart=:xk)
    # Native graph dominance comes before the one steady-state balance
    # equality; it must not silently lose a source dimension.
    @test recession_geometry(flux_source).dim == catalysis.n_v
    @test recession_geometry(state_source).dim == model.n + catalysis.n_k
    @test_throws ArgumentError BindingAndCatalysis._graph_source_poly(
        cat_graph, 1; chart=:qK
    )

    bnc_graph = get_bnc_regimes_graph!(model)
    @test BindingAndCatalysis._native_edge_chart(bnc_graph) === :xk
    from = findfirst(neighbors -> !isempty(neighbors), bnc_graph.neighbors)
    @test !isnothing(from)
    if !isnothing(from)
        to = first(bnc_graph.neighbors[from]).to
        edge = edge_recession_geometry(bnc_graph, from, to)
        @test edge.chart === :xk
        @test edge.source.ambient_dim == model.n + catalysis.n_k
        @test edge.interface_full_recession
        @test_throws ArgumentError edge_recession_geometry(
            bnc_graph, from, to; chart=:wKk
        )
    end
end
