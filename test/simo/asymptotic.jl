@testset "Asymptotic SIMO paths retain finite-width transitions" begin
    G = BindingAndCatalysis.Graphs
    model = Bnc(;
        N=[1 1 -1 0; 0 1 1 -1], L=[1 0 1 1; 0 1 1 2],
        x_sym=[:E, :S, :C1, :C2], q_sym=[:qE, :qS], K_sym=[:K1, :K2],
    )
    full = SIMOPaths(model, :qS)
    finite_conditions = get_polyhedra(full)
    expected = Set(
        Tuple(path) for (path, condition) in zip(full.rgm_paths, finite_conditions)
        if recession_geometry(condition).feasible &&
           recession_geometry(condition).recession_dim == 3
    )
    filtered = SIMOPaths(model, :qS; asymptotic=true)
    @test !full.asymptotic
    @test filtered.asymptotic
    @test filtered.condition_backend.problem.dag.graph === filtered.qK_grh
    @test isempty(filtered.condition_backend.pair_conditions)
    @test !isempty(expected)
    @test Set(Tuple.(filtered.rgm_paths)) == expected
    @test all(slice -> slice.feasible && slice.full_dimensional,
        get_conditional_slice_types(filtered))
    @test all(poly -> recession_geometry(poly).recession_dim == 3,
        get_polyhedra(filtered))
    @test length(filtered.rgm_paths) <= length(full.rgm_paths)

    middle = get_idx(model, [3, 4])
    side = get_idx(model, [1, 4])
    full_graph = get_SIMO_graph(model, :qS)
    filtered_graph = get_SIMO_graph(model, :qS; asymptotic=true)
    @test G.has_edge(full_graph, middle, side) || G.has_edge(full_graph, side, middle)
    @test !G.has_edge(filtered_graph, middle, side)
    @test !G.has_edge(filtered_graph, side, middle)
    for neighbor_perm in ([3, 3], [4, 4])
        neighbor = get_idx(model, neighbor_perm)
        @test G.has_edge(filtered_graph, middle, neighbor) ||
            G.has_edge(filtered_graph, neighbor, middle)
    end
    @test any(path -> middle in path, filtered.rgm_paths)
    @test !is_asymptotic(model, middle)

    # Explicit candidates are filtered against the same whole-path conditions.
    supplied = SIMOPaths(model, :qS; rgm_paths=full.rgm_paths, asymptotic=true)
    @test Set(Tuple.(supplied.rgm_paths)) == expected

    graph = get_regimes_graph!(model)
    styles = BindingAndCatalysis._recession_edge_styles(graph, get_neighbor_graph_x(graph))
    @test styles[G.Edge(min(middle, side), max(middle, side))] === :dash
    native_filtered = get_neighbor_graph_x(graph; asymptotic=true)
    @test !G.has_edge(native_filtered, middle, side)

    scan_styles = BindingAndCatalysis._simo_recession_edge_styles(full, full_graph)
    @test any(==(:dash), values(scan_styles))

    # Each event may have full recession while their common condition does not.
    # This is why the constructor also tests the complete path certificate.
    left = get_polyhedron(reshape([1], 1, 1), [0])
    right = get_polyhedron(reshape([-1], 1, 1), [1])
    @test recession_geometry(left).recession_dim == 1
    @test recession_geometry(right).recession_dim == 1
    @test recession_geometry(intersect(left, right)).recession_dim == 0
end
