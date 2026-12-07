@testset "Renamed keyword errors" begin
    model = minimal_model()
    @test_throws ArgumentError get_regimes_graph!(model; full=true)
    @test_throws ArgumentError get_vertices_graph!(model; full=true)
    graph = get_regimes_graph!(model)
    @test_throws ArgumentError get_edge(graph, 1, 2; full=true)
    @test_throws ArgumentError get_edge(model, 1, 2; full=true)
    @test !isdefined(BindingAndCatalysis, :x_traj_with_q_change)
    @test !isdefined(BindingAndCatalysis, :get_binding_network_grh)

    for obsolete in (:dag, :recursive)
        @test_throws ["ArgumentError", "condition_method", "pair_memo_dag"] SIMOPaths(
            model, 1; condition_solver=obsolete
        )
    end
    for obsolete in (:dag, :suffix_dag)
        @test_throws ["ArgumentError", "pair_memo_dag"] SIMOPaths(model, 1; condition_method=obsolete)
    end

    paths = SIMOPaths(model, 1)
    @test_throws ["ArgumentError", "recompute"] get_volumes(paths; recompute=true, recalculate=false)
    @test_throws ["ArgumentError", "recompute"] get_volumes(model; recalculate=false)

    C, C0 = [1.0;;], [0.0]
    @test_throws ["ArgumentError", "abstol"] calc_volume(C, C0; abs_tol=1.0e-3)
    @test_throws ["ArgumentError", "reltol"] calc_volume(C, C0; rel_tol=1.0e-3)
    @test_throws ["ArgumentError", "reltol"] calc_volume(Polyhedron[]; rel_tol=1.0e-3)
end
