@testset "SIMO Workflows" begin
    model = minimal_model()
    pths = SIMOPaths(model, 1)

    @testset "RO Path Workflow" begin
        grouped = group_sum([[1, 2], [1, 2], [2, 3]], fill(nothing, 3))
        @test length(grouped) == 2
        @test grouped[1][3] === nothing

        @test !isempty(pths.rgm_paths)
        @test get_path(pths, 1; return_idx=true) == pths.rgm_paths[1]
        @test get_idx(pths, get_path(pths, 1)) == 1

        ro1 = get_RO_path(pths, 1; observe_x=1)
        ro_multi = get_RO_path(pths, 1; observe_x=[1, 2])
        ro_paths_1 = get_RO_paths(pths; observe_x=1)
        ro_paths_2 = get_RO_paths(pths; observe_x=2, deduplicate=true)

        @test !isempty(ro1)
        @test size(ro_multi, 2) == 2
        @test length(ro_paths_1) == length(pths.rgm_paths)
        @test length(ro_paths_2) == length(pths.rgm_paths)

        if get(ENV, "BNC_TEST_SIMO_POLYHEDRA", "false") == "true"
            pths_single = SIMOPaths(minimal_model(), 1)
            @test pths.rgm_paths == pths_single.rgm_paths
            bulk_polys = get_polyhedra(pths)
            single_polys = [
                get_polyhedron(pths_single, i) for i in eachindex(pths_single.rgm_paths)
            ]
            @test all(BindingAndCatalysis.same_polyhedron.(bulk_polys, single_polys))
        end
    end

    @testset "Export Smoke" begin
        @test get_SIMO_graph(model, 1) == get_SIMO_graph(pths)
        @test get_neighbor_graph(pths) == get_neighbor_graph_qK(pths)
        sources = get_sources(get_SIMO_graph(pths))
        sinks = get_sinks(get_SIMO_graph(pths))
        @test sources == first(get_sources_sinks(get_SIMO_graph(pths)))
        @test sinks == last(get_sources_sinks(get_SIMO_graph(pths)))
        @test summary_RO_path(pths; observe_x=1, show_volume=false) === nothing
        @test first(show_expression_path(pths, 1, 1; log_space=false)) isa AbstractVector
        expr_rows, edge_rows = show_expression_path(pths, 1, [1, 2]; log_space=false)
        @test length(expr_rows) == length(get_path(pths, 1; return_idx=true))
        @test first(expr_rows) isa AbstractVector
        @test length(first(expr_rows)) == 2
        @test length(edge_rows) == length(expr_rows) - 1

        if get(ENV, "BNC_TEST_PLOTS", "false") == "true"
            @eval using CairoMakie, GraphMakie, ImageFiltering
            fig = SIMO_plot(
                pths, 1:2; observe_x=[1, 2], npoints=32, show_regime_colorbar=false
            )
            @test fig isa CairoMakie.Figure

            catalytic = _scalar_flux_balance([1,1,-1], [0,2,1], reshape([0,0,1], :, 1);
                x_sym=[:X], k_sym=[:k], v_sym=[:shared,:growth,:shared])
            slice = steady_state_simo(catalytic; input=:k, logwKk=[0])
            exact = finite_steady_states(catalytic; k=[3])
            f, panels = plot_steady_state_simo(slice; outputs=[(:x,:X), (:v,:growth)],
                exact_samples=[exact_log10(3) => exact], highlight_path=first(slice.paths).id)
            @test f isa CairoMakie.Figure && length(panels) == 2
            @test all(ax -> length(ax.scene.plots) == 5, panels) # Two segments, one fold, two finite roots
            for ax in panels
                lines = filter(p -> p isa CairoMakie.Lines, ax.scene.plots)
                @test length(lines) == 2 && lines[1].color[] == lines[2].color[]
            end
            @test_throws ArgumentError plot_steady_state_simo(slice; highlight_path=1, highlight_monotone_part=1)
            @test_throws ArgumentError plot_steady_state_simo(slice; outputs=[(:v,:X)])
            @test_throws "Ambiguous v output shared" plot_steady_state_simo(slice; outputs=(:v,:shared))
        end
    end
end
