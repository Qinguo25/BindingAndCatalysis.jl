@testset "Path enumeration without suffix copies" begin
    G = BindingAndCatalysis.Graphs
    enumerate_paths = BindingAndCatalysis._enumerate_paths
    graph = G.SimpleDiGraph(7)
    for (from, to) in [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (6, 7)]
        G.add_edge!(graph, from, to)
    end
    @test enumerate_paths(graph; sources=[1], sinks=[5]) == [[1, 2, 4, 5], [1, 3, 4, 5]]
    @test enumerate_paths(graph; sources=[1], sinks=[4, 5]) == [[1, 2, 4], [1, 3, 4]]
    @test enumerate_paths(graph; sources=[1, 1, 6], sinks=[5, 7]) ==
        [[1, 2, 4, 5], [1, 2, 4, 5], [1, 3, 4, 5], [1, 3, 4, 5], [6, 7]]
    @test isempty(enumerate_paths(graph; sources=[5], sinks=[1]))
    @test enumerate_paths(G.SimpleDiGraph(1); sources=[1], sinks=[1]) == [[1]]
    @test isempty(enumerate_paths(G.SimpleDiGraph(0); sources=Int[], sinks=Int[]))

    chain = G.SimpleDiGraph(2000)
    for vertex in 1:1999
        G.add_edge!(chain, vertex, vertex + 1)
    end
    @test enumerate_paths(chain; sources=[1], sinks=[2000]) == [collect(1:2000)]
    G.add_edge!(chain, 2000, 1)
    @test_throws Exception enumerate_paths(chain; sources=[1], sinks=[2000])
end
