function _projection_test_edge(graph, from, to)
    return only(filter(edge -> edge.to == to, graph.neighbors[from]))
end

function _test_affine_interface(interface, expected_c, expected_c0)
    @test interface !== nothing
    isnothing(interface) && return nothing
    c, c0 = interface
    pivot = findfirst(!iszero, expected_c)
    scale = c[pivot] / expected_c[pivot]
    @test !iszero(scale)
    @test collect(c) == scale .* expected_c
    @test c0 == scale * expected_c0
    return nothing
end

@testset "Shared affine-facet kernel distinguishes inverse and adjugate data" begin
    B = BindingAndCatalysis
    # M u + M0 = Z p + Z0, with Z p = (p1,p2), M0=(0,log(5)),
    # Z0=(0,log(3)). The facet is u2 + 7 p3 + log(11) = 0.
    # For M=I, ordinary substitution keeps all facet terms. For
    # M=diag(1,0), adj(M)=diag(0,1), and compatibility is only
    # p2 + log(3/5) = 0; the facet merely locates the free u2.
    contracted = sparsevec([2], Rational{Int}[1], 3)
    direct = sparsevec([3], Rational{Int}[7], 3)
    bias = exact_log10_ratio(3, 5)
    facet_offset = exact_log10(11)
    regular = B._affine_facet_coefficients(
        0, contracted, bias; direct_normal=direct, direct_offset=facet_offset
    )
    singular = B._affine_facet_coefficients(
        1, contracted, bias; direct_normal=direct, direct_offset=facet_offset
    )
    @test collect(regular[1]) == Rational{Int}[0, 1, 7]
    @test regular[2] == exact_log10_ratio(33, 5)
    @test singular == (contracted, bias)

    Z = Rational{Int}[1 0 0; 0 1 0]
    M0 = [zero(ExactLogExpr), exact_log10(5)]
    Z0 = [zero(ExactLogExpr), exact_log10(3)]
    for p1 in (-2//1, 0//1, 3//2), p3 in (-1//2, 0//1, 2//1)
        for (M, interface, p2) in (
            (Rational{Int}[1 0; 0 1], regular, -bias - 7p3 - facet_offset),
            (Rational{Int}[1 0; 0 0], singular, -bias),
        )
            p = [ExactLogExpr(p1), p2, ExactLogExpr(p3)]
            u = [ExactLogExpr(p1), -7p3 - facet_offset]
            @test M * u + M0 == Z * p + Z0
            @test iszero(u[2] + 7p[3] + facet_offset)
            @test iszero(dot(interface[1], p) + interface[2])
        end
    end
    empty_contraction = spzeros(Rational{Int}, 3)
    zero_normal, zero_bias = B._affine_facet_coefficients(
        1, empty_contraction, zero(ExactLogExpr);
        direct_normal=direct, direct_offset=facet_offset,
    )
    @test iszero(zero_normal)
    @test iszero(zero_bias)
    @test_throws ArgumentError B._affine_facet_coefficients(2, contracted, bias)
end

@testset "Binding edge retains its genuine logarithmic intercept" begin
    B = BindingAndCatalysis
    # 2E ⇌ D, qE = E + 2D. At E = 2D, K = E^2/D = 2E and qE ≃ E,
    # hence log(qE) - log(K) + log(2) = 0 on the asymptotic interface.
    model = Bnc(; N=[2 -1], L=[1 2], x_sym=[:E, :D], q_sym=[:qE], K_sym=[:K])
    graph = get_regimes_graph!(model)
    @test length(graph.neighbors) == 2
    edge = _projection_test_edge(graph, 1, 2)
    _test_affine_interface(
        B._edge_interface(graph, edge, :qK), Rational{Int}[1, -1], exact_log10(2)
    )
end
