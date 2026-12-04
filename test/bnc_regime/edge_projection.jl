function _edge_projection_model(; F=nothing, F0=nothing)
    return Bnc(;
        N=[1 1 0 -1 0; 0 1 0 1 -1],
        L=[0 0 1 0 0; 1 0 0 1 1; 0 1 1 1 2],
        x_sym=[:E1, :S1, :S2, :C1, :D],
        q_sym=[:qS2, :qE1, :qS],
        K_sym=[:K1, :K3],
        Γ=[1 -1],
        Π=[0 0 0 1 0; 0 0 1 0 0],
        q_picked=[:qS2], qcat=[:qS2],
        k_sym=[:k1, :kr],
        F=F,
        F0=F0,
    )
end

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

# An independent lift of two affine equations. This deliberately does not call a
# regime inverse, a singular H cache, or the production edge projection routine.
function _two_equation_source_lift(A, b)
    pivots = nothing
    for i in axes(A, 2), j in (i + 1):size(A, 2)
        determinant = A[1, i] * A[2, j] - A[1, j] * A[2, i]
        iszero(determinant) && continue
        pivots = (i, j, determinant)
        break
    end
    isnothing(pivots) && error("The source facet and flux balance must be independent.")
    i, j, determinant = pivots
    free = setdiff(collect(axes(A, 2)), [i, j])
    point = zeros(ExactLogExpr, size(A, 2))
    point[i] = (-b[1] * A[2, j] + b[2] * A[1, j]) / determinant
    point[j] = (-A[1, i] * b[2] + A[2, i] * b[1]) / determinant
    tangents = zeros(Rational{Int}, size(A, 2), length(free))
    for (column, k) in enumerate(free)
        tangents[k, column] = 1
        tangents[i, column] =
            (-A[1, k] * A[2, j] + A[2, k] * A[1, j]) / determinant
        tangents[j, column] =
            (-A[1, i] * A[2, k] + A[2, i] * A[1, k]) / determinant
    end
    return point, tangents
end

# Forward logarithmic definitions for this five-species network. Only the
# catalog's dominant species are read; all coefficients come directly from the
# stated conservation laws, binding equilibria, and independent rate variables.
function _projection_test_forward_map(model, regime)
    qnames = string.(model.q_sym)
    qE1 = findfirst(==("qE1"), qnames)
    qS = findfirst(==("qS"), qnames)
    selected = get_binding_perm(regime)
    M = zeros(Rational{Int}, 6, 7)
    M0 = zeros(ExactLogExpr, 6)
    for (target, source_row) in ((1, qE1), (2, qS))
        species = selected[source_row]
        M[target, species] = 1
        M0[target] = exact_log10(model.L[source_row, species])
    end
    M[3, 1:5] = [1, 1, 0, -1, 0] # K1 = E1*S1/C1.
    M[4, 1:5] = [0, 1, 0, 1, -1] # K3 = S1*C1/D.
    M[5, 6] = 1
    M[6, 7] = 1
    return M, M0
end

@testset "BNC facet projection preserves singular compatibility offsets" begin
    B = BindingAndCatalysis
    model = _edge_projection_model()
    graph = get_bnc_regimes_graph!(model)
    @test string.(wKk_symbol(model)) == ["qE1", "qS", "K1", "K3", "k1", "kr"]

    # Recover the original C1 >= 2D source row from a reversed, scaled
    # floating representation; the logarithm must stay symbolic and exact.
    original_c = Rational{Int}[0, 0, 0, 1, -1, 0, 0]
    original_c0 = -exact_log10(2)
    recovered = B._original_xk_bnc_interface(
        get_dynamic_regime(model, 8), -3 .* Float64.(original_c), -3 * Float64(original_c0)
    )
    @test recovered !== nothing
    if !isnothing(recovered)
        @test collect(recovered[1]) == original_c
        @test recovered[2] == original_c0
    end

    # Analytic expectations: 5↔10 has qE1 = qS*kr/k1; 8↔10 has qE1 = qS.
    # The latter source facet is C1 = 2D, but log(2) cancels between the two
    # dominant totals and must not survive as a parameter-space intercept.
    expectations = (
        (5, 10, Rational{Int}[1, -1, 0, 0, 1, -1]),
        (8, 10, Rational{Int}[1, -1, 0, 0, 0, 0]),
    )
    balance = Rational{Int}[0, 0, -1, 1, 0, 1, -1] # k1*C1 = kr*S2.
    for (from, to, expected) in expectations
        @testset "edge $from ↔ $to" begin
            edge = _projection_test_edge(graph, from, to)
            reverse_edge = _projection_test_edge(graph, to, from)
            interface = B._edge_interface(graph, edge, :wKk)
            reverse_interface = B._edge_interface(graph, reverse_edge, :wKk)
            _test_affine_interface(interface, expected, zero(ExactLogExpr))
            _test_affine_interface(reverse_interface, expected, zero(ExactLogExpr))
            if !isnothing(interface) && !isnothing(reverse_interface)
                @test interface[1] == -reverse_interface[1]
                @test interface[2] == -reverse_interface[2]
            end

            source_c, source_c0 = B._edge_interface(graph, edge, :xk)
            A = vcat(transpose(collect(source_c)), transpose(balance))
            b = [source_c0, zero(ExactLogExpr)]
            source_point, source_tangents = _two_equation_source_lift(A, b)
            @test A * source_point + b == zeros(ExactLogExpr, 2)
            @test A * source_tangents == zeros(Rational{Int}, 2, 5)
            for index in (from, to)
                _test_affine_interface(
                    B._xk_to_wKk_edge(source_c, source_c0, get_dynamic_regime(model, index)),
                    expected,
                    zero(ExactLogExpr),
                )
                M, M0 = _projection_test_forward_map(model, get_dynamic_regime(model, index))
                target_point = M * source_point + M0
                target_tangents = M * source_tangents
                @test iszero(dot(expected, target_point))
                @test transpose(expected) * target_tangents == zeros(Rational{Int}, 1, 5)
                @test rank(Float64.(target_tangents)) == 5
                if !isnothing(interface)
                    c, c0 = interface
                    @test iszero(dot(c, target_point) + c0)
                    @test transpose(c) * target_tangents == zeros(Rational{Int}, 1, 5)
                    if index == to
                        # Varying log(D) keeps flux balance but leaves the
                        # source facet. Forward substitution through the regular
                        # endpoint must preserve this oriented edge's side.
                        @test get_nullity(get_dynamic_regime(model, index)) == 0
                        @test !iszero(source_c[5])
                        @test dot(c, M[:, 5]) / source_c[5] > 0
                    end
                end
            end
        end
    end

    # These two singular regimes share S2 = C1. Their common image needs
    # qE1 = qS AND k1 = kr, so a single wKk hyperplane cannot encode it.
    @test get_nullity(get_dynamic_regime(model, 5)) == 1
    @test get_nullity(get_dynamic_regime(model, 8)) == 1
    singular_edge = _projection_test_edge(graph, 5, 8)
    @test B._edge_interface(graph, singular_edge, :xk) !== nothing
    @test B._edge_interface(graph, singular_edge, :wKk) === nothing
    source_c, source_c0 = B._edge_interface(graph, singular_edge, :xk)
    for index in (5, 8)
        @test B._xk_to_wKk_edge(source_c, source_c0, get_dynamic_regime(model, index)) === nothing
    end

    # D + 7 log(k1) + log(11) = 0 intersects every compatible free fiber.
    # Neither its explicit k term nor its intercept changes compatibility.
    transverse = sparsevec([5, 6], Rational{Int}[1, 7], 7)
    for (index, expected) in ((5, expectations[1][3]), (8, expectations[2][3]))
        _test_affine_interface(
            B._xk_to_wKk_edge(transverse, exact_log10(11), get_dynamic_regime(model, index)),
            expected,
            zero(ExactLogExpr),
        )
        # A pure rate equation has no transverse species component. It must
        # not become a spurious parameter edge when c_x' H is zero.
        pure_rate = sparsevec([6], Rational{Int}[7], 7)
        @test B._xk_to_wKk_edge(pure_rate, exact_log10(11), get_dynamic_regime(model, index)) === nothing
    end
end

@testset "Affine row recovery selects the closest supporting plane" begin
    B = BindingAndCatalysis
    intercept = log10(2)
    # Both parallel bounds lie within matching tolerance, but only the second
    # is the actual input plane. A first-match search selects the wrong bound.
    C = Rational{Int}[1 -1; 1 -1]
    C0 = [intercept + 5.0e-9, intercept]
    @test B._matching_affine_row(C, C0, [1.0, -1.0], intercept) == (2, 1.0)
    @test B._matching_affine_row(C, C0, [-2.0, 2.0], -2intercept) == (2, -0.5)
    @test B._matching_affine_row(C, C0, zeros(2), 0.0) === nothing
    @test B._matching_affine_row(C, C0, [1.0, 0.0], intercept) === nothing
    @test B._matching_affine_row(C, C0, [1.0, -1.0], log10(3)) === nothing
    @test B._matching_affine_row(zeros(0, 0), Float64[], Float64[], 0.0) === nothing
    # A tiny row still has a meaningful direction. Absolute normalization by
    # max(1, ...) would incorrectly accept this visibly different normal.
    @test B._matching_affine_row([1.0e-12 1.0e-12], [0.0], [1.0, 0.0], 0.0) === nothing
    for row_scale in (1.0e-12, 1.0, 1.0e12), query_scale in (1.0e-12, 1.0, 1.0e12)
        scaled_C = row_scale .* [1.0 -1.0]
        scaled_C0 = [row_scale * intercept]
        match = B._matching_affine_row(
            scaled_C, scaled_C0, query_scale .* [1.0, -1.0], query_scale * intercept
        )
        @test match !== nothing
        if !isnothing(match)
            @test match[1] == 1
            @test match[2] ≈ row_scale / query_scale rtol=1.0e-14
        end
        @test B._matching_affine_row(
            scaled_C, scaled_C0, query_scale .* [1.0, 0.0], query_scale * intercept
        ) === nothing
        @test B._matching_affine_row(
            scaled_C, scaled_C0, query_scale .* [1.0, -1.0], query_scale * log10(3)
        ) === nothing
    end
end

@testset "BNC facet projection respects affine rate coordinates" begin
    B = BindingAndCatalysis
    rate_offset = exact_log10_ratio(3, 5)
    model = _edge_projection_model(;
        F=[2 0; 0 3], F0=[exact_log10(3), exact_log10(5)]
    )
    graph = get_bnc_regimes_graph!(model)
    # old k1 = 3*k1^2 and old kr = 5*kr^3. The first compatibility
    # equation is qE1/qS = 5*kr^3/(3*k1^2); the second is rate independent.
    expectations = (
        (5, 10, Rational{Int}[1, -1, 0, 0, 2, -3], rate_offset),
        (8, 10, Rational{Int}[1, -1, 0, 0, 0, 0], zero(ExactLogExpr)),
    )
    balance = Rational{Int}[0, 0, -1, 1, 0, 2, -3]
    for (from, to, expected, expected0) in expectations
        edge = _projection_test_edge(graph, from, to)
        interface = B._edge_interface(graph, edge, :wKk)
        _test_affine_interface(interface, expected, expected0)
        source_c, source_c0 = B._edge_interface(graph, edge, :xk)
        A = vcat(transpose(collect(source_c)), transpose(balance))
        b = [source_c0, rate_offset]
        source_point, source_tangents = _two_equation_source_lift(A, b)
        @test A * source_point + b == zeros(ExactLogExpr, 2)
        @test A * source_tangents == zeros(Rational{Int}, 2, 5)
        for index in (from, to)
            _test_affine_interface(
                B._xk_to_wKk_edge(source_c, source_c0, get_dynamic_regime(model, index)),
                expected,
                expected0,
            )
            M, M0 = _projection_test_forward_map(model, get_dynamic_regime(model, index))
            @test iszero(dot(expected, M * source_point + M0) + expected0)
            @test transpose(expected) * M * source_tangents == zeros(Rational{Int}, 1, 5)
            if index == to && !isnothing(interface)
                @test get_nullity(get_dynamic_regime(model, index)) == 0
                @test !iszero(source_c[5])
                @test dot(interface[1], M[:, 5]) / source_c[5] > 0
            end
        end
    end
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
