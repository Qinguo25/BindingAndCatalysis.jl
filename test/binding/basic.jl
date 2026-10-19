@testset "BindingAndCatalysis.jl" begin
    model = minimal_model()

    @test (model.r, model.n, model.d) == (1, 3, 2)
    @test length(show_conservation(model)) == model.d
    @test length(show_equilibrium(model; log_space=true)) == model.r
    @test length(show_equilibrium(model; log_space=false)) == model.r

    find_all_vertices!(model)
    @test ensure_binding_regimes!(model) === nothing
    @test !isempty(BindingAndCatalysis._bind_regimes_data(model))
    @test n_bind_regimes(BindingAndCatalysis._bind_regimes(model)) == n_regimes(model)

    first_perm = BindingAndCatalysis._bind_regimes_perms(model)[1]
    first_idx = get_idx(model, first_perm)
    @test have_perm(model, first_perm)
    @test have_perm(model, first_idx)
    @test get_perm(model, first_idx) == first_perm

    vertex = get_vertex(model, first_idx)
    @test ensure_regime_data!(vertex) === nothing
    C, C0, nullity = get_C_C0_nullity(vertex)
    @test size(C, 2) == model.n
    @test length(C0) == size(C, 1)
    @test nullity >= 0

    poly = get_polyhedron(model, first_idx)
    C_poly, C0_poly, nullity_poly = get_C_C0_nullity(poly)
    @test size(C_poly, 2) == model.n
    @test length(C0_poly) == size(C_poly, 1)
    @test nullity_poly == nullity
    @test zero(BindingAndCatalysis.Volume) == BindingAndCatalysis.Volume(0.0, 0.0)
    @test zeros(BindingAndCatalysis.Volume, 3) == fill(zero(BindingAndCatalysis.Volume), 3)

    Random.seed!(42)
    logqK = randomize(model, 1; log_lower=-2, log_upper=2)[1]
    logx = qK2x(model, logqK; input=:log, output=:log)
    logqK_back = x2qK(model, logx; input=:log, output=:log)
    @test isapprox(logqK_back, logqK; atol=1e-6, rtol=1e-6)
end

@testset "Default qK2x Method Avoids Free Energy For Nonorthogonal L N" begin
    model = Bnc(; N=[1 0], L=[1 1])

    @test BindingAndCatalysis._default_method(model) === :homotopy
    @test BindingAndCatalysis._resolve_qK2x_method(model, :free_energy) === :homotopy

    # q = x1+x2 and K = x1 require q>K for a finite positive solution.
    # The former q=K=1 example was on the x2=0 boundary.
    logqK = [log10(3.0), 0.0]
    logx_default = qK2x(model, logqK; input=:log, output=:log)
    logx_explicit = qK2x(model, logqK; input=:log, output=:log, method=:free_energy)
    @test isapprox(logx_default, logx_explicit; atol=1e-8, rtol=1e-8)
end

@testset "Free-Energy qK2x Log Residual Without Damping" begin
    model = minimal_model()
    logqK = zeros(model.n)

    logx = qK2x(
        model,
        logqK;
        input=:log,
        output=:log,
        method=:free_energy,
        robust_start=false,
        damping=false,
        reltol=1e-12,
        abstol=1e-12,
        maxiters=20,
    )
    residual = qK2x_residual(model, logx, logqK; input=:log)

    @test norm(residual, Inf) <= 1e-12
end

@testset "qK2x Rejects Unconverged Finite Results" begin
    model = minimal_model()
    exact_logx = zeros(model.n)
    exact_logqK = x2qK(model, exact_logx; input=:log, output=:log)
    different_logqK = x2qK(model, [-1.0, -2.0, -3.0]; input=:log, output=:log)

    for method in (:nlsolve, :free_energy, :newton_nullspace)
        # A zero iteration budget still accepts an already-converged initial state.
        result = @test_logs qK2x(
            model, exact_logqK; input=:log, output=:log, method,
            startlogx=copy(exact_logx), robust_start=false, maxiters=0,
            warn_on_maxiters=true, reltol=1e-12, abstol=1e-12,
        )
        @test isapprox(result, exact_logx; atol=1e-12, rtol=0)

        # Silencing a warning cannot turn an unsolved mapping into a result.
        @test_logs @test_throws ErrorException qK2x(
            model, different_logqK; input=:log, output=:log, method,
            startlogx=copy(exact_logx), robust_start=false, maxiters=0,
            warn_on_maxiters=false, reltol=1e-12, abstol=1e-12,
        )
        @test_logs (:warn, r"did not converge") @test_throws ErrorException qK2x(
            model, different_logqK; input=:log, output=:log, method,
            startlogx=copy(exact_logx), robust_start=false, maxiters=0,
            warn_on_maxiters=true, reltol=1e-12, abstol=1e-12,
        )
        @test_throws ArgumentError qK2x(
            model, exact_logqK; input=:log, output=:log, method, maxiters=-1,
        )
    end

    # Uniform log scaling is linear for every row of the full log-qK map.
    # It therefore converges on the final allowed Newton update, which must
    # be checked before reporting budget exhaustion or emitting a warning.
    scaled_logx = fill(0.5, model.n)
    scaled_logqK = x2qK(model, scaled_logx; input=:log, output=:log)
    final_step = @test_logs qK2x(
        model, scaled_logqK; input=:log, output=:log, method=:nlsolve,
        startlogx=copy(exact_logx), damping=false, maxiters=1,
        warn_on_maxiters=true, reltol=1e-12, abstol=1e-12,
    )
    @test isapprox(final_step, scaled_logx; atol=1e-12, rtol=0)
    @test norm(qK2x_residual(model, final_step, scaled_logqK; input=:log), Inf) <= 1e-12

    # Robust nullspace fallback must preserve warning control and fail if the
    # fallback also receives a zero budget and a non-solution initial state.
    @test_logs @test_throws ErrorException qK2x(
        model, different_logqK; input=:log, output=:log, method=:newton_nullspace,
        startlogx=copy(exact_logx), robust_start=true, maxiters=0,
        warn_on_maxiters=false, reltol=1e-12, abstol=1e-12,
    )

    # A successful ODE retcode alone cannot validate an inconsistent start.
    # With no parameter change and no projection the wrong state remains wrong.
    @test_throws ErrorException qK2x(
        model, exact_logqK; input=:log, output=:log, method=:homotopy,
        startlogqK=copy(exact_logqK), startlogx=fill(1.0, model.n),
        ensure_manifold=false,
    )
    @test_throws ErrorException qK2x(
        model, different_logqK; input=:log, output=:log, method=:homotopy,
        startlogqK=copy(exact_logqK), startlogx=copy(exact_logx),
        maxiters=0, ensure_manifold=false,
    )

    # Asymptotic regime formulas intentionally do not satisfy the finite sum
    # equations exactly and remain available through their explicit methods.
    weak_binding = [-2.0, -2.0, 0.0]
    approximation = qK2x(model, weak_binding; input=:log, output=:log, method=:regime)
    @test all(isfinite, approximation)
    @test norm(qK2x_residual(model, approximation, weak_binding; input=:log), Inf) > 1e-6
    @test qK2x(model, weak_binding; input=:log, output=:log, use_vtx=true) == approximation
end

@testset "Export Hygiene" begin
    undefined_exports = [
        s for
        s in names(BindingAndCatalysis; all=false) if !isdefined(BindingAndCatalysis, s)
    ]
    @test isempty(undefined_exports)
    @test :benchmark_qK2x_methods ∉ names(BindingAndCatalysis; all=false)
    @test :lines ∉ names(BindingAndCatalysis; all=false)
end

@testset "Construction And Empty Catalysis Edge Cases" begin
    model = @test_logs (:warn, r"N has been reduced") Bnc(
        N=[1 1 -1; 2 2 -2], K_sym=[:K1, :K2]
    )
    @test model.r == 1
    @test string.(K_sym(model)) == ["K1"]

    no_cat = minimal_model()
    Lcat = @test_logs (:warn, r"does not contain a catalysis network") get_Lcat(no_cat)
    @test size(Lcat) == (0, no_cat.n)
end

@testset "Finite Box R In Parameter Coordinates" begin
    C = [1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0]
    C0 = [0.0, 1.0, 0.0, 1.0]
    poly = get_polyhedron(C, C0, 0; canonicalize=false)
    box = ([-2.0, -2.0], [2.0, 2.0])
    result = calc_R(poly; method=:integration, box)
    @test result isa RResult
    @test isapprox(result.R, 1 / 16; atol=1e-10)
    @test result.R == result.per_region[1].R

    # Axis-specific bounds change the denominator from 16 to 12.
    unequal_box = calc_R(poly; method=:integration, box=([-1.0, -2.0], [1.0, 4.0]))
    @test isapprox(unequal_box.R, 1 / 12; atol=1e-10)
    @test_throws DimensionMismatch calc_R(poly; method=:integration, box=([-1], [1, 4]))
    @test_throws ArgumentError calc_R(poly; method=:integration, box=([1, -2], [1, 4]))
end

@testset "Minimal Notebook Workflow" begin
    model = minimal_model()

    find_all_regimes!(model)
    rgms = get_regimes(model)
    perms = get_perms(model)
    idxs = get_indices(model)
    perm_dict = get_binding_regimes_dict(model)

    @test length(rgms) ==
        length(perms) ==
        n_regimes(model) ==
        length(idxs) ==
        length(perm_dict)
    @test idxs == collect(1:n_regimes(model))
    @test all(r -> r isa BindingAndCatalysis.BindRegime, rgms)
    @test get_perms(rgms) == perms
    @test get_indices(rgms) == idxs
    @test model.vertices_graph !== nothing
    bind_data = BindingAndCatalysis._bind_regimes_data(model)
    @test all(
        i -> !isnothing(bind_data[i].H) && !isnothing(bind_data[i].H0),
        filter(i -> get_nullity(model, i) <= 1, idxs),
    )

    r1_perm = perms[1]
    r2_perm = perms[2]
    r3_perm = perms[3]
    r1 = get_regime(model, r1_perm)
    @test r1 === get_regime(model, 1)

    C1, C01, nlt1 = get_C_C0_nullity(r1)
    C2, C02, nlt2 = get_C_C0_nullity(model, 1)
    C3, C03, nlt3 = get_C_C0_nullity(model, r1_perm)
    @test C1 == C2 == C3
    @test C01 == C02 == C03
    @test nlt1 == nlt2 == nlt3

    @test get_perm(r1) == r1_perm
    @test get_idx(model, r1_perm) == 1
    @test get_nullity(model, 1) == get_nullity(r1)
    @test is_singular(r1) == (get_nullity(r1) > 0)
    @test is_asymptotic(model, 1)
    @test occursin("dominant mode", sprint(show, MIME"text/plain"(), r1))
    @test occursin("nullity", sprint(show, MIME"text/plain"(), r1))
    @test occursin("asymptotic", sprint(show, MIME"text/plain"(), r1))

    P, P0 = get_P_P0(model, r1_perm)
    H, H0 = get_H_H0(model, 1)
    Cx, C0x = get_C_C0_x(model, 1)
    CqK, C0qK, nltqK = get_C_C0_nullity_qK(model, r1_perm)

    @test get_P(model, 1) == P
    @test get_P0(r1) == P0
    @test get_H(r1) == H
    @test get_H0(model, r1_perm) == H0
    @test get_C_x(model, r1_perm) == Cx
    @test get_C0_x(r1) == C0x
    @test get_C_C0(model, 1) == (CqK, C0qK)
    @test nltqK == get_nullity(r1)

    @test !isempty(show_condition_x(r1))
    @test !isempty(show_condition_qK(model, 1; log_space=false))
    @test !isempty(show_dominant_condition(r1; log_space=false))

    poly = get_polyhedron(model, r1_perm)
    Cpoly, C0poly, nltpoly = get_C_C0_nullity(poly)
    @test Cpoly == CqK
    @test C0poly == C0qK
    @test nltpoly == nltqK

    inner = get_one_inner_point(model, 2)
    @test assign_regime_index(model, inner; input=:log, asymptotic_only=false) == 2

    C_add = [1 -1 0]
    C0_add = [-log10(2)]
    feas = check_feasibility_with_constraint(model, 4; C=C_add, C0=C0_add)
    feas_list = feasible_vertices_with_constraint(
        model; C=C_add, C0=C0_add, return_idx=true
    )
    @test feas isa Bool
    @test all(i -> i in idxs, feas_list)

    vg = get_regimes_graph!(model)
    @test length(vg.neighbors) == n_regimes(model)
    @test size(get_regimes_neighbor_mat(model), 1) == n_regimes(model)
    @test BindingAndCatalysis.Graphs.nv(get_neighbor_graph_x(model)) == n_regimes(model)

    @test get_edge(vg, r2_perm, r1_perm) !== nothing
    @test get_edge(vg, r2_perm, r3_perm) === nothing
    edge_21 = get_edge(vg, r2_perm, r1_perm)
    edge_12 = get_edge(vg, r1_perm, r2_perm)
    qK_21 = BindingAndCatalysis._edge_idx_sign(edge_21, vg, :qK)
    qK_12 = BindingAndCatalysis._edge_idx_sign(edge_12, vg, :qK)
    @test qK_21[1] == qK_12[1] != 0
    @test qK_21[2] == -qK_12[2]

    Random.seed!(42)
    logqK_vec = randomize(model, 4; log_lower=-3, log_upper=3)
    logx_vec = (qK -> qK2x(model, qK; input=:log, output=:log)).(logqK_vec)
    logqK_vec_back = (x -> x2qK(model, x; input=:log, output=:log)).(logx_vec)
    @test all(isapprox.(logqK_vec_back, logqK_vec; atol=1e-6, rtol=1e-6))

    assigned_qK =
        (qK -> assign_regime_index(model, qK; input=:log, asymptotic_only=false)).(logqK_vec)
    assigned_from_x_qK =
        (x -> assign_regime_qK_index(model; x=x, input=:log, asymptotic_only=false)).(logx_vec)
    assigned_from_x_x =
        (x -> assign_regime_x_index(model, x; input=:log, asymptotic_only=true)).(logx_vec)
    @test assigned_qK == assigned_from_x_qK
    @test assigned_from_x_qK == assigned_from_x_x

    singular_bind_idx = only(
        filter(i -> get_nullity(model, i) == 1, get_binding_indices(model))
    )
    Hs, H0s = get_H_H0(model, singular_bind_idx)
    @test size(Hs, 1) == model.n
    @test length(H0s) == model.n
    singular_R = calc_R(model; method=:integration, coordinates=:qK, regimes=[singular_bind_idx])
    @test singular_R.R == 0.0
    @test get_regime(model, singular_bind_idx).volume === nothing

    subset = [1, singular_bind_idx, 2]
    filtered_subset, subset_mask = BindingAndCatalysis.filter_regimes_with_mask(
        model, subset; singular=false
    )
    @test filtered_subset == [1, 2]
    @test subset_mask == BitVector([true, false, true])
end

@testset "Small CDN3 Polyhedra And Parameter Mapping" begin
    model = cdn3_small_model()
    find_all_regimes!(model)
    idxs = get_binding_indices(model)

    polys_default = get_polyhedra(model)
    polys_unc = get_polyhedra(model; canonicalize=false)
    polys_can = get_polyhedra(model; canonicalize=true)

    @test length(polys_default) == length(polys_unc) == length(idxs) == length(polys_can)
    @test all(p -> p isa BindingAndCatalysis.Polyhedron, polys_default)
    @test all(p -> p isa BindingAndCatalysis.Polyhedron, polys_unc)
    @test all(p -> p isa BindingAndCatalysis.Polyhedron, polys_can)
    @test all(BindingAndCatalysis.same_polyhedron.(polys_default, polys_unc))
    @test all(BindingAndCatalysis.same_polyhedron.(polys_default, polys_can))

    regular_idx = first(
        filter(i -> get_nullity(model, i) == 0 && is_asymptotic(model, i), idxs)
    )
    rgm = get_regime(model, regular_idx; inv_info=true)
    source_poly = get_polyhedron(rgm)
    qK_dim = model.d + model.r
    F = Matrix(1.0I, qK_dim, qK_dim)
    F[model.d + 1, model.d + 2] = 0.25
    F[model.d + 2, model.d + 3] = -0.5
    coordinates = parameter_coordinates(model; coordinates=:qK, F)
    constraints = parameter_constraints(coordinates)
    restricted = restrict_regime(rgm, constraints)
    C, C0, nullity = get_C_C0_nullity(source_poly)
    expected = get_polyhedron(C * F, C0, nullity)
    @test BindingAndCatalysis.same_polyhedron(get_polyhedron(restricted), expected)

end
@testset "Exact Affine Data" begin
    model = minimal_model()
    find_all_regimes!(model)

    H = get_H(model, 1)
    H0 = get_H0(model, 1)
    CqK = get_C_qK(model, 1)
    poly = get_polyhedron(model, 1)
    vg = get_regimes_graph!(model)
    perms = get_perms(model)
    rational_singular_idx = only(
        filter(i -> get_nullity(model, i) == 1, get_indices(model))
    )
    Hs, H0s = get_H_H0(model, rational_singular_idx)

    @test eltype(H) <: Rational
    @test eltype(H0) == ExactLogExpr
    @test eltype(CqK) <: Rational
    @test get_nullity(poly) == get_nullity(model, 1)
    @test size(get_C(poly), 2) == model.d + model.r
    @test eltype(Hs) <: Rational
    @test eltype(H0s) == ExactLogExpr

    edge_21 = get_edge(vg, perms[2], perms[1])
    edge_12 = get_edge(vg, perms[1], perms[2])
    qK_21 = BindingAndCatalysis._edge_idx_sign(edge_21, vg, :qK)
    qK_12 = BindingAndCatalysis._edge_idx_sign(edge_12, vg, :qK)
    @test qK_21[1] == qK_12[1] != 0
    @test qK_21[2] == -qK_12[2]

    singular_C, singular_C0, singular_nullity = get_C_C0_nullity_qK(
        model, rational_singular_idx
    )
    singular_poly = get_polyhedron(model, rational_singular_idx)

    @test singular_nullity == 1
    @test eltype(singular_C) == Float64
    @test eltype(singular_C0) == Float64
    @test singular_poly isa BindingAndCatalysis.Polyhedron
    @test eltype(get_C(singular_poly)) == Float64
end
