@testset "R Geometry Keys Retain Equality Row Roles" begin
    B = BindingAndCatalysis
    x_equal = get_polyhedron([1.0 0.0; 0.0 1.0], zeros(2), 1)
    y_equal = get_polyhedron([0.0 1.0; 1.0 0.0], zeros(2), 1)
    @test B._r_key(x_equal) != B._r_key(y_equal)
    upper_right = get_polyhedron([1.0 0.0; 0.0 1.0], zeros(2))
    reordered = get_polyhedron([0.0 1.0; 1.0 0.0], zeros(2))
    @test B._r_key(upper_right) == B._r_key(reordered)
end

@testset "Generic Integration Retains The External Denominator" begin
    # In x >= y, the two same-sign sectors each occupy one quarter of D.
    analysis = _toy_regime_analysis([[0.0 1.0], [-1.0 0.0]], [[0.0], [0.0]];
        domain_C=[1.0 -1.0], domain_C0=[0.0])
    result = calc_R(analysis; method=:deterministic)
    @test result.R ≈ 0.5 atol=1e-12
    @test result.diagnostics.denominator.value ≈ 0.5 atol=1e-12
    @test result.diagnostics.numerator.value ≈ 0.25 atol=1e-12
    @test all(v -> isapprox(v.R, 0.25; atol=1e-12), values(result.per_region))

    # Extra external inequalities still contribute to D, including directions
    # that satisfy no selected source regime.
    extra = _toy_regime_analysis([zeros(0, 2), [0.0 1.0]], [Float64[], [0.0]];
        domain_C=[1.0 -1.0; 1.0 0.0], domain_C0=zeros(2))
    measured = calc_R(extra; method=:deterministic)
    @test measured.R ≈ 1.0 atol=1e-12
    @test measured.diagnostics.denominator.value ≈ 3 / 8 atol=1e-12
    lower_id = get_idx(extra.source_regimes[2])
    @test measured.per_region[lower_id].R ≈ 1 / 3 atol=1e-12
    @test measured.diagnostics.per_region[lower_id].value ≈ 1 / 8 atol=1e-12

    implied = _toy_regime_analysis([zeros(0, 3)], [Float64[]];
        domain_C=[1.0 -1.0 0.0; 0.0 1.0 -1.0], domain_C0=zeros(2))
    inferred = calc_R(implied; method=:deterministic)
    @test inferred.R ≈ 1.0 atol=1e-12
    @test inferred.diagnostics.denominator.value ≈ 1 / 6 atol=1e-12
end

@testset "Raw Region Unions And Affine Polytope Fractions" begin
    right = get_polyhedron([1.0 0.0], [0.0])
    upper = get_polyhedron([0.0 1.0], [0.0])
    result = calc_R([right, upper, right]; method=:deterministic)
    @test result.region_ids == [1, 2, 3]
    @test result.R ≈ 3 / 4 atol=1e-12
    @test all(v -> isapprox(v.R, 0.5; atol=1e-12), values(result.per_region))
    reordered = calc_R([upper, right]; method=:deterministic)
    @test reordered.R ≈ result.R atol=1e-12
    @test calc_R([right, upper, right]; method=:integration, box=(-1.0, 1.0)).R == 3 / 4

    # The diagonal facet forces nonrectangular affine integration.
    triangle = calc_R([1.0 0.0; 0.0 1.0; -1.0 -1.0], [0.0, 0.0, 1.0];
        box=(0.0, 1.0), method=:deterministic)
    @test triangle.R == 1 / 2
    @test triangle.error == 0
    @test triangle.error_kind === :exact
    @test triangle.diagnostics.numerator.value == 1 / 2
    @test triangle.diagnostics.denominator.value == 1
    @test triangle.config.asymptotic === false
    @test calc_R([1.0 0.0; 0.0 1.0; -1.0 -1.0], [0.0, 0.0, 1.0]; method=:integration,
        box=(0.0, 1.0), asymptotic=true).R == 0

    simplex = calc_R(Rational{Int}[1 0 0; 0 1 0; 0 0 1; -1 -1 -1],
        [0 // 1, 0 // 1, 0 // 1, 1 // 1]; box=(0 // 1, 1 // 1), method=:deterministic)
    @test simplex.R == Float64(1 // 6)
    @test simplex.error == 0
    @test simplex.error_kind === :exact
    @test simplex.diagnostics.numerator.value == Float64(1 // 6)
    @test simplex.diagnostics.denominator.value == 1

    # Embedded lower-dimensional supports have exact zero ambient measure.
    line = calc_R([1.0 0.0], [0.0]; method=:integration, nullity=1)
    @test line.status === :exact_zero
    @test line.R == line.error == 0

    # A zero-dimensional raw input has no ambient angular fraction.
    point = calc_R(zeros(0, 0), Float64[]; method=:integration)
    @test point.status === :zero_dimensional
    @test ismissing(point.R) && ismissing(point.error)
    @test isempty(point.coordinates.reduced_symbols)
    @test point.region_ids == [1]
    @test point.per_region[1].status === :zero_dimensional
end

@testset "Nested Supports Preserve Individual Fractions" begin
    cones = [get_polyhedron([1.0 0.0], [0.0]),
        get_polyhedron(Matrix{Float64}(I, 2, 2), zeros(2)),
        get_polyhedron([1.0 0.0; 0.0 1.0; 1.0 -1.0], zeros(3))]
    rectangle_C = [1.0 0.0; 0.0 1.0; -1.0 0.0; 0.0 -1.0]
    rectangles = [get_polyhedron(rectangle_C, fill(width, 4)) for width in (1.0, 0.5, 0.25)]
    cases = ((cones, [1 / 2, 1 / 4, 1 / 8], (; method=:deterministic)),
        (rectangles, [1 / 4, 1 / 16, 1 / 64], (; box=(-2.0, 2.0), method=:deterministic)))
    for (regions, expected, options) in cases
        # Exercise both an enclosing region arriving later and nested regions
        # arriving after it. Neither order needs geometric fragmentation.
        for order in ([3, 1, 2], [1, 2, 3])
            result = calc_R(regions[order]; max_cells=1, options...)
            @test result.R ≈ first(expected) atol=1e-12
            @test result.diagnostics.union_cells == 1
            @test result.region_ids == [1, 2, 3]
            @test [result.per_region[id].R for id in result.region_ids] ≈ expected[order] atol=1e-12
        end
    end
end

@testset "Generic Correlated Cones And Redundant Rows" begin
    # Five irredundant inequalities in four independent coordinates give a
    # positive-semidefinite, rank-deficient row covariance. The cone is
    # x1 >= abs(x2), x1 >= abs(x3), x4 >= 0. Symmetry gives angle 1/12.
    C = [1.0 1.0 0.0 0.0; 1.0 -1.0 0.0 0.0;
         1.0 0.0 1.0 0.0; 1.0 0.0 -1.0 0.0; 0.0 0.0 0.0 1.0]
    @test rank(C * C') == 4
    options = (; method=:qmc, reltol=0.02, maxevals=240_000, rng_seed=93)
    result = calc_R(C, zeros(5); options...)
    @test !ismissing(result.R)
    @test result.R ≈ 1 / 12 atol=0.003
    @test result.error >= 0
    @test result.error_kind === :statistical
    @test result.status in (:converged, :precision_not_met)
    @test result.diagnostics.evaluations <= options.maxevals

    redundant = vcat(C, 2C[1:1, :], C[2:2, :] + C[3:3, :], zeros(1, 4))
    repeated = calc_R(redundant, zeros(size(redundant, 1)); options...)
    @test repeated.R ≈ 1 / 12 atol=0.003
    @test repeated.R ≈ result.R atol=0.004

    # Orthogonal coordinate changes preserve the declared Euclidean metric.
    Q = [1.0 1.0 1.0 1.0; 1.0 -1.0 1.0 -1.0;
         1.0 1.0 -1.0 -1.0; 1.0 -1.0 -1.0 1.0] / 2
    rotated = calc_R(C * Q, zeros(5); options...)
    @test rotated.R ≈ 1 / 12 atol=0.003
    @test rotated.R ≈ result.R atol=0.004
end

@testset "Integration Options And Unresolved Results" begin
    halfspace = get_polyhedron([1.0 0.0], [0.0])
    defaults = calc_R(halfspace; method=:integration)
    @test defaults.config.maxevals == 10_000_000
    @test defaults.config.time_limit == 120.0
    @test defaults.config.box === nothing
    @test defaults.config.asymptotic === true
    @test defaults.config.method === :integration
    @test defaults.coordinates.reduced_symbols == [:y1, :y2]
    @test length(sprint(show, defaults)) < 220
    @test all(name -> hasproperty(defaults, name), (:R, :error, :status, :per_region, :config, :diagnostics))
    @test_throws ArgumentError calc_R(halfspace; method=:integration, asymptotic=false)
    @test_throws ArgumentError calc_R(halfspace; method=:unknown)
    @test_throws ArgumentError calc_R(halfspace; method=:integration, abstol=0, reltol=0)
    @test_throws ArgumentError calc_R(halfspace; method=:integration, maxevals=-1)
    @test_throws ArgumentError calc_R(halfspace; method=:integration, time_limit=0)
    @test_throws ArgumentError calc_R(halfspace; method=:integration, box=(1.0, -1.0))
    @test_throws ArgumentError calc_R(halfspace; method=:integration, box=(-Inf, 1.0))
    @test_throws DimensionMismatch calc_R(halfspace; method=:integration, box=([-1.0], [1.0]))
    @test_throws DimensionMismatch calc_R(halfspace; method=:integration, coordinates=[:only_one])

    orthant = get_polyhedron(Matrix{Float64}(I, 4, 4), zeros(4))
    exhausted = calc_R(orthant; method=:qmc, maxevals=0)
    @test exhausted.status === :evaluation_limit
    @test ismissing(exhausted.R)
    @test ismissing(exhausted.error)
    @test exhausted.diagnostics.evaluations == 0
    unavailable = calc_R(orthant; method=:deterministic)
    @test unavailable.status === :method_unavailable
    @test ismissing(unavailable.R)
    # A later unavailable integral must not erase a completed denominator or
    # an earlier region. Diagnostics identify the stage that stopped.
    partial = calc_R([get_polyhedron([1.0 0.0 0.0 0.0], [0.0]), orthant];
        method=:deterministic)
    @test partial.status === :method_unavailable
    @test partial.per_region[1].R ≈ 0.5 atol=1e-12
    @test partial.per_region[2].status === :method_unavailable
    @test partial.diagnostics.denominator.value == 1
    @test partial.diagnostics.per_region[1].value ≈ 0.5 atol=1e-12
    @test partial.diagnostics.stage === :region_integration
    @test partial.diagnostics.input_regions == 2
    @test partial.diagnostics.elapsed_seconds >= 0
    # An analytic calculation does not require a stochastic evaluation budget.
    @test calc_R(halfspace; method=:integration, maxevals=0).R ≈ 0.5 atol=1e-12
    @test calc_R(halfspace; method=:qmc).R ≈ 0.5 atol=1e-12
    forced_qmc = calc_R(Matrix{Float64}(I, 2, 2), zeros(2); method=:qmc)
    @test forced_qmc.R ≈ 0.25 atol=1e-12
    @test forced_qmc.diagnostics.numerator.method === :genz_qmc
    @test calc_R(halfspace; method=:qmc, box=(-1, 1)).status === :method_unavailable

    # Intervals that put a purported subset strictly above D cannot be
    # repaired by clipping their ratio to one.
    B = BindingAndCatalysis
    inconsistent = B._r_ratio(
        B._RIntegral(0.6, 0.001, :genz_qmc, :statistical, 12),
        B._RIntegral(0.5, 0.001, :genz_qmc, :statistical, 12), B._r_config(2; method=:integration))
    @test inconsistent.status === :integration_unresolved
    @test ismissing(inconsistent.R)

    # A tiny numerator can make the ratio's absolute error look acceptable
    # while the external domain remains poorly resolved.
    ratio_config = B._r_config(2; method=:integration)
    small_ratio = B._r_ratio(
        B._RIntegral(1e-12, 0.0, :analytic, :exact, 0),
        B._RIntegral(1e-6, 4e-7, :genz_qmc, :statistical, 12), ratio_config)
    @test small_ratio.R ≈ 1e-6
    @test small_ratio.error < ratio_config.abstol
    @test small_ratio.status === :precision_not_met

    # A diagonal cut through a five-dimensional box exceeds this deliberately
    # small geometry budget before unbounded triangulation work can start.
    limited = calc_R(reshape(-ones(5), 1, 5), [0.0]; method=:integration,
        box=(-1.0, 1.0), max_cells=4)
    @test limited.status === :geometry_limit
    @test ismissing(limited.R)
    @test limited.diagnostics.stage === :region_integration
    @test limited.diagnostics.denominator.value == 1
end

@testset "Ordered Hill Benchmarks Through Generic Integration" begin
    # Ordering is specified entirely by ordinary external inequalities.
    for n in (4, 10)
        N = zeros(Int, n, n + 2)
        for i in 1:n
            N[i, 1] = 1
            N[i, i + 1] = 1
            N[i, i + 2] = -1
        end
        model = Bnc(; N, x_sym=vcat([:S, :E], Symbol.("C" .* string.(1:n))),
            q_sym=[:qS, :qE], K_sym=Symbol.("K" .* string.(1:n)))
        rates = K_symbol(model)
        constraints = parameter_constraints(model;
            inequalities=[(rates[i], :>=, rates[i + 1]) for i in 1:n-1])
        endpoints = [get_binding_regime(model, [1, 2]), get_binding_regime(model, [1, n + 2])]
        analysis = analyze_regimes(model; constraints, regimes=endpoints)
        result = calc_R(analysis; method=:qmc, reltol=0.03,
            maxevals=2_000_000, time_limit=60.0, rng_seed=94)
        @test !ismissing(result.R)
        @test result.region_ids == sort(get_idx.(endpoints))
        @test result.diagnostics.denominator.value ≈ 1 / factorial(n) rtol=0.03
        @test result.R ≈ (n == 4 ? 0.7612 : 0.8169) atol=0.03
        @test result.diagnostics.numerator.value ≈
            result.R * result.diagnostics.denominator.value rtol=1e-12
        @test result.status in (:converged, :precision_not_met)
        @test !hasproperty(result.config, :order)
        @test !hasproperty(result.config, :sampler)
    end
end
