import MvNormalCDF

struct _RIntegral
    value::Float64
    error::Float64
    method::Symbol
    error_kind::Symbol
    evaluations::Int
end

struct _RLimit <: Exception
    status::Symbol
    reason::String
end
_RLimit(status::Symbol) = _RLimit(status, string(status))

mutable struct _RBudget
    evaluations::Int
    cells::Int
    integral_quota::Int
    started::Float64
    config::NamedTuple
end

function _r_check_budget(budget::_RBudget)
    time() - budget.started <= budget.config.time_limit || throw(_RLimit(:time_limit))
    budget.cells <= budget.config.max_cells || throw(_RLimit(:geometry_limit))
    return nothing
end

function _r_config(d; box=nothing, asymptotic=:auto, method::Symbol=:monte_carlo,
    samples::Union{Nothing, Integer}=nothing, abstol::Union{Nothing, Real}=nothing,
    reltol::Union{Nothing, Real}=nothing, maxevals::Union{Nothing, Integer}=nothing,
    time_limit::Real=120.0, max_cells::Union{Nothing, Integer}=nothing,
    rng_seed::Integer=0x12345678)
    method = _legacy_R_method(method)
    method in (:monte_carlo, :integration, :deterministic, :qmc) || throw(ArgumentError(
        "method must be :monte_carlo, :integration, :deterministic, or :qmc."))
    asymptotic === :auto || asymptotic isa Bool || throw(ArgumentError("asymptotic must be :auto, true, or false."))
    resolved = asymptotic === :auto ? isnothing(box) : asymptotic
    !resolved && isnothing(box) && throw(ArgumentError("Finite-region R requires box=(lower, upper)."))
    bounds = if isnothing(box)
        nothing
    else
        box isa Tuple && length(box) == 2 || throw(ArgumentError("box must be (lower, upper) in reduced log coordinates."))
        expand(x) = x isa Real ? ntuple(_ -> x, d) : Tuple(x)
        lower, upper = expand(box[1]), expand(box[2])
        length(lower) == d && length(upper) == d || throw(DimensionMismatch("Box bounds must match the independent parameter dimension."))
        all(x -> x isa Real && isfinite(x), lower) && all(x -> x isa Real && isfinite(x), upper) && all(lower .< upper) ||
            throw(ArgumentError("Box bounds must be finite, with lower < upper."))
        (lower, upper)
    end
    time_limit > 0 && rng_seed >= 0 || throw(ArgumentError("Invalid time limit or random seed."))
    common = (; box=bounds, asymptotic=resolved, method,
        time_limit=Float64(time_limit), rng_seed=UInt64(rng_seed))
    if method === :monte_carlo
        all(isnothing, (abstol, reltol, maxevals, max_cells)) || throw(ArgumentError(
            "Integration tolerances and budgets require method=:integration, :deterministic, or :qmc. Monte Carlo uses samples."))
        samples = isnothing(samples) ? 100_000 : samples
        samples > 0 || throw(ArgumentError("samples must be positive."))
        return (; common..., samples=Int(samples))
    end
    isnothing(samples) || throw(ArgumentError("samples requires method=:monte_carlo; integration uses maxevals."))
    abstol = isnothing(abstol) ? 1e-4 : abstol
    reltol = isnothing(reltol) ? 0.005 : reltol
    maxevals = isnothing(maxevals) ? 10_000_000 : maxevals
    max_cells = isnothing(max_cells) ? 10_000 : max_cells
    isfinite(abstol) && isfinite(reltol) && abstol >= 0 && reltol >= 0 && abstol + reltol > 0 ||
        throw(ArgumentError("R tolerances must be finite, nonnegative, and not both zero."))
    maxevals >= 0 && max_cells > 0 || throw(ArgumentError("Invalid integration budget."))
    return (; common..., abstol=Float64(abstol), reltol=Float64(reltol),
        maxevals=Int(maxevals), max_cells=Int(max_cells))
end

_r_full(poly) = !isempty(poly) && dim(poly) == fulldim(poly)

function _r_key(poly)
    C, C0, nullity = get_C_C0_nullity(poly)
    rows = map(axes(C, 1)) do i
        scale = maximum(abs, C[i, :]; init=zero(eltype(C)))
        scale = iszero(scale) ? one(scale) : scale
        Tuple(vcat(Vector(C[i, :]) ./ scale, C0[i] / scale))
    end
    # Equality and inequality rows have different meanings. Sorting them as
    # one collection can make distinct partitions share an integration key.
    return (fulldim(poly), nullity,
        Tuple(sort!(rows[1:nullity])), Tuple(sort!(rows[nullity+1:end])))
end

function _r_target(poly, config)
    # Use unit-box coordinates for both volume and sampling. Translating a
    # floating-point sample into a narrow box can round it onto a boundary.
    if !isnothing(config.box)
        T = Rational{BigInt}
        exact = polyhedron(hrep(poly), CDDLib.Library(:exact))
        isempty(exact) && return exact
        C, C0, n_eq = get_C_C0_nullity(exact)
        lower, upper = (T.(collect(bounds)) for bounds in config.box)
        eye = Matrix{T}(I, length(lower), length(lower))
        bias = (config.asymptotic ? zero(C0) : C0) + C * lower
        transformed = vcat(C * Diagonal(upper - lower), eye, -eye)
        offsets = vcat(bias, zeros(T, length(lower)), ones(T, length(lower)))
        return _poly_normalize!(_steady_rational_poly(transformed, offsets, n_eq))
    end
    out = _poly_normalized_copy(poly)
    isempty(out) && return out
    C, C0, n_eq = get_C_C0_nullity(out)
    return _poly_normalize!(polyhedron(hrep(-Matrix(C), zero(C0), BitSet(1:n_eq)), Polyhedra.library(out)))
end

function _analysis_domain_geometry(constraints::ParameterConstraints)
    d = length(constraints.parameter_coordinates.reduced_symbols)
    constraints.compatible || return (; feasible=false, ambient_dim=d, dim=-1, recession_dim=-1, poly=nothing)
    if d == 0
        feasible = all(>=(0), constraints.reduced_inequality_C0)
        return (; feasible, ambient_dim=d, dim=feasible ? 0 : -1,
            recession_dim=feasible ? 0 : -1, poly=nothing)
    end
    poly = get_polyhedron(constraints.reduced_inequality_C, constraints.reduced_inequality_C0)
    feasible = !isempty(poly)
    C, C0, nullity = get_C_C0_nullity(poly)
    recession_dim = feasible ? dim(get_polyhedron(C, zeros(length(C0)), nullity)) : -1
    return (; feasible, ambient_dim=d, dim=feasible ? dim(poly) : -1, recession_dim, poly)
end

# P \ Q as convex pieces with disjoint interiors. Boundaries have zero measure.
function _r_subtract(p, q, budget)
    _r_check_budget(budget)
    _r_full(_poly_normalized_copy(intersect(p, q))) || return [p]
    pieces = Polyhedron[]
    remainder = p
    for h in Polyhedra.halfspaces(q)
        outside = _poly_normalized_copy(intersect(remainder, HalfSpace(-h.a, -h.β)))
        if _r_full(outside)
            push!(pieces, outside)
            budget.cells += 1
            _r_check_budget(budget)
        end
        remainder = _poly_normalized_copy(intersect(remainder, h))
        _r_full(remainder) || break
    end
    return pieces
end

function _r_union_cells(polys, budget)
    maximal = Polyhedron[]
    keys = Any[]
    seen = Set{Any}()
    for poly in polys
        _r_full(poly) || continue
        key = _r_key(poly)
        key in seen && continue
        push!(seen, key)
        contained = false
        remove = Int[]
        for (i, previous) in enumerate(maximal)
            _r_check_budget(budget)
            shared = _r_key(_poly_normalized_copy(intersect(poly, previous)))
            if shared == key
                contained = true
                break
            elseif shared == keys[i]
                push!(remove, i)
            end
        end
        contained && continue
        deleteat!(maximal, remove)
        deleteat!(keys, remove)
        push!(maximal, poly)
        push!(keys, key)
    end
    cells = Polyhedron[]
    for poly in maximal
        pending = Polyhedron[poly]
        for previous in cells
            next = Polyhedron[]
            for fragment in pending
                append!(next, _r_subtract(fragment, previous, budget))
            end
            pending = next
            isempty(pending) && break
        end
        append!(cells, pending)
        budget.cells += length(pending)
        _r_check_budget(budget)
    end
    return cells
end

# CDD can scale an exact facet by a large integer. Normalize before converting
# directions or evaluating membership in floating point.
function _r_numeric_normals(C, C0=nothing)
    rows = isnothing(C0) ? Matrix(C) : hcat(Matrix(C), C0)
    for row in eachrow(rows)
        scale = maximum(abs, row; init=zero(eltype(rows)))
        iszero(scale) || (row ./= scale)
    end
    return Matrix{Float64}(rows)
end

# Gaussian lineality directions integrate to one; an orthogonal row-space
# reduction preserves the metric of the user's independent coordinates.
function _r_low_dimensional_angle(C)
    decomp = svd(C)
    r = rank(C)
    r == 0 && return 1.0
    r > 3 && return nothing
    A = C * decomp.V[:, 1:r]
    r == 1 && return 0.5
    if r == 2
        angles = Float64[0.0, 2π]
        for row in eachrow(A)
            iszero(norm(row)) && continue
            θ = atan(row[2], row[1])
            push!(angles, mod(θ + π / 2, 2π), mod(θ - π / 2, 2π))
        end
        sort!(unique!(angles))
        angle = 0.0
        for (a, b) in zip(angles[1:end-1], angles[2:end])
            θ = (a + b) / 2
            all(A * [cos(θ), sin(θ)] .>= 0) && (angle += b - a)
        end
        return angle / (2π)
    end
    cone = get_polyhedron(A, zeros(size(A, 1)))
    vertices = [normalize(Vector{Float64}(ray.a)) for ray in Polyhedra.rays(cone)]
    length(vertices) >= 3 || return nothing
    center = normalize(sum(vertices))
    axis = zeros(3); axis[argmin(abs.(center))] = 1
    e1 = normalize(cross(center, axis)); e2 = cross(center, e1)
    sort!(vertices; by=v -> atan(dot(v, e2), dot(v, e1)))
    angle = 0.0
    for i in eachindex(vertices)
        a, b = vertices[i], vertices[mod1(i + 1, length(vertices))]
        angle += 2atan(abs(dot(center, cross(a, b))), 1 + dot(center, a) + dot(a, b) + dot(b, center))
    end
    return angle / (4π)
end

function _r_box_integral(poly, config, budget)
    C, C0, nullity = get_C_C0_nullity(poly)
    d = size(C, 2)
    # Rectangles need no vertex enumeration or triangulation.
    T = Rational{BigInt}
    lower, upper = zeros(T, d), ones(T, d)
    rectangle = true
    for i in axes(C, 1)
        nz = findall(!iszero, C[i, :])
        if length(nz) != 1
            rectangle = false; break
        end
        j = only(nz)
        bound = -C0[i] / C[i, j]
        C[i, j] > 0 ? (lower[j] = max(lower[j], bound)) : (upper[j] = min(upper[j], bound))
    end
    exact_volume = if rectangle
        prod(upper - lower)
    else
        # The backend materializes vertices and all simplices. Bound their
        # combinatorial upper limits before asking it to allocate either set.
        binomial(big(size(C, 1)), d) <= config.max_cells || throw(_RLimit(
            :geometry_limit, "Vertex enumeration's combinatorial bound exceeds max_cells."))
        nvertices = Polyhedra.npoints(poly)
        binomial(big(nvertices), d + 1) <= config.max_cells || throw(_RLimit(
            :geometry_limit, "Triangulation's combinatorial bound exceeds max_cells."))
        triangles = Polyhedra.triangulation(poly)
        length(triangles) <= config.max_cells || throw(_RLimit(:geometry_limit))
        value = zero(T)
        for simplex in triangles
            points = [Vector(p) for p in Polyhedra.points(simplex)]
            length(points) == d + 1 || throw(_RLimit(:geometry_unresolved))
            value += abs(det(hcat([points[i] - points[1] for i in 2:d+1]...))) / factorial(big(d))
        end
        value
    end
    _r_check_budget(budget)
    value = Float64(exact_volume)
    exact_volume > 0 && iszero(value) && throw(_RLimit(:precision_not_met, "Positive box fraction is below Float64 range."))
    return _RIntegral(value, 0.0, :polytope, :exact, 0)
end

function _r_integral(poly, config, cache, budget)
    !_r_full(poly) && return _RIntegral(0.0, 0.0, :geometry, :exact, 0)
    key = (:integral, _r_key(poly), config)
    relative_target = config.reltol > 0 ? config.reltol / 4 : config.abstol / 8
    if haskey(cache, key)
        previous = cache[key]
        (previous.error <= relative_target * previous.value ||
            previous.evaluations >= 12 * fld(budget.integral_quota, 12)) && return previous
    end
    _r_check_budget(budget)
    result = if !isnothing(config.box)
        config.method === :qmc && throw(_RLimit(:method_unavailable,
            "Finite boxes use deterministic polytope integration; select method=:integration or :deterministic."))
        _r_box_integral(poly, config, budget)
    else
        C, _, _ = get_C_C0_nullity(poly)
        # Unconstrained directions and one-dimensional probabilities are exact;
        # MvNormalCDF itself requires at least two Gaussian variables.
        A = _r_numeric_normals(C)
        angle = config.method === :qmc && rank(A) > 1 ? nothing : _r_low_dimensional_angle(A)
        if !isnothing(angle)
            _RIntegral(angle, 32eps(Float64) * max(angle, eps(Float64)), :analytic, :roundoff, 0)
        elseif config.method === :deterministic
            throw(_RLimit(:method_unavailable))
        else
            for row in eachrow(A)
                row ./= norm(row)
            end
            covariance = A * A'
            rng = Random.MersenneTwister(config.rng_seed)
            total = 0; weighted = 0.0; variance = 0.0
            value = 0.0; error = Inf
            batch = 12_000
            while total == 0 || error > relative_target * value || value <= error
                remaining = min(config.maxevals - budget.evaluations, budget.integral_quota - total)
                remaining >= 12 || break
                _r_check_budget(budget)
                n = 12 * fld(min(batch, remaining), 12)
                p, e = MvNormalCDF.mvnormcdf(covariance, zeros(size(A, 1)), fill(Inf, size(A, 1)); m=n, rng)
                budget.evaluations += n
                isfinite(p) && isfinite(e) && 0 <= p <= 1 && e >= 0 || throw(_RLimit(:integration_unresolved))
                total += n
                weighted += n * p
                variance += (n * e)^2
                value = weighted / total
                error = sqrt(variance) / total
                batch *= 2
            end
            total > 0 || throw(_RLimit(:evaluation_limit))
            # A zero returned by numerical integration is not a geometric zero.
            value > 0 || throw(_RLimit(:integration_unresolved))
            _RIntegral(value, error, :genz_qmc, :statistical, total)
        end
    end
    cache[key] = result
    return result
end

function _r_ratio(numerator::_RIntegral, denominator::_RIntegral, config)
    denominator.value > denominator.error || return REstimate(missing, missing, :denominator_unresolved, :estimated)
    if iszero(numerator.value) && iszero(numerator.error)
        return REstimate(0.0, 0.0, :exact_zero, :exact)
    end
    numerator.value - numerator.error <= denominator.value + denominator.error ||
        return REstimate(missing, missing, :integration_unresolved, :estimated)
    value = clamp(numerator.value / denominator.value, 0.0, 1.0)
    lower = max(0.0, numerator.value - numerator.error) / (denominator.value + denominator.error)
    upper = (numerator.value + numerator.error) / (denominator.value - denominator.error)
    error = max(value - max(0.0, lower), min(1.0, upper) - value)
    kind = numerator.error_kind === :exact && denominator.error_kind === :exact ? :exact :
        numerator.error_kind === :statistical || denominator.error_kind === :statistical ? :statistical : :roundoff
    denominator_tolerance = config.reltol > 0 ? config.reltol : config.abstol
    status = error <= max(config.abstol, config.reltol * value) &&
        denominator.error <= denominator_tolerance * denominator.value ? :converged : :precision_not_met
    return REstimate(value, error, status, kind)
end

function _r_coordinates_snapshot(coordinates::ParameterCoordinates)
    return (; coordinate_system=coordinates.coordinate_system,
        original_symbols=copy(coordinates.original_symbols),
        reduced_symbols=copy(coordinates.reduced_symbols),
        F=copy(coordinates.F), F0=copy(coordinates.F0), basis_kind=coordinates.basis_kind)
end
function _r_coordinates_snapshot(symbols::AbstractVector)
    d = length(symbols)
    return (; coordinate_system=:parameters, original_symbols=copy(symbols),
        reduced_symbols=copy(symbols), F=Matrix{Float64}(I, d, d), F0=zeros(d), basis_kind=:identity)
end

function _r_result(polys, ids, domain, coordinates, version, config, cache; domain_feasible=true)
    config.method === :monte_carlo && return _r_monte_carlo_result(
        polys, ids, domain, coordinates, version, config, cache; domain_feasible)
    budget = _RBudget(0, 0, config.maxevals, time(), config)
    stage = :domain_geometry
    denominator = missing
    integrals = Dict{Int, _RIntegral}()
    per_region = Dict{Int, REstimate}()
    missing_estimate(status) = REstimate(missing, missing, status, :undefined)
    missing_result(status, reason=string(status)) = RResult(missing_estimate(status),
        Dict(id => get(per_region, id, missing_estimate(status)) for id in ids), copy(ids), coordinates, version, config,
        (; numerator=missing, denominator, per_region=copy(integrals), method=:none,
            evaluations=budget.evaluations, stage, elapsed_seconds=time() - budget.started,
            input_regions=length(polys), geometry_cells=budget.cells, reason))
    domain_feasible || return missing_result(:infeasible_domain)
    isempty(coordinates.reduced_symbols) && return missing_result(:zero_dimensional)
    try
        target_domain = _r_target(domain, config)
        _r_full(target_domain) || return missing_result(isempty(target_domain) ? :empty_domain : :zero_denominator)
        stage = :region_geometry
        targets = map(polys) do p
            _r_check_budget(budget)
            _r_target(p, config)
        end
        stage = :union_geometry
        cells = _r_union_cells(targets, budget)
        # Share the request budget among distinct nonanalytic integrals. A hard
        # denominator must not consume all work before any numerator is computed.
        if isnothing(config.box)
            qmc_keys = Set{Any}()
            for p in vcat([target_domain], targets, cells)
                _r_full(p) || continue
                C, _, _ = get_C_C0_nullity(p)
                rank(_r_numeric_normals(C)) > (config.method === :qmc ? 1 : 3) && push!(qmc_keys, _r_key(p))
            end
            budget.integral_quota = fld(config.maxevals, max(1, length(qmc_keys)))
        end
        stage = :denominator_integration
        denominator = _r_integral(target_domain, config, cache, budget)
        stage = :region_integration
        for (id, p) in zip(ids, targets)
            integral = _r_integral(p, config, cache, budget)
            integrals[id] = integral
            per_region[id] = _r_ratio(integral, denominator, config)
        end
        stage = :union_integration
        parts = [_r_integral(p, config, cache, budget) for p in cells]
        methods = unique([p.method for p in parts])
        numerator = _RIntegral(sum(p.value for p in parts; init=0.0), sum(p.error for p in parts; init=0.0),
            length(methods) == 1 ? only(methods) : isempty(methods) ? :geometry : :mixed,
            any(p.error_kind === :statistical for p in parts) ? :statistical :
                any(p.error_kind === :roundoff for p in parts) ? :roundoff : :exact, sum(p.evaluations for p in parts; init=0))
        method = numerator.method === denominator.method ? denominator.method :
            numerator.method === :geometry ? denominator.method : :mixed
        return RResult(_r_ratio(numerator, denominator, config), per_region, copy(ids), coordinates, version, config,
            (; numerator, denominator, per_region=integrals, method, evaluations=budget.evaluations,
                union_cells=length(cells), stage=:complete, elapsed_seconds=time() - budget.started,
                input_regions=length(polys), geometry_cells=budget.cells))
    catch error
        error isa _RLimit || rethrow()
        return missing_result(error.status, error.reason)
    end
end

"""
    calc_R(analysis; regimes=:all, filter=nothing, box=nothing,
           asymptotic=:auto, method=:monte_carlo, samples=100_000, ...)

Compute the union's fraction of the externally allowed parameter domain.
Without a box, use recession-cone angles. With a box, retain affine offsets by
default and use uniform log-volume fractions. Explicit `asymptotic=true` takes
recession cones before intersecting the box. Individual results are returned
in `per_region`. No state multiplicity is inferred from overlap.

The default Monte Carlo method counts membership in the selected union directly,
without pairwise intersections or geometric decomposition. It uses `samples`
(default 100_000) and reports 95% Wilson intervals in
`diagnostics.confidence_intervals`. `error` is the maximum distance from the
sample fraction to its interval endpoints; `error_kind=:sampling`.

Use `method=:integration` for the analytic/polytope/Genz integration backend.
Its `maxevals` (default 10_000_000), `max_cells` (10_000), `abstol` (1e-4), and
`reltol` (0.005) control integration work. Both methods accept `time_limit`
(120 seconds, checked between batches/backend calls) and `rng_seed`.
"""
function calc_R(analysis::RegimeAnalysis; regimes=:all, filter::Union{Nothing, Function}=nothing,
                catalog=:auto, kwargs...)
    _check_analysis_current(analysis)
    _r_check_catalog_selection(catalog, analysis.coordinate_system === :qK ? :binding : :dynamic, regimes)
    ids = _analysis_selected_ids(analysis, regimes; filter)
    constraints = getfield(analysis, :constraints)
    symbols = constraints.parameter_coordinates.reduced_symbols
    config = _r_config(length(symbols); kwargs...)
    cache = getfield(analysis, :cache)
    key = (:result, Tuple(ids), config)
    haskey(cache, key) && return cache[key]
    geometry = _analysis_domain_geometry(constraints)
    polys = [get_polyhedron(analysis[id]) for id in ids]
    result = _r_result(polys, ids, geometry.poly, _r_coordinates_snapshot(constraints.parameter_coordinates), getfield(analysis, :version), config, cache;
        domain_feasible=geometry.feasible)
    _check_analysis_current(analysis)
    # A cold or interrupted request can succeed when retried with the same
    # settings. Its returned result remains a snapshot, not a cached failure.
    if result.status !== :time_limit &&
        !(config.method === :monte_carlo && result.diagnostics.stage === :sampling)
        cache[key] = result
    end
    return result
end

function _r_check_catalog(requested, actual)
    requested === :auto || requested === actual || throw(ArgumentError(
        "The selected object or coordinates use catalog=$actual, incompatible with catalog=$requested."))
end

function _r_regime_catalog(T, binding_components)
    T === Union{} && return :auto
    T <: SteadyStateRegime && return :steady_state
    T <: BindRegime && return binding_components ? :dynamic : :binding
    T <: Union{BncRegime,CatalysisRegime} && return :dynamic
    return :auto
end

# A typed empty collection retains its catalog. A bare integer never identifies one.
function _r_selection_catalog(regimes, binding_components)
    items = regimes isa Union{AbstractVector,Tuple,AbstractSet} ? regimes : (regimes,)
    kind = _r_regime_catalog(eltype(items), binding_components)
    kind === :auto || return kind, false
    eltype(items) <: Integer && return :auto, !isempty(items)
    has_ids = false
    for item in items
        has_ids |= item isa Integer
        next = _r_regime_catalog(typeof(item), binding_components)
        next === :auto && continue
        _r_check_catalog(kind, next)
        kind = next
    end
    return kind, has_ids
end

function _r_check_catalog_selection(requested, actual, regimes)
    _r_check_catalog(requested, actual)
    kind, _ = _r_selection_catalog(regimes, actual === :dynamic)
    _r_check_catalog(kind, actual)
end

"""
    calc_R(model::Bnc; catalog=:auto, coordinates=:auto, regimes=nothing, kwargs...)

A catalytic model measures the physical steady-state catalog by default, including
when it has a reduced `qcat` chart. With both catalytic catalogs available, select
`catalog=:steady_state` or `:dynamic` for integer regime IDs. A binding model or
`coordinates=:qK` selects binding coverage. Regime objects identify their own
catalog. Use `catalog=:dynamic` to select matched pairs by a binding component.
"""
function calc_R(model::Bnc; constraints=nothing, coordinates=:auto, regimes=nothing,
                catalog=:auto, kwargs...)
    catalog isa Symbol && catalog in (:auto, :binding, :steady_state, :dynamic) ||
        throw(ArgumentError("catalog must be :auto, :binding, :steady_state, or :dynamic."))
    chart = coordinates isa ParameterCoordinates ? coordinates.coordinate_system : coordinates
    if chart === :auto && !isnothing(constraints)
        chart = constraints.coordinate_system
    end
    chart isa Symbol && chart in (:auto, :qK, :wKk) ||
        throw(ArgumentError("Model coverage supports :qK and :wKk parameter coordinates."))
    kind, has_ids = _r_selection_catalog(regimes, catalog === :dynamic)
    if catalog === :auto && has_ids && model.catalysis isa CatalysisData && chart !== :qK
        throw(ArgumentError("Integer IDs can name either catalytic catalog. Supply catalog=:steady_state or :dynamic, or pass regime objects."))
    end
    selected = if catalog !== :auto
        catalog
    elseif chart === :qK || isnothing(model.catalysis)
        :binding
    elseif kind !== :auto
        kind
    else
        :steady_state
    end
    _r_check_catalog(kind, selected)
    if selected === :binding
        chart in (:auto, :qK) || throw(ArgumentError(
            "Binding coverage uses :qK. Use catalog=:dynamic for matched pairs selected by binding components."))
        axes = coordinates === :auto ? :qK : coordinates
        analysis = analyze_regimes(model; constraints, coordinates=axes, regimes)
        return calc_R(analysis; kwargs...)
    end
    chart === :qK && throw(ArgumentError("Catalytic coverage uses :wKk coordinates."))
    isnothing(model.catalysis) && throw(ArgumentError("Catalog $selected requires a catalytic model."))
    source = selected === :steady_state ? _steady_catalysis(model) : _dynamic_catalysis(model.catalysis)
    return calc_R(source; constraints, coordinates, regimes, kwargs...)
end

function calc_R(object::Union{BindRegime,CatalysisRegime,BncRegime,CatalysisData};
                constraints=nothing, coordinates=:auto, regimes=nothing, catalog=:auto, kwargs...)
    _r_check_catalog_selection(catalog, object isa BindRegime ? :binding : :dynamic, regimes)
    analysis = analyze_regimes(object; constraints, coordinates, regimes)
    return calc_R(analysis; kwargs...)
end

"""
    calc_R(catalysis::SteadyStateCatalysis; regimes=:all, constraints=nothing, box=nothing, ...)
    calc_R(regime::SteadyStateRegime; ...)
    calc_R(regimes::AbstractVector{SteadyStateRegime}; ...)

Measure the union of the selected physical regimes' closed projections in
`wKk`. The denominator is the externally allowed parameter region. A finite
log-coordinate `box` gives uniform log-volume, and the default without a box
uses recession-cone angles. Overlapping projections count once in `result.R`.

`calc_R(model)` uses the physical catalog of a catalytic model. When it also
has an explicit dynamic chart, use `catalog=:steady_state` for physical IDs.
"""
function calc_R(cn::SteadyStateCatalysis; regimes=nothing, constraints=nothing,
    coordinates=:auto, filter::Union{Nothing,Function}=nothing, catalog=:auto, kwargs...)
    _r_check_catalog_selection(catalog, :steady_state, regimes)
    _steady_catalysis(cn.owner) === cn || throw(ArgumentError("This physical catalysis definition is stale."))
    if coordinates isa ParameterCoordinates
        isnothing(constraints) || throw(ArgumentError("Pass either parameter coordinates or constraints."))
        constraints = parameter_constraints(coordinates)
    elseif !(coordinates in (:auto, :wKk))
        throw(ArgumentError("Physical steady-state coverage uses :wKk coordinates."))
    end
    isnothing(constraints) && (constraints = parameter_constraints(cn; coordinates=:wKk))
    axes = constraints.parameter_coordinates
    (axes.model === cn.bn || axes.model === cn.owner) ||
        throw(ArgumentError("Constraints belong to a different model."))
    axes.coordinate_system === :wKk && axes.original_symbols == wKk_symbol(cn) ||
        throw(ArgumentError("Constraints must use the physical wKk parameter order."))
    cells = get_steady_state_regimes(cn.owner)
    selection = isnothing(regimes) ? :all : regimes isa SteadyStateRegime ? (regimes,) : regimes
    ids = _analysis_selected_ids(cells, selection)
    isnothing(filter) || filter!(id -> filter(cells[id]), ids)
    log_primes = Dict{Int,Rational{BigInt}}()
    polys = [_steady_parameter_poly(cells[id], log_primes) for id in ids]
    return _r_raw_regions(polys, ids; constraints, kwargs...)
end

calc_R(r::SteadyStateRegime; regimes=r, kwargs...) = calc_R(r.network; regimes, kwargs...)
function calc_R(regimes::AbstractVector{SteadyStateRegime}; kwargs...)
    isempty(regimes) && throw(ArgumentError("An empty selection requires calc_R(model; regimes=regimes)."))
    return calc_R(first(regimes).network; regimes, kwargs...)
end

function _r_constraint_map(constraints::ParameterConstraints)
    axes = constraints.parameter_coordinates
    T = Rational{BigInt}
    chart = constraints.equality_chart
    if !isnothing(chart)
        # Correct pivot coordinates in the chart in which the equality solver
        # ran, then compose with the user map. This preserves translated and
        # identified coordinates as well as incidences such as 3a=b.
        F, F0 = T.(chart.F), T.(chart.F0)
        C, b = T.(constraints.C), T.(constraints.C0)
        if chart.original
            b = b + C * F0
            C = C * F
        end
        m = constraints.nullity
        E, e = C[1:m, :], b[1:m]
        basis, offset = T.(chart.basis), T.(chart.offset)
        # Correct only dependent variables for a free-variable chart. For an
        # orthonormal chart move in the row space, orthogonal to the slice.
        _, independent = rref_exact(permutedims(hcat(E, e)))
        if length(independent) == size(basis, 1) - size(basis, 2)
            equations = E[independent, :]
            directions = if isnothing(chart.free_columns)
                transpose(equations)
            else
                pivots = setdiff(1:size(E, 2), chart.free_columns)
                Matrix{T}(I, size(E, 2), size(E, 2))[:, pivots]
            end
            residuals = hcat(equations * basis, equations * offset + e[independent])
            system = equations * directions
            solved, pivots = rref_exact(hcat(system, residuals))
            if pivots == collect(1:size(system, 2))
                correction = directions * solved[:, size(system, 2)+1:end]
                basis -= correction[:, 1:end-1]
                offset -= correction[:, end]
                G = C[m+1:end, :]
                return F * basis, F * offset + F0, G * basis, G * offset + b[m+1:end]
            end
        end
    end
    # Explicit compiled charts and tolerance-based rank reductions retain
    # the parameterization provided by ParameterConstraints.
    return T.(axes.F), T.(axes.F0), T.(constraints.reduced_inequality_C), T.(constraints.reduced_inequality_C0)
end

function _r_raw_regions(polys, ids; constraints=nothing, coordinates=nothing, kwargs...)
    isempty(polys) && isnothing(coordinates) && isnothing(constraints) &&
        throw(ArgumentError("An empty region collection requires coordinates or an analysis with regimes=Int[]."))
    d = isempty(polys) ? (isnothing(constraints) ? length(coordinates) : length(constraints.parameter_coordinates.original_symbols)) : fulldim(first(polys))
    all(fulldim(p) == d for p in polys) || throw(DimensionMismatch("Region dimensions must agree."))
    if isnothing(constraints)
        domain = _steady_rational_poly(zeros(Int, 0, d), Rational{BigInt}[], 0)
        symbols = isnothing(coordinates) ? [Symbol(:y, i) for i in 1:d] : Symbol.(coordinates)
        regions = polys
        feasible = true
    else
        constraints isa ParameterConstraints || throw(ArgumentError("constraints must be ParameterConstraints."))
        length(constraints.parameter_coordinates.original_symbols) == d || throw(DimensionMismatch("Constraints do not match the input parameter space."))
        axes = constraints.parameter_coordinates
        symbols = axes.reduced_symbols
        F, F0, G, g = _r_constraint_map(constraints)
        domain = _steady_rational_poly(G, g, 0)
        feasible = constraints.compatible && (isempty(symbols) ? all(>=(0), g) : !isempty(domain))
        regions = map(polys) do p
            exact = polyhedron(hrep(p), CDDLib.Library(:exact))
            C, b, ne = get_C_C0_nullity(exact)
            _steady_rational_poly(vcat(C * F, G), vcat(b + C * F0, g), ne)
        end
    end
    length(symbols) == (isnothing(constraints) ? d : length(constraints.parameter_coordinates.reduced_symbols)) ||
        throw(DimensionMismatch("Coordinate names must match the independent dimension."))
    config = _r_config(length(symbols); kwargs...)
    snapshot = _r_coordinates_snapshot(isnothing(constraints) ? collect(symbols) : constraints.parameter_coordinates)
    return _r_result(regions, ids, domain, snapshot, UInt64(0), config, Dict{Any, Any}(); domain_feasible=feasible)
end

calc_R(poly::Polyhedron; kwargs...) = _r_raw_regions([poly], [1]; kwargs...)
function calc_R(polys::AbstractVector{<:Polyhedron}; kwargs...)
    return _r_raw_regions(polys, collect(eachindex(polys)); kwargs...)
end
function calc_R(regimes::AbstractVector{<:AbstractRegime}; kwargs...)
    isempty(regimes) && throw(ArgumentError("Use calc_R(analysis; regimes=Int[]) for an empty selection."))
    model = get_binding_network(first(regimes))
    all(get_binding_network(r) === model for r in regimes) || throw(ArgumentError("Selected regimes must belong to the same model."))
    return calc_R(model; regimes, kwargs...)
end
calc_R(C::AbstractMatrix, C0::AbstractVector; nullity::Integer=0, kwargs...) =
    calc_R(_steady_rational_poly(C, _steady_offsets(C0, Dict{Int,Rational{BigInt}}()), nullity); kwargs...)

function calc_R(paths::SIMOPaths; regimes=:all, constraints=nothing, kwargs...)
    ids = regimes === :all ? get_indices(paths) : get_indices(paths, regimes isa Integer ? [regimes] : regimes)
    symbols = _chart_symbols(paths, :qK)
    if !isnothing(constraints)
        constraints.parameter_coordinates.model === get_binding_network(paths) || throw(ArgumentError("Constraints belong to a different model."))
        constraints.parameter_coordinates.original_symbols == symbols || throw(ArgumentError("Path constraints must use the projected path parameter coordinates."))
    end
    return _r_raw_regions(get_polyhedra(paths, ids), ids; constraints, coordinates=symbols, kwargs...)
end
