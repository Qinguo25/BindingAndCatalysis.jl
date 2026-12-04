# The solver uses the physical definition shared by every qcat chart.
function _finite_parameters(value, n, label)
    isnothing(value) && n == 0 && return Float64[]
    value isa AbstractVector || throw(ArgumentError("Provide $label as a vector of positive linear values."))
    length(value) == n || throw(DimensionMismatch("Expected $n values in $label."))
    x = Float64.(value)
    all(t -> isfinite(t) && t > 0, x) || throw(ArgumentError("$label must be positive and finite."))
    return x
end

function _finite_monomial(x, powers)
    return prod((x[i]^powers[i] for i in eachindex(x) if !iszero(powers[i])); init=1)
end

function _finite_rates(cn, k)
    logk = log10.(BigFloat.(k))
    return map(axes(cn.F, 1)) do i
        columns, powers = findnz(cn.F[i, :])
        if length(columns) == 1 && isone(only(powers)) && iszero(cn.F0[i])
            return BigFloat(k[only(columns)])
        end
        return exp10(BigFloat(cn.F0[i]) + dot(powers, logk[columns]))
    end
end

# Sum terms with identical kinetic orders before forming a polynomial. A
# balance assembled by subtracting nearly equal rates cannot prove exclusion.
function _finite_balance(cn, row, x, rates, tolerance)
    columns, stoichiometry = findnz(cn.Γ[row, :])
    coefficients = Dict{Tuple{Vararg{Int}},Tuple{BigFloat,BigFloat}}()
    for (j, ν) in zip(columns, stoichiometry)
        powers = Tuple(cn.Π[j, :])
        net, gross = get(coefficients, powers, (zero(BigFloat), zero(BigFloat)))
        term = ν * rates[j]
        coefficients[powers] = (net + term, gross + abs(term))
    end
    uncertain = any(v -> abs(v[1]) <= tolerance * v[2], values(coefficients))
    filter!(entry -> !iszero(first(last(entry))), coefficients)
    isempty(coefficients) && return 0, uncertain
    # Divide out the common Laurent monomial on the positive orthant and
    # scale by a power of two to keep the coefficients representable.
    common = [minimum(p -> p[i], keys(coefficients)) for i in eachindex(x)]
    shift = exponent(maximum(v -> abs(v[1]), values(coefficients)))
    polynomial = 0
    for (powers, (net, _)) in coefficients
        coefficient = Float64(ldexp(net, -shift))
        uncertain |= iszero(coefficient)
        polynomial += coefficient * _finite_monomial(x, powers .- common)
    end
    return polynomial, uncertain
end

function _finite_polynomials(cn, w, K, rates, rows, tolerance)
    x = [HC.ModelKit.Variable(:x, i) for i in 1:cn.bn.n]
    f = HC.ModelKit.Expression[]
    for (i, row) in enumerate(eachrow(cn.w_matrix))
        push!(f, sum((row[j] * x[j] for j in eachindex(x) if !iszero(row[j])); init=0) - w[i])
    end
    for (i, row) in enumerate(eachrow(cn.bn.N))
        push!(f, _finite_monomial(x, max.(row, 0)) - K[i] * _finite_monomial(x, max.(-row, 0)))
    end
    uncertain = false
    for row in rows
        equation, cancellation = _finite_balance(cn, row, x, rates, tolerance)
        push!(f, equation)
        uncertain |= cancellation
    end
    return f, x, uncertain
end

function _finite_report(roots, status, reason, seed; expected_paths=big(0), tracked_paths=0,
                        path_counts=Dict{Symbol,Int}(), singular_paths=0, uncertain_endpoints=0,
                        rejected_candidates=0, duplicate_paths=0)
    sort!(roots; by=r -> Tuple(r.x))
    diagnostics = (; reason, seed, expected_paths, tracked_paths, path_counts, singular_paths,
                   uncertain_endpoints, rejected_candidates, duplicate_paths)
    return (; roots, completeness=status, diagnostics)
end

function _finite_candidate(cn, x, rates, w, K, rows, tolerance, isolation, singular)
    all(t -> isfinite(t) && t > 0, x) || return nothing
    v = Float64.(exp10.(log10.(rates) + cn.Π * log10.(BigFloat.(x))))
    all(t -> isfinite(t) && t > 0, v) || return nothing
    residuals = _finite_root_residuals(cn, x, v, w, K)
    maximum(values(residuals)) <= tolerance || return nothing
    local_dynamics = _finite_root_diagnostics(cn, x, v, rows)
    if singular
        local_dynamics = merge(local_dynamics, (; det_sign=missing, stability=:indeterminate))
    end
    return (; x, v, residuals, isolation, local_dynamics...)
end

"""
    finite_steady_states(model; w, K, k, residual_tol=1e-8, seed=0x5eed, max_paths=nothing)

Find positive finite catalytic equilibria at fixed linear parameter values in
`w_symbol`, `K_symbol`, and `k_symbol` order. Empty blocks may be omitted.
A total-degree polynomial homotopy explores isolated complex roots. Each
positive candidate is checked in the original conservation, binding and
active flux equations. The search uses no dominance or dynamical chart.

The result has `roots`, `completeness` and `diagnostics`. A
`:numerically_complete` result accounts for all expected paths at distinct,
regular, classified endpoints, or excludes positive roots directly. Singular
or unresolved paths, possible families, and an optional path budget give
`:inconclusive`. The reported residuals refer to the input physical model.
"""
function finite_steady_states(model::Bnc; w=nothing, K=nothing, k=nothing,
                              residual_tol::Real=1e-8, seed::Integer=0x5eed,
                              max_paths::Union{Integer,Nothing}=nothing)
    isfinite(residual_tol) && residual_tol > 0 || throw(ArgumentError("residual_tol must be positive and finite."))
    isnothing(max_paths) || max_paths >= 0 || throw(ArgumentError("max_paths must be nonnegative."))
    0 <= seed <= typemax(UInt32) || throw(ArgumentError("seed must fit in UInt32."))
    seed = UInt32(seed)
    cn = _steady_catalysis(model)
    w = _finite_parameters(w, size(cn.w_matrix,1), "w")
    K = _finite_parameters(K, cn.bn.r, "K")
    k = _finite_parameters(k, size(cn.F,2), "k")
    roots = NamedTuple[]
    # A one-sided nonzero balance cannot vanish for strictly positive fluxes.
    for i in cn.balance_rows
        row = cn.Γ[i, :]
        any(>(0), row) && any(<(0), row) ||
            return _finite_report(roots, :numerically_complete, :no_positive_balance, seed)
    end
    rates = _finite_rates(cn, k)
    all(t -> isfinite(t) && t > 0, rates) ||
        return _finite_report(roots, :inconclusive, :rate_out_of_range, seed)
    _, rows = rref_exact(Matrix{Rational{BigInt}}(transpose(cn.Γ)))
    expressions, variables, cancellation = _finite_polynomials(cn, w, K, rates, rows, max(residual_tol, 64eps()))
    length(expressions) == length(variables) ||
        return _finite_report(roots, :inconclusive, :underdetermined, seed)
    nonzero = filter(!iszero, expressions)
    if any(p -> HC.ModelKit.degree(p, variables) == 0, nonzero)
        cancellation && return _finite_report(roots, :inconclusive, :coefficient_cancellation, seed)
        return _finite_report(roots, :numerically_complete, :inconsistent_constant, seed)
    end
    length(nonzero) == length(expressions) ||
        return _finite_report(roots, :inconclusive, :underdetermined, seed)
    system = HC.System(expressions; variables)
    HC.ModelKit.is_homogeneous(system) &&
        return _finite_report(roots, :inconclusive, :scale_invariance, seed)
    degrees = HC.ModelKit.degrees(system)
    expected_paths = prod(BigInt, degrees; init=big(1))
    if expected_paths > typemax(Int) || (!isnothing(max_paths) && expected_paths > max_paths)
        return _finite_report(roots, :inconclusive, :path_limit, seed; expected_paths)
    end

    result = HC.solve(system; start_system=:total_degree, seed, show_progress=false, catch_interrupt=false)
    tracked_paths = HC.ntracked(result)
    paths = HC.path_results(result)
    counts = Dict{Symbol,Int}()
    for path in paths
        counts[path.return_code] = get(counts, path.return_code, 0) + 1
    end
    singular_paths = count(p -> HC.is_success(p) && HC.is_singular(p), paths)
    candidates = HC.results(result)  # One representative per singular endgame cluster.
    uncertain = rejected = duplicates = 0
    if !isempty(candidates)
        certification = HC.certify(system, HC.solution.(candidates); show_progress=false)
        certs = HC.certificates(certification)
        distinct = HC.distinct_certificates(certification)
        duplicates = count(HC.is_success, paths) - length(distinct)
        # Krawczyk intervals distinguish close regular roots without a merge radius.
        for cert in distinct
            HC.is_certified(cert) || continue
            HC.is_complex(cert) && continue
            if !HC.is_positive(cert)
                box = HC.certified_solution_interval(cert)
                any(i -> real(box[i,1]) < 0, 1:length(variables)) || (uncertain += 1)
                continue
            end
            x = real.(HC.solution_approximation(cert))
            root = _finite_candidate(cn, x, rates, w, K, rows, residual_tol, :isolated, false)
            isnothing(root) ? (rejected += 1) : push!(roots, root)
        end
        for (path, cert) in zip(candidates, certs)
            HC.is_certified(cert) && continue
            uncertain += 1
            z = HC.solution(path)
            x = real.(z)
            all(i -> abs(imag(z[i])) <= residual_tol * abs(x[i]), eachindex(x)) || continue
            root = _finite_candidate(cn, x, rates, w, K, rows, residual_tol,
                                     :unresolved, HC.is_singular(path))
            if isnothing(root)
                rejected += 1
            elseif !any(r -> norm(log.(r.x) - log.(x), Inf) <= residual_tol, roots)
                push!(roots, root)
            end
        end
    end
    complete = !cancellation && tracked_paths == length(paths) == expected_paths == get(counts, :success, 0) &&
               singular_paths == 0 && uncertain == 0 && rejected == 0 && duplicates == 0
    reason = cancellation ? :coefficient_cancellation : (complete ? :all_paths_accounted_for : :unresolved_paths)
    return _finite_report(roots, complete ? :numerically_complete : :inconclusive, reason, seed;
                          expected_paths, tracked_paths, path_counts=counts, singular_paths,
                          uncertain_endpoints=uncertain, rejected_candidates=rejected,
                          duplicate_paths=duplicates)
end
