export SteadyStateRegime, get_steady_state_regime, get_steady_state_regimes
export match_regimes!, bnc_regime_diagnostics, get_steady_state_perm
export get_affine_wKk2x, get_C_C0_nullity_xk, get_C_C0_nullity_wKk
export get_C_C0_wKk, get_C0_wKk, get_C_wKk

function _steady_dominance_choices(matrix, log_primes=Dict{Int,Rational{BigInt}}())
    helper = _build_matrix_helper(matrix)
    perms = if all(h -> iszero(h.c0), helper.hyperplanes)
        first(_enumerate_all_regimes(helper))
    else
        weights = _steady_offsets([h.c0 for h in helper.hyperplanes], log_primes)
        # A positive simple cycle weighs at least 1/D and has at most n edges.
        # This margin removes exactly zero/nonpositive cycles in the strict system.
        D = foldl(lcm, denominator.(weights); init=big(1))
        margin = 1 // ((helper.n + 1) * D)
        first(_enumerate_all_regimes(helper, weights, margin, zero(margin)))
    end
    return [(; perm, map=_calc_P_P0(perm, helper), condition=_calc_C_C0(perm, helper))
            for perm in perms]
end

# Preserve rational offsets and their linear relations when evaluating logarithms.
# Each prime is approximated once in BigFloat precision. Eliminating log10(5)
# preserves the exact relation log10(2) + log10(5) = 1 in the rational H-rep.
function _steady_offsets(offsets, log_primes)
    return map(offsets) do offset
        offset isa ExactLogExpr || return Rational{BigInt}(offset)
        value = big(offset.constant)
        for (prime, coefficient) in offset.coeffs
            atom = prime == 5 ? 2 : prime
            log_atom = get!(log_primes, atom) do
                Rational{BigInt}(log10(BigFloat(atom)))
            end
            value += coefficient * (prime == 5 ? 1 - log_atom : log_atom)
        end
        return value
    end
end

function _steady_rational_poly(C, offsets, n_eq)
    rep = hrep(-Matrix{Rational{BigInt}}(C), offsets, BitSet(1:n_eq))
    return polyhedron(rep, CDDLib.Library(:exact))
end

# The strict inequalities admit a common positive slack exactly when the
# lifted closed polyhedron has interior relative to the equality subspace.
function _steady_strict_cell(C, offsets, n_eq)
    E, e, compatible = _independent_compatible_equalities(
        Rational{BigInt}.(C[1:n_eq, :]), offsets[1:n_eq])
    compatible || return false
    size(C, 1) == n_eq && return true
    D = C[(n_eq + 1):end, :]
    n = size(C, 2)
    conditions = [E zeros(Int, size(E, 1), 1); D -ones(Int, size(D, 1), 1); zeros(Int, 1, n) 1]
    rhs = vcat(e, offsets[(n_eq + 1):end], 0)
    poly = _steady_rational_poly(conditions, rhs, size(E, 1))
    return !isempty(poly) && dim(poly) == n + 1 - size(E, 1)
end

# Both K and w are outputs of (x,k) here. Only the flux balances constrain
# feasibility in this chart. Pull back before testing, since rates can be shared.
function _steady_open_cell(C, C0, n_eq; asymptotic=false, log_primes=Dict{Int,Rational{BigInt}}())
    asymptotic || return _steady_strict_cell(C, _steady_offsets(C0, log_primes), n_eq)
    E, e, compatible = _independent_compatible_equalities(C[1:n_eq, :], C0[1:n_eq])
    compatible || return false
    size(C, 1) == n_eq && return true
    system = _StrictJointSystem(
        Matrix{Float64}(E), zeros(size(E, 1), 0), Float64.(e), zeros(0, 0), Float64[],
        Matrix{Float64}(C[(n_eq + 1):end, :]), Float64.(C0[(n_eq + 1):end]),
    )
    return _strict_joint_feasible(system; asymptotic)
end

function _steady_state_regimes(cn::SteadyStateCatalysis)
    gamma = cn.Γ[cn.balance_rows, :]
    result = SteadyStateRegime[]
    any(row -> !any(>(0), row) || !any(<(0), row), eachrow(gamma)) && return result
    if !isempty(gamma)
        # Positive steady fluxes can be rescaled to v >= 1 because Γv = 0 is homogeneous.
        nv = size(gamma, 2)
        support = vcat(gamma, sparse(I, nv, nv))
        _steady_open_cell(support, zeros(Int, size(support, 1)), size(gamma, 1);
                          asymptotic=true) || return result
    end

    log_primes = Dict{Int,Rational{BigInt}}()
    w_choices = _steady_dominance_choices(cn.w_matrix, log_primes)
    flux_choices = _steady_dominance_choices(S_to_S_pos_neg(sparse(gamma)), log_primes)
    flux_map, rate_offsets = get_affine_xk2v(cn)
    n_eq = length(cn.balance_rows)
    pos, neg = 1:n_eq, (n_eq + 1):(2 * n_eq)
    nwK = size(cn.w_matrix, 1) + size(cn.bn.N, 1)
    n, nk = size(cn.bn.N, 2), size(cn.F, 2)
    identity_wK = sparse(I, nwK, nwK)

    for flux in flux_choices
        P, p = flux.map
        difference = P[pos, :] - P[neg, :]
        balance = difference * flux_map
        bias = p[pos] - p[neg] + difference * rate_offsets
        D, d = flux.condition
        flux_condition = D * flux_map
        flux_offset = d + D * rate_offsets
        for w in w_choices
            Pw, pw = w.map
            W, w0 = w.condition
            C = vcat(balance, hcat(W, spzeros(Int, size(W, 1), nk)), flux_condition)
            C0 = vcat(bias, w0, flux_offset)
            _steady_open_cell(C, C0, n_eq; log_primes) || continue

            A = vcat(Pw, cn.bn.N, balance[:, 1:n])
            B = vcat(hcat(identity_wK, spzeros(Int, nwK, nk)),
                     hcat(spzeros(Int, n_eq, nwK), -balance[:, (n + 1):end]))
            offset = vcat(pw, zeros(ExactLogExpr, size(cn.bn.N, 1)), bias)
            _, independent = rref_exact(Matrix{Rational{Int}}(transpose(A)))
            push!(result, SteadyStateRegime(
                cn, length(result) + 1, w.perm, cn.active_fluxes[flux.perm[pos]],
                cn.active_fluxes[flux.perm[neg]], C, C0, A, B, offset, independent,
            ))
        end
    end
    return result
end

get_nullity(rgm::SteadyStateRegime) = size(rgm.A, 2) - length(rgm.independent_rows)
is_singular(rgm::SteadyStateRegime) = get_nullity(rgm) > 0

function _steady_source_poly(rgm::SteadyStateRegime, log_primes)
    offsets = _steady_offsets(rgm.C0_xk, log_primes)
    return _steady_rational_poly(rgm.C_xk, offsets, length(rgm.flux_pos))
end

function get_C_C0_nullity_xk(rgm::SteadyStateRegime; remove_h_redundancy::Bool=false)
    if remove_h_redundancy
        return _polyhedron_to_C_C0_nullity(get_polyhedron(rgm; chart=:xk))
    end
    return rgm.C_xk, rgm.C0_xk, length(rgm.flux_pos)
end

"""Species affine map on the compatible parameter domain of a regular steady-state regime."""
function get_affine_wKk2x(rgm::SteadyStateRegime)
    is_singular(rgm) && throw(ArgumentError("This steady-state regime has no unique species map."))
    rows = rgm.independent_rows
    inverse = sparse(inv(Matrix(rgm.A[rows, :])))
    return inverse * rgm.B[rows, :], -(inverse * rgm.offset[rows])
end

"""Project the closure of the steady-state regime onto log(w,K,k), retaining compatibility equalities."""
function get_C_C0_nullity_wKk(rgm::SteadyStateRegime; remove_h_redundancy::Bool=false)
    if remove_h_redundancy || is_singular(rgm)
        poly = get_polyhedron(rgm; chart=:wKk, canonicalize=remove_h_redundancy)
        return _polyhedron_to_C_C0_nullity(poly)
    end
    n = size(rgm.A, 2)
    nk = size(rgm.network.F, 2)
    nwK = size(rgm.B, 2) - nk
    n_eq = length(rgm.flux_pos)
    D = rgm.C_xk[(n_eq + 1):end, :]
    d = rgm.C0_xk[(n_eq + 1):end]
    Dk = hcat(spzeros(Int, size(D, 1), nwK), D[:, (n + 1):end])
    Dx = D[:, 1:n]

    H, h = get_affine_wKk2x(rgm)
    residual = rgm.A * H - rgm.B
    bias = rgm.A * h + rgm.offset
    # The nonempty source already guarantees compatibility, including exact
    # log identities expressed in different forms. Keep the original offsets.
    _, kept = rref_exact(Matrix{Rational{BigInt}}(transpose(residual)))
    return vcat(residual[kept, :], Dx * H + Dk), vcat(bias[kept], Dx * h + d), length(kept)
end

function _regime_C_C0_nullity(rgm::SteadyStateRegime, chart::Symbol)
    chart in (:auto, :wKk) && return get_C_C0_nullity_wKk(rgm)
    chart === :xk && return get_C_C0_nullity_xk(rgm)
    throw(ArgumentError("Steady-state regimes support the :wKk and :xk charts."))
end

function get_polyhedron(rgm::SteadyStateRegime; chart::Symbol=:wKk, canonicalize::Bool=true)
    log_primes = Dict{Int,Rational{BigInt}}()
    if chart === :wKk
        return _steady_parameter_poly(rgm, log_primes; canonicalize)
    elseif chart === :xk
        poly = _steady_source_poly(rgm, log_primes)
        canonicalize && _poly_normalize!(poly)
        return poly
    end
    throw(ArgumentError("Steady-state regimes support the :wKk and :xk charts."))
end

function Base.show(io::IO, rgm::SteadyStateRegime)
    print(io, "SteadyStateRegime(", rgm.idx, ", w_perm=", rgm.w_perm,
          ", flux_pos=", rgm.flux_pos, ", flux_neg=", rgm.flux_neg, ")")
end

get_bnc_regime(rgm::SteadyStateRegime; kwargs...) = rgm
get_bnc_idx(rgm::SteadyStateRegime) = rgm.idx
get_idx(rgm::SteadyStateRegime) = rgm.idx
get_bnc_perm(rgm::SteadyStateRegime) = (copy(rgm.w_perm), vcat(rgm.flux_pos, rgm.flux_neg))
get_steady_state_perm(args...) = get_bnc_perm(args...)
get_perm(rgm::SteadyStateRegime) = get_bnc_perm(rgm)
get_binding_network(rgm::SteadyStateRegime) = rgm.network.bn
get_catalysis_network(rgm::SteadyStateRegime) = rgm.network
is_feasible(::SteadyStateRegime) = true
ensure_regime_data!(::SteadyStateRegime; affine::Bool=true, conditions::Bool=true) = nothing

function is_asymptotic(rgm::SteadyStateRegime)
    return _steady_open_cell(rgm.C_xk, zeros(ExactLogExpr, length(rgm.C0_xk)),
                             length(rgm.flux_pos); asymptotic=true)
end

function _steady_regime_catalog(model::Bnc)
    return _with_regime_cache_lock(model) do
        if isnothing(model.steady_state_regimes)
            model.steady_state_regimes = _steady_state_regimes(get_catalysis_network(model))
        end
        return model.steady_state_regimes
    end
end

"""Build and cache the physical steady-state dominance catalog."""
function match_regimes!(model::Bnc)
    _steady_regime_catalog(model)
    return nothing
end
ensure_bnc_regimes!(model::Bnc) = match_regimes!(model)

"""Summarize the cached physical steady-state catalog without forcing construction."""
function bnc_regime_diagnostics(model::Bnc)
    return _with_regime_cache_lock(model) do
        catalog = model.steady_state_regimes
        initialized = !isnothing(catalog)
        n_regimes = initialized ? length(catalog) : 0
        n_singular = initialized ? count(is_singular, catalog) : 0
        return (; initialized, n_regimes, n_feasible=n_regimes, n_infeasible=0,
                n_singular, n_nonsingular=n_regimes - n_singular)
    end
end

"""Return the physical steady-state regime with this catalog ID."""
get_steady_state_regime(model::Bnc, id::Integer) = _steady_regime_catalog(model)[id]

"""
    get_steady_state_regimes(model[, ids]; stability=nothing, kwargs...)

List the physical regimes of the conserved totals and selected flux balances.

Pass `stability=:stable`, `:unstable`, or `:unknown` to filter by the regime certificate.
"""
function get_steady_state_regimes(model::Bnc, ids::Union{Nothing,AbstractVector{<:Integer}}=nothing; kwargs...)
    catalog = _steady_regime_catalog(model)
    return get_steady_state_regimes(isnothing(ids) ? catalog : catalog[ids]; kwargs...)
end

function get_steady_state_regimes(rgms::AbstractVector{SteadyStateRegime}; stable=nothing,
                         stability=nothing, max_vertices::Integer=_DEFAULT_STABILITY_MAX_VERTICES,
                         kwargs...)
    isnothing(stable) || throw(ArgumentError(
        "Use stability=:stable, :unstable, or :unknown for physical steady-state regimes."))
    isnothing(stability) || (stability isa Symbol && stability in (:stable, :unstable, :unknown)) ||
        throw(ArgumentError("stability must be :stable, :unstable, or :unknown."))
    max_vertices >= 0 || throw(ArgumentError("max_vertices must be nonnegative."))
    matches = _get_filter(; kwargs...)
    return filter(r -> matches(r) &&
        (isnothing(stability) || regime_stability(r; max_vertices) === stability), rgms)
end

get_bnc_regimes(regimes::AbstractVector{SteadyStateRegime}; kwargs...) =
    get_steady_state_regimes(regimes; kwargs...)
n_bnc_regimes(regimes::AbstractVector{SteadyStateRegime}; kwargs...) =
    length(get_steady_state_regimes(regimes; kwargs...))
