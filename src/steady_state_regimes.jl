export SteadyStateRegime

"""A simultaneous dominance choice for the conserved totals and active flux balances."""
struct SteadyStateRegime
    network::SteadyStateCatalysis
    idx::Int
    w_perm::Vector{Int}
    flux_pos::Vector{Int}
    flux_neg::Vector{Int}
    C_xk::SparseMatrixCSC{Rational{Int}, Int}
    C0_xk::Vector{ExactLogExpr}
    # The full rectangular relation is A log(x) = B log(w,K,k) - offset.
    A::SparseMatrixCSC{Rational{Int}, Int}
    B::SparseMatrixCSC{Rational{Int}, Int}
    offset::Vector{ExactLogExpr}
    independent_rows::Vector{Int}
end

function _steady_dominance_choices(matrix)
    helper = _build_matrix_helper(matrix)
    perms, _ = _enumerate_all_regimes(helper)
    return [(; perm, map=_calc_P_P0(perm, helper), condition=_calc_C_C0(perm, helper))
            for perm in perms]
end

# Both K and w are outputs of (x,k) here. Only the flux balances constrain
# feasibility in this chart. Pull back before testing, since rates can be shared.
function _steady_open_cell(C, C0, n_eq; asymptotic=false)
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

    w_choices = _steady_dominance_choices(cn.w_matrix)
    flux_choices = _steady_dominance_choices(S_to_S_pos_neg(sparse(gamma)))
    flux_map = hcat(cn.Π, cn.F)
    n_eq = length(cn.balance_rows)
    pos, neg = 1:n_eq, (n_eq + 1):(2 * n_eq)
    nwK = size(cn.w_matrix, 1) + size(cn.bn.N, 1)
    n, nk = size(cn.bn.N, 2), size(cn.F, 2)
    identity_wK = sparse(I, nwK, nwK)

    for flux in flux_choices
        P, p = flux.map
        difference = P[pos, :] - P[neg, :]
        balance = difference * flux_map
        bias = p[pos] - p[neg] + difference * cn.F0
        D, d = flux.condition
        flux_condition = D * flux_map
        flux_offset = d + D * cn.F0
        for w in w_choices
            Pw, pw = w.map
            W, w0 = w.condition
            C = vcat(balance, hcat(W, spzeros(Int, size(W, 1), nk)), flux_condition)
            C0 = vcat(bias, w0, flux_offset)
            _steady_open_cell(C, C0, n_eq) || continue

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

function get_C_C0_nullity_xk(rgm::SteadyStateRegime; remove_h_redundancy::Bool=false)
    return _maybe_remove_h_redundancy(rgm.C_xk, rgm.C0_xk, length(rgm.flux_pos);
                                      remove_h_redundancy)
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
    n = size(rgm.A, 2)
    nk = size(rgm.network.F, 2)
    nwK = size(rgm.B, 2) - nk
    n_eq = length(rgm.flux_pos)
    D = rgm.C_xk[(n_eq + 1):end, :]
    d = rgm.C0_xk[(n_eq + 1):end]
    Dk = hcat(spzeros(Int, size(D, 1), nwK), D[:, (n + 1):end])
    Dx = D[:, 1:n]

    if is_singular(rgm)
        joint = vcat(hcat(rgm.A, -rgm.B), hcat(Dx, Dk))
        return _poly_project_hrep(joint, vcat(rgm.offset, d), size(rgm.A, 1), 1:n;
                                  canonicalize=remove_h_redundancy)
    end
    H, h = get_affine_wKk2x(rgm)
    residual = rgm.A * H - rgm.B
    bias = rgm.A * h + rgm.offset
    C, C0, neq = _stack_conditions(
        (residual, bias, size(residual, 1)),
        (Dx * H + Dk, Dx * h + d, 0),
    )
    return _maybe_remove_h_redundancy(C, C0, neq; remove_h_redundancy)
end

function get_polyhedron(rgm::SteadyStateRegime; chart::Symbol=:wKk, canonicalize::Bool=true)
    conditions = if chart === :wKk
        get_C_C0_nullity_wKk(rgm)
    elseif chart === :xk
        get_C_C0_nullity_xk(rgm)
    else
        throw(ArgumentError("Steady-state regimes support the :wKk and :xk charts."))
    end
    return get_polyhedron(conditions...; canonicalize)
end

function Base.show(io::IO, rgm::SteadyStateRegime)
    print(io, "SteadyStateRegime(", rgm.idx, ", w_perm=", rgm.w_perm,
          ", flux_pos=", rgm.flux_pos, ", flux_neg=", rgm.flux_neg, ")")
end

get_bnc_regime(rgm::SteadyStateRegime; kwargs...) = rgm
get_bnc_idx(rgm::SteadyStateRegime) = rgm.idx
get_idx(rgm::SteadyStateRegime) = rgm.idx
get_bnc_perm(rgm::SteadyStateRegime) = (copy(rgm.w_perm), vcat(rgm.flux_pos, rgm.flux_neg))
get_fixed_point_perm(rgm::SteadyStateRegime) = get_bnc_perm(rgm)
get_perm(rgm::SteadyStateRegime) = get_bnc_perm(rgm)
get_binding_network(rgm::SteadyStateRegime) = rgm.network.bn
get_catalysis_network(rgm::SteadyStateRegime) = rgm.network
is_feasible(::SteadyStateRegime) = true

function is_asymptotic(rgm::SteadyStateRegime)
    return _steady_open_cell(rgm.C_xk, zeros(ExactLogExpr, length(rgm.C0_xk)),
                             length(rgm.flux_pos); asymptotic=true)
end

function get_bnc_regimes(rgms::AbstractVector{SteadyStateRegime}; stable=nothing,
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

n_bnc_regimes(regimes::AbstractVector{SteadyStateRegime}; kwargs...) =
    length(get_bnc_regimes(regimes; kwargs...))
