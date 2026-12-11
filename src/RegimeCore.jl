export n_bind_regimes, n_bnc_regimes, get_binding_network, get_catalysis_network, is_feasible
export ensure_binding_regimes!, ensure_bnc_regimes!, ensure_regime_data!
export get_binding_regime, get_binding_regimes, get_binding_perm, get_binding_perms, get_binding_indices
export get_binding_perm_dict, get_binding_regimes_dict, get_binding_index, get_binding_nullities
export get_bnc_regime, get_bnc_regimes, get_bnc_perms, get_bnc_indices, get_bnc_index, get_bnc_nullities
export filter_regimes, filter_regimes_mask, filter_regimes_with_mask
export is_dstable, stability_code
export get_affine_xk2v, get_C_C0_xk, get_C_C0_qKk, get_C_qKk, get_C0_qKk, get_C_C0_nullity_qKk

#========================================================================================#
# Network accessors
#========================================================================================#

"""
    get_binding_network(bnc_or_regime, args...) -> Bnc

Return the binding network associated with a regime or the model itself.
"""
get_binding_network(model::SteadyStateCatalysis) = model.bn
get_binding_network(model::Bnc, args...) = model
get_binding_network(rgm::BindRegime, args...) = rgm.network

get_catalysis_network(model::SteadyStateCatalysis) = model
function get_catalysis_network(model::Bnc, args...)
    isnothing(model.catalysis) && throw(ArgumentError("Model does not contain a catalysis network."))
    return model.catalysis
end
get_catalysis_network(rgm::BindRegime, args...) = get_catalysis_network(rgm.network)
get_affine_xk2v(cn::SteadyStateCatalysis) = (hcat(cn.Π, cn.F), cn.F0)

#========================================================================================#
# Regime cache accessors
#========================================================================================#

@inline is_bind_regimes_built(model::Bnc) = !isnothing(model.BindRegimes)

function _with_regime_cache_lock(f::F, model::Bnc) where {F}
    return lock(f, model._regimes_affine_lock)
end

"""
    ensure_binding_regimes!(model) -> nothing

Compute and cache binding regimes for `model` if they are not already built.
This is the explicit cache-building entry point behind binding regime getters.
"""
function ensure_binding_regimes!(model::AbstractBnc)
    find_all_regimes!(get_binding_network(model))
    return nothing
end

@inline _bind_regimes(model::Bnc) =
    let
        if isnothing(model.BindRegimes)
            error(
                "Model does not contain binding regimes. Please run \"find_all_regimes!($model)\" to compute the binding regimes.",
            )
        end
        return model.BindRegimes
    end

@inline _bind_regimes(args...; kwargs...) =
    _bind_regimes(get_binding_network(args...; kwargs...))

@inline _bind_regimes_data(args...; kwargs...) =
    _bind_regimes(args...; kwargs...).regimes_data

n_bind_regimes(args...; kwargs...) = length(_bind_regimes_data(args...; kwargs...))

n_regimes(rgms::Regimes) = length(rgms.regimes_data)
n_bind_regimes(rgms::Regimes) = n_regimes(rgms)

@inline _bind_regimes_perm_dict(args...; kwargs...) =
    _bind_regimes(args...; kwargs...).regimes_perm_dict

# Properties involving inner struct fields
@inline _bind_regimes_perms(args...; kwargs...) =
    getfield.(_bind_regimes_data(args...; kwargs...), :perm)

@inline _bind_regimes_asymptotic_flag(args...; kwargs...) =
    getfield.(_bind_regimes_data(args...; kwargs...), :is_asymptotic)

function get_binding_perm_dict(args...; kwargs...)
    bn = get_binding_network(args...; kwargs...)
    ensure_binding_regimes!(bn)
    return _bind_regimes_perm_dict(bn)
end
get_binding_regimes_dict(args...; kwargs...) = get_binding_perm_dict(args...; kwargs...)
get_bind_perm_dict(args...; kwargs...) = get_binding_perm_dict(args...; kwargs...)
get_bind_regimes_dict(args...; kwargs...) = get_binding_regimes_dict(args...; kwargs...)

function get_Lcat(model::Bnc)
    if isnothing(model.catalysis)
        @warn "Model does not contain a catalysis network. Returning an empty sparse matrix for Lcat."
        return spzeros(Int, 0, model.n)
    end
    return model.catalysis.w_matrix
end

#========================================================================================#
# Regime object fetchers and data materialization
#========================================================================================#

function get_binding_regime(vtx::BindRegime; inv_info::Bool=true, kwargs...)::BindRegime
    if inv_info
        _materialize_qK_conditions!(vtx)
    else
        _initialize_regime!(vtx)
    end
    return vtx
end

"""Materialize the binding regime's dominance data, affine maps and parameter conditions."""
function ensure_regime_data!(rgm::BindRegime; affine::Bool=true, conditions::Bool=true)
    if affine || conditions
        _materialize_qK_conditions!(rgm)
    else
        _initialize_regime!(rgm)
    end
    return nothing
end

function ensure_regime_data!(rgms::AbstractVector{<:AbstractRegime}; kwargs...)
    foreach(rgm -> ensure_regime_data!(rgm; kwargs...), rgms)
    return nothing
end

function get_binding_regime(model::AbstractBnc, idx::Integer; kwargs...)
    bn = get_binding_network(model)
    ensure_binding_regimes!(bn)
    return get_binding_regime(_bind_regimes_data(bn)[idx]; kwargs...)
end

function get_binding_regime(
    model::AbstractBnc, perm::Union{AbstractVector, Tuple}; kwargs...
)
    bn = get_binding_network(model)
    ensure_binding_regimes!(bn)
    key = eltype(perm) <: Integer ? perm : locate_sym_x.(Ref(bn), perm)
    idx = _bind_regimes_perm_dict(bn)[Tuple(key)]
    return get_binding_regime(_bind_regimes_data(bn)[idx]; kwargs...)
end
function get_binding_regime(model::AbstractBnc, vtx::BindRegime; kwargs...)
    return get_binding_regime(vtx; kwargs...)
end

"""
    get_binding_regime(args...; kwargs...) -> BindRegime

Return a binding regime. This is the maintained full-name API; `get_bind_regime`
is kept as a compatibility alias.
"""
get_bind_regime(args...; kwargs...) = get_binding_regime(args...; kwargs...)

get_bnc_regime(model::Bnc, idx::Integer; kwargs...) = get_steady_state_regime(model, idx)

#========================================================================================#
# Regime identity helpers: permutations and indices
#========================================================================================#

get_binding_perm(args...; kwargs...) = copy(get_binding_regime(args...; kwargs...).perm)

get_bnc_perm(args...; kwargs...) = get_bnc_perm(get_bnc_regime(args...; kwargs...))

function get_binding_perm(Bnc::Bnc, perm::Union{AbstractVector, Tuple}; check::Bool=false)
    key = eltype(perm) <: Integer ? perm : locate_sym_x.(Ref(Bnc), perm)
    check &&
        @assert haskey(get_binding_regimes_dict(Bnc), Tuple(key)) "The given perm is not in Bnc"
    return Int.(collect(key))
end
function get_binding_perm(Bnc::Bnc, idx::Integer; kwargs...)
    return (ensure_binding_regimes!(Bnc); copy(_bind_regimes_data(Bnc)[idx].perm))
end
get_bind_perm(args...; kwargs...) = get_binding_perm(args...; kwargs...)

get_binding_index(args...; kwargs...) = get_binding_regime(args...; kwargs...).idx

get_bnc_index(args...) = get_idx(get_bnc_regime(args...))
get_idx(rgm::BindRegime) = get_binding_index(rgm)

get_idx(model::Bnc, arg; kwargs...) = get_binding_index(model, arg; kwargs...)

get_perm(rgm::BindRegime) = get_binding_perm(rgm)

get_perm(model::Bnc, arg; kwargs...) = get_binding_perm(model, arg; kwargs...)

"""
    get_idx(bnc::Bnc, idx::Integer; check=false) -> Integer

Return the binding regime index, optionally validating it.
"""
function get_binding_index(Bnc::Bnc, idx::T; check::Bool=false) where {T <: Integer}
    check && (ensure_binding_regimes!(Bnc);
    @assert idx ≥ 1 && idx ≤ n_regimes(Bnc) "The given index is out of range.")
    return idx
end
function get_binding_index(Bnc::Bnc, perm::Union{AbstractVector, Tuple}; kwargs...)
    return get_binding_perm_dict(Bnc)[Tuple(get_perm(Bnc, perm))]
end
get_bind_idx(args...; kwargs...) = get_binding_index(args...; kwargs...)

#========================================================================================#
# Regime predicates
#========================================================================================#

get_nullity(rgm::BindRegime) = rgm.nullity

function get_binding_nullity(args...; kwargs...)
    return get_nullity(get_binding_regime(args...; kwargs...))
end
get_bind_nullity(args...; kwargs...) = get_binding_nullity(args...; kwargs...)
get_bnc_nullity(args...; kwargs...) = get_nullity(get_bnc_regime(args...; kwargs...))

is_singular(rgm::BindRegime) = get_nullity(rgm) > 0

is_feasible(::BindRegime) = true

function is_binding_singular(args...; kwargs...)
    return is_singular(get_binding_regime(args...; kwargs...))
end
is_bind_singular(args...; kwargs...) = is_binding_singular(args...; kwargs...)
is_bnc_singular(args...; kwargs...) = is_singular(get_bnc_regime(args...; kwargs...))

is_asymptotic(rgm::BindRegime) = rgm.is_asymptotic

function is_binding_asymptotic(args...; kwargs...)
    return is_asymptotic(get_binding_regime(args...; kwargs...))
end
is_bind_asymptotic(args...; kwargs...) = is_binding_asymptotic(args...; kwargs...)

is_bnc_asymptotic(args...; kwargs...) = is_asymptotic(get_bnc_regime(args...; kwargs...))

"""
Check if given key is valid for regime fetching.
"""
have_perm(model::Bnc, perm::Union{AbstractVector, Tuple}) =
    haskey(get_binding_perm_dict(model), Tuple(get_binding_perm(model, perm)))
function have_perm(model::Bnc, idx::Integer)
    return (ensure_binding_regimes!(model); 1 <= idx <= n_bind_regimes(model))
end

have_perm(model::AbstractBnc, rgm::BindRegime) = get_binding_network(rgm) === model

#========================================================================================#
# Regime filtering and collection fetchers
#========================================================================================#

function _get_filter(;
    singular::Union{Bool, Nothing}=nothing,
    nullity::Union{Integer, Tuple{<:Integer, <:Integer}, Nothing}=nothing,
    max_nullity::Union{Integer, Nothing}=nothing,
    asymptotic::Union{Bool, Nothing}=nothing,
    stable::Union{Bool, Nothing}=nothing,
    feasible::Union{Bool, Nothing}=nothing,
    add_filter::Union{Function, Nothing}=nothing,
)
    judge_asymptotic(x) = isnothing(asymptotic) ||
        is_asymptotic(x) == asymptotic
    function judge_nullity(x)
        if !isnothing(nullity)
            if nullity isa Integer
                get_nullity(x) == nullity
            else
                nullity[1] <= get_nullity(x) <= nullity[2]
            end
        elseif !isnothing(max_nullity)
            get_nullity(x) <= max_nullity
        else
            true
        end
    end
    judge_singular(x) = isnothing(singular) || is_singular(x) == singular
    judge_stable(x) = isnothing(stable) || is_dstable(x) === stable
    judge_feasible(x) = isnothing(feasible) || is_feasible(x) == feasible
    add_filter_func = isnothing(add_filter) ? (x -> true) : add_filter
    return x ->
        judge_asymptotic(x) &&
            judge_nullity(x) &&
            judge_singular(x) &&
            judge_stable(x) &&
            judge_feasible(x) &&
            add_filter_func(x)
end

function _get_mask(rgms::AbstractVector{<:AbstractRegime}; kwargs...)
    filter_func = _get_filter(; kwargs...)
    masks = falses(length(rgms))
    @inbounds for i in eachindex(rgms)
        masks[i] = filter_func(rgms[i])
    end
    return masks
end

function _get_mask(model::AbstractBnc, rgms::AbstractVector; kwargs...)
    bn = get_binding_network(model)
    ensure_binding_regimes!(bn)
    bind_rgms = get_binding_regime.(Ref(bn), rgms)
    return _get_mask(bind_rgms; kwargs...)
end

function get_binding_regimes(rgms::AbstractVector{<:BindRegime}; kwargs...)
    filter_func = _get_filter(; kwargs...)
    return filter(filter_func, rgms)
end

function get_bind_regimes(
    rgms::AbstractVector{<:BindRegime}; return_idx::Bool=false, kwargs...
)
    selected = get_binding_regimes(rgms; kwargs...)
    return return_idx ? get_binding_index.(selected) : selected
end

"""
    get_binding_regimes(bnc::Bnc; singular=nothing, asymptotic=nothing) -> Vector

Return cached `BindRegime`s that satisfy singularity/asymptotic filters.
Use `get_binding_perms` or `get_binding_indices` for permutation/index lists.
"""
function get_binding_regimes(
    Bnc::AbstractBnc, rgms::Union{Nothing, AbstractVector}=nothing; kwargs...
)
    bn = get_binding_network(Bnc)
    ensure_binding_regimes!(bn)
    rgms = isnothing(rgms) ? _bind_regimes_data(bn) : get_binding_regime.(Ref(bn), rgms)
    return get_binding_regimes(rgms; kwargs...)
end

function get_bind_regimes(
    Bnc::AbstractBnc,
    rgms::Union{Nothing, AbstractVector}=nothing;
    return_idx::Bool=false,
    kwargs...,
)
    return if return_idx
        get_binding_indices(Bnc, rgms; kwargs...)
    else
        get_binding_regimes(Bnc, rgms; kwargs...)
    end
end

function filter_regimes_mask(model::Bnc, candidates::AbstractVector; kwargs...)
    bn = get_binding_network(model)
    ensure_binding_regimes!(bn)
    idxs = [get_binding_index(bn, x) for x in candidates]
    rgms = [get_binding_regime(bn, i) for i in idxs]
    return _get_mask(rgms; kwargs...)
end

function filter_regimes(model::Bnc, candidates::AbstractVector; kwargs...)
    mask = filter_regimes_mask(model, candidates; kwargs...)
    return [get_binding_index(get_binding_network(model), x) for x in candidates][mask]
end

function filter_regimes_with_mask(model::Bnc, candidates::AbstractVector; kwargs...)
    mask = filter_regimes_mask(model, candidates; kwargs...)
    selected = [get_binding_index(get_binding_network(model), x) for x in candidates][mask]
    return selected, mask
end

get_bnc_regimes(model::Bnc, ids=nothing; kwargs...) = get_steady_state_regimes(model, ids; kwargs...)
function get_bnc_regimes(cn::SteadyStateCatalysis, ids=nothing; kwargs...)
    cn.bn.catalysis === cn || throw(ArgumentError("This physical catalysis definition is stale."))
    return get_steady_state_regimes(cn.bn, ids; kwargs...)
end

function n_bnc_regimes(model::Bnc; feasible::Union{Bool, Nothing}=true, kwargs...)
    return length(get_bnc_regimes(model; feasible=feasible, kwargs...))
end

get_binding_perms(args...; kwargs...) =
    get_binding_perm.(get_binding_regimes(args...; kwargs...))
get_bind_perms(args...; kwargs...) = get_binding_perms(args...; kwargs...)

get_binding_indices(args...; kwargs...) =
    get_binding_index.(get_binding_regimes(args...; kwargs...))
get_bind_indices(args...; kwargs...) = get_binding_indices(args...; kwargs...)

get_bnc_perms(args...; kwargs...) = get_bnc_perm.(get_bnc_regimes(args...; kwargs...))
get_bnc_indices(args...; kwargs...) = get_bnc_idx.(get_bnc_regimes(args...; kwargs...))

"""
    get_binding_nullities(args...; kwargs...) -> Vector
    get_bnc_nullities(args...; kwargs...) -> Vector

Return nullities for the selected binding or Binding-Catalysis regimes. Keyword
filters are forwarded to the corresponding `get_*_regimes` function.
"""
get_binding_nullities(args...; kwargs...) =
    get_binding_nullity.(get_binding_regimes(args...; kwargs...))
get_bind_nullities(args...; kwargs...) = get_binding_nullities(args...; kwargs...)
function get_bnc_nullities(args...; kwargs...)
    return get_bnc_nullity.(get_bnc_regimes(args...; kwargs...))
end
get_nullities(args...; kwargs...) = get_binding_nullities(args...; kwargs...)

#========================================================================================#
# Affine maps and constraints across coordinate systems
#========================================================================================#

function _append_identity_coordinates(M, M0, n::Integer)
    return blockdiag(M, spdiagm(0 => ones(Int, n))), vcat(M0, zeros(eltype(M0), n))
end

function get_affine_x2q(rgm::BindRegime)
    get_binding_regime(rgm; inv_info=false)
    return rgm.P, rgm.P0
end
function get_affine_x2qK(rgm::BindRegime)
    get_binding_regime(rgm; inv_info=false)
    return rgm.M, rgm.M0
end # Binding is equilibrium
get_affine_xk2qKk(rgm::BindRegime) =
    let
        n_k = length(get_catalysis_network(rgm).k_sym)
        M, M0 = get_affine_x2qK(rgm)
        return _append_identity_coordinates(M, M0, n_k)
    end

get_affine_x2K(rgm::BindRegime) = get_affine_x2K(get_binding_network(rgm))

function get_affine_qK2x(rgm::BindRegime)
    let
        get_binding_regime(rgm; inv_info=true)
        rgm.nullity > 1 && @error("BindRegime's nullity is bigger than 1, cannot get H0")
        rgm.H, rgm.H0
    end
end
get_affine_qKk2xk(rgm::BindRegime) =
    let
        H, H0 = get_affine_qK2x(rgm)
        n_k = length(get_catalysis_network(rgm).k_sym)
        return _append_identity_coordinates(H, H0, n_k)
    end

@inline function _maybe_remove_h_redundancy(
    C::AbstractMatrix{<:Real},
    C0::AbstractVector,
    nullity::Integer=0;
    remove_h_redundancy::Bool=false,
)
    remove_h_redundancy || return C, C0, nullity
    poly = _build_polyhedron_from_C_C0(C, C0, nullity; canonicalize=true)
    isempty(poly) && return _canonical_empty_condition(C, C0)
    return _polyhedron_to_C_C0_nullity(poly)
end

@inline function _maybe_remove_h_redundancy_pair(
    C::AbstractMatrix{<:Real}, C0::AbstractVector; remove_h_redundancy::Bool=false
)
    C_new, C0_new, _ = _maybe_remove_h_redundancy(
        C, C0, 0; remove_h_redundancy=remove_h_redundancy
    )
    return C_new, C0_new
end

function get_C_C0_x(rgm::BindRegime; remove_h_redundancy::Bool=false)
    get_binding_regime(rgm; inv_info=false)
    return _maybe_remove_h_redundancy_pair(
        rgm.C_x, rgm.C0_x; remove_h_redundancy=remove_h_redundancy
    )
end
function get_C_C0_xk(rgm::BindRegime; remove_h_redundancy::Bool=false)
    let
        n_k = length(get_catalysis_network(rgm).k_sym)
        C_x, C0_x = get_C_C0_x(rgm)
        C_xk = hcat(C_x, spzeros(eltype(C_x), size(C_x, 1), n_k))
        return _maybe_remove_h_redundancy_pair(
            C_xk, C0_x; remove_h_redundancy=remove_h_redundancy
        )
    end
end

function get_C_C0_nullity_qK(rgm::BindRegime; remove_h_redundancy::Bool=false)
    get_binding_regime(rgm; inv_info=true)
    return _maybe_remove_h_redundancy(
        rgm.C_qK, rgm.C0_qK, rgm.nullity; remove_h_redundancy=remove_h_redundancy
    )
end

function _regime_C_C0_nullity(rgm::BindRegime, chart::Symbol)
    resolved = chart === :auto ? :qK : chart
    resolved === :qK || throw(
        ArgumentError("Binding regimes currently support `chart=:qK`, got $(repr(chart))."),
    )
    return get_C_C0_nullity_qK(rgm)
end

function get_C_C0_nullity_qKk(rgm::BindRegime; remove_h_redundancy::Bool=false)
    let
        C_qK, C0_qK, nullity = get_C_C0_nullity_qK(rgm)
        n_k = length(get_catalysis_network(rgm).k_sym)
        C = hcat(C_qK, spzeros(eltype(C_qK), size(C_qK, 1), n_k))
        return _maybe_remove_h_redundancy(
            C, C0_qK, nullity; remove_h_redundancy=remove_h_redundancy
        )
    end
end

get_P_P0_x(rgm::BindRegime) = get_affine_x2q(rgm)
get_M_M0(rgm::BindRegime) = get_affine_x2qK(rgm)

get_H_H0(rgm::BindRegime) = get_affine_qK2x(rgm)

get_C_C0_qKk(rgm, args...; kwargs...) = get_C_C0_nullity_qKk(rgm, args...; kwargs...)[1:2]
get_C_qKk(rgm, args...; kwargs...) = get_C_C0_nullity_qKk(rgm, args...; kwargs...)[1]
get_C0_qKk(rgm, args...; kwargs...) = get_C_C0_nullity_qKk(rgm, args...; kwargs...)[2]
get_C_C0_wKk(rgm; kwargs...) = get_C_C0_nullity_wKk(rgm; kwargs...)[1:2]
get_C_wKk(rgm; kwargs...) = get_C_C0_nullity_wKk(rgm; kwargs...)[1]
get_C0_wKk(rgm; kwargs...) = get_C_C0_nullity_wKk(rgm; kwargs...)[2]

function get_P_P0_x(args...; kwargs...)
    return get_P_P0_x(get_binding_regime(args...; inv_info=false, kwargs...))
end
get_P_P0(args...; kwargs...) = get_P_P0_x(args...; kwargs...)
get_P(args...; kwargs...) = get_P_P0_x(args...; kwargs...)[1]
get_P0(args...; kwargs...) = get_P_P0_x(args...; kwargs...)[2]

# dominance matrix with N

function get_M_M0(args...; kwargs...)
    return get_M_M0(get_binding_regime(args...; inv_info=false, kwargs...))
end
get_M(args...) = get_M_M0(args...)[1]
get_M0(args...) = get_M_M0(args...)[2]

# Basic Condition matrix in x space and v space

function get_C_C0_x(args...; remove_h_redundancy::Bool=false, kwargs...)
    return get_C_C0_x(
        get_binding_regime(args...; inv_info=false, kwargs...);
        remove_h_redundancy=remove_h_redundancy,
    )
end
get_C_x(args...; kwargs...) = get_C_C0_x(args...; kwargs...)[1]
get_C0_x(args...; kwargs...) = get_C_C0_x(args...; kwargs...)[2]

function get_C_C0_xk(args...; remove_h_redundancy::Bool=false, kwargs...)
    return get_C_C0_xk(
        get_binding_regime(args...; inv_info=false, kwargs...);
        remove_h_redundancy=remove_h_redundancy,
    )
end

function get_C_C0_nullity_qK(args...; remove_h_redundancy::Bool=false, kwargs...)
    return get_C_C0_nullity_qK(
        get_binding_regime(args...; inv_info=true, kwargs...);
        remove_h_redundancy=remove_h_redundancy,
    )
end
get_C_C0_qK(args...; kwargs...) = get_C_C0_nullity_qK(args...; kwargs...)[1:2]
get_C_qK(args...; kwargs...) = get_C_C0_nullity_qK(args...; kwargs...)[1]
get_C0_qK(args...; kwargs...) = get_C_C0_nullity_qK(args...; kwargs...)[2]

get_C_C0_nullity(args...; kwargs...) = get_C_C0_nullity_qK(args...; kwargs...)
get_C_C0(args...; kwargs...) = (x -> (x[1], x[2]))(get_C_C0_nullity(args...; kwargs...))
get_C(args...; kwargs...) = get_C_C0_nullity(args...; kwargs...)[1]
get_C0(args...; kwargs...) = get_C_C0_nullity(args...; kwargs...)[2]

get_H_H0(args...; kwargs...) = get_H_H0(get_binding_regime(args...; kwargs...))
get_H(args...) = get_H_H0(args...)[1]
get_H0(args...) = get_H_H0(args...)[2]
