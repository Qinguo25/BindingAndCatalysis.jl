#------------------------------------------------------------------------------
# Legacy entry points. R-measure wrappers delegate to calc_R.
export ParameterChart, parameter_chart, calc_volume, get_volume, get_volumes, R_index
export is_stable

"""
    is_stable(args...; kwargs...)

Deprecated alias for `is_dstable`. The result is a D-stability certificate;
`false` does not establish instability throughout a regime.
"""
function is_stable(args...; kwargs...)
    Base.depwarn(
        "`is_stable` is deprecated; use `is_dstable` for the D-stability certificate. A false result does not imply instability throughout the regime.",
        :is_stable,
    )
    return is_dstable(args...; kwargs...)
end

const ParameterChart = ParameterCoordinates
function parameter_chart(args...; kwargs...)
    Base.depwarn("Use parameter_coordinates instead of parameter_chart.", :parameter_chart)
    return parameter_coordinates(args...; kwargs...)
end
function parameter_chart(object::CatalysisRegime;
    chart=:auto, coordinates=:auto, kwargs...)
    Base.depwarn("Use parameter_coordinates; specify coordinates=:xk to retain the old standalone catalysis coordinates.", :parameter_chart)
    resolved = chart === :auto && coordinates === :auto ? :xk : chart
    return parameter_coordinates(object; chart=resolved, coordinates, kwargs...)
end

function _legacy_R_notice(name::Symbol)
    Base.depwarn(
        "`$name` is deprecated; use calc_R. The return value is now one RResult with .R, .error, and .per_region, not a Volume or vector of Volumes. Regions are measured independently and their union is counted once; omitted contain_overlap never requests first-hit allocation.",
        name,
    )
    return nothing
end

function _legacy_R_method(method)
    if method === :auto
        Base.depwarn(
            "`method=:auto` is deprecated; use method=:integration for automatic integration backend selection. Omit method to use the default Monte Carlo estimate.",
            :calc_R,
        )
        return :integration
    end
    return method
end

function _legacy_R_options(kwargs; default_asymptotic=true)
    _reject_renamed_keywords(kwargs)
    options = Dict{Symbol, Any}(pairs(kwargs))
    haskey(options, :method) && (options[:method] = _legacy_R_method(options[:method]))
    overlap = pop!(options, :contain_overlap, nothing)
    overlap === false && throw(ArgumentError(
        "contain_overlap=false requested order-dependent first-hit allocation. calc_R measures each region and their union; remove this option and use result.per_region or result.R explicitly.",
    ))
    for keyword in (:draws, :batch_size, :confidence_level, :μ, :σ, :regime_judge_tol)
        haskey(options, keyword) && throw(ArgumentError(
            "Legacy sampling keyword `$keyword` has no direct calc_R equivalent. Use samples and rng_seed for Monte Carlo, or method=:integration with abstol, reltol, maxevals, and time_limit. Inspect .error_kind; .error is not a variance.",
        ))
    end
    rebase_K = pop!(options, :rebase_K, false)
    rebase_mat = pop!(options, :rebase_mat, nothing)
    (rebase_K === false && isnothing(rebase_mat)) || throw(ArgumentError(
        "Declare the parameter mapping with parameter_coordinates(...; F=...) and analyze_regimes before calc_R; rebase_K/rebase_mat no longer hide the coordinate metric inside a numerical call.",
    ))
    pop!(options, :recompute, nothing) # No unconfigured source-volume cache is used.
    pop!(options, :show_progress, nothing)
    mode = pop!(options, :mode, nothing)
    if !isnothing(mode)
        haskey(options, :asymptotic) && throw(ArgumentError(
            "Use asymptotic with calc_R instead of specifying both mode and asymptotic.",
        ))
        mode in (:asymptotic_R, :finite_region) || throw(ArgumentError(
            "Use asymptotic=true for recession cones or a box for finite-region R.",
        ))
        options[:asymptotic] = mode === :asymptotic_R
    end
    asymptotic = get!(options, :asymptotic, default_asymptotic)
    sampler = pop!(options, :sampler, :gaussian)
    if sampler === :uniform_box
        haskey(options, :box) &&
            (haskey(options, :log_lower) || haskey(options, :log_upper)) &&
            throw(ArgumentError("Use box=(lower, upper), not both box and legacy log bounds."))
        lower = pop!(options, :log_lower, -6.0)
        upper = pop!(options, :log_upper, 6.0)
        get!(options, :box, (lower, upper))
    elseif sampler === :gaussian
        pop!(options, :log_lower, nothing)
        pop!(options, :log_upper, nothing)
        asymptotic === false && isnothing(get(options, :box, nothing)) && throw(ArgumentError(
            "Finite Gaussian probability is a different measure from finite-region R. Supply an explicit box=(lower, upper) to calc_R, or request asymptotic=true for angular R.",
        ))
    else
        throw(ArgumentError(
            "Legacy sampler=$sampler is not a calc_R method. Use method=:monte_carlo (the default) or method=:integration with the intended constraints and coordinates.",
        ))
    end
    haskey(options, :order) && throw(ArgumentError(
        "Put ordering inequalities in parameter_constraints; calc_R measures the resulting domain in the declared coordinates.",
    ))
    return (; options...)
end

_legacy_volume_object(object) = object
_legacy_volume_object(model::Bnc) = analyze_regimes(model; coordinates=:qK)
_legacy_volume_object(regime::Union{BindRegime, BncRegime}) = analyze_regimes(regime)

function calc_volume(object; kwargs...)
    _legacy_R_notice(:calc_volume)
    options = _legacy_R_options(kwargs)
    return calc_R(_legacy_volume_object(object); options...)
end
function calc_volume(C::AbstractMatrix{<:Real}, C0::AbstractVector{<:Real}; kwargs...)
    _legacy_R_notice(:calc_volume)
    options = _legacy_R_options(kwargs; default_asymptotic=all(iszero, C0))
    return calc_R(get_polyhedron(C, C0); options...)
end
function calc_volume(Cs::AbstractVector{<:AbstractMatrix{<:Real}},
    C0s::AbstractVector{<:AbstractVector{<:Real}}; kwargs...)
    _legacy_R_notice(:calc_volume)
    options = _legacy_R_options(kwargs;
        default_asymptotic=all(C0 -> all(iszero, C0), C0s))
    length(Cs) == length(C0s) || throw(DimensionMismatch("Cs and C0s must have equal length."))
    return calc_R(get_polyhedron.(Cs, C0s); options...)
end

function get_volumes(model::Bnc, regimes::Union{AbstractVector, Nothing}=nothing; kwargs...)
    _legacy_R_notice(:get_volumes)
    options = _legacy_R_options(kwargs)
    selected = isnothing(regimes) ? :all :
        [regime isa AbstractRegime ? regime : get_idx(model, regime) for regime in regimes]
    return calc_R(analyze_regimes(model; coordinates=:qK); regimes=selected, options...)
end
function get_volumes(paths::SIMOPaths, path_ids::Union{AbstractVector, Nothing}=nothing;
    kwargs...)
    _legacy_R_notice(:get_volumes)
    options = _legacy_R_options(kwargs)
    return calc_R(paths; regimes=get_indices(paths, path_ids), options...)
end
function get_volumes(regimes::AbstractVector{<:AbstractRegime}; kwargs...)
    _legacy_R_notice(:get_volumes)
    options = _legacy_R_options(kwargs)
    return calc_R(_legacy_volume_object(regimes); options...)
end
function get_volume(model::Bnc, regime; kwargs...)
    _legacy_R_notice(:get_volume)
    options = _legacy_R_options(kwargs)
    return calc_R(analyze_regimes(model; coordinates=:qK);
        regimes=regime isa AbstractRegime ? regime : get_idx(model, regime), options...)
end
function get_volume(paths::SIMOPaths, path; kwargs...)
    _legacy_R_notice(:get_volume)
    options = _legacy_R_options(kwargs)
    return calc_R(paths; regimes=get_idx(paths, path), options...)
end
function get_volume(regime::Union{BindRegime, BncRegime}; kwargs...)
    _legacy_R_notice(:get_volume)
    options = _legacy_R_options(kwargs)
    return calc_R(analyze_regimes(regime); options...)
end
function R_index(object; kwargs...)
    _legacy_R_notice(:R_index)
    options = _legacy_R_options(kwargs)
    return calc_R(object; options...)
end

function _legacy_compute_R(compute_R::Bool, kwargs)
    options = Dict{Symbol, Any}(pairs(kwargs))
    legacy = false
    for old in (:compute_volume, :show_volume)
        if haskey(options, old)
            legacy = true
            value = pop!(options, old)
            value isa Bool || throw(ArgumentError("$old must be a Bool."))
            Base.depwarn("`$old` is deprecated; use compute_R. Summaries do not compute R by default.", old)
            compute_R && !value && throw(ArgumentError("Conflicting compute_R and $old values."))
            compute_R = value
        end
    end
    return compute_R, legacy && compute_R ? _legacy_R_options(options) : (; options...)
end

function _legacy_path_estimates(estimates, kwargs; plural::Bool)
    options = Dict{Symbol, Any}(pairs(kwargs))
    old, new = plural ? (:volumes, :estimates) : (:volume, :estimate)
    if haskey(options, old)
        isnothing(estimates) || throw(ArgumentError("Specify $new, not both $old and $new."))
        estimates = pop!(options, old)
        Base.depwarn("`$old` is deprecated; pass calc_R results with `$new`.", old)
    end
    values = plural && !isnothing(estimates) ? estimates : (estimates,)
    any(value -> value isa Volume, values) && throw(ArgumentError(
        "Historical Volume values cannot be displayed as current R estimates. Recompute with calc_R and pass its .per_region estimates or union result.",
    ))
    return estimates, (; options...)
end

#------------------------------------------------------------------------------
# Legacy aliases. These remain callable for compatibility, but warn users toward
# the regime/catalysis/SIMO terminology used by the maintained API.
#
# Deprecation policy:
# - SISO aliases are kept for notebook/report compatibility. New code should use
#   SIMO names, but no removal is currently scheduled.
# - Non-SISO legacy aliases are migration shims. They should stay callable
#   through the 1.x maintenance window and can stop being exported in the next
#   breaking release after documentation and examples no longer use them.
#------------------------------------------------------------------------------
const VertexGraph = RegimeGraph
const VertexEdge = RegimeEdge
const SISOPaths = SIMOPaths

const LEGACY_API_DEPRECATION_POLICY = (;
    siso="kept compatibility alias; prefer SIMO names in new code",
    vertex="1.x migration alias; use regime terminology in new code",
    mixed="1.x migration alias; use BNC terminology in new code",
    catalysis_short="1.x migration alias; use full catalysis names in new code",
    qssKk="1.x migration alias; use wKk terminology in new code",
)

@inline function _legacy_api_depwarn(old::Symbol, new::Symbol, category::Symbol)
    policy = getproperty(LEGACY_API_DEPRECATION_POLICY, category)
    Base.depwarn("`$old` is deprecated; use `$new` instead. Policy: $policy.", old)
    return nothing
end

function find_all_vertices(args...; kwargs...)
    (
        _legacy_api_depwarn(:find_all_vertices, :find_all_regimes, :vertex); find_all_regimes(
            args...; kwargs...
        )
    )
end
function find_all_vertices!(args...; kwargs...)
    (
        _legacy_api_depwarn(:find_all_vertices!, :find_all_regimes!, :vertex); find_all_regimes!(
            args...; kwargs...
        )
    )
end

function get_vertices_perm_dict(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_vertices_perm_dict, :get_binding_regimes_dict, :vertex); get_binding_regimes_dict(
            args...; kwargs...
        )
    )
end

function assign_vertex_x(args...; kwargs...)
    (
        _legacy_api_depwarn(:assign_vertex_x, :assign_regime_x, :vertex); assign_regime_x(
            args...; kwargs...
        )
    )
end
function assign_vertex_qK(args...; kwargs...)
    (
        _legacy_api_depwarn(:assign_vertex_qK, :assign_regime_qK, :vertex); assign_regime_qK(
            args...; kwargs...
        )
    )
end
function assign_vertex(args...; kwargs...)
    (
        _legacy_api_depwarn(:assign_vertex, :assign_regime, :vertex); assign_regime(
            args...; kwargs...
        )
    )
end

function _calc_vertices_graph(args...; kwargs...)
    (
        _legacy_api_depwarn(:_calc_vertices_graph, :_calc_regimes_graph, :vertex); _calc_regimes_graph(
            args...; kwargs...
        )
    )
end
function _fulfill_vertices_graph!(args...; kwargs...)
    (
        _legacy_api_depwarn(:_fulfill_vertices_graph!, :_fulfill_regimes_graph!, :vertex); _fulfill_regimes_graph!(
            args...; kwargs...
        )
    )
end
function get_vertices_graph!(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_vertices_graph!, :get_regimes_graph!, :vertex); get_regimes_graph!(
            args...; kwargs...
        )
    )
end

function _vertex_graph_to_sparse(args...; kwargs...)
    (
        _legacy_api_depwarn(:_vertex_graph_to_sparse, :_regime_graph_to_sparse, :vertex); _regime_graph_to_sparse(
            args...; kwargs...
        )
    )
end
function _create_vertex(args...; kwargs...)
    (
        _legacy_api_depwarn(:_create_vertex, :_create_regime, :vertex); _create_regime(
            args...; kwargs...
        )
    )
end
function _is_vertex_graph_neighbor(args...; kwargs...)
    (
        _legacy_api_depwarn(
            :_is_vertex_graph_neighbor, :_is_regime_graph_neighbor, :vertex
        ); _is_regime_graph_neighbor(args...; kwargs...)
    )
end
function _get_vertices_mask(args...; kwargs...)
    (
        _legacy_api_depwarn(:_get_vertices_mask, :_get_regimes_mask, :vertex); _get_regimes_mask(
            args...; kwargs...
        )
    )
end

function get_vertices_neighbor_mat_x(args...; kwargs...)
    (
        _legacy_api_depwarn(
            :get_vertices_neighbor_mat_x, :get_regimes_neighbor_mat_x, :vertex
        ); get_regimes_neighbor_mat_x(args...; kwargs...)
    )
end
function get_vertices_neighbor_mat_qK(args...; kwargs...)
    (
        _legacy_api_depwarn(
            :get_vertices_neighbor_mat_qK, :get_regimes_neighbor_mat_qK, :vertex
        ); get_regimes_neighbor_mat_qK(args...; kwargs...)
    )
end
function get_vertices_neighbor_mat(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_vertices_neighbor_mat, :get_regimes_neighbor_mat, :vertex); get_regimes_neighbor_mat(
            args...; kwargs...
        )
    )
end

function get_vertex(args...; kwargs...)
    (_legacy_api_depwarn(:get_vertex, :get_regime, :vertex); get_regime(args...; kwargs...))
end
function get_vertices(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_vertices, :get_regimes, :vertex); get_regimes(
            args...; kwargs...
        )
    )
end

function n_vertices(args...; kwargs...)
    (_legacy_api_depwarn(:n_vertices, :n_regimes, :vertex); n_regimes(args...; kwargs...))
end
function summary_vertex(args...; kwargs...)
    (
        _legacy_api_depwarn(:summary_vertex, :summary_regime, :vertex); summary_regime(
            args...; kwargs...
        )
    )
end
function get_regimes_perm_dict(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_regimes_perm_dict, :get_binding_regimes_dict, :vertex); get_binding_regimes_dict(
            args...; kwargs...
        )
    )
end

function get_mixed_regime(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_mixed_regime, :get_dynamic_regime, :mixed); get_dynamic_regime(
            args...; kwargs...
        )
    )
end
function get_mixed_regimes(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_mixed_regimes, :get_dynamic_regimes, :mixed); get_dynamic_regimes(
            args...; kwargs...
        )
    )
end
function show_cat_dynamics(args...; kwargs...)
    (
        _legacy_api_depwarn(:show_cat_dynamics, :show_catalysis_dynamics, :catalysis_short); show_catalysis_dynamics(
            args...; kwargs...
        )
    )
end
function show_reduced_cat_dynamics(args...; kwargs...)
    (
        _legacy_api_depwarn(
            :show_reduced_cat_dynamics, :show_reduced_catalysis_dynamics, :catalysis_short
        ); show_reduced_catalysis_dynamics(args...; kwargs...)
    )
end
function show_qcat_expression(args...; kwargs...)
    (
        _legacy_api_depwarn(:show_qcat_expression, :show_expression_qcat, :catalysis_short); show_expression_qcat(
            args...; kwargs...
        )
    )
end
q_para_sym(args...) = begin
    _legacy_api_depwarn(:q_para_sym, :w_sym, :qssKk)
    cn = get_catalysis_network(args...)
    w = w_sym(args...)
    w[(cn.a_w + 1):end]
end
q_ss_sym(args...) = (_legacy_api_depwarn(:q_ss_sym, :w_sym, :qssKk); w_sym(args...))
qssKk_sym(args...) = (_legacy_api_depwarn(:qssKk_sym, :wKk_sym, :qssKk); wKk_sym(args...))
function get_C_C0_nullity_qssKk(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_C_C0_nullity_qssKk, :get_C_C0_nullity_wKk, :qssKk); get_C_C0_nullity_wKk(
            args...; kwargs...
        )
    )
end
function get_C_C0_qssKk(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_C_C0_qssKk, :get_C_C0_wKk, :qssKk); get_C_C0_wKk(
            args...; kwargs...
        )
    )
end
function get_C_qssKk(args...; kwargs...)
    (_legacy_api_depwarn(:get_C_qssKk, :get_C_wKk, :qssKk); get_C_wKk(args...; kwargs...))
end
function get_C0_qssKk(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_C0_qssKk, :get_C0_wKk, :qssKk); get_C0_wKk(
            args...; kwargs...
        )
    )
end
function show_condition_qssKk(args...; kwargs...)
    (
        _legacy_api_depwarn(:show_condition_qssKk, :show_condition_wKk, :qssKk); show_condition_wKk(
            args...; kwargs...
        )
    )
end
function show_ss_condition(args...; kwargs...)
    (
        _legacy_api_depwarn(:show_ss_condition, :show_condition_wKk, :qssKk); show_condition_wKk(
            args...; kwargs...
        )
    )
end

function SISOPaths(args...; kwargs...)
    (_legacy_api_depwarn(:SISOPaths, :SIMOPaths, :siso); SIMOPaths(args...; kwargs...))
end
function get_SISO_graph(args...; kwargs...)
    (
        _legacy_api_depwarn(:get_SISO_graph, :get_SIMO_graph, :siso); get_SIMO_graph(
            args...; kwargs...
        )
    )
end
function SISO_plot(args...; kwargs...)
    (_legacy_api_depwarn(:SISO_plot, :SIMO_plot, :siso); SIMO_plot(args...; kwargs...))
end

# Default binding-network convenience API. These are still maintained because
# many user workflows use `get_regime(model, idx)` for binding regimes.
get_perm(args...; kwargs...) = get_binding_perm(args...; kwargs...)
get_regime(args...; kwargs...) = get_binding_regime(args...; kwargs...)
get_idx(args...; kwargs...) = get_binding_index(args...; kwargs...)
get_nullity(args...; kwargs...) = get_binding_nullity(args...; kwargs...)
is_singular(args...; kwargs...) = is_binding_singular(args...; kwargs...)
is_asymptotic(args...; kwargs...) = is_binding_asymptotic(args...; kwargs...)
function get_regimes(args...; return_idx::Bool=false, kwargs...)
    return if return_idx
        get_binding_indices(args...; kwargs...)
    else
        get_binding_regimes(args...; kwargs...)
    end
end
get_perms(args...; kwargs...) = get_binding_perms(args...; kwargs...)
get_indices(args...; kwargs...) = get_binding_indices(args...; kwargs...)
n_binding_regimes(rgms::Regimes) = n_bind_regimes(rgms)
n_regimes(model::Bnc) = n_bind_regimes(model)
n_regimes(model::CatalysisData) = n_catalysis_regimes(model)

export get_binding_regime,
    get_perm,
    get_regimes_perm_dict,
    get_regime,
    get_idx,
    get_nullity,
    is_singular,
    is_asymptotic
export find_all_vertices, find_all_vertices!, get_vertices_perm_dict
export VertexGraph, VertexEdge
export assign_vertex_x, assign_vertex_qK, assign_vertex
export get_vertices_graph!,
    get_vertices_neighbor_mat_x, get_vertices_neighbor_mat_qK, get_vertices_neighbor_mat
export get_vertex, get_vertices
export n_vertices, summary_vertex
export get_regimes_perm_dict
export get_mixed_regime, get_mixed_regimes
export SISOPaths, get_SISO_graph, SISO_plot
export q_para_sym, q_ss_sym, qssKk_sym
export get_C_C0_nullity_qssKk, get_C_C0_qssKk, get_C_qssKk, get_C0_qssKk
export show_cat_dynamics,
    show_reduced_cat_dynamics, show_qcat_expression, show_condition_qssKk, show_ss_condition
