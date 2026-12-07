export RegimeAnalysis, analyze_regimes, update_constraints!, calc_R

"""
    RegimeAnalysis

An analysis of a source regime catalog under owned parameter constraints.
Geometry is eager. Measures belong to this analysis and its version, never to
the source regime's legacy volume cache. Use `analysis[id]` for a restricted
regime by its original catalog ID and `get_regimes(analysis)` for all snapshots.
"""
mutable struct RegimeAnalysis
    model::Bnc
    source_regimes::Vector{AbstractRegime}
    constraints::ParameterConstraints
    restricted_regimes::Vector{RestrictedRegime}
    source_revision::UInt64
    version::UInt64
    cache::Dict{Any, Any}
end

function _check_analysis_current(analysis::RegimeAnalysis)
    revision = getfield(getfield(analysis, :model), :_definition_revision)
    revision == getfield(analysis, :source_revision) || throw(ArgumentError(
        "This RegimeAnalysis is stale because its source model changed. Rebuild it with analyze_regimes.",
    ))
    return analysis
end

function Base.getproperty(analysis::RegimeAnalysis, name::Symbol)
    if name in (:restricted_regimes, :regimes)
        _check_analysis_current(analysis)
    end
    name === :regimes && return copy(getfield(analysis, :restricted_regimes))
    name === :parameter_coordinates &&
        return getfield(analysis, :constraints).parameter_coordinates
    name === :coordinate_system && return getfield(analysis, :constraints).coordinate_system
    return getfield(analysis, name)
end
Base.propertynames(::RegimeAnalysis, private::Bool=false) =
    (fieldnames(RegimeAnalysis)..., :regimes, :parameter_coordinates, :coordinate_system)

function Base.getindex(analysis::RegimeAnalysis, id::Integer)
    _check_analysis_current(analysis)
    index = findfirst(rr -> get_idx(rr.regime) == id, getfield(analysis, :restricted_regimes))
    isnothing(index) && throw(KeyError(id))
    return getfield(analysis, :restricted_regimes)[index]
end
Base.length(analysis::RegimeAnalysis) = length(getfield(_check_analysis_current(analysis), :source_regimes))
get_regime(analysis::RegimeAnalysis, id::Integer) = analysis[id]
Base.eltype(::Type{RegimeAnalysis}) = RestrictedRegime
function Base.iterate(analysis::RegimeAnalysis, position::Int=1)
    regimes = getfield(_check_analysis_current(analysis), :restricted_regimes)
    position > length(regimes) && return nothing
    return regimes[position], position + 1
end
Base.filter(predicate, analysis::RegimeAnalysis) = Base.filter(predicate, get_regimes(analysis))

"""
    get_regimes(analysis; feasible=nothing, full_dim=nothing, asymptotic=nothing,
                parameter_codim=nothing, strict_feasible=nothing,
                strict_asymptotic=nothing, boundary_only=nothing,
                source_singular=nothing, stable=nothing, filter=nothing)

Return current restricted snapshots in their source catalog order. Geometry and
dominance filters inspect the constrained support. `parameter_codim` accepts an
integer or inclusive `(minimum, maximum)` pair; an empty support has codimension
`-1`. `source_singular` inspects the original state mapping. The retained
`stable` keyword compares the source regime's `is_dstable` certificate;
`stable=false` does not select regimes that are unstable at every parameter point.
`filter` receives `RestrictedRegime` snapshots and combines with the keyword filters.
"""
function get_regimes(
    analysis::RegimeAnalysis;
    feasible::Union{Nothing, Bool}=nothing,
    full_dim::Union{Nothing, Bool}=nothing,
    asymptotic::Union{Nothing, Bool}=nothing,
    parameter_codim::Union{Nothing, Integer, Tuple{<:Integer, <:Integer}}=nothing,
    strict_feasible::Union{Nothing, Bool}=nothing,
    strict_asymptotic::Union{Nothing, Bool}=nothing,
    boundary_only::Union{Nothing, Bool}=nothing,
    source_singular::Union{Nothing, Bool}=nothing,
    stable::Union{Nothing, Bool}=nothing,
    filter::Union{Nothing, Function}=nothing,
)
    regimes = getfield(_check_analysis_current(analysis), :restricted_regimes)
    return Base.filter(regimes) do rr
        (isnothing(feasible) || rr.feasible === feasible) &&
            (isnothing(full_dim) || rr.full_dim === full_dim) &&
            (isnothing(asymptotic) || rr.asymptotic === asymptotic) &&
            (isnothing(parameter_codim) || (parameter_codim isa Integer ?
                rr.parameter_codim == parameter_codim :
                parameter_codim[1] <= rr.parameter_codim <= parameter_codim[2])) &&
            (isnothing(strict_feasible) || rr.strict_feasible === strict_feasible) &&
            (isnothing(strict_asymptotic) || rr.strict_asymptotic === strict_asymptotic) &&
            (isnothing(boundary_only) || rr.boundary_only === boundary_only) &&
            (isnothing(source_singular) || is_singular(rr.regime) === source_singular) &&
            (isnothing(stable) || is_dstable(rr.regime) === stable) &&
            (isnothing(filter) || filter(rr))
    end
end

function _analysis_selected_ids(sources, selection)
    selection === :all && return sort!(Int[get_idx(rgm) for rgm in sources])
    items = selection isa Union{Integer, AbstractRegime} ? (selection,) : selection

    items isa Union{Tuple, AbstractVector, AbstractSet} || throw(ArgumentError(
        "regimes must be :all, source IDs, regime objects, or a collection of them. Use filter=rr -> ... for predicates.",
    ))
    ids = Int[]
    for item in items
        matches = filter(sources) do source
            if item isa Integer
                get_idx(source) == item
            elseif item isa CatalysisRegime && source isa BncRegime
                get_catalysis_regime(source) === item
            elseif item isa BindRegime && source isa BncRegime
                get_binding_regime(source) === item
            else
                source === item
            end
        end
        isempty(matches) && throw(ArgumentError("A selected regime is not in this analysis's source catalog."))
        append!(ids, Int[get_idx(source) for source in matches])
    end
    return sort!(unique!(ids))
end

function _analysis_snapshot_id(analysis::RegimeAnalysis, snapshot::RestrictedRegime)
    any(rr -> rr === snapshot, getfield(analysis, :restricted_regimes)) || throw(ArgumentError(
        "Select a current snapshot from this analysis, or pass its source ID explicitly."
    ))
    return Int(snapshot.source_index)
end

function _analysis_source_selection(analysis::RegimeAnalysis, selection)
    if selection isa RestrictedRegime
        return _analysis_snapshot_id(analysis, selection)
    elseif selection isa Union{Tuple, AbstractVector, AbstractSet}
        return [item isa RestrictedRegime ? _analysis_snapshot_id(analysis, item) : item
            for item in selection]
    end
    return selection
end

"""Resolve source selectors, then apply a predicate to current restricted geometry."""
function _analysis_selected_ids(
    analysis::RegimeAnalysis, selection; filter::Union{Nothing, Function}=nothing,
)
    _check_analysis_current(analysis)
    normalized = _analysis_source_selection(analysis, selection)
    ids = _analysis_selected_ids(getfield(analysis, :source_regimes), normalized)
    isnothing(filter) && return ids
    return [id for id in ids if filter(analysis[id])]
end

function _analysis_restrictions(sources, constraints; version::UInt64=UInt64(1))
    return RestrictedRegime[_with_analysis_version(
        restrict_regime(source, constraints; coordinates=constraints.coordinate_system), version,
    ) for source in sources]
end

"""
    analyze_regimes(model; constraints=nothing, coordinates=:auto, regimes=nothing)

Build constraint-aware regime geometry in `:qK` for binding and `:wKk` for
binding–catalysis. A standalone `CatalysisRegime` selects the union of all its
matching BNC regimes. Original singular regimes remain in the source catalog.
Named reduced coordinates carry equal Euclidean weight in R-index estimates.

Supported inputs are `Bnc`, `BindRegime`, `CatalysisRegime`, `BncRegime`, and
the model's current `CatalysisData`. In `:wKk`, source IDs refer to the
matched regimes of the explicit dynamic chart. Path objects such as
`SIMOPaths` have a separate, projected parameter space.
"""
function analyze_regimes(
    object::Union{Bnc, BindRegime, CatalysisRegime, BncRegime, CatalysisData};
    constraints::Union{Nothing, ParameterConstraints}=nothing,
    coordinates=:auto, regimes=nothing,
)
    model = get_binding_network(object)
    object isa CatalysisData && object !== get_catalysis_network(model) &&
        throw(ArgumentError(
            "This CatalysisData is no longer the model's current catalysis definition. Pass the current model or its current CatalysisData.",
        ))
    source_revision = getfield(model, :_definition_revision)
    coordinate_object = coordinates isa ParameterCoordinates ? coordinates : nothing
    isnothing(coordinate_object) || coordinate_object.model === model || throw(ArgumentError(
        "Parameter coordinates belong to a different model.",
    ))
    requested = isnothing(coordinate_object) ? coordinates : coordinate_object.coordinate_system
    requested isa Symbol || throw(ArgumentError("coordinates must be a symbol or ParameterCoordinates."))
    resolved = if requested !== :auto
        requested
    elseif !isnothing(constraints)
        constraints.coordinate_system
    elseif object isa BindRegime || !_has_catalysis(model)
        :qK
    else
        :wKk
    end
    resolved in (:qK, :wKk) || throw(ArgumentError("RegimeAnalysis supports :qK and :wKk parameter coordinates."))
    object isa Union{BncRegime, CatalysisRegime, CatalysisData} && resolved !== :wKk && throw(ArgumentError(
        "Birth–death regime analyses require :wKk parameter coordinates.",
    ))
    object isa BindRegime && resolved !== :qK && throw(ArgumentError(
        "Binding regime analyses require :qK parameter coordinates.",
    ))
    owned = if isnothing(constraints)
        _copy_parameter_constraints(parameter_constraints(
            isnothing(coordinate_object) ? parameter_coordinates(model; coordinates=resolved) : coordinate_object,
        ))
    else
        constraints.parameter_coordinates.model === model || throw(ArgumentError("Constraints belong to a different model."))
        constraints.coordinate_system === resolved || throw(ArgumentError("Constraint coordinates do not match the analysis."))
        isnothing(coordinate_object) || throw(ArgumentError("Pass either compiled constraints or a coordinate object, not both."))
        _copy_parameter_constraints(constraints)
    end
    owned.parameter_coordinates.original_symbols == _chart_symbols(model, resolved) || throw(ArgumentError(
        "Constraint parameter symbols do not match the model's current coordinate order.",
    ))
    sources = AbstractRegime[(resolved === :qK ? get_binding_regimes(model) : get_dynamic_regimes(model; feasible=nothing))...]
    if object isa AbstractRegime && !isnothing(regimes)
        _analysis_selected_ids(sources, object)  # The receiver must still belong to its catalog.
    end
    selection = isnothing(regimes) ? (object isa AbstractRegime ? object : :all) : regimes
    ids = Set(_analysis_selected_ids(sources, selection))
    filter!(source -> get_idx(source) in ids, sources)
    restricted = _analysis_restrictions(sources, owned)
    source_revision == getfield(model, :_definition_revision) || throw(ArgumentError(
        "The source model changed while the analysis was being built. Rebuild it with analyze_regimes.",
    ))
    return RegimeAnalysis(
        model, sources, owned, restricted, source_revision, UInt64(1),
        Dict{Any, Any}(),
    )
end

function analyze_regimes(object; kwargs...)
    throw(ArgumentError(
        "analyze_regimes does not support $(typeof(object)). Pass a Bnc, BindRegime, CatalysisRegime, BncRegime, or current CatalysisData. SIMOPaths and other path objects require analysis in their projected parameter space; they are not converted to the parent model's regime catalog.",
    ))
end


"""
    update_constraints!(analysis, constraints)

Build the new restricted geometry before replacing the current version.
Successful updates clear numerical caches. The next calc_R call computes the
requested current fraction; previous results remain versioned snapshots.
"""
function update_constraints!(analysis::RegimeAnalysis, constraints::ParameterConstraints)
    _check_analysis_current(analysis)
    model = getfield(analysis, :model)
    old = getfield(analysis, :constraints)
    constraints.parameter_coordinates.model === model || throw(ArgumentError("Constraints belong to a different model."))
    constraints.coordinate_system === old.coordinate_system || throw(ArgumentError(
        "Updating constraints must preserve the original parameter coordinate family."))
    owned = _copy_parameter_constraints(constraints)
    owned.parameter_coordinates.original_symbols == _chart_symbols(model, owned.coordinate_system) ||
        throw(ArgumentError("Constraint parameter symbols do not match the model's current coordinate order."))
    version = getfield(analysis, :version) + UInt64(1)
    restricted = _analysis_restrictions(getfield(analysis, :source_regimes), owned; version)
    _check_analysis_current(analysis)
    setfield!(analysis, :constraints, owned)
    setfield!(analysis, :restricted_regimes, restricted)
    setfield!(analysis, :version, version)
    empty!(getfield(analysis, :cache))
    return analysis
end
update_constraints!(analysis::RegimeAnalysis; constraints::ParameterConstraints) =
    update_constraints!(analysis, constraints)

function Base.show(io::IO, analysis::RegimeAnalysis)
    stale = getfield(analysis, :source_revision) != getfield(getfield(analysis, :model), :_definition_revision)
    print(io, "RegimeAnalysis(", getfield(analysis, :constraints).coordinate_system, ", ",
        length(getfield(analysis, :source_regimes)), " regimes, version=", getfield(analysis, :version),
        stale ? ", stale)" : ")")
end
