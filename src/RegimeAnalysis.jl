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
`-1`. `source_singular` inspects the original state mapping. Use `stability=:stable`, `:unstable`,
or `:unknown` to filter on the source physical stability certificate.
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
    stability::Union{Nothing, Symbol}=nothing,
    filter::Union{Nothing, Function}=nothing,
)
    regimes = getfield(_check_analysis_current(analysis), :restricted_regimes)
    _check_stability_filters(analysis.coordinate_system, stable, stability)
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
            _matches_source_stability(rr.regime, stable, stability) &&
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
            item isa Integer ? get_idx(source) == item : source === item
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

_source_coordinates(::Type) = :auto
_source_coordinates(::Type{<:BindRegime}) = :qK
_source_coordinates(::Type{<:Union{SteadyStateCatalysis,SteadyStateRegime}}) = :wKk
_source_coordinates(::Type{Union{}}) = :auto

function _analysis_coordinates(object, constraints, coordinates, regimes, catalog=:auto)
    catalog isa Symbol && catalog in (:auto, :binding, :steady_state) ||
        throw(ArgumentError("catalog must be :binding, :steady_state or :auto."))
    chart = coordinates isa ParameterCoordinates ? coordinates.coordinate_system : coordinates
    chart isa Symbol && chart in (:auto, :qK, :wKk) ||
        throw(ArgumentError("Parameter coordinates must be :qK, :wKk or :auto."))
    selection = regimes isa Union{AbstractVector,Tuple,AbstractSet} ? regimes : (regimes,)
    kind = _source_coordinates(eltype(selection))
    if kind === :auto && !(eltype(selection) <: Integer)
        for x in selection
            next = _source_coordinates(typeof(x))
            next === :auto && continue
            kind in (:auto, next) || throw(ArgumentError("The selection mixes binding and steady-state regimes."))
            kind = next
        end
    end
    for required in (_source_coordinates(typeof(object)), kind,
                     catalog === :auto ? :auto : catalog === :binding ? :qK : :wKk,
                     isnothing(constraints) ? :auto : constraints.coordinate_system)
        required === :auto && continue
        chart in (:auto, required) || throw(ArgumentError("The selected regime, catalog and constraints must use the same parameter coordinates."))
        chart = required
    end
    model = get_binding_network(object)
    chart === :auto && return _has_catalysis(model) ? :wKk : :qK
    chart === :wKk && !_has_catalysis(model) && throw(ArgumentError("Steady-state coverage requires a catalytic model."))
    return chart
end

"""
    analyze_regimes(model; constraints=nothing, coordinates=:auto, regimes=nothing)

Restrict the binding catalog in `:qK` or the physical steady-state catalog in
`:wKk`. Regime objects and supplied constraints select their coordinate family.
An unrestricted catalytic model uses `:wKk`. Singular cells retain their
projected parameter support and original catalog ID.
"""
function analyze_regimes(
    object::Union{Bnc, BindRegime, SteadyStateRegime, SteadyStateCatalysis};
    constraints::Union{Nothing, ParameterConstraints}=nothing,
    coordinates=:auto, regimes=nothing, catalog=:auto,
)
    model = get_binding_network(object)
    object isa SteadyStateCatalysis && object !== model.catalysis &&
        throw(ArgumentError("The physical catalysis definition is stale."))
    source_revision = getfield(model, :_definition_revision)
    resolved = _analysis_coordinates(object, constraints, coordinates, regimes, catalog)
    return _analyze_regimes(object, constraints, coordinates, regimes, resolved, source_revision)
end

function _analyze_regimes(object, constraints::Union{Nothing,ParameterConstraints},
    coordinates, regimes, resolved, source_revision)
    model = get_binding_network(object)
    coordinate_object = coordinates isa ParameterCoordinates ? coordinates : nothing
    isnothing(coordinate_object) || coordinate_object.model === model || throw(ArgumentError(
        "Parameter coordinates belong to a different model.",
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
    sources = AbstractRegime[(resolved === :qK ? get_binding_regimes(model) : get_steady_state_regimes(model))...]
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
        "analyze_regimes supports binding and physical steady-state regimes. Use calc_R(paths) for a projected SIMO path.",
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
