export ParameterCoordinates, ParameterConstraints, RestrictedRegime
export parameter_coordinates
export parameter_constraints, restrict_polyhedron, restrict_regime, restrict_regimes
export is_full_dimensional, stable_regime_intersections, multistability_profile
export multistability_R_index

using Clarabel: Clarabel
using JuMP: JuMP
import MathOptInterface as MOI

"""
    ParameterCoordinates

Affine parameter coordinates for a constrained analysis.

The original log-parameter vector `z` is represented by reduced log coordinates `y` as

```text
z = F * y + F0
```

`F` has full column rank. The coordinate name does not imply a one-to-one map
from parameters to steady states.
The common accessors `.coordinate_system` and `.parameter_coordinates` return
the coordinate-system symbol and this coordinate object, respectively.
"""
struct ParameterCoordinates
    model::Bnc
    coordinate_system::Symbol
    original_symbols::Vector{Symbol}
    reduced_symbols::Vector{Symbol}
    F::Matrix{Float64}
    F0::Vector{Float64}
    basis_kind::Symbol
    notes::Vector{String}

    function ParameterCoordinates(
        model::Bnc,
        coordinate_system::Symbol,
        original_symbols::AbstractVector,
        reduced_symbols::AbstractVector,
        F::AbstractMatrix{<:Real},
        F0::AbstractVector{<:Real},
        basis_kind::Symbol,
        notes::AbstractVector{<:AbstractString},
    )
        basis_kind in (:identity, :identified_parameters, :provided,
            :free_variables, :orthonormal, :composed) || throw(ArgumentError(
            "Unsupported parameterization metadata.",
        ))
        original = Symbol.(original_symbols)
        reduced = Symbol.(reduced_symbols)
        matrix = Matrix{Float64}(F)
        offset = Float64.(F0)
        size(matrix) == (length(original), length(reduced)) || throw(
            ArgumentError("F dimensions must match original_symbols and reduced_symbols."),
        )
        length(offset) == length(original) ||
            throw(ArgumentError("F0 length must match original_symbols."))
        length(unique(original)) == length(original) ||
            throw(ArgumentError("original_symbols must be unique."))
        length(unique(reduced)) == length(reduced) ||
            throw(ArgumentError("reduced_symbols must be unique."))
        all(isfinite, matrix) && all(isfinite, offset) ||
            throw(ArgumentError("F and F0 must contain only finite values."))
        n_reduced = size(matrix, 2)
        (n_reduced == 0 || rank(matrix) == n_reduced) ||
            throw(ArgumentError("F must have full column rank."))
        return new(
            model, coordinate_system, original, reduced, matrix, offset, basis_kind, String.(notes)
        )
    end
end

function Base.getproperty(coordinates::ParameterCoordinates, sym::Symbol)
    if sym === :basis
        return getfield(coordinates, :F)
    elseif sym === :offset
        return getfield(coordinates, :F0)
    elseif sym === :symbols
        return getfield(coordinates, :original_symbols)
    elseif sym === :chart || sym === :coordinates
        return getfield(coordinates, :coordinate_system)
    elseif sym === :parameter_coordinates
        return coordinates
    end
    return getfield(coordinates, sym)
end

Base.propertynames(::ParameterCoordinates, private::Bool=false) =
    (fieldnames(ParameterCoordinates)..., :chart, :coordinates, :basis, :offset,
        :symbols, :parameter_coordinates)

function _show_parameter_axes(io::IO, symbols)
    print(io, '[')
    for i in 1:min(length(symbols), 6)
        i > 1 && print(io, ", ")
        print(io, symbols[i])
    end
    length(symbols) > 6 && print(io, ", …")
    print(io, ']')
end

function Base.show(io::IO, coordinates::ParameterCoordinates)
    print(io, "ParameterCoordinates(", coordinates.coordinate_system,
        ", ", length(coordinates.original_symbols), " → ", length(coordinates.reduced_symbols),
        ", axes=")
    _show_parameter_axes(io, coordinates.reduced_symbols)
    print(io, ", basis=", coordinates.basis_kind,
        ", shifted=", any(!iszero, coordinates.F0), ")")
end
Base.show(io::IO, ::MIME"text/plain", coordinates::ParameterCoordinates) = show(io, coordinates)

"""
    ParameterConstraints

Analysis-time constraints in parameter coordinates such as `:qK` or `:wKk`.

`parameter_coordinates` owns the affine map and coordinate names. Input rows
`C` and `C0` use `source_symbols`; their first `nullity` rows are equalities.
Equalities are absorbed into the affine map. Compiled inequalities in its
independent coordinates are stored in `reduced_inequality_C/C0`.
"""
struct ParameterConstraints
    parameter_coordinates::ParameterCoordinates
    C::Matrix{Float64}
    C0::Vector{Float64}
    nullity::Int
    source_symbols::Vector{Symbol}
    reduced_inequality_C::Matrix{Float64}
    reduced_inequality_C0::Vector{Float64}
    compatible::Bool
    residual::Float64
    notes::Vector{String}
    # Original chart and equality solution, before floating-point composition.
    # Used to preserve exact incidences when restricting rational polyhedra.
    equality_chart::Union{Nothing,NamedTuple}
end

ParameterConstraints(coordinates, C, C0, nullity, symbols, G, g, compatible, residual, notes) =
    ParameterConstraints(coordinates, C, C0, nullity, symbols, G, g, compatible, residual, notes, nothing)

function Base.getproperty(constraints::ParameterConstraints, sym::Symbol)
    coordinates = getfield(constraints, :parameter_coordinates)
    sym in (:coordinates, :chart, :coordinate_system) && return coordinates.coordinate_system
    sym === :parameter_chart && return coordinates
    sym === :model && return coordinates.model
    sym === :symbols && return coordinates.original_symbols
    sym === :basis && return coordinates.F
    sym === :offset && return coordinates.F0
    sym === :reduced_symbols && return coordinates.reduced_symbols
    sym === :basis_kind && return coordinates.basis_kind
    nlt = getfield(constraints, :nullity)
    sym === :equality_C && return @view getfield(constraints, :C)[1:nlt, :]
    sym === :equality_C0 && return @view getfield(constraints, :C0)[1:nlt]
    sym === :inequality_C && return @view getfield(constraints, :C)[(nlt + 1):end, :]
    sym === :inequality_C0 && return @view getfield(constraints, :C0)[(nlt + 1):end]
    return getfield(constraints, sym)
end

Base.propertynames(::ParameterConstraints, private::Bool=false) =
    (fieldnames(ParameterConstraints)..., :coordinate_system, :coordinates, :chart,
        :parameter_chart, :model, :symbols, :basis, :offset, :reduced_symbols, :basis_kind,
        :equality_C, :equality_C0, :inequality_C, :inequality_C0)

function Base.show(io::IO, constraints::ParameterConstraints)
    coordinates = constraints.parameter_coordinates
    print(io, "ParameterConstraints(", constraints.coordinate_system,
        ", ", length(coordinates.original_symbols), " → ", length(coordinates.reduced_symbols),
        ", equalities=", constraints.nullity,
        ", inequalities=", size(constraints.C, 1) - constraints.nullity,
        ", compatible=", constraints.compatible, ", axes=")
    _show_parameter_axes(io, coordinates.reduced_symbols)
    print(io, ')')
end
Base.show(io::IO, ::MIME"text/plain", constraints::ParameterConstraints) = show(io, constraints)

"""Copy analysis inputs while retaining the identity of their source model."""
function _copy_parameter_constraints(constraints::ParameterConstraints)
    coordinates = constraints.parameter_coordinates
    owned = ParameterCoordinates(
        coordinates.model, coordinates.coordinate_system, coordinates.original_symbols,
        coordinates.reduced_symbols, coordinates.F, coordinates.F0,
        coordinates.basis_kind, coordinates.notes,
    )
    return ParameterConstraints(
        owned, copy(constraints.C), copy(constraints.C0), constraints.nullity,
        copy(constraints.source_symbols), copy(constraints.reduced_inequality_C),
        copy(constraints.reduced_inequality_C0), constraints.compatible,
        constraints.residual, copy(constraints.notes), deepcopy(constraints.equality_chart),
    )
end

"""
    RestrictedRegime

Diagnostic result for a regime restricted by `ParameterConstraints`.

`feasible`, `dim`, and `full_dim` describe the weak closure obtained by
intersecting the parent regime closure with the parameter coordinates.
`strict_feasible` and `strict_asymptotic` retain the open dominance-cell
semantics. They are `nothing` only when restricting a raw `Polyhedron`, whose
rows do not carry dominance provenance.
"""
struct RestrictedRegime
    regime::Any
    constraints::ParameterConstraints
    C::Matrix{Float64}
    C0::Vector{Float64}
    nullity::Int
    poly::Union{Polyhedron, Nothing}
    feasible::Bool
    dim::Int
    strict_feasible::Union{Bool, Nothing}
    strict_asymptotic::Union{Bool, Nothing}
    reason::Symbol
    recession_dim::Int
    source_info::NamedTuple
    analysis_version::UInt64
end

function _restriction_source_info(regime)
    if !(regime isa Union{BindRegime, BncRegime})
        return (;
            index=nothing, nullity=nothing, binding_nullity=nothing,
            feasible=nothing, asymptotic=nothing,
            stable=nothing, stability_source=nothing, definition_revision=nothing,
            labels=nothing,
        )
    end
    model = get_binding_network(regime)
    binding = regime isa BindRegime ? regime : get_binding_regime(regime)
    return (;
        index=get_idx(regime),
        nullity=get_nullity(regime),
        binding_nullity=get_nullity(binding),
        feasible=is_feasible(regime),
        asymptotic=is_asymptotic(regime),
        stable=regime isa BncRegime ? getfield(regime, :is_dstable) : nothing,
        stability_source=regime isa BncRegime ? hbd_source(regime) : nothing,
        definition_revision=model._definition_revision,
        labels=dominance_labels(regime),
    )
end

function _with_analysis_version(rr::RestrictedRegime, version::Integer)
    values = map(name -> getfield(rr, name), fieldnames(RestrictedRegime)[1:end-1])
    return RestrictedRegime(values..., UInt64(version))
end

function Base.getproperty(rr::RestrictedRegime, name::Symbol)
    name in (:coordinates, :coordinate_system, :chart) &&
        return getfield(rr, :constraints).coordinate_system
    name === :parameter_coordinates && return getfield(rr, :constraints).parameter_coordinates
    name === :ambient_dim && return size(rr.parameter_coordinates.F, 2)
    name === :full_dim && return rr.feasible && rr.dim == rr.ambient_dim
    name === :asymptotic && return rr.feasible && rr.recession_dim == rr.dim
    name === :boundary_only && return isnothing(rr.strict_feasible) ? nothing :
        rr.feasible && !rr.strict_feasible
    name === :source && return getfield(rr, :regime)
    name === :parameter_codim && return rr.feasible ? rr.ambient_dim - rr.dim : -1
    name === :source_nullity && return getfield(rr, :source_info).nullity
    name === :source_index && return getfield(rr, :source_info).index
    name === :labels && return getfield(rr, :source_info).labels
    name === :state && return getfield(rr, :source_info)
    if name === :geometry
        return (; rr.feasible, rr.ambient_dim, rr.dim, rr.parameter_codim,
            rr.full_dim, rr.recession_dim, rr.asymptotic)
    elseif name === :dominance
        return (; rr.strict_feasible, rr.strict_asymptotic, rr.boundary_only)
    end
    return getfield(rr, name)
end

Base.propertynames(::RestrictedRegime, private::Bool=false) = (
    fieldnames(RestrictedRegime)..., :coordinates, :coordinate_system, :chart,
    :parameter_coordinates, :ambient_dim, :full_dim, :asymptotic, :boundary_only,
    :source, :parameter_codim,
    :source_nullity, :source_index, :labels, :state, :geometry, :dominance,
)

is_feasible(rr::RestrictedRegime) = rr.feasible
is_asymptotic(rr::RestrictedRegime) = rr.asymptotic
is_full_dimensional(rr::RestrictedRegime) = rr.full_dim
get_idx(rr::RestrictedRegime) = rr.source_index
dominance_labels(rr::RestrictedRegime) = rr.labels
function get_nullity(rr::RestrictedRegime)
    isnothing(rr.source_nullity) && throw(ArgumentError(
        "A raw polyhedron has no state-map nullity; use parameter_codim for parameter geometry.",
    ))
    return rr.source_nullity
end
is_singular(rr::RestrictedRegime) = get_nullity(rr) > 0
get_C_C0_nullity(rr::RestrictedRegime) = (rr.C, rr.C0, rr.nullity)
get_polyhedron(rr::RestrictedRegime) = isnothing(rr.poly) ?
    _build_polyhedron_from_C_C0(zeros(1, rr.ambient_dim), [-1.0]) : rr.poly

function Base.show(io::IO, rr::RestrictedRegime)
    print(io, "RestrictedRegime(", rr.coordinate_system, ", feasible=", rr.feasible,
        ", dim=", rr.dim, "/", rr.ambient_dim, ", recession_dim=", rr.recession_dim,
        ", asymptotic=", rr.asymptotic, ", source_nullity=", rr.source_nullity, ")")
end
Base.show(io::IO, ::MIME"text/plain", rr::RestrictedRegime) = show(io, rr)

function _has_catalysis(model::Bnc)
    return !isnothing(model.catalysis)
end

function _constraint_coordinate_keyword(chart::Symbol, coordinates::Symbol)
    chart !== :auto && coordinates !== :auto && chart !== coordinates && throw(
        ArgumentError("chart and coordinates must name the same parameter coordinates."),
    )
    return coordinates === :auto ? chart : coordinates
end

function _resolve_constraint_coordinates(obj, coordinates::Symbol)
    coordinates !== :auto && return coordinates
    obj isa Union{BncRegime, CatalysisRegime} && return :wKk
    obj isa BindRegime && return :qK
    model = get_binding_network(obj)
    return _has_catalysis(model) ? :wKk : :qK
end

function _chart_symbols(obj, chart::Symbol)
    if chart === :qK
        return qK_symbol(obj)
    elseif chart === :qKk
        return qKk_symbol(obj)
    elseif chart === :wKk
        return wKk_symbol(obj)
    elseif chart === :xk
        return xk_symbol(obj)
    end
    throw(ArgumentError("Unsupported constraint chart $(repr(chart))."))
end

_constraint_symbol(x::Symbol) = x
_constraint_symbol(x::Num) = Symbol(x.val.name)
_constraint_symbol(x) = Symbol(x)

function _constraint_index(symbols::AbstractVector{Symbol}, item)
    if item isa Integer
        idx = Int(item)
    else
        target = _constraint_symbol(item)
        idx = findfirst(==(target), symbols)
        isnothing(idx) && throw(
            ArgumentError(
                "Unknown constraint symbol $(repr(target)). Available symbols are $(repr(symbols)).",
            ),
        )
    end
    1 <= idx <= length(symbols) ||
        throw(ArgumentError("Constraint index $idx is out of range 1:$(length(symbols))."))
    return idx
end

function _empty_constraint_matrix(n::Int)
    return zeros(Float64, 0, n), Float64[]
end

function _constraint_items(items)
    isnothing(items) && return Any[]
    items isa AbstractVector && return collect(items)
    items isa Tuple && return collect(items)
    return [items]
end

function _row_difference(symbols::AbstractVector{Symbol}, left, right; sign::Float64=1.0)
    row = zeros(Float64, length(symbols))
    row[_constraint_index(symbols, left)] += sign
    row[_constraint_index(symbols, right)] -= sign
    return row
end

function _constraint_equalities(symbols::AbstractVector{Symbol}, equalities)
    rows = Vector{Vector{Float64}}()
    biases = Float64[]
    for item in _constraint_items(equalities)
        if item isa Pair
            push!(rows, _row_difference(symbols, item.first, item.second))
            push!(biases, 0.0)
        elseif item isa Tuple && length(item) == 3
            op_symbol = item[2] isa Symbol ? item[2] : Symbol(item[2])
            op_symbol in (Symbol("=="), Symbol("=")) ||
                throw(ArgumentError("Equality tuple operator must be :==."))
            push!(rows, _row_difference(symbols, item[1], item[3]))
            push!(biases, 0.0)
        else
            throw(
                ArgumentError(
                    "Equality constraints must be `left => right` or `(left, :==, right)`."
                ),
            )
        end
    end
    isempty(rows) && return _empty_constraint_matrix(length(symbols))
    return reduce(vcat, transpose.(rows)), biases
end

function _constraint_inequalities(symbols::AbstractVector{Symbol}, inequalities)
    rows = Vector{Vector{Float64}}()
    biases = Float64[]
    notes = String[]
    for item in _constraint_items(inequalities)
        item isa Tuple && length(item) == 3 ||
            throw(ArgumentError("Inequality constraints must be `(left, op, right)`."))

        left, op, right = item
        left_symbol, left_offset = _constraint_affine_operand(left)
        right_symbol, right_offset = _constraint_affine_operand(right)
        op_symbol = op isa Symbol ? op : Symbol(op)
        row, bias = if op_symbol in (:<, :<=)
            _row_difference(symbols, right_symbol, left_symbol), right_offset - left_offset
        elseif op_symbol in (:>, :>=)
            _row_difference(symbols, left_symbol, right_symbol), left_offset - right_offset
        else
            throw(
                ArgumentError(
                    "Unsupported inequality operator $(repr(op)). Use :<, :<=, :>, or :>=.",
                ),
            )
        end
        push!(rows, row)
        push!(biases, bias)
        op_symbol in (:<, :>) && push!(
            notes,
            "Strict inequality $(repr(item)) is represented as a closed halfspace for volume calculations.",
        )
    end
    isempty(rows) && return (_empty_constraint_matrix(length(symbols))..., notes)
    return reduce(vcat, transpose.(rows)), biases, notes
end

function _constraint_affine_operand(operand)
    operand isa Tuple || return operand, 0.0
    length(operand) == 2 && operand[2] isa Real || throw(ArgumentError(
        "An affine inequality operand must be (symbol, log_offset).",
    ))
    offset = Float64(operand[2])
    isfinite(offset) || throw(ArgumentError("Inequality log offsets must be finite."))
    return operand[1], offset
end

function _constraint_map_pairs(map)
    isnothing(map) && return Pair[]
    if map isa AbstractDict
        return collect(pairs(map))
    elseif map isa AbstractVector || map isa Tuple
        return collect(map)
    end
    return [map]
end

function _constraint_groups_pairs(groups)
    isnothing(groups) && return Pair[]
    groups isa AbstractDict && return collect(pairs(groups))
    groups isa AbstractVector && return collect(groups)
    groups isa Tuple && return collect(groups)
    return [groups]
end

function _identified_parameter_map(symbols::AbstractVector{Symbol}, map, groups)
    mapping = Dict(sym => sym for sym in symbols)
    assignments = Dict{Symbol, Symbol}()

    function assign!(old_symbol, reduced)
        if haskey(assignments, old_symbol) && assignments[old_symbol] != reduced
            throw(ArgumentError(
                "Parameter $(repr(old_symbol)) has conflicting map/groups assignments.",
            ))
        end
        assignments[old_symbol] = reduced
        mapping[old_symbol] = reduced
    end

    for item in _constraint_groups_pairs(groups)
        item isa Pair || throw(
            ArgumentError("Constraint groups must be `new_symbol => old_symbols` pairs."),
        )
        reduced = _constraint_symbol(item.first)
        for old in _constraint_items(item.second)
            old_symbol = _constraint_symbol(old)
            old_symbol in symbols || throw(
                ArgumentError(
                    "Unknown grouped constraint symbol $(repr(old_symbol)). Available symbols are $(repr(symbols)).",
                ),
            )
            assign!(old_symbol, reduced)
        end
    end

    for item in _constraint_map_pairs(map)
        item isa Pair || throw(
            ArgumentError("Constraint map must use `old_symbol => new_symbol` pairs.")
        )
        old_symbol = _constraint_symbol(item.first)
        old_symbol in symbols || throw(
            ArgumentError(
                "Unknown mapped constraint symbol $(repr(old_symbol)). Available symbols are $(repr(symbols)).",
            ),
        )
        assign!(old_symbol, _constraint_symbol(item.second))
    end

    return mapping
end

function _unique_mapped_symbols(symbols::AbstractVector{Symbol}, mapping)
    reduced = Symbol[]
    for sym in symbols
        target = mapping[sym]
        target in reduced || push!(reduced, target)
    end
    return reduced
end

function _has_parameter_identification(map, groups)
    return !isempty(_constraint_map_pairs(map)) ||
           !isempty(_constraint_groups_pairs(groups))
end

function _parameter_coordinates_from_map(
    model::Bnc, coordinate_system::Symbol, symbols::AbstractVector{Symbol}, map, groups, reduced_symbols;
    F0=nothing,
)
    mapping = _identified_parameter_map(symbols, map, groups)
    resolved_reduced_symbols = if isnothing(reduced_symbols)
        _unique_mapped_symbols(symbols, mapping)
    else
        _constraint_symbol.(collect(reduced_symbols))
    end

    F = zeros(Float64, length(symbols), length(resolved_reduced_symbols))
    for (i, sym) in pairs(symbols)
        target = mapping[sym]
        j = findfirst(==(target), resolved_reduced_symbols)
        isnothing(j) && throw(
            ArgumentError(
                "Mapped symbol $(repr(target)) is not present in reduced_symbols $(repr(resolved_reduced_symbols)).",
            ),
        )
        F[i, j] = 1.0
    end

    return ParameterCoordinates(
        model,
        coordinate_system,
        collect(symbols),
        resolved_reduced_symbols,
        F,
        _parameter_offset(F0, length(symbols)),
        :identified_parameters,
        String[],
    )
end

function _parameter_offset(F0, n::Int)
    isnothing(F0) && return zeros(Float64, n)
    F0 isa AbstractArray || throw(ArgumentError("F0 must be a vector of log-coordinate offsets."))
    offset = Float64.(vec(F0))
    length(offset) == n ||
        throw(ArgumentError("F0 length must match the number of original parameter symbols."))
    all(isfinite, offset) || throw(ArgumentError("F0 must contain only finite values."))
    return offset
end

function _parameter_coordinates_from_matrix(
    model::Bnc,
    coordinate_system::Symbol,
    symbols::AbstractVector{Symbol};
    F,
    F0=nothing,
    reduced_symbols=nothing,
)
    F_mat = Matrix{Float64}(F)
    size(F_mat, 1) == length(symbols) || throw(
        ArgumentError(
            "F must have $(length(symbols)) rows for coordinate_system $(repr(coordinate_system)), got $(size(F_mat, 1)).",
        ),
    )

    F0_vec = _parameter_offset(F0, length(symbols))

    resolved_reduced_symbols = if isnothing(reduced_symbols)
        [Symbol(:theta_, i) for i in 1:size(F_mat, 2)]
    else
        _constraint_symbol.(collect(reduced_symbols))
    end
    length(resolved_reduced_symbols) == size(F_mat, 2) ||
        throw(ArgumentError("reduced_symbols length must match the number of F columns."))

    return ParameterCoordinates(
        model,
        coordinate_system,
        collect(symbols),
        resolved_reduced_symbols,
        F_mat,
        F0_vec,
        :provided,
        String[],
    )
end

"""
    parameter_coordinates(model; coordinates=:auto, map=nothing, groups=nothing)
    parameter_coordinates(model; coordinates=:auto, F, F0=zeros(...), reduced_symbols)

Build affine log-parameter coordinates `old = F * new + F0`. `F` must have full
column rank; a matrix with no columns specifies a fixed parameter point.

`map` uses `old_symbol => new_symbol` pairs. `groups` uses
`new_symbol => old_symbols` pairs. Unmapped original symbols are kept as
independent reduced symbols. `F0` is always an additive offset in the original
log-coordinate order, including identity and identified-parameter maps.
`F` cannot be combined with nonempty `map` or `groups`.

Without `F`, `map`, or `groups`, `reduced_symbols` relabels the identity axes
positionally and must have the original length. It does not infer a permutation
from names. With `map` or `groups`, it sets the column order of the mapped names.
"""
function parameter_coordinates(
    obj;
    chart::Symbol=:auto,
    coordinates::Symbol=:auto,
    map=nothing,
    groups=nothing,
    F=nothing,
    F0=nothing,
    reduced_symbols=nothing,
)
    model = get_binding_network(obj)
    requested_coordinates = _constraint_coordinate_keyword(chart, coordinates)
    coordinate_system = _resolve_constraint_coordinates(obj, requested_coordinates)
    symbols = _chart_symbols(obj, coordinate_system)

    if !isnothing(F)
        _has_parameter_identification(map, groups) && throw(ArgumentError(
            "Explicit F cannot be combined with nonempty map or groups.",
        ))
        return _parameter_coordinates_from_matrix(
            model,
            coordinate_system,
            symbols;
            F=F,
            F0=F0,
            reduced_symbols=reduced_symbols,
        )
    end

    if !_has_parameter_identification(map, groups)
        eye = Matrix{Float64}(I, length(symbols), length(symbols))
        names = isnothing(reduced_symbols) ? collect(symbols) :
            _constraint_symbol.(collect(reduced_symbols))
        return ParameterCoordinates(
            model,
            coordinate_system,
            collect(symbols),
            names,
            eye,
            _parameter_offset(F0, length(symbols)),
            :identity,
            String[],
        )
    end

    return _parameter_coordinates_from_map(
        model, coordinate_system, symbols, map, groups, reduced_symbols; F0=F0,
    )
end

function _matrix_constraints(C, C0, nullity::Integer, n::Int)
    if isnothing(C)
        isnothing(C0) || throw(ArgumentError("C0 was provided without C."))
        return zeros(Float64, 0, n), Float64[], 0
    end

    C_mat = Matrix{Float64}(C)
    size(C_mat, 2) == n || throw(
        ArgumentError(
            "C must have $n columns for the selected coordinates, got $(size(C_mat, 2))."
        ),
    )

    C0_vec = if isnothing(C0)
        zeros(Float64, size(C_mat, 1))
    else
        Float64.(vec(C0))
    end
    length(C0_vec) == size(C_mat, 1) ||
        throw(ArgumentError("C0 length must match the number of rows in C."))
    all(isfinite, C_mat) && all(isfinite, C0_vec) ||
        throw(ArgumentError("C and C0 must contain only finite values."))
    0 <= nullity <= size(C_mat, 1) ||
        throw(ArgumentError("nullity must be between 0 and the number of rows in C."))
    return C_mat, C0_vec, Int(nullity)
end

function _affine_subspace(
    E::AbstractMatrix{<:Real}, e0::AbstractVector{<:Real}; atol::Real=1e-10
)
    n = size(E, 2)
    if size(E, 1) == 0
        return zeros(Float64, n), Matrix{Float64}(I, n, n), true, 0.0
    end

    E64 = Matrix{Float64}(E)
    e064 = Float64.(vec(e0))
    F = svd(E64; full=true)
    scale = isempty(F.S) ? 0.0 : maximum(F.S)
    rank_tol = max(Float64(atol), eps(Float64) * max(size(E64)...) * scale)
    rnk = count(>(rank_tol), F.S)

    offset = if rnk == 0
        zeros(Float64, n)
    else
        Matrix(F.Vt')[1:n, 1:rnk] *
            ((F.U[:, 1:rnk]' * (-e064)) ./ F.S[1:rnk])
    end
    residual = norm(E64 * offset + e064)
    compatible = residual <= max(Float64(atol), 100 * eps(Float64) * max(1.0, norm(e064)))
    basis = rnk == 0 ? Matrix{Float64}(I, n, n) : Matrix(F.Vt')[1:n, (rnk + 1):n]
    return offset, basis, compatible, residual
end

function _constraint_affine_subspace(
    E::AbstractMatrix{<:Real},
    e0::AbstractVector{<:Real};
    basis::Symbol=:free_variables,
    atol::Real=1e-10,
)
    basis in (:free_variables, :orthonormal) || throw(
        ArgumentError("Equality basis must be :free_variables or :orthonormal."),
    )
    tolerance = Float64(atol)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("atol must be finite and nonnegative."))
    n = size(E, 2)
    if basis === :orthonormal
        offset, matrix, compatible, residual = _affine_subspace(E, e0; atol=tolerance)
        return (; offset, matrix, compatible, residual, free_columns=nothing)
    end

    coefficients = Matrix{Float64}(E)
    biases = Float64.(e0)
    pivot_columns = Int[]
    pivot_row = 1
    scale = isempty(coefficients) ? 0.0 : maximum(abs, coefficients)
    rank_tolerance = max(tolerance, eps(Float64) * max(size(E)..., 1) * scale)
    for column in 1:n
        pivot_row > size(coefficients, 1) && break
        candidates = abs.(@view coefficients[pivot_row:end, column])
        pivot_value, relative_row = findmax(candidates)
        pivot_value > rank_tolerance || continue
        selected_row = pivot_row + relative_row - 1
        if selected_row != pivot_row
            coefficients[[pivot_row, selected_row], :] =
                coefficients[[selected_row, pivot_row], :]
            biases[pivot_row], biases[selected_row] = biases[selected_row], biases[pivot_row]
        end
        divisor = coefficients[pivot_row, column]
        coefficients[pivot_row, :] ./= divisor
        biases[pivot_row] /= divisor
        for row in axes(coefficients, 1)
            row == pivot_row && continue
            multiplier = coefficients[row, column]
            coefficients[row, :] .-= multiplier .* coefficients[pivot_row, :]
            biases[row] -= multiplier * biases[pivot_row]
        end
        push!(pivot_columns, column)
        pivot_row += 1
    end

    free_columns = setdiff(collect(1:n), pivot_columns)
    offset = zeros(Float64, n)
    matrix = zeros(Float64, n, length(free_columns))
    for (j, column) in enumerate(free_columns)
        matrix[column, j] = 1.0
    end
    for (row, column) in enumerate(pivot_columns)
        offset[column] = -biases[row]
        matrix[column, :] = -coefficients[row, free_columns]
    end
    residual = norm(E * offset + e0)
    compatible = residual <= max(
        tolerance, 100 * eps(Float64) * max(1.0, norm(e0))
    )
    return (; offset, matrix, compatible, residual, free_columns)
end

function _reduce_constraint_rows(C, C0, coordinates::ParameterCoordinates, symbols::Symbol)
    if symbols === :reduced
        return C, C0
    elseif symbols === :original
        return C * coordinates.F, C * coordinates.F0 + C0
    end
    throw(ArgumentError("Constraint symbols must be `:reduced` or `:original`."))
end

function _composed_basis_kind(parent::Symbol, equality_rows::Int, basis::Symbol)
    equality_rows == 0 && return parent
    parent === :identity && return basis
    return :composed
end

function _parameter_constraints_from_coordinates(
    coordinate_object::ParameterCoordinates;
    C=nothing,
    C0=nothing,
    nullity::Integer=0,
    equalities=nothing,
    inequalities=nothing,
    symbols::Symbol=:reduced,
    basis::Symbol=:free_variables,
    atol::Real=1e-10,
)
    source_symbols = if symbols === :reduced
        coordinate_object.reduced_symbols
    elseif symbols === :original
        coordinate_object.original_symbols
    else
        throw(ArgumentError("Constraint symbols must be `:reduced` or `:original`."))
    end

    eq_C, eq_C0 = _constraint_equalities(source_symbols, equalities)
    ineq_C, ineq_C0, notes = _constraint_inequalities(source_symbols, inequalities)
    mat_C, mat_C0, mat_nullity = _matrix_constraints(C, C0, nullity, length(source_symbols))

    mat_eq_C = mat_C[1:mat_nullity, :]
    mat_eq_C0 = mat_C0[1:mat_nullity]
    mat_ineq_C = mat_C[(mat_nullity + 1):end, :]
    mat_ineq_C0 = mat_C0[(mat_nullity + 1):end]

    equality_C_source = vcat(eq_C, mat_eq_C)
    equality_C0_source = vcat(eq_C0, mat_eq_C0)
    inequality_C_source = vcat(ineq_C, mat_ineq_C)
    inequality_C0_source = vcat(ineq_C0, mat_ineq_C0)

    equality_C_y, equality_C0_y = _reduce_constraint_rows(
        equality_C_source, equality_C0_source, coordinate_object, symbols
    )
    inequality_C_y, inequality_C0_y = _reduce_constraint_rows(
        inequality_C_source, inequality_C0_source, coordinate_object, symbols
    )

    subspace = _constraint_affine_subspace(
        equality_C_y, equality_C0_y; basis=basis, atol=atol
    )
    y_offset, y_basis = subspace.offset, subspace.matrix

    final_basis = coordinate_object.F * y_basis
    final_offset = coordinate_object.F * y_offset + coordinate_object.F0
    reduced_inequality_C = inequality_C_y * y_basis
    reduced_inequality_C0 = inequality_C_y * y_offset + inequality_C0_y
    rank_reduction = length(coordinate_object.reduced_symbols) - size(y_basis, 2)
    final_reduced_symbols = if rank_reduction == 0
        coordinate_object.reduced_symbols
    elseif basis === :free_variables
        coordinate_object.reduced_symbols[subspace.free_columns]
    else
        [Symbol(:theta_, i) for i in 1:size(final_basis, 2)]
    end
    basis_kind = _composed_basis_kind(coordinate_object.basis_kind, rank_reduction, basis)
    final_coordinates = ParameterCoordinates(
        coordinate_object.model,
        coordinate_object.coordinate_system,
        coordinate_object.original_symbols,
        final_reduced_symbols,
        final_basis,
        final_offset,
        basis_kind,
        coordinate_object.notes,
    )

    C_full = vcat(equality_C_source, inequality_C_source)
    C0_full = vcat(equality_C0_source, inequality_C0_source)

    return ParameterConstraints(
        final_coordinates,
        C_full,
        C0_full,
        size(equality_C_y, 1),
        copy(source_symbols),
        reduced_inequality_C,
        reduced_inequality_C0,
        subspace.compatible,
        subspace.residual,
        vcat(coordinate_object.notes, notes),
        rank_reduction == 0 ? nothing : (;
            F=copy(coordinate_object.F), F0=copy(coordinate_object.F0),
            original=symbols === :original, basis=y_basis, offset=y_offset,
            free_columns=subspace.free_columns),
    )
end

"""
    parameter_constraints(coordinates::ParameterCoordinates; inequalities=nothing, symbols=:reduced)
    parameter_constraints(model; coordinates=:auto, C=nothing, C0=nothing, nullity=0,
                          equalities=nothing, inequalities=nothing)

Build an analysis-time constraint object. Matrix constraints use the package
condition convention: the first `nullity` rows are equalities and later rows are
inequalities.

Equality elimination uses `basis=:free_variables` by default: pivot columns are
chosen in source-coordinate order and the remaining parameter names and scales
are retained. `basis=:orthonormal` requests an SVD basis with generated names.
Inequalities alone preserve the parameter axes. Input matrix columns are named
by `source_symbols`; `symbols` always names the original parameter coordinates.

An inequality operand can be `(symbol, log_offset)`, meaning the symbol's
base-10 logarithm plus an already-logarithmic offset. For example,
`inequalities=[(:K3, :<=, (:K2, log10(3/4)))]` represents
`log10(K3) <= log10(K2) + log10(3/4)`. Offsets are never logarithmized again.

When the first argument is a `ParameterCoordinates`, constraints are interpreted in
the reduced coordinates by default. Use `symbols=:original` to write them in the
original coordinates and pull them back through the affine map.
"""
function parameter_constraints(
    coordinate_object::ParameterCoordinates;
    C=nothing,
    C0=nothing,
    nullity::Integer=0,
    equalities=nothing,
    inequalities=nothing,
    symbols::Symbol=:reduced,
    basis::Symbol=:free_variables,
    atol::Real=1e-10,
)
    return _parameter_constraints_from_coordinates(
        coordinate_object;
        C=C,
        C0=C0,
        nullity=nullity,
        equalities=equalities,
        inequalities=inequalities,
        symbols=symbols,
        basis=basis,
        atol=atol,
    )
end

function parameter_constraints(
    obj;
    chart::Symbol=:auto,
    coordinates::Symbol=:auto,
    C=nothing,
    C0=nothing,
    nullity::Integer=0,
    equalities=nothing,
    inequalities=nothing,
    map=nothing,
    groups=nothing,
    F=nothing,
    F0=nothing,
    reduced_symbols=nothing,
    constraint_symbols::Symbol=:original,
    basis::Symbol=:free_variables,
    atol::Real=1e-10,
)
    coordinate_object = parameter_coordinates(
        obj;
        chart=chart,
        coordinates=coordinates,
        map=map,
        groups=groups,
        F=F,
        F0=F0,
        reduced_symbols=reduced_symbols,
    )
    return parameter_constraints(
        coordinate_object;
        C=C,
        C0=C0,
        nullity=nullity,
        equalities=equalities,
        inequalities=inequalities,
        symbols=constraint_symbols,
        basis=basis,
        atol=atol,
    )
end

function _pullback_constraints(C, C0, nullity::Integer, constraints::ParameterConstraints)
    return _poly_pullback_hrep(
        C,
        C0,
        nullity,
        constraints.parameter_coordinates.F,
        constraints.parameter_coordinates.F0;
        inequality_C=constraints.reduced_inequality_C,
        inequality_C0=constraints.reduced_inequality_C0,
    )
end

struct _StrictJointSystem
    link_state::Matrix{Float64}
    link_parameter::Matrix{Float64}
    link_offset::Vector{Float64}
    nonstrict_parameter::Matrix{Float64}
    nonstrict_offset::Vector{Float64}
    dominance_state::Matrix{Float64}
    dominance_offset::Vector{Float64}
end

function _strict_joint_system(
    state_map,
    state_offset,
    parameter_map,
    parameter_offset,
    dominance_state,
    dominance_offset,
    constraints::ParameterConstraints,
)
    A = Float64.(Matrix(state_map))
    A0 = Float64.(vec(state_offset))
    Z = Float64.(Matrix(parameter_map))
    Z0 = Float64.(vec(parameter_offset))
    D = Float64.(Matrix(dominance_state))
    D0 = Float64.(vec(dominance_offset))

    size(A, 1) == length(A0) ||
        throw(DimensionMismatch("State-link offsets must match state-link rows."))
    size(Z, 1) == size(A, 1) ||
        throw(DimensionMismatch("State and parameter link maps must have the same rows."))
    size(Z, 1) == length(Z0) ||
        throw(DimensionMismatch("Parameter-link offsets must match parameter-link rows."))
    size(Z, 2) == size(constraints.parameter_coordinates.F, 1) || throw(
        DimensionMismatch("The parameter-link map does not match the parameter coordinates.")
    )
    size(D, 2) == size(A, 2) ||
        throw(DimensionMismatch("Dominance rows must use the joint-system state chart."))
    size(D, 1) == length(D0) ||
        throw(DimensionMismatch("Dominance offsets must match dominance rows."))

    link_parameter = Z * constraints.parameter_coordinates.F
    link_offset = A0 - (Z * constraints.parameter_coordinates.F0 + Z0)
    return _StrictJointSystem(
        A,
        link_parameter,
        link_offset,
        Matrix{Float64}(constraints.reduced_inequality_C),
        Float64.(constraints.reduced_inequality_C0),
        D,
        D0,
    )
end

function _strict_joint_system(
    rgm::BindRegime, constraints::ParameterConstraints, coordinate_system::Symbol
)
    coordinate_system === :qK ||
        throw(ArgumentError("Binding strictness is only defined in the `:qK` coordinate_system."))
    state_map, state_offset = get_affine_x2qK(rgm)
    dominance_state, dominance_offset = get_C_C0_x(rgm)
    n_parameter = size(state_map, 1)
    parameter_map = Matrix{Float64}(I, n_parameter, n_parameter)
    return _strict_joint_system(
        state_map,
        state_offset,
        parameter_map,
        zeros(n_parameter),
        dominance_state,
        dominance_offset,
        constraints,
    )
end

function _strict_joint_system(
    rgm::BncRegime, constraints::ParameterConstraints, coordinate_system::Symbol
)
    binding = get_binding_regime(rgm)
    catalysis = get_catalysis_regime(rgm)
    C_binding, C0_binding = get_C_C0_xk(binding)
    C_catalysis, C0_catalysis = get_C_C0_xk(catalysis)
    dominance_state = vcat(C_binding, C_catalysis)
    dominance_offset = vcat(C0_binding, C0_catalysis)

    state_map, state_offset, parameter_map, parameter_offset = if coordinate_system === :qKk
        M, M0 = get_affine_xk2qKk(binding)
        n_parameter = size(M, 1)
        M, M0, Matrix{Float64}(I, n_parameter, n_parameter), zeros(n_parameter)
    elseif coordinate_system === :wKk
        M, M0 = get_affine_xk2wKk̃k(rgm)
        Z, Z0 = get_affine_wKk2wKk̃k(rgm)
        M, M0, Z, Z0
    else
        throw(ArgumentError("BNC strictness is only defined in the `:wKk` and `:qKk` charts."))
    end

    return _strict_joint_system(
        state_map,
        state_offset,
        parameter_map,
        parameter_offset,
        dominance_state,
        dominance_offset,
        constraints,
    )
end

function _strict_lp_model()
    optimizer = JuMP.optimizer_with_attributes(Clarabel.Optimizer, "verbose" => false)
    model = JuMP.Model(optimizer)
    JuMP.set_silent(model)
    return model
end

function _strict_row_expression(coefficients, variables, offset::Real=0.0)
    expression = JuMP.AffExpr(Float64(offset))
    for j in eachindex(coefficients)
        coefficient = Float64(coefficients[j])
        iszero(coefficient) ||
            JuMP.add_to_expression!(expression, coefficient, variables[j])
    end
    return expression
end

function _strict_termination_result(model::JuMP.Model)
    status = JuMP.termination_status(model)
    if status in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
        primal_status = JuMP.primal_status(model)
        primal_status in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT) || throw(
            ErrorException(
                "Strict-dominance LP terminated with $status but no feasible primal point (primal status $primal_status).",
            ),
        )
        return true
    elseif status in (
        MOI.INFEASIBLE,
        MOI.ALMOST_INFEASIBLE,
        MOI.LOCALLY_INFEASIBLE,
        MOI.INFEASIBLE_OR_UNBOUNDED,
    )
        return false
    end
    throw(ErrorException("Strict-dominance LP terminated with unexpected status $status."))
end

function _strict_tolerance(atol::Real)
    tolerance = Float64(atol)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("strict_atol must be finite and nonnegative."))
    return tolerance
end

function _strict_joint_feasible(
    system::_StrictJointSystem; asymptotic::Bool, atol::Real=1.0e-8
)
    tolerance = _strict_tolerance(atol)

    model = _strict_lp_model()
    n_state = size(system.link_state, 2)
    n_parameter = size(system.link_parameter, 2)
    JuMP.@variable(model, state[1:n_state])
    JuMP.@variable(model, parameter[1:n_parameter])

    for i in axes(system.link_state, 1)
        offset = asymptotic ? 0.0 : system.link_offset[i]
        expression = _strict_row_expression(@view(system.link_state[i, :]), state, offset)
        for j in axes(system.link_parameter, 2)
            coefficient = system.link_parameter[i, j]
            iszero(coefficient) ||
                JuMP.add_to_expression!(expression, -coefficient, parameter[j])
        end
        JuMP.@constraint(model, expression == 0)
    end

    for i in axes(system.nonstrict_parameter, 1)
        offset = asymptotic ? 0.0 : system.nonstrict_offset[i]
        expression = _strict_row_expression(
            @view(system.nonstrict_parameter[i, :]), parameter, offset
        )
        JuMP.@constraint(model, expression >= 0)
    end

    if asymptotic
        for i in axes(system.dominance_state, 1)
            expression = _strict_row_expression(@view(system.dominance_state[i, :]), state)
            JuMP.@constraint(model, expression >= 1)
        end
        JuMP.@objective(model, Min, 0)
        JuMP.optimize!(model)
        return _strict_termination_result(model)
    end

    JuMP.@variable(model, 0 <= margin <= 1)
    for i in axes(system.dominance_state, 1)
        expression = _strict_row_expression(
            @view(system.dominance_state[i, :]), state, system.dominance_offset[i]
        )
        JuMP.@constraint(model, expression >= margin)
    end
    JuMP.@objective(model, Max, margin)
    JuMP.optimize!(model)
    _strict_termination_result(model) || return false
    optimum = JuMP.value(margin)
    return isfinite(optimum) && optimum > tolerance
end

function _strict_joint_status(system::_StrictJointSystem; atol::Real=1.0e-8)
    strict_feasible = _strict_joint_feasible(system; asymptotic=false, atol=atol)
    strict_asymptotic =
        strict_feasible && _strict_joint_feasible(system; asymptotic=true, atol=atol)
    return (; strict_feasible, strict_asymptotic)
end

function _restriction_result(
    regime,
    constraints,
    C,
    C0,
    nullity,
    poly,
    reason::Symbol;
    strict_feasible::Union{Bool, Nothing}=nothing,
    strict_asymptotic::Union{Bool, Nothing}=nothing,
)
    feasible = !isnothing(poly) && !isempty(poly)
    dim_val = feasible ? dim(poly) : -1
    recession_dim = if feasible
        cone = _build_polyhedron_from_C_C0(C, zeros(size(C, 1)), nullity; canonicalize=true)
        dim(cone)
    else
        -1
    end
    return RestrictedRegime(
        regime,
        constraints,
        Matrix{Float64}(C),
        Vector{Float64}(vec(C0)),
        Int(nullity),
        poly,
        feasible,
        dim_val,
        strict_feasible,
        strict_asymptotic,
        reason,
        recession_dim,
        _restriction_source_info(regime),
        UInt64(0),
    )
end

"""
    restrict_polyhedron(poly, constraints; canonicalize=true)

Pull a polyhedron back to the reduced parameter coordinates defined by
`ParameterConstraints`.
"""
function restrict_polyhedron(
    poly::Polyhedron, constraints::ParameterConstraints; canonicalize::Bool=true
)
    if !constraints.compatible
        C_empty, C0_empty = _empty_constraint_matrix(size(constraints.parameter_coordinates.F, 2))
        return _restriction_result(
            poly,
            constraints,
            C_empty,
            C0_empty,
            0,
            nothing,
            :incompatible_constraints,
        )
    end

    C, C0, nlt = get_C_C0_nullity(poly)
    C_reduced, C0_reduced, nlt_reduced = _pullback_constraints(C, C0, nlt, constraints)
    reduced_poly = get_polyhedron(
        C_reduced, C0_reduced, nlt_reduced; canonicalize=canonicalize
    )
    reason = isempty(reduced_poly) ? :empty : :ok
    return _restriction_result(
        poly,
        constraints,
        C_reduced,
        C0_reduced,
        nlt_reduced,
        reduced_poly,
        reason,
    )
end

"""
    restrict_regime(rgm, constraints; coordinates=:auto, canonicalize=true, strict_atol=1e-8)

Restrict a binding or BNC regime by analysis-time parameter constraints. The
closed polyhedron and dimension fields retain closure semantics. Strict
dominance is tested in the joint state--parameter system after the parameter
coordinate pullback, before projection can erase row provenance.
"""
function restrict_regime(
    rgm::Union{BindRegime, BncRegime},
    constraints::ParameterConstraints;
    chart::Symbol=:auto,
    coordinates::Symbol=:auto,
    canonicalize::Bool=true,
    strict_atol::Real=1.0e-8,
)
    constraints.parameter_coordinates.model === get_binding_network(rgm) || throw(
        ArgumentError("Regime and constraints must belong to the same model."),
    )
    coordinate_system = _resolve_constraint_coordinates(
        rgm, _constraint_coordinate_keyword(chart, coordinates),
    )
    coordinate_system === constraints.coordinate_system || throw(
        ArgumentError(
            "Regime coordinates $(repr(coordinate_system)) do not match constraints coordinates $(repr(constraints.coordinate_system)).",
        ),
    )
    strict_tolerance = _strict_tolerance(strict_atol)

    if !constraints.compatible
        C_empty, C0_empty = _empty_constraint_matrix(size(constraints.parameter_coordinates.F, 2))
        return _restriction_result(
            rgm,
            constraints,
            C_empty,
            C0_empty,
            0,
            nothing,
            :incompatible_constraints;
            strict_feasible=false,
            strict_asymptotic=false,
        )
    end

    C, C0, nlt = _regime_C_C0_nullity(rgm, coordinate_system)
    C_reduced, C0_reduced, nlt_reduced = _pullback_constraints(C, C0, nlt, constraints)
    poly = get_polyhedron(C_reduced, C0_reduced, nlt_reduced; canonicalize=canonicalize)
    closure_feasible = !isempty(poly)
    reason = closure_feasible ? :ok : :empty
    strict_status = if closure_feasible
        _strict_joint_status(
            _strict_joint_system(rgm, constraints, coordinate_system);
            atol=strict_tolerance,
        )
    else
        (; strict_feasible=false, strict_asymptotic=false)
    end
    return _restriction_result(
        rgm,
        constraints,
        C_reduced,
        C0_reduced,
        nlt_reduced,
        poly,
        reason;
        strict_status...,
    )
end

function _matches_filter(value, filter)
    return isnothing(filter) || value == filter
end

function _passes_regime_filters(rgm; stable=nothing, singular=nothing, feasible=nothing)
    _matches_filter(is_singular(rgm), singular) || return false
    _matches_filter(is_feasible(rgm), feasible) || return false
    if !isnothing(stable)
        is_dstable(rgm) === stable || return false
    end
    return true
end

"""
    restrict_regimes(rgms, constraints; stable=nothing, singular=nothing,
                     feasible=true, full_dim=true, strict_feasible=nothing,
                     strict_asymptotic=nothing, boundary_only=nothing)

Return restricted regime diagnostics after optional regime-level and restricted
cell filters. Strict filters default to `nothing`, so callers can continue to
request weak closures explicitly.
The retained `stable` keyword compares `is_dstable` certificates, rather than
stability of a specified finite steady state.
"""
function restrict_regimes(
    rgms::AbstractVector{<:Union{BindRegime, BncRegime}},
    constraints::ParameterConstraints;
    stable=nothing,
    singular=nothing,
    feasible=true,
    full_dim=true,
    strict_feasible=nothing,
    strict_asymptotic=nothing,
    boundary_only=nothing,
    parameter_codim=nothing,
    asymptotic=nothing,
    source_singular=nothing,
    kwargs...,
)
    out = RestrictedRegime[]
    !isnothing(singular) && !isnothing(source_singular) && singular != source_singular &&
        throw(ArgumentError("singular and source_singular filters disagree."))
    source_filter = isnothing(source_singular) ? singular : source_singular
    for rgm in rgms
        _passes_regime_filters(rgm; stable=stable, singular=source_filter) ||
            continue
        restricted = restrict_regime(rgm, constraints; kwargs...)
        _matches_filter(restricted.feasible, feasible) || continue
        _matches_filter(restricted.full_dim, full_dim) || continue
        _matches_filter(restricted.parameter_codim, parameter_codim) || continue
        _matches_filter(restricted.asymptotic, asymptotic) || continue
        _matches_filter(restricted.strict_feasible, strict_feasible) || continue
        _matches_filter(restricted.strict_asymptotic, strict_asymptotic) || continue
        _matches_filter(restricted.boundary_only, boundary_only) || continue
        push!(out, restricted)
    end
    return out
end

function is_full_dimensional(poly::Polyhedron; ambient_dim=nothing, canonicalize::Bool=true)
    return _poly_is_full_dimensional(
        poly; ambient_dim=ambient_dim, canonicalize=canonicalize
    )
end

function _intersect_restricted(
    a::RestrictedRegime, b::RestrictedRegime; canonicalize::Bool=true
)
    a.constraints === b.constraints || throw(
        ArgumentError("Restricted regimes must use the same ParameterConstraints object."),
    )
    if isnothing(a.poly) || isnothing(b.poly)
        return nothing, -1, false
    end
    status = _poly_intersection_status(
        a.poly, b.poly; ambient_dim=a.ambient_dim, canonicalize=canonicalize
    )
    return status.poly, status.dim, status.full_dim
end

"""
    stable_regime_intersections(rgms; constraints, full_dim=true, strict_feasible=true)

Compute pair intersections among stable restricted BNC regimes. By default,
boundary-only closures are excluded from the candidate set. Pass
`strict_feasible=nothing` to inspect weak-closure intersections.
"""
function stable_regime_intersections(
    rgms::AbstractVector{<:BncRegime};
    constraints::ParameterConstraints,
    full_dim=true,
    singular=false,
    feasible=true,
    strict_feasible=true,
    strict_asymptotic=nothing,
    canonicalize::Bool=true,
)
    restricted = restrict_regimes(
        rgms,
        constraints;
        stable=true,
        singular=singular,
        feasible=feasible,
        full_dim=true,
        strict_feasible=strict_feasible,
        strict_asymptotic=strict_asymptotic,
        canonicalize=canonicalize,
    )
    return stable_regime_intersections(
        restricted;
        full_dim=full_dim,
        strict_feasible=strict_feasible,
        strict_asymptotic=strict_asymptotic,
        canonicalize=canonicalize,
    )
end

function stable_regime_intersections(
    restricted::AbstractVector{<:RestrictedRegime};
    full_dim=true,
    strict_feasible=true,
    strict_asymptotic=nothing,
    canonicalize::Bool=true,
)
    selected = filter(restricted) do rr
        _matches_filter(rr.strict_feasible, strict_feasible) &&
            _matches_filter(rr.strict_asymptotic, strict_asymptotic)
    end
    rows = NamedTuple[]
    n = length(selected)
    for i in 1:(n - 1)
        for j in (i + 1):n
            poly, dim_val, is_fulldim = _intersect_restricted(
                selected[i], selected[j]; canonicalize=canonicalize
            )
            _matches_filter(is_fulldim, full_dim) || continue
            push!(
                rows,
                (;
                    regime_i=get_idx(selected[i].regime),
                    regime_j=get_idx(selected[j].regime),
                    binding_i=get_idx(get_binding_regime(selected[i].regime)),
                    binding_j=get_idx(get_binding_regime(selected[j].regime)),
                    catalysis_i=get_idx(get_catalysis_regime(selected[i].regime)),
                    catalysis_j=get_idx(get_catalysis_regime(selected[j].regime)),
                    poly=poly,
                    dim=dim_val,
                    ambient_dim=selected[i].ambient_dim,
                    full_dim=is_fulldim,
                ),
            )
        end
    end
    return rows
end

function _constraints_satisfied(y, C, C0; tol::Real=0.0, asymptotic::Bool=false)
    isempty(C0) && return true
    vals = if asymptotic
        C * y
    else
        C * y + C0
    end
    return all(vals .>= -abs(Float64(tol)))
end

function _restricted_hit(
    y, restricted::RestrictedRegime; tol::Real=0.0, asymptotic::Bool=false
)
    restricted.feasible || return false
    nlt = restricted.nullity
    if nlt > 0
        eq_vals = if asymptotic
            restricted.C[1:nlt, :] * y
        else
            restricted.C[1:nlt, :] * y + restricted.C0[1:nlt]
        end
        all(abs.(eq_vals) .<= abs(Float64(tol))) || return false
    end
    C_ineq = restricted.C[(nlt + 1):end, :]
    C0_ineq = restricted.C0[(nlt + 1):end]
    return _constraints_satisfied(y, C_ineq, C0_ineq; tol=tol, asymptotic=asymptotic)
end

function _draw_reduced_sample!(y, rng, sampler::Symbol, log_lower, log_upper)
    if sampler === :gaussian
        Random.randn!(rng, y)
    elseif sampler === :uniform_box
        if log_lower isa AbstractVector
            lower = Float64.(log_lower)
            upper = Float64.(log_upper)
            length(lower) == length(y) && length(upper) == length(y) || throw(
                ArgumentError("log_lower/log_upper vectors must match reduced dimension."),
            )
            for i in eachindex(y)
                y[i] = lower[i] + Random.rand(rng) * (upper[i] - lower[i])
            end
        else
            lo = Float64(log_lower)
            hi = Float64(log_upper)
            for i in eachindex(y)
                y[i] = lo + Random.rand(rng) * (hi - lo)
            end
        end
    else
        throw(ArgumentError("sampler must be `:gaussian` or `:uniform_box`."))
    end
    return y
end

function _combination_table(counts::Dict{Tuple, Int}, total::Int)
    rows = [
        (; regimes=collect(k), count=v, fraction=total == 0 ? 0.0 : v / total) for
        (k, v) in counts
    ]
    sort!(rows; by=x -> (-x.count, x.regimes))
    return rows
end

function _count_histogram_dict(counts::Dict{Int, Int})
    return Dict(k => v for (k, v) in sort(collect(counts)))
end

function _exact_stable_count_R(counts::Dict{Int, Int}, total::Int, max_count::Int)
    return Dict(k => total == 0 ? missing : get(counts, k, 0) / total for k in 0:max_count)
end

function _atleast_stable_count_R(counts::Dict{Int, Int}, total::Int, max_count::Int)
    return Dict(
        k => total == 0 ? missing : sum(v for (nhit, v) in counts if nhit >= k) / total
        for k in 1:max_count
    )
end

function _multistability_mode(mode::Symbol)
    mode in (:finite_region, :asymptotic_R) ||
        throw(ArgumentError("mode must be one of `:finite_region` or `:asymptotic_R`."))
    return mode
end

"""
    multistability_profile(model; constraints=parameter_constraints(model), samples=100_000, mode=:finite_region)

Estimate constrained R-index summaries by sampling points that satisfy the
analysis constraints and counting how many stable restricted BNC regimes contain
each sampled point.

`mode=:finite_region` uses the full restricted inequalities, including offsets.
`mode=:asymptotic_R` strips offsets and samples the recession-cone membership
used by asymptotic solid-angle R-index calculations. Finite profiles include
only `strict_feasible` regimes; asymptotic profiles include only
`strict_asymptotic` regimes.
"""
function multistability_profile(
    model::Bnc;
    constraints::ParameterConstraints=parameter_constraints(model),
    regimes=get_dynamic_regimes(model; feasible=nothing),
    samples::Integer=100_000,
    max_draws::Integer=max(10 * samples, samples + 1),
    sampler::Symbol=:gaussian,
    log_lower=-6.0,
    log_upper=6.0,
    rng_seed::Integer=0x12345678,
    stable::Bool=true,
    singular::Union{Bool, Nothing}=false,
    feasible::Bool=true,
    full_dim::Bool=true,
    hit_tol::Real=0.0,
    constraint_tol::Real=0.0,
    pair_intersections::Bool=true,
    mode::Symbol=:finite_region,
)
    resolved_mode = _multistability_mode(mode)
    asymptotic = resolved_mode === :asymptotic_R
    samples >= 0 && max_draws >= 0 || throw(ArgumentError("Sample budgets must be nonnegative."))
    constraints.parameter_coordinates.model === model || throw(ArgumentError("Constraints belong to a different model."))
    all_restricted = restrict_regimes(
        regimes,
        constraints;
        stable=nothing,
        singular=nothing,
        feasible=feasible,
        full_dim=full_dim,
    )
    restricted = filter(all_restricted) do rr
        _matches_filter(is_singular(rr.regime), singular) &&
            rr.strict_feasible === true &&
            (!asymptotic || (rr.asymptotic && rr.strict_asymptotic === true)) &&
            is_dstable(rr.regime) === stable
    end
    boundary_excluded = filter(rr -> rr.boundary_only === true, all_restricted)
    nonisolated = filter(rr -> rr.source_nullity > 0, all_restricted)
    excluded = unique(vcat(boundary_excluded, nonisolated))
    domain = _analysis_domain_geometry(constraints)
    measure_status = if !domain.feasible
        :infeasible_domain
    elseif domain.ambient_dim == 0
        :zero_dimensional
    elseif asymptotic && domain.recession_dim < domain.ambient_dim
        :zero_denominator_cone
    elseif !asymptotic && domain.dim < domain.ambient_dim
        :zero_denominator_region
    else
        :estimated
    end

    rng = Random.MersenneTwister(rng_seed)
    y = zeros(Float64, size(constraints.parameter_coordinates.F, 2))
    accepted = 0
    draws = 0
    hit_hist = Dict{Int, Int}()
    combination_counts = Dict{Tuple, Int}()
    max_stable_count = 0
    boundary_samples = 0
    nonisolated_samples = 0
    unclassified_samples = 0

    while measure_status === :estimated && accepted < samples && draws < max_draws
        draws += 1
        _draw_reduced_sample!(y, rng, sampler, log_lower, log_upper)
        _constraints_satisfied(
            y,
            constraints.reduced_inequality_C,
            constraints.reduced_inequality_C0;
            tol=constraint_tol,
            asymptotic=asymptotic,
        ) || continue

        accepted += 1
        eligible_hit(rr) = rr.full_dim && (!asymptotic || rr.asymptotic) &&
            _restricted_hit(y, rr; tol=hit_tol, asymptotic=asymptotic)
        boundary_samples += any(eligible_hit, boundary_excluded)
        nonisolated_samples += any(eligible_hit, nonisolated)
        unclassified_samples += any(eligible_hit, excluded)
        hits = Int[]
        for rr in restricted
            _restricted_hit(y, rr; tol=hit_tol, asymptotic=asymptotic) &&
                push!(hits, get_idx(rr.regime))
        end
        nhit = length(hits)
        max_stable_count = max(max_stable_count, nhit)
        hit_hist[nhit] = get(hit_hist, nhit, 0) + 1

        if nhit > 0
            key = Tuple(sort!(hits))
            combination_counts[key] = get(combination_counts, key, 0) + 1
        end
    end
    measure_status === :estimated && accepted == 0 && (measure_status = :no_accepted_samples)

    stable_count_histogram = _count_histogram_dict(hit_hist)
    R_exact_stable_count = _exact_stable_count_R(hit_hist, accepted, max_stable_count)
    R_atleast_stable_count = _atleast_stable_count_R(hit_hist, accepted, max_stable_count)
    pairs = if pair_intersections
        stable_regime_intersections(
            restricted;
            full_dim=true,
            strict_feasible=true,
            strict_asymptotic=asymptotic ? true : nothing,
        )
    else
        NamedTuple[]
    end

    return (;
        constraints=constraints,
        mode=resolved_mode,
        denominator=asymptotic ? :constraint_cone : :constraint_region,
        basis_kind=constraints.parameter_coordinates.basis_kind,
        status=measure_status,
        measure_kind=asymptotic && sampler === :gaussian ? :solid_angle : :sampling_probability,
        count_semantics=singular === false ? :isolated_strict_regimes : :strict_regime_labels,
        boundary_only_regimes=[rr.source_index for rr in boundary_excluded],
        nonisolated_regimes=[rr.source_index for rr in nonisolated],
        boundary_only_samples=boundary_samples,
        nonisolated_samples,
        unclassified_samples,
        unclassified_R=accepted == 0 ? missing : unclassified_samples / accepted,
        reduced_symbols=constraints.parameter_coordinates.reduced_symbols,
        requested_samples=Int(samples),
        accepted_samples=accepted,
        draws=draws,
        stable_regimes=[get_idx(rr.regime) for rr in restricted],
        restricted_regimes=restricted,
        pair_table=pairs,
        stable_count_histogram,
        combination_counts=_combination_table(combination_counts, accepted),
        max_stable_count=max_stable_count,
        R_exact_stable_count,
        R_atleast_stable_count,
    )
end

"""
    multistability_R_index(model; constraints=parameter_constraints(model), mode=:asymptotic_R, samples=100_000)

Report-oriented constrained multistability summary. This wraps
`multistability_profile` and returns deterministic regime counts together with
stable-count R-index histograms.

`closure_full_dim_regimes` counts all feasible full-dimensional restricted BNC
closures; `full_dim_regimes` is its backward-compatible alias.
`stable_full_dim_regimes`, pair intersections, and stable-count R-index
histograms use the candidate filter controlled by `singular`, which defaults to
nonsingular regimes, together with the strict filter selected by `mode`.
"""
function multistability_R_index(
    model::Bnc;
    constraints::ParameterConstraints=parameter_constraints(model),
    regimes=get_dynamic_regimes(model; feasible=nothing),
    samples::Integer=100_000,
    max_draws::Integer=max(10 * samples, samples + 1),
    sampler::Symbol=:gaussian,
    log_lower=-6.0,
    log_upper=6.0,
    rng_seed::Integer=0x12345678,
    singular::Union{Bool, Nothing}=false,
    feasible::Bool=true,
    full_dim::Bool=true,
    hit_tol::Real=0.0,
    constraint_tol::Real=0.0,
    mode::Symbol=:asymptotic_R,
)
    full_dim_restricted = restrict_regimes(
        regimes,
        constraints;
        stable=nothing,
        singular=nothing,
        feasible=feasible,
        full_dim=full_dim,
    )
    profile = multistability_profile(
        model;
        constraints=constraints,
        regimes=regimes,
        samples=samples,
        max_draws=max_draws,
        sampler=sampler,
        log_lower=log_lower,
        log_upper=log_upper,
        rng_seed=rng_seed,
        stable=true,
        singular=singular,
        feasible=feasible,
        full_dim=full_dim,
        hit_tol=hit_tol,
        constraint_tol=constraint_tol,
        pair_intersections=true,
        mode=mode,
    )
    stable_full_dim_restricted = profile.restricted_regimes

    stderr_atleast_stable_count = Dict(
        k => if profile.accepted_samples == 0
            NaN
        else
            sqrt(p * (1 - p) / profile.accepted_samples)
        end for (k, p) in profile.R_atleast_stable_count
    )

    return (;
        constraints=constraints,
        profile=profile,
        mode=profile.mode,
        denominator=profile.denominator,
        basis_kind=constraints.parameter_coordinates.basis_kind,
        status=profile.status,
        count_semantics=profile.count_semantics,
        boundary_only_regimes=profile.boundary_only_regimes,
        nonisolated_regimes=profile.nonisolated_regimes,
        unclassified_R=profile.unclassified_R,
        reduced_symbols=constraints.parameter_coordinates.reduced_symbols,
        total_bnc_regimes=length(regimes),
        closure_full_dim_regimes=length(full_dim_restricted),
        full_dim_regimes=length(full_dim_restricted),
        stable_full_dim_regimes=length(stable_full_dim_restricted),
        pair_intersections=length(profile.pair_table),
        stable_count_histogram=profile.stable_count_histogram,
        R_exact_stable_count=profile.R_exact_stable_count,
        R_atleast_stable_count=profile.R_atleast_stable_count,
        stderr_atleast_stable_count,
        max_stable_count=profile.max_stable_count,
        samples=profile.accepted_samples,
        requested_samples=profile.requested_samples,
        draws=profile.draws,
        pair_table=profile.pair_table,
        combination_counts=profile.combination_counts,
        notes=constraints.notes,
    )
end
