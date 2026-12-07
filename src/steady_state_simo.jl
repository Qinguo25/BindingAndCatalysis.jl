export SteadyStateSIMO, steady_state_simo, steady_state_simo_responses

# Exact rationals also represent the unbounded ends of a log-input interval.
const _SIMOLog = Rational{BigInt}
const _SIMO_ALL_INPUTS = (-big(1)//0, big(1)//0)

struct _SteadySIMOSegment
    regime_id::Int
    interval::Tuple{_SIMOLog,_SIMOLog}
    x_slope::Vector{_SIMOLog}
    x_offset::Vector{_SIMOLog}
    v_slope::Vector{_SIMOLog}
    v_offset::Vector{_SIMOLog}
end

"""A snapshot of a physical steady-state dominance slice; all coordinates are base-ten logs."""
struct SteadyStateSIMO{P,M,F}
    input_index::Int
    input_symbol::Symbol
    logwKk::Vector{_SIMOLog}
    x_symbols::Vector{Symbol}
    v_symbols::Vector{Symbol}
    active_fluxes::Vector{Int}
    segments::Vector{_SteadySIMOSegment}
    points::Vector{_SteadySIMOSegment}
    paths::P
    monotone_parts::M
    folds::F
    degeneracies::Vector{NamedTuple}
    log_primes::Dict{Int,_SIMOLog}
end

function _steady_simo_logs(values, log_primes)
    all(z -> z isa ExactLogExpr || (z isa Real && isfinite(z)), values) ||
        throw(ArgumentError("Log coordinates must be real and finite."))
    return _steady_offsets(values, log_primes)
end

# Intersect a line with closed halfspaces slope*t + offset >= 0. The
# leading n_eq rows are equalities. A singleton is a valid intersection.
function _steady_simo_interval(slope, offset, n_eq, bounds=_SIMO_ALL_INPUTS)
    lo, hi = bounds
    for i in axes(slope, 1)
        a, b = slope[i], offset[i]
        if iszero(a)
            (i <= n_eq ? iszero(b) : b >= 0) || return nothing
        else
            cut = -b / a
            (i <= n_eq || a > 0) && (lo = max(lo, cut))
            (i <= n_eq || a < 0) && (hi = min(hi, cut))
            lo <= hi || return nothing
        end
    end
    return (lo, hi)
end

function _steady_simo_cell(r, origin, axis, input, log_primes)
    C, d, ne = if is_singular(r)
        _polyhedron_to_C_C0_nullity(_steady_parameter_poly(r, log_primes; canonicalize=false))
    else
        get_C_C0_nullity_wKk(r)
    end
    slope = C[:, input]
    offset = C * origin + _steady_offsets(d, log_primes)
    interval = _steady_simo_interval(slope, offset, ne)
    isnothing(interval) && return nothing
    is_singular(r) && return (; interval, segment=nothing, on_wall=false)
    H, h = get_affine_wKk2x(r)
    dx = Vector{_SIMOLog}(H[:, input])
    x0 = H * origin + _steady_offsets(h, log_primes)
    cn = r.network
    nk = size(cn.F, 2)
    ks = (length(origin) - nk + 1):length(origin)
    dv = cn.Π * dx + cn.F * axis[ks]
    v0 = cn.Π * x0 + cn.F * origin[ks] + _steady_offsets(cn.F0, log_primes)
    on_wall = first(interval) < last(interval) &&
        any(i -> iszero(slope[i]) && iszero(offset[i]), (ne + 1):length(offset))
    return (; interval, segment=_SteadySIMOSegment(r.idx, interval, dx, x0, dv, v0), on_wall)
end

# A point in both closed source cells maps to the same w,K,k (all changed
# winners tie there). For two regular cells, equality of the full species
# vectors at the same input is equivalent and avoids a polyhedral projection.
function _steady_simo_contact(a, b, ra, rb, k0, dk, log_primes)
    overlap = (max(first(a.interval), first(b.interval)), min(last(a.interval), last(b.interval)))
    first(overlap) <= last(overlap) || return nothing
    sa, sb = a.segment, b.segment
    if !isnothing(sa) && !isnothing(sb)
        dif = sa.x_slope - sb.x_slope
        return _steady_simo_interval(dif, sa.x_offset - sb.x_offset, length(dif), overlap)
    end
    isnothing(sa) && isnothing(sb) && return nothing
    line, other = isnothing(sa) ? (sb, ra) : (sa, rb)
    C, d, ne = get_C_C0_nullity_xk(other)
    return _steady_simo_interval(C * vcat(line.x_slope, dk),
        C * vcat(line.x_offset, k0) + _steady_offsets(d, log_primes), ne, overlap)
end

function _steady_simo_connections(report, hits, k0, dk, log_primes, degeneracies)
    meetings = NamedTuple[]
    blocked = Set{Tuple{Int,Symbol}}()
    ids = findall(!isnothing, hits)
    for (pos, j) in enumerate(ids), i in @view(ids[1:pos-1])
        a, b = hits[i], hits[j]
        ra, rb = report.cells[i], report.cells[j]
        contact = _steady_simo_contact(a, b, ra.regime, rb.regime, k0, dk, log_primes)
        isnothing(contact) && continue
        lo, hi = contact
        wall = get(report.walls, (i, j), nothing)
        regular_ends = all((a, b)) do hit
            !isnothing(hit.segment) && first(hit.interval) < last(hit.interval) && lo in hit.interval
        end
        if lo == hi && regular_ends && !isnothing(wall) && wall.kind in (:through, :fold)
            push!(meetings, (; regimes=(i,j), input=lo, kind=wall.kind))
        else
            kind = if lo < hi
                :wall_overlap
            elseif isnothing(wall)
                :nonfacet_contact
            elseif wall.kind in (:through, :fold)
                :point_contact
            else
                wall.kind
            end
            push!(degeneracies, (; kind, regimes=[i,j], interval=contact))
            for (id, hit) in ((i, a), (j, b))
                isnothing(hit.segment) && continue
                for (side, bound) in zip((:lower,:upper), hit.interval)
                    lo <= bound <= hi && push!(blocked, (id, side))
                end
            end
        end
    end
    # A winner tie can persist along the slice even when the alternative
    # winner has no realizable, strictly dominant cell of its own.
    for i in ids
        hit = hits[i]
        hit.on_wall || continue
        push!(blocked, (i, :lower), (i, :upper))
        any(d -> d.kind === :wall_overlap && i in d.regimes && d.interval == hit.interval,
            degeneracies) || push!(degeneracies, (; kind=:wall_overlap, regimes=[i], hit.interval))
    end
    return meetings, blocked
end

"""
    steady_state_simo(model; input, logwKk)

Slice catalytic steady-state dominance regimes along one named or indexed
input in `wKk_symbol(model)`. Supply the full vector of finite base-ten log
coordinates; only the other coordinates are held fixed. The selected input
ranges over the whole real line.

Each regular `segment` has a closed `interval`, a physical `regime_id`, and
species and active-flux log responses `x_slope*t + x_offset` and
`v_slope*t + v_offset`. Regular singleton intersections appear in `points`.
`paths` follow certified source-facet contacts through folds. Each path
lists its regimes in traversal order and the input direction along each one
(+1 for increasing, −1 for decreasing). Each entry in `monotone_parts`
lists its parent `path_id` and its regimes in increasing input order. Each
fold names its `path_id` and the two incident `monotone_part_ids`.
`degeneracies` records singular fibers, wall overlaps and unresolved contacts.
An exact steady-state bifurcation can occur at a different input from the
dominance approximation.
"""
function steady_state_simo(model::Bnc; input, logwKk)
    revision = model._definition_revision
    cn = _steady_catalysis(model)
    symbols = wKk_symbol(cn)
    input isa Union{Symbol,AbstractString,Integer} || throw(ArgumentError("Specify an input symbol or index."))
    input isa Bool && throw(ArgumentError("A Boolean is not a wKk coordinate index."))
    if !(input isa Integer) && count(==(Symbol(input)), symbols) > 1
        throw(ArgumentError("Input name is ambiguous in wKk; use its coordinate index."))
    end
    idx = locate_sym_wKk(model, input)
    1 <= idx <= length(symbols) || throw(ArgumentError("Input index outside the wKk coordinates."))
    logwKk isa AbstractVector && length(logwKk) == length(symbols) ||
        throw(DimensionMismatch("Provide one log value for each wKk coordinate."))
    log_primes = Dict{Int,_SIMOLog}()
    reference = Vector{_SIMOLog}(_steady_simo_logs(logwKk, log_primes))
    origin = copy(reference)
    origin[idx] = 0
    axis = zeros(Int, length(origin))
    axis[idx] = 1
    report = steady_state_regime_graph(model)
    hits = [_steady_simo_cell(c.regime, origin, axis, idx, log_primes) for c in report.cells]
    segments, points = _SteadySIMOSegment[], _SteadySIMOSegment[]
    degeneracies = NamedTuple[]
    for (cell, hit) in zip(report.cells, hits)
        isnothing(hit) && continue
        singleton = first(hit.interval) == last(hit.interval)
        if !isnothing(hit.segment)
            push!(singleton ? points : segments, hit.segment)
        end
        for (flag, kind) in ((isnothing(hit.segment), :singular_regime),
                            (!cell.retained, :lower_dimensional_regime),
                            (singleton && !isnothing(hit.segment), :point_contact))
            flag && push!(degeneracies, (; kind, regimes=[cell.id], hit.interval))
        end
    end
    ks = (length(origin) - size(cn.F, 2) + 1):length(origin)
    meetings, blocked = _steady_simo_connections(report, hits, origin[ks], axis[ks], log_primes, degeneracies)
    graph = _steady_simo_topology(segments, meetings; blocked)
    append!(degeneracies, graph.degeneracies)
    xs, vs = x_symbol(cn), v_symbol(cn)
    revision == model._definition_revision || throw(ArgumentError("Model changed while constructing the steady-state slice."))
    return SteadyStateSIMO(idx, symbols[idx], reference, xs, vs, copy(cn.active_fluxes),
        segments, points, graph.paths, graph.monotone_parts, graph.folds, degeneracies, log_primes)
end

"""
    steady_state_simo_responses(slice, loginput)

Evaluate all available dominance approximations at a single log10 input on a
catalytic SIMO slice. Each response contains the full `logx` and `logv` vectors
(in `slice.x_symbols` and `slice.v_symbols` order) and its `regime_ids`,
`path_ids`, and `monotone_part_ids`. A folded path can give several distinct
responses at the same input. At an ordinary fold the meeting parts give one
response carrying both part IDs. A singleton contact can have no path.

`degeneracies` reports unresolved geometry at this input, including singular
fibers that may contain additional states. For finite equilibria of the
original equations, use [`finite_steady_states`](@ref).
"""
function steady_state_simo_responses(slice::SteadyStateSIMO, loginput::Real)
    # Use the same logarithms as the snapshot when probing a weighted fold.
    t = only(_steady_simo_logs((loginput,), copy(slice.log_primes)))
    ids_by_state = Dict{Tuple{Vector{Rational{BigInt}},Vector{Rational{BigInt}}},Vector{Int}}()
    for segment in Iterators.flatten((slice.segments, slice.points))
        lo, hi = segment.interval
        lo <= t <= hi || continue
        logx = segment.x_slope .* t .+ segment.x_offset
        logv = segment.v_slope .* t .+ segment.v_offset
        push!(get!(Vector{Int}, ids_by_state, (logx, logv)), segment.regime_id)
    end
    responses = [
        (; logx, logv, regime_ids=sort!(ids),
           path_ids=[path.id for path in slice.paths if !isdisjoint(path.regime_ids, ids)],
           monotone_part_ids=[part.id for part in slice.monotone_parts if !isdisjoint(part.regime_ids, ids)])
        for ((logx, logv), ids) in ids_by_state
    ]
    sort!(responses; by=r -> first(r.regime_ids))
    degeneracies = filter(d -> first(d.interval) <= t <= last(d.interval), slice.degeneracies)
    return (; responses, degeneracies)
end
