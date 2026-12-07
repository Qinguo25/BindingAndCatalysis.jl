# A port is a regular segment's lower or upper endpoint. Two equal input
# values are different ports until source geometry verifies their contact.
const _SteadySIMOPort = Tuple{Int,Symbol}

function _steady_simo_traces(ports, joins)
    # Starting at free endpoints gives whole open curves; the second pass
    # picks up components that close on themselves.
    starts = Iterators.flatten((Iterators.filter(p -> !haskey(joins, p), ports), ports))
    seen = Set{Int}()
    traces = NamedTuple[]
    for start in starts
        first(start) in seen && continue
        ids, directions = Int[], Int[]
        port = start
        while !isnothing(port) && !(first(port) in seen)
            id, side = port
            push!(seen, id)
            push!(ids, id)
            push!(directions, side === :lower ? 1 : -1)
            exit = (id, side === :lower ? :upper : :lower)
            port = get(joins, exit, nothing)
        end
        push!(traces, (; id=length(traces) + 1, regime_ids=ids, directions, closed=port == start))
    end
    return traces
end

function _steady_simo_topology(segments, meetings; blocked)
    bounds = Dict(s.regime_id => s.interval for s in segments)
    ids = sort!(collect(keys(bounds)))
    ports = _SteadySIMOPort[(id, side) for id in ids for side in (:lower, :upper)]
    port_index = Dict(port => i for (i, port) in enumerate(ports))
    contacts = SimpleGraph(length(ports))
    wall_kinds = Dict{Tuple{Int,Int},Symbol}()
    for meeting in meetings
        pair = map(meeting.regimes) do id
            lo, hi = bounds[id]
            side = if meeting.input == lo
                :lower
            elseif meeting.input == hi
                :upper
            else
                error("Expected a shared wall at an endpoint of regime $id.")
            end
            return port_index[(id, side)]
        end
        add_edge!(contacts, pair...)
        wall_kinds[minmax(pair...)] = meeting.kind
    end

    joins = Dict{_SteadySIMOPort,_SteadySIMOPort}()
    fold_contacts = NamedTuple[]
    degeneracies = NamedTuple[]
    for component in connected_components(contacts)
        length(component) == 1 && continue
        endpoints = ports[component]
        first_id, first_side = first(endpoints)
        t = bounds[first_id][first_side === :lower ? 1 : 2]
        if length(endpoints) > 2
            push!(degeneracies, (; kind=:multiple_walls, regimes=sort!(first.(endpoints)), interval=(t, t)))
            continue
        end
        # Geometry reports contacts with singular cells separately. A
        # positive-dimensional fiber at this point precludes unique routing.
        any(in(blocked), endpoints) && continue
        left, right = endpoints
        kind = wall_kinds[minmax(component...)]
        same_side = last(left) === last(right)
        if kind !== (same_side ? :fold : :through)
            push!(degeneracies, (; kind=:unresolved_wall, regimes=sort!(first.(endpoints)), interval=(t, t)))
            continue
        end
        joins[left], joins[right] = right, left
        if same_side
            push!(fold_contacts, (; regimes=minmax(first(left), first(right)), input=t))
        end
    end

    paths = _steady_simo_traces(ports, joins)
    path_of = Dict(id => path.id for path in paths for id in path.regime_ids)
    through = filter(joins) do (port, neighbor)
        port[2] !== neighbor[2]
    end
    monotone_parts = map(_steady_simo_traces(ports, through)) do trace
        regimes = trace.regime_ids
        first(trace.directions) == -1 && reverse!(regimes)
        return (; id=trace.id, path_id=path_of[first(regimes)], regime_ids=regimes)
    end
    part_of = Dict(id => part.id for part in monotone_parts for id in part.regime_ids)
    folds = map(fold_contacts) do fold
        return (; path_id=path_of[first(fold.regimes)],
                monotone_part_ids=map(id -> part_of[id], fold.regimes), fold.regimes, fold.input)
    end
    return (; paths, monotone_parts, folds, degeneracies)
end
