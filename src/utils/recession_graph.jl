function get_neighbor_graph(grh::RegimeGraph; edge_space=nothing,
                            both_side::Bool=false, asymptotic::Bool=false)
    space_idx = _space(grh, isnothing(edge_space) ? _first_space(grh, (:qK, :x)) : Symbol(edge_space))
    n = length(grh.neighbors)
    g = SimpleDiGraph(n)
    for (i, edges) in enumerate(grh.neighbors)
        for e in edges
            _edge_has_space(e, space_idx) || continue
            (!both_side && e.to < i) && continue
            add_edge!(g, i, e.to)
        end
    end
    return asymptotic ? _filter_recession_edges(grh, g) : g
end

# Short-lived diagnostics: no extra polyhedra or edge caches are retained by a model.
function _recession_edge_styles(rgm_graph::RegimeGraph, graph::AbstractGraph)
    if isnothing(rgm_graph.bn)
        return Dict(edge => :solid for edge in edges(graph))
    end
    chart = _native_edge_chart(rgm_graph)
    source_polys = Dict{Int, Polyhedron}()
    styles = Dict{Edge, Symbol}()
    for edge in edges(graph)
        if !haskey(rgm_graph.edge_pos[src(edge)], dst(edge))
            # A user-supplied graph may contain shortcuts without native facets.
            styles[edge] = :solid
            continue
        end
        geometry = _edge_recession_geometry(
            rgm_graph, src(edge), dst(edge), chart, source_polys
        )
        styles[edge] = geometry.interface_full_recession ? :solid : :dash
    end
    return styles
end

function _filter_recession_edges(rgm_graph::RegimeGraph, graph::AbstractGraph)
    isnothing(rgm_graph.bn) && throw(ArgumentError(
        "This graph does not retain its source polyhedra. Use facet_recession_geometry " *
        "on the original polyhedra to classify their interfaces.",
    ))
    filtered = copy(graph)
    for edge in edges(graph)
        haskey(rgm_graph.edge_pos[src(edge)], dst(edge)) || throw(ArgumentError(
            "asymptotic graph filtering requires stored native interfaces; " *
            "edge $(src(edge)) -> $(dst(edge)) is not a regime neighbor.",
        ))
    end
    for (edge, style) in _recession_edge_styles(rgm_graph, graph)
        style === :solid || rem_edge!(filtered, src(edge), dst(edge))
    end
    return filtered
end

function _simo_recession_edge_styles(paths, graph::AbstractGraph)
    return Dict(
        edge => begin
            condition = _axis1d_interface_condition!(paths.condition_backend, src(edge), dst(edge))
            geometry = recession_geometry(condition)
            geometry.feasible && geometry.recession_dim == base_dimension(paths.fiber_problem) ?
                :solid : :dash
        end for edge in edges(graph)
    )
end
