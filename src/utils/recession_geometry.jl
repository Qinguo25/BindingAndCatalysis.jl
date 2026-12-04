export recession_geometry, facet_recession_geometry, edge_recession_geometry

"""
    recession_geometry(poly) -> NamedTuple

Report feasibility, ambient dimension, affine dimension, and recession-cone
dimension of a closed polyhedron. `asymptotic` means that its recession cone
has the same dimension as the polyhedron, including in a relative affine hull.
An empty polyhedron has `dim == recession_dim == -1`.

This query uses the package's floating-point CDD backend and its linearity
detection; exact model coefficients do not make this an exact-arithmetic
dimension certificate. The input polyhedron is not modified.
"""
function recession_geometry(poly::Polyhedron)
    normalized = _poly_normalized_copy(poly)
    feasible = !isempty(normalized)
    ambient_dim = fulldim(normalized)
    dim_val = feasible ? dim(normalized) : -1
    recession_dim = if feasible
        C, C0, nullity = _polyhedron_to_C_C0_nullity(normalized)
        cone = _build_polyhedron_from_C_C0(
            C, zeros(length(C0)), nullity; canonicalize=true
        )
        dim(cone)
    else
        -1
    end
    return (;
        feasible,
        ambient_dim,
        dim=dim_val,
        recession_dim,
        asymptotic=feasible && recession_dim == dim_val,
    )
end

"""
    facet_recession_geometry(poly, c, c0=0) -> NamedTuple

Intersect `poly` with the closed hyperplane `c ⋅ z + c0 == 0` and classify it
relative to `poly`. The result contains `recession_geometry(poly)` fields and
`facet_feasible`, `facet_dim`, `facet_recession_dim`,
`facet_full_recession`, and `kind`.

For a supporting facet, `kind == :width` means that the facet retains the
entire recession cone of its source. Its normal annihilates the span of that
cone. `kind == :recession_boundary` means that its recession cone is a proper
face of the source recession cone. `:empty` and `:not_facet` distinguish absent
intersections, cuts through an interior, and equations already satisfied by
the whole source polyhedron.

`facet_full_recession` compares the facet's recession dimension to its own
affine dimension; it is distinct from `kind`. Neither field alone certifies
the existence of a full-dimensional parameter family of complete paths.
Calculations use the floating-point CDD backend, as in `recession_geometry`.
"""
function facet_recession_geometry(poly::Polyhedron, c, c0::Real=0)
    normal = Float64.(collect(vec(c)))
    length(normal) == fulldim(poly) || throw(
        DimensionMismatch(
            "facet normal has length $(length(normal)); expected $(fulldim(poly))."
        ),
    )
    offset = Float64(c0)
    all(isfinite, normal) && isfinite(offset) ||
        throw(ArgumentError("facet coefficients must be finite."))

    source = recession_geometry(poly)
    plane = _build_polyhedron_from_C_C0(
        reshape(normal, 1, length(normal)), [offset], 1; canonicalize=true
    )
    face = _poly_normalized_copy(intersect(poly, plane))
    face_geometry = recession_geometry(face)
    kind = if !face_geometry.feasible
        :empty
    elseif face_geometry.dim != source.dim - 1
        :not_facet
    elseif !(issubset(poly, HalfSpace(normal, -offset)) ||
             issubset(poly, HalfSpace(-normal, offset)))
        :not_facet
    elseif face_geometry.recession_dim == source.recession_dim
        :width
    else
        :recession_boundary
    end
    return (;
        source...,
        facet_feasible=face_geometry.feasible,
        facet_dim=face_geometry.dim,
        facet_recession_dim=face_geometry.recession_dim,
        facet_full_recession=face_geometry.asymptotic,
        kind,
    )
end

function _graph_source_chart(grh::RegimeGraph, chart)
    isnothing(grh.bn) && throw(
        ArgumentError(
            "this RegimeGraph has no model-backed native source polyhedra; " *
            "use recession_geometry or facet_recession_geometry on the original polyhedra."
        ),
    )
    native = if grh.bn isa CatalysisData
        :v
    elseif haskey(grh.space_idx, :x)
        :x
    elseif haskey(grh.space_idx, :xk)
        :xk
    else
        throw(ArgumentError("this RegimeGraph has no supported native source chart."))
    end
    resolved = isnothing(chart) ? native : Symbol(chart)
    allowed = grh.bn isa CatalysisData ? (:v, :xk) : (native,)
    resolved in allowed || throw(
        ArgumentError(
            "source recession geometry supports $(allowed) for this graph, " *
            "got $(repr(resolved)); projected parameter interfaces are not native facets."
        ),
    )
    haskey(grh.space_idx, resolved) || throw(
        ArgumentError("this RegimeGraph does not contain source chart $(repr(resolved))."),
    )
    return resolved
end

_native_edge_chart(grh::RegimeGraph) = _graph_source_chart(grh, nothing)

function _graph_source_poly(grh::RegimeGraph, idx::Integer; chart=nothing)
    resolved = _graph_source_chart(grh, chart)
    i = Int(idx)
    checkbounds(grh.neighbors, i)
    C, C0 = if grh.bn isa CatalysisData
        regime = get_catalysis_regime(grh.bn, i)
        resolved === :v ? get_C_C0_v(regime) : get_C_C0_xk(regime)
    elseif resolved === :x
        get_C_C0_x(get_binding_regime(grh.bn, i; inv_info=false))
    else
        get_C_C0_xk(get_dynamic_regime(grh.bn, i))
    end
    return _build_polyhedron_from_C_C0(C, C0, 0; canonicalize=true)
end

function _graph_source_interface(grh::RegimeGraph, edge::RegimeEdge, chart::Symbol)
    space = _space(grh, chart)
    idx, sign = _edge_idx_sign(edge, space)
    idx != 0 || throw(
        ArgumentError("the requested edge has no interface in source chart $(repr(chart))."),
    )
    hp = get_hyperplane(grh.hp_data[space], idx)
    if hp isa Hyperplane_perm
        c, c0 = _calc_c_c0(hp, grh.hp_data[space].n, sign)
        return vec(c), c0
    end
    return _calc_c_c0(hp, sign)
end

"""
    edge_recession_geometry(graph, from, to; chart=nothing) -> NamedTuple

Inspect a stored edge in its native dominance geometry: binding `:x`,
catalysis `:v` (or explicitly `:xk`), and combined BNC `:xk`. These source
polyhedra describe dominance before imposing catalytic steady-state balance.
Parameter charts such as `:qK` and `:wKk` are deliberately excluded because a
singular projection can change facet dimensions.

`source` and `target` contain the two endpoint facet diagnostics. The actual
intersection has `interface_dim`, `interface_recession_dim`, and
`interface_full_recession`. `kind` agrees with the endpoint classifications
when possible and is `:mixed` when a width facet of one endpoint is a
recession boundary of the other. A stored edge need not remain a facet after
a non-injective map, in which case `kind == :not_facet`.

This query does not filter paths: a scan-specific rejection requires checking
the recession dimension of the projected, constrained interface condition in
the allowed base space, followed by the complete path condition.
"""
function edge_recession_geometry(grh::RegimeGraph, from::Integer, to::Integer; chart=nothing)
    resolved = _graph_source_chart(grh, chart)
    return _edge_recession_geometry(grh, from, to, resolved, Dict{Int, Polyhedron}())
end

# A batch consumer can reuse one short-lived source-polyhedron cache. Nothing
# is retained on RegimeGraph, so this cannot become a stale model-level cache.
function _edge_recession_geometry(
    grh::RegimeGraph,
    from::Integer,
    to::Integer,
    resolved::Symbol,
    source_polys::AbstractDict,
)
    i, j = Int(from), Int(to)
    checkbounds(grh.neighbors, i)
    checkbounds(grh.neighbors, j)
    position = get(grh.edge_pos[i], j, nothing)
    isnothing(position) && throw(ArgumentError("no stored regime edge $(i) -> $(j)."))
    edge = grh.neighbors[i][position]
    c, c0 = _graph_source_interface(grh, edge, resolved)
    source_poly = get!(source_polys, i) do
        _graph_source_poly(grh, i; chart=resolved)
    end
    target_poly = get!(source_polys, j) do
        _graph_source_poly(grh, j; chart=resolved)
    end
    source = facet_recession_geometry(source_poly, c, c0)
    target = facet_recession_geometry(target_poly, c, c0)
    interface = recession_geometry(intersect(source_poly, target_poly))
    kind = if !interface.feasible
        :empty
    elseif source.kind === :not_facet || target.kind === :not_facet ||
           interface.dim != source.facet_dim || interface.dim != target.facet_dim
        :not_facet
    elseif source.kind == target.kind
        source.kind
    else
        :mixed
    end
    return (;
        from=i,
        to=j,
        chart=resolved,
        source,
        target,
        interface_dim=interface.dim,
        interface_recession_dim=interface.recession_dim,
        interface_full_recession=interface.asymptotic,
        kind,
    )
end
