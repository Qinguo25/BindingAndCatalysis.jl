export steady_state_regime_graph, steady_state_wall_image

# Columns form a basis for directions allowed by the source equalities.
function _steady_tangent(equalities)
    reduced, pivots = rref_exact(Matrix{Rational{BigInt}}(equalities))
    free = setdiff(axes(reduced, 2), pivots)
    basis = zeros(Rational{BigInt}, size(reduced, 2), length(free))
    basis[free, :] = Matrix{Int}(I, length(free), length(free))
    basis[pivots, :] = -reduced[1:length(pivots), free]
    return basis
end

# Every changed winner must tie on the common face. These normals point
# into the left cell; all constant weights are already in the source polyhedra.
function _steady_winner_ties(left, right, flux_map)
    normals = SparseVector{Rational{BigInt},Int}[]
    for (a, b) in zip(left.w_perm, right.w_perm)
        a == b || push!(normals, sparsevec([a,b], [1,-1], size(flux_map,2)))
    end
    active = left.network.active_fluxes
    for (left_fluxes, right_fluxes) in ((left.flux_pos, right.flux_pos), (left.flux_neg, right.flux_neg))
        for (a, b) in zip(left_fluxes, right_fluxes)
            a == b && continue
            i, j = searchsortedfirst(active, a), searchsortedfirst(active, b)
            push!(normals, flux_map[i, :] - flux_map[j, :])
        end
    end
    return normals
end

function _steady_shared_wall(left, right, first_cell, second_cell, flux_map)
    ties = _steady_winner_ties(left, right, flux_map)
    isempty(ties) && return nothing
    inward = first(ties)
    Tl, Tr = first_cell.tangent, second_cell.tangent
    cut = transpose(inward) * Tl
    (iszero(cut) || iszero(transpose(inward) * Tr)) && return nothing
    Tw = Tl * _steady_tangent(reshape(cut, 1, :))

    # Rule out intersections of higher codimension before calling CDD. A
    # simultaneous switch can still be a single facet when its ties coincide.
    iszero(second_cell.equalities * Tw) || return nothing
    all(h -> iszero(transpose(h) * Tw), ties) || return nothing
    lifted_dim, poly_xk = _poly_intersection_dim(first_cell.poly, second_cell.poly)
    lifted_dim == size(Tw, 2) || return nothing
    image = _steady_wall_projection(left, right, Tl, Tr, Tw, inward, -inward)
    return (; lifted_dim, poly_xk, image_dims=image.image_dims,
            wall_image_dim=image.wall_image_dim, collapsed_endpoints=image.collapsed,
            kind=image.kind)
end

"""
    steady_state_regime_graph(model)

Connect top-dimensional physical dominance regimes whose closures share an
accessible facet in the realizable `(log x, log v)` space. Vertices of
`report.graph` use physical regime IDs. A lower-dimensional cell retains its
vertex and has `report.cells[id].retained == false`.

Look up a shared wall as `report.walls[(min(i,j), max(i,j))]`. Its
`kind` is `:fold`, `:through`, `:collapse`, or `:distinct_hulls`.
`collapsed_endpoints` lists cells whose parameter image has the same
dimension as the wall image. `poly_xk` describes the wall in lifted source
coordinates. All target dimensions use the full `(log w, log K, log k)` chart.
`source_dim` removes the common rate kernel from `lifted_dim`; an empty
catalog has source dimension -1.

Pairs of top cells are screened by exact tangent ranks. Rational CDD geometry
preserves rational offsets and uses shared BigFloat approximations for prime
logarithms appearing in the source and target offsets.
"""
function steady_state_regime_graph(model::Bnc)
    cn = _steady_catalysis(model)
    regimes = get_steady_state_regimes(model)
    graph = SimpleGraph(length(regimes))
    walls = Dict{Tuple{Int,Int},NamedTuple}()
    _, rate_pivots = rref_exact(Matrix{Rational{BigInt}}(cn.F))
    kernel_dim = size(cn.F, 2) - length(rate_pivots)
    target_dim = size(cn.w_matrix, 1) + size(cn.bn.N, 1) + size(cn.F, 2)
    log_primes = Dict{Int,Rational{BigInt}}()
    geometry = map(regimes) do r
        C, _, ne = get_C_C0_nullity_xk(r)
        equalities = C[1:ne, :]
        tangent = _steady_tangent(equalities)
        return (; equalities, tangent, poly=_steady_source_poly(r, log_primes))
    end
    lifted_dim = maximum(g -> size(g.tangent, 2), geometry; init=-1)
    source_dim = isempty(geometry) ? -1 : lifted_dim - kernel_dim
    cells = map(regimes, geometry) do r, g
        d = size(g.tangent, 2)
        target_offset = _steady_offsets(_steady_target_offset(r), log_primes)
        return (; id=r.idx, regime=r, target_offset, lifted_dim=d, source_dim=d-kernel_dim,
                image_dim=_steady_target_dimension(r, g.tangent), retained=d==lifted_dim)
    end
    top = findall(c -> c.retained && c.source_dim > 0, cells)
    flux_map = hcat(big.(cn.Π), big.(cn.F))
    for (position, j) in enumerate(top), i in @view(top[1:(position - 1)])
        wall = _steady_shared_wall(regimes[i], regimes[j], geometry[i], geometry[j], flux_map)
        isnothing(wall) && continue
        add_edge!(graph, i, j)
        walls[(i,j)] = (; source_dim=wall.lifted_dim-kernel_dim, wall...)
    end
    return (; graph, cells, walls, source_dim, lifted_dim, target_dim)
end


"""
    steady_state_wall_image(report, i, j)

Return the closed image of the shared source facet in `(log w, log K, log k)`.
Either order of adjacent physical regime IDs selects the same wall.
"""
function steady_state_wall_image(report, i::Integer, j::Integer)
    a, b = minmax(i, j)
    wall = get(report.walls, (a,b), nothing)
    isnothing(wall) && throw(ArgumentError("Regimes $i and $j have no shared source facet."))
    cell = report.cells[a]
    return _steady_project_poly(cell.regime, wall.poly_xk, cell.target_offset)
end
