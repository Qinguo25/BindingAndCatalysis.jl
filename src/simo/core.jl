mutable struct SIMOPaths{T}
    bn::Bnc{T}
    fiber_problem::FiberProblem{Bnc{T}}
    qK_grh::SimpleDiGraph
    change_qK_idx::Int
    condition_method::Symbol
    condition_backend::Axis1DPairMemoBackend{T}
    asymptotic::Bool

    sources::Vector{Int}
    sinks::Vector{Int}
    paths_dict::Union{Nothing, Dict{Tuple{Vararg{Int}}, Int}}
    rgm_paths::Vector{Vector{Int}}

    path_polys::Vector{Polyhedron}
    path_volume::Vector{Volume}

    path_volume_is_calc::BitVector
    path_polys_is_calc::BitVector
    path_feasible::Vector{Union{Nothing, Bool}}

    function SIMOPaths(
        model::Bnc{T},
        fiber_problem,
        qK_grh,
        change_qK_idx,
        condition_method,
        condition_backend,
        sources,
        sinks,
        rgm_paths,
        asymptotic::Bool=false,
    ) where {T}
        path_polys = Vector{Polyhedron}(undef, length(rgm_paths))
        path_volume = Vector{Volume}(undef, length(rgm_paths))
        path_volume_is_calc = falses(length(rgm_paths))
        path_polys_is_calc = falses(length(rgm_paths))
        path_feasible = Vector{Union{Nothing, Bool}}(nothing, length(rgm_paths))
        return new{T}(
            model,
            fiber_problem,
            qK_grh,
            Int(change_qK_idx),
            condition_method,
            condition_backend,
            asymptotic,
            sources,
            sinks,
            nothing,
            rgm_paths,
            path_polys,
            path_volume,
            path_volume_is_calc,
            path_polys_is_calc,
            path_feasible,
        )
    end
end

@inline function _is_isolated_singular_simo_regime(
    model::Bnc, qK_grh::AbstractGraph, idx::Integer
)::Bool
    v = Int(idx)
    return indegree(qK_grh, v) == 0 &&
           outdegree(qK_grh, v) == 0 &&
           get_nullity(model, v) > 0
end

function _normalize_simo_paths(rgm_paths, n_vertices::Integer)
    paths = [Int.(collect(path)) for path in rgm_paths]
    for (path_idx, path) in enumerate(paths)
        isempty(path) && throw(ArgumentError("regime path $(path_idx) must not be empty."))
        all(idx -> 1 <= idx <= n_vertices, path) || throw(
            ArgumentError(
                "regime path $(path_idx) contains an index outside 1:$(n_vertices)."
            ),
        )
        length(unique(path)) == length(path) ||
            throw(ArgumentError("regime path $(path_idx) must not repeat a regime."))
    end
    return paths
end

function _validate_simo_path_edges!(
    paths::AbstractVector{<:AbstractVector{<:Integer}}, qK_graph::AbstractGraph
)
    for (path_idx, path) in enumerate(paths)
        for (from, to) in zip(path, @view(path[2:end]))
            has_edge(qK_graph, from, to) || throw(
                ArgumentError(
                    "regime path $(path_idx) uses $(from) -> $(to), which is not an " *
                    "oriented edge of the SIMO graph for the selected qK coordinate.",
                ),
            )
        end
    end
    return paths
end

function SIMOPaths(
    model::Bnc{T},
    change_qK;
    rgm_paths=nothing,
    asymptotic::Bool=false,
    condition_method::Symbol=:pair_memo_dag,
    condition_solver=_UNSET_KEYWORD,
) where {T}
    if condition_solver !== _UNSET_KEYWORD
        migration = if condition_solver === :dag
            "use `condition_method=:pair_memo_dag`."
        elseif condition_solver === :recursive
            "the recursive solver was removed; use `condition_method=:pair_memo_dag`."
        else
            "use `condition_method=:pair_memo_dag`."
        end
        throw(
            ArgumentError(
                "keyword `condition_solver` is no longer supported; use " *
                "`condition_method` instead. For `condition_solver=$(repr(condition_solver))`, " *
                migration,
            ),
        )
    end
    condition_method === :pair_memo_dag || throw(
        ArgumentError(
            "unsupported condition_method=$(repr(condition_method)); only " *
            "`:pair_memo_dag` is supported.",
        ),
    )
    change_qK_idx = locate_sym_qK(model, change_qK)
    interface_cache = Dict{Axis1DPairKey, Polyhedron}()
    full_qK_grh = get_SIMO_graph(model, change_qK)
    qK_grh = asymptotic ? _asymptotic_simo_graph(
        model, full_qK_grh, change_qK_idx, interface_cache
    ) : full_qK_grh

    if rgm_paths === nothing
        # Removing an edge must not create artificial scan endpoints.
        sources, sinks = get_sources_sinks(model, full_qK_grh)
        rgm_paths = _enumerate_paths(qK_grh; sources, sinks)
        rgm_paths = _normalize_simo_paths(rgm_paths, n_regimes(model))
    else
        rgm_paths = _normalize_simo_paths(rgm_paths, n_regimes(model))
        _validate_simo_path_edges!(rgm_paths, full_qK_grh)
        if asymptotic
            filter!(path -> all(
                has_edge(qK_grh, from, to) for (from, to) in zip(path, @view(path[2:end]))
            ), rgm_paths)
        end
        qK_grh = graph_from_paths(rgm_paths, n_regimes(model))
        sources, sinks = get_sources_sinks(qK_grh)
    end
    is_cyclic(qK_grh) && throw(
        ArgumentError("the union of SIMO regime paths must form a directed acyclic graph."),
    )

    filter!(rgm_paths) do path
        length(path) > 1 || get_nullity(model, only(path)) == 0
    end

    if isempty(rgm_paths)
        sources = Int[]
        sinks = Int[]
    else
        sources = unique(Int(first(p)) for p in rgm_paths)
        sinks = unique(Int(last(p)) for p in rgm_paths)
    end

    fiber_problem = FiberProblem(
        model, FiberChart(model.n, change_qK_idx); parameter_chart=:qK
    )
    condition_backend = Axis1DPairMemoBackend(
        _build_axis1d_problem(model, change_qK_idx, qK_grh, sources, sinks)
    )
    merge!(condition_backend.interface_prisms, interface_cache)

    paths = SIMOPaths(
        model,
        fiber_problem,
        qK_grh,
        change_qK_idx,
        condition_method,
        condition_backend,
        sources,
        sinks,
        rgm_paths,
        asymptotic,
    )
    asymptotic && _filter_asymptotic_paths!(paths)
    return paths
end

get_fiber_problem(grh::SIMOPaths) = grh.fiber_problem
get_slice_types(grh::SIMOPaths) = OrderedRegimePath.(grh.rgm_paths)
get_sources(grh::SIMOPaths) = sort!(copy(grh.sources))
get_sinks(grh::SIMOPaths) = sort!(copy(grh.sinks))
get_change_qK_idx(grh::SIMOPaths) = grh.change_qK_idx

function _ensure_paths_dict!(grh::SIMOPaths)
    isnothing(grh.paths_dict) || return grh.paths_dict
    grh.paths_dict = Dict{Tuple{Vararg{Int}}, Int}(
        Tuple(path) => idx for (idx, path) in enumerate(grh.rgm_paths)
    )
    return grh.paths_dict
end

"""
    _build_path_edge_index(rgm_paths::AbstractVector{<:AbstractVector{<:Integer}})

为一组路径构建“去重后的无向边索引”。

该函数会遍历每条路径中相邻节点组成的边，并将边 `(u, v)` 与 `(v, u)`
视为同一条无向边，统一映射到一个唯一的整数编号。

返回值包含两部分：
- `edge_keys::Vector{Tuple{Int,Int}}`：  所有去重后的边，按首次出现顺序存储。
- `path_edge_idxs::Vector{Vector{Int}}`：  每条路径对应的边编号序列，其中每个编号指向 `edge_keys` 中的一条边。

# 参数
- `rgm_paths`：路径集合；每条路径由一串节点编号组成。

# 返回
- `(edge_keys, path_edge_idxs)`

# 说明
- 路径长度小于 2 时，不产生边，对应返回空的边编号列表。
- 边按无向方式处理，因此路径 `[..., u, v, ...]` 和 `[..., v, u, ...]`
  中对应边会共享同一个索引。

# 示例
```julia
rgm_paths = [[1, 3, 5], [5, 3, 1], [1, 2]]
edge_keys, path_edge_idxs = _build_path_edge_index(rgm_paths)

# edge_keys == [(1, 3), (3, 5), (1, 2)]
# path_edge_idxs == [[1, 2], [2, 1], [3]]
```
"""

function _build_path_edge_index(rgm_paths::AbstractVector{<:AbstractVector{<:Integer}})
    total_refs = sum(max(length(path) - 1, 0) for path in rgm_paths)
    edge_keys = Tuple{Int, Int}[]
    sizehint!(edge_keys, total_refs)
    edge_dict = Dict{Tuple{Int, Int}, Int}()
    path_edge_idxs = Vector{Vector{Int}}(undef, length(rgm_paths))

    for (path_idx, path) in enumerate(rgm_paths)
        n_edges = max(length(path) - 1, 0)
        idxs = Vector{Int}(undef, n_edges)
        @inbounds for i in 1:n_edges
            u = Int(path[i])
            v = Int(path[i + 1])
            a, b = u < v ? (u, v) : (v, u)
            edge_key = (a, b)
            edge_idx = get!(edge_dict, edge_key) do
                push!(edge_keys, edge_key)
                length(edge_keys)
            end
            idxs[i] = edge_idx
        end
        path_edge_idxs[path_idx] = idxs
    end

    return edge_keys, path_edge_idxs
end

function get_indices(
    grh::SIMOPaths, pth_idx::Union{Nothing, Integer, AbstractVector}=nothing
)
    return if isnothing(pth_idx)
        collect(1:length(grh.rgm_paths))
    else
        Int.(get_idx.(Ref(grh), pth_idx))
    end
end

@inline function _path_indices_to_calculate(
    is_calc::BitVector, pth_idx::AbstractVector{<:Integer}; recompute::Bool=false
)
    idxs = Int.(pth_idx)
    return recompute ? idxs : filter(i -> !is_calc[i], idxs)
end

function get_neighbor_graph_qK(grh::SIMOPaths; asymptotic::Bool=grh.asymptotic)
    return asymptotic && !grh.asymptotic ? _asymptotic_simo_graph(
        grh.bn, grh.qK_grh, grh.change_qK_idx, grh.condition_backend.interface_prisms
    ) : grh.qK_grh
end
get_SIMO_graph(grh::SIMOPaths; kwargs...) = get_neighbor_graph_qK(grh; kwargs...)
function get_SIMO_graph(model::Bnc, change_qK; kwargs...)
    return get_SIMO_graph(get_regimes_graph!(model), change_qK; kwargs...)
end

"""
    get_SIMO_graph(model, input; asymptotic=false)

Orient the binding neighbor graph along one qK input. With `asymptotic=true`,
discard edges whose projected interface condition has a recession cone smaller
than the held-parameter space. This is a necessary condition for a generic
asymptotic path; `SIMOPaths(...; asymptotic=true)` also checks the whole path.
"""
function get_SIMO_graph(grh::RegimeGraph, change_qK; asymptotic::Bool=false)::SimpleDiGraph
    bn = get_binding_network(grh)
    change_qK_idx = locate_sym_qK(bn, change_qK)

    n = length(grh.neighbors)
    g = SimpleDiGraph(n)
    for (i, edges) in enumerate(grh.neighbors)
        get_nullity(bn, i) > 1 && continue
        for e in edges
            if !_edge_has_qK_interface(grh, e) || e.to < i
                continue
            end
            val = _edge_qK_interface(grh, e)[1][change_qK_idx]
            if val > 1e-6
                add_edge!(g, i, e.to)
            elseif val < -1e-6
                add_edge!(g, e.to, i)
            end
        end
    end

    return asymptotic ? _asymptotic_simo_graph(bn, g, change_qK_idx) : g
end

function _asymptotic_simo_graph(
    model::Bnc, graph::SimpleDiGraph, input_idx::Int,
    interface_cache::Dict{Axis1DPairKey, Polyhedron}=Dict{Axis1DPairKey, Polyhedron}(),
)
    filtered = copy(graph)
    for edge in edges(graph)
        from, to = src(edge), dst(edge)
        key = _undirected_pair_key(from, to)
        condition = get!(interface_cache, key) do
            _axis1d_interface_condition(model, from, to, input_idx)
        end
        geometry = recession_geometry(condition)
        if !geometry.feasible || geometry.recession_dim < model.n - 1
            rem_edge!(filtered, from, to)
        end
    end
    return filtered
end

function get_path(grh::SIMOPaths, pth_idx::Integer; return_idx::Bool=false)
    rgm_idxs = grh.rgm_paths[pth_idx]
    return return_idx ? copy(rgm_idxs) : get_perm.(Ref(get_binding_network(grh)), rgm_idxs)
end

function get_path(grh::SIMOPaths, pth::AbstractVector; return_idx::Bool=false)
    bn = get_binding_network(grh)
    return return_idx ? get_idx.(Ref(bn), pth) : get_perm.(Ref(bn), pth)
end
get_path(grh::SIMOPaths, pth::Tuple; kwargs...) = get_path(grh, collect(pth); kwargs...)

get_binding_network(grh::SIMOPaths, args...) = grh.bn
function get_C_C0_nullity_qK(grh::SIMOPaths, pth_idx; remove_h_redundancy::Bool=false)
    C, C0, nullity = get_C_C0_nullity(get_polyhedron(grh, pth_idx))
    return _maybe_remove_h_redundancy(
        C, C0, nullity; remove_h_redundancy=remove_h_redundancy
    )
end

get_idx(grh::SIMOPaths, pth::AbstractVector) =
    let
        bn = get_binding_network(grh)
        idxs = get_idx.(Ref(bn), pth)
        _ensure_paths_dict!(grh)[Tuple(idxs)]
    end
get_idx(grh::SIMOPaths, pth::Tuple) = get_idx(grh, collect(pth))
get_idx(grh::SIMOPaths, pth::Integer) = pth
