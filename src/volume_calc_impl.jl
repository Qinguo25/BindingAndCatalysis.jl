export calc_chainlength

"""
    calc_chainlength(C::AbstractMatrix{<:Real})

Build a directed graph from rows of `C`: positive entries are sources, negative
entries are sinks, and every source in a row points to every sink in that row.

Returns a named tuple with:

  - `chainlength`: longest directed path length in edge count, or `Inf` if cyclic.
  - `graph`: the constructed `SimpleDiGraph`.
  - `source_only`, `sink_only`, `both`: dimensions grouped by their role across all rows.
  - `sources`, `sinks`: all dimensions that ever appear as source/sink.
"""
function calc_chainlength(C::AbstractMatrix{<:Real}; eps=1e-5)
    n_dim = size(C, 2)
    g = SimpleDiGraph(n_dim)
    sources = Set{Int}()
    sinks = Set{Int}()

    @inbounds for row_idx in axes(C, 1)
        row_sources = Int[]
        row_sinks = Int[]

        for col_idx in axes(C, 2)
            val = C[row_idx, col_idx]
            if val > eps
                push!(row_sources, col_idx)
                push!(sources, col_idx)
            elseif val < -eps
                push!(row_sinks, col_idx)
                push!(sinks, col_idx)
            end
        end

        for src in row_sources
            for dst in row_sinks
                add_edge!(g, src, dst)
            end
        end
    end

    chainlength = if is_cyclic(g)
        Inf
    else
        dist = zeros(Int, n_dim)
        for v in topological_sort_by_dfs(g)
            for dst in outneighbors(g, v)
                dist[dst] = max(dist[dst], dist[v] + 1)
            end
        end
        isempty(dist) ? 0 : maximum(dist)
    end

    source_only = setdiff(sources, sinks)
    sink_only = setdiff(sinks, sources)
    both = intersect(sources, sinks)

    return (; chainlength, graph=g, sources, sinks, source_only, sink_only, both)
end

#=====================================================================================#
# Shared statistical helper (used by multistability diagnostics)
#=====================================================================================#
# 根据命中次数 count、总样本数 N 和 z 值，计算 Wilson 置信区间的中心和半宽。
@inline function _wilson_center_margin(count::Int, N::Int, z::Float64)
    p̂ = count / N
    z2 = z * z
    denom = 1 + z2 / N
    center = (p̂ + z2 / (2N)) / denom
    # Guard against tiny negative roundoff near 0 in the Wilson half-width.
    radicand = max(0.0, p̂ * (1 - p̂) / N + z2 / (4N * N))
    margin = (z / denom) * sqrt(radicand)
    return center, margin
end
