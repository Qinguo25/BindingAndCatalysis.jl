# Shared difference-graph machinery (Theorem A).
# Configs: f[i] = i (monomer) or species column n + pos (dimer).
#
# ---------------------------------------------------------------------------
# K CONVENTION (matches the package and Examples/AB_regime_map):
#
#     K_ij is the DISSOCIATION constant:   y_ij = x_i x_j / K_ij
#     equivalently  N log x = log K  with N = [1, 1, -1],
#     i.e.  log x_i + log x_j - log y_ij = log K_ij.
#
#     K_ij SMALL  <=>  binding TIGHT.
#
# Every `logK` argument below is therefore the array
#
#     Lam_ij := -ln K_ij          ("affinity";   Lam LARGE <=> binding TIGHT)
#
# in the edge list order [(1,2), (1,3), ..., (n-1,n)].  The edge formulas are
# exactly the cycle conditions of Theorem A rewritten in Lam; with this
# substitution no formula changes, only the sign convention of the input.
# ---------------------------------------------------------------------------
using LinearAlgebra

function edge_list_of(n::Int)
    return [(i, j) for i in 1:n for j in (i+1):n]
end

function build_D(f::Vector{Int}, n::Int, logK::Vector{Float64})
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), edge_list)
                push!(edges, (j, 0, logK[pos]))
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i, j), max(i, j)), edge_list)
            push!(edges, (0, j, -logK[pos_ij]))
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i, k), max(i, k)), edge_list)
                push!(edges, (k, j, logK[pos_ik] - logK[pos_ij]))
            end
        end
    end
    return edges
end

function cycle_analysis(edges::Vector{Tuple{Int,Int,Float64}}, n::Int)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        key = (a, b)
        wmax[key] = max(get(wmax, key, -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    cycles = Float64[]
    visited = falses(n + 1)
    function dfs(v::Int, start::Int, total::Float64, len::Int)
        if len > 0 && v == start
            push!(cycles, total)
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            dfs(u, start, total + w, len + 1)
        end
        visited[v+1] = false
        return
    end
    for s in 0:n
        dfs(s, s, 0.0, 0)
    end
    return cycles
end

# early-exit variant: return false on the first cycle with weight >= -1e-9
function has_bad_cycle(edges::Vector{Tuple{Int,Int,Float64}}, n::Int)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        key = (a, b)
        wmax[key] = max(get(wmax, key, -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    visited = falses(n + 1)
    found = Ref(false)
    function dfs(v::Int, start::Int, total::Float64, len::Int)
        if found[]
            return
        end
        if len > 0 && v == start
            if total >= -1e-9
                found[] = true
            end
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            dfs(u, start, total + w, len + 1)
            found[] && break
        end
        visited[v+1] = false
        return
    end
    for s in 0:n
        found[] && break
        dfs(s, s, 0.0, 0)
    end
    return found[]
end

fulldim(f::Vector{Int}, n::Int, logK::Vector{Float64}) = !has_bad_cycle(build_D(f, n, logK), n)
anydim(f::Vector{Int}, n::Int, logK::Vector{Float64}) = maximum(cycle_analysis(build_D(f, n, logK), n); init=-Inf) <= 1e-9

# genericity: minimum |cycle weight| over all configs (0 => the rep lies on a wall)
function min_abs_cycle(n::Int, logK::Vector{Float64}, configs)
    m = Inf
    for f in configs
        for w in cycle_analysis(build_D(f, n, logK), n)
            m = min(m, abs(w))
        end
    end
    return m
end
