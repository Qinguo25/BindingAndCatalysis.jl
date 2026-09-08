include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(21)

# symbolic edges: each edge weight = integer coefficient vector over the L's
function build_D_symbolic(f::Vector{Int}, n::Int)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    r = length(edge_list)
    edges = Tuple{Int,Int,Vector{Int}}[]
    zero = zeros(Int, r)
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), edge_list)
                c = copy(zero); c[pos] = 1
                push!(edges, (j, 0, c))
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i, j), max(i, j)), edge_list)
            c0 = copy(zero); c0[pos_ij] = -1
            push!(edges, (0, j, c0))
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i, k), max(i, k)), edge_list)
                c = copy(zero); c[pos_ik] = 1; c[pos_ij] -= 1
                push!(edges, (k, j, c))
            end
        end
    end
    return edges
end

function symbolic_cycles(f::Vector{Int}, n::Int)
    edges = build_D_symbolic(f, n)
    r = length(edges) > 0 ? length(edges[1][3]) : 0
    adj = [Vector{Tuple{Int,Vector{Int}}}() for _ in 1:(n+1)]
    for (a, b, w) in edges
        push!(adj[a+1], (b, w))
    end
    cycles = Vector{Vector{Int}}()
    visited = falses(n + 1)
    function dfs(v::Int, start::Int, total::Vector{Int}, len::Int)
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
    z = zeros(Int, r)
    for s in 0:n
        dfs(s, s, copy(z), 0)
    end
    return cycles
end

function has_choice_cycle_len3plus(f::Vector{Int}, n::Int)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    g = Dict{Int,Int}()
    for i in 1:n
        if f[i] != i
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    for i in keys(g)
        dist = Dict{Int,Int}()
        cur = i
        t = 0
        while haskey(g, cur)
            if haskey(dist, cur)
                return t - dist[cur] >= 3
            end
            dist[cur] = t
            cur = g[cur]
            t += 1
        end
    end
    return false
end

function run_n(n::Int, row_opts)
    configs = Vector{Vector{Int}}()
    function rec(i::Int, acc::Vector{Int})
        if i > n
            push!(configs, copy(acc))
            return
        end
        for o in row_opts[i]
            push!(acc, o)
            rec(i + 1, acc)
            pop!(acc)
        end
    end
    rec(1, Int[])
    println("n=", n, "  configs=", length(configs))
    # Theorem B (refined): choice-cycle>=3  <=>  degenerate for all K
    #  i.e. cycles contain a zero vector OR an opposite pair (c, -c)
    nok = 0
    for f in configs
        cyc = symbolic_cycles(f, n)
        haszero = any(c -> all(==(0), c), cyc)
        cs = Set(cyc)
        hasopp = any(c -> (all(==(0), c) ? false : (-c in cs)), cyc)
        degenerate = haszero || hasopp
        hascc = has_choice_cycle_len3plus(f, n)
        if degenerate != hascc
            nok += 1
            println("  Theorem B violation: f=", f, " zero=", haszero,
                    " opp=", hasopp, " choice>=3=", hascc)
        end
    end
    println("  Theorem B symbolic check: ", nok == 0 ? "PASSED" : "FAILED ($nok)")
    # distinct nonzero forms = the wall set
    forms = Set{Vector{Int}}()
    for f in configs
        for c in symbolic_cycles(f, n)
            all(==(0), c) && continue
            push!(forms, c)
        end
    end
    println("  distinct nonzero cycle forms: ", length(forms))
    return configs, forms
end

n3 = 3
row3 = [[1,4,5],[2,4,6],[3,5,6]]
configs3, forms3 = run_n(n3, row3)
println("n=3 wall forms:")
for fm in sort(collect(forms3), by=x -> join(x, ","))
    println("   ", fm)
end

n4 = 4
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4, forms4 = run_n(n4, row4)
println("n=4 wall forms (first 40):")
for fm in sort(collect(forms4), by=x -> join(x, ","))[1:min(40, end)]
    println("   ", fm)
end
