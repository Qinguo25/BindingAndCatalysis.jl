# Which rows get dropped in the rescue, and why?
#
# rescuestruct.jl: of the projections outside C_n, ~57% are rescued by re-pointing
# alone (same dimer rows), ~43% need rows DROPPED (drop size up to 3 at n=5).
# This script prints, for dropped cases, the projection g, the minimal container
# h0, which rows were dropped, and the difference-graph cycle that makes g thin --
# looking for the invariant that decides which rows must go.
#
# Run:  ./run_julia.sh dropped.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

# the script always works with the n <= 6 edge universe, so that
# lk_level(m) is well defined for every m it inspects; the ARGS[1] form was a
# leftover that broke when invoked as `dropped.jl 4`.
NMAX = 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]

row_options(n) = [vcat([i], [n + pos for (pos, e) in enumerate(le(n)) if i in e]) for i in 1:n]
function all_configs(n)
    opts = row_options(n)
    out = Vector{Vector{Int}}()
    function rec(i, acc)
        i > n && (push!(out, copy(acc)); return)
        for o in opts[i]
            push!(acc, o); rec(i + 1, acc); pop!(acc)
        end
    end
    rec(1, Int[])
    return out
end
target_of(f, i, n) = f[i] == i ? 0 : (e = edge_of_col(n, f[i]); e[1] == i ? e[2] : e[1])
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
dset(f, n) = Set(dimer_rows(f, n))
function admissible(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n); t != 0 && (succ[i] = t)
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            if k !== nothing
                length(seen[k:end]) == 2 || return false
                break
            end
            push!(seen, v); v = succ[v]
        end
    end
    return true
end
function shadow(f, n)
    g = Int[]
    for i in 1:n
        c = f[i]
        if c == i || c == col_of(n + 1, i, n + 1)
            push!(g, i)
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            push!(g, col_of(n, i, j))
        end
    end
    return g
end

# the specific nonnegative cycles of D_g (weights, as node lists)
function bad_cycles(g, n, lk)
    edges = build_D(g, n, lk)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    out = Vector{Any}()
    visited = falses(n + 1); path = Int[]
    function dfs(v, start, total)
        if length(path) > 1 && v == start
            total >= -1e-9 && push!(out, (copy(path), total))
            return
        end
        visited[v+1] && return
        visited[v+1] = true; push!(path, v)
        for (u, w) in adj[v+1]
            dfs(u, start, total + w)
        end
        pop!(path); visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, 0.0)
    end
    return out
end

function analyse(n, lk_full; show = 6)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]
    shown = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        Dg = dset(g, n)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        isempty(cont) && continue
        any(h0 -> dset(h0, n) == Dg, cont) && continue      # re-pointing suffices
        h0 = argmin(h0 -> length(dset(h0, n)), cont)
        dropped = setdiff(Dg, dset(h0, n))
        shown >= show && continue
        shown += 1
        println("   g = $g   dimers(h) = $(sort(collect(Dg)))")
        println("      h0 = $h0   dimers(h0) = $(sort(collect(dset(h0, n))))   dropped rows = $(sort(collect(dropped)))")
        for (cyc, w) in bad_cycles(g, n, lk_level(n))
            println("        thin because of cycle ", join(cyc, "->"), "->", cyc[1],
                    "  weight ", round(w, digits=4))
        end
        tg = [target_of(g, i, n) for i in dimer_rows(g, n)]
        th = [target_of(h0, i, n) for i in dimer_rows(h0, n)]
        println("        targets in g: $(tg)   targets in h0: $(th)")
    end
end

for seed in [123]
    Random.seed!(seed)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    println("### seed $seed, n = 4")
    analyse(4, lk_full; show = 6)
    println()
    println("### seed $seed, n = 5 (first 4)")
    analyse(5, lk_full; show = 4)
end
