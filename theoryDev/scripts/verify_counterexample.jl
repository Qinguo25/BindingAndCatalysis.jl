# Decisive check: does the 2-cycle 0 -> 1 -> 0 (weight L_13 - L_12 > 0) exist in
# BOTH D_f and D_g for the counterexample?
#
# Run:  ./run_julia.sh verify_counterexample.jl

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
epf(e) = findfirst(x -> x == e, full_edges)
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]

Random.seed!(11)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

f = [1, 5, 10, 7]
g = [1, 4, 3]

for (name, cfg, n) in (("f", f, 4), ("g", g, 3))
    edges = build_D(cfg, n, lk_level(n))
    println("=== $name = $cfg  (n = $n):  $(length(edges)) edges, fulldim = ", fulldim(cfg, n, lk_level(n)), " ===")
    # collapse parallel edges to max weight (Corollary A2)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    for k in sort(collect(keys(wmax)))
        println("   ", k[1], " -> ", k[2], "   w = ", round(wmax[k], digits=4))
    end
    # weight of the 2-cycle 0 <-> 1, if it exists
    if haskey(wmax, (0, 1)) && haskey(wmax, (1, 0))
        println("   >> 2-cycle 0<->1 total weight = ", round(wmax[(0,1)] + wmax[(1,0)], digits=4))
    else
        println("   >> NO 2-cycle 0<->1 (present edges: 0->1 = ", haskey(wmax,(0,1)),
                ", 1->0 = ", haskey(wmax,(1,0)), ")")
    end
    println()
end

# where do the 1 -> 0 edges come from in each?
function edge_sources(cfg, n, want)
    el = le(n)
    out = Tuple{Int,Int,Int,Float64}[]
    for i in 1:n
        if cfg[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), el)
                (j, 0) == want && push!(out, (j, 0, i, lk_level(n)[pos]))
            end
        else
            e = el[cfg[i]-n]
            j = e[1] == i ? e[2] : e[1]
            pij = findfirst(ed -> ed == (min(i, j), max(i, j)), el)
            (0, j) == want && push!(out, (0, j, i, -lk_level(n)[pij]))
            for k in 1:n
                (k == i || k == j) && continue
                pik = findfirst(ed -> ed == (min(i, k), max(i, k)), el)
                (k, j) == want && push!(out, (k, j, i, lk_level(n)[pik] - lk_level(n)[pij]))
            end
        end
    end
    return out
end

for (name, cfg, n) in (("f", f, 4), ("g", g, 3))
    println("sources of edge 1 -> 0 in $name: ", edge_sources(cfg, n, (1, 0)))
    println("sources of edge 0 -> 1 in $name: ", edge_sources(cfg, n, (0, 1)))
end
