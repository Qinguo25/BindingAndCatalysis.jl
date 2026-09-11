# Validate D_f and the cycle test on the alleged counterexample.
#
# Prints the weighted edges of D_f for f = [1,5,10,7] at n=4 and for its shadow
# g = [1,4,3] at n=3, plus every simple cycle with nonneg weight, so the
# apparent contradiction (a positive cycle in the shadow of a present perm) can
# be located precisely.
#
# Run:  ./run_julia.sh validate_D.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
epf(e) = findfirst(x -> x == e, full_edges)
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]

seed = 11
Random.seed!(seed)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
Lfull(i, j) = lk_full[epf((min(i, j), max(i, j)))]
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

println("L(1,2) = ", Lfull(1,2), "  L(1,3) = ", Lfull(1,3), "  L(2,3) = ", Lfull(2,3))
println("lk_level(3) = ", lk_level(3))
println()

function describe(f, n)
    println("--- f = $f   (n = $n) ---")
    edges = build_D(f, n, lk_level(n))
    for (a, b, w) in edges
        println("    $a -> $b   w = $(round(w, digits=4))")
    end
    println("    fulldim = ", fulldim(f, n, lk_level(n)))

    # enumerate simple cycles explicitly, print nonneg ones
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    visited = falses(n + 1)
    path = Int[]
    println("    cycles with weight >= -1e-9:")
    anybad = false
    function dfs(v, start, total)
        if length(path) > 1 && v == start
            if total >= -1e-9
                anybad = true
                println("       ", join(path, " -> "), " -> ", start, "   weight = ",
                        round(total, digits=4))
            end
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        push!(path, v)
        for (u, w) in adj[v+1]
            dfs(u, start, total + w)
        end
        pop!(path)
        visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, 0.0)
    end
    anybad || println("       (none)")
    println()
end

describe([1, 5, 10, 7], 4)
describe([1, 4, 3], 3)

# Now: the subgraph of D_f induced on {0,1,2,3} versus D_g
println("=== induced subgraph comparison ===")
f = [1, 5, 10, 7]; g = [1, 4, 3]
edges_f = Dict{Tuple{Int,Int},Float64}()
for (a, b, w) in build_D(f, 4, lk_level(4))
    if a <= 3 && b <= 3
        edges_f[(a, b)] = max(get(edges_f, (a, b), -Inf), w)
    end
end
edges_g = Dict{Tuple{Int,Int},Float64}()
for (a, b, w) in build_D(g, 3, lk_level(3))
    edges_g[(a, b)] = max(get(edges_g, (a, b), -Inf), w)
end
println("edge (a->b):  weight in D_f induced   weight in D_g")
for k in sort(collect(union(keys(edges_f), keys(edges_g))))
    println("   ", k, "   ", get(edges_f, k, NaN), "   ", get(edges_g, k, NaN))
end
