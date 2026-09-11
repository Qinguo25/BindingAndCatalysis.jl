# A direct feasibility test for the projection: does P admit a point realising a
# given candidate h0?
#
# projection.jl picked the longest-path VERTEX of P, whose pattern has MORE dimers
# than the shadow (e.g. for f = [1,5,10,7], n=3: g = [1,4,3] with dimers {2}, but the
# vertex pattern is [5,4,5] with dimers {1,2,3}). So the vertex is not the right
# point. The right question is:
#
#   for a candidate h0 in C_n with dimers(h0) subseteq dimers(g),
#   is there u in P whose pattern is h0?  i.e. is the system
#        u_b - u_a >= w           for every base edge (a,b,w) of D_f
#        u_b - u_a >= w + eps     for every edge (a,b,w) of D_{h0}
#   feasible?
#
# (The second family is what makes h0's own dimers dominate; adding eps makes it
# strict.) Feasibility of a difference-constraint system is decided by longest-path
# relaxation / negative-cycle check, so this is cheap.
#
# If this test succeeds for the min-dimer container in every case, it gives a
# *constructive, witness-based* verification of (SEED) that avoids the search over
# admissible configs entirely.
#
# Run:  ./run_julia.sh projfeas.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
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
# feasible_point over a set of edges; returns nothing if a positive cycle exists
function feasible_or_nothing(edges, n; iters = 4 * (n + 2))
    dist = fill(0.0, n + 1)
    for _ in 1:iters
        upd = false
        for (a, b, w) in edges
            if dist[b+1] < dist[a+1] + w - 1e-12
                dist[b+1] = dist[a+1] + w
                upd = true
            end
        end
        upd || return dist
    end
    return nothing
end

function analyse(n, lk_full; eps = 1e-6)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    ntot = 0; nminfeas = 0; nanyfeas = 0; nnone = 0
    for f in P1
        g = shadow(f, n)
        g in Set(C) && continue
        ntot += 1
        base = [(a, b, w) for (a, b, w) in build_D(f, n + 1, lk_level(n + 1)) if a <= n && b <= n]
        Dg = dset(g, n)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        cont_min = sort(cont, by = h0 -> length(dset(h0, n)))
        okany = false
        for h0 in cont
            sys = copy(base)
            for (a, b, w) in build_D(h0, n, lk_level(n))
                push!(sys, (a, b, w + eps))
            end
            if feasible_or_nothing(sys, n) !== nothing
                okany = true
                (h0 === first(cont_min)) && (nminfeas += 1)
                break
            end
        end
        okany ? (nanyfeas += 1) : (nnone += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot")
    println("      min-dimer container realisable in P : $nminfeas / $ntot")
    println("      some container realisable in P      : $nanyfeas / $ntot")
    println("      none realisable (would be a bug)    : $nnone")
    return nnone
end

tot = 0
for seed in [11, 22, 33, 99, 7, 123]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL 'no container realisable' failures: $tot")
