# Theorem J, corrected: which row does f redirect to break the 2-cycle 0 <-> j?
#
# bad2(j) means the 2-cycle 0 <-> j of D_g has weight >= 0. It is formed by
#   * the edge 0 -> j, carried by a DIMER row d* of g with target j, and
#   * the edge j -> 0, carried by a MONOMER row m* of g with m* != j.
# Since every cycle of D_f is negative, at least one of those two edges must be
# absent from D_f, and an edge is absent exactly when its carrying row changes its
# own choice, i.e. f redirects it to nu. So the prediction is:
#
#   (J)  for every bad2 node j,  f redirects m*  or  f redirects d*  (or both).
#
# (The earlier, incorrect version of this script tested "f redirects j", which is
# only the special case m* = j; the test correctly reported 2 655 counterexamples
# and so falsified that stronger claim. This is the corrected form.)
#
# The script also records which of the two carriers is redirected, as a first step
# towards a *constructive* local rule.
#
# Run:  ./run_julia.sh theoremJ.jl

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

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
target_of(f, i, n) = f[i] == i ? 0 : (e = edge_of_col(n, f[i]); e[1] == i ? e[2] : e[1])
redirected(f, i, n) = f[i] == col_of(n + 1, i, n + 1)

function main()
    tot = 0; fails = 0; both = 0; only_m = 0; only_d = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:5
            P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
            for f in P
                g = shadow(f, n)
                for j in 1:n
                    # all carriers of the 2-cycle edges
                    dstar = [i for i in 1:n if g[i] != i && target_of(g, i, n) == j]
                    mstar = [i for i in 1:n if g[i] == i && i != j]
                    (isempty(dstar) || isempty(mstar)) && continue
                    # 2-cycle weight = max_i(-L_ij) + max_{i'}(L_i'j)
                    best_d = maximum(lk_level(n)[findfirst(e -> e == (min(i, j), max(i, j)), le(n))] for i in dstar)
                    best_m = maximum(lk_level(n)[findfirst(e -> e == (min(i2, j), max(i2, j)), le(n))] for i2 in mstar)
                    (best_m - best_d) >= -1e-9 || continue
                    tot += 1
                    rm = any(i -> redirected(f, i, n), mstar)
                    rd = any(i -> redirected(f, i, n), dstar)
                    if rm && rd
                        both += 1
                    elseif rm
                        only_m += 1
                    elseif rd
                        only_d += 1
                    else
                        fails += 1
                    end
                end
            end
        end
    end
    println("bad2 nodes (6 seeds x n<=5)          : $tot")
    println("   f redirects a monomer carrier m*  : $only_m")
    println("   f redirects a dimer carrier d*    : $only_d")
    println("   both                              : $both")
    println("   NEITHER  (would falsify (J))      : $fails")
    println()
    println("Theorem J (corrected) verdict: ", fails == 0 ? "HOLDS (0 counterexamples)" : "FAILS")
end
main()
