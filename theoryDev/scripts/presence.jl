# The presence fraction: what is provable, and a candidate closed form for d = 2.
#
# Round 15 established (growthlaw.jl) that
#     p(n,d) := |present with d dimer rows| / |admissible with d dimer rows|
# is identical across seeds, that p(n,1) = 1/(n-1) exactly, and that
# p(n,d) / [1/((n-1)...(n-d))] grows with d.
#
# PROVABLE, d = 1.  The admissible single-dimer configs are: choose the dimer row i
# (n ways) and its target j != i (n-1 ways).  For the config to be full-dimensional,
# node j must be a target of a dimer row and every other row is a monomer, so the
# 2-cycle 0 <-> j has weight L_{i'j} - L_{i,j} for the best monomer row i' != j, and
# Theorem A forces L_{i,j} > L_{i',j} for all i' != j -- i.e. i is the ARGMAX of L_{.,j}.
# Exactly one choice of i works per j, so the present count is n and
#
#     p(n,1) = n / (n(n-1)) = 1/(n-1).                                        [exact]
#
# d = 2 candidate.  Two dimer rows i1 -> j1, i2 -> j2.  The 2-cycle conditions plus
# the requirement that no longer cycle appears give a pair of constraints on the
# L-values; the count of admissible pairs is measured below and compared with the
# natural "argmax" prediction
#
#     (D2)   p(n,2) = (1/(n-1)) * (1/(n-2)) * (1 - (n-2)/(n-1)^2)
#
# which is the product of the two single-row conditions times a correction for the two
# rows competing.  This script tests both the exact d=1 identity and (D2).
#
# Run:  ./run_julia.sh presence.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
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
function admissible(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n)
        t != 0 && (succ[i] = t)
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

function main()
    Random.seed!(11)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    println("  n |  p(n,1) obs  1/(n-1) |  p(n,2) obs   (D2) pred   ratio |  adm(n,2)")
    for n in 3:min(NMAX, 7)
        cfgs = all_configs(n)
        adm = [f for f in cfgs if admissible(f, n)]
        pres = [f for f in cfgs if fulldim(f, n, lk_level(n))]
        a1 = count(f -> length(dimer_rows(f, n)) == 1, adm)
        p1 = count(f -> length(dimer_rows(f, n)) == 1, pres)
        a2 = count(f -> length(dimer_rows(f, n)) == 2, adm)
        p2 = count(f -> length(dimer_rows(f, n)) == 2, pres)
        obs1 = a1 == 0 ? NaN : p1/a1
        obs2 = a2 == 0 ? NaN : p2/a2
        pred2 = (1.0/(n-1)) * (1.0/(n-2)) * (1 - (n-2)/(n-1)^2)
        println("  $n |   $(round(obs1, digits=4))     $(round(1/(n-1), digits=4))" *
                "  |   $(round(obs2, digits=5))    $(round(pred2, digits=5))" *
                "    $(round(obs2/pred2, digits=3))  |  $a2")
        flush(stdout)
    end
end
main()
