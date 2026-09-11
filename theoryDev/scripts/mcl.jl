# The corrected monomer-closure lemma: repairable(n) subseteq monomer-closure(C_n).
#
# "repairable(n)" = true shadows that are NOT already in C_n (the perms the induction
# must supply as extra seeds). The original report.md/recurrence_method.md claim was
# that repairable perms come from complex perms by monomerising rows. The session
# established (a) that pruning beyond that is wrong, (b) that the identity version of
# a stronger claim fails, and (c) that the monomer-closure is nevertheless sufficient
# as a seed family. This script states and tests the precise corrected lemma over many
# seeds and levels, with the trivial case flagged separately:
#
#   (MCL)  repairable(n) subseteq { h with a subset of its DIMER rows monomerised :
#                                   h in C_n }
#
# Trivial-case caution: the all-monomer config is in C_n, so "contains a realised row
# set" is vacuous; (MCL) is NOT vacuous because it asks for the shadow g itself to be
# a monomer-replacement, and a shadow with dimers cannot come from the all-monomer h0.
#
# Run:  ./run_julia.sh mcl.jl [NMAX]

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
function monomer_closure(C, n)
    S = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    return S
end

function main()
    tot_rep = 0; tot_miss = 0; ntriv = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:min(NMAX - 1, 5)
            C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
            Cset = Set(C)
            P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
            shadows = Set(shadow(f, n) for f in P1)
            repairable = setdiff(shadows, Cset)
            S = monomer_closure(C, n)
            miss = setdiff(repairable, S)
            tot_rep += length(repairable); tot_miss += length(miss)
            # triviality census: repairable perms with at least one dimer row
            ntriv += count(g -> !isempty(dimer_rows(g, n)), repairable)
            if !isempty(miss)
                println("   seed $seed n=$n: $(length(miss)) MISSES, e.g. $(first(miss))")
            end
        end
    end
    println("total repairable perms over 6 seeds x n<=5 : $tot_rep")
    println("   of which non-trivial (>=1 dimer row)   : $ntriv")
    println("   MISSES of the monomer-closure          : $tot_miss")
    println()
    println("(MCL) verdict: ", tot_miss == 0 ? "HOLDS (0 misses)" : "FAILS")
end
main()
