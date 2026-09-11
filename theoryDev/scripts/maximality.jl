# Is C_n the set of admissible configurations with a MAXIMAL dimer set?
#
# Motivation. seed_lemma.jl shows: for every present (n+1)-configuration f, the
# canonical projection h (monomerise the rows f redirects to nu, keep the rest) is
# admissible, and there is always some h0 in C_n with dimers(h0) subset of
# dimers(h). If
#
#   (MAX)  h is full-dimensional  <=>  h is admissible and dimers(h) is maximal
#                                     among admissible configs under inclusion,
#
# then the seed lemma follows: take h admissible with dimers(h) superset of
# dimers(h0); extend h's dimer set greedily to a maximal admissible h*; by (MAX)
# h* in C_n and dimers(h*) superset of dimers(h0). So H_n = set of admissible
# supersets of C_n's dimer sets = ALL maximal admissible configs and their
# admissible subsets, which is exactly what the algorithm enumerates.
#
# This script tests (MAX) directly: for every admissible h at level n, check
#   fulldim(h) == (no admissible strict dimer-superset of h exists).
#
# Run:  ./run_julia.sh maximality.jl [NMAX]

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

function test_level(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    cfgs = all_configs(n)
    adm = [f for f in cfgs if admissible(f, n)]
    full = Set([f for f in cfgs if fulldim(f, n, lk_level(n))])
    opts = row_options(n)

    # for each admissible h, is there an admissible strict dimer-superset?
    viol_max = 0     # full-dim but not maximal
    viol_conv = 0    # maximal but not full-dim
    ex_max = nothing; ex_conv = nothing
    for h in adm
        D = Set(dimer_rows(h, n))
        hasSuper = false
        for i in 1:n
            i in D && continue
            for o in opts[i]
                o == i && continue
                h2 = copy(h); h2[i] = o
                if admissible(h2, n)
                    hasSuper = true; break
                end
            end
            hasSuper && break
        end
        isfull = h in full
        maximal = !hasSuper
        if isfull && !maximal
            viol_max += 1
            ex_max === nothing && (ex_max = h)
        end
        if maximal && !isfull
            viol_conv += 1
            ex_conv === nothing && (ex_conv = h)
        end
    end
    println("n = $n:  admissible = $(length(adm)),  full-dim = $(length(full))")
    println("   (MAX) forward  violations (full-dim but NOT maximal): $viol_max" *
            (ex_max === nothing ? "" : "   e.g. $ex_max"))
    println("   (MAX) converse violations (maximal but NOT full-dim): $viol_conv" *
            (ex_conv === nothing ? "" : "   e.g. $ex_conv"))
    return viol_max, viol_conv
end

for seed in [11, 22, 33, 99]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 2:min(NMAX, 6)
        test_level(n, lk_full)
    end
end
