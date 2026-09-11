# Only a couple of row sets are MINIMAL -- identify them.
#
# rowsets2.jl: at n = 5, of the 16 realised row sets, only 2 fail to be t-closed, so
# (since "contains a realised row set" is a monotone/up-set property) at most 2 of
# them can be minimal. If that is right, then
#
#   (SEED-monomer)  <=>  every true shadow contains one of ~2 explicit row sets
#
# which would be a very small statement. This script computes the minimal realised
# row sets, identifies the configurations realising them, and tests the resulting
# reformulation of (SEED-monomer) directly.
#
# Run:  ./run_julia.sh minimal_rowsets.jl [NMAX]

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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    shadows = Set(shadow(f, n) for f in P1)

    rep = Dict{Tuple,Vector{Int}}()
    for h in C
        k = Tuple(sort(dimer_rows(h, n)))
        haskey(rep, k) || (rep[k] = h)
    end
    ks = collect(keys(rep))
    # minimal elements under inclusion
    minimal = [k for k in ks if !any(k2 -> k2 != k && issubset(Set(k2), Set(k)), ks)]
    println("n = $n:  distinct row sets = $(length(ks)),  MINIMAL = $(length(minimal))")
    for k in sort(minimal, by = length)
        println("      minimal row set $(collect(k))   realised by h = $(rep[k])" *
                "   targets = $([target_of(rep[k], i, n) for i in k])")
    end

    # the reformulation: every true shadow contains a MINIMAL realised row set
    nfail = 0; nout = 0
    for g in shadows
        g in Set(C) && continue
        nout += 1
        Dg = dset(g, n)
        any(k -> issubset(Set(k), Dg), minimal) || (nfail += 1)
    end
    println("      shadows outside C = $nout,  failing the minimal-set test = $nfail")
    return nfail
end

tot = 0
for seed in [11, 22, 33, 99]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL failures of the minimal-set reformulation: $tot")
