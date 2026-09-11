# What are the dimer-ROW-SETS that occur in C_n?
#
# containers.jl: at n = 5, C_n has 228 configurations but only **16 distinct dimer
# row sets**; at n = 4, 61 configurations and 11 row sets; at n = 3, 16 and 7. And
# every true shadow outside C_n has a container, so (SEED-monomer) is equivalent to:
#
#   (RS)  for every true shadow g, the row set dimers(g) CONTAINS one of the row sets
#         realised by C_n.
#
# That turns the problem into a statement about a small family of row sets. This
# script lists them and looks for their characterisation -- in particular whether they
# are exactly the row sets of the "top-k" type, or whether they are characterised by
# a closure property (e.g. closed under "target in the set").
#
# Run:  ./run_julia.sh rowsets.jl [NMAX]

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

    # row sets realised by C_n, and which configuration realises each
    rep = Dict{Tuple,Vector{Int}}()
    for h in C
        k = Tuple(sort(dimer_rows(h, n)))
        haskey(rep, k) || (rep[k] = h)
    end
    keyss = sort(collect(keys(rep)), by = k -> (length(k), k))
    println("n = $n:  |C_n| = $(length(C)),  distinct row sets = $(length(keyss))")
    println("   row sets (with a realising config):")
    for k in keyss
        println("      $(collect(k))   e.g. h = $(rep[k])")
    end

    # (RS) test: every true shadow outside C_n must contain one of these row sets
    nfail = 0; nout = 0; nsub = 0
    for g in shadows
        g in Set(C) && continue
        nout += 1
        Dg = dset(g, n)
        ok = any(k -> issubset(Set(k), Dg), keyss)
        ok ? (nsub += 1) : (nfail += 1)
    end
    println("   shadows outside C = $nout,  containing a C_n row set = $nsub," *
            "  NOT containing one = $nfail")
    return nfail
end

tot = 0
for seed in [11]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    for n in [3, 4, 5]
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL (RS) failures: $tot")
