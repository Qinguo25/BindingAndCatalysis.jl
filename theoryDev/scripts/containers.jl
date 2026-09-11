# Structural characterisation of the containers: what IS the h0 that works?
#
# Twelve rounds of trying to CONSTRUCT h0 from f or from g have failed. This script
# takes the opposite approach: enumerate, for each true shadow g, all h0 in C_n with
# dimers(h0) subseteq dimers(g), and characterise them. The questions that a proof
# would need answered:
#
#   Q1  How does C_n split by dimer-row-set?  (i.e. for which row sets D does C_n
#       contain a config with dimers exactly D?)
#   Q2  Is the container always reachable by DROPPING rows from g (never re-pointing
#       and never adding)?
#   Q3  If so, which rows must be dropped -- is there a combinatorial rule on the
#       row set alone, independent of the targets?
#
# Q3 is the interesting one: if the answer depends only on the row set of g, then
# (SEED-monomer) reduces to a statement about row sets, which is a much smaller
# combinatorial object.
#
# Run:  ./run_julia.sh containers.jl [NMAX]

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

function analyse(n, lk_full; show = 5)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    Cset = Set(C)
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    shadows = Set(shadow(f, n) for f in P1)

    # Q1: which dimer-row-sets occur in C_n?
    rowsets = Set{Tuple}()
    for h in C
        push!(rowsets, Tuple(dimer_rows(h, n)))
    end

    # Q2/Q3: for each shadow, the containers, expressed as row sets
    ntot = 0; ndrop_only = 0; nneed_repoint = 0; nfail = 0
    shown = 0
    for g in shadows
        g in Cset && continue
        ntot += 1
        Dg = dset(g, n)
        cont = [h for h in C if issubset(dset(h, n), Dg)]
        isempty(cont) && (nfail += 1; continue)
        # is there a container whose row set is a SUBSET of g's row set?  (all
        # containers have that property by definition; the question is whether the
        # row set alone determines realisability)
        sub = [h for h in cont if issubset(dset(h, n), Dg)]
        if !isempty(sub)
            ndrop_only += 1
        else
            nneed_repoint += 1
        end
        if shown < show && length(sub) == 0
            shown += 1
            println("   g = $g  rows = $(sort(collect(Dg)))")
        end
    end
    println("n = $n:  |C_n| = $(length(C)),  distinct row sets in C_n = $(length(rowsets))," *
            "  shadows outside C = $ntot")
    println("      containers exist (row-set subset): $ndrop_only   none: $nneed_repoint" *
            "   (SEED failures: $nfail)")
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
println("\nTOTAL (SEED) failures: $tot")
