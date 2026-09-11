# How does the rescue h0 differ from the projection g?
#
# (SEED) says: for every present f with shadow g there is h0 in C_n with
# dimers(h0) subseteq dimers(g) (dimer ROWS). Two structural questions that would
# make a proof possible:
#
#   Q1  Is the rescue always achievable by RE-POINTING g's dimer rows only
#       (keeping the same row set and never adding a dimer)?
#   Q2  If not, which rows does h0 drop, and is the dropped set characterised?
#
# This script classifies every (f, g) pair by the difference between g and a
# chosen h0: identical / re-pointed only / dropped some rows, and records the
# minimal h0 for inspection.
#
# Run:  ./run_julia.sh rescuestruct.jl [NMAX]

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
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]

    ninC = 0; nsamerows = 0; nsubset = 0; nfail = 0
    drop_sizes = Int[]
    for f in P
        g = shadow(f, n)
        if g in C
            ninC += 1
            continue
        end
        Dg = dset(g, n)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        if isempty(cont)
            nfail += 1
            continue
        end
        # Q1: is there a container with the SAME row set as g?
        same = any(h0 -> dset(h0, n) == Dg, cont)
        if same
            nsamerows += 1
        else
            # Q2: minimal container drops rows
            nsubset += 1
            mn = minimum(length(dset(h0, n)) for h0 in cont)
            push!(drop_sizes, length(Dg) - mn)
        end
    end
    println("n = $n -> $(n+1):  present = $(length(P))")
    println("   projection already in C_n          : $ninC")
    println("   rescue with the SAME dimer rows    : $nsamerows")
    println("   rescue needs DROPPED rows          : $nsubset" *
            "   (drop-size distribution " * string(sort(collect(countmap(drop_sizes)))) * ")")
    println("   NO rescue (SEED failure)           : $nfail")
    return nfail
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
println("\nTOTAL SEED failures: $tot")
