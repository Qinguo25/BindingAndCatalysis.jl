# Presence fractions by dimer count: raw counts and the one proved case.
#
# This script prints the raw admissible and present counts by dimer-row count d, and
# checks the ONE case that has a proof:
#
#   (I1)  p(n,1) = 1/(n-1),  exactly, for every n.
#
# Proof.  With a single dimer row i -> j every other row is a monomer, so the only
# cycles of D are the 2-cycles 0 <-> j (one per monomer row), and Theorem A forces
# L_{i,j} > L_{i',j} for every monomer row i' != j; that is, i must be the argmax of
# L(.,j).  Exactly one choice of i works for each target j, so the present count is n
# out of the n(n-1) admissible single-dimer configs: p(n,1) = 1/(n-1).  ∎
#
# The d >= 2 entries in the table are MEASUREMENTS. Attempts to fit closed forms for
# them produced several wrong candidates (recorded in notes/recurrence_v2.md 5.13);
# the derivation is left open rather than guessed.
#
# Run:  ./run_julia.sh presences.jl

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
    ok1 = true
    for n in 3:min(NMAX, 7)
        cfgs = all_configs(n)
        da = countmap([length(dimer_rows(f, n)) for f in cfgs if admissible(f, n)])
        dp = countmap([length(dimer_rows(f, n)) for f in cfgs if fulldim(f, n, lk_level(n))])
        p1 = get(da, 1, 0) == 0 ? NaN : get(dp, 1, 0)/get(da, 1, 0)
        match1 = abs(p1 - 1/(n-1)) < 1e-12
        ok1 &= match1
        println("n=$n")
        println("   d   : ", join([d for d in 0:n], "  "))
        println("   adm : ", join([get(da, d, 0) for d in 0:n], "  "))
        println("   pres: ", join([get(dp, d, 0) for d in 0:n], "  "))
        println("   p   : ", join([get(da, d, 0) == 0 ? "-" :
                string(round(get(dp, d, 0)/get(da, d, 0), digits=8)) for d in 0:n], "  "))
        println("   (I1) p(n,1) = $(round(p1, digits=10)) vs 1/(n-1) = $(round(1/(n-1), digits=10))  -> $match1")
        flush(stdout)
    end
    println()
    println("(I1) verdict for n = 3..$(min(NMAX,7)): ", ok1 ? "HOLDS" : "FAILS")
end
main()
