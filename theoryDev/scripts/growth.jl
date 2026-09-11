# The growth law for N(n): decomposing the count by dimer-row count.
#
# report.md section 12.3 leaves open the growth of N(n), the number of full-dimensional
# regimes at generic K. Known values (this session, seed-dependent):
#
#     n:            2     3     4     5     6     7
#     N(n):         4    16    61   228   853  3188
#     ratio:           4.00  3.81  3.74  3.74  3.74
#
# The admissible-configuration count is (n+1)^(n-1) forests + 2-cycle configs, i.e.
# 5, 16, 125+93, 1296+1155, ... -- and N(n) sits well below it, so the count is a
# "fraction of admissible configs present at K" effect.
#
# This script tests whether that fraction is described by a per-forest product rule.
# For each complex perm f, count its dimer rows d(f) and its molecule count m(f) =
# n - d(f) (monomer rows + 1). Conjecture to test:
#
#   (PROD)  presence of f is independent of the other rows given the "available
#           strength" of the node it targets, so N(n) ~ sum over forests of
#           prod over rows of p(row), with p depending only on local data.
#
# Concretely we measure, per level: the number of PRESENT configs with d dimer rows,
# and compare with the number of ADMISSIBLE configs with d dimer rows; the ratio is the
# "presence fraction at dimer count d". If log(ratio) is linear in d, presence has a
# per-dimer product structure.
#
# Run:  ./run_julia.sh growth.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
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
# admissible = no choice cycle of length >= 3 (Theorem B's necessary condition)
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
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    println("seed $SEED")
    for n in 3:min(NMAX, 7)
        cfgs = all_configs(n)
        adm = [f for f in cfgs if admissible(f, n)]
        pres = [f for f in cfgs if fulldim(f, n, lk_level(n))]
        # histograms by dimer count
        da = countmap([length(dimer_rows(f, n)) for f in adm])
        dp = countmap([length(dimer_rows(f, n)) for f in pres])
        println("n = $n:  |admissible| = $(length(adm)),  |present| = $(length(pres))," *
                "  ratio = $(round(length(pres)/length(adm), digits=4))")
        print("   d :")
        for d in 0:n
            print("  $d")
        end
        println()
        print("   adm:")
        for d in 0:n
            print("  $(get(da, d, 0))")
        end
        println()
        print("   pres:")
        for d in 0:n
            print("  $(get(dp, d, 0))")
        end
        println()
        print("   frac:")
        for d in 0:n
            a = get(da, d, 0); p = get(dp, d, 0)
            print("  ", a == 0 ? "-" : string(round(p/a, digits=3)))
        end
        println()
        # per-dimer presence fraction p(n,d) for the FOREST part (d <= n-1, no 2-cycles)
        print("   forest-only frac:")
        for d in 0:n
            a = get(da, d, 0); p = get(dp, d, 0)
            print("  ", a == 0 ? "-" : string(round(p/a, digits=3)))
        end
        println()
        flush(stdout)
    end
end
main()
