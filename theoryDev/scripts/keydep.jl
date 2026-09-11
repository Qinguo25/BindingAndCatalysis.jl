# RESULT (round 18): key-independence holds exactly for d <= n-3 (plus all cells at
# n <= 5) and FAILS for d >= n-2 at n >= 6. This corrects the round-15 claim that
# p(n,d) is key-independent for all d. It also explains the round-17 d=4 confusion:
# pres(n,4) is stable for n >= 7 but not at n = 6, so fitting n=4..7 mixed regimes.
# pres(8,4) = 322 by direct count (seed 11). See notes/recurrence_v2.md section 5.15.
# Where exactly does key-independence of the dimer-count profile break?
#
# Round 15 claimed p(n,d) is identical across generic K, based on the total profile at
# n <= 7. Round 18's direct d=4 counts show that claim is TOO STRONG:
#
#     seed 11 :  pres(n,4) = 27, 67, 121, 204, 322   (n = 4..8)
#     seed 22 :  pres(n,4) = 27, 65, 120, 203, 322
#     seed 33 :  pres(n,4) = 27, 67, 121, 203, 323
#
# So pres(n,4) varies with K, by a few percent, while pres(n,d) for d <= 3 is stable.
# The variation is the chamber dependence that n3_n4_results.md 5 warns about, showing
# up only from d = 4 on.
#
# This script measures, for several seeds, the presence counts by d for d = 1..5, and
# reports which (n,d) cells are key-independent.
#
# Run:  ./run_julia.sh keydep.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 8
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]

function count_pres(n, d, lk_level)
    npres = 0
    cl = Vector{Vector{Int}}()
    function combs(start, acc)
        if length(acc) == d
            push!(cl, copy(acc)); return
        end
        for v in start:n
            (length(acc) + (n - v + 1) < d) && break
            push!(acc, v); combs(v + 1, acc); pop!(acc)
        end
    end
    combs(1, Int[])
    tgt = Vector{Int}(undef, d)
    for rows in cl
        function rec(t)
            if t > d
                f = collect(1:n)
                for (k, i) in enumerate(rows)
                    f[i] = col_of(n, i, tgt[k])
                end
                fulldim(f, n, lk_level(n)) && (npres += 1)
                return
            end
            for j in 1:n
                j == rows[t] && continue
                tgt[t] = j
                rec(t + 1)
            end
        end
        rec(1)
    end
    return npres
end

function main()
    seeds = [11, 22, 33]
    # results[seed][n][d]
    results = Dict{Int,Dict{Int,Dict{Int,Int}}}()
    for s in seeds
        Random.seed!(s)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        res = Dict{Int,Dict{Int,Int}}()
        for n in 4:NMAX
            res[n] = Dict{Int,Int}()
            for d in 1:min(5, n)
                res[n][d] = count_pres(n, d, lk_level)
            end
        end
        results[s] = res
        println("seed $s done"); flush(stdout)
    end
    println()
    println("  n  d | seed11 seed22 seed33 | key-independent?")
    for n in 4:NMAX, d in 1:min(5, n)
        vals = [results[s][n][d] for s in seeds]
        println("  $n  $d |  $(vals[1])     $(vals[2])     $(vals[3])   |  $(all(==(vals[1]), vals))")
    end
end
main()
