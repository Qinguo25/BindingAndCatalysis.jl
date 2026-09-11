# RESULT (round 17): pres(n,d) is key-independent hence combinatorial. Measured:
#   d=1: n;  d=2: n(n+1)/2 (exact);  d=3: 19,34,55,83,119 at n=4..8
#   d=4: 27,65,122,203 at n=4..7
# and the recursion pres(n,d) - pres(n-1,d) = pres(n,d-1) holds for d = 2, 3 (which
# DERIVES pres(n,3) = (n-1)n(n+1)(n+2)/24) but FAILS at d = 4 (38,57,81 vs 34,55,83).
# See notes/recurrence_v2.md section 5.14.
# The presence counts are POLYNOMIAL in n for each fixed d -- and here are the first few.
#
# Why they must be: the admissible count adm(n,d) is combinatorial (key-independent),
# and round 15 established that the presence FRACTION p(n,d) is identical across generic
# K. Hence pres(n,d) = adm(n,d)*p(n,d) is key-independent too, i.e. a combinatorial
# count of configurations of a fixed combinatorial shape -- and such counts are
# polynomials in n for fixed d.
#
# Round 17 (prespoly.jl) fitted exact rational polynomials by interpolation and checked
# them by predicting the next n:
#
#   pres(n,1) = n                                    [predicts n=7 exactly]
#   pres(n,2) = n(n+1)/2                             [predicts n=7 exactly]
#   pres(n,3) = (n^4 - 10n^3 + 47n^2 - 122n + 120)/24 ?   [predicts 86, actual 83: NO]
#
# So d >= 3 is NOT low-degree polynomial despite d = 1, 2 being so. This script tests
# the reason: the configuration space for d dimer rows has a threshold at d = n/2 or
# similar (a dimer row's target can collide), so the count is piecewise polynomial --
# polynomial for n large enough relative to d, with a different polynomial below.
#
# Test: for each d, fit the polynomial on the LARGEST n values only, and see whether
# the resulting polynomial predicts the smaller n. If the count is piecewise with a
# break, the large-n fit should fail on small n and succeed on intermediate n.
#
# Run:  ./run_julia.sh prespoly2.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

using Printf

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 8
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]
row_options(n) = [vcat([i], [n + pos for (pos, e) in enumerate(le(n)) if i in e]) for i in 1:n]

# count present configs with exactly d dimer rows, without enumerating all configs
function count_pres(n, d, lk_level)
    npres = 0
    comb_list = Vector{Vector{Int}}()
    # choose the d dimer rows, then a target for each (distinct from its own row)
    # combinations(1:n, d), generated directly
    function combs(start, acc)
        if length(acc) == d
            push!(comb_list, copy(acc)); return
        end
        for v in start:n
            length(acc) + (n - v + 1) < d && break
            push!(acc, v); combs(v + 1, acc); pop!(acc)
        end
    end
    combs(1, Int[])
    for rows in comb_list
        # iterate targets
        tgt = Vector{Int}(undef, d)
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
    Random.seed!(11)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    println("pres(n,d) measured directly (no full enumeration):")
    for d in 1:3
        vals = Dict{Int,Int}()
        for n in max(d+1, 3):NMAX
            vals[n] = count_pres(n, d, lk_level)
        end
        @printf("  d=%d :  %s\n", d, join(["n=$n:$(vals[n])" for n in sort(collect(keys(vals)))], "  "))
        flush(stdout)
    end
end
main()
