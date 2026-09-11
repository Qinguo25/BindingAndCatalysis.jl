# A candidate exact law for the presence fraction by dimer count.
#
# growth.jl (n up to 7) produced the fraction p(n,d) = |present with d dimers| /
# |admissible with d dimers|:
#
#   n=3: 1, 0.5, 0.5, 1
#   n=4: 1, 0.333, 0.185, 0.19, 0.529
#   n=5: 1, 0.25, 0.094, 0.055, 0.06, 0.193
#   n=6: 1, 0.2, 0.056, 0.022, 0.014, 0.016, 0.055
#   n=7: 1, 0.167, 0.037, 0.011, 0.005, 0.003, 0.004, 0.013
#
# Reading off the first entries:
#   p(n,1) = 1/(n-1)                  exact in every row (0.5, 0.333, 0.25, 0.2, 0.167)
#   p(n,2) = 1/((n-1)(n-2))           exact (0.5, 0.185? no -- 1/(3*2)=0.167 vs 0.185)
#
# so the simple factorial form fails from d = 2 at n = 4. This script tests two
# refined forms:
#
#   (F1)  p(n,d) = prod_{t=1..d} 1/(n-t)                       [pure factorial]
#   (F2)  p(n,d) = (# injective maps from the d dimer-row targets into ...)/...
#
# and reports, for each (n,d), the observed fraction, 1/(n-1)...(n-d), and the ratio
# between them, so a correct law can be read off if one exists.
#
# Run:  ./run_julia.sh growthlaw.jl [NMAX] [seed]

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
# coll(f) = number of choice 2-cycles (collisions)
function ncoll(f, n)
    c = 0
    for i in dimer_rows(f, n)
        t = target_of(f, i, n)
        (t != 0 && target_of(f, t, n) == i && i < t) && (c += 1)
    end
    return c
end

function main()
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    println("seed $SEED -- presence fraction p(n,d), and p / [1/((n-1)...(n-d))]")
    for n in 4:min(NMAX, 7)
        cfgs = all_configs(n)
        da = countmap([length(dimer_rows(f, n)) for f in cfgs if admissible(f, n)])
        dp = countmap([length(dimer_rows(f, n)) for f in cfgs if fulldim(f, n, lk_level(n))])
        print("n=$n  d:")
        for d in 0:n; print("  $d"); end; println()
        print("   adm :")
        for d in 0:n; print("  $(get(da,d,0))"); end; println()
        print("   pres:")
        for d in 0:n; print("  $(get(dp,d,0))"); end; println()
        print("   p   :")
        for d in 0:n
            a = get(da, d, 0)
            print("  ", a == 0 ? "-" : string(round(get(dp,d,0)/a, digits=4)))
        end
        println()
        print("   fact:")
        for d in 0:n
            f = d == 0 ? 1.0 : prod(1.0/(n - t) for t in 1:d)
            print("  ", round(f, digits=4))
        end
        println()
        print("   p/f :")
        for d in 0:n
            a = get(da, d, 0)
            d == 0 && (print("  1.0"); continue)
            f = prod(1.0/(n - t) for t in 1:d)
            print("  ", a == 0 ? "-" : string(round((get(dp,d,0)/a)/f, digits=3)))
        end
        println()
        flush(stdout)
    end
end
main()
