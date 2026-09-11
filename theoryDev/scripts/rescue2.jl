# Characterising the rescue h0.
#
# (SEED) is verified (0 failures, 6 seeds, n <= 6): for a present f with projection
# h there is always h0 in C_n with dimers(h0) subset of dimers(h).
#
# The greedy union-closure does NOT produce such an h0 (rescue.jl: 746 failures),
# so the rescue is not "add every admissible dimer". This script asks what it is:
#   (a) how many h0 in C_n contain dimers(h), and is there a unique minimal one?
#   (b) is that minimal h0 the projection of f itself extended in some canonical way?
#   (c) does a randomized admissibility-respecting closure (many restarts) reach C_n?
#
# Run:  ./run_julia.sh rescue2.jl [NMAX]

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
function proj(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == col_of(n + 1, i, n + 1) || c == i
            h[i] = i
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

function analyse(n, lk_full; show = 3, restarts = 60)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    Cdim = [(h, Set(dimer_rows(h, n))) for h in C]

    nmin = Int[]; nzero = 0; ngreedy_fail = 0; nrandom_reach = 0
    for f in P
        h = proj(f, n)
        h in C && continue
        Dh = Set(dimer_rows(h, n))
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dh)]
        isempty(cont) && (nzero += 1; continue)
        # size of minimal container(s)
        mn = minimum(length(dimer_rows(h0, n)) for h0 in cont)
        push!(nmin, mn)
        # randomized admissibility-respecting closure: does SOME run land in C_n?
        reached = false
        for r in 1:restarts
            g = copy(h)
            order = shuffle(1:n)
            improved = true
            while improved
                improved = false
                for i in order
                    g[i] == i || continue
                    for o in shuffle(opts[i])
                        o == i && continue
                        g2 = copy(g); g2[i] = o
                        if admissible(g2, n)
                            g = g2; improved = true; break
                        end
                    end
                    improved && break
                end
            end
            if fulldim(g, n, lk_level(n))
                reached = true; break
            end
        end
        reached ? (nrandom_reach += 1) : (ngreedy_fail += 1)
    end
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))")
    println("   projections outside C_n                 : $(length(nmin) + nzero)")
    println("   of those, NO container h0 in C_n        : $nzero")
    println("   minimal |dimers(h0)| distribution       : ",
            sort(collect(countmap(nmin))))
    println("   randomized closure reached C_n          : $nrandom_reach / $(length(nmin))" *
            "   (failed $(ngreedy_fail))")
    return nzero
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
println("\nTOTAL projections with no container: $tot")
