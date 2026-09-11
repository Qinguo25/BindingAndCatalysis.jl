# Exact characterisation of the implementation's seed family.
#
# closed_pipeline3.jl builds its seeds by
#   for each h in C_n:
#     for each subset of h's DIMER rows (monomerise them):        -> g
#       emit g
#       for each row i that is a monomer of g: emit g with i re-dimerised
#       (all admissible choices)
#
# An earlier test script wanted to compare that set with the theoretical family
#   H* = { h admissible : exists h0 in C_n, dimers(h0) subseteq dimers(h) }
# but generated its candidates by adding dimers to ONE free row at a time, which
# cannot reach configs with several added dimers. That was a bug in the test.
# This script generates H* correctly (by scanning all admissible configs at level
# n) and compares, so the two questions are settled separately:
#   (1) does the implementation's seed family contain all true shadows?
#   (2) how does it compare with H*?
#
# Run:  ./run_julia.sh seed_compare.jl [NMAX]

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

# the implementation's construction (closed_pipeline3.jl seed_family)
function seed_family_impl(C, n)
    H = Set{Vector{Int}}()
    opts = row_options(n)
    for h0 in C
        D0 = dimer_rows(h0, n)
        for m in 0:(2^length(D0)-1)
            g = copy(h0)
            for (t, i) in enumerate(D0)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(H, g)
            for i in 1:n
                g[i] == i || continue
                for o in opts[i]
                    o == i && continue
                    g2 = copy(g); g2[i] = o
                    admissible(g2, n) && push!(H, g2)
                end
            end
        end
    end
    return H
end

# the theoretical family H* (scan all admissible configs at level n)
function seed_family_star(C, n)
    H = Set{Vector{Int}}()
    for g in all_configs(n)
        admissible(g, n) || continue
        Dg = dset(g, n)
        any(h0 -> issubset(dset(h0, n), Dg), C) && push!(H, g)
    end
    return H
end

function analyse(n, lk_full; show = 4)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P)
    Hi = seed_family_impl(C, n)
    Hs = seed_family_star(C, n)
    mi = setdiff(true_shadows, Hi)
    ms = setdiff(true_shadows, Hs)
    println("n = $n:  |C_n| = $(length(C)),  true shadows = $(length(true_shadows))," *
            "  |impl| = $(length(Hi)),  |H*| = $(length(Hs))")
    println("      true shadows outside impl : $(length(mi))" *
            "     outside H* : $(length(ms))")
    println("      impl ⊆ H* : $(issubset(Hi, Hs))    H* ⊆ impl : $(issubset(Hs, Hi))" *
            "    (H* \\ impl = $(length(setdiff(Hs, Hi))))")
    for g in first(mi, min(show, length(mi)))
        println("         impl missing: $g  (dimers $(dset(g, n)))")
    end
    return length(mi), length(ms)
end

function main()
    a = 0; b = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        println("### seed $seed")
        for n in 3:min(NMAX - 1, 5)
            x, y = analyse(n, lk_full)
            a += x; b += y
        end
    end
    println("\nTOTAL: impl misses $a true shadows;   H* misses $b true shadows")
end
main()
