# The exact seed family, correctly generated.
#
# Two families are in play:
#
#   impl  := closed_pipeline3.jl's construction:
#            for h0 in C_n, for each subset of h0's DIMER rows (monomerise them),
#            emit it, then emit its one-row admissible re-dimerisations.
#
#   H*    := { h admissible : exists h0 in C_n with dimers(h0) subseteq dimers(h) }.
#
# seed_compare.jl established, over six generic K and n <= 5:
#   * neither misses a true shadow;
#   * impl is a PROPER subset of H* (H* \ impl = 2 at n = 4, 319-320 at n = 5).
# So the implementation uses a smaller family than the clean theoretical one and
# is still exact -- which is why its measured seed counts are below |H*|.
#
# This script regenerates H* correctly and reports the same three facts, as the
# corrected replacement for the buggy generation in seed_lemma3.jl. (That script
# built its candidates by re-dimerising ONE free row at a time, so it could not
# reach configs with several added dimers; the "907 true shadows outside H_n" it
# reported was that bug, not a mathematical failure.)
#
# Run:  ./run_julia.sh seed_family_exact.jl [NMAX]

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
function seed_family_star(C, n)
    H = Set{Vector{Int}}()
    for g in all_configs(n)
        admissible(g, n) || continue
        Dg = dset(g, n)
        any(h0 -> issubset(dset(h0, n), Dg), C) && push!(H, g)
    end
    return H
end

function main()
    missA = 0; missB = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk_full[epf(e)] for e in le(m)]
        println("### seed $seed")
        for n in 3:min(NMAX - 1, 5)
            C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
            P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
            ts = Set(shadow(f, n) for f in P)
            Hi = seed_family_impl(C, n)
            Hs = seed_family_star(C, n)
            mi = length(setdiff(ts, Hi)); ms = length(setdiff(ts, Hs))
            missA += mi; missB += ms
            println("   n = $n: true shadows = $(length(ts)),  |impl| = $(length(Hi))," *
                    "  |H*| = $(length(Hs))")
            println("        true shadows missed by impl: $mi    by H*: $ms")
            println("        impl subset of H*: $(issubset(Hi, Hs))   |H* \\ impl| = $(length(setdiff(Hs, Hi)))")
            flush(stdout)
        end
    end
    println("\nTOTAL true shadows missed: impl = $missA,  H* = $missB")
end
main()
