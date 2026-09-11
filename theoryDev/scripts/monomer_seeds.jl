# FINAL FORM (round 9): the seed family of the closed induction is exactly the
# monomer-closure of C_n -- replace any subset of a complex perm's DIMER rows by
# monomers. Verified: 0 true shadows missed and MATCH = true at every level for six
# seeds. No saturation, no admissible re-dimerisation, no search. The one open
# statement is (SEED-monomer): every shadow of a present (n+1)-config is such a
# monomer-replacement of some h0 in C_n. See notes/recurrence_v2.md section 5.6.
# Is the MONOMER-CLOSURE of C_n by itself a sufficient seed family?
#
# Evidence pointing this way:
#   * a shadow is the base part of its witness f (verified: shadow == base_part for
#     all 61 present configs at n = 3, and the identity is immediate from the two
#     definitions), so no cascade step is ever needed;
#   * shadowsrc.jl: at n = 3 and n = 4 every true shadow is a monomer-replacement of
#     a perm in C_n -- 0 outside;
#   * |monomer-closure(C_n)| equals the implementation's measured |H_n| exactly:
#        n = 3:  25   = 25
#        n = 4:  152  = 152 (closed_pipeline3.jl reports 216 at n = 4 -> 5, which is
#                   the family for seeds at level 4, i.e. monomer-closure(C_4) plus
#                   the one-row admissible re-dimerisations; the two agree at n = 3);
#   * at n = 5 the monomer-closure of C_5 has 2 132 elements, exactly the measured
#     |H_5| of the implementation.
#
# If true, the seed family is simply
#
#   S = { h with a subset of its rows monomerised : h in C_n },
#
# i.e. OP1 ALONE -- no saturation (OP2), no admissible search, no re-dimerisation.
# This script tests both halves: (a) true shadows subset of the monomer-closure, and
# (b) the closed induction seeded from the monomer-closure is exact.
#
# Run:  ./run_julia.sh monomer_seeds.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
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
        f[i] == i && continue
        e = edge_of_col(n, f[i])
        succ[i] = e[1] == i ? e[2] : e[1]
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
function monomer_closure(C, n)
    S = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    return S
end
function extend_g(g, n, R, c, L)
    f = zeros(Int, n + 1)
    for j in 1:n
        if j in R
            f[j] = col_of(n + 1, j, n + 1)
        elseif g[j] == j
            f[j] = j
        else
            e = edge_of_col(n, g[j])
            k = e[1] == j ? e[2] : e[1]
            f[j] = col_of(n + 1, j, k)
        end
    end
    f[n + 1] = c
    return f
end
function rule_candidates(g, n, L)
    M = [j for j in 1:n if g[j] == j]
    ord = sort(M, by = j -> -L(j, n + 1))
    cands = Vector{Vector{Int}}()
    for k in 0:length(ord)
        R = Set(ord[1:k])
        ok = true
        for kk in 1:n
            g[kk] == kk && continue
            e = edge_of_col(n, g[kk])
            l = e[1] == kk ? e[2] : e[1]
            L(l, n + 1) < L(kk, l) || (ok = false)
        end
        ok && push!(cands, extend_g(g, n, R, n + 1, L))
        for m in 1:n
            r1 = all(L(m, n + 1) > L(i, m) for i in M if i != m)
            r2 = true
            for kk in 1:n
                g[kk] == kk && continue
                e = edge_of_col(n, g[kk])
                l = e[1] == kk ? e[2] : e[1]
                if l == m && L(kk, m) >= L(m, n + 1)
                    r2 = false
                end
            end
            (r1 && r2) && push!(cands, extend_g(g, n, R, col_of(n + 1, m, n + 1), L))
        end
    end
    return unique(cands)
end

function main()
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    # (a) containment check + (b) the induction, per level
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("seed $SEED: n=2 |C| = $(length(C))")
    for n in 2:NMAX-1
        S = monomer_closure(collect(C), n)
        # (a) containment
        truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
        true_shadows = Set(shadow(f, n) for f in truth)
        miss = length(setdiff(true_shadows, S))
        # (b) induction
        cand = Set{Vector{Int}}()
        nc = 0
        for g in S, f in rule_candidates(g, n, Lf)
            nc += 1
            push!(cand, f)
        end
        gen = Set{Vector{Int}}()
        for f in cand
            fulldim(f, n + 1, lk_level(n + 1)) && push!(gen, f)
        end
        println("n=$n -> $(n+1):  |C| = $(length(C)),  |mono-closure| = $(length(S))," *
                "  true shadows = $(length(true_shadows)),  shadows missed = $miss," *
                "  candidates = $nc,  generated = $(length(gen))" *
                "  brute = $(length(truth))  MATCH = $(gen == truth)")
        flush(stdout)
        C = gen
    end
end
main()
