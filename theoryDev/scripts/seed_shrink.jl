# Can the seed family H_n be cut down?
#
# Measurements so far (seed 11):
#   N=4: |C_4| = 61,  |H_4| = 216,   true shadows 87
#   N=5: |C_5| = 228, |H_5| = 2132,  true shadows 388
# and at N=4/5 the true shadow set is already contained in the family reachable
# from the ALL-MONOMER seed by admissible dimer additions (218 / 2451 = the full
# admissible sets there), so that family is too big to use as seeds.
#
# This script tests a sharper restriction: keep only admissible dimer-completions
# in which no added dimer points INTO a monomer row of the base config (the
# "non-pointing" family). Also reports how many seeds each variant needs.
#
# Run:  ./run_julia.sh seed_shrink.jl [N] [seed]

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
NMAX = N + 1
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
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
htarget(f, i, n) = f[i] == i ? 0 : (e = edge_of_col(n, f[i]); e[1] == i ? e[2] : e[1])
# true if row i is part of a choice 2-cycle (a collision): i -> j and j -> i
function has_two_cycle(f, i, n)
    j = htarget(f, i, n)
    j == 0 && return false
    return htarget(f, j, n) == i
end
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

Random.seed!(SEED)
epf(e) = findfirst(x -> x == e, full_edges)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

function build_C(N)
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    for m in 2:N-1
        H = Set{Vector{Int}}()
        for h in C
            D = dimer_rows(h, m)
            for msk in 0:(2^length(D)-1)
                g = copy(h)
                for (t, j) in enumerate(D)
                    (msk >> (t - 1)) & 1 == 1 && (g[j] = j)
                end
                push!(H, g)
                for j in 1:m
                    g[j] == j || continue
                    for o in row_options(m)[j]
                        o == j && continue
                        h2 = copy(g); h2[j] = o
                        admissible(h2, m) && push!(H, h2)
                    end
                end
            end
        end
        gen = Set{Vector{Int}}()
        for g in H, f in rule_candidates(g, m, Lf)
            fulldim(f, m + 1, lk_level(m + 1)) && push!(gen, f)
        end
        C = gen
    end
    return C
end

C = build_C(N)
truth = Set([f for f in all_configs(N + 1) if fulldim(f, N + 1, lk_level(N + 1))])
true_shadows = Set(shadow(f, N) for f in truth)

function seed_variants(C, n)
    full = Set{Vector{Int}}()
    nonpoint = Set{Vector{Int}}()
    forest_only = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for msk in 0:(2^length(D)-1)
            g = copy(h)
            for (t, j) in enumerate(D)
                (msk >> (t - 1)) & 1 == 1 && (g[j] = j)
            end
            push!(full, g); push!(nonpoint, g); push!(forest_only, g)
            monoset = Set(j for j in 1:n if g[j] == j)
            for j in 1:n
                g[j] == j || continue
                for o in row_options(n)[j]
                    o == j && continue
                    h2 = copy(g); h2[j] = o
                    admissible(h2, n) || continue
                    push!(full, h2)
                    # non-pointing: the new dimer must not point into a monomer row of g
                    t = htarget(h2, j, n)
                    (t in monoset) || push!(nonpoint, h2)
                end
            end
            # forest-only: every choice is acyclic (no 2-cycles either), i.e. a
            # rooted forest in the sense of notes/forest_idea.md
            for j in 1:n
                g[j] == j || continue
                for o in row_options(n)[j]
                    o == j && continue
                    h2 = copy(g); h2[j] = o
                    if admissible(h2, n) && all(k -> !has_two_cycle(h2, k, n), 1:n)
                        push!(forest_only, h2)
                    end
                end
            end
        end
    end
    return full, nonpoint, forest_only
end

full, nonpoint, forest_only = seed_variants(C, N)
println("seed $SEED, N = $N:  |C_N| = $(length(C)),  true shadows = $(length(true_shadows))")
for (nm, S) in (("full H_N", full), ("non-pointing", nonpoint), ("forest-only", forest_only))
    cov = issubset(true_shadows, S)
    println("  $nm: |seeds| = $(length(S)),  covers true shadows: $cov" *
            "  (missing $(length(setdiff(true_shadows, S))))")
end
