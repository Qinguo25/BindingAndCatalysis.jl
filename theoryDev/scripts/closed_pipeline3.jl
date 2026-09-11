# The corrected closed induction: admissible seed family (FIX-B, clean form).
#
# Findings this encodes:
#   * Theorem H (rule completeness) holds: every present (n+1)-perm is a rule
#     candidate of its own shadow (0 misses over all seeds/levels tested).
#   * The monomer-closure of C_n is NOT always enough as a seed set: a present
#     (n+1)-perm can have a shadow that is a THIN n-cell, absent from C_n
#     (theorem_I.jl, counterexample.jl), and this is K-dependent (seed_check.jl).
#   * Adding the admissible dimer-completions repairs it exactly (seed_fix.jl,
#     FIX-B: 0 misses for 3 seeds x levels 2..5).
#
# Algorithm (one level, no fixpoint iteration):
#
#   H_n := { h : h admissible (no choice cycle >= 3) and
#                dimers(h) ⊇ dimers(h0) for some h0 in C_n }
#   C_{n+1} := { f in U_{g in H_n} Rules(g) : f present }
#
# Admissibility is Theorem B's necessary condition, so "admissible dimer-completion
# of a monomer-replacement of a complex perm" is a cheap, purely combinatorial
# description of the seed family.
#
# Run:  ./run_julia.sh closed_pipeline3.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 99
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

# H_n: admissible supersets (in dimer rows) of monomer-replacements of C_n
function seed_family(C, n)
    H = Set{Vector{Int}}()
    opts = row_options(n)
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, j) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[j] = j)
            end
            push!(H, g)
            # dimer-completions of g's monomer rows
            for j in 1:n
                g[j] == j || continue
                for o in opts[j]
                    o == j && continue
                    h2 = copy(g); h2[j] = o
                    admissible(h2, n) && push!(H, h2)
                end
            end
        end
    end
    return H
end

function run(NMAX, SEED)
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("seed $SEED: n=2 |C| = $(length(C))")
    for n in 2:NMAX-1
        t0 = time()
        H = seed_family(C, n)
        t1 = time()
        cand = Set{Vector{Int}}()
        nc = 0
        for g in H
            for f in rule_candidates(g, n, Lf)
                nc += 1
                push!(cand, f)
            end
        end
        # presence filter; also record shadow containment for the record
        gen = Set{Vector{Int}}()
        for f in cand
            fulldim(f, n + 1, lk_level(n + 1)) && push!(gen, f)
        end
        t2 = time()
        oos = count(f -> !(shadow(f, n) in H), gen)
        vstr = ""
        if n + 1 <= min(NMAX, 8)
            truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
            vstr = "  brute = $(length(truth))  MATCH = $(gen == truth)"
        end
        println("n=$n -> $(n+1):  |C| = $(length(C)),  |H| = $(length(H)),  candidates = $nc," *
                "  generated = $(length(gen)),  out-of-seed = $oos" * vstr *
                "   [seeds $(round(t1-t0, digits=2))s, gen $(round(t2-t1, digits=2))s]")
        flush(stdout)
        C = gen
    end
    return C
end

run(NMAX, SEED)
