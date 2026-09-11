# Completeness of the rule-generated candidate set (the decisive test).
#
# The rules generate, for a shadow g, the candidate extensions (prefix R, ghost).
# Soundness was already observed (spurious = 0 when seeded from complex(n) alone).
# Here we test the other half, which is what the induction needs:
#
#   COMPLETENESS: for every present (n+1)-perm f with shadow g,
#                 f is in rule_candidates(g).
#
# If this holds for all present f, then
#
#   complex(n+1) = { f in rule_candidates(g) : g in C } ∩ present,
#
# where C is any set containing the shadows of present perms (complex(n) plus the
# repairable ones). Equivalently there is no need to enumerate subsets of dimer
# rows at all: the rules already generate every target from its own shadow.
#
# Run:  ./run_julia.sh rule_completeness.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = 7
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
        # monomer-ghost rule: every kept dimer row k'->l needs L(l,nu) < L(k',l)
        ok = true
        for kk in 1:n
            g[kk] == kk && continue
            e = edge_of_col(n, g[kk])
            l = e[1] == kk ? e[2] : e[1]
            L(l, n + 1) < L(kk, l) || (ok = false)
        end
        ok && push!(cands, extend_g(g, n, R, n + 1, L))
        # dimer-ghost rule: D_{m,nu} must win at m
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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    shadows = unique([shadow(f, n) for f in present_n1])
    repairable = setdiff(Set(shadows), complex_n)

    # (a) completeness: every present f is a rule candidate of its own shadow
    miss = 0; miss_ex = nothing
    for f in present_n1
        g = shadow(f, n)
        if !(f in Set(rule_candidates(g, n, L)))
            miss += 1
            miss_ex === nothing && (miss_ex = (g, f))
        end
    end

    # (b) do rule candidates of ALL true shadows cover the present set?
    cand_all = Set{Vector{Int}}()
    for g in shadows
        for f in rule_candidates(g, n, L)
            push!(cand_all, f)
        end
    end
    not_gen = setdiff(Set(present_n1), cand_all)

    # (c) how many rule candidates do the TRUE shadows produce (over-generation)?
    println("n = $n -> $(n+1):  present = $(length(present_n1)),  true shadows = $(length(shadows))," *
            "  repairable = $(length(repairable))")
    println("   (a) present perms NOT in rule_candidates(their shadow) : $miss" *
            (miss_ex === nothing ? "" : "   e.g. shadow=$(miss_ex[1]) f=$(miss_ex[2])"))
    println("   (b) present perms not covered by rules over true shadows: $(length(not_gen))")
    println("   (c) rule candidates over true shadows: $(length(cand_all))" *
            "  (over-generation $(round(length(cand_all)/length(present_n1), digits=2))x)")
    return miss, length(not_gen)
end

println("="^78)
for seed in [11, 22, 33]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:6
        analyse(n, lk_full)
    end
end
