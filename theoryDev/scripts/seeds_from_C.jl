# Is the seed lemma NECESSARY? Try seeding from C_n alone.
#
# The open problem (SEED-monomer) exists because the algorithm is seeded from the
# monomer-closure of C_n rather than from C_n itself: shadows outside C_n need extra
# seeds. But do they actually CONTRIBUTE anything? The algorithm is
#
#   C_{n+1} = { f in U_{g in S} Rules(g) : f present }
#
# and it could be that the rule candidates of the complex perms ALONE already generate
# every present configuration -- in which case the seed family could be just C_n, the
# seed lemma would be unnecessary, and (SEED-monomer) would not matter.
#
# Test: run the induction with S = C_n (no monomer closure at all) and compare with
# brute force. Also record which present perms are NOT generated, and whether their
# shadows lie in C_n.
#
# Run:  ./run_julia.sh seeds_from_C.jl [NMAX] [seed]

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
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("seed $SEED: n=2 |C| = $(length(C))")
    for n in 2:NMAX-1
        truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
        # (a) seeds = C_n alone
        cand = Set{Vector{Int}}()
        for g in C, f in rule_candidates(g, n, Lf)
            push!(cand, f)
        end
        gen = Set(f for f in cand if fulldim(f, n + 1, lk_level(n + 1)))
        missing = setdiff(truth, gen)
        # do the missing perms have shadows in C_n?
        insc = count(f -> shadow(f, n) in C, missing)
        println("n=$n -> $(n+1):  |C| = $(length(C)),  seeds=C_n only," *
                "  generated = $(length(gen)),  brute = $(length(truth))," *
                "  MISSING = $(length(missing)),  of which shadow in C_n = $insc")
        flush(stdout)
        C = truth
    end
end
main()
