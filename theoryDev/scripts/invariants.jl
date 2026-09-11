# What the algorithm actually relies on, stated precisely and tested.
#
# seeds_from_C.jl shows the extra seeds are NECESSARY: seeding from C_n alone misses 13
# (n=3->4), 82 (n=4->5) and 341 (n=5->6) present perms, and EVERY missing perm has its
# shadow outside C_n. So (SEED-monomer) -- or something equivalent -- is genuinely
# required, and the question is what the weakest sufficient statement is.
#
# Candidate: the algorithm needs
#
#   (GEN)  every present (n+1)-perm f is generated, i.e. f in Rules(ĝ(f)) -- which is
#          Theorem H, PROVED -- AND its shadow ĝ(f) is among the seeds OR f is
#          generated anyway from another seed's rule candidates.
#
# The sharp form: it is NOT necessary that every shadow be a seed. What is needed is
#
#   (GEN-2)  for every present f with shadow g, either g is a seed, or f is a rule
#            candidate of some OTHER seed g' in S.
#
# Since the seeds are generated as the previous level's output, and a present perm f is
# itself in C_{n+1} iff it survives the filter, the inductive requirement is:
#
#   (INV)  every perm of C_{n+1} is generated, and every true shadow at level n+1 is a
#          monomer-replacement of some perm of C_n.
#
# (INV) has two parts and this script tests both separately, so we know which one
# carries the content:
#   (INV-a)  C_{n+1} subseteq generated                (should hold: verified)
#   (INV-b)  true shadows at level n+1 subseteq monomer-closure(C_n)   [= MCL lifted]
# and also the weaker form that would suffice:
#   (INV-c)  every present f is generated from the monomer-closure seeds.
#
# Run:  ./run_julia.sh invariants.jl [NMAX] [seed]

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
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    for n in 2:NMAX-1
        truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
        S = monomer_closure(collect(C), n)
        true_shadows = Set(shadow(f, n) for f in truth)
        gen = Set{Vector{Int}}()
        for g in S, f in rule_candidates(g, n, Lf)
            fulldim(f, n + 1, lk_level(n + 1)) && push!(gen, f)
        end
        a = length(setdiff(truth, gen))                       # INV-a
        b = length(setdiff(true_shadows, S))                  # INV-b
        # INV-c: is every present f a rule candidate of some seed?
        gen_c = Set{Vector{Int}}()
        for g in S, f in rule_candidates(g, n, Lf)
            push!(gen_c, f)
        end
        c = length(setdiff(truth, gen_c))                     # INV-c
        println("n=$n -> $(n+1):  |C| = $(length(C)),  |seeds| = $(length(S))," *
                "  (INV-a) C_{n+1} \\ generated = $a," *
                "  (INV-b) shadows \\ seeds = $b," *
                "  (INV-c) present \\ rule-cands = $c")
        flush(stdout)
        C = truth
    end
end
main()
