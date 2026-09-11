# RESULT (round 14): the cheap (N2) node-rule filter removes only ~16% of candidates at
# n=5->6 (3255 of 11406); the spurious candidates are killed by longer cycles. And the
# whole cycle-check stage costs 0.14 s for 8151 candidates -- so the presence test is
# NOT the bottleneck. The cost is in candidate GENERATION (seed family size), which is
# the same conclusion as notes/recurrence_v2.md section 8, now measured directly.
# Cheap filters before the expensive cycle check: how much do they prune?
#
# The dominant cost of the induction is the presence test: for every rule candidate f
# we build D_f and search for a nonneg cycle (criterion.jl's has_bad_cycle). At n = 6->7
# that is ~85k candidates (monomer-closure seeds) and at n = 7->8 ~1.5M.
#
# Two cheap NECESSARY conditions can be tested first (both O(n^2) with no cycle search):
#
#   (N2)  the node rule (Corollary A2): for every node j that is the target of a dimer
#         row,  min_{i targets j} L_ij  >  max_{i' monomer row, i' != j} L_{i'j}.
#         Necessary by Theorem A (it is the 2-cycle condition), and cheap.
#   (ADM) every candidate is admissible by construction (the rules only produce
#         configurations whose choice map has no long cycle?) -- NOT true in general,
#         so measure it.
#
# This script measures, at each level: how many candidates fail (N2), how many of the
# (N2)-survivors are rejected by the full cycle check, and the resulting pruning.
# If (N2) removes most spurious candidates, the induction gets much faster.
#
# Run:  ./run_julia.sh filters.jl [NMAX] [seed]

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
function node_rule(f, n, L)
    for j in 1:n
        best_d = -Inf
        for i in dimer_rows(f, n)
            target_of(f, i, n) == j || continue
            best_d = max(best_d, L(i, j))
        end
        best_d == -Inf && continue
        best_m = -Inf
        for i2 in 1:n
            (f[i2] == i2 && i2 != j) || continue
            best_m = max(best_m, L(i2, j))
        end
        best_m == -Inf && continue
        best_d > best_m || return false
    end
    return true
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
            r1 || continue
            r2 = true
            for kk in 1:n
                g[kk] == kk && continue
                e = edge_of_col(n, g[kk])
                l = e[1] == kk ? e[2] : e[1]
                if l == m && L(kk, m) >= L(m, n + 1)
                    r2 = false
                end
            end
            r2 && push!(cands, extend_g(g, n, R, col_of(n + 1, m, n + 1), L))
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
        S = monomer_closure(collect(C), n)
        cand = Set{Vector{Int}}()
        for g in S, f in rule_candidates(g, n, Lf)
            push!(cand, f)
        end
        ncand = length(cand)
        t0 = time()
        pass_n2 = [f for f in cand if node_rule(f, n + 1, Lf)]
        t1 = time()
        present = [f for f in pass_n2 if fulldim(f, n + 1, lk_level(n + 1))]
        t2 = time()
        println("n=$n -> $(n+1):  candidates = $ncand,  pass (N2) = $(length(pass_n2))" *
                "  ($(round(100*length(pass_n2)/ncand, digits=1))%)," *
                "  present = $(length(present)),  spurious killed by (N2) = " *
                "$(ncand - length(pass_n2)),  killed by the cycle check = " *
                "$(length(pass_n2) - length(present))")
        println("      (N2) time $(round(t1-t0, digits=2))s, cycle-check time $(round(t2-t1, digits=2))s")
        flush(stdout)
        C = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
    end
end
main()
