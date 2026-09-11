# Can repairable(n) be generated as prefix-trims of complex(n) alone?
#
# The rules are local (they depend only on the shadow g and the new constants),
# and rule completeness holds: every present (n+1)-perm is a rule candidate of
# its own shadow. So
#
#   complex(n+1) = { f in rule_candidates(g) : g in C_n ∪ repairable(n) } ∩ present.
#
# The only non-local input left is repairable(n). Hypothesis:
#
#   P1  every repairable g is obtained from some complex h in ONE of two ways:
#         (a) h itself (no redirect: R = empty, but ghost a dimer into nu), or
#         (b) trim h to a PREFIX of its monomer rows: there is a complex h and a
#             prefix T of the rows {i : h_i = i} ordered by L(i,nu) descending,
#             such that g = (h with rows outside T forced to rows not pointing
#             into T).
#   P2  the rule candidates of the set generated in P1 already cover all of
#       complex(n+1) (0 misses).
#
# If P1/P2 hold, the closed induction needs no 2^k closure at all: the seed set
# is O(|C_n| * n) and the per-level work is O(seed x candidates x cycle check).
#
# Run:  ./run_julia.sh repair_prefix.jl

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

# g = h with rows outside prefix T sent to their best non-T partner (or monomer)
function trim_to_prefix(h, n, T, L)
    g = copy(h)
    Tset = Set(T)
    for i in 1:n
        i in Tset && continue
        # row i must choose something not pointing into T
        best = 0; bestval = -Inf
        if !(i in Tset)
            # monomer option
            bestval = 0.0; best = i
        end
        for k in 1:n
            (k == i || k in Tset) && continue
            v = L(i, k) + (h[i] == i ? 0.0 : 0.0)
            if v > bestval
                bestval = v; best = k
            end
        end
        g[i] = best == i ? i : col_of(n, i, best)
    end
    return g
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    present_n1 = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
    shadows_true = Set(shadow(f, n) for f in present_n1)
    repairable = setdiff(shadows_true, complex_n)

    # ---- P1: prefix-trim seed set ----
    seed = Set{Vector{Int}}(complex_n)
    for h in complex_n
        M = sort([j for j in 1:n if h[j] == j], by = j -> -L(j, n + 1))
        for k in 1:length(M)
            T = M[1:k]
            push!(seed, trim_to_prefix(h, n, T, L))
        end
    end
    rep_covered = length(intersect(repairable, seed))
    # P1 in the strict sense: every repairable perm IS a prefix trim
    p1_ok = issubset(repairable, seed)

    # ---- P2: rule candidates over the seed cover all present ----
    cand = Set{Vector{Int}}()
    for g in seed
        for f in rule_candidates(g, n, L)
            push!(cand, f)
        end
    end
    gen = intersect(cand, present_n1)
    misses = setdiff(present_n1, gen)
    spurious = length(setdiff(cand, present_n1))

    println("n = $n -> $(n+1):  |C_n| = $(length(complex_n)),  present = $(length(present_n1))," *
            "  repairable = $(length(repairable))")
    println("   P1 seed size = $(length(seed))  (|C_n| + prefix trims)" *
            "   repairable covered = $rep_covered / $(length(repairable))   P1 = $p1_ok")
    println("   P2 candidates = $(length(cand))  generated(present) = $(length(gen))" *
            "  MISSES = $(length(misses))  spurious = $spurious")
    if !isempty(misses)
        println("      example missed: ", first(misses))
        gh = shadow(first(misses), n)
        println("      its shadow: ", gh, "  in seed? ", gh in seed)
    end
    return (p1_ok, length(misses), length(seed), length(gen))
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
