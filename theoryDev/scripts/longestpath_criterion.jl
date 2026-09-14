# Empirical derivation + test of the LOCAL (longest-path) form of the presence criterion.
#
# Observed structure of D_f (verified below, "bipartite" line):
#   the base edges (a,b) with a,b != 0 are ALWAYS directed from a monomer row to a
#   non-monomer row (or to a different target of the same row).  So the base subgraph is
#   bipartite (monomer rows vs dimer rows) and, in particular, ACYCLIC.
#
# Consequence: every simple cycle is 0 -> a -> b -> ... -> c -> 0, and its weight is
#
#     (sum of base edges along the path) + L_{rc} - L_{ia}
#
# where i is the row providing 0 -> a, r the monomer row providing c -> 0.  A cycle is
# nonneg iff  L_{ia} <= L_{rc} + (longest base path c -> a).
#
# Hence the criterion "every cycle is negative" is equivalent to the LONGEST-PATH form:
#
#   LONGEST-PATH CRITERION (to be falsified here):
#     for every dimer row i -> j of f:   L_ij  >  lambda(j -> i)
#   where lambda(j -> i) := longest base-path weight from j to i (=-Inf if none).
#
# If this holds, presence is decidable in O(n^2)-O(n^3) per configuration with no cycle
# enumeration at all -- the prerequisite for any large-n reasoning.
#
# Run:  ./run_julia.sh longestpath_criterion.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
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
function target_of(f, i, n)
    f[i] == i && return 0
    e = le(n)[f[i]-n]
    return e[1] == i ? e[2] : e[1]
end

# the two ingredients
function criterion_data(f, n, lk_level)
    L = zeros(n, n)
    for i in 1:n, j in 1:n
        i == j && continue
        L[i, j] = lk_level(n)[findfirst(x -> x == (min(i, j), max(i, j)), le(n))]
    end
    return L
end
# longest base-path weight lambda(j -> i): DP over the acyclic base graph
function base_longest(f, n, L)
    tgt = [target_of(f, i, n) for i in 1:n]
    lam = fill(-Inf, n, n)              # lam[a][b] = longest base path a -> b
    for a in 1:n
        lam[a, a] = 0.0
    end
    # base edges: row i targeting j contributes k -> j with weight L[i,k] - L[i,j], k != i,j
    # iterate in topological order: base edges go from monomer rows to dimer rows
    for _ in 1:n                        # relax repeatedly (Bellman-Ford style, acyclic safe)
        for i in 1:n
            j = tgt[i]
            j == 0 && continue
            for k in 1:n
                (k == i || k == j) && continue
                w = L[i, k] - L[i, j]
                for a in 1:n
                    lam[a, k] == -Inf && continue
                    if lam[a, k] + w > lam[a, j]
                        lam[a, j] = lam[a, k] + w
                    end
                end
            end
        end
    end
    return lam
end
function longestpath_ok(f, n, L)
    lam = base_longest(f, n, L)
    for i in 1:n
        j = target_of(f, i, n)
        j == 0 && continue
        # need L[i,j] > lam[j -> i]
        lam[j, i] == -Inf && continue
        L[i, j] > lam[j, i] || return false
    end
    return true
end

function main()
    for seed in (11, 22, 33, 99)
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:min(NMAX, 7)
            L0 = criterion_data([1:n...], n, lk_level)
            badA = 0; badB = 0; ncyc = 0; nlam = 0
            # bipartite check of the base graph
            bipviol = 0
            for f in all_configs(n)
                tgt = [target_of(f, i, n) for i in 1:n]
                for i in 1:n
                    j = tgt[i]; j == 0 && continue
                    for k in 1:n
                        (k == i || k == j) && continue
                        # base edge k -> j: k must not be a dimer row
                        tgt[k] == 0 || (bipviol += 1)
                    end
                end
            end
            for f in all_configs(n)
                L = criterion_data(f, n, lk_level)
                a = fulldim(f, n, lk_level(n))
                b = longestpath_ok(f, n, L)
                a && (ncyc += 1); b && (nlam += 1)
                a && !b && (badA += 1)
                b && !a && (badB += 1)
            end
            println("seed $seed  n=$n :  full-dim=$ncyc  longest-path=$nlam",
                    "   full-not-LP=$badA   LP-not-full=$badB",
                    "   base-edge-from-dimer-row violations=$bipviol")
            flush(stdout)
        end
    end
end
main()
