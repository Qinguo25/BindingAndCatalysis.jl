# Hypothesis tests for the structure of repairable(n).
#
# Observed in repair_structure.jl: for a complex n-perm h, the repairable masks
# look like intersections of h's dimer rows with a top-k prefix of the NEW-NODE
# affinity order (L(j,nu) descending).
#
# Hypotheses under test:
#   H1 (down-closure)   g in repairable and g' = g with a dimer row monomerised
#                       (g' still in repairable) => no such g', i.e. repairable is
#                       downward closed under monomerisation.
#   H2 (set-determinism) repairability of g depends only on g's dimer SET
#                       {i : g_i != i}; i.e. for g, g' with equal dimer sets,
#                       repairable(g) == repairable(g').
#   H3 (prefix form)     g in repairable iff, writing D(g) for its dimer set and
#                       T_k = top-k of M(g) by L(*,nu) descending, we have
#                       D(g) = D(h) ∩ T_k for some complex n-perm h and some k
#                       (1 <= k <= |T|), i.e. the repairable perms are exactly the
#                       prefix-trimmed versions of complex perms.
#   H4 (per-prefix)      for each complex h and each k, the trimmed perm
#                       g_{h,k} := h with rows in D(h) \ T_k monomerised is
#                       repairable, and these exhaust repairable.
#
# Run:  ./run_julia.sh repair_hypotheses.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = 6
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
dimer_rows(h, n) = [j for j in 1:n if h[j] != j]
function mask(h, S)
    g = copy(h)
    for j in S
        g[j] = j
    end
    return g
end
keyD(g, n) = Tuple(dimer_rows(g, n))

function run_level(n, lk_full; verbose=true)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    shadows = Set(shadow(f, n) for f in present_n1)
    repairable = setdiff(shadows, complex_n)

    # order M(g) by new-node affinity
    order = sort(1:n, by = j -> -L(j, n + 1))
    rank = Dict(j => t for (t, j) in enumerate(order))

    # ---- H2: repairability depends only on the dimer set ----
    byD = Dict{Tuple,Set{Bool}}()
    for g in union(complex_n, repairable)
        k = keyD(g, n)
        push!(get!(byD, k, Set{Bool}()), g in repairable)
    end
    h2_viol = [k for (k, v) in byD if length(v) > 1]
    h2_ok = isempty(h2_viol)

    # ---- H1: down-closure under monomerisation within repairable ----
    h1_viol = 0
    for g in repairable
        D = dimer_rows(g, n)
        for d in D
            g2 = mask(g, [d])
            (g2 in repairable) && (h1_viol += 1)
        end
    end

    # ---- H3/H4: prefix form ----
    # predicted repairable set: for each complex h, for each k = 1..|D(h)|,
    # trim h's dimer rows to the top-k (intersect with T_k); require nonempty
    predicted = Set{Vector{Int}}()
    for h in complex_n
        D = Set(dimer_rows(h, n))
        isempty(D) && continue
        Dh = sort(dimer_rows(h, n), by = j -> rank[j])
        for k in 1:length(Dh)
            T = Set(Dh[1:k])
            g = mask(h, setdiff(D, T))
            push!(predicted, g)
        end
    end
    h3_missing = setdiff(repairable, predicted)   # repairable not predicted
    h3_extra = setdiff(predicted, repairable)     # predicted but not repairable
    h3_ok = isempty(h3_missing) && isempty(h3_extra)

    if verbose
        println("n = $n -> $(n+1):  |complex| = $(length(complex_n)),  present = $(length(present_n1))," *
                "  repairable = $(length(repairable)),  predicted = $(length(predicted))")
        println("   H1 down-closure violations   : ", h1_viol)
        println("   H2 set-determinism violations: ", length(h2_viol),
                isempty(h2_viol) ? "" : "   e.g. $(first(h2_viol))")
        println("   H3 prefix form: missing = $(length(h3_missing)), extra = $(length(h3_extra)), OK = $h3_ok")
        if !h3_ok
            isempty(h3_missing) || println("      missing e.g.: ", first(h3_missing))
            isempty(h3_extra) || println("      extra   e.g.: ", first(h3_extra))
        end
    end
    return (h1_ok = h1_viol == 0, h2_ok = h2_ok, h3_ok = h3_ok,
            nrep = length(repairable), npred = length(predicted))
end

println("="^78)
println("Random-K trials (each line is an independent generic K)")
println("="^78)
for (trial, seed) in enumerate([11, 22, 33, 44])
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("--- seed $seed " * "-"^60)
    for n in 4:5
        run_level(n, lk_full)
    end
end
