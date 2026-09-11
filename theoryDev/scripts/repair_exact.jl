# The truth table of valid extensions, and where the 2-cycle RULES disagree with it.
#
# For every shadow-side n-perm h (complex(n) union repairable(n)) we enumerate ALL
# extensions (R, ghost, choice of the ghost row) -- not just the rule-generated
# candidates -- and test each by the exact cycle criterion. This separates:
#
#   (a) what the exact present family is;
#   (b) which of those the documented 2-cycle rules (sieve_candidates) miss, and
#       which rule candidates are spurious;
#   (c) whether valid redirect sets are top-k prefixes and/or downward closed.
#
# Run:  ./run_julia.sh repair_exact.jl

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

# all extensions of shadow-side h with redirect set R and ghost `ghost`, where for
# a dimer ghost D_{m,nu} row m keeps h[m] (so the extension is canonical).
function extend_canonical(h, n, R, ghost)
    S = Set(R)
    f = zeros(Int, n + 1)
    for j in 1:n
        if j in S
            f[j] = col_of(n + 1, j, n + 1)
        elseif h[j] == j
            f[j] = j
        else
            e = edge_of_col(n, h[j])
            k = e[1] == j ? e[2] : e[1]
            f[j] = col_of(n + 1, j, k)
        end
    end
    f[n + 1] = ghost == 0 ? n + 1 : col_of(n + 1, ghost, n + 1)
    return f
end

# exact present-family search over (R, ghost) for one h, using canonical extensions
# plus, for dimer ghosts, the variant where row `ghost` becomes monomer-dominant.
function valid_pairs(h, n, present_check)
    M = [j for j in 1:n if h[j] == j]
    out = Set{Tuple{Vector{Int},Int}}()
    for m in 0:(2^length(M) - 1)
        R = [M[t] for t in 1:length(M) if (m >> (t - 1)) & 1 == 1]
        for ghost in 0:n
            if ghost == 0
                f = extend_canonical(h, n, R, 0)
                present_check(f) && push!(out, (sort(R), 0))
            else
                # canonical: row `ghost` keeps h[ghost]
                f = extend_canonical(h, n, R, ghost)
                present_check(f) && push!(out, (sort(R), ghost))
                # variant: row `ghost` is monomer-dominant
                if h[ghost] != ghost
                    f2 = extend_canonical(h, n, R, ghost)
                    f2[ghost] = ghost
                    present_check(f2) && push!(out, (sort(R), ghost))
                end
            end
        end
    end
    return out
end

function run_level(n, lk_full; show_examples = true)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    present_set = Set(present_n1)
    shadows = Set(shadow(f, n) for f in present_n1)
    repairable = setdiff(shadows, complex_n)
    order = sort(1:n, by = j -> -L(j, n + 1))
    rank = Dict(j => t for (t, j) in enumerate(order))
    check = f -> (f in present_set)

    println("="^78)
    println("n = $n -> $(n+1):  |complex| = $(length(complex_n)),  repairable = $(length(repairable))," *
            "  present = $(length(present_n1))")
    println("new-node order (strongest first): ", order,
            "   L(*,$(n+1)) = ", [round(L(j, n + 1), digits=2) for j in 1:n])
    println("="^78)

    all_h = sort(collect(union(complex_n, repairable)), by = h -> (length(dimer_rows(h, n)), h))
    ntrue = 0; ncand = 0; nmiss = 0; nspur = 0
    bad_prefix = 0; total_R = 0; down_viol = 0; down_tot = 0
    ghost_stats = Dict{Int,Int}()
    prefix_examples = Vector{Any}()
    for h in all_h
        M = [j for j in 1:n if h[j] == j]
        isempty(M) && continue
        truth = valid_pairs(h, n, check)
        cands = sieve_candidates(h, n, L)
        candset = Set{Tuple{Vector{Int},Int}}()
        for f in cands
            R = sort([j for j in 1:n if f[j] == col_of(n + 1, j, n + 1)])
            c = f[n + 1]
            gh = c == n + 1 ? 0 : (e = edge_of_col(n + 1, c); e[1] == n + 1 ? e[2] : e[1])
            push!(candset, (R, gh))
        end
        ntrue += length(truth); ncand += length(candset)
        nmiss += length(setdiff(truth, candset))
        nspur += length(setdiff(candset, truth))
        for (R, gh) in truth
            ghost_stats[gh] = get(ghost_stats, gh, 0) + 1
        end
        # structural tests on the valid R sets of this h
        validR = Set(R for (R, gh) in truth)
        Mordered = sort(M, by = j -> rank[j])
        for R in validR
            total_R += 1
            if Set(R) != Set(Mordered[1:length(R)])
                bad_prefix += 1
                length(prefix_examples) < 5 && push!(prefix_examples, (h, R, Mordered))
            end
            if length(R) > 1
                down_tot += 1
                R2 = sort(R[1:end-1])
                (R2 in validR) || (down_viol += 1)
            end
        end
    end
    println("\nEXTENSION FAMILY over all shadow-side h:")
    println("  true valid (R,ghost) pairs  : $ntrue")
    println("  rule candidates             : $ncand")
    println("  rule MISSES                 : $nmiss")
    println("  rule spurious               : $nspur")
    println("\nSTRUCTURE:")
    println("  valid R not a top-k prefix  : $bad_prefix / $total_R")
    for (h, R, Mo) in prefix_examples
        println("      e.g. h=$h  R=$R  (M ordered = $Mo)")
    end
    println("  downward-closure violations : $down_viol / $down_tot")
    println("  ghost usage (0 = monomer)    : ", sort(collect(ghost_stats), by = x -> x[1]))
    return (ntrue, ncand, nmiss, nspur, bad_prefix, total_R, down_viol, down_tot)
end

function sieve_candidates(g, n, L)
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

for seed in [11, 22]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("\n################ seed = $seed ################")
    run_level(4, lk_full)
end
