# Repairable(n) as SATURATED prefix trims of complex(n).
#
# Earlier attempt (repair_prefix.jl) trimmed complex perms to a prefix of their
# monomer rows but forgot the cascade forced by the rule mechanism: in the rule
# candidate with redirect set R, every row i whose h-dimer points INTO R must
# itself be redirected (R is not an arbitrary set -- it is saturated under
# "points into R"). The shadow of that candidate is therefore
#   sat(T) = least fixed point of  T |-> T u { i : h_i is a dimer into T }.
#
# Hypothesis H*:  complex(n+1) =
#     { f in rule_candidates(g) : g in C_n u SATTRIM } ∩ present,
# where SATTRIM = { h with rows in sat(T) redirected to nu : h in C_n, T a
# prefix of h's monomer rows by L(*,nu) descending, T nonempty }.
#
# Run:  ./run_julia.sh repair_saturate.jl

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

# the h-dimer target of row i, or 0 if row i is a monomer row
function htarget(h, i, n)
    h[i] == i && return 0
    e = edge_of_col(n, h[i])
    return e[1] == i ? e[2] : e[1]
end

# least fixed point of T |-> T u {i : htarget(i) in T}, starting from seed set S
function saturate(h, n, S)
    R = Set(S)
    changed = true
    while changed
        changed = false
        for i in 1:n
            i in R && continue
            t = htarget(h, i, n)
            if t != 0 && t in R
                push!(R, i)
                changed = true
            end
        end
    end
    return R
end

# the rule candidate of h with redirect set exactly R (rows in R -> D_{i,nu},
# rows outside keep h). Its shadow is used as a seed.
function redirect_candidate(h, n, R)
    g = copy(h)
    for i in R
        g[i] = i
    end
    return g
end

function analyse(n, lk_full; verbose = true)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    present_n1 = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
    shadows_true = Set(shadow(f, n) for f in present_n1)
    repairable = setdiff(shadows_true, complex_n)

    # ---- SATTRIM seed set ----
    seed = Set{Vector{Int}}(complex_n)
    for h in complex_n
        M = sort([j for j in 1:n if h[j] == j], by = j -> -L(j, n + 1))
        for k in 1:length(M)
            R = saturate(h, n, M[1:k])
            push!(seed, redirect_candidate(h, n, R))
        end
    end

    p1_ok = issubset(repairable, seed)
    rep_cov = length(intersect(repairable, seed))

    cand = Set{Vector{Int}}()
    for g in seed
        for f in rule_candidates(g, n, L)
            push!(cand, f)
        end
    end
    gen = intersect(cand, present_n1)          # by construction ⊆ present
    misses = setdiff(present_n1, gen)
    spurious = length(setdiff(cand, present_n1))

    if verbose
        println("n = $n -> $(n+1):  |C_n| = $(length(complex_n)),  present = $(length(present_n1))," *
                "  repairable = $(length(repairable))")
        println("   SATTRIM: seed = $(length(seed))   repairable covered = $rep_cov / $(length(repairable))" *
                "   (seed ⊇ repairable: $p1_ok)")
        println("   generated = $(length(gen)) / $(length(present_n1))   MISSES = $(length(misses))" *
                "   spurious = $spurious")
        if !isempty(misses)
            println("      example missed: ", first(misses), "  shadow: ", shadow(first(misses), n))
        end
    end
    return (p1_ok, length(misses), length(seed), length(gen), length(present_n1))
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
