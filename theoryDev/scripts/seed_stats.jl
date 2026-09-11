# Seed-set statistics for the revised closed induction.
#
# Reports, per level: |C_n|, the size of the monomer-closure seed set, how many
# seeds actually generate at least one present permutation (the "active" set,
# i.e. the true shadow set), and the candidate over-generation.
#
# Reported for both the FULL monomer-closure (what closed_pipeline2.jl uses) and
# the DINER-ROW-ONLY variant (only rows that are dimer rows of h get replaced),
# which is a smaller valid seed family.
#
# Run:  ./run_julia.sh seed_stats.jl [NMAX]

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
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

function stats(NMAX; seed = 99)
    Random.seed!(seed)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("n=2: |C| = $(length(C))")
    for n in 2:NMAX-1
        t0 = time()
        seeds = Set{Vector{Int}}()
        seeds_d = Set{Vector{Int}}()
        for h in C
            D = [j for j in 1:n if h[j] != j]
            for m in 0:(2^length(D)-1)
                g = copy(h)
                for (t, j) in enumerate(D)
                    (m >> (t - 1)) & 1 == 1 && (g[j] = j)
                end
                push!(seeds, g)
                # dimer-row-only: keep monomer rows as-is (no redirect)
                if m != 0
                    push!(seeds_d, g)
                end
            end
        end
        t1 = time()
        cand = Set{Vector{Int}}()
        active = Set{Vector{Int}}()
        nrule = 0
        for g in seeds
            cs = rule_candidates(g, n, Lf)
            nrule += length(cs)
            hit = false
            for f in cs
                if fulldim(f, n + 1, lk_level(n + 1))
                    push!(cand, f)
                    hit = true
                end
            end
            hit && push!(active, g)
        end
        t2 = time()
        println("n=$n -> $(n+1):  |C| = $(length(C))")
        println("    full monomer-closure seeds : $(length(seeds))   (dimer-row-only: $(length(seeds_d)))")
        println("    ACTIVE seeds (nonempty fiber): $(length(active))")
        println("    rule candidates            : $nrule   present: $(length(cand))" *
                "   over-generation $(round(nrule/max(length(cand),1), digits=2))x")
        println("    [seed build $(round(t1-t0, digits=2))s, generation $(round(t2-t1, digits=2))s]")
        flush(stdout)
        C = cand
    end
    return C
end

stats(NMAX)
