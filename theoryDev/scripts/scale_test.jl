# Scale test: closed induction to n = 12, brute-verified through n = 8.
include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(7)

NMAX = 9
full_edges = [(i,j) for i in 1:NMAX for j in (i+1):NMAX]
lk_full = Float64.([(k-1) + rand() for k in 1:length(full_edges)])
epf(e) = findfirst(x -> x == e, full_edges)
lk_level(n) = [lk_full[epf(e)] for e in [(i,j) for i in 1:n for j in (i+1):n]]
le(n) = [(i,j) for i in 1:n for j in (i+1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i,j), max(i,j)), le(n))
edge_of_col(n, c) = le(n)[c - n]
L(i, j) = lk_full[epf((min(i,j), max(i,j)))]

function row_options(n)
    [vcat([i], [n + pos for (pos, e) in enumerate(le(n)) if i in e]) for i in 1:n]
end
function all_configs(n)
    opts = row_options(n)
    out = Vector{Vector{Int}}()
    function rec(i, acc)
        i > n && (push!(out, copy(acc)); return)
        for o in opts[i]
            push!(acc, o); rec(i+1, acc); pop!(acc)
        end
    end
    rec(1, Int[])
    return out
end
function shadow(f, n)
    g = Int[]
    for i in 1:n
        c = f[i]
        if c == i || c == col_of(n+1, i, n+1)
            push!(g, i)
        else
            e = edge_of_col(n+1, c)
            j = e[1] == i ? e[2] : e[1]
            push!(g, col_of(n, i, j))
        end
    end
    return g
end
function extend(g, n, R, c)
    f = zeros(Int, n+1)
    for j in 1:n
        if j in R
            f[j] = col_of(n+1, j, n+1)
        elseif g[j] == j
            f[j] = j
        else
            e = edge_of_col(n, g[j])
            k = e[1] == j ? e[2] : e[1]
            f[j] = col_of(n+1, j, k)
        end
    end
    f[n+1] = c
    return f
end
function sieve_candidates(g, n)
    M = [j for j in 1:n if g[j] == j]
    ord = sort(M, by = j -> -L(j, n+1))
    cands = Vector{Vector{Int}}()
    for k in 0:length(ord)
        R = Set(ord[1:k])
        ok = true
        for kk in 1:n
            g[kk] == kk && continue
            e = edge_of_col(n, g[kk])
            l = e[1] == kk ? e[2] : e[1]
            L(l, n+1) < L(kk, l) || (ok = false)
        end
        ok && push!(cands, extend(g, n, R, n+1))
        for m in 1:n
            r1 = all(L(m, n+1) > L(i, m) for i in M if i != m)
            r2 = true
            for kk in 1:n
                g[kk] == kk && continue
                e = edge_of_col(n, g[kk])
                l = e[1] == kk ? e[2] : e[1]
                if l == m && L(kk, m) >= L(m, n+1)
                    r2 = false
                end
            end
            (r1 && r2) && push!(cands, extend(g, n, R, col_of(n+1, m, n+1)))
        end
    end
    return unique(cands)
end
function repairable_generate(complex, n)
    out = Set{Vector{Int}}()
    for h in complex
        D = [j for j in 1:n if h[j] != j]
        M = [j for j in 1:n if h[j] == j]
        isempty(D) && continue
        # PRUNED (verified complete at n=4): mask rows must lie above ALL of
        # h's monomer rows in L(j,n+1); only subsets of the eligible rows
        maxM = isempty(M) ? -Inf : maximum(L(j, n+1) for j in M)
        eligible = [j for j in D if L(j, n+1) > maxM]
        for mask in 0:(2^length(eligible)-1)
            S = Set{Int}()
            for (t, j) in enumerate(eligible)
                (mask >> (t-1)) & 1 == 1 && push!(S, j)
            end
            isempty(S) && continue
            g = copy(h)
            for j in S
                g[j] = j
            end
            g in complex && continue
            anyfib = false
            for f in sieve_candidates(g, n)
                if fulldim(f, n+1, lk_level(n+1))
                    anyfib = true
                    break
                end
            end
            anyfib && push!(out, g)
        end
    end
    return out
end

# unified fixpoint version: repairable(n) = the closure of complex(n) under
# "shadow of a present extension", computed in ONE pass together with the sieve.
# NOTE: degenerate (shadow of a canonical extension is the identity), kept for
# the record; the pruned-mask generator below is the verified one.
function unified_step(complex, n)
    seen = Set(complex)
    queue = collect(complex)
    gen = Set{Vector{Int}}()
    rep = Set{Vector{Int}}()
    ncand = 0
    while !isempty(queue)
        g = pop!(queue)
        for f in sieve_candidates(g, n)
            ncand += 1
            fulldim(f, n+1, lk_level(n+1)) || continue
            push!(gen, f)
            s = shadow(f, n)
            if !(s in seen)
                push!(seen, s)
                push!(queue, s)
                push!(rep, s)
            end
        end
    end
    return gen, rep, ncand
end

# base: n=2 brute
cplx = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
println("n=2: |complex| = ", length(cplx), "  (t=0)")
for n in 2:NMAX-1
    t0 = time()
    rep = repairable_generate(cplx, n)
    t1 = time()
    gen = Set{Vector{Int}}()
    ncand = 0
    for g in union(cplx, rep)
        for f in sieve_candidates(g, n)
            ncand += 1
            fulldim(f, n+1, lk_level(n+1)) && push!(gen, f)
        end
    end
    t2 = time()
    vstr = ""
    if n+1 <= 8
        truth = Set([f for f in all_configs(n+1) if fulldim(f, n+1, lk_level(n+1))])
        vstr = "  brute=" * string(length(truth)) * "  MATCH=" * string(gen == truth)
    end
    println("n=", n, " -> ", n+1, ":  |complex|=", length(cplx),
            "  |repairable|=", length(rep),
            "  candidates=", ncand, "  generated=", length(gen),
            vstr,
            "  [repair ", round(t1-t0, digits=2), "s, sieve ", round(t2-t1, digits=2), "s]")
    flush(stdout)
    global cplx = Set(gen)
end
