# End-to-end generative pipeline: build complex(n+1) from complex(n) via the
# shadow-fiber sieve (Theorem G), verified against brute force at every level.
include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(99)

# ---------- level machinery ----------
full_edges = [(i,j) for i in 1:6 for j in (i+1):6]
lk_full = Float64.([(k-1) + rand() for k in 1:15])   # up to n=6
edge_pos_full(e) = findfirst(x -> x == e, full_edges)
lk_level(n) = [lk_full[edge_pos_full(e)] for e in [(i,j) for i in 1:n for j in (i+1):n]]

function row_options(n)
    el = [(i,j) for i in 1:n for j in (i+1):n]
    [vcat([i], [n + pos for (pos, e) in enumerate(el) if i in e]) for i in 1:n]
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
col_of(n, i, j) = n + findfirst(x -> x == (min(i,j), max(i,j)), [(a,b) for a in 1:n for b in (a+1):n])
edge_of_col(n, c) = [(a,b) for a in 1:n for b in (a+1):n][c - n]
L(i, j) = lk_full[edge_pos_full((min(i,j), max(i,j)))]

# ---------- shadow (n+1 -> n) and extension (n -> n+1) ----------
function shadow(f, n)          # n+1-perm -> n-perm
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
function extend(g, n, R, c)    # n-perm + redirect set + ghost -> n+1-perm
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

# ---------- the sieve: rules -> candidates ----------
function sieve_candidates(g, n)
    M = [j for j in 1:n if g[j] == j]
    ord = sort(M, by = j -> -L(j, n+1))          # ascending -L(j,n+1)
    cands = Vector{Vector{Int}}()
    for k in 0:length(ord)
        R = Set(ord[1:k])
        # monomer ghost
        ok = true
        for kk in 1:n
            g[kk] == kk && continue
            e = edge_of_col(n, g[kk])
            l = e[1] == kk ? e[2] : e[1]
            L(l, n+1) < L(kk, l) || (ok = false)
        end
        ok && push!(cands, extend(g, n, R, n+1))
        # dimer ghosts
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

# ---------- pipeline over levels ----------
println("lk_full = ", round.(lk_full, digits=2))
complex = Dict{Int,Set{Vector{Int}}}()
repairable = Dict{Int,Set{Vector{Int}}}()
cand_counts = Dict{Int,Int}()

# pass 1: brute-force complexes and the repairable sets (for verification)
for n in 2:6
    lk = lk_level(n)
    configs = all_configs(n)
    complex[n] = Set([f for f in configs if fulldim(f, n, lk)])
end
for n in 2:5
    configs1 = all_configs(n+1)
    pres1 = Set([f for f in configs1 if fulldim(f, n+1, lk_level(n+1))])
    shadows1 = Set([shadow(f, n) for f in pres1])
    repairable[n] = setdiff(shadows1, complex[n])
end

# pass 2: the generative steps
for n in 2:5
    gen = Set{Vector{Int}}()
    total_cands = 0
    for g in union(complex[n], repairable[n])
        cands = sieve_candidates(g, n)
        total_cands += length(cands)
        for f in cands
            fulldim(f, n+1, lk_level(n+1)) && push!(gen, f)
        end
    end
    cand_counts[n+1] = total_cands
    truth = complex[n+1]
    match = gen == truth
    println("n=", n, " -> ", n+1, ":  |complex|=", length(complex[n]),
            " |repairable|=", length(repairable[n]),
            "  candidates=", total_cands,
            "  generated=", length(gen), "  brute=", length(truth),
            "  MATCH=", match)
    if !match
        println("    missing: ", collect(setdiff(truth, gen))[1:min(5,end)])
        println("    extra:   ", collect(setdiff(gen, truth))[1:min(5,end)])
    end
end
println("complex sizes: ", Dict(n => length(complex[n]) for n in 2:6))
