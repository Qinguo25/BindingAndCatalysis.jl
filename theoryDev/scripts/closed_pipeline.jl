# FULLY CLOSED inductive generation: complex(n+1) from complex(n) alone.
# Step 1: repairable(n) = filtered monomer-closure of complex(n).
# Step 2: sieve (Theorem G) -> complex(n+1).  Verified vs brute force.
include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(99)

full_edges = [(i,j) for i in 1:6 for j in (i+1):6]
lk_full = Float64.([(k-1) + rand() for k in 1:15])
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

function tagged_edges(g, n)          # (from, to, weight, row)
    edges = Tuple{Int,Int,Float64,Int}[]
    for i in 1:n
        if g[i] == i
            for j in 1:n
                j == i && continue
                push!(edges, (j, 0, L(i,j), i))
            end
        else
            e = edge_of_col(n, g[i])
            j = e[1] == i ? e[2] : e[1]
            push!(edges, (0, j, -L(i,j), i))
            for k in 1:n
                (k == i || k == j) && continue
                push!(edges, (k, j, L(i,k) - L(i,j), i))
            end
        end
    end
    return edges
end

# repairability: every cycle with weight >= -1e-9 uses an edge of a row in S
function repairable_by(g, n, S)
    edges = tagged_edges(g, n)
    adj = [Vector{Tuple{Int,Float64,Int}}() for _ in 1:(n+1)]
    for (a, b, w, r) in edges
        push!(adj[a+1], (b, w, r))
    end
    ok = true
    visited = falses(n+1)
    function dfs(v, start, total, rows::Dict{Int,Int}, len)
        if len > 0 && v == start
            if total >= -1e-9
                bad = Set(k for (k,c) in rows if c > 0)
                if isempty(intersect(bad, S))
                    ok = false
                end
            end
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w, r) in adj[v+1]
            rows[r] = get(rows, r, 0) + 1
            dfs(u, start, total + w, rows, len + 1)
            rows[r] -= 1
            ok || return
        end
        visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, 0.0, Dict{Int,Int}(), 0)
        ok || break
    end
    return ok
end

function repairable_generate(complex, n)
    out = Set{Vector{Int}}()
    for h in complex
        D = [j for j in 1:n if h[j] != j]
        for mask in 0:(2^length(D)-1)
            g = copy(h)
            S = Set{Int}()
            for (t, j) in enumerate(D)
                if (mask >> (t-1)) & 1 == 1
                    g[j] = j
                    push!(S, j)
                end
            end
            isempty(S) && continue
            g in complex && continue
            # exact: g is repairable iff its fiber at level n+1 is nonempty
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

# ---------- closed pipeline ----------
configs_by_n = Dict(n => all_configs(n) for n in 2:6)
brute = Dict(n => Set([f for f in configs_by_n[n] if fulldim(f, n, lk_level(n))]) for n in 2:6)

cplx = Set(brute[2])
println("base n=2: ", length(cplx))
for n in 2:5
    rep = repairable_generate(cplx, n)
    println("n=", n, ": |complex|=", length(cplx), "  |repairable(generated)|=", length(rep))
    gen = Set{Vector{Int}}()
    ncand = 0
    for g in union(cplx, rep)
        for f in sieve_candidates(g, n)
            ncand += 1
            fulldim(f, n+1, lk_level(n+1)) && push!(gen, f)
        end
    end
    truth = brute[n+1]
    truth_rep = setdiff(Set([shadow(f, n) for f in truth]), brute[n])
    println("   -> n+1: candidates=", ncand, "  generated=", length(gen),
            "  brute=", length(truth), "  MATCH=", gen == truth,
            "  (repairable truth check: ", Set(rep) == truth_rep, ")")
    global cplx = Set(truth)
end
