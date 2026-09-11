#!/usr/bin/env julia
# Cross-check: the theory's Theorem A/B predictions against the PACKAGE's own
# enumeration (Corollary B1). This is the "verification protocol" of
# report.md §10 in executable form.
#
#   complex(n) from theory  = configs with no cycle of D_f of weight >= 0
#   admissible(n) from theory = configs whose choice map has no cycle of length >= 3
#   package(n)              = find_all_regimes! perms
#
# Claim under test:  package(n) == admissible(n)  (as sets of dominance patterns)
#                    and  #{full-dim perms} in {61, 62} at n = 4 (chamber-dependent)
#
# Run:  ./run_julia.sh xcheck_package.jl

using BindingAndCatalysis
using Random
using LinearAlgebra
using StatsBase: countmap

# --------------------------------------------------------------------------
# theory side: configs as Vector{Vector{Int}} in the criterion.jl convention,
# entry i = i (monomer) or n + position_of_edge(i,j) in the i<j edge list.
# --------------------------------------------------------------------------
row_options(n) = begin
    el = [(i, j) for i in 1:n for j in (i + 1):n]
    [vcat([i], [n + pos for (pos, e) in enumerate(el) if i in e]) for i in 1:n]
end

function all_configs(n)
    opts = row_options(n)
    out = Vector{Vector{Int}}()
    rec(i, acc) = begin
        if i > n
            push!(out, copy(acc)); return
        end
        for o in opts[i]
            push!(acc, o); rec(i + 1, acc); pop!(acc)
        end
    end
    rec(1, Int[])
    return out
end

edge_list(n) = [(i, j) for i in 1:n for j in (i + 1):n]

# canonical key: species chosen by each row as an (i, j) pair, j == 0 for monomer
function key_of(f::Vector{Int}, n::Int)
    el = edge_list(n)
    out = Vector{Tuple{Int,Int}}(undef, n)
    for i in 1:n
        if f[i] == i
            out[i] = (i, 0)
        else
            e = el[f[i]-n]
            j = e[1] == i ? e[2] : e[1]
            out[i] = (i, j)
        end
    end
    return out
end

# package side: dimers are species columns n+1..n+r, ordered by (i,j) i<j.
# Map a species column to (monomer_row, partner) with partner == 0 for monomers.
function key_of_perm(perm::Vector{<:Integer}, n::Int)
    el = edge_list(n)
    out = Vector{Tuple{Int,Int}}(undef, n)
    for i in 1:n
        c = perm[i]
        if c <= n
            @assert c == i "row $i of perm selected a DIFFERENT monomer column $c"
            out[i] = (i, 0)
        else
            e = el[c-n]
            @assert i in e "row $i selected dimer column $c = $e not containing i"
            out[i] = (i, e[1] == i ? e[2] : e[1])
        end
    end
    return out
end

# difference graph of Theorem A, with numeric weights
function build_D(f::Vector{Int}, n::Int, logK::Vector{Float64})
    el = edge_list(n)
    idx(i, j) = findfirst(==((min(i, j), max(i, j))), el)
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                push!(edges, (j, 0, logK[idx(i, j)]))
            end
        else
            e = el[f[i]-n]
            j = e[1] == i ? e[2] : e[1]
            push!(edges, (0, j, -logK[idx(i, j)]))
            for k in 1:n
                (k == i || k == j) && continue
                push!(edges, (k, j, logK[idx(i, k)] - logK[idx(i, j)]))
            end
        end
    end
    return edges
end

# true iff every simple directed cycle of D_f has total weight < 0 (Theorem A)
function fulldim(f::Vector{Int}, n::Int, logK::Vector{Float64}; tol=1e-9)
    edges = build_D(f, n, logK)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges                       # Corollary A2: collapse parallel edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    visited = falses(n + 1)
    found = Ref(false)
    function dfs(v, start, total, len)
        found[] && return
        if len > 0 && v == start
            total >= -tol && (found[] = true)
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            dfs(u, start, total + w, len + 1)
            found[] && break
        end
        visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, 0.0, 0)
        found[] && break
    end
    return !found[]
end

# Theorem B: admissible iff the dimer-choice map has no directed cycle of length >= 3
function admissible(f::Vector{Int}, n::Int)
    el = edge_list(n)
    succ = Dict{Int,Int}()
    for i in 1:n
        f[i] == i && continue
        e = el[f[i]-n]
        succ[i] = e[1] == i ? e[2] : e[1]
    end
    for s in keys(succ)
        seen = Int[]
        v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            if k !== nothing
                length(seen[k:end]) == 2 || return false
                break
            end
            push!(seen, v)
            v = succ[v]
        end
    end
    return true
end

# --------------------------------------------------------------------------
# package side
# --------------------------------------------------------------------------
function dimer_model(n::Int)
    r = n * (n - 1) ÷ 2
    sp = n + r
    N = zeros(Int, r, sp)
    L = zeros(Int, n, sp)
    L[:, 1:n] = Matrix{Int}(I, n, n)
    row = 0
    for i in 1:n, j in (i + 1):n
        row += 1
        N[row, i] = -1
        N[row, j] = -1
        N[row, n+row] = 1
        L[i, n+row] = 1
        L[j, n+row] = 1
    end
    x_sym = [Symbol("A", i) for i in 1:n]
    append!(x_sym, [Symbol("D", i, j) for i in 1:n for j in (i + 1):n])
    return Bnc(N=N, L=L, x_sym=x_sym,
               q_sym=[Symbol("t", i) for i in 1:n],
               K_sym=[Symbol("K", i, j) for i in 1:n for j in (i + 1):n])
end

Random.seed!(20260911)
println("="^72)
for n in 3:5
    # --- theory ---
    el = edge_list(n)
    logK = Float64.([(k - 1) + rand() for k in 1:length(el)])
    cfgs = all_configs(n)
    adm = [f for f in cfgs if admissible(f, n)]
    full = [f for f in cfgs if fulldim(f, n, logK)]
    adm_keys = Set(key_of(f, n) for f in adm)
    full_keys = Set(key_of(f, n) for f in full)
    @assert full_keys ⊆ adm_keys "Theorem B violated: a full-dim config has a long choice cycle"

    # --- package ---
    model = dimer_model(n)
    find_all_regimes!(model)
    perms = get_perms(model)
    asym = get_perms(model; asymptotic=true)
    nulle = get_nullities(model)
    pkg_keys = Set(key_of_perm(collect(p), n) for p in perms)
    pkg_asym_keys = Set(key_of_perm(collect(p), n) for p in asym)

    println("n = $n   (raw configs = $(length(cfgs)), K = random generic)")
    println("  theory : admissible = $(length(adm)),  full-dim = $(length(full))")
    println("  package: perms = $(length(perms))  (asymptotic $(length(asym)))," *
            "  nullity multiset = $(sort(collect(values(countmap(nulle))))))")
    println("  SET EQUALITY  package == admissible   : ", pkg_keys == adm_keys)
    println("  full-dim ⊆ package perms              : ", full_keys ⊆ pkg_keys)
    println("  package perms ⊆ admissible            : ", pkg_keys ⊆ adm_keys)
    println("  package asymptotic == package perms   : ", pkg_asym_keys == pkg_keys)
    println("-"^72)
end
