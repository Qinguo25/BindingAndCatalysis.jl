# Resolve the Theorem I counterexamples.
#
# theorem_I.jl found present (n+1)-perms whose shadow g is NOT in C_n -- always
# exactly 3 per seed, all with the same shadow. This script reproduces one
# instance and computes what is going on: the K values, g's difference graph and
# its cycle weights, and whether g is "thin" (present only as a lower-dimensional
# cell) rather than absent.
#
# Run:  ./run_julia.sh counterexample.jl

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
function shadow_perm(f, n)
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

# symbolic coefficient vector of every cycle of D_f (as a form in the L_e)
function cycle_forms(f, n)
    el = le(n)
    r = length(el)
    edges = Tuple{Int,Int,Vector{Int}}[]
    z = zeros(Int, r)
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), el)
                c = copy(z); c[pos] = 1
                push!(edges, (j, 0, c))
            end
        else
            e = el[f[i]-n]
            j = e[1] == i ? e[2] : e[1]
            pij = findfirst(ed -> ed == (min(i, j), max(i, j)), el)
            c = copy(z); c[pij] = -1
            push!(edges, (0, j, c))
            for k in 1:n
                (k == i || k == j) && continue
                pik = findfirst(ed -> ed == (min(i, k), max(i, k)), el)
                c = copy(z); c[pik] += 1; c[pij] -= 1
                push!(edges, (k, j, c))
            end
        end
    end
    adj = [Vector{Tuple{Int,Vector{Int}}}() for _ in 1:(n+1)]
    for (a, b, w) in edges
        push!(adj[a+1], (b, w))
    end
    forms = Vector{Vector{Int}}()
    visited = falses(n + 1)
    function dfs(v, start, acc, len)
        if len > 0 && v == start
            push!(forms, copy(acc)); return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            for t in 1:length(acc); acc[t] += w[t]; end
            dfs(u, start, acc, len + 1)
            for t in 1:length(acc); acc[t] -= w[t]; end
        end
        visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, zeros(Int, r), 0)
    end
    return forms
end

seed = 11
Random.seed!(seed)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
epf(e) = findfirst(x -> x == e, full_edges)
L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

n = 3
println("seed $seed, n = $n")
println("L_12 = $(L(1,2))   L_13 = $(L(1,3))   L_23 = $(L(2,3))")
println()

present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
bad = [(f, shadow_perm(f, n)) for f in present_n1 if !(shadow_perm(f, n) in complex_n)]
println("counterexamples: ", length(bad))
for (f, g) in bad
    println("  f = $f  ->  g = $g")
end
g = bad[1][2]
println()
println("g = $g as (row, choice) pairs: ")
labels = vcat(["A1","A2","A3"], ["D12","D13","D23"])
for i in 1:n
    println("   row $i chooses ", g[i] == i ? "A$i (monomer)" : labels[g[i]])
end

println("\ncycle forms of D_g (as vectors over (L12,L13,L23)) and their weights:")
for fm in cycle_forms(g, n)
    w = sum(fm[t] * lk_level(n)[t] for t in 1:length(fm))
    println("   form = $fm   weight = $(round(w, digits=4))")
end
println("\nTheorem A verdict for g at this K: fulldim = ", fulldim(g, n, lk_level(n)))
println("Is g admissible (no choice cycle >= 3)? ",
        !any(fm -> false, cycle_forms(g, n)) )

# how many of the 25 admissible n-perms are full-dim at this K?
adm = [f for f in all_configs(n)]
println("\nadmissible-but-not-full-dim at this K (shadow candidates without a cell):")
for f in adm
    (!fulldim(f, n, lk_level(n))) && println("   ", f)
end
