# Which cycles actually bind?  Empirical derivation of the local form of Theorem A.
#
# Every dimer edge of D_f points at the target of its row and every monomer edge points
# at 0, so every directed cycle passes through 0.  This script enumerates, for every
# admissible configuration and several seeds, all simple cycles through 0 together with
# their coefficient vectors in the L_e, and groups them by:
#
#   * the number of edges leaving 0 (i.e. how many distinct targets the cycle visits),
#   * the coefficient pattern (which L_e appear with +1 / -1),
#   * whether the cycle is violated (weight >= 0) at this K.
#
# The purpose is to see whether the binding constraints collapse to a small number of
# node-local patterns -- which is what a scalable (large-n) characterization needs.
#
# Run:  ./run_julia.sh derive_local_form.jl [NMAX]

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
function is_forest(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n); t != 0 && (succ[i] = t)
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            k !== nothing && (length(seen[k:end]) == 2 || return false; break)
            push!(seen, v); v = succ[v]
        end
    end
    true
end
# symbolic edges of D_f: (a, b, coefficient vector over le(n))
function sym_edges(f, n)
    el = le(n); r = length(el)
    out = Tuple{Int,Int,Vector{Int}}[]
    pos(a, b) = findfirst(x -> x == (min(a, b), max(a, b)), el)
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                c = zeros(Int, r); c[pos(i, j)] = 1
                push!(out, (j, 0, c))
            end
        else
            e = el[f[i]-n]; j = e[1] == i ? e[2] : e[1]
            c = zeros(Int, r); c[pos(i, j)] = -1
            push!(out, (0, j, c))
            for k in 1:n
                (k == i || k == j) && continue
                c2 = zeros(Int, r); c2[pos(i, k)] += 1; c2[pos(i, j)] -= 1
                push!(out, (k, j, c2))
            end
        end
    end
    out
end
# all simple cycles through 0
function cycles_through_zero(edges, n)
    adj = [Vector{Tuple{Int,Vector{Int}}}() for _ in 1:(n + 1)]
    for (a, b, c) in edges; push!(adj[a+1], (b, c)); end
    found = Vector{Vector{Int}}()          # coefficient vectors
    path = Int[]; cur = nothing
    onpath = falses(n + 1)
    function dfs(v, total)
        if v == 0 && length(path) > 1
            push!(found, copy(total)); return
        end
        onpath[v+1] && return
        onpath[v+1] = true; push!(path, v)
        for (u, c) in adj[v+1]
            t = total + c; dfs(u, t)
        end
        pop!(path); onpath[v+1] = false
    end
    # start cycles at 0: take each edge out of 0, then DFS back to 0
    onpath[1] = true; push!(path, 0)
    for (b, c) in adj[1]
        dfs(b, copy(c))
    end
    pop!(path); onpath[1] = false
    unique(found)
end

function main()
    for seed in (11, 22)
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:min(NMAX, 5)
            el = le(n)
            patterns = Dict{Tuple{Int,Int},Int}()    # (support size, #+1) -> count
            binding = Dict{Tuple{Int,Int},Int}()     # patterns that actually bind (weight >= 0)
            for f in all_configs(n)
                is_forest(f, n) || continue
                for c in cycles_through_zero(sym_edges(f, n), n)
                    w = sum(c[t] * lk_level(n)[t] for t in 1:length(c))
                    key = (count(!iszero, c), count(>(0), c))
                    patterns[key] = get(patterns, key, 0) + 1
                    w >= -1e-12 && (binding[key] = get(binding, key, 0) + 1)
                end
            end
            println("seed $seed  n=$n :  cycle patterns (support, #positive) -> count  [binding]")
            for k in sort(collect(keys(patterns)))
                println("      support=$(k[1])  plus=$(k[2]) : $(patterns[k])",
                        "   [$(get(binding, k, 0))]")
            end
            flush(stdout)
        end
    end
end
main()
