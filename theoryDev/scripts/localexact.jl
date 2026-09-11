# The exact local rescue rule.
#
# History of this question:
#   rescue.jl / rescue2.jl   -- greedy union closure fails
#   bad2.jl / mincontainer.jl -- the min-disagreement container only ever differs
#                                from g on rows targeting bad2(g)  [R2', 0 failures]
#   localrescue.jl            -- restricting changes to "rows whose g-target is in
#                                bad2" + backtracking: 0 failures
#   greedyfail.jl             -- BUT 23 of 268 thin projections at n=4 have
#                                bad2(g) = empty (thinness from longer cycles), and
#                                those still need a change. In every such case the
#                                un-restricted local search succeeds.
#
# So the rule that survives all the evidence is:
#
#   (LOCAL)  a valid h0 exists with:  every row that differs between g and h0 has
#            NO target in bad2 -- i.e. changed rows must not point at a bad2 node
#            (in g or in h0); rows whose g-target is in bad2 may keep it only if
#            the difference is caused by another row.
#
# This script tests (LOCAL) directly: enumerate h0 by a DFS over the rows, pruning
# any partial assignment in which a CHANGED row points at a bad2 node, and check
# against C_n. It also reports the same counts with the older, narrower rule so the
# difference is explicit.
#
# Run:  ./run_julia.sh localexact.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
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
target_of(f, i, n) = f[i] == i ? 0 : (e = edge_of_col(n, f[i]); e[1] == i ? e[2] : e[1])
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
function admissible(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n); t != 0 && (succ[i] = t)
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            if k !== nothing
                length(seen[k:end]) == 2 || return false
                break
            end
            push!(seen, v); v = succ[v]
        end
    end
    return true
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
function pos2(g, n, lk)
    edges = build_D(g, n, lk)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    out = Set{Int}()
    for j in 1:n
        if haskey(wmax, (0, j)) && haskey(wmax, (j, 0))
            (wmax[(0, j)] + wmax[(j, 0)]) >= -1e-9 && push!(out, j)
        end
    end
    return out
end

# DFS over rows; a row that CHANGES must not end up targeting a bad2 node
function rescue_local(g, n, bad, opts, C; narrow = false)
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
    cand_rows = narrow ? [i for i in 1:n if (t = target_of(g, i, n); t != 0 && t in bad)] :
                         collect(1:n)
    function rec(k)
        found[] !== nothing && return
        if k > length(cand_rows)
            admissible(h, n) && h in C && (found[] = copy(h))
            return
        end
        i = cand_rows[k]
        for o in opts[i]
            h[i] = o
            changed = (o != g[i])
            t = target_of(h, i, n)
            ok = !changed || t == 0 || !(t in bad)
            ok && rec(k + 1)
            found[] !== nothing && (h[i] = g[i]; return)
        end
        h[i] = g[i]
        rec(k + 1)
    end
    rec(1)
    return found[]
end

function analyse(n, lk_full; show = 3)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    ntot = 0; fwide = 0; fnarrow = 0; nempty = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        isempty(bad) && (nempty += 1)
        rescue_local(g, n, bad, opts, C) === nothing && (fwide += 1)
        rescue_local(g, n, bad, opts, C; narrow = true) === nothing && (fnarrow += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot  (bad2 empty: $nempty)")
    println("      (LOCAL) wide-rule failures : $fwide")
    println("      narrow-rule failures       : $fnarrow")
    return fwide
end

tot = 0
for seed in [11, 22, 33, 99, 7, 123]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL (LOCAL) failures: $tot")
