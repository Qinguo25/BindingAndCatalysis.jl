# Why does the greedy local rescue fail on ~9.5% of thin projections?
#
# localrescue.jl: the greedy "re-point each bad-target row to its first admissible
# non-bad target" fails on 195 of 2044 thin projections, while backtracking over the
# same candidate set always succeeds. So the failure is a choice conflict between
# rows, not a missing candidate. This script dumps the failing instances: the
# projection g, bad2(g), the available candidates per bad row, and the witness h0
# that backtracking finds, to see what the greedy order gets wrong.
#
# Run:  ./run_julia.sh greedyfail.jl [NMAX]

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
function greedy(g, n, bad, opts)
    h = copy(g)
    for i in 1:n
        t = target_of(g, i, n)
        (t == 0 || !(t in bad)) && continue
        for o in opts[i]
            cand = copy(g); cand[i] = o
            t2 = target_of(cand, i, n)
            (t2 != 0 && t2 in bad) && continue
            admissible(cand, n) || continue
            h[i] = o; break
        end
    end
    return h
end

function analyse(n, lk_full, C, lk; show = 6)
    opts = row_options(n)
    shown = 0
    ntot = 0; nemptybad = 0; nemptybad_fixed = 0
    for seed in 1:3
        Random.seed!(1000 + seed)
        lk2 = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level2(m) = [lk2[findfirst(x -> x == e, full_edges)] for e in le(m)]
        P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level2(n + 1))]
        for f in P
            g = shadow(f, n)
            g in C && continue
            ntot += 1
            bad = pos2(g, n, lk_level2(n))
            if isempty(bad)
                nemptybad += 1
                # allow changing ANY row (still bounded by non-bad targets)
                if !isempty(local_all(g, n, opts, C))
                    nemptybad_fixed += 1
                end
            end
            h = greedy(g, n, bad, opts)
            (admissible(h, n) && h in C) && continue
            shown >= show && continue
            shown += 1
            println("   g = $g   bad2 = $(sort(collect(bad)))")
            println("      greedy result = $h   (admissible=$(admissible(h,n)), in C=$(h in C))")
        end
    end
    println("   thin = $ntot,  bad2 empty = $nemptybad,  fixed by local-all = $nemptybad_fixed")
end

# local rescue allowing changes on ANY row, targets outside bad2 (which may be empty)
function local_all(g, n, opts, C)
    rows = collect(1:n)
    choices = Vector{Vector{Int}}()
    for i in rows
        c = Int[i]
        for o in opts[i]
            o == i && continue
            push!(c, o)
        end
        push!(choices, c)
    end
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
    function rec(k)
        found[] !== nothing && return
        if k > length(rows)
            admissible(h, n) && h in C && (found[] = copy(h))
            return
        end
        for o in choices[k]
            h[rows[k]] = o
            rec(k + 1)
            found[] !== nothing && return
        end
        h[rows[k]] = g[rows[k]]
    end
    rec(1)
    return found[]
end

Random.seed!(11)
epf(e) = findfirst(x -> x == e, full_edges)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
lk_level(m) = [lk_full[epf(e)] for e in le(m)]
for n in [3, 4]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    println("### n = $n")
    analyse(n, lk_full, C, lk_level)
end
