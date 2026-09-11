# The broken-edge set is nested: broken(h0, g) vs broken(f, g).
#
# broken.jl (round 4): define, for a present f with shadow g,
#
#   broken(f, g) := { nodes j : some max-weight base edge of D_g at j is not
#                    available with the same weight in D_f }
#
# Verified over 6 seeds and n <= 5: bad2(g) subseteq broken(f, g), 0 failures.
# That is the structural explanation of the 2-cycle obstruction: g is thin at j
# exactly because a base edge of D_g at j is "broken" (absent from D_f), and the
# only reason it is absent is that the row carrying it changes its own choice.
#
# This suggests an ITERATIVE rescue, where each step uses the previous h0 as the new
# "witness":
#
#   h_0 := g
#   while h_k not in C_n:
#        f' := a witness of h_k at level n+1 (recursively, or the original f)
#        B  := broken(f', h_k)
#        h_{k+1} := a config agreeing with h_k outside the rows targeting B,
#                   with those rows repaired
#
# If the iteration terminates, (SEED) follows by induction on the number of steps.
#
# This script measures the key quantity: does |broken(h0, g)| shrink along the way,
# and how many steps does a greedy version take? It uses the *original* f as the
# reference witness throughout (the simplest version of the iteration).
#
# Run:  ./run_julia.sh nested.jl [NMAX]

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
wmax_of(edges) = begin
    d = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        d[(a, b)] = max(get(d, (a, b), -Inf), w)
    end
    d
end
# nodes whose max-weight D_g edge is missing/changed in D_f (base edges only)
function broken_nodes(f, n, g, lk_n, lk_n1)
    wf = wmax_of([(a, b, w) for (a, b, w) in build_D(f, n + 1, lk_n1) if a <= n && b <= n])
    wg = wmax_of(build_D(g, n, lk_n))
    out = Set{Int}()
    for ((a, b), w) in wg
        (!haskey(wf, (a, b)) || abs(wf[(a, b)] - w) > 1e-12) || continue
        a != 0 && push!(out, a)
        b != 0 && push!(out, b)
    end
    return out
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    Cdim = [(h0, Set(dimer_rows(h0, n))) for h0 in C]

    ntot = 0; nshrunk = 0; nequal = 0; ngrew = 0; nempty_after = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        Bg = broken_nodes(f, n, g, lk_level(n), lk_level(n + 1))
        Dg = Set(dimer_rows(g, n))
        # a container whose changed rows avoid Bg, if one exists
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        isempty(cont) && continue
        hbest = nothing; bbest = typemax(Int)
        for h0 in cont
            B0 = broken_nodes(f, n, h0, lk_level(n), lk_level(n + 1))
            length(B0) < bbest && (hbest = h0; bbest = length(B0))
        end
        hbest === nothing && continue
        B0 = broken_nodes(f, n, hbest, lk_level(n), lk_level(n + 1))
        isempty(B0) && (nempty_after += 1)
        if length(B0) < length(Bg)
            nshrunk += 1
        elseif length(B0) == length(Bg)
            nequal += 1
        else
            ngrew += 1
        end
    end
    println("n = $n -> $(n+1):  thin = $ntot")
    println("      min |broken| over containers: shrunk = $nshrunk, equal = $nequal, grew = $ngrew," *
            "   zero = $nempty_after")
    return 0
end

for seed in [11, 22, 33, 99, 7, 123]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        analyse(n, lk_full)
    end
end
