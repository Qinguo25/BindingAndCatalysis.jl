# Does the min-disagreement container really use only g-dimer rows?
#
# whichrows.jl measured the container minimising |symdiff(dimers g, dimers h0)| and
# found 0 changed g-monomer rows. But the dimer-only rescue (dimerrescue.jl) still
# fails on 40 of 1078 thin projections. Two possible explanations:
#   (a) argmin is not unique, and whichrows.jl inspected a different minimiser;
#   (b) the changed row sets differ but symdiff of ROW SETS is the same -- e.g. a
#       dimer row re-pointed to a NON-bad target still counts as "unchanged" in the
#       row-set symdiff, so whichrows.jl undercounts changes.
#
# (b) is a real trap: symdiff(dimers g, dimers h0) ignores re-pointing entirely.
# This script re-measures using the *full* Hamming distance between g and h0
# (counting target changes), which is the right measure.
#
# Run:  ./run_julia.sh hamming.jl [NMAX]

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
dset(f, n) = Set(dimer_rows(f, n))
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
hamming(g, h, n) = count(i -> g[i] != h[i], 1:n)

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]

    ntot = 0; nmono = 0; ndimer = 0; nnonbad = 0; nminfail = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        Dg = dset(g, n)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        isempty(cont) && (nminfail += 1; continue)
        # minimum FULL Hamming distance container
        h0 = argmin(x -> hamming(g, x, n), cont)
        for i in 1:n
            g[i] == h0[i] && continue
            if g[i] == i
                nmono += 1
            else
                ndimer += 1
            end
            t = target_of(g, i, n)
            (t == 0 || t in bad) || (nnonbad += 1)
        end
    end
    println("n = $n -> $(n+1):  thin = $ntot,  no container = $nminfail")
    println("      changed rows: g-monomers = $nmono, g-dimers = $ndimer," *
            "  with g-target outside bad2 = $nnonbad")
    return nmono + nnonbad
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
println("\nTOTAL min-Hamming containers changing a monomer or a non-bad-target row: $tot")
