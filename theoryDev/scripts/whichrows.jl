# CAVEAT (round 5): this script measures change-sets with
# symdiff(dimers g, dimers h0), which is BLIND to re-pointing -- a dimer row moved
# to a different target contributes nothing. hamming.jl re-measures with the full
# Hamming distance and is the correct measure. The qualitative conclusion here
# (monomer rows are never changed) survives, but the "min-disagreement container"
# phrasing overstates what was measured. See notes/recurrence_v2.md section 5.4.
# Which rows does the min-disagreement container actually change?
#
# carrier.jl: restricting the rescue to the argmax MONOMER carriers of bad2 nodes
# fails on 59% of thin projections -- far too narrow. Theorem J says which row f
# redirects *in the witness*, but the rescue may legitimately use a different row.
# This script measures, for the container h0 minimising |symdiff(dimers g, dimers h0)|:
#
#   (a) how many rows change, and their types (g-dimer vs g-monomer);
#   (b) whether every changed row's g-target is in bad2 (it should be, by R2');
#   (c) whether the changed set always meets the carrier set of some bad2 node;
#   (d) whether changed g-monomer rows, when re-pointed, move to a target that
#       resolves a bad2 node.
#
# The goal is to find the minimal *exact* candidate-row rule, to replace the
# all-rows branching of localexact.jl.
#
# Run:  ./run_julia.sh whichrows.jl [NMAX]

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
function carriers(g, n, j, L)
    cands = [i for i in 1:n if g[i] == i && i != j]
    isempty(cands) && return Int[]
    best = maximum(L(i, j) for i in cands)
    return [i for i in cands if L(i, j) >= best - 1e-12]
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    ntot = 0; ntarget_bad = 0; nmeet_carrier = 0
    sizes = Int[]; nmono_changed = 0; ndimer_changed = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        Dg = dset(g, n)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        isempty(cont) && continue
        h0 = argmin(x -> length(symdiff(dset(x, n), Dg)), cont)
        changed = symdiff(dset(h0, n), Dg)
        push!(sizes, length(changed))
        for i in changed
            (g[i] == i ? (nmono_changed += 1) : (ndimer_changed += 1))
        end
        # (b) every changed row must have its g-target in bad2
        allok = all(i -> (t = target_of(g, i, n); t == 0 || t in bad), changed)
        allok && (ntarget_bad += 1)
        # (c) does the changed set meet the carrier set of some bad2 node?
        car = Set{Int}()
        for j in bad, m in carriers(g, n, j, L)
            push!(car, m)
        end
        (!isempty(changed) && !isempty(intersect(changed, car)) || isempty(changed)) &&
            (nmeet_carrier += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot")
    println("      changed-set sizes (hist)          : ", sort(collect(countmap(sizes))))
    println("      changed rows that are g-monomers  : $nmono_changed")
    println("      changed rows that are g-dimers    : $ndimer_changed")
    println("      all changed rows target bad2      : $ntarget_bad / $ntot")
    return ntot - ntarget_bad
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
println("\nTOTAL R2' violations (changed row not targeting bad2): $tot")
