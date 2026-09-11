# NOTE (round 3): superseded as the *statement* of the local rule. localrescue.jl
# restricts branching to the rows whose g-target is in bad2, which is NOT exact
# (22 failures at n = 5->6 alone). localexact.jl states and verifies the rule that
# survives: every CHANGED row must not target a bad2 node, and branching runs over
# all rows. See notes/recurrence_v2.md section 5.1.
# A purely local rescue rule?
#
# bad2.jl / mincontainer.jl established, over six generic K and n <= 5:
#   R1   every thin projection g has a nonneg 2-cycle 0 <-> j in D_g (bad2 nonempty);
#   R2'  a container h0 always exists whose disagreement with g is confined to rows
#        whose (g- or h0-) target lies in bad2(g);
#   and the MINIMUM-DISAGREEMENT container always has that property (0 dirty cases
#        out of ~1000 thin projections).
#
# This suggests the rescue can be computed locally. Candidate construction:
#
#   keep every dimer row of g whose target is NOT in bad2;
#   for rows targeting bad2, re-point to a non-bad target (or monomer) if admissible;
#   leave g's monomer rows alone.
#
# This script tests whether the resulting config (a) is admissible and (b) is in C_n,
# and if it fails, how often, so we know whether the local rule is exact.
#
# Run:  ./run_julia.sh localrescue.jl [NMAX]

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

# Local rescue with backtracking. Candidate rows are:
#   * g's dimer rows whose target is in bad2  -> re-point to a non-bad target, or drop
#   * g's monomer rows                        -> optionally add a dimer with non-bad target
# every changed row must end with a NON-bad target (R2'), and the result must be in C_n.
function local_rescue_bt(g, n, bad, opts, C)
    cand_rows = Int[]
    for i in 1:n
        t = target_of(g, i, n)
        if t != 0
            t in bad && push!(cand_rows, i)
        else
            push!(cand_rows, i)
        end
    end
    isempty(cand_rows) && return admissible(g, n) && g in C ? g : nothing
    choices = Vector{Vector{Int}}()
    for i in cand_rows
        c = Int[i]                                   # keep/monomer
        for o in opts[i]
            o == i && continue
            cand = copy(g); cand[i] = o
            t2 = target_of(cand, i, n)
            (t2 != 0 && t2 in bad) && continue
            push!(c, o)
        end
        push!(choices, c)
    end
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
    function rec(k)
        found[] !== nothing && return
        if k > length(cand_rows)
            admissible(h, n) && h in C && (found[] = copy(h))
            return
        end
        for o in choices[k]
            h[cand_rows[k]] = o
            rec(k + 1)
            found[] !== nothing && return
        end
        h[cand_rows[k]] = g[cand_rows[k]]
    end
    rec(1)
    return found[]
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    ntot = 0; nfail = 0; nbad = 0; ncand = 0; t0 = time()
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        nbad += length(bad)
        h = local_rescue_bt(g, n, bad, opts, C)
        h === nothing && (nfail += 1)
        ncand += 1
    end
    el = time() - t0
    println("n = $n -> $(n+1):  thin = $ntot,  failures = $nfail," *
            "  avg |bad2| = $(round(nbad/max(ntot,1), digits=2))," *
            "  total time $(round(el, digits=2))s ($(round(1000*el/max(ncand,1), digits=2)) ms/projection)")
    return nfail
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
println("\nTOTAL local-rule failures: $tot")
