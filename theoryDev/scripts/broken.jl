# Why is the projection g thin? A candidate structural explanation.
#
# D_g is (almost) a sub-multigraph of D_f: base rows of g are monomer rows of f (same
# edges j -> 0) or old-dimer rows of f (same edges 0 -> j and k -> j). Since f is
# present, every cycle of D_g that also exists in D_f is negative. So g's thinness
# must come from edges of D_g that DO NOT exist in D_f. Such a "broken" edge arises
# only when the row carrying it changes its own choice between f and g:
#
#   * monomer row i of g has f_i = D_{i,nu}  (f redirects row i)
#         -> D_g carries the edge i -> 0 (weight L_{i,i'}, from monomer row i)
#            which f does not have, because f's row i is a dimer.
#   * dimer row i of g targets j, and f_i is a dimer into a different node
#         -> D_g carries edges k -> j that f does not have.
#
# So define, for a present f with shadow g:
#
#   broken(f, g) := { j : some edge of D_g incident to j is absent from D_f }
#
# Hypothesis: the rescue only needs to touch rows targeting broken(f, g); in
# particular bad2(g) subseteq broken(f, g) and (LOCAL) can be restated with
# broken in place of bad2 -- a set that is *defined from f*, hence available for a
# proof by induction on the witness.
#
# Run:  ./run_julia.sh broken.jl [NMAX]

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
# set of (from, to) base edges of a config
function edge_set(cfg, n, lk)
    out = Set{Tuple{Int,Int}}()
    for (a, b, w) in build_D(cfg, n, lk)
        push!(out, (a, b))
    end
    return out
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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    ntot = 0; bad2_not_broken = 0; nbroken_rows_fail = 0; nrescue_brokenrows = 0
    Cdim = [(h0, Set(dimer_rows(h0, n))) for h0 in C]
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        # exact definition: node j is BROKEN if the max-weight edges of D_g at j
        # are not available (with the same weight) in D_f restricted to base nodes
        wf = Dict{Tuple{Int,Int},Float64}()
        for (a, b, w) in build_D(f, n + 1, lk_level(n + 1))
            (a <= n && b <= n) || continue
            wf[(a, b)] = max(get(wf, (a, b), -Inf), w)
        end
        wg = Dict{Tuple{Int,Int},Float64}()
        for (a, b, w) in build_D(g, n, lk_level(n))
            wg[(a, b)] = max(get(wg, (a, b), -Inf), w)
        end
        broken = Set{Int}()
        for ((a, b), w) in wg
            (!haskey(wf, (a, b)) || abs(wf[(a, b)] - w) > 1e-12) || continue
            a != 0 && push!(broken, a)
            b != 0 && push!(broken, b)
        end
        bad = pos2(g, n, lk_level(n))
        # (a) is bad2 inside broken?
        issubset(bad, broken) || (bad2_not_broken += 1)
        # (b) does a container exist all of whose CHANGED rows do not target broken?
        Dg = Set(dimer_rows(g, n))
        ok = false
        for (h0, D0) in Cdim
            issubset(D0, Dg) || continue
            changed = symdiff(D0, Dg)
            good = true
            for i in changed
                tg = target_of(g, i, n); th = target_of(h0, i, n)
                ((tg != 0 && tg in broken) || (th != 0 && th in broken)) && (good = false; break)
            end
            if good; ok = true; break; end
        end
        ok ? (nrescue_brokenrows += 1) : (nbroken_rows_fail += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot")
    println("      bad2 ⊄ broken(f,g)              : $bad2_not_broken")
    println("      rescue with changed rows avoiding broken-targets : " *
            "$nrescue_brokenrows / $ntot   (failures $nbroken_rows_fail)")
    return bad2_not_broken + nbroken_rows_fail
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
println("\nTOTAL failures: $tot")
