# Is the minimum-disagreement container automatically R2'-clean?
#
# bad2.jl: R2' holds with 0 failures -- a container h0 always exists whose
# disagreement with the projection g is confined to rows whose (g- or h0-)target
# lies in bad2(g), the set of nodes j with a nonneg 2-cycle 0 <-> j in D_g.
#
# If additionally the container that MINIMISES |symdiff(dimers g, dimers h0)|
# already has that property, then (SEED) reduces to a sharply local statement and
# a proof can aim at the minimum-disagreement container.
#
# Run:  ./run_julia.sh mincontainer.jl [NMAX]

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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]

    nmin_clean = 0; nmin_dirty = 0; nmin_fail = 0
    nclean_any = 0; ntot = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        Dg = dset(g, n)
        bad = pos2(g, n, lk_level(n))
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        if isempty(cont)
            nmin_fail += 1
            continue
        end
        # minimum-disagreement container (by symmetric difference of dimer rows)
        hmin = argmin(h0 -> length(symdiff(dset(h0, n), Dg)), cont)
        Dmin = dset(hmin, n)
        changed = symdiff(Dmin, Dg)
        clean = all(changed) do i
            t = target_of(i in Dmin ? hmin : g, i, n)
            t == 0 || t in bad
        end
        clean ? (nmin_clean += 1) : (nmin_dirty += 1)
        # is ANY container clean?
        anyclean = any(cont) do h0
            D0 = dset(h0, n)
            all(symdiff(D0, Dg)) do i
                t = target_of(i in D0 ? h0 : g, i, n)
                t == 0 || t in bad
            end
        end
        anyclean && (nclean_any += 1)
    end
    println("n = $n -> $(n+1):  thin projections = $ntot")
    println("   min-disagreement container is R2'-clean : $nmin_clean")
    println("   min-disagreement container is dirty     : $nmin_dirty")
    println("   some container is R2'-clean             : $nclean_any")
    println("   no container at all (SEED failure)      : $nmin_fail")
    return ntot - nclean_any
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
println("\nTOTAL thin projections with no R2'-clean container: $tot")
