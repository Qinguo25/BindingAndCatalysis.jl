# The exact minimal change-set: only g-DIMER rows targeting bad2 nodes.
#
# whichrows.jl measured, over 6 seeds and n <= 5 (~1100 thin projections), for the
# container minimising |symdiff(dimers g, dimers h0)|:
#
#   * changed rows that are g-MONOMERS : 0   (not one, in any test)
#   * changed rows that are g-DIMERS   : all of them
#   * changed rows whose g-target is NOT in bad2 : 0
#
# So the minimal repair never touches a monomer row of g and never touches a dimer
# row pointing outside bad2. That gives a narrow, exact candidate rule:
#
#   ROWS:     dimer rows i of g with target(i) in bad2(g)
#   CHOICES:  keep g's choice, or any admissible value whose target is outside bad2
#
# and the repair is a DFS over just those rows. This script verifies it (0 failures
# expected) and reports the branching factor, which should be tiny.
#
# Run:  ./run_julia.sh dimerrescue.jl [NMAX]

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

# carriers: monomer rows attaining max L(.,j) for a bad2 node j
function carrier_rows(g, n, bad, L)
    out = Int[]
    for j in bad
        cands = [i for i in 1:n if g[i] == i && i != j]
        isempty(cands) && continue
        best = maximum(L(i, j) for i in cands)
        for i in cands
            L(i, j) >= best - 1e-12 && !(i in out) && push!(out, i)
        end
    end
    return out
end

# variant: DFS over dimer rows whose g-target is in bad2, with NO restriction on
# where they may move (the min-Hamming container's changed rows are exactly these)
function rescue_loose(g, n, bad, opts, C)
    rows = [i for i in dimer_rows(g, n) if target_of(g, i, n) in bad]
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
    if isempty(rows)
        (admissible(g, n) && g in C) && return g
        return nothing
    end
    function rec(k)
        found[] !== nothing && return
        if k > length(rows)
            admissible(h, n) && h in C && (found[] = copy(h))
            return
        end
        i = rows[k]
        for o in opts[i]
            h[i] = o
            rec(k + 1)
            found[] !== nothing && (h[i] = g[i]; return)
        end
        h[i] = g[i]
        rec(k + 1)
    end
    rec(1)
    return found[]
end

function rescue_dimer(g, n, bad, opts, C, L; with_carriers = false)
    rows = [i for i in dimer_rows(g, n) if target_of(g, i, n) in bad]
    if with_carriers
        for m in carrier_rows(g, n, bad, L)
            m in rows || push!(rows, m)
        end
    end
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
    if isempty(rows)
        (admissible(g, n) && g in C) && return g, 0
        return nothing, 0
    end
    function rec(k)
        found[] !== nothing && return
        if k > length(rows)
            admissible(h, n) && h in C && (found[] = copy(h))
            return
        end
        i = rows[k]
        for o in opts[i]
            h[i] = o
            t = target_of(h, i, n)
            ok = (o == g[i]) || t == 0 || !(t in bad)
            ok && rec(k + 1)
            found[] !== nothing && (h[i] = g[i]; return)
        end
        h[i] = g[i]
        rec(k + 1)
    end
    rec(1)
    return found[], length(rows)
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    ntot = 0; nfail = 0; nrows = 0; nfail2 = 0; nfail3 = 0; t0 = time()
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        h, nr = rescue_dimer(g, n, bad, opts, C, L)
        nrows += nr
        h === nothing && (nfail += 1)
        h2, _ = rescue_dimer(g, n, bad, opts, C, L; with_carriers = true)
        h2 === nothing && (nfail2 += 1)
        rescue_loose(g, n, bad, opts, C) === nothing && (nfail3 += 1)
    end
    el = time() - t0
    println("n = $n -> $(n+1):  thin = $ntot,  dimer+restricted = $nfail," *
            "  dimer+carriers = $nfail2,  dimer+LOOSE = $nfail3," *
            "  avg dimer rows = $(round(nrows/max(ntot,1), digits=2))," *
            "  $(round(1000*el/max(ntot,1), digits=3)) ms/projection")
    return nfail + nfail2 + nfail3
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
println("\nTOTAL dimer-only rescue failures: $tot")
