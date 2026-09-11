# A constructive rescue driven by Theorem J's carrier mechanism.
#
# 5.3 established: at a bad2 node j the offending 2-cycle 0 <-> j is carried by a
# dimer row d* of g (edge 0 -> j) and a monomer row m* of g (edge j -> 0), and in
# every one of 3 850 tested cases f redirects m* (and never d*). So the rows that
# must change are MONOMER rows of g whose j -> 0 edge is broken.
#
# This suggests a much narrower constructive rescue than the one in localexact.jl,
# which branches over all rows:
#
#   CANDIDATE ROWS:  the monomer rows m that are carriers for some bad2 node j,
#                    i.e. m in argmax_{i monomer, i != j} L_ij  (the strongest
#                    monomer constant into j is the one that forms the 2-cycle)
#   CHOICES:         any admissible value for that row with target outside bad2
#
# If this narrow rule is exact, the rescue branching factor is O(1) rather than n.
#
# Run:  ./run_julia.sh carrier.jl [NMAX]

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
# the monomer carriers of the j -> 0 edge for a bad2 node j: argmax over monomer
# rows i != j of L_ij
function carriers(g, n, j, L)
    cands = [i for i in 1:n if g[i] == i && i != j]
    isempty(cands) && return Int[]
    best = maximum(L(i, j) for i in cands)
    return [i for i in cands if L(i, j) >= best - 1e-12]
end

function rescue_carrier(g, n, bad, opts, C, L)
    rows = Int[]
    for j in bad, m in carriers(g, n, j, L)
        m in rows || push!(rows, m)
    end
    sort!(rows)
    h = copy(g)
    found = Ref{Union{Nothing,Vector{Int}}}(nothing)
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
    ntot = 0; nfail = 0; nrows = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        bad = pos2(g, n, lk_level(n))
        h, nr = rescue_carrier(g, n, bad, opts, C, L)
        nrows += nr
        h === nothing && (nfail += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot,  failures = $nfail," *
            "  avg candidate rows = $(round(nrows/max(ntot,1), digits=2))")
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
println("\nTOTAL carrier-rescue failures: $tot")
