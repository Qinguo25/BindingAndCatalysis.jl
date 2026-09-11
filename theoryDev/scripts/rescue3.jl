# Sharper form of the rescue: same dimer ROWS?
#
# rescue2.jl: the minimal container h0 in C_n always has |dimers(h0)| = |dimers(h)|
# (distribution [0 => N] in every case: zero dimers of slack). Since
# dimers(h0) ⊇ dimers(h) and the sizes are equal, we get
#
#   (SEED')  dimers(h0) = dimers(h)   for some h0 in C_n,
#
# i.e. h0 has exactly the same set of dimer ROWS as the projection -- only the
# targets may differ. If that holds, the rescue is a re-pointing map on the dimer
# rows of h, which is a much narrower object to reason about than a general
# admissible superset.
#
# This script tests (SEED') directly and prints, for the hard cases, the pairs
# (target in h, target in h0).
#
# Run:  ./run_julia.sh rescue3.jl [NMAX]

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
function proj(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == col_of(n + 1, i, n + 1) || c == i
            h[i] = i
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

function analyse(n, lk_full; show = 0)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Csame = Dict{Tuple,Tuple}()      # dimer-row-set -> first h0 in C with that row set
    for h0 in C
        k = Tuple(dimer_rows(h0, n))
        haskey(Csame, k) || (Csame[k] = Tuple(target_of(h0, i, n) for i in k))
    end
    nfail = 0; ex = Vector{Any}(); nnotC = 0
    for f in P
        h = proj(f, n)
        Dh = Tuple(dimer_rows(h, n))
        if !haskey(Csame, Dh)
            nfail += 1
            length(ex) < max(show, 3) && push!(ex, (f, h, Dh))
        end
        h in C || (nnotC += 1)
    end
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P)),  projections outside C_n = $nnotC")
    println("   (SEED') failures (no h0 in C_n with the same dimer ROWS): $nfail")
    for (f, h, Dh) in ex
        println("      f=$f  proj=$h  dimer rows=$Dh")
    end
    return nfail
end

tot = 0
for seed in [11, 22, 33, 99, 7]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL (SEED') failures: $tot")
