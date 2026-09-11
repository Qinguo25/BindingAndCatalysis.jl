# Can the seed family be generated from fewer complex perms?
#
# The seed family is the monomer-closure of C_n, whose size is bounded by
# sum_{h in C_n} 2^{#dimers(h)}. Measured: 4, 25, 152, 877, 4908 at n = 2..6, growing
# ~6x per level. This script tests whether the closure of a SUBSET of C_n still
# captures every true shadow -- e.g. only the complex perms with at least k dimer rows,
# or only those realising a minimal row set. If a small subfamily suffices, the seed
# generation cost drops.
#
# The subsets tested:
#   ALL       C_n                                   (baseline)
#   D>=1      perms with >= 1 dimer row
#   D>=2      perms with >= 2 dimer rows
#   REP       one representative per realised dimer row set (rowsets.jl: 7/11/16 at
#             n = 3/4/5)
#
# Run:  ./run_julia.sh seed_subset.jl [NMAX]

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
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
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
function monomer_closure(C, n)
    S = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    return S
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P1)

    v_all = C
    v_d1 = [h for h in C if length(dimer_rows(h, n)) >= 1]
    v_d2 = [h for h in C if length(dimer_rows(h, n)) >= 2]
    seen = Set{Tuple}(); v_rep = Vector{Vector{Int}}()
    for h in C
        k = Tuple(sort(dimer_rows(h, n)))
        k in seen && continue
        push!(seen, k); push!(v_rep, h)
    end

    res = Dict{String,Tuple{Int,Int}}()
    for (name, V) in (("ALL", v_all), ("D>=1", v_d1), ("D>=2", v_d2), ("REP", v_rep))
        S = monomer_closure(V, n)
        res[name] = (length(S), length(setdiff(true_shadows, S)))
    end
    println("n = $n:  |C_n| = $(length(C)),  true shadows = $(length(true_shadows))")
    for name in ("ALL", "D>=1", "D>=2", "REP")
        sz, miss = res[name]
        println("      $name : |seeds| = $sz,  shadows missed = $miss")
    end
    return 0
end

for seed in [11, 22]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        analyse(n, lk_full)
    end
end
