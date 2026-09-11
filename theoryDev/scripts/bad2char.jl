# What exactly is bad2? A candidate exact characterisation.
#
# For a configuration h and a node j, consider the two families of edges into j
# that the difference graph D_h can carry:
#
#   dimer edges:  0 -> j from every dimer row i with target j, weight -L_ij
#   monomer edges: j -> 0 from every monomer row i' != j, weight +L_i'j
#
# The 2-cycle 0 <-> j (if both exist) has weight max_i(-L_ij) + max_{i'}(L_i'j)
# = max_{i'}(L_i'j) - min_i(L_ij), which is >= 0 exactly when the BEST dimer into
# j is no better than the BEST monomer row's constant into j.
#
# Candidate exact characterisation:
#
#   (B2)  j in bad2(g)  <=>  j is the target of some dimer row of g AND
#                            max_{i' monomer row, i' != j} L_{i'j}  >=  min_{i targets j} L_ij
#
# and the repair condition for a full-dimensional config h:
#
#   (B2') for every node j that is the target of a dimer row of h,
#         min_{i targets j} L_ij  >  max_{i' monomer row, i' != j} L_{i'j}
#
# (B2') is exactly Corollary A2's "node rule" (the 2-cycle part of the presence
# criterion) and is necessary for full-dimensionality by Theorem A. This script
# tests whether (B2) is equivalent to the numerical bad2, and whether the local
# rescue always lands on a config satisfying (B2').
#
# Run:  ./run_julia.sh bad2char.jl [NMAX]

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

# numerical bad2 from the difference graph
function bad2_num(g, n, lk)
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

# symbolic (B2) set, computed from the configuration only (using L values)
function bad2_sym(g, n, L)
    out = Set{Int}()
    targets = Dict{Int,Vector{Int}}()        # node j -> dimer rows i targeting j
    for i in dimer_rows(g, n)
        j = target_of(g, i, n)
        push!(get!(targets, j, Int[]), i)
    end
    for (j, is) in targets
        # best (largest) L among rows targeting j
        best_dimer = maximum(L(i, j) for i in is)
        # best monomer constant into j: over monomer rows i' != j
        monos = [i2 for i2 in 1:n if g[i2] == i2 && i2 != j]
        isempty(monos) && continue
        best_mono = maximum(L(i2, j) for i2 in monos)
        best_mono >= best_dimer && push!(out, j)
    end
    return out
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])

    # (a) is (B2) equivalent to the numerical bad2, over ALL admissible configs?
    ntest = 0; nmismatch = 0
    for g in all_configs(n)
        admissible(g, n) || continue
        ntest += 1
        bn = bad2_num(g, n, lk_level(n))
        bs = bad2_sym(g, n, L)
        bn == bs || (nmismatch += 1)
    end

    # (b) does every config in C_n satisfy (B2') -- i.e. bad2 empty?
    nfull_with_bad2 = 0
    for h in C
        isempty(bad2_sym(h, n, L)) || (nfull_with_bad2 += 1)
    end

    println("n = $n:  admissible configs tested = $ntest," *
            "   (B2) mismatches = $nmismatch")
    println("        full-dim configs violating (B2'): $nfull_with_bad2 / $(length(C))")
    return nmismatch + nfull_with_bad2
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
println("\nTOTAL mismatches + full-dim violations: $tot")
