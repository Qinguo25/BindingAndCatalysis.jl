# Is the global cycle criterion (Theorem A) equivalent to a purely LOCAL condition?
#
# The difference graph D_f has edges only k -> target(k) (dimer rows) and k -> 0
# (monomer rows).  Every dimer edge points at the target of its row, so:
#
#   * EVERY directed cycle of D_f passes through node 0
#     (otherwise it would be a directed cycle in the choice forest);
#   * the only edges leaving 0 are 0 -> j from rows targeting j;
#   * a 2-cycle 0 -> j -> 0 exists iff some row targets j and some row r is a monomer
#     with r != j, with weight L_rj - L_ij  -- so a dimer row must be the ARGMAX of its
#     target's column for these to be negative.
#
# Candidate local criterion under test.  For each dimer row i -> j of f, let
#
#     N(j) := {j} u {children of j}        (the "closed out-neighbourhood" of the target)
#     gap_i(S) := max_{t in S} L_it        (the best edge from i into the set S)
#
#   LOCAL-WITNESS.  f (a forest) is full-dimensional iff for every dimer row i -> j,
#                   gap_i(N(j)) < gap_i(V \ N(j))
#   where V = [n] \ {i}.  I.e. row i's best partner lies in its target's closed
#   out-neighbourhood.
#
# Run:  ./run_julia.sh check_local_criterion.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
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
# target of row i (0 = monomer)
function target_of(f, i, n)
    f[i] == i && return 0
    e = le(n)[f[i]-n]
    return e[1] == i ? e[2] : e[1]
end
function is_forest(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n)
        t != 0 && (succ[i] = t)
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            if k !== nothing
                length(seen[k:end]) == 2 || return false   # cycle of length >= 3
                break
            end
            push!(seen, v); v = succ[v]
        end
    end
    return true
end
# for target j, the argmin position over column j
function column_argmins(n, lk_level)
    L = zeros(n, n)
    for i in 1:n, j in 1:n
        i == j && continue
        L[i, j] = lk_level(n)[findfirst(x -> x == (min(i, j), max(i, j)), le(n))]
    end
    return L
end
function local_ok(f, n, L)
    # closed out-neighbourhood of each node in the choice forest
    N = [Set{Int}([j]) for j in 1:n]
    for i in 1:n
        t = target_of(f, i, n)
        t == 0 || push!(N[t], i)
    end
    for i in 1:n
        j = target_of(f, i, n)
        j == 0 && continue
        gapin = maximum(L[i, t] for t in N[j] if t != i; init = -Inf)
        gapout = maximum(L[i, t] for t in 1:n if t != i && !(t in N[j]); init = -Inf)
        gapin > gapout || return false
    end
    return true
end

function main()
    for seed in (11, 22, 33, 99)
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:min(NMAX, 7)
            L = column_argmins(n, lk_level)
            bad_full = 0; bad_thin = 0; nfull = 0; nloc = 0
            for f in all_configs(n)
                if !is_forest(f, n)
                    continue                     # never full-dimensional (Theorem B)
                end
                a = fulldim(f, n, lk_level(n))
                b = local_ok(f, n, L)
                a && (nfull += 1)
                b && (nloc += 1)
                if a && !b; bad_full += 1; end
                if b && !a; bad_thin += 1; end
            end
            println("seed $seed  n=$n :  full-dim(cycles)=$nfull  local=$nloc",
                    "   full-but-not-local=$bad_full   local-but-not-full=$bad_thin")
            flush(stdout)
        end
    end
end
main()
