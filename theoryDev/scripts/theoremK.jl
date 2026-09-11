# Theorem K: every shadow of a full-dimensional configuration is admissible.
#
# Proof.  Let f be full-dimensional at level n+1 with shadow g = ĝ(f), and let
# C_f, C_g be the choice graphs (nodes = rows, arrow i -> target(i), monomers = no
# arrow; Theorem B's graph). Claim: C_g is obtained from C_f by deleting the rows
# that f sends to nu, and then relabelling nothing else. Indeed for every row i <= n:
#
#   * g_i = i  <=>  f_i = i or f_i = D_{i,nu}     (no arrow in C_g)
#   * g_i = D_{i,j} (j <= n)  <=>  f_i = D_{i,j}  (same arrow i -> j)
#
# so the arrows of C_g are exactly the arrows of C_f with target <= n, restricted to
# rows whose own arrow survives. Hence C_g is a subgraph of C_f (up to the deletion
# of rows/arrows), so every directed cycle of C_g is a directed cycle of C_f.
#
# By Theorem B, a full-dimensional f has NO choice cycle of length >= 3. Therefore g
# has none either, i.e. g is admissible. ∎
#
# This is the easy half of (SEED) and it is now proved. The hard half -- that
# dimers(h0) subseteq dimers(g) for some h0 in C_n -- remains open.
#
# The script verifies the graph-containment step exhaustively (the combinatorial
# content of the proof) as well as the resulting admissibility.
#
# Run:  ./run_julia.sh theoremK.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

# fixed edge universe: the loop inspects level-n AND level-(n+1) configs, so
# lk_level must be defined for both; an ARGS-driven NMAX broke that when NMAX=5.
NMAX = 6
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
# arrow map of the choice graph: i -> target, for rows that have an arrow
function arrows(f, n)
    out = Dict{Int,Int}()
    for i in 1:n
        f[i] == i && continue
        e = edge_of_col(n, f[i])
        out[i] = e[1] == i ? e[2] : e[1]
    end
    return out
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
function admissible(f, n)
    succ = arrows(f, n)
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

function main()
    nsub = 0; ntot = 0; nbad = 0; nlong = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:5
            P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
            for f in P
                ntot += 1
                g = shadow(f, n)
                Af = arrows(f, n + 1)
                Ag = arrows(g, n)
                # (1) every arrow of C_g is an arrow of C_f with the same target
                ok = all(haskey(Af, i) && Af[i] == t for (i, t) in Ag)
                ok && (nsub += 1)
                # (2) g is admissible
                admissible(g, n) || (nbad += 1)
                # (3) f itself has no long choice cycle (Theorem B)
                admissible(f, n + 1) || (nlong += 1)
            end
        end
    end
    println("present configurations tested           : $ntot")
    println("  C_g is an arrow-subgraph of C_f       : $nsub / $ntot")
    println("  shadows that are NOT admissible       : $nbad")
    println("  present configs with a long choice cycle (should be 0 by Theorem B): $nlong")
    println()
    println("Theorem K verdict: ", (nsub == ntot && nbad == 0) ? "HOLDS" : "FAILS")
end
main()
