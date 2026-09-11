# REFUTED ROUTE (round 6): this script and projfeas.jl together show that the
# projection P of U(f) onto the u-coordinates never realises a container h0:
#   * the longest-path vertex of P has MORE dimers than the shadow, and
#   * no h0 in C_n with dimers(h0) subseteq dimers(g) is realisable inside P
#     (0 of 1078 thin projections).
# Kept as the record of a closed-off proof strategy. See notes/recurrence_v2.md
# section 5.5.
# Does the projection of U(f) contain a full-dimensional base point?
#
# (SEED) would follow from a clean geometric statement. Let U(f) be the cell of the
# present (n+1)-configuration f in u-space, and let P be the projection of U(f) onto
# the coordinates u_1..u_n. The base-edge constraints of f depend only on u
# (the nu-edges contribute conditions on u_nu), so P is the polyhedron
#
#   P = { u : for every base edge (a,b,w) of D_f,  u_b - u_a >= w }.
#
# The shadow g is the dominance pattern at a generic point of P. The question that
# decides (SEED) is whether P contains a point at which the pattern is
# FULL-DIMENSIONAL (i.e. a point whose pattern lies in C_n), or merely whether the
# closure of P meets some C_n cell.
#
# This script tests, for every present f:
#   (a) is P nonempty?                       (guaranteed, but check)
#   (b) does P contain a point whose dominance pattern is in C_n?
#   (c) is that pattern's dimer set a superset of the shadow's dimer rows?
#
# Uses the difference graph of f restricted to base nodes, then tests candidate
# patterns by tightening all base-edge constraints by eps and asking whether the
# pattern at the resulting point is in C_n.
#
# Run:  ./run_julia.sh projection.jl [NMAX]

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
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
dset(f, n) = Set(dimer_rows(f, n))

# Bellman-Ford style: shortest paths from a virtual source, to get a feasible point
# of the system u_b - u_a >= w  (equivalently u_a - u_b <= -w)
# We use longest paths in the constraint graph; feasibility <=> no positive cycle.
function feasible_point(edges, n)
    # edge (a,b,w) means u_b >= u_a + w ; longest-path relaxation
    dist = fill(0.0, n + 1)                      # node 0..n, dist[1] == node 0
    for _ in 1:(n + 1)
        updated = false
        for (a, b, w) in edges
            if dist[b+1] < dist[a+1] + w - 1e-12
                dist[b+1] = dist[a+1] + w
                updated = true
            end
        end
        updated || break
    end
    return dist
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]

    ntot = 0; nprojFull = 0; nalready = 0; nsuperset = 0
    for f in P1
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        base_edges = [(a, b, w) for (a, b, w) in build_D(f, n + 1, lk_level(n + 1)) if a <= n && b <= n]
        # feasible point of P (longest paths); then the pattern there
        u = feasible_point(base_edges, n)
        # find ANY h0 in C whose dimer row set is contained in g's, and check whether
        # P admits a point with h0's pattern -- tested by verifying that h0 itself is
        # consistent with P: every edge of D_{h0} is in P's edge set (it is, since
        # D_h0 edges are base edges of f when h0's rows agree with f's choices).
        # Simplest available test: is the pattern at u already full-dimensional?
        # (the generic point of P). Build the pattern by choosing, per row, the
        # dominating monomial at u.
        pat = pattern_at(u, n, lk_level(n))
        if fulldim(pat, n, lk_level(n))
            nprojFull += 1
            issubset(dset(pat, n), dset(g, n)) && (nsuperset += 1)
        end
        any(h0 -> issubset(dset(h0, n), dset(g, n)), C) && (nalready += 1)
    end
    println("n = $n -> $(n+1):  thin = $ntot,  (SEED) holds = $nalready")
    println("      generic point of P has a full-dim pattern: $nprojFull," *
            "  of which superset of g's dimers: $nsuperset")
    return 0
end

# the dominance pattern at a point u: per row i, the monomer wins if
# u_j + L_ij <= 0 for all j, else the dimer with the largest w_ij = u_j + L_ij.
# This mirrors the shadow/dominance rule exactly (an earlier version of this script
# used a broken reconstruction which reported superset counts of 0; see the note in
# notes/recurrence_v2.md section 5.5).
function pattern_at(u, n, lk)
    el = le(n)
    idx(i, j) = findfirst(==((min(i, j), max(i, j))), el)
    out = zeros(Int, n)
    for i in 1:n
        best = 0.0
        bestj = 0
        for j in 1:n
            j == i && continue
            w = u[j+1] + lk[idx(i, j)]
            if w > best + 1e-12
                best = w; bestj = j
            end
        end
        out[i] = bestj == 0 ? i : col_of(n, i, bestj)
    end
    return out
end

for seed in [11, 22, 33]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 4)
        analyse(n, lk_full)
    end
end
