# Theorem L: the dimer row set of a full-dimensional configuration is CLOSED under
# "my target is in the set".
#
# containers.jl/rowsets.jl: C_n uses very few dimer row sets (7, 11, 16 at n = 3,4,5),
# and every true shadow contains one of them. Inspecting them suggests
#
#   (CLOSED)  if i is a dimer row and target(i) is also a dimer row, then fine -- but
#             more strongly: if i is a dimer row whose target j is in the row set,
#             then i in the row set (trivially true); the content is the CONTRA-
#             POSITIVE: if target(i) is a MONOMER row, then i may be a dimer.
#
# The useful direction is a necessary condition discovered by trying to prove it:
#
#   Fix a full-dimensional h and a dimer row i with target j.  D_h contains the edge
#   0 -> j of weight -L_ij and, for every monomer row i' != j, the edge j -> 0 of
#   weight L_i'j.  If j were a MONOMER row too, h would contain the edge j -> 0 from
#   row j itself, giving the 2-cycle 0 <-> j of weight L_jj' - L_ij... but row j is a
#   monomer, so the 2-cycle 0 -> j -> 0 exists with weight -L_ij + L_i'j for the best
#   monomer row i'; negativity forces L_ij > L_i'j for all monomer rows i' != j.
#   That is the node rule (Corollary A2) -- necessary but not sufficient.
#
# The row-set version is different: define the row set D of h and the map
# t(i) = target(i) for i in D.  Claim to test:
#
#   (RS-CLOSED)  for every h in C_n, and every i in D with t(i) in D,
#                the pair (i, t(i)) is a 2-cycle? -- NO.  Test instead the simple
#                containment: t(i) in D  ==>  i in D, which is vacuous.
#
# Since the naive forms are vacuous, test the OBSERVED pattern directly: which
# subsets of [n] occur as row sets of C_n, and are they exactly the sets of the form
# "D is closed under i |-> t(i)" for the configs realising them?  Concretely: for each
# realised row set D, check whether every i in D has t(i) in D or t(i) outside D --
# and report the distribution, which tells us whether D is determined by D alone.
#
# Run:  ./run_julia.sh rowsets2.jl [NMAX]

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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    realised = Set{Tuple}()
    for h in C
        push!(realised, Tuple(sort(dimer_rows(h, n))))
    end

    # which CLOSED subsets of [n] (closed under "i in D ==> t(i) in D or t(i)==0")
    # are realisable?  A subset D is "t-closed for h" if every i in D has
    # target_h(i) in D.  Test: is every realised row set t-closed for its own h?
    nviol = 0
    for h in C
        D = dset(h, n)
        for i in D
            t = target_of(h, i, n)
            (t != 0 && !(t in D)) && (nviol += 1)
        end
    end
    # and conversely: how many t-closed row sets (over all configs) are NOT realised?
    allclosed = Set{Tuple}()
    for h in all_configs(n)
        D = Tuple(sort(dimer_rows(h, n)))
        ok = true
        for i in dimer_rows(h, n)
            t = target_of(h, i, n)
            (t != 0 && !(t in dset(h, n))) && (ok = false)
        end
        ok && push!(allclosed, D)
    end
    println("n = $n:  |C_n| = $(length(C)),  realised row sets = $(length(realised))")
    println("      violations of t-closure among C_n configs : $nviol")
    println("      t-closed row sets over all configs        : $(length(allclosed))")
    println("      realised = all t-closed?                  : $(realised == allclosed)" *
            "   (realised \\ closed = $(length(setdiff(realised, allclosed)))," *
            " closed \\ realised = $(length(setdiff(allclosed, realised))))")
    return nviol
end

tot = 0
for seed in [11, 22]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL t-closure violations: $tot")
