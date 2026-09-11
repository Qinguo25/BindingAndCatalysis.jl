# Does the container depend on f at all, or only on g?
#
# seedmonomer.jl showed the "add f's base dimers" candidate is always g itself
# (immediate: g IS the base part of f). So no construction reading f's choices can
# produce a container different from g. That leaves two possibilities for
# (SEED-monomer):
#
#   (A) the container depends only on g -- i.e. every REALISABLE admissible g has a
#       container in C_n, and one can be found from g alone;
#   (B) the container depends on g AND the new constants L(*,nu).
#
# This matters because (A) would make the statement purely about C_n, while (B)
# means it is a statement about the pair (C_n, L(*,nu)).
#
# Test for (A): for a fixed K, group the present f by their shadow g, and check
# whether the set of containers is the same for every f with that shadow (trivially
# yes, since containers are defined from g alone) -- the real question is whether the
# RELEVANT container is. Better test: are there admissible g that are realisable as
# shadows under one L(*,nu) but not another, with different container structure?
#
# Concretely: for each shadow g, record (i) whether g is in C_n, (ii) the minimal
# container size. Then re-run with a *different* new-constant profile L(*,nu) and see
# whether the set of realisable g changes while C_n (which does not depend on
# L(*,nu)) stays the same. If the realisable set changes but C_n does not, (SEED-monomer)
# is a statement coupling g's realizability to C_n through L(*,nu).
#
# Run:  ./run_julia.sh depend.jl [NMAX]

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

# For a fixed K on the OLD edges, vary the new-constant profile L(*,nu) and see how
# the realisable shadow set and its container structure change. C_n does not depend
# on L(*,nu).
function run(n, lk_old, lk_new; label = "")
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_old[epf(e)] for e in le(m)]
    lk_n1 = vcat(lk_old[1:length(le(n))], lk_new)      # old block then new constants
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_n1)]
    shadows = Set(shadow(f, n) for f in P1)
    outside = [g for g in shadows if !(g in C)]
    mincont = Dict{Vector{Int},Int}()
    for g in shadows
        cont = [h for h in C if issubset(dset(h, n), dset(g, n))]
        mincont[g] = isempty(cont) ? -1 : minimum(length(dset(h, n)) for h in cont)
    end
    nfail = count(v -> v == -1, values(mincont))
    println("   $label: |C_n| = $(length(C)), |shadows| = $(length(shadows))," *
            " outside C = $(length(outside)), container failures = $nfail")
    return shadows, mincont
end

Random.seed!(11)
epf(e) = findfirst(x -> x == e, full_edges)
lk_old = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
n = 4
nold = length(le(n))
println("n = $n: varying the new-constant profile L(*,nu) (C_n fixed)")
s1, m1 = run(n, lk_old, lk_old[nold+1:nold+n]; label = "profile 1 (as generated)")
lk2 = copy(lk_old); lk2[nold+1:nold+n] = reverse(lk_old[nold+1:nold+n])
s2, m2 = run(n, lk_old, lk2[nold+1:nold+n]; label = "profile 2 (reversed)")
lk3 = copy(lk_old); lk3[nold+1:nold+n] .*= 1.5
s3, m3 = run(n, lk_old, lk3[nold+1:nold+n]; label = "profile 3 (scaled)")
println()
println("shadow sets: |s1| = $(length(s1)), |s2| = $(length(s2)), |s3| = $(length(s3))")
println("s1 == s2 : $(s1 == s2)      s1 == s3 : $(s1 == s3)")
println("shadows outside C: s1 = $(count(g -> m1[g] >= 0 && !(g in Set([h for h in s1 if m1[h] == 0])) , s1))")
