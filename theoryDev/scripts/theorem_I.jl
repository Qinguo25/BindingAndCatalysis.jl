# FALSIFIED CONJECTURE (kept as a record). "Theorem I" claimed that the shadow of
# a present (n+1)-perm is a monomer-replacement of a complex n-perm. It is false:
# see the counterexamples this script finds (3 per seed for several seeds) and
# counterexample.jl / notes/recurrence_v2.md section 4.
#
# Original purpose: verify that the reconstructed h is itself in the n-complex.
#
# For a present (n+1)-configuration f with shadow g, define h by
#     g_i = i      => h_i = i (monomer)
#     g_i = j != i => h_i = D_ij (the old dimer)
# Theorem I claims h ∈ C_n. Its shadow-in-seed part is immediate (every row of h
# is a monomer or an old dimer, by construction). The content is h ∈ C_n.
#
# Run:  ./run_julia.sh theorem_I.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = 7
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
# shadow of an (n+1)-perm, returned in BOTH conventions: as an n-perm (for the
# complex test) and row-by-row as (monomer | partner)
function shadow_perm(f, n)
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
# h := g with every monomer row i turned into the monomer (already is), and every
# dimer row kept -- i.e. h = g itself in the criterion.jl convention. The content
# is that g, read as a level-n config, is in C_n.
function analyse(n, lk_full; collect_bad = 3)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    bad = Vector{Any}()
    for f in present_n1
        g = shadow_perm(f, n)
        # g must be admissible (no choice cycle >= 3) -- Theorem B on level n
        if !(g in complex_n)
            # is it at least admissible (i.e. in the package's enumeration)?
            length(bad) < collect_bad && push!(bad, (f, g))
        end
    end
    println("n = $n -> $(n+1):  present = $(length(present_n1)),  |C_n| = $(length(complex_n))")
    println("   shadow(g) NOT in C_n : $(length(bad))")
    for (f, g) in bad
        println("      f = $f  ->  g = $g")
    end
    return length(bad)
end

println("="^78)
for seed in [11, 22, 33, 44, 55]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:6
        analyse(n, lk_full)
    end
end
