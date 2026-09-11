# SUPERSEDED by seed_family_exact.jl. The seed family built here is generated
# by re-dimerising ONE free row at a time, which cannot reach configs with several
# added dimers, so the 'true shadows outside H_n' it reports are a generation bug
# in this test, not a mathematical failure. For the correct comparison see
# seed_family_exact.jl / seed_compare.jl and notes/recurrence_v2.md section 5.
# The exact statement the algorithm needs:
#
#   (SEED)   for every true shadow g there is h0 in C_n with
#               dimers(h0) ⊆ dimers(g)      (dimer ROWS, as index sets)
#            equivalently: g is obtained from h0 by choosing freely on the rows
#            where h0 is a monomer and then possibly re-pointing h0's dimer rows.
#
# Since the all-monomer configuration is always in C_n, the empty dimer set is
# always available, so (SEED) is never vacuous.
#
# NOTE ON A BUG THIS SCRIPT ORIGINALLY HAD: the coverage test used
# is_monomer_replacement(g, h0) == "g agrees with h0 on every row where h0 is a
# dimer", which is NOT the same as dimers(h0) ⊆ dimers(g): agreement lets h0's
# dimer row be a monomer in g. The subset test is the correct one, and it matches
# the definition of the seed family H_n in closed_pipeline3.jl. The earlier
# "907 true shadows outside H_n" report was this bug, not a mathematical failure.
#
# Run:  ./run_julia.sh seed_lemma3.jl [NMAX]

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
# the true seed family H_n = admissible h with dimers(h) ⊇ dimers(h0) for some h0 in C_n
function seed_family(C, n)
    opts = row_options(n)
    H = Set{Vector{Int}}()
    for h0 in C
        D0 = Set(dimer_rows(h0, n))                 # rows where h0 has a dimer
        # rows NOT in D0 are free: choose any admissible value
        free_rows = [i for i in 1:n if !(i in D0)]
        for m in 0:(2^length(free_rows)-1)
            g = copy(h0)
            for (t, i) in enumerate(free_rows)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            # now g agrees with h0 on D0; add arbitrary admissible dimers on free rows
            for i in free_rows
                g[i] == i || continue
                for o in opts[i]
                    o == i && continue
                    g2 = copy(g); g2[i] = o
                    admissible(g2, n) && push!(H, g2)
                end
            end
            admissible(g, n) && push!(H, g)
        end
    end
    return H
end

function analyse(n, lk_full; show = 4)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P)
    H = seed_family(C, n)
    missing = setdiff(true_shadows, H)

    # how many C_n elements serve as base for each missing/covered shadow
    ncover_by_C = Dict{Vector{Int},Int}()
    for g in true_shadows
        ncover_by_C[g] = count(h0 -> issubset(Set(dimer_rows(h0, n)), Set(dimer_rows(g, n))), C)
    end
    zero_base = count(g -> ncover_by_C[g] == 0, true_shadows)

    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))," *
            "  true shadows = $(length(true_shadows)),  |H_n| = $(length(H))")
    println("   true shadows NOT reachable as admissible monomer-replacements: $(length(missing))")
    println("   true shadows whose own direct monomer-replacement count is 0 : $zero_base")
    for g in first(missing, min(show, length(missing)))
        println("      missing shadow: $g")
    end
    return length(missing)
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
println("\nTOTAL true shadows outside H_n: $tot")
