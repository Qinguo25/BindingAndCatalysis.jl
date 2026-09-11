# DECISIVE check of the seed lemma, in the form the algorithm uses.
#
#   (SEED)  for every present (n+1)-config f with shadow g,
#           exists h0 in C_n with dimers(h0) subseteq dimers(g)   (dimer ROWS).
#
# Equivalent restatement verified alongside: the implementation's seed set
#   H_n = { h admissible : exists h0 in C_n with dimers(h0) subseteq dimers(h) }
# contains every true shadow.
#
# Also reports, for every true shadow, the number of C_n elements that generate
# it, and whether the all-monomer configuration alone would suffice.
#
# Run:  ./run_julia.sh seed_final.jl [NMAX]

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

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P)

    # (SEED) by the subset test
    fail = 0
    allmono_only = 0
    for g in true_shadows
        Dg = dset(g, n)
        gen = [h0 for h0 in C if issubset(dset(h0, n), Dg)]
        isempty(gen) && (fail += 1)
        # would the all-monomer config alone generate g?  (it has empty dimer set)
        (isempty(dset(g, n))) || (allmono_only += 1)
    end

    # the implementation's seed set must contain every true shadow
    H = Set{Vector{Int}}()
    for h in all_configs(n)
        admissible(h, n) || continue
        Dh = dset(h, n)
        any(h0 -> issubset(dset(h0, n), Dh), C) && push!(H, h)
    end
    notinH = setdiff(true_shadows, H)

    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))," *
            "  true shadows = $(length(true_shadows)),  |H_n| = $(length(H))")
    println("   (SEED) failures                 : $fail")
    println("   true shadows NOT in H_n         : $(length(notinH))")
    println("   shadows needing a non-trivial h0: $allmono_only")
    return fail + length(notinH)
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
println("\nTOTAL failures (SEED) + (true shadows outside H_n): $tot")
