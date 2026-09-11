# Decompose the seed family to find where the 907 "outside H_n" cases come from.
#
#   A := { g admissible : dimers(h0) subseteq dimers(g), some h0 in C_n }    <- (SEED), the target
#   B := { g : exists h0 in C_n, g agrees with h0 outside M(h0), free on M(h0),
#              then arbitrary admissible dimers added on M(h0) }            <- what the wrapper built
#
# If A == true shadows (verified) but B != A, the wrapper loses cases. This script
# computes A and B separately at n = 3, 4 and prints the differences, plus the
# actual generating h0 for every true shadow (from A).
#
# Run:  ./run_julia.sh family_debug.jl [NMAX]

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

function analyse(n, lk_full; show = 8)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P)
    opts = row_options(n)

    # ---- A: subset form ----
    gens = Dict{Vector{Int},Vector{Int}}()        # g -> a generating h0
    A = Set{Vector{Int}}()
    for g in all_configs(n)
        admissible(g, n) || continue
        Dg = Set(dimer_rows(g, n))
        for h0 in C
            if issubset(Set(dimer_rows(h0, n)), Dg)
                push!(A, g); gens[g] = h0; break
            end
        end
    end

    # ---- B: the wrapper's construction ----
    B = Set{Vector{Int}}()
    for h0 in C
        M = [i for i in 1:n if h0[i] == i]
        for m in 0:(2^length(M)-1)
            g = copy(h0)
            for (t, i) in enumerate(M)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            for i in M
                g[i] == i || continue
                for o in opts[i]
                    o == i && continue
                    g2 = copy(g); g2[i] = o
                    admissible(g2, n) && push!(B, g2)
                end
            end
            admissible(g, n) && push!(B, g)
        end
    end

    missing = setdiff(true_shadows, A)
    printA = setdiff(A, B)
    printB = setdiff(B, A)
    println("n = $n:  |C_n| = $(length(C)),  true shadows = $(length(true_shadows)),  |A| = $(length(A)),  |B| = $(length(B))")
    println("   true shadows \\ A  : $(length(missing))")
    println("   A \\ B (wrapper loses): $(length(printA))")
    println("   B \\ A (wrapper over-generates): $(length(printB))")
    for g in first(printA, min(show, length(printA)))
        h0 = gens[g]
        println("      g=$g  (h0=$h0, dimers(h0)=$(dimer_rows(h0, n)), dimers(g)=$(dimer_rows(g, n)))")
    end
    return length(missing)
end

tot = 0
for seed in [11, 99]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 4)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL true shadows outside A: $tot")
