# Where do the true shadows that are NOT monomer-replacements of C_n come from?
#
# Key quantities at level n (measured, e.g. n = 3, seed 11):
#   |C_n|            = 16     (full-dimensional configurations)
#   monomer-closure  = 25
#   true shadows     = 21
#   (from seed_lemma3/seed_compare: the monomer-closure alone does NOT contain them)
#
# This script takes each true shadow g outside the monomer-closure of C_n and asks:
# what is the "minimal complex-like" configuration it is a monomer-replacement of?
# Concretely it searches, among ALL admissible n-configurations, those h with
# dimers(h) subseteq dimers(g), and reports which of them are in C_n, which are
# merely admissible, and how they relate to the closure operations.
#
# Run:  ./run_julia.sh shadowsrc.jl [NMAX]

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
        f[i] == i && continue
        e = edge_of_col(n, f[i])
        succ[i] = e[1] == i ? e[2] : e[1]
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

function analyse(n, lk_full; show = 6)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P1)
    # monomer-closure of C
    mono = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(mono, g)
        end
    end
    outside = setdiff(true_shadows, mono)
    println("n = $n:  |C| = $(length(C)),  monomer-closure = $(length(mono))," *
            "  true shadows = $(length(true_shadows)),  outside = $(length(outside))")
    nshown = 0
    for g in outside
        nshown >= show && break
        nshown += 1
        Dg = dset(g, n)
        cont = [h for h in all_configs(n) if issubset(dset(h, n), Dg) && admissible(h, n)]
        contC = [h for h in cont if h in C]
        # the witnesses: which present f map to g
        wit = [f for f in P1 if shadow(f, n) == g]
        println("   g = $g   dimers(g) = $(sort(collect(Dg)))")
        println("      admissible containers: $(length(cont))   of which in C: $(length(contC))")
        println("      dimers of C-containers: ", [sort(collect(dset(h, n))) for h in contC])
        println("      e.g. witness f = $(wit[1])")
    end
    return length(outside)
end

tot = 0
for seed in [11, 22]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 4)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL shadows outside the monomer-closure: $tot")
