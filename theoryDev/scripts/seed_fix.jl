# Two candidate repairs for the seed set, tested head to head.
#
# The monomer-closure of C_n is NOT always a superset of the true shadow set
# (theorem_I.jl / counterexample.jl find present configs whose shadow is a thin
# n-cell absent from C_n; seed_check.jl shows this is K-dependent, which is why
# seed 99 alone reported 0). Two repairs:
#
#   FIX-A (fixpoint):   seeds_0 := C_n;  repeat
#                          C+ := present( U_{g in seeds_k} Rules(g) )
#                          seeds_{k+1} := seeds_k u shadows(C+)
#                       until seeds stops growing.  Then C_{n+1} := present(seeds_final).
#
#   FIX-B (admissible closure): seeds := C_n u { monomer-replacements of C_n }
#                          u { admissible n-perms that are dimer-completions of
#                              those },  where "admissible" = no choice cycle of
#                          length >= 3 (Theorem B's necessary condition).
#
# Both are tested against brute force; FIX-A is the one that needs no extra theory.
#
# Run:  ./run_julia.sh seed_fix.jl [NMAX]

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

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
function extend_g(g, n, R, c, L)
    f = zeros(Int, n + 1)
    for j in 1:n
        if j in R
            f[j] = col_of(n + 1, j, n + 1)
        elseif g[j] == j
            f[j] = j
        else
            e = edge_of_col(n, g[j])
            k = e[1] == j ? e[2] : e[1]
            f[j] = col_of(n + 1, j, k)
        end
    end
    f[n + 1] = c
    return f
end
function rule_candidates(g, n, L)
    M = [j for j in 1:n if g[j] == j]
    ord = sort(M, by = j -> -L(j, n + 1))
    cands = Vector{Vector{Int}}()
    for k in 0:length(ord)
        R = Set(ord[1:k])
        ok = true
        for kk in 1:n
            g[kk] == kk && continue
            e = edge_of_col(n, g[kk])
            l = e[1] == kk ? e[2] : e[1]
            L(l, n + 1) < L(kk, l) || (ok = false)
        end
        ok && push!(cands, extend_g(g, n, R, n + 1, L))
        for m in 1:n
            r1 = all(L(m, n + 1) > L(i, m) for i in M if i != m)
            r2 = true
            for kk in 1:n
                g[kk] == kk && continue
                e = edge_of_col(n, g[kk])
                l = e[1] == kk ? e[2] : e[1]
                if l == m && L(kk, m) >= L(m, n + 1)
                    r2 = false
                end
            end
            (r1 && r2) && push!(cands, extend_g(g, n, R, col_of(n + 1, m, n + 1), L))
        end
    end
    return unique(cands)
end

# admissible = no choice cycle of length >= 3 (Theorem B necessary condition)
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

function present_from(seeds, n, L, lk1)
    cand = Set{Vector{Int}}()
    for g in seeds, f in rule_candidates(g, n, L)
        push!(cand, f)
    end
    return Set(f for f in cand if fulldim(f, n + 1, lk1)), length(cand)
end

function step(n, C, L, lk_n, lk_n1; verbose = true)
    truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_n1)])

    # ---------- FIX-A: fixpoint on shadows ----------
    seeds = Set(C); rounds = 0; ncandA = 0
    while true
        rounds += 1
        pres, nc = present_from(seeds, n, L, lk_n1)
        ncandA += nc
        newseeds = union(seeds, Set(shadow(f, n) for f in pres))
        newseeds == seeds && break
        seeds = newseeds
        rounds > n + 5 && break
    end
    genA = Set(f for f in present_from(seeds, n, L, lk_n1)[1])

    # ---------- FIX-B: admissible monomer/dimer closure of C ----------
    seedsB = Set(C)
    for h in C
        D = [j for j in 1:n if h[j] != j]
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, j) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[j] = j)
            end
            push!(seedsB, g)
            # dimer-completions of the monomer-replaced config: for rows that are
            # monomers in g, allow any dimer choice that keeps g admissible
            M = [j for j in 1:n if g[j] == j]
            for j in M
                for o in row_options(n)[j]
                    o == j && continue
                    h2 = copy(g); h2[j] = o
                    admissible(h2, n) && push!(seedsB, h2)
                end
            end
        end
    end
    genB, ncandB = present_from(seedsB, n, L, lk_n1)

    if verbose
        println("n = $n -> $(n+1):  |C| = $(length(C)),  truth = $(length(truth))")
        println("   FIX-A: rounds = $rounds, |seeds| = $(length(seeds)), candidates = $ncandA," *
                " generated = $(length(genA)),  MISSES = $(length(setdiff(truth, genA)))")
        println("   FIX-B: |seeds| = $(length(seedsB)), candidates = $ncandB," *
                " generated = $(length(genB)),  MISSES = $(length(setdiff(truth, genB)))")
        flush(stdout)
    end
    return genA, genB, truth
end

println("="^78)
for seed in [11, 22, 99]
    Random.seed!(seed)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    # base level 2
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("### seed $seed   |C_2| = $(length(C))")
    for n in 2:NMAX-1
        genA, genB, truth = step(n, C, Lf, lk_level(n), lk_level(n + 1))
        println("      A == truth: $(genA == truth)    B == truth: $(genB == truth)")
        C = truth
    end
end
