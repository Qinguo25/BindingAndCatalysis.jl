# The new bottleneck: which seeds matter?
#
# The corrected algorithm (closed_pipeline3.jl) seeds the step from
#   H_n = { h admissible : dimers(h) ⊇ dimers(h0) for some h0 in C_n }.
# |H_n| grows ~6-9x per level, and H_n is built by a 2^|dimers| sweep per complex
# perm. This script measures how many seeds are ESSENTIAL (generate at least one
# present configuration) and what distinguishes them, to look for a smaller exact
# family.
#
# Run:  ./run_julia.sh seed_essential.jl [n] [seed]

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
NMAX = N + 1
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

Random.seed!(SEED)
epf(e) = findfirst(x -> x == e, full_edges)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

function build_C(N)
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    for m in 2:N-1
        H = Set{Vector{Int}}()
        for h in C
            D = dimer_rows(h, m)
            for msk in 0:(2^length(D)-1)
                g = copy(h)
                for (t, j) in enumerate(D)
                    (msk >> (t - 1)) & 1 == 1 && (g[j] = j)
                end
                push!(H, g)
                for j in 1:m
                    g[j] == j || continue
                    for o in row_options(m)[j]
                        o == j && continue
                        h2 = copy(g); h2[j] = o
                        admissible(h2, m) && push!(H, h2)
                    end
                end
            end
        end
        gen = Set{Vector{Int}}()
        for g in H, f in rule_candidates(g, m, Lf)
            fulldim(f, m + 1, lk_level(m + 1)) && push!(gen, f)
        end
        C = gen
    end
    return C
end
C = build_C(N)
println("seed $SEED:  |C_$N| = $(length(C))")

# ---- the H_N family and its essential part ----
H = Set{Vector{Int}}()
parent = Dict{Vector{Int},Vector{Int}}()   # seed -> a complex perm it refines
for h in C
    D = dimer_rows(h, N)
    for msk in 0:(2^length(D)-1)
        g = copy(h)
        for (t, j) in enumerate(D)
            (msk >> (t - 1)) & 1 == 1 && (g[j] = j)
        end
        haskey(parent, g) || (parent[g] = h)
        push!(H, g)
        for j in 1:N
            g[j] == j || continue
            for o in row_options(N)[j]
                o == j && continue
                h2 = copy(g); h2[j] = o
                if admissible(h2, N)
                    haskey(parent, h2) || (parent[h2] = h)
                    push!(H, h2)
                end
            end
        end
    end
end
truth = Set([f for f in all_configs(N + 1) if fulldim(f, N + 1, lk_level(N + 1))])
true_shadows = Set(shadow(f, N) for f in truth)
essential = intersect(H, true_shadows)

println("|H_$N| = $(length(H)),  true shadows = $(length(true_shadows))," *
        "  essential seeds = $(length(essential))")
println("   essential seeds NOT in H: $(length(setdiff(true_shadows, H)))")
println("   H seeds that are inert:   $(length(setdiff(H, true_shadows)))")

# structural comparison: essential vs inert
function profile(g, n)
    dr = length(dimer_rows(g, n))
    # number of dimers that form 2-cycles (collisions)
    coll = 0
    for i in dimer_rows(g, n)
        e = edge_of_col(n, g[i])
        j = e[1] == i ? e[2] : e[1]
        (g[j] != j && (e2 = edge_of_col(n, g[j]); (e2[1] == j ? e2[2] : e2[1]) == i)) && (coll += 1)
    end
    return (dr, div(coll, 2))
end
using Statistics
pe = [profile(g, N) for g in essential]
pi = [profile(g, N) for g in setdiff(H, true_shadows)]
println("\n   #dimers distribution (essential): ", Dict(k => count(==(k), first.(pe)) for k in sort(unique(first.(pe)))))
println("   #dimers distribution (inert)    : ", Dict(k => count(==(k), first.(pi)) for k in sort(unique(first.(pi)))))
println("   % inert among all-monomer seeds : ",
        round(100 * count(g -> length(dimer_rows(g, N)) == 0 && !(g in true_shadows),
                          H) / max(count(g -> length(dimer_rows(g, N)) == 0, H), 1), digits=1), "%")

# minimal essential family: seeds that are NOT a superset of another essential seed
ess = collect(essential)
minimal = [g for g in ess if !any(h -> h != g && issubset(Set(dimer_rows(h, N)), Set(dimer_rows(g, N))) &&
                                       length(dimer_rows(h, N)) < length(dimer_rows(g, N)), ess)]
println("\n   essential seeds: $(length(ess));  minimal (no essential dimer-subset): $(length(minimal))")
