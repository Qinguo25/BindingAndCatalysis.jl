# The algorithm seeded from the combinatorial closure instead of H_n.
#
# closure.jl (after fixing an OP1 bug that made it a no-op) shows, over 6 seeds and
# n <= 5, that the closure S* of C_n under two purely combinatorial operations
#
#   OP1  monomerise any subset of a config's DIMER rows;
#   OP2  for a prefix R of a config's monomer rows (by L(*,nu) descending),
#        monomerise the saturation sat_g(R) = lfp of R |-> R u {i : target_g(i) in R}
#
# contains EVERY true shadow (0 misses in 18 level-checks). Its size is much smaller
# than the admissible-superset family H_n:
#
#   n = 5:   |C_n| = 228,  |S*| = 877,  |impl family| = 2 132,  |H*| = 2 451
#
# So seeding the closed induction from S* would replace the "search over admissible
# configurations" with a combinatorial closure of C_n. This script runs the actual
# induction with seeds = S* and checks it still reproduces the complex exactly
# against brute force.
#
# Run:  ./run_julia.sh closure_pipeline.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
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
function saturate(g, n, S)
    R = Set(S)
    changed = true
    while changed
        changed = false
        for i in 1:n
            i in R && continue
            t = target_of(g, i, n)
            if t != 0 && t in R
                push!(R, i); changed = true
            end
        end
    end
    return R
end
function closure_family(C, n, L)
    S = Set{Vector{Int}}()
    for h0 in C
        D = dimer_rows(h0, n)
        for m in 0:(2^length(D)-1)
            g = copy(h0)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    while true
        add = Set{Vector{Int}}()
        for g in S
            M = sort([i for i in 1:n if g[i] == i], by = i -> -L(i, n + 1))
            for k in 1:length(M)
                R = saturate(g, n, M[1:k])
                g2 = copy(g)
                for i in R
                    g2[i] = i
                end
                admissible(g2, n) && push!(add, g2)
            end
        end
        before = length(S)
        union!(S, add)
        length(S) == before && break
    end
    return S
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

function main()
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("seed $SEED: n=2 |C| = $(length(C))")
    for n in 2:NMAX-1
        S = closure_family(collect(C), n, Lf)
        cand = Set{Vector{Int}}()
        nc = 0
        for g in S, f in rule_candidates(g, n, Lf)
            nc += 1
            push!(cand, f)
        end
        gen = Set{Vector{Int}}()
        for f in cand
            fulldim(f, n + 1, lk_level(n + 1)) && push!(gen, f)
        end
        vstr = ""
        if n + 1 <= min(NMAX, 8)
            truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
            vstr = "  brute = $(length(truth))  MATCH = $(gen == truth)"
        end
        println("n=$n -> $(n+1):  |C| = $(length(C)),  |closure| = $(length(S))," *
                "  candidates = $nc,  generated = $(length(gen))" * vstr)
        flush(stdout)
        C = gen
    end
end
main()
