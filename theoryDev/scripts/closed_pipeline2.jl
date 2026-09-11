# SUPERSEDED (kept as a record). Seeds = monomer-closure of complex(n).
#
# WARNING: the "out-of-seed shadows = 0" column this script prints is NOT a
# theorem -- the monomer-closure of complex(n) does not always contain the true
# shadow set (see counterexample.jl and notes/recurrence_v2.md section 4). It
# happened to hold for the seed used here (99). The corrected algorithm is
# closed_pipeline3.jl.
#
# The rule mechanism is: for a seed perm g, enumerate prefix redirect sets R over
# g's monomer rows x ghost choices, form the extension, keep it if present. The
# shadow of such an extension is (g with R monomerised) together with the forced
# deltas from the ghost choice.
#
# The seed set must contain every shadow of a present (n+1)-perm. Two facts
# motivate using the MONOMER-CLOSURE of complex(n) as the seed set:
#
#   - a repairable shadow differs from a complex perm by monomerising rows;
#   - monomerising a DIMER row of h (not only a monomer row) is needed, which is
#     why prefix-only seed families failed (repair_prefix.jl / repair_saturate.jl).
#
# Scheme (one level):
#   seeds := C_n  u  { h with any subset of its rows monomerised : h in C_n }
#   cands := U_{g in seeds} rule_candidates(g)
#   present := cands ∩ {present};   C_{n+1} := present filtered to shadows in seeds
#   new_seeds := shadows(present) \ seeds  (iterate to fixpoint)
#
# Run:  ./run_julia.sh closed_pipeline2.jl [NMAX]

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

# monomer-closure: replace any subset of rows of h by the monomer row
function monomer_closure(h, n)
    out = Vector{Vector{Int}}()
    D = [j for j in 1:n if h[j] != j]
    for m in 0:(2^length(D)-1)
        g = copy(h)
        for (t, j) in enumerate(D)
            (m >> (t - 1)) & 1 == 1 && (g[j] = j)
        end
        push!(out, g)
    end
    return out
end

function generate_level(seeds, n, L, lk_level_n1)
    cand = Set{Vector{Int}}()
    nseedcand = 0
    for g in seeds
        for f in rule_candidates(g, n, L)
            nseedcand += 1
            push!(cand, f)
        end
    end
    present = Set(f for f in cand if fulldim(f, n + 1, lk_level_n1))
    return present, length(cand), nseedcand
end

function closed_levels(NMAX; seed = 99, verbose = true)
    Random.seed!(seed)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]

    C = Set([f for f in all_configs(2) if fulldim(f, 2, lk_level(2))])
    println("n=2: |C| = $(length(C))")
    for n in 2:NMAX-1
        t0 = time()
        # seed set: complex(n) closed under monomer replacement
        seeds = Set{Vector{Int}}()
        for h in C
            for g in monomer_closure(h, n)
                push!(seeds, g)
            end
        end
        t1 = time()
        present, ncand, nsc = generate_level(seeds, n, Lf, lk_level(n + 1))
        t2 = time()
        # every present perm must have its shadow in seeds
        out_of_seed = [f for f in present if !(shadow(f, n) in seeds)]
        # truth
        vstr = ""
        ok = true
        if n + 1 <= min(NMAX, 8)
            truth = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
            ok = present == truth
            vstr = "  brute = $(length(truth))  MATCH = $ok"
        end
        println("n=$n -> $(n+1):  |C| = $(length(C)),  |seeds| = $(length(seeds))," *
                "  candidates = $ncand,  generated = $(length(present))," *
                "  out-of-seed shadows = $(length(out_of_seed))" * vstr *
                "   [seed $(round(t1-t0, digits=2))s, gen $(round(t2-t1, digits=2))s]")
        isempty(out_of_seed) || println("      example out-of-seed: ", first(out_of_seed),
                                        " shadow ", shadow(first(out_of_seed), n))
        flush(stdout)
        C = present
    end
    return C
end

closed_levels(NMAX)
