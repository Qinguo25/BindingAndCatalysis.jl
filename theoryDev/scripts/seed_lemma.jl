# The corrected seed lemma: can h be CONSTRUCTED from the witness f?
#
# The corrected algorithm (closed_pipeline3.jl) seeds from
#   H_n = { h admissible : dimers(h) ⊇ dimers(h0) for some h0 in C_n }.
# That every true shadow lies in H_n is verified but unproved. This script tests a
# concrete construction: given a present f with shadow g, build
#     h_i := g_i                      if g_i is a base dimer
#     h_i := D_{i,j}                  if g_i = i and f_i = D_{i,nu} whose BASE
#                                     partner is j != nu  (redirect row)
#     h_i := i                        otherwise
# and ask (a) is h admissible, (b) does dimers(h) contain dimers(g) (trivially
# true by construction), (c) is h full-dimensional, (d) is there SOME h0 in C_n
# with dimers(h0) ⊆ dimers(h)?
#
# Run:  ./run_julia.sh seed_lemma.jl [NMAX]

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
# partner of row i's choice, or 0 for monomer
function target_of(f, i, n)
    f[i] == i && return 0
    e = edge_of_col(n, f[i])
    return e[1] == i ? e[2] : e[1]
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
        t = target_of(f, i, n)
        t != 0 && (succ[i] = t)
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

# constructive h from the witness f at level n+1, projected to level n
function construct_h(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == col_of(n + 1, i, n + 1)                  # f redirects row i to nu
            h[i] = i                                      # fall back to monomer
        elseif c == i                                     # f_i monomer
            h[i] = i
        else                                              # f_i is a base dimer
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

function analyse(n, lk_full, collect_bad = 5)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    nH_notC = 0        # constructed h admissible but not in C_n
    nH_badadm = 0      # constructed h not admissible
    n_no_h0 = 0        # no h0 in C_n with dimers(h0) subset of dimers(h)
    bad = Vector{Any}()
    for f in P
        h = construct_h(f, n)
        admissible(h, n) || (nH_badadm += 1)
        if !(h in C)
            nH_notC += 1
            # existential rescue: is there h0 in C_n with dimers(h0) ⊆ dimers(h)?
            found = any(h0 -> issubset(Set(dimer_rows(h0, n)), Set(dimer_rows(h, n))), C)
            found || (n_no_h0 += 1)
            length(bad) < collect_bad && push!(bad, (f, h, found))
        end
    end
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))")
    println("   constructed h NOT in C_n      : $nH_notC")
    println("   constructed h NOT admissible  : $nH_badadm")
    println("   ... of those, no h0 rescue    : $n_no_h0")
    for (f, h, found) in bad
        println("      f=$f -> h=$h   (admissible=$(admissible(h, n)), rescue=$found)")
    end
    return nH_notC, n_no_h0
end

for seed in [11, 22, 33, 99]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        analyse(n, lk_full)
    end
end
