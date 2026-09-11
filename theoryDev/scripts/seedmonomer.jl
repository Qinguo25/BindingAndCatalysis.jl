# Two things: (a) the monomer-closure claim at a larger level, (b) the natural
# proof attempt for (SEED-monomer).
#
# (SEED-monomer): every shadow of a present (n+1)-config is a monomer-replacement of
# some h0 in C_n, i.e.  dimers(h0) subseteq dimers(shadow).
#
# Natural proof attempt.  Given a present f with shadow g, construct h0 by adding to g
# the BASE dimers of f on the rows where g is a monomer:
#
#     h0_i := f_i    if f_i is a base dimer (and g_i = i)
#     h0_i := g_i    otherwise
#
# This h0 has dimers(h0) subseteq dimers(g) by construction, so it would settle
# (SEED-monomer) if h0 were in C_n.  rescuestruct/seed_lemma showed the *identity*
# choice h0 = g fails; this variant is different (it adds dimers on g's monomer rows
# using f's own choices).  Test it.
#
# Run:  ./run_julia.sh seedmonomer.jl [NMAX]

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
# the candidate h0: g plus f's BASE dimers on g's monomer rows
function candidate_h0(f, g, n)
    h = copy(g)
    for i in 1:n
        g[i] == i || continue                      # only rows where g is a monomer
        c = f[i]
        (c == i || c == col_of(n + 1, i, n + 1)) && continue   # f also monomer/redirect
        e = edge_of_col(n + 1, c)
        j = e[1] == i ? e[2] : e[1]
        h[i] = col_of(n, i, j)                     # f's base dimer
    end
    return h
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    ntot = 0; ncand_in_C = 0; ncand_adm_only = 0; nfail = 0; nalready = 0
    for f in P1
        ntot += 1
        g = shadow(f, n)
        g in C && (nalready += 1; continue)
        h = candidate_h0(f, g, n)
        if h in C
            ncand_in_C += 1
        elseif admissible(h, n)
            ncand_adm_only += 1
        else
            nfail += 1
        end
        # (SEED-monomer) itself: some container in C_n at all?
        any(h0 -> issubset(dset(h0, n), dset(g, n)), C) || println("      (SEED) FAILS for g=$g")
    end
    println("n = $n -> $(n+1):  present = $ntot,  shadow already in C = $nalready")
    println("      candidate h0 IN C_n            : $ncand_in_C")
    println("      candidate h0 admissible but thin: $ncand_adm_only")
    println("      candidate h0 NOT admissible     : $nfail")
    return ntot - nalready - ncand_in_C
end

tot = 0
for seed in [11, 22, 33, 99]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL thin/failing candidates: $tot")
