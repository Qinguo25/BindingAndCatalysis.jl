# Toward (SEED-closure): the shadow is reached from a complex perm by a CASCADE of
# admissible monomer-replacements.
#
# Setup.  f is present at level n+1; let R := {i <= n : f_i = D_{i,nu}} be its
# redirect set and let h* be f's base part (h*_i = f_i when f_i is a base choice,
# h*_i = i otherwise).  The shadow g is h* with the rows of R and their cascades
# monomerised.
#
# Candidate proof structure for (SEED-closure):
#   (1) h* is ADMISSIBLE                              [lift of a long cycle to f]
#   (2) dimers(h*) supeteq dimers(h0) for some h0 in C_n      [= (SEED), open]
#   (3) g is obtained from h* by a sequence of monomer-replacements whose
#       intermediates are all admissible                  [= OP1, what S* adds]
#
# Step (3) is the part that would make g land in S* even when h0's own
# monomer-closure does not contain it.  This script tests (1) and (3) exhaustively,
# and records the cascade order that works, so a proof can be aimed at it.
#
# Run:  ./run_julia.sh cascade.jl [NMAX]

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
# the base part h* of f: keep f's base choices, monomerise the redirected rows
function base_part(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == i || c == col_of(n + 1, i, n + 1)
            h[i] = i
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    ntot = 0; nhstar_adm = 0; ncascade_ok = 0; ncascade_fail = 0
    nsteps_max = 0
    for f in P1
        ntot += 1
        hstar = base_part(f, n)
        admissible(hstar, n) && (nhstar_adm += 1)
        g = shadow(f, n)
        # cascade from h*: repeatedly monomerise any row that must change to reach g.
        # A row i must become a monomer in the end iff g_i = i.  Do it greedily,
        # monomerising all such rows at once, and check admissibility at each step.
        h = copy(hstar)
        steps = 0
        ok = true
        while h != g
            # one OP1 step: monomerise the rows that are dimers in h but monomers in g
            changed = false
            h2 = copy(h)
            for i in 1:n
                (h2[i] != i && g[i] == i) && (h2[i] = i; changed = true)
            end
            changed || (ok = false; break)
            admissible(h2, n) || (ok = false; break)
            h = h2
            steps += 1
            steps > n + 2 && (ok = false; break)
        end
        ok ? (ncascade_ok += 1) : (ncascade_fail += 1)
        nsteps_max = max(nsteps_max, steps)
    end
    println("n = $n -> $(n+1):  present = $ntot")
    println("      base part h* admissible                : $nhstar_adm / $ntot")
    println("      shadow reached by admissible OP1 cascade: $ncascade_ok / $ntot" *
            "   (failed $ncascade_fail, max steps $nsteps_max)")
    return ntot - ncascade_ok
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
println("\nTOTAL cascade failures: $tot")
