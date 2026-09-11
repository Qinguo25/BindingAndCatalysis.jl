# SUPERSEDED (round 9): OP2 (saturation) turns out to be unnecessary. monomer_seeds.jl
# shows the MONOMER-CLOSURE of C_n alone (OP1 only) contains every true shadow
# (0 misses, 6 seeds, n<=5) and that the induction seeded from it is exact at every
# level. Keep this script as the record of the intermediate formulation.
# RESULT (round 8): the closure S* of C_n under OP1 (monomerise DIMER rows) and
# OP2 (saturate a prefix of the monomer rows) contains every true shadow (0 misses,
# 18 level-checks, 6 seeds), with |S*| = 877 vs 2132 for the admissible family at
# n = 5. See closure_pipeline.jl for the induction run on S* and
# notes/recurrence_v2.md section 5.6.
# A closure-derived seed family (using Theorem K structurally).
#
# Theorem K says every true shadow is admissible. That constrains what the algorithm's
# own generation produces: when a rule candidate of a seed g redirects a prefix R to
# nu, its shadow is obtained from g by monomerising R and then CASCADING -- every row
# whose g-target lies in R must also become a monomer (that is the "saturation" of
# repair_saturate.jl, now justified rather than guessed).
#
# So instead of enumerating all admissible supersets of C_n, the shadows produced at
# level n+1 lie in the closure of C_n under two operations:
#
#   OP1 (monomer-replacement): turn any subset of a config's rows into monomers;
#   OP2 (saturation):          for a config g and a prefix R of its monomer rows
#                              (by L(*,nu) descending), monomerise sat_g(R), where
#                              sat_g is the least fixed point of
#                              R |-> R u { i : target_g(i) in R }.
#
# Hypothesis: the closure S* of C_n under OP1 and OP2 contains every true shadow.
# If so, the seed family is generated combinatorially from C_n alone -- no search over
# admissible configurations -- and |S*| can be compared with |H_n| (which is 2 132 at
# n = 5 with |C_n| = 228).
#
# Run:  ./run_julia.sh closure.jl [NMAX]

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
# saturation: R |-> R u {i : target_g(i) in R}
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

# closure of C under OP1 and OP2
function closure_family(C, n, L)
    S = Set{Vector{Int}}()
    for h0 in C
        # OP1: turn any subset of the DIMER rows into monomers.
        # BUG FIX (round 8): this loop originally iterated over the MONOMER rows and
        # set g[i] = i, which is a no-op -- so the "closure" equalled C_n and the
        # "true shadows outside the closure" count was meaningless. See the note in
        # notes/recurrence_v2.md section 5.6.
        D = [i for i in 1:n if h0[i] != i]
        for m in 0:(2^length(D)-1)
            g = copy(h0)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    # OP2 iterated to a fixed point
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
        length(add) == 0 && break
        before = length(S)
        union!(S, add)
        length(S) == before && break
    end
    return S
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    true_shadows = Set(shadow(f, n) for f in P1)
    S = closure_family(C, n, L)
    missing = setdiff(true_shadows, S)
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  true shadows = $(length(true_shadows))," *
            "  |closure| = $(length(S))")
    println("      true shadows NOT in the closure: $(length(missing))")
    return length(missing)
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
println("\nTOTAL true shadows outside the closure: $tot")
