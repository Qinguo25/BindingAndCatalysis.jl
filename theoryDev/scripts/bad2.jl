# The rescue rule: does modifying exactly the "2-cycle-offending" rows suffice?
#
# dropped.jl shows that every thin projection g is thin because of a POSITIVE
# 2-cycle 0 <-> j of D_g, where j is the target of one of g's dimer rows. This
# suggests a concrete rescue: attack the offending rows.
#
#   bad2(g) := { i in dimer rows of g : the 2-cycle 0 <-> target(i) has weight >= 0 }
#
# Hypotheses:
#   R1  every thin projection has bad2 nonempty
#   R2  the rescue h0 can always be chosen to differ from g ONLY on bad2 rows
#       (re-point them, or drop them)
#   R3  and conversely, rows outside bad2 are never dropped
#
# If R1-R3 hold, (SEED) reduces to a local statement about 2-cycles -- a much
# smaller target for a proof.
#
# Run:  ./run_julia.sh bad2.jl [NMAX]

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

# positive 2-cycles 0 <-> j of D_g, as a set of node indices j
function pos2(g, n, lk)
    edges = build_D(g, n, lk)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    out = Int[]
    for j in 1:n
        if haskey(wmax, (0, j)) && haskey(wmax, (j, 0))
            (wmax[(0, j)] + wmax[(j, 0)]) >= -1e-9 && push!(out, j)
        end
    end
    return out
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Cdim = [(h0, dset(h0, n)) for h0 in C]

    nthin = 0; r1_fail = 0; r2_fail = 0; r3_fail = 0
    for f in P
        g = shadow(f, n)
        g in C && continue
        nthin += 1
        Dg = dset(g, n)
        bad = Set(j for j in pos2(g, n, lk_level(n)))
        # R1: every thin projection has a positive 2-cycle
        isempty(bad) && (r1_fail += 1)
        cont = [h0 for (h0, D0) in Cdim if issubset(D0, Dg)]
        isempty(cont) && continue
        # R2': is there a container whose disagreement set has all TARGETS in bad2?
        #   (a row may be re-pointed within bad2, or dropped, or added with target bad2)
        tgt(i, h) = target_of(h, i, n)
        ok = any(cont) do h0
            D0 = dset(h0, n)
            changed = symdiff(D0, Dg)
            all(changed) do i
                t = tgt(i, i in D0 ? h0 : g)
                t == 0 || t in bad
            end
        end
        ok || (r2_fail += 1)
        # R3': every dropped row has its g-target in bad2
        dropok = all(cont) do h0
            all(setdiff(Dg, dset(h0, n))) do i
                tgt(i, g) in bad
            end
        end
        dropok || (r3_fail += 1)
    end
    println("n = $n -> $(n+1):  thin projections = $nthin")
    println("   R1 failures (no positive 2-cycle)                    : $r1_fail")
    println("   R2' failures (no container whose changed rows target bad2): $r2_fail")
    println("   R3' failures (a dropped row targeting outside bad2)      : $r3_fail")
    return r1_fail + r2_fail + r3_fail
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
println("\nTOTAL R1+R2+R3 failures: $tot")
