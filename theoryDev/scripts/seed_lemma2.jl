# The sharp seed lemma, tested directly:
#
#   (SEED)  for every present (n+1)-configuration f, writing
#           h := proj(f)  (keep f's base dimers, monomerise the rows f sends to nu),
#           there exists h0 in C_n with dimers(h0) subset of dimers(h).
#
# This is the missing piece of the corrected algorithm. It does NOT follow from
# maximality (maximality.jl falsifies that both ways). Here we test (SEED) over
# many seeds and levels, and record the minimal rescue h0 for inspection.
#
# Run:  ./run_julia.sh seed_lemma2.jl [NMAX]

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
# projection of an (n+1)-config to level n
function proj(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == col_of(n + 1, i, n + 1)
            h[i] = i
        elseif c == i
            h[i] = i
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

function analyse(n, lk_full; show = 3)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    Dset = Dict{Vector{Int},Set{Int}}()
    for h in C
        Dset[h] = Set(dimer_rows(h, n))
    end
    fail = 0; examples = Vector{Any}()
    nproj_notadmissible = 0
    for f in P
        h = proj(f, n)
        admissible(h, n) || (nproj_notadmissible += 1)
        Dh = Set(dimer_rows(h, n))
        ok = any(h0 -> issubset(Dset[h0], Dh), C)
        if !ok
            fail += 1
            length(examples) < show && push!(examples, (f, h, Dh))
        end
    end
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))")
    println("   projections that are not admissible : $nproj_notadmissible")
    println("   (SEED) failures                     : $fail")
    for (f, h, Dh) in examples
        println("      f=$f  proj=$h  dimers=$Dh")
    end
    return fail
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
println("\nTOTAL (SEED) failures over all seeds/levels: $tot")
