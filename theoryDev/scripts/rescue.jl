# Why does the rescue h0 exist? Test the natural candidate:
#
#   h* := the union-closure of h under admissible dimer addition
#         (add every dimer choice that keeps admissibility, to a fixed point)
#
# If h* is always full-dimensional whenever h is the projection of a present
# config, the seed lemma follows with an explicit constructive h0 = h*.
#
# Run:  ./run_julia.sh rescue.jl [NMAX]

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
function proj(f, n)
    h = zeros(Int, n)
    for i in 1:n
        c = f[i]
        if c == col_of(n + 1, i, n + 1) || c == i
            h[i] = i
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            h[i] = col_of(n, i, j)
        end
    end
    return h
end

# add dimers greedily to a fixed point, keeping admissibility; the order of
# additions can matter, so we use the greedy "add if admissible" sweep repeated
# until no change, and also try a randomized variant.
function union_closure(h, n, opts; shuffle_seed = 0)
    g = copy(h)
    improved = true
    trials = 0
    while improved && trials < 200
        improved = false; trials += 1
        for i in 1:n
            g[i] == i || continue
            for o in opts[i]
                o == i && continue
                g2 = copy(g); g2[i] = o
                if admissible(g2, n)
                    g = g2; improved = true; break
                end
            end
        end
    end
    return g
end

function analyse(n, lk_full; show = 4)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    opts = row_options(n)
    bad = 0; examples = Vector{Any}()
    for f in P
        h = proj(f, n)
        h in C && continue
        hstar = union_closure(h, n, opts)
        if !(hstar in C)
            bad += 1
            length(examples) < show && push!(examples, (f, h, hstar))
        end
    end
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))")
    println("   union-closure h* not in C_n : $bad   (of the projections not already in C_n)")
    for (f, h, hs) in examples
        println("      f=$f  proj=$h  h*=$hs")
    end
    return bad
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
println("\nTOTAL union-closure failures: $tot")
