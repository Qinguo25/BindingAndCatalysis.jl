# Is SEED(C_n) = monomer-closure(C_n) really a superset of the true shadow set?
#
# Direct set comparison, no inference: compute the true shadow set of the present
# (n+1)-configurations and the monomer-closure of C_n, and print the difference.
#
# Run:  ./run_julia.sh seed_check.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random

NMAX = 6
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

seed = 99
Random.seed!(seed)
epf(e) = findfirst(x -> x == e, full_edges)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

for n in 3:5
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P = Set([f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))])
    true_shadows = Set(shadow(f, n) for f in P)

    closure = Set{Vector{Int}}()
    for h in C
        for g in all_configs(n)     # all monomer-replacements = all perms agreeing
                                    # with h on rows where h has an old dimer
            ok = true
            for i in 1:n
                if h[i] != i && g[i] != h[i] && g[i] != i
                    ok = false; break
                end
                if h[i] != i && g[i] != i && g[i] != h[i]
                    ok = false; break
                end
            end
            # g must be h with a subset of rows replaced by the monomer
            if ok
                # rows where h is a dimer must either keep the dimer or be monomer
                good = true
                for i in 1:n
                    if h[i] != i
                        (g[i] == h[i] || g[i] == i) || (good = false; break)
                    end
                end
                good && push!(closure, g)
            end
        end
    end

    missing = setdiff(true_shadows, closure)
    println("n = $n -> $(n+1):  |C_n| = $(length(C)),  present = $(length(P))," *
            "  true shadows = $(length(true_shadows)),  closure = $(length(closure))")
    println("   shadows NOT in the monomer-closure: $(length(missing))")
    for g in first(missing, min(5, length(missing)))
        f = first(f for f in P if shadow(f, n) == g)
        println("      g = $g   (witness f = $f)")
    end
    flush(stdout)
end
