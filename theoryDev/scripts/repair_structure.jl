# Structure of repairable mask families, with witnesses.
#
# Follow-up to repair_census.jl: recover, for each repairable n-perm g, the
# extension choices (redirect set R, ghost choice c, and the ghost row's own
# choice) that make it present at n+1, and look for the actual pattern.
#
# Run:  ./run_julia.sh repair_structure.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(20260911)

NMAX = 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
epf(e) = findfirst(x -> x == e, full_edges)
lk_level(n) = [lk_full[epf(e)] for e in [(i, j) for i in 1:n for j in (i + 1):n]]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]
L(i, j) = lk_full[epf((min(i, j), max(i, j)))]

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

# (R, ghost, ghostrow_is_dimer) of an extension f relative to its shadow
function signature(f, n)
    R = Int[]
    for j in 1:n
        f[j] == col_of(n + 1, j, n + 1) && push!(R, j)
    end
    c = f[n + 1]
    ghost = c == n + 1 ? 0 : (e = edge_of_col(n + 1, c); e[1] == n + 1 ? e[2] : e[1])
    gb = ghost == 0 ? false : (f[ghost] != ghost)
    return (sort(R), ghost, gb)
end

dimer_rows(h, n) = [j for j in 1:n if h[j] != j]
function masked(h, S, n)
    g = copy(h)
    for j in S
        g[j] = j
    end
    return g
end

# build the (n+1)-perm that is "g with rows in S redirected to D_{j,n+1},
# ghost choice c"
function extend_from(h, n, S, ghost, ghostrow_dimer)
    f = zeros(Int, n + 1)
    Sset = Set(S)
    for j in 1:n
        if j in Sset
            f[j] = col_of(n + 1, j, n + 1)
        elseif h[j] == j
            f[j] = j
        else
            e = edge_of_col(n, h[j])
            k = e[1] == j ? e[2] : e[1]
            f[j] = col_of(n + 1, j, k)
        end
    end
    if ghost == 0
        f[n + 1] = n + 1
    else
        f[n + 1] = col_of(n + 1, ghost, n + 1)
        if !ghostrow_dimer                       # row `ghost` keeps its own choice
            f[ghost] = h[ghost]
        else                                     # row `ghost` is now a dimer row
            m = nothing
            for k in 1:n
                k == ghost && continue
                m = k
                break
            end
            f[ghost] = col_of(n + 1, ghost, m)
        end
    end
    return f
end

n = 4
println("="^78); println("n = $n -> $(n+1)"); println("="^78)
complex_n = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
cset = Set(complex_n)
witnesses = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in present_n1
    push!(get!(witnesses, shadow(f, n), Vector{Int}[]), f)
end
repairable = sort([g for g in keys(witnesses) if !(g in cset)])
println("|complex| = $(length(complex_n)), present = $(length(present_n1)), repairable = $(length(repairable))")

ord = sort(1:n, by = j -> -L(j, n + 1))
println("\nnew-node order (strongest first): ", ord,
        "   L(j,$(n+1)) = ", [round(L(j, n + 1), digits=3) for j in ord])
println()

# ---- For each complex perm h, list the true repairable masks and the false ones ----
println("Per-h mask truth table (h -> masks that are repairable):")
for h in sort(complex_n, by = h -> (count(x -> x != 0, [h[j] != j for j in 1:n]),
                                    length(dimer_rows(h, n)), h))
    D = dimer_rows(h, n)
    isempty(D) && continue
    goodbad = Vector{Tuple{Vector{Int},Bool}}()
    for m in 0:(2^length(D) - 1)
        S = [D[t] for t in 1:length(D) if (m >> (t - 1)) & 1 == 1]
        isempty(S) && continue
        push!(goodbad, (S, masked(h, S, n) in repairable))
    end
    any(b -> b[2], goodbad) || continue
    println("  h=", h, "  D=", D)
    for (S, ok) in goodbad
        println("      S=", S, "  ->  ", ok ? "REPAIRABLE" : "no")
    end
end

println("\nWitness signature overview (first 15 repairable):")
for (cnt, g) in enumerate(repairable)
    cnt > 15 && break
    D = dimer_rows(g, n)
    sigs = unique(signature(f, n) for f in witnesses[g])
    println("  g=", g, " D=", D, "  #wit=", length(witnesses[g]),
            "  sigs=", sigs)
end
