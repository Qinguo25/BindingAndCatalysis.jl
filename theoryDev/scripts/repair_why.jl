# Diagnostic: for repairable perms, find the complex h and redirect set R that
# actually produce them. No hypothesis -- this reads the answer off the data.
#
# Run:  ./run_julia.sh repair_why.jl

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
dimer_rows(h, n) = [j for j in 1:n if h[j] != j]
htarget(h, i, n) = h[i] == i ? 0 : (e = edge_of_col(n, h[i]); e[1] == i ? e[2] : e[1])

Random.seed!(11)
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
epf(e) = findfirst(x -> x == e, full_edges)
L(i, j) = lk_full[epf((min(i, j), max(i, j)))]
lk_level(m) = [lk_full[epf(e)] for e in le(m)]

n = 4
complex_n = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
present_n1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
shadows_true = Set(shadow(f, n) for f in present_n1)
repairable = sort(collect(setdiff(shadows_true, complex_n)))
println("n = $n:  |C| = $(length(complex_n)),  repairable = $(length(repairable))")
println("monomer order by L(*,5): ", sort(1:n, by = j -> -L(j, n + 1)))
println()

# For each repairable g, find all present extensions f with shadow(f) == g, and
# report the extension's structure expressed via a complex h:
#   h := the "dimer-completion" of g, i.e. rows j with f(j) = D_{j,nu} are given
#        some dimer choice in h; we report the h that f actually refines.
for g in repairable
    fs = [f for f in present_n1 if shadow(f, n) == g]
    println("g = ", g, "   dimer rows = ", dimer_rows(g, n), "   #extensions = ", length(fs))
    for f in fs[1:min(3, length(fs))]
        R = sort([j for j in 1:n if f[j] == col_of(n + 1, j, n + 1)])
        c = f[n + 1]
        gh = c == n + 1 ? 0 : (e = edge_of_col(n + 1, c); e[1] == n + 1 ? e[2] : e[1])
        # reconstruct the h that f refines: rows outside R keep their choice
        # (mapped down to level n); rows in R must pick something -> we list the
        # possible h completions that are in C_n
        base = copy(g)
        for j in 1:n
            (j in R) && continue
            # f[j] as a level-n choice equals g[j]
            base[j] = g[j]
        end
        hcands = Vector{Vector{Int}}()
        for j in R
            # h[j] must be a dimer choice (any partner) or monomer, and the
            # resulting perm must be in C_n
            for o in row_options(n)[j]
                h = copy(base)
                h[j] = o
                (h in complex_n) && push!(hcands, h)
            end
        end
        println("    ext: R=$(R) ghost=$(gh)   h-completions in C_n: $(length(hcands))")
        for h in unique(hcands)[1:min(3, length(unique(hcands)))]
            # is R saturated w.r.t. h? is R a prefix of h's monomer rows?
            M = sort([j for j in 1:n if h[j] == j], by = j -> -L(j, n + 1))
            pref = length(R) <= length(M) && Set(R) == Set(M[1:length(R)])
            sat_ok = true
            for i in 1:n
                t = htarget(h, i, n)
                if t != 0 && t in Set(R) && !(i in Set(R))
                    sat_ok = false
                end
            end
            println("        h=$h  M(ordered)=$M  R is prefix: $pref   R saturated: $sat_ok")
        end
    end
end
