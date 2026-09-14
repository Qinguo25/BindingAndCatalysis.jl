# Before flipping the K convention in theoryDev, verify that the flip is a pure relabeling:
#   association convention  L = ln K_a     ->  dimer row condition  u_j + L_ij >= 0
#   dissociation convention L = -ln K_d    ->  dimer row condition  u_j - L_ij >= 0
#
# The cycle weights are linear in L with integer coefficients, so flipping the convention
# flips the sign of every cycle weight, i.e. "all cycles < 0" becomes "all cycles > 0"
# unless the graph's edge weights are also re-derived.  The claim to test: with the
# edge weights re-derived in the new convention (all ± signs flipped), the set of
# full-dimensional configurations is IDENTICAL, and so are all the theorem counts.
#
# Run:  ./run_julia.sh check_convention_flip.jl

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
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
target_of(f, i, n) = (f[i] == i ? 0 : (e = le(n)[f[i]-n]; e[1] == i ? e[2] : e[1]))

# ---- convention A (association, as in criterion.jl): weights as in build_D ----
# ---- convention D (dissociation): every L replaced by -L, i.e. weights negated ----
function build_D_conv(f, n, L; dissociation::Bool)
    s = dissociation ? -1.0 : 1.0
    Ls = s .* L
    el = le(n)
    pos(a, b) = findfirst(e -> e == (min(a, b), max(a, b)), el)
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                push!(edges, (j, 0, Ls[pos(i, j)]))
            end
        else
            e = el[f[i]-n]; j = e[1] == i ? e[2] : e[1]
            push!(edges, (0, j, -Ls[pos(i, j)]))
            for k in 1:n
                (k == i || k == j) && continue
                push!(edges, (k, j, Ls[pos(i, k)] - Ls[pos(i, j)]))
            end
        end
    end
    edges
end
function has_bad(edges, n)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax; adj[a+1][b] = w; end
    bad = false; visited = falses(n + 1)
    function dfs(v, start, total, len)
        bad && return
        if len > 0 && v == start
            total >= -1e-9 && (bad = true); return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u2, w) in adj[v+1]
            dfs(u2, start, total + w, len + 1); bad && return
        end
        visited[v+1] = false
    end
    for s in 0:n
        bad && break; dfs(s, s, 0.0, 0)
    end
    bad
end
function is_forest(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        t = target_of(f, i, n); t != 0 && (succ[i] = t)
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            k !== nothing && (length(seen[k:end]) == 2 || return false; break)
            push!(seen, v); v = succ[v]
        end
    end
    true
end

function main()
    NMAX = 5
    for seed in (11, 22)
        Random.seed!(seed)
        full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        for n in 2:4
            L = zeros(n, n)
            for i in 1:n, j in 1:n
                i == j && continue
                L[i, j] = lk[epf((min(i, j), max(i, j)))]
            end
            Lvec = [L[i, j] for (i, j) in le(n)]
            cfgA = Set{Vector{Int}}()
            cfgD = Set{Vector{Int}}()
            for f in all_configs(n)
                has_bad(build_D_conv(f, n, Lvec; dissociation = false), n) || push!(cfgA, f)
                has_bad(build_D_conv(f, n, Lvec; dissociation = true), n) || push!(cfgD, f)
            end
            println("seed $seed n=$n :  convention A full-dim = ", length(cfgA),
                    "   convention D full-dim = ", length(cfgD),
                    "   identical sets = ", cfgA == cfgD)
            flush(stdout)
        end
    end
end
main()
