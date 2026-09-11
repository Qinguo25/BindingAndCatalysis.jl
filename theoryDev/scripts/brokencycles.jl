# A potential proof handle: must every nonneg cycle of D_g use a broken edge?
#
# broken(f,g) (section 5.2) = nodes where a max-weight base edge of D_g is absent
# from D_f. Section 5.2 verified bad2(g) subseteq broken(f,g). The generalisation that
# would matter for a proof is:
#
#   (BR)  every cycle of D_g with total weight >= 0 contains at least one edge that is
#         absent from D_f.
#
# If (BR) holds, then g's thinness is always "caused" by f's redirects: repairing
# exactly the broken edges would make all cycles negative. That is the natural route
# to (SEED-monomer), and it is testable.
#
# Run:  ./run_julia.sh brokencycles.jl [NMAX]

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
wmax_of(es) = begin
    d = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in es
        d[(a, b)] = max(get(d, (a, b), -Inf), w)
    end
    d
end
# enumerate simple cycles of D_g with weights, returning (node sequence, weight, edges)
function cycles_of(g, n, lk)
    edges = build_D(g, n, lk)
    wmax = wmax_of(edges)
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    out = Vector{Any}()
    visited = falses(n + 1); path = Int[]
    function dfs(v, start, total)
        if length(path) > 1 && v == start
            push!(out, (copy(path), total))
            return
        end
        visited[v+1] && return
        visited[v+1] = true; push!(path, v)
        for (u, w) in adj[v+1]
            dfs(u, start, total + w)
        end
        pop!(path); visited[v+1] = false
    end
    for s in 0:n
        dfs(s, s, 0.0)
    end
    return out, wmax
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]

    ntot = 0; nbadcycle = 0; nbadcycle_nobroken = 0; nexamples = 0
    for f in P1
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        wf = wmax_of([(a, b, w) for (a, b, w) in build_D(f, n + 1, lk_level(n + 1)) if a <= n && b <= n])
        cyc, wg = cycles_of(g, n, lk_level(n))
        for (path, tot) in cyc
            tot >= -1e-9 || continue
            nbadcycle += 1
            # does the cycle use an edge absent from D_f (or present at a different weight)?
            usesbroken = false
            for k in 1:length(path)
                a = path[k]; b = path[k % length(path) + 1]
                if !haskey(wf, (a, b)) || abs(wf[(a, b)] - wg[(a, b)]) > 1e-12
                    usesbroken = true; break
                end
            end
            if !usesbroken
                nbadcycle_nobroken += 1
                nexamples < 3 && (nexamples += 1;
                    println("      COUNTEREXAMPLE: g=$g cycle=$(join(path,"->"))->$(path[1])" *
                            "  weight=$(round(tot, digits=4))  (no broken edge)"))
            end
        end
    end
    println("n = $n -> $(n+1):  thin = $ntot,  nonneg cycles = $nbadcycle," *
            "  of which NOT using a broken edge = $nbadcycle_nobroken")
    return nbadcycle_nobroken
end

tot = 0
for seed in [11, 22, 33]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 4)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL nonneg cycles with no broken edge: $tot")
