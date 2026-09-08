include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(77)

n5 = 5
n4 = 4
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
row5 = Vector{Vector{Int}}()
for i in 1:n5
    opts = [i]
    for (pos, e) in enumerate(e5)
        i in e && push!(opts, n5 + pos)
    end
    push!(row5, opts)
end
configs5 = [[f1,f2,f3,f4,f5] for f1 in row5[1], f2 in row5[2], f3 in row5[3], f4 in row5[4], f5 in row5[5]]
lk5 = Float64.([(k-1) + rand() for k in 1:10])
lk4sub = [lk5[1], lk5[2], lk5[3], lk5[5], lk5[6], lk5[8]]
pres5 = [f for f in configs5 if fulldim(f, n5, lk5)]
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]
pres4 = [f for f in configs4 if fulldim(f, n4, lk4sub)]

s5to4 = Dict{Int,Int}()
for (p5, e) in enumerate(e5)
    e in e4 || continue
    s5to4[5 + p5] = 4 + findfirst(x -> x == e, e4)
end
function shadow54(f)
    g = Int[]
    for i in 1:4
        c = f[i]
        if c == i || c in (9, 12, 14, 15)
            push!(g, i)
        else
            push!(g, s5to4[c])
        end
    end
    return g
end

fibers = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in pres5
    g = shadow54(f)
    push!(get!(fibers, g, Vector{Vector{Int}}()), f)
end
extras = sort([g for g in keys(fibers) if !(g in pres4)], by=x->join(x,","))
println("extra shadows: ", length(extras))

# edge-provenance difference graph for an n=4 perm g (edges tagged by contributing row)
function tagged_edges(g, lk)
    el = [(i, j) for i in 1:4 for j in (i+1):4]
    edges = Tuple{Int,Int,Float64,Int}[]   # (from, to, weight, row)
    for i in 1:4
        if g[i] == i
            for j in 1:4
                j == i && continue
                pos = findfirst(e -> e == (min(i,j), max(i,j)), el)
                push!(edges, (j, 0, lk[pos], i))
            end
        else
            e = el[g[i] - 4]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i,j), max(i,j)), el)
            push!(edges, (0, j, -lk[pos_ij], i))
            for k in 1:4
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i,k), max(i,k)), el)
                push!(edges, (k, j, lk[pos_ik] - lk[pos_ij], i))
            end
        end
    end
    return edges
end

# cycles with their row-tags; check: every cycle with weight >= 0 uses an edge of a row in S
function repairable_check(g, lk, S)
    edges = tagged_edges(g, lk)
    adj = [Vector{Tuple{Int,Float64,Int}}() for _ in 1:5]   # to, weight, row
    for (a, b, w, r) in edges
        push!(adj[a+1], (b, w, r))
    end
    ok = true
    visited = falses(5)
    function dfs(v, start, total, rows::Dict{Int,Int}, len)
        if len > 0 && v == start
            if total >= -1e-9
                badrows = Set(k for (k, c) in rows if c > 0)
                if isempty(intersect(badrows, S))
                    ok = false
                    return
                end
            end
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w, r) in adj[v+1]
            rows[r] = get(rows, r, 0) + 1
            dfs(u, start, total + w, rows, len + 1)
            rows[r] -= 1
            ok || return
        end
        visited[v+1] = false
    end
    for s in 0:4
        dfs(s, s, 0.0, Dict{Int,Int}(), 0)
        ok || break
    end
    return ok
end

viol = 0
for g in extras
    # union of redirect sets across the fiber of g
    S = Set{Int}()
    for f in fibers[g]
        R = [j for j in 1:4 if f[j] == 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5)]
        union!(S, R)
    end
    if !repairable_check(g, lk4sub, S)
        global viol += 1
        println("  !! not repairable by S=", S, " : g=", g, "  fiber=", fibers[g])
    end
end
println("repairability violations: ", viol, " / ", length(extras))
