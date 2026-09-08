include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(13)

n4 = 4
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]

function wall_forms(n::Int, row_opts)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    r = length(edge_list)
    forms = Set{Vector{Int}}()
    function rec(i::Int, acc::Vector{Int})
        if i > n
            f = copy(acc)
            edges = Tuple{Int,Int,Vector{Int}}[]
            z = zeros(Int, r)
            for ii in 1:n
                if f[ii] == ii
                    for j in 1:n
                        j == ii && continue
                        pos = findfirst(e -> e == (min(ii,j), max(ii,j)), edge_list)
                        c = copy(z); c[pos] = 1
                        push!(edges, (j, 0, c))
                    end
                else
                    e = edge_list[f[ii] - n]
                    j = e[1] == ii ? e[2] : e[1]
                    pos_ij = findfirst(ed -> ed == (min(ii,j), max(ii,j)), edge_list)
                    c0 = copy(z); c0[pos_ij] = -1
                    push!(edges, (0, j, c0))
                    for k in 1:n
                        (k == ii || k == j) && continue
                        pos_ik = findfirst(ed -> ed == (min(ii,k), max(ii,k)), edge_list)
                        c = copy(z); c[pos_ik] = 1; c[pos_ij] -= 1
                        push!(edges, (k, j, c))
                    end
                end
            end
            adj = [Vector{Tuple{Int,Vector{Int}}}() for _ in 1:(n+1)]
            for (a, b, w) in edges
                push!(adj[a+1], (b, w))
            end
            visited = falses(n + 1)
            function dfs(v::Int, start::Int, total::Vector{Int}, len::Int)
                if len > 0 && v == start
                    all(==(0), total) || push!(forms, total)
                    return
                end
                visited[v+1] && return
                visited[v+1] = true
                for (u, w) in adj[v+1]
                    dfs(u, start, total + w, len + 1)
                end
                visited[v+1] = false
            end
            for s in 0:n
                dfs(s, s, copy(z), 0)
            end
            return
        end
        for o in row_opts[i]
            push!(acc, o)
            rec(i + 1, acc)
            pop!(acc)
        end
    end
    rec(1, Int[])
    return forms
end

forms = sort(collect(wall_forms(n4, row4)), by = x -> join(x, ","))
F = hcat([Vector{Float64}(f) for f in forms]...)'   # 108 x 6
m = size(F, 1)

crit = Dict{Vector{Int},Int}()          # wall form -> number of crossings changing count
flippers = Dict{Vector{Int},Tuple{Vector{Vector{Int}},Vector{Vector{Int}}}}()
for t in 1:25
    lk = rand(6) .* 10 .+ rand(6) .* 0.01
    c0 = count(f -> fulldim(f, n4, lk), configs4)
    p0 = Set([f for f in configs4 if fulldim(f, n4, lk)])
    for i in 1:m
        frm = F[i,:]
        proj = dot(frm, lk) / dot(frm, frm)
        lk2 = lk - (2 * proj + 0.05) .* frm     # cross wall i
        c1 = count(f -> fulldim(f, n4, lk2), configs4)
        if c1 != c0
            crit[Vector{Int}(frm)] = get(crit, Vector{Int}(frm), 0) + 1
            p1 = Set([f for f in configs4 if fulldim(f, n4, lk2)])
            flippers[Vector{Int}(frm)] = (collect(setdiff(p1, p0)), collect(setdiff(p0, p1)))
        end
    end
end
println("walls that change the count:")
for (fm, cnt) in sort(collect(crit), by = x -> -x[2])
    println("  ", fm, "  (crossings: ", cnt, ")  flippers: ", flippers[fm])
end
println("distinct critical walls: ", length(crit))
