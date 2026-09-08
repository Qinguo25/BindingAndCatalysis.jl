include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(99)

n4 = 4
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]

# sample uniform random L (all chambers), collect counts and sign vectors of the
# 108 wall forms (computed symbolically elsewhere; rebuild here quickly)
function wall_forms(n::Int, row_opts)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    r = length(edge_list)
    forms = Set{Vector{Int}}()
    function rec(i::Int, acc::Vector{Int})
        if i > n
            f = copy(acc)
            # symbolic cycle enumeration (multigraph)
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
F = hcat([Vector{Float64}(f) for f in forms]...)'   # m x 6
println("wall forms: ", size(F, 1))

counts = Int[]
signs = Set{Vector{Int}}()
count_by_sign = Dict{Vector{Int},Vector{Int}}()
for t in 1:4000
    lk = rand(6) .* 10 .+ rand(6) .* 0.01     # generic random L
    s = [dot(F[i,:], lk) > 0 ? 1 : -1 for i in 1:size(F,1)]
    push!(signs, s)
    c = count(f -> fulldim(f, n4, lk), configs4)
    push!(counts, c)
    count_by_sign[s] = get(count_by_sign, s, Int[]) 
    push!(count_by_sign[s], c)
end
println("distinct count values: ", sort(collect(Set(counts))))
println("count histogram: ", sort(collect(countmap(counts))))
println("distinct sign vectors: ", length(signs))

# find sign vectors with mixed counts (non-constant => sign vector doesn't determine count)
mixed = [(s, sort(collect(Set(v)))) for (s, v) in count_by_sign if length(Set(v)) > 1]
println("sign vectors with mixed counts: ", length(mixed))
