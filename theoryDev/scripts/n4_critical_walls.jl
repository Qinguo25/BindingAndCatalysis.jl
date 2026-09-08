include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(5)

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

# collect many chambers with their patterns
data = Dict{Vector{Int},Tuple{Int,Set{Vector{Int}}}}()   # sign vector -> (count, pattern)
while length(data) < 800
    lk = rand(6) .* 10 .+ rand(6) .* 0.01
    s = [dot(F[i,:], lk) > 0 ? 1 : -1 for i in 1:m]
    if !haskey(data, s)
        pat = Set([f for f in configs4 if fulldim(f, n4, lk)])
        data[s] = (length(pat), pat)
    end
end
println("chambers collected: ", length(data))

# find adjacent chambers (Hamming distance 1) with different counts
adj_pairs = []
keys_ = collect(keys(data))
for i in 1:length(keys_)
    for j in (i+1):length(keys_)
        h = count(keys_[i] .!= keys_[j])
        if h == 1 && data[keys_[i]][1] != data[keys_[j]][1]
            push!(adj_pairs, (keys_[i], keys_[j]))
        end
    end
end
println("count-changing adjacent chamber pairs: ", length(adj_pairs))
if !isempty(adj_pairs)
    s1, s2 = adj_pairs[1]
    diff_idx = findfirst(i -> s1[i] != s2[i], 1:m)
    println("critical wall form: ", forms[diff_idx])
    c1, p1 = data[s1]
    c2, p2 = data[s2]
    println("counts: ", c1, " -> ", c2)
    println("perms in ", c2, "-chamber but not ", c1, "-chamber: ", collect(setdiff(p2, p1)))
    println("perms in ", c1, "-chamber but not ", c2, "-chamber: ", collect(setdiff(p1, p2)))
    # distribution of which forms are the critical ones
    crit = Set{Vector{Int}}()
    for (a, b) in adj_pairs
        push!(crit, forms[findfirst(i -> a[i] != b[i], 1:m)])
    end
    println("distinct critical wall forms: ", length(crit))
    for fm in sort(collect(crit), by = x -> join(x, ","))
        println("   ", fm)
    end
end
