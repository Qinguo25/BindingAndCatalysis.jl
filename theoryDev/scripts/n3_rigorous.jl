include("criterion.jl")
using LinearAlgebra

# n=3 rigorous: every simple cycle form is +-(L_e - L_f); presence per chamber
# is decided exactly by the chamber's pair-order signs.
n = 3
row3 = [[1,4,5],[2,4,6],[3,5,6]]
configs3 = [[f1,f2,f3] for f1 in row3[1], f2 in row3[2], f3 in row3[3]]

function symbolic_cycle_forms(f::Vector{Int}, n::Int)
    forms = symbolic_cycle_forms_keep_zero(f, n)
    return Set(fm for fm in forms if !all(==(0), fm))
end

function symbolic_cycle_forms_keep_zero(f::Vector{Int}, n::Int)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    r = length(edge_list)
    edges = Tuple{Int,Int,Vector{Int}}[]
    z = zeros(Int, r)
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i,j), max(i,j)), edge_list)
                c = copy(z); c[pos] = 1
                push!(edges, (j, 0, c))
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i,j), max(i,j)), edge_list)
            c0 = copy(z); c0[pos_ij] = -1
            push!(edges, (0, j, c0))
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i,k), max(i,k)), edge_list)
                c = copy(z); c[pos_ik] = 1; c[pos_ij] -= 1
                push!(edges, (k, j, c))
            end
        end
    end
    adj = [Vector{Tuple{Int,Vector{Int}}}() for _ in 1:(n+1)]
    for (a, b, w) in edges
        push!(adj[a+1], (b, w))
    end
    forms = Set{Vector{Int}}()
    visited = falses(n + 1)
    function dfs(v::Int, start::Int, total::Vector{Int}, len::Int)
        if len > 0 && v == start
            push!(forms, total)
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
    return forms
end

# chambers: the 6 orderings of the edges (12,13,23)
p12, p13, p23 = (1,2), (1,3), (2,3)
chambers = [(p12,p13,p23),(p12,p23,p13),(p13,p12,p23),(p13,p23,p12),(p23,p12,p13),(p23,p13,p12)]
pairs = [p12, p13, p23]

counts = Int[]
sets_ = Vector{Set{Vector{Int}}}()
for ch in chambers
    rank = Dict(e => findfirst(x -> x == e, ch) for e in pairs)  # pair -> rank position
    signd = Dict{Tuple{Int,Int},Int}()   # (pos_a, pos_b) -> sign of L_a - L_b
    for a in 1:3, b in 1:3
        a == b && continue
        signd[(a,b)] = rank[pairs[a]] > rank[pairs[b]] ? 1 : -1
    end
    ok = Set{Vector{Int}}()
    for f in configs3
        forms = symbolic_cycle_forms(f, n)
        has_zero = any(fm -> all(==(0), fm), symbolic_cycle_forms_keep_zero(f, n))
        has_zero && continue            # zero cycle => never full-dim (Theorem B)
        good = true
        for fm in forms
            lk = [Float64(rank[e]) for e in pairs]
            val = dot(Vector{Float64}(fm), lk)
            if val >= 0
                good = false
                break
            end
        end
        good && push!(ok, f)
    end
    push!(counts, length(ok))
    push!(sets_, ok)
end
println("n=3 exact counts per chamber (orderings of K12,K13,K23):")
for (ch, c) in zip(chambers, counts)
    println("  chamber ", ch, ": ", c)
end
println("all equal: ", all(==(counts[1]), counts))
println("full-dim set (chamber 1): ", sort(collect(sets_[1])))
