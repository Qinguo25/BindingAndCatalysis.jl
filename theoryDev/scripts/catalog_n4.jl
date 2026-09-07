using BindingAndCatalysis
using Graphs
using LinearAlgebra
using StatsBase
using Polyhedra

function build_dimer_model(n::Int)
    d = n
    r = n * (n - 1) ÷ 2
    sp = n + r
    N = zeros(Int, r, sp)
    L = zeros(Int, d, sp)
    L[:, 1:n] = Matrix{Int}(I, n, n)
    row = 0
    for i in 1:n, j in (i+1):n
        row += 1
        N[row, i] = -1
        N[row, j] = -1
        N[row, n+row] = 1
        L[i, n+row] = 1
        L[j, n+row] = 1
    end
    x_sym = [Symbol("A", i) for i in 1:n]
    append!(x_sym, [Symbol("D", i, j) for i in 1:n for j in (i+1):n])
    q_sym = [Symbol("t", i) for i in 1:n]
    K_sym = [Symbol("K", i, j) for i in 1:n for j in (i+1):n]
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

println("=== n=4 enumeration ===")
m4 = build_dimer_model(4)
find_all_regimes!(m4)
regs4 = m4.BindRegimes.vertices_data
println("n_regimes = ", length(regs4))
println("asymptotic = ", count(v -> v.is_asymptotic, regs4))
println("nullity histogram = ", sort(collect(countmap(v.nullity for v in regs4))))
println("x-graph: nv=", nv(get_neighbor_graph_x(m4)))
gq = get_neighbor_graph_qK(m4)
println("qK-graph: nv=", nv(gq), " ne=", ne(gq))

println("=== 30 K-order classes ===")
edges4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
function canonical_tuple(assign::Vector{Int})
    best = Tuple(assign)
    for π in [[1,2,3,4],[1,2,4,3],[1,3,2,4],[1,3,4,2],[1,4,2,3],[1,4,3,2],
              [2,1,3,4],[2,1,4,3],[2,3,1,4],[2,3,4,1],[2,4,1,3],[2,4,3,1],
              [3,1,2,4],[3,1,4,2],[3,2,1,4],[3,2,4,1],[3,4,1,2],[3,4,2,1],
              [4,1,2,3],[4,1,3,2],[4,2,1,3],[4,2,3,1],[4,3,1,2],[4,3,2,1]]
        t = Tuple(assign[findfirst(cand -> (sort(cand) == sort((π[ed[1]], π[ed[2]]))), edges4)] for ed in edges4)
        best = min(best, t)
    end
    return best
end
function permutations(v::Vector{Int})
    isempty(v) && return [[]]
    return [[x; rest] for x in v for rest in permutations(filter(y -> y != x, v))]
end
classes = Dict{Tuple,Vector{Int}}()
for perm in permutations(collect(1:6))
    assign = zeros(Int, 6)
    for (pos, e) in enumerate(edges4)
        assign[pos] = perm[pos]
    end
    c = canonical_tuple(assign)
    if !haskey(classes, c)
        classes[c] = assign
    end
end
println("number of classes = ", length(classes))
for (c, a) in sort(collect(classes))
    println(c, "  rep assign (12,13,14,23,24,34) = ", a)
end
