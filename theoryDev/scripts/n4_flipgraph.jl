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

function permutations(v::Vector{Int})
    isempty(v) && return [[]]
    return [[x; rest] for x in v for rest in permutations(filter(y -> y != x, v))]
end

edges4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
allπ = [[1,2,3,4],[1,2,4,3],[1,3,2,4],[1,3,4,2],[1,4,2,3],[1,4,3,2],
        [2,1,3,4],[2,1,4,3],[2,3,1,4],[2,3,4,1],[2,4,1,3],[2,4,3,1],
        [3,1,2,4],[3,1,4,2],[3,2,1,4],[3,2,4,1],[3,4,1,2],[3,4,2,1],
        [4,1,2,3],[4,1,3,2],[4,2,1,3],[4,2,3,1],[4,3,1,2],[4,3,2,1]]
function canonical_tuple(assign::Vector{Int})
    best = Tuple(assign)
    for π in allπ
        t = Tuple(assign[findfirst(cand -> (sort(cand) == sort((π[ed[1]], π[ed[2]]))), edges4)] for ed in edges4)
        best = min(best, t)
    end
    return best
end

m4 = build_dimer_model(4)
find_all_regimes!(m4)
regs4 = m4.BindRegimes.vertices_data
d = 4
nreg = length(regs4)

function present_at(v, lk)
    C, C0 = get_C_C0_qK(v)
    C1 = Matrix(Float64.(C))[:, 1:d]
    C2 = Matrix(Float64.(C))[:, (d+1):end]
    c0 = C2 * lk .+ C0
    return !isempty(get_polyhedron(C1, c0, v.nullity))
end

function pattern_at(lk)
    pat = falses(nreg)
    for v in regs4
        pat[v.idx] = present_at(v, lk)
    end
    return pat
end

classes = Dict{Tuple,Vector{Int}}()
class_of = Dict{Tuple,Tuple}()
for perm in permutations(collect(1:6))
    assign = Int.(perm)
    c = canonical_tuple(assign)
    if !haskey(classes, c)
        classes[c] = assign
    end
    class_of[Tuple(assign)] = c
end
println("classes = ", length(classes))

patterns = Dict{Tuple,BitVector}()
for (c, a) in sort(collect(classes))
    patterns[c] = pattern_at(Float64.(a))
end

println("=== scale-invariance check (chamber property) ===")
for a in ([1,2,3,4,5,6], [10,20,30,40,50,60], [1000,2000,3000,4000,5000,6000])
    p = pattern_at(Float64.(a))
    println("lk = ", a, "  present = ", sum(p), "  (regular=",
            count(regs4[i].nullity == 0 && p[i] for i in 1:nreg), ")")
end

println("=== flip graph over classes ===")
edge_diff = Dict{Tuple{Tuple,Tuple},Int}()
for perm in permutations(collect(1:6))
    assign = Int.(perm)
    c1 = class_of[Tuple(assign)]
    for s in 1:5
        a2 = copy(assign)
        a2[s], a2[s+1] = a2[s+1], a2[s]
        c2 = class_of[Tuple(a2)]
        if c1 != c2
            key = c1 < c2 ? (c1, c2) : (c2, c1)
            diff = count(patterns[c1][i] != patterns[c2][i] for i in 1:nreg)
            edge_diff[key] = diff
        end
    end
end
println("class-adjacency edges = ", length(edge_diff))
diffs = sort(collect(values(edge_diff)))
println("diff sizes: ", diffs)
println("diff histogram: ", sort(collect(countmap(diffs))))
println("zero-diff edges (fake walls):")
for (k, v) in edge_diff
    if v == 0
        println("  ", k)
    end
end

println("=== universal (30/30) and never-present (0/30) regimes ===")
uni = [i for i in 1:nreg if all(patterns[c][i] for c in keys(patterns))]
nev = [i for i in 1:nreg if !any(patterns[c][i] for c in keys(patterns))]
println("universal: ", length(uni), "  perms: ", sort([get_perm(m4, i) for i in uni]))
println("never: ", length(nev), "  perms: ", sort([get_perm(m4, i) for i in nev]))
