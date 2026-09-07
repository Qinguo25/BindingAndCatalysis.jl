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

println("building model...")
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

classes = Dict{Tuple,Vector{Int}}()
for perm in permutations(collect(1:6))
    assign = Int.(perm)
    c = canonical_tuple(assign)
    if !haskey(classes, c)
        classes[c] = assign
    end
end
println("classes = ", length(classes))

println("computing presence patterns (30 classes x ", nreg, " regimes)...")
patterns = Dict{Tuple,BitVector}()
pres_by_class = Dict{Tuple,Vector{Int}}()
for (c, a) in sort(collect(classes))
    lk = Float64.(a)
    pat = falses(nreg)
    for v in regs4
        pat[v.idx] = present_at(v, lk)
    end
    patterns[c] = pat
    pres_by_class[c] = findall(pat)
    nreg_regular = count(regs4[i].nullity == 0 && pat[i] for i in 1:nreg)
    nsing = count(regs4[i].nullity > 0 && pat[i] for i in 1:nreg)
    println("class ", c, "  present=", sum(pat), "  (regular=", nreg_regular,
            ", singular=", nsing, ")")
end

println("distinct patterns = ", length(Set(collect(values(patterns)))))

println("per-regime ubiquity (how many classes contain each regime):")
ubiq = [sum(patterns[c][i] for c in keys(patterns)) for i in 1:nreg]
println("  distribution: ", sort(collect(countmap(ubiq))))
println("  regimes present in all 30 classes: ", length(findall(==(30), ubiq)))
println("  regimes present in <30 classes: ", length(findall(<(30), ubiq)))
println("  least-ubiquitous: ", sort(collect(countmap(ubiq)))[1:min(6, end)])
