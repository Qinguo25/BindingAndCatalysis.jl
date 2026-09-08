include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(42)

# build a truly generic lk respecting a given rank order: L = rank-1 + rand(0,1)
function generic_lk(order::Vector{Int})
    lk = zeros(Float64, length(order))
    for (k, pos) in enumerate(order)
        lk[pos] = (k - 1) + rand()
    end
    return lk
end

function verify_generic(lk::Vector{Float64}, n::Int, configs)
    m = Inf
    for f in configs
        for w in cycle_analysis(build_D(f, n, lk), n)
            m = min(m, abs(w))
        end
    end
    return m
end

# ---------------- n=3 ----------------
n3 = 3
row3 = [[1,4,5],[2,4,6],[3,5,6]]
configs3 = [[f1,f2,f3] for f1 in row3[1], f2 in row3[2], f3 in row3[3]]
counts3 = Int[]
for rep in 1:4
    lk = generic_lk([1,2,3])
    push!(counts3, count(f -> fulldim(f, n3, lk), configs3))
end
println("n=3 full-dim counts (generic reps): ", counts3)

# ---------------- n=4 ----------------
n4 = 4
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]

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
classes = Dict{Tuple,Vector{Int}}()
for perm in permutations(collect(1:6))
    assign = Int.(perm)
    c = canonical_tuple(assign)
    if !haskey(classes, c)
        classes[c] = assign
    end
end

counts_by_class = Dict{Tuple,Vector{Int}}()
patterns_by_class = Dict{Tuple,Vector{Set{Vector{Int}}}}()
for c in sort(collect(keys(classes)))
    a = classes[c]
    order = a                       # a[i] = rank of edge i
    cs = Int[]
    ps = Set{Vector{Int}}[]
    for rep in 1:2
        lk = generic_lk(order)      # random floats: generic with probability 1
        push!(cs, count(f -> fulldim(f, n4, lk), configs4))
        push!(ps, Set([f for f in configs4 if fulldim(f, n4, lk)]))
    end
    counts_by_class[c] = cs
    patterns_by_class[c] = ps
end
allc = sort(collect(Set(v for cs in values(counts_by_class) for v in cs)))
println("n=4 distinct counts over all classes/reps: ", allc)
nconsistent = count(c -> patterns_by_class[c][1] == patterns_by_class[c][2], keys(patterns_by_class))
println("classes with rep-consistent patterns: ", nconsistent, "/30")
p1 = [patterns_by_class[c][1] for c in sort(collect(keys(patterns_by_class)))]
println("distinct patterns (rep 1): ", length(Set(p1)))
println("counts per class (2 reps):")
for c in sort(collect(keys(counts_by_class)))
    println("  ", c, "  ", counts_by_class[c])
end
