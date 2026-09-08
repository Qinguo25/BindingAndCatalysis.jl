include("criterion.jl")
using LinearAlgebra
using StatsBase

n = 4
edge_list = edge_list_of(n)
row_opts = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs = [[f1,f2,f3,f4] for f1 in row_opts[1], f2 in row_opts[2],
           f3 in row_opts[3], f4 in row_opts[4]]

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

# three fine-chamber reps per class, all respecting the class's ranking order
bases = [(10.0, "10"), (2.0, "2"), (1.7, "1.7")]
results = Dict{Tuple,Dict{String,Int}}()
patterns = Dict{Tuple,Dict{String,Set{Vector{Int}}}}()
for (c, a) in sort(collect(classes))
    results[c] = Dict{String,Int}()
    patterns[c] = Dict{String,Set{Vector{Int}}}()
    for (b, bname) in bases
        lk = Float64.([b^(k-1) for k in a])
        pres = Set([f for f in configs if fulldim(f, n, lk)])
        results[c][bname] = length(pres)
        patterns[c][bname] = pres
    end
end
for c in sort(collect(keys(results)))
    r = results[c]
    vals = [r[b] for b in ["10","2","1.7"]]
    println("class ", c, "  counts (10,2,1.7) = ", vals)
end
allvals = sort(collect(Set(v for r in values(results) for v in values(r))))
println("distinct count values over all reps: ", allvals)

# pattern consistency across bases within a class
for c in sort(collect(keys(patterns)))
    p = patterns[c]
    consistent = p["10"] == p["2"] == p["1.7"]
    !consistent && println("  !!! class ", c, " has base-dependent pattern")
end
println("pattern per class consistent across bases: done")

p10 = [patterns[c]["10"] for c in sort(collect(keys(patterns)))]
println("distinct patterns (base 10): ", length(Set(p10)))
