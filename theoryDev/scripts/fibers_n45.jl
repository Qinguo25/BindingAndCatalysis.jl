include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(77)

# present n=5 perms at a generic K (fast criterion)
n5 = 5
edge5 = edge_list_of(n5)
row5 = Vector{Vector{Int}}()
for i in 1:n5
    opts = [i]
    for (pos, e) in enumerate(edge5)
        i in e && push!(opts, n5 + pos)
    end
    push!(row5, opts)
end
configs5 = [[f1,f2,f3,f4,f5] for f1 in row5[1], f2 in row5[2], f3 in row5[3], f4 in row5[4], f5 in row5[5]]
lk5 = Float64.([(k-1) + rand() for k in 1:10])
println("lk5 = ", round.(lk5, digits=2))

pres5 = [f for f in configs5 if fulldim(f, n5, lk5)]
println("N(5) = ", length(pres5))

# shadow map n=5 -> n=4
# n=4 cols: 1-4 monomers; 5=D12,6=D13,7=D14,8=D23,9=D24,10=D34
# n=5 cols: 1-5 monomers; 6=D12,7=D13,8=D14,9=D15,10=D23,11=D24,12=D25,13=D34,14=D35,15=D45
shadow5to4 = Dict{Int,Int}()
e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
for (pos5, e) in enumerate(e5)
    e in e4 || continue
    shadow5to4[5 + pos5] = 4 + findfirst(x -> x == e, e4)
end
function shadow54(f)
    g = Int[]
    for i in 1:4
        c = f[i]
        if c == i || c in (9, 12, 14, 15)   # monomer or dimer with node 5
            push!(g, i)
        else
            push!(g, shadow5to4[c])
        end
    end
    return g
end

fibers = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in pres5
    g = shadow54(f)
    push!(get!(fibers, g, Vector{Vector{Int}}()), f)
end
println("distinct shadows: ", length(fibers), "  total = ", sum(length(v) for v in values(fibers)))

# n=4 present set at the subnetwork K's (L12,L13,L14,L23,L24,L34 = lk5[1,2,3,4,6,8]... 
# n=5 edge order: 12,13,14,15,23,24,25,34,35,45 -> subnetwork uses positions 1,2,3,5,6,8
lk4sub = [lk5[1], lk5[2], lk5[3], lk5[5], lk5[6], lk5[8]]
n4 = 4
edge4 = edge_list_of(n4)
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]
pres4 = [f for f in configs4 if fulldim(f, n4, lk4sub)]
println("N(4) at subnetwork K's = ", length(pres4))
println("shadows that are NOT present n=4 perms: ",
        sort([g for g in keys(fibers) if !(g in pres4)]))

# fiber size distribution
println("fiber size histogram: ", sort(collect(countmap(length(v) for v in values(fibers)))))

# suffix check for the all-monomers shadow
am = [1,2,3,4]
if haskey(fibers, am)
    fbr = sort(fibers[am], by=x->join(x,","))
    println("all-monomers fiber: ", fbr)
end
