include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(77)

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
pres5 = [f for f in configs5 if fulldim(f, n5, lk5)]

e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
shadow5to4 = Dict{Int,Int}()
for (pos5, e) in enumerate(e5)
    e in e4 || continue
    shadow5to4[5 + pos5] = 4 + findfirst(x -> x == e, e4)
end
function shadow54(f)
    g = Int[]
    for i in 1:4
        c = f[i]
        if c == i || c in (9, 12, 14, 15)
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

# systematic checks per shadow
viol_suffix = 0
dimer_redirects = 0
ghost_by_R = Dict{Vector{Int},Set{Int}}()
for g in sort(collect(keys(fibers)), by=x->join(x,","))
    # monomer rows of g: g[i] == i (note: rows redirected to D_{j5} in f show as monomer in g)
    # order of monomer rows by -L_{j5} descending: L_{j5} = lk5 at n5 col of edge (j,5)
    L_j5(j) = lk5[findfirst(e -> e == (min(j,5), max(j,5)), e5)]
    M = [j for j in 1:4 if g[j] == j]
    ord = sort(M, by=j -> -L_j5(j))          # ascending -L (weakest first)
    prefix_sets = Set([Set(ord[1:k]) for k in 0:length(ord)])  # k-smallest -L sets
    # NOTE: redirect sets R must be subsets of M (check) and lower suffixes (check)
    for f in fibers[g]
        R = [j for j in 1:4 if f[j] != g[j] && !(f[j] in (9,12,14,15))]  # rows whose choice changed and is a D_{j5}
        # careful: f[j] != g[j] with f[j] a dimer-with-5 => redirect; f[j] == g[j] => kept
        R = [j for j in 1:4 if (f[j] in (9,12,14,15) && f[j] != 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5))]
        # simpler: a row j redirects iff f[j] == n5-col of edge (j,5)
        R = [j for j in 1:4 if f[j] == 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5)]
        # dimer-row redirect check
        for j in R
            if g[j] != j
                global dimer_redirects += 1
                println("  !! dimer-row redirect: shadow ", g, " f=", f)
            end
        end
        # suffix check
        if !(Set(R) in prefix_sets)
            global viol_suffix += 1
            println("  !! suffix violation: shadow ", g, "  R=", R, "  f=", f)
        end
    end
end
println("suffix violations: ", viol_suffix)
println("dimer-row redirects: ", dimer_redirects)
