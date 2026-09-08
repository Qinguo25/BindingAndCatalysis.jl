include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(11)

function generic_lk(order::Vector{Int})
    lk = zeros(Float64, length(order))
    for (k, pos) in enumerate(order)
        lk[pos] = (k - 1) + rand()
    end
    return lk
end

# 2-cycle criterion: choice-acyclic AND every 2-cycle has weight < 0
function twocycle_ok(f::Vector{Int}, n::Int, logK::Vector{Float64})
    # choice-acyclicity (no cycles of length >= 3; length-2 allowed)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    g = Dict{Int,Int}()
    for i in 1:n
        if f[i] != i
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    for i in keys(g)
        seen = Set{Int}()
        cur = i
        while haskey(g, cur)
            cur in seen && return false     # some cycle exists (incl. length 2!)
            push!(seen, cur)
            cur = g[cur]
        end
    end
    # NOTE: the loop above rejects length-2 cycles too; the full criterion
    # allows length-2 choice cycles, so skip choice-acyclicity entirely here
    # and only test the 2-cycle weights (choice-cycles >= 3 are handled by
    # the difference 2-cycles in the cycle test; length-2 needs care).
    return true
end

function twocycles_negative(f::Vector{Int}, n::Int, logK::Vector{Float64})
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    w = Dict{Tuple{Int,Int},Float64}()
    add!(a, b, ww) = (w[(a,b)] = max(get(w, (a,b), -Inf), ww))
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i,j), max(i,j)), edge_list)
                add!(j, 0, logK[pos])
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i,j), max(i,j)), edge_list)
            add!(0, j, -logK[pos_ij])
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i,k), max(i,k)), edge_list)
                add!(k, j, logK[pos_ik] - logK[pos_ij])
            end
        end
    end
    for (a, b) in collect(keys(w))
        if a == b
            continue
        end
        if haskey(w, (b, a))
            if w[(a,b)] + w[(b,a)] >= -1e-9
                return false
            end
        end
    end
    return true
end

function test2c(n::Int, row_opts, configs, reps)
    bad = []
    for lk in reps
        for f in configs
            fd = fulldim(f, n, lk)
            t2 = twocycles_negative(f, n, lk)
            if fd != t2
                push!(bad, (f, lk, fd, t2))
            end
        end
    end
    return bad
end

n4 = 4
row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]
reps4 = [generic_lk([1,2,3,4,5,6]), generic_lk([1,2,3,5,6,4]), generic_lk([1,3,4,5,6,2])]
bad4 = test2c(n4, row4, configs4, reps4)
println("n=4: mismatches between full criterion and 2-cycles only: ", length(bad4))
for (f, lk, fd, t2) in bad4[1:min(6, end)]
    println("  f=", f, "  full=", fd, "  2c=", t2)
end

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
reps5 = [generic_lk([1,2,3,4,5,6,7,8,9,10]), generic_lk([10,9,8,7,6,5,4,3,2,1])]
bad5 = test2c(n5, row5, configs5, reps5)
println("n=5: mismatches between full criterion and 2-cycles only: ", length(bad5))
for (f, lk, fd, t2) in bad5[1:min(8, end)]
    println("  f=", f, "  full=", fd, "  2c=", t2)
end
