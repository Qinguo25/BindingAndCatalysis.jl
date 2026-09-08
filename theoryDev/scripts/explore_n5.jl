include("criterion.jl")
using LinearAlgebra
using StatsBase

# ================= n=5 =================
n = 5
edge_list = edge_list_of(n)
row_opts = Vector{Vector{Int}}()
for i in 1:n
    opts = [i]
    for (pos, e) in enumerate(edge_list)
        if i in e
            push!(opts, n + pos)
        end
    end
    push!(row_opts, opts)
end
configs5 = [[f1,f2,f3,f4,f5] for f1 in row_opts[1], f2 in row_opts[2],
            f3 in row_opts[3], f4 in row_opts[4], f5 in row_opts[5]]
println("n=5: total configs = ", length(configs5))

function has_choice_cycle(f::Vector{Int}, n::Int)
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
            cur in seen && return true
            push!(seen, cur)
            cur = g[cur]
        end
    end
    return false
end

acyclic5 = [f for f in configs5 if !has_choice_cycle(f, n)]
cyclic5 = [f for f in configs5 if has_choice_cycle(f, n)]
println("choice-acyclic: ", length(acyclic5), "   choice-cyclic: ", length(cyclic5))

# min choice-cycle length per config
function min_choice_cycle_len(f::Vector{Int}, n::Int)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    g = Dict{Int,Int}()
    for i in 1:n
        if f[i] != i
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    best = typemax(Int)
    for i in keys(g)
        dist = Dict{Int,Int}()
        cur = i
        t = 0
        while haskey(g, cur)
            if haskey(dist, cur)
                best = min(best, t - dist[cur])
                break
            end
            dist[cur] = t
            cur = g[cur]
            t += 1
        end
    end
    return best
end
lens = [min_choice_cycle_len(f, n) for f in cyclic5]
println("choice-cyclic configs by min cycle length: ", sort(collect(countmap(lens))))

# counts at several generic K (log10-style magnitudes)
function count_fulldim(lk)
    return count(f -> fulldim(f, n, lk), configs5)
end
lks = [Float64.([1,2,4,8,16,32,64,128,256,512]),   # generic? check below
       Float64.([1,3,9,27,81,243,729,2187,6561,19683]),
       Float64.([512,256,128,64,32,16,8,4,2,1]),
       Float64.([2,3,5,7,11,13,17,19,23,29])]
for (t, lk) in enumerate(lks)
    println("K rep ", t, ": full-dim count = ", count_fulldim(lk))
end
# genericity check for rep 1 over ALL configs is expensive; check over acyclic ones
println("min|cycle| (rep1, acyclic configs) = ",
        min_abs_cycle(n, lks[1], acyclic5))

# ============ the all-dimer 5-cycle perm ============
# cols: 6=D12,7=D13,8=D14,9=D15,10=D23,11=D24,12=D25,13=D34,14=D35,15=D45
cyc5 = [6, 10, 13, 15, 9]      # rows: 1->D12, 2->D23, 3->D34, 4->D45, 5->D15
pentagon_strong = Float64.([10,1,1,10,10,1,1,10,1,10])   # sides 12,23,34,45,15 strong
pentagon_weak   = Float64.([1,10,10,1,1,10,10,1,10,1])   # diagonals strong
println("5-cycle perm full-dim (pentagon strong): ", fulldim(cyc5, n, pentagon_strong))
println("5-cycle perm full-dim (pentagon weak):   ", fulldim(cyc5, n, pentagon_weak))
println("5-cycle perm any-dim (pentagon strong):  ", anydim(cyc5, n, pentagon_strong))

# and the reverse orientation
cyc5r = [9, 6, 10, 13, 15]     # 1->D15, 2->D12, 3->D23, 4->D34, 5->D45
println("reverse 5-cycle full-dim (pentagon strong): ", fulldim(cyc5r, n, pentagon_strong))
println("reverse 5-cycle full-dim (pentagon weak):   ", fulldim(cyc5r, n, pentagon_weak))
