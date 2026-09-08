include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(7)

function generic_lk(order::Vector{Int})
    lk = zeros(Float64, length(order))
    for (k, pos) in enumerate(order)
        lk[pos] = (k - 1) + rand()
    end
    return lk
end

if length(ARGS) >= 1 && ARGS[1] == "n4"
    n4 = 4
    row4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
    configs4 = [[f1,f2,f3,f4] for f1 in row4[1], f2 in row4[2], f3 in row4[3], f4 in row4[4]]
    order = [1,2,3,5,6,4]     # class (1,2,3,5,6,4): showed both 61 and 62
    reps = Dict{Vector{Float64},Int}()
    sets = Dict{Vector{Float64},Set{Vector{Int}}}()
    for t in 1:40
        lk = generic_lk(order)
        c = count(f -> fulldim(f, n4, lk), configs4)
        reps[lk] = c
        sets[lk] = Set([f for f in configs4 if fulldim(f, n4, lk)])
        println("rep ", t, ": count=", c)
        flush(stdout)
    end
    println("sampled values: ", sort(collect(Set(values(reps)))))
    flush(stdout)
    cvals = sort(collect(Set(values(reps))))
    if length(cvals) >= 2
        lka = first([lk for (lk, v) in reps if v == cvals[1]])
        lkb = first([lk for (lk, v) in reps if v == cvals[2]])
        sa, sb = sets[lka], sets[lkb]
        println("in ", cvals[2], " but not ", cvals[1], ": ", collect(setdiff(sb, sa)))
        println("in ", cvals[1], " but not ", cvals[2], ": ", collect(setdiff(sa, sb)))
    end
    flush(stdout)
elseif length(ARGS) >= 1 && ARGS[1] == "n5"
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
    for rep in 1:3
        lk = generic_lk([1,2,3,4,5,6,7,8,9,10])
        t0 = time()
        c = count(f -> fulldim(f, n5, lk), configs5)
        println("n=5 rep ", rep, ": count=", c, "  (", round(time()-t0, digits=1), "s)")
        flush(stdout)
    end
end
