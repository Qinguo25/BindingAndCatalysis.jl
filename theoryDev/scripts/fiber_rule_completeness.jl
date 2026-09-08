include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(77)

n5 = 5
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
row5 = Vector{Vector{Int}}()
for i in 1:n5
    opts = [i]
    for (pos, e) in enumerate(e5)
        i in e && push!(opts, n5 + pos)
    end
    push!(row5, opts)
end
configs5 = [[f1,f2,f3,f4,f5] for f1 in row5[1], f2 in row5[2], f3 in row5[3], f4 in row5[4], f5 in row5[5]]
lk5 = Float64.([(k-1) + rand() for k in 1:10])
pres5 = [f for f in configs5 if fulldim(f, n5, lk5)]

s5to4 = Dict{Int,Int}()
for (p5, e) in enumerate(e5)
    e in e4 || continue
    s5to4[5 + p5] = 4 + findfirst(x -> x == e, e4)
end
function shadow54(f)
    g = Int[]
    for i in 1:4
        c = f[i]
        if c == i || c in (9, 12, 14, 15)
            push!(g, i)
        else
            push!(g, s5to4[c])
        end
    end
    return g
end
L(i,j) = lk5[findfirst(e -> e == (min(i,j), max(i,j)), e5)]
col_j5(j) = 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5)
s4to5 = Dict(v => k for (k, v) in s5to4)

fibers = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in pres5
    g = shadow54(f)
    push!(get!(fibers, g, Vector{Vector{Int}}()), f)
end

# generate the rule-candidates per shadow and compare with the actual fiber
total_extra = 0
total_missing = 0
for g in sort(collect(keys(fibers)), by=x->join(x,","))
    M = [j for j in 1:4 if g[j] == j]
    ord = sort(M, by=j -> -L(j,5))            # ascending -L(j,5): weakest first
    candidates = Set{Vector{Int}}()
    for k in 0:length(ord)
        R = Set(ord[1:k])                      # top-k by L(j,5)
        # monomer ghost
        mono_ok = true
        isempty(R) || isempty(setdiff(M, R)) || (mono_ok = minimum(L(j,5) for j in R) > maximum(L(i,5) for i in setdiff(M, R)))
        if mono_ok
            for kk in 1:4
                cc = g[kk]
                (cc == kk) && continue
                ee = e4[cc - 4]
                l = ee[1] == kk ? ee[2] : ee[1]
                L(l,5) < L(kk,l) || (mono_ok = false)
            end
        end
        mono_ok && push!(candidates, vcat([j in R ? col_j5(j) : (g[j] <= 4 ? g[j] : s4to5[g[j]]) for j in 1:4], 5))
        # dimer ghosts
        for m in 1:4
            r1 = all(L(m,5) > L(i,m) for i in M if i != m)
            r2 = true
            for kk in 1:4
                cc = g[kk]
                (cc == kk) && continue
                ee = e4[cc - 4]
                l = ee[1] == kk ? ee[2] : ee[1]
                if l == m && L(kk,m) >= L(m,5)
                    r2 = false
                end
            end
            r3 = isempty(R) || isempty(setdiff(M, R)) ||
                 minimum(L(j,5) for j in R) > maximum(L(i,5) for i in setdiff(M, R))
            (r1 && r2 && r3) && push!(candidates, vcat([j in R ? col_j5(j) : (g[j] <= 4 ? g[j] : s4to5[g[j]]) for j in 1:4], col_j5(m)))
        end
    end
    actual = Set(fibers[g])
    extra = setdiff(candidates, actual)
    missing = setdiff(actual, candidates)
    if !isempty(extra)
        global total_extra += length(extra)
        println("  !! rule-generates absent perm: g=", g, "  ", collect(extra))
    end
    if !isempty(missing)
        global total_missing += length(missing)
        println("  !! rule-misses present perm: g=", g, "  ", collect(missing))
    end
end
println("rule extra-generates: ", total_extra, "   rule misses: ", total_missing)
