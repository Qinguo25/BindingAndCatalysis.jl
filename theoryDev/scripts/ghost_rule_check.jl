include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(77)

n5 = 5
e5 = [(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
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

e4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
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
L(i,j) = lk5[findfirst(e -> e == (min(i,j), max(i,j)), e5)]

fibers = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in pres5
    g = shadow54(f)
    push!(get!(fibers, g, Vector{Vector{Int}}()), f)
end

# ghost rule check: for each fiber element (R, c):
#  c = monomer (f[5] == 5) admissible iff
#   (i) interval: max_{j in R} -L(j,5) < min_{i in M\R} -L(i,5)
#   (ii) for every dimer row k->l in the extension (rows 1..4 with a dimer
#        choice D_{k,l}): L(l,5) < L(k,l)     [new dimer must not beat old at l]
#  and for c = D_{m,5}: (i) with the u_m-shifted interval, (ii) similar.
viol = 0
checks = 0
for g in sort(collect(keys(fibers)), by=x->join(x,","))
    M = [j for j in 1:4 if g[j] == j]
    for f in fibers[g]
        R = [j for j in 1:4 if f[j] == 5 + findfirst(e -> e == (min(j,5), max(j,5)), e5)]
        c = f[5]
        global checks += 1
        if c == 5   # monomer ghost
            int_ok = isempty(R) || isempty(setdiff(M, R)) ||
                     maximum(-L(j,5) for j in R) < minimum(-L(i,5) for i in setdiff(M, R))
            dimer_ok = true
            for k in 1:4
                kk = f[k]
                kk == k && continue
                e = e5[kk - 5]
                5 in e && continue          # redirected row: covered by interval rule
                l = e[1] == k ? e[2] : e[1]
                L(l,5) < L(k,l) || (dimer_ok = false)
            end
            if !(int_ok && dimer_ok)
                global viol += 1
                println("  !! monomer-ghost rule violation: g=", g, " f=", f,
                        " int_ok=", int_ok, " dimer_ok=", dimer_ok)
            end
        end
    end
end
println("checks: ", checks, "  monomer-ghost rule violations: ", viol)
