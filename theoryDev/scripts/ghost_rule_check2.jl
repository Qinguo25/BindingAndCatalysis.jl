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

viol = 0
checks = 0
for g in sort(collect(keys(fibers)), by=x->join(x,","))
    M = [j for j in 1:4 if g[j] == j]
    for f in fibers[g]
        c = f[5]
        c == 5 && continue
        global checks += 1
        # c = D_{m,5}: find m
        e = e5[c - 5]
        m = e[1] == 5 ? e[2] : e[1]
        R = [j for j in 1:4 if f[j] == 5 + findfirst(ee -> ee == (min(j,5), max(j,5)), e5)]
        # rule (i): L(m,5) > L(i,m) for all monomer rows i
        r1 = all(L(m,5) > L(i,m) for i in M if i != m)
        # rule (ii): no kept dimer row k->l with l == m weaker than L(m,5)?
        # kept dimer rows k->m: need L(m,5) > L(k,m)?? or their conditions conflict?
        # check: kept dimer row k->m exists with L(k,m) > L(m,5) -> conflict
        r2 = true
        for k in 1:4
            kk = f[k]
            (kk == k || kk in (9,12,14,15)) && continue
            ee = e5[kk - 5]
            l = ee[1] == k ? ee[2] : ee[1]
            if l == m && L(k,m) > L(m,5)
                r2 = false
            end
        end
        # rule (iii): interval for u_{n+1} bounds via u_m:
        # monomer rows i (i != m): u_{n+1} <= -L(i,5) -> u_m >= Q + L(m,5) - L(i,5)
        # redirected rows j:      u_{n+1} >= -L(j,5) -> u_m <= Q + L(m,5) - L(j,5)
        # consistent iff for all pairs: L(m,5)-L(j,5) >= L(m,5)-L(i,5) i.e. -L(j,5) >= -L(i,5)
        # i.e. L(j,5) <= L(i,5)  (all redirected weaker than all remaining monomers)
        r3 = true
        if !isempty(R) && !isempty(setdiff(M, R))
            r3 = maximum(L(j,5) for j in R) < minimum(L(i,5) for i in setdiff(M, R))
        end
        if !(r1 && r2 && r3)
            global viol += 1
            println("  !! dimer-ghost rule violation: g=", g, " f=", f,
                    " m=", m, " r1=", r1, " r2=", r2, " r3=", r3)
        end
    end
end
println("dimer-ghost checks: ", checks, "  violations: ", viol)
