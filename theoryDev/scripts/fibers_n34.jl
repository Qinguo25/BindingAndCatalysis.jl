using BindingAndCatalysis
using LinearAlgebra
using StatsBase
using JuMP
using Clarabel
using MathOptInterface
using Random
const MOI = MathOptInterface
Random.seed!(31)

function build_dimer_model(n)
    d = n; r = n*(n-1)÷2; sp = n+r
    N = zeros(Int, r, sp); L = zeros(Int, d, sp)
    L[:,1:n] = Matrix{Int}(I,n,n)
    row = 0
    for i in 1:n, j in (i+1):n
        row += 1
        N[row,i] = -1; N[row,j] = -1; N[row,n+row] = 1
        L[i,n+row] = 1; L[j,n+row] = 1
    end
    x_sym = [Symbol("A",i) for i in 1:n]
    append!(x_sym, [Symbol("D",i,j) for i in 1:n for j in (i+1):n])
    q_sym = [Symbol("t",i) for i in 1:n]
    K_sym = [Symbol("K",i,j) for i in 1:n for j in (i+1):n]
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

function q_interval(v, lk, dir)
    nq = v.network.d
    C, C0 = get_C_C0_qK(v)
    Cf = Matrix(Float64.(C))
    C1 = Cf[:, 1:(nq-1)]
    C3 = Cf[:, nq]
    CK = Cf[:, (nq+1):end]
    rhs = -(CK * lk .+ C0)
    m = size(C1, 1)
    model = Model(Clarabel.Optimizer)
    set_silent(model)
    @variable(model, z[1:(nq-1)])
    @variable(model, -50 <= Q <= 50)
    for i in 1:m
        lin = sum(C1[i,j]*z[j] for j in 1:(nq-1)) + C3[i]*Q
        if i <= v.nullity
            @constraint(model, lin == rhs[i])
        else
            @constraint(model, lin >= rhs[i])
        end
    end
    @objective(model, Min, dir * Q)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL || return NaN
    val = value(Q)
    (abs(val) >= 49.9) && (val = dir == 1 ? -Inf : Inf)
    return val
end

lk4 = Float64.([(k-1) + rand() for k in 1:6])
println("lk4 = ", round.(lk4, digits=3))

m4 = build_dimer_model(4)
find_all_regimes!(m4)
regs4 = m4.BindRegimes.vertices_data

# n=4 edge list: 12,13,14,23,24,34 -> cols 5,6,7,8,9,10
edge4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
col3map = Dict{Int,Int}(1=>1, 2=>2, 3=>3, 5=>4, 6=>5, 8=>6)  # n=4 col -> n=3 col

function shadow(f)
    g = Int[]
    for i in 1:3
        c = f[i]
        if c == i || c in (7, 9, 10)   # monomer or dimer with node 4
            push!(g, i)
        else
            push!(g, col3map[c])
        end
    end
    return g
end

intervals4 = Dict{Vector{Int},Tuple{Float64,Float64}}()
for v in regs4
    qmin = q_interval(v, lk4, 1)
    qmax = q_interval(v, lk4, -1)
    (isnan(qmin) || isnan(qmax)) && continue
    qmax >= qmin - 1e-6 && (intervals4[get_perm(m4, v.idx)] = (qmin, qmax))
end
println("present n=4 perms: ", length(intervals4))

fibers = Dict{Vector{Int},Vector{Vector{Int}}}()
for f in keys(intervals4)
    g = shadow(f)
    push!(get!(fibers, g, Vector{Vector{Int}}()), f)
end
println("distinct shadows: ", length(fibers), "  total perms: ", sum(length(v) for v in values(fibers)))
for g in sort(collect(keys(fibers)), by=x->join(x,","))
    fs = sort(fibers[g], by=x->join(x,","))
    println("shadow ", g, "  fiber size ", length(fs), ": ", fs)
end
