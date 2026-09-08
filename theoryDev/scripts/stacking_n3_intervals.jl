using BindingAndCatalysis
using LinearAlgebra
using StatsBase
using JuMP
using Clarabel
using MathOptInterface
const MOI = MathOptInterface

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

n = 3
m3 = build_dimer_model(n)
find_all_regimes!(m3)
regs = m3.BindRegimes.vertices_data
lk = [1.0, 0.0, 2.0]

function lp_present(v, Q, lk)
    C, C0 = get_C_C0_qK(v)
    Cf = Matrix(Float64.(C))
    C1 = Cf[:, 1:2]
    c0 = Cf[:, 3] .* Q .+ Cf[:, 4:6] * lk .+ C0
    m = size(C1, 1)
    model = Model(Clarabel.Optimizer)
    set_silent(model)
    @variable(model, z[1:2])
    for i in 1:m
        if i <= v.nullity
            @constraint(model, sum(C1[i,j]*z[j] for j in 1:2) + c0[i] == 0)
        else
            @constraint(model, sum(C1[i,j]*z[j] for j in 1:2) + c0[i] >= 0)
        end
    end
    @objective(model, Min, 0.0)
    optimize!(model)
    return termination_status(model) == MOI.OPTIMAL
end

Qs = collect(range(-8, 8, step=0.05))
intervals = Dict{Vector{Int},Tuple{Float64,Float64}}()
for v in regs
    pres = [lp_present(v, Q, lk) for Q in Qs]
    if any(pres)
        lo = Qs[findfirst(identity, pres)]
        hi = Qs[findlast(identity, pres)]
        intervals[get_perm(m3, v.idx)] = (lo, hi)
        println(get_perm(m3, v.idx), "  Q in [", lo, ", ", hi, "]  null=", v.nullity)
        flush(stdout)
    end
end
println("total perms with a nonempty Q-interval: ", length(intervals))

# flip families at each transition
crit = sort(collect(Set(vcat([lo for (lo,hi) in values(intervals)], [hi for (lo,hi) in values(intervals)]))))
println("critical Q values: ", crit)
for q0 in crit
    entering = [p for (p, (lo, hi)) in intervals if lo ≈ q0]
    leaving  = [p for (p, (lo, hi)) in intervals if hi ≈ q0]
    println("Q = ", q0, "  entering: ", sort(entering), "  leaving: ", sort(leaving))
end
