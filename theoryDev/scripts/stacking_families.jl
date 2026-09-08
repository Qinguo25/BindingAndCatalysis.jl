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

# ---------- n=3: entering families at each transition ----------
n = 3
m3 = build_dimer_model(n)
find_all_regimes!(m3)
regs = m3.BindRegimes.vertices_data
rK = n*(n-1)÷2
lk3 = Float64.([(k-1) + rand() for k in 1:rK])
println("n=3 lk = ", round.(lk3, digits=3))
intervals = Dict{Vector{Int},Tuple{Float64,Float64}}()
for v in regs
    qmin = q_interval(v, lk3, 1)
    qmax = q_interval(v, lk3, -1)
    (isnan(qmin) || isnan(qmax)) && continue
    qmax >= qmin - 1e-6 && (intervals[get_perm(m3, v.idx)] = (qmin, qmax))
end
crit = sort(collect(Set(round.(vcat([lo for (lo,hi) in values(intervals) if lo > -1e9], [hi for (lo,hi) in values(intervals) if hi < 1e9]), digits=3))))
for q0 in crit
    entering = [p for (p, (lo, hi)) in intervals if isapprox(lo, q0, atol=1e-3)]
    isempty(entering) && continue
    leaving  = [p for (p, (lo, hi)) in intervals if isapprox(hi, q0, atol=1e-3)]
    println("Q* = ", q0, "   entering: ", sort(entering), "   leaving: ", sort(leaving))
end
println("face perms (lo=-inf): ", sort([p for (p,(lo,hi)) in intervals if lo < -1e9]))

# ---------- n=4 face set vs ghost-refined n=3 complex ----------
n4 = 4
m4 = build_dimer_model(n4)
find_all_regimes!(m4)
regs4 = m4.BindRegimes.vertices_data
lk4 = Float64.([(k-1) + rand() for k in 1:6])
println("n=4 lk = ", round.(lk4, digits=3))
intervals4 = Dict{Vector{Int},Tuple{Float64,Float64}}()
for v in regs4
    qmin = q_interval(v, lk4, 1)
    qmax = q_interval(v, lk4, -1)
    (isnan(qmin) || isnan(qmax)) && continue
    qmax >= qmin - 1e-6 && (intervals4[get_perm(m4, v.idx)] = (qmin, qmax))
end
face4 = sort([p for (p,(lo,hi)) in intervals4 if lo < -1e9])
println("n=4 face perms: ", face4)
# project onto rows 1..3 and row-4 choice; compare with the n=3 complex at
# lk' = (L12, L13, L23) = (lk4[1], lk4[2], lk4[4])
sub = [p[1:3] for p in face4]
println("row-4 choices on the face: ", sort(collect(countmap([p[4] for p in face4]))))
println("distinct row-1..3 projections: ", length(Set(sub)))
# n=3 perms present at lk' (ghost face of the 3-complex should match)
lk3p = [lk4[1], lk4[2], lk4[4]]
m3b = build_dimer_model(3)
find_all_regimes!(m3b)
present3 = Set{Vector{Int}}()
for v in m3b.BindRegimes.vertices_data
    C, C0 = get_C_C0_qK(v)
    Cf = Matrix(Float64.(C))
    c0 = Cf[:, 4:6] * lk3p .+ C0
    poly = get_polyhedron(Cf[:, 1:3], c0, v.nullity)
    if !isempty(poly)
        push!(present3, get_perm(m3b, v.idx))
    end
end
println("n=3 perms present at lk': ", sort(collect(present3)))
println("face projections == n=3 present set? ", Set(sub) == present3)
