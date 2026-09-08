using BindingAndCatalysis
using LinearAlgebra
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

m3 = build_dimer_model(3)
find_all_regimes!(m3)
lk = Float64.([(k-1) + rand() for k in 1:3])
println("lk = ", lk)

function trylp(v, dir)
    nq = 3
    C, C0 = get_C_C0_qK(v)
    Cf = Matrix(Float64.(C))
    C1 = Cf[:, 1:2]; C3 = Cf[:, 3]; CK = Cf[:, 4:6]
    rhs = -(CK * lk .+ C0)
    model = Model(Clarabel.Optimizer)
    set_silent(model)
    @variable(model, z[1:2])
    @variable(model, -50 <= Q <= 50)
    for i in 1:size(C1,1)
        lin = sum(C1[i,j]*z[j] for j in 1:2) + C3[i]*Q
        if i <= v.nullity
            @constraint(model, lin == rhs[i])
        else
            @constraint(model, lin >= rhs[i])
        end
    end
    @objective(model, Min, dir * Q)
    optimize!(model)
    return termination_status(model), value(Q)
end

for v in m3.BindRegimes.vertices_data
    v.nullity == 0 && continue
    st1, q1 = trylp(v, 1)
    st2, q2 = trylp(v, -1)
    println(get_perm(m3, v.idx), "  minQ:", st2, "=", q2, "  maxQ:", st1, "=", q1)
end
