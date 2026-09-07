using BindingAndCatalysis
using Graphs
using LinearAlgebra
using StatsBase
using Polyhedra

function build_dimer_model(n::Int)
    d = n
    r = n * (n - 1) ÷ 2
    sp = n + r
    N = zeros(Int, r, sp)
    L = zeros(Int, d, sp)
    L[:, 1:n] = Matrix{Int}(I, n, n)
    row = 0
    for i in 1:n, j in (i+1):n
        row += 1
        N[row, i] = -1
        N[row, j] = -1
        N[row, n+row] = 1
        L[i, n+row] = 1
        L[j, n+row] = 1
    end
    x_sym = [Symbol("A", i) for i in 1:n]
    append!(x_sym, [Symbol("D", i, j) for i in 1:n for j in (i+1):n])
    q_sym = [Symbol("t", i) for i in 1:n]
    K_sym = [Symbol("K", i, j) for i in 1:n for j in (i+1):n]
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym), N, L
end

m3, N3, L3 = build_dimer_model(3)
find_all_regimes!(m3)

v = get_regime(m3, [1, 2, 6])
C, C0 = get_C_C0_qK(v)
println("typeof(C) = ", typeof(C))
println("size(C) = ", size(C))
println("C = "); display(Matrix(Float64.(C)))
println("C0 = ", C0)

C_full = Matrix(Float64.(C))
d = 3
lk = [-1.0, 0.0, 1.0]
C1 = C_full[:, 1:d]
C2 = C_full[:, (d+1):end]
c0 = -(C2 * lk) .- C0
println("C1 = "); display(C1)
println("c0 = ", c0)
poly = get_polyhedron(C1, c0, 0)
println("isempty = ", isempty(poly))

println("=== check with a plain LP: find logq s.t. C1*logq + C2*lk + C0 >= 0 ===")
using JuMP, Clarabel
model = Model(Clarabel.Optimizer)
set_silent(model)
@variable(model, z[1:3])
for i in 1:size(C1, 1)
    @constraint(model, sum(C1[i, j] * z[j] for j in 1:3) >= c0[i])
end
@objective(model, Min, 0.0)
optimize!(model)
println("LP status = ", termination_status(model))
