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
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

m3 = build_dimer_model(3)
find_all_regimes!(m3)
d = 3

function present_at(v, lk)
    C, C0 = get_C_C0_qK(v)
    C1 = Matrix(Float64.(C))[:, 1:d]
    C2 = Matrix(Float64.(C))[:, (d+1):end]
    c0 = C2 * lk .+ C0
    return !isempty(get_polyhedron(C1, c0, v.nullity))
end

lk = [-1.0, 0.0, 1.0]

v = get_regime(m3, [1, 2, 6])
println("[1,2,6] present at ranking 1: ", present_at(v, lk), "  (expected true)")

v0 = get_regime(m3, [1, 2, 3])
println("[1,2,3] present at ranking 1: ", present_at(v0, lk), "  (expected true)")

for p in ([1,2,6], [1,2,5], [1,4,5], [4,2,3], [4,4,3])
    vv = get_regime(m3, p)
    println(p, "  present=", present_at(vv, lk))
end

z = [0.0, 0.0, -2.0, lk...]
println("assign_regime_qK(0,0,-2,lk) = ", assign_regime_qK(m3, z; input_logspace=true))
z2 = [-2.0, -2.0, -2.0, lk...]
println("assign_regime_qK(-2,-2,-2,lk) = ", assign_regime_qK(m3, z2; input_logspace=true))
