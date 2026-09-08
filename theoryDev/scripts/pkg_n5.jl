using BindingAndCatalysis
using LinearAlgebra
using StatsBase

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

m5 = build_dimer_model(5)
find_all_regimes!(m5)
regs = m5.BindRegimes.vertices_data
println("n=5 package regime count = ", length(regs))
println("nullity histogram = ", sort(collect(countmap(v.nullity for v in regs))))
