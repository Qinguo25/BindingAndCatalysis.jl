using BindingAndCatalysis
using LinearAlgebra
using StatsBase
using Polyhedra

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
println("perms: ", length(regs))

lk = [1.0, 0.0, 2.0]     # log10 K12, K13, K23  (K12=10, K13=1, K23=100)

function xsec_present(v, Q, lk)
    C, C0 = get_C_C0_qK(v)
    C1 = Matrix(Float64.(C))[:, 1:2]
    c0 = Matrix(Float64.(C))[:, 3] .* Q .+ Matrix(Float64.(C))[:, 4:6] * lk .+ C0
    return !isempty(get_polyhedron(C1, c0, v.nullity))
end

Qs = collect(range(-8, 8, step=0.05))
S_of_Q = Dict{Float64,Set{Vector{Int}}}()
for Q in Qs
    S_of_Q[Q] = Set([get_perm(m3, v.idx) for v in regs if xsec_present(v, Q, lk)])
end

# distinct cross-section sets, in Q order
uniq = Vector{Pair{Float64,Set{Vector{Int}}}}()
for Q in Qs
    s = S_of_Q[Q]
    if isempty(uniq) || uniq[end][2] != s
        push!(uniq, Q => s)
    end
end
println("distinct cross-section sets: ", length(uniq))
total = 0
for (k, (Q, s)) in enumerate(uniq)
    Q2 = k < length(uniq) ? uniq[k+1][1] : Qs[end]
    len = round(Q2 - Q, digits=2)
    global total += length(s)
    println("Q = ", round(Q, digits=2), " .. ", round(Q2, digits=2), "  |S| = ", length(s))
    flush(stdout)
end
println("sum of |S(Q)| over intervals = ", total, "   (N(3) should be 16)")

# Q -> -inf limit: the face set
println("face set (Q = -8): ", sort(collect(S_of_Q[-8.0])))
println("face set (Q = 8):  ", sort(collect(S_of_Q[8.0])))
