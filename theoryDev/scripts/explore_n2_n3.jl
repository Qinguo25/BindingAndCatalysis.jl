using BindingAndCatalysis
using Graphs
using LinearAlgebra
using StatsBase

function build_dimer_model(n::Int; K_sym=nothing)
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
    K_sym = isnothing(K_sym) ? [Symbol("K", i, j) for i in 1:n for j in (i+1):n] : K_sym
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

println("==================== n = 2 ====================")
m2 = build_dimer_model(2)
find_all_regimes!(m2)
regs2 = m2.BindRegimes.vertices_data
println("n_regimes = ", length(regs2))
for v in regs2
    P, P0 = get_P_P0(v)
    Cx, C0x = get_C_C0_x(v)
    CqK, C0qK = get_C_C0_qK(v)
    println("perm=", v.perm, "  asym=", v.is_asymptotic, "  nullity=", v.nullity,
            "  max|P0|=", maximum(abs, P0), "  max|C0x|=", maximum(abs, C0x),
            "  size(CqK)=", size(CqK), "  max|C0qK|=", maximum(abs, C0qK))
end
gx = get_neighbor_graph_x(m2)
println("x-neighbor graph: nv=", nv(gx), " ne=", ne(gx))
println("qK-neighbor graph (edges): ", collect(edges(get_neighbor_graph_qK(m2))))

println("slice checks (logK=0):")
for (la, lb) in [(-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (1.0, 2.0), (0.0, 0.0)]
    p = assign_regime_qK(m2, [la, lb, 0.0]; input_logspace=true)
    println("  logtA=$la logtB=$lb  -> perm=", p)
end

println("==================== n = 3 ====================")
m3 = build_dimer_model(3)
find_all_regimes!(m3)
regs3 = m3.BindRegimes.vertices_data
println("n_regimes = ", length(regs3))
println("asymptotic count = ", count(v -> v.is_asymptotic, regs3))
println("nullity histogram = ", sort(collect(countmap(v.nullity for v in regs3))))
println("perms (sorted):")
for v in sort(regs3, by=v -> (v.perm[1], v.perm[2], v.perm[3]))
    println("  perm=", v.perm, "  asym=", v.is_asymptotic, "  null=", v.nullity)
end
println("x-neighbor graph: nv=", nv(get_neighbor_graph_x(m3)))
gq3 = get_neighbor_graph_qK(m3)
println("qK-neighbor graph: nv=", nv(gq3), " ne=", ne(gq3))

println("all 27 configs: feasible?")
perm3 = Dict(v.perm => true for v in regs3)
for f1 in 1:3, f2 in 1:3, f3 in 1:3
    key = [f1, f2, f3]
    col = [["A1","D12","D13"][f1], ["A2","D12","D23"][f2], ["A3","D13","D23"][f3]]
    println("  f=", key, " -> ", col, "  feasible=", haskey(perm3, key))
end
