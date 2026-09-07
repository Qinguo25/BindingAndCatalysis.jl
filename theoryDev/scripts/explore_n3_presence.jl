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
regs3 = m3.BindRegimes.vertices_data
d, r = 3, 3

println("=== 1. missing perms among the 27 configs ===")
all27 = [[f1, f2, f3] for f1 in [1, 4, 5], f2 in [2, 4, 6], f3 in [3, 5, 6]]
have = Set(v.perm for v in regs3)
miss = [p for p in all27 if !(p in have)]
println("missing: ", miss)

function present_at_CqK(C, C0, logK, nullity)
    C1 = Matrix(Float64.(C))[:, 1:d]
    C2 = Matrix(Float64.(C))[:, (d+1):end]
    c0 = C2 * logK .+ C0
    return !isempty(get_polyhedron(C1, c0, nullity))
end

println("=== 2. presence table over the 6 rankings (package perms) ===")
rankings = [[-1.0, 0.0, 1.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0],
            [0.0, 1.0, -1.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0]]
println("logK order in rows: [K12, K13, K23]")
for (t, lk) in enumerate(rankings)
    println("ranking ", t, " logK=", lk)
    pres = Int[]
    for v in regs3
        C, C0 = get_C_C0_qK(v)
        if present_at_CqK(C, C0, lk, v.nullity)
            push!(pres, v.idx)
        end
    end
    println("  present: ", length(pres), "/", length(regs3), "  perms=",
            [get_perm(m3, i) for i in pres])
end

println("=== 3. manual C_qK for the missing (cyclic) perms ===")
function manual_CqK(N, L, perm)
    n = size(N, 2)
    r = size(N, 1)
    d = size(L, 1)
    Cx = zeros(Float64, 0, n)
    C0 = Float64[]
    for i in 1:d
        options = [i; findall(!iszero, L[i, (d+1):end]) .+ d]
        chosen = perm[i]
        others = filter(x -> x != chosen, options)
        for o in others
            c = zeros(Float64, n)
            c[chosen] = 1.0
            c[o] = -1.0
            push!(C0, 0.0)
            Cx = vcat(Cx, c')
        end
    end
    P = zeros(Int, d, n)
    for i in 1:d
        P[i, perm[i]] = 1
    end
    M = vcat(P, N)
    H = inv(Matrix(Float64.(M)))
    H0 = zeros(Float64, n)
    CqK = Cx * H
    C0qK = C0 .+ Cx * H0
    return CqK, C0qK, Cx, C0
end

for p in miss
    CqK, C0qK, Cx, C0 = manual_CqK(N3, L3, p)
    P = zeros(Int, 3, 6)
    for i in 1:3
        P[i, p[i]] = 1
    end
    println("perm=", p, "  det(M)=", det(Matrix(Float64.(vcat(P, N3)))))
    for (t, lk) in enumerate(rankings)
        println("  ranking ", t, " logK=", lk, "  present=", present_at_CqK(CqK, C0qK, lk, 0))
    end
end

println("=== 4. ghost-face test: slice at logt3 = -50, ranking logK=(-1,0,1) ===")
lk = [-1.0, 0.0, 1.0]
countmap2 = Dict{Tuple{Int,Int},Int}()
row3choices = Dict{Int,Int}()
for la in range(-4, 4, length=81), lb in range(-4, 4, length=81)
    p = assign_regime_qK(m3, [la, lb, -50.0, lk...]; input_logspace=true)
    key = (p[1] == 1 ? 1 : p[1] == 4 ? 12 : 13, p[2] == 2 ? 2 : p[2] == 4 ? 12 : 23)
    countmap2[key] = get(countmap2, key, 0) + 1
    row3choices[p[3]] = get(row3choices, p[3], 0) + 1
end
println("(row1,row2)-pattern counts: ", sort(collect(countmap2)))
println("row3 choice counts (3=monomer,5=D13,6=D23): ", sort(collect(row3choices)))
