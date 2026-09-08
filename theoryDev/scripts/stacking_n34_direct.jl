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

function q_interval(v, lk, dir)   # dir = 1 (max Q) or -1 (min Q)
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
    if st == MOI.INFEASIBLE
        return NaN, :infeasible
    elseif st != MOI.OPTIMAL
        return NaN, st
    end
    val = value(Q)
    (abs(val) >= 49.9) && (val = dir == 1 ? -Inf : Inf)
    return val, :ok
end

for n in [3, 4]
    m = build_dimer_model(n)
    find_all_regimes!(m)
    regs = m.BindRegimes.vertices_data
    rK = n*(n-1)÷2
    lk = Float64.([ (k-1) + rand() for k in 1:rK ])    # generic increasing-order K
    println("=== n = ", n, "  (", length(regs), " perms) ===")
    intervals = Dict{Vector{Int},Tuple{Float64,Float64}}()
    nan_perms = Vector{Vector{Int}}()
    for v in regs
        qmin, st1 = q_interval(v, lk, 1)      # minimize Q
        qmax, st2 = q_interval(v, lk, -1)     # maximize Q
        (isnan(qmax) || isnan(qmin)) && (push!(nan_perms, get_perm(m, v.idx)); continue)
        if qmax >= qmin - 1e-6
            intervals[get_perm(m, v.idx)] = (qmin, qmax)
        end
    end
    println("perms with nonempty Q-interval: ", length(intervals), "  (LP-failed: ", length(nan_perms), ")")
    rawvals = vcat([lo for (lo,hi) in values(intervals) if lo > -1e9],
                   [hi for (lo,hi) in values(intervals) if hi < 1e9])
    crit = Float64[]
    for v in sort(rawvals)
        (isempty(crit) || v - crit[end] > 1e-3) && push!(crit, v)
    end
    println("critical Q values: ", round.(crit, digits=3))
    total = 0
    for q0 in crit
        entering = [p for (p, (lo, hi)) in intervals if abs(lo - q0) < 1e-3]
        total += length(entering)
        if q0 > -50 && q0 < 50
            println("Q = ", round(q0, digits=3), "  entering: ", length(entering))
        end
    end
    face = [p for (p, (lo, hi)) in intervals if lo < -1e9]
    println("face set size (Q -> -inf): ", length(face), "  -> recurrence N = ", length(face) + total,
            "   (expected: ", n == 3 ? 16 : "61 or 62", ")")
    flush(stdout)
end
