using BindingAndCatalysis
using LinearAlgebra
using StatsBase
using JuMP
using Clarabel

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

using MathOptInterface
const MOI = MathOptInterface

Qs = collect(range(-8, 8, step=0.05))
println("per-perm presence over Q (regular perms only):")
for v in regs
    v.nullity == 0 || continue
    pres = [lp_present(v, Q, lk) for Q in Qs]
    runs = 0
    inrun = false
    for p in pres
        if p && !inrun
            runs += 1; inrun = true
        elseif !p
            inrun = false
        end
    end
    println("  ", get_perm(m3, v.idx), "  present=", count(pres), "/", length(Qs), "  runs=", runs)
    flush(stdout)
end
