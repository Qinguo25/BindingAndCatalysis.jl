# From the repository root:
#   julia --project=. --threads=1 docs/examples/binding_equilibrium.jl
using BindingAndCatalysis
using LinearAlgebra

# Species order: [S, E, C].  S + E ⇌ C, K = S*E/C.
# Rows of L define qS = S + C and qE = E + C, in that order.
model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)

logqK = [0.0, -1.0, -1.0]  # qS=1, qE=0.1, K=0.1
logx = qK2x(model, logqK; input=:log, output=:log)
x = exp10.(logx)
residual = qK2x_residual(model, logx, logqK; input=:log)

# Independent finite-equilibrium check from the quadratic conservation law.
qS, qE, K = exp10.(logqK)
C = 2qS*qE / (qS + qE + K + sqrt((qS + qE + K)^2 - 4qS*qE))
expected_x = [qS - C, qE - C, C]
@assert isapprox(x, expected_x; rtol=1e-7)
@assert norm(residual, Inf) < 1e-8
@assert isapprox(x2qK(model, logx; input=:log, output=:log), logqK; atol=1e-8)

# Finite logarithmic derivative: rows [S,E,C], columns [qS,qE,K].
J = logder_x_qK(model; x=logx, input=:log)
@assert size(J) == (3, 3)

id = assign_regime_qK_index(model, logqK; input=:log, asymptotic_only=false)
regime = get_binding_regime(model, id)
@assert !is_singular(regime)
H, H0 = get_affine_qK2x(regime)
logx_approx = H * logqK + H0

println("x order = ", x_symbol(model))
println("qK order = ", qK_symbol(model))
println("finite x = ", x)
println("residual infinity norm = ", norm(residual, Inf))
println("finite derivative size = ", size(J))
println("dominance approximation x = ", exp10.(logx_approx))
println("affine map sizes = ", (size(H), size(H0)))
println("selected contributions = ", dominance_labels(regime).q)
