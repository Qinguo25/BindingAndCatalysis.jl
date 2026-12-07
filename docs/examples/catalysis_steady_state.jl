# From the repository root:
#   julia --project=. --threads=1 docs/examples/catalysis_steady_state.jl
using BindingAndCatalysis
using LinearAlgebra

# S+E ⇌ C1; P+E ⇌ C2; C1 -> P+E; C2 -> S+E.
# Initial totals: qS=S+C1, qP=P+C2, qE=E+C1+C2.
model = Bnc(
    N=[1 0 1 -1 0; 0 1 1 0 -1],
    L=[1 0 0 1 0; 0 1 0 0 1; 0 0 1 1 1],
    x_sym=[:S, :P, :E, :C1, :C2],
    q_sym=[:qS, :qP, :qE], K_sym=[:K1, :K2],
)
update_catalysis!(model;
    Π=[1 0; 0 1], x_picked=[:C1, :C2],
    Γ=[1 -1; -1 1], q_picked=[:qP, :qS],
    k_sym=[:k1, :k2], v_sym=[:v1, :v2], w_sym=[:qTS],
)
@assert q_symbol(model) == [:qS, :qP, :qE]
@assert wKk_symbol(model) == [:qTS, :qE, :K1, :K2, :k1, :k2]

# qTS=qS+qP=1, qE=0.1, K1=K2=0.1, k1=k2=1.
parameter_values = Dict(:qTS=>1.0, :qE=>0.1, :K1=>0.1, :K2=>0.1,
                        :k1=>1.0, :k2=>1.0)
logwKk = [log10(parameter_values[s]) for s in wKk_symbol(model)]

# Construct full binding parameters by their current names.
function state_at(qP)
    values = merge(parameter_values, Dict(:qS=>parameter_values[:qTS]-qP, :qP=>qP))
    logqK = [log10(values[s]) for s in qK_symbol(model)]
    logx = qK2x(model, logqK; input=:log, output=:log)
    @assert norm(qK2x_residual(model, logx, logqK; input=:log), Inf) < 1e-7
    return exp10.(logx)
end
function flux_residual(qP)
    x = state_at(qP)
    v1 = parameter_values[:k1] * x[locate_sym_x(model, :C1)]
    v2 = parameter_values[:k2] * x[locate_sym_x(model, :C2)]
    return v1 - v2  # dqP/dt, in concentration/time units
end

# Scalar bracketing for this example, not a general BNC root finder.
lo, hi = 0.01, 0.99
@assert flux_residual(lo) > 0 && flux_residual(hi) < 0
for _ in 1:32
    mid = (lo + hi) / 2
    if flux_residual(mid) > 0
        global lo = mid
    else
        global hi = mid
    end
end
qPstar = (lo + hi) / 2
@assert isapprox(qPstar, 0.5; atol=1e-7)
@assert abs(flux_residual(qPstar)) < 1e-8

# Physical initial totals [qS, qP, qE], in the original binding order.
trajectory = simulate_catalysis_trajectory(model;
    q0=[0.9, 0.1, 0.1], K=[0.1, 0.1], k=[1.0, 1.0],
    tspan=(0.0, 100.0), saveat=0.0:5.0:100.0)
@assert trajectory.diagnostics.successful && trajectory.diagnostics.reached_final_time
@assert isapprox(trajectory.q[2, end], qPstar; atol=1e-5)

# Add substrate to qS at t=1. Binding re-equilibrates at the new totals.
step = simulate_catalysis_trajectory(model;
    q0=[0.5, 0.5, 0.1], K=[0.1, 0.1], k=[1.0, 1.0],
    total_steps=[1.0 => [0.2, 0.0, 0.0]], tspan=(0.0, 2.0), saveat=0.5)
before, after = findall(==(1.0), step.t)
@assert step.q[:, after] - step.q[:, before] ≈ [0.2, 0.0, 0.0]
@assert model.L * step.x[:, after] ≈ step.q[:, after]

# The steady-state regimes choose dominant terms in w and in flux balances.
regular = get_steady_state_regimes(model; singular=false)
probe = [0.3, -0.7, -1.2, -0.8, 0.2, -0.1]
matches = matching_steady_state_regimes(model; logwKk=probe, max_nullity=0)
regime = first(matches)
regime_id = get_idx(regime)
Ccondition, C0condition, nullity = get_C_C0_nullity_wKk(regime)
@assert nullity == 0
@assert condition_contains(Ccondition, C0condition, nullity, probe; tol=1e-8)
H, H0 = get_affine_wKk2x(regime)
@assert size(H) == (5, 6)

# The dominant balance sets the two catalytic fluxes equal.
probe_logx = H*probe + Float64.(H0)
@assert isapprox(probe_logx[4] + probe[5], probe_logx[5] + probe[6]; atol=1e-10)

println("q / wKk order = ", (q_symbol(model), wKk_symbol(model)))
println("finite qP steady state = ", qPstar)
println("finite steady-state x = ", state_at(qPstar))
println("finite catalytic residual = ", flux_residual(qPstar))
println("trajectory size / final qP = ", (size(trajectory.q), trajectory.q[2,end]))
println("trajectory diagnostics = ", trajectory.diagnostics)
println("regular BNC count / state map size = ", (length(regular), size(H)))
println("admitted nonzero probe / BNC regime ID = ", (probe, regime_id))
