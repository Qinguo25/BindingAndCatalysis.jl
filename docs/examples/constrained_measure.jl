# From the repository root:
#   julia --project=. --threads=1 docs/examples/constrained_measure.jl
using BindingAndCatalysis

model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)
constraints = parameter_constraints(model; inequalities=[(:qS, :>=, :qE)])
analysis = analyze_regimes(model; constraints=constraints)
id = assign_regime_qK_index(model, [0.0, -1.0, -1.0]; input=:log,
                             asymptotic_only=false)

# One region, conditional on qS >= qE, inside a finite log10 box.
# The box bounds are in analysis.parameter_coordinates.reduced_symbols order.
axes = analysis.parameter_coordinates.reduced_symbols
logbox = (fill(-3.0, length(axes)), fill(3.0, length(axes)))
estimate = calc_R(analysis; regimes=[id], box=logbox, samples=10_000, rng_seed=7)
@assert !ismissing(estimate.R)
@assert 0 <= estimate.R <= 1
@assert abs(estimate.R - 2/3) < 5 * estimate.error

println("independent log axes = ", axes)
println("selected catalog ID = ", id)
println("finite-box conditional fraction = ", estimate.R)
println("sampling error / status = ", (estimate.error, estimate.status))
println("95% interval = ", estimate.diagnostics.confidence_intervals.union)
println("accepted / proposed = ",
        (estimate.diagnostics.allowed_samples, estimate.diagnostics.samples))
