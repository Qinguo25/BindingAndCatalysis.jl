# From the repository root:
#   julia --project=. --threads=1 docs/examples/fiber_geometry.jl
using BindingAndCatalysis

model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)

# Ambient coordinates: log10([qS,qE,K]). Vary qS and qE; fix K.
chart = FiberChart(3, [1, 2])
problem = FiberProblem(model, chart; parameter_chart=:qK)
fiber = fiber_at(problem, [-1.0])  # log10(K)=-1
point = fiber.offset + chart.variation.basis * [0.0, -1.0]
@assert ambient_dimension(problem) == 3
@assert fiber_dimension(problem) == 2
@assert base_dimension(problem) == 1
@assert isapprox(point, [0.0, -1.0, -1.0])
@assert isapprox(chart.quotient_map * point, fiber.base_point)

# General linear subspaces have a geometry representation too.
variation = VariationSubspace(reshape([1.0, 1.0, 0.0], 3, 1))
diagonal_problem = FiberProblem(model, variation; parameter_chart=:qK)
@assert fiber_dimension(diagonal_problem) == 1

println("ambient / fiber / base dimensions = ",
        (ambient_dimension(problem), fiber_dimension(problem), base_dimension(problem)))
println("fiber representative = ", fiber.offset)
println("point on fiber = ", point)
println("general linear quotient size = ", size(diagonal_problem.chart.quotient_map))
# These geometry objects do not enumerate 2D slice types or path chambers.
