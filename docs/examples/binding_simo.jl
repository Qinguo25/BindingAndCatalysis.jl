# From the repository root:
#   julia --project=. --threads=1 docs/examples/binding_simo.jl
using BindingAndCatalysis

model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)
paths = SIMOPaths(model, :qS)
conditions = get_conditional_slice_types(paths)
feasible_ids = findall(c -> c.feasible, conditions)
generic_ids = findall(c -> c.feasible && c.full_dimensional, conditions)
@assert !isempty(feasible_ids)

# One matrix per path: rows are successive regimes; columns are [S,C].
orders = get_RO_paths(paths, feasible_ids; observe_x=[:S, :C])
@assert all(matrix -> size(matrix, 2) == 2, orders)

# Select the same common fixed parameters for a path and a finite sweep.
# Projected order is qK_symbol(paths) == [:qE,:K].
fixed_log = [-1.0, -2.0] # qE=0.1, K=0.01
matching_path_ids = filter(collect(eachindex(conditions))) do id
    C, C0, nullity = get_C_C0_nullity(paths, id)
    condition_contains(C, C0, nullity, fixed_log; tol=1e-8)
end
@assert !isempty(matching_path_ids)
sweep_orders = get_RO_paths(paths, matching_path_ids; observe_x=[:S, :C])

# Independent finite binding solutions at those fixed parameters, scanning qS.
logqS = collect(range(-3.0, 3.0; length=13))
logx = hcat([qK2x(model, [s; fixed_log]; input=:log, output=:log)
             for s in logqS]...)
@assert size(logx) == (3, 13)

println("fixed-parameter order = ", qK_symbol(paths))
println("candidate / feasible / generic path counts = ",
        (length(conditions), length(feasible_ids), length(generic_ids)))
println("reaction-order matrix sizes = ", size.(orders))
println("fixed log vector / matching path IDs = ", (fixed_log, matching_path_ids))
println("reaction orders for this sweep = ", sweep_orders)
println("finite sweep size (species, samples) = ", size(logx))
println("first feasible path support = ", get_polyhedron(paths, first(feasible_ids)))
