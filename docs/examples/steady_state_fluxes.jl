# Run from the repository root with julia --project=. docs/examples/steady_state_fluxes.jl
using BindingAndCatalysis
using LinearAlgebra

# A ⇌ B ⇌ C, with one first-order rate per reaction and no fast binding.
model = Bnc(
    N=zeros(Int, 0, 3), L=Matrix{Int}(I, 3, 3),
    x_sym=[:A, :B, :C], q_sym=[:qA, :qB, :qC],
    Γ=[-1 1 0 0; 1 -1 -1 1; 0 0 1 -1],
    Π=[1 0 0; 0 1 0; 0 1 0; 0 0 1],
    v_sym=[:AB, :BA, :BC, :CB], k_sym=[:kAB, :kBA, :kBC, :kCB],
    active_fluxes=[:AB, :BA],
)

# C is fixed and A+B is conserved. Each regime chooses A or B to dominate A+B.
regimes = get_steady_state_regimes(model)
@assert length(regimes) == 2
parameters = wKk_symbol(model)
println("Conserved totals and parameter order: ", w_symbol(model), ", ", parameters)
for rate_ratio in (0.01, 100.0)
    # Set conserved totals and other rates to 1, so kAB/kBA = rate_ratio.
    z = zeros(length(parameters))
    z[findfirst(==(:kAB), parameters)] = log10(rate_ratio)
    regime = only(matching_steady_state_regimes(model; logwKk=z))
    H, h = get_affine_wKk2x(regime)
    A, B, C = exp10.(H * z + Float64.(h))
    @assert B/A ≈ rate_ratio && max(A, B) ≈ 1 && C ≈ 1
    println("kAB/kBA = ", rate_ratio, ", dominant term in A+B = ", first(dominance_labels(regime).w).source)
end

# dx/dt = 1 + x^2 - k*x. Only the loss rate k is free.
fold_model = Bnc(
    N=zeros(Int, 0, 1), L=ones(Int, 1, 1), x_sym=[:x],
    Γ=[1 1 -1], Π=reshape([0, 2, 1], 3, 1), F=reshape([0, 0, 1], 3, 1),
    k_sym=[:k], v_sym=[:inflow, :gain, :loss],
)
# At k=1.5 both dominance approximations apply, although x^2-1.5*x+1 has no real root.
cells = matching_steady_state_regimes(fold_model; logwKk=[log10(1.5)])
@assert length(cells) == 2
@assert sort([only(dominance_labels(r).f_plus).source_index for r in cells]) == [1, 2]
show_condition_wKk(first(cells); log_space=false)
report = steady_state_regime_graph(fold_model)
@assert only(values(report.walls)).kind == :fold
i, j = only(keys(report.walls))
wall_image = steady_state_wall_image(report, i, j)
@assert [0.0] in wall_image && !([0.5] in wall_image)
# One path turns at the dominance fold. Both monotone parts cover log10(k) >= 0.
fold_slice = steady_state_simo(fold_model; input=:k, logwKk=[0.0])
path, fold = only(fold_slice.paths), only(fold_slice.folds)
@assert length(fold_slice.monotone_parts) == 2 && fold.path_id == path.id
@assert fold.input == 0
at_three = steady_state_simo_responses(fold_slice, log10(3))
@assert sort([exp10(Float64(only(r.logx))) for r in at_three.responses]) ≈ [1/3, 3]
@assert all(r -> r.path_ids == [path.id], at_three.responses)
at_fold = only(steady_state_simo_responses(fold_slice, 0).responses)
@assert only(at_fold.logx) == 0 && at_fold.path_ids == [path.id]
@assert Set(at_fold.monotone_part_ids) == Set(fold.monotone_part_ids)

# Their projected images overlap completely, so the allowed volume is counted once.
box = ([-1.0], [1.0])
for selected in ([first(cells)], cells)
    coverage = calc_R(fold_model; regimes=selected, box=box, method=:deterministic)
    @assert coverage.R ≈ 0.5
end

# X+Y ⇌ C with constant inflow and first-order loss of each free species.
# qX=X+C and qY=Y+C can both be dominated by the same complex.
inflow_outflow = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1], x_sym=[:X, :Y, :C], q_sym=[:qX, :qY],
    Γ=[1 -1 0 0; 0 0 1 -1], Π=[0 0 0; 1 0 0; 0 0 0; 0 1 0],
)
cell = only(get_steady_state_regimes(inflow_outflow))
@assert regime_stability(cell) == :stable

# Closed two-species model with T=A+B. The four fluxes have rates
# k1*B, k2*A, k3*A^2*B, k4*A^3. Each transfers one unit from B to A or back.
cubic = Bnc(
    N=zeros(Int, 0, 2), L=[1 0; 0 1], x_sym=[:A, :B], q_sym=[:qA, :qB],
    Γ=[1 -1 1 -1; -1 1 -1 1], Π=[0 1; 1 0; 2 1; 3 0], w_sym=[:T],
)
result = finite_steady_states(cubic; w=[100.0], k=[0.06, 10.94, 0.06, 0.94])
roots = sort(result.roots; by=r -> r.x[1])
@assert result.completeness == :numerically_complete
@assert all(r -> r.isolation == :isolated, roots)
@assert [r.x[1] for r in roots] ≈ [1, 2, 3]
@assert [r.x[2] for r in roots] ≈ [99, 98, 97]
@assert getproperty.(roots, :det_sign) == [-1, 1, -1]
@assert getproperty.(roots, :stability) == [:stable, :unstable, :stable]
println("Path status = ", result.completeness)
for r in roots
    println("x = ", r.x, ", det sign = ", r.det_sign, ", stability = ", r.stability)
end
