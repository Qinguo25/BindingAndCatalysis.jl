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
regimes = get_bnc_regimes(model)
@assert length(regimes) == 2
parameters = wKk_symbol(model)
println("Conserved totals and parameter order: ", w_symbol(model), ", ", parameters)
for rate_ratio in (0.01, 100.0)
    # Set conserved totals and other rates to 1, so kAB/kBA = rate_ratio.
    z = zeros(length(parameters))
    z[findfirst(==(:kAB), parameters)] = log10(rate_ratio)
    regime = only(r for r in regimes if condition_contains(get_C_C0_nullity_wKk(r)..., z))
    H, h = get_affine_wKk2x(regime)
    A, B, C = exp10.(H * z + Float64.(h))
    @assert B/A ≈ rate_ratio && max(A, B) ≈ 1 && C ≈ 1
    println("kAB/kBA = ", rate_ratio, ", dominant term in A+B = ", A > B ? :A : :B)
end
