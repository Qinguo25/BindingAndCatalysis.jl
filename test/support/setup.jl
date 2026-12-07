using BindingAndCatalysis
using LinearAlgebra
using Random
using SparseArrays
using Test

function minimal_model()
    N = [1 1 -1]
    x_sym = [:E, :S, :C]
    q_sym = [:tE, :tS]
    K_sym = [:K]
    return Bnc(; N=N, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

function sparse_singular_model()
    L = sparse(
        [1, 2, 3, 4, 4, 1, 3, 4, 2, 4], [1, 2, 3, 3, 4, 5, 5, 5, 6, 6], ones(Int, 10), 4, 6
    )
    N = sparse([1, 2, 1, 2, 1, 2], [1, 2, 3, 4, 5, 6], [1, 1, 1, 1, -1, -1], 2, 6)
    return Bnc(; L=L, N=N)
end

function minimal_catalysis_model()
    model = minimal_model()
    update_catalysis!(model; Γ=[1 -1], Π=[1 0 0; 0 1 0], q_picked=[:tE], k_sym=[:k1, :k2])
    return model
end

function offset_catalysis_model()
    model = minimal_model()
    update_catalysis!(
        model; Γ=[2 1 -1], Π=[1 0 0; 0 1 0; 0 0 1], q_picked=[:tE], k_sym=[:k1, :k2, :k3]
    )
    return model
end

function notebook_model2()
    N = [
        1 1 -1 0 0
        1 0 1 -1 0
        0 1 0 1 -1
    ]
    return Bnc(; N=N)
end

function cdn3_small_model()
    N = [
        1 1 0 -1 0 0
        0 1 1 0 -1 0
        1 0 1 0 0 -1
    ]
    return Bnc(; N=N)
end

function clique5_binding_model()
    N = [
        1 1 0 0 0 -1 0 0 0 0 0 0 0 0 0
        1 0 1 0 0 0 -1 0 0 0 0 0 0 0 0
        1 0 0 1 0 0 0 -1 0 0 0 0 0 0 0
        1 0 0 0 1 0 0 0 -1 0 0 0 0 0 0
        0 1 1 0 0 0 0 0 0 -1 0 0 0 0 0
        0 1 0 1 0 0 0 0 0 0 -1 0 0 0 0
        0 1 0 0 1 0 0 0 0 0 0 -1 0 0 0
        0 0 1 1 0 0 0 0 0 0 0 0 -1 0 0
        0 0 1 0 1 0 0 0 0 0 0 0 0 -1 0
        0 0 0 1 1 0 0 0 0 0 0 0 0 0 -1
    ]
    x_sym = [:A, :B, :C, :D, :E, :ab, :ac, :ad, :ae, :bc, :bd, :be, :cd, :ce, :de]
    q_sym = [:tA, :tB, :tC, :tD, :tE]
    K_sym = [:K12, :K13, :K14, :K15, :K23, :K24, :K25, :K34, :K35, :K45]
    return Bnc(; N=N, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

function _scalar_flux_balance(stoichiometry, orders, rates; kwargs...)
    return Bnc(; N=zeros(Int, 0, 1), L=ones(Int, 1, 1),
        Γ=permutedims(stoichiometry), Π=reshape(orders, :, 1), F=rates, kwargs...)
end

# Exact toy supports retain real source identities while isolating parameter
# geometry from the network's own dominance conditions.
function _toy_regime_analysis(Cs, C0s; domain_C=zeros(0, size(first(Cs), 2)), domain_C0=Float64[])
    B = BindingAndCatalysis
    model = minimal_model()
    dimension = size(first(Cs), 2)
    F = Matrix{Float64}(I, length(qK_symbol(model)), length(qK_symbol(model)))[:, 1:dimension]
    coordinates = parameter_coordinates(model; coordinates=:qK, F,
        reduced_symbols=[Symbol(:y, i) for i in 1:dimension])
    constraints = parameter_constraints(coordinates; C=domain_C, C0=domain_C0)
    sources = B.AbstractRegime[get_binding_regimes(model)[1:length(Cs)]...]
    restricted = RestrictedRegime[]
    for (source, C, C0) in zip(sources, Cs, C0s)
        combined_C = vcat(C, domain_C)
        combined_C0 = vcat(C0, domain_C0)
        poly = get_polyhedron(combined_C, combined_C0)
        rr = B._restriction_result(source, constraints,
            combined_C, combined_C0, 0, poly, :ok;
            strict_feasible=true, strict_asymptotic=true)
        push!(restricted, B._with_analysis_version(rr, 1))
    end
    return RegimeAnalysis(model, sources, constraints, restricted,
        getfield(model, :_definition_revision), UInt64(1), Dict{Any, Any}())
end
