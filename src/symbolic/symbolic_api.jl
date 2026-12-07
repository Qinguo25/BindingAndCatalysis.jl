function show_condition_x(args...; remove_h_redundancy::Bool=false, kwargs...)
    return _render_condition_from(
        get_C_C0_x(args...; remove_h_redundancy=remove_h_redundancy),
        x_sym(args...);
        kwargs...,
    )
end
function show_condition_qK(args...; remove_h_redundancy::Bool=false, kwargs...)
    return _render_condition_from(
        get_C_C0_nullity_qK(args...; remove_h_redundancy=remove_h_redundancy),
        qK_sym(args...);
        kwargs...,
    )
end
show_condition(args...; kwargs...) = show_condition_qK(args...; kwargs...)

function show_condition_path(
    Bnc::Bnc, path::AbstractVector{<:Integer}, change_qK; kwargs...
)
    poly = _calc_polyhedra_for_path(Bnc, path, change_qK)
    syms = (x -> deleteat!(x, locate_sym_qK(Bnc, change_qK)))(copy(qK_sym(Bnc)))
    return show_condition_poly(poly; syms=syms, kwargs...)
end

function show_condition_path(grh::SIMOPaths, pth_idx; kwargs...)
    poly = get_polyhedron(grh, pth_idx)
    return show_condition_poly(poly; syms=qK_sym(grh), kwargs...)
end

function show_expression_x(args...; kwargs...)
    rgm = get_binding_regime(args...; kwargs...)
    bn = get_binding_network(rgm)
    if is_singular(rgm)
        @error "The regime is singular. The expression is not valid."
    end
    _render_expression_from(get_H_H0(rgm), x_sym(bn), qK_sym(bn); kwargs...)
end

function show_expression_x(rgm::SteadyStateRegime; kwargs...)
    return _render_expression_from(get_affine_wKk2x(rgm), x_sym(rgm), wKk_sym(rgm); kwargs...)
end

function show_expression_qK(args...; kwargs...)
    bn = get_binding_network(args...)
    _render_expression_from(get_M_M0(args...), qK_sym(bn), x_sym(bn); kwargs...)
end

function show_dominant_condition(args...; kwargs...)
    bn = get_binding_network(args...)
    _render_expression_from(get_P_P0(args...), q_sym(bn), x_sym(bn); kwargs...)
end

@inline _dominance_text(expr) = replace(sprint(show, MIME"text/plain"(), expr), '\n' => ' ')

function _dominance_entry(target, source, source_index, coefficient)
    expression = coefficient * source
    text = _dominance_text(target) * " ≃ " * _dominance_text(expression)
    return (; target, source, source_index, coefficient, expression, text)
end

function _dominance_entries(targets, sources, perm, coefficients)
    return [_dominance_entry(targets[i], sources[j], j, coefficients[i, j])
            for (i, j) in enumerate(perm)]
end

"""
    dominance_labels(rgm::BindRegime)

Return the binding permutation and the weighted dominant species of each total
in `q`. Entries include their symbolic `target`, `source`, `source_index`,
`coefficient`, dominant `expression`, and display `text`.
"""
function dominance_labels(rgm::BindRegime)
    model = get_binding_network(rgm)
    perm = get_binding_perm(rgm)
    q = _dominance_entries(q_sym(model), x_sym(model), perm, model.L)
    return (;
        binding_index=get_idx(rgm), catalysis_index=nothing,
        binding_perm=perm, catalysis_perm=nothing,
        q, f_plus=NamedTuple[], f_minus=NamedTuple[],
    )
end

"""
    dominance_labels(rgm::SteadyStateRegime)

Return `regime_index` and the weighted dominant terms in `w`, `f_plus` and
`f_minus`. Flux entries identify their original reaction column (`source_index`)
and physical binding total (`balance_row`, `balance_total`). Both flux groups
use positive coefficient magnitudes.
"""
function dominance_labels(rgm::SteadyStateRegime)
    cn = rgm.network
    binding = cn.bn
    w = _dominance_entries(cn.w_sym, binding.x_sym, rgm.w_perm, cn.w_matrix)
    function flux_labels(name, winners)
        return map(cn.balance_rows, winners) do row, original
            j = searchsortedfirst(cn.active_fluxes, original)
            entry = _dominance_entry(Symbolics.variable(name, row), cn.v_sym[j], original,
                                     abs(cn.Γ[row, j]))
            return (; entry..., balance_row=row, balance_total=binding.q_sym[row])
        end
    end
    return (; regime_index=rgm.idx, w, f_plus=flux_labels(Symbol("f⁺"), rgm.flux_pos),
            f_minus=flux_labels(Symbol("f⁻"), rgm.flux_neg))
end

show_conservation(Bnc::Bnc) = Bnc.q_sym .~ Bnc.L * Bnc.x_sym
function show_equilibrium(Bnc::Bnc; kwargs...)
    return show_expression_mapping(
        Bnc.N, zeros(Int, Bnc.r), Bnc.K_sym, Bnc.x_sym; kwargs...
    )
end

"""
    show_catalysis_dynamics(model)

Return the time derivative of each original binding total. Each active flux
uses its kinetic orders, rate-parameter mapping, and multiplicative prefactor.
"""
function show_catalysis_dynamics(model::Bnc)
    cn = get_catalysis_network(model)
    fluxes = handle_log_weighted_sum(hcat(cn.Π, cn.F), xk_sym(model), cn.F0)
    derivative = Symbolics.Differential(Symbolics.variable(:t))
    return derivative.(q_sym(model)) .~ cn.Γ * fluxes
end

function show_condition_xk(rgm::SteadyStateRegime; remove_h_redundancy::Bool=false, kwargs...)
    return _render_condition_from(
        get_C_C0_nullity_xk(rgm; remove_h_redundancy), xk_sym(rgm); kwargs...
    )
end

function show_condition_wKk(rgm::SteadyStateRegime; remove_h_redundancy::Bool=false, kwargs...)
    return _render_condition_from(
        get_C_C0_nullity_wKk(rgm; remove_h_redundancy), wKk_sym(rgm); kwargs...
    )
end
show_condition(rgm::SteadyStateRegime; kwargs...) = show_condition_wKk(rgm; kwargs...)
show_consistency_condition(args...; kwargs...) = show_condition_wKk(args...; kwargs...)

function show_interface(
    Bnc::Bnc, from, to; lhs_idx::Union{Nothing, Integer}=nothing, kwargs...
)
    C, C0 = get_interface(Bnc, from, to)
    if isnothing(lhs_idx)
        return show_condition_poly(C, C0, 1; syms=qK_sym(Bnc), kwargs...)
    else
        return solve_sym_expr(C, C0, qK_sym(Bnc), lhs_idx; kwargs...)
    end
end
