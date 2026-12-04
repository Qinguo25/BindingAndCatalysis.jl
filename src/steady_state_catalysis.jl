export SteadyStateCatalysis, physical_binding

"""
    SteadyStateCatalysis

Catalytic steady-state definition in the original binding coordinates. Columns
of `Γ` and rows of `Π` refer to `active_fluxes` in the input reaction order.
The matrix `conservation_matrix` maps the original binding totals to `w`,
and `w_matrix = conservation_matrix * bn.L` maps species to the same totals.
"""
struct SteadyStateCatalysis <: AbstractBnc
    bn::Bnc
    owner::Bnc
    active_fluxes::Vector{Int}
    balance_rows::Vector{Int}
    Γ::SparseMatrixCSC{Int,Int}
    Π::SparseMatrixCSC{Int,Int}
    F::SparseMatrixCSC{Rational{Int},Int}
    F0::Vector{ExactLogExpr}
    conservation_matrix::SparseMatrixCSC{Int,Int}
    w_matrix::SparseMatrixCSC{Int,Int}
    w_sym::Vector{Num}
    k_sym::Vector{Num}
    v_sym::Vector{Num}
end

function SteadyStateCatalysis(bn::Bnc, owner::Bnc, inputs, active_fluxes, new_w_names)
    (; Γ, Π, F, F0, k_sym, v_sym, row_totals) = inputs
    selected = if isnothing(active_fluxes)
        collect(axes(Γ, 2))
    else
        ids = Int[locate_sym(v_sym, v) for v in active_fluxes]
        all(in(axes(Γ, 2)), ids) && allunique(ids) ||
            throw(ArgumentError("active_fluxes must identify distinct reaction columns."))
        sort!(ids)
    end
    rate_columns = findall(vec(any(!iszero, F[selected, :]; dims=1)))
    i, j, values = findnz(Γ[:, selected])
    changes = sparse(row_totals[i], j, values, bn.d, length(selected))
    affected = findall(vec(any(!iszero, changes; dims=2)))
    untouched = setdiff(1:bn.d, affected)
    kernel, _ = left_nullspace_integer(changes[affected, :])
    kernel = _positive_conservation_basis(kernel, bn.L[affected, :])
    n_new = size(kernel, 2)
    names = isnothing(new_w_names) ? Symbolics.variables(:w, 1:n_new) : new_w_names
    length(names) == n_new || throw(DimensionMismatch(
        "w_sym must name the $n_new new conserved combinations of affected totals.",
    ))
    B = spzeros(Int, n_new + length(untouched), bn.d)
    B[1:n_new, affected] = transpose(kernel)
    for (i, q) in enumerate(untouched)
        B[n_new + i, q] = 1
    end
    W = B * bn.L
    all(>=(0), W) && all(vec(any(!iszero, W; dims=2))) || throw(ArgumentError(
        "Each conserved total w must admit a nonzero, nonnegative species row for logarithmic dominance.",
    ))
    return SteadyStateCatalysis(bn, owner, selected, affected, changes, Π[selected, :],
        F[selected, rate_columns], F0[selected], B, W, vcat(names, bn.q_sym[untouched]),
        k_sym[rate_columns], v_sym[selected])
end

_steady_catalysis(cn::SteadyStateCatalysis) = cn
_steady_catalysis(cn::CatalysisData) = cn.physical
_steady_catalysis(model::Bnc) = _steady_catalysis(get_catalysis_network(model))

"""
Original binding model in physical input q coordinates. Use the returned
binding chart for queries and numerical solves. Apply catalytic definition
changes to the model which owns the chart.
"""
physical_binding(model::Bnc) = isnothing(model.catalysis) ? model : _steady_catalysis(model).bn
