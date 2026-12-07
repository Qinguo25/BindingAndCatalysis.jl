export SteadyStateCatalysis

function SteadyStateCatalysis(bn::Bnc, inputs, active_fluxes, new_w_names)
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
    return SteadyStateCatalysis{typeof(bn)}(bn, selected, affected, changes, Π[selected, :],
        F[selected, rate_columns], F0[selected], B, W, vcat(names, bn.q_sym[untouched]),
        k_sym[rate_columns], v_sym[selected])
end

_steady_catalysis(cn::SteadyStateCatalysis) = cn
_steady_catalysis(model::Bnc) = get_catalysis_network(model)
