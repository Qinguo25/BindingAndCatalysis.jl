# Dimensionless errors in all physical equations. Each balance uses its own
# flux scale, so a fast independent cycle cannot hide a slow cycle's residual.
function _finite_root_residuals(cn::SteadyStateCatalysis, x, v, w, K)
    binding = norm(cn.bn.N * log10.(x) - log10.(K), Inf)
    conservation = norm(log10.(cn.w_matrix * x) - log10.(w), Inf)
    flux_balance = 0.0
    for row in cn.balance_rows
        columns, coefficients = findnz(cn.Γ[row, :])
        rates = v[columns]
        terms = coefficients .* (rates ./ maximum(rates))
        flux_balance = max(flux_balance, abs(sum(terms)) / sum(abs, terms))
    end
    return (; binding, conservation, flux_balance)
end

# At fixed w and K, the independent original totals z=q[rows] are coordinates
# on q₀ + im Γ. Report J in linear z units. Its log-coordinate representative
# is similar at a steady state and avoids comparing differently sized pools.
function _finite_root_diagnostics(cn::SteadyStateCatalysis, x, v, rows)
    s = length(rows)
    if s == 0
        return (; jacobian=zeros(0, 0), eigenvalues=ComplexF64[],
                det_sign=1, stability=:stable)
    end
    unavailable = (; jacobian=missing, eigenvalues=missing, det_sign=missing,
                     stability=:indeterminate)
    pool_rows = vcat(cn.bn.L[rows, :], cn.w_matrix)
    totals = pool_rows * x
    all(t -> isfinite(t) && t > 0, totals) || return unavailable
    fractions = (Matrix(pool_rows) .* transpose(x)) ./ totals
    M = vcat(fractions, Matrix(cn.bn.N))
    size(M, 1) == size(M, 2) || return unavailable
    binding_condition = cond(M)
    isfinite(binding_condition) && binding_condition < inv(sqrt(eps())) || return unavailable
    H = M \ Matrix{Float64}(I, size(M, 1), s)

    z = totals[1:s]
    turnover = (Matrix(cn.Γ[rows, :]) .* transpose(v)) ./ z
    Jlog = turnover * (cn.Π * H)
    jacobian = (z .* Jlog) ./ transpose(z)
    # Derivatives of nearly cancelling fluxes can be tiny even when the
    # individual derivatives are large. Use their sum as a scale, with no
    # absolute rate floor. A uniformly slow system keeps its classification.
    scale = opnorm(abs.(turnover) * (abs.(cn.Π) * abs.(H)), Inf)
    if !all(isfinite, jacobian) || !isfinite(scale)
        return unavailable
    elseif iszero(scale)
        return (; jacobian, eigenvalues=zeros(ComplexF64, s),
                det_sign=missing, stability=:indeterminate)
    end
    scaled = Jlog ./ scale
    spectrum = eigen(scaled)
    eigenvalues = ComplexF64.(spectrum.values) .* scale
    roundoff = max(sqrt(eps()), 16 * size(M, 1) * eps() * binding_condition)
    det_sign = minimum(svdvals(scaled)) > roundoff ? Int(last(logabsdet(scaled))) : missing
    spectral_tol = roundoff * cond(spectrum.vectors)
    leading = maximum(real, spectrum.values)
    stability = if leading > spectral_tol
        :unstable
    elseif leading < -spectral_tol
        :stable
    else
        :indeterminate
    end
    return (; jacobian, eigenvalues, det_sign, stability)
end
