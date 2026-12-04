export regime_stability

const _DEFAULT_STABILITY_MAX_VERTICES = 256

"""
    regime_stability(rgm::SteadyStateRegime; max_vertices=256) -> Symbol

Classify the slow dynamics at a positive steady state sufficiently deep in
this dominance regime. Returns `:stable`, `:unstable`, or `:unknown`.
The classification is conditional on such a state existing. A zero-dimensional
slow leaf is stable. In three or more dimensions, `max_vertices` limits the
common diagonal Lyapunov test. Set it to zero to skip that test.
"""
function regime_stability(rgm::SteadyStateRegime;
                          max_vertices::Integer=_DEFAULT_STABILITY_MAX_VERTICES)::Symbol
    max_vertices >= 0 || throw(ArgumentError("max_vertices must be nonnegative."))
    cn = rgm.network
    binding = physical_binding(cn.bn)
    L, N = big.(binding.L), big.(binding.N)
    W, B = big.(cn.w_matrix), big.(cn.conservation_matrix)
    all(>=(0), nonzeros(L)) && all(>=(0), nonzeros(W)) || return :unknown
    iszero(N * transpose(L)) && W == B * L && iszero(B * big.(cn.Γ)) || return :unknown

    fixed = size(W, 1) + size(N, 1)
    n = size(L, 2)
    r = n - fixed
    if iszero(cn.Γ)
        return r == 0 && !iszero(_det_sign_exact(vcat(W, N))) ? :stable : :unknown
    end
    # Start with every w and binding equation. The remaining pivot rows must
    # also give independent coordinates among the physical balance rows of Γ.
    pivots = rgm.independent_rows
    r > 0 && length(pivots) == n && pivots[1:fixed] == 1:fixed || return :unknown
    rows = cn.balance_rows[pivots[(fixed + 1):end] .- fixed]
    _, independent = rref_exact(Matrix{Rational{BigInt}}(transpose(cn.Γ[rows, :])))
    length(independent) == r || return :unknown

    # Physical binding orthogonality fixes this orientation throughout the
    # positive orthant. Use the actual conserved rows before taking their
    # dominance limit in the numerator.
    orientation = _det_sign_exact(vcat(W, N, L[rows, :]))
    iszero(orientation) && return :unknown
    M = lu(Matrix{Rational{BigInt}}(rgm.A[pivots, :]); check=false)
    issuccess(M) || return :unknown
    sign_det_minus_J = (isodd(r) ? -1 : 1) * sign(det(M)) * orientation
    sign_det_minus_J < 0 && return :unstable
    r == 1 && return :stable
    r >= 3 && iszero(max_vertices) && return :unknown

    # U maps a change in the selected log flux balances to log species at
    # fixed w,K. Each original total contributes a convex combination of U's
    # species rows, together with a positive time scale in each coordinate.
    E = zeros(Rational{BigInt}, n, r)
    for i in 1:r
        E[fixed + i, i] = 1
    end
    U = M \ E
    supports = [findall(>(0), binding.L[i, :]) for i in rows]
    if r == 2
        endpoints = (U[j, i] for (i, support) in enumerate(supports) for j in support)
        all(<(0), endpoints) && return :stable
        all(>(0), endpoints) && return :unstable
        return :unknown
    end
    return DStable._common_diagonal_certificate(U, supports, max_vertices) ? :stable : :unknown
end
