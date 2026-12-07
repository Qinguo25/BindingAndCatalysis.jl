# The first rows of the stored steady equations are log(w,K) = A*log(x) + offset.
# Appending the rate identity gives the full affine map in the original chart.
function _steady_target_sizes(rgm::SteadyStateRegime)
    nk = size(rgm.C_xk, 2) - size(rgm.A, 2)
    return size(rgm.B, 2) - nk, nk
end

function _steady_target_slope(rgm::SteadyStateRegime)
    nwK, nk = _steady_target_sizes(rgm)
    return blockdiag(rgm.A[1:nwK, :], sparse(I, nk, nk))
end

function _steady_target_offset(rgm::SteadyStateRegime)
    nwK, nk = _steady_target_sizes(rgm)
    return vcat(rgm.offset[1:nwK], zeros(ExactLogExpr, nk))
end

function _steady_project_poly(rgm, source, target_offset; canonicalize::Bool=true)
    image = Polyhedra.translate(_steady_target_slope(rgm) * source, target_offset)
    canonicalize && _poly_normalize!(image)
    return image
end

function _steady_parameter_poly(rgm::SteadyStateRegime, log_primes; canonicalize::Bool=true)
    source = _steady_source_poly(rgm, log_primes)
    target_offset = _steady_offsets(_steady_target_offset(rgm), log_primes)
    return _steady_project_poly(rgm, source, target_offset; canonicalize)
end

function _steady_target_tangent(rgm::SteadyStateRegime, tangent)
    return _steady_target_slope(rgm) * Matrix{Rational{BigInt}}(tangent)
end

function _steady_target_dimension(rgm::SteadyStateRegime, tangent)
    _, pivots = rref_exact(_steady_target_tangent(rgm, tangent))
    return length(pivots)
end

# Choose any transverse tangent column, oriented into the source cell.
function _steady_inward_image(rgm, tangent, inward)
    margins = transpose(tangent) * Rational{BigInt}.(inward)
    j = findfirst(!iszero, margins)
    isnothing(j) && throw(ArgumentError("The supplied normal is constant on the source cell."))
    return vec(_steady_target_tangent(rgm, tangent[:, j:j])) .* sign(margins[j])
end

# At a true shared facet the two parameter maps agree on the entire wall,
# including the affine offsets, since tied winners give the same w. Compare
# the two inward directions in the quotient by the tangent of the wall image.
function _steady_wall_projection(left, right, T_left, T_right, T_wall, inward_left, inward_right)
    wall = _steady_target_tangent(left, T_wall)
    basis, pivots = rref_exact(permutedims(wall))
    a = _steady_inward_image(left, T_left, inward_left)
    b = _steady_inward_image(right, T_right, inward_right)
    for (i, pivot) in enumerate(pivots)
        row = @view basis[i, :]
        a .-= a[pivot] .* row
        b .-= b[pivot] .* row
    end

    wall_image_dim = length(pivots)
    image_dims = (wall_image_dim + !iszero(a), wall_image_dim + !iszero(b))
    collapsed = [rgm.idx for (rgm, dim) in zip((left, right), image_dims) if dim == wall_image_dim]
    kind = if !isempty(collapsed)
        :collapse
    else
        i = findfirst(!iszero, a)
        ratio = b[i] / a[i]
        if b != ratio * a
            :distinct_hulls
        else
            ratio > 0 ? :fold : :through
        end
    end
    return (; image_dims, wall_image_dim, collapsed, kind)
end
