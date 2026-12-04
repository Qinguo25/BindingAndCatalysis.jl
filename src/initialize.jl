#========================================================================================#
# Binding network construction
#========================================================================================#

"""
    Bnc(; N=nothing, L=nothing, x_sym=nothing, q_sym=nothing, K_sym=nothing,
        Γ=nothing, Π=nothing, F=nothing, F0=nothing, k_sym=nothing,
        v_sym=nothing, w_sym=nothing, x_picked=nothing, q_picked=nothing, qcat=nothing, active_fluxes=nothing) -> Bnc

Construct a binding network model from stoichiometry (`N`) or conservation (`L`)
matrices and optional symbol metadata. Catalysis data can be attached through
`Γ`, `Π`, `k_sym`, `v_sym`, `w_sym`, `x_picked`, `q_picked`, and `qcat`.

# Keyword Arguments

  - `N`: Stoichiometry matrix (reactions × species).
  - `L`: Conservation matrix (totals × species).
  - `x_sym`: Symbols for species concentrations.
  - `q_sym`: Symbols for total concentrations.
  - `K_sym`: Symbols for binding constants.
  - `Γ`: Catalysis change matrix in qK space.
  - `Π`: Catalysis index and coefficient matrix. If omitted while `Γ` and
    `x_picked` are supplied, defaults to the identity on the picked species.
  - `F`, `F0`: Optional affine constraints on old catalysis rate constants,
    `log k_old = F * log k + F0`.
  - `k_sym`: Symbols for catalysis rate constants.
  - `v_sym`: Symbols for catalysis fluxes.
  - `w_sym`: Names of new conserved combinations. Unaffected binding totals
    retain their names, including those given a zero row in `Γ`.
  - `x_picked`: Picked species for catalysis flux monomials.
  - `q_picked`: Binding totals in the row order of `Γ`. Required for a
    compressed matrix. A full matrix defaults to the current `q_sym` order.
  - `qcat`: Optional independent dynamical totals for trajectories and the
    dynamic regime catalog. Omitting this keyword selects steady-state analysis.
  - `active_fluxes`: Indices or names of reactions participating in steady
    state. The default includes every reaction. Use an empty vector to turn
    off catalysis while keeping the original binding totals.

# Returns

  - A `Bnc` model with derived matrices and caches initialized.
"""
function Bnc(;
    N=nothing, L=nothing, x_sym=nothing, q_sym=nothing, K_sym=nothing, kwargs...
)::Bnc
    # If N is not provided, derive it from L; otherwise validate row rank.
    N = isnothing(N) ? N_from_L(L) : N
    row_idx = independent_row_idx(N)
    old_r = size(N, 1)
    r = length(row_idx)

    if isnothing(L)
        if r != old_r
            @warn "N has been reduced from $old_r to $r rows because rows were linearly dependent."
            N = N[row_idx, :] # reduce N to independent rows
            if !isnothing(K_sym) && length(K_sym) == old_r
                K_sym = K_sym[row_idx]
            end
        end
        L = L_from_N(N)
    else # L is provided
        if r != old_r && old_r + size(L, 1) == size(N, 2)
            @warn "N is not full row rank and can't be reduced; numerical issues could happen."
        end
    end

    r, n = size(N)
    d = size(L, 1)

    x_sym = isnothing(x_sym) ? Symbolics.variables(:x, 1:n) : name_converter(x_sym)
    q_sym = isnothing(q_sym) ? Symbolics.variables(:q, 1:d) : name_converter(q_sym)
    K_sym = isnothing(K_sym) ? Symbolics.variables(:K, 1:r) : name_converter(K_sym)

    model = Bnc{Int}(N, L, x_sym, q_sym, K_sym, nothing)
    _warn_if_free_energy_qK2x_disabled(model)
    update_catalysis!(model; kwargs...)
    return model
end

#========================================================================================#
# qK2x method selection
#========================================================================================#

function _free_energy_qK2x_allowed(model::Bnc; tol::Real=0)
    residual = dropzeros(model.L * transpose(model.N))
    if tol <= 0
        return nnz(residual) == 0
    end
    nz = nonzeros(residual)
    return isempty(nz) || maximum(abs.(nz)) <= tol
end

_default_method(model::Bnc) = _free_energy_qK2x_allowed(model) ? :free_energy : :homotopy

function _resolve_qK2x_method(model::Bnc, method::Union{Symbol, Nothing})
    resolved = isnothing(method) ? _default_method(model) : method
    return if (resolved === :free_energy && !_free_energy_qK2x_allowed(model))
        :homotopy
    else
        resolved
    end
end

function _warn_if_free_energy_qK2x_disabled(model::Bnc)
    _free_energy_qK2x_allowed(model) && return nothing
    @warn "L * N' is nonzero; qK2x defaults to :homotopy and :free_energy requests are redirected to :homotopy for this model."
    return nothing
end

#========================================================================================#
# Catalysis initialization
#========================================================================================#

"""
    update_catalysis!(bnc::Bnc; Γ=nothing, Π=nothing, F=nothing, F0=nothing, k_sym=nothing, v_sym=nothing, w_sym=nothing, x_picked=nothing, q_picked=nothing, qcat=nothing, active_fluxes=nothing) -> nothing

Attach or update catalysis data on a `Bnc` model in-place.

Failed updates restore the previous definition, conservation-coordinate order,
catalogs, helpers, diagnostics, and definition revision. Existing analyses stay
valid after a rejected update. Successful updates invalidate old analyses as
usual. Definition updates must not run concurrently with reads or enumeration.

# Arguments

  - `bnc`: Binding network model to update.

# Keyword Arguments

  - `Γ`: Catalysis change matrix in qK space.
  - `Π`: Catalysis index and coefficient matrix. If omitted while `Γ` and
    `x_picked` are supplied, defaults to the identity on the picked species.
  - `F`, `F0`: Optional affine constraints on old catalysis rate constants,
    `log k_old = F * log k + F0`.
  - `k_sym`: Symbols for catalysis rate constants.
  - `v_sym`: Symbols for catalysis fluxes, where `log v = Π log x + F log k + F0`.
  - `w_sym`: Names of new conserved combinations. Unaffected binding totals
    retain their names, including those given a zero row in `Γ`.
  - `x_picked`: Picked species for catalysis flux monomials.
  - `q_picked`: Binding totals in the row order of `Γ`. Required for a
    compressed matrix. A full matrix defaults to the current `q_sym` order.
  - `qcat`: Optional independent dynamical totals for trajectories and the
    dynamic regime catalog. Omitting this keyword selects steady-state analysis.
  - `active_fluxes`: Indices or names of reactions participating in steady
    state. The default includes every reaction. Use an empty vector to turn
    off catalysis while keeping the original binding totals.

# Returns

  - `nothing`. The supplied `bnc` is updated in-place.
"""
function update_catalysis!(
    model::Bnc;
    Γ::Union{<:AbstractMatrix{Int}, Nothing}=nothing,
    Π::Union{<:AbstractMatrix{Int}, Nothing}=nothing,
    F::Union{<:AbstractMatrix{<:Real}, Nothing}=nothing,
    F0::Union{<:AbstractVector{<:Real}, Nothing}=nothing,
    k_sym::Union{<:AbstractVector, Nothing}=nothing,
    v_sym::Union{<:AbstractVector, Nothing}=nothing,
    w_sym::Union{<:AbstractVector, Nothing}=nothing,
    x_picked::Union{<:AbstractVector, Nothing}=nothing,
    q_picked::Union{<:AbstractVector, Nothing}=nothing,
    qcat::Union{<:AbstractVector, Nothing}=nothing,
    active_fluxes::Union{<:AbstractVector, Nothing}=nothing,
)
    if isnothing(Γ) && isnothing(Π)
        isnothing(qcat) && isnothing(active_fluxes) ||
            throw(ArgumentError("Provide Γ when specifying qcat or active_fluxes."))
        return nothing
    elseif isnothing(Γ)
        throw(ArgumentError("You shall provide Γ when providing Π."))
    elseif isnothing(Π)
        isnothing(x_picked) && throw(
            ArgumentError(
                "You shall provide Π, or provide x_picked so Π can default to the identity on picked species.",
            ),
        )
        n_flux = size(Γ, 2)
        length(x_picked) == n_flux || throw(
            ArgumentError(
                "When Π is omitted, length(x_picked) must match the number of catalysis fluxes, got $(length(x_picked)) and $n_flux.",
            ),
        )
        Π = Matrix{Int}(I, n_flux, n_flux)
    end

    Π = if isnothing(x_picked)
        Π
    else
        x_idx = locate_sym_x.(Ref(model), x_picked)
        Π2 = zeros(Int, size(Π, 1), model.n)
        for (i, x) in enumerate(x_idx)
            Π2[:, x] .= Π[:, i]
        end
        Π2
    end

    inputs = _catalysis_inputs(model, Γ, Π, F, F0, k_sym, v_sym, q_picked)
    w_sym = isnothing(w_sym) ? nothing : name_converter(w_sym)
    if isnothing(qcat)
        model.catalysis isa CatalysisData && throw(ArgumentError(
            "Construct a fresh binding model for steady-state analysis: this dynamic model has already replaced its original conservation rows.",
        ))
        cn = SteadyStateCatalysis(model, inputs, active_fluxes, w_sym)
        model.catalysis = cn
        model._definition_revision += UInt64(1)
        _remove_regime_data!(model)
        return nothing
    end
    isnothing(active_fluxes) || throw(ArgumentError("Choose active_fluxes for steady-state analysis or qcat for dynamics."))

    # A dynamic attachment can replace conservation rows in place. Restore
    # aliases and existing analyses if a later validation or solve fails.
    previous = (
        fields=ntuple(i -> getfield(model, i), fieldcount(typeof(model))),
        L=copy(model.L), q_sym=copy(model.q_sym), diagnostics=copy(model._diagnostics),
    )
    try
        model.catalysis = CatalysisData(model, inputs, qcat, w_sym)
        _warn_if_free_energy_qK2x_disabled(model)
    catch
        for i in eachindex(previous.fields)
            setfield!(model, i, previous.fields[i])
        end
        # Restore the original mutable objects too: callers may retain aliases.
        copyto!(model.L, previous.L)
        copyto!(model.q_sym, previous.q_sym)
        empty!(model._diagnostics)
        merge!(model._diagnostics, previous.diagnostics)
        rethrow()
    end
    return nothing
end

#========================================================================================#
# Catalysis-induced conservation basis repair
#========================================================================================#

function _catalysis_inputs(bn, Γ, Π, F, F0, k_sym, v_sym, q_picked)
    nv = size(Γ, 2)
    size(Π) == (nv, bn.n) || throw(ArgumentError("Π must have one row per flux and one column per species."))
    row_totals = isnothing(q_picked) ? collect(1:bn.d) : _catalysis_q_indices(bn, q_picked, :q_picked)
    length(row_totals) == size(Γ, 1) || throw(ArgumentError(
        "Provide one q_picked total per Γ row, or a full Γ in q_sym order.",
    ))
    F = isnothing(F) ? sparse(I, nv, nv) : sparse(F)
    size(F, 1) == nv || throw(ArgumentError("F must have one row per catalysis flux."))
    rational(x) = x isa Union{Integer,Rational} ? Rational{Int}(x) : rationalize(Int, x; tol=1e-10)
    F = rational.(F)
    offset(x) = x isa ExactLogExpr ? x : ExactLogExpr(rational(x))
    F0 = isnothing(F0) ? zeros(ExactLogExpr, nv) : ExactLogExpr[offset(x) for x in F0]
    length(F0) == nv || throw(ArgumentError("F0 must have one entry per catalysis flux."))
    k_sym = isnothing(k_sym) ? Symbolics.variables(:k, 1:size(F, 2)) : name_converter(k_sym)
    v_sym = isnothing(v_sym) ? Symbolics.variables(:v, 1:nv) : name_converter(v_sym)
    length(k_sym) == size(F, 2) || throw(ArgumentError("k_sym must name one rate per F column."))
    length(v_sym) == nv || throw(ArgumentError("v_sym must name one flux per Γ column."))
    return (; Γ=sparse(Γ), Π=sparse(Π), F, F0, k_sym, v_sym, row_totals)
end

function _catalysis_q_indices(bn::Bnc, totals, keyword)
    indices = Int[locate_sym(bn.q_sym, q) for q in totals]
    all(i -> 1 <= i <= bn.d, indices) && allunique(indices) ||
        throw(ArgumentError("`$keyword` must identify distinct binding totals in q_sym."))
    return indices
end

function fix_bn_catalysis!(bn::Bnc, new_ord::Vector{Int}, L_Γ::AbstractMatrix{Int}, w_sym)
    bn._definition_revision += UInt64(1)
    d_dep = size(L_Γ, 2)
    d_cat_full = size(L_Γ, 1)
    d_cat = d_cat_full - d_dep

    if new_ord != collect(1:length(new_ord))
        _change_q_L_order!(bn, new_ord)

        @info "q is reordered to make catalysis-involving species first"
    end

    if d_dep > 0
        L_Γ = _positive_conservation_basis(L_Γ, bn.L[1:d_cat_full, :])
        L_w = L_Γ' * bn.L[1:d_cat_full, :]

        @info "New conservation forms as catalysis involves"
        old_q_sym = copy(bn.q_sym[1:d_cat_full])
        w_names = isnothing(w_sym) ? Symbolics.variables(:w, 1:d_dep) : w_sym
        for j in 1:d_dep
            terms = String[]
            for i in 1:d_cat_full
                coeff = L_Γ[i, j]
                coeff == 0 && continue
                qname = string(old_q_sym[i])
                term = if coeff == 1
                    qname
                elseif coeff == -1
                    "-" * qname
                else
                    string(coeff) * "*" * qname
                end
                push!(terms, term)
            end
            relation = isempty(terms) ? "0" : join(terms, " + ")
            @info "$(w_names[j]) = $relation"
        end
        # Rename the dependent q block and replace its conservation rows with L_w.
        bn.q_sym[(d_cat + 1):d_cat_full] = w_names
        @assert all(L_w .>= 0) "L_w should be non-negative"
        bn.L[(d_cat + 1):d_cat_full, :] = L_w
    end

    dropzeros!(bn.L)
    _remove_regime_data!(bn) # remove the cached regime data, since the regimes will be changed.
    _rebuild_helper!(bn) # rebuild the helper parameters since L has been changed.
    return L_Γ
end

#========================================================================================#
# Cache invalidation and lazy helpers
#========================================================================================#

@inline function _change_q_L_order!(bn::Bnc, new_ord::Vector{Int})
    bn.q_sym[1:length(new_ord)] = bn.q_sym[new_ord]
    return bn.L[1:length(new_ord), :] = bn.L[new_ord, :]
end

# If Gaussian elimination yields signed totals, the cone of coefficients
# t with (basis' * L)' * t ≥ 0 gives every admissible nonnegative species row.
function _positive_conservation_basis(basis, L)
    W = basis' * L
    all(>=(0), W) && return basis
    T = Rational{BigInt}
    constraints = -T.(Matrix(W'))
    cone = Polyhedra.polyhedron(Polyhedra.hrep(constraints, zeros(T, size(W, 2))), CDDLib.Library(:exact))
    candidates = [Vector{T}(ray.a) for ray in Polyhedra.rays(cone)]
    isempty(candidates) && throw(ArgumentError("No nonnegative basis exists for the catalytic conserved totals."))
    coefficients = hcat(candidates...)
    _, independent = rref_exact(coefficients)
    length(independent) == size(basis, 2) || throw(ArgumentError(
        "The nonnegative conserved totals do not span the catalytic conservation space.",
    ))
    return hcat(map(independent) do j
        v = primitive_integer(basis * coefficients[:, j])
        any(<(0), v' * L) ? -v : v
    end...)
end

@inline function _rebuild_helper!(bn::Bnc)
    bn.direction = _det_sign_exact([bn.L; bn.N]) # recalculate the direction, since L has been changed.
    bn.IntegrationHelper = nothing # lazily rebuild integration helper on first numerical integration.
    bn._L_helper = _build_matrix_helper(bn.L)
    return nothing
end

@inline function _integration_helper!(bn::Bnc)
    helper = bn.IntegrationHelper
    if !isnothing(helper)
        return helper
    end

    lock(bn._integration_helper_lock)
    try
        helper = bn.IntegrationHelper
        if isnothing(helper)
            helper = calc_integration_helper(bn.L, bn.N)
            bn.IntegrationHelper = helper
        end
        return helper
    finally
        unlock(bn._integration_helper_lock)
    end
end

@inline function _remove_regime_data!(bn::Bnc)
    bn.BindRegimes = nothing
    bn.BncRegimes = nothing
    bn.vertices_graph = nothing
    bn._vertices_Nρ_inv_dict = nothing
    bn._regimes_affine_ready = false
    empty!(bn._diagnostics)
    return nothing
end

#========================================================================================#
# Display helpers
#========================================================================================#

function _print_bnc_summary(io::IO, model::Bnc; final_newline::Bool=true)
    println(io, "----------Binding Network Summary:-------------")
    println(io, "Number of species (n): ", model.n)
    println(io, "Number of conserved quantities (d): ", model.d)
    println(io, "Number of reactions (r): ", model.r)
    println(io, "L matrix: ", repr(model.L))
    println(io, "N matrix: ", repr(model.N))
    direction_label = if model.direction > 0
        "forward"
    elseif model.direction < 0
        "backward"
    else
        "singular/undefined"
    end
    println(io, "Direction of binding reactions: ", direction_label)
    println(io, "Catalysis involved: ", isnothing(model.catalysis) ? "No" : "Yes")
    println(io, "Regimes constructed: ", is_bind_regimes_built(model) ? "Yes" : "No")

    if is_bind_regimes_built(model)
        regimes = _bind_regimes_data(model)
        regime_counts = Dict{Tuple{Bool, Bool}, Int}()
        for rgm in regimes
            key = (rgm.is_asymptotic, rgm.nullity > 0)
            regime_counts[key] = get(regime_counts, key, 0) + 1
        end
        println(io, "Number of regimes: ", length(regimes))
        println(io, "  - Invertible + Asymptotic: ", get(regime_counts, (true, false), 0))
        println(io, "  - Singular +  Asymptotic: ", get(regime_counts, (true, true), 0))
        println(
            io, "  - Invertible +  Non-Asymptotic: ", get(regime_counts, (false, false), 0)
        )
        println(
            io, "  - Singular +  Non-Asymptotic: ", get(regime_counts, (false, true), 0)
        )
    end

    if final_newline
        println(io, "-----------------------------------------------")
    else
        print(io, "-----------------------------------------------")
    end
    return nothing
end

"""
    summary(bnc::Bnc) -> String

Print a summary of a binding network model to standard output.
"""
function summary(model::Bnc)
    _print_bnc_summary(stdout, model; final_newline=true)
    return nothing
end

"""
    show(io::IO, ::MIME"text/plain", bnc::Bnc)

Pretty-print a `Bnc` model in plain text contexts.
"""
function show(io::IO, ::MIME"text/plain", bnc::Bnc)
    return _print_bnc_summary(io, bnc; final_newline=false)
end
