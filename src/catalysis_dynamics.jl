export catalysis_logx, trajectory_matrix, simulate_catalysis_trajectory

"""Return the saved trajectory as a matrix with one column per time point."""
trajectory_matrix(states::AbstractMatrix) = states
trajectory_matrix(states) = isempty(states) ? zeros(0, 0) : stack(states)

"""
    TimecurveParam

Cache container for catalysis time-course integration.
"""
struct TimecurveParam{V <: Vector{Float64}, SV <: SubArray}
    logk::V
    x_scaled::V
    q_scaled::V
    logv::V
    v_scaled::V
    qdot_scaled::V
    rhs::V
    M::SparseMatrixCSC{Float64, Int}
    M_lu::SparseArrays.UMFPACK.UmfpackLU{Float64, Int}
    M_top::SV
end

"""
    get_catalysis_param(model, k) -> TimecurveParam

Build buffers for the full species ODE in the original physical coordinates.
"""
function get_catalysis_param(model::Bnc, k)
    cn = get_catalysis_network(model)
    bn = cn.bn
    helper = _integration_helper!(bn)
    length(k) == size(cn.F, 2) || throw(DimensionMismatch(
        "Expected $(size(cn.F, 2)) independent rates in k_symbol order.",
    ))
    all(v -> isfinite(v) && v > 0, k) || throw(ArgumentError("k must be positive and finite."))
    logk = cn.F * log10.(Float64.(k)) + Float64.(cn.F0)
    x_scaled = Vector{Float64}(undef, bn.n)
    q_scaled = Vector{Float64}(undef, bn.d)
    logv = Vector{Float64}(undef, size(cn.Γ, 2))
    v_scaled = similar(logv)
    qdot_scaled = similar(q_scaled)
    rhs = zeros(Float64, bn.n)
    M = copy(helper._LN_sparse)
    M_lu = lu(M; check=false)
    M_top = @view M.nzval[helper._LN_top_idx]
    return TimecurveParam(
        logk, x_scaled, q_scaled, logv, v_scaled, qdot_scaled, rhs, M, M_lu, M_top
    )
end

"""
    get_catalysis_ode(model) -> Function

Return the in-place RHS used by `catalysis_logx`.
"""
function get_catalysis_ode(model::Bnc)
    cn = get_catalysis_network(model)
    bn = cn.bn
    helper = _integration_helper!(bn)
    L_nzval = Float64.(helper._LN_sparse.nzval[helper._LN_top_idx])

    function f(du, u, p::TimecurveParam, t)
        (; logk, x_scaled, q_scaled, logv, v_scaled, qdot_scaled, rhs, M, M_lu, M_top) = p
        if isempty(logv)
            fill!(du, 0.0)
            return nothing
        end
        mul!(logv, cn.Π, u)
        logv .+= logk

        u_shift = maximum(u)
        @. x_scaled = exp10(u - u_shift)
        mul!(q_scaled, bn.L, x_scaled)
        @. q_scaled = max(q_scaled, 1e-300)
        @. M_top = L_nzval * x_scaled[helper._LN_top_cols] / q_scaled[helper._LN_top_rows]

        lu!(M_lu, M; check=false)
        issuccess(M_lu) || error("Catalysis logx Jacobian is singular at t=$t.")

        v_shift = maximum(logv)
        @. v_scaled = exp10(logv - v_shift)
        mul!(qdot_scaled, cn.Γ, v_scaled)

        fill!(rhs, 0.0)
        scale = exp10(v_shift - u_shift) / log(10.0)
        @views @. rhs[1:bn.d] = scale * qdot_scaled / q_scaled

        ldiv!(du, M_lu, rhs)
        any(!isfinite, du) && error("Catalysis ODE produced non-finite du at t=$t.")
        return nothing
    end
end

"""
    catalysis_logx(bnc, logx0, tspan; k, alg=nothing, reltol=1e-8, abstol=1e-9, kwargs...) -> ODESolution

Solve the full catalysis ODE system in log-space species coordinates.
"""
function catalysis_logx(
    model::Bnc,
    logx0::Vector{<:Real},
    tspan::Tuple{Real, Real};
    k::AbstractVector{<:Real},
    alg=nothing,
    reltol=1e-8,
    abstol=1e-9,
    total_steps=(),
    callback=nothing,
    kwargs...,
)::ODESolution
    bn = model
    length(logx0) == bn.n && all(isfinite, logx0) ||
        throw(ArgumentError("logx0 must contain one finite value per species."))
    p = get_catalysis_param(model, k)
    f = get_catalysis_ode(model)
    if !isempty(total_steps)
        injection = _total_step_callback(bn, bn.N * logx0, tspan, total_steps)
        callback = isnothing(callback) ? injection : CB.CallbackSet(injection, callback)
    end
    prob = ODE.ODEProblem(f, Float64.(logx0), tspan, p)
    return ODE.solve(prob, isnothing(alg) ? ODE.Tsit5() : alg; reltol, abstol, callback, kwargs...)
end

function _equilibrate_totals(bn, q, logK, guess)
    length(q) == bn.d && all(v -> isfinite(v) && v > 0, q) ||
        throw(ArgumentError("Original totals must contain one positive finite value per pool."))
    return qK2x(bn, [log10.(q); logK]; input=:log, output=:log, startlogx=guess,
                startlogqK=x2qK(bn, guess; input=:log, output=:log))
end

function _total_step_callback(bn, logK, tspan, steps)
    additions = Dict{Float64,Vector{Float64}}()
    for (t, change) in steps
        isfinite(t) && tspan[1] < t <= tspan[2] || throw(ArgumentError(
            "Each total step must occur after the initial time and within tspan.",
        ))
        haskey(additions, t) && throw(ArgumentError("Combine additions at the same time into one Δq."))
        length(change) == bn.d && all(isfinite, change) || throw(ArgumentError(
            "Each Δq must have one finite linear increment per original binding total.",
        ))
        additions[t] = Float64.(change)
    end
    function inject!(integrator)
        before = integrator.u
        q = bn.L * exp10.(before) + additions[integrator.t]
        integrator.u .= _equilibrate_totals(bn, q, logK, before)
    end
    return CB.PresetTimeCallback(sort!(collect(keys(additions))), inject!; save_positions=(true, true))
end

function _trajectory_parameter(linear, logarithmic, n, name, from_linear, from_log)
    if isnothing(linear) && isnothing(logarithmic) && n == 0
        return Float64[]
    end
    isnothing(linear) != isnothing(logarithmic) ||
        throw(ArgumentError("Provide exactly one of $name and log$name."))
    value = isnothing(linear) ? logarithmic : linear
    value isa AbstractVector || throw(ArgumentError("$name must be a fixed vector."))
    length(value) == n || throw(DimensionMismatch("Expected $n values for $name."))
    all(isfinite, value) && (isnothing(linear) || all(>(0), value)) ||
        throw(ArgumentError("$name must have finite logarithms and positive linear values."))
    transform = isnothing(linear) ? from_log : from_linear
    return transform.(Float64.(value))
end

"""
    simulate_catalysis_trajectory(model; x0=nothing, q0=nothing, K=nothing, k=nothing,
                                  tspan, total_steps=(), output=:log, kwargs...)

Integrate the selected reaction fluxes from species concentrations `x0` or
original binding totals `q0`. Provide fixed binding constants and rates as
`K`, `k` or their base-ten logarithms `logK`, `logk`. A strictly positive
`x0` supplies the initial binding constants when `K` is omitted. When `K`
is supplied, the initial species equilibrate at fixed original totals.

Each `(time, Δq)` in `total_steps` adds a vector of linear increments to the
original totals, followed by fast binding equilibration at the same `K`.
The result contains `t`, species matrices `x` and `logx`, original-total
matrices `q` and `logq`, and solver `diagnostics`. Columns correspond to saved
times. `output` selects the units of the species vectors in `states`.
"""
function simulate_catalysis_trajectory(
    model::Bnc; x0=nothing, q0=nothing, K=nothing, logK=nothing, k=nothing, logk=nothing,
    tspan, total_steps=(), output::Symbol=:log, output_logspace::Union{Nothing,Bool}=nothing,
    maxiters::Integer=100_000, kwargs...,
)
    output = _resolve_space_mode(output, output_logspace, :output_logspace)
    isnothing(x0) != isnothing(q0) || throw(ArgumentError("Pass exactly one of x0 and q0."))
    cn = get_catalysis_network(model)
    bn = cn.bn
    logx = zeros(bn.n)
    if !isnothing(x0)
        length(x0) == bn.n && all(v -> isfinite(v) && v >= 0, x0) ||
            throw(ArgumentError("x0 must contain one nonnegative finite concentration per species."))
        q0 = bn.L * x0
        all(>(0), x0) && (logx = log10.(Float64.(x0)))
    end
    implied_K = isnothing(K) && isnothing(logK) && !isnothing(x0) && all(>(0), x0)
    if !implied_K
        constants = _trajectory_parameter(K, logK, bn.r, :K, log10, identity)
        logx = _equilibrate_totals(bn, q0, constants, logx)
    end
    rates = _trajectory_parameter(k, logk, size(cn.F, 2), :k, identity, exp10)
    sol = catalysis_logx(model, logx, tspan; k=rates, total_steps, maxiters, kwargs...)
    t = sol.t
    logx = isempty(sol.u) ? zeros(bn.n, 0) : stack(sol.u)
    x = exp10.(logx)
    q = bn.L * x
    states = output === :log ? sol.u : [exp10.(u) for u in sol.u]
    t_start, t_stop = Float64.(tspan)
    t_final = isempty(t) ? NaN : Float64(last(t))
    diagnostics = (; retcode=sol.retcode, successful=ODE.successful_retcode(sol),
                   reached_final_time=isfinite(t_final) &&
                                      t_final >= t_stop - 100 * eps(max(abs(t_stop), 1.0)),
                   t_start, t_final, t_stop, n_saved=length(t), maxiters)
    return (; t, x, logx, q, logq=log10.(q), states, output, diagnostics)
end
