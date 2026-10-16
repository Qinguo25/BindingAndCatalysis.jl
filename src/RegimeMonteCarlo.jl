# Direct union membership: no intersections between selected regions are needed.
const _R_MC_BATCH_SIZE = 4096
const _R_MC_Z95 = 1.959963984540054

function _r_mc_interval(hits::Int, trials::Int)
    trials == 0 && return missing
    center, margin = _wilson_center_margin(hits, trials, _R_MC_Z95)
    return (max(0.0, center - margin), min(1.0, center + margin))
end

function _r_mc_statistics(hits::Int, trials::Int; exact_zero::Bool=false)
    if exact_zero
        return (; value=0.0, error=0.0, hits, trials, interval=(0.0, 0.0))
    end
    interval = _r_mc_interval(hits, trials)
    trials == 0 && return (; value=missing, error=missing, hits, trials, interval)
    value = hits / trials
    error = max(value - interval[1], interval[2] - value)
    return (; value, error, hits, trials, interval)
end

function _r_mc_estimate(hits, allowed; exact_zero=false, complete=true)
    # The caller has already proved that D has positive ambient measure.
    exact_zero && return REstimate(0.0, 0.0, :exact_zero, :exact)
    allowed == 0 && return REstimate(missing, missing,
        complete ? :denominator_unresolved : :time_limit, :sampling)
    stats = _r_mc_statistics(hits, allowed)
    return REstimate(stats.value, stats.error, complete ? :estimated : :time_limit, :sampling)
end

function _r_mc_geometry(poly)
    if !_r_full(poly)
        return (; C=zeros(0, fulldim(poly)), C0=Float64[], exact_zero=true)
    end
    C, C0, _ = get_C_C0_nullity(poly)
    return (; C=Matrix{Float64}(C), C0=Float64.(C0), exact_zero=false)
end

function _r_mc_draw!(points, rng, box)
    if isnothing(box)
        Random.randn!(rng, points)
    else
        Random.rand!(rng, points)
        lower, upper = box
        for j in axes(points, 2), i in axes(points, 1)
            points[i, j] = lower[i] + points[i, j] * (upper[i] - lower[i])
        end
    end
    return points
end

function _r_mc_membership!(mask, geometry, points, workspace; allowed=nothing)
    isnothing(allowed) ? fill!(mask, true) : copyto!(mask, allowed)
    nrows = length(geometry.C0)
    nrows == 0 && return mask
    values = @view workspace[1:nrows, 1:size(points, 2)]
    mul!(values, geometry.C, points)
    for j in eachindex(mask)
        mask[j] || continue
        for i in 1:nrows
            if values[i, j] + geometry.C0[i] < 0
                mask[j] = false
                break
            end
        end
    end
    return mask
end

function _r_monte_carlo_result(polys, ids, domain, coordinates, version, config, cache;
    domain_feasible=true)
    started = time()
    stage = :domain_geometry
    check_time() = time() - started <= config.time_limit || throw(_RLimit(:time_limit))
    undefined(status, reason=string(status)) = RResult(
        REstimate(missing, missing, status, :undefined),
        Dict(id => REstimate(missing, missing, status, :undefined) for id in ids),
        copy(ids), coordinates, version, config,
        (; numerator=missing, denominator=missing, per_region=Dict{Int, Any}(),
            method=:monte_carlo, samples=0, allowed_samples=0, evaluations=0,
            confidence_level=0.95,
            confidence_intervals=(; union=missing, per_region=Dict(id => missing for id in ids)),
            stage, elapsed_seconds=time() - started, input_regions=length(polys), reason))
    domain_feasible || return undefined(:infeasible_domain)
    isempty(coordinates.reduced_symbols) && return undefined(:zero_dimensional)
    local target_domain, domain_geometry, targets
    try
        check_time()
        target_domain = _r_target(domain, config)
        _r_full(target_domain) || return undefined(isempty(target_domain) ? :empty_domain : :zero_denominator)
        domain_geometry = _r_mc_geometry(target_domain)
        stage = :region_geometry
        targets = map(polys) do poly
            check_time()
            _r_mc_geometry(_r_target(poly, config))
        end
    catch error
        error isa _RLimit || rethrow()
        return undefined(error.status, error.reason)
    end

    # A cached denominator mask refers to this exact deterministic sample stream.
    # Regenerate points in bounded batches; keep no all-sample coordinate matrix.
    domain_key = (:mc_domain, _r_key(target_domain), config)
    domain_reused = haskey(cache, domain_key)
    domain_mask = domain_reused ? cache[domain_key] : falses(config.samples)
    batch_size = min(_R_MC_BATCH_SIZE, config.samples)
    points = Matrix{Float64}(undef, length(coordinates.reduced_symbols), batch_size)
    max_rows = maximum(length(t.C0) for t in targets; init=length(domain_geometry.C0))
    workspace = Matrix{Float64}(undef, max_rows, batch_size)
    hit_mask = falses(batch_size)
    union_mask = falses(batch_size)
    counts = zeros(Int, length(ids))
    union_hits = 0
    allowed_hits = 0
    completed = 0
    rng = Random.MersenneTwister(config.rng_seed)
    stage = :sampling
    while completed < config.samples
        time() - started <= config.time_limit || break
        n = min(batch_size, config.samples - completed)
        sample_batch = @view points[:, 1:n]
        _r_mc_draw!(sample_batch, rng, config.box)
        allowed = @view domain_mask[completed + 1:completed + n]
        if !domain_reused
            _r_mc_membership!(allowed, domain_geometry, sample_batch, workspace)
        end
        allowed_hits += count(allowed)
        hits = @view hit_mask[1:n]
        union_hits_batch = @view union_mask[1:n]
        fill!(union_hits_batch, false)
        for (i, target) in enumerate(targets)
            target.exact_zero && continue
            _r_mc_membership!(hits, target, sample_batch, workspace; allowed)
            counts[i] += count(hits)
            union_hits_batch .|= hits
        end
        union_hits += count(union_hits_batch)
        completed += n
    end
    complete = completed == config.samples
    complete && !domain_reused && (cache[domain_key] = domain_mask)
    stage = complete ? :complete : :sampling
    union_zero = all(t -> t.exact_zero, targets)
    estimate = _r_mc_estimate(union_hits, allowed_hits; exact_zero=union_zero, complete)
    per_region = Dict(id => _r_mc_estimate(hits, allowed_hits;
        exact_zero=target.exact_zero, complete) for (id, hits, target) in zip(ids, counts, targets))
    numerator = _r_mc_statistics(union_hits, completed; exact_zero=union_zero)
    denominator = _r_mc_statistics(allowed_hits, completed)
    statistics = Dict(id => _r_mc_statistics(hits, completed; exact_zero=target.exact_zero)
        for (id, hits, target) in zip(ids, counts, targets))
    conditional_interval(hits, exact_zero) = exact_zero ? (0.0, 0.0) :
        allowed_hits == 0 ? missing : _r_mc_interval(hits, allowed_hits)
    intervals = (; union=conditional_interval(union_hits, union_zero),
        per_region=Dict(id => conditional_interval(hits, target.exact_zero)
            for (id, hits, target) in zip(ids, counts, targets)))
    reason = !complete ? "Time limit reached before the requested sample count." :
        allowed_hits == 0 && !union_zero ? "No samples hit the allowed domain; increase samples or select explicit integration." : ""
    return RResult(estimate, per_region, copy(ids), coordinates, version, config,
        (; numerator, denominator, per_region=statistics, method=:monte_carlo,
            samples=completed, allowed_samples=allowed_hits,
            evaluations=completed * (count(t -> !t.exact_zero, targets) + !domain_reused),
            confidence_level=0.95, confidence_intervals=intervals, denominator_reused=domain_reused,
            stage, elapsed_seconds=time() - started, input_regions=length(polys), reason))
end
