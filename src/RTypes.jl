export REstimate, RResult

"""A conditional parameter-space fraction and its numerical error estimate."""
struct REstimate
    R::Union{Missing, Float64}
    error::Union{Missing, Float64}
    status::Symbol
    error_kind::Symbol
end

"""
    RResult

The union fraction (`R`, `error`, `status`) and individual fractions in
`per_region`, keyed by original regime/path IDs. Coordinates and computation
metadata are stored once. `diagnostics` contains numerator and denominator
statistics. Monte Carlo provides 95% Wilson intervals in `confidence_intervals`;
integration errors are estimates, not confidence intervals.
"""
struct RResult
    union::REstimate
    per_region::Dict{Int, REstimate}
    region_ids::Vector{Int}
    coordinates::NamedTuple
    analysis_version::UInt64
    config::NamedTuple
    diagnostics::NamedTuple
end

function Base.getproperty(result::RResult, name::Symbol)
    name in (:R, :error, :status, :error_kind) && return getproperty(getfield(result, :union), name)
    name === :method && return getfield(result, :diagnostics).method
    return getfield(result, name)
end
Base.propertynames(::RResult, private::Bool=false) =
    (fieldnames(RResult)..., :R, :error, :status, :error_kind, :method)

function Base.show(io::IO, estimate::REstimate)
    print(io, "REstimate(R=", estimate.R, ", error=", estimate.error,
        ", status=", estimate.status, ')')
end
function Base.show(io::IO, result::RResult)
    print(io, "RResult(R=", result.R, ", error=", result.error,
        ", status=", result.status, ", method=", result.method,
        ", regions=", length(result.region_ids), ", version=", result.analysis_version, ')')
end
Base.show(io::IO, ::MIME"text/plain", result::RResult) = show(io, result)
