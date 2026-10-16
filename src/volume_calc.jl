"""
    Volume

Compatibility container for historical cached values. New integrations return
`RResult`/`REstimate` and never read or write this unconfigured source cache.
The second stored number in old estimates was not consistently a variance.
"""
struct Volume
    mean::Float64
    var::Float64
end
function Base.getproperty(value::Volume, name::Symbol)
    name === :var && throw(ArgumentError(
        "Volume.var has no consistent variance meaning: historical estimates stored a squared confidence half-width. Recompute with calc_R and inspect .error and .error_kind; do not take sqrt of an integration error.",
    ))
    return getfield(value, name)
end

function Base.show(io::IO, value::Volume)
    print(io, "Volume(legacy_mean=", getfield(value, :mean),
        ", legacy_uncertainty_storage=", getfield(value, :var),
        "; recompute with calc_R)")
end
fetch_mean_re(::Volume) = throw(ArgumentError(
    "fetch_mean_re is unavailable for historical Volume uncertainty. Use calc_R(...).R and .error.",
))

Base.:(==)(a::Volume, b::Volume) =
    getfield(a, :mean) == getfield(b, :mean) && getfield(a, :var) == getfield(b, :var)
Base.hash(value::Volume, seed::UInt) =
    hash((getfield(value, :mean), getfield(value, :var)), seed)
Base.zero(::Type{Volume}) = Volume(0.0, 0.0)
Base.zero(::Volume) = zero(Volume)
Base.iszero(value::Volume) =
    iszero(getfield(value, :mean)) && iszero(getfield(value, :var))
