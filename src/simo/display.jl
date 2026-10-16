function show_regime_path(grh::SIMOPaths, pth; compute_R::Bool=false, kwargs...)
    compute_R, options = _legacy_compute_R(compute_R, kwargs)
    pth_idx = get_idx(grh, pth)
    path = get_path(grh, pth_idx; return_idx=true)
    estimate = compute_R ? calc_R(grh; regimes=pth_idx, options...) : nothing
    print_path(path; prefix="#", id=pth_idx, estimate)
    return nothing
end

"""
    summary(paths::SIMOPaths; max_rows=20, max_items=10, full=false, compute_R=false, io=stdout)

Print a bounded preview of the enumerated paths. `max_items` limits the displayed
IDs and steps per row. Use `full=true` for complete output. Display limits do not
change the paths or the regions included when `compute_R=true`.
"""
function summary(
    grh::SIMOPaths; compute_R::Bool=false, prefix::AbstractString="#",
    max_rows::Union{Integer, Nothing}=20, max_items::Union{Integer, Nothing}=10,
    full::Bool=false, io::IO=stdout, kwargs...
)
    max_rows, max_items = _simo_display_limits(max_rows, max_items, full)
    compute_R, options = _legacy_compute_R(compute_R, kwargs)
    paths = grh.rgm_paths
    println(io, "SIMO paths: ", length(paths))
    _print_simo_display_limits(io, max_rows, max_items)
    if compute_R
        result = calc_R(grh; options...)
        estimates = [result.per_region[id] for id in eachindex(paths)]
        print_paths(paths; prefix, estimates, ids=1:length(paths), max_rows, max_items, io)
    else
        print_paths(paths; prefix, ids=1:length(paths), max_rows, max_items, io)
    end
    return nothing
end

function _simo_display_limits(max_rows, max_items, full)
    _path_display_count(0, max_rows, :max_rows)
    _path_display_count(0, max_items, :max_items)
    return full ? (nothing, nothing) : (max_rows, max_items)
end

function _print_simo_display_limits(io, max_rows, max_items)
    isnothing(max_rows) && isnothing(max_items) && return nothing
    rows = isnothing(max_rows) ? "all" : string(max_rows)
    items = isnothing(max_items) ? "all" : string(max_items)
    println(io, "Preview limits: $rows rows, $items IDs or steps per row. ",
            "Use full=true for complete output.")
    return nothing
end

"""
    summary_RO_path(paths::SIMOPaths; observe_x, max_rows=20, max_items=10, full=false, kwargs...)

Group all paths by their reaction-order sequences and print a bounded preview.
Each group retains its complete path-ID collection; displayed IDs and sequence
steps are limited by `max_items`. Use `full=true` for complete output. With
`compute_R=true`, each measure includes every path in its group.
"""
function summary_RO_path(
    grh::SIMOPaths;
    observe_x,
    compute_R::Bool=false,
    deduplicate::Bool=true,
    keep_singular::Bool=true,
    keep_nonasymptotic::Bool=true,
    max_rows::Union{Integer, Nothing}=20,
    max_items::Union{Integer, Nothing}=10,
    full::Bool=false,
    io::IO=stdout,
    kwargs...,
)
    max_rows, max_items = _simo_display_limits(max_rows, max_items, full)
    compute_R, options = _legacy_compute_R(compute_R, kwargs)
    ord_pth = get_RO_paths(
        grh;
        observe_x=observe_x,
        deduplicate=deduplicate,
        keep_singular=keep_singular,
        keep_nonasymptotic=keep_nonasymptotic,
    )
    !isempty(ord_pth) &&
        ord_pth[1] isa AbstractMatrix &&
        error(
            "summary_RO_path currently supports a single observed x. Use get_RO_paths(...) directly for multi-x data.",
        )

    rsts = group_sum(ord_pth, fill(nothing, length(grh.rgm_paths)))
    ids = getindex.(rsts, 1)
    ords = getindex.(rsts, 2)
    estimates = compute_R ? [calc_R(grh; regimes=id, options...) for id in ids] : nothing
    println(io, "Reaction-order groups: ", length(ords), " from ", length(grh.rgm_paths), " paths")
    _print_simo_display_limits(io, max_rows, max_items)
    print_paths(ords; prefix="", ids, estimates, max_rows, max_items, io)
    return nothing
end

function Base.display(grh::SIMOPaths)
    println(
        "SIMOPaths object with $(length(grh.rgm_paths)) paths for qK coordinate index $(grh.change_qK_idx)",
    )
    return nothing
end

function Base.show(io::IO, grh::SIMOPaths)
    return print(
        io,
        "SIMOPaths object with $(length(grh.rgm_paths)) paths for qK coordinate index $(grh.change_qK_idx)",
    )
end
