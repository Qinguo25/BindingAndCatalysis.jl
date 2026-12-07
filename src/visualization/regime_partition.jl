function _sym_text(x)
    return strip_before_bracket(repr(x))
end

function _axis_indices(syms, axes)
    axes isa Tuple && (axes = collect(axes))
    axes isa AbstractVector || (axes = [axes])
    return Int[locate_sym(syms, ax) for ax in axes]
end

function _fixed_log_values(
    syms, fixed; default=0.0, input_logspace::Bool=true, axis_idxs=nothing
)
    vals = fill(Float64(default), length(syms))
    if fixed isa AbstractVector
        raw = input_logspace ? Float64.(fixed) : log10.(Float64.(fixed))
        if length(raw) == length(syms)
            vals .= raw
        elseif !isnothing(axis_idxs)
            fixed_idxs = setdiff(collect(eachindex(syms)), Int.(axis_idxs))
            length(raw) == length(fixed_idxs) || throw(
                ArgumentError(
                    "fixed vector length must be either $(length(syms)) for all coordinates or $(length(fixed_idxs)) for the non-axis coordinates.",
                ),
            )
            vals[fixed_idxs] .= raw
        else
            throw(ArgumentError("fixed vector length must be $(length(syms))."))
        end
    elseif !isnothing(fixed)
        for (k, v) in pairs(fixed)
            vals[locate_sym(syms, k)] = input_logspace ? Float64(v) : log10(Float64(v))
        end
    end
    return vals
end

function _axis_ranges(
    naxes::Int; ranges=(-3.0, 3.0), n::Integer=80, input_logspace::Bool=true
)
    if ranges isa Tuple && length(ranges) == 2 && all(x -> x isa Real, ranges)
        lo, hi = input_logspace ? Float64.(ranges) : log10.(Float64.(ranges))
        return [range(lo, hi; length=n) for _ in 1:naxes]
    end
    length(ranges) == naxes ||
        throw(ArgumentError("ranges must have one range per selected axis."))
    return map(ranges) do rg
        if rg isa Tuple && length(rg) == 2
            lo, hi = input_logspace ? Float64.(rg) : log10.(Float64.(rg))
            range(lo, hi; length=n)
        else
            input_logspace ? Float64.(collect(rg)) : log10.(Float64.(collect(rg)))
        end
    end
end

function _partition_color_matrix(vals; colormap=:Pastel1_9)
    valid = [v for v in vec(vals) if !(v == 0)]
    isempty(valid) && return fill(RGBAf(0, 0, 0, 0), size(vals)), nothing
    cmap = get_color_map(valid; colormap=colormap, appendix="#")
    colors = Array{RGBAf}(undef, size(vals))
    for I in CartesianIndices(vals)
        colors[I] = vals[I] == 0 ? RGBAf(0, 0, 0, 0) : RGBAf(cmap[vals[I]])
    end
    return colors, cmap
end

function _draw_partition_2d(
    xs,
    ys,
    vals;
    xlabel="",
    ylabel="",
    title="",
    colormap=:Pastel1_9,
    categorical::Bool=true,
    colorrange=nothing,
)
    fig = Figure(; size=(760, 620))
    ax = Axis(fig[1, 1]; xlabel=xlabel, ylabel=ylabel, title=title)
    if categorical
        colors, cmap = _partition_color_matrix(vals; colormap=colormap)
        heatmap!(ax, xs, ys, colors)
        isnothing(cmap) || add_rgm_colorbar!(fig, cmap)
    else
        kwargs = if isnothing(colorrange)
            (; colormap=colormap)
        else
            (; colormap=colormap, colorrange=colorrange)
        end
        hm = heatmap!(ax, xs, ys, vals; kwargs...)
        Colorbar(fig[1, 2], hm)
    end
    return fig, ax
end

function _draw_partition_3d(
    xs,
    ys,
    zs,
    vals;
    xlabel="",
    ylabel="",
    zlabel="",
    title="",
    colormap=:Pastel1_9,
    categorical::Bool=true,
    colorrange=nothing,
)
    fig = Figure(; size=(820, 720))
    ax = Axis3(fig[1, 1]; xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, title=title)
    coords = Point3f[]
    raw = eltype(vals)[]
    for I in CartesianIndices(vals)
        push!(coords, Point3f(xs[I[1]], ys[I[2]], zs[I[3]]))
        push!(raw, vals[I])
    end
    if categorical
        keep = findall(!=(0), raw)
        cmap = if isempty(keep)
            nothing
        else
            get_color_map(raw[keep]; colormap=colormap, appendix="#")
        end
        !isempty(keep) && meshscatter!(
            ax, coords[keep]; color=getindex.(Ref(cmap), raw[keep]), markersize=0.04
        )
        isnothing(cmap) || add_rgm_colorbar!(fig, cmap)
    else
        kwargs = if isnothing(colorrange)
            (; colormap=colormap)
        else
            (; colormap=colormap, colorrange=colorrange)
        end
        meshscatter!(ax, coords; color=Float64.(raw), markersize=0.04, kwargs...)
    end
    return fig, ax
end

function _binding_partition_value(
    model::Bnc,
    logqK::AbstractVector{<:Real};
    chart::Symbol,
    value_func,
    method::Union{Symbol, Nothing},
    asymptotic_only::Bool,
    tol::Float64,
)
    if isnothing(value_func) && chart === :qK
        return assign_regime_qK_index(
            model, logqK; input=:log, asymptotic_only=asymptotic_only
        )
    end
    logx = solve_logx_checked(model, logqK; method=method, tol=tol)
    isnothing(logx) && return nothing
    if isnothing(value_func)
        chart === :x || throw(ArgumentError("chart must be :qK or :x."))
        return assign_regime_x_index(
            model, logx; input=:log, asymptotic_only=asymptotic_only
        )
    end
    return Float64(value_func(logx, logqK))
end

function _fill_binding_partition_direct!(
    vals,
    model::Bnc,
    fixed_logqK,
    idxs,
    rgs;
    chart::Symbol,
    value_func,
    method::Union{Symbol, Nothing},
    asymptotic_only::Bool,
    tol::Float64,
    categorical::Bool,
)
    Threads.@threads for linear_idx in eachindex(vals)
        I = CartesianIndices(vals)[linear_idx]
        logqK = copy(fixed_logqK)
        for (ax_i, qk_i) in enumerate(idxs)
            logqK[qk_i] = rgs[ax_i][I[ax_i]]
        end
        vals[I] = try
            v = _binding_partition_value(
                model,
                logqK;
                chart=chart,
                value_func=value_func,
                method=method,
                asymptotic_only=asymptotic_only,
                tol=tol,
            )
            isnothing(v) ? (categorical ? 0 : NaN) : v
        catch
            categorical ? 0 : NaN
        end
    end
    return vals
end

function _fill_binding_partition_homotopy!(
    vals,
    model::Bnc,
    fixed_logqK,
    idxs,
    rgs;
    chart::Symbol,
    value_func,
    asymptotic_only::Bool,
    tol::Float64,
    categorical::Bool,
)
    length(idxs) in (2, 3) || return _fill_binding_partition_direct!(
        vals,
        model,
        fixed_logqK,
        idxs,
        rgs;
        chart=chart,
        value_func=value_func,
        method=:homotopy,
        asymptotic_only=asymptotic_only,
        tol=tol,
        categorical=categorical,
    )
    rest_shape = length(idxs) == 2 ? (length(rgs[2]),) : (length(rgs[2]), length(rgs[3]))
    Threads.@threads for rest_linear in 1:prod(rest_shape)
        rest_I = CartesianIndices(rest_shape)[rest_linear]
        start_logqK = copy(fixed_logqK)
        stop_logqK = copy(fixed_logqK)
        start_logqK[idxs[1]] = first(rgs[1])
        stop_logqK[idxs[1]] = last(rgs[1])
        start_logqK[idxs[2]] = stop_logqK[idxs[2]] = rgs[2][rest_I[1]]
        if length(idxs) == 3
            start_logqK[idxs[3]] = stop_logqK[idxs[3]] = rgs[3][rest_I[2]]
        end
        logxs = try
            x_traj_with_qK_change(
                model,
                start_logqK,
                stop_logqK;
                input_logspace=true,
                output_logspace=true,
                npoints=length(rgs[1]),
            )[2]
        catch
            nothing
        end
        for i in eachindex(rgs[1])
            I = if length(idxs) == 2
                CartesianIndex(i, rest_I[1])
            else
                CartesianIndex(i, rest_I[1], rest_I[2])
            end
            logqK = copy(start_logqK)
            logqK[idxs[1]] = rgs[1][i]
            vals[I] = try
                if isnothing(logxs)
                    categorical ? 0 : NaN
                else
                    logx = logxs[i]
                    resid_ok =
                        maximum(abs.(qK2x_residual(model, logx, logqK; input=:log))) <= tol
                    if !resid_ok
                        categorical ? 0 : NaN
                    elseif isnothing(value_func)
                        if chart === :qK
                            assign_regime_qK_index(
                            model, logqK; input=:log, asymptotic_only=asymptotic_only
                        )
                        else
                            assign_regime_x_index(
                            model, logx; input=:log, asymptotic_only=asymptotic_only
                        )
                        end
                    else
                        Float64(value_func(logx, logqK))
                    end
                end
            catch
                categorical ? 0 : NaN
            end
        end
    end
    return vals
end

"""
    plot_binding_regime_partition(model; axes, fixed=nothing, ranges=(-6,6), n=100,
        chart=:qK, value_func=nothing, method=nothing)

Plot a 2D or 3D partition over selected `qK` coordinates. `chart=:qK`
classifies by `assign_regime_qK`; `chart=:x` first solves `qK -> x` and
classifies by `assign_regime_x`. If `value_func` is supplied, it is called as
`value_func(logx, logqK)` and plotted as a scalar field.
"""
function plot_binding_regime_partition(
    model::Bnc;
    axes,
    fixed=nothing,
    ranges=(-6.0, 6.0),
    n::Integer=100,
    chart::Symbol=:qK,
    value_func=nothing,
    method::Union{Symbol, Nothing}=nothing,
    input_logspace::Bool=true,
    colormap=:Pastel1_9,
    colorrange=nothing,
    asymptotic_only::Bool=false,
    tol::Float64=1e-6,
)
    method = _resolve_qK2x_method(model, method)
    syms = qK_sym(model)
    idxs = _axis_indices(syms, axes)
    rgs = _axis_ranges(length(idxs); ranges=ranges, n=n, input_logspace=input_logspace)
    fixed_logqK = _fixed_log_values(
        syms, fixed; input_logspace=input_logspace, axis_idxs=idxs
    )
    categorical = isnothing(value_func)
    T = categorical ? Int : Float64
    vals = Array{T}(undef, length.(rgs)...)
    find_all_regimes!(model)

    if method === :homotopy && (chart === :x || !isnothing(value_func))
        _fill_binding_partition_homotopy!(
            vals,
            model,
            fixed_logqK,
            idxs,
            rgs;
            chart=chart,
            value_func=value_func,
            asymptotic_only=asymptotic_only,
            tol=tol,
            categorical=categorical,
        )
    else
        _fill_binding_partition_direct!(
            vals,
            model,
            fixed_logqK,
            idxs,
            rgs;
            chart=chart,
            value_func=value_func,
            method=method,
            asymptotic_only=asymptotic_only,
            tol=tol,
            categorical=categorical,
        )
    end

    labels = _sym_text.(syms[idxs])
    title =
        isnothing(value_func) ? "Binding regime partition ($chart)" : "Binding scalar field"
    if length(idxs) == 2
        fig, ax = _draw_partition_2d(
            rgs[1],
            rgs[2],
            vals;
            xlabel=labels[1],
            ylabel=labels[2],
            title=title,
            colormap=colormap,
            categorical=categorical,
            colorrange=colorrange,
        )
    elseif length(idxs) == 3
        fig, ax = _draw_partition_3d(
            rgs[1],
            rgs[2],
            rgs[3],
            vals;
            xlabel=labels[1],
            ylabel=labels[2],
            zlabel=labels[3],
            title=title,
            colormap=colormap,
            categorical=categorical,
            colorrange=colorrange,
        )
    else
        throw(ArgumentError("Select 2 or 3 qK axes."))
    end
    return fig, ax, (; axes=idxs, ranges=rgs, values=vals)
end

"""
    plot_bnc_regime_partition(model; axes, fixed=nothing, ranges=(-6,6), n=100)

Show the first matching physical steady-state regime ID over selected `(w,K,k)`
log coordinates. A zero denotes a point without a qualifying match. Where
projections overlap, the colors follow catalog order.
"""
function plot_bnc_regime_partition(
    model::Bnc;
    axes,
    fixed=nothing,
    ranges=(-6.0, 6.0),
    n::Integer=100,
    chart::Symbol=:wKk,
    input_logspace::Bool=true,
    colormap=:Pastel1_9,
    tol::Float64=1e-6,
    max_nullity::Integer=0,
)
    chart === :wKk ||
        throw(ArgumentError("plot_bnc_regime_partition currently supports chart=:wKk."))
    get_steady_state_regimes(model)
    syms = wKk_sym(model)
    idxs = _axis_indices(syms, axes)
    rgs = _axis_ranges(length(idxs); ranges=ranges, n=n, input_logspace=input_logspace)
    fixed_logwKk = _fixed_log_values(
        syms, fixed; input_logspace=input_logspace, axis_idxs=idxs
    )
    vals = Array{Int}(undef, length.(rgs)...)

    Threads.@threads for linear_idx in eachindex(vals)
        I = CartesianIndices(vals)[linear_idx]
        logwKk = copy(fixed_logwKk)
        for (ax_i, wk_i) in enumerate(idxs)
            logwKk[wk_i] = rgs[ax_i][I[ax_i]]
        end
        vals[I] = assign_bnc_regime_wKk(model, logwKk; tol=tol, max_nullity=max_nullity)
    end

    labels = _sym_text.(syms[idxs])
    if length(idxs) == 2
        fig, ax = _draw_partition_2d(
            rgs[1],
            rgs[2],
            vals;
            xlabel=labels[1],
            ylabel=labels[2],
            title="Physical steady-state regimes",
            colormap=colormap,
        )
    elseif length(idxs) == 3
        fig, ax = _draw_partition_3d(
            rgs[1],
            rgs[2],
            rgs[3],
            vals;
            xlabel=labels[1],
            ylabel=labels[2],
            zlabel=labels[3],
            title="Physical steady-state regimes",
            colormap=colormap,
        )
    else
        throw(ArgumentError("Select 2 or 3 wKk axes."))
    end
    return fig, ax, (; axes=idxs, ranges=rgs, values=vals)
end
