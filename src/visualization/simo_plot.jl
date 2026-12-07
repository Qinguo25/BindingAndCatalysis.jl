_txt(x) = replace(sprint(show, MIME"text/plain"(), x), '\n' => ' ')

function _full_qK(params::AbstractVector{<:Real}, change_idx::Integer, q::Real)
    out = Vector{Float64}(undef, length(params) + 1)
    src = 1
    for i in eachindex(out)
        if i == change_idx
            out[i] = Float64(q)
        else
            out[i] = Float64(params[src])
            src += 1
        end
    end
    return out
end

function _simo_logx_grid(
    model::Bnc,
    params,
    change_idx,
    qvals;
    method::Union{Symbol, Nothing}=nothing,
    show_params::Bool=false,
)
    method = _resolve_qK2x_method(model, method)
    if show_params
        qK_syms = qK_symbol(model)
        deleteat!(qK_syms, change_idx)
        ps = Dict(zip(qK_syms, params))
        println("Using parameters: ", ps)
    end
    if method === :homotopy
        start_qK = _full_qK(params, change_idx, first(qvals))
        end_qK = _full_qK(params, change_idx, last(qvals))
        _, xs = x_traj_with_qK_change(
            model, start_qK, end_qK; input=:log, output=:log, npoints=length(qvals)
        )
        return reduce(hcat, xs)
    end

    out = Matrix{Float64}(undef, model.n, length(qvals))
    Threads.@threads for i in eachindex(qvals)
        out[:, i] = qK2x(
            model,
            _full_qK(params, change_idx, qvals[i]);
            input=:log,
            output=:log,
            method=method,
        )
    end
    return out
end

function _simo_assign_rgms(model::Bnc, logx)
    out = Vector{Int}(undef, size(logx, 2))
    Threads.@threads for i in axes(logx, 2)
        out[i] = assign_regime_x_index(
            model, collect(@view logx[:, i]); input=:log, asymptotic_only=false
        )
    end
    return out
end

function _simo_rgm_runs(qvals, rgms)
    runs = NamedTuple[]
    start_i = 1
    for i in 2:(length(rgms) + 1)
        if i > length(rgms) || rgms[i] != rgms[start_i]
            left = start_i == 1 ? qvals[1] : (qvals[start_i - 1] + qvals[start_i]) / 2
            right = i > length(rgms) ? qvals[end] : (qvals[i - 1] + qvals[i]) / 2
            push!(
                runs, (; rgm=Int(rgms[start_i]), left=Float64(left), right=Float64(right))
            )
            start_i = i
        end
    end
    return runs
end

function _simo_y_limits(mats...)
    vals = Float64[]
    for mat in mats
        isnothing(mat) && continue
        append!(vals, vec(Float64.(mat)))
    end
    filter!(isfinite, vals)
    isempty(vals) && return (-1.0, 1.0)
    lo, hi = extrema(vals)
    span = hi - lo
    span = iszero(span) ? 1.0 : span
    return lo - 0.08span, hi + 0.12span
end

function SIMO_plot(
    model::Bnc,
    params,
    change_idx;
    start::Real=-6,
    stop::Real=6,
    observe_x=nothing,
    npoints::Integer=300,
    method::Union{Symbol, Nothing}=nothing,
    add_regime_line::Bool=true,
    shade_background::Bool=true,
    show_regime_label::Bool=true,
    show_regime_colorbar::Bool=false,
    region_alpha::Real=0.12,
    region_colormap=:Pastel1_9,
    size=(760, 500),
    show_params::Bool=true,
    title=nothing,
)
    change_idx = locate_sym_qK(model, change_idx)
    params = Float64.(collect(params))
    if length(params) == model.d + model.r
        deleteat!(params, change_idx)
    end
    length(params) == model.d + model.r - 1 || throw(
        ArgumentError("Expected reduced qK parameter length $(model.d + model.r - 1).")
    )

    qvals = collect(range(Float64(start), Float64(stop); length=max(npoints, 2)))
    x_idx, xsyms, _ = _normalize_simo_observe_x(model, observe_x)

    logx = _simo_logx_grid(
        model, params, change_idx, qvals; method=method, show_params=show_params
    )
    rgm_logx = if add_regime_line
        _simo_logx_grid(model, params, change_idx, qvals; method=:regime)
    else
        nothing
    end
    rgms = _simo_assign_rgms(model, logx)
    runs = _simo_rgm_runs(qvals, rgms)
    rgm_cmap = get_color_map(unique(rgms); colormap=region_colormap)
    line_colors = Makie.wong_colors()

    ymin, ymax = _simo_y_limits(logx, rgm_logx)
    fig = Figure(; size=size)
    ax = Axis(
        fig[1, 1];
        xlabel="log" * _txt(qK_sym(model)[change_idx]),
        ylabel=length(x_idx) == 1 ? "log" * _txt(only(xsyms)) : "log x",
        title=isnothing(title) ? "Changing " * _txt(qK_sym(model)[change_idx]) : title,
    )
    ylims!(ax, ymin, ymax)

    if shade_background
        label_y = ymax - 0.035 * (ymax - ymin)
        for run in runs
            vspan!(ax, run.left, run.right; color=(rgm_cmap[run.rgm], region_alpha))
            if show_regime_label && isfinite(run.left) && isfinite(run.right)
                text!(
                    ax,
                    (run.left + run.right) / 2,
                    label_y;
                    text="#" * string(run.rgm),
                    align=(:center, :top),
                    fontsize=11,
                    color=(:black, 0.75),
                )
            end
        end
    end

    if add_regime_line
        for (j, xi) in enumerate(x_idx)
            c = line_colors[mod1(j, length(line_colors))]
            lines!(
                ax,
                qvals,
                @view rgm_logx[xi, :];
                color=c,
                linestyle=:dash,
                linewidth=2,
                label="$(_txt(xsyms[j])) regime",
            )
        end
    end

    for (j, xi) in enumerate(x_idx)
        c = line_colors[mod1(j, length(line_colors))]
        lines!(
            ax,
            qvals,
            @view logx[xi, :];
            color=c,
            linewidth=2.5,
            label="$(_txt(xsyms[j])) numeric",
        )
    end

    axislegend(ax; position=:lb)
    show_regime_colorbar && add_rgm_colorbar!(fig, rgm_cmap)
    return fig, ax
end

function SIMO_plot(
    grh::SIMOPaths, path_idx::Integer; title="Path $path_idx", extend::Real=4.0, kwargs...
)
    model = get_binding_network(grh)
    params = get_one_inner_point(
        get_polyhedron(grh, path_idx); rand_line=false, rand_ray=false, extend=extend
    )
    return SIMO_plot(model, params, grh.change_qK_idx; title=title, kwargs...)
end

function SIMO_plot(
    grh::SIMOPaths,
    path_idxs::AbstractVector{<:Integer};
    title="Paths $(collect(path_idxs))",
    kwargs...,
)
    isempty(path_idxs) && throw(ArgumentError("path_idxs must not be empty."))
    fig, _ = SIMO_plot(grh, first(path_idxs); title=title, kwargs...)
    return fig
end

function _steady_simo_plot_outputs(slice, outputs)
    selectors = if isnothing(outputs)
        [(:x, name) for name in slice.x_symbols]
    elseif outputs isa Tuple && length(outputs) == 2 && first(outputs) isa Symbol
        (outputs,)
    else
        outputs
    end
    isempty(selectors) && throw(ArgumentError("Select at least one species or active flux."))
    return map(selectors) do selector
        selector isa Tuple && length(selector) == 2 ||
            throw(ArgumentError("Use (:x, species_name) or (:v, flux_name) for each output."))
        kind, name = selector
        symbols = if kind === :x
            slice.x_symbols
        elseif kind === :v
            slice.v_symbols
        else
            throw(ArgumentError("Unknown output kind $kind. Choose :x or :v."))
        end
        matches = findall(==(name), symbols)
        isempty(matches) && throw(ArgumentError("Unknown $kind output $name. Available: $symbols."))
        length(matches) == 1 || throw(ArgumentError("Ambiguous $kind output $name at indices $matches."))
        return (; kind, name, idx=only(matches))
    end
end

function _steady_simo_plot_range(slice, loginput_range, samples)
    if !isnothing(loginput_range)
        length(loginput_range) == 2 || throw(ArgumentError("Supply two log-input limits."))
        lo, hi = Float64.(loginput_range)
        all(isfinite, (lo, hi)) && lo < hi ||
            throw(ArgumentError("loginput_range must be finite and increasing."))
        return lo, hi
    end
    finite = Float64[first(sample) for sample in samples]
    for item in Iterators.flatten((slice.segments, slice.points, slice.degeneracies)), t in item.interval
        isfinite(t) && push!(finite, Float64(t))
    end
    isempty(finite) && return (-1.0, 1.0)
    lo, hi = extrema(finite)
    pad = max(1.0, 0.1 * (hi - lo))
    return lo - pad, hi + pad
end

function _steady_simo_plot_value(seg, out, t)
    slopes, offsets = out.kind === :x ? (seg.x_slope, seg.x_offset) : (seg.v_slope, seg.v_offset)
    return Float64(slopes[out.idx]) * t + Float64(offsets[out.idx])
end

function _steady_simo_plot_samples(samples, slice)
    return map(collect(samples)) do sample
        sample isa Pair || throw(ArgumentError("Use loginput => finite_steady_states(...) for each sample."))
        t, report = sample
        t isa Real && isfinite(Float64(t)) || throw(ArgumentError("Sample log inputs must be finite numbers."))
        report.completeness in (:inconclusive, :numerically_complete) ||
            throw(ArgumentError("Unknown steady-state report completeness."))
        for root in report.roots
            length(root.x) == length(slice.x_symbols) && length(root.v) == length(slice.v_symbols) ||
                throw(DimensionMismatch("Sample species and active fluxes must match the slice."))
            all(v -> isfinite(v) && v > 0, root.x) && all(v -> isfinite(v) && v > 0, root.v) ||
                throw(ArgumentError("Sample concentrations and fluxes must be positive and finite."))
        end
        return Float64(t) => report
    end
end

"""
    plot_steady_state_simo(slice; outputs=nothing, loginput_range=nothing,
        highlight_path=nothing, highlight_monotone_part=nothing, exact_samples=(), size=...)

Draw all regular dominance segments and fold points of a catalytic SIMO slice.
Select named outputs with `[(:x, :A), (:v, :AB)]`; the default is all species.
Both axes use base-10 logarithms. `loginput_range=(lo, hi)` controls the visible
input window, including for unbounded paths. Each connected path keeps its
color across folds and outputs. Highlight a whole path or one of its monotone
parts by its integer ID across all panels. Shaded inputs or vertical marks
locate unresolved geometry; isolated regular contacts have their own marker.

Pass `exact_samples=[loginput => finite_steady_states(...), ...]` to overlay
individual roots of the full equations, distinguished by stability. Supply
the same network, active fluxes, rate order and fixed parameters used in the
slice. Inconclusive samples mark their input even if no roots were found.
Returns `(figure, axes)` with one axis per requested output.
"""
function plot_steady_state_simo(slice::SteadyStateSIMO; outputs=nothing, loginput_range=nothing,
    highlight_path=nothing, highlight_monotone_part=nothing, exact_samples=(), size=nothing)
    isnothing(highlight_path) || isnothing(highlight_monotone_part) ||
        throw(ArgumentError("Choose a path or a monotone part to highlight."))
    isnothing(highlight_path) || any(p -> p.id == highlight_path, slice.paths) ||
        throw(ArgumentError("Unknown path ID $highlight_path."))
    isnothing(highlight_monotone_part) || any(p -> p.id == highlight_monotone_part, slice.monotone_parts) ||
        throw(ArgumentError("Unknown monotone part ID $highlight_monotone_part."))
    panels = _steady_simo_plot_outputs(slice, outputs)
    samples = _steady_simo_plot_samples(exact_samples, slice)
    lo, hi = _steady_simo_plot_range(slice, loginput_range, samples)

    selected(part) = (isnothing(highlight_path) || part.path_id == highlight_path) &&
                     (isnothing(highlight_monotone_part) || part.id == highlight_monotone_part)
    parts = sort(slice.monotone_parts; by=selected)
    segments = Dict(s.regime_id => s for s in slice.segments)
    palette = Makie.distinguishable_colors(length(slice.paths), Makie.RGB.(Makie.wong_colors()); lchoices=30:10:70)
    fig = Figure(; size=isnothing(size) ? (810, 90 + 225 * length(panels)) : size)
    Label(fig[0, 1], "Steady-state dominance approximation"; tellwidth=false)
    axes_out = Axis[]
    for (row, out) in enumerate(panels)
        quantity = out.kind === :x ? "Species" : "Flux"
        ax = Axis(fig[row, 1]; xlabel="log₁₀ $(slice.input_symbol)", ylabel="$quantity · log₁₀ $(out.name)")
        push!(axes_out, ax)
        for interval in unique([d.interval for d in slice.degeneracies])
            l, h = max(lo, Float64(first(interval))), min(hi, Float64(last(interval)))
            l > h && continue
            if l == h
                vlines!(ax, [l]; color=:gray55, linestyle=:dot, label="Unresolved slice")
            else
                vspan!(ax, l, h; color=(:gray55, 0.17), label="Unresolved slice")
            end
        end
        for part in parts, id in part.regime_ids
            seg = segments[id]
            a, b = max(lo, Float64(first(seg.interval))), min(hi, Float64(last(seg.interval)))
            a > b && continue
            color = (palette[part.path_id], selected(part) ? 1.0 : 0.25)
            label = "Path $(part.path_id)"
            part.id == highlight_monotone_part && (label *= " · monotone part $(part.id)")
            if a == b
                scatter!(ax, [a], [_steady_simo_plot_value(seg, out, a)]; color, markersize=5, label)
            else
                lines!(ax, [a, b], [_steady_simo_plot_value(seg, out, t) for t in (a, b)];
                       color, linewidth=selected(part) ? 2.8 : 1.5, label)
            end
        end
        for point in slice.points
            t = Float64(first(point.interval))
            lo <= t <= hi || continue
            scatter!(ax, [t], [_steady_simo_plot_value(point, out, t)];
                color=:gray45, marker=:diamond, label="Isolated slice point")
        end
        for fold in slice.folds
            t = Float64(fold.input)
            lo <= t <= hi || continue
            seg = segments[first(fold.regimes)]
            scatter!(ax, [t], [_steady_simo_plot_value(seg, out, t)];
                color=:black, marker=:circle, markersize=8, label="Regime fold")
        end
        for (t, report) in samples
            lo <= t <= hi || continue
            if report.completeness === :inconclusive
                vlines!(ax, [t]; color=:gray35, linestyle=:dash, label="Inconclusive sample")
            elseif isempty(report.roots)
                vlines!(ax, [t]; color=:gray55, linestyle=:dot, label="Sample: no positive roots")
            end
            for root in report.roots
                values = out.kind === :x ? root.x : root.v
                marker = root.stability === :stable ? :circle : root.stability === :unstable ? :utriangle : :rect
                scatter!(ax, [Float64(t)], [log10(values[out.idx])]; marker, color=:white,
                    strokecolor=:black, strokewidth=1.5, markersize=11, label="Root: $(root.stability)")
            end
        end
        xlims!(ax, lo, hi)
    end
    length(axes_out) > 1 && linkxaxes!(axes_out...)
    isempty(first(axes_out).scene.plots) || Legend(fig[1:length(panels), 2], first(axes_out); unique=true, merge=true)
    return fig, axes_out
end
