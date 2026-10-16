struct RegimeColorMap{K, C, R}
    keys::Vector{K}
    index::Dict{K, Int}
    cmap::C
    render::R
end

Base.getindex(rcm::RegimeColorMap, key) = rcm.cmap[rcm.index[key]]

function add_rgm_colorbar!(F, cmap::RegimeColorMap)::Nothing
    text = cmap.render.(cmap.keys)
    txt_length = length(text[1]) * 26

    ncol = size(F.layout)[2]
    cb_col = ncol + 1
    text_col = ncol + 2

    Colorbar(F[:, end + 1]; colormap=cmap.cmap, ticks=[-1])

    ax = let
        ax = Axis(F[:, end + 1])
        hidexdecorations!(ax)
        hideydecorations!(ax)
        hidespines!(ax)
        ylims!(ax, (0, 1))
        ax
    end

    for i in eachindex(cmap.keys)
        y_pos = (i - 0.5) * (1 / length(text))
        text!(ax, Point2f(0.5, y_pos); text=text[i], align=(:center, :center), color=:black)
    end

    colsize!(F.layout, cb_col, Fixed(0))
    colsize!(F.layout, text_col, Fixed(txt_length))
    return nothing
end

function get_color_map(
    vec::AbstractArray; colormap=:Pastel1_9, render_func=nothing, appendix="#"
)::RegimeColorMap
    keys = sort!(unique(vec))
    col_map_dict = Dict(keys[i] => i for i in eachindex(keys))
    cmap_disc = let
        crange = (1, length(keys))
        nlevels = crange[2] - crange[1] + 1
        cgrad(colormap, nlevels; categorical=true)
    end

    render(rgm) =
        if !isnothing(render_func)
            render_func(rgm)
        elseif typeof(vec[1]) <: AbstractArray
            strip_before_bracket(repr(rgm))
        else
            appendix * string(rgm)
        end

    return RegimeColorMap(keys, col_map_dict, cmap_disc, render)
end

function get_color_map(model::Bnc, args...; colormap=:Pastel1_9, kwargs...)
    return get_color_map(get_perms(model, args...; kwargs...); colormap=colormap)
end

function get_edge_weight_vec(
    Bnc::Bnc, change_qK_idx
)::Vector{Tuple{Edge, Dict{Symbol, Any}}}
    vg = get_regimes_graph!(Bnc)
    weight_vec = Vector{Tuple{Edge, Dict{Symbol, Any}}}()
    for (i, edges) in enumerate(vg.neighbors)
        get_nullity(Bnc, i) > 1 && continue
        for e in edges
            !_edge_has_qK_interface(vg, e) && continue
            iface = _edge_qK_interface(vg, e)
            iface === nothing && continue
            val = iface[1][change_qK_idx]
            if val > 1e-6
                push!(weight_vec, (Edge(i, e.to), Dict(:magnitude => val)))
            end
        end
    end
    return weight_vec
end

function find_proper_bounds_for_graph_plot(p; x_margin=0.1, y_margin=0.1, z_margin=0.1)
    coords = p.node_pos[]
    isempty(coords) && return nothing

    dim = length(first(coords))
    @assert dim == 2 || dim == 3

    margins = (x_margin, y_margin, z_margin)

    bounds = ntuple(dim) do i
        vals = getindex.(coords, i)
        lo, hi = extrema(vals)
        span = hi - lo
        iszero(span) && (span = one(span))
        m = margins[i] * span
        (lo - m, hi + m)
    end

    return Tuple(Iterators.flatten(bounds))
end

function set_proper_bounds_for_graph_plot!(ax::Axis, p; kwargs...)
    bounds = find_proper_bounds_for_graph_plot(p; kwargs...)
    isnothing(bounds) || limits!(ax, bounds...)
    return nothing
end

function set_proper_bounds_for_graph_plot!(ax::Axis3, p; kwargs...)
    bounds = find_proper_bounds_for_graph_plot(p; kwargs...)
    isnothing(bounds) || limits!(ax, bounds...)
    return nothing
end

_render_graph_symbolic(expr) = replace(sprint(show, MIME"text/plain"(), expr), '\n' => ' ')

function _edge_interface_label(
    Bnc::Bnc, from, to; log_space::Bool=false, lhs_idx::Union{Nothing, Integer}=nothing
)
    C, C0 = get_interface(Bnc, from, to)
    if isnothing(lhs_idx) || abs(C[lhs_idx]) <= 1e-10
        cond = show_condition_poly(C, C0, 0; syms=qK_sym(Bnc), log_space=log_space)
        return _render_graph_symbolic(cond)
    end
    eq = solve_sym_expr(C, C0, qK_sym(Bnc), lhs_idx; log_space=log_space)
    return string(_render_graph_symbolic(eq.lhs), " > ", _render_graph_symbolic(eq.rhs))
end

function get_edge_labels(
    Bnc::Bnc;
    half::Bool=false,
    f=nothing,
    log_space::Bool=false,
    lhs_idx::Union{Nothing, Integer}=nothing,
)::Dict{Edge, String}
    vg = get_regimes_graph!(Bnc)
    labels = Dict{Edge, String}()
    render = if isnothing(f)
        (from, to) ->
        _edge_interface_label(Bnc, from, to; log_space=log_space, lhs_idx=lhs_idx)
    else
        f
    end
    for (i, edges) in enumerate(vg.neighbors)
        get_nullity(Bnc, i) > 1 && continue
        for e in edges
            if !_edge_has_qK_interface(vg, e) || (half && e.to < i)
                continue
            end
            labels[Edge(i, e.to)] = render(i, e.to)
        end
    end
    return labels
end

@inline _point_type(plot_dim::Integer) = plot_dim == 3 ? Point3f : Point2f
_default_graph_layout(plot_dim::Integer) = Spring(; dim=plot_dim)

function _resolve_graph_layout(grh::AbstractGraph, layout; plot_dim::Integer=2)
    P = _point_type(plot_dim)
    return layout isa AbstractVector ? P.(layout) : P.(layout(grh))
end

function get_node_positions(model::Bnc; layout=nothing, plot_dim::Integer=2, kwargs...)
    layout = isnothing(layout) ? _default_graph_layout(plot_dim) : layout
    return _resolve_graph_layout(get_neighbor_graph_x(model), layout; plot_dim=plot_dim)
end

function get_node_positions(
    grh::AbstractGraph; layout=nothing, plot_dim::Integer=2, kwargs...
)
    layout = isnothing(layout) ? _default_graph_layout(plot_dim) : layout
    return _resolve_graph_layout(grh, layout; plot_dim=plot_dim)
end

get_node_positions(p) = p.node_pos[]
function set_node_positions(p, new_pos)
    P = isempty(p.node_pos[]) ? Point2f : typeof(first(p.node_pos[]))
    return p.node_pos[] = P.(new_pos)
end

function get_node_colors(
    model,
    regimes=nothing;
    singular_color="#CCCCFF",
    asymptotic_color="#FFCCCC",
    regular_color="#CCFFCC",
)::Vector{String}
    all_regimes = isnothing(regimes) ? get_binding_indices(model) : regimes
    node_colors = Vector{String}(undef, length(all_regimes))
    for (i, j) in enumerate(all_regimes)
        if is_singular(model, j)
            node_colors[i] = singular_color
        elseif is_asymptotic(model, j)
            node_colors[i] = asymptotic_color
        else
            node_colors[i] = regular_color
        end
    end
    return node_colors
end

function get_node_labels(model::Bnc)
    return [
        join(getproperty.(dominance_labels(rgm).q, :text), "\n")
        for rgm in _bind_regimes_data(model)
    ]
end

function get_node_size(model::Bnc; default_node_size=50, asymptotic=true, kwargs...)
    result = calc_R(analyze_regimes(model; coordinates=:qK); asymptotic, kwargs...)
    n_positive = count(value -> !ismissing(value.R) && value.R > 0,
        values(result.per_region))
    return Dict(id => (ismissing(value.R) || value.R <= 0 ? default_node_size :
        default_node_size * sqrt(value.R * n_positive))
        for (id, value) in result.per_region)
end

@inline function _node_subset_by_nullity(model::Bnc; hide_nullity_ge_2::Bool=false)
    return if hide_nullity_ge_2
        [i for i in 1:n_regimes(model) if get_nullity(model, i) <= 1]
    else
        collect(1:n_regimes(model))
    end
end

function _regime_graph_kind(grh::RegimeGraph)
    isnothing(grh.bn) && return :polyhedron
    haskey(grh.space_idx, :qKk) && return :bnc
    haskey(grh.space_idx, :v) && return :catalysis
    return :binding
end

function _regime_graph_space_syms(grh::RegimeGraph, space::Symbol)
    if space === :x
        return x_sym(grh.bn)
    elseif space === :qK
        return qK_sym(grh.bn)
    elseif space === :v
        return v_sym(grh.bn)
    elseif space === :xk
        return xk_sym(grh.bn)
    elseif space === :qKk
        return qKk_sym(grh.bn)
    elseif space === :wKk
        return wKk_sym(grh.bn)
    end
    dim = grh.hp_data[_space(grh, space)].dim
    return Symbolics.variables(space, 1:dim)
end

function _edge_condition(grh::RegimeGraph, edge::RegimeEdge, space::Symbol)
    space_idx = _space(grh, space)
    idx, sign = _edge_idx_sign(edge, space_idx)
    idx == 0 && return nothing

    data = grh.hp_data[space_idx]
    hp = get_hyperplane(data, idx)
    if data isa MatrixHelper
        C, C0 = _calc_c_c0(hp, data.n, sign)
        return C[:, 1], C0
    else
        return _calc_c_c0(hp, sign)
    end
end

function _edge_condition_label(
    grh::RegimeGraph,
    edge::RegimeEdge,
    space::Symbol;
    log_space::Bool=false,
    lhs_idx::Union{Nothing, Integer}=nothing,
)
    data = _edge_condition(grh, edge, space)
    isnothing(data) && return ""
    C, C0 = data
    syms = _regime_graph_space_syms(grh, space)
    if !isnothing(lhs_idx) && lhs_idx <= length(C) && abs(Float64(C[lhs_idx])) > 1e-10
        eq = solve_sym_expr(C, C0, syms, lhs_idx; log_space=log_space)
        return string(_render_graph_symbolic(eq.lhs), " > ", _render_graph_symbolic(eq.rhs))
    end
    return _render_graph_symbolic(
        show_condition_poly(C, C0; syms=syms, log_space=log_space)
    )
end

function _regime_graph_edge_labels(
    grh::RegimeGraph,
    space::Symbol;
    log_space::Bool=false,
    lhs_idx::Union{Nothing, Integer}=nothing,
)::Dict{Edge, String}
    labels = Dict{Edge, String}()
    for (i, edges) in enumerate(grh.neighbors)
        for e in edges
            e.to < i && continue
            _edge_has_space(e, grh, space) || continue
            labels[Edge(i, e.to)] = _edge_condition_label(
                grh, e, space; log_space=log_space, lhs_idx=lhs_idx
            )
        end
    end
    return labels
end

function _catalysis_node_label(rgm::CatalysisRegime)
    labels = dominance_labels(rgm)
    return join(getproperty.([labels.f_plus; labels.f_minus], :text), "\n")
end

function _regime_index_text_offset(plot, labels, node_sizes)
    fontsize = plot.ilabels_fontsize[]
    fontsize = fontsize isa Real ? Float64(fontsize) : maximum(Float64.(fontsize))
    line_count = maximum((count(==('\n'), string(label)) + 1 for label in labels); init=1)
    label_half_height = 0.625 * fontsize * line_count
    node_radius = maximum(Float64.(node_sizes); init=0.0) / 2
    return (0, ceil(Int, max(label_half_height, node_radius) + 8))
end

function _regime_graph_node_labels(grh::RegimeGraph)
    kind = _regime_graph_kind(grh)
    if kind === :polyhedron
        return string.(1:length(grh.neighbors))
    elseif kind === :binding
        return get_node_labels(get_binding_network(grh))
    elseif kind === :catalysis
        return _catalysis_node_label.(get_catalysis_regimes(grh.bn))
    else
        return [
            let labels = dominance_labels(rgm)
                join(getproperty.([labels.q; labels.f_plus; labels.f_minus], :text), "\n")
            end for rgm in get_bnc_regimes(grh.bn; feasible=nothing)
        ]
    end
end

function _bnc_color_nullity(rgm::BncRegime, edge_space::Symbol)
    if edge_space === :qKk
        return get_nullity(get_binding_regime(rgm))
    elseif edge_space === :wKk
        return get_nullity(rgm)
    else
        return get_nullity(rgm)
    end
end

function _regime_graph_node_colors(
    grh::RegimeGraph;
    edge_space::Symbol=_first_space(grh, (:qK, :qKk, :xk, :wKk, :v, :x)),
    singular_color="#CCCCFF",
    asymptotic_color="#FFCCCC",
    regular_color="#CCFFCC",
)
    kind = _regime_graph_kind(grh)
    if kind === :polyhedron
        return fill(regular_color, length(grh.neighbors))
    elseif kind === :binding
        return get_node_colors(
            get_binding_network(grh);
            singular_color=singular_color,
            asymptotic_color=asymptotic_color,
            regular_color=regular_color,
        )
    elseif kind === :catalysis
        return [
            is_asymptotic(rgm) ? asymptotic_color : regular_color for
            rgm in get_catalysis_regimes(grh.bn)
        ]
    else
        return map(vec(grh.bn.BncRegimes)) do rgm
            if _bnc_color_nullity(rgm, edge_space) > 0
                singular_color
            elseif any(is_asymptotic(rgm))
                asymptotic_color
            else
                regular_color
            end
        end
    end
end

function _regime_graph_node_size(grh::RegimeGraph; default_node_size=50, kwargs...)
    _regime_graph_kind(grh) === :polyhedron &&
        return fill(default_node_size, length(grh.neighbors))
    _regime_graph_kind(grh) === :binding && return get_node_size(
        get_binding_network(grh); default_node_size=default_node_size, kwargs...
    )
    return fill(default_node_size, length(grh.neighbors))
end

function _node_subset_by_nullity(
    grh::RegimeGraph;
    hide_nullity_ge_2::Bool=false,
    edge_space::Symbol=_first_space(grh, (:qK, :qKk, :xk, :wKk, :v, :x)),
)
    kind = _regime_graph_kind(grh)
    if kind === :bnc
        nodes = [
            i for i in eachindex(grh.bn.BncRegimes) if is_feasible(grh.bn.BncRegimes[i])
        ]
        hide_nullity_ge_2 || return nodes
        return [
            i for i in nodes if _bnc_color_nullity(grh.bn.BncRegimes[i], edge_space) <= 1
        ]
    end
    hide_nullity_ge_2 || return collect(1:length(grh.neighbors))
    if kind === :polyhedron
        return collect(1:length(grh.neighbors))
    elseif kind === :binding
        model = get_binding_network(grh)
        return [i for i in 1:length(grh.neighbors) if get_nullity(model, i) <= 1]
    else
        return collect(1:length(grh.neighbors))
    end
end

function _regime_graph_title(grh::RegimeGraph, edge_space::Symbol)
    kind = _regime_graph_kind(grh)
    prefix = if kind === :polyhedron
        "Polyhedron"
    elseif kind === :binding
        "Binding"
    elseif kind === :catalysis
        "Catalysis"
    else
        "Bnc"
    end
    return "$prefix regime graph (:$edge_space)"
end

function _filter_edge_labels_for_nodes(
    edge_labels, grh::AbstractGraph, keep_nodes::Vector{Int}
)
    keep_set = Set(keep_nodes)
    old_to_new = Dict(keep_nodes[i] => i for i in eachindex(keep_nodes))

    if edge_labels isa Dict
        labels = Dict{Edge, Any}()
        for (e, lbl) in edge_labels
            (e.src in keep_set && e.dst in keep_set && has_edge(grh, e.src, e.dst)) ||
                continue
            labels[Edge(old_to_new[e.src], old_to_new[e.dst])] = lbl
        end
        return labels
    elseif edge_labels isa AbstractVector
        labels = Any[]
        for (e, lbl) in zip(edges(grh), edge_labels)
            (src(e) in keep_set && dst(e) in keep_set) || continue
            push!(labels, lbl)
        end
        return labels
    else
        return edge_labels
    end
end

function _edge_attributes_by_identity(value, graph::AbstractGraph)
    value isa AbstractVector || return value
    length(value) == ne(graph) || throw(DimensionMismatch(
        "per-edge attributes have length $(length(value)); expected $(ne(graph)).",
    ))
    return Dict(edge => attribute for (edge, attribute) in zip(edges(graph), value))
end

@inline function _hide_isolated_nodes(
    grh::AbstractGraph, nodes::AbstractVector{<:Integer}; hide::Bool=false
)
    hide || return collect(Int.(nodes))
    return [Int(i) for i in nodes if degree(grh, i) > 0]
end

function _materialize_node_sizes(raw_node_size, node_indices::AbstractVector{<:Integer})
    if raw_node_size isa AbstractDict
        return [raw_node_size[i] for i in node_indices]
    else
        vals = collect(raw_node_size)
        return vals[node_indices]
    end
end

function draw_graph(model; kwargs...)
    return draw_graph(get_binding_network(model), get_neighbor_graph_qK(model); kwargs...)
end
function draw_graph(model::CatalysisData, grh=nothing; kwargs...)
    return draw_graph(isnothing(grh) ? get_catalysis_regimes_graph!(model) : grh; kwargs...)
end

"""
    draw_graph(grh::SIMOPaths; kwargs...) -> (Figure, Axis/Axis3, GraphPlot)

Draw the qK-neighbor graph associated with a `SIMOPaths` object.

This is a convenience wrapper around [`draw_graph(model::Bnc, grh; kwargs...)`] that:

  - uses `get_binding_network(grh)` as the underlying model,
  - uses `get_neighbor_graph_qK(grh)` as the graph to render,
  - and, by default, labels each edge with the symbolic qK-interface condition for the
    scanned coordinate `grh.change_qK_idx`.

# Keyword Arguments

  - `layout`: Graph layout object or explicit node positions.
  - `edge_labels`: Override the default symbolic edge labels.
  - `use_x_space_neighbor_layout=true`: When `true`, node positions are computed from the
    x-neighbor graph layout even though the plotted graph is the qK-neighbor graph.
  - `plot_dim=2`: Plot in 2D or 3D.
  - `kwargs...`: Passed through to the underlying `graphplot!` call.

# Returns

  - `(f, ax, p)`: the Makie figure, axis, and graph plot object.
"""
function draw_graph(
    grh::SIMOPaths;
    layout=nothing,
    edge_labels=nothing,
    edge_linestyle=nothing,
    asymptotic::Bool=grh.asymptotic,
    use_x_space_neighbor_layout::Bool=true,
    plot_dim::Integer=2,
    kwargs...,
)
    bn = get_binding_network(grh)
    qk_grh = get_neighbor_graph_qK(grh)
    edge_labels = _edge_attributes_by_identity(edge_labels, qk_grh)
    edge_linestyle = _edge_attributes_by_identity(edge_linestyle, qk_grh)
    styles = _simo_recession_edge_styles(grh, qk_grh)
    if asymptotic
        qk_grh = copy(qk_grh)
        for (edge, style) in styles
            style === :solid || rem_edge!(qk_grh, src(edge), dst(edge))
        end
    end
    edge_labels = if isnothing(edge_labels)
        get_edge_labels(bn; lhs_idx=grh.change_qK_idx, log_space=false)
    else
        edge_labels
    end
    return draw_graph(
        bn,
        qk_grh;
        edge_labels=edge_labels,
        edge_linestyle=isnothing(edge_linestyle) ? styles : edge_linestyle,
        layout=layout,
        use_x_space_neighbor_layout=use_x_space_neighbor_layout,
        plot_dim=plot_dim,
        kwargs...,
    )
end

"""
    draw_graph(grh::RegimeGraph; chart=nothing, kwargs...)

Draw a binding, catalysis, or Bnc `RegimeGraph`.

`chart` selects which edge layer to render. Useful values are:

  - binding graph: `:x`, `:qK`
  - catalysis graph: `:v`, `:xk`
  - Bnc graph: `:xk`, `:qKk`, `:wKk`
"""
function draw_graph(
    rgm_grh::RegimeGraph;
    chart=nothing,
    edge_space=nothing,
    layout_chart=nothing,
    layout_edge_space=nothing,
    default_node_size=50,
    node_posi=nothing,
    node_size=nothing,
    edge_labels=nothing,
    edge_linestyle=nothing,
    asymptotic::Bool=false,
    node_labels=nothing,
    node_colors=nothing,
    add_rgm_idx::Bool=true,
    use_primary_space_neighbor_layout::Bool=true,
    hide_isolated_nodes::Bool=false,
    edge_label_log_space::Bool=false,
    edge_label_lhs_idx::Union{Nothing, Integer}=nothing,
    plot_dim::Integer=2,
    hide_nullity_ge_2::Bool=false,
    figsize=(1000, 1000),
    layout=nothing,
    kwargs...,
)
    plot_dim in (2, 3) || throw(ArgumentError("plot_dim must be 2 or 3."))
    chart = isnothing(chart) ? edge_space : chart
    layout_chart = isnothing(layout_chart) ? layout_edge_space : layout_chart
    chart = if isnothing(chart)
        _first_space(rgm_grh, (:qK, :qKk, :xk, :wKk, :v, :x))
    else
        Symbol(chart)
    end
    layout_chart = if isnothing(layout_chart)
        _first_space(rgm_grh, (:x, :v, :xk, :qK, :qKk, :wKk))
    else
        Symbol(layout_chart)
    end

    grh = get_neighbor_graph(rgm_grh; edge_space=chart)
    edge_labels = _edge_attributes_by_identity(edge_labels, grh)
    edge_linestyle = _edge_attributes_by_identity(edge_linestyle, grh)
    asymptotic && (grh = _filter_recession_edges(rgm_grh, grh))
    full_grh = grh
    edge_linestyle = isnothing(edge_linestyle) ?
        _recession_edge_styles(rgm_grh, full_grh) : edge_linestyle
    layout_grh_full = if use_primary_space_neighbor_layout
        get_neighbor_graph(rgm_grh; edge_space=layout_chart)
    else
        full_grh
    end
    layout = isnothing(layout) ? _default_graph_layout(plot_dim) : layout
    P = _point_type(plot_dim)

    edge_labels = if isnothing(edge_labels)
        _regime_graph_edge_labels(
        rgm_grh, chart; log_space=edge_label_log_space, lhs_idx=edge_label_lhs_idx
    )
    else
        edge_labels
    end
    node_labels =
        isnothing(node_labels) ? _regime_graph_node_labels(rgm_grh) : collect(node_labels)
    node_colors = if isnothing(node_colors)
        _regime_graph_node_colors(rgm_grh; edge_space=chart)
    else
        collect(node_colors)
    end
    raw_node_size = if isnothing(node_size)
        _regime_graph_node_size(rgm_grh; default_node_size=default_node_size)
    else
        node_size
    end

    keep_nodes =
        (x -> _hide_isolated_nodes(full_grh, x; hide=hide_isolated_nodes))(_node_subset_by_nullity(
            rgm_grh; hide_nullity_ge_2=hide_nullity_ge_2, edge_space=chart
        ))
    node_indices = if length(keep_nodes) < nv(grh)
        grh, _ = induced_subgraph(grh, keep_nodes)
        layout_grh, _ = induced_subgraph(layout_grh_full, keep_nodes)
        edge_labels = _filter_edge_labels_for_nodes(edge_labels, full_grh, keep_nodes)
        edge_linestyle = _filter_edge_labels_for_nodes(edge_linestyle, full_grh, keep_nodes)
        posi = if isnothing(node_posi)
            get_node_positions(layout_grh; layout=layout, plot_dim=plot_dim)
        else
            P.(node_posi)[keep_nodes]
        end
        node_labels = node_labels[keep_nodes]
        node_colors = node_colors[keep_nodes]
        keep_nodes
    else
        edge_labels isa Dict && (
            edge_labels = _filter_edge_labels_for_nodes(
                edge_labels, full_grh, collect(1:nv(full_grh))
            )
        )
        edge_linestyle isa Dict && (
            edge_linestyle = _filter_edge_labels_for_nodes(
                edge_linestyle, full_grh, collect(1:nv(full_grh))
            )
        )
        posi = if isnothing(node_posi)
            get_node_positions(layout_grh_full; layout=layout, plot_dim=plot_dim)
        else
            P.(node_posi)
        end
        collect(1:length(node_labels))
    end
    node_size_vec = _materialize_node_sizes(raw_node_size, node_indices)
    regime_idx_texts = "#" .* string.(node_indices)

    f = Figure(; size=figsize)
    ax = if plot_dim == 3
        Axis3(f[1, 1]; title=_regime_graph_title(rgm_grh, chart))
    else
        Axis(f[1, 1]; title=_regime_graph_title(rgm_grh, chart), titlealign=:right, titlegap=2)
    end

    p = graphplot!(
        ax,
        grh;
        node_color=node_colors,
        elabels=edge_labels,
        node_size=node_size_vec,
        ilabels=plot_dim == 3 ? nothing : node_labels,
        layout=posi,
        arrow_size=20,
        arrow_shift=0.8,
        edge_color=(:black, 0.7),
        edge_linestyle=edge_linestyle,
        kwargs...,
    )
    if ax isa Axis
        hidedecorations!(ax)
        hidespines!(ax)
    end
    set_proper_bounds_for_graph_plot!(ax, p)

    if plot_dim == 3
        add_nodes_text!(ax, p, node_labels; align=(:center, :center), offset=(0, 0))
        add_rgm_idx && add_nodes_text!(
            ax, p, regime_idx_texts; align=(:center, :bottom),
            offset=_regime_index_text_offset(p, node_labels, node_size_vec),
        )
    else
        add_rgm_idx && add_nodes_text!(
            ax, p, regime_idx_texts;
            offset=_regime_index_text_offset(p, node_labels, node_size_vec),
        )
    end
    return f, ax, p
end

"""
    draw_graph(model::Bnc, grh=nothing; kwargs...) -> (Figure, Axis/Axis3, GraphPlot)

Draw a regime-neighbor graph for a binding network model.

By default this renders the qK-neighbor graph of `model`. Nodes are regimes, node colors
encode regime type, and optional edge labels can show symbolic interface conditions.

# Arguments

  - `model`: The binding network model.
  - `grh`: The graph to draw. If omitted, `get_neighbor_graph_qK(model)` is used.

# Keyword Arguments

  - `default_node_size=50`: Reference node size when `node_size` is not provided.
  - `node_posi=nothing`: Explicit node positions. Otherwise a layout is computed.
  - `node_size=nothing`: Explicit node sizes. Otherwise derived from regime R values.
  - `edge_labels=nothing`: Edge labels. If omitted, symbolic interface labels are generated.
  - `node_labels=nothing`: Override node labels.
  - `node_colors=nothing`: Override node colors.
  - `add_rgm_idx=true`: Overlay regime indices like `#1`, `#2`, ...
  - `use_x_space_neighbor_layout=true`: Use the x-neighbor graph to compute node layout.
  - `hide_isolated_nodes=false`: Remove degree-zero nodes from the displayed graph.
  - `edge_label_log_space=false`: Show default edge labels in log space.
  - `edge_label_lhs_idx=nothing`: When set, solve default edge labels for one qK coordinate.
  - `plot_dim=2`: Plot in 2D or 3D.
  - `hide_nullity_ge_2=false`: Hide regimes whose nullity is greater than 1.
  - `figsize=(1000, 1000)`: Makie figure size in pixels.
  - `layout=nothing`: Layout object or explicit positions.
  - `kwargs...`: Forwarded to `graphplot!`.

# Returns

  - `(f, ax, p)`: the Makie figure, axis, and graph plot object.
"""
function draw_graph(
    model::Bnc,
    grh=nothing;
    default_node_size=50,
    node_posi=nothing,
    node_size=nothing,
    edge_labels=nothing,
    edge_linestyle=nothing,
    asymptotic::Bool=false,
    node_labels=nothing,
    node_colors=nothing,
    add_rgm_idx::Bool=true,
    use_x_space_neighbor_layout::Bool=true,
    hide_isolated_nodes::Bool=false,
    edge_label_log_space::Bool=false,
    edge_label_lhs_idx::Union{Nothing, Integer}=nothing,
    plot_dim::Integer=2,
    hide_nullity_ge_2::Bool=false,
    figsize=(1000, 1000),
    layout=nothing,
    chart=nothing,
    edge_space=nothing,
    layout_chart=nothing,
    layout_edge_space=nothing,
    kwargs...,
)
    plot_dim in (2, 3) || throw(ArgumentError("plot_dim must be 2 or 3."))
    if grh isa RegimeGraph
        return draw_graph(
            grh;
            chart=isnothing(chart) ? edge_space : chart,
            layout_chart=isnothing(layout_chart) ? layout_edge_space : layout_chart,
            default_node_size=default_node_size,
            node_posi=node_posi,
            node_size=node_size,
            edge_labels=edge_labels,
            edge_linestyle=edge_linestyle,
            asymptotic=asymptotic,
            node_labels=node_labels,
            node_colors=node_colors,
            add_rgm_idx=add_rgm_idx,
            use_primary_space_neighbor_layout=use_x_space_neighbor_layout,
            hide_isolated_nodes=hide_isolated_nodes,
            edge_label_log_space=edge_label_log_space,
            edge_label_lhs_idx=edge_label_lhs_idx,
            plot_dim=plot_dim,
            hide_nullity_ge_2=hide_nullity_ge_2,
            figsize=figsize,
            layout=layout,
            kwargs...,
        )
    end
    grh = isnothing(grh) ? get_neighbor_graph_qK(model) : grh
    edge_labels = _edge_attributes_by_identity(edge_labels, grh)
    edge_linestyle = _edge_attributes_by_identity(edge_linestyle, grh)
    rgm_graph = get_regimes_graph!(model)
    asymptotic && (grh = _filter_recession_edges(rgm_graph, grh))
    full_grh = grh
    edge_linestyle = isnothing(edge_linestyle) ?
        _recession_edge_styles(rgm_graph, full_grh) : edge_linestyle
    layout_grh_full = use_x_space_neighbor_layout ? get_neighbor_graph_x(model) : full_grh
    layout = isnothing(layout) ? _default_graph_layout(plot_dim) : layout
    P = _point_type(plot_dim)

    edge_labels = if isnothing(edge_labels)
        get_edge_labels(model; log_space=edge_label_log_space, lhs_idx=edge_label_lhs_idx)
    else
        edge_labels
    end
    node_labels = isnothing(node_labels) ? get_node_labels(model) : collect(node_labels)
    node_colors = isnothing(node_colors) ? get_node_colors(model) : collect(node_colors)
    raw_node_size = if isnothing(node_size)
        get_node_size(model; default_node_size=default_node_size)
    else
        node_size
    end

    keep_nodes =
        (x -> _hide_isolated_nodes(full_grh, x; hide=hide_isolated_nodes))(_node_subset_by_nullity(
            model; hide_nullity_ge_2=hide_nullity_ge_2
        ))
    node_indices = if length(keep_nodes) < nv(grh)
        grh, _ = induced_subgraph(grh, keep_nodes)
        layout_grh, _ = induced_subgraph(layout_grh_full, keep_nodes)
        edge_labels = _filter_edge_labels_for_nodes(edge_labels, full_grh, keep_nodes)
        edge_linestyle = _filter_edge_labels_for_nodes(edge_linestyle, full_grh, keep_nodes)
        posi = if isnothing(node_posi)
            get_node_positions(layout_grh; layout=layout, plot_dim=plot_dim)
        else
            P.(node_posi)[keep_nodes]
        end
        node_labels = node_labels[keep_nodes]
        node_colors = node_colors[keep_nodes]
        keep_nodes
    else
        edge_labels isa Dict && (
            edge_labels = _filter_edge_labels_for_nodes(
                edge_labels, full_grh, collect(1:nv(full_grh))
            )
        )
        edge_linestyle isa Dict && (
            edge_linestyle = _filter_edge_labels_for_nodes(
                edge_linestyle, full_grh, collect(1:nv(full_grh))
            )
        )
        posi = if isnothing(node_posi)
            get_node_positions(layout_grh_full; layout=layout, plot_dim=plot_dim)
        else
            P.(node_posi)
        end
        collect(1:length(node_labels))
    end
    node_size_vec = _materialize_node_sizes(raw_node_size, node_indices)
    regime_idx_texts = "#" .* string.(node_indices)

    f = Figure(; size=figsize)
    ax = if plot_dim == 3
        Axis3(f[1, 1]; title="Dominant mode of " * strip_before_bracket(repr(model.q_sym)))
    else
        Axis(
            f[1, 1];
            title="Dominant mode of " * strip_before_bracket(repr(model.q_sym)),
            titlealign=:right,
            titlegap=2,
        )
    end

    p = graphplot!(
        ax,
        grh;
        node_color=node_colors,
        elabels=edge_labels,
        node_size=node_size_vec,
        ilabels=plot_dim == 3 ? nothing : node_labels,
        layout=posi,
        arrow_size=20,
        arrow_shift=0.8,
        edge_color=(:black, 0.7),
        edge_linestyle=edge_linestyle,
        kwargs...,
    )
    if ax isa Axis
        hidedecorations!(ax)
        hidespines!(ax)
    end
    set_proper_bounds_for_graph_plot!(ax, p)

    if plot_dim == 3
        add_nodes_text!(ax, p, node_labels; align=(:center, :center), offset=(0, 0))
        add_rgm_idx && add_nodes_text!(
            ax, p, regime_idx_texts; align=(:center, :bottom),
            offset=_regime_index_text_offset(p, node_labels, node_size_vec),
        )
    else
        add_rgm_idx && add_nodes_text!(
            ax, p, regime_idx_texts;
            offset=_regime_index_text_offset(p, node_labels, node_size_vec),
        )
    end
    return f, ax, p
end

function add_nodes_text!(
    ax, p, texts=nothing; align=(:center, :bottom), color=:black, offset=(0, 5), kwargs...
)
    posi = p.node_pos
    texts = isnothing(texts) ? "#" .* string.(1:length(posi[])) : texts
    text!(ax, posi; text=texts, align=align, color=color, offset=offset, kwargs...)
    return nothing
end

add_vertices_idx!(args...; kwargs...) = add_nodes_text!(args...; kwargs...)

function add_arrows!(ax, p, model, change_qK_idx; color=(:green, 0.5), kwargs...)
    edge_dir = get_edge_weight_vec(model, change_qK_idx)
    arws1 = map(edge_dir) do (edge, meta)
        u, v = edge.src, edge.dst
        mag = meta[:magnitude]
        p1 = p.node_pos[][u]
        p2 = p.node_pos[][v]
        Δp = p2 .- p1
        norm_Δp = norm(Δp)
        p1 = p1 .+ Δp / norm_Δp .* 0.1
        p2 = p2 .- Δp / norm_Δp .* 0.1
        shaftwidth = mag * 8
        tipwidth = mag * 15
        return [p1, p2], shaftwidth, tipwidth
    end
    for (points, shaftwidth, tipwidth) in arws1
        arrows2d!(
            ax,
            points...;
            shaftwidth=shaftwidth,
            tipwidth=tipwidth,
            tiplength=20,
            argmode=:endpoint,
            color=color,
            kwargs...,
        )
    end
    return nothing
end

draw_vertices_neighbor_graph(args...; kwargs...) = draw_graph(args...; kwargs...)
draw_qK_neighbor_grh(args...; kwargs...) = draw_graph(args...; kwargs...)
