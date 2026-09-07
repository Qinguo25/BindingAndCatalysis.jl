# -----------------------------------------------------------------------------
# AB_regime_map.jl
#
# A + B <-> C : exact vs reaction-polyhedra regime map
#
# Side-by-side maps of the binding regimes of
#
#     A + B <-> C ,   Kd = A*B / C
#
# over the plane log10(tA/Kd) x log10(tB/Kd), where
#
#     tA = A + C ,   tB = B + C
#
# are the conserved totals:
#
#   left  panel ("exact"):
#       concentrations from the closed-form quadratic solution of the
#       equilibrium equations; a regime is the pair of species that dominate
#       each conserved total (its largest term).
#       Implemented with assign_regime_x(..., asymptotic_only = false).
#
#   middle panel ("polyhedra"):
#       reaction-polyhedra theory: each regime is a vertex of the polyhedron
#       with a closed form log x = H log(q, K) + H0, valid on a polyhedron
#       (log-linear inequalities) in qK space.
#       Implemented with assign_regime_qK.
#
#   two far right panels ("SISO curves"):
#       exact free-A(tA) curves along the two horizontal slices (dashed lines
#       on the maps), one panel per slice, computed by homotopy integration
#       (x_traj_with_qK_change) and colored by the exact regime along the
#       curve.
#
# Three figures are produced:
#   - ab_regime_map.svg              : slices log10(tB/Kd) = -1, +1 on [-5, 5], A output
#   - ab_regime_map_slices_pm3.svg   : slices log10(tB/Kd) = -3, +3 on [-5, 5], A output
#   - ab_regime_map_C_slices_pm3.svg : slices log10(tB/Kd) = -3, +3 on [-5, 5], C output
#
# Each SISO curve gets its own panel.
#
# Usage (from the repository root):
#   julia --project=Examples Examples/AB_regime_map/ab_regime_map.jl
# -----------------------------------------------------------------------------

using CairoMakie
using BindingAndCatalysis

# -----------------------------------------------------------------------------
# 1. Build the model
# -----------------------------------------------------------------------------
# The equilibrium is encoded in N:  N * log10(x) = log10(K),
# so N = [1 1 -1] gives K = A*B/C = Kd.
model = Bnc(
    N     = [1 1 -1],
    x_sym = [:A, :B, :C],
    q_sym = [:tA, :tB],
    K_sym = [:Kd],
)

println("Conservation laws:")
display(show_conservation(model))
println("\nEquilibrium:")
display(show_equilibrium(model; log_space=false))

find_all_regimes!(model)
println("\nRegimes (perm = dominant species of [tA, tB]):")
for i in 1:n_regimes(model)
    println("\n  ", get_perm(model, i), "   (nullity = ", get_nullity(model, i), ")")
    display(show_expression_x(model, i; log_space=false))
    display(show_condition_qK(model, i; log_space=true))
end

# -----------------------------------------------------------------------------
# 2. Shared regime color map
# -----------------------------------------------------------------------------
species = [:A, :B, :C]
perms   = [get_perm(model, i) for i in 1:n_regimes(model)]
perm2id = Dict(perms[i] => i for i in eachindex(perms))
label(p) = "(" * join([string(species[j]) for j in p], ", ") * ")"

palette_10 = [
    "#C75B4A",  # venetian red
    "#5B7FAF",  # cobalt blue
    "#D4A24C",  # warm ochre
    "#8F9E6B",  # olive green
    "#9A8CB5",  # lavender
    "#E8886A",  # coral
    "#5E9B9B",  # teal
    "#C4A56C",  # dusty gold
    "#B08A9E",  # mauve
    "#7E9E7A",  # sage
]
cmap = get_color_map(perms; colormap = palette_10[1:4], render_func = label)

# -----------------------------------------------------------------------------
# 3. Figure builder: regime maps + SISO curves for given slices
# -----------------------------------------------------------------------------
function regime_figure(model; loglo::Float64, loghi::Float64, slices, out_idx::Int = 1, stat_n::Int = 200)
    Kd = 1.0                            # everything in units of Kd

    # ---- regime color per id (ids follow the perms order) ---------------------
    rgm_color = [cmap[p] for p in perms]

    # ---- mismatch stat on a small grid (not used for rendering) ---------------
    us = collect(range(loglo, loghi; length = stat_n))   # log10(tA/Kd)
    vs = collect(range(loglo, loghi; length = stat_n))   # log10(tB/Kd)
    LOGTA = repeat(us, 1, stat_n)
    LOGTB = repeat(vs', stat_n, 1)
    TA = exp10.(LOGTA)
    TB = exp10.(LOGTB)

    # Closed-form equilibrium: A*B = Kd*C, tA = A + C, tB = B + C  =>
    #   C = (tA + tB + Kd - sqrt((tA + tB + Kd)^2 - 4 tA tB)) / 2
    D      = sqrt.((TA .+ TB .+ Kd).^2 .- 4 .* TA .* TB)
    C_exct = (TA .+ TB .+ Kd .- D) ./ 2
    A_exct = TA .- C_exct
    B_exct = TB .- C_exct

    # Exact: largest term of each conserved total dominates.
    perm_exact = Matrix{Vector{Int}}(undef, stat_n, stat_n)
    for I in CartesianIndices(perm_exact)
        perm_exact[I] = assign_regime_x(
            model, [A_exct[I], B_exct[I], C_exct[I]]; asymptotic_only = false)
    end

    # Reaction polyhedra: log-space polyhedron conditions in qK space.
    perm_poly = Matrix{Vector{Int}}(undef, stat_n, stat_n)
    for I in CartesianIndices(perm_poly)
        logqK = [LOGTA[I], LOGTB[I], log10(Kd)]
        perm_poly[I] = assign_regime_qK(model, logqK; input_logspace = true)
    end

    mismatch = count(perm_exact .!= perm_poly) / length(perm_exact)

    # ---- exact regime polygons (analytic curved boundaries) -------------------
    # Boundaries are the exact tie lines:
    #   A = C  <=>  tB = Kd + tA/2  <=>  v = f(u),  f(x) = log10(1 + 10^x/2)
    #   B = C  <=>  tA = Kd + tB/2  <=>  u = f(v)
    # which intersect at u = v = log10(2). Each regime is a region delimited
    # by these two curves.
    f10(x) = log10(1 + exp10(x) / 2)
    u0 = log10(2.0)
    uu = collect(range(loglo, loghi; length = 800))
    left_idx  = findall(<(u0), uu)
    right_idx = findall(>(u0), uu)

    curve1a = [Point2f(x, f10(x)) for x in uu[left_idx]]; push!(curve1a, Point2f(u0, u0))
    curve1b = [Point2f(x, f10(x)) for x in uu[right_idx]]
    curve2a = [Point2f(f10(v), v) for v in uu[left_idx]]; push!(curve2a, Point2f(u0, u0))
    curve2b = [Point2f(f10(v), v) for v in uu[right_idx]]

    # join points and point-lists into one polygon (Points are StaticArrays, so
    # plain vcat would treat them as arrays and produce Vector{Any})
    mkpoly(parts...) = reduce(vcat, map(p -> p isa Point{2} ? [p] : p, parts))

    poly_exact = Dict{Int,Vector{Point2f}}(
        1 => mkpoly(Point2f(loglo, loglo), Point2f(loglo, curve1a[1][2]), curve1a, reverse(curve2a)),      # (A, B)
        2 => mkpoly(curve2a, curve1b, Point2f(loghi, loglo), Point2f(curve2a[1][1], loglo)),               # (A, C)
        3 => mkpoly(Point2f(loglo, loghi), Point2f(loglo, curve1a[1][2]), curve1a, curve2b,                # (C, B)
                    Point2f(curve2b[end][1], loghi)),
        4 => mkpoly(Point2f(u0, u0), curve1b, Point2f(loghi, loghi), Point2f(curve2b[end][1], loghi),      # (C, C)
                    reverse(curve2b)),
    )

    # ---- polyhedra regime polygons (straight log-space boundaries) ------------
    poly_poly = Dict{Int,Vector{Point2f}}(
        1 => mkpoly(Point2f(loglo, loglo), Point2f(0.0, loglo), Point2f(0.0, 0.0), Point2f(loglo, 0.0)),   # (A, B)
        2 => mkpoly(Point2f(0.0, loglo), Point2f(0.0, 0.0), Point2f(loghi, loghi), Point2f(loghi, loglo)), # (A, C)
        3 => mkpoly(Point2f(loglo, loghi), Point2f(loglo, 0.0), Point2f(0.0, 0.0), Point2f(loghi, loghi)),  # (C, B)
        # 4 = (C, C) is singular: only the diagonal line (drawn below)
    )

    fig    = Figure(size = (2700, 620), fontsize = 18)

    # --- left panel: exact ----------------------------------------------------
    ax1 = Axis(fig[1, 1];
        title  = "Exact (closed-form equilibrium)",
        xlabel = "log₁₀(tA / Kd)",
        ylabel = "log₁₀(tB / Kd)",
        aspect = 1,
    )
    for id in 1:4
        poly!(ax1, poly_exact[id]; color = rgm_color[id], strokecolor = :transparent)
    end
    limits!(ax1, loglo, loghi, loglo, loghi)

    # borders of the polyhedra approximation (dotted)
    lines!(ax1, [loglo, 0.0], [0.0, 0.0]; color = :black, linestyle = :dot, linewidth = 2)
    lines!(ax1, [0.0, 0.0], [loglo, 0.0]; color = :black, linestyle = :dot, linewidth = 2)
    lines!(ax1, [0.0, loghi], [0.0, loghi]; color = :black, linestyle = :dot, linewidth = 2)

    # --- middle panel: reaction-polyhedra approximation -----------------------
    ax2 = Axis(fig[1, 2];
        title  = "Reaction-polyhedra approximation",
        xlabel = "log₁₀(tA / Kd)",
        ylabel = "log₁₀(tB / Kd)",
        aspect = 1,
    )
    for id in 1:3
        poly!(ax2, poly_poly[id]; color = rgm_color[id], strokecolor = :transparent)
    end
    limits!(ax2, loglo, loghi, loglo, loghi)

    # regime 4 (C, C): singular in the polyhedra approximation, it only lives
    # on the line tA = tB >= Kd
    lines!(ax2, [0.0, loghi], [0.0, loghi];
        color = rgm_color[4], linewidth = 3)

    # --- slices whose SISO curves are plotted on the right --------------------
    for slice_v in slices
        lines!(ax1, [loglo, loghi], [slice_v, slice_v]; color = :black, linestyle = :dash, linewidth = 1.5)
        lines!(ax2, [loglo, loghi], [slice_v, slice_v]; color = :black, linestyle = :dash, linewidth = 1.5)
    end

    # --- right panels: exact output species(tA) along each slice, one panel each
    # SISO: with tB and Kd fixed, each species is a single-valued function of tA.
    out_sym = species[out_idx]
    siso_axes = Axis[]
    for (col, slice_v) in enumerate(slices)
        slice_txt = (slice_v >= 0 ? "+" : "") * string(round(Int, slice_v))
        ax = Axis(fig[1, 2 + col];
            title  = "Exact $(out_sym)(tA),  log₁₀(tB/Kd) = " * slice_txt,
            xlabel = "log₁₀(tA / Kd)",
            ylabel = "log₁₀($(out_sym) / Kd)",
            aspect = 1,
        )
        ax.xgridvisible = false
        ax.ygridvisible = false

        start_logqK = [loglo, slice_v, log10(Kd)]
        end_logqK   = [loghi, slice_v, log10(Kd)]
        logx = x_traj_with_qK_change(model, start_logqK, end_logqK;
            input_logspace=true, output_logspace=true,
            npoints=500, ensure_manifold=true)[2]

        uu    = collect(range(loglo, loghi; length = length(logx)))
        log_out = getindex.(logx, out_idx)
        rgms  = [assign_regime_x(model, x; input_logspace=true,
                                 asymptotic_only=false, return_idx=true) for x in logx]
        colors = [cmap[get_perm(model, idx)] for idx in rgms]

        lines!(ax, uu, log_out; color = colors, linewidth = 3)

        # vertical dashed lines where the exact regime changes along the curve
        switch_u = [(uu[i] + uu[i+1]) / 2 for i in 1:(length(rgms)-1) if rgms[i] != rgms[i+1]]
        vlines!(ax, switch_u; linestyle = :dash, color = :black, linewidth = 1.5)

        push!(siso_axes, ax)
    end
    linkyaxes!(siso_axes...)

    add_rgm_colorbar!(fig, cmap)

    slices_txt = join([((s >= 0 ? "+" : "") * string(round(Int, s))) for s in slices], ", ")
    Label(fig[2, 1:4],
        "Colors: dominant species of each total (tA, tB).   " *
        "Dotted lines: polyhedra borders.   Solid line: singular (C, C) regime.   " *
        "Dashed lines: slices at log₁₀(tB/Kd) = " * slices_txt * ".",
        tellwidth = false)

    return fig, mismatch
end

# -----------------------------------------------------------------------------
# 4. Build the two figures
# -----------------------------------------------------------------------------
fig1, mism1 = regime_figure(model; loglo = -5.0, loghi = 5.0, slices = (-1.0, 1.0))
out1 = joinpath(@__DIR__, "ab_regime_map.svg")
save(out1, fig1)
println("\nFigure 1 saved to ", out1,
        "   (mismatch ", round(100 * mism1; digits = 2), "%)")

fig2, mism2 = regime_figure(model; loglo = -5.0, loghi = 5.0, slices = (-3.0, 3.0))
out2 = joinpath(@__DIR__, "ab_regime_map_slices_pm3.svg")
save(out2, fig2)
println("Figure 2 saved to ", out2,
        "   (mismatch ", round(100 * mism2; digits = 2), "%)")

fig3, mism3 = regime_figure(model; loglo = -5.0, loghi = 5.0, slices = (-3.0, 3.0), out_idx = 3)
out3 = joinpath(@__DIR__, "ab_regime_map_C_slices_pm3.svg")
save(out3, fig3)
println("Figure 3 saved to ", out3,
        "   (mismatch ", round(100 * mism3; digits = 2), "%)")
