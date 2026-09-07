# -----------------------------------------------------------------------------
# type_curves.jl
#
# One exact SISO curve per monotonicity function type of the CDN3 network
# (input tA, output = one dimer). The five types are the distinct sign
# patterns of the reaction-order profiles found in cdn3_siso.jl:
#
#   1. monotone increasing                            (AA)
#   2. increasing then flat                           (AB)
#   3. flat then decreasing                           (BC)
#   4. flat then increasing then decreasing           (BB, the "bump")
#   5. flat then increasing then flat then decreasing (BB)
#
# For each type a "biologically plausible" representative is chosen: inside
# the path condition polyhedron of a typical path of that type, we solve an
# LP for the interior point that minimizes max |log10(parameter)|, i.e. the
# point closest to tB = tC = K = 1. The exact equilibrium curve is then
# integrated (homotopy) at that parameter point and plotted, colored by the
# exact regime along the curve.
#
# Output:
#   - monotonicity_type_curves.svg
#   - the chosen parameters are printed to stdout
#
# Usage (from the repository root):
#   julia --project=Examples Examples/CDN3_SISO/type_curves.jl
# -----------------------------------------------------------------------------

using BindingAndCatalysis
using CairoMakie
using Printf

const JuMP = BindingAndCatalysis.JuMP
const Clarabel = BindingAndCatalysis.Clarabel

# -----------------------------------------------------------------------------
# 1. Model, regimes, SISO paths and path polyhedra
# -----------------------------------------------------------------------------
N = [
    2 0 0 -1 0 0 0 0 0     # A + A <-> AA
    0 2 0 0 -1 0 0 0 0     # B + B <-> BB
    0 0 2 0 0 -1 0 0 0     # C + C <-> CC
    1 1 0 0 0 0 -1 0 0     # A + B <-> AB
    1 0 1 0 0 0 0 -1 0     # A + C <-> AC
    0 1 1 0 0 0 0 0 -1     # B + C <-> BC
]
x_sym = [:A, :B, :C, :AA, :BB, :CC, :AB, :AC, :BC]
q_sym = [:tA, :tB, :tC]
K_sym = [:K_AA, :K_BB, :K_CC, :K_AB, :K_AC, :K_BC]
model = Bnc(N = N, x_sym = x_sym, q_sym = q_sym, K_sym = K_sym)

find_all_regimes!(model)
pths = SISOPaths(model, :tA)
polys = get_polyhedra(pths)

# -----------------------------------------------------------------------------
# 2. One representative (output, reaction-order profile) per function type
# -----------------------------------------------------------------------------
# The BB "bump" type is given a hand-designed parameter point (instead of the
# LP one): with tB = 0.3, tC = 1, K_AB = K_BB = 1, K_CC = 10, K_AC = 0.3,
# K_BC = 0.0056 and very weak K_AA = 1000 (so free A dominates tA over the
# whole window), the exact BB curve rises and falls by equal amounts (about
# 1.7 decades each) on each side of the peak, and the panel limits below are
# centered on the peak.
types = [
    (; name = "increasing then flat",                           out = :AB, prof = [1.0, 0.0],
       custom_pt = nothing, custom_xlims = nothing),
    (; name = "flat then decreasing",                           out = :BC, prof = [0.0, -1.0],
       custom_pt = nothing, custom_xlims = nothing),
    (; name = "flat then increasing then decreasing",           out = :BB, prof = [0.0, 1.0, -1.0],
       custom_pt = [log10(0.3), 0.0, log10(1000.0), 0.0, 1.0, 0.0, log10(0.3), log10(0.0056)],
       custom_xlims = (-1.0, 2.2)),
]

# -----------------------------------------------------------------------------
# 3. LP: deepest feasible point of the path polyhedron closest to all-ones
# -----------------------------------------------------------------------------
function plausible_point(C, C0; margin = 1.0)
    mdl = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(mdl)
    n = size(C, 2)
    JuMP.@variable(mdl, x[1:n])
    JuMP.@variable(mdl, t >= 0)
    JuMP.@constraint(mdl, [i = 1:n], x[i] <= t)
    JuMP.@constraint(mdl, [i = 1:n], x[i] >= -t)
    JuMP.@constraint(mdl, C * x .+ C0 .>= margin)
    JuMP.@objective(mdl, Min, t)
    JuMP.optimize!(mdl)
    return JuMP.termination_status(mdl) == JuMP.OPTIMAL ? JuMP.value.(x) : nothing
end

# -----------------------------------------------------------------------------
# 4. Exact curves at the chosen points
# -----------------------------------------------------------------------------
LOGLO, LOGHI = -4.0, 7.5
curves = Vector{NamedTuple}()

println("Chosen parameter points (concentrations relative to the K unit):")
for ty in types
    ords = get_RO_paths(pths; observe_x = ty.out, deduplicate = true)
    pth_idx = findfirst(p -> isequal(p, ty.prof), ords)
    path_idx = pths.rgm_paths[pth_idx]

    C, C0, _ = get_C_C0_nullity(polys[pth_idx])
    pt = ty.custom_pt
    if pt === nothing
        for margin in (1.0, 0.6, 0.3)
            pt = plausible_point(C, C0; margin = margin)
            pt === nothing || break
        end
        pt === nothing && error("No feasible parameter point for type: ", ty.name)
    end

    logqK = [0.0; pt]                       # tA free; (tB, tC, K...) fixed
    traj = x_traj_with_qK_change(model, [LOGLO; pt], [LOGHI; pt];
        input_logspace = true, output_logspace = true,
        npoints = 500, ensure_manifold = true)
    uu, logx = traj[1], traj[2]
    uu = LOGLO .+ uu .* (LOGHI - LOGLO)     # ODE parameter s in [0,1] -> log10(tA)

    rgms = [assign_regime_x(model, x; input_logspace = true,
                            asymptotic_only = false, return_idx = true) for x in logx]
    if ty.custom_pt === nothing
        seq = Int[]
        for r in rgms
            (isempty(seq) || seq[end] != r) && push!(seq, r)
        end
        seq == path_idx || @warn "exact regime sequence differs from the enumerated path" ty.name seq path_idx
    end

    out_idx = findfirst(==(ty.out), x_sym)
    logy = getindex.(logx, out_idx)
    switch_u = [(uu[i] + uu[i+1]) / 2 for i in 1:(length(rgms)-1) if rgms[i] != rgms[i+1]]
    if ty.custom_xlims !== nothing
        lo, hi = ty.custom_xlims
    else
        lo = isempty(switch_u) ? LOGLO : max(LOGLO, switch_u[1] - 1.2)
        hi = isempty(switch_u) ? LOGHI : min(LOGHI, switch_u[end] + 1.1)
    end

    push!(curves, (;
        name = ty.name, out = ty.out, prof = ty.prof,
        uu = uu, logy = logy, rgms = rgms, switch_u = switch_u, lo = lo, hi = hi,
        params = (tB = 10.0^pt[1], tC = 10.0^pt[2], K_AA = 10.0^pt[3], K_BB = 10.0^pt[4],
                  K_CC = 10.0^pt[5], K_AB = 10.0^pt[6], K_AC = 10.0^pt[7], K_BC = 10.0^pt[8]),
    ))

    @printf("  %-45s tB=%.3g tC=%.3g K_AA=%.3g K_BB=%.3g K_CC=%.3g K_AB=%.3g K_AC=%.3g K_BC=%.3g\n",
            string(ty.out, " ", ty.name), curves[end].params...)
end

# -----------------------------------------------------------------------------
# 5. Figure: one square panel per function type
# -----------------------------------------------------------------------------
perms = [get_perm(model, i) for i in 1:n_regimes(model)]
label(p) = "(" * join([string(x_sym[j]) for j in p], ",") * ")"
palette = [
    "#C75B4A", "#5B7FAF", "#D4A24C", "#8F9E6B", "#9A8CB5", "#E8886A",
    "#5E9B9B", "#C4A56C", "#B08A9E", "#7E9E7A", "#B36B5B", "#6E8FAA",
    "#C9B35C", "#96A87D", "#A79CC2", "#EB9E7E",
]
cmap = get_color_map(perms; colormap = palette, render_func = label)

fig = Figure(size = (1440, 470), fontsize = 16)
for (col, c) in enumerate(curves)
    ax = Axis(fig[1, col];
        title  = "$(c.out) — $(c.name)",
        aspect  = 1,
    )
    ax.xgridvisible = false
    ax.ygridvisible = false
    ax.xticksvisible = false
    ax.yticksvisible = false
    ax.xticklabelsvisible = false
    ax.yticklabelsvisible = false
    xlims!(ax, c.lo, c.hi)
    mask = (c.lo .<= c.uu .<= c.hi)
    colors = [cmap[get_perm(model, idx)] for idx in c.rgms[mask]]
    lines!(ax, c.uu[mask], c.logy[mask]; color = colors, linewidth = 3)
    sw = filter(u -> c.lo <= u <= c.hi, c.switch_u)
    vlines!(ax, sw; linestyle = :dash, color = :black, linewidth = 1.2)
end
Label(fig[2, :],
    "Exact SISO curves, one per monotonicity function type, at parameter points " *
    "closest to tB = tC = K = 1 inside each type's path polyhedron. " *
    "Colors: exact regime (dominant species of tA, tB, tC). Dashed: regime switches.",
    tellwidth = false)

fig_path = joinpath(@__DIR__, "monotonicity_type_curves.svg")
save(fig_path, fig)
println("\nFigure saved to ", fig_path)
