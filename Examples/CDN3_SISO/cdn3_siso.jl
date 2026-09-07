# -----------------------------------------------------------------------------
# cdn3_siso.jl
#
# SISO analysis of the fully connected 3-monomer competitive dimerization
# network (CDN3):
#
#     3 monomers  : A, B, C
#     3 homodimers: AA, BB, CC      A + A <-> AA,  ...
#     3 heterodimers: AB, AC, BC    A + B <-> AB,  ...
#
#     totals:  tA = A + 2AA + AB + AC
#              tB = B + 2BB + AB + BC
#              tC = C + 2CC + AC + BC
#
# Question: treat tA as the single input and one dimer as the output.
# Which qualitative response shapes ("function types", classified by
# monotonicity: increasing / decreasing / decreasing after increasing / ...)
# are possible?
#
# Method (reaction-order path analysis, see src/SISO.jl):
#   1. Enumerate the binding regimes (dominant species of each total).
#   2. Build the SISO DAG along the tA axis: paths = sequences of regimes
#      crossed as tA runs from -inf to +inf.
#   3. For each path and each output dimer, the reaction order (log-log
#      slope) of the output w.r.t. tA is constant inside each regime; the
#      deduplicated sequence of orders gives the shape of the response.
#   4. Group shapes by their sign sequence -> function types.
#
# Outputs written next to this script:
#   - cdn3_siso_curves.svg        exact SISO curves (one panel per dimer),
#                                 colored by the exact regime along the curve
#   - function_types_summary.md   the full enumeration table
#
# Usage (from the repository root):
#   julia --project=Examples Examples/CDN3_SISO/cdn3_siso.jl
# -----------------------------------------------------------------------------

using BindingAndCatalysis
using CairoMakie
using Printf

# -----------------------------------------------------------------------------
# 1. Build the model
# -----------------------------------------------------------------------------
# Each row of N encodes one binding equilibrium:  N * log10(x) = log10(K),
# where K is the dissociation constant, e.g.  K_AA = A^2 / AA.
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

println("="^70)
println("Fully connected 3-monomer competitive dimerization network (CDN3)")
println("="^70)
show_conservation(model)
println()
show_equilibrium(model; log_space = false)

# -----------------------------------------------------------------------------
# 2. Regimes and SISO paths along tA
# -----------------------------------------------------------------------------
find_all_regimes!(model)
println("\nn_regimes = ", n_regimes(model))

pths = SISOPaths(model, :tA)
println("SISO(tA): ", length(pths.rgm_paths), " paths, ",
        length(get_sources(pths)), " sources, ", length(get_sinks(pths)), " sinks")

# Feasibility of every path (polyhedron of the path conditions in qK space).
polys = get_polyhedra(pths)
feasible = [!isempty(p) for p in polys]
println("feasible (nonempty) paths: ", count(feasible), " / ", length(feasible))

# Parameter-space weight of each path (Gaussian-sampled volume of the
# path condition polyhedron). The time limit caps the Monte-Carlo effort;
# unconverged entries are kept as coarse estimates.
VOLUME_TIME_LIMIT = 90.0
println("\nEstimating path volumes (time limit ", VOLUME_TIME_LIMIT, " s)...")
vols = get_volumes(pths; time_limit = VOLUME_TIME_LIMIT)
vol_total = sum((feasible[i] ? vols[i].mean : 0.0) for i in eachindex(vols))

# -----------------------------------------------------------------------------
# 3. Function types
# -----------------------------------------------------------------------------
# Slope of the output w.r.t. the input, classified by sign.
#   +1 = increasing, -1 = decreasing, 0 = flat,
#   +Inf / -Inf = vertical tangent of that sign (singular regime),
#   NaN = degenerate singular segment (treated as flat here).
slope_sign(x::Real) = isnan(x) ? 0 : (x > 0 ? 1 : (x < 0 ? -1 : 0))
collapse_signs(s) = [s[1]; s[2:end][s[2:end] .!= s[1:end-1]]]

const SIGN_NAMES = Dict(1 => "increasing", -1 => "decreasing", 0 => "flat")
function type_name(signs)
    words = [SIGN_NAMES[s] for s in signs]
    return length(words) == 1 ? "monotone " * words[1] : join(words, " then ")
end

fmt_ro(x) = x == Inf ? "+Inf" : (x == -Inf ? "-Inf" : (isnan(x) ? "NaN" : string(round(Float64(x); digits = 2))))
profile_str(p) = "[" * join(fmt_ro.(p), ", ") * "]"
sign_str(s) = "[" * join(s) * "]"
function perm_str(perm)
    return "(" * join([string(x_sym[i]) for i in perm], ",") * ")"
end
path_str(path) = join([perm_str(p) for p in path], " -> ")

# (dimer) -> rows of the summary table; every row is one distinct
# reaction-order profile grouped under its function type.
table_rows = Vector{NamedTuple}()
md_out = IOBuffer()

for out_sym in [:AA, :BB, :CC, :AB, :AC, :BC]
    ords = get_RO_paths(pths; observe_x = out_sym, deduplicate = true)
    profiles = unique(ords)
    ntypes = length(unique(collapse_signs(slope_sign.(p)) for p in profiles))

    header = "tA -> $(out_sym):  $(length(profiles)) response shapes, " *
             "$(ntypes) function type(s)"
    println("\n" * header)
    println(md_out, "\n## tA -> ", out_sym, "\n")
    println(md_out, header, "\n")
    println(md_out, "| function type | sign | reaction-order profile | # paths | volume share | example path |")
    println(md_out, "|---|---|---|---|---|---|")

    for p in profiles
        idxs = findall(isequal.(Ref(p), ords))
        keep = feasible[idxs]
        n_paths = count(keep)
        vol = sum(vols[i].mean for i in idxs[keep])
        share = vol_total > 0 ? vol / vol_total : NaN
        ex_path = path_str(get_path(pths, idxs[findfirst(keep)]))
        signs = collapse_signs(slope_sign.(p))

        row = (;
            out = out_sym, name = type_name(signs), signs = sign_str(signs),
            profile = profile_str(p), n_paths = n_paths,
            share = 100 * share, ex_path = ex_path,
        )
        push!(table_rows, row)

        @printf("  %-44s  %-8s  %-26s  %3d paths  %5.2f%%\n",
                row.name, row.signs, row.profile, row.n_paths, row.share)
        @printf(md_out, "| %s | `%s` | `%s` | %d | %.2f%% | `%s` |\n",
                row.name, row.signs, row.profile, row.n_paths, row.share, row.ex_path)
    end
end

# -----------------------------------------------------------------------------
# 4. Persist the table
# -----------------------------------------------------------------------------
summary_path = joinpath(@__DIR__, "function_types_summary.md")
open(summary_path, "w") do io
    println(io, "# CDN3 SISO function types (input tA, output = one dimer)\n")
    println(io, "Model: 3 monomers (A, B, C), 6 dimers (AA, BB, CC, AB, AC, BC),")
    println(io, "62 binding regimes, ", length(pths.rgm_paths), " SISO paths along the tA axis.\n")
    println(io, "A **function type** is the monotonicity class of the response, i.e. the")
    println(io, "sequence of signs of the reaction-order profile (log-log slopes of the")
    println(io, "output against tA, one slope per regime along the path).")
    println(io, "The volume share is the Gaussian-sampled volume of the path condition")
    println(io, "polyhedra (time-limited Monte Carlo, indicative).\n")
    write(io, String(take!(md_out)))
end
println("\nTable saved to ", summary_path)

# -----------------------------------------------------------------------------
# 5. Figure: exact SISO curves on one slice, colored by the exact regime
# -----------------------------------------------------------------------------
# Slice: tB = 0.1, tC = 1, K_AA = 0.2, K_BC = 3e-4, all other K = 1.
# On this slice the BB response visibly goes flat -> increasing -> decreasing:
# as tA grows, A first displaces C from BC (via AC formation), releasing free B
# (BB rises), until AB formation dominates and free B drops again (BB falls).
logqK_slice = [0.0, -1.0, 0.0, log10(0.2), 0.0, 0.0, 0.0, 0.0, log10(3e-4)]  # [tA,tB,tC,K_AA,K_BB,K_CC,K_AB,K_AC,K_BC]
LOGLO, LOGHI = -2.5, 5.5
start_logqK = [LOGLO; logqK_slice[2:end]]
end_logqK   = [LOGHI; logqK_slice[2:end]]

# shared regime color map
species = x_sym
perms = [get_perm(model, i) for i in 1:n_regimes(model)]
perm2id = Dict(perms[i] => i for i in eachindex(perms))
label(p) = "(" * join([string(species[j]) for j in p], ",") * ")"
palette = [
    "#C75B4A", "#5B7FAF", "#D4A24C", "#8F9E6B", "#9A8CB5", "#E8886A",
    "#5E9B9B", "#C4A56C", "#B08A9E", "#7E9E7A", "#B36B5B", "#6E8FAA",
    "#C9B35C", "#96A87D", "#A79CC2", "#EB9E7E",
]
cmap = get_color_map(perms; colormap = palette, render_func = label)

# one shared exact trajectory (all six dimer panels read from it)
logx_traj = x_traj_with_qK_change(model, start_logqK, end_logqK;
    input_logspace = true, output_logspace = true,
    npoints = 400, ensure_manifold = true)
uu = logx_traj[1]
uu = LOGLO .+ uu .* (LOGHI - LOGLO)    # ODE parameter s in [0,1] -> log10(tA)
logx = logx_traj[2]
rgms = [assign_regime_x(model, x; input_logspace = true,
                        asymptotic_only = false, return_idx = true) for x in logx]
colors = [cmap[get_perm(model, idx)] for idx in rgms]
switch_u = [(uu[i] + uu[i+1]) / 2 for i in 1:(length(rgms)-1) if rgms[i] != rgms[i+1]]

fig = Figure(size = (1800, 640), fontsize = 16)
for (col, out_sym) in enumerate([:AA, :AB, :AC, :BB, :BC, :CC])
    out_idx = findfirst(==(out_sym), x_sym)
    ax = Axis(fig[1, col];
        title  = "$(out_sym)",
        xlabel = "log₁₀(tA)",
        ylabel = "log₁₀($(out_sym))",
    )
    ax.xgridvisible = false
    ax.ygridvisible = false
    lines!(ax, uu, getindex.(logx, out_idx); color = colors, linewidth = 3)
    vlines!(ax, switch_u; linestyle = :dash, color = :black, linewidth = 1.2)
end
Label(fig[2, :],
    "Exact SISO curves at tB = 0.1, tC = 1, K_AA = 0.2, K_BC = 3e-4, other K = 1. " *
    "Colors: exact binding regime (dominant species of tA, tB, tC). " *
    "Dashed lines: regime switches.",
    tellwidth = false)
fig_path = joinpath(@__DIR__, "cdn3_siso_curves.svg")
save(fig_path, fig)
println("Figure saved to ", fig_path)

# regime sequence of the slice (should reproduce one of the enumerated paths)
seq = unique(rgms)
println("\nRegime sequence along the figure slice: ",
        join([perm_str(get_perm(model, i)) for i in seq], " -> "))
