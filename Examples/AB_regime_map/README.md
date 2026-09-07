# A + B ⇌ C regime map: exact vs reaction-polyhedra approximation

Minimal example classifying the binding regimes of

```
A + B ⇌ C ,   Kd = A·B / C
```

over the plane of conserved totals normalized by the dissociation constant,
`(tA/Kd, tB/Kd)` with `tA = A + C` and `tB = B + C`.

## What the panels show

| panel | regime assignment | method |
|-------|-------------------|--------|
| left, "exact" | species that dominates each total (its largest term) | closed-form quadratic solution of `A·B = Kd·C`, `tA = A + C`, `tB = B + C`, classified with `assign_regime_x(..., asymptotic_only = false)` |
| middle, "polyhedra" | reaction-polyhedra (log-linear) regime tessellation of qK space | `assign_regime_qK` on `(log tA, log tB, log Kd)` |
| right, "SISO curves" | exact free `A(tA)` along the dashed slices `log₁₀(tB/Kd) = ±1` | homotopy integration (`x_traj_with_qK_change`), colored by the exact regime along the curve |

## The four regimes

Permutations denote the dominant species of `[tA, tB]`:

| regime | closed form (polyhedra) | validity in log space |
|--------|-------------------------|-----------------------|
| `(A, B)` | `C ~ tA·tB/Kd` | `tA ≤ Kd`, `tB ≤ Kd` |
| `(A, C)` | `C ~ tB` | `tA ≥ Kd`, `tA ≥ tB` |
| `(C, B)` | `C ~ tA` | `tB ≥ Kd`, `tB ≥ tA` |
| `(C, C)` | singular (nullity 1) | `tA = tB ≥ Kd` (a line) |

Key observation: exactly, `(C, C)` occupies a 2D wedge
`tB/Kd ≥ 1 + (tA/Kd)/2` and `tA/Kd ≥ 1 + (tB/Kd)/2`, while the polyhedra
approximation collapses it to the diagonal line `tA = tB` because that regime
is singular. The solid line on the approximation panel indicates this
degenerate `(C, C)` regime. Likewise the exact `(A, B)` region extends past the
`tA = Kd`, `tB = Kd` square used by the log-space polyhedra (the dotted
borders on the exact panel). The plot covers `log₁₀(t/Kd) ∈ [-5, 5]`.

The regime maps are drawn as filled polygons: the polyhedra panel uses the
straight log-space borders, and the exact panel uses the analytic tie curves
`tB = Kd + tA/2` (`A = C`) and `tA = Kd + tB/2` (`B = C`), which intersect at
`tA = tB = 2Kd`. Rendering boundaries instead of a grid heatmap keeps the SVG
output small (~200 KB instead of ~40 MB).

The far right panels treat the system as a SISO map: with `tB` and `Kd`
fixed, the free `A` is a single-valued function of `tA`, one panel per slice.
The exact curves are obtained by homotopy integration, with each segment
colored by its regime. As `C` always mirrors `A` through `C = tA - A`, free
`A` shows the qualitatively different behavior types more clearly: along the
`-1` slice `A ≈ tA` throughout (one straight diagonal), while along the `+1`
slice `A` crosses three regime segments and transitions from `A ≈ Kd·tA/tB`
up to `A ≈ tA`.

## Run

From the repository root:

```bash
julia --project=Examples Examples/AB_regime_map/ab_regime_map.jl
```

This prints the model equations, the four regimes with their closed forms and
polyhedron conditions, the mismatch fractions, and saves three figures, all
over `log₁₀(t/Kd) ∈ [-5, 5]`:

- `Examples/AB_regime_map/ab_regime_map.svg` — slices at
  `log₁₀(tB/Kd) = -1, +1`, free `A` output
- `Examples/AB_regime_map/ab_regime_map_slices_pm3.svg` — slices at
  `log₁₀(tB/Kd) = -3, +3`, free `A` output
- `Examples/AB_regime_map/ab_regime_map_C_slices_pm3.svg` — slices at
  `log₁₀(tB/Kd) = -3, +3`, complex `C` output

In the `±3` figure both slices sit deep in their limiting regimes: the `-3`
slice stays on the `A ≈ tA` diagonal, while the `+3` slice runs three decades
below it as `A ≈ Kd·tA/tB`, passes through the exact `(C, C)` wedge, and
finally catches up to the `A ≈ tA` diagonal.
