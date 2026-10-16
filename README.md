# BindingAndCatalysis.jl

BindingAndCatalysis.jl analyzes equilibrium binding networks and catalysis-driven
slow dynamics in dominance-regime coordinates.

It provides tools for:

- building binding models from `N` or `L`
- mapping between species concentrations `x` and totals/constants `(q,K)`
- enumerating binding, catalysis, and mixed Bnc regimes
- constructing regime graphs in several charts
- checking fixed-point consistency and D-stability certificates
- restricting regimes with affine parameter constraints and measuring their union
- plotting regime graphs, binding SIMO sweeps, and 2D/3D regime partitions

## Installation

For local development:

```julia
using Pkg
Pkg.develop(path="/path/to/BindingAndCatalysis.jl")
Pkg.instantiate()
```

For notebooks and plotting examples:

```julia
using Pkg
Pkg.activate("Examples")
Pkg.instantiate()
```

The polyhedral backend uses `Polyhedra.jl` and `CDDLib.jl`.

## Quick Start: Binding Model

```julia
using BindingAndCatalysis

binding = Bnc(
    N = [1 1 -1],
    x_sym = [:S, :E, :C],
    q_sym = [:qS, :qE],
    K_sym = [:K],
)

show_conservation(binding)
show_equilibrium(binding)
```

Map between `qK` and `x` in log10 coordinates:

```julia
logqK = [0.0, 0.0, -1.0]
logx = qK2x(binding, logqK; input_logspace=true, output_logspace=true)
qK2x_residual(binding, logx, logqK; input_logspace=true)
```

Available `qK2x` methods:

```julia
qK2x(binding, logqK; method=:free_energy, input_logspace=true, output_logspace=true)
qK2x(binding, logqK; method=:newton_nullspace, input_logspace=true, output_logspace=true)
qK2x(binding, logqK; method=:homotopy, input_logspace=true, output_logspace=true)
qK2x(binding, logqK; method=:nlsolve, input_logspace=true, output_logspace=true)
qK2x(binding, logqK; method=:regime, input_logspace=true, output_logspace=true) # predictor
```

`method=:free_energy` is the robust pointwise default.  `method=:homotopy` is
for path-following when the path itself matters.

## Regimes and Graphs

For the plotting sections, start from the repository root, activate the
`Examples` project installed above, and load the optional extension packages:

```julia
using Pkg
Pkg.activate("Examples")
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis
```

```julia
rgms = get_regimes(binding)
grh = get_regimes_graph!(binding)

draw_graph(grh; chart=:x)
draw_graph(grh; chart=:qK)
draw_graph(grh; chart=:x, asymptotic=true)
```

`draw_graph` uses `chart` to choose which edge hyperplanes to display.  Supported
charts are:

- binding graphs: `:x`, `:qK`
- catalysis graphs: `:v`, `:xk`
- Bnc graphs: `:xk`, `:qKk`, `:wKk`

By default, native interfaces whose recession dimension is below their finite
dimension are dashed;
`asymptotic=true` hides those interfaces. Inspect source-facet diagnostics with
`edge_recession_geometry(grh, from, to)`. A scan-specific path filter uses the
projected fixed-parameter space instead:

```julia
paths = SIMOPaths(binding, :qS; asymptotic=true)
draw_graph(paths)
```

This prunes unsuitable interfaces, then checks the common support of every
remaining complete path. Finite-width transition regimes are retained.

## Adding Catalysis

```julia
model = Bnc(
    N = [1 0 1 -1 0;
         0 1 1  0 -1],
    x_sym = [:S, :P, :E, :C1, :C2],
    q_sym = [:qS, :qP, :qE],
    K_sym = [:K1, :K2],
)

Π = [1 0;
     0 1]

Γ = [1 -1;
    -1  1]

update_catalysis!(
    model;
    Π = Π,
    Γ = Γ,
    x_picked = [:C1, :C2],
    q_picked = [:qP, :qS],
    w_sym = [:qTS],
)

bnc_rgms = get_bnc_regimes(model)
bnc_grh = get_bnc_regimes_graph!(model)
draw_graph(bnc_grh; chart=:wKk)
```

The BNC catalog and graph describe catalytic steady-state regimes.
`is_dstable(bnc_rgms[1])` queries a D-stability certificate; `false` does not
establish instability at every point of the regime.

## Constraints and Regime Measures

```julia
constraints = parameter_constraints(binding; inequalities=[(:qS, :>=, :qE)])
analysis = analyze_regimes(binding; constraints)
restricted = get_regimes(analysis; strict_feasible=true)
result = calc_R(analysis; samples=100_000, rng_seed=7)
result.R, result.error, result.status
```

Without a finite `box`, `calc_R` measures recession-cone solid angles in the
declared independent logarithmic coordinates. With a `box`, it measures finite
logarithmic volume. Reuse `analysis` for repeated selections;
`update_constraints!` rebuilds its geometry and invalidates numerical caches.
See the [user guide](docs/user_guide.md#12-constrained-multistability-and-r-index)
for equality constraints, reduced coordinates, and denominator semantics.

## Visualization

Binding regime partition:

```julia
plot_binding_regime_partition(
    binding;
    axes = [:qS, :qE],
    fixed = Dict(:K => -1),
    ranges = (-6, 6),
    n = 300,
    chart = :x,
)
```

Invalid or infeasible grid points are transparent.

Bnc fixed-point partition:

```julia
plot_bnc_regime_partition(
    model;
    axes = [:K1, :k1],
    fixed = Dict(:qTS => 0, :qE => 0, :K2 => 0, :k2 => 0),
    chart = :wKk,
)
```

SIMO sweep:

```julia
SIMO_plot(
    binding,
    [0.0, -1.0],
    :qS;
    observe_x = [:S, :C],
    show_regime_label = true,
)
```

`SIMOPaths` and `SIMO_plot` use the binding `qK` layer, including when catalysis
is attached to the model. `observe_x=[:S, :C]` requests separate species outputs;
it does not define a weighted sum. Path enumeration produces candidates; use
`is_feasible(paths, id)` and `get_conditional_slice_types(paths)` to inspect
common-slice feasibility and dimension. See the
[SIMO guide](docs/user_guide.md#15-simo-workflows) for the current scope.

## Symbol Helpers

Symbolic helpers return `Symbolics.Num` values:

```julia
x_sym(model), q_sym(model), K_sym(model), qK_sym(model)
k_sym(model), v_sym(model), wKk_sym(model)
```

Plain-symbol helpers return `Vector{Symbol}`:

```julia
x_symbol(model), q_symbol(model), K_symbol(model), qK_symbol(model)
k_symbol(model), v_symbol(model), wKk_symbol(model)
```

## Documentation

- [User guide](docs/user_guide.md): public API, constraints, R-index, dynamics,
  plotting, and binding SIMO workflows
- [Architecture.md](Architecture.md): current internal architecture and cache contracts
- [Data structures](docs/data_structures.md): types, dimensions, ownership, and
  memory/performance review
- [Fiber/chamber design](docs/fiber_chamber_design.md): implemented 1D baseline
  and planned generalizations
- [Examples/Minimal_example.ipynb](Examples/Minimal_example.ipynb): step-by-step
  binding-regime workflow

## License

See [LICENSE](LICENSE).
