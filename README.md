# BindingAndCatalysis.jl

BindingAndCatalysis.jl solves finite positive binding equilibria and analyzes
binding and catalytic steady states through dominance regimes. It also provides
regime graphs, constrained parameter measures, binding input sweeps, and slow
catalytic trajectories. `get_steady_state_regimes` enumerates dominance in
the conserved totals `w` and active flux balances. Trajectories can start from physical
species or original binding totals. All catalytic fluxes are active by default.
Pass `active_fluxes` with original flux names or column numbers to study a subset.

Start with the [binding example](#first-script). The [API task index](docs/api_reference.md)
links each workflow to its public functions, guide and runnable examples.

## Installation

For a cloned checkout, run these commands from its repository root:

```sh
git clone https://github.com/Qinguo25/BindingAndCatalysis.jl.git
cd BindingAndCatalysis.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The minimum supported Julia version is 1.12. The numerical documentation
examples were checked with Julia 1.13.2. Numerical workflows need no plotting
packages. The polyhedral backend uses Polyhedra.jl and CDDLib.jl.

To use this checkout from a separate analysis project, activate that project
before developing the local package:

```julia
using Pkg
Pkg.activate("/absolute/path/to/my-analysis")
Pkg.develop(path="/absolute/path/to/BindingAndCatalysis.jl")
Pkg.instantiate()
using BindingAndCatalysis
```

## First Script

Run the [binding equilibrium example](docs/examples/binding_equilibrium.jl) from
the repository root:

```sh
julia --project=. docs/examples/binding_equilibrium.jl
```

It solves $S+E⇌C$ at $q_S=1$, $q_E=0.1$, $K=0.1$. In species order
`[S,E,C]`, the finite solution is approximately `[0.909902,0.00990195,0.0900980]`;
the dominant terms predict `[1,0.01,0.1]`. The script checks the quadratic
binding equation and the numerical residual, then prints the selected terms.
[Getting started](docs/getting_started.md) explains how to choose the rows of
`L` and `N` for your own model.

## Plotting

From the repository root, install the optional example environment once:

```sh
julia --project=Examples -e 'using Pkg; Pkg.instantiate()'
```

Then start `julia --project=Examples` and load the visualization extension:

```julia
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis
include("docs/examples/binding_equilibrium.jl")

graph = get_regimes_graph!(model)
fig, ax, graph_plot = draw_graph(graph; chart=:qK)
display(fig)
```

CairoMakie is suitable for static figures and headless export. GLMakie is an
alternative backend for local interactive figures; add it to your plotting
environment if needed. Load a backend, GraphMakie, and ImageFiltering there.

Choose the graph for the regime catalog you are using.

| Layer | Constructor | Geometry |
| --- | --- | --- |
| Binding | `get_regimes_graph!` | `:x`, `:qK` |
| Physical steady states | `steady_state_regime_graph` | Shared facets in realizable $\log(x,v)$ and their $\log(w,K,k)$ images |

See the [graph guide](docs/user_guide.md#8-regime-graphs-and-visualization)
for partition plots, interface geometry, and asymptotic filtering.
`SIMOPaths` and `SIMO_plot` operate on the binding `qK` layer. For a
[catalytic input sweep](docs/user_guide.md#catalytic-steady-state-simo), use
`steady_state_simo` to trace continuous dominance paths on a fixed
`wKk` slice. A path keeps its ID through a fold, where its next
input-monotone part begins.

## Documentation

- [Getting started](docs/getting_started.md): setup, modeling conventions,
  complete numerical recipes, expected results, and scope.
- [User guide](docs/user_guide.md): detailed public workflows and interpretation.
- [API navigation](docs/api_reference.md): maintained function families,
  coordinate contracts, and compatibility names.
- [Minimal example notebook](Examples/Minimal_example.ipynb): extended notebook;
  it also contains older compatibility spellings.
- [Architecture](Architecture.md) and [data structures](docs/data_structures.md):
  maintainer documentation.
- [Fiber/chamber design](docs/fiber_chamber_design.md) and
  [affine-interface derivation](docs/affine_edge_projection.md): geometric
  background and implementation boundaries.

## License

See [LICENSE](LICENSE).
