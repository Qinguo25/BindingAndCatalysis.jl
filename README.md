# BindingAndCatalysis.jl

BindingAndCatalysis.jl solves finite positive binding equilibria and analyzes
binding and catalytic steady states through dominance regimes. It also provides
regime graphs, constrained parameter measures, binding input sweeps, and slow
catalytic trajectories. `get_steady_state_regimes` enumerates dominance in
the conserved totals `w` and active flux balances. Trajectories can start from physical
species or original binding totals. Supply `qcat` to work in reduced dynamic
coordinates.

Start with the [first script](#first-script), then choose a workflow:

| Goal | Documentation | Runnable example |
| --- | --- | --- |
| Define a new network and solve its binding equilibrium | [Model conventions and first steps](docs/getting_started.md) | [Binding equilibrium](docs/examples/binding_equilibrium.jl) |
| Inspect regimes, conditions, affine maps, and graphs | [User guide, Sections 5–10](docs/user_guide.md#5-binding-regimes) | [Binding equilibrium](docs/examples/binding_equilibrium.jl) |
| Scan one binding input and inspect several output species | [SIMO workflow](docs/user_guide.md#15-simo-workflows) | [Binding SIMO](docs/examples/binding_simo.jl) |
| Find all steady-state regimes covering a parameter point | [Flux selection](docs/user_guide.md#steady-state-flux-selection) and [overlapping branches](docs/user_guide.md#shared-facets-and-parameter-coverage) | [Reversible chain and fold](docs/examples/steady_state_fluxes.jl) |
| Find isolated positive steady states at fixed totals and rates | [Finite steady-state solver](docs/getting_started.md#find-isolated-positive-steady-states) | [Three positive roots](docs/examples/steady_state_fluxes.jl) |
| Add catalysis; verify a finite steady state and a trajectory | [Catalytic model recipe](docs/getting_started.md#adding-catalysis) | [Catalysis and finite steady state](docs/examples/catalysis_steady_state.jl) |
| Restrict parameters and measure a selected regime union | [Constraints](docs/user_guide.md#12-constrained-multistability-and-r-index), [measure semantics](docs/user_guide.md#19-dominance-labels-and-constrained-analysis) | [Finite constrained measure](docs/examples/constrained_measure.jl) |
| Define a general variation subspace or affine fiber | [Fiber geometry and supported enumeration](docs/user_guide.md#20-fiber-geometry) | [Fiber geometry](docs/examples/fiber_geometry.jl) |
| Find a public function family | [API navigation](docs/api_reference.md) | [All example commands](docs/getting_started.md#run-the-examples) |

Finite numerical equilibria, dominance approximations, D-stability certificates,
and trajectory endpoints answer different questions. The examples state which
one they compute and check the relevant residuals or dimensions.

## Installation

For a cloned checkout, run these commands from its repository root:

```sh
git clone https://github.com/Qinguo25/BindingAndCatalysis.jl.git
cd BindingAndCatalysis.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. --threads=1 docs/examples/binding_equilibrium.jl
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

This example defines the physical totals explicitly. Species order is
`[S,E,C]`; the rows of `L` define `qS=S+C` and `qE=E+C`. The package convention
is `log10(K)=N*log10(x)`, so this `N` means `K=S*E/C`.

```julia
using BindingAndCatalysis
using LinearAlgebra

model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)

logqK = [0.0, -1.0, -1.0] # log10([qS,qE,K]); values [1,0.1,0.1]
logx = qK2x(model, logqK; input=:log, output=:log)
exp10.(logx)               # approximately [0.909902, 0.00990195, 0.0900980]
norm(qK2x_residual(model, logx, logqK; input=:log), Inf) # small (below 1e-8)

id = assign_regime_qK_index(model, logqK; input=:log, asymptotic_only=false)
regime = get_binding_regime(model, id)
H, H0 = get_affine_qK2x(regime) # (3×3 matrix, length-3 offset)
exp10.(H*logqK + H0)          # dominance approximation [1,0.01,0.1]
```

`qK2x` defaults to `:free_energy` when `L*N'==0`, and to `:homotopy`
otherwise. Omit `method` for ordinary pointwise solves. An explicit
`:free_energy` request is redirected to `:homotopy` when that condition fails.
Finite methods validate the full log-coordinate residual. `method=:regime`
returns an approximation and has a separate contract.

Symbols follow matrix row and column order; names alone do not define a total.
When only `N` is supplied, the package constructs a conservation basis `L`.
Supply `L` when totals have physical meanings, and inspect `q_symbol(model)`
and `show_conservation(model)`, especially after attaching catalysis.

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
alternative backend for local interactive figures. Load a backend, GraphMakie,
and ImageFiltering in the active plotting environment.

Choose the graph for the regime catalog you are using.

| Layer | Constructor | Geometry |
| --- | --- | --- |
| Binding | `get_regimes_graph!` | `:x`, `:qK` |
| Catalysis (dynamic chart) | `get_catalysis_regimes_graph!` | `:v`, `:xk` |
| Physical steady states | `steady_state_regime_graph` | Shared facets in realizable $\log(x,v)$ and their $\log(w,K,k)$ images |
| Matched binding and catalysis (dynamic chart) | `dynamic_regime_graph` | `:xk`, `:qKk`, `:wKk` |

See the [graph guide](docs/user_guide.md#8-regime-graphs-and-visualization)
for partition plots, interface geometry, and asymptotic filtering.
`SIMOPaths` and `SIMO_plot` operate on the binding `qK` layer, including when
catalysis is attached. They do not enumerate catalytic steady-state paths.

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
