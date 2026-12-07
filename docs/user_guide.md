# BindingAndCatalysis.jl User Guide

This guide is for users who want to build binding/catalysis models, solve
concentrations, enumerate regimes, inspect regime formulas, and run numerical
workflows.  It emphasizes the public API that should be used in scripts,
notebooks, and downstream projects. The [README](../README.md) is the entry
point; [Architecture.md](../Architecture.md) documents implementation and cache
contracts, and the [data-structure inventory](data_structures.md) is intended
for maintainers.

For a first complete script, use [Getting started](getting_started.md). It
defines matrix signs, physical totals, finite versus approximate solutions,
and expected outputs without requiring implementation knowledge. Use the
[public API navigation](api_reference.md) to find a function family.

The main workflows are:

| Task | Entry point | Scope |
| --- | --- | --- |
| Binding equilibrium | `qK2x`, Section 4 | Finite positive equilibrium solve |
| Binding/catalysis/BNC catalogs | `get_*_regimes`, Sections 5–10 | Dominance approximations and certificates |
| Extra parameter constraints | `parameter_constraints`, Section 12 | Affine equalities and closed halfspaces in log coordinates |
| Reusable constrained measures | `analyze_regimes`, `calc_R`, Section 19 | Owned geometry and union/per-region fractions |
| One-input path types | `SIMOPaths`, Section 15 | Binding `qK` candidates and common-slice conditions |
| Finite catalytic dynamics | `simulate_catalysis_trajectory`, Section 13 | Numerical trajectories with solver diagnostics |

Jump to [model/coordinate conventions](#3-coordinate-and-symbol-order),
[finite solving and derivatives](#4-converting-between-x-and-qk),
[assignment and all closures](#6-assigning-points-to-regimes),
[catalytic matrix definitions](#9-adding-catalysis),
[BNC formulas and certificates](#10-catalysis-and-bnc-regimes),
[control](#11-linear-bnc-control-and-responsiveness),
[constraints](#12-constrained-multistability-and-r-index),
[dynamics and finite roots](#13-catalysis-and-adaptation-simulations),
[SIMO](#15-simo-workflows), [troubleshooting](#17-common-issues),
[constrained measures](#19-dominance-labels-and-constrained-analysis), or
[fiber geometry](#20-fiber-geometry).

## 1. Quick Start

For numerical work:

```julia
using BindingAndCatalysis
```

Start Julia with `julia --project=.` from the repository root after running
`Pkg.instantiate()` in that project. For a separate analysis environment or
the optional plotting environment, follow the [installation instructions](../README.md#installation).
Use Julia 1.12 or a later 1.x release. The numerical documentation examples
were checked with Julia 1.13.2.

For plotting, load a Makie backend and `GraphMakie` before loading the package:

```julia
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis
```

Most examples in this guide use log10 coordinates.  In new code, prefer the
explicit coordinate keywords:

```julia
input = :log      # input vector is already log10-scaled
output = :log     # return log10-scaled output
```

## 2. Minimal Binding Workflow

Build a binding model from a reaction matrix `N`:

```julia
model = Bnc(
    N = [1 1 -1],
    L = [1 0 1; 0 1 1],
    x_sym = [:S, :E, :C],
    q_sym = [:qS, :qE],
    K_sym = [:K],
)
```

Inspect the model:

```julia
summary(model)
show_conservation(model)
show_equilibrium(model)
```

Solve `qK -> x`, assign the point to a regime, and inspect the local formula:

```julia
logqK = [0.0, -1.0, -1.0] # [qS,qE,K]=[1,0.1,0.1]

logx = qK2x(model, logqK; input=:log, output=:log)
idx = assign_regime_qK_index(model, logqK; input=:log, asymptotic_only=false)
rgm = get_binding_regime(model, idx)

rgm
show_condition_qK(rgm)
show_expression_x(rgm)
```

The finite solution in species order `[S,E,C]` is approximately
`[0.909902,0.00990195,0.0900980]`. This example selects a regular regime;
the corresponding dominance prediction is `[1,0.01,0.1]`. The
[complete script](examples/binding_equilibrium.jl) verifies it independently
using the quadratic binding equation and the full numerical residual.

This is the basic workflow to remember:

1. build `Bnc`,
2. solve `qK2x`,
3. assign a binding regime,
4. fetch the regime object,
5. inspect its condition and affine map.

## 3. Coordinate and Symbol Order

The package uses several coordinate vectors.  Their order matters.

The defining equations are $q=Lx$ and $\log_{10}K=N\log_{10}x$.
For `n` species, `r` binding relations, and `d` totals, `N` is `r×n` and `L`
is `d×n`; columns follow `x_sym`, `N` rows follow `K_sym`, and `L` rows follow
`q_sym`. The standard independent binding case has `d+r=n`, independent rows,
nonnegative `L`, and `L*N'==0`. Physical inputs are strictly positive. With
`N=[1 1 -1]` and species `[S,E,C]`, $K=SE/C$ is a dissociation constant;
changing the row's sign defines its reciprocal.

If `L` is omitted, it is generated from `N`; the constructor does not infer
the desired physical conservation laws from `q_sym` names. Supply explicit
`L` when totals have established meanings. If `N` is omitted, it is generated
from `L`, so inspect `show_equilibrium` before interpreting the constants.
For a two-step network with the weighted total $qS=S+C_1+2C_2$, see
[the complete modeling example](getting_started.md#define-the-model-before-naming-its-coordinates).

| Vector | Meaning |
| --- | --- |
| `x` | species concentrations |
| `q` | conservation totals |
| `K` | binding constants |
| `qK` | `[q; K]` |
| `k` | catalysis rate constants |
| `qKk` | `[q; K; k]` |
| `wKk` | reduced BNC coordinates `[w; K; k]` |

Use symbol helpers instead of hard-coding positions:

```julia
x_sym(model)
qK_sym(model)

iC = locate_sym_x(model, :C)
iK = locate_sym_qK(model, :K)
```

After adding catalysis, use `wKk_sym(model)` for steady-state parameters
and `q_cat_sym(model)` on a reduced dynamic chart:

```julia
q_cat_sym(model)
wKk_sym(model)

iqI = locate_sym_wKk(model, :qI)
```

There are two symbol-helper styles:

- `_sym` helpers, such as `x_sym` and `wKk_sym`, return Symbolics `Num`
  objects for display and symbolic expressions.
- `_symbol` helpers, such as `x_symbol` and `wKk_symbol`, return plain
  `Symbol`s for programmatic selectors and table outputs.

Common model fields:

```julia
model.n       # number of species
model.d       # number of conservation totals
model.r       # number of binding constants
model.x_sym
model.q_sym
model.K_sym
```

## 4. Converting Between `x` and `qK`

Map species concentrations to conservation totals and binding constants:

```julia
logx = [-1.0, -1.0, -2.0]
logqK = x2qK(model, logx; input=:log, output=:log)
```

Solve concentrations from totals/constants:

```julia
logqK = [0.0, -1.0, -1.0]
logx = qK2x(model, logqK; input=:log, output=:log)
```

Check the residual:

```julia
qK2x_residual(model, logx, logqK; input=:log)
```

Finite numerical methods return only after the complete log-coordinate
`qK2x_residual` is finite and its infinity norm is at most
`max(abstol, reltol * max(1, norm(logqK, Inf)))`. A failed solve or an
unconverged iterate raises an error; reaching `maxiters` does not make the last
iterate an equilibrium. `warn_on_maxiters=false` suppresses an additional
warning, not this failure check. Homotopy also checks the ODE solver's return
status before validating its endpoint.

Available `qK2x` methods:

```julia
qK2x(model, logqK; input=:log, output=:log, method=:homotopy)
qK2x(model, logqK; input=:log, output=:log, method=:free_energy)
qK2x(model, logqK; input=:log, output=:log, method=:newton_nullspace)
qK2x(model, logqK; input=:log, output=:log, method=:nlsolve)
qK2x(model, logqK; input=:log, output=:log, method=:regime)
```

Practical guidance:

- For ordinary pointwise solves, omit `method`: the default is `:free_energy`
  when `model.L * model.N'` is zero and `:homotopy` otherwise.
- Use `:homotopy` to follow a path through log-parameter space, optionally
  supplying compatible `startlogqK` and `startlogx`.
- Use `:regime` as a local affine predictor near a known regular regime.
- An explicit `:free_energy` request is redirected to `:homotopy` when
  `model.L * model.N'` is nonzero.

`method=:regime` and the legacy `use_vtx=true` route return a dominance-based
affine approximation. They deliberately do not carry the finite-equilibrium
residual guarantee; evaluate `qK2x_residual` separately when using a predictor
as an initial guess or comparing it with a finite solution.

### Finite reaction orders

```julia
J = logder_x_qK(model; x=logx, input=:log)
Jinv = logder_qK_x(model; x=logx, input=:log)
J_from_parameters = logder_x_qK(model; qK=logqK, input=:log)
size(J) # (model.n, model.d+model.r)
```

`J[i,j]` is $\partial\log x_i/\partial\log(qK)_j$ at the finite equilibrium,
holding every other `qK` coordinate fixed. Rows follow `x_symbol(model)`;
columns follow `qK_symbol(model)`. `Jinv` reverses the mapping and its row and
column orders. The `∂logx_∂logqK` and `∂logqK_∂logx` names are aliases.
For matrices with `d+r=n`, both have shape `n×n`. These finite derivatives
vary with the numerical point, unlike constant regular-regime exponents.

`qK2x(model, matrix; ...)` treats each column as a parameter point and returns
species rows by sample columns. A parameter continuation is:

```julia
startqK = [0.0, -1.0, -1.0]
endqK = [1.0, -1.0, -1.0]
t, states = x_traj_with_qK_change(model, startqK, endqK; input=:log, output=:log)
logx_matrix = trajectory_matrix(states) # species rows, saved continuation steps
```

The continuation parameter is not physical time. For physical catalytic
trajectories, use Section 13.

## 5. Binding Regimes

Enumerate binding regimes:

```julia
find_all_regimes!(model)
```

Most getters also build the cache automatically:

```julia
rgms = get_binding_regimes(model)
idxs = get_binding_indices(model)
perms = get_binding_perms(model)
```

Fetch one regime by index or permutation:

```julia
rgm1 = get_binding_regime(model, 1)
rgm2 = get_binding_regime(model, [1, 2])
```

Common regime helpers:

```julia
get_binding_index(rgm1)
get_binding_perm(rgm1)
get_nullity(rgm1)
is_singular(rgm1)
is_asymptotic(rgm1)
```

Filter regimes:

```julia
regular = get_binding_regimes(model; singular=false)
singular = get_binding_regimes(model; singular=true)
asymptotic = get_binding_regimes(model; asymptotic=true)

regular_ids = get_binding_indices(model; singular=false)
low_nullity = get_binding_regimes(model; max_nullity=1)
```

Filter a candidate list:

```julia
candidates = get_binding_indices(model)

selected = filter_regimes(model, candidates; singular=false)
mask = filter_regimes_mask(model, candidates; singular=false)
selected2, mask2 = filter_regimes_with_mask(model, candidates; singular=false)
```

Recommended convention:

- use `get_binding_regimes` when you need objects,
- use `get_binding_indices` when you need IDs,
- use `get_binding_perms` when you need permutations.

A binding "permutation" is a dominant-species selection vector of length
`model.d`: its entry `i` is the species-column index selected for total row
`i` of `L`. Entries may repeat; it is not necessarily a permutation of
`1:model.n`. For the minimal `[S,E,C]`, `[qS,qE]` model, `[1,3]` means
`qS≈S`, `qE≈C`; `[3,3]` means `qS≈C`, `qE≈C` and is singular.
For weighted totals the selected contribution is `L[i,perm[i]]*x[perm[i]]`.
Use `dominance_labels(regime).q` to read these choices with their coefficients.

## 6. Assigning Points to Regimes

Assign a `qK` point:

```julia
perm = assign_regime_qK(
    model,
    logqK;
    input=:log,
    asymptotic_only=false,
)

idx = assign_regime_qK_index(
    model,
    logqK;
    input=:log,
    asymptotic_only=false,
)
```

Assign an `x` point:

```julia
logx = qK2x(model, logqK; input=:log, output=:log)

perm_from_x = assign_regime_x(model, logx; input=:log)
idx_from_x = assign_regime_x_index(model, logx; input=:log)
```

Meaning of `asymptotic_only`:

- `true`: use asymptotic dominance only; usually faster.
- `false`: use coefficient-aware conditions; better for concrete numerical
  points.

The `_index` helpers return one integer catalog ID. The corresponding helpers
without `_index` return one permutation vector. They do not return all matching
closures. In `x` space, ties use the first maximizing species in column order.
In `qK` space, multiple surviving regular classifier candidates raise an
ambiguity error. If none survive, a fallback selects the first passing regular
condition, or a best-fit regular regime if no condition passes. A returned
representative therefore does not certify unique or exact closure membership.

To enumerate every binding closure containing a point, evaluate conditions
explicitly, including equality rows:

```julia
function binding_closures(model, logqK; tol=1e-8)
    filter(get_binding_indices(model)) do id
        C, C0, nullity = get_C_C0_nullity_qK(get_binding_regime(model, id))
        condition_contains(C, C0, nullity, logqK; tol=tol)
    end
end
matching = binding_closures(model, logqK)
```

This returns an empty vector when none pass, one ID for a unique closure, and
several IDs on overlapping closed supports. `tol` is numerical membership
tolerance; changing it does not establish unique physical classification.
At `S=E=C=1`, all four `x`-space closures of the minimal model meet while the
`x` assignment selects one representative. For an `x` closure test use
`get_C_C0_x(regime)` with `nullity=0` and `condition_contains` at `logx`.

## 7. Regime Conditions and Affine Maps

A binding regime condition is represented by equality and inequality rows:

```julia
C, C0, nullity = get_C_C0_nullity_qK(rgm)
```

Interpretation:

- first `nullity` rows: `C * logqK + C0 == 0`,
- remaining rows: `C * logqK + C0 >= 0`.

Common binding condition getters:

```julia
get_C_C0_qK(rgm)
get_C_qK(rgm)
get_C0_qK(rgm)

get_C_C0_x(rgm)
get_C_x(rgm)
get_C0_x(rgm)
```

Common binding affine maps:

```julia
get_affine_x2q(rgm)       # log x -> log q
get_affine_x2qK(rgm)      # log x -> log qK
get_affine_qK2x(rgm)      # log qK -> log x
```

Each affine getter returns a tuple `(A,b)` representing
`output_log = A*input_log + b`. For a regular binding regime:

```julia
H, H0 = get_affine_qK2x(rgm)
size(H)  # (model.n, model.d+model.r)
size(H0) # (model.n,)
predicted_logx = H*logqK + H0
```

Rows follow `x_symbol(model)` and columns follow `qK_symbol(model)`.
These are dominance predictions, not finite `qK2x` solutions. Offsets include
logarithms of coefficients: if `qS≈2C2`, the prediction is
`log10(C2)≈log10(qS)-log10(2)`. Keep the returned offset rather than using
the matrix alone. Singular inverse data have the different interpretation below.

Display symbolic conditions and formulas:

```julia
show_condition_qK(rgm)
show_condition_x(rgm)
show_expression_x(rgm)
```

For singular regimes, `log qK -> log x` may not have a unique finite affine
inverse. Nullity-one regimes still carry directional reaction-order information:
`get_H(rgm)` stores an oriented leading pole matrix, and the SIMO APIs render
upward, downward, or continuous output transitions. See **Nullity-one regimes
retain directional reaction-order information** in Section 15. If ordinary
expression rendering fails, inspect:

```julia
get_nullity(rgm)
is_singular(rgm)
get_C_C0_nullity_qK(rgm)
```

## 8. Regime Graphs and Visualization

| Catalog | Graph | Geometry |
| --- | --- | --- |
| Binding | `get_regimes_graph!(model)` | `:x`, `:qK` |
| Component fluxes | `get_catalysis_regimes_graph!(model)` | `:v`, `:xk` |
| Physical steady states | `steady_state_regime_graph(model)` | Adjacent source cells in realizable $\log(x,v)$ and [their shared facet's parameter image](#shared-facets-and-parameter-coverage) in $\log(w,K,k)$ |
| Matched dynamic regimes | `dynamic_regime_graph(model)` | `:xk`, `:qKk`, `:wKk` for the explicit `qcat` chart |

Build the binding regime graph:

```julia
grh = get_regimes_graph!(model)
```

Query neighbors and edges:

```julia
get_neighbors(model, 1)
neighbor_ids = get_binding_indices(model, get_neighbors(model, 1))

edge = get_edge(model, 1, 2)
```

Build chart-specific graph views:

```julia
get_neighbor_graph_x(model)
get_neighbor_graph_qK(model)
```

Draw the graph:

```julia
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis

grh = get_regimes_graph!(model)
draw_graph(grh; chart=:qK)
```

Plot a 2D binding partition in `qK` space:

```julia
plot_binding_regime_partition(
    model;
    axes = [:qS, :K],
    fixed = Dict(:qE => 0.0),
    ranges = (-4.0, 4.0),
    n = 200,
    chart = :qK,
)
```

`plot_binding_regime_partition` returns:

```julia
fig, ax, data = plot_binding_regime_partition(...)
data.values
```

If `draw_graph` or partition plotting says optional visualization packages are
required, verify that the active Julia environment can load:

```julia
using CairoMakie, GraphMakie, ImageFiltering
```

The [optional environment setup](../README.md#plotting) and
[complete plotting script](examples/visualization.jl) use the following return
contracts. These are the specific signatures shown; overloads can differ.

| Call | Return | Data or interpretation |
| --- | --- | --- |
| `draw_graph(graph;chart=:qK)` | `(figure,axis,graph_plot)` | Third result is the Makie graph plot object |
| `plot_binding_regime_partition(model;axes,fixed)` | `(figure,axis,data)` | `data.axes`, `data.ranges`, `data.values`; binding IDs on the sampled grid |
| `plot_bnc_regime_partition(model;axes,fixed)` | `(figure,axis,data)` | Physical steady-state IDs, with `0` where no qualifying regime was assigned |
| `SIMO_plot(binding,fixed_log,:qS)` | `(figure,axis)` | Finite binding input sweep and optional dominance overlays |
| `plot_qcat_slice_with_flux(model;wKk,ranges)` | `(figure,axis,data)` | `data.ranges`, `.values`, `.flux`, `.feasible`, `.fixed_points`; [finite-root interpretation](#finite-catalytic-roots-on-a-slice) |
| `plot_polyhedron_slices(polys;fixed_idx,fixed_value)` | `(figure,axis)` | Lower-level grid rendering of polyhedral slices; fixing/eliminating coordinates must leave three dimensions |

For the SIMO signature, `fixed_log` follows `qK_symbol(paths)` after removing
the scanned input. For model partitions, grid dimensions follow the order of
`axes`. Use the returned `figure` in `save("figure.png",figure)` or `display`.

### Recession geometry and graph edges

A finite-width regime can be full dimensional while its recession cone loses
one or more directions. Inspect the distinction explicitly:

```julia
# z_i = log10(x_i): 0 <= z2-z1 <= log10(2), z3 >= 0.
strip = get_polyhedron([-1 1 0; 1 -1 0; 0 0 1], [0.0, log10(2), 0.0])
geometry = recession_geometry(strip)
geometry.dim, geometry.recession_dim       # (3, 2)
width = facet_recession_geometry(strip, [-1, 1, 0], 0)
boundary = facet_recession_geometry(strip, [0, 0, 1], 0)
width.kind, boundary.kind                  # (:width, :recession_boundary)
width.facet_recession_dim                  # 2: the whole source cone remains
boundary.facet_recession_dim               # 1: a recession direction is lost
```

This is a standalone polyhedron example. `kind=:width` says the facet normal
annihilates the source recession span; it does not remove that cone. The
`facet_full_recession` field instead compares the facet's recession dimension
to its own finite dimension. `:empty` and `:not_facet` identify intersections
that do not define a supporting facet. These diagnostics use floating-point
CDD linearity detection; they are not exact-arithmetic dimension certificates.

For a model-backed graph:

```julia
graph = get_regimes_graph!(model)
from = findfirst(es -> !isempty(es), graph.neighbors)
to = first(graph.neighbors[from]).to
edge_info = edge_recession_geometry(graph, from, to)
edge_info.kind, edge_info.interface_full_recession
edge_info.source, edge_info.target

draw_graph(graph; chart=:x)                   # deficient interfaces are dashed
draw_graph(graph; chart=:x, asymptotic=true)  # hide those interfaces
```

`edge_recession_geometry` defaults to binding `:x`, catalysis `:v`, or BNC
`:xk` native dominance geometry. It precedes catalytic balance and rejects
projected parameter charts such as `:qK` or `:wKk`. Endpoint facet kinds can
agree or give `:mixed`. Plot styling uses the actual common interface's
`interface_full_recession`, rather than either endpoint's kind alone.
`edge_linestyle` overrides the default presentation. Supplied edge label/style
vectors use the original graph's edge order and retain that association after
filtering. A custom graph can draw shortcut edges as solid; `asymptotic=true`
requires every edge to have a stored native interface and rejects shortcuts.

Generic polyhedron graphs do not retain their original source polyhedra. They
use solid edges by default and reject native-source `asymptotic=true` filtering;
query `facet_recession_geometry` on their original polyhedra instead. A graph
edge's native geometry does not prove a complete fixed-slice path; Section 15
uses the projected parameter base for that decision.

## 9. Adding Catalysis

Start with a binding model:

```julia
model = Bnc(
    N = [1 0 1 -1 0;
         0 1 1  0 -1],
    L = [1 0 0 1 0;
         0 1 0 0 1;
         0 0 1 1 1],
    x_sym = [:S, :P, :E, :C1, :C2],
    q_sym = [:qS, :qP, :qE],
    K_sym = [:K1, :K2],
)
```

Attach a catalysis layer:

```julia
Pi = [1 0;
      0 1]

Gamma = [1 -1;
        -1  1]

update_catalysis!(
    model;
    Γ = Gamma,
    Π = Pi,
    x_picked = [:C1, :C2],
    q_picked = [:qP, :qS],
    qcat = [:qP],
    k_sym = [:k1, :k2],
    w_sym = [:qTS],
)
```

Before attachment, $qS=S+C_1$, $qP=P+C_2$, and $qE=E+C_1+C_2$.
The catalytic definition is

$$
\log_{10}v=\Pi\log_{10}x_{\rm picked}+F\log_{10}k+F_0,
\qquad \dot q_{\rm picked}=\Gamma v.
$$

| Argument | Shape and order | Default or meaning |
| --- | --- | --- |
| `Π` | `nflux × length(x_picked)` | Exponents of picked species; rows follow flux order |
| `x_picked` | Species selectors in `Π` column order | Omit only when `Π` already has `model.n` columns |
| `Γ` | One row per specified total, one column per flux | Positive entries produce the corresponding total and negative entries consume it |
| `q_picked` | Totals naming the rows of `Γ` in order | Omit when all totals occur in binding-total order |
| `qcat` | Ordered independent totals for reduced dynamics | Optional for steady-state analysis and full physical trajectories. Supply independent totals spanning the active changes for reduced trajectories and linear control |
| `active_fluxes` | Original flux indices or names | Defaults to all fluxes. An empty list disables all catalytic fluxes |
| `F` | `nflux × nrate` | Independent log rates to per-flux log prefactors; default identity |
| `F0` | Length `nflux` | Log10 prefactor offsets; default zero |
| `k_sym` | Length `nrate` | Independent rate names, not necessarily one per flux |
| `v_sym` | Length `nflux` | Flux names |
| `w_sym` | Names for newly induced conservation laws | Unaffected totals are carried into `w` as well |

If `Π` is omitted, supply `x_picked` with one species per flux; it defaults
to the identity on those species. `Γ` is required for a catalysis definition.
The formula uses the numerical units chosen for species, fluxes, and rates;
rate constants must have units consistent with their monomials.

For this example, $v_1=k_1C_1$, $v_2=k_2C_2$,
$\dot qP=v_1-v_2$, and $\dot qS=-v_1+v_2$.
The newly conserved total is $qTS=qS+qP$. Attachment reduces the dynamic
coordinate to `qP` and carries `qE` along with `qTS`:

```julia
q_symbol(model)     # [:qP,:qTS,:qE]
q_cat_symbol(model) # [:qP]
w_symbol(model)     # [:qTS,:qE]
wKk_symbol(model)   # [:qTS,:qE,:K1,:K2,:k1,:k2]
show_conservation(model)
show_reduced_catalysis_dynamics(model)
```

Thus `w_sym=[:qTS]` does not mean that `w` has only one coordinate. The
constructor may reorder and replace total rows. Always inspect the resulting
symbols/equations before preparing numerical vectors; preserve the domain
`0<qP<qTS` for finite binding states in this example.

### Steady-state flux selection

`get_steady_state_regimes(model)` uses only the conserved totals `w` and physical flux
balances. The same catalog and IDs apply for the same active fluxes whether
or not a reduced dynamic chart is selected with `qcat`. The model balances
every nonzero row of the selected flux columns, including dependent rows,
after choosing the dominant positive and negative terms. A row with terms
of only one sign rules out a positive steady state. The catalog lists only
strict single-winner regimes. If two terms tie throughout the admissible
states, a finite positive steady state can exist even when the catalog is empty.

For $A⇌B⇌C$, enabling just $A⇌B$ gives $k_{AB}A=k_{BA}B$ and conserves
$A+B$ and $C$. If $k_{AB}<k_{BA}$, $A$ dominates $A+B$. If
$k_{AB}>k_{BA}$, $B$ dominates it. Both regimes have the same flux balance.
The [runnable example](examples/steady_state_fluxes.jl) obtains both with
`get_steady_state_regimes`. Use `w_symbol` and `wKk_symbol` for coordinate order,
`get_affine_wKk2x` for a regular regime's species map, and
`get_C_C0_nullity_xk` or `get_C_C0_nullity_wKk` for its conditions.

### Shared facets and parameter coverage

`report = steady_state_regime_graph(model)` joins physical regimes whose closures
share a facet in realizable $\log(x,v)$ space. Adjacency is tested between
cells of maximal source dimension. Each vertex uses its physical catalog ID.
Inspect `report.graph` for adjacency and `report.walls[(i,j)]` for the
classification of the shared facet, with `i<j`.
`steady_state_wall_image(report, i, j)` returns its image in $\log(w,K,k)$.
Parameter images can overlap for branches that share no source facet.

For $\dot x=1+x^2-kx$, the two dominant balances give $x=1/k$ and $x=k$.
Their source branches meet at $x=k=1$. The wall projects to $\log_{10}k=0$,
and both cells project to the same half-line $\log_{10}k\geq0$, giving
`wall.kind == :fold`. At $k=1.5$ both closures contain the point, but
$x^2-1.5x+1=0$ has no real root. The double root first appears at $k=2$.
Use `finite_steady_states` to find isolated positive equilibria at fixed parameters.

Opposite sides in a common projected affine hull give `:through`.
`:distinct_hulls` indicates different projected affine hulls. With `:collapse`,
at least one cell has the same projected dimension as its wall.

Over a uniform log box $-1\leq\log_{10}k\leq1$, either branch covers half
the interval, and selecting both still gives $R_{\rm idx}=1/2$.
`calc_R` measures the union of the selected parameter images, counting
overlap once. Pass the matching objects directly to select both branches.

```julia
fold_model = Bnc(N=zeros(Int, 0, 1), L=ones(Int, 1, 1), Γ=[1 1 -1],
    Π=reshape([0, 2, 1], 3, 1), F=reshape([0, 0, 1], 3, 1), k_sym=[:k])
report = steady_state_regime_graph(fold_model)
only(values(report.walls)).kind  # :fold

cells = matching_steady_state_regimes(fold_model; logwKk=[log10(1.5)])
get_idx.(cells)  # IDs of both physical cells
coverage = calc_R(fold_model; regimes=cells, box=([-1.0], [1.0]), method=:deterministic)
coverage.R  # 0.5
```

On catalytic models, `calc_R(model)` uses the physical steady-state catalog,
including when `qcat` supplies a dynamic chart. With both catalogs, identify
the catalog when passing integer IDs, for example
`calc_R(model; catalog=:steady_state, regimes=[1])`. Use `catalog=:dynamic`
for the matched dynamic catalog. Regime objects carry their own catalog.

Box axes follow `wKk_symbol(model)` for unconstrained parameters. With external
constraints the denominator is the allowed region in the chosen coordinates.
Without a box, the default estimates a solid-angle fraction using isotropic
directions of the recession cones. The [runnable example](examples/steady_state_fluxes.jl)
checks the shared wall and the finite-box fraction.

### Local stability under strong dominance

`regime_stability(rgm; max_vertices=256)` returns `:stable`, `:unstable`, or
`:unknown` for a physical cell from `get_steady_state_regimes`. The verdict describes
small perturbations at fixed conserved totals, **if a positive steady state
exists and the selected terms dominate sufficiently strongly**. A zero-dimensional
conservation class is `:stable` by convention because it has no available
perturbation direction. To select cells by verdict, use
`get_steady_state_regimes(model; stability=:stable, max_vertices=256)`.

Let $J$ be the physical time Jacobian on the conservation class. For a
regular regime, a negative sign of $\det(-J)$ certifies instability.
In two dimensions, a positive determinant gives `:stable` when every allowed
diagonal contribution forces negative trace, and `:unstable` when every
contribution forces positive trace. Mixed signs or a zero contribution can
leave the verdict `:unknown`. In three or more dimensions, the stability test
looks for one strict diagonal Lyapunov certificate valid at all allowed
vertices. If the number of combinations exceeds `max_vertices` after duplicate
rows are removed, or the search finds no certificate, it returns `:unknown`.

In the [two-dimensional example](examples/steady_state_fluxes.jl), $X+Y⇌C$
bind rapidly and catalysis changes $q_X=X+C$ and $q_Y=Y+C$ according to
$\dot q_X=k_1-k_2X$ and $\dot q_Y=k_3-k_4Y$. Each balance has just one
flux on each side. The two total pools share $C$, so a change in either
total can affect both free concentrations. The single physical regime is
`:stable`, including when $C$ dominates both pools. For example, with
all four rates equal to 1 and $K=10^{-3}$, the steady state is
$(X,Y,C)=(1,1,1000)$.

Use `finite_steady_states` at specified `w,K,k` to compute an individual
root's physical Jacobian and eigenvalues. The older `is_dstable` tests the
`H_bd` matrix of a matched dynamic chart. Its input is a `BncRegime` from
`get_dynamic_regimes`.

### Shared rates and numerical parameter changes

To give two fluxes one independent rate $k$ with
$v_1=2kC_1$ and $v_2=kC_2$, use the same binding model and `Γ`/`Π`, with:

```julia
shared_rate = Bnc(
    N=[1 0 1 -1 0;0 1 1 0 -1],
    L=[1 0 0 1 0;0 1 0 0 1;0 0 1 1 1],
    x_sym=[:S,:P,:E,:C1,:C2], q_sym=[:qS,:qP,:qE], K_sym=[:K1,:K2],
)
update_catalysis!(shared_rate;
    Γ=Gamma, Π=Pi, x_picked=[:C1,:C2], q_picked=[:qP,:qS], qcat=[:qP],
    F=reshape([1,1],2,1), F0=[log10(2),0], k_sym=[:k],
    w_sym=[:qTS],
)
```

Attaching or replacing catalysis interprets `q_picked` and the rows of `Γ`
in the original binding totals. Inspect `q_symbol(physical_binding(model))`
for their order, including on a reduced model. Use this view for queries and
solves. Call `update_catalysis!` on the parent model to change its definition.
`F0` is always a log10 offset. Here `F` has shape `(2,1)`, `k_symbol(shared_rate)`
has one entry, and each flux still has its own per-flux prefactor.

For a numerical rate change without changing model structure, copy the
parameter vector instead of calling `update_catalysis!`:

```julia
# For the original two-independent-rate definition:
p = zeros(length(wKk_symbol(model)))
p2 = copy(p)
p2[locate_sym_wKk(model,:k1)] += log10(2) # double k1 only
```

Successful structural updates invalidate old catalogs and `RegimeAnalysis`
objects. A rejected update restores the previous definition. Do not update a
model concurrently with enumeration or reads.

## 10. Catalysis and BNC Regimes

For physical steady states use `get_steady_state_regimes(model)` and fetch a catalog
entry by `get_steady_state_regime(model, idx)`. Section 9 gives a [runnable
example](#steady-state-flux-selection). For parameter-domain geometry use
`get_polyhedron(r; chart=:wKk)`, including at singular regimes.

### Dynamic matched regimes and component flux regimes

An explicit `qcat` also provides the matched binding and catalytic charts
used by the control, graph, and D-stability APIs. Their IDs are specific
to this dynamic catalog. For example, with the Section 9 model:

```julia
cat_rgms = get_catalysis_regimes(model)
balance_rows = balance_equality_count(first(cat_rgms))
cat_graph = get_catalysis_regimes_graph!(model)
dynamic_rgms = get_dynamic_regimes(model)
bnc_rgm = first(dynamic_rgms)
bnc_rgm = get_dynamic_regime(model, get_idx(bnc_rgm))
```

`balance_equality_count` counts the steady-state balance equalities of the
component flux regime. To select a matched pair by its component indices,
use `get_dynamic_regime(model, bind_idx, cat_idx)`.
`get_dynamic_regime_index(model, bind_idx, cat_idx)` returns its integer ID,
which is also the vertex number in `dynamic_regime_graph(model)`.

Access component regimes:

```julia
bind_rgm = get_binding_regime(bnc_rgm)
cat_rgm = get_catalysis_regime(bnc_rgm)
```

Filter BNC regimes:

```julia
feasible = get_dynamic_regimes(model; feasible=true)
all_bnc = get_dynamic_regimes(model; feasible=nothing)
regular = get_dynamic_regimes(model; singular=false)
stable = get_dynamic_regimes(model; stable=true)
```

For BNC regimes, `singular=false` refers to the BNC regime nullity `rgm.nlt`.
It does not guarantee that the underlying binding regime has an exact binding
derivative.  Use `hbd_source(bnc_rgm)` when derivative provenance matters.

Check the D-stability certificate:

```julia
is_dstable(bnc_rgm)
stability_code(bnc_rgm)
```

`is_dstable` and the lower-level `judge_dstable` return `true`, `false`, or
`missing`. For a `BncRegime`, `true` certifies D-stability of `H_bd`, `false`
means that `H_bd` is not D-stable, and `missing` means that no certificate was
obtained. A negative result does not imply instability throughout the regime
or for every parameter point in it. The cached field is
`bnc_rgm.is_dstable`; `nothing` means that the query has not yet been computed.

The former `is_stable(...)` query and `bnc_rgm.is_stable` property remain as
deprecated forwarding aliases. `judge_stability!`, `stability_code`, and the
`stable=` regime filter retain their names and refer to this D-stability
classification. `stability_code` is the explicit legacy numeric view (`1`,
`-1`, or `0`); `stable=false` selects negative certificates, while
`stable=nothing` also keeps undetermined results.

For a pure `BindRegime`, `is_dstable` returns `true` as a binding-only
compatibility convention. This result cannot be used to infer stability of
catalysis attached to the binding regime. `BncLinearControlModel.stable` instead reports
Hurwitz stability of its specific linear state matrix, and finite steady-state
root stability labels describe the individual roots.

BNC condition getters:

```julia
get_C_C0_nullity_qKk(bnc_rgm)
get_C_C0_nullity_wKk(bnc_rgm)
get_C_C0_xk(bnc_rgm)
```

The two `get_C_C0_nullity_*` getters return `(C,C0,nullity)`:
with `z=logqKk` or `logwKk`,
the first `nullity` rows satisfy `C*z+C0 == 0`; remaining rows satisfy
`C*z+C0 >= 0`. If `m` rows are returned, `C0` has length `m`, and `C` has
`length(qKk_symbol(model))` or `length(wKk_symbol(model))` columns respectively.
Use `condition_contains(C,C0,nullity,z;tol=1e-8)` to check both types of row.
`get_C_C0_xk` instead returns `(C,C0)`; for an equality-first tuple in the
native chart use `get_C_C0_nullity_xk`.

BNC affine maps:

```julia
get_affine_wKk2x(bnc_rgm)
get_affine_wKk2xk(bnc_rgm)
get_affine_wKk2v(bnc_rgm)
get_affine_wKk2qcat(bnc_rgm)
```

For a regular regime, each returns `(A,b)` for `output_log=A*logwKk+b`:

```julia
logwKk = [0.0,-1.0,-1.0,-1.0,0.0,0.0]
regular_id = assign_dynamic_regime_wKk(model,logwKk;max_nullity=0)
regular_rgm = get_dynamic_regime(model,regular_id)
H, H0 = get_affine_wKk2x(regular_rgm)
size(H) # (model.n, length(wKk_symbol(model))); (5,6) in this example
predicted_logx = H*logwKk + H0
```

Species rows follow `x_symbol(model)` and parameter columns follow
`wKk_symbol(model)`. `get_affine_wKk2xk` appends independent rate rows;
its output order is `vcat(x_symbol(model),k_symbol(model))`.
`get_affine_wKk2v` has `length(v_symbol(model))` output rows, and
`get_affine_wKk2qcat` has `length(q_cat_symbol(model))` output rows. Every map
has `length(wKk_symbol(model))` input columns. The chosen parameter point must
also satisfy the regime's conditions before its formula is used as a local
approximation.

Obtain the steady-state flux approximation directly:

```julia
Hv, hv = get_affine_wKk2v(regular_rgm)
size(Hv) # (2,6)
predicted_logv = Hv*logwKk + hv
```

The map composes the species-and-rate map with the physical catalytic law.
The same calculation can be written with public maps to inspect or verify
the result:

```julia
A, a = get_affine_wKk2xk(regular_rgm)
Z, z = get_affine_xk2v(get_catalysis_regime(regular_rgm))
Hv_composed, hv_composed = Z*A, Z*a + z
```

Let $n_x$, $n_k$, $n_v$, and $n_p$ be the numbers of species, independent
rates, fluxes, and `wKk` coordinates. Then `A` has shape
$(n_x+n_k)\times n_p$, `Z` has shape $n_v\times(n_x+n_k)$, and `Hv` has
shape $n_v\times n_p$. In particular, shared rates can give $n_k\ne n_v$.
Writing `H,H0 = get_affine_wKk2x(regular_rgm)` and letting the
$n_k\times n_p$ matrix $S_k$ select the independent rate coordinates
from `logwKk`, the same formula is

$$
H_v=\Pi H+F S_k,\qquad h_v=\Pi H_0+F_0.
$$

Here $\Pi$ acts on the full species order; the constructor expands any
`x_picked` selection into that order. Rate dependence is already included
in the `wKk` input coordinates.

The [complete catalytic script](examples/catalysis_steady_state.jl) checks
the physical regime balance using
`logv1=logC1+logk1` and
`logv2=logC2+logk2` at a nonzero parameter vector.

These are finite affine state and flux maps for regular regimes. At nullity one,
`get_affine_wKk2x` returns oriented rank-one compatibility/directional data,
not a finite species solution. A source facet transverse to the free species
direction maps to the singular compatibility support; its intercept and
explicit rate terms must not be added again as though this were an inverse.
The [affine-interface derivation](affine_edge_projection.md) explains the
corresponding binding and BNC formulas, including cases without a valid
single-hyperplane parameter interface.

BNC graph conversion prefers a regular endpoint. When only nullity-one
conversion is available, it checks transversality in the inner species map
and requires a nonzero physical parameter normal. If those checks fail,
the native `:xk` edge remains available and the `:wKk` slot is absent;
the graph does not substitute a general lower-dimensional projection.
A hyperplane obtained only from singular endpoints describes compatibility
support and does not establish an oriented crossing along a parameter scan.

The local binding derivative used in BNC dynamics is:

```julia
get_H_bd(bnc_rgm)
```

To inspect whether this derivative came from an exact regime derivative or a
numerical binding derivative:

```julia
info = get_H_bd_info(bnc_rgm)
info.H
info.source
hbd_source(bnc_rgm)
```

`info.H` has one row and column per dynamic `qcat` coordinate, and
`info.binding_nullity` reports the underlying binding regime's nullity.
The provenance tags are:

| `info.source` | Meaning | Interpretation |
| --- | --- | --- |
| `:exact_regime_derivative` | Derivative of a regular binding regime's affine dominance map | Exact for that regime approximation; differs from the finite equilibrium Jacobian in general |
| `:numerical_binding_derivative` | Finite numerical binding derivative at a representative state of a singular binding regime | Representative derivative data; does not by itself establish a unique finite inverse or an asymptotic stability theorem |

For a derivative at a specific finite operating point, use `logder_x_qK` from
Section 4 rather than interpreting a provenance tag as a finite-state solve.

To find every regime covering a parameter point, pass base-10 logarithms in
`wKk_symbol(model)` order. On the Section 9 model, `z` below fixes all
physical totals, binding constants and rates in that vector to one.

```julia
z = zeros(length(wKk_symbol(model)))
cells = matching_steady_state_regimes(model; logwKk=z)
matched = matching_dynamic_regimes(model; logwKk=z)  # requires qcat
get_idx.(cells), get_idx.(matched)                    # IDs within each catalog
```

Each query returns objects in catalog order. It includes boundary ties and
lower-dimensional supports by default and returns an empty vector when no
closure qualifies. To select one representative ID, use
`assign_bnc_regime_wKk` for the physical catalog or `assign_dynamic_regime_wKk`
for the dynamic catalog. Those helpers return the first qualifying ID or `0`.

Plot a BNC partition:

```julia
bnc_figure, bnc_axis, bnc_data = plot_bnc_regime_partition(
    model;
    axes = [:K1, :k1],
    fixed = Dict(:qTS => 0.0, :qE => 0.0, :K2 => 0.0, :k2 => 0.0),
    ranges = (-4.0, 4.0),
    n = 100,
    chart = :wKk,
)
```

These `fixed` values and `ranges` are logarithmic: `:qE=>0.0` fixes `qE=1`.
Fix every coordinate not listed in `axes` explicitly for a reproducible slice.
The return is `(figure,axis,data)`; `data.axes` gives selected `wKk` indices,
`data.ranges` the sampled axes, and `data.values` the physical catalog IDs on the
grid (`100×100` here). A zero ID means no qualifying regime was assigned at
that grid point, rather than a proof that no finite steady state exists.

## 11. Linear BNC Control and Responsiveness

For a matched regime obtained with `get_dynamic_regime` or
`get_dynamic_regimes`, build the local linearized control model in `log(q_cat)`
coordinates:

```julia
ctrl = linear_control_model(
    bnc_rgm;
    input = :all,      # symbols from wKk_symbol(model), or one symbol
    output = :x,       # :x, :qcat, or one output symbol
)
```

This is the standard state-space form:

```text
d state / dt = A * state + B * input
output       = C * state + D * input
```

Here `state` is $\delta\log_{10}q_{cat}$, `input` is the selected
$\delta\log_{10}(w,K,k)$ coordinates, and `output` is the selected
$\delta\log_{10}x$ or $\delta\log_{10}q_{cat}$. Unselected input coordinates
are held fixed. A 1% physical parameter increase has input amplitude
`log10(1.01)`; the linear model describes local perturbations, without the
operating-point offsets of the affine steady-state map.

With `s` dynamic states, `i` selected inputs, and `o` selected outputs,
`A`, `B`, `C`, `D` have shapes `(s,s)`, `(s,i)`, `(o,s)`, `(o,i)`.
State order follows `q_cat_symbol(model)`; input and output orders are stored
in `ctrl.input` and `ctrl.output`.

The default `timescale=:identity` gives normalized dynamics with `A=H_bd`.
It does not infer physical time from a finite operating point. For a supplied
positive vector `timescale=tau` in state order, both `A` and `B` are divided
row by row:

$$
A(\tau)=\operatorname{diag}(1/\tau)A(1),\qquad
B(\tau)=\operatorname{diag}(1/\tau)B(1).
$$

`C` and `D` are unchanged. Thus `timescale=fill(2.0,s)` halves `A` and `B`
and preserves the dynamic DC gain. Choosing physical time constants requires
external calibration; use the finite trajectory API for responses with
specified physical concentrations and rate constants. The
[control example](examples/linear_control.jl) checks reciprocal scaling,
dimensions, DC gain, and the Gramian equation.

In control terminology, `A` is the state/system matrix, `B` is the input/control
matrix, `C` is the output/observation matrix, and `D` is the direct-feedthrough
matrix. The model also stores symbol order metadata so the rows and columns can
be interpreted safely:

```julia
ctrl.A
ctrl.B
ctrl.C
ctrl.D
ctrl.eigvals
ctrl.stable
ctrl.input
ctrl.output
ctrl.hbd_source
```

Use `control_metrics` when you want a named tuple:

```julia
metrics = control_metrics(bnc_rgm; input=:all, output=:qcat)
metrics.A
metrics.eigvals
```

Common regime-level control summaries:

```julia
controllability_matrix(ctrl)
output_controllability_matrix(ctrl)
output_controllability_row(ctrl)
markov_coefficients(ctrl)
steady_state_gain(ctrl)
```

`steady_state_gain(ctrl)` is the dynamic DC gain `D - C * (A \ B)`. If you need
the exact affine steady-state coefficient from the regime map, use:

```julia
affine_steady_state_gain(ctrl)
dynamic_steady_state_gain(ctrl)
```

For stable `A`, compute the infinite-horizon controllability Gramian:

```julia
W = controllability_gramian(ctrl)
E = output_energy(ctrl; include_direct=true)
```

Steady-state invariance and responsiveness helpers return diagnostic named
tuples:

```julia
inv = steady_state_invariance(ctrl; standard=:affine, atol=1e-8)
inv.invariant
inv.residual

dc_inv = steady_state_invariance(ctrl; standard=:dynamic_dc_gain, atol=1e-8)

resp = input_responsiveness(
    bnc_rgm;
    input = first(wKk_symbol(model)),
    output = first(x_symbol(model)),
    standard = :output_controllability,
    threshold = 1e-8,
)
resp.responsive
resp.score
```

Supported responsiveness standards are:

- `:direct_feedthrough`, the direct `D` matrix term;
- `:direct_flux`, a signed input-drive score that requires explicit
  `positive_flux` and optional `negative_flux` terms;
- `:output_controllability`,
- `:output_reachability`, with `direction=:any`, `:positive`, or `:negative`;
- `:gramian`, with `threshold_scale=:energy` or `:amplitude`;
- `:steady_state_gain`, the dynamic DC-gain magnitude.

For a report-specific flux-drive standard, pass the positive and negative terms
explicitly. The package does not infer circuit-specific biology from names such
as `C1` and `C2`:

```julia
drive = input_drive(
    bnc_rgm;
    input = :qI,
    positive = :C1,
    negative = :C2,
    target_space = :x,
    direction = :positive,
)

flux_resp = input_responsiveness(
    bnc_rgm;
    input = :qI,
    output = :qAstar,
    standard = :direct_flux,
    positive_flux = :C1,
    negative_flux = :C2,
    direction = :positive,
    threshold = 0.1,
)
```

For signed reachability, use:

```julia
input_responsiveness(
    bnc_rgm;
    input = :qI,
    output = :Astar,
    standard = :output_reachability,
    direction = :positive,
    threshold = 0.1,
)
```

For Gramian-based output energy, `threshold_scale=:amplitude` compares output
energy against `threshold^2`, while `threshold_scale=:energy` compares directly:

```julia
input_responsiveness(
    bnc_rgm;
    input = :qI,
    output = :Astar,
    standard = :gramian,
    threshold = 0.1,
    threshold_scale = :amplitude,
    include_direct = true,
)
```

For batch comparisons across regimes and outputs:

```julia
rows = compare_input_responsiveness(
    get_dynamic_regimes(model; stable=true);
    input = first(wKk_symbol(model)),
    outputs = (first(x_symbol(model)), first(q_cat_symbol(model))),
    standards = (:direct_feedthrough, :output_controllability),
    threshold = 1e-8,
)
```

## 12. Constrained Multistability and R-Index

Analysis-time parameter constraints let you study regime feasibility, overlap
of D-stability-certified regimes, and R-index inside a constrained parameter
family. Catalytic constrained analyses in this section use the dynamic
matched catalog with explicit `qcat`. The retained `stable=`
keywords, `stable_regime_intersections` name, and `stable_*` summary fields use
the D-stability certificate described in Section 10.

`parameter_coordinates` and `analyze_regimes` choose default coordinates by object:

- binding-only models and `BindRegime` objects use `coordinates=:qK`;
- models with catalysis, `CatalysisRegime`, and `BncRegime` objects use
  `coordinates=:wKk`.

For constrained R-index work, it is useful to separate two concepts:

1. a coordinate map, which says how the original parameters are represented
   by new reduced coordinates;
2. constraints in those reduced coordinates.

For example, several original parameters can be identified with one biological
parameter:

```julia
coordinates = parameter_coordinates(
    model;
    coordinates = :wKk,
    map = Dict(
        :γ1 => :loss,
        :γ2 => :loss,
        :δ1 => :loss,
        :δ2 => :loss,
        :β1 => :beta,
        :β2 => :beta,
    ),
)
```

This means:

```text
logwKk = coordinates.F * reduced_log_parameters + coordinates.F0
```

The same identification can be written by groups:

```julia
coordinates = parameter_coordinates(
    model;
    coordinates = :wKk,
    groups = Dict(
        :loss => [:γ1, :γ2, :δ1, :δ2],
        :beta => [:β1, :β2],
    ),
)
```

Advanced users can pass the affine map directly:

```julia
coordinates = parameter_coordinates(
    model;
    coordinates = :wKk,
    F = F,
    F0 = F0,
    reduced_symbols = [:loss, :beta, :K],
)
```

The fields `coordinates.basis` and `coordinates.offset` are aliases for
`coordinates.F` and `coordinates.F0`, matching the lower-level restriction
internals.

`F0` also works with identity, `map`, and `groups` constructions. Its entries
always follow `coordinates.original_symbols`, including when several original
parameters share one reduced coordinate. An entry `log10(2)` multiplies that
original physical parameter by two. With an identity map, `F0` shifts the
original axes; with a shared coordinate, different row offsets allow fixed
ratios between the identified parameters.

Inequality-only constraints retain the independent parameter names and axes.
When equalities eliminate coordinates, `basis=:free_variables` keeps the
nonpivot physical parameters by default; `basis=:orthonormal` explicitly selects
an orthonormal basis. These coordinates determine the metric used by geometric integration.

Matrix constraints use the package condition convention:

```julia
C * z + C0 == 0   # first nullity rows
C * z + C0 >= 0   # remaining rows
```

For a BNC model:

```julia
constraints = parameter_constraints(
    model;
    coordinates = :auto,
    C = C,
    C0 = C0,
    nullity = nlt,
)
```

Convenience symbolic constraints are also supported:

```julia
constraints = parameter_constraints(
    model;
    equalities = [:k1 => :k2],
    inequalities = [(:K1, :<, :Kp1), (:K2, :<, :Kp2)],
)
```

An inequality operand can be a symbol or `(symbol, log_offset)`. The offset is
already in base-10 logarithmic units. For example:

```julia
constraints = parameter_constraints(
    model;
    inequalities=[(:k1, :>=, (:k2, log10(2)))],
)
```

This encodes $\log_{10}k_1\ge\log_{10}k_2+\log_{10}2$, or $k_1\ge2k_2$.
Either operand may carry an offset. Finite-region calculations retain these
offsets; recession-cone calculations use the homogeneous inequalities.

When using a `ParameterCoordinates`, constraints are written in the reduced symbols by
default:

```julia
constraints = parameter_constraints(
    coordinates;
    inequalities = [(:K, :<, :Kp)],
)
```

If you prefer to write inequalities in the original symbols and pull them back
through the coordinate map, use `symbols=:original`:

```julia
constraints = parameter_constraints(
    coordinates;
    inequalities = [(:K1, :<, :Kp1), (:K2, :<, :Kp2)],
    symbols = :original,
)
```

The one-step form is also supported. In that form, symbolic constraints are
interpreted in the original coordinates unless `constraint_symbols=:reduced` is
provided:

```julia
constraints = parameter_constraints(
    model;
    coordinates = :wKk,
    map = Dict(:K1 => :K, :K2 => :K),
    inequalities = [(:K1, :<, :Kp1), (:K2, :<, :Kp2)],
)
```

Integer operands in convenience constraints denote coordinate indices, not
fixed physical values. To fix a parameter to a numerical concentration or rate,
use an equality row in `C,C0` or an affine embedding `F,F0`; for example,
$\log_{10}qE=\log_{10}2$ has one row selecting `qE` and offset `-log10(2)`.
These APIs handle log-affine constraints. A general nonlinear restriction
requires another representation or an explicitly stated approximation.

The `<` and `>` operators supplied to `parameter_constraints` are represented
as closed user halfspaces for normalized support calculations. They are ordinary
analysis bounds, not selected regime-dominance comparisons, and therefore do
not participate in the regime strictness test.

Restrict regimes under the constraints:

```julia
restricted = restrict_regimes(
    get_dynamic_regimes(model; feasible=nothing),
    constraints;
    stable = true,
    singular = false,
    feasible = true,
    full_dim = true,
)
```

Each entry records feasibility and dimension diagnostics:

```julia
rr = first(restricted)
rr.poly
rr.feasible
rr.dim
rr.ambient_dim
rr.full_dim
rr.strict_feasible
rr.strict_asymptotic
rr.boundary_only
rr.reason
```

Feasibility and dimension fields describe the closed region:
`rr.feasible`, `rr.dim`, `rr.ambient_dim`, and `rr.full_dim` describe the
intersection of the parent regime closure with the selected parameter coordinates.
A closure can remain full-dimensional even when the parameter constraints force one selected
dominance comparison to be tied everywhere. In that case
`rr.strict_feasible == false`,
`rr.strict_asymptotic == false`, and `rr.boundary_only == true`.

Strict dominance is checked after the parameter pullback while preserving the
provenance of the original binding and catalysis dominance rows. Fixed-point
and balance equalities, user inequalities, and redundant polyhedral rows are
not made strict. Finite strict dominance requires a point where every selected
dominance margin is positive. Asymptotic strict dominance additionally requires a
recession direction where all of those margins grow together.
`restrict_regime(...; strict_atol=1e-8)` controls the numerical threshold used
to accept the optimized finite common margin.

`restrict_regimes` defaults to feasible, full-dimensional closed regions.
Its `feasible` filter applies after restriction. Passing the complete source
catalog preserves regions with structural dominance ties. Use strict filters
when the scientific question concerns open dominance cells:

```julia
weak_closures = restrict_regimes(
    get_dynamic_regimes(model; feasible=nothing),
    constraints;
    full_dim = true,
    strict_feasible = nothing,
    strict_asymptotic = nothing,
)

finite_strict_cells = restrict_regimes(
    get_dynamic_regimes(model; feasible=nothing),
    constraints;
    full_dim = true,
    strict_feasible = true,
)

asymptotic_strict_cells = restrict_regimes(
    get_dynamic_regimes(model; feasible=nothing),
    constraints;
    full_dim = true,
    strict_asymptotic = true,
)
```

Find full-dimensional pair intersections of D-stability-certified regimes:

```julia
pairs = stable_regime_intersections(
    get_dynamic_regimes(model; feasible=nothing);
    constraints,
    full_dim = true,
)
```

For a constrained sampling estimate of multistability:

```julia
profile = multistability_profile(
    model;
    constraints,
    samples = 10_000,
    sampler = :uniform_box,
    log_lower = -3.0,
    log_upper = 3.0,
    mode = :finite_region,
)
```

The denominator is the constraint region: sampling first accepts points that
satisfy `constraints`, then counts how many D-stability-certified restricted BNC
regimes contain each accepted point. Boundary-only closures are excluded by
requiring `strict_feasible=true`.

This example draws uniformly from the `[-3,3]` box in the independent reduced
logarithmic coordinates, then conditions on the constraints. `log_lower` and
`log_upper` accept scalars or vectors in
`constraints.parameter_coordinates.reduced_symbols` order. `samples` is the
requested number of accepted points; `max_draws` bounds all proposals, so check
`accepted_samples`, `draws`, and `requested_samples`.

The default `sampler=:gaussian` instead draws independent standard normal
coordinates; `log_lower`/`log_upper` do not bound that distribution.
`:finite_region` means affine membership retains offsets; it does not itself
impose a finite box or imply uniform volume. Under a Gaussian sampler the
answer is a conditional sampling probability. `calc_R(...;box=...)` in
Section 19 is the direct API for a finite logarithmic-volume fraction.

Use `mode=:asymptotic_R` for the asymptotic solid-angle R-index convention. This
strips offsets, selects geometrically asymptotic regions with
`strict_asymptotic=true`, and samples recession-cone membership:

```julia
profile = multistability_profile(
    model;
    constraints,
    samples = 500_000,
    mode = :asymptotic_R,
)
```

For report-style summaries, use:

```julia
summary = multistability_R_index(
    model;
    constraints,
    samples = 500_000,
)
```

`multistability_R_index` defaults to `mode=:asymptotic_R` and returns
`closure_full_dim_regimes`, `full_dim_regimes`,
`stable_full_dim_regimes`, `pair_intersections`, `stable_count_histogram`,
`R_exact_stable_count`, `R_atleast_stable_count`,
`stderr_atleast_stable_count`, `basis_kind`, and `denominator`.
It also reports `status`, `count_semantics`, `boundary_only_regimes`,
`nonisolated_regimes`, and `unclassified_R` for regions that do not establish
isolated steady states through the selected strict regime labels.

These multistability functions count coexisting D-stability-certified regimes
according to their stated policy. They do not classify every parameter point
in regimes with negative or undetermined certificates. The geometric `calc_R`
API in Section 19 instead measures the union of selected supports; an overlap
contributes once to that union.

`closure_full_dim_regimes` is the clearly named diagnostic count of all feasible
full-dimensional restricted BNC closures. `full_dim_regimes` is retained as a
backward-compatible alias for the same closure count. The stable candidate
counts, pair intersections, and stable-count R-index estimates use the
mode-appropriate strict filter together with the candidate filter controlled by
`singular`, which defaults to nonsingular regimes.

Empty `map` or `groups` inputs produce the identity coordinate map. This is
useful when a script shares one code path across unconstrained and grouped
parameter families.

Useful fields:

```julia
profile.mode
profile.status
profile.count_semantics
profile.measure_kind
profile.denominator
profile.basis_kind
profile.stable_count_histogram
profile.R_exact_stable_count
profile.R_atleast_stable_count
profile.max_stable_count
profile.combination_counts
profile.pair_table
profile.unclassified_R
profile.boundary_only_regimes
profile.nonisolated_regimes
```

`stable_count_histogram[k]` records how many accepted samples lie in exactly
`k` stable regimes. `R_exact_stable_count[k]` is the corresponding probability,
and `R_atleast_stable_count[k]` is the probability of lying in at least `k`
stable regimes under `profile.count_semantics`. For a downstream estimate of
at least two classified stable regimes, preserve an undefined denominator:

```julia
atleast_two = profile.accepted_samples == 0 ? missing :
    get(profile.R_atleast_stable_count, 2, 0.0)
```

Inspect `status` and `unclassified_R` alongside count probabilities. A count of
zero classified stable regimes can occur in a region covered by boundary-only
or nonisolated regimes; that count alone does not establish absence of steady
states. With `singular=nothing`, `count_semantics=:strict_regime_labels` reports
the explicit regime-label count policy.

`combination_counts` is useful for stable-overlap exploration. If many sampled
points hit the same combination of stable regimes, that combination is a good
candidate for a later explicit intersection check.

## 13. Catalysis and Adaptation Simulations

For a complete model, finite steady-state residual, and trajectory with expected
values, run [catalysis_steady_state.jl](examples/catalysis_steady_state.jl).

### Trajectory interfaces

To integrate in physical coordinates, pass `q0` in the original binding-total
order or `x0` in species order. `q_symbol(physical_binding(model))` gives that
total order even when `qcat` supplies a different reduced chart. Inputs are
in linear concentration units. With `q0`, supply the binding constants `K`;
with strictly positive `x0`, omitting `K` uses `N*log10.(x0)` as the log
binding constants. Supplying `K` re-equilibrates the initial totals `L*x0`
at those constants and allows zero initial species when a positive binding
equilibrium exists.

For the model in Section 9, start at equilibrium and add substrate at time 1:

```julia
traj = simulate_catalysis_trajectory(model;
    q0=[0.5,0.5,0.1], K=[0.1,0.1], k=[1.0,1.0],
    total_steps=[1.0 => [0.2,0.0,0.0]], tspan=(0.0,2.0), saveat=0.5)
```

The step adds $0.2$ to $qS$ while leaving $qP$ and $qE$ fixed. Binding
immediately re-equilibrates, then catalysis continues from that state.
`traj.t` contains the step time twice, with pre-step and post-step columns in
`traj.q` and `traj.x`. The corresponding log10 matrices are `traj.logq` and
`traj.logx`. Each increment specifies which physical totals receive material:
adding the same amount to $qP$ would produce the same jump in $qTS=qS+qP$
and a different immediate response.

For the lower-level species trajectory interface:

```julia
logx0 = fill(-1.0, model.n)
t, logx_traj = x_traj_cat(
    model,
    logx0,
    (0.0, 100.0);
    k=ones(length(k_symbol(model))), # positive independent rates, in linear units
    input=:log,
    output=:log,
)
```

With a selected dynamic chart, reduced qcat dynamics with fixed or time-dependent parameters use
`simulate_catalysis_trajectory`. It accepts combined `wKk` parameters:

```julia
logqcat0 = fill(-2.0, length(q_cat_sym(model)))
logwKk = zeros(length(wKk_sym(model)))

traj = simulate_catalysis_trajectory(
    model;
    logqcat0 = logqcat0,
    logwKk = t -> logwKk,
    tspan = (0.0, 100.0),
)

traj.t
traj.logqcat
traj.qcat
traj.diagnostics
```

`traj.logqcat` and `traj.qcat` are matrices with shape
`(length(q_cat_symbol(model)), length(traj.t))`. Rows follow the catalytic
state symbols and columns follow saved times. Check
`traj.diagnostics.successful` and `traj.diagnostics.reached_final_time`;
the remaining fields are `retcode`, `t_start`, `t_final`, `t_stop`, `n_saved`,
and `maxiters`. Select saved times with `saveat`, for example
`saveat=0.0:5.0:100.0` gives 21 columns over `(0,100)`.

For a discontinuous parameter callback, make the solver stop at the event:

```julia
p0 = [0.0,-1.0,-1.0,-1.0,0.0,0.0] # current wKk order of Section 9 model
p1 = copy(p0)
p1[locate_sym_wKk(model,:k1)] += log10(1.01)
step_time = 0.005
step_trajectory = simulate_catalysis_trajectory(model;
    qcat0=[0.1], logwKk=t -> t < step_time ? p0 : p1,
    tspan=(0.0,0.01), tstops=[step_time], saveat=0.0:0.001:0.01)
```

or split `w`, `K`, and reduced `k` blocks:

```julia
traj = simulate_catalysis_trajectory(
    model;
    qcat0 = fill(1e-2, length(q_cat_sym(model))),
    w = t -> ones(length(w_sym(model))),
    K = ones(length(K_sym(model))),
    k = ones(length(k_sym(model))),
    tspan = (0.0, 100.0),
    output = :linear,
)
```

The lower-level `qcat_traj_cat(model, logqcat0, logwKk, tspan; ...)` remains
available and returns `(t, states)`, where `states` is a vector of state vectors.
Use `trajectory_matrix(states)` to convert those states into a matrix with one
column per saved time point. If its inner `qK -> x` binding solve fails, the
integration throws; it never substitutes a zero derivative.

Always inspect `traj.diagnostics` for long report-generation runs.  It records
the SciML `retcode`, whether the solve was successful, whether the saved
trajectory reached the requested final time, and the `maxiters` limit used by
the solve.

For a step-response/adaptation workflow, use `simulate_adaptation`. This
example assumes an adaptation model with input total `:qI` and observed
species `:Astar`:

```julia
base = zeros(length(wKk_sym(model)))
iqI = locate_sym_wKk(model, :qI)

result = simulate_adaptation(
    model;
    p = base,
    input_sym = :qI,
    logtI = t -> t < 10.0 ? base[iqI] : base[iqI] + log10(2.0),
    tspan = (0.0, 200.0),
    tstops = [10.0],
    observe = :Astar,
)

result.t
result.logtI
result.logobserve
result.logqcat
result.diagnostics
```

The `input_sym` selector permits the total name `:qI`. The historical
`logtI` keyword and result field retain their API spelling.

`simulate_adaptation` solves the catalysis dynamics and observes either a qcat
coordinate or an `x` species. Its `diagnostics` field carries the underlying
trajectory's solver diagnostics, including success and final-time checks.
When observing an `x` species, it repeatedly
solves the binding problem along the trajectory.  Always inspect `NaN` values
in `result.logobserve`; they indicate that the binding solve failed at that
time point. A successful ODE status does not certify every postprocessed
species observation.

`x_traj_cat(model,x0,tspan;k,...)` returns `(t,states)` with species vectors;
`qK_traj_cat(model,qK0,tspan;k,...)` starts from full binding parameters and
returns full `qK` vectors; `q_traj_cat` returns only total vectors. For these
functions, `k` is a positive independent-rate vector in `k_symbol(model)`
order, and `trajectory_matrix(states)` produces coordinate rows by time columns.
The lower-level `catalysis_logx(model,logx0,tspan;k,...)` always takes log10
species states and returns a SciML `ODESolution` with `.t`, `.u`, and `.retcode`.
For fixed or time-dependent `wKk`, prefer `simulate_catalysis_trajectory` and
its explicit completion diagnostics.

### Finite catalytic roots on a slice

For one or two dynamic totals, the optional plotting helper performs numerical
root searches as well as drawing the flux slice:

```julia
using CairoMakie, GraphMakie, ImageFiltering
# Uses the original two-rate model from Section 9.
fig, ax, data = plot_qcat_slice_with_flux(model;
    wKk=[0.0,-1.0,-1.0,-1.0,0.0,0.0],
    ranges=(-2.0,-0.01), n=64, input_logspace=true, chart=:x)
data.fixed_points
```

`wKk` and `ranges` are log10 values in this call. The returned named tuple has
`ranges`, `values` (binding regime IDs, `0` where unavailable), `flux`,
`feasible`, and `fixed_points`. The grid arrays have one dimension per `qcat`
axis. Each `flux` entry is a vector of flux differences scaled by the largest
flux at that point, so it represents direction and zeros rather than a physical
flux magnitude. `feasible=false` marks failed/unavailable finite grid states.

Each root record has `.idx`, `.logqcat`, `.stable`, and `.source==:numeric`.
The finite root's `stable` label comes from a finite-difference Jacobian of the
log-state dynamics; `missing` means it could not be computed. This differs
from a regime D-stability certificate. The helper uses one-dimensional
bracketing and grid/seed-based refinement, without a completeness certificate.
Increase or change the sampled range and grid resolution when root
coverage matters, and independently verify physical flux and binding residuals.

The [complete scalar recipe](examples/catalysis_steady_state.jl) does that
without plotting dependencies and finds `qP≈0.5` at these symmetric parameters.
For a fixed parameter point, `finite_steady_states` tracks polynomial
homotopy paths and checks the physical equations. The [three-root
example](getting_started.md#find-isolated-positive-steady-states) illustrates
its completeness status and per-root stability.

## 14. Symbolic Output

The symbolic display helpers return equations or inequalities that are useful
for notebooks and reports:

```julia
show_condition_qK(rgm; log_space=false)
show_condition_x(rgm; log_space=false)
show_expression_x(rgm; log_space=false)

show_condition_qKk(bnc_rgm; kind=:binding)
show_condition_qKk(bnc_rgm; kind=:catalysis)
show_expression_qcat(bnc_rgm)
show_catalysis_dynamics(bnc_rgm)
```

Use `log_space=false` when you want expressions in ordinary symbolic variables
rather than log variables.

## 15. SIMO Workflows

For one-input sweeps and path summaries:

```julia
binding = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)
paths = SIMOPaths(binding, :qS)
draw_graph(paths)
path_measure = calc_R(paths)
path_measure.R, path_measure.per_region

SIMO_plot(
    binding,
    [0.0, -1.0],
    :qS;
    observe_x = [:S, :C],
    show_regime_label = true,
)
```

`SIMOPaths` and `SIMO_plot` use the binding layer in `:qK`, including when
the model has attached catalysis. They do not enumerate catalytic steady-state
paths in `:wKk`. `observe_x=[:S, :C]` requests separate output species, not the
weighted sum $aS+bC$. Weighted-observable dominance regimes and unspecified
output weights do not yet have a path API.

The SIMO tools are useful when one coordinate changes and the other coordinates
are fixed. `calc_R(paths)` works in the fixed logarithmic parameters after
projecting out the swept input. Select path IDs with `regimes=[1, 2]`;
overlapping path supports contribute once to the union. Additional path
constraints must use those projected axes, rather than the parent model's
complete parameter vector:

```julia
path_constraints = parameter_constraints(
    paths; coordinates=:qK, inequalities=[(:qE, :>=, :K)],
)
constrained_measure = calc_R(paths; constraints=path_constraints, samples=100_000)
qK_symbol(paths)  # [:qE, :K]; the scanned qS axis has been removed
```

This restricts and measures existing candidate supports. It does not rebuild
a constrained neighbor graph or enumerate every new boundary path induced by
an equality constraint.

Constructing `paths` enumerates graph candidates. Resolve their conditions
before reporting the number of feasible or generic curve types:

```julia
slice_types = get_conditional_slice_types(paths)
feasible_ids = findall(t -> t.feasible, slice_types)
generic_ids = findall(t -> t.feasible && t.full_dimensional, slice_types)
# Each condition uses one common choice of all fixed parameters for the path.
get_polyhedron(paths, first(feasible_ids))
```

For a prescribed common fixed-parameter vector, check every path condition at
that same vector:

```julia
qK_symbol(paths) # [:qE,:K], in this order for the minimal binding model
fixed_log = [0.0,-1.0] # qE=1, K=0.1 throughout the input scan
matching_path_ids = filter(collect(eachindex(slice_types))) do id
    C, C0, nullity = get_C_C0_nullity(paths,id)
    condition_contains(C,C0,nullity,fixed_log;tol=1e-8)
end
```

Several closed path supports can match on a boundary. A feasible candidate
elsewhere in parameter space need not occur at this prescribed fixed vector.

For several output species, call the paths-object overload explicitly:

```julia
RO = get_RO_paths(paths, feasible_ids;
    observe_x=[:S,:C], keep_singular=true, deduplicate=false)
id = first(feasible_ids)
step_ids = get_path(paths,id;return_idx=true)
size(first(RO)) # (length(step_ids),2), columns [S,C]
show_expression_path(paths,id;log_space=false)
```

The return is a vector with one matrix per selected path. Rows are successive
regimes in that path and columns follow `observe_x`. With one scalar
`observe_x=:C`, each path instead returns a vector. The
[runnable SIMO example](examples/binding_simo.jl) also compares a finite binding
sweep with these path summaries.

A nonempty condition is a closed existence set. A lower-dimensional condition
represents a boundary degeneration. `full_dimensional` checks finite base-space
dimension; it does not by itself establish full-dimensional recession support.
Positive asymptotic measure and finite full dimension are different tests.
The closed sets can overlap and do not yet form an exact chamber decomposition.

The default `summary_RO_path` groups retained candidates without filtering by
these conditions. With `compute_R=true`, it measures each entire group
union; empty or zero-measure candidates contribute zero but can still have a
printed group label. For multiple outputs use `get_RO_paths`; the summary
currently accepts one observed species. Regular RO values are rounded to three
decimals before signature grouping, so use affine maps and
`show_expression_path` when exact exponents or coefficients matter.

`summary(paths)` and `summary_RO_path(paths; observe_x=...)` print a preview
of at most 20 rows and 10 IDs or steps per row, with the complete path or group
count. `max_rows` and `max_items` adjust the preview; `full=true` prints every
row and item. These display limits preserve the complete path collection,
reaction-order grouping, and the selected union when `compute_R=true`.

### Asymptotic path filtering

```julia
asymptotic_graph = get_SIMO_graph(binding, :qS; asymptotic=true)
asymptotic_paths = SIMOPaths(binding, :qS; asymptotic=true)
draw_graph(asymptotic_paths)
```

The graph option removes an edge when its common-interface condition, projected
into the fixed-parameter base, has deficient recession dimension. The path
constructor preserves the original scan sources/sinks, enumerates candidates
on the pruned graph, then eagerly resolves complete path conditions and keeps
only full-dimensional recession supports. A path must use one common choice
of fixed parameters throughout; independently acceptable edges are insufficient.

This policy preserves finite-width transition regimes when their entry/exit
interfaces and full path have the required support. It does not simply discard
every regime with `is_asymptotic=false`. `get_polyhedron(asymptotic_paths, id)`
still returns its finite affine condition, with offsets. Path IDs belong to
each constructed object; filtering can renumber them. The constructed graph
contains exactly the union of retained paths; temporary filtering caches are
released while their final conditions remain available.

`asymptotic=false` is the default constructor policy. In `draw_graph(paths)`,
the default follows `paths.asymptotic`; a finite-mode object draws rejected
scan interfaces dashed, and `draw_graph(paths; asymptotic=true)` hides those
edges without removing paths from the object. Its edge decision uses the
projected base, whereas ordinary regime plots use native interface geometry.

External constraints supplied later to `calc_R(paths; constraints=...)` restrict
the existing supports. The constructor does not yet accept a constraint family
or rebuild adjacency in its reduced affine hull. After imposing constraints,
inspect complete supports in the allowed base; the unconstrained filtering
policy is not an exhaustive constrained-path classifier.

### Nullity-one regimes retain directional reaction-order information

A binding dominance map has the form $\log(q,K)=M\log x+b$. When `get_nullity(rgm) == 1`, a full-dimensional log-species region maps to a codimension-one support in log-parameter space. The lost species direction is the right null direction of `M`; the support normal is its left null direction. A perturbation with a normal component can therefore cause a large species response in the lost direction. At fixed `K`, apply this statement to the corresponding fixed-`K` slice.

`get_H(rgm)` has two different meanings: for a regular regime it is the finite affine inverse; for nullity one it is the package's oriented rank-one adjugate (a leading pole coefficient), **not** an ordinary inverse or a finite reaction-order matrix. For a log-parameter direction `d`, inspect `get_H(rgm) * d`. Select the required output row; a transverse input does not make every output diverge. Tangent inputs have zero leading pole. These are asymptotic statements; the exact positive equilibrium remains smooth at finite parameters.

Keep singular states when reporting paths:

```julia
orders = get_RO_path(model, path_ids;
    change_qK=:qP1, observe_x=[:E, :P1, :C1],
    keep_singular=true, deduplicate=false)
```

For a nullity-one step, the numeric and symbolic APIs use:

| Numeric value | Symbolic marker | Interpretation along increasing input |
|---|---|---|
| `Inf` | ↑ | Positive leading pole; upward limiting transition |
| `-Inf` | ↓ | Negative leading pole; downward limiting transition |
| `NaN` | → | Zero leading pole; continuous leading output, without an assigned finite slope |

Here `NaN` is an intentional marker, **not a failed numerical solve**. The → marker does not mean reaction order zero: neighboring regular slopes can differ, and the leading singular matrix does not determine the remaining finite or weaker-scale response. Use `logder_x_qK(model; x=positive_species, input=:linear)` for a specified exact finite state. If an input is plotted decreasing, reverse the directional signs for the displayed traversal; the derivative with respect to the named input itself keeps its original convention. For a general direction, account for the direction before converting signs to arrows.

A reproducible single-binding example shows why an output-specific marker matters:

```julia
b = Bnc(N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:E, :P1, :C1], q_sym=[:qE, :qP1], K_sym=[:K1])
find_all_regimes!(b)
idx(perm) = only(i for i in get_binding_indices(b) if get_perm(b, i) == perm)
path_ids = [idx([1,3]), idx([3,3]), idx([3,2])]
get_RO_path(b, path_ids; change_qK=:qP1,
    observe_x=[:E,:P1,:C1], keep_singular=true, deduplicate=false)
# Rows: [0 1 1; -Inf Inf NaN; -1 1 0]
show_expression_path(b, path_ids, 2, [:E,:P1,:C1])
# Singular step: E ~ ↓, P1 ~ ↑, C1 ~ →.
# In this Bnc overload the third argument is the integer qK index;
# index 2 denotes qP1. The SIMOPaths overload already stores its input.
```

Thus `C1` remains continuous while its leading slope changes from 1 to 0; the divergent responses belong to free `E` and `P1`. Use the returned arrows rather than an unspecified `*`, and retain the distinction between an own-total partial derivative and a derivative along another input. Do not extrapolate this rank-one interpretation to nullity greater than one; the symbolic expression-path API currently rejects that case.

## 16. Recommended Names

Use explicit names in new code:

```julia
get_binding_regime(model, idx)
get_binding_regimes(model)
get_binding_indices(model)
get_binding_perms(model)

get_catalysis_regime(model, idx)
get_catalysis_regimes(model)

get_steady_state_regime(model, idx)
get_steady_state_regimes(model)
```

Recommended rules:

- Use `get_steady_state_regime` / `get_steady_state_regimes` for physical steady-state regimes.
- Use `get_dynamic_regime` / `get_dynamic_regimes` for the matched dynamic catalog.
- Use `get_catalysis_regime` / `get_catalysis_regimes` for catalysis regimes.
- Use `get_idx.(regimes)` for the integer IDs of a vector of regime objects.

## 17. Common Issues

### Native IJulia fails in `IOContext` while logging or displaying arrays

Check the kernel's launch options before changing package versions. A custom
kernel that omits `--color=yes` can leave its `:color` property as `nothing` on
Julia 1.12.4, causing `TypeError: non-boolean (Nothing) used in boolean context`.
This can also hide the original exception behind `SYSTEM: show(lasterr) caused an error`.

Create custom kernels with the [official IJulia installer](https://ijulia.org/stable/manual/installation/#Installing-and-customizing-kernels).
From a Julia environment that already contains IJulia:

```julia
using IJulia
IJulia.installkernel("Julia project", "--project=@.")
```

The installer preserves the standard `-i` and `--color=yes` flags. Select the new
kernel and restart it; the running kernel does not inherit configuration changes.
For this repository's notebooks, `Base.active_project()` should point to
`Examples/Project.toml`. A kernel installed with `--project=@.` selects that
environment when started in `Examples`. Check the actual active project after
changing or upgrading kernels.

### `qK2x` warns that `L * N' is nonzero`

This means the model does not satisfy the structural condition required by the
free-energy solver.  The package defaults to `:homotopy`, or redirects
`method=:free_energy` to `:homotopy`.  This is not an error.

### `qK2x` reports a failed or unconverged solve

Finite numerical methods reject nonfinite or excessive full log-coordinate
residuals. Check the input coordinate mode, positivity of linear inputs,
initial guess, and solver budget. Increase `maxiters` or choose another
numerical method when appropriate, then verify `qK2x_residual` on the returned
solution. Turning off warnings does not authorize returning an unconverged
iterate. The asymptotic `:regime` predictor remains a separate approximation.

### `draw_graph` says optional visualization packages are required

Confirm that the current environment can load:

```julia
using CairoMakie, GraphMakie, ImageFiltering
```

In notebooks, use this order:

```julia
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis
```

If the error persists, restart the Julia kernel and make sure the active
environment contains `GraphMakie`, `ImageFiltering`, and a Makie backend.

### Catalysis trajectories hit `maxiters`

For long or stiff trajectories, inspect:

```julia
traj = simulate_catalysis_trajectory(model; ...)
traj.diagnostics
```

If `successful=false` or `reached_final_time=false`, retry with a larger
`maxiters`, tighter or looser tolerances, or a stiff ODE solver passed through
`alg`.

### Singular BNC propagation warnings appear during matching

`match_regimes!` may warn about inconsistent singular inner-affine propagation.
These warnings are confined to singular BNC regimes with `nlt == 1`; they do
not change nonsingular BNC regimes.  For report scripts that later filter
`singular=false`, use:

```julia
match_regimes!(model; warn_singular_propagation=false)
dynamic_regime_diagnostics(model)
```

### `show_expression_x` fails on a singular regime

Check:

```julia
get_nullity(rgm)
is_singular(rgm)
```

For a singular regime, inspect the condition matrix. For nullity one, also use the directional reaction-order and arrow APIs documented in Section 15; an unavailable finite affine inverse does not make the transition uninformative:

```julia
get_C_C0_nullity_qK(rgm)
```

### Regime assignment is not unique

The point may lie on several closed supports. A `qK` classifier with several
surviving regular candidates raises an ambiguity error. For concrete points,
include coefficient offsets with `asymptotic_only=false`. A numerical tolerance
can handle rounding near a facet:

```julia
assign_regime_qK_index(model, logqK; input=:log, eps=1e-8)
```

It does not make physical membership unique. Use the all-closures
`condition_contains` recipe in [Section 6](#6-assigning-points-to-regimes) when
boundary memberships are part of the result.

### BNC regimes silently exclude infeasible points

By default, `get_dynamic_regimes(model)` returns feasible matched regimes only.  To inspect
everything:

```julia
get_dynamic_regimes(model; feasible=nothing)
```

## 18. Complete Small Example

```julia
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis

model = Bnc(
    N = [1 1 -1],
    L = [1 0 1; 0 1 1],
    x_sym = [:S, :E, :C],
    q_sym = [:qS, :qE],
    K_sym = [:K],
)

logqK = [0.0, -1.0, -1.0]
logx = qK2x(model, logqK; input=:log, output=:log)

idx = assign_regime_qK_index(model, logqK; input=:log, asymptotic_only=false)
rgm = get_binding_regime(model, idx)

rgm
show_condition_qK(rgm)
show_expression_x(rgm)

grh = get_regimes_graph!(model)
draw_graph(grh; chart=:qK)
```

## 19. Dominance Labels and Constrained Analysis

For a physical cell `r = get_steady_state_regime(model, id)`, let
`labels = dominance_labels(r)`. Each entry in `labels.w` identifies the
winning species for a conserved total. Entries in `labels.f_plus` and
`labels.f_minus` identify the winning flux on each
side of every active balance. Read `balance_total` for the original binding
total and `source_index` for the original input flux column, including after
flux selection. `show_condition_wKk(r; log_space=false)` displays equalities
and strict dominance inequalities in linear units. The matching queries use
closed inequalities, so both neighbors can match a point on their shared wall.

A binding regime selects a dominant species contribution to each conserved
total. A catalysis regime selects a dominant flux contribution separately for
the birth and death terms of each dynamic total:

$$
q_i=\sum_j L_{ij}x_j\simeq L_{i,\rho_i^x}x_{\rho_i^x},\qquad
\dot q_i=f_i^+-f_i^-,\qquad
f_i^\pm=\sum_j S_{ij}^\pm v_j\simeq S_{i,\rho_i^\pm}^\pm v_{\rho_i^\pm}.
$$

Here $S^+_{ij}=\max(S_{ij},0)$ and $S^-_{ij}=\max(-S_{ij},0)$.
The combined regime retains both the $x\to q$ and $v\to f^\pm$ selections.
Its conditions can be expressed in different coordinates: `:xk` uses the
kinetic map $\log v=\Pi\log x+F\log k+F_0$. Coordinate choice does not change
the selected dominant contributions. Steady-state balance is the additional
condition $f_i^+=f_i^-$.

```julia
using BindingAndCatalysis

model = Bnc(
    N=[1 1 -1], x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)
update_catalysis!(
    model;
    Γ=[2 1 -1], q_picked=[:qS], qcat=[:qS],
    Π=[1 0 0; 0 1 0; 0 0 1],
    k_sym=[:k1, :k2, :k3],
    v_sym=[:v1, :v2, :v3],
)
rgm = get_dynamic_regime(model, 1, 1)
labels = dominance_labels(rgm)
getproperty.(labels.q, :text)
getproperty.(labels.f_plus, :text)
getproperty.(labels.f_minus, :text)
labels.binding_index, labels.catalysis_index
```

Each label entry provides `target`, `source`, `source_index`, `coefficient`,
`expression`, and `text`. Expressions retain exact stoichiometric weights;
the displayed approximation can therefore be `f⁺[1] ≃ 2v1`. The accompanying
`binding_perm` and `catalysis_perm` are copies of the regime identity vectors.
Binding-only or catalysis-only regimes have empty groups and `nothing`
identities for their absent component. Graph node labels show these weighted
contributions, with the original regime number available as a separate overlay.
Labels describe a supplied regime; dominance ties can belong to several regime
closures and do not establish a unique stable state.

### Parameter coordinates

`ParameterCoordinates` names the independent logarithmic parameters and their
affine embedding $z=Fy+F_0$. For birth–death analysis, $z=\log(w,K,k)$ contains
the controls held fixed when comparing steady states. Several steady states
can share the same control vector. Binding analysis uses $z=\log(q,K)$.

```julia
original_symbols = wKk_symbol(model)
offset = zeros(length(original_symbols))
offset[findfirst(==(:k1), original_symbols)] = log10(2)
coordinates = parameter_coordinates(
    model;
    coordinates=:wKk,
    map=Dict(:k1 => :kin, :k2 => :kin),
    F0=offset,
)
constraints = parameter_constraints(
    coordinates;
    inequalities=[(:kin, :>, :k3)],
)
coordinates.reduced_symbols
```

Here $k_1=2k_{\mathrm{in}}$ and $k_2=k_{\mathrm{in}}$. The offset vector is
indexed by the original $w,K,k$ order, even though the map reduces the number
of independent parameters.

Equalities are absorbed into the affine embedding. Inequality-only constraints
retain the original parameter names and axes. Additional equalities default
to `basis=:free_variables`, which retains the nonpivot physical parameter
axes; `basis=:orthonormal` explicitly requests an orthonormal basis. A supplied
`F` must have full column rank, finite entries, and uniquely named coordinates.
It reduces or reparameterizes the existing parameter space; it cannot append
independent axes for new unspecified observable weights.
Use `coordinates=:qK` or `coordinates=:wKk` to choose the parameter system.

### A reusable analysis object

`analyze_regimes(model; coordinates=:wKk)` restricts the matched dynamic
catalog and requires an explicit `qcat` chart. For a physical steady-state
cell, use `get_polyhedron(cell; chart=:wKk)` or pass the cells to
`calc_R(model; regimes=cells, constraints=constraints)`.

```julia
analysis = analyze_regimes(model; constraints=constraints)
rr = first(get_regimes(analysis))
analysis[rr.source_index]         # original catalog number
rr.labels                        # q, f_plus, and f_minus selections
rr.state                         # source state information
rr.state.index, rr.state.nullity
rr.state.feasible, rr.state.asymptotic
rr.geometry                      # constrained closed-region geometry
rr.dominance                     # constrained strict-dominance diagnostics
analysis.coordinate_system       # :wKk
analysis.parameter_coordinates   # ParameterCoordinates object
rr.coordinate_system, rr.parameter_coordinates
```

The accessors `.coordinate_system` and `.parameter_coordinates` have these
same meanings on coordinate objects, constraints, restricted regimes, and
analyses.

The analysis owns its constraints and computed geometry. It retains the source
regimes, including singular and infeasible candidates, with their original
catalog numbers. `rr.source_nullity` describes the source steady-state map;
`rr.parameter_codim` describes the dimension lost in the constrained parameter
region. For a BNC regime, `rr.state.asymptotic` retains the original
`(binding, catalysis)` component flags. `rr.geometry.asymptotic` compares the
region's recession dimension to its intrinsic dimension.
`rr.dominance.strict_asymptotic` separately tests whether
the selected dominance inequalities grow strictly along an admissible
direction. `boundary_only` identifies nonempty closures with no strictly
dominant realization.

`analyze_regimes(cat_regime)` builds the union's candidate catalog from all BNC
regimes sharing that catalysis selection. `analyze_regimes(binding_regime)`
uses binding coordinates. These selections preserve the underlying regime
identities and weighted labels.

`analyze_regimes` also accepts the model's current `CatalysisData`, selecting its
complete matched BNC catalog. For `SIMOPaths`, call `calc_R(paths)` directly in
the projected parameter space. Inspect an individual path support with
`get_polyhedron(paths, path_id)` and `show_condition_path(paths, path_id)`;
see Section 15 for path construction.

### Regime measures and updates

`calc_R` estimates the fraction of selected regime supports in the analysis's
independent logarithmic coordinates. Its default method is Monte Carlo. With no
`box`, it uses the normalized solid angles of their recession cones:

$$
R=\frac{\omega\!\left(\operatorname{rec}(D)\cap
\bigcup_{i\in I}\operatorname{rec}(P_i)\right)}
{\omega\!\left(\operatorname{rec}(D)\right)}.
$$

Here $D$ is the external constraint domain and $P_i$ is a selected regime
closure. An overlap contributes once to the union. The coordinates receive
equal Euclidean weight, so changing their scaling can change the angle.

```julia
estimate = calc_R(analysis; samples=100_000, rng_seed=7)
estimate.R, estimate.error, estimate.status, estimate.method
estimate.diagnostics.confidence_intervals.union # fixed 95% Wilson interval
estimate.per_region

selected = get_regimes(analysis; full_dim=true, asymptotic=true)
selected_estimate = calc_R(analysis; regimes=selected)
filtered_estimate = calc_R(analysis; filter=rr -> rr.full_dim)
source_filtered = calc_R(analysis; filter=rr -> !is_singular(rr.source))
```

`get_regimes(analysis; ...)` filters the constrained geometry and returns current
`RestrictedRegime` snapshots. `regimes` selects explicit source IDs, source
regime objects, or current restricted snapshots. `filter` always receives a
restricted regime; inspect `rr.source` for properties of the original regime.
The same entry point accepts a model, a polyhedron, a collection of polyhedra,
or `SIMOPaths`. For paths, the keys in `per_region` and the IDs supplied through
`regimes` are path IDs in the projected parameter space.

A logarithmic `box=(lower, upper)` changes the default to finite affine
geometry. It measures the selected union inside the external domain and box:

$$
R=\frac{\operatorname{vol}\!\left(B\cap D\cap\bigcup_{i\in I}P_i\right)}
{\operatorname{vol}(B\cap D)}.
$$

```julia
nparameters = length(analysis.parameter_coordinates.reduced_symbols)
logbox = (fill(-4.0, nparameters), fill(4.0, nparameters))
finite = calc_R(analysis; box=logbox, samples=100_000, rng_seed=7)
finite.R, finite.error, finite.status

conic_box = calc_R(analysis; box=logbox, asymptotic=true)
```

`asymptotic=:auto` selects angular recession geometry without a box and finite
affine geometry with a box. Explicit `asymptotic=true` with a box first
homogenizes the support and external constraints, then intersects them with the
box. Finite geometry retains affine offsets, including stoichiometric weights
and the offsets introduced by `F0`.

The default `method=:monte_carlo` draws `samples=100_000` points. Without a
box, independent standard Gaussian coordinates sample directions uniformly on
the sphere. With a box, independent uniform coordinates sample its finite
volume. A shared sample stream evaluates the external domain, the selected
union, and each individual region. `samples` counts all proposed points;
`diagnostics.allowed_samples` counts the points admitted by the external domain
and therefore used in the conditional fraction. `rng_seed` makes the calculation
reproducible.

A completed sampled fraction has `status=:estimated` and
`error_kind=:sampling`. Its `error` is the larger distance from the observed
fraction to the two endpoints of its 95% Wilson interval.
The conditional fraction's fixed 95% Wilson interval is
`result.diagnostics.confidence_intervals.union`; each individual interval is
in `.per_region[id]` within the same `confidence_intervals` object. The outer
`diagnostics.confidence_level` records `0.95` once. Zero numerator hits still
produce an estimate with a positive upper confidence limit. If no sampled point
enters the external domain, `status=:denominator_unresolved` and `R=missing`.
Increase `samples` when a small allowed domain needs more accepted points.
A region whose zero measure is established geometrically instead has
`status=:exact_zero`, `error_kind=:exact`, and interval `(0.0, 0.0)`.
When the allowed domain has positive ambient measure and the numerator is
geometrically zero, this exact zero remains valid even without sampled domain hits.

```julia
estimate.diagnostics.samples
estimate.diagnostics.allowed_samples
estimate.diagnostics.confidence_level
estimate.diagnostics.confidence_intervals.union
estimate.diagnostics.confidence_intervals.per_region[estimate.region_ids[1]]

# Numerical integration is an explicit alternative for suitable small problems.
integrated = calc_R(analysis; method=:integration,
    abstol=1e-4, reltol=0.005, maxevals=10_000_000)
integrated.R, integrated.error, integrated.status, integrated.error_kind
```

`method=:integration` uses analytic angles in row-space dimension at most three,
exact rational polytope volumes for finite boxes, and Genz randomized
quasi-Monte Carlo integration in MvNormalCDF.jl for higher-dimensional cones.
Its reported error is an integration error estimate, not a confidence interval.
`method=:deterministic` requires an available deterministic calculation;
otherwise the result has `status=:method_unavailable`.
`method=:qmc` explicitly selects the Genz backend for cones, retaining exact
zero- and one-dimensional reductions. For the integration backend, finite boxes support `:integration` and
`:deterministic`; requesting `:qmc` for a box returns `:method_unavailable`.

Use `samples` to set the Monte Carlo sample count. Integration uses `abstol`,
`reltol`, and `maxevals` instead; the evaluation budget applies to the complete
request. Individual integration estimates and the union have separate precision
statuses. To concentrate the budget on one region, request
`calc_R(analysis; regimes=id, method=:integration, maxevals=...)`.

`RResult` exposes the union's `R`, `error`, `status`, and `method`, plus a
`per_region::Dict{Int,REstimate}`. Each individual estimate provides `R`,
`error`, `status`, and `error_kind`. The outer `coordinates` field retains an
owned snapshot of the original and reduced names, `F`, `F0`, and
parameterization metadata. `analysis_version` identifies the constraint version.
Monte Carlo diagnostics store the absolute numerator, denominator, and individual
probability estimates with `value`, `error`, `hits`, and `trials`, alongside
the conditional confidence intervals. Integration diagnostics store its
underlying integrals and backend statistics.

`time_limit=120` bounds the calculation between work units. For integration,
`max_cells=10_000` also limits union decomposition and guards the combinatorial
size of finite-volume vertex enumeration and triangulation. These geometry
bounds are conservative: a high-dimensional nonrectangular region may return
`status=:geometry_limit` even when its eventual triangulation would be smaller.
An integration limit gives `R=missing` and a reason in `diagnostics`.
`:integration_unresolved`, `:denominator_unresolved`, and `:precision_not_met`
identify numerical limitations. Inspect the status and the method's error
interpretation together with each reported value.
Unfinished Monte Carlo requests may retain partial estimates. Inspect
`diagnostics.stage`, `samples`, and `elapsed_seconds`; a time limit with no
admitted samples is reported as `time_limit`. Timed-out requests are not cached,
so the same call can be retried. Completed results remain reproducible snapshots.

This support measure does not count dominance labels as distinct stable
states. The multistability summaries in Section 12 report
`boundary_only_regimes`, `nonisolated_regimes`, and `unclassified_R` alongside
their count histograms. These identify geometric regions that cannot be
classified as distinct isolated steady states from the retained dominance
labels. Their default count policy uses isolated, strictly dominant regimes;
an explicit `singular=nothing` selects the regime-label count policy recorded
by `count_semantics`.

```julia
updated_constraints = parameter_constraints(
    coordinates;
    inequalities=[(:kin, :<, :k3)],
)
update_constraints!(analysis, updated_constraints)
updated = calc_R(analysis; filter=rr -> rr.full_dim)
```

`update_constraints!` recomputes the restricted geometry and clears cached
measures. A subsequent `calc_R` call computes the requested measure from the
current geometry and evaluates its filter then. Fetch fresh snapshots with
`analysis[id]` after an update; explicit source IDs remain stable. Previously
returned geometry and measure results retain their `analysis_version`.
Changing the source model definition invalidates its analysis objects; rebuild
them with `analyze_regimes`.

## 20. Fiber Geometry

General linear variation geometry is available independently of path
enumeration. Let the ambient vector be the model's logarithmic parameter
vector. A variation basis has shape `(ambient_dimension,fiber_dimension)` and
must have full column rank. `VariationSubspace` stores it; `FiberChart` adds
a quotient map and section; `FiberProblem` attaches the model and parameter
chart; `fiber_at` selects an affine fiber by a base point.

```julia
# Three ambient coordinates [logqS,logqE,logK]; vary qS and qE, hold K fixed.
chart = FiberChart(3,[1,2])
problem = FiberProblem(binding,chart;parameter_chart=:qK)
ambient_dimension(problem), fiber_dimension(problem), base_dimension(problem)
# (3,2,1)
fiber = fiber_at(problem,[-1.0]) # fixes logK=-1
fiber.offset                  # [0,0,-1], a representative of this fiber
point = fiber.offset + chart.variation.basis*[0.0,-1.0]
# [0,-1,-1], a full logqK point on the fiber

# A general linear direction, changing logqS and logqE together:
variation = VariationSubspace(reshape([1.0,1.0,0.0],3,1))
linear_problem = FiberProblem(binding,variation;parameter_chart=:qK)
```

For `FiberChart(m,indices)`, base coordinates follow the nonscanned ambient
axes in their original order. A chart made from a general basis uses an
orthonormal complement by default; its base coordinates are linear combinations,
not automatically named physical parameters. An explicit chart accepts
`FiberChart(variation,quotient_map,section)`, with
`quotient_map*basis=0` and `quotient_map*section=I`.

These objects represent general geometry. The current automated slice/path
enumeration remains the one-dimensional coordinate-aligned binding `:qK`
workflow exposed by `SIMOPaths`. Constructing a two-dimensional fiber does not
enumerate its planar regime complex; constructing a tilted direction does not
enable a general tilted-path solver.

For an existing paths object:

```julia
problem = get_fiber_problem(paths)
labels = get_slice_types(paths) # OrderedRegimePath records; .regimes is a tuple
supports = get_conditional_slice_types(paths)
```

Each `ConditionalSliceType` stores `.slice_type`, `.condition`, `.feasible`,
`.condition_dimension`, and `.full_dimensional`. The condition is a closed
existence support in the base, and can overlap other supports. It is not an
exact chamber decomposition or a chamber-adjacency graph.
Run [fiber_geometry.jl](examples/fiber_geometry.jl) for a complete geometry
example; see the [design note](fiber_chamber_design.md) for planned enumeration
extensions.
