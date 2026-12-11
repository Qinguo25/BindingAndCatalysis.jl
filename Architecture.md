# BindingAndCatalysis.jl Architecture

This document describes the implemented model, mathematical contracts, and
module boundaries. The [data-structure inventory](docs/data_structures.md)
records fields, dimensions and memory use. The [user guide](docs/user_guide.md)
describes supported workflows; the [fiber/chamber design](docs/fiber_chamber_design.md)
also covers proposed extensions.

## Model and catalogs

`Bnc` owns the binding matrices `N,L`, their species, total and equilibrium-constant
symbols, and the binding regimes and graph. Attaching catalysis adds a
`SteadyStateCatalysis` definition to that same model. The original ordering of
species and totals applies throughout. Catalytic updates invalidate dependent
caches and the revision recorded by existing analyses.

The binding catalog maps species to binding parameters `(q,K)`. The physical
steady-state catalog uses the selected reactions and parameters `(w,K,k)`.
An integer ID indexes one catalog. A regime object carries its model and ID.
Use `get_binding_regimes` or `get_steady_state_regimes` to enumerate the catalog.
`Regimes` stores binding regimes and maps immutable winner tuples to catalog
indices. The physical catalog is cached in `model.steady_state_regimes`.

### Physical catalytic definition

`SteadyStateCatalysis` stores the active columns of `Γ`, their original flux IDs,
the kinetic orders `Π`, and the rate map `F,F0`. The rows of the conservation
matrix annihilate `Γ`; combining them with the binding totals gives conserved
quantities `w=W*x`. `SteadyStateRegime` stores a winner for each conserved
total and for each side of every nonzero physical balance row. It retains
the full equations and dominance conditions even when a species map is singular.

### `BindRegime`

A binding cell stores a winner per total, the native dominance inequalities
and their image in `qK`. Its nullity determines whether a parameter point has
a unique affine species prediction. Materializing the parameter conditions also
initializes the binding regime. The forward and inverse binding maps on
extended coordinates carry the rate constants through an identity block.
See the [field and storage tables](docs/data_structures.md#1-core-model-and-regime-catalogs).

## Mathematical Layers

### Binding Layer

The binding model is

$$
q = Lx,\qquad N\log x = \log K.
$$

Each binding regime fixes the dominant species in each conservation-total row.
This gives a piecewise affine chart:

$$
\log q = P\log x + P_0
$$

and

$$
\log(q,K)=
\begin{bmatrix}P\\N\end{bmatrix}\log x+
\begin{bmatrix}P_0\\0\end{bmatrix}.
$$

Regular regimes have a direct affine expression `H, H0` for
`log(q,K) -> log x`. Singular regimes keep conditions and available directional
data instead.

The orientation of the binding affine maps is the exact sign of
`det([L; N])`. A zero determinant has direction `0` and is displayed as
`singular/undefined` rather than as either orientation.

### Catalysis and steady-state dominance

The rate law and the total dynamics are

$$
\log v = \Pi\log x + F\log k+F_0,\qquad \dot q = \Gamma v.
$$

`q_picked` identifies the input total rows when the supplied stoichiometric
matrix is compressed. `active_fluxes` selects original columns by index or
name. The full set is the default. An empty selection gives the binding-only
limit. A positive steady flux must satisfy every active balance. A one-sided
row or an incompatible joint positive support leaves the catalog empty.

Each physical cell takes the closures of its strict choices in `(log x,log k)`.
The map to parameters reads the winning conserved species terms, the binding
equations, and the original rate coordinates. A regular cell has a single
affine species solution on its parameter image. A singular cell can have
multiple species solutions and additional compatibility equations. Structural
dominance ties can preclude a strict cell even when a finite steady state exists.

### Stability of a physical dominance regime

`regime_stability(rgm; max_vertices=256)` classifies the slow dynamics on
the conserved leaf at fixed `w,K,k`. A certificate applies to positive steady
states sufficiently deep in the given dominance regime. Existence and
stability at a specified finite parameter point belong to
`finite_steady_states`. The physical query uses the original binding totals.

Let $m$ be the rank of the active stoichiometric matrix. The binding
assumptions include nonnegative conservation rows, $NL^\top=0$ and
nonsingular binding coordinates. A zero-dimensional slow leaf is stable
by convention. For a positive-dimensional leaf, select $m$ independent
original balance rows $I$. Stack the conserved-total winners $P_w$, the
binding rows $N$, and the winning kinetic-order differences $\Delta\Pi_I$.
Call this square matrix $M$. The reference matrix uses the physical
conserved rows $W$ and original totals $L_I$ in the same block order.
Both matrices must be nonsingular. Their exact determinants give the
orientation of the negative reduced Jacobian,

$$
\sigma=(-1)^m \operatorname{sign}
\frac{\det [P_w;N;\Delta\Pi_I]}{\det [W;N;L_I]}.
$$

Negative orientation gives `:unstable`. In one dimension positive
orientation gives `:stable`. In higher dimensions, solve $MU=[0;I_m]$.
In the dominance limit, each row of the normalized inverse Jacobian lies
in the convex hull of the rows $U_{j,:}$ for species with $L_{ij}>0$ in
the corresponding selected total. In two dimensions, positive orientation and strictly
negative diagonal entries for every allowed row establish stability. Strictly
positive diagonal entries establish instability under the same orientation.
For higher dimensions, a common positive diagonal $P$ with
$Q^\top P+P Q\prec0$ at every row-choice vertex $Q$ covers their convex hull.
The resulting strict diagonal Lyapunov inequality establishes Hurwitz
stability under every positive diagonal scaling. The solver proposes a witness
and exact arithmetic checks its strict inequalities. The vertex budget
limits this search. Missing prerequisites or a failed certificate yield
`:unknown`.

### Finite positive steady states

`finite_steady_states(model; w, K, k)` uses the selected physical reactions
and fixed linear parameter values. The unknowns are the species concentrations
in their original order. The physical equations are

$$
W x=w,\qquad N\log x=\log K,\qquad \Gamma v(x,k)=0 .
$$

The active flux coefficients include the model's affine rate mapping
`F * log10.(k) + F0`. Each binding equality becomes a polynomial by moving
negative powers to the other side. An independent subset of the rows of
`Γ` suffices for the finite flux balances. Each balance can be divided by
a common species monomial on the positive orthant. HomotopyContinuation.jl
tracks the total-degree paths and tests finite endpoints with interval
certificates. The solver checks candidate concentrations against every
original binding, conservation and active flux-balance equation.

Each returned candidate has physical residuals and an `isolation` field.
`:isolated` denotes a positive real zero enclosed by a uniqueness certificate
for the numerical polynomial system. `:unresolved` marks a candidate that
passed the physical residual checks but whose isolation is undetermined.
`:numerically_complete` requires all expected paths to have distinct, regular,
classified finite endpoints, or a direct exclusion of positive equilibria.
`:inconclusive` records a path budget, unresolved endpoints or possible
degeneracy. A singular root can have finite multiplicity or belong to a family.

At a regular root, the local physical Jacobian acts on independent totals
at fixed `w,K,k`. Its determinant sign and its eigenvalues refer to this
reduced dynamics, so conserved directions do not add artificial zero
eigenvalues. When the stoichiometric leaf has dimension zero, the Jacobian
is the empty matrix, its determinant is one, and stability is vacuous on
that leaf. Poor conditioning or unresolved real parts can make the
classification indeterminate. The certificate for a dominance regime is a separate query.

### Constrained regime analysis

`ParameterCoordinates` embeds independent log parameters as `z=F*y+F0`.
`ParameterConstraints` adds equality and inequality rows. The default
free-variable basis retains names and scales of the independent parameters.
An orthonormal basis is also available. Rows in a condition triple `(C,b,h)`
have the form `C*z+b=0` for the first `h` rows and `C*z+b≥0` thereafter.

`analyze_regimes` owns its constraints, selected source catalog, restricted
snapshots and numerical cache. It uses binding regions in `:qK` and physical
steady-state regions in `:wKk`. For a catalytic model the latter is the
default. Original source IDs survive restriction. `analysis[id]` resolves that
ID. `update_constraints!` builds the replacement snapshots before installing
them, increments the version, and invalidates numerical results. Updating the
model definition invalidates the analysis.

`restrict_regime` computes both the closed support and the feasibility of
strict dominance. Binding uses its joint species/parameter linear program.
Physical restriction pulls the projected cell back through the parameter map
using rational CDD geometry. The open-cell check tests the original dominance
inequalities in joint species/rate and reduced-parameter coordinates. External
inequalities remain closed. A feasible slice entirely on ties is
`boundary_only`. `source_nullity` describes the species solution, while
`parameter_codim` describes the restricted parameter support. Raw polyhedra
have no source dominance labels and therefore no strict status.

`get_regimes(analysis; stability=:stable)` filters by the physical source
certificate. Geometry and strictness filters describe each restricted snapshot.

## Public API conventions

### Return Shape

New APIs should express return shape in the function name:

```julia
filter_regimes(...)              # selected indices
filter_regimes_mask(...)         # mask
filter_regimes_with_mask(...)    # selected, mask

assign_regime(...)               # permutation
assign_regime_index(...)         # index
assign_regime_qK_index(...)      # qK input, index
assign_regime_x_index(...)       # x input, index
```

`return_idx` is a legacy compatibility keyword. New internal code should not
propagate it.

### Coordinate-Space Keywords

Numerical input/output spaces use Symbol modes:

```julia
qK2x(model, qK; input=:log, output=:linear)
x2qK(model, x; input=:linear, output=:log)
assign_regime_index(model, qK; input=:log)
```

Supported modes are:

- `:linear`
- `:log`

`input_logspace` and `output_logspace` are compatibility keywords. Core entry
points translate them immediately to `input` and `output`; internal code should
use the Symbol mode.

Symbolic and display functions continue to use `log_space::Bool`, because this
is a display toggle rather than a coordinate-space mode.

### Recalculation and Tolerances

Cache refresh uses:

```julia
recompute=false
```

Numerical tolerances follow SciML naming:

```julia
reltol
abstol
```

Do not add new `rel_tol` or `abs_tol` keywords.

The removed main-branch spellings `recalculate`, `rel_tol`, and `abs_tol`
raise an `ArgumentError` that names `recompute`, `reltol`, or `abstol` as the
replacement. They are not silently translated, including on cached or empty
fast paths.

## Caches and initialization

Binding regimes, their graph and the physical steady-state catalog are built on
demand. The model's regime lock protects catalog initialization. Binding
vertices share an inverse cache for affine seeds. Their immutable winner
tuples identify graph nodes. Physical cells use model-local IDs. Supported
changes to catalysis go through `update_catalysis!`. Direct field mutation
bypasses invalidation.

## Exact Numeric and Hyperplane Identity

`ExactLogExpr` stores a rational constant and a normalized, immutable map from
prime factors to rational coefficients. Construction removes zero terms and
copies caller-owned dictionaries into a canonical key order. Its value
equality, `isequal`, and hash therefore remain stable for the object's entire
lifetime.

`RegimeToHyperplanePool` deduplicates hyperplanes with a structured
`HyperplaneKey` containing sparse indices, rational coefficients, and the
`ExactLogExpr` intercept. The key has explicit value equality, `isequal`, and
hash semantics; independently constructed but identical hyperplanes receive
the same pool identifier.

## Regime graphs

The binding graph stores adjacency in species coordinates and available
interfaces in binding-parameter coordinates. `get_regimes_graph!(model)`
builds this graph. An edge can have a species facet even if a singular
binding map prevents a parameter-space interface. The compiled binding
classifier uses the available `:qK` interfaces.

### Physical steady-state adjacency

`steady_state_regime_graph(model)` uses the IDs of `get_steady_state_regimes(model)`.
Each native cell is the closure of its physical dominance choices in
realizable log species and flux coordinates. Computation in augmented
`(log x, log k)` coordinates enforces the rate map
$\log v=\Pi\log x+F\log k+F_0$ directly. The map to `(log x, log v)`
has the same kernel on every cell and intersection. Subtracting
$\dim\ker F$ from the augmented dimension gives the physical source
dimension. The largest nonempty cell dimension defines the top dimension.
Lower-dimensional cells retain their catalog IDs and stay isolated.

The catalog enumerates compatible winners. Weighted comparisons use the same rational
logarithms throughout the search. The common denominator of the weights
bounds the minimum positive cycle sum, providing a strict search margin
that also retains very narrow cells. A candidate is a finite open
cell if the strict inequalities admit a common positive slack,
checked by relative dimension with rational CDD. The homogeneous
asymptotic test uses the existing linear program.

Two top-dimensional cells are neighbors when their source closures share
a face of dimension one less. Several dominance labels can switch on the
same face. Exact tangent ranks screen candidate pairs. Rational CDD computes
the source intersections and wall images. Rational offsets are exact.
For other offsets, each prime logarithm uses a shared approximation at the
current `BigFloat` precision. Substitution of
$\log_{10}5=1-\log_{10}2$ preserves this identity exactly in the resulting
rational geometry. The shared wall in parameter space is the image of the
source face.
The cell map sends the winning conserved terms to `log w`, the binding
equations to `log K`, and retains the original `log k` values. On a tie,
both incident cells assign the same value to each conserved total.
Thus the projected wall remains well defined if a species map is singular
or two parameter images overlap. The reported parameter dimension includes
directions in $\ker F$. The full wall support can be projected on demand
with `steady_state_wall_image(report, i, j)`.

The wall classification records what happens to the source direction
transverse to the facet. When an incident cell projects to the same
dimension as the wall, `:collapse` identifies the affected endpoint.
Otherwise both endpoint images gain one dimension. Distinct affine hulls
give `:distinct_hulls`. Within a common hull, inward directions on the
same side of the projected wall give `:fold`, and opposite sides give
`:through`.

## Compiled Classifiers and Assignment

`src/regime_assign.jl` compiles qK hyperplane incidence data into a
`CompiledClassifier`.

Important fields:

- `regime_ids`: regime indices covered by the classifier;
- `dirs`, `bias`: hyperplane data;
- `allow_pos`, `allow_neg`: `BitVector` masks for fast candidate pruning.

Assignment flow:

1. `get_regimes_graph!(model)` builds the qK graph and hyperplane data.
2. `_build_qK_hyperplane_classifier` builds the classifier from incidence data.
3. `assign_regime_qK_index` classifies a logqK point.
4. If the classifier finds no candidate, `_assign_regime_qK_fallback_index`
   falls back to condition checking.

The compiled classifier covers nonsingular binding regimes. If no compiled
candidate and no condition passes the `record >= -eps` margin test, the current
public path silently returns the regime with the largest minimum condition
margin. This is a best-fit assignment, not proof that the point is contained in
that regime.

`assign_regime_x_index` uses x-space dominance logic. `assign_regime_qK_index`
with `x=...` first maps through `x2qK`.

`matching_steady_state_regimes(model; logwKk=z)` returns every physical
cell containing the parameter point in its closed image, including shared
boundaries and singular cells. The zero-tolerance default uses the same
rational geometry as the graph. `max_nullity` can restrict species nullity.
Use `finite_steady_states` to find the finite positive roots of the full equations.

## qK <-> x Numerical Layer

`src/qK_x_mapping.jl` provides:

- `x2qK`: direct map from x to qK;
- `qK2x`: numerical inverse map from qK to x;
- `qK2x_residual`: log-coordinate residual check;
- `x_traj_with_qK_change`: a homotopy trajectory between two complete qK
  points.

`qK2x` supports:

- `method=:homotopy`;
- `method=:free_energy`;
- `method=:newton_nullspace`;
- `method=:nlsolve`;
- `method=:regime`.

The default method is selected by `_default_method` and
`_resolve_qK2x_method`. For models where the free-energy assumptions do not
hold, `:free_energy` requests are redirected to `:homotopy`.

Solver-specific kwargs should document their forwarding target. SciML-style
kwargs should use `reltol`, `abstol`, `alg`, and `maxiters`.

The public `qK2x` entry point validates the complete log-qK residual after each
finite numerical route (`:nlsolve`, `:free_energy`, `:newton_nullspace` /
`:nullspace`, and `:homotopy`). A result must be finite and satisfy the
infinity-norm bound `max(abstol, reltol * max(1, norm(logqK, Inf)))`; otherwise
the call throws rather than returning an unconverged iterate. Newton routes
also validate the final update, and homotopy rejects unsuccessful ODE return
codes. `warn_on_maxiters` controls an additional warning only. The
`method=:regime` / `use_vtx=true` affine predictor is explicitly outside this
finite-equilibrium postcondition.

## Physical trajectories

`simulate_catalysis_trajectory` integrates the log species while preserving
binding equilibrium at fixed `K` with total derivatives `Γ*v`. Initial
conditions use either physical species `x0` or total amounts `q0` in their
original order. With supplied `K`, species inputs equilibrate at fixed
`L*x0` before integration. A scheduled `time => Δq` in `total_steps`
adds signed amounts to those pools and re-equilibrates them at the same
binding constants. Both sides of the jump are saved. The trajectory reports
physical species, totals and integrator diagnostics.

## Regime Measures and Numerical Backends

The maintained entry point is `calc_R`, returning one `RResult` rather than a
`Volume` or a vector of volumes. `src/RTypes.jl` defines:

- `REstimate`: `R`, `error`, `status`, and `error_kind`;
- `RResult`: the union estimate, `per_region` estimates keyed by source
  regime/path IDs, coordinate metadata, analysis version, numerical
  configuration, and diagnostics.

The union counts overlapping supports once. Coordinates, their scaling, and
the external constraint domain define the measure; the fraction is not an
intrinsic property of an unqualified regime label.

`src/RegimeIntegration.jl` routes analyses, models, regimes, polyhedra, and
`SIMOPaths`, validates configuration, and implements the integration backend.
Without a box, `asymptotic=:auto` homogenizes offsets and measures normalized
recession-cone solid angle in independent logarithmic coordinates. With
`box=(lower, upper)`, it measures finite affine volume. Explicit
`asymptotic=true` with a box intersects the homogenized supports with that box.
The denominator is the allowed external domain under the same convention.

`calc_R(model)` measures the physical catalog of a catalytic model. Binding
objects or `coordinates=:qK` select binding coverage. The explicit catalog
names are `:steady_state` and `:binding`. Projections that overlap count once
in the union. `per_region` retains the source IDs. A fraction applies to the
specified sampling domain and coordinate measure.

`src/RegimeMonteCarlo.jl` implements the default `method=:monte_carlo`. It
counts union membership directly using a shared deterministic sample stream,
bounded coordinate batches, and reusable membership workspaces. It stores a
bit mask for the allowed sample domain, rather than every sampled coordinate.
`samples` and `rng_seed` configure this backend; 95% Wilson intervals appear in
`diagnostics.confidence_intervals`. The reported sampling `error` is an interval
margin, not a variance.

`method=:integration` selects analytic low-dimensional cone angles, exact
rational finite-polytope volumes, or the MvNormalCDF Genz backend.
`method=:deterministic` requires an available deterministic route;
`method=:qmc` explicitly requests Genz cone integration. Integration uses
`abstol`, `reltol`, `maxevals`, and `max_cells`. Both backend families honor a
`time_limit` between work units and return structured status/diagnostics.
Integration error estimates are not confidence intervals. Consult the
[user guide](docs/user_guide.md#regime-measures-and-updates) for exact scope and
status meanings.

`RegimeAnalysis.cache` owns geometry/configuration-dependent numerical reuse;
constraint updates invalidate it. Completed results are versioned snapshots;
time-limited requests are not cached. Raw polyhedra and path calls use their
own projected supports and do not write a source regime's legacy volume field.

`Volume` remains defined in `src/volume_calc.jl`, and some model/path fields
retain historical storage for compatibility. `calc_volume`, `get_volume`,
`get_volumes`, and `R_index` in `src/old_api.jl` forward to `calc_R`, warn, and
return `RResult`. They no longer use an independent volume-estimation engine.
`src/volume_calc_impl.jl` now contains `calc_chainlength` and a shared Wilson
statistical helper; its filename does not describe the current measure router.

## Recession Geometry and Edge Policy

`src/utils/recession_geometry.jl` exports three diagnostic queries:

- `recession_geometry(poly)`: finite feasibility/dimension, ambient dimension,
  recession dimension, and `asymptotic` (recession dimension equals the
  polyhedron's own affine dimension).
- `facet_recession_geometry(poly, c, c0)`: source geometry plus the intersection
  with $c^Tz+c_0=0$. `kind=:width` retains the source recession cone;
  `:recession_boundary` cuts a proper face from it. `:empty` and `:not_facet`
  distinguish absent or non-facet intersections.
- `edge_recession_geometry(graph, from, to; chart=nothing)`: endpoint facet
  diagnostics and the actual common interface's `interface_dim`,
  `interface_recession_dim`, and `interface_full_recession`. Endpoint kinds
  can disagree, giving `kind=:mixed`.

These queries use the floating-point CDD backend and linearity detection.
Exact model coefficients do not turn them into exact-arithmetic dimension
certificates. They normalize copies rather than mutating the caller's polyhedra.

Binding graph recession diagnostics use the native species facets. Physical
graph wall dimensions and images use the rational source construction above.
SIMO also imposes a scan-specific recession condition on binding paths.

## Symbolic layer

`src/symbolics.jl` includes shared symbol accessors, condition renderers,
physical dominance labels and binding/SIMO helpers. The log/linear display
choice is controlled by `log_space`.

### Catalytic SIMO slices

`steady_state_simo` fixes all but one original log parameter and slices the
physical catalog. Each regular segment carries affine maps for every species
and active flux. Only a shared source facet on this slice can join endpoints.
A path follows uniquely connected segments through regular folds. Its
`monotone_parts` split wherever the input reverses. Unresolved contacts
retain their own diagnostics. Querying a snapshot groups identical full
states and preserves their regime, path and monotone-part memberships.
The optional plot uses one color per path across all outputs. See the
[public API index](docs/api_reference.md) for the example.

## Fiber/Chamber and SIMO Workflow

The geometric contract and planned higher-dimensional generalization are in
`docs/fiber_chamber_design.md`. This section describes only capabilities that
are currently implemented.

`src/FiberChamber.jl` owns the backend-independent geometry layer:

- `VariationSubspace`: a full-rank basis for allowed parameter variation;
- `FiberChart`: a quotient map with kernel equal to that variation subspace,
  plus a section into the ambient parameter space;
- `FiberProblem` and `AffineFiber`: the model/chart problem and a fiber chosen
  by a base-space point;
- `OrderedRegimePath` and `ConditionalSliceType`: a one-dimensional slice label
  and its closed existence condition.

This generality is currently a data-model boundary, not a generic computation
backend. The production solver does not transform arbitrary regime conditions
through a supplied `FiberChart`; it eliminates the single coordinate recorded
by `change_qK_idx` directly.
`VariationSubspace` and `FiberChart` are shallow immutable records containing
mutable matrices; their `basis`, `quotient_map`, and `section` must be treated
as frozen after validation.

Exact chamber and chamber-complex records are deliberately not part of the
current API. They will be introduced together with connected-stratum and
verified-adjacency algorithms, rather than as unpopulated placeholder types.

The production solver currently supports a coordinate-aligned
one-dimensional binding qK fiber. `SIMOPaths` remains binding-only when
catalysis is attached; it does not enumerate catalytic steady-state paths in
`:wKk`. It enumerates candidate ordered regime paths, attaches the corresponding
`FiberProblem`, and by default lazily computes their common-base existence
conditions. The default
`condition_method=:pair_memo_dag` backend is the pair-memoized DAG solver
ported from the former main implementation. It caches reusable subpath
conditions by endpoint pair and evaluates their dependency plans bottom-up.
The solver has one scheduling model: dependency layers run in order,
independent pairs within a layer may run in parallel, and a layer containing a
single heavy middle join may parallelize that join instead. Single-path and
bulk requests use the same backend, and a later uncached endpoint request
schedules another DAG plan.

Caller-supplied `rgm_paths` are normalized without mutating the input and must
follow real, correctly oriented edges of the full SIMO orientation. With `asymptotic=true`, valid supplied paths can
subsequently be filtered by the recession policy. Empty paths,
repeated or out-of-range regimes, fabricated interfaces, and cyclic path unions
raise `ArgumentError` before the condition backend runs.

`SIMOPaths(model, input; asymptotic=true)` first prunes interfaces whose
projected common-interface condition has recession dimension below the full
held-parameter base dimension. Original source/sink sets are retained during
enumeration, so removing edges cannot manufacture scan endpoints. The
constructor then eagerly computes complete candidate path conditions and retains
only those with full-dimensional recession support. Edge checks are necessary
but do not replace this final common-base test. Finite-width non-asymptotic
regimes remain when their entry/exit interfaces and complete path pass. The
resulting qK graph is the union of retained complete paths. Temporary rejected
path/subpath caches are released; final path conditions remain materialized.

`get_SIMO_graph(model, input; asymptotic=true)` performs only edge pruning.
`get_polyhedron(paths, id)` still returns the finite affine existence condition
with offsets, including for an asymptotically filtered object. Path IDs belong
to the constructed object and can change after filtering. This constructor has
no external-constraint argument; constraints passed later to `calc_R(paths)`
restrict existing supports and do not recompute the graph in a reduced base.

The SIMO DAG is not a complete orientation of the binding x graph. Edges with
no qK interface, edges skipped by the high-nullity policy, and interfaces whose
coefficient on the selected coordinate is numerically zero are absent.

For this coordinate-aligned specialization, the quotient chart selects the
unchanged qK coordinates in their original order. This is the same coordinate
order produced by eliminating `change_qK_idx`, so every stored path condition
is expressed in the base chart recorded by its `FiberProblem`.

`condition_method` accepts only `:pair_memo_dag`. The former suffix-DAG and
recursive implementations have been removed from production; tests compare
the backend against the direct edge-intersection/elimination construction.
The removed keyword `condition_solver` and old method values raise migration
errors that point to `condition_method=:pair_memo_dag`.

`SIMOPaths` caches:

- its `FiberProblem`, qK graph, source/sink nodes, candidate regime paths, and
  the `asymptotic` construction policy;
- the internal pair-condition backend and its vertex/interface/pair caches;
- an immutable tuple-key path index derived from the vector paths;
- path polyhedra and explicit path-feasibility flags;
- legacy `path_volume` storage, separate from the maintained `calc_R` route.

The exported `get_sources(paths)` and `get_sinks(paths)` accessors return
sorted copies, preserving the former one-dimensional facade contract.
`get_path(paths, index; return_idx=true)` likewise returns an index-vector
snapshot; default path results contain permutation snapshots.

Each path-feasibility entry is `nothing` until its condition is computed, then
becomes `true` or `false`. `is_feasible(paths, path)` computes the condition on
demand and returns the Boolean result.

Enumeration alone is not a feasibility result. `summary_RO_path` currently
groups the retained enumerated candidates. With the default constructor it
does not silently remove infeasible or lower-dimensional paths; an object
constructed with `asymptotic=true` has already passed the full-path filter.
`get_conditional_slice_types` resolves each support
and exposes its feasibility, dimension, and `full_dimensional` flag.

A missing tuple path in a solved pair map is represented by an empty condition
and `path_feasible=false`; it is not treated as an internal error. A nonempty
condition means that the closed path existence set is feasible. Full-dimensional
conditions have ambient finite support; lower-dimensional nonempty conditions
are boundary degeneracies. Recession dimension is a separate diagnostic.

Returned SIMO path polyhedra are borrowed mutable cache objects; bulk getters
copy the outer vector, not each `Polyhedron`. Callers must not apply mutating
Polyhedra operations to them unless they intentionally accept changing the
cache.

These path conditions are closed existence sets. They can overlap on
degenerate boundaries and are not by themselves an exact chamber
stratification. Connected chamber refinement, discriminant construction, and
planar (`k=2`) slice-complex enumeration are not implemented yet. In
particular, a future planar dual regime graph will be only a view; the labelled
cell complex and its incidence data must remain authoritative.

`src/SIMO.jl` includes the facade implementation under `src/simo/`:

- `core.jl`: `SIMOPaths`, path enumeration, graph helpers, and fiber facade;
- `polyhedra.jl`: backend routing, path conditions, and feasibility;
- `reaction_order.jl`: reaction-order summaries along paths;
- `display.jl`: printing and path formatting.

Path conditions are lazy per-object caches and are not automatically
recomputed after source-model mutation; rebuild the path object. Current path
measures use `calc_R` on those conditions.
Concurrent calls that mutate caches on the same `SIMOPaths` instance must be
serialized by the caller; one pair-DAG solve may itself use internal worker
threads. Separate instances are safe to solve concurrently when they use
different `Bnc` models, or when all shared binding qK conditions have already
been materialized and subsequent access is read-only.

`observe_x=[:x1, :x2]` selects separate species response columns. Positive
weighted sums, symbolic output weights, and output-dominance refinement are
not implemented by this selector. Regular slopes are currently converted to
`Float64` and rounded to three decimals before grouping; close exact exponents
can therefore share a displayed signature. Expression-level or exact symbolic
classification must retain the underlying affine maps.

Scalar reaction-order path deduplication is run-length based. Consecutive
`NaN` values collapse to one explicit singular-segment marker, including at
the beginning or end of a path.

## Visualization Extension

Visualization is implemented as an optional package extension:

```toml
[weakdeps]
GraphMakie = ...
ImageFiltering = ...
Makie = ...

[extensions]
BindingAndCatalysisVisualizationExt = ["GraphMakie", "ImageFiltering", "Makie"]
```

The main module defines stubs in `src/visualize.jl`. If optional visualization
packages are unavailable, these stubs throw clear errors.

The extension file is:

```text
ext/BindingAndCatalysisVisualizationExt.jl
```

It binds the already-loaded optional modules into the parent namespace without
making the parent import weak dependencies, then includes the visualization
sources into the parent module:

- `simo_plot.jl`
- `graphs.jl`
- `rop.jl`
- `poly_slices.jl`
- `regime_partition.jl`

Maintenance notes:

- Plotting-style kwargs may pass through `kwargs...` to Makie / GraphMakie.
- Package-specific mathematical semantics should use explicit keywords such as
  `chart`, `ranges`, `fixed`, and `asymptotic` for graph/path filtering.
  Classifier APIs retain their separate `asymptotic_only` keyword.
- The extension can later be split into Makie-only and GraphMakie-specific
  extensions.

## Source map

| Area | Entry files |
| --- | --- |
| Binding model and catalog | `BindingAndCatalysis.jl`, `BindingRegime.jl`, `RegimeCore.jl` |
| Physical catalytic definition, cells and projection | `steady_state_catalysis.jl`, `steady_state_regimes.jl`, `steady_state_projection.jl` |
| Catalytic SIMO slices and paths | `steady_state_simo.jl`, `steady_state_simo_topology.jl` |
| Physical adjacency and stability | `steady_state_graph.jl`, `steady_state_stability.jl` |
| Finite equilibria and trajectories | `finite_steady_states.jl`, `finite_steady_state_diagnostics.jl`, `catalysis_dynamics.jl` |
| Restrictions, analysis and coverage | `RegimeConstraints.jl`, `RegimeAnalysis.jl`, `RegimeIntegration.jl`, `RegimeMonteCarlo.jl` |
| Binding graphs and point assignment | `BindingRegimeGraph.jl`, `regime_assign.jl` |
| Fibers and binding paths | `FiberChamber.jl`, `SIMO.jl` |

Files are relative to `src/`. Public selectors, compatibility names, package
extensions and numerical backends are indexed in the user-facing documentation.

## Development Notes

See [maintenance and testing](AGENTS.md) for local and integration checks. The
optional formatter environment is in `scripts/format`. Volume tests use small
Monte Carlo batches; exploratory checks can be run separately.
