# BindingAndCatalysis.jl Architecture

This document describes the current architecture of `BindingAndCatalysis.jl`.
It is the canonical maintainer-facing architecture reference for the package.
Every architecture-changing commit must update this file in the same commit;
future designs belong in `docs/` until their code is actually present.

The [data-structure inventory](docs/data_structures.md) records type dimensions,
ownership, and optimization opportunities. The [user guide](docs/user_guide.md)
describes the supported public workflows.

## Overview

`BindingAndCatalysis.jl` analyzes biochemical systems with a fast binding
equilibrium layer and an optional slower catalysis layer. The central object is
`Bnc`.

`Bnc` stores:

- model matrices and symbols: `L`, `N`, `x_sym`, `q_sym`, `K_sym`;
- optional catalysis data attached by `update_catalysis!`;
- lazily built binding, catalysis, and Bnc-regime caches;
- cached binding and catalysis regime graphs, compiled classifiers, and
  numerical integration helpers. Bnc regime graphs are currently rebuilt on
  every request rather than stored on the model.

At a high level:

```text
Bnc model
  ├─ Binding layer: q = Lx, N log x = log K
  │   ├─ BindRegime
  │   ├─ binding RegimeGraph
  │   └─ qK <-> x numerical solvers
  ├─ Catalysis layer: log v = Π log x + log k, qdot = Γv
  │   ├─ CatalysisData
  │   ├─ CatalysisRegime
  │   └─ catalysis RegimeGraph
  ├─ Binding-Catalysis fixed-point layer
  │   ├─ SteadyStateRegime for the selected active fluxes
  │   ├─ BncRegime = BindRegime × CatalysisRegime for explicit qcat
  │   ├─ Bnc RegimeGraph
  │   └─ stability / fixed-point conditions
  ├─ Linear BNC control layer
  │   ├─ BncLinearControlModel
  │   ├─ A/B/C/D regime linearization
  │   └─ invariance / responsiveness metrics
  ├─ Constrained regime analysis layer
  │   ├─ ParameterCoordinates and ParameterConstraints
  │   ├─ RestrictedRegime and RegimeAnalysis
  │   ├─ calc_R → RResult / REstimate
  │   └─ constrained multistability diagnostics
  └─ Higher-level tools
      ├─ parameter-support measures
      ├─ symbolic rendering
      ├─ fiber/chamber geometry and SIMO path workflows
      └─ visualization extension
```

## Core Types

### `Bnc`

`Bnc` is the main binding-network model type. After `update_catalysis!`, it
also owns the catalysis data.

Responsibilities:

- Store sparse `L` and `N` matrices.
- Store `x_sym`, `q_sym`, `K_sym`, and catalysis-related symbols.
- Store the physical catalytic definition and the optional dynamical chart.
- Cache the binding catalog, the physical steady-state catalog in `BncRegimes`,
  and the binding graph. An explicit chart also caches its matched dynamic
  regimes and its catalysis graph. The matched-regime graph is built on demand.
- Cache numerical integration helpers and low-rank matrix helpers.

Some fields still use legacy names, such as `vertices_graph` and
`_vertices_Nρ_inv_dict`. Their current meaning is regime graph / regime inverse
cache, but the field names are preserved for compatibility.

### `Regimes`

`Regimes` is the collection wrapper for regime objects:

```julia
Regimes(regimes_perm_dict, regimes_data)
```

- `regimes_data` stores regime objects.
- `regimes_perm_dict` maps an immutable tuple representation of a permutation
  to its index. Public selectors still accept vector permutations, while tuple
  keys returned by the dictionary can be passed back to the same selectors.
- Public `get_*_perm`/`get_perm` accessors return vector snapshots, including
  the two vectors synthesized for `BncRegime.perm`. Mutating a returned
  identity therefore does not change the regime catalog.
- `vertices_data` and `vertices_perm_dict` remain readable as legacy property
  aliases.

### `BindRegime`

`BindRegime` represents a binding dominance regime.

Key fields:

- `perm`: dominant species for each conservation-total row.
- `idx`: index in the binding-regime collection.
- `is_asymptotic`: whether the regime is asymptotic.
- `P, P0`: dominance affine approximation from `log x` to `log q`.
- `M, M0`: affine map from `log x` to `log(q,K)`.
- `C_x, C0_x`: x-space dominance conditions.
- `H, H0`: affine map from `log(q,K)` to `log x` for regular regimes, or
  directional/fallback data for singular regimes.
- `C_qK, C0_qK`: qK-space conditions.
- `nullity`: regular, singular, or higher-codimension status.
- `volume`: legacy optional `Volume` storage; current measures use
  `calc_R` and analysis-owned caches.

### `CatalysisData` and `CatalysisRegime`

`CatalysisData` is attached to `Bnc` by `update_catalysis!`. It describes the
slow reaction layer:

$$
\log v = \Pi\log x + \log k,\qquad \dot q = \Gamma v.
$$

`CatalysisRegime` represents a flux-dominance and fixed-point-balance regime.

Key fields:

- `perm`: flux dominance permutation.
- `P, P0`: positive/negative flux balance expression.
- `C, C0`: v-space dominance conditions.
- `PΠ, CΠ`: the same data pulled back through
  `log v = Π log x + log k`.

The steady-state balance-row count is exposed as
`balance_equality_count(rgm)`. It is not a matrix-kernel nullity, so
`get_nullity` is reserved for binding and Bnc regimes.

The physical definition retains the original binding totals, selected reaction
columns and the resulting conservation matrix. With explicit `qcat`, the
binding-coordinate view uses `[qcat; w]`; the physical definition still
uses the original totals. A successful `update_catalysis!` invalidates
previously returned regimes, graphs, classifiers and `SIMOPaths`.

### `BncRegime`

`BncRegime` pairs one binding regime with one catalysis regime:

```julia
BncRegime(bind_rgm, catalysis_rgm)
```

It describes a Binding-Catalysis fixed-point regime.

Key fields:

- `bind_rgm`, `catalysis_rgm`;
- `perm = (binding_perm, catalysis_perm)`;
- `is_feasible`;
- `nlt`: Bnc-regime nullity;
- `H, H0`: regular Bnc-regime affine map from `log(w,K,k)` to `log x`;
- `C_qKk_cat, C0_qKk_cat`: qKk-space catalysis dominance consistency
  conditions; this block intentionally omits flux-balance equalities;
- `C_wKk, C0_wKk`: wKk-space fixed-point conditions;
- `H_bd`: matrix used by the D-stability classifier;
- `is_dstable`: cached D-stability state: `nothing` means not computed, `true`
  or `false` is a classified result, and `missing` means undetermined. The
  former `is_stable` property is a deprecated forwarding alias.

`BncRegime` has no stored `idx` or `perm` field. Its permutation is a computed
property, and its cache-local global index is the Cartesian position
`bind_idx + (cat_idx - 1) * n_bind`. Binding is the fastest-varying index;
filtering infeasible regimes does not renumber these positions.

`is_feasible` currently records dominance-pair feasibility under the catalysis
rate-parameter map. With an identity `F/F0` map all Cartesian pairs are marked
feasible; with a nontrivial map it means that the conditions pass the
strict-dominance zero-row guard (`C[i, :] == 0` with `C0[i] <= 1e-10` is
rejected) and that the resulting closed xk polyhedron is full-dimensional. It
is not a separate numerical test that a wKk fixed point exists at a supplied
parameter point.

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

### Catalysis Layer

The catalysis layer is

$$
\log v = \Pi\log x + \log k,\qquad \dot q = \Gamma v.
$$

`q_picked` names the input rows of `Γ` and may be omitted for a full
matrix in the original binding-total order. The selected columns of `Γ`
determine the conserved totals `w` for every chart. Every nonzero original row
supplies a balance after dominance
selection. A one-sided row rules out a positive steady state. Regimes select
a unique dominant species in each conserved total and a unique flux on each
side of each balance. Structural ties can leave the catalog empty even when
a finite positive steady state exists. `active_fluxes` selects original columns
by index or flux name, defaults to all columns, and accepts an empty selection
for the binding-only limit.

Explicit `qcat` selects independent rows of this active stoichiometric
matrix to form `S`. The chart uses the same conserved totals, fluxes and
rate-parameter order as the physical definition.
The reduced dynamics are

$$
\dot q_{cat}=Sv,\qquad \dot w=0.
$$

### Binding-Catalysis Fixed-Point Layer

`get_steady_state_regimes(model)` enumerates `SteadyStateRegime` objects for the
active physical reactions. Each cell is labelled by a dominant species in
each `w` row and the positive and negative winning flux in each active
balance. Both the labels and the ordering of `(w,K,k)` are independent of
the choice of `qcat`. The species equations can be rectangular. A regular
cell gives an affine species map on its compatible parameter domain.
Singular cells retain the projected parameter conditions.

With explicit `qcat`, `get_dynamic_regimes(model)` returns the separate
`BncRegime` catalog, pairing full binding charts with independent-row
catalysis charts. Its `qcat` dominance boundaries can split a physical cell.
Additional physical balance rows can also restrict a dynamic cell. Its IDs,
including the result of `get_dynamic_regime_index(model, bind, cat)`, index the dynamic graph, stability, linear
control and restricted-region routines. Regular dynamic cells yield
expressions for `x`, `qcat` and `v`.

`get_affine_wKk2v` composes `get_affine_wKk2xk` with
`get_affine_xk2v(get_catalysis_regime(rgm))`, reusing the existing species-map
cache rather than storing another map. If these maps return `(A,a)` and
`(Z,z)`, the flux map is `(Z*A,Z*a+z)`. With $n_x$ species, $n_k$ independent
rates, $n_v$ fluxes, and $n_p$ external `wKk` parameters, the two factors have
shapes $(n_x+n_k)\times n_p$ and $n_v\times(n_x+n_k)$; the result has shape
$n_v\times n_p$. The existing rate coordinates are selected as rows of `A`,
so composition also handles shared rates and nonzero `F0` without adding
parameter columns. This is a finite flux prediction only for regular BNC
regimes. A nullity-one species map supplies compatibility/directional data
rather than a finite solution for species or fluxes.

D-stability is classified from `H_bd` with `judge_dstable`:

$$
H^{bd}=P\Pi H_{q_{cat}}.
$$

`judge_dstable(...)` and `is_dstable(rgm)` return `true`, `false`, or `missing`.
For a `BncRegime`, `true` certifies D-stability of `H_bd`; `false` means that
`H_bd` is not D-stable. A negative result does not establish instability of the
entire regime or of every parameter point in it. `missing` means that no
certificate was obtained. Internally, `nothing` is reserved for an uncomputed
cache entry. For a pure `BindRegime`, `is_dstable` returns `true` as a
binding-only compatibility convention; this does not classify any catalysis
subsequently attached to that binding regime.

The former `is_stable(rgm)` query is a deprecated forwarding alias for
`is_dstable(rgm)`. `judge_stability!`, `stability_code`, and the `stable=` regime
filter retain their names and refer to this D-stability classification.
`stability_code(rgm)` maps `true`, `false`, and `missing` to `1`, `-1`, and `0`,
respectively. `BncControl.stable` separately reports Hurwitz stability of its
specific linear state matrix, and finite steady-state root stability labels
retain their pointwise meaning.

### Stability of a physical dominance regime

`regime_stability(rgm; max_vertices=256)` classifies the slow dynamics on
the conserved leaf at fixed `w,K,k`. A certificate applies to positive steady
states sufficiently deep in the given dominance regime. Existence and
stability at a specified finite parameter point belong to
`finite_steady_states`. The physical query uses the original binding totals
and requires no choice of `qcat`.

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
original binding, conservation and active flux-balance equation. Every
choice of `qcat` uses the same physical model.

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
classification indeterminate. The affine maps and D-stability certificates
of dominance regimes remain separate queries.

### Linear BNC Control Layer

`src/BncControl.jl` provides public control-oriented summaries built on top of a
`BncRegime`. The state is `log(q_cat)`, inputs are selected from
`wKk_symbol(rgm)`, and outputs are selected from either `x_symbol(rgm)` or
`q_cat_symbol(rgm)`.

The local model is:

$$
\delta\dot q_{cat}=A\delta q_{cat}+B\delta u,\qquad
\delta y=C\delta q_{cat}+D\delta u.
$$

The matrix names follow standard state-space control terminology:

- `A`: state/system/dynamics matrix,
- `B`: input/control matrix,
- `C`: output/observation matrix,
- `D`: direct-feedthrough/direct-transmission matrix.

The public constructor is:

```julia
linear_control_model(rgm; input=:all, output=:x, timescale=:identity)
```

`timescale=:identity` uses the regime derivative directly. A positive vector can
be supplied to row-scale `A` and `B`; physical timescales are not inferred from a
regime object alone.

The layer also exposes:

```julia
control_metrics
controllability_matrix
output_controllability_matrix
output_controllability_row
markov_coefficients
controllability_gramian
output_energy
dynamic_steady_state_gain
affine_steady_state_gain
steady_state_gain
steady_state_invariance
is_steady_state_invariant
input_drive
input_responsiveness
input_responsive
compare_input_responsiveness
```

`steady_state_invariance` has two explicit standards. `standard=:affine`
checks the exact affine steady-state map of the regime and is the appropriate
standard for Xiao-style steady-state invariance. `standard=:dynamic_dc_gain`
checks the state-space DC gain `D - C*(A \ B)`.

Input responsiveness separates generic control quantities from
project-specific biological criteria. `standard=:direct_feedthrough` uses the
`D` matrix. `standard=:direct_flux` requires explicit `positive_flux` and
optional `negative_flux` selectors and is implemented through `input_drive`;
the package does not infer circuit-specific flux signs from species names.
`standard=:output_reachability` supports `direction=:any`, `:positive`, and
`:negative`. `standard=:gramian` supports energy-like and amplitude-like
threshold semantics through `threshold_scale`.

`hbd_source(rgm)` and `get_H_bd_info(rgm)` expose whether the BNC dynamic
derivative came from exact regime derivatives or numerical binding derivatives.
This provenance is important for singular binding regimes. Note that
`get_dynamic_regimes(...; singular=false)` filters matched-regime nullity; it does not imply
that the underlying binding derivative was exact.

### Constrained Regime Analysis Layer

`src/RegimeConstraints.jl` provides analysis-time parameter constraints and
constrained multistability summaries. This layer does not mutate `Bnc` or
replace the model's regime caches. A constraint family is passed explicitly to
restriction, overlap, and sampling functions.

The constrained analysis layer separates four objects:

```julia
ParameterCoordinates
ParameterConstraints
RestrictedRegime
RegimeAnalysis
```

`ParameterCoordinates` stores the affine relation from reduced analysis coordinates
to original chart coordinates:

$$
z = F y + F_0.
$$

This is the package-level representation of biological parameter
identification such as "these degradation rates are the same reduced
parameter." It preserves the measure convention used by constrained R-index
calculations. `map`/`groups` are user-facing constructors; direct `F,F0` input is
available for advanced affine charts.

`ParameterConstraints` stores additional equality/inequality rows after the
coordinates have been chosen. By default, constraints attached to a
`ParameterCoordinates` are interpreted in the reduced coordinates. Use `symbols=:original` to write
constraints in the original chart and pull them back through `F,F0`.

`RestrictedRegime` separates weak-closure geometry from open-cell dominance
semantics. Its existing `feasible`, `dim`, and `full_dim` fields describe
$\overline R\cap S$, preserving their original meaning. The fields
`strict_feasible`, `strict_asymptotic`, and `boundary_only` describe whether the
selected open dominance cell survives the restricted chart. These fields are
`nothing` for `restrict_polyhedron`, because an arbitrary polyhedron has no
dominance-row provenance.

The older matrix constraint convention remains supported: the first `nullity`
rows are equalities and later rows are inequalities.

All flattened linear conditions use the same positional contract. For a triple
`(C, C0, nlt)`, the first `nlt` rows mean $Cz+C_0=0$ and the remaining rows
mean $Cz+C_0\geq 0$. Combining condition blocks first gathers and checks all
equalities, then places every inequality after them. Dependent compatible
equalities are reduced to an independent set; incompatible equalities produce
the canonical empty condition $0z-1\geq 0$. Empty polyhedra are ordinary
infeasible scientific results, while unexpected polyhedral-backend exceptions
propagate to the caller. A canonical empty condition is different from
`nothing`: the former is a computed empty scientific set, while the latter can
mean unmaterialized data or that a chart/interface representation is not
available for the current nullity.

`ParameterChart` is a compatibility type alias for `ParameterCoordinates`;
`parameter_chart(...)` is a deprecated forwarding constructor. Neither defines
a second coordinate implementation. The embedding has full column rank: it
identifies, fixes, or reparameterizes existing axes rather than adding
independent parameter directions.

Default coordinate selection:

- binding-only analysis uses `:qK`;
- BNC/catalysis analysis uses `:wKk`.

The public functions are:

```julia
parameter_coordinates
parameter_constraints
analyze_regimes
update_constraints!
calc_R
restrict_polyhedron
restrict_regime
restrict_regimes
stable_regime_intersections
multistability_profile
multistability_R_index
is_full_dimensional
```

Strictness is checked after the parameter-chart pullback in a joint
state--parameter system. Binding `:qK` restrictions use the state variable
`x`, the dominance rows `C_x*x + C0_x`, and the link
`get_affine_x2qK(x) = z`. BNC `:qKk` and `:wKk` restrictions use `xk` and the
original binding/catalysis dominance rows. The `:qKk` link is
`get_affine_xk2qKk(xk) = z`; the `:wKk` link equates
`get_affine_xk2wKk̃k(xk)` with `get_affine_wKk2wKk̃k(z)`. This formulation
also covers singular regimes without reconstructing provenance from projected
closure rows. Catalysis balance and fixed-point relations enter the `:wKk`
link; the established `:qKk` contract remains dominance consistency without
additional catalysis-balance equalities. User inequalities remain non-strict.

Finite strict feasibility maximizes one shared margin `delta` in `[0,1]` over
all selected dominance rows. Strict asymptotic feasibility is a separate
homogeneous problem: offsets are removed and every dominance margin must be at
least one along the same recession direction. Clarabel solves both LPs
silently; only optimal/near-optimal feasible statuses are accepted, infeasible
statuses return `false`, and unexpected solver statuses are errors.

`restrict_regimes` keeps closure-compatible defaults: its strict filters are
`nothing` unless requested. `stable_regime_intersections` excludes
boundary-only candidates by default. `multistability_profile` uses
`strict_feasible=true` in `mode=:finite_region` and
`strict_asymptotic=true` in `mode=:asymptotic_R`.

`multistability_profile` samples the constraint region first, then counts how
many D-stability-certified restricted BNC regimes contain each accepted sample.
The retained `stable_*` field names and `stable_regime_intersections` refer to
that certificate; they do not turn a negative or undetermined certificate into
a pointwise instability claim. This makes the R-index denominator explicit:
`denominator=:constraint_region`.

`multistability_profile(...; mode=:asymptotic_R)` strips offsets and samples
recession-cone membership, returning `denominator=:constraint_cone`.
`multistability_R_index` is the report-oriented wrapper that defaults to
`mode=:asymptotic_R`. It returns deterministic regime counts together with
`stable_count_histogram`, `R_exact_stable_count`,
`R_atleast_stable_count`, and `stderr_atleast_stable_count`. Its
`closure_full_dim_regimes` field is a broad diagnostic count of all feasible
full-dimensional restricted BNC closures; `full_dim_regimes` remains its
backward-compatible alias. Stable counts, pair intersections, and stable-count
R-index fields also use the mode-appropriate strict filter.

`bnc_regime_diagnostics(model)` reports on the physical steady-state catalog.
`dynamic_regime_diagnostics(model)` reports on construction of the matched
dynamic catalog, including inconsistent singular inner-affine directions and
the counts of feasible and infeasible Cartesian pairs.

### `RegimeAnalysis` ownership and lifecycle

`src/RegimeAnalysis.jl` owns a selected source catalog, a copied constraint
family, eagerly computed `RestrictedRegime` snapshots, and a numerical cache.
Original regime IDs survive restriction; `analysis[id]` selects by that source
ID, rather than by position in a filtered vector. Supported high-level
coordinate families are binding `:qK` and dynamic matched regimes in `:wKk`.
For physical steady-state cells, `calc_R(model; regimes=cells)` measures
their projected `:wKk` union and preserves their physical IDs. The lower-level
restriction API also has `:qKk` support.

`analyze_regimes` accepts a `Bnc`, binding/BNC/catalysis regime, or the
model's current `CatalysisData`. A catalysis selection expands to matching BNC
regimes. It rejects `SIMOPaths`, whose support uses the projected base space;
`calc_R(paths)` measures those supports directly.

`update_constraints!` constructs the new restricted geometry before replacing
the current constraint version, then increments `version` and clears numerical
caches. Old snapshots and `RResult` values retain their version. Analyses also
record `Bnc._definition_revision` and reject stale access after supported model
changes. This guard does not make arbitrary mutation of model fields safe.
The source model and returned cache objects should be treated as frozen.

## Public API Conventions

The maintained API favors explicit function names and clear keyword semantics.

### Regime Queries

New code should prefer full names:

```julia
get_binding_regime(model, index_or_perm)
get_binding_regimes(model; singular=nothing, asymptotic=nothing)
get_binding_indices(model; singular=nothing, asymptotic=nothing)
get_binding_perms(model; singular=nothing, asymptotic=nothing)

get_catalysis_regime(model, index_or_perm)
get_catalysis_regimes(model; asymptotic=nothing)
get_catalysis_indices(model; asymptotic=nothing)
get_catalysis_perms(model; asymptotic=nothing)

get_steady_state_regime(model, id)
get_steady_state_regimes(model; singular=nothing, stability=nothing)

get_dynamic_regime(model, id)
get_dynamic_regime(model, bind, cat)
get_dynamic_regime_index(model, bind, cat)
get_dynamic_regimes(model; feasible=true, stable=nothing)
```

`get_regime(model, ...)` is a binding-regime convenience alias.
`get_bnc_regime(model, id)` and `get_bnc_regimes(model)` remain physical
lookup and enumeration aliases. An integer ID belongs to its source catalog.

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

### Filtering and Search

Filtering APIs use tri-state filters:

```julia
singular=true/false/nothing
asymptotic=true/false/nothing
feasible=true/false/nothing
stable=true/false/nothing
```

On the physical catalog, `stability=:stable`, `:unstable` or `:unknown`
selects the matching result of `regime_stability`. Omitting this filter
skips the certificate calculation. On the dynamic catalog, `stable=true`
and `stable=false` select positive and negative `is_dstable` certificates,
respectively. Undetermined D-stability results are retained when `stable`
is `nothing`.

Assignment and search APIs use:

```julia
asymptotic_only=true/false
```

A single function should not expose both `asymptotic` and `asymptotic_only`.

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

## Caches and Initialization

The explicit cache-building entry points are:

```julia
ensure_binding_regimes!(model)
ensure_catalysis_regimes!(model)
ensure_bnc_regimes!(model)
ensure_regime_data!(rgm)
```

They define the cache boundaries behind public getters:

- `ensure_binding_regimes!` calls `find_all_regimes!`.
- `ensure_catalysis_regimes!` calls `find_catalysis_regimes!`.
- `ensure_bnc_regimes!` calls `match_regimes!` for the physical catalog.
- `get_dynamic_regimes` builds matched dynamic cells on the explicit chart.
- `ensure_regime_data!` materializes affine maps and conditions.

Maintenance rules:

- Getters may trigger lazy construction.
- Expensive recomputation should be guarded by `recompute` or explicit function
  calls.
- Regime objects cache expensive affine and condition fields.
- The binding graph lives on `Bnc`; the catalysis graph lives on
  `CatalysisData`; the Bnc graph is not cached. The binding qK classifier lives
  on its graph object.
- `Bnc._regimes_affine_lock` protects top-level binding, catalysis, and Bnc
  regime construction. Regime-level condition, stability, and legacy volume caches do
  not have a uniform object lock. Concurrent first materialization therefore
  requires the subsystem-specific contract documented below.
- During threaded affine seed analysis, each vertex publishes its resolved
  `NρCacheEntry` through a per-vertex slot. The shared Nρ dictionary is accessed
  only through locked helpers until the threaded build has completed.
- A constructed model is treated as frozen. Direct mutation of `N`, `L`,
  symbols, regime permutations, or path vectors bypasses cache invalidation;
  catalysis changes must use `update_catalysis!`.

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

## Regime Graphs

`RegimeGraph` stores adjacency between regimes. Each node is a regime; each edge
stores one or more separating hyperplanes in named coordinate charts.

Common charts:

- binding graph: `:x`, `:qK`;
- catalysis graph: `:v`, `:xk`;
- Bnc graph: `:xk`, `:qKk`, `:wKk`.

Callers use Symbol chart names rather than fixed integer slots.
Chart availability is edge-local: `(0, 0)` in an edge's chart slot means that
no valid interface representation exists in that chart. For Bnc graphs, xk is
the authoritative adjacency. A qKk interface can be absent because the
underlying binding map is singular or lacks a qK interface. For a wKk
interface, a regular endpoint is preferred. A nullity-one endpoint is used
only when the source facet is transverse to its free species direction and
the physical parameter normal is nonzero. Parallel, higher-nullity, and
zero-normal cases keep their native xk edge without a wKk hyperplane slot.
Although Bnc `neighbors` are built from xk adjacency, the generic
`get_neighbor_graph(grh)` prefers qKk for a Bnc graph and therefore omits
xk-only edges. Use `get_neighbor_graph_xk(grh)` for the complete stored Bnc
adjacency.

Parameter interfaces use ordinary affine substitution only for regular
regimes. At nullity one, `H, H0` contain oriented adjugate data: contracting
with a facet transverse to the free species direction recovers the
compatibility support, without adding the source intercept or explicit rate
term again. A facet parallel to that direction requires additional affine
elimination and may have no single-hyperplane chart representation. The
[affine-interface derivation](docs/affine_edge_projection.md) gives the
regular, singular, and adjacent-row-update formulas and separates support
from parameter-crossing orientation.

The binding and BNC branches share `_affine_facet_coefficients`: regular
contractions include the explicit parameter coefficients and intercept,
whereas nullity-one contractions keep only the adjugate compatibility data.
The BNC conversion validates transversality using `H_inner` before the
physical parameter map. It does not run general affine elimination for
parallel or higher-codimension images. A singular-only stored hyperplane is
a compatibility support, not a guarantee of an oriented parameter crossing.

Relevant files:

- `src/BindingRegimeGraph.jl`
- `src/CatalysisRegimeGraph.jl`
- `src/BncRegimeGraph.jl`
- `src/Mathcore/perm_graph_core.jl`

`get_regimes_graph!(model)` always returns the fulfilled binding graph with its
available x- and qK-space interface data. `get_edge(graph, from, to)` reads the
same graph. Neither API has a `full` mode; supplying the retired keyword raises
a migration error that tells the caller to remove it.

`get_catalysis_regimes_graph!` caches the catalysis graph on `CatalysisData`.
`dynamic_regime_graph(model)` builds the explicit chart's matched-regime graph
on each call. Node IDs are resolved by `get_dynamic_regime(model, id)`. With a nontrivial catalysis `F/F0` map, it builds feasible xk
polyhedra and tests all candidate node pairs for codimension-one intersection,
so that branch contains an explicit quadratic pair loop.
CDD supplies the discovered interface geometry. Before chart conversion,
the graph matches that plane to an original source `xk` inequality when
possible and restores its rational coefficients and original `ExactLogExpr`
offset. This preserves exact log-term cancellations instead of carrying a
rationalized floating-point intercept into the affine map. Unmatched
interfaces retain the numerical plane; discovery itself remains numerical.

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

The catalog enumerates compatible winners. For weighted comparisons, the
initial search uses a zero margin cutoff. A candidate is a finite open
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
cell containing the parameter point in its closed image.
`matching_dynamic_regimes(model; logwKk=z)` returns every feasible matched
cell whose projected conditions accept the point. Both return regime objects
in catalog order, including boundary and singular matches by default. The
physical check uses rational geometry at zero tolerance. The dynamic check
uses floating-point conditions with an absolute tolerance of `1e-8`.
The optional `max_nullity` limits the nullity of the species equations for
physical cells and the number of parameter equalities for dynamic cells.
`assign_bnc_regime_wKk` and `assign_dynamic_regime_wKk` retain the
first-match integer convention, including zero for no match, with
`max_nullity=0` and `tol=1e-8` by default.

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

## Catalysis Dynamics Layer

`src/catalysis_dynamics.jl` owns simulation code that depends on the catalysis
layer:

- `catalysis_logx`: full x-space catalysis ODE in log coordinates;
- `qcat_traj_cat`: lower-level reduced qcat ODE returning `(t, states)`;
- `trajectory_matrix`: conversion from saved state vectors to a plotting matrix;
- `simulate_catalysis_trajectory`: physical trajectories from `x0` or `q0`,
  and reduced trajectories from explicit-chart `logqcat0` or `qcat0`;
- `simulate_adaptation`: adaptation-circuit convenience wrapper built on top of
  `simulate_catalysis_trajectory`.

The physical trajectory integrates in log-species coordinates with the original
total derivatives `Γ*v` and fixed binding constants. `physical_binding(model)`
provides the original binding coordinates. An explicit chart lends its physical
binding view for queries and solves. Catalytic definition changes go through
the owning model's `update_catalysis!`. Linear species `x0`
supply `q0=L*x0`; when `K` is specified, these pools equilibrate before
integration. Linear `q0` is interpreted in the original binding-total
order. A scheduled `time => Δq` in `total_steps` adds a signed amount to
those pools. At that time the solver re-equilibrates at the same `K` and
saves both sides of the jump. Returned `q` and `x` are physical totals and
species in their original orders for every choice of `qcat`.

The reduced-coordinate entry accepts combined `logwKk`/`wKk` or split
`w`, `K`, and independent `k`. Parameter sources may vary with time.

`simulate_catalysis_trajectory(...).diagnostics` records the solver `retcode`,
whether the integration was successful, whether it reached the requested final
time, and the `maxiters` value used for the solve. This keeps SciML warnings
visible while giving report scripts a structured way to audit them. A failed
inner `qK -> x` binding solve always terminates the integration; it is never
replaced by a zero derivative or reported as a successful plateau.

`simulate_adaptation(...).diagnostics` forwards these same underlying trajectory
diagnostics. Its separately reconstructed species observations may contain
`NaN` when a postprocessing binding solve fails; the ODE success flag does not
certify every value in `logobserve`.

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

`calc_R(model)` measures the physical catalog on every catalytic model,
including one with a dynamic `qcat` chart. It integrates the union of the
selected `(log w, log K, log k)` projections and returns estimates keyed by
the physical IDs. When both catalytic catalogs exist, an integer selection
requires `catalog=:steady_state` or `catalog=:dynamic`. Regime objects
identify their catalog directly. Binding objects select binding coverage in
`:qK`. Use `catalog=:dynamic` to select matched pairs by a binding
component, or `coordinates=:qK` to use binding IDs on a catalytic model.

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

Graph queries use native dominance geometry: binding `:x`, catalysis `:v`
(or explicitly `:xk`), and BNC `:xk`, before catalytic steady-state balance.
Projected parameter charts are excluded from this query because singular maps
can change facet dimensions. A generic polyhedron graph does not retain its
source polyhedra and cannot answer the graph query; use the polyhedron helpers
with the original inputs.

`src/utils/recession_graph.jl` derives temporary edge-style dictionaries and
short-lived source-polyhedron reuse. It retains no extra model-level geometry
cache. Model-backed graph views with `asymptotic=true` exclude interfaces whose
recession dimension is below their own finite interface dimension. Ordinary
regime plots draw those interfaces dashed and the rest solid. `edge_linestyle`
can override presentation. The decision uses `interface_full_recession`, not
`kind` alone: a recession boundary of a full-dimensional cone can still be
full-dimensional in its own facet. Generic polyhedron graphs default to solid
edges and reject source-based asymptotic filtering. Custom shortcut edges
without stored native facets likewise default to solid and are rejected by
`asymptotic=true`. Vector edge labels/styles follow the original graph edge
order; filtering preserves their edge identity.

SIMO uses the stronger, scan-specific condition described below. These policies
must remain separate from `is_asymptotic(regime)` and from `calc_R`'s choice of
finite or recession measure. The geometric reasoning and finite-width strip
example are in [the fiber design](docs/fiber_chamber_design.md#recession-facets-and-asymptotic-path-pruning).

## Symbolic Layer

`src/symbolics.jl` includes the symbolic implementation:

- `symbolic_symbols.jl`: symbol accessors;
- `symbolic_renderers.jl`: expression and condition rendering;
- `symbolic_api.jl`: public symbolic functions;
- `symbolic_paths.jl`: SIMO path symbolic helpers.

Common public APIs:

```julia
show_condition_x(...)
show_condition_qK(...)
show_condition_xk(...)
show_condition_qKk(...)
show_condition_wKk(...)
show_expression_x(...)
show_expression_qK(...)
show_expression_qcat(...)
show_catalysis_dynamics(...)
```

Symbolic rendering uses `log_space::Bool` for display mode.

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

## Source Loading Order

`src/BindingAndCatalysis.jl` is the module entry point. Its load order is:

1. Dependencies and exact numeric types.
2. `volume_calc.jl`, `RTypes.jl`, and shared core types.
3. `Bnc`, `CatalysisData`, `BindRegime`, and `Regimes` struct definitions.
4. `steady_state_catalysis.jl` and `initialize.jl`.
5. Mathcore files:
   - `find_matrix_vertex.jl`
   - `d_stable.jl`
   - `perm_graph_core.jl`
   - `matrix_inverse.jl`
   - `graph_propagate.jl`
6. Numerical and assignment layers:
   - `helperfunctions.jl`
   - `qK_x_mapping.jl`
   - `catalysis_dynamics.jl`
   - `regime_assign.jl`
   - `volume_calc_impl.jl`
   - `numeric.jl`
7. Regime APIs:
   - `RegimeCore.jl`
   - `BindingRegime.jl`
   - `CatalysisRegime.jl`
   - `BncRegime.jl`
8. Linear BNC control API:
   - `BncControl.jl`
9. Graph APIs:
   - `BindingRegimeGraph.jl`
   - `CatalysisRegimeGraph.jl`
   - `BncRegimeGraph.jl`
   - `utils/recession_geometry.jl`
   - `utils/recession_graph.jl`
10. High-level APIs:
   - `FiberChamber.jl`
   - `SIMO.jl`
   - `symbolics.jl`
   - `RegimeConstraints.jl`
   - `steady_state_regimes.jl`
   - `steady_state_stability.jl`
   - `steady_state_projection.jl` and `steady_state_graph.jl`
   - `finite_steady_state_diagnostics.jl`
   - `finite_steady_states.jl`
   - `RegimeAnalysis.jl`
   - `RegimeIntegration.jl`
   - `RegimeMonteCarlo.jl`
   - `visualize.jl`
   - `old_api.jl`

New files should be added to the layer they belong to. Avoid introducing early
files that depend on methods loaded later.

## File Map

### Core Model and Regimes

- `src/BindingAndCatalysis.jl`: module entry, core type definitions, include
  order.
- `src/initialize.jl`: model construction, catalysis attachment, cache helpers.
- `src/RegimeCore.jl`: shared network accessors, regime getters, filters,
  affine maps, condition accessors.
- `src/BindingRegime.jl`: binding regime construction, summary, neighbors,
  legacy volume storage.
- `src/CatalysisRegime.jl`: catalysis regime construction and conditions.
- `src/BncRegime.jl`: Bnc regime matching, fixed-point conditions, stability.
- `src/steady_state_catalysis.jl`: active fluxes and their conserved totals.
- `src/steady_state_regimes.jl`: joint dominance choices, species maps, and
  parameter conditions for physical steady-state regimes.
- `src/steady_state_stability.jl` classifies physical dominance regimes using
  exact determinant signs and verified inverse-Jacobian bounds.
- `src/BncControl.jl`: BNC linear control models, control metrics,
  steady-state invariance, input responsiveness, and H_bd provenance helpers.

### Mathcore

- `src/Mathcore/find_matrix_vertex.jl`: regime enumeration.
- `src/Mathcore/d_stable.jl`: d-stability classification.
- `src/Mathcore/perm_graph_core.jl`: permutation graph primitives.
- `src/Mathcore/matrix_inverse.jl`: exact / sparse affine inverse helpers.
- `src/Mathcore/graph_propagate.jl`: graph propagation of affine data.

Sparse factorizations are invoked explicitly inside `matrix_inverse.jl`. The
package does not extend Base's sparse `\`, `/`, or `inv` methods globally.

### Numerical and Assignment

- `src/qK_x_mapping.jl`: qK/x maps and homotopy trajectories.
- `src/catalysis_dynamics.jl`: full and reduced catalysis ODE simulations.
- `src/finite_steady_states.jl` constructs and solves the fixed-parameter
  polynomial system and reports root isolation and path coverage.
- `src/finite_steady_state_diagnostics.jl` checks the original physical
  residuals and evaluates the Jacobian on the conserved leaf.
- `src/regime_assign.jl`: compiled classifiers and assignment.
- `src/numeric.jl`: qK/x Jacobian numerical helpers.
- `src/volume_calc.jl`: `Volume` type.
- `src/volume_calc_impl.jl`: chain-length diagnostics and shared Wilson helper.
- `src/RTypes.jl`: `REstimate` and `RResult` value types.
- `src/RegimeAnalysis.jl`: owned restrictions, source revision checks,
  constraint updates, and versioned cache lifetime.
- `src/RegimeIntegration.jl`: `calc_R` routing, integration, and measure geometry.
- `src/RegimeMonteCarlo.jl`: batched direct-membership Monte Carlo for `calc_R`.
- `src/RegimeConstraints.jl`: analysis-time parameter constraints, restricted
  regime diagnostics, stable regime intersections, and constrained
  multistability/R-index sampling.

### Graphs, Symbolics, and Workflows

- `src/*RegimeGraph.jl`: binding, catalysis, and Bnc graph construction.
- `src/steady_state_graph.jl` builds physical source adjacency and retains the
  common wall geometry. `src/steady_state_projection.jl` projects tangent
  spaces and classifies how branches meet in parameter coordinates.
- `src/utils/recession_geometry.jl`: polyhedron/facet/native-edge diagnostics.
- `src/utils/recession_graph.jl`: temporary recession edge policy for graph views.
- `src/FiberChamber.jl` and `src/fiber/core.jl`: variation subspaces, quotient
  charts, fibers, and conditional slice records.
- `src/fiber/axis1d_pair_memo.jl`: coordinate-aligned one-dimensional problem,
  projection caches, and path/pair keys.
- `src/fiber/axis1d_pair_dag.jl`: pair dependency planning, bottom-up DAG
  evaluation, one layered parallel scheduler, and compact profiling.
- `src/SIMO.jl` and `src/simo/*`: SIMO paths and path polyhedra.
- `src/symbolics.jl` and `src/symbolic/*`: symbolic API and rendering.
- `src/visualize.jl`, `src/visualization/*`,
  `ext/BindingAndCatalysisVisualizationExt.jl`: optional visualization.
- `src/old_api.jl`: compatibility aliases and deprecation wrappers.

## Legacy and Compatibility

`old_api.jl` keeps older terminology and aliases:

- vertex terminology -> regime terminology;
- legacy `get_mixed_regime` and `get_mixed_regimes` aliases -> explicit dynamic catalog;
- SISO -> SIMO;
- `ParameterChart` / `parameter_chart` -> `ParameterCoordinates` /
  `parameter_coordinates`;
- volume/R-index entry points -> `calc_R` and `RResult`;
- qssKk -> wKk;
- `get_regime` / `get_regimes` binding convenience aliases.

Compatibility policy:

- SISO aliases are kept for notebook/report compatibility, but new code should
  use SIMO names.
- `is_stable(rgm)` and the `BncRegime.is_stable` property are deprecated
  forwarding aliases; maintained code uses `is_dstable(rgm)` and
  `BncRegime.is_dstable` for the D-stability certificate.
- Main-branch keyword spellings are not compatibility aliases:
  `condition_solver`, `recalculate`, `rel_tol`, `abs_tol`, and stability's
  `return_code` fail with a migration message. Maintained code uses
  `condition_method`, `recompute`, `reltol`, `abstol`, and the separate
  `stability_code(...)` function.
- The retired graph keyword `full` also fails with a migration message; callers
  simply omit it because the maintained graph has one fulfillment state.
- Other old aliases may call maintained APIs and issue deprecation warnings
  through the 1.x maintenance window.
- New internal code should use maintained names, not legacy aliases.
- Avoid adding new APIs whose primary style depends on `return_idx`,
  `return_code`, `return_mask`, `input_logspace`, or `output_logspace`.

## Development Notes

- Formatter configuration lives in `.JuliaFormatter.toml`; the formatter
  environment is under `scripts/format`.
- Tests are split by subsystem under `test/`.
- Volume tests use smaller Monte Carlo batches for speed; heavy exploratory
  checks should be behind explicit environment switches.
- Visualization requires optional dependencies and is not loaded by plain
  `using BindingAndCatalysis`.
- `noback/` contains working notes and architecture feedback. Most of the folder
  is ignored unless files are explicitly tracked or force-added.
