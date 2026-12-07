# Data structures, ownership, and memory

This is the maintainer inventory of the package's own types in `src/` and
`ext/`. It complements the [architecture](../Architecture.md) and
[user guide](user_guide.md). It covers small internal records as well as public
types; dependency types such as `Polyhedron`, `SimpleDiGraph`, `ODESolution`,
and Makie plot objects are not redefined here.

The optimization policy is to preserve straightforward mathematics, explicit
coordinate dimensions, and understandable ownership. A complicated alternative
needs measured benefit on a representative workload; component speedups below
apply only to the workloads actually measured. Removing redundant storage or
an unnecessary copy can still be worthwhile when the resulting code is simpler.

## Dimensions and storage conventions

| Name | Meaning |
| --- | --- |
| `n`, `r`, `d` | Species, independent binding reactions, and binding totals; `n = r + d`. |
| `n_v`, `r_v`, `n_k`, `d_w` | Catalytic fluxes, independent catalytic state directions, independent rate constants, and reduced conserved totals; `d = r_v + d_w`. |
| `m` | Ambient dimension of the coordinate space under discussion. Binding `qK` has `m = n`; BNC `wKk` has `m = d_w + r + n_k`. |
| `u`, `b` | Fiber and base dimensions; `b = m - u`. |
| `V`, `E`, `H` | Number of graph vertices, directed adjacency records, and unique hyperplanes. |
| `B`, `C` | Numbers of binding and catalysis regimes. The matched catalog contains `B*C` objects. |
| `P`, `S` | Number of returned paths and total number of vertex IDs in those paths. |

All concentration totals retain the `q` prefix. Dimension symbols above describe
storage and do not rename model coordinates.

Matrices in exact binding geometry generally have integer or rational
coefficients and `ExactLogExpr` offsets. The CDD polyhedral backend and constrained
analysis use `Float64`. `nothing` on a cache field means uncomputed or unavailable
according to that field's API; it does not mean an empty feasible region.

An immutable `struct` can contain mutable arrays and dictionaries. Immutability
of the outer record is not a promise that changing one of its arrays is safe.
Unless an accessor explicitly returns a copy, treat returned geometry and model
arrays as read-only. Direct array mutation bypasses model revision checks and
cache invalidation.

The ownership graph deliberately contains parent references:

```text
Bnc → catalogs/graphs/numerical template
 ↓             ↑
CatalysisData   regime.network

RegimeAnalysis → source model + owned constraints + restricted snapshots + cache
SIMOPaths      → source model + raw paths + condition backend
```

Keeping one source regime, restricted snapshot, or control model can therefore
keep its whole parent model and caches reachable. Julia's garbage collector can
collect unreachable cycles; the issue is a live reference, not a leak caused by
cycles themselves. Release obsolete analysis/path/model references when a task
is finished. Do not `deepcopy` a regime merely to extract an ID or a small
response matrix: copy the specific result array and its coordinate metadata.

The model constructors use `sparse` on supplied matrices without an explicit
detaching `copy` at every input boundary. Treat input sparse arrays as belonging
to the model once passed in, or pass an explicit copy if the caller will later
modify its own matrix.

## 1. Core model and regime catalog: seven types

Definitions are in [`BindingAndCatalysis.jl`](../src/BindingAndCatalysis.jl).

### `Bnc{T}` — mutable model and model-level caches

| Fields | Dimensions and ownership |
| --- | --- |
| `N`, `L` | Sparse integer matrices, `r × n` and `d × n`. These define the model. |
| `r`, `n`, `d`; `direction` | Dimension metadata and exact determinant-sign result. |
| `x_sym`, `q_sym`, `K_sym` | Symbol vectors of lengths `n`, `d`, `r`. |
| `catalysis` | Reference to attached `CatalysisData`, or `nothing`. |
| `BindRegimes`, `BncRegimes` | Model-owned catalogs, built on demand. |
| `vertices_graph`, `_vertices_Nρ_inv_dict` | Binding graph and affine seed-factorization cache. The field names are historical. |
| `_regimes_affine_ready`, `_regimes_affine_lock`, `_integration_helper_lock` | Readiness and synchronization of expensive shared caches. |
| `_diagnostics`, `_definition_revision` | Diagnostics and revision used to reject stale `RegimeAnalysis` objects. |
| `IntegrationHelper`, `_L_helper` | Lazy numerical helper and prebuilt dominance helper. |

`catalysis`, `BncRegimes`, `vertices_graph`, and `_vertices_Nρ_inv_dict` are
declared `Union{Any, Nothing}`, which is equivalent to `Any`. Several definitions
occur before the concrete cache types are loaded. These fields mark dispatch
boundaries; they do not duplicate the referenced matrices. Narrowing them would
require adjusting type/include order or introducing an interface. Do that only
when it improves clarity or profiling identifies a hot dispatch site.

### `CatalysisData` — reduced dynamic chart and its caches

| Fields | Dimensions and ownership |
| --- | --- |
| `bn` | Reference to the parent model. |
| `physical`, `matched_regimes` | Shared original stoichiometry and conservation data, and the optional cache of matched dynamic regimes. |
| `Γ`, `Π` | Sparse integer change matrix and monomial exponents; `Γ` has `n_v` columns and `Π` is `n_v × n`. |
| `F`, `F0` | Sparse rational affine rate map, `n_v × n_k`, and `n_v` exact offsets: `log k_old = F log k + F0`. |
| `S`, `L_Γ` | Independent catalytic change rows, `r_v × n_v`, and the integer left-nullspace basis used to repair conserved totals. |
| `r_v`, `n_v`, `n_k`, `d_w`, `a_w` | Dimension/split metadata; `a_w` separates the dependent and former parameter parts of the conserved block. |
| `k_sym`, `v_sym` | Independent-rate and flux symbols, lengths `n_k`, `n_v`. |
| `_S_sparse`, `_Π_sparse` | `Float64` sparse copies of `S` and `Π` for numerical kernels. |
| `S_pos_neg`, `_S_helper` | Stacked positive/negative change rows, `2r_v × n_v`, and its dominance helper. |
| `CatalysisRegimes`, `vertices_graph` | Owned catalysis catalog and lazily built catalytic graph. |

Integer/exact and floating copies here serve different algorithms. Removing one
globally would introduce repeated conversions or change exact geometry. The
reduced chart uses `[qcat; w]` as its binding totals. `physical_binding(model)`
exposes the original coordinates.

### `Regimes{T,R,A}` — immutable catalog wrapper

`regimes_perm_dict` maps immutable dominance tuples to catalog IDs;
`regimes_data::A` stores the corresponding regime objects. The wrapper owns the
lookup table and references the array supplied to it. It does not copy every
regime. `vertices_perm_dict` and `vertices_data` are compatibility properties.

### `BindRegime{F,T}` — mutable binding cell and affine caches

| Fields | Dimensions and ownership |
| --- | --- |
| `network`, `perm`, `idx`, `is_asymptotic` | Parent reference; one selected species per total row (`length(perm)=d`); catalog ID; source dominance classification. |
| `P`, `P0` | Dominant `log x → log q` map, `d × n`, and `d` offsets. |
| `M`, `M0` | Stacked binding map `[P; N]`, `n × n`, and `n` offsets. |
| `C_x`, `C0_x` | Native dominance inequalities, one row per comparison. |
| `nullity` | Rank deficiency used by the regular/singular mapping algorithms. |
| `H`, `H0` | `qK → x` affine map, `n × n`, and `n` offsets. Singular representations have different interpretation; use accessors. |
| `C_qK`, `C0_qK` | Projected conditions; the first `nullity` rows are equalities. |
| `volume` | Historical `Volume` slot; current `calc_R` does not use it. |

Binding enumeration prefills `H/H0` through graph propagation. Basic
`P/M/C_x` data and projected `qK` conditions are materialized by their getters
when needed. `P` and `M` repeat the selected rows, while `M` also repeats `N`
across regimes. Keeping both makes the present formulas direct; replacing all
matrices with implicit operators would make sparse elimination and inspection
harder. Consider changing this only if retained matrix payload dominates a
real workload.

### `CatalysisRegime{F}` — mutable flux-dominance cell

| Fields | Dimensions and ownership |
| --- | --- |
| `network`, `perm`, `idx`, `is_asymptotic` | Parent catalytic-network reference; dominant positive/negative flux choices; ID; source asymptotic flag. |
| `P_pos_neg`, `P0_pos_neg` | Stacked production/consumption dominant-flux map, `2r_v × n_v`, and offsets. |
| `P`, `P0` | Positive-minus-negative balance map, `r_v × n_v`, and offsets. |
| `C`, `C0` | Dominance inequalities in flux coordinates. |
| `CΠ`, `PΠ` | Products with `Π`, giving native state-space conditions and balance exponents; each has `n` columns. |

These arrays are cached on the regime and shared by every `BncRegime` that uses
it. A matched regime holds references rather than copying the full binding and
catalysis objects.

### Physical steady-state and dynamic matched cells

`get_steady_state_regimes(model)` returns `SteadyStateRegime` cells. Their `w_perm`,
`flux_pos`, and `flux_neg` select contributions to conserved totals and flux
balances. With an explicit reduced chart, `get_dynamic_regimes(model)` returns
the matched `BncRegime` cells described below. A graph of matched regimes
uses IDs from the dynamic catalog.

### `BncRegime` — mutable matched steady-state cell

| Fields | Dimensions and ownership |
| --- | --- |
| `bind_rgm`, `catalysis_rgm` | Shared source-regime references. |
| `H_bd` | Floating catalytic state derivative block, `r_v × r_v`. |
| `is_dstable`, `is_feasible` | D-stability certificate cache and feasibility under the current catalytic rate map. `nothing` is uncomputed; `missing` is undetermined for the certificate. |
| `H_inner`, `H0_inner`, `nlt` | Inner steady-state affine data and its rank deficiency; the unreduced inner input has dimension `n`. |
| `H`, `H0` | Species response map in `wKk`, `n × (d_w+r+n_k)`, and `n` offsets when available. |
| `C_qKk_cat`, `C0_qKk_cat`, `nlt_qKk_cat` | Catalytic consistency in the `n+n_k` dimensional `qKk` chart. |
| `C_wKk`, `C0_wKk`, `nlt_wKk` | Reduced consistency conditions in `wKk`. |
| `volume` | Historical `Volume` slot. |

Matching currently allocates the full `B*C` product and initializes its
steady-state information. Filtering feasible or D-stable regimes afterwards
does not save this allocation. A lazy matched catalog could help models with a
large infeasible product, but it would change catalog indexing, graph propagation,
and cache semantics. Measure the product and rejected fraction before taking on
that redesign. `is_dstable=false` is not a claim that every physical parameter
point in the regime is unstable.

### `IntegrationHelper` — mutable model-level numerical template

`_anchor_log_x` and `_anchor_log_qK` each have length `n`. `_LN_sparse` is the
floating sparse `[L;N]` template and `_LN_lu` its optional UMFPACK factorization.
The seven integer arrays `_LN_top_idx`, `_LN_top_rows`, `_LN_top_cols`,
`_LN_bottom_idx`, `_LN_bottom_rows`, `_LN_bottom_cols`, `_LN_top_diag_idx` index
its existing nonzeros. This helper is lazily built once per model. ODE solves
make their own mutable matrix/factorization copies; the template is not a shared
in-place solve workspace.

## 2. Native facets, graphs, and classification: eight types

Definitions: [`HyperPlanes.jl`](../src/utils/HyperPlanes.jl),
[`perm_graph_core.jl`](../src/Mathcore/perm_graph_core.jl),
[`regime_assign.jl`](../src/regime_assign.jl).

| Type | Fields and role | Ownership / scaling |
| --- | --- | --- |
| `Hyperplane_perm{Tv,To}` | `u`, `v`, `num`, `den`, `c0`; canonical two-species comparison with a reduced coefficient ratio. | Small immutable record in the native dominance helper. |
| `RegimeHyperplane` | `change_dir_qK::SparseVector{Rational{Int}}`, `intersect_qK::ExactLogExpr`. | Sparse normal of length equal to its pool dimension. The historical field names also occur in pools for other charts. |
| `HyperplaneKey{C}` | `nzind`, `nzval`, `c0`; immutable tuples used for exact facet deduplication. | Copies the sparse index/value sequence into a hashable key; it is not a second dense normal. |
| `FacetIncidence` | `M`, `MT`; sparse `Int8` signed incidence, `V × H` and `H × V`. | Currently stores two CSC representations of the same incidences. |
| `RegimeToHyperplanePool` | `dim`, `hyperplanes`, `hp_to_poly`, `hp_dict`. | Owns a deduplicated facet pool, incidence, and key-to-ID dictionary. |
| `RegimeEdge` | `to`, `i`, `idx_sign`; destination, changed dominance row, and a growable vector of `(facet ID, orientation)` per coordinate space. | Mutable directed adjacency record. Both directions of an undirected neighbor pair have their own records; facet normals are shared through the pool. |
| `RegimeGraph{Tv}` | `bn`, `neighbors`, `edge_pos`, `hp_data`, `space_idx`, `qK_classifier_full`. | Owns adjacency, per-vertex destination lookup dictionaries, chart-specific facet helpers, and an optional classifier. Holds a parent reference. |
| `CompiledClassifier` | `regime_ids`, `dirs`, `bias`, `allow_pos`, `allow_neg`. | Sparse numerical normals and two bit masks of length `V` for each of `H` facets. |

The classifier's mask payload is approximately $HV/4$ bytes, before array
headers, sparse normals, and indexing metadata. A classifier can therefore
outgrow the sparse graph even though it uses `BitVector`. It is built on demand.
`_restrict_classifier` shares `dirs` and `bias` and creates smaller masks for the
selected IDs. A sparse-incidence classifier would trade storage for more work
per query; it is an option to benchmark for very sparse `H × V` incidence, not a
universal replacement.

`FacetIncidence.MT` currently has constructors but no reader in `src/` or `ext/`.
`compile_classifier` reads `M`. Removing `MT`, or keeping its property as a
transpose view, is a small potential storage simplification. Check downstream
field access and the intended type contract first. The same argument does not
justify deleting `edge_pos`: it is actively used to find reverse edges during
graph propagation.

The graph's heterogeneous `hp_data` intentionally holds different native and
reduced facet representations. A typed catalog for every possible chart would
add complexity. Keep the chart name and dimension checks at the accessor
boundary, rather than passing numerical space indices through new public APIs.

## 3. Enumeration and affine propagation: four types

Definitions: [`find_matrix_vertex.jl`](../src/Mathcore/find_matrix_vertex.jl),
[`matrix_inverse.jl`](../src/Mathcore/matrix_inverse.jl),
[`graph_propagate.jl`](../src/Mathcore/graph_propagate.jl).

| Type | Complete field groups | Lifetime / dimensions |
| --- | --- | --- |
| `MatrixHelper{Tv,To}` | `n`, `J`, `choice_slot`, `choice_logcoeff`, `rowptr`, `total_constraints`, `choice_map`, `hyperplanes`. | Model/helper lifetime. `J[i]` has the positive species/flux columns in row `i`; `choice_slot[i]` has length `n`; each `choice_map[i][t]` references the other choices in that row. |
| `NρCacheEntry` | `deficiency`, `kind`, `inv`, `α`, `u`, `v`. | Shared per distinct missing-column key. `kind` selects deficiency-only, explicit inverse, or rank-one adjugate factors. Empty matrices/vectors are shared sentinels and must remain empty. |
| `AffinePropagateWorkspace` | `remaining`, `claimed`, `frontier`, `next_frontier`, `discovered`, `next_locals`, `disc_locals`. | Temporary propagation workspace. `remaining` and atomic `claimed` cover the entire regime catalog; local queues collect threaded discoveries. |
| `SeedAnalysisState` | `cache`, `cache_lock`, `analyzed`, `perm_keys`, `entries`, `perm_defs`, `total_nullities`, `statuses`, `component_owner`. | Temporary seed analysis over all vertices/components. `entries` reference the same factorization objects as `cache`; the factorization payload is not copied per reference. The retained cache is attached to `Bnc`. |

If row `i` has `k_i` positive choices, `MatrixHelper.choice_map` stores
$\sum_i k_i(k_i-1)$ oriented references. `choice_slot` additionally stores
`number_of_rows * n` integers for constant-time lookup. These are deliberate
time/storage tradeoffs. A triangular pair pool plus generated comparisons may
reduce duplication for very dense rows, but would complicate each hot lookup.

The propagation driver currently constructs one `AffinePropagateWorkspace`
per `Threads.maxthreadid()`. With `T` such workspaces, full-catalog markers use
$O(TV)$ storage and the per-thread queue headers can number $O(T^2)$. First limit
the Julia worker count appropriately. If this becomes a measured peak, allocating
component-local markers or lazily creating workspaces is preferable to changing
the exact propagation algorithm. Preserve the atomic ownership rules when
doing so.

## 4. Constraints and versioned analyses: five types

Definitions: [`RegimeConstraints.jl`](../src/RegimeConstraints.jl),
[`RegimeAnalysis.jl`](../src/RegimeAnalysis.jl).

| Type | Complete field groups | Dimensions / ownership |
| --- | --- | --- |
| `ParameterCoordinates` | `model`, `coordinate_system`, `original_symbols`, `reduced_symbols`, `F`, `F0`, `basis_kind`, `notes`. | The affine map is `z = F*y + F0`, with `F` of size `m × p`, full column rank, and `F0` of length `m`. Constructor materializes numerical arrays and symbol vectors; the source model is shared. |
| `ParameterConstraints` | `parameter_coordinates`, `C`, `C0`, `nullity`, `source_symbols`, `reduced_inequality_C`, `reduced_inequality_C0`, `compatible`, `residual`, `notes`. | Stores source constraints and the compiled inequalities in the independent `p` coordinates. The first `nullity` source rows are equalities. |
| `RestrictedRegime` | `regime`, `constraints`, `C`, `C0`, `nullity`, `poly`, `feasible`, `dim`, `strict_feasible`, `strict_asymptotic`, `reason`, `recession_dim`, `source_info`, `analysis_version`. | References source and constraints; owns reduced dense condition arrays and its closed polyhedron. `source_info` records provenance. A standalone restriction has version zero. |
| `RegimeAnalysis` | `model`, `source_regimes`, `constraints`, `restricted_regimes`, `source_revision`, `version`, `cache`. | Owns a copy of constraint inputs, eager restricted snapshots, and version-specific numerical caches; shares source regime/model objects. |
| `_StrictJointSystem` | `link_state`, `link_parameter`, `link_offset`, `nonstrict_parameter`, `nonstrict_offset`, `dominance_state`, `dominance_offset`. | Temporary dense system for strict dominance feasibility. Link matrices have the same row count; state and parameter column counts remain distinct until solving. |

`analyze_regimes` copies constraints once and shares that owned object among
the restricted regimes. It does not copy the entire model for each result.
`update_constraints!` first constructs new geometry, then changes the analysis
version and clears `cache`. Old result objects remain snapshots. This temporary
old-plus-new geometry peak is intentional: a failed update leaves the old
analysis usable.

`RestrictedRegime` keeps both dense `C/C0` and a backend polyhedron. The backend
may retain H- and V-representations or solver storage as operations proceed, so
counting only the Julia dense matrix understates its footprint. Removing the
explicit rows would make diagnostics and repeat calculations depend more on
backend conversion. Prefer retaining them until measurements show this is the
dominant cost.

`analysis[id]` currently scans `restricted_regimes` with `findfirst`; repeated
ID lookups are linear in catalog size. A `Dict{Int,Int}` from source ID to vector
position is a small, understandable optional optimization if such lookups are
hot. It should be rebuilt atomically with constraint updates. This is not
evidence of a tenfold end-to-end speedup.

The `Any`/abstract fields in this layer serve heterogeneous source objects and
varying diagnostics/configurations. They do not make the entries of `C` or `F`
abstract: those numerical arrays have concrete `Float64` element types. Avoid
parameterizing every diagnostic record merely to eliminate `Any` from a type
listing.

## 5. Fibers, paths, and condition solving: twelve types

Definitions: [`fiber/core.jl`](../src/fiber/core.jl),
[`axis1d_pair_memo.jl`](../src/fiber/axis1d_pair_memo.jl),
[`axis1d_pair_dag.jl`](../src/fiber/axis1d_pair_dag.jl),
[`simo/core.jl`](../src/simo/core.jl).

| Type | Complete field groups | Dimensions / ownership |
| --- | --- | --- |
| `VariationSubspace` | `basis`. | Owned dense `m × u` full-column-rank basis. |
| `FiberChart` | `variation`, `quotient_map`, `section`. | Shared variation; owned maps `b × m` and `m × b`, with quotient kernel equal to the variation space and quotient times section equal to identity. |
| `FiberProblem{M}` | `model`, `chart`, `parameter_chart`. | References the source model and chart; attaches the coordinate-family name. |
| `AffineFiber` | `problem`, `base_point`, `offset`. | References the problem; owns a `b`-vector and the corresponding `m`-vector section image. |
| `OrderedRegimePath{P}` | `regimes`. | Immutable tuple of ordered source IDs. This label has no feasibility proof by itself. |
| `ConditionalSliceType{S,C}` | `slice_type`, `condition`, `feasible`, `condition_dimension`, `full_dimensional`. | References its slice label and existence polyhedron in base coordinates. |
| `Axis1DDAG` | `graph`, `sources`, `sinks`, `reachable`. | Source/sink vectors and dense packed `V × V` reachability matrix. |
| `Axis1DProblem{T}` | `bn`, `change_qK_idx`, `dag`. | References the binding model and oriented graph; axis is a `qK` coordinate. |
| `Axis1DDAGProfile` | `planning_ns`, `solve_ns`, `planned_pairs`, `solved_pairs`, `cached_pairs`, `layers`. | Small mutable counters for one condition backend. |
| `Axis1DPairMemoBackend{T}` | `problem`, `vertex_prisms`, `interface_prisms`, `pair_conditions`, `cache_lock`, `dag_profile`. | Owns projected node/edge conditions and dictionaries of complete subpath conditions, keyed by endpoint pair. |
| `Axis1DPairPlan` | `branch`, `successors`, `predecessors`, `dependencies`. | Temporary dependency plan for a pair query. |
| `SIMOPaths{T}` | `bn`, `fiber_problem`, `qK_grh`, `change_qK_idx`, `condition_method`, `condition_backend`, `asymptotic`; `sources`, `sinks`, `paths_dict`, `rgm_paths`; `path_polys`, `path_volume`, `path_volume_is_calc`, `path_polys_is_calc`, `path_feasible`. | Owns candidate/retained path vectors and path-level caches, shares model/graph references. `asymptotic` records the path-family selection policy. `path_volume` and its flag are legacy storage. |

The fiber records are general coordinate data. The implemented pair-memo
backend remains binding-specific: `Axis1DProblem` stores a `Bnc` and a `qK`
axis, and its geometry getters use binding regimes. Adding a BNC provider or
weighted observable requires an explicit change at this boundary.

The packed reachability payload is approximately $V^2/8$ bytes. For example,
`V = 100_000` needs about 1.16 GiB just for those bits, before graphs and path
conditions. On small/medium DAGs it makes bridge queries simple and fast. For
larger sparse DAGs, compare on-demand searches or source/sink-restricted
reachability before adding a more elaborate compressed representation.

Path storage is often the decisive cost. The final raw vectors alone require
approximately $8S$ bytes of integer payload on a 64-bit host, plus `P` vector
objects and other arrays. A DAG can contain exponentially many paths. The
current condition backend can additionally retain path tuple keys and
polyhedra for many endpoint pairs. A request for a single path condition may
solve a whole root endpoint pair and retain other subpaths. The pair cache is
useful when many queries reuse those results. Outside the final asymptotic-path
filter described below, it has no eviction policy.

Raw DAG enumeration in [`graph_utils.jl`](../src/utils/graph_utils.jl) uses an
iterative depth-first traversal. It retains one traversal path/neighbor-index
stack and the final output, instead of storing every suffix path at every
vertex. The output can still be exponential. This storage simplification is
independent of the condition backend, which still memoizes subpath geometry.

`SIMOPaths(...; asymptotic=true)` first prunes edges whose projected interface
condition has insufficient recession dimension in the held-parameter base,
then checks the complete path conditions and retains full-dimensional
asymptotic families. This mode computes the required conditions during
construction, whereas the default keeps path-level geometry lazy. Filtering
then rebuilds the graph and condition backend for the retained paths. The
finished object keeps its already-computed `path_polys` and retained-edge
`interface_prisms`; the old subpath `pair_conditions` are released with the old
backend. The candidate enumeration and condition-solving peak can still be
large before this cleanup, and the retained final path set can still be
exponential.

`SIMOPaths.path_polys` can reference the same `Polyhedron` already stored in
the backend; that reference does not duplicate its matrix payload. The
`paths_dict`, on the other hand, adds immutable tuple copies of path IDs when
lookup is first requested. Keep it lazy. Any future iterator/count-only API
should complement the raw-path API rather than silently dropping paths.

`get_polyhedra` returns a new vector of references, not deep geometry copies.
Treat returned polyhedra as read-only. A caller mutating one may also mutate
backend-cached conditions.

## 6. Numerical continuation and linear control: three types

Definitions: [`qK_x_mapping.jl`](../src/qK_x_mapping.jl),
[`catalysis_dynamics.jl`](../src/catalysis_dynamics.jl),
[`BncControl.jl`](../src/BncControl.jl).

| Type | Complete field groups | Dimensions / ownership |
| --- | --- | --- |
| `HomotopyParams{V,SV1,SV2}` | `startlogqK`, `ΔlogqK`, `logx`, `logqK`, `logq`, `logK`, `logqK_max`; `M`, `M_lu`; `logx_M_view`, `logq_M_view`, `M_top`, `M_top_diag`. | Solve-local mutable buffers in an immutable wrapper. The main vectors have length `n`; `logq`/`logK` are views into `logqK`; the last four fields view vector entries or matrix nonzeros. Matrix and LU are copied from the model template. |
| `TimecurveParam{V,SV}` | `logk`, `x_scaled`, `q_scaled`, `logv`, `v_scaled`, `qdot_scaled`, `rhs`, `M`, `M_lu`, `M_top`. | Solve-local buffers of lengths `n_v`, `n`, `d`, `n_v`, `n_v`, `r_v`, `n`; owns sparse matrix/LU, with `M_top` a view. `logk` stores the mapped old-flux rate constants. |
| `BncLinearControlModel` | `rgm`, `A`, `B`, `C`, `D`, `H_bd`, `B_full`; `input`, `output`, `input_indices`, `output_indices`, `output_space`; `qcat_symbols`, `wKk_symbols`, `x_symbols`; `hbd_source`, `timescale_source`, `eigvals`, `stable`. | Owns dense numerical control matrices and metadata while referencing the source regime. With `s=r_v`, selected input count `i`, output count `o`, matrix shapes are `s×s`, `s×i`, `o×s`, `o×i`. `H_bd` is `s×s`; `B_full` has all `wKk` input columns. |

Views in ODE parameter records save copies; they also require the parent arrays
to keep their size and nonzero layout. Do not `resize!` or structurally modify
`M` during a solve. Multiple solves must have separate parameter records and
factorizations. Sharing a mutable LU to save memory would create a race.

The control model's `stable` is the Hurwitz result of its particular numerical
matrix `A`; it is distinct from the source regime's D-stability certificate.
Selected and full input matrices intentionally coexist to support diagnostics.
Control model arrays are ordinary mutable arrays and can be modified by a
caller; previously computed eigenvalues and the `stable` flag will not update.

## 7. Exact scalars and measure results: seven types

Definitions: [`ExactTypes.jl`](../src/ExactTypes.jl),
[`RTypes.jl`](../src/RTypes.jl),
[`RegimeIntegration.jl`](../src/RegimeIntegration.jl),
[`volume_calc.jl`](../src/volume_calc.jl).

| Type | Complete fields | Role / storage |
| --- | --- | --- |
| `ExactLogExpr` | `constant`, `coeffs`. | Rational constant plus immutable prime-to-rational logarithm coefficients. The constructor canonicalizes coefficients; exact values may share immutable coefficient tails. |
| `REstimate` | `R`, `error`, `status`, `error_kind`. | Small conditional-fraction estimate; missing values retain an explicit status. |
| `RResult` | `union`, `per_region`, `region_ids`, `coordinates`, `analysis_version`, `config`, `diagnostics`. | One union result plus per-ID estimates; coordinate metadata and run configuration are stored once. Diagnostic named tuples can contain numerical statistics or confidence intervals. |
| `_RIntegral` | `value`, `error`, `method`, `error_kind`, `evaluations`. | Small intermediate integration estimate. |
| `_RLimit` | `status`, `reason`. | Exception carrying a time, evaluation, or geometry budget limit. |
| `_RBudget` | `evaluations`, `cells`, `integral_quota`, `started`, `config`. | Mutable per-run budget counters. |
| `Volume` | `mean`, `var`. | Historical two-number storage; `.var` deliberately throws because its old meaning was inconsistent. Recompute with `calc_R`. |

The Monte Carlo implementation has no additional custom struct: bounded
`Float64` point/work matrices and bit masks are local arrays. It regenerates
the deterministic sample stream in batches of at most 4096 points. The
analysis cache may retain a denominator `BitVector` of length `samples`, not
the full `dimension × samples` point matrix. Configuration changes can retain
multiple denominator masks until the analysis cache is cleared by a successful
constraint update or the analysis is released.

Explicit integration can split overlapping regions into disjoint cells; these
polyhedra can dominate memory. `max_cells`, `maxevals`, and `time_limit` are
existing resource controls. They are more predictable than assuming sparse
input inequalities imply a small integration arrangement.

## 8. Display and keyword helpers: four types

| Type | Source and complete fields | Ownership / purpose |
| --- | --- | --- |
| `PathRow{I,P,V}` | [`symbolic_paths.jl`](../src/symbolic/symbolic_paths.jl): `id`, `path`, `estimate`. | Lightweight display record referencing the supplied values. `max_rows` and `max_items` bound textual preview work. |
| `ExpressionPathView{P,E,B}` | [`symbolic_paths.jl`](../src/symbolic/symbolic_paths.jl): `rgm_path`, `expr_rows`, `boundary_exprs`. | Holds per-regime expressions and transition expressions; iteration exposes the two expression groups for compatibility. |
| `RegimeColorMap{K,C,R}` | [`visualization/graphs.jl`](../src/visualization/graphs.jl): `keys`, `index`, `cmap`, `render`. | Deduplicated keys, key-to-color lookup, Makie colormap, and rendering callable. Loaded through the visualization extension. |
| `_UnsetKeyword` | [`keyword_utils.jl`](../src/utils/keyword_utils.jl): no fields. | Singleton sentinel distinguishes an omitted keyword from a supplied value. |

The extension module itself declares no custom struct. It currently includes
the visualization sources into the parent package module and binds optional
plotting names there. Moving those implementation methods into the extension
module could make dependency boundaries clearer, but is a separate architectural
change and has no demonstrated tenfold numerical speed benefit.

## 9. Abstract interfaces and important aliases

These are additional type declarations rather than additional storage objects.

| Declaration | Meaning |
| --- | --- |
| `AbstractBnc` | Parent interface for `Bnc` and `CatalysisData`. |
| `AbstractRegime` | Parent for binding, catalysis, and matched regimes. |
| `AbstractHyperPlane` | Parent for native and reduced hyperplane records. |
| `AbstractHelper` | Parent for dominance-enumeration helpers. |
| `AbstractSliceType` | Parent for slice labels such as `OrderedRegimePath`. |
| `BindAffineMatrix` | Union of sparse rational and sparse floating matrices; floating storage remains for singular conditions. |
| `BindConditionBiasVector` | Union of floating and exact-log vectors. |
| `NρKey`, `NρCache` | Variable-length integer tuple and dictionary from that tuple to `NρCacheEntry`. |
| `Axis1DPathKey`, `Axis1DPairKey`, `Axis1DPathConditionMap` | Full path tuple, two-ID tuple, and full-path-to-polyhedron dictionary. |
| `ParameterChart` | Compatibility alias of `ParameterCoordinates`; no second coordinate implementation. |
| `VertexGraph`, `VertexEdge`, `SISOPaths` | Compatibility aliases of `RegimeGraph`, `RegimeEdge`, `SIMOPaths`. |

`recession_geometry`, `facet_recession_geometry`, and
`edge_recession_geometry` return `NamedTuple` diagnostics from
[`recession_geometry.jl`](../src/utils/recession_geometry.jl). Their native
facet `kind` (`:width`, `:recession_boundary`, or a non-facet/empty/mixed case)
is separate from the interface's own recession dimension. Batch graph styling
uses a short-lived dictionary of source polyhedra and retains no extra model
cache. SIMO projected interfaces reuse its existing condition backend.

Model diagnostics, source provenance, integration configurations, and many
function results use `NamedTuple`. Their shapes are defined at construction
sites; they are intentionally not counted as separately declared package types.
Constants for numerical thresholds, backend libraries, paths, and singleton
values are also not type aliases.

## 10. Optimization priorities and evidence

| Priority | Candidate | Why it is proportionate | Evidence still needed |
| --- | --- | --- | --- |
| Implemented | Avoid retaining every suffix path during raw DAG enumeration. | Iterative depth-first traversal keeps one traversal stack plus final paths; it also avoids a recursive traversal stack. | Output equality, runtime, and allocations were measured for the three cases below; broader network scaling remains workload-dependent. |
| Implemented | Share recession-dimension queries across diagnostics, graph policy, and path policy. | Native facet diagnostics remain separate from projected fixed-slice conditions; temporary source-polyhedron reuse avoids a new stale model cache. | Test the intended asymptotic rule in the relevant coordinate space and relative affine hull; parameter constraints can change it. No persistent per-edge geometry cache is added. |
| Small follow-up | Remove unused transposed incidence storage or provide a view. | Eliminates an unused duplicate with a local interface decision. | Check downstream field compatibility and measure incidence fraction of total memory. |
| Small follow-up | Add an ID-position index to `RegimeAnalysis` when ID lookup is hot. | Makes repeated selected-ID access direct without changing geometry. | Profile selection-heavy workloads; compare added dictionary memory. |
| Profile first | Bound retained pair-condition caches or solve requested paths directly. | Can reduce combinatorial retained geometry, but cached subpaths are shared across queries. | Query reuse, live polyhedron count, cache hit rate, and peak RSS. |
| Profile first | Replace full packed reachability for very large graphs. | Addresses a visible quadratic allocation. | Compare actual graph size/density and repeated bridge-query cost. |
| Profile first | Reduce per-thread propagation workspace replication. | Addresses memory scaling with worker count. | Per-thread peak, component sizes, and correctness under the existing atomic protocol. |
| Defer | Replace all mutable regime objects with flat arrays, implicit matrices, or a universal typed backend. | Would spread index/shape bookkeeping across exact, singular, graph, and symbolic code. | A measured large benefit and a simpler public/internal contract are needed. |
| Defer | Make every matrix dense, or replace exact logs/rationals with floats globally. | Storage density and exactness requirements vary by layer. | Per-layer matrix density and a mathematically acceptable numerical error contract. |

Facet metadata should distinguish a native facet from its image in another
chart and from its role after external constraints. In particular, dropping a
path because of an asymptotic direction must use the geometry of the allowed
slice, not merely an endpoint's existing `is_asymptotic` Boolean. A finite-width
region can have a lower-dimensional recession cone while remaining full
dimensional at finite scale. Keep these facts explicit in names and result
diagnostics.

For a strip such as $x_1<x_2<2x_1$, the relevant polyhedron is in
$z_i=\log x_i$ coordinates: $0<z_2-z_1<\log 2$. Its recession cone satisfies
$d_2=d_1$. Directions changing $z_2-z_1$ leave the strip after a finite change;
directions preserving that difference remain in its recession span. This
distinction is geometrical and does not establish a global fixed-slice path
classification by itself.

### Measurement protocol

Use a small analytical model, a graph with many shared suffixes, a sparse large
DAG, and one representative real network. Report separately:

1. Cold loading/compilation and warm algorithm runtime.
2. Allocated bytes and peak resident memory for the entire process group.
3. Counts of regimes, facets, paths, summed path lengths, and cached polyhedra.
4. Thread count and the time/memory limits used.
5. Equality of exact outputs and the relevant feasibility/dimension diagnostics.

Set explicit time and memory budgets before large benchmarks, including
compiler subprocesses in the resource accounting. A test that runs faster on a
warmed package cache is not by itself an algorithmic speedup.

### Measured raw-path enumeration

The suffix-memo enumerator and the iterative depth-first enumerator were
compared on the workstation with Julia 1.13.2 and one thread. Each case was
warmed up; times and allocation totals below are medians of five measurements.
The complete ordered outputs were checked for equality in every case. The chain
connects each vertex to its successor. The shared-suffix DAG has twelve layers
of two vertices, with all four forward edges between adjacent layers; both
first-layer vertices are sources and both last-layer vertices are sinks. The
binding case uses $E+S\rightleftharpoons C_1$ and
$C_1+S\rightleftharpoons C_2$, with totals $qE=E+C_1+C_2$ and
$qS=S+C_1+2C_2$, and scans $qS$.

| Graph | Suffix memo time → DFS time | Speed ratio | Allocated memory, suffix memo → DFS | Allocation ratio |
| --- | --- | --- | --- | --- |
| 5000-node chain, one final path | 4.58 ms → 0.277 ms | 16.5× | 96.6 MiB → 0.524 MiB | 184× |
| Shared-suffix DAG, 24 nodes, 44 edges, 4096 paths | 0.230 ms → 0.135 ms | 1.71× | 1.37 MiB → 0.718 MiB | 1.91× |
| Two-step sequential binding model, 8 nodes, 12 edges, 8 paths | 17.9 μs → 6.49 μs | 2.76× | 4.83 KiB → 2.42 KiB | 1.99× |

These measurements cover raw graph-path enumeration. They do not include
regime construction, polyhedral projection, path-condition solving, or
plotting. The chain exposes the repeated suffix-copy cost particularly
clearly; the representative small binding example has a smaller benefit.
Allocated memory is cumulative allocation during the call, not peak resident
memory. The final path output can still grow exponentially, and the separate
condition backend can still have a large construction peak.

## Keeping this inventory current

At the time of this inventory, the source declares 50 concrete/parametric
struct types, five abstract interfaces, and eleven aliases listed above.
Update the corresponding section when adding a type or changing ownership,
dimensions, cache lifetime, or invalidation behavior. A lightweight declaration
check is:

```sh
rg -n '^\s*(mutable\s+)?struct\s+|^\s*Base\.@kwdef mutable struct|^abstract type' src ext
```

This check does not run Julia or trigger package precompilation. It catches
declaration drift; meaningful numerical and graph behavior still requires the
relevant tests.
