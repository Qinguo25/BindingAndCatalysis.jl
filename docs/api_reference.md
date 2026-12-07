# Public API Navigation

Use this index to choose a public function, read its contract and run its
example. [Getting started](getting_started.md) introduces the model equations
and [lists example commands](getting_started.md#run-the-examples).

## Numerical states and model construction

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Define binding and catalysis | `Bnc`, `update_catalysis!` | [Matrix equations, shapes, defaults, and rate maps](user_guide.md#9-adding-catalysis); [binding conventions](getting_started.md#define-the-model-before-naming-its-coordinates) |
| Get numerical coordinate order | `x_symbol`, `q_symbol`, `K_symbol`, `qK_symbol`, `k_symbol`, `v_symbol`, `w_symbol`, `wKk_symbol` | Plain `Symbol` vectors; corresponding `_sym` forms return symbolic `Num` values. [Coordinate order](user_guide.md#3-coordinate-and-symbol-order) |
| Locate a named coordinate | `locate_sym_x`, `locate_sym_qK`, `locate_sym_wKk` | Select the index from the model's current order; query again after a definition update. [Coordinate order](user_guide.md#3-coordinate-and-symbol-order) |
| Solve or check finite binding | `qK2x`, `x2qK`, `qK2x_residual`, `solve_logx_checked` | [Coordinate modes and full residual](user_guide.md#4-converting-between-x-and-qk); [runnable example](examples/binding_equilibrium.jl) |
| Finite logarithmic derivatives | `logder_x_qK`, `logder_qK_x`, `∂logx_∂logqK`, `∂logqK_∂logx` | Point-dependent Jacobians, species/parameter row and column order. [Derivative recipe](user_guide.md#finite-reaction-orders) |
| Continue a changing binding parameter vector | `x_traj_with_qK_change` | Parameter homotopy from `startqK` to `endqK`, not physical time dynamics. [Continuation recipe](user_guide.md#finite-reaction-orders) |
| Find isolated positive steady states at fixed parameters | `finite_steady_states` | [Inputs, per-root stability and numerical path status](getting_started.md#find-isolated-positive-steady-states), [three-root script](examples/steady_state_fluxes.jl) |
| Integrate catalytic dynamics | `simulate_catalysis_trajectory` | [Physical initial states and steps](user_guide.md#13-physical-catalytic-trajectories); [finite root and trajectory script](examples/catalysis_steady_state.jl) |

## Regimes, formulas, and graphs

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Binding catalog | `get_binding_regimes`, `get_binding_indices`, `get_binding_perms`, `get_binding_regime`, `find_all_regimes!` | [Objects versus catalog IDs versus permutations](user_guide.md#5-binding-regimes) |
| Physical steady-state catalog | `get_steady_state_regimes`, `get_steady_state_regime`, `matching_steady_state_regimes`, `bnc_regime_diagnostics` | [Conserved-total and flux dominance](user_guide.md#steady-state-flux-selection), [reversible chain and fold](examples/steady_state_fluxes.jl) |
| Physical steady-state adjacency and parameter coverage | `steady_state_regime_graph`, `steady_state_wall_image`, `calc_R` | [Source facets and the fraction covered by selected cells](user_guide.md#shared-facets-and-parameter-coverage) |
| Filter source regimes | `filter_regimes`, `filter_regimes_mask`, `filter_regimes_with_mask`, `get_nullity`, `is_singular`, `is_asymptotic` | [Binding filters](user_guide.md#5-binding-regimes), [Physical steady-state cells](user_guide.md#10-physical-steady-state-regimes) |
| Assign a representative | `assign_regime_x_index`, `assign_regime_qK_index`, `assign_regime_x`, `assign_regime_qK`, `assign_bnc_regime_wKk` | [Return values, ties, and all-closure membership](user_guide.md#6-assigning-points-to-regimes) |
| Read conditions | `get_C_C0_nullity_qK`, `get_C_C0_nullity_wKk`, `condition_contains`, `get_polyhedron` | [Equality-first row convention](user_guide.md#7-regime-conditions-and-affine-maps); [Physical parameter conditions](user_guide.md#10-physical-steady-state-regimes) |
| Apply affine approximations | `get_affine_qK2x`, `get_affine_x2qK`, `get_affine_wKk2x` | [Tuple and dimension contract](user_guide.md#7-regime-conditions-and-affine-maps); [Physical species maps and singular scope](user_guide.md#10-physical-steady-state-regimes) |
| Inspect dominant physical terms | `dominance_labels` | Physical cells expose `.w`, `.f_plus`, and `.f_minus`. Binding charts expose `.q`. [Weighted labels](user_guide.md#19-dominance-labels-and-constrained-analysis) |
| Display symbolic equations | `show_conservation`, `show_equilibrium`, `show_condition_qK`, `show_condition_wKk`, `show_expression_x`, `show_catalysis_dynamics`, `show_condition_xk` | [Symbolic output](user_guide.md#14-symbolic-output); most condition/expression helpers accept `log_space=false` |
| Build layer-specific graphs | `get_regimes_graph!`, `steady_state_regime_graph` | [Constructors and charts](user_guide.md#8-regime-graphs-and-visualization) |
| Inspect interfaces | `get_neighbors`, `get_edge`, `get_interface`, `get_change_dir`, `show_interface`, `recession_geometry`, `facet_recession_geometry`, `edge_recession_geometry` | [Native interfaces and recession diagnostics](user_guide.md#8-regime-graphs-and-visualization) |
| Local stability of a physical steady-state regime | `regime_stability` | [Strong dominance, local stability, and unknown results](user_guide.md#local-stability-under-strong-dominance) |

## Constraints and measures

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Declare independent log parameters | `ParameterCoordinates`, `parameter_coordinates` | Affine embedding `z=F*y+F0`; [parameter-coordinate reference](user_guide.md#parameter-coordinates) |
| Constrain/restrict geometry | `parameter_constraints`, `restrict_polyhedron`, `restrict_regime`, `restrict_regimes`, `is_full_dimensional` | [Constraint rows and reduced dimensions](user_guide.md#12-parameter-constraints-and-coverage); `is_full_dimensional` inspects the constrained support |
| Reuse an analysis | `analyze_regimes`, `RegimeAnalysis`, `get_regimes`, `update_constraints!` | [Owned geometry and invalidation](user_guide.md#a-reusable-analysis-object) |
| Measure a selected union | `calc_R`, `RResult`, `REstimate` | [Angular versus finite-box fractions, statuses, errors](user_guide.md#regime-measures-and-updates); [bounded example](examples/constrained_measure.jl) |

## Paths, fibers, and optional figures

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Enumerate binding input paths | `SIMOPaths`, `get_path`, `get_indices`, `is_feasible`, `get_conditional_slice_types` | [One common fixed-parameter slice, candidate versus generic paths](user_guide.md#15-simo-workflows); [bounded script](examples/binding_simo.jl) |
| Trace a catalytic input and read or plot its responses | `steady_state_simo`, `steady_state_simo_responses`, `plot_steady_state_simo` | [Connected branches, input-monotone paths and folds](user_guide.md#catalytic-steady-state-simo); [runnable fold example](examples/steady_state_fluxes.jl) |
| Inspect path responses | `get_RO_path`, `get_RO_paths`, `summary_RO_path`, `show_expression_path`, `show_condition_path` | [Several output species and singular direction markers](user_guide.md#15-simo-workflows) |
| Represent variation geometry | `VariationSubspace`, `FiberChart`, `FiberProblem`, `AffineFiber`, `fiber_at`, `ambient_dimension`, `fiber_dimension`, `base_dimension` | [General linear geometry versus current enumeration](user_guide.md#20-fiber-geometry); [script](examples/fiber_geometry.jl) |
| Read path geometry objects | `get_fiber_problem`, `get_slice_types`, `OrderedRegimePath`, `ConditionalSliceType` | [Path supports and fiber objects](user_guide.md#20-fiber-geometry) |
| Plot a graph or model partition | `draw_graph`, `plot_binding_regime_partition`, `plot_bnc_regime_partition` | [Optional environment and graph plotting](user_guide.md#8-regime-graphs-and-visualization), [BNC partition return contract](user_guide.md#10-physical-steady-state-regimes) |
| Plot binding sweeps | `SIMO_plot` | [Binding sweeps](user_guide.md#15-simo-workflows), [plot script](examples/visualization.jl) |

`plot_polyhedron_slices` is a lower-level optional geometry helper: it takes
a nonempty vector of polyhedra and `fixed_idx`/`fixed_value`, eliminates those
fixed coordinates, and samples the remaining three-dimensional slice inside
`bounds`. It returns `(figure,axis)` and does not solve a binding or catalytic
model. Use the model partition helpers above for the task-oriented workflows.

## Compatibility and backend exports

See [migrating catalytic models](user_guide.md#11-migrating-catalytic-models)
for input conventions, catalog IDs and physical trajectories.

Polyhedra types and geometry functions are also reexported, including
`HalfSpace`, `HyperPlane`, `hrep`, `polyhedron`, `points`, and `rays`.
They are backend primitives, not additional model-solving workflows. Exact
offset helpers `ExactLogExpr`, `exact_log10`, and `exact_log10_ratio` support
affine conditions with rational logarithmic coefficients.
