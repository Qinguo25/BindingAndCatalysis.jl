# Public API Navigation

Use this page to find a maintained public function family. It is a task index,
not a claim that every exported name has been exhaustively validated. Read
[Getting started](getting_started.md) for model equations and complete scripts,
then follow the linked guide sections for argument and result contracts.

## Numerical states and model construction

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Define binding and catalysis | `Bnc`, `update_catalysis!` | [Matrix equations, shapes, defaults, and rate maps](user_guide.md#9-adding-catalysis); [binding conventions](getting_started.md#define-the-model-before-naming-its-coordinates) |
| Original binding coordinates | `physical_binding`, `q_symbol(physical_binding(model))` | Original totals for full trajectories and physical steps |
| Get numerical coordinate order | `x_symbol`, `q_symbol`, `K_symbol`, `qK_symbol`, `k_symbol`, `v_symbol`, `q_cat_symbol`, `w_symbol`, `wKk_symbol` | Plain `Symbol` vectors; corresponding `_sym` forms return symbolic `Num` values. [Coordinate order](user_guide.md#3-coordinate-and-symbol-order) |
| Locate a named coordinate | `locate_sym_x`, `locate_sym_qK`, `locate_sym_wKk` | Select the index from the model's current order; query again after a definition update. [Coordinate order](user_guide.md#3-coordinate-and-symbol-order) |
| Solve or check finite binding | `qK2x`, `x2qK`, `qK2x_residual`, `solve_logx_checked` | [Coordinate modes and full residual](user_guide.md#4-converting-between-x-and-qk); [runnable example](examples/binding_equilibrium.jl) |
| Finite logarithmic derivatives | `logder_x_qK`, `logder_qK_x`, `∂logx_∂logqK`, `∂logqK_∂logx` | Point-dependent Jacobians, species/parameter row and column order. [Derivative recipe](user_guide.md#finite-reaction-orders) |
| Continue a changing binding parameter vector | `x_traj_with_qK_change` | Parameter homotopy from `startqK` to `endqK`, not physical time dynamics. [Continuation recipe](user_guide.md#finite-reaction-orders) |
| Find isolated positive steady states at fixed parameters | `finite_steady_states` | [Inputs, per-root stability and numerical path status](getting_started.md#find-isolated-positive-steady-states) |
| Integrate catalytic dynamics | `simulate_catalysis_trajectory`, `qcat_traj_cat`, `trajectory_matrix`, `simulate_adaptation` | [Physical and reduced trajectories](user_guide.md#13-catalysis-and-adaptation-simulations); [finite root and trajectory script](examples/catalysis_steady_state.jl) |
| Lower-level species/total trajectories | `x_traj_cat`, `qK_traj_cat`, `q_traj_cat`, `catalysis_logx` | [Trajectory interfaces](user_guide.md#trajectory-interfaces); `catalysis_logx` returns a SciML solution |

## Regimes, formulas, and graphs

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Binding catalog | `get_binding_regimes`, `get_binding_indices`, `get_binding_perms`, `get_binding_regime`, `find_all_regimes!` | [Objects versus catalog IDs versus permutations](user_guide.md#5-binding-regimes) |
| Physical steady-state catalog | `get_steady_state_regimes`, `get_steady_state_regime`, `matching_steady_state_regimes`, `bnc_regime_diagnostics` | [Conserved-total and flux dominance](user_guide.md#steady-state-flux-selection) |
| Physical steady-state adjacency and parameter coverage | `steady_state_regime_graph`, `steady_state_wall_image`, `calc_R` | [Source facets and the fraction covered by selected cells](user_guide.md#shared-facets-and-parameter-coverage) |
| Dynamic matched catalog and component flux regimes | `get_dynamic_regimes`, `get_dynamic_regime`, `get_dynamic_regime_index`, `matching_dynamic_regimes`, `dynamic_regime_diagnostics` | [Stationary regimes and feasibility](user_guide.md#10-catalysis-and-bnc-regimes) |
| Filter source regimes | `filter_regimes`, `filter_regimes_mask`, `filter_regimes_with_mask`, `get_nullity`, `is_singular`, `is_asymptotic` | [Binding filters](user_guide.md#5-binding-regimes), [BNC filters](user_guide.md#10-catalysis-and-bnc-regimes) |
| Assign a representative | `assign_regime_x_index`, `assign_regime_qK_index`, `assign_regime_x`, `assign_regime_qK`, `assign_bnc_regime_wKk`, `assign_dynamic_regime_wKk` | [Return values, ties, and all-closure membership](user_guide.md#6-assigning-points-to-regimes) |
| Read conditions | `get_C_C0_nullity_qK`, `get_C_C0_nullity_qKk`, `get_C_C0_nullity_wKk`, `condition_contains`, `get_polyhedron` | [Equality-first row convention](user_guide.md#7-regime-conditions-and-affine-maps); [BNC shapes](user_guide.md#10-catalysis-and-bnc-regimes) |
| Apply affine approximations | `get_affine_qK2x`, `get_affine_x2qK`, `get_affine_xk2v`, `get_affine_wKk2x`, `get_affine_wKk2xk`, `get_affine_wKk2v`, `get_affine_wKk2qcat` | [Tuple and dimension contract](user_guide.md#7-regime-conditions-and-affine-maps); [BNC flux maps and singular scope](user_guide.md#10-catalysis-and-bnc-regimes) |
| Inspect dominant physical terms | `dominance_labels` | Physical cells expose `.w`, `.f_plus`, and `.f_minus`. Binding charts expose `.q`. [Weighted labels](user_guide.md#19-dominance-labels-and-constrained-analysis) |
| Display symbolic equations | `show_conservation`, `show_equilibrium`, `show_condition_qK`, `show_condition_wKk`, `show_expression_x`, `show_catalysis_dynamics`, `show_reduced_catalysis_dynamics` | [Symbolic output](user_guide.md#14-symbolic-output); most condition/expression helpers accept `log_space=false` |
| Build layer-specific graphs | `get_regimes_graph!`, `get_catalysis_regimes_graph!`, `steady_state_regime_graph`, `dynamic_regime_graph` | [Constructors and charts](user_guide.md#8-regime-graphs-and-visualization) |
| Inspect interfaces | `get_neighbors`, `get_edge`, `get_interface`, `get_change_dir`, `show_interface`, `recession_geometry`, `facet_recession_geometry`, `edge_recession_geometry` | [Native interfaces and recession diagnostics](user_guide.md#8-regime-graphs-and-visualization) |
| Local stability of a physical steady-state regime | `regime_stability` | [Strong dominance, local stability, and unknown results](user_guide.md#local-stability-under-strong-dominance) |
| D-stability and derivative provenance | `is_dstable`, `stability_code`, `judge_dstable`, `hbd_source`, `get_H_bd_info` | [Certificate meaning](user_guide.md#10-catalysis-and-bnc-regimes); [finite control stability](user_guide.md#11-linear-bnc-control-and-responsiveness) |

For a regular BNC regime, `get_affine_wKk2v` returns `(Hv,hv)` with
`size(Hv) == (length(v_symbol(model)),length(wKk_symbol(model)))` and
`logv = Hv*logwKk + hv`. Its public-map factorization through
`get_affine_wKk2xk` and `get_affine_xk2v` exposes the same calculation.
Finite state and flux predictions require a regular regime and an admitted
parameter point; singular compatibility data do not determine a unique state.

## Constraints, measures, and control

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Declare independent log parameters | `ParameterCoordinates`, `parameter_coordinates` | Affine embedding `z=F*y+F0`; [parameter-coordinate reference](user_guide.md#parameter-coordinates) |
| Constrain/restrict geometry | `parameter_constraints`, `restrict_polyhedron`, `restrict_regime`, `restrict_regimes`, `is_full_dimensional` | [Constraint rows and reduced dimensions](user_guide.md#12-constrained-multistability-and-r-index); `is_full_dimensional` inspects the constrained support |
| Reuse an analysis | `analyze_regimes`, `RegimeAnalysis`, `get_regimes`, `update_constraints!` | [Owned geometry and invalidation](user_guide.md#a-reusable-analysis-object) |
| Measure a selected union | `calc_R`, `RResult`, `REstimate` | [Angular versus finite-box fractions, statuses, errors](user_guide.md#regime-measures-and-updates); [bounded example](examples/constrained_measure.jl) |
| Describe overlapping stationary regimes | `stable_regime_intersections`, `multistability_profile`, `multistability_R_index` | [Counting assumptions and exclusions](user_guide.md#12-constrained-multistability-and-r-index) |
| Build a linear control approximation | `linear_control_model`, `BncLinearControlModel`, `control_metrics` | [Inputs, outputs, rate scaling, and provenance](user_guide.md#11-linear-bnc-control-and-responsiveness) |
| Query response and energy | `controllability_matrix`, `output_controllability_matrix`, `markov_coefficients`, `controllability_gramian`, `output_energy`, `steady_state_gain`, `steady_state_invariance`, `input_responsiveness`, `compare_input_responsiveness` | [Control and responsiveness recipes](user_guide.md#11-linear-bnc-control-and-responsiveness) |

## Paths, fibers, and optional figures

| Task | Public entry points | Contract and example |
| --- | --- | --- |
| Enumerate binding input paths | `SIMOPaths`, `get_path`, `get_indices`, `is_feasible`, `get_conditional_slice_types` | [One common fixed-parameter slice, candidate versus generic paths](user_guide.md#15-simo-workflows); [bounded script](examples/binding_simo.jl) |
| Inspect path responses | `get_RO_path`, `get_RO_paths`, `summary_RO_path`, `show_expression_path`, `show_condition_path` | [Several output species and singular direction markers](user_guide.md#15-simo-workflows) |
| Represent variation geometry | `VariationSubspace`, `FiberChart`, `FiberProblem`, `AffineFiber`, `fiber_at`, `ambient_dimension`, `fiber_dimension`, `base_dimension` | [General linear geometry versus current enumeration](user_guide.md#20-fiber-geometry); [script](examples/fiber_geometry.jl) |
| Read path geometry objects | `get_fiber_problem`, `get_slice_types`, `OrderedRegimePath`, `ConditionalSliceType` | [Path supports and fiber objects](user_guide.md#20-fiber-geometry) |
| Plot a graph or model partition | `draw_graph`, `plot_binding_regime_partition`, `plot_bnc_regime_partition` | [Optional environment and graph plotting](user_guide.md#8-regime-graphs-and-visualization), [BNC partition return contract](user_guide.md#10-catalysis-and-bnc-regimes) |
| Plot binding sweeps or catalytic roots | `SIMO_plot`, `plot_qcat_slice_with_flux` | [Binding sweeps](user_guide.md#15-simo-workflows), [finite catalytic roots](user_guide.md#finite-catalytic-roots-on-a-slice); [plot script](examples/visualization.jl) |

`plot_polyhedron_slices` is a lower-level optional geometry helper: it takes
a nonempty vector of polyhedra and `fixed_idx`/`fixed_value`, eliminates those
fixed coordinates, and samples the remaining three-dimensional slice inside
`bounds`. It returns `(figure,axis)` and does not solve a binding or catalytic
model. Use the model partition helpers above for the task-oriented workflows.

## Compatibility and backend exports

New scripts should name the catalog explicitly. Older
notebooks may use `vertex`, `mixed`, `SISO`, `qssKk`, or generic getter names;
see [recommended names](user_guide.md#16-recommended-names). The former
`is_stable` query forwards to `is_dstable` with a deprecation notice.
The legacy numeric `stability_code` and `stable=` filter still refer to the
D-stability classification.

Polyhedra types and geometry functions are also reexported, including
`HalfSpace`, `HyperPlane`, `hrep`, `polyhedron`, `points`, and `rays`.
They are backend primitives, not additional model-solving workflows. Exact
offset helpers `ExactLogExpr`, `exact_log10`, and `exact_log10_ratio` support
affine conditions with rational logarithmic coefficients.
