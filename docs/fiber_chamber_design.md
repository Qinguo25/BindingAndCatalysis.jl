# Fiber/Chamber Design

This document defines the geometric object behind SIMO paths and records the
goals of the general variation-subspace and two-dimensional-fiber stages.
[`Architecture.md`](../Architecture.md) remains the canonical description of
code that is currently implemented.

## Geometric object

Let $Q \cong \mathbb R^m$ be the logarithmic parameter space and let
$\mathcal R=\{P_r\}$ be its labelled polyhedral regime complex. Let
$U\subseteq Q$ be the allowed variation subspace, with $\dim U=k$, and let

$$
\pi:Q\to B=Q/U
$$

be the quotient map. A base point $b\in B$ selects the affine fiber
$F_b=\pi^{-1}(b)$. The regime decomposition induced on that fiber is

$$
\mathcal S_b=\{P_r\cap F_b\ne\varnothing\}.
$$

The authoritative slice object is the labelled polyhedral cell complex
$\mathcal S_b$, including its face-incidence data. As $b$ varies, its
combinatorial type is locally constant away from a discriminant set. The
connected full-dimensional strata of $B$ are chambers. Each chamber has one
exact slice type; chambers whose closures share a codimension-one facet are
adjacent. Lower-dimensional strata record degenerate transition types.

For $k=1$, a generic fiber is a line and $\mathcal S_b$ is an ordered
sequence of regimes and interfaces: a SIMO path. A node in the exact
path-chamber graph is a chamber labelled by a path, rather than merely the path
label itself. Two disconnected chambers may carry the same label unless
connectedness or convexity has been proved.

For $k=2$, a generic fiber is a plane and $\mathcal S_b$ is a labelled
planar polyhedral complex. Its two-dimensional cells are regime intersections,
its one-dimensional cells are regime interfaces, and its vertices are
higher-codimension intersections. A dual regime graph is a useful view, but is
not the complete object: it can lose face incidence, cyclic order, embeddings,
and multiple interfaces.

## Existence conditions are not yet a chamber decomposition

For a candidate slice type $\tau$, define its existence set

$$
E_\tau=\{b\in B:\tau\text{ occurs on }F_b\}.
$$

A current SIMO path polyhedron represents a closed feasibility/existence
condition of this kind. It is feasible exactly when it is nonempty. A
full-dimensional condition describes generic behavior; a nonempty
lower-dimensional condition describes a boundary-only degeneracy and may have
zero volume.

The family $\{E_\tau\}$ must not automatically be treated as the chamber
complex. Closed conditions may overlap on discriminant strata, and one
condition may require further refinement. An exact chamber complex is obtained
by refining all relevant boundaries/discriminants, taking connected strata,
and labelling each stratum by the exact slice type at a witness point.
Consequently, direct pairwise intersection of path polyhedra is not sufficient
to establish chamber adjacency.

## Current one-dimensional baseline

The supported production case is a coordinate-aligned one-dimensional
variation in the binding `:qK` layer. Attached catalysis does not change that
backend into a BNC steady-state path solver. `observe_x` selects separate
species outputs; weighted sums and output-dominance refinement remain future
work. `SIMOPaths` enumerates candidate ordered regime paths. Its default
condition backend is the pair-memoized DAG solver: reusable subpath conditions
are cached by regime pairs and solved in dependency layers. Independent pairs
in one layer may run in parallel; when a layer has one heavy middle join, that
join may use the worker threads instead. `condition_method` accepts only
`:pair_memo_dag`. Tests compare it with the direct
edge-intersection/elimination construction. Backend-specific source/sink,
path, pair-cache, and DAG types remain internal to the one-dimensional
implementation.

Caller-supplied candidate paths must traverse real, correctly oriented edges
of the selected SIMO regime graph. An arbitrary sequence of regime labels is
not a path and is rejected before condition solving.

`path_feasible` is tri-state: `nothing` means the condition has not been
computed, while `true` or `false` records the nonempty/empty result.
`is_feasible(paths, path)` resolves it lazily.
`get_conditional_slice_types(paths)` exposes each closed support's finite
dimension and `full_dimensional` status. `summary_RO_path` groups retained
candidates without resolving or filtering those supports in the default
construction mode. Finite full dimension alone does not establish a full-dimensional recession cone, and a positive angular
measure is a separate asymptotic criterion.

Public keyword conventions follow the maintained SIMO API (`recompute`,
`reltol`, and `abstol`). Removed spellings such as `recalculate`, `rel_tol`,
and `abs_tol` are not silently translated; callers receive an error that names
the maintained replacement.

The maintained regime query is `is_dstable(...)`, with the cached BNC result in
`BncRegime.is_dstable`. The former `is_stable(...)` query and `is_stable`
property remain deprecated forwarding aliases. A `true` result certifies
D-stability of `H_bd`, `false` means that `H_bd` is not D-stable, and `missing`
means that no certificate was obtained. A negative certificate does not imply
instability throughout the regime or at every parameter point. The pure
`BindRegime` result `true` is a binding-only compatibility convention and says
nothing about attached catalysis. The names `judge_stability!`,
`stability_code`, and the regime filter `stable=` remain and refer to this
D-stability certificate; `BncLinearControlModel.stable` and finite steady-state root
stability labels retain their separate meanings.

Use `recompute=true` and call `stability_code(...)` when a numeric code is
needed; the former `recalculate` and `return_code` keywords raise guided errors.

## Recession facets and asymptotic path pruning

The native regime and each interface carry different recession information.
For a nonempty regime closure $P$, write $C=\operatorname{rec}(P)$ and
$S=\operatorname{span}(C)$. If a facet is
$F=P\cap\{z:n^Tz+\beta=0\}$, then

$$
\operatorname{rec}(F)=C\cap\ker(n^T).
$$

Two cases should remain distinct:

- If $n^Td=0$ for every $d\in C$, the facet retains the entire recession
  cone. Its normal constrains a finite width or offset transverse to $S$.
- Otherwise the facet removes recession directions:
  $\dim\operatorname{rec}(F)<\dim C$.

For example, $x_1<x_2<2x_1$ becomes the strip
$0<\log x_2-\log x_1<\log 2$. Its recession directions satisfy
$d_1=d_2$. Both strip boundaries retain those recession directions and are
needed to enter and leave the finite-width regime. A facet that additionally
bounds a direction within $S$ removes recession dimension instead.

For a full-dimensional $n$-parameter regime with
$\dim\operatorname{rec}(P)<n$, an interface of the second kind has recession
dimension at most $n-2$. Projecting out one scanned coordinate cannot produce
full-dimensional recession support in the $(n-1)$-dimensional base. Such an
interface can be excluded when enumerating path types with positive asymptotic
base measure. It can still participate in a finite-volume path condition;
finite full dimension and recession full dimension must not be identified.

With external constraints, singular maps, or a reduced parameter chart, the
criterion must be evaluated after pullback and projection into the actual
allowed base. A general edge test is the recession dimension of its projected
interface-existence condition, relative to that base. An edge that passes this
necessary test does not prove that a complete path has a common feasible base:
the final path condition still needs its own feasibility and recession check.
Deleting every non-asymptotic regime would incorrectly discard the strip's
entry/exit paths. Native facet classification and projected path filtering
therefore serve separate purposes.

The current diagnostic API is `recession_geometry`,
`facet_recession_geometry`, and `edge_recession_geometry`. These use the
floating-point CDD backend. Native graph diagnostics precede catalytic balance
and support binding `:x`, catalysis `:v` (or `:xk`), and BNC `:xk`.
`kind=:width` and `kind=:recession_boundary` compare the facet with its source;
`interface_full_recession` compares the actual interface with its own finite
dimension. Ordinary graph plots use the latter for solid/dashed styling and
for `asymptotic=true` filtering.

`get_SIMO_graph(...; asymptotic=true)` performs the scan-specific projected
interface test in the full unchanged-parameter base.
`SIMOPaths(...; asymptotic=true)` also eagerly verifies each complete path's
recession support and preserves the original scan endpoints while enumerating.
The final graph is the union of retained complete paths; intermediate filtering
caches are released. The stored path conditions remain finite affine existence
sets.
`draw_graph(paths)` follows this scan-specific policy, independently of native
facet styling. External constraint families are not yet accepted by this path
constructor; applying them later to `calc_R` does not rebuild constrained
adjacency. General reduced-base path enumeration remains future work.

## Stage 2 — General variation-subspace layer

The goal is to separate fiber geometry from the one-dimensional path
algorithm.

- Represent $U$ by a full-rank basis, with coordinate-index constructors as
  conveniences.
- Represent the base by a quotient map whose kernel is $U$, plus a section
  when explicit fiber coordinates are needed.
- Introduce a fiber/slice problem abstraction that records the model,
  parameter chart, variation subspace, and base chart.
- Transform regime constraints into fiber/base coordinates and centralize
  projection, elimination, dimension, emptiness, witness, and canonicalization
  operations.
- Define backend-independent conditional-slice and chamber records; keep
  `SIMOPaths` as the $k=1$ compatibility view backed by the pair-memoized DAG
  solver.
- Do not expose one-dimensional assumptions such as a global source, sink,
  order, or DAG in interfaces intended for $k>1$.

Stage 2 is complete when coordinate and general linear subspaces share one
geometry interface, the $k=1$ results match the established SIMO fixtures,
signatures are deterministic, and results are invariant under equivalent
choices of basis and quotient coordinates.

## Stage 3 — Two-dimensional fibers

The goal is to enumerate and condition the planar slice types for $k=2$.

- Construct the labelled planar cell complex $\mathcal S_b$, including cells,
  interfaces, vertices, incidence, and unbounded faces.
- Derive a dual regime graph as a view, while using the complete cell complex
  for equality and canonical signatures.
- Construct the base-space discriminant from projected critical faces and
  non-transverse events.
- Explore chambers from witness points and cross their facets to discover
  neighboring slice types, instead of enumerating arbitrary graphs in advance.
- Compute the exact condition and relative dimension for every discovered
  type, deduplicate by canonical signature, and retain lower-dimensional
  transition strata.
- Build a slice-type graph whose nodes are chambers with conditions and whose
  edges represent verified codimension-one adjacency.

Stage 3 is complete when small reference models have verified base-space
coverage, witness reconstruction agrees with stored signatures, adjacency is
facet-certified, results are invariant under equivalent fiber coordinates,
and all $k=1$ regressions remain unchanged.
