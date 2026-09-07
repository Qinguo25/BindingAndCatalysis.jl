# Competitive dimerization: small-n results (M2 data + checks)

All numbers below are computed with the package machinery
(`find_all_regimes!`, `get_C_C0_qK`, Polyhedra feasibility) and
cross-checked against hand-derived conditions. Scripts:
`theoryDev/scripts/explore_n2_n3.jl`, `explore_n3_presence.jl`,
`catalog_n4.jl`, `catalog_n4_presence.jl`, `n4_checks.jl`,
`n4_flipgraph.jl`.

## 1. Universal facts (mechanism)

- All L coefficients are 1, hence `P0 ≡ 0`, `C0_x ≡ 0`: the x-space
  arrangement used for perm enumeration is the CENTRAL (zero-offset)
  species comparison arrangement `{x_p = x_q}` (species-level dominance),
  and the binding complex is K-independent in the full `(log q, log K)`
  space; every condition is homogeneous: `C_qK · z ≥ 0`, `z = (logq, logK)`.
- K-dependence appears only in the SLICE `logK = logK*`:
  - presence region of a regime in logK-space is a CONE (Farkas dual of
    its condition rows) — verified: pattern invariant under `lk -> 10·lk`
    and `lk -> 1000·lk`;
  - within a ranking chamber the presence pattern is constant (verified);
  - walls = hyperplanes where K-comparison chains switch sign, e.g.
    `[4,4,3]` (n=3) present iff `K12 ≥ K23` — verified by LP.
- Regime = species-dominance pattern; the package enumerates the
  asymptotic cells (u-cell codim ≤ 1). Codim-2 faces exist but are not
  regimes: the n=3 cyclic perms `[4,6,5]`, `[5,4,6]` (all dimers
  co-dominant, u4 = u5 = u6, a ray along `logq1 = logq2 = logq3`)
  are excluded — corrected from the earlier "missing regimes" claim.

## 2. n = 2 (baseline, matches Examples/AB_regime_map)

- 4 perms, all asymptotic: (A,B), (A,C), (C,B), (C,C) nullity 1.
- x- and qK-neighbor graphs: cycle of 4. Slice assignments at logK = 0
  match the known table exactly.

## 3. n = 3

- 25 perms: 16 regular + 9 singular (collisions, nullity 1). All
  asymptotic. 27 = 3^3 configs; the 2 excluded = the cyclic all-dimer
  perms (codim-2 faces, see §1).
- Presence at each of the 6 rankings: exactly 9 regular + 7 singular.
  The 9-sets and 7-sets DIFFER between rankings; all 6 patterns are
  related by S_3 node relabeling (single class, as the user stated).
- Physics checks (all matched): `[4,4,3]` ⟺ `K12 ≥ K23`; `[5,2,5]` ⟺
  `K13 ≥ K23`; `[4,2,5]` ⟺ `K13 ≥ K12 ≥ K23`-type chains; the monomer
  regime always present.
- P2 (face restriction) VERIFIED: slice at `log t3 = −50` (ranking
  `(−1,0,1)`), projected onto rows 1-2, reproduces the 2-node map
  exactly (2601 = 51×51 points of the (A,B) square, region counts match
  hand arithmetic). The face is the 2-node map REFINED by the third
  node's ghost lines (row-3 choice switches along `K13·x1 = 1`,
  `K23·x2 = 1`, `K13·x1 = K23·x2`; the monomer sub-count 1271 matches
  the hand-derived region `la ≤ 0, lb ≤ −1` exactly).

## 4. n = 4

- 218 perms (all asymptotic): 125 regular, 90 nullity-1, 3 nullity-2.
  x-graph: 218 vertices; qK-graph: 218 vertices, 1044 edges.
  The 218 = EXACTLY the choice-acyclic configurations (the 38 other
  configs all contain a directed cycle in the dimer-choice map and are
  never full-dimensional — Theorem B, validated).
- K-order classes: 30 (720 orderings / S_4).
- Presence at generic reps (powers of 10) — two independent methods:
  package LP (any-dim) and the difference-graph cycle criterion
  (Theorem A): both give 62 present per class, agreement exact (62/62).
  At generic K, presence = full-dimensionality.
- **The full-dim count 62 is class-invariant**, but the WHICH-62 pattern
  varies: 22 distinct patterns among the 30 classes. The 8 collapse
  pairs = adjacent swaps of edge pairs {14,23} and {24,34}:
  `(1,2,3,4,5,6)≡(1,2,4,3,5,6)`, `(1,2,3,4,6,5)≡(1,2,4,3,6,5)`,
  `(1,2,4,5,3,6)≡(1,2,5,4,3,6)`, `(1,2,4,5,6,3)≡(1,2,5,4,6,3)`,
  `(1,2,5,6,3,4)≡(1,2,6,5,3,4)`, `(1,2,5,6,4,3)≡(1,2,6,5,4,3)`,
  `(1,3,4,5,6,2)≡(1,3,5,4,6,2)`, `(1,3,5,6,4,2)≡(1,3,6,5,4,2)`.
- Sum-walls cut across ranking chambers: e.g. [1,2,6,9]'s presence
  depends on lnK23 + lnK14 vs lnK13 + lnK24 (a 2-cycle 2<->1 of the
  difference graph). Rank-valued reps (1..6) lie ON such walls, which
  inflated the earlier "95 present / 25 patterns / 5 collapses" numbers —
  those are the degenerate-slice counts, superseded by 62 / 22 / 8.
- S_4-invariance of the class data verified (counts identical over all
  24 relabelings); scale invariance (lk -> λ·lk) verified — the
  presence region is a cone in lnK-space.

## 5. Corrections / caveats to remember

- The package's 218-perm enumeration is COMPLETE for full-dimensional
  regimes (the 38 excluded = choice-cyclic, never full-dim). The earlier
  "missing regimes" claim was wrong.
- "Presence" must be defined at generic K (thin cells sit on walls;
  rank-valued reps are degenerate). At generic K: LP-any-dim == full-dim.
- Presence of a FIXED perm index is not well-defined at the class level
  (a perm may be present for some ordering of its class only); the
  S_4-correct objects are ORBITS of perms — TODO.
- Patterns are coarse: classes with equal presence may still differ in
  cell ADJACENCY — TODO.
- The sum-walls make the chamber structure finer than the ranking
  classes: the true invariants = the arrangement of cycle-weight
  hyperplanes (open: enumerate for n=4, i.e. which cycles are
  redundant).

## 6. Next items

1. Orbit-level ubiquity table for n=4 (S_4 canonical forms of perms).
2. Per-regime presence conditions as K-comparison formulas (Farkas
   duals / sign chains) — the analytic "conditions from principles".
3. Adjacency-level class types (which collapses survive), interface
   checks per class.
4. Wall-crossing formula: for each wall (edge pair), the family of
   regimes that flips — explain the 0..77 distribution.
5. n=5 sampling (30240 classes; spot-check counts + P2 faces).
