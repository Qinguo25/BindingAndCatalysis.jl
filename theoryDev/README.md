# theoryDev

Theory development notes for the reaction-polyhedra formalism used in
BindingAndCatalysis.jl. The goal is to replace brute-force regime enumeration
(which is factorial/exponential in the number of nodes) with an intrinsic
structural theory, starting with **competitive dimerization networks**.

## Contents

- [`PLAN.md`](PLAN.md) — the roadmap: model, known results, conjectures,
  experiments, milestones.
- [`notes/competitive_dimerization.md`](notes/competitive_dimerization.md) —
  formal definition of the competitive dimerization network, canonical
  coordinates, degeneracy/restriction principles, and the open problems
  (starting point for all discussion).
- [`notes/classification.md`](notes/classification.md) — regime
  classification by choice-forest structure: the three graphs, bound vs
  cross cycle families, structural facts (star/chain/merge), and the
  census experiment spec.

## Relationship to the package

The package (`src/`, `Matrix_relation.md`, `Archetecture.md`) implements the
regime machinery and the exact/tropical numerics: `Bnc`, `find_all_vertices!`,
`BindRegime` fields (`P`, `P0`, `H`, `C_qK`, ...), `qK2x`/`x2qK`,
`assign_regime_qK`, neighbor graphs. The theory work here is its own thing:
it aims at structural statements that do not require running the enumeration.
`Examples/AB_regime_map` is the ground truth for the 2-node case (exact vs
polyhedral regime maps over `(tA/Kd, tB/Kd)`).

## How to use this folder

Discussion and write-up happen in `notes/`; long documents stay one-topic
per file. Proof sketches are acceptable in notes; full verification via the
package's numerics is the standard for any claimed theorem (when n is small
enough to enumerate), plus the low-n catalog in PLAN.md milestone M2.
