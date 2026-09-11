# theoryDev

Theory development notes for the reaction-polyhedra formalism used in
BindingAndCatalysis.jl. The goal is to replace brute-force regime enumeration
(which is factorial/exponential in the number of nodes) with an intrinsic
structural theory, starting with **competitive dimerization networks**.

## Contents

**Start here:**
- [`WORK_REPORT.md`](WORK_REPORT.md) — the work report for the 2026-09-11 session:
  objectives, what was proved, how each claim was verified, corrections, what is open,
  and suggested next steps.
- [`SESSION_SUMMARY.md`](SESSION_SUMMARY.md) — the cold-start technical account: what is
  proved, what is refuted, the final algorithm, and the one open statement.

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
- [`report.md`](report.md) — Theorems A–G (presence criterion, choice cycles,
  face restriction, stacking, shadow-fiber rules). Pre-session baseline.
- [`notes/recurrence_v2.md`](notes/recurrence_v2.md) — the session's detailed
  write-up: Theorems H (rule completeness, proved), K (shadows are admissible,
  proved), J (which row the witness redirects, proved); the falsified
  monomer-closure lemma with counterexample; the final seed family (the
  monomer-closure of `C_n`); and the dead-end table of twelve refuted routes.
- [`ENVIRONMENT.md`](ENVIRONMENT.md) — how to run the scripts (WSL-native Julia
  environment, `~/.julia/environments/bnc`).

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

## Running the scripts

[`ENVIRONMENT.md`](ENVIRONMENT.md) documents the Julia setup (WSL-native,
`~/.julia/environments/bnc` with the package's full dependency stack).
All scripts in `scripts/` are run through the wrapper, which handles the
environment and the `include("criterion.jl")` path resolution:

```bash
cd theoryDev/scripts
./run_julia.sh scale_test.jl
./run_julia.sh xcheck_package.jl   # theory predictions vs package enumeration
```
