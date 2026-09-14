# Work report: closed induction for competitive dimerization networks

Scope: the theory-development session of 2026-09-11 on `theoryDev/`, branch
`xiaoyu_theory`. Commits `fa6faae` (environment) and `7ed2f73` (theory).

This report states what was done, how each claim was verified, and what remains open.
`SESSION_SUMMARY.md` is the cold-start technical account; this file is the report.

---

## 1. Objectives and outcome

| objective item | outcome |
|---|---|
| repairable-perm / mask characterization removing the `2^k` bottleneck | **done** — the per-perm mask enumeration and the fiber-existence filter are gone |
| monomer-closure lemma | **resolved** — false as stated; corrected, and the correction verified |
| ghost-rule completeness | **proved** (Theorem H) |

The closed induction is **exact in every test** — 0 shadows missed and `MATCH = true` at
every level through n = 7 for eight independent seeds — and rests on **one unproved
assumption** (INV-b, §6). Proving that would upgrade the algorithm from "verified" to
"proved"; its absence does not affect any statement below, each of which is labelled
proved, derived, or verified-by-exhaustive-test.

## 2. Environment (this was a prerequisite, not a side task)

The theory scripts could not run at all in this checkout: there was no Julia in WSL, the
only install was the Windows build under `/mnt/c` (execution denied by the sandbox, and
reading its depot over 9p is slow), and the scripts need `StatsBase`, absent from the
default environment.

- Installed juliaup + **Julia 1.12.7** natively; built `~/.julia/environments/bnc` with
  the package `Pkg.develop`-ed so its full dependency stack resolves transitively —
  467 packages precompiled, 367 entries in the manifest, **3.6 GB** depot. The repo is
  not modified by this: no `Manifest.toml` is written into it.
- `scripts/build_env.sh` rebuilds it idempotently; `scripts/run_julia.sh` runs any
  theoryDev script against it.
- Two traps documented in `ENVIRONMENT.md` because both cost time: `Pkg.activate("@bnc")`
  resolves the name **relative to the current directory** (it silently created a stray
  `./@bnc` environment inside the repo), and Julia only lets a project `using` packages
  it declares itself, so `Polyhedra`/`JuMP`/`Clarabel` needed explicit `Pkg.add` despite
  arriving transitively.
- `scripts/xcheck_package.jl` validates the toolchain by checking the theory's
  predictions against the package's **own** enumeration, independent of the theory's
  cycle criterion: Corollary B1 and B2 reproduce exactly (table in §5).

## 3. The three work items

### 3.1 The `2^k` bottleneck is removed

The old repair step, for every complex perm, enumerated subsets of its dimer rows and
ran the entire sieve on each to decide fiber-emptiness — the `2^eligible` term and the
reason the induction stalled around n = 8. It is unnecessary. The seed family is exactly
the **monomer-closure** of the previous complex:

```
C_2 := the 4 configurations of the 2-node network
for n = 2, 3, 4, ...:
    S     := { h with any subset of its DIMER rows replaced by monomers : h ∈ C_n }
    H_n   := ⋃_{g ∈ S} Rules(g)
    C_{n+1} := { f ∈ H_n : f is full-dimensional }
```

No mask enumeration, no fiber-existence filter, no search over admissible
configurations. The seed family is 4.1× smaller than the implementation's at n = 6
(4 908 vs 19 985) and the candidate count at n = 6→7 is 85 351 vs 302 131.

Why this was hard to see: the implementation monomerised rows and then added admissible
dimers back. That second operation is inherited from `recurrence_method.md` §7 and is
redundant. Five rounds were spent trying to *narrow* a rescue rule that turned out not to
be needed at all.

### 3.2 The monomer-closure lemma was false, and is now corrected

The claim in `recurrence_method.md` §7 (repairable perms come from complex perms by
monomerising rows, with a pruning) is wrong in two ways:

- the **pruning** is incomplete — 5 counterexamples at n = 4→5, 17 at n = 5→6;
- a stronger "identity" form (my own conjecture, "Theorem I") is **false** — there is an
  explicit counterexample at n = 3. A present configuration's shadow can be a *thin*
  cell absent from `C_n`, because the shadow map cascades: when a row redirects to the
  new node, rows pointing at it become monomers too.

Corrected and verified (`mcl.jl`): **1 236 repairable perms over six seeds × n ≤ 5,
0 misses**, and every one has at least one dimer row, so the statement is nowhere
vacuous. That last point mattered: the all-monomer configuration is always in `C_n`, so
bare containment is trivially true, and **three** separate test scripts in this session
reported "0 failures" for statements that had no content before I noticed.

### 3.3 Ghost-rule completeness is proved

> **Theorem H.** If f is full-dimensional at level n+1 with shadow g, then
> f ∈ Rules(g).

Proof: all three rules are 2-cycle conditions read off a witness that exists —
(a) the redirect set is a top-k prefix because `Λ_{jν} > Λ_{iν}` for j ∈ R, i ∈ M(g)\R;
(b) the monomer ghost needs `Λ_{lν} < Λ_{kl}`; (c) the dimer ghost needs `Λ_{mν} > Λ_{im}`
and `> Λ_{km}`. What made this look hard was the suspicion that longer mixed cycles could
kill a rule-satisfying extension of a *present* shadow; they cannot, since (R, c) is read
off f. Verified: 0 misses over every present configuration through n = 7.

Two further theorems came out of the same line of work:

> **Theorem K.** Every shadow is admissible — the shadow's choice graph is an
> arrow-subgraph of the witness's, so a long choice cycle would lift, contradicting
> Theorem B. Verified 6 858/6 858 present configurations.
>
> **Theorem J.** At a thin node the witness redirects the **monomer** carrier of the
> offending 2-cycle, never the dimer carrier (3 850/3 850 vs 0).

## 4. Growth law (beyond the three items)

Factoring the regime count as `N(n) = Σ_d pres(n,d)` by dimer-row count gave:

- **proved**: `pres(n,1) = n` (with one dimer row, full-dimensionality forces the target
  to be the argmax of `Λ(·,j)` (the argmin of the K_d column), giving one choice per target);
- **derived**: the recursion `pres(n,d) − pres(n−1,d) = pres(n,d−1)`, valid for d = 2, 3,
  which yields `pres(n,3) = (n−1)n(n+1)(n+2)/24`;
- **verified**: `pres(n,2) = n(n+1)/2` for n ≤ 8;
- **corrected**: the round-15 claim that the whole dimer-count profile is
  key-independent holds only for `d ≤ n−3`; the tail `d ≥ n−2` is chamber-dependent
  (variation ≲1 % of `N(n)`, which is why three-decimal fractions hid it).

The `d ≥ 4` closed form is **open**. Seven candidate formulas were tried this session and
all were wrong, every one from an arithmetic slip rather than a bad idea. I stopped and
recorded the exact data instead (`notes/recurrence_v2.md` §5.16) — see §7.

## 5. Verification summary

Every figure below is reproducible with the named script via `scripts/run_julia.sh`.

| claim | how verified | result |
|---|---|---|
| Theorem H (rule completeness) | all present configs, 3 seeds, n ≤ 7 | 0 misses |
| Theorem K (shadows admissible) | 6 seeds × n ≤ 5 | 6 858 / 6 858, 0 inadmissible |
| Theorem J (carrier dichotomy) | 6 seeds × n ≤ 5 | 3 850 redirect `m*`, **0** redirect `d*` |
| the induction is exact | brute force, 8 seeds, n ≤ 7 | `MATCH = true`, 0 shadows missed |
| (MCL) monomer-closure lemma | 6 seeds × n ≤ 5 | 1 236 repairable, 0 misses |
| (BR) nonneg cycles use a broken edge | 3 seeds, n ≤ 4 | 0 counterexamples in ~1 200 cycles |
| package B1/B2 (Corollaries) | package enumeration vs theory | n=3: 25/16, n=4: 218/61, n=5: 2451/228; nullity `[9,16]`, `[3,90,125]`, `[75,1080,1296]` |
| `pres(n,1) = n`, `pres(n,2) = n(n+1)/2` | direct counts | exact n ≤ 8 |
| `pres(n,3)` via the recursion | direct counts | exact n = 4 … 8 |
| key-independence boundary `d ≤ n−3` | 3 seeds, raw counts | exact boundary |

## 6. What remains open

1. **The induction's one assumption (INV-b).** Correctness decomposes as
   `(INV-b) + Theorem H ⇒ (INV-c) ⇒ (INV-a)`, where INV-a is "the iteration produces the
   whole complex". INV-b — every true shadow is a monomer-replacement of some complex
   perm — is the only gap. It is verified at every level tested. **Seven** proof
   strategies were attempted and all are recorded as dead ends with counterexample
   counts: the projection route (0 of 1 078), maximality of `C_n` (false both ways),
   greedy union-closure (746 failures), greedy local rescue (195), same-rows re-pointing
   (1 081), iteration on the broken-edge set (never shrinks), and the carrier rule (59 %
   failures). The useful partial result is (BR): the obstruction is always *covered* by
   the edges a redirect removed; what is missing is why repairing that cover suffices.
2. **The `d ≥ 4` presence recursion** — needs a structural argument via the
   choice-forest decomposition, not sequence interpolation (see §7).
3. **Seed-family growth** — measured to be inherent to the algorithm as stated: the
   presence check is *not* the bottleneck (0.14 s for 8 151 candidates at n = 5→6), no
   cheap 2-cycle filter prunes more than ~16 %, and the family cannot be shrunk by
   dimer-count filtering or by one perm per realised row set.

## 7. Corrections and refutations

Twelve claims were refuted, each with a script and counterexample count: the identity
form of "Theorem I"; the `recurrence_method.md` §7 pruning; "every thin projection has a
nonneg 2-cycle"; the per-node 2-cycle rule as a characterisation of thinness; the
maximality characterisation of `C_n`; greedy union-closure; greedy local rescue;
same-rows re-pointing; the projection route; iteration on `broken`; "`broken` as the
change-set"; and the round-15 key-independence overreach. Two were my own earlier
"verified" results.

Four **test** bugs were found and fixed, each of which had inverted or nullified a
conclusion before being caught, and all are recorded in place:

- a row-set `symdiff` used to measure change-sets is blind to re-pointing;
- a closure loop that iterated over monomer rows (a no-op), which made a correct idea
  look refuted ("1 220 shadows outside the closure");
- a dominance-pattern reconstruction not equivalent to the shadow rule;
- a generator that re-dimerised one row at a time, which could not reach configurations
  with several added dimers.

Seven candidate closed forms for `pres(n,2)`/`pres(n,4)` were wrong; none is recorded as
a result. **The lesson worth carrying forward is that in this corner of the theory,
plausible formulas are cheap and wrong formulas are easy — nothing was recorded until a
direct count or a derivation confirmed it.**

## 8. Deliverables

- `theoryDev/SESSION_SUMMARY.md` — cold-start account, results ledger, objective status.
- `theoryDev/notes/recurrence_v2.md` (1 076 lines) — the detailed theory: Theorems H, K,
  J; the counterexample; the corrected algorithm; §5.1–5.16 including every dead end.
- `theoryDev/ENVIRONMENT.md` — toolchain, rebuild, and the two activation pitfalls.
- `theoryDev/scripts/*.jl` — 120 scripts, of which 75 were added by this session:
  - load-bearing: `closed_pipeline3.jl`, `monomer_seeds.jl`, `theoremK.jl`,
    `rule_completeness.jl`, `theoremJ.jl`, `mcl.jl`, `keydep.jl`, `presences.jl`
  - kept **deliberately** although falsified or superseded: `theorem_I.jl`,
    `closed_pipeline2.jl`, `seed_lemma3.jl`, `localrescue.jl` and others — they are the
    record of what was tried, and the commit message says so.

## 9. Suggested next steps

1. **Prove (INV-b)** — the highest-value item; the target is small (a local condition on
   ≈1.4 nodes per projection) and (BR) is the natural route.
2. **Or write up the proved results** — Theorems H, K, J, the `2^k` removal and the
   presence laws are self-contained and do not depend on (INV-b). This is the part that
   is solid.
3. **Review the `d ≥ 4` line before trusting it** — it produced exact results at `d ≤ 3`
   but six failed fits at `d ≥ 4`; treat anything there as needing independent
   re-verification.
4. **Decide on the superseded scripts** — if the branch should carry only the
   current-best set, that is easier to do now than after others branch from it.
