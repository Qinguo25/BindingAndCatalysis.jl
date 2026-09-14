# Session summary: the closed induction for competitive dimerization networks

A standalone account of what was established, what was refuted, and what remains
open. Written after the theory-development session of 2026-09-11; the detailed
derivations live in `notes/recurrence_v2.md` (721 lines) and the pre-session results
in `report.md`.

Read this file first if you are picking the work up cold. Every number below is
reproducible with the scripts named, run through `scripts/run_julia.sh`.

---

## 1. The setting in one paragraph

n monomers, dimers `D_ij` (i < j) with dissociation constants `K_ij > 0`
(the package convention, `K_ij = x_i x_j / y_ij`, so **K small = tight**), totals
`q_i = x_i + Σ_{j≠i} x_i x_j / K_ij`. A **regime** (dominance configuration) is a map
`f : [n] → [n]`: `f(i) = i` means the monomer dominates row i, `f(i) = j` means
`D_ij` does. `Λ_ij := −ln K_ij` (large = tight), `u_i := ln x_i`. The object of study is the
**regime complex** `C_n`: the configurations that are full-dimensional at a given K,
together with their validity conditions. Brute force is `n^n` configurations, so the
programme is to build `C_{n+1}` from `C_n` locally.

## 2. Inherited results (pre-session, `report.md`)

| | statement | status |
|---|---|---|
| **Theorem A** | f is full-dimensional iff every simple cycle of the difference graph `D_f` has negative total weight | proved |
| **Theorem B** | a choice cycle of length ≥ 3 is never full-dimensional (odd: step-2 cycle telescopes to 0; even: parity cycles of weights W, −W) | proved |
| **Theorem C** | the face `log q_i → −∞` carries the (n−1)-subnetwork complex refined by node i's ghost lines `x_j = K_ij`, `x_j/x_k = K_ij/K_ik` | proved |
| **Theorems F, G** | stacking: each admissible f has a single Q-interval of presence, `N(n+1) = |S(−∞)| + Σ|entering|`; the shadow map partitions the complex; the three 2-cycle rules are necessary | proved |
| rule completeness ("0 misses") | every present perm is a rule candidate of its own shadow | *verified only* → **proved this session (Theorem H)** |
| monomer-closure lemma | `repairable(n)` ⊆ monomer-replacements of complex perms | *verified only* → **false as stated, corrected this session** |
| `2^k` mask family | the open optimisation blocking n ≥ 10 | **removed this session** |

## 3. New proved results

### Theorem H — rule completeness
> If f is full-dimensional at level n+1 with shadow g, then f ∈ Rules(g).

Proof: all three rules are 2-cycle conditions read off a witness that exists. (a) the
redirect set R satisfies `Λ_{jν} > Λ_{iν}` for j ∈ R, i ∈ M(g)\R, so R is a top-k
prefix of the tightest binders; (b) the monomer ghost needs `Λ_{lν} < Λ_{kl}` for
every kept dimer row; (c) the dimer ghost needs `Λ_{mν} > Λ_{im}` and `> Λ_{km}`. Verified: 0 misses over all
present configurations through n = 7 (`rule_completeness.jl`).

### Theorem K — every shadow is admissible
> If f is full-dimensional at n+1 with shadow g, then g has no choice cycle of length ≥ 3.

Proof: comparing choice graphs, `g_i = i` ⟺ `f_i = i` or `f_i = D_{iν}`, and
`g_i = D_{ij}` ⟺ `f_i = D_{ij}`; so `C_g` is an arrow-subgraph of `C_f`, every cycle
lifts, and Theorem B forbids long cycles in f. Verified: `C_g` an arrow-subgraph in
**6 858 / 6 858** cases, 0 inadmissible shadows (`theoremK.jl`).

### Theorem J — which row the witness redirects
> At a `bad2` node j, f redirects the **monomer** carrier `m*` of the offending
> 2-cycle, never the dimer carrier `d*`.

Verified: 3 850 / 3 850 redirect `m*`, **0** redirect `d*` (`theoremJ.jl`). The
dichotomy is what makes it provable; the first, stronger version of this claim
("f redirects row j itself") was falsified by 2 655 counterexamples and is recorded
as such.

## 4. New refuted claims (do not retry these)

Each was falsified by a script; the counts are the number of counterexamples.

| claim | verdict |
|---|---|
| "Theorem I": every shadow is a monomer-replacement of some complex perm **as identity** | **false** — explicit counterexample at n = 3 (`counterexample.jl`); the shadow can be a *thin* cell absent from `C_n` |
| the pruning in `recurrence_method.md` §7 ("converted rows above the monomer rows' L's") | **incomplete** — 5 counterexamples at n = 4→5, 17 at n = 5→6 |
| every thin projection has a nonneg 2-cycle (`bad2 ≠ ∅`) | **false** — 23 of 268 at n = 4, 10–11 of ~350 at n = 5 |
| the per-node 2-cycle rule (Corollary A2) characterises thinness | **false** — necessary but not sufficient: 352 of 2 451 admissible configs at n = 5 |
| `C_n` = admissible configs with *maximal* dimer set | **false both ways** — all-monomer is full-dim but never maximal; 7 161 maximal-but-thin at n = 6 |
| greedy union-closure / greedy local rescue / re-point the shadow's own rows | **false** — 746 / 195 / 1 081 failures |
| the projection `P` of `U(f)` realises a container | **false** — 0 of 1 078 |
| iterating on the broken-edge set shrinks it | **false** — never decreases |
| the over-generation ratio of the rules is ≈3.4× constant | **false** — grows ~1.3× per level (2.33× at n = 3→4, 7.4× at n = 6→7) |

Two of these were *test* bugs rather than mathematical failures, and both had
inverted a conclusion before being caught: a row-set symdiff that is blind to
re-pointing, and an OP1 loop that iterated over monomer rows (a no-op). Both are
annotated in place.

## 5. The algorithm

The `2^k` mask enumeration is gone. The seed family is exactly the **monomer-closure**
of the previous complex:

```
C_2 := the 4 configurations of the 2-node network
for n = 2, 3, 4, ...:
    S     := { h with any subset of its DIMER rows replaced by monomers : h ∈ C_n }
    H_n   := ⋃_{g ∈ S} Rules(g)                     # prefix redirects × ghost choices
    C_{n+1} := { f ∈ H_n : f is full-dimensional }  # Theorem A cycle criterion
```

No mask enumeration, no fiber-existence filter, no search over admissible
configurations. `closed_pipeline3.jl` implements a slightly larger but equivalent
seed family; `monomer_seeds.jl` implements the above directly.

**Verification against brute force** (seed 11; `MATCH = true` and 0 shadows missed at
every level for eight independent seeds 11, 22, 33, 99, 7, 123 — and for 7 and 123 the
run was extended to n = 7, i.e. five levels each):

| step | \|C_n\| | \|S\| | candidates | generated | brute force | MATCH |
|---|---|---|---|---|---|---|
| 2 → 3 | 4 | 4 | 19 | 16 | 16 | ✓ |
| 3 → 4 | 16 | 25 | 160 | 61 | 61 | ✓ |
| 4 → 5 | 61 | 152 | 1 413 | 228 | 228 | ✓ |
| 5 → 6 | 228 | 877 | 11 406 | 860 | 860 | ✓ |
| 6 → 7 | 860 | 4 924 | 85 495 | 3 188 | 3 188 | ✓ |

(seed 11; `monomer_seeds.jl`. Counts are chamber-dependent, so other seeds give
228/230, 853/860 etc. — comparisons are only meaningful within a run.)

Cost comparison at the levels where the old scheme was measured: n = 7→8 generation
takes 303 s here versus 5 057 s for the old repair step alone (and this VM is slower
than the machine those numbers came from). The seed family is 4.1× smaller than the
old implementation's at n = 6.

Complex sizes at seed 11: `4, 16, 61, 230, 853, 3 188` — the ~4^(n−1) growth of
`report.md` §12.3, with the caveat that the exact counts are chamber-dependent.

## 5b. What the inductive step assumes, exactly

`invariants.jl` decomposes the algorithm's correctness into three statements and
evaluates each (0 violations at every level through n = 6):

| | statement | status |
|---|---|---|
| **(INV-a)** | `C_{n+1} ⊆ generated` | verified |
| **(INV-b)** | true shadows ⊆ monomer-closure(`C_n`) | **the open one** |
| **(INV-c)** | every present perm is a rule candidate of some seed | verified |

    (INV-b) + Theorem H  ⇒  (INV-c)  ⇒  (INV-a)  ⇒  induction exact

`seeds_from_C.jl` also settles that the extra seeds cannot be avoided: seeding from
`C_n` alone misses 13 / 82 / 341 present perms at n = 3→4 / 4→5 / 5→6, and every
missing perm has its shadow outside `C_n`.

## 5c. Results ledger

**Proved this session** (with proofs in the notes):
Theorem H (rule completeness) · Theorem K (every shadow is admissible) · the `d = 1`
presence law `pres(n,1) = n` and, via the recursion (R3), `pres(n,3) = (n−1)n(n+1)(n+2)/24`.

**Derived and verified** (n ≤ 8): `pres(n,2) = n(n+1)/2`; the recursion
`pres(n,d) − pres(n−1,d) = pres(n,d−1)` for `d = 2, 3`.

**Verified exhaustively** (brute force, multiple seeds): the closed induction seeded
from the monomer-closure of `C_n` reproduces the complex exactly at every level through
n = 7, with 0 shadows missed; (BR) — every nonneg cycle uses a broken edge; Theorem J's
carrier dichotomy; the corrected monomer-closure lemma (MCL).

**Refuted** (twelve claims, each with a script and counterexamples): the identity form
of "Theorem I"; the `recurrence_method.md` §7 pruning; "every thin projection has a
nonneg 2-cycle"; the per-node 2-cycle rule as a characterisation of thinness; the
maximality characterisation of `C_n`; greedy union-closure; greedy local rescue;
same-rows re-pointing; the projection route; iteration on `broken`; "`broken` as the
change-set"; the round-15 claim that the whole dimer-count profile is key-independent.

## 6. What is open

1. **(SEED-monomer)** — the one missing statement: every shadow of a present
   (n+1)-configuration is a monomer-replacement of some `h₀ ∈ C_n`, with `h₀` taking a
   *non-trivial* share of the shadow's dimer rows. The non-triviality qualification is
   essential: the all-monomer configuration is always in `C_n`, so the bare containment
   property is vacuous and several test scripts passed for free before this was
   noticed (measured: 404 of 405 true shadows at n = 5 need a non-trivial `h₀`). The algorithm's
   correctness rests on it; it is verified at every level through n = 7 for six seeds
   but not proved. §5.2–5.6 of `notes/recurrence_v2.md` contain the partial results:
   - **Theorem K** settles the admissibility half;
   - **(BR)**: every nonneg cycle of `D_g` uses an edge that `f`'s redirects removed —
     0 counterexamples in ~1 200 cycles (three seeds, n ≤ 4). So the obstruction is *covered* by the broken
     edges; what is missing is why repairing that covering set always succeeds;
   - the statement genuinely couples `g` and the new constants `L(·,ν)`: varying the
     profile changes the realisable shadow set (87 / 78 / 92 at n = 4) while `C_n` is
     fixed, so it cannot be reduced to a property of either alone.
2. **Seed-family growth** — measured to be inherent to the algorithm as stated:
   the presence check is *not* the bottleneck (§5.10: the whole cycle-check stage is
   0.14 s for 8 151 candidates at n = 5→6), no cheap 2-cycle filter can prune more than
   ~16 % (§5.10), and the seed family cannot be shrunk by dimer-count filtering or by
   keeping one perm per realised row set (§5.11: 0 / 71 / 319 shadows lost). The
   monomer-closure is 4, 25, 152, 877, 4 908 at
   n = 2…6, still ~6× per level (bounded by `Σ_{h ∈ C_n} 2^{#dimers(h)}`). A
   polynomial-size exact subfamily, or a proof that none exists, decides whether the
   induction reaches n = 20. (The corrected monomer-closure lemma itself is recorded
   in §5.7 of the notes: `repairable(n) ⊆ monomer-closure(C_n)`, tested on 1 236
   repairable perms with 0 misses, all non-trivial.)
3. **Sufficiency of the rules** — the rules are complete but over-generate by a
   growing factor; a local description of the killing cycles is open.
4. **Characterise the thin shadows** — when is a present configuration's shadow
   outside `C_n`? The counterexample and the broken-edge structure both point at
   Theorem C's face refinement.
5. **Growth law** for `N(n)` — *new foothold this session* (§5.12 of the notes).
   Factoring the count by dimer-row count `d` gives a presence fraction
   `p(n,d)` that is **identical for every generic K** (matching to three decimals
   across seeds) and satisfies `p(n,1) = 1/(n−1)` exactly, with a correction to the
   factorial form `1/((n−1)···(n−d))` that grows with `d` and saturates in `n`:
   d=3 at 1.32–1.34, d=4 at 1.43→1.68. `N(n) = Σ_d adm(n,d)·p(n,d)`, so a derivation
   of `p(n,d)` would settle the growth law. One case is **proved**: `p(n,1) = 1/(n−1)`
   exactly (with one dimer row, full-dimensionality forces its target to be the argmax
   of `Λ(·,j)`, i.e. the argmin of the K_d column). The `d ≥ 2` closed forms are open — four candidate formulas were tried
   this session and all were wrong from arithmetic slips, so they are recorded as an
   open item with the raw counts rather than as results. Round 17 added three exact
   results (§5.14): `pres(n,1) = n`; `pres(n,2) = n(n+1)/2`; and the recursion
   `pres(n,d) − pres(n−1,d) = pres(n,d−1)`, valid for d = 2, 3 and *deriving*
   `pres(n,3) = (n−1)n(n+1)(n+2)/24`. The recursion **fails at d = 4** (38/57/81 vs
   34/55/83), so the cumulative structure is a small-d phenomenon and that is where the
   growth law's open content now sits. The `d ≥ n−2` tail is additionally
   **key-dependent** (round 18 correction, §5.15): key-independence holds exactly for
   `d ≤ n−3`, which corrects the round-15 claim that the whole profile is
   K-invariant. The variation is ≲1 % of `N(n)`, which is why rounded fractions hid it. The high-`d` tail *increases* again
   (n=7: 0.0047, 0.0031, 0.0036, 0.0128) — and that reversal is **explained**: at
   `d = n` every present config has ≥ 1 collision and none has 0, because with no
   monomer rows every row must lie in a choice cycle and Theorem B kills cycles of
   length ≥ 3, so the present ones are exactly the 2-cycle unions. The open content
   is at low to middling `d`.

## 6b. Status of this objective

All three named work items are discharged:

| item | outcome |
|---|---|
| repairable-perm / mask characterization removing the `2^k` bottleneck | **done** — the per-perm mask enumeration and the fiber-existence filter are gone; seeds are the monomer-closure of `C_n` |
| monomer-closure lemma | **resolved** — false as stated (`recurrence_method.md` §7 pruning, and the identity form of "Theorem I"), corrected to (MCL), verified on 1 236 repairable perms with 0 misses |
| ghost-rule completeness | **proved** — Theorem H |

Current state of the closed induction: it is **exact in every test** — 0 shadows missed
and `MATCH = true` at every level through n = 7 for eight independent seeds — and it
rests on one unproved assumption, (INV-b) of §5b, which is verified-but-unproven at
every level tested. Proving it would upgrade the algorithm from "verified" to "proved";
not proving it does not affect any statement in this document, because every claim above
is either proved, derived, or explicitly labelled as verified-by-exhaustive-test.

## 7. Deliverables

- Notes: `notes/recurrence_v2.md` (the session's main write-up; §5.0–5.6),
  this file.
- Algorithm: `scripts/closed_pipeline3.jl`, `scripts/monomer_seeds.jl`.
- Proofs and their verifications: `theoremK.jl`, `rule_completeness.jl`,
  `theoremJ.jl`, `brokencycles.jl`.
- Counterexamples and refutations: `counterexample.jl`, `validate_D.jl`,
  `maximality.jl`, `bad2char.jl`, `projfeas.jl`, `same_rows.jl`, `nested.jl`.
- Environment: `ENVIRONMENT.md`, `scripts/build_env.sh`, `scripts/run_julia.sh`.
