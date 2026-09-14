# Verification report: 2026-09-11 theory update (closed induction)

An **independent re-check** of the session's update (`fa6faae`, `7ed2f73`, `8b21711`),
carried out on a different machine and toolchain (native macOS Julia 1.12.3 + a fresh
project environment, not the WSL env of `ENVIRONMENT.md`). Every number below was
recomputed here; nothing is copied from the session's own output.

Verdict in one line: **the load-bearing results reproduce exactly, but one of the two
"refutations" that motivated §4–§5 of `notes/recurrence_v2.md` is wrong, and the `d = 3`
closed form of §5.14 is wrong.** The errors are in the prose of the notes, not in the
algorithm or in the verification scripts.

Reproduce everything with the wrapper, from `theoryDev/scripts`:

```bash
./run_julia.sh check_shadow_inconsistency.jl 11   # the §4 counterexample, decided
./run_julia.sh check_theoremI_fixed.jl            # (I-identity) vs (MCL), 6 seeds
./run_julia.sh check_prescounts.jl 10 11          # pres(n,d), n <= 10
./run_julia.sh check_presence_laws.jl 8 11        # (R1) (R2) (R3) and closed forms
```

---

## 1. What reproduces (the core of the update)

| claim in the update | where | recomputed here |
|---|---|---|
| Theorem H: every present config is a rule candidate of its own shadow | §3, WORK_REPORT §3.3 | 0 misses at every level tested |
| Theorem K: every shadow is admissible; `C_g` an arrow-subgraph of `C_f` | §5.0 | **6 858 / 6 858**, 0 inadmissible |
| Theorem J: at a `bad2` node `f` redirects `m*`, never `d*` | §5.3 | **3 850** redirect `m*`, **0** `d*` |
| the closed induction seeded from the monomer-closure is exact | §5.6 | `MATCH = true`, only trivial misses, levels 2→3 … 5→6 (seed 11): `|C|` 4, 16, 61, 228 and `|S|` 4, 25, 152, 877 with 0 shadows missed |
| (MCL): repairable(n) ⊆ monomer-closure(C_n) | §5.7 | **1 236** repairable, all non-trivial, **0 misses** (6 seeds × n ≤ 5) |
| (BR): every nonneg cycle of `D_g` uses a broken edge | §5.2/§5.6 | 258 thin projections, **1 184** nonneg cycles, **0** without a broken edge (3 seeds, n ≤ 4; the "~1 200" of the WORK_REPORT is the cross-seed total) |
| package cross-check B1/B2 | `xcheck_package.jl` | package perms 25/218/2451 = theory admissible; nullity `[9,16]`, `[3,90,125]`, `[75,1080,1296]`; set equality true in all three |
| key-independence boundary `d ≤ n−3` | §5.15 | `pres(6,4)` = 122/120/120, `pres(6,5)` = 237/234/236, `pres(7,5)` = 441/436/436 across seeds 11/22/33 — the correction is right |
| (R1) `pres(n,1) = n`, (R2) `pres(n,2) = n(n+1)/2` | §5.14 | exact for n = 3…10 |

The three new theorems and the removal of the `2^k` step are solid: the proofs in §3 and
§5.0 check out line by line (both are 2-cycle conditions read off the witness, and the
arrow-subgraph argument is immediate), and their exhaustive verifications reproduce.

## 2. Error 1 — the §4 counterexample refutes less than it claims

`notes/recurrence_v2.md` §4 exhibits f = [1,5,10,7] at n = 4 with shadow g = [1,4,3] and
concludes:

> "So `ĝ(f)` is a *thin* n-cell absent from `C_3`, and **it is not obtained from any
> element of `C_3` by monomerising rows** — the only candidate would be `[1,4,3]` itself,
> which is not in `C_3`"

The first half is true, the second half is false, and the "only candidate" reasoning is
the error. Deciding it directly (`check_shadow_inconsistency.jl`, seed 11):

```
g = [1,4,3]   in C_3: false    in monomer-closure(C_3): true
h in C_3 that g is a monomerisation of:
    [1,4,5]  [1,4,6]  [4,4,5]  [4,4,6]  [5,4,5]
```

`g` has exactly one dimer *row* (row 2); the candidates do **not** have to share that row
set — `[1,4,5] ∈ C_3` has dimer rows {2,3}, and monomerising row 3 gives g exactly.
That is what "monomer-replacement of a dimer row" means, and it lands in the closure.

Check it by hand: for `[1,4,5]` (row 2 = D_12, row 3 = D_13) the collapsed difference
graph has exactly the edges `0→1 (−0.5805)`, `2→0 (0.5805)`, `2→1 (3.1475)`,
`3→0 (1.7141)`, `3→1 (4.2811)` — node 1 is a sink and 0 has no outgoing edge, so there
are no cycles at all and it is full-dimensional. Monomerising row 3 deletes `0→1` and
creates the edge `1→0 (1.7141)`, the positive 2-cycle that makes g thin. `[1,4,6]` works
the same way (its longest cycles carry −3.1475).

Two further details of §4's example are wrong, and both are cosmetic:

1. **The column convention in the prose is shifted by one level.** The notes say "at
   n = 3 the dimers are columns 4, 5, 6 = D_12, D_13, D_23" and then write the n = 4
   witness as `[1,5,10,7]` meaning "row 2 picks D_12, row 3 D_13, row 4 D_23". In the
   code (`build_D`, `extend_g`, `all_configs`) a level-m config has m cells and cell
   `c > m` is `le(m)[c−m]`; at n = 4 the code's columns are `5..10 =
   D_12, D_13, D_14, D_23, D_24, D_34`, so **read literally `[1,5,10,7]` means row 2
   D_12, row 3 D_23, row 4 D_13** — a different (also present) configuration from the one
   the prose describes. Its shadow is `[1,4,3]`, which is what the notes report, so the
   printed example is self-consistent under the code convention and only the prose
   translation is off: the notes' own reading "row 3 = D_13, row 4 = D_23" is the vector
   `[1,5,6,8]`, whose shadow is `[1,4,5]` — a member of `C_3`.
2. `validate_D.jl` compares "the subgraph of D_f induced on {0,1,2,3}" with D_g, which
   only lines up under the shifted convention.

None of this touches the algorithm: the scripts that matter (`monomer_seeds.jl`,
`mcl.jl`, `rule_completeness.jl`, `theoremK.jl`, `xcheck_package.jl`) all read their
configs back with `le(m)[c−m]` consistently.

### The empirical resolution

Running the convention-correct version over the same six seeds and n ≤ 6
(`check_theoremI_fixed.jl`):

```
(I-identity) is shadow(g) itself in C_n?   FAILS: 1 236 distinct shadows outside C_n
(MCL)        is shadow(g) a monomerisation of some C_n element?  HOLDS: 0 outside
```

So the session's *conclusion* — that the identity form of "Theorem I" is false while the
monomer-closure is a sufficient seed family — is confirmed. What is wrong is the claim in
§4 that "the closure itself is incomplete": that claim is exactly (MCL) negated, and (MCL)
holds in this data. §4 also contradicts §5.6, which reports the monomer-closure seed
family as exact with 0 misses. **§5.6 is the correct side of that contradiction**; §4's
"closure is incomplete" sentence should be deleted, and the productive statement is "the
identity form fails, the closure survives".

This also means the pivot in §5 (to the admissible-superset family `H_n`) was not needed:
`S = monomer-closure(C_n)` alone is what `monomer_seeds.jl` tests, and it is exact. §5.6
already says so; §5's framing now reads as a detour that a wrong counterexample caused.

## 3. Error 2 — the `d = 3` closed form of §5.14 is wrong

§5.14 claims, as a **proved** result (`(R3)` "verified at every available n", then
"derives"):

> `pres(n,d) − pres(n−1,d) = pres(n,d−1)` for d = 2 and 3, hence
> `pres(n,3) = (n−1)n(n+1)(n+2)/24`.

Direct counts (`check_prescounts.jl`, seed 11, deduplicated configs) give
`pres(n,3) = 6, 19, 34, 55, 83, 119, 164, 219` for n = 3…10. Against that:

| n | measured | `(n−1)n(n+1)(n+2)/24` (notes) | `C(n+2,3) − 1` (correct) |
|---|---|---|---|
| 4 | 19 | 15 | 19 |
| 5 | 34 | 35 | 34 |
| 6 | 55 | 70 | 55 |
| 7 | 83 | 126 | 83 |
| 8 | 119 | 210 | 119 |
| 10 | 219 | 495 | 219 |

The recursion fails at its **first** step: the deltas are `13, 15, 21, 28, 36, 45, 55`
at n = 4…10 against `pres(n,2) = 10, 15, 21, 28, 36, 45, 55`. So the recursion holds
exactly for **n ≥ 5**, the first step is off by 3, and the base value the notes used is
wrong: `pres(3,3) = 6`. Summing with the correct base gives

> `pres(n,3) = C(n+2,3) − 1 = (n+1)n(n−1)/6`, for every n ≥ 3

(`pres(3,3) = 6`, then +13, +15, +21, +28, … reproduces 19, 34, 55, 83, 119, 164, 219).

(The notes' expression is `C(n+2,4)`, the fourth-diagonal binomial instead of the third —
a one-off arithmetic slip of exactly the kind §5.14/§5.16 warn about, and it was recorded
as a proved result without a direct count.)

Two knock-on corrections:

- §5.14's closing line "The present counts at `d = 2` are `C(n,2)` = 1, 3, 6, 10, 15,
  21, 28" is wrong on both the formula and the numbers: the direct counts, the §5.14
  table itself and (R2) all give `pres(n,2) = n(n+1)/2 = 6, 10, 15, 21, 28, 36, 45, 55`
  at n = 3…10.
- §5.15's consequence list says the §5.14 results "are unaffected — … and
  `pres(n,3) = (n−1)n(n+1)(n+2)/24` … were verified across seeds". `pres(n,1)` and
  `pres(n,2)` are in the stable regime and are fine; the `d = 3` formula is not a result
  at all.

The `(R3)` failure at `d = 4` that the notes report (38, 57, 81 vs 34, 55, 83) is
therefore not the *first* failure: `d = 3` already fails below n = 5.

## 4. Smaller items

- **§5.16's `pres(9,4) = 490`** does not match the direct count here, **487**, while
  every neighbouring value does (seed 11: 27, 66/67, 121, 204, 322, 487; seed 22:
  120, 203, 322). Worth re-running `d4n9.jl`.
- **Reproducibility quirk.** `pres(5,4)` came out 65, 66 and 67 in three runs reported
  in this session (`keydep.jl` 65, `presences.jl` 65, `check_prescounts.jl` 66, an early
  scratch run 67), all at seed 11 from the same code path. Whatever the cause, it is a
  chamber/genericity artifact of the sampled `K`, not a theory result, and it is the same
  phenomenon §5.15 documents at `d ≥ n−2` — but note it appears at n = 5 too, where §5.15
  says all cells are stable. Counts in the `d ≥ n−2` tail should be quoted as intervals,
  not single numbers, and any use of a tail value should be traced to one script run.
- **`ENVIRONMENT.md` is WSL-specific.** The scripts run unchanged on a native macOS
  Julia 1.12.3 with a fresh project env (`Pkg.develop` the repo + `StatsBase`, `Graphs`,
  `Polyhedra`, `JuMP`, `Clarabel`); `--compiled-modules=existing` is needed on a
  read-only depot. No script needed editing except the two new checks below.

## 5. Bottom line

- **Solid:** Theorems H, K, J; the `2^k` removal; the induction's exactness; (MCL) as an
  empirical statement; the package cross-check B1/B2; (R1), (R2); the key-independence
  correction of §5.15. The algorithm `monomer_seeds.jl` implements is correct as far as
  any test here can see, and its one open assumption is still (INV-b).
- **Wrong in the notes:** §4's "the closure itself is incomplete" (and the column
  convention in its prose example); §5.14's `d = 3` recursion and closed form and its
  `C(n,2)` line; §5.15's list of unaffected results; §5.16's `pres(9,4)`.
- **Unchanged by this check:** the honest open item is still (INV-b)/(SEED-monomer), and
  with §4 corrected the natural target is the *monomer-closure* form, not the
  admissible-superset family `H_n`.

Scripts added by this check (kept, since they are the evidence):

| script | what it decides |
|---|---|
| `check_shadow_inconsistency.jl` | the §4 example, both column conventions; closure membership; per-seed shadow census |
| `check_theoremI_fixed.jl` | (I-identity) vs (MCL) over 6 seeds, convention-corrected |
| `check_prescounts.jl` | `pres(n,d)` for n ≤ 10 by enumeration with dedup, plus closed-form checks |
| `check_presence_laws.jl` | (R1), (R2), (R3) at d = 2, 3 and candidate forms |
