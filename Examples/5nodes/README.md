# 5-Node CDN: Function-Type Atlas and Coiled-Coil Monomer Mining

End-to-end guide: (A) a complete analysis of the dose-response **function types** of a
5-monomer competitive dimerization network (CDN5), and (B) a strategy + runnable pipeline
for **mining concrete coiled-coil peptides** (from the NGB2H paper,
[Nat. Commun. 2023](https://www.nature.com/articles/s41467-023-38697-x)) whose pairwise
affinities realize the design profiles found in (A).

- **A. Pattern analysis** — built on `BindingAndCatalysis.jl` (this repo).
- **B. Monomer mining** — built on the paper's processed data:
  - `NGB2H-main/` — code + supplementary tables (measured interaction scores, peptide sequences)
  - `41467_2023_38697_MOESM14_ESM/` — Source_data.xlsx (per-figure processed data)

---

## TL;DR

1. CDN5 (5 monomers, 15 dimers incl. homodimers) has **6,852 binding regimes** and
   **643,826,544 input→output regime paths** along the tA axis.
2. For a heterodimer output (e.g. BC) with a monomer (tA) as input, the response
   collapses to **4 function types** once flats are ignored:
   `dec`, `inc→dec` (peak), `inc→dec→inc→dec` (double peak), `dec→inc→dec` (valley).
   Random-parameter Monte Carlo (200/200 samples) and 100% profile feasibility confirm the enumeration.
3. Each type has explicit **K_d requirements** (dissociation-constant inequalities) —
   Section "K requirements per function type".
4. An **expressiveness search** asked: can ONE fixed set of K_ds realize several function
   types just by re-tuning expression levels? Within plausible ranges
   (log₁₀ K ∈ [−3, 2], log₁₀ totals ∈ [−2, 2]), numerically verified single profiles
   realize **up to 2 of the 4 types** (e.g. {peak, double-peak} or {peak, valley} or
   {dec, valley}); polyhedral screening suggests 3–4 may be possible only in narrow regions
   that did not survive numeric verification (see caveats).
5. All expressive profiles share one **structural signature**: a strongly interacting
   C–D–E triangle (C–E, D–E always tight; C–D usually tight), a B–E (or B–C) strong
   interaction, **B–D orthogonal**, weak homodimers, and an A monomer that binds mainly to D.
6. Mining the NGB2H libraries against this signature yields candidate peptide 5-tuples
   (Section B.4) that match the orthogonal parts but lack the required dynamic range —
   they are seeds for the iCipa iterative design loop, not finished designs.

> **Follow-up**: real experiments sweep the inducer over a limited range — the observable
> function is a **crop** of the holistic function. With a fixed 2-decade input window,
> a single K_d profile realizes up to **6 distinct functions** by expression-level tuning,
> and the best mined coiled-coil set realizes **5**. See
> [`CROP_FUNCTIONS.md`](CROP_FUNCTIONS.md).

---

## A. Function-type atlas for CDN5

### A.1 Model

Five monomers `A..E`. Every pair dimerizes reversibly (5 homodimers + 10 heterodimers):

```
A + A <-> AA      K_AA = [A][A]/[AA]
A + B <-> AB      K_AB = [A][B]/[AB]
...
```

Totals (expression levels) are the control knobs:

```
tA = A + 2AA + AB + AC + AD + AE
tB = B + 2BB + AB + BC + BD + BE
...
```

Free concentrations `x` solve `N log x = log K` together with `L x = q`
(`N`: 15 × 20 stoichiometry matrix; `L`: totals matrix). In each binding *regime*, one
dominant species per total is selected; the regime polytope = the dominance inequalities
`C_qK log(q,K) + C0_qK ≥ 0`. SISO analysis: sweep `tA` from −∞ to +∞; the response is the
sequence of regimes crossed (a path in the regime DAG), and the log-log slope
(reaction order) of the output w.r.t. tA is constant per regime
(`H[output, tA]`, see `BindingAndCatalysis._calc_RO_for_single_path`).

> Model construction, regime enumeration, path enumeration and profile classification are
> in `scripts/cdn5_partA.jl` (the `BindingAndCatalysis` package from the repo root).

### A.2 Enumeration results

| quantity | value |
|---|---|
| binding regimes | 6,852 |
| SISO DAG (tA axis) | 2,160 sources, 1 sink, 29,929 edges |
| source→sink regime paths | **643,826,544** |
| unique response profiles, output = A or AA | 9 |
| unique response profiles, output = AB/AC/AD/AE | 12,542 |
| unique response profiles, output = BC/BD/BE/CD/CE/DE | 27,179 |
| unique response profiles, output = B/C/D/E or BB/CC/DD/EE | 65,152 |

Function-type counts (monotonicity sign sequences, flats kept):

| output | # function types |
|---|---|
| A, AA | 1 (monotone inc) |
| AB, AC, AD, AE | 4 (`inc→flat`, `inc→flat→inc→flat`, …) |
| BC, BD, BE, CD, CE, DE | 28 (all `flat→…→dec` shaped) |
| B, C, D, E, BB, CC, DD, EE | 556 |

Ignoring flats (collapse `0`s, then collapse consecutive equal signs), every profile is an
**alternating ±1 sequence**. For the non-A heterodimers:

| inc/dec pattern | # regime paths |
|---|---|
| `[-1]` monotone decreasing | 333,823,192 |
| `[1, -1]` peak | 228,828,600 |
| `[1, -1, 1, -1]` double peak | 62,743,040 |
| `[-1, 1, -1]` valley | 18,431,712 |

(The A-heterodimers only ever increase: `[1]`.)

### A.3 Validation

1. **Exact enumeration**: path counts per profile sum exactly to 643,826,544 for every output.
2. **Random Monte Carlo**: 200 random parameter sets (log K, log totals ∈ [−1, 1], tA swept
   10⁻³…10⁵), numeric trajectories classified by the same rule → all 200 patterns are in
   the predicted set (177 × dec, 23 × peak; zero unexpected).
3. **Feasibility sweep**: all 169,273 unique profiles pass the polyhedral (prism) path test.
   Caveat: the prism test is *necessary but not sufficient* — the interface crossings must
   also occur in tA order; ~half of randomly chosen paths fail this stronger test, but every
   function type has orderable realizations, each verified numerically (Section A.5).
4. All four patterns were realized explicitly at concrete parameter points and confirmed
   with exact regime-interval chaining + full numeric trajectories.

### A.4 K requirements per function type

Representative minimal parameter regions (totals freely chosen; the conditions are linear
inequalities in log(totals, K)). Full inequality sets for 12 orderable paths are in the
artifacts of `scripts/cdn5_bc_kreq3.jl`; the dominant features:

| pattern | mechanism | key K_d relations (sufficient, representative) |
|---|---|---|
| `[-1]` monotone dec | A captures B into AB without ever boosting BC | `K_AB ≥ 0.5·K_AA`; `K_BB·K_BE ≥ 2·K_BD·K_DE`; `K_CE·K_DD ≥ 2·K_CD·K_DE` |
| `[1,-1]` peak | A first titrates other monomers (releasing B → BC rises), then consumes B | `K_AD ≤ K_BD`; `K_AE ≥ 2·K_AA`; `K_AC ≥ K_AB`; `K_CE ≤ K_CD`; `K_BE ≤ 0.5·K_DD` |
| `[1,-1,1,-1]` double peak | two successive waves of B release | `K_AA·K_BX ≥ 2·K_AC²` (X = B,D,E); `K_AE ≥ K_AB ≥ K_AC` |
| `[-1,1,-1]` valley | B starts sequestered, is displaced mid-range, then consumed | `K_BE ≤ K_BD`; `K_BE ≤ 0.5·K_DD`; `K_AE ≥ 2·K_AA`; `K_AB·K_BC ≤ 0.5·K_AC·K_BB` |

Example verified realization, `[1,-1]` peak:
`log(tB,tC,tD,tE) = (−3.15, −3.15, −0.96, −1.75)`,
`log K = (AA 3.72, AB 5.0, AC 3.65, AD −2.87, AE 1.52, BB 0.03, BC −0.72, BD −4.77, BE −2.54, CC −0.20, CD 0.66, CE −5.0, DD 1.48, DE −1.91, EE 0.92)`
(K order: AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE; verified numerically, sweep tA = 10⁻⁸…10⁸).

### A.5 Expressiveness: one affinity profile, many functions

Question: fix **one** K_d profile; vary the expression levels (tB…tE within 10⁻²…10²);
how many of the 4 function types can the BC output realize?

Pipeline (`scripts/cdn5_partA.jl` + `scripts/cdn5_numconfirm.jl`):

1. **Path library**: 300 regular-regime (nullity 0), orderability-checked paths per pattern.
2. **Necessary screen**: K-projections of the path polytopes (Fourier–Motzkin, totals
   eliminated) → 500k random K profiles scored by pattern membership.
3. **Hill-climbing** on the necessary-count, **exact ordering-LP confirmation**
   (interface crossings ordered along tA), then
4. **Numeric verification** — the arbiter — full trajectory + regime assignment at
   LP-generated witness totals.

Result: the ordering-LP confirmed 8 candidate profiles (one "4/4"), but numeric
trajectories — which resolve the true crossing order, something the LP does not — verified
at most **2/4 per profile**:

| profile | dec | peak | double | valley | verified |
|---|---|---|---|---|---|
| P1 | ✗ | ✓ | ✗ | ✗ | 1/4 |
| P2 | ✗ | ✓ | ✓ | ✗ | **2/4** |
| P3 (LP-4/4) | ✓ | ✗ | ✗ | ✗ | 1/4 |
| P4 | ✗ | ✓ | ✗ | ✗ | 1/4 |
| P5 | ✗ | ✗ | ✗ | ✗ | 0/4 |
| P6 | ✗ | ✓ | ✗ | ✓ | **2/4** |
| P7 | ✗ | ✓ | ✗ | ✗ | 1/4 |
| P8 | ✓ | ✗ | ✗ | ✓ | **2/4** |

Best verified profiles (log₁₀ K, order AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE):

| profile | log₁₀ K | patterns (with witness totals log₁₀(tB,tC,tD,tE)) |
|---|---|---|
| P2 | `[0.06, 0.95, 0.34, −0.59, 0.86, 0.65, −0.65, −0.06, −2.03, −1.48, −1.72, −2.74, 0.04, −2.60, 1.39]` | peak `(−1.76, −1.86, −0.79, −1.86)`; double-peak `(−1.66, −1.63, −0.96, −1.31)` |
| P6 | `[0.18, 0.43, 1.22, −0.35, 0.72, −0.64, −0.61, 1.28, −2.56, −0.66, −0.90, −2.62, 0.98, −2.67, −1.19]` | peak `(−0.94, −0.97, −0.35, −0.94)`; valley `(−1.86, −1.79, −1.42, −1.33)` |
| P8 | `[0.06, 1.63, −0.59, −1.09, −0.23, −0.44, 1.74, 1.66, 0.15, 1.30, −1.24, −2.27, 1.14, −2.12, 1.07]` | dec `(−0.75, −1.91, −1.26, −1.91)`; valley `(−0.98, −1.47, −1.13, −1.15)` |

The LP-flagged 4/4 candidate (P3) fails numeric realization for 3 of 4 patterns: the
trajectory short-circuits through regimes the polyhedral test cannot foresee.

**Universal signature of expressive profiles** (shared by all 8):

- **C–E and D–E always very tight** (log K ≈ −2 … −3)
- **C–D tight** in most; **B–E (or B–C) tight** in most
- **B–D orthogonal** in the cleanest profiles (P6/P8: log K_BD ≈ +1.3 … +1.7)
- homodimers AA/BB/CC/DD weak (log K ≥ −1); A binds mainly **D** (moderate), weakly to B/C/E

> Caveats: results are for the box log K ∈ [−3, 2], totals ∈ [−2, 2]; expanding the box can
> only add realizations. The numeric arbiter used ~40 witness candidates per pattern per
> profile; a denser totals search could still find extra co-realizations.

---

## B. Mining coiled-coil monomers (NGB2H data)

### B.1 Data inventory

Processed data under `Examples/5nodes/`:

- `NGB2H-main/07_supplementary_files/tables/Table S5 Interaction Scores from all libraries.xlsx`
  — measured NGB2H scores, sheets `CC0_1`, `CC0_2` (O-peptides, complete 16×16), `CC1`
  (P-peptides, complete 20×20), `CCNG1` (748 peptides, 8,541 pairs), `CCmax`
  (790 peptides, 9,448 pairs).
- `NGB2H-main/07_supplementary_files/tables/Table S2 ...` — amino-acid sequences
  (1,672 entries, incl. all O/P/4H peptides).
- `41467_2023_38697_MOESM14_ESM/Source_data.xlsx` — per-figure source data (Fig. 2b/3e/4c
  interaction matrices; Fig. 3a combines measured `medRDboth` with `bcipa` predicted scores).
- `NGB2H-main/03_iCipa/data/mason.*.score` — precomputed iCipa/other scores for the 16
  mason peptides; `03_iCipa/models/` — iCipa Ridge models (need the `hepran` package to
  score *new* pairs locally; otherwise use the
  [iCipa web server](https://ajasja.github.io/icipa)).

**Score semantics.** `med (RNA/DNA)` is the median reporter-density ratio — the NGB2H
interaction readout; background ≈ 0.05–0.1 (non-interacting), strong interactions reach
≈ 1–11. `Interaction_score = log10(med RD)` is the table's log-score; higher = tighter
binding. It is a monotone (approximately log-linear) proxy of affinity ⇒ lower medRD ⇔
larger K_d.

### B.2 Target affinity profiles

From Section A.5 we mine against the **universal expressive signature**:

| role | requirement (in medRD terms) |
|---|---|
| C–E, D–E | strong (top tier) |
| C–D, B–E | strong |
| B–D | non-interacting (≈ background) |
| AA, BB, CC, DD | weak (≈ background) |
| E–E | at least as strong as the weak homodimers |
| A–D | moderate; A–B, A–C, A–E weak |

Scores are matched by (i) Spearman correlation between the 15-pair measured score vector
and each of the 8 expressive K-profiles (target affinity = −log₁₀ K), and (ii) soft
penalties for violating the class structure above (details in `scripts/mine_hubs2.py`).

### B.3 Mining methodology

1. **Build score matrices** (`scripts/assemble_data.py`): O-series (16×16 measured,
   averaged over replicates; 16×16 bcipa-predicted), P-series (20×20 measured), and the
   4H libraries (sparse; union of CCNG1 + CCmax, ~18k measured pairs over 1,535 peptides).
2. **Pool selection**: the O/P orthogonal designs are nearly all-background — they cannot
   supply graded multi-interaction patterns (best fit scores ≈ −1.5). The 4H libraries
   contain 9,262 pairs with medRD > 0.5 and 821 peptides with ≥ 3 strong partners — the
   productive pool.
3. **Hub search** (`scripts/mine_hubs2.py`): take the top-300 hub peptides (most strong
   partners) as candidate "A/B/C/D/E" carriers; enumerate 5-tuples (hub + 4 strong
   partners), impute unmeasured pairs as background (0.07), and score every label
   assignment (5! = 120) against all 8 target profiles with the consensus constraints.

### B.4 Mining results

**Bottom line**: the NGB2H libraries were designed for *orthogonality* (mostly-off
interaction matrices), so no 5-tuple reproduces the full expressive signature. The best
matches realize 1–2 of the required strong edges plus clean orthogonality — good **seeds
for the paper's own iterative iCipa design loop**, not finished designs.

Best measured 5-tuple (P-series, `CC1` sheet, all 25 pairs measured):

| role | peptide | sequence |
|---|---|---|
| A | **P6** | `SPEDKNAALKEEIQALEEENQALEEKIAQLKYG` |
| B | **P10** | `KNAQLKEENAALEEKIQQLKEKIQALKYG` |
| C | **P11** | `ENQALEQEIAQLEQEIAALEQKNAQLKYG` |
| D | **P3** | `DEIQQLEEEIAQLEQKNAALKEKNQALKY` |
| E | **P9** | `ENQALEQKNAQLKQEIAALEQEIAQLEYG` |

Measured `medRD` matrix (PAIR order AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE):

```
[0.067, 0.068, 0.059, 0.413, 0.141, 0.070, 0.075, 0.205, 0.167,
 0.067, 0.183, 0.195, 0.085, 1.646, 0.099]
```

vs. the expressive signature:

| requirement | achieved? |
|---|---|
| D–E strong | ✓ (1.65) |
| A–D moderate-strong | ✓ (0.41) |
| weak homodimers (AA…DD) | ✓ (all ≤ 0.085) |
| E–E ≥ weak homodimers | ✓ |
| C–E strong | ~ (0.20, below the ≥ 0.2–0.5 tier) |
| C–D strong | ~ (0.18) |
| B–E strong | ✗ (0.17) |
| B–D orthogonal | ~ (0.21, borderline) |

Runners-up: O-series `{A:O2, B:O16, C:O10, D:O12, E:O11}` — A–D = 2.65 (strong ✓),
B–E = 0.30, everything else background (the A-role and orthogonality are excellent; the
triangle is missing). P-series `{A:P4, B:P6, D:P7, E:P8, C:P9}` — C–E = 1.50 ✓,
B–E = 0.43 ✓, B–D = 0.20, homodimers ≤ 0.11 (two triangle edges + orthogonality).

**Expressiveness check of the best mined tuple**: mapping `medRD → log₁₀K` (several
global shifts) and running the Section A.5 numeric verification gives **0/4** function
types — the measured affinity spread (≈ 1 decade) is far below the ≈ 3–4 decades the
design profiles require (the CDN5 functions live on K-ratios like `K_BD/K_DE ≈ 10³`).
NGB2H `medRD` saturates around 1–10, so the required dynamic range is unreachable with
these peptides *as measured*.

**Recommended path to a working 5-monomer set** (this is exactly the paper's workflow):

1. Start from the runner-up sets above (they fix the hard part: orthogonality + clean
   homodimers + one or two specific strong edges).
2. Use **iCipa** (web: https://ajasja.github.io/icipa, or locally with the models in
   `NGB2H-main/03_iCipa/models/` + the `hepran` feature extractor) to *redesign* the
   remaining edges: strengthen C–E, C–D and B–E while keeping B–D off — the iterative
   design loop the paper demonstrates (their Fig. 4).
3. Alternatively, source the strong graded edges from a library with a wider dynamic
   range (e.g. the synthetic bZIP SYNZIP pairs, K_d ≈ 10⁻¹¹–10⁻⁶ M) and keep the NGB2H
   peptides for the orthogonal/weak roles.
4. Re-run the Section A.5 numeric verification on the resulting log₁₀K profile before
   ordering synthesis.

### B.5 Validating a candidate set

1. Expressiveness re-check: map the candidate's measured medRD to log₁₀ K via
   `logK = −log₁₀(medRD/0.05)` (shifted so the median lies in the design box) and run the
   numeric verification of Section A.5 (`scripts/cdn5_numconfirm.jl`).
2. Missing pairs: query the [iCipa web server](https://ajasja.github.io/icipa) with the two
   sequences (or train iCipa locally with `hepran` + `03_iCipa/models`).
3. Express the 5 peptides (typically as fused constructs with flexible linkers, following
   the NGB2H plasmid design in `07_supplementary_files/plasmids`), and confirm the key
   interactions by re-assay (the paper's Fig. 4 workflow).

---

## Reproducibility

Environment: Julia 1.12 with the repo's project (package `BindingAndCatalysis.jl`),
Python 3 with `pandas`, `openpyxl`, `numpy`, `scipy`.

```bash
# Part A — enumeration, expressiveness search, numeric confirmation
julia --project=. Examples/5nodes/scripts/cdn5_partA.jl
julia --project=. Examples/5nodes/scripts/cdn5_numconfirm.jl
julia --project=. Examples/5nodes/scripts/cdn5_bc_validate.jl   # random Monte Carlo validation

# Part B — data assembly and mining
python Examples/5nodes/scripts/assemble_data.py
python Examples/5nodes/scripts/mine_hubs2.py
python Examples/5nodes/scripts/mine_monomers2.py

# expressiveness re-check of a mined 5-tuple
julia --project=. Examples/5nodes/scripts/check_mined.jl
```

Intermediate artifacts (saved matrices, path libraries, witness files) are written next to
the scripts. The scripts hardcode absolute paths that must be adjusted per machine.

## Caveats

- "Function type" ignores flats; keeping flats gives the finer 28/556-class taxonomy.
- Feasibility = polyhedral path conditions + tA-ordering + numeric trajectory agreement;
  the numeric sweep (tA ∈ 10⁻⁸…10⁸) can truncate very late/early transitions.
- The expressiveness search is a screen + local search, not a global proof; the 2/4 result
  is an upper bound only within the explored regions.
- medRD is a cellular reporter readout, not a thermodynamic K_d: rank and ratio structure
  transfer, absolute values do not. All mined sets should be re-assayed before use.
