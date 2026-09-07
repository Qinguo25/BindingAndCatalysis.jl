# Crop Functions: 2-Decade Input Windows and the Expressive Power of Fixed Monomer Sets

Follow-up analysis to `README.md`. Real experiments sweep the inducer over a **limited
range**, not −∞…+∞. The observable dose-response is therefore a **crop** of the holistic
function (the full regime path): a window of width Δ (here **2 decades**, i.e.
Δ = 2 in log₁₀ tA) slid along the input axis. This note answers:

1. With a **fixed input range**, how many different functions can ONE K_d profile
   realize by tuning expression levels?
2. Does this change the recommended coiled-coil group?
3. Does cropping make the mined coiled-coil sets more expressive?

**Headline answers**: (1) up to **6 distinct functions** (inc, dec, peak, valley,
dec→inc, flat) from a single K profile; (2) **yes** — the ranking of mined 5-tuples
changes; (3) **yes** — the best mined set realizes **6 distinct crop functions** at a
single calibration (vs. 0/4 under the holistic measure).

---

## 1. The crop concept

At fixed parameters (K_ds, totals), the BC(tA) response is a chain of power-law segments;
each regime switch sits at a specific log₁₀ tA position `c_i`. Sweeping tA over a window
`[a, a+2]` shows exactly the segments intersecting that window. A **peak path** therefore
yields `inc`, `peak`, or `dec` depending on where the window lands — verified numerically
(P2 profile, one fixed (K, totals), window slid along the axis):

| window (log₁₀ tA) | observed crop |
|---|---|
| [−2, 0] | `(1,)` increasing |
| [0, 2] | `(1, −1)` peak |
| [1, 3] | `(−1,)` decreasing |

Note on scale symmetry: the equations are invariant under (x, q, K) → (λx, λq, λK), so
the window's absolute position is a free degree of freedom; here the window is fixed at
`[0, 2]` and everything else (totals, K scale) is varied instead.

**Method**: numeric trajectories (tA swept 10⁻⁶…10⁶, 800 points, regime assignment per
point), segments extracted with their log-tA ranges and log-log slopes; crop = the
sign-sequence (flats dropped, consecutive duplicates collapsed) of segments intersecting
`[0, 2]`. At each K profile, totals were sampled (LP witnesses for each holistic pattern +
uniform random in log₁₀ totals ∈ [−2, 2]²…); distinct crops collected.

## 2. Per-profile crop inventories (window = 2 decades)

| K profile | # crops | crops realized |
|---|---|---|
| P1 | 3 | inc, dec, flat |
| P2 | 4 | inc, dec, peak, flat |
| P3 | **6** | **inc, dec, peak, valley, dec→inc, flat** |
| P4 | 4 | inc, dec, peak, flat |
| P5 | 4 | inc, dec, peak, flat |
| P6 | 4 | inc, dec, peak, flat |
| P7 | 4 | inc, dec, peak, flat |
| P8 | 5 | inc, dec, peak, valley, flat |

**Answer to Q1**: with a 2-decade input range and fixed K_ds, expression-level tuning
realizes up to **6 distinct observable functions** — inc, dec, peak, valley, dec→inc, and
flat. The 6-crop profile is **P3**:

```
log10 K = [1.40, 0.61, 0.32, −0.26, 1.16, 1.93, −2.15, 1.93, −1.38,
           0.91, −1.56, −1.81, 1.26, −1.30, −0.08]
(AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE)
```

This is the same profile that failed to realize 3/4 *holistic* patterns numerically —
the crops come from sub-paths of its realizable trajectories. Cropping genuinely enlarges
the functional repertoire.

## 3. Mined coiled-coil sets under the crop measure

Each mined 5-tuple was mapped to log₁₀ K via `log K = −log₁₀(medRD) − s` and screened
(s ∈ {0.2, 0.6, 1.0, 1.4, 1.8, 2.2}; 150 random totals each; window `[0, 2]`). Results:

| 5-tuple (labels A…E) | # crops | crops |
|---|---|---|
| **P-runner** {A:P4, B:P6, D:P7, E:P8, C:P9} | **6** | inc, dec, peak, dec→inc, **valley**, flat |
| P-best {A:P6, B:P10, C:P11, D:P3, E:P9} | 4 | inc, dec, peak, flat |
| O-runner {A:O2, B:O16, C:O10, D:O12, E:O11} | 4 | inc, dec, peak, flat |

All crop sets are invariant across the calibration shifts s — the result is robust.

### Best set: P-runner — up to 6 crop functions at ONE calibration (s = 1.0)

With denser totals sampling (300 random samples per calibration), the P-runner set
realizes **6 crops** at window width 2 — including the valley — at a single calibration:

| crop | witness totals (log₁₀(tB, tC, tD, tE), s = 1.0, 1,000 random samples) |
|---|---|
| `(1,)` inc | (−1.165, −0.149, −1.223, 1.227) |
| `(−1,)` dec | (0.843, −1.742, −0.089, −1.289) |
| `(1, −1)` peak | (0.789, 0.938, 1.539, 0.247) |
| `(−1, 1)` dec→inc | (0.002, −0.290, 1.130, 0.797) |
| `(−1, 1, −1)` valley | (−0.054, −0.102, 0.708, 0.436) |
| `(0,)` flat | (1.159, 1.421, −0.800, 1.272) |

| role | peptide | sequence |
|---|---|---|
| A | **P4** | `DKIAQLKQKIQALKQENQQLEEENAALEY` |
| B | **P6** | `SPEDKNAALKEEIQALEEENQALEEKIAQLKYG` |
| C | **P9** | `ENQALEQKNAQLKQEIAALEQEIAQLEYG` |
| D | **P7** | `SPEDEIQALEEKNAQLKQEIAALEEKNQALKYG` |
| E | **P8** | `SPEDKIAQLKEENQQLEQKIQALKEENAALEYG` |

Measured `medRD` (PAIR order AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE):

```
[0.05, 0.059, 0.051, 0.107, 0.065, 0.067, 0.106, 0.195, 0.434,
 0.082, 0.165, 1.495, 0.099, 0.155, 0.102]
```

Window-width sensitivity of this set (300 random totals; counts are sampling lower bounds):

| window width (decades) | # crops | crops |
|---|---|---|
| 1 | 4 | inc, dec, peak, flat |
| 2 | 6 | + dec→inc, **valley** |
| 3 | 6 | same set |

### Answers to Q2 and Q3

- **Q2 (does the group change?)**: yes. Under the holistic measure the best set was
  P-best {P6, P10, P11, P3, P9}; under the crop measure the **P-runner** set
  {P4, P6, P7, P8, P9} wins (6 vs 4 crops), because its C–E (1.50) + B–E (0.43) + B–D-off
  structure yields well-placed switches that the 2-decade window can crop in six
  ways.
- **Q3 (more expressive under cropping?)**: yes, decisively. The same peptides that
  realized **0/4 holistic functions** now realize **6 distinct observable functions**
  at a 2-decade window — matching the best CDN5 design profile (P3). The NGB2H
  peptides are therefore adequate for crop-level function generation without redesign —
  the "flat" affinity profiles that the holistic analysis rejected are exactly what a
  short input window turns into a diverse function palette.

## 4. Is the crop window fixed? (methodological note)

**Yes.** Within every comparison above, the window `(x, 100x)` was held constant —
`log₁₀ tA ∈ [0, 2]` for *all* functions of that comparison; only the totals moved the
regime switches. The functions are therefore crops of the *same* input range.

The absolute value of `x`, however, is a unit convention, not a physical setting: the
binding equations are invariant under (x, q, K) → (λx, λq, λK), so placing the window
at `[a, a+2]` is exactly equivalent to keeping it at `[0, 2]` and rescaling K and totals
by `10^a` (equivalently, shifting the totals box by `−a`). Numerically verified
(P3 profile; P-runner mined set; 300 random totals each):

| window (log₁₀ tA) | P3 crops | P-runner crops |
|---|---|---|
| [0, 2] | 5 (6 with witness-guided sampling) | 6 |
| [−0.5, 1.5] | 4 | — |
| [−1, 1] | 3 | 5 |
| [−2, 0] | 1 (flat only) | — |

So the *width* (2 decades) is the physically meaningful constraint; the *position* of x
matters only relative to the switch positions, and a window sitting low on the axis (or,
equivalently, totals pinned high) sees fewer switches. The mined-set conclusions are
calibration-invariant (the crop set was constant across the `s` scan), the design-profile
counts are reported at the reference window `[0, 2]`.

## 5. Caveats

- Crop inventories are **sampling-based lower bounds** (150–400 totals per profile); a
  denser totals search could add crops.
- The window position was fixed at [0, 2] (scale freedom absorbed into K/totals); for a
  specific experiment with a fixed inducer range, the same math applies with the window
  shifted.
- The mined set's witnesses each use a single calibration s = 1.0 (medRD→K mapping); the
  medRD dynamic range still prevents the *valley* at width 2 and longer alternations —
  for those, run the iCipa redesign loop (see `README.md` B.4) or adopt SYNZIP-class pairs
  for the strong edges.
- Scripts: `scripts/cdn5_crops.jl` (per-profile crop inventories + didactic demo),
  `scripts/crops_mined.jl` (mined-set crop screening), `scripts/crops_witness.jl`
  (witness extraction at fixed calibration).

## 6. Are the required expression levels biologically plausible?

All witness totals were constrained to log₁₀ t ∈ [−2, 2] — i.e. 0.01×…100× of the K
scale — a deliberately generous "plausible" box. What matters biologically is (i) the
**spread** among the four proteins within one realization, and (ii) the absolute
concentrations once the K_d scale is calibrated.

**Minimal spread** found for each crop (250 random totals per crop; window [0, 2]):

| profile | crop | min spread (decades) | example totals (log₁₀ tB,tC,tD,tE) |
|---|---|---|---|
| P3 | dec | 0.42 | (−0.71, −1.09, −1.05, −1.13) |
| P3 | flat | 0.42 | (0.64, 0.53, 0.26, 0.68) |
| P3 | peak | 1.61 | (−0.23, −0.17, 0.90, −0.71) |
| P3 | inc | 1.04 | (−0.75, −0.80, −0.78, 0.24) |
| P3 | dec→inc | 2.21 | (−1.13, −1.56, 0.65, 0.63) |
| P3 | valley | 0.68* | (−0.75, −0.86, −0.18, −0.22) |
| P6 | peak | 0.50 | (−0.61, −0.21, −0.11, −0.51) |
| P6 | dec / flat / inc | 0.97 / 0.61 / 0.70 | — |
| P8 | dec / flat | 0.16 / 0.17 | (−1.3, −1.4, −1.4, −1.3) |
| P8 | valley / peak / inc | 1.17 / 0.48 / 0.99 | — |
| P7 | all 4 crops | 0.36–0.92 | — |
| P4 | all 4 crops | 0.23–0.75 | — |
| P5 | peak | 1.45 | — |
| P1, P2 | all crops | 0.16–1.33 | — |

(* valley witness from LP-guided sampling; rare under uniform sampling.)

**Mined P-runner set** (s = 1.0, 500 random totals per crop):

| crop | min spread (decades) | example totals |
|---|---|---|
| dec | **0.21** | (−0.95, −0.76, −0.74, −0.85) |
| flat | **0.27** | (1.19, 1.25, 1.46, 1.34) |
| peak | 0.64 | (−0.68, −0.67, −0.04, −0.53) |
| inc | 1.03 | (0.95, 0.89, 1.79, 0.76) |
| dec→inc | 1.94 (1.42 in the guided run) | (−0.56, 0.70, 1.39, 1.21) |
| valley | 0.81 (guided run; rare) | (−0.05, −0.10, 0.71, 0.44) |

**Verdict**: yes — the required expression levels are within a biologically plausible
range. 27 of 34 profile-crop realizations need the four proteins expressed within
**one decade of each other** (several within ~1.5×), and even the hardest crops need only
~2 decades (≈ 100–160× fold difference, achievable with strong/weak promoter pairs). The
mined P-runner set is especially gentle: dec and flat require essentially *equal*
expression of the four monomers.

**Absolute concentrations**: the model is scale-free (units = the K scale). Calibrating
the tightest mined pair (C–E, medRD 1.5) to a typical tight coiled-coil K_d ≈ 10 nM puts
all witness totals in the ≈ 2 nM–10 µM window, most below 100 nM — inside the reach of
standard inducible promoters (E. coli expression spans ~1 nM–10 µM). For precise
absolute numbers, calibrate medRD→K_d with the paper's medRD–Tm data
(`NGB2H-main/03_iCipa/DNA_00_ln_med_to_Tm.ipynb`).

Scripts: `scripts/crops_spread.jl`, `scripts/crops_spread_mined.jl`.

## 7. Reaction orders of the crop segments

The inc/dec labels are backed by genuine power-law exponents (the regime H-matrix
coefficients for the BC output): 0, ±0.5, ±1, −2. Per-segment values inside the window
`[0, 2]` (script `scripts/crops_ro.jl`):

**Design profile P3** — segment-by-segment (tA range, RO, fold change):

| crop | segments inside [0,2] | net |
|---|---|---|
| dec | 0.75d flat → **−2**×0.07d (×0.72) → **−1**×0.59d (×0.26) | ×0.19 |
| flat | flat only | ×1.0 |
| peak | 0.58d flat → **+1**×0.30d (×2.0) → 0.64d flat → **−1**×0.26d (×0.55) | ×1.09 |
| inc | 1.57d flat → **+1**×0.43d (×2.71) | ×2.71 |
| dec→inc | 1.15d flat → **−2**×0.31d (×0.24) → **−1**×0.30d (×0.50) → 0.14d flat → **+1**×0.10d (×1.27) | ×0.15 |
| valley | 0.27d flat → **−2**×0.60d (×0.063) → 0.65d flat → **+1**×0.05d (×1.12) → 0.20d flat → **−1**×0.23d (×0.58) | ×0.04 |

**Mined P-runner set**:

| crop | segments inside [0,2] | net |
|---|---|---|
| inc | 1.69d flat → **+1**×0.31d (×2.06) | ×2.06 |
| dec | 1.22d flat → **−0.5**×0.05d (×0.94) → **−1**×0.78d (×0.16) | ×0.16 |
| peak | 1.64d flat → **+1**×0.28d (×1.91) → 0.01d flat → **−1**×0.07d (×0.85) | ×1.61 |
| dec→inc | 1.26d flat → **−1**×0.12d (×0.76) → **+1**×0.26d (×1.82) → 0.36d flat | ×1.38 |
| valley | 0.84d flat → **−1**×0.12d (×0.76) → **+1**×0.24d (×1.74) → 0.75d flat → **−1**×0.05d (×0.88) | ×1.17 |
| flat | flat only | ×1.0 |

**Reading**: RO −2 = both B and C titrated (BC ∝ tA⁻², e.g. the P3 valley's 16× collapse
in 0.6 decades); −1 = one partner consumed; +1 = a partner released ∝ tA; −0.5 = one
partner decays like tA⁻⁰·⁵. The **downward** crops are the strongest (5–24×);
upward segments reach only ~2–3× at this window width because they occupy short ranges
(a full 2-decade +1 segment would be 100×). Borderline segments: P3 valley's middle
bump (×1.12) and the mined peak's truncated fall (×0.85). The flat crops are genuinely
flat (BC tracks neither free monomer).

## 8. Amplitude-aware re-ranking of coiled-coil sets (top 5)

Follow-up to the feedback that sign-only crops overstate expressiveness (a peak with a
tiny end-drop is really just an inc). Re-evaluated with **shape-aware significance**:

1. every non-flat segment (after merging same-sign sub-segments) must change BC ≥ 2×;
2. multi-phase crops must be **balanced**: smallest phase ≥ ⅓ of the largest (else the
   crop is reclassified as the dominant single-phase function);
3. per-crop hill-climbing over totals maximizes strength + balance.

All candidate sets re-screened (24 mined tuples + previous champions + design profiles,
250 random totals + 12 hill-climb steps per crop, window [0,2], calibration s = 1.0).
Every reported crop was then **verified segment-by-segment** (`scripts/amp_verify.jl`).

**Top 5 distinct mined sets:**

| rank | set (A,B,C,D,E) | # sig crops | total   (decades) |
|---|---|---|---|
| 1 | **P6, P10, P11, P3, P9** | 4 | 4.58 |
| 2 | **P5, P5SC1, P7, P8, P9** | 4 | 4.16 |
| 3 | **P5, P5SC2, P7, P8, P9** | 4 | 4.09 |
| 4 | **O1, O10, O3, O4, O5** | 4 | 3.77 |
| 5 | **O2, O16, O10, O12, O11** | 3 | 2.78 |

(Reference: design profile P3 reaches 6 significant crops, 8.07 decades total.)

Verified fold magnitudes (merged phases, window [0,2]):

| set | peak | dec | inc | flat |
|---|---|---|---|---|
| P6,P10,P11,P3,P9 | ×17 up, ×10 down | ×20 | ×11 | ✓ |
| P5,P5SC1,P7,P8,P9 | ×5 up, ×15 down | ×30 | ×6 | ✓ |
| P5,P5SC2,P7,P8,P9 | ×3.6 up, ×19 down | ×29 | ×6 | ✓ |
| O1,O10,O3,O4,O5 | ×4.4 up, ×12 down | ×20 | ×6 | ✓ |
| O2,O16,O10,O12,O11 | ×3.2 up, ×8.4 down | ×20 | — | ✓ |

Key segment mechanics: the rises are dominated by the RO **+2** regime
`(AD,BD,CD,AD,DE)` (B and C both released ∝ tA, so BC ∝ tA² — e.g. ×17 in 0.6 decades),
and the falls by the terminal sink `(AA,AB,AC,AD,AE)` (RO −1/−2, BC ∝ tA⁻¹…tA⁻²).
The `−2`-falling regime `(AD,AB,AC,AD,E/…)` gives the steepest drops.

Sequences of the new top sets:

| set | A | B | C | D | E |
|---|---|---|---|---|---|
| #2 | P5 `SPEDENAALEEKIAQLKQKNAALKEEIQALEYG` | P5SC1 `DENSQLEEKISQLKQKNSRLKEEIARLEY` | P7 `SPEDEIQALEEKNAQLKQEIAALEEKNQALKYG` | P8 `SPEDKIAQLKEENQQLEQKIQALKEENAALEYG` | P9 `ENQALEQKNAQLKQEIAALEQEIAQLEYG` |
| #3 | P5 | P5SC2 `DENARLEEKIRQLKQKNSQLKEEIQQLEY` | P7 | P8 | P9 |
| #4 | O1 `DKNAALKAENAALEYEIAALEAEIAALEG` | O10 `DKNAALKAENAALEYKIAALKAKIAALKG` | O3 `DEIAALEAKIAALKYENAALEAENAALEG` | O4 `DKIAALKAEIAALEYKNAALKAKNAALKG` | O5 `DENAALEAEIAALEYKNAALKAEIAALEG` |

Caveat: "significant" means every phase ≥ 2× and balanced within 3×; flat crops count as
neutral. A denser totals search or wider window would strengthen these further (the
excursions are bounded by where the switches can be placed by totals within [10⁻², 10²]).
