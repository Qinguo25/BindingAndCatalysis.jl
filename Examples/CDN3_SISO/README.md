# CDN3 SISO: function types of the fully connected 3-monomer dimerization network

## Network

3 monomers (A, B, C) and all 6 dimers (AA, BB, CC, AB, AC, BC), i.e. 6
binding reactions:

| reaction | dissociation constant (from `N log x = log K`) |
|---|---|
| A + A ↔ AA | `K_AA = A² / AA` |
| B + B ↔ BB | `K_BB = B² / BB` |
| C + C ↔ CC | `K_CC = C² / CC` |
| A + B ↔ AB | `K_AB = A·B / AB` |
| A + C ↔ AC | `K_AC = A·C / AC` |
| B + C ↔ BC | `K_BC = B·C / BC` |

Conserved totals:

```
tA = A + 2AA + AB + AC
tB = B + 2BB + AB + BC
tC = C + 2CC + AC + BC
```

**SISO setup:** input = `tA` (from `-∞` to `+∞` in log space), output = one
dimer concentration. There are 62 binding regimes and 376 SISO paths along
the `tA` axis; every path is realizable (nonempty condition polyhedron).

## What a "function type" is here

Along a path (the sequence of regimes crossed as `tA` grows), the
reaction-order (RO) of the output w.r.t. `tA` — the log-log slope
`d log(dimer)/d log(tA)` — is constant inside each regime. The deduplicated
sequence of reaction orders is the qualitative shape of the response curve.
Its sign pattern defines the **function type** (monotonicity class):

- `+` = increasing, `-` = decreasing, `0` = flat,
- `+Inf` / `-Inf` = vertical tangent through a singular regime (same sign),
- `NaN` = degenerate singular segment (treated as flat).

## Results (see `function_types_summary.md` for the full table)

| output | # shapes | function types | typical shapes |
|---|---|---|---|
| AA | 5 | monotone increasing | `[2,1]` (slope 2 → 1, keeps growing) |
| AB, AC | 16 | increasing then flat | `[1,0.5,0]`, `[1,0]` (saturates at tB / tC) |
| BB, CC | 32 | flat then decreasing; flat then increasing then decreasing; flat then increasing then flat then decreasing | `[0,-2,-1]`, `[0,1,-1]`, `[0,1,0,-1]` |
| BC | 21 | flat then decreasing | `[0,-0.5,-1]`, `[0,-1]` |

Highlights:

- Outputs that **contain A** (AA, AB, AC) are always increasing; AB/AC
  saturate (end slope 0) while AA keeps growing (end slope 1, since each AA
  consumes two A).
- Outputs that **do not contain A** (BB, CC, BC) start flat and end
  decreasing.
- **BB and CC are nonmonotone**: 13 of their 32 shapes go
  *flat → increasing → decreasing*. Mechanism (see the `[0,1,-1]` path
  `(A,BC,C) → (AA,BC,C) → (AA,BC,AC) → (AA,AB,AC)`): increasing `tA` first
  pushes C into AC, which releases B from BC (free B rises → BB rises),
  until AB formation dominates and free B drops again.
- BC is always monotone decreasing (it is the BC sink itself that dominates
  `tB`; there is no intermediate regime that releases both monomers).

The `+Inf` entries come from paths crossing singular (nullity-1) regimes,
e.g. when tA crosses the value where two species of one total are exactly
tied.

## Files

- `cdn3_siso.jl` — the analysis (run with
  `julia --project=Examples Examples/CDN3_SISO/cdn3_siso.jl`)
- `function_types_summary.md` — generated enumeration table
- `cdn3_siso_curves.svg` — generated figure: exact SISO curves of all six
  dimers on the slice `tB = 0.1, tC = 1, K_AA = 0.2, K_BC = 3e-4, other K = 1`,
  colored by the exact regime along each curve. The BB panel shows the
  flat → increasing → decreasing bump (regime sequence
  `(A,BC,C) → (AA,BC,C) → (AA,BC,AC) → (AA,AB,AC)`, matching the `[0,1,-1]`
  reaction-order profile).
- `type_curves.jl` — one exact curve per monotonicity function type
  (`julia --project=Examples Examples/CDN3_SISO/type_curves.jl`). For each
  type a parameter point closest to `tB = tC = K = 1` is found by LP inside
  the type's path polyhedron; the BB bump type uses a hand-designed symmetric
  slice (`tB = 0.3, tC = 1, K_AA = 1000, K_BB = K_AB = 1, K_CC = 10,
  K_AC = 0.3, K_BC = 0.0056`) so its rise and fall are equal on both sides of
  the peak.
- `monotonicity_type_curves.svg` — generated figure, one square panel per
  function type, colored by exact regime.
