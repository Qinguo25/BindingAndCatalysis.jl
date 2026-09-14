# Regime classification by choice-forest structure

Status: discussion note + experiment spec. The structural facts in §4 are
hand-derivations pending numeric confirmation; the census experiment in §7
is specified but not yet run. Companion notes: `report.md` (Theorems A–G),
`notes/theory_core.md`, `notes/stacking_recurrence.md`.

## 0. Purpose

Classify regimes by the combinatorics of their choice forest so that

1. the number and type of K-conditions of a regime, and
2. its contribution to the regime count N(K),

can be predicted from a coarse combinatorial profile, without solving the
constraint system for every regime.

The starting observation: the topology of the constraint graph D_f is
determined by the choice forest f alone — K assigns the edge weights, but
never changes which arrows exist. So any classification of forests is a
classification of the condition topology.

## 1. The three graphs (naming convention)

| graph | nodes | edges | determines |
|---|---|---|---|
| binding graph | monomers 1..n | all pairs D_ij, weight Λ_ij := −ln K_ij | ambient network; K-profile lives on it |
| choice forest (choice map) | monomers 1..n | i → f(i) for dimer rows | possible vs impossible (Theorem B); nullity = #2-cycles |
| constraint graph D_f | monomers + dummy 0 | dominance arrows, weights ±Λ, Λ_ik−Λ_ij | present at which K (Theorem A) |

Division of labor:

- the choice forest decides whether a configuration can ever be
  full-dimensional (acyclic + 2-cycles) and how degenerate it is
  (nullity = number of 2-cycles);
- the constraint graph produces the K-conditions (one per simple cycle)
  and is built from the forest + K.

Do not conflate the two cycle notions: *choice cycles* live in the
choice forest; *difference cycles* live in D_f. A choice cycle of
length ≥ 3 forces an identically-zero-weight difference cycle (the
Theorem B step-2 mechanism).

## 2. Notation

For a configuration f:

- dimer row i → p(i) = f(i): row i picks D_{i,p(i)};
- monomer rows: f(i) = i; their nodes are the ROOTS;
- monomer row i: edges j → 0 with weight +Λ_ij for all j ≠ i;
- dimer row i → j: edges 0 → j (−Λ_ij) and k → j (Λ_ik − Λ_ij) for
  all k ≠ i,j (dictionary of Theorem A).

Derived data:

```
R      = root set (monomer rows)
T      = target set: nodes j with at least one child (f(i) = j)
D(j)   = { i : f(i) = j },  d(j) = |D(j)|     (merge degree)
```

## 3. Two cycle families

**Through-0 (bound-type).** For j ∈ T and a root r ∈ R with r ≠ j:
the arrow 0 → j (from a row i ∈ D(j), weight −Λ_ij) and the arrow
j → 0 (from monomer row r, weight +Λ_rj) close a 2-cycle

```
weight = Λ_rj − Λ_ij < 0   ⟹   K_ij < K_rj
```

"the dimer targeting j must bind j more tightly than every root does" (the A2
node rule). With parallel edges collapsed to the max weight (Corollary
A2), the binding comparison is: min_{i ∈ D(j)} K_ij < max_{r ∈ R, r≠j} K_rj.

**Avoiding 0 (cross-type).** Cycles made only of k → j arrows, hence
only dimer-vs-dimer comparisons. Their weights are sums of differences
Λ_ik − Λ_ij (sum-wall type; not reducible to pairwise orderings in
general). Minimal source: a MERGE — two rows targeting the same node —
which can make a target both a source and a sink.

Example (n = 4): rows 1 → 3, 2 → 4, 4 → 3 (root 3; below).
Cross 2-cycle 3 ↔ 4:

```
3 → 4  from row 2→4 (k=3):  Λ_23 − Λ_24
4 → 3  from row 1→3 (k=4):  Λ_14 − Λ_13
total: Λ_23 + Λ_14 − Λ_13 − Λ_24 < 0
```

## 4. Structural facts

1. **All-monomer forest.** T = ∅: no 0 → j arrows; no cycles; no
   conditions; present for every K.

2. **Star at a unique root.** All dimer rows point at r, and r is the
   only monomer row. Then T = {r}, and for the only target r there is
   no root r' ≠ r, so no j → 0 return; D_f has no cycles. No
   conditions; present for every K. (The "star" case of the
   classification idea, in correct form.)

3. **Chain 1 → 2 → 3 (n = 3), root 3.** T = {2,3}, R = {3}:

```
bound:  0 → 2 → 0        weight Λ_23 − Λ_12       ⟹  K_12 < K_23
3-cycle: 0 → 3 → 2 → 0   weight Λ_13 − Λ_12       ⟹  K_12 < K_13
```

   (verified by hand; matches the f = (2,2,3) example in
   `report.md`/script cross-checks.)

4. **Merge example (n = 4): rows 1 → 3, 2 → 4, 4 → 3, root 3.**
   T = {3,4}, R = {3}, D(3) = {1,4}, D(4) = {2}.

```
bound at target 4:  0 → 4 → 0  weight Λ_34 − Λ_24   ⟹  K_24 < K_34
(no bound at target 3: root 3 is the target itself)
cross 2-cycle:      3 ↔ 4      weight Λ_23 + Λ_14 − Λ_13 − Λ_24
```

   The cross cycle is a genuine sum-wall-type condition: it does not
   telescope and is not a pairwise ordering.

Consequence: conditions arise from (target, root) pairs and from
merges; the all-monomer and star-unique-root forests are
conditionless.

## 5. Profile statistics

Original idea (user): classify by "how many rows pick each node" —
the multiset {d(j)}. Refinement needed, because the profile forgets:

1. the root set R (a single root removes the bound returns at itself);
2. the identities in D(j) (an arrow j → j' is absent exactly when j is
   the row targeting j'; merges matter by identity, not just count);
3. depth/path structure of the trees (longer cycles come from paths).

Candidate classifier tuple:

```
( |R|, |T|, { d(j) : j ∈ T }, depth profile of the forest, merge pattern )
```

The labeled forest determines D_f exactly; the open question is
whether the cycle structure factors through a coarser tuple.

## 6. Open questions / conjectures

- C1 (profile determinism). Is the number (and type split: through-0
  vs cross) of simple cycles of D_f a function of the candidate tuple
  of §5? Measure: find the smallest counterexample. If true, refine
  until a minimal complete classifier emerges.
- C2 (condition count). Number of IRREDUNDANT K-conditions per regime
  (facets of its presence cone) as a function of the cycle set.
  Related to the open problem "irredundant subset of the 108 forms".
- C3 (bound-cycle count). Number of parallel distinct bound 2-cycles:
  for each j ∈ T, one per pair (i ∈ D(j), r ∈ R \ {j}), subject to
  parallel-edge collapse. Check exact count formula numerically.
- C4 (count contribution). Whether the contribution of a forest class
  to N(K) is class-wise predictable (N(K) = Σ over classes of a local
  count), which would give the missing closed form.
- C5 (recurrence link). The shadow map of `notes/stacking_recurrence.md`
  erases exactly the new-node choices; classifying by shadow type may
  be the natural computational form of this classification.

## 7. Census experiment (spec, to implement)

Script: `scripts/classify_census.jl` (n = 4, 5).

For each admissible configuration f (choice-acyclic + 2-cycles; the
package iteration `row4`-style option sets can be reused):

1. compute R, T, {d(j)}, depth profile, merge pattern;
2. build the D_f topology and enumerate its simple cycles (DFS with
   visited set; split counts into through-0 and cross);
3. form the cycle weight vectors (integer forms in Λ_e);
4. compute the number of irredundant forms by LP redundancy test
   (or exact pairwise-implied test at these sizes);
5. group by the candidate tuple; test C1/C2 (determinism) and locate
   the smallest counterexamples.

Cross-checks:

- cycle counts vs a brute-force adjacency-matrix cycle enumeration;
- per-config presence cone vs the package's C_qK LP at random generic
  K (as in the existing verification protocol);
- sums of fibres reproduce N: 61/62 (n=4), 228/229 (n=5).

## 8. Status

| item | status |
|---|---|
| graph naming and division of labor (§1) | settled convention |
| all-monomer, star, chain, merge facts (§4) | hand-derived; numeric check pending |
| bound vs cross split (§3) | structural, exact |
| profile determinism (C1) | open — experiment specified |
| irredundant condition count (C2) | open |
| count contribution (C4) | open |
