# Plan: reaction polyhedra theory for competitive dimerization networks

## 0. Scope and standing assumptions (Stage 1)

- Family: n monomers A_i; dimers D_ij = A_i·A_j for i < j only.
  **No homodimers in Stage 1** (per discussion): exactly one binding
  constant K_ij per pair (dissociation constant: K small = tight),
  no x_i^2 self-monomials in any row, a unique K_D
  in the 2-node reference, and a smaller ranking space (nC2 constants).
  Homodimers are a Stage-2 extension: one extra monomial per row and n
  extra constants in the ranking.
- Regimes and conditions are the reaction-polyhedra (tropical/log-linear)
  objects computed by the package; "the solution of the network" = the
  regime complex (cells + validity conditions + singular strata) in
  log-q space at fixed K.
- Goal: obtain regimes and conditions of the n-node network by *applying
  principles*, not by enumeration (enumeration dies at n ~ 10; n = 100 is
  hopeless by construction).

## 1. The four principles (hypotheses to promote to theorems)

| id | principle | content | status |
|----|-----------|---------|--------|
| P1 | Normalization | all conditions are affine in (log x, log q, log K); scaling K's merely translates log space, so the complex is invariant in K-normalized coordinates. n=2 reference: (log(t_A/K_D), log(t_B/K_D)) | known for n=2; needs general definition for n>=3 (T1) |
| P2 | Restriction | on the face {log q_i -> -inf} the n-complex restricts to the (n-1)-complex of the subnetwork with node i and its dimers deleted, K's unchanged | observed for n=3; theorem needed (T2) |
| P3 | Sorting classes | relabeling S_n acts on K-orderings; the organizing index is the total order of {log K_ij} up to relabeling. n<=3: a single class (all orderings related by "rotations") — matches the known fact | known for n<=3; n=4 has 30 classes, first nontrivial case (T3) |
| P4 | Wall-crossing | K-space is cut by hyperplanes {log K_ij = log K_kl} into order-chambers; crossing a wall = swapping two adjacent K's in the order. The question: what does the regime complex do under one adjacent swap? Hope: a *local mutation* (flip), so all complexes are generated from one representative by a finite set of rules — this is the "relationships between the relation sets" | completely open (T4) |

P1+P2 fix the boundary data of the complex (the subnetwork complexes);
P3+P4 fix the interior organization. The generative claim (M5) is that
these four principles *determine* the complex: regime count, incidence,
and conditions readable off (boundary data + K-order class), no
enumeration.

## 2. Target questions

| id | question | status |
|----|----------|--------|
| T1 | Canonical coordinates (P1): define the normalized log-coordinates for n >= 3 such that (a) they reduce to (log(t/K_D)) pairs at n=2 and on every axis-face, (b) the complex is translation-invariant | open |
| T2 | Restriction theorem (P2): precise statement + proof (tropical specialization or direct monomial argument) | proof needed |
| T3 | K-order classes (P3): orbits of the total orders of K_ij under S_n; canonical forms; counts. n<=3: 1 class; n=4: 30; n=5: 10!/120 = 30240 (needs canonical generation) | n=4 computable now |
| T4 | Wall-crossing structure (P4): chamber adjacency graph of the K-arrangement; per-class complex types; the mutation of the complex under an adjacent swap; locality of that mutation | open — the central question |
| T5 | Generative construction: assemble the n-complex from the (n-1) boundary complexes + the K-order class via the mutation rules; formula for the regime count and conditions | open |
| T6 | Singular strata (secondary): collision configs (two rows pick the same dimer) are the only rank-defect type in Stage 1; nullity = number of collisions? | plausible; verify on n=3,4 |

## 3. Concrete steps

### M1 — Formalize the model (done in notes/competitive_dimerization.md, keep updated)
Setup, dominance configurations f: [n] -> [n], regime matrices P/P0,
viewer potentials w_ij := log x_j − log K_ij =: log x_j − Λ_ij, conditions as
hyperplane comparisons, standing no-homodimer assumption.

### M2 — Small-n write-ups and the n=4 catalog
- n=2: the 4-regime + singular-line table in normalized coordinates
  (already known; write it canonically).
- n=3: full write-up: single sort class; the 3 axis-faces are 2-node
  complexes; interior regimes; singular configs (note file).
- n=4: for each of the 30 K-order classes, compute the regime complex
  with the package (`find_all_vertices!` / neighbor graphs), record:
  (i) the combinatorial type per class (does it collapse below 30?),
  (ii) the *mutation diff* between complexes of adjacent classes
  (adjacent-swap pairs) — first evidence for the locality in P4.

### M3 — Prove P2 (restriction)
Route: direct monomial substitution per regime, or the tropical
"specialization commutes with tropicalization" argument. Verify
numerically for n=4,5 along faces.

### M4 — P4 wall-crossing theorem
Using the n=4 mutation catalog: derive the local flip rule(s); state
and prove the exchange lemma; extend the claim to n=5 sampled classes.

### M5 — Generative construction (the payoff)
Algorithm: input = K-order class + boundary complexes; output = full
n-complex. Implement as a check-based generator; verify against
enumeration for n<=5 (all/sampled classes), then use at n=10, 100.

## 4. Deliverables

- `notes/` — formal write-ups, one topic per file.
- `notes/tables/` (later) — canonical regime tables: one row per
  (K-class; regime) = (dominance config; P, P0; conditions; region).
- `scripts/` (later) — n=4 catalog, class canonicalization, mutation
  checker, generative generator (M5).
- Verification protocol: every claimed proposition checked against
  `find_all_vertices!` / `assign_regime_qK` / `qK2x` for the n it covers.

## 5. Long-term hooks (not foreground)

- Toric vocabulary: regime complexes as tropical polytopes / secondary
  fan structure; possibly a matroid behind the incidence matrix.
- Exact vs polyhedral gap: validity domain of the log-linear
  approximation (kept out of Stage 1).
- SISO scenario structure: sorted-K classification of path behavior.

## 6. First steps for this session

1. Confirm P1-P4 as the shared vocabulary + the no-homodimer assumption.
2. Write the n=2/n=3 notes (M2 first two bullets).
3. Agree on the n=4 experiment spec, then run it (M2 third bullet).
