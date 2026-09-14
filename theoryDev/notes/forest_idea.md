# The forest theorem: what the regime complex is made of

Standalone note on the combinatorial skeleton of competitive dimerization
regime complexes. Authoritative companion: `theoryDev/report.md`
(Theorems A, B, Corollary B1/B2). This file is self-contained.

## 1. Setup in one paragraph

n monomers A_1..A_n; dimers D_ij = A_i·A_j (i < j), one dissociation
constant K_ij > 0 per pair (the package's **dissociation** constant, so
K_ij small = binding tight), no homodimers. Conserved totals

    q_i = x_i + Σ_{j≠i} x_i x_j / K_ij.

A regime is a choice per row of the dominant term: a map f: [n] -> [n]
with f(i) = i ("row i is monomer-dominant") or f(i) = j ≠ i ("dimer
D_ij dominates row i"). The regime cell is the set of concentrations
where every choice is the dominant one; it is a polyhedron in
log-space (see `notes/competitive_dimerization.md`). A regime is
**full-dimensional** if its cell has an n-dimensional interior in
(log q)-space at some K.

## 2. The choice graph (no dimer nodes)

Draw one node per **monomer** and one arrow per row:

- monomer row i:      no arrow out of i (i is a *root*);
- dimer row i -> j:   arrow **i -> j**.

The arrow i -> j *is* the dimer D_ij: "row i dominates via monomer j".
Every node has out-degree ≤ 1, so following arrows from any node either
ends at a root or closes into a directed cycle. Components are therefore
of exactly three kinds:

1. trees rooted at a monomer row (no cycle),
2. a single 2-cycle i ⇄ j (possibly with trees feeding into it),
3. a cycle of length ≥ 3.

Kind (2) has exactly one 2-cycle per component (out-degree ≤ 1), and a
2-cycle i ⇄ j means rows i and j both pick D_ij — a **collision**.

## 3. The theorem

> **A configuration is full-dimensional iff its choice graph has no
> cycle of length ≥ 3.** Equivalently: the full-dimensional cells of the
> regime complex are exactly the **forests** (kind 1); kind-2
> configurations are healthy cells of the u-space picture that flatten
> by one dimension per 2-cycle in q-space (collisions); kind-3
> configurations are never full-dimensional for *any* K.

Where the statement comes from (proof sketch, see report.md §4-5):

- Theorem A turns each row's dominance inequalities into weighted edges
  of a difference graph D_f on monomers + a dummy node 0 (weights are
  differences of the Λ_ij := −ln K_ij). The regime is full-dimensional
  iff every directed cycle of D_f has total weight < 0.
- Around a choice cycle i_1 -> i_2 -> ... -> i_m -> i_1, each row
  i_{a+1} contributes a "step-2" edge i_a -> i_{a+2} of weight
  Λ_{i_{a+1},i_a} − Λ_{i_{a+1},i_{a+2}}.
- m odd:  the step-2 edges close into one cycle whose weight
  telescopes to **0 identically** — a built-in tie for every K.
- m even: they form two parity cycles with weights W and −W, so at
  least one is ≥ 0 for every K.
- Hence any cycle of length ≥ 3 is excluded by Theorem A for all K.
- A 2-cycle does not produce a step-2 edge (no self-loops), so nothing
  is forced; it is "merely" two identical rows in the regime matrix
  P_f, i.e. nullity 1.

## 4. Counting: Cayley

The acyclic choice graphs are rooted forests on n labeled monomers.
Adding a virtual super-root connected to every tree root gives a tree
on n+1 labeled vertices, so by Cayley:

    #{forests on n nodes} = (n+1)^(n−1).

Checks against the package:

    n = 4:  5^3 = 125 forests,  + 93 with 2-cycles  = 218 admissible
    n = 5:  6^4 = 1296 forests, + 1155 two-cycle-only = 2451 admissible

The package's central enumeration returns exactly these sets
(256 − 38 = 218 at n=4, etc.), so its output is provably complete:
nothing is missed and everything excluded is provably thin.
Nullity bookkeeping (report.md Corollary B2): nullity of the regime
matrix = number of choice 2-cycles (n = 5: 1296×0, 1080×1, 75×2).

## 5. Why this matters (what the forest buys)

1. **Two-stage structure.** The forest is K-independent: it tells which
   cells *can* exist (the skeleton of the complex). Theorem A then
   decides, via cycle-weight signs, which forests are *realized* at a
   given K. All K-dependence lives in stage two.
2. **No brute force.** Candidate cells are n^n configurations by
   enumeration but only ~(n+1)^(n−1) forests — and forests are
   *generated* directly (Prüfer codes, roots + subtrees), not found by
   scanning n^n.
3. **Counting data explained.** Generic-K full-dim counts
   4, 16, 61–62, 228–229 sit well inside the forest bounds
   5, 16, 125, 1296, suggesting the observed ~4^(n−1) growth is a
   fraction-of-forests effect (open: report.md §12.3).
4. **Language for the next theorems.** Walls should become *forest
   moves* (a config switches on/off across a wall; the net ±1 law is a
   statement about such moves), and restriction to a boundary face
   (Theorem C) deletes a node from every tree — so the forest skeleton
   is the natural carrier of the P2/P4 generative program.

## 6. Status and provenance

- **New in what sense?** Rooted forests and Cayley's formula are
  classical (19th century). What is new is the *identification*:
  "full-dimensional regimes of the competitive dimerization complex =
  rooted forests on the monomers, with 2-cycle collisions as the thin
  strata" — discovered in this investigation (Theorem B of report.md),
  proved via the difference-graph telescoping of §3, and confirmed
  against the package's enumeration.
- **Proved:** the exclusion direction (no cycle ≥ 3, Theorem B).
- **Verified numerically:** the converse (every forest / 2-cycle
  configuration is realizable for suitable K) — this is what makes the
  package's 218 / 2451 exactly complete; a constructive proof is open.
- **Open:** the fraction-of-forests formula for N(K) at generic K
  (report.md §12.1, 12.3).

## 7. Related files

- `theoryDev/report.md` — Theorems A, B, C; walls; counting.
- `theoryDev/notes/theory_core.md` — difference graph and presence
  formula (pre-correction version).
- `theoryDev/scripts/criterion.jl` — cycle-criterion implementation;
  `n4_checks.jl`, `validate_theory.jl` — the verifications behind §4.
