# Theory core: competitive dimerization regimes (formulas)

NOTE: authoritative and corrected version: `theoryDev/report.md`.
This file predates the final corrections (Theorem B step-2 mechanism,
chamber-dependent counts 61/62, 108 wall forms). It is ALSO written in the
old association-constant convention; the authoritative texts use the
package's dissociation constant K (K small = tight) with Λ := −ln K.

Notation: n monomers A_i; dimers D_ij (i<j), dissociation constants K_ij > 0.
Totals q_i = x_i + Σ_{j≠i} x_i x_j / K_ij (K = dissociation constant). Logs
u_i := ln x_i (base irrelevant). On the binding manifold, the dimer logs are
determined: u_ij = u_i + u_j − ln K_ij = u_i + u_j + Λ_ij.

## 1. Regimes and their conditions

A dominance configuration is a map f: [n] -> [n]:
f(i) = i (monomer row) or f(i) = j ≠ i (dimer D_ij dominates row i).

On the manifold, species-level dominance coincides with monomial-level
dominance, giving the conditions (one set per row):

    monomer row i:      u_j ≤ −Λ_ij                         (all j ≠ i)
    dimer row i -> j:   u_j ≥ −Λ_ij,  and
                        u_j − u_k ≥ Λ_ik − Λ_ij             (all k ≠ j)

Define the viewer potentials w_ij := u_j − ln K_ij = u_j + Λ_ij; then row i picks the
monomer iff max_j w_ij ≤ 0 and the dimer ij iff w_ij = max(0, max_k w_ik).
All conditions are comparisons of potentials at one node; the coupling
between rows is only through the shared u's (note w_ij − w_ji = u_j − u_i).

## 2. Difference graph and the presence formula

Fix f. Build the directed weighted multigraph D_f on nodes {0, 1, ..., n}:

    dimer row i -> j:   edge 0 -> j,  weight −Λ_ij
                        edge k -> j,  weight Λ_ik − Λ_ij         (k ≠ j)
    monomer row i:      edge j -> 0,  weight Λ_ij               (j ≠ i)

Each edge (a,b,w) encodes u_b ≥ u_a + w.

**Theorem A (presence formula).** At fixed K, the regime f has a
full-dimensional cell in u-space (equivalently in q-space, for regular f)
iff EVERY simple directed cycle of D_f has total weight < 0.

Proof: difference constraints are strictly feasible iff no cycle has
total weight ≥ 0. Necessity: a cycle with total C gives u ≥ u + C, so C > 0
infeasible, C = 0 degenerate (only equalities, codim ≥ 1). Sufficiency: if
every simple cycle has weight ≤ −γ < 0, the tightened system (add δ to every
edge with δ < γ/maxlen) has no nonnegative cycles, hence is feasible by the
classical difference-constraints theorem (Bellman-Ford); the solution then
satisfies the original constraints strictly. ∎

Consequences:

- (A1) The presence region in lnK-space is an open cone cut out by
  finitely many inequalities of the form Σ_e c_e Λ_e < 0 with integer
  c_e (one per simple cycle). The pattern is constant on the chambers of
  the arrangement of these "cycle hyperplanes" — which includes the
  ranking walls {Λ_ij = Λ_kl} AND higher walls (mixed cycles, e.g.
  Λ_13 + 2 Λ_23 = 3 Λ_12, see §4). Walls with coefficients beyond
  ±1 can cut ACROSS a ranking chamber: the ranking class alone does NOT
  determine the presence pattern in general.
- (A2, per-node bound formula) the 2-cycles 0->j->0 give: for every
  node j,  min_{i: f(i)=j} K_ij  <  max_{i: f(i)=i, i≠j} K_ij
  (K = K_d, so "smaller" = tighter: the dimer's K must be the column minimum,
  i.e. the dimer rows into j bind j more tightly than every monomer row does).
  Vacuous if one side is empty.
- (A3) Collapse to a simple graph: for the cycle test, parallel edges
  may be replaced by their maximum weight (worst case dominates).

## 3. Choice cycles: the structural degeneracies

Let C = {i : f(i) ≠ i} and φ(i) = f(i) the choice map. A choice cycle
i_1 -> i_2 -> ... -> i_m -> i_1 (row i_k picks dimer i_k i_{k+1}) creates
difference edges i_{k+2} -> i_{k+1} of weight Λ_{i_k,i_{k+2}} − Λ_{i_k,i_{k+1}}.

- m = 3 (triangle): the edges form the cycle i3->i2->i1->i3 with total
  weight 0 IDENTICALLY ⇒ never full-dimensional: the regime is the
  "balanced competition" thin cell (equalities forced; in q-space the
  diagonal ray log q_i = w). (n=3: the two cyclic perms.)
- m odd ≥ 5: the step-2 edges (i_a -> i_{a+2} from row i_{a+1}) form a
  simple cycle whose weight telescopes to 0 ⇒ never full-dimensional.
- m even: the step-2 edges split into two parity cycles with weights W
  and −W ⇒ for every K at least one is ≥ 0 ⇒ never full-dimensional.
  (See report.md, Theorem B.)

**Theorem B (corrected).** A dominance configuration is full-dimensional
for some K iff its choice map is ACYCLIC (the dimer choices form a forest
pointing into roots) AND its constraint system is consistent for that K.
Equivalently: the package's central enumeration (218 perms for n=4)
equals exactly the choice-acyclic configurations; the 38 excluded configs
contain choice cycles and are never full-dimensional (thin at best, on a
codim-≥1 wall).

## 4. Wall-crossing structure (P4)

The pattern changes only when a cycle weight crosses 0. The wall family:
- 2-cycles 0<->j (bound pairs): {Λ_ij = Λ_kl} — the ranking walls;
- mixed 2-cycles (bound + difference): e.g. for n=3, [4,4,3]:
  Λ_13 + 2 Λ_23 = 3 Λ_12 (mixed longer cycles exist too);
- SUM-walls from difference 2-cycles, e.g. [1,2,6,9] at n=4 contains the
  cycle 2<->1 of weight Λ_23 + Λ_14 − Λ_13 − Λ_24: the regime's
  presence depends on Λ_23 + Λ_14 vs Λ_13 + Λ_24 — a wall
  INSIDE a ranking chamber (K12 < K13 < K14 < K23 < K24 < K34).

**Consequence: the ranking class does NOT determine the presence pattern
in general.** The true chamber decomposition of lnK-space is the
arrangement of all cycle-weight hyperplanes (integer coefficients, |c| ≤
2 for short cycles), which is finer than the S_n-quotient ranking
arrangement. This is the precise meaning of "the relationships between
the relation sets".

## 5. Restriction to faces (P2, the user's degeneracy principle)

**Theorem C.** In the slice at fixed K, the face log q_i -> −∞ carries
the (n−1)-node subnetwork tessellation (node i and its dimers deleted,
K's unchanged) refined by node i's GHOST arrangement: the regime cells of
the subnetwork are cut along the curves where node i's dominance choice
switches, given in subnetwork coordinates by

    K_ij · x_j(g) = 1          and      K_ij · x_j(g) = K_ik · x_k(g)

with x(g) the dominant-monomial solution of the subnetwork regime g.
Positions of the ghost lines are functions of the ranking; the projected
(row-1..n−1) regime map equals the (n−1)-node map for every ranking.
(Verified n=3->2 numerically: exact point-counts match hand arithmetic,
see n3_n4_results.md §3.)

## 6. Counting

**Theorem D.** The number of regimes with nonempty interior in a generic
slice = #{ f : every simple cycle of D_f has weight < 0 } — evaluation
O(configs × cycles) instead of polyhedral enumeration. Known values
(class-invariant!):

    n=2:  4   (3 regular + the (C,C) collision)
    n=3: 16   (9 regular + 7 collision cells; 2 triangles thin)
    n=4: 62   (all 30 classes; verified = LP presence at generic reps)

At generic K, presence (any-dim) coincides with full-dimensionality: thin
cells live exactly on walls. Closed form of the count as a function of n
= open (candidates: the choice-forest structure).

Pattern equivalence: for n=4 the full-dim pattern is invariant under
adjacent swaps of the edge pairs {14, 23} and {24, 34} (the cycle weights
are symmetric in those pairs, and the antisymmetric conditions are
dominated in canonical position): 30 classes → 22 distinct patterns
(verified, 8 collapse pairs).

## 7. What the numerics confirmed (checks against the package)

- Theorem A validated EXACTLY against the package LP on all package
  perms, at both generic and degenerate reps: any-dim criterion == LP
  nonempty (62/62 at 10^0..10^5, 95/95 at ranks 1..6). n=3: 16/16
  match at each ranking, incl. [4,4,3] ⟺ K12 > max(K13, K23),
  [5,2,5] ⟺ K13 > K23, [5,2,6] infeasible via the 0⇄3 bound cycle.
- Triangle perms [4,6,5], [5,4,6] (n=3): zero cycle ⇒ thin ⇒ correctly
  absent from the package's asymptotic set (codim-2 faces).
- n=4: the package's 218 perms = exactly the choice-acyclic
  configurations; the 38 excluded configs all contain a directed cycle
  in the dimer-choice map (validated) and are never full-dimensional.
- Full-dim counts are class-invariant (62); patterns: 22 distinct with
  8 collapse pairs = adjacent swaps of {14,23} and {24,34}.
- Earlier catalog numbers (95 presence, 25 patterns, 5 collapses) were
  computed at rank-valued reps that sit ON sum-walls (degenerate); the
  corrected generic-rep numbers are 62 and 22 (8 collapses). The sum-wall
  lnK23 + lnK14 = lnK13 + lnK24 crossing [1,2,6,9]'s degeneracy was
  diagnosed by hand and by criterion.
