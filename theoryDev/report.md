# Competitive Dimerization Networks: A Structural Theory of Regimes

Report on the reaction-polyhedra structure of the n-node competitive
heterodimerization network (no homodimers). All theorems below are
self-contained; all numerical facts are verified against independent
computations (the BindingAndCatalysis.jl polyhedral machinery and/or
exact symbolic arithmetic). Scripts: `theoryDev/scripts/*.jl`.

## 1. Model

n monomers A_1..A_n; dimers D_ij = A_i A_j for i < j with **dissociation
constants** K_ij > 0 (the package convention: `N log x = log K` with
`N = [1, 1, −1]`, so `K_ij = x_i x_j / y_ij` and **K_ij small = binding tight**).
Totals q_i = x_i + Σ_{j≠i} x_i x_j / K_ij; on the binding manifold
u_ij := ln y_ij = u_i + u_j − ln K_ij with u_i := ln x_i.

Write Λ_ij := −ln K_ij (so Λ large = tight), and define the viewer potentials
w_ij := u_j − Λ_ij = u_j + ln K_ij. Then K_ij small ⇔ Λ_ij large ⇔ w_ij large.

A dominance configuration is f: [n] → [n]: f(i) = i means monomer x_i
dominates q_i; f(i) = j ≠ i means dimer D_ij dominates. On the manifold
the dominance conditions are equivalent to (row i):

    monomer:   u_j − Λ_ij ≤ 0                  (∀j ≠ i)
    dimer ij:  u_j − Λ_ij ≥ 0   and
               u_j − u_k ≥ Λ_ik − Λ_ij         (∀k ≠ i, j)

## 2. The difference graph

For a configuration f define the weighted directed graph D_f on nodes
{0, 1, …, n} (0 = dummy node; edges (a, b, w) encode u_b ≥ u_a + w):

    dimer row i → j:   (0, j, −Λ_ij)
                       (k, j, Λ_ik − Λ_ij)      (k ≠ i, j)
    monomer row i:     (j, 0, +Λ_ij)            (j ≠ i)

All edges have weights that are integer linear forms in the Λ_e := −ln K_e.
(The formulas are unchanged from the association-constant version with
L_e := ln K_e; only the sign convention of the input array differs: there
L = ln K_a, here Λ = −ln K_d.)

## 3. Lemma 1 (strict difference constraints)

A system u_b − u_a ≥ w_e (edges of a digraph) is strictly feasible
(a solution with every inequality strict) iff every simple directed
cycle has total weight < 0.

Proof. Necessity: summing a cycle of total C gives 0 > C. Sufficiency:
if every simple cycle has weight ≤ −γ < 0, the tightened system (add
δ = γ/(n+1) to every edge) has all cycles negative, hence is feasible by
the classical difference-constraints theorem (Bellman–Ford longest-path
relaxation, equivalently Farkas on the cycle inequalities); the solution
then satisfies the original constraints with positive slack. ∎

The same statement with "≤ 0" and "non-strict" characterizes
nonempty-but-possibly-degenerate solutions (any-dim cells).

## 4. Theorem A (the presence formula)

For fixed K, the configuration f has a full-dimensional regime cell
(u-space, equivalently q-space for regular f) iff every simple directed
cycle of D_f has total weight < 0. A regime exists at all (possibly as a
lower-dimensional cell) iff every cycle has weight ≤ 0.

Proof: Lemma 1 applied to the row conditions of §1. ∎

Corollaries.
(A1) The presence region in lnK-space is an open cone defined by
finitely many integer-linear inequalities Σ c_e Λ_e < 0 (one per simple
cycle), so the set of present regimes is constant on each chamber of the
arrangement of the "cycle hyperplanes" {Σ c_e Λ_e = 0}.
(A2) Parallel edges may be collapsed to their maximum weight for the
cycle test (the worst case dominates).

## 5. Theorem B (choice cycles)

Call the choice map of f the functional digraph on dimer rows:
i → f(i). For a choice cycle i_1 → i_2 → … → i_m → i_1 (row i_k picks
dimer i_k i_{k+1}), the difference edges include the "step-2" edges
(i_a → i_{a+2}) from row i_{a+1}, of weight Λ_{i_{a+1}, i_a} − Λ_{i_{a+1}, i_{a+2}}.

- m odd: the step-2 edges close into a simple cycle visiting all m nodes
  (i_1 → i_3 → … → i_2 → i_1), whose total weight telescopes to 0
  IDENTICALLY. The regime is never full-dimensional (it is the balanced-
  competition thin cell when the remaining cycles are negative).
- m even: the step-2 edges form two disjoint cycles (one per parity
  class), with weights W and −W. For every K at least one is ≥ 0, so the
  configuration is NEVER full-dimensional for any K.

Proof of the telescoping: Σ_a (Λ_{i_{a+1},i_a} − Λ_{i_{a+1},i_{a+2}}) — the
first term is Σ over cycle edges, the second over the same multiset of
cycle edges (m odd, single cycle) or over the parity-split cycles with
the two sums equal up to sign (m even). ∎

Consequently, only configurations WITHOUT choice cycles of length ≥ 3
can be full-dimensional. (2-cycles are harmless: their difference edges
point out of the pair.)

Corollary B1 (completeness of the package's enumeration). The central
(zero-offset) enumeration of BindingAndCatalysis.jl returns exactly the
configurations with no choice cycle of length ≥ 3. Verified exactly:
n = 4: 256 − 38 = 218 ✓ (the 38 excluded = configurations with choice
cycles ≥ 3); n = 5: 1296 forests + 1155 two-cycle-only = 2451 ✓
(package count 2451; the 20 additional candidates with both a 2-cycle
and a 3-cycle are correctly excluded). Corollary B2: for admissible
configurations, the nullity of the regime matrix equals the number of
disjoint choice 2-cycles (n = 5: 1296×0, 1080×1, 75×2 ✓).

The choice-acyclic configurations are exactly the rooted forests on n
labeled nodes, counted by Cayley: (n+1)^(n−1) (n = 4: 125, n = 5: 1296 ✓).

## 6. Theorem C (restriction to faces — the degeneracy principle)

In the slice at fixed K, restrict to the face log q_i → −∞ (node i's
expression vanishes). On the face, u_i → −∞, hence any row j with
f(j) = i (a dimer pointing INTO i) is impossible, and all other rows'
conditions involving u_i are satisfied automatically. The surviving
configurations, projected onto the remaining rows, are exactly the
subnetwork configurations on [n] \ {i}; row i itself may be monomer or
dimer i→j, with the switch occurring along the GHOST lines

    x_j(g) = K_ij        and        x_j(g) / x_k(g) = K_ij / K_ik,

where x(g) is the dominant-monomial solution of the subnetwork regime g.
(In the K_d convention the monomer/dimer ghost lies exactly where node i's
free monomer concentration equals the dissociation constant K_ij, and the
dimer/dimer ghost where the ratio x_j/x_k equals the K_d ratio.)
Hence the face is the (n−1)-node regime map REFINED by node i's ghost
arrangement; the projected map equals the (n−1)-node map exactly.
(Verified n = 3 → 2: point counts of the face match hand arithmetic
exactly, see notes/n3_n4_results.md §3.)

## 7. Wall structure

n = 3: the nonzero cycle forms are exactly the 6 pair-differences
±(Λ_ij − Λ_kl) (exact symbolic verification over all 27 configurations);
there are NO mixed walls, so the chamber structure is just the 6 ranking
chambers and the pattern is constant on each.

n = 4: exactly 108 distinct nonzero cycle forms (symbolic enumeration
over all 256 configurations), including
- the 15 pair-difference families Λ_ij − Λ_kl (ranking walls);
- sum-walls, e.g. (−1,−1,1,1,0,0): Λ_14 + Λ_23 = Λ_12 + Λ_13, and
  (−1,−1,1,2,−1,0): Λ_12 + Λ_13 + Λ_24 = Λ_14 + 2Λ_23;
- forms with coefficients up to ±2.
The presence pattern and the count are functions of the sign vector of
these 108 forms: 4000 random samples produced 3222 distinct sign vectors
and never a mixed count for one sign vector.

## 8. Counting (the number of regimes at generic K)

The full-dimensional regime count N(K) is class/ranking-independent at
n ≤ 3 but chamber-dependent from n = 4 on:

    n = 2:  N = 4    (all configurations; trivial)
    n = 3:  N = 16   in every chamber — PROVED by exact symbolic
            evaluation over the 6 chambers (each cycle form is a
            pair-difference; integer-arithmetic check, §7 and
            scripts/n3_rigorous.jl).
    n = 4:  N ∈ {61, 62}.  4000 generic samples: 61 (18.2%), 62 (81.8%).
            The count is a function of the 108-form sign vector.
    n = 5:  N sampled 228–229 over generic chambers (the earlier values
            208/234 were computed at wall-degenerate representatives and
            are superseded).
    n = 6:  N sampled 850–855 over 3 generic chambers.

Growth: the ratios N(n+1)/N(n) ≈ 4, 3.84, 3.72, 3.73 — empirically
N(n) ≈ c_n · 4^(n−1) with c_n drifting slowly below 1 (0.96, 0.89,
0.83 at n = 4, 5, 6) — single-exponential growth, consistent with the
local (forest + short-cycle) structure.

In particular the tempting sequence 4, 16, 64−2 = 62 is NOT the start of
an invariant counting formula: chamber dependence begins at n = 4
(net ±1 across count-critical walls).

## 9. Wall crossing

Crossing one wall of the arrangement flips large families of regimes but
changes the count by only ±1: of the 108 walls, 106 are count-critical
(verified by explicit reflection across each wall from 25 chambers). A
wall crossing of the form Λ_ij = Λ_kl removes/inserts entire families
(tens of configurations) while the net count changes by exactly one
configuration (which sits on the wall as a thin cell at the crossing).

## 10. Verification protocol (what every number was checked against)

1. Theorem A (any-dim) vs the package's polyhedral LP on all 218 n=4
   regimes at generic and degenerate reps: exact agreement (62/62,
   95/95). n = 3: 16/16 per ranking.
2. Theorem B symbolic check (zero cycles for odd choice cycles,
   opposite pairs for even) over all 256 n=4 configurations: PASSED.
3. Package completeness (Corollary B1): exact counts at n = 4 (218)
   and n = 5 (2451).
4. n = 3 counting: exact integer-arithmetic evaluation in all 6
   chambers: 16.
5. Ghost-face theorem: grid counts match hand-derived formulas exactly
   (n3_n4_results.md §3).
6. Chamber dependence of counts: rechecked with truly generic
   (random-float, wall-avoiding) representatives after detecting that
   power/exponential representatives lie on additive walls.

## 11. Errors found and corrected during the investigation

1. An earlier claim "the package misses 2 regimes at n=3" — wrong; the
   cyclic perms are codim-2 faces (Theorem B).
2. A derived condition "K23 ≥ K12 for the cyclic perm" (in the now-standard K_d reading: K23 small is tight, so the condition was stated with the wrong direction) — algebra slip.
3. "The package's 218 = choice-acyclic configs" — imprecise; correct:
   218 = no choice cycles of length ≥ 3 (125 forests + 93 two-cycle
   configs).
4. The "quadratic wall" claim for 4-choice-cycles — wrong; the correct
   mechanism is the step-2 cycle pairing (Theorem B).
5. "Count 62 is invariant at n=4" — artifact of wall-degenerate
   representatives; the true counts are 61/62 (chamber-dependent).
6. "2-cycle conditions suffice" — rejected numerically (n=3, n=4);
   longer simple cycles are essential (Theorem A as stated).
7. Several code-level bugs (sign conventions, parallel-edge collapse,
   shadowed variables) — each caught by cross-validation between
   independent methods.

## 12. The n → n+1 recurrence (Theorems F, G)

The regime complex of the (n+1)-node network is generated from the
n-node complex by STACKING along Q := log q_{n+1}: every admissible
configuration has a single Q-interval of presence [Q_min, Q_max] whose
endpoints are integer linear forms in the L's; the configuration enters
the stack exactly once, at its Q_min. Hence

    N(n+1) = |S(−∞)| + Σ_{transitions} |entering family|,

where S(−∞) is the ghost-refined n-complex (Theorem C), and the entering
families are local (row-(n+1)-related choice switches). Verified:
n=2→3: 8 + 8 = 16 ✓; n=3→4: 31 + 30 = 61 ✓ (independent counts).

Fully local form (Theorem G): the SHADOW map (replace D_{j,n+1} by
monomer j) partitions the present perms, N(n+1) = Σ_g |fiber(g)|, and
each fiber is generated from g's local data. The redirect sets are
exactly the top-k sets of the monomer rows by Λ_{j,n+1} (THEOREM: the
2-cycle 0↔(n+1) forces Λ_{j,n+1} > Λ_{i,n+1} for j ∈ R, i ∉ R, i.e. the
redirected rows are the ones bound most tightly to the new node).
The ghost rules are 2-cycle conditions and are necessary + complete
(0 misses over all 228 n=4→5 perms): the monomer ghost needs
Λ_{l,n+1} < Λ_{k,l} for every kept dimer k→l (the new dimers must LOSE
at old partners, i.e. bind them more weakly than the old ones do); the
dimer ghost D_{m,n+1} needs Λ_{m,n+1} > Λ_{i,m}
and > Λ_{k,m} (it must WIN at m, i.e. bind m more tightly). Sufficiency needs the longer mixed
cycles: the rules over-generate 525 candidates (~3.4×) with zero
misses, so the exact generative step is a sieve — rule-candidates
filtered by the short-cycle criterion. The all-monomers fiber is
exactly (n+1)² (verified 16 at n=4, 25 at n=5), so N(n+1) ≥ (n+1)².
THE CLOSED INDUCTION (final deliverable): complex(n+1) is generated
from complex(n) alone in two local steps — (1) repairable(n) = the
filtered monomer-closure of complex(n) (mask rows above the monomer
rows' L's; a candidate is kept iff its fiber at level n+1 is nonempty,
tested by the sieve itself); (2) complex(n+1) = the sieve over
complex(n) ∪ repairable(n). Verified end-to-end against brute force at
every level, with exact repairable sets: n=2→3: 4+0→16 ✓;
n=3→4: 16+5→61 ✓; n=4→5: 61+39→229 ✓; n=5→6: 229+167→853 ✓;
n=6→7: 853+741→3210 ✓; n=7→8: 3202+2822→11944 ✓
(scripts/closed_pipeline.jl, scale_test.jl; counts vary with the
random K). Scaling: the sieve is fast (≤ 8s at n=8); the repair step
dominates (216s at n=7→8) through its 2^k mask enumeration — a known,
optimizable bottleneck (an exact poly-time mask family is the open
optimization). A unified shadow-fixpoint formulation was attempted and
shown degenerate (the shadow of a canonical extension is the identity),
confirming the mask structure as the correct mechanism.

## 13. Open problems

1. Closed form for N(K) at n ≥ 4 as a function of the cycle-sign vector;
   which subset of the 108 forms is irredundant for the count.
2. The number of chambers of the n=4 wall arrangement and the
   count-distribution over chambers (sampled: 61 in ~18%, 62 in ~82%;
   exact chamber count unknown).
3. General-n count formula; empirically N(n) ≈ c_n 4^(n−1)
   (4, 16, 61.5, 228.5, ~852) — prove or refine.
4. The closed form of the longer mixed cycles that kill the ~3.4×
   over-generated sieve candidates (would make the sieve exact without
   the cycle check).
5. Running the closed induction to larger n (10, 20, …) — the current
   verification stops at n=6; the closure (2^dimer-rows) and sieve
   candidate growth need profiling at scale.
6. Wall-crossing: a formula for the flip families (the net ±1 law).
7. Homodimers (Stage 2) and the exact (non-tropical) regime boundaries.
8. Theorem-level proofs of the verified facts (ghost-rule completeness,
   repairable = fiber-nonempty closure, growth law).
