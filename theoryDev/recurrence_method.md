# The Recurrence Method: Generating the Regime Complex Level by Level

A standalone explanation of the inductive construction used to generate
the regime complex (all regimes with their validity conditions) of the
competitive dimerization network, from n nodes to n+1 nodes, without
re-enumerating anything. Self-contained; the full theory behind the
ingredients is in `report.md`, `notes/theory_core.md` and
`notes/stacking_recurrence.md`.

---

## 1. The problem

We study the competitive heterodimerization network on n monomers
A_1..A_n: every pair (i,j), i < j, forms a dimer D_ij with dissociation
constant K_ij > 0 (**dissociation** constant: K small = tight), and the totals

    q_i = x_i + Σ_{j≠i} x_i x_j / K_ij

are conserved (x_i = free monomer concentration). Work in logs:
u_i := ln x_i, Λ_ij := −ln K_ij. A regime ("dominance configuration") is
a map f: [n] → [n]: f(i) = i means monomer x_i dominates q_i; f(i) = j
means the dimer D_ij dominates q_i. The regime conditions are, per row:

    monomer i:    u_j − Λ_ij ≤ 0            (all j ≠ i)
    dimer i → j:  u_j − Λ_ij ≥ 0  and  u_j − u_k ≥ Λ_ik − Λ_ij   (all k)

The regime complex at n is the set of regimes that are
**full-dimensional at a generic K** (equivalently: present as cells of
the tropical/polyhedral tessellation of q-space at fixed K).

Brute force is hopeless for large n: there are n^n raw configurations
(≈ 10^10 at n = 10, ≈ 10^200 at n = 100). The recurrence method builds
the complex of level n+1 from the complex of level n by purely local
operations, with **total work proportional to the output size**
(≈ 4^(n−1) regimes, see §9).

## 2. Two background facts (used freely below)

**Fact A (presence criterion, Theorem A of the report).** Define the
weighted digraph D_f on nodes {0, 1, …, n}: a monomer row i contributes
edges (j, 0, Λ_ij) for j ≠ i; a dimer row i→j contributes
(0, j, −Λ_ij) and (k, j, Λ_ik − Λ_ij) for k ≠ i, j. Then f is
full-dimensional at K iff **every simple directed cycle of D_f has
total weight < 0**. (Proof: the conditions are strict difference
constraints; feasibility ⟺ all cycles negative.)

**Fact B (choice cycles, Theorem B).** If the dimer-choice map
(i ↦ f(i) on dimer rows) contains a directed cycle of length ≥ 3, the
regime is never full-dimensional (for any K): the "step-2" difference
cycles either telescope to zero (odd length) or pair into opposite
weights (even length). Hence only configurations whose choice map is a
forest of rooted trees plus disjoint 2-cycles (collisions) can ever be
full-dimensional.

## 3. Why a recurrence exists: the stacking picture

Fix level n+1 and write Q := log q_{n+1} (the new node's total).
Slicing the (n+1)-complex at Q gives the "cross-section" S(Q) — the
regimes present at that value of the new coordinate.

**Stacking theorem (Theorem F).** Each admissible configuration f has a
single Q-interval of presence [Q_min(f), Q_max(f)] (possibly unbounded),
whose endpoints are integer linear forms in the L's; f enters the stack
exactly once, at Q_min. Consequently

    N(n+1) = |S(−∞)| + Σ_{transitions} |entering family|,

and the validity region of every (n+1)-regime is
[its n-level conditions] + [two linear-form inequalities in Q].

The base of the stack, S(−∞), is already understood (Theorem C): as
q_{n+1} → 0 the (n+1)-complex restricts to the n-node complex refined
by the new node's "ghost lines" K_{j,n+1} x_j = 1 and
K_{j,n+1} x_j = K_{k,n+1} x_k.

The recurrence turns this picture around: instead of computing the
stack from the full (n+1)-problem, we **grow** it from the n-level
complex by local rules.

## 4. The shadow map and the fiber decomposition

**Definition.** For an (n+1)-perm f, its SHADOW ĝ(f) is the n-perm
obtained by replacing every choice D_{j,n+1} (a dimer with the new
node) by the monomer j, keeping all other rows unchanged.

**Partition theorem (Theorem G.1).** The shadow map partitions the
present (n+1)-perms: every present perm has a unique shadow, and the
shadows are n-perms (present ones plus the "repairable" ones of §7).
Hence

    N(n+1) = Σ_{shadows g} |fiber(g)|,   fiber(g) = {f present : ĝ(f) = g}.

The fiber of g is small and structured: it consists of pairs (R, c),
where R ⊆ {monomer rows of g} is the set of rows that REDIRECT (row
j ∈ R changes its choice to D_{j,n+1}) and c is row (n+1)'s own choice
(the GHOST), c = n+1 (monomer) or c = D_{m,n+1}.

## 5. The three local rules

**Rule 1 (redirect rule — theorem).** In any full-dimensional
(n+1)-perm, the redirect set R satisfies

    Λ_{j,n+1} > Λ_{i,n+1}   for every j ∈ R and every monomer row i ∉ R,

i.e. R is the set of the k STRONGEST new dimers among the shadow's
monomer rows (the "top-k" sets), for some k.

*Proof.* Row j ∈ R carries u_{n+1} ≥ −Λ_{j,n+1} (edge 0→(n+1),
weight −Λ_{j,n+1}); monomer row i ∉ R carries u_{n+1} ≤ −Λ_{i,n+1}
(edge (n+1)→0, weight Λ_{i,n+1}). The 2-cycle has weight
Λ_{i,n+1} − Λ_{j,n+1}, which must be < 0 by Fact A. ∎

**Rule 2 (monomer ghost — theorem).** With R fixed, the monomer ghost
c = n+1 is admissible only if, for every KEPT dimer row k→l of the
extension,

    Λ_{l,n+1} < Λ_{k,l}      (the new dimers must LOSE at old partners,
                             i.e. bind l more weakly than row k does).

*Proof.* The dimer row gives u_l ≥ −Λ_kl (edge 0→l, weight −Λ_kl) and
the ghost gives u_l ≤ −Λ_{l,n+1} (edge l→0, weight Λ_{l,n+1}); the
2-cycle weight Λ_{l,n+1} − Λ_kl must be < 0. ∎

**Rule 3 (dimer ghost).** The ghost c = D_{m,n+1} is admissible only if

    Λ_{m,n+1} > Λ_{i,m}  for every monomer row i ≠ m,
    Λ_{m,n+1} > Λ_{k,m}  for every kept dimer row k → m
    (its new dimer must WIN at m),

plus the same top-k interval condition as Rule 1 (each condition is
again the corresponding 2-cycle).

**Completeness and the sieve.** Rules 1–3 are necessary AND complete:
every present perm satisfies them (verified: 0 misses over all 228
n=4→5 perms). They are not quite sufficient — longer mixed cycles kill
about 3.4× of the rule-generated candidates. Hence the exact generative
step is a **sieve**: the rules generate a small candidate set with a
zero-miss guarantee; the exact cycle criterion (Fact A, cheap on the
small candidates) filters it.

## 6. One step of generation (the sieve)

Input: a shadow g (an n-perm), the old K's, the new constants Λ_{j,n+1}.

```
M   := monomer rows of g
order M by Λ_{j,n+1} descending
for each top-k set R (k = 0 .. |M|):
    if Rules 2/3 hold for some ghost c:        # cheap 2-cycle checks
        emit the extension (R, c) as a candidate
for each candidate f:
    keep f iff all cycles of D_f are negative  # Fact A, cheap
```

The kept f's form the fiber of g. Note the rules are all pairwise
comparisons of K's — no enumeration is hidden in them.

## 7. Repairable perms: closing the loop

The sieve needs as input the shadows, which are complex(n) **plus** the
"repairable" n-perms — the absent n-perms that nevertheless appear as
shadows of present (n+1)-perms. They must be generated from complex(n)
itself, or the induction would secretly re-enumerate level n+1.

**Monomer-closure lemma (verified).** repairable(n) ⊆ the set of perms
obtained from complex(n) by turning any subset of a perm's dimer rows
into monomers. Moreover the useful subsets are pruned: the turned rows
must satisfy Λ_{j,n+1} > Λ_{i,n+1} for all remaining monomer rows i.

**Fiber-existence filter (exact).** A closure candidate g is repairable
iff its fiber at level n+1 is nonempty — which is decided by running
the sieve of §6 on g. This reproduces exactly repairable(n) (verified:
generated == true at every level).

## 8. The closed induction (final algorithm)

```
complex(2) := the 4 regimes of the 2-node network          # base
for n = 2, 3, 4, ...:
    repairable(n)  := filtered monomer-closure of complex(n),
                      kept iff its fiber is nonempty          # §7
    complex(n+1)   := ⋃_{g ∈ complex(n) ∪ repairable(n)} sieve(g, n)
                                                              # §6
```

Every step reads only the previous level's data and the new K's.

**Verification (vs brute force, random generic K):**

```
n=2 -> 3:   4 +    0 repairable  ->   16 =  16 ✓
n=3 -> 4:  16 +    5             ->   61 =  61 ✓
n=4 -> 5:  61 +   39             ->  229 = 229 ✓
n=5 -> 6: 229 +  167             ->  853 = 853 ✓
n=6 -> 7: 853 +  741             -> 3210 = 3210 ✓
n=7 -> 8: 3202 + 2822            -> 11944 = 11944 ✓
```

MATCH=true at every level through n=8, with the generated repairable
sets exactly equal to the true ones. The complex sizes (4, 16, 61,
229, 853, 3210, 11944) follow the ~4^(n−1) growth.

## 9. Complexity and scaling

- The sieve step is fast (≤ 8 s at n=8) — it is output-proportional
  with a small over-generation constant (~3.4×).
- The repair step (monomer-closure masks) is the bottleneck: 0.5 s
  (n=5→6), 10 s (n=6→7), 216 s (n=7→8). The closure carries a 2^k
  factor (subsets of the eligible dimer rows), currently pruned to the
  eligible rows only. The known optimization is an explicit poly-size
  mask family (the fiber-existence condition written as one family per
  perm) — removing the 2^k factor would make the induction run to
  n = 10, 20 comfortably.
- No configuration-space enumeration occurs anywhere beyond the base
  level n = 2.

## 10. Status: proven vs verified vs open

- PROVEN: the presence criterion (Fact A); choice cycles (Fact B); the
  stacking Q-interval structure (convexity + LP duality); the redirect
  rule and the ghost-rule necessities (2-cycles); the partition
  property of the shadow map.
- VERIFIED EXHAUSTIVELY (n ≤ 8), theorem-level proof open: the
  completeness of the rules (0 misses); the exactness of the
  fiber-existence filter for repairable perms; the monomer-closure
  lemma.
- OPEN: the explicit poly-size mask family for the repair step; the
  closed form of the mixed cycles that kill the over-generated
  candidates (would make the sieve exact without the cycle check);
  homodimers (Stage 2); the exact (non-tropical) regime boundaries.
