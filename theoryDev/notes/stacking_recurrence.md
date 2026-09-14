# The n → n+1 recurrence: generating the regime complex by stacking

Idea (user): generate the solution of n+1 nodes from that of n nodes
recurrently, instead of enumerating. Established here as a theorem with
the generative algorithm. Verified numerically at n=2→3 and n=3→4
(scripts: stacking_n3.jl, stacking_n3_lp.jl, stacking_n34_direct.jl,
stacking_families.jl).

## Setup

(n+1)-node network with K's (K_old, K_new), K_new = (K_{i,n+1})_{i≤n}.
Write Q := log q_{n+1}. For each admissible configuration f (no choice
cycles of length ≥ 3), the presence region in the full slice is a
polyhedron; its projection onto the Q-axis is the set of Q where f is
present in the cross-section {log q_{n+1} = Q}.

## Theorem F (stacking)

1. For every admissible f, the Q-projection of its presence region is a
   SINGLE interval [Q_min(f), Q_max(f)] (possibly unbounded).
2. Q_min(f) and Q_max(f) are values of integer linear forms in the L's
   (finite possibilities: rational combos with small coefficients).
3. The (n+1)-complex is the stack of cross-sections S(Q) over Q; each f
   enters S(Q) at exactly one critical value. Consequently

       N(n+1) = |S(−∞)| + Σ_{critical Q*} |entering(Q*)|

   where S(−∞) is the ghost-refined n-complex (Theorem C): its perms are
   the n-perms (at K_old) extended by a ghost choice of row (n+1).
4. The entering families are local: at Q* = −Λ_{i,n+1} the family
   {rows j with a dimer-D_{j,n+1} choice becoming feasible} enters; at
   the higher critical values the families are perms whose cycle
   conditions through node (n+1) flip (each family determined by the
   n-complex near node i).

Proof of 1–2: the cross-section system is
C1 z + C3 Q + C_K L + C0 ≥ 0 (with equality rows for collisions),
z ∈ R^{n−1}. The feasible (z, Q)-set is a polyhedron, hence its
Q-projection is an interval (convexity). Its endpoints solve
min/max Q over the polyhedron; by LP duality the optimum equals
−⟨λ, C_K L + C0⟩ / ⟨λ, C3⟩ for some nonnegative multiplier λ with
λ·C1 = 0. Since C_K, C3 have small integer entries, the endpoints are
values of integer linear forms in L. ∎

## Verified numbers

n = 2 → 3 (K = (10, 1, 100), log10): perms = one Q-interval each;
critical values {−L23, −L12, −L13, L23 − L12 − L13} = {−2, −1, 0, +1};
face |S(−∞)| = 8; entering counts (2, 2, 3, 1);
N(3) = 8 + 8 = 16 ✓ (independent computation: 16).

n = 3 → 4 (generic K): face |S(−∞)| = 31 (its row-1..3 projections are
exactly the 16 n=3 perms present at K_old, after column remapping ✓);
entering across 18 critical values sums to 30;
N(4) = 31 + 30 = 61 ✓ (independent computation: 61 for this chamber).

Entering families at n=3 (K12 < K13 < K23, L = (0.55, 1.885, 2.755)):
  Q* = −L23:  {[1,6,3], [1,6,5], [1,6,6]}  (row 2 → D23)
  Q* = −L13:  {[5,6,3], [5,6,5], [5,6,6]}  (row 1 → D13)
  Q* = −L12:  {[4,6,6]}                    (row 1 → D12 via chain)
  Q* = L23 − L12 − L13: {[5,4,5]}          (both rows point at node 3)
Each threshold was re-derived by hand from the cycle inequalities and
matches the LP values exactly.

## The generative algorithm (n → n+1)

Input: the n-complex (admissible n-perms with their cycle conditions)
at K_old, plus the new constants K_{i,n+1}.

1. Face: for each n-perm g, the admissible extensions (g, c), c = the
   ghost choice of row (n+1) (monomer or dimer into j, j ≠ n+1), with
   the ghost-cycle conditions of Theorem C — gives S(−∞).
2. Transitions: the candidate critical values are the linear forms
   −⟨λ, C_K L + C0⟩/⟨λ, C3⟩ over the extension perms' cycle data; each
   transition's entering family = the extensions whose Q_min equals the
   critical value (only perms whose cycles through node (n+1) are
   borderline participate — locally determined).
3. Output: the (n+1)-perms = face ∪ entering families; each with
   explicit Q-interval conditions Q_min(f) ≤ log q_{n+1} ≤ Q_max(f),
   which ARE the recursive validity conditions: the (n+1)-conditions =
   the n-conditions + the interval inequalities (linear forms in L).

Complexity: per n-perm, the extension enumeration is local (each row
has ≤ 2 redirected options and the forest constraint prunes); the
entering families observed are tiny (1–6 perms per transition).

## Theorem G (shadow-fiber decomposition — the fully local form)

For an (n+1)-perm f define its SHADOW ĝ(f) ∈ n-perms by replacing each
choice D_{j,n+1} (j ≤ n) by the monomer j, keeping all other rows.

1. (Partition) The shadows partition the present (n+1)-perms:
   N(n+1) = Σ_g |fiber(g)|. Verified: n=3→4: 20 shadows, sizes sum to
   61 ✓; n=4→5: 87 shadows, sizes sum to 228 ✓.
2. The shadows need not be present n-perms (a shadow gains bound edges
   from the redirected rows): n=3→4: 4 extra shadows; n=4→5: 26 extra.

3. (Redirect rule — THEOREM, necessity; sufficiency verified
   exhaustively) In the canonical shadow decomposition the redirect set
   R (rows j with f(j) = D_{j,n+1}) consists of monomer rows of the
   shadow, and R is a "top set": for every j ∈ R and every monomer row
   i ∉ R, Λ_{j,n+1} > Λ_{i,n+1} — equivalently R is a prefix of the
   monomer rows in the descending Λ_{j,n+1} order (the k most tightly
   bound new dimers). Proof: row j ∈ R carries the bound u_{n+1} ≥ −Λ_{j,n+1}
   (edge 0→(n+1), weight −Λ_{j,n+1}) and monomer row i ∉ R carries
   u_{n+1} ≤ −Λ_{i,n+1} (edge (n+1)→0, weight Λ_{i,n+1}); the 2-cycle
   has weight Λ_{i,n+1} − Λ_{j,n+1}, which must be < 0 by Theorem A. ∎
   (Verified with 0 violations over all 228 n=4→5 perms.)

4. (Monomer ghost rule — THEOREM for necessity; sufficiency verified)
   With R fixed, the monomer ghost c = (n+1) is admissible only if
   (i) the interval max_{j∈R}(−Λ_{j,n+1}) < min_{i∈M\R}(−Λ_{i,n+1})
       (the 2-cycles of item 3), and
   (ii) for every kept dimer row k→l: Λ_{l,n+1} < Λ_{k,l}.
   Proof of (ii): the dimer row gives u_l ≥ −Λ_kl (edge 0→l, weight
   −Λ_kl) and the ghost gives u_l ≤ −Λ_{l,n+1} (edge l→0, weight
   Λ_{l,n+1}); the 2-cycle weight Λ_{l,n+1} − Λ_kl must be < 0. ∎
   (Verified: conditions (i)+(ii) hold for all 228 n=4→5 perms with a
   monomer ghost; no violations.)

5. (Dimer ghost — necessary + complete) c = D_{m,n+1} is admissible
   only if, for every monomer row i ≠ m: Λ_{m,n+1} > Λ_{i,m}, for every
   kept dimer row k→m: Λ_{m,n+1} > Λ_{k,m}, and the prefix interval of
   item 3 holds. Proof of each = the corresponding 2-cycle (0→m→0 and
   m→(n+1)→m type). Verified: 0 violations / 223 checks.

Completeness vs sufficiency (the generative sieve): the 2-cycle rules
of items 3–5 admit EVERY present perm (rule misses = 0 over all 228
n=4→5 perms) but over-generate: 525 rule-candidates are absent (the
longer mixed cycles, e.g. 3-cycles through the ghost and collision
pairs). Hence the exact generative algorithm is a SIEVE:
  (a) enumerate the rule-candidates (the top-k redirect sets × the
      rule-admissible ghosts) — a small set, ~3.4× the fiber size,
      with a zero-miss guarantee;
  (b) filter each candidate by Theorem A (its short cycles) — local,
      cheap per candidate.
This reduces the n→n+1 step from 2^n·(n+1) raw extensions to
O(fiber × short-cycle check) with the rules doing the pruning.

6. (All-monomers fiber) For g = all-monomers: fiber = (n+1) prefixes
   × (n+1) ghost choices = (n+1)². Verified: 16 at n=3→4, 25 at
   n=4→5. In particular N(n+1) ≥ (n+1)² for every n. Growth sandwich
   (n ≥ 2): (n+1)² ≤ N(n+1) ≤ #admissible configs = (n+1)^{n−1} +
   O((n+1)^{n−2}) (Cayley forests + collisions); empirically
   N(n) ≈ c_n 4^{n−1}, c_n = 0.96, 0.89, 0.83 at n = 4, 5, 6
   (conjecture; the sandwich is proven).

The recurrence in closed form: N(n+1) = Σ_{g ∈ shadows} |fiber(g)|,
with each fiber computed from g's local data (rows' choices, the
−Λ_{j,n+1} ordering, the ghost rules) — no global (n+1)-enumeration.

## The CLOSED inductive algorithm (final form, fully verified)

Input: complex(n) = the present n-perms (with their cycle conditions).
No other data. Two steps per level:

STEP 1 — repairable generation. Candidates = the monomer-closure of
complex(n): each h ∈ complex(n) with any nonempty subset of its dimer
rows turned into monomers (verified: repairable(n) ⊆ closure, 0
missing at n = 3, 4, 5). Filter: keep g iff g's fiber at level n+1 is
nonempty — computed by running the sieve (STEP 2 machinery) on g and
testing the candidates against the cycle criterion. This yields
exactly repairable(n) (verified: generated == true at n = 2..5).

STEP 2 — the sieve. For every shadow g ∈ complex(n) ∪ repairable(n):
candidates = top-k redirect sets × rule-admissible ghosts (the 2-cycle
rules of Theorem G); filter by the full cycle criterion → the fiber
perts. The union over g = complex(n+1).

Verified end-to-end (scripts/closed_pipeline.jl), every level matches
brute force, and the generated repairable sets equal the true ones:

    n=2 -> 3:  4 + 0 repairable  ->  19 candidates  ->  16 = 16  ✓
    n=3 -> 4: 16 + 5             -> 133            ->  61 = 61  ✓
    n=4 -> 5: 61 + 35            -> 849            -> 228 = 228 ✓
    n=5 -> 6: 228 + 177          -> 4786           -> 851 = 851 ✓

The per-level work is O((|complex| + |repairable|) × candidates ×
local cycle check) — every step is a local operation on the previous
level's data. The recursion is CLOSED: no enumeration of the n-node
configuration space anywhere beyond the base level.

## Scale results (scripts/scale_test.jl, verified vs brute force)

    n=2 -> 3:  4   + 0   ->  16 ✓      n=5 -> 6:  229  + 162 ->  863 ✓
    n=3 -> 4: 16   + 6   ->  61 ✓      n=6 -> 7:  863  + 736 -> 3202 ✓
    n=4 -> 5: 61   + 39  -> 229 ✓      n=7 -> 8: 3202 + 2822 -> 11944 ✓

(counters differ from the earlier runs by the random K; MATCH=true at
every level through n=8.) The complexes at these K's: 4, 16, 61, 229,
863, 3202, 11944 — consistent with the ~4^(n−1) growth.

Scaling notes (honest):
- The sieve step is fast (≤ 8s at n=8). The REPAIR step (the
  monomer-closure masks, pruned to rows above the monomer-row L's)
  is the bottleneck: 0.5s (n=5→6), 10s (n=6→7), 216s (n=7→8) — the
  per-perm mask enumeration 2^eligible grows with the high-dimer
  perms. The pruning is verified complete (MATCH=true at every
  level), but the closure enumeration still carries a 2^k factor.
- A unified fixpoint formulation (shadow-of-extension closure) was
  attempted and is DEGENERATE: the shadow of a canonical extension is
  the source itself, so no new shadows are discovered; the repairable
  perms genuinely require the non-canonical mask structure.
- Open optimization: an exact O(poly) mask enumeration (the
  fiber-existence condition as an explicit family of masks per h),
  which would remove the 2^k factor and make the induction scale to
  n = 10, 20 with ease.

## Remarks / open

- The 2-cycle (collision) perms participate in the stack on an equal
  footing (they carry nullity equalities; their intervals are handled
  by the same LP duality).
- The interval endpoints give the q-space conditions recursively:
  conditions(n+1) = conditions(n) + O(1) linear forms per perm.
- Open: the closed form of the longer mixed cycles that kill the
  remaining ~3.4× over-generated candidates (would make the sieve
  exact without the cycle check); a theorem-level proof of the
  completeness direction (rule misses = 0).
