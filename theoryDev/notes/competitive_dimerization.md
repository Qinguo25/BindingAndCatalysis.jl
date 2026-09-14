# Competitive dimerization networks — formal setup (Stage 1: no homodimers)

Target family: n monomers A_i; dimers D_ij = A_i·A_j for i < j only.
Standing assumption (Stage 1): **no homodimers** — one binding constant
K_ij per pair, no x_i^2 self-monomials, unique K_D in the 2-node case,
ranking space = the nC2 constants. Homodimers are deferred (Stage 2).

## 0. Origin of the question (record of the prompts)

Initial observations and goals, as posed:

- The regimes and conditions of a 3-node competitive dimerization network
  are fast to compute; a large network (10 nodes, or even 100 nodes)
  takes uncountable time with enumeration.
- Hypothesis: there are intrinsic structures in the solutions, and those
  solutions can be obtained simply by applying those principles.
- Known structures:
  - the 2-node binding behavior is a 2D plot of the two total expression
    levels normalized by the K_D between the two monomers;
  - the 3-node behavior degrades to that plot when the expression of one
    protein goes close to 0 (the axis goes to -inf in the log scale), so
    the axes behavior of the 3-node network is known;
  - the organization of regimes and conditions depends on the ranking of
    the binding constants;
  - for 2- and 3-node networks there is no difference between rankings:
    different ranking relations yield solutions that transform into each
    other by rotations (relabeling);
  - for larger networks the ranking matters, and the relationships
    between the different relation sets (solution families) of the
    binding constants are not yet known.
- Goal: further develop the theory.

Answers and constraints given along the way (integrated):

- A1 (no homodimers first): assume no homodimers in Stage 1, so both the
  ranking of the binding constants and the final solution are simpler.
- A2 (swap order vs the general question): the adjacent swap
  (wall-crossing, P4) is a nice and practical starting point for
  studying the relationships between relation sets; but the wider, more
  general question is also of interest — how the solution families of
  arbitrary rankings relate to each other, beyond the adjacent ones.
- A3 (proofs + simulations): the work is not simulation-only; it must
  combine theoretical mathematical proofs with simulation work
  (formula/theorem work verified by, and guided by, numerics).

## 1. The model

Free species x = (x_1..x_n) monomers, y_ij dimers (i < j).
Equilibrium, with **K_ij the DISSOCIATION constant** (the package convention,
`Examples/AB_regime_map`: "N = [1 1 -1] gives K = A*B/C = Kd"):

    y_ij = x_i x_j / K_ij    (log:  log x_i + log x_j - log y_ij = log K_ij)

so **K_ij small = binding tight** (equivalently K_d small = tight).

Conserved totals, one per monomer:

    q_i = x_i + Σ_{j != i} y_ij = x_i (1 + Σ_{j != i} x_j / K_ij)

Package convention: q = Lx (L row i = e_i + Σ_j e_{D_ij}),
N log x = log K (N row = e_i + e_j - e_{D_ij}). d = n, r = nC2,
species count = n + nC2 = d + r.

Throughout the theory notes we write Λ_ij := −ln K_ij ("affinity"; Λ large =
tight) and use Λ in every condition. The formulas are those of the classical
association-constant write-up with L_ij := ln K_ij replaced by Λ_ij; only the
sign convention of the input differs, and every count (N(n), the dimer-count
profile, the chamber structure) is invariant under the replacement.

## 2. Dominance configurations (regimes)

Row i of q_i picks a dominant monomial: self (x_i) or D_ij
(x_i x_j / K_ij). Configuration = functional map f: [n] -> [n]:
f(i) = i for monomer-dominant, f(i) = j != i for dimer-dominant.
Regime map:

    log q = P_f log x + P_{0,f},   rows:
        monomer i:     e_i^T
        dimer (i,j):   e_i^T + e_j^T,   constant -log K_ij in P_{0,f}

Dominance conditions in u_j := log x_j (viewer potentials
w_ij := u_j - log K_ij =: u_j - Λ_ij;  Λ large = tight = w large):

    monomer row i:   for all j:  w_ij <= 0
    dimer row i via j:  w_ij >= 0  and  for all k:  w_ij >= w_ik

Every condition is a comparison of viewer potentials at a fixed node:
w_ij = 0 (monomer/dimer tie) or w_ij = w_ik (dimer/dimer tie). The
conditions are affine in u (C_x log x + C_0,x >= 0 in package form).
Boundary data of the whole system = the hyperplanes {w_ij = 0} and
{w_ij = w_ik} per node i: a shifted braid-type arrangement per node.

## 3. Case n = 2 (known; see Examples/AB_regime_map)

K_D := K_12 (the dissociation constant itself). Canonical coordinates
(log(t_A/K_D), log(t_B/K_D)).
Regime table (polyhedral validity in log space):

| f: (row A, row B) | monomial map | validity |
|-------------------|--------------|----------|
| (A, B)  monomer, monomer | C ~ t_A t_B / K_D | t_A <= K_D, t_B <= K_D |
| (A, C)  monomer, D_12 | C ~ t_B | t_A >= K_D, t_A >= t_B |
| (C, B)  D_12, monomer | C ~ t_A | t_B >= K_D, t_B >= t_A |
| (C, C)  D_12, D_12 (collision) | singular, nullity 1 | the line t_A = t_B >= K_D |

(Remark, deferred to the exact-vs-tropical hook: exact boundaries are the
tie-curves t_B = K_D + t_A/2 and t_A = K_D + t_B/2; polyhedra is their
tangent-cone limit.)

## 4. Case n = 3 and the degeneracy claim

(a) Restriction (P2): as log t_3 -> -inf (t_3 -> 0), x_3 -> 0 and dimers
    D_13, D_23 vanish; the 3-complex restricted to the face coincides with
    the 2-node complex for (A_1, A_2) with the same K_12. Same for every
    axis. The 3 boundary faces are exactly 3 copies of the 2-node complex.
(b) Ranking (P3): the 6 total orders of {K_12, K_13, K_23} form one orbit
    under S_3 relabeling — different sortings give complexes related by a
    coordinate permutation ("rotation"). Single class at n = 3.
(c) To write up: the interior regimes of the 3-complex (which dominance
    configs appear off the faces), and the singular configs (collisions
    on one or several dimers).

## 5. Principles (see PLAN.md §1 for the full table)

- P1 Normalization: conditions affine in (log x, log q, log K); complex
  translation-invariant under K-scaling; canonical coordinates for n>=3
  to be fixed (must reduce to (log t_A - log K_D, log t_B - log K_D) on
  every 2-node axis face).
- P2 Restriction: face {log q_i -> -inf} = subnetwork complex.
- P3 Ranking: organizing index = total order of {log K_ij} up to S_n.
- P4 Wall-crossing: K-space cut by {log K_ij = log K_kl}; adjacent swap
  should mutate the complex locally. Adjacent swaps are the covering
  relations and the practical starting point (A2); the wider question —
  how the solution families of arbitrary rankings relate to each other —
  is the global structure over all rankings, open.

## 6. Conjectures

C1 (Restriction theorem). For every node i, the restriction of the
n-complex to the face {log q_i -> -inf} is the (n-1)-complex of the
subnetwork with node i deleted (all remaining K unchanged). Proof route:
monomial substitution per regime, or tropicalization-commutes-with-
specialization. Dual: every regime of a subnetwork extends to at least
one regime of the full network (induction seed).

C2 (Ranking invariance). The combinatorial type of the complex depends
only on the K-order class (P3). Test: n=4, 30 classes — compute all 30
complexes; if the type collapses below 30, C2 needs refinement
("which orderings give the same type" is exactly the relationship
structure to map).

C3 (Wall-crossing locality). Let two K-orderings differ by one adjacent
swap (K_ab vs K_cd exchanged). Then the two complexes differ only on
cells whose support involves {a,b,c,d}-related monomials — a local flip.
If true, the complete solution space is generated from one representative
complex by a finite set of flip rules (the "relationships between the
relation sets").

C4 (Generative). The n-complex is determined by (boundary complexes of
all (n-1)-subnetworks, i.e. P2 data) + (K-order class) + (flip rules).
Regime count and every condition are then read off combinatorially.

## 7. Next notes / scripts

Method (A3): every conjecture is developed as a mathematical statement
with a proof attempt (formula work), and simultaneously checked against
package numerics (simulation work); the goal is proved theorems, not
only simulated catalogs.

- notes/regime_complex_n2_n3.md — canonical n=2/n=3 write-ups (M2).
- notes/ranking_classes.md — orbits of edge-orders of K_n under S_n;
  counts (1 for n<=3, 30 for n=4, 30240 for n=5) and canonical forms.
- scripts/catalog_n4.jl — one complex per K-order class for n=4;
  outputs type signatures + adjacent-swap mutation diffs (feeds C2, C3).
