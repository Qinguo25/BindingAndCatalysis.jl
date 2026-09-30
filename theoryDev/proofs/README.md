# CDN proofs

This folder contains proofs only. No numerical simulations, no package
scripts, no generated data.

Notation policy: every proof uses exactly the notation of
[`CDN intuition.md`](../CDN%20intuition.md). In particular:

- $X_i$ is the concentration of monomer $i$, $X_{ij}$ the concentration
  of dimer $ij$, and $Q_i$ the expression level of protein $i$;
- $K_{ij}$ is the dissociation constant of $i$ and $j$;
- $x_i=\log X_i$, $x_{ij}=\log X_{ij}$, $k_{ij}=\log K_{ij}$,
  $q_i=\log Q_i$, and $x=\log X$, $k=\log K$;
- $f(i)$ is the dominating **contribution** to $Q_i$; for a homodimer
  the contribution is $2X_{ii}=2X_i^2/K_{ii}$, so the normalized
  homodimer candidate value is $x_i+\log2-k_{ii}$;
- $g(i)$ is the saturating protein: $g(i)=j$ when $f(i)=ij$ is a
  heterodimer, $g(i)=i$ when $f(i)=ii$ is a homodimer, and $g(i)=0$
  when $f(i)=i$ is a monomer;
- node 0 is the logical non-protein node, with $x_0=0$ and $k_0=0$.

## Proof files and theorem inventory

| Item | Proof file | Status |
|------|------------|--------|
| 1. X-QK bijection | `01_rop_foundations.md` | complete (Stage 1) |
| 2. ROP regime linearization | `01_rop_foundations.md` | complete |
| 3. Dominating graph and matrix $F$ | `01_rop_foundations.md` | complete |
| 4. Singularity criterion | `02_regime_topology.md` | complete |
| 5. Existence criterion | `02_regime_topology.md` | complete (strict-cell/closure correction) |
| 6. Constraint-graph cycle theorem | `03_constraint_graph.md` | complete |
| 7. Dimer differential identity | `04_siso_local_response.md` | complete |
| 8. SISO sign propagation | `04_siso_local_response.md` | complete |
| 9. Saturation trend | `05_siso_global_structure.md` | complete (quantifier tightened) |
| 10. Peak/cascade example | `05_siso_global_structure.md` | complete (low-input branch and collision added) |
| 11. Fixed-$K$ legal-flip theorem | `06_regime_connectivity.md` | complete |
| 12. Global concatenation and connectivity | `05_siso_global_structure.md` | complete |
| 13. Homodimer extension | `07_homodimers.md` | complete (factor-of-two corrected) |

Items 1–12 are stated for the Stage-1 heterodimer network
(no homodimers); `07_homodimers.md` contains the self-contained
extension of each construction and criterion to homodimers.

## Revision note (review corrections)

The following issues found in review have been corrected:

- In `07_homodimers.md`, the conserved total is now written with the
  stoichiometric factor $2$,
  $$
  Q_i=X_i+2X_{ii}+\sum_{j\ne i}X_{ij}
      =X_i\Bigl(1+\frac{2X_i}{K_{ii}}+\sum_{j\ne i}\frac{X_j}{K_{ij}}\Bigr),
  $$
  the Jacobian diagonal is $1+4X_i/K_{ii}+\sum_{j\ne i}X_j/K_{ij}$,
  and the homodimer candidate offset is $\log2-k_{ii}$.  The exact
  homodimer correction has reciprocal coefficient $K_{ii}/(2X_i)$, not
  $K_{ii}/X_i$.
- In `05_siso_global_structure.md`, Theorem 5.3 now includes the
  semi-infinite low-input regime
  $f=(14,24,34,4), x=(q_1-4,-4,-4,5)$ on $q_1<5$ and the collision
  regime $f=(14,24,34,14)$ at $q_1=5$; the three high-input branches are
  stated for $q_1>5$.
- In `02_regime_topology.md`, the strict cell $U_f$ for a length-$\ge3$
  choice cycle is now correctly identified as empty (Theorem 2.4),
  not merely lower-dimensional.  The non-strict closure $V_f$ and its
  image are defined explicitly and analyzed separately.
- In `01_rop_foundations.md`, Proposition 1.6 is now stated only for
  Stage-1 graphs (no self-loops); the homodimer self-loop extension is
  described separately and carries the constant $\log2-k_{ii}$.
- The saturation proof in `05_siso_global_structure.md` now limits the
  conclusion $X_{ij}\to0$ to rows $i$ that are connected to protein
  $1$, which are exactly the rows for which $X_i\to0$ was derived.

The complete theorem list with statements is in
[`CDN intuition.md`](../CDN%20intuition.md), under
`Open Questions` and the update to item 1.
