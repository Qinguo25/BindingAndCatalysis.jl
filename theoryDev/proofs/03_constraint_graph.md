# 6. Constraint-graph cycle theorem

Notation is exactly that of `CDN intuition.md`.

## 6.1 Equilibrium and domination inequalities

Let $X_i$ be the concentration of monomer $i$, $X_{ij}$ that of dimer
$ij$, and $Q_i$ the expression level of protein $i$. Write

$$
x_i=\log X_i,\qquad x_{ij}=\log X_{ij},\qquad k_{ij}=\log K_{ij}.
$$

Binding equilibrium gives

$$
X_{ij}=\frac{X_iX_j}{K_{ij}}
\quad\Longleftrightarrow\quad
x_{ij}=x_i+x_j-k_{ij}.
$$

The conserved totals are
$$
Q_i=X_i+2X_{ii}+\sum_{j\ne i}X_{ij}
    =X_i\left(1+\frac{2X_i}{K_{ii}}+\sum_{j\ne i}\frac{X_j}{K_{ij}}\right),
$$
with terms for disallowed species omitted.  The factor $2$ in front of
$X_{ii}$ counts the two monomers contained in a homodimer.

Since $Q_i=e^{x_i}\sum_c e^{\operatorname{val}(c)}$ after factoring
out $X_i$, row $i$ compares candidate values of the form
$$
\operatorname{val}(c)=x_{a(c)}+o(c),
\tag{6.1}
$$
where the node $a(c)$ and offset $o(c)$ of each candidate are

| candidate $c$ | node $a(c)$ | offset $o(c)$ |
|---|---|---|
| monomer $i$ | $0$ | $0$ |
| heterodimer $ij$ | $j$ | $-k_{ij}$ |
| homodimer $ii$ | $i$ | $\log2-k_{ii}$ |

and $x_0=0$.  Note that $a(f(i))=g(i)$ in the notation of
`CDN intuition.md`: it is $0$ for a monomer, $j$ for a heterodimer
$ij$, and $i$ for a homodimer $ii$.  The homodimer offset contains the
multiplicity correction $\log2$; the raw species log $x_{ii}=2x_i-k_{ii}$
would give the wrong threshold.

A full-dimensional regime requires, for every row $i$ and every
competing candidate $c\ne f(i)$,
$$
\operatorname{val}(f(i))>\operatorname{val}(c).
\tag{6.2}
$$
A lower-dimensional or thin regime allows some of these inequalities to
be equalities, i.e. it requires (6.2) only with $\ge$.  For example, in
a heterodimer row $f(i)=ij$ the inequality against the monomer is
$x_j-k_{ij}>0$, against another heterodimer $il$ is
$x_j-k_{ij}>x_l-k_{il}$, and against a homodimer $ii$ is
$x_j-k_{ij}>x_i+\log2-k_{ii}$; in a monomer row it is
$0>x_j-k_{ij}$ for every competing heterodimer and
$0>x_i+\log2-k_{ii}$ for a competing homodimer; in a homodimer row it
is $x_i+\log2-k_{ii}>x_j-k_{ij}$ for every competing heterodimer and
$x_i+\log2-k_{ii}>0$ against the monomer.

## 6.2 The constraint graph

Form a directed graph with nodes
$$
0,1,\dots,n,
$$
where node $0$ is the logical non-protein node and $x_0=0$.

For every candidate $c\ne f(i)$ in row $i$, draw an edge
$$
g(i)=a(f(i))\longrightarrow a(c)
\quad\text{with weight}\quad
w=o(c)-o(f(i)).
\tag{6.3}
$$
An edge $a\to b$ of weight $w$ is read as
$$
x_a\ge x_b+w.
\tag{6.4}
$$
Indeed, (6.4) is
$$
x_{a(f(i))}\ge x_{a(c)}+o(c)-o(f(i))
\;\Longleftrightarrow\;
\operatorname{val}(f(i))\ge\operatorname{val}(c),
$$
which is exactly the row-$i$ dominance inequality.  In a heterodimer
row $f(i)=ij$ this is the familiar edge $j\to a(c)$: for a competing
heterodimer $il$ the weight is $k_{ij}-k_{il}$, for the competing
monomer the weight is $k_{ij}$ (equivalently $k_{ij}-0$, with the
offset $0$ of the monomer candidate), and for a competing homodimer
$ii$ the weight is $k_{ij}-k_{ii}+\log2$.  The monomer and homodimer
rows are the analogous specializations.

## 6.3 Strict difference-constraints lemma

**Lemma 6.1 (strict difference-constraints lemma).** A finite system of constraints

$$
x_a\ge x_b+w_e
\qquad(e\text{ an edge of a directed graph})
$$

has a solution in which every inequality is strict if and only if every
directed cycle has total weight less than $0$.

*Proof.* Necessity. Let

$$
a_1\to a_2\to\cdots\to a_m\to a_1
$$

be a cycle, with edge weights $w_1,\dots,w_m$. A strict solution gives

$$
x_{a_r}>x_{a_{r+1}}+w_r
\qquad(r=1,\dots,m),
$$

with indices taken cyclically. Summing,

$$
0=\sum_{r=1}^m(x_{a_r}-x_{a_{r+1}})>\sum_{r=1}^m w_r,
$$

so the total weight is negative.

Sufficiency. Assume every directed cycle has negative total weight.
Choose $\varepsilon>0$ so small that every simple directed cycle still
has negative total weight after every edge weight is increased by
$\varepsilon$. This is possible because there are finitely many simple
cycles, and each has a negative total.

For the modified weights $w'_e=w_e+\varepsilon$, consider

$$
x_a\ge x_b+w'_e.
\tag{6.5}
$$

Rewrite (6.5) as

$$
x_b-x_a\le -w'_e.
$$

A directed cycle in this rewritten system has total cost

$$
-\sum_{e\in C}w'_e,
$$

which is positive because $\sum_{e\in C}w'_e<0$. Hence the rewritten
system has no negative cycle. The classical difference-constraints
theorem (add a super-source and use shortest paths; no negative cycle
makes the shortest-path distances finite and feasible) therefore gives a
real solution of (6.5). That solution satisfies

$$
x_a\ge x_b+w_e+\varepsilon>x_b+w_e,
$$

so the original inequalities hold strictly. Finally, difference
constraints are invariant under a common shift of all $x_a$; choose the
shift so that $x_0=0$. This proves sufficiency. $\square$

## 6.4 The theorem

**Theorem 6.2 (constraint-graph cycle theorem).** For a fixed $K$, a
regime has a full-dimensional dominance cell if and only if every
directed cycle of its constraint graph has total weight less than $0$.

*Proof.* A full-dimensional regime requires a simultaneous strict
solution of all inequalities (6.2). By Section 6.2 these are exactly the
edge inequalities (6.4). The lemma in Section 6.3 then says that such a
strict solution exists if and only if every directed cycle has negative
total weight. Therefore the regime has a full-dimensional cell precisely
under the stated cycle condition. $\square$

**Addendum (thin regimes).** The non-strict twin of Lemma 6.1 is the
classical difference-constraints theorem: the system
$x_a\ge x_b+w_e$ (with no requirement of strictness) is feasible if and
only if every directed cycle has total weight $\le0$.  Applying it to
the non-strict dominance inequalities gives: the cell is nonempty if
and only if every directed cycle has total weight $\le0$. A zero-weight cycle
forces at least one equality, so the cell is lower-dimensional; a
positive-weight cycle makes the system infeasible. This addendum is
used in `02_regime_topology.md` for singular and thin regimes.

It is enough to test every simple directed cycle; one need not test
every closed walk, because every closed walk decomposes into simple
directed cycles and a sum of negative totals is negative.

## 6.5 Consequences

1. A cycle whose total weight is zero or positive certifies that the
   regime is not full-dimensional. Positive weight makes the inequalities
   inconsistent; zero weight forces an equality along the cycle and hence
   lowers the dimension.

2. Since the weights are differences of the logarithms $k_{ij}$ and,
   for homodimers, of $\log 2-k_{ii}$, every cycle condition has the
   form

   $$
   \sum_{e\in C}c_e k_e + m_C\log2<0
   $$

   with integer coefficients $c_e$ and integer $m_C$ (in a pure
   heterodimer network $m_C=0$).

3. If the constraint graph has no simple cycle through node $0$,
   then the theorem is a statement about the remaining nodes alone:
   deleting $0$ removes only isolated or acyclic structure and does not
   change the cycle test. If some cycle does pass through $0$, that
   cycle must still be tested; one cannot ignore node $0$ merely
   because it is non-protein. In particular the special monomer candidate
   in the candidate table contributes edges out of $0$ and is part of
   the same test.
