# 11. Regime connectivity: legal one-row flips at fixed K

Notation is exactly that of `CDN intuition.md`. We work at a fixed
generic $K$ and consider regular regimes, i.e. regimes whose dominating
graph has no 2-cycle and therefore no collision.

## 11.1 One-row flips

Let $f$ and $g$ be two regimes that differ in exactly one row $i$:

$$
a=f(i),\qquad b=g(i),\qquad f(l)=g(l)\ \ (l\ne i).
$$

On a common codimension-one face, the two candidates $a$ and $b$ tie,
while every other candidate in row $i$ stays strictly below the tie, and
every other row keeps its strict dominance pattern.

For each candidate $c$ in row $i$, record its value and its node:

| candidate $c$ | value | node | offset |
|---|---|---|---|
| monomer $i$ | $0$ | $0$ | $0$ |
| heterodimer $ij$ | $x_j-k_{ij}$ | $j$ | $-k_{ij}$ |
| homodimer $ii$ | $x_i+\log2-k_{ii}$ | $i$ | $\log2-k_{ii}$ |

In the Stage-1 heterodimer setting only the first two rows
occur.  The homodimer row is used by the extension in
`07_homodimers.md`; the exchange-graph proof below uses only the
candidate/node/offset formalism, and a homodimer self-loop does not
destroy the invertibility of $F_f$ for a regular regime (Theorem 7.2).

Thus every candidate value has the form

$$
\operatorname{val}(c)=x_{\operatorname{node}(c)}+\operatorname{off}(c).
$$

## 11.2 The exchange graph

Use the same edge convention as the constraint graph: an edge $u\to v$
with weight $w$ means

$$
x_u\ge x_v+w.
$$

If candidate $d$ is required to beat candidate $c$, then

$$
\operatorname{val}(d)\ge\operatorname{val}(c)
$$

becomes

$$
x_{\operatorname{node}(d)}
\ge
x_{\operatorname{node}(c)}
+\bigl(\operatorname{off}(c)-\operatorname{off}(d)\bigr).
$$

So we draw

$$
\operatorname{node}(d)\longrightarrow\operatorname{node}(c)
\quad\text{with weight}\quad
\operatorname{off}(c)-\operatorname{off}(d).
\tag{11.1}
$$

The exchange graph $H(f,g)$ is built as follows.

1. For every row $l\ne i$, add the strict edge (11.1) for
   $d=f(l)$ and every competing candidate $c$.

2. For row $i$, add the strict edge (11.1) for $d=a$ and every
   competing candidate $c\ne a,b$, and the strict edge (11.1) for
   $d=b$ and every competing candidate $c\ne a,b$.

3. Add the two non-strict tie edges

   $$
   \operatorname{node}(a)\to\operatorname{node}(b),
   \qquad
   \operatorname{node}(b)\to\operatorname{node}(a),
   $$

   with weights given by (11.1) for the corresponding ordered pair.

A cycle is called **strict** if it contains at least one strict edge.

## 11.3 The fixed-K legal-flip theorem

**Theorem 11.1 (fixed-$K$ legal-flip theorem).** Let $K$ be fixed and generic, and let $f$ and $g$ be
full-dimensional regular regimes. Then $f$ and $g$ share a
codimension-one face if and only if:

1. they differ in exactly one row $i$, and
2. every directed cycle of the exchange graph $H(f,g)$ satisfies

$$
\sum_{e\in C}w_e<0
\quad\text{if $C$ is strict},
\qquad
\sum_{e\in C}w_e\le0
\quad\text{if $C$ is non-strict}.
\tag{11.2}
$$

Equivalently, give each edge the lexicographic weight

$$
(w_e,s_e),
\qquad
s_e=
\begin{cases}
1,&e\text{ strict},\\
0,&e\text{ non-strict},
\end{cases}
$$

ordered lexicographically. Then $f$ and $g$ are adjacent if and only if
$H(f,g)$ has no directed cycle of positive total lexicographic weight.

*Proof.* A codimension-one face of a regime cell lies in one domination
hyperplane, so two regimes sharing such a face must agree in all rows
except the row whose comparison is equal on that face. This proves
necessity of item 1.

Assume now that $f$ and $g$ differ only in row $i$. The relative
interior of the intersection of their closures consists exactly of the
solutions of the following system:

- the strict row constraints of $f$ for rows $l\ne i$;
- the strict requirement that both $a$ and $b$ beat every other
  candidate of row $i$;
- the equality $\operatorname{val}(a)=\operatorname{val}(b)$.

The exchange graph encodes this system with the edge convention (11.1).
The equality is encoded by the two opposite non-strict tie edges, and
all other inequalities are encoded by strict edges.

We now use the same strict-difference-constraints argument as for the
constraint-graph theorem. Summing the inequalities around a directed
cycle gives:

- if the cycle contains a strict edge, its total weight must be
  negative;
- if the cycle contains only non-strict edges, its total weight must be
  at most zero.

These two conditions are exactly (11.2). With the lexicographic weight
$(w_e,s_e)$, they are exactly the statement that no cycle has positive
total weight: a positive first component means a positive ordinary
total, and a zero first component with positive second component means a
zero-total strict cycle.

Sufficiency follows by increasing every strict weight by a sufficiently
small $\varepsilon>0$ and applying the difference-constraints theorem,
as in the proof of the constraint-graph theorem. Necessity follows by
summing the strict and non-strict inequalities around the cycle.

Finally, for regular regimes the linear map from the $x$-variables to
the $q$-variables is invertible. Hence a codimension-one face in
$x$-space remains codimension one in $q$-space. This proves the stated
adjacency criterion. $\square$

## 11.4 Example: n = 3

Take

$$
f=(x_1,x_2,x_3),\qquad
g=(x_1,x_2,x_{13}),
$$

so row 3 changes from the monomer to the heterodimer $D_{13}$. The tie
is

$$
x_1-k_{13}=0.
$$

The remaining strict inequalities reduce to

$$
k_{12}>k_{13},
$$

which is equivalently

$$
K_{12}>K_{13}.
$$

Thus this one-row change is legal exactly in the K-chamber where
$K_{12}>K_{13}$. This shows how the fixed-K adjacency theorem selects
the K-orderings in which a one-row flip is active.

## 11.5 Local generation

The theorem gives a local algorithm. Given one regular regime $f$:

1. for each row $i$ and each candidate $b\ne f(i)$, form $g$ by setting
   $g(i)=b$ and $g(l)=f(l)$ for $l\ne i$;
2. build the exchange graph $H(f,g)$;
3. test (11.2).

The legal $g$ produced in this way are exactly the neighbours of $f$ in
the fixed-K regime graph. There are $O(n^2)$ candidate neighbours, each
with an $O(n^2)$-edge exchange graph, and the test is polynomial in
$n$. This avoids enumerating the $n^n$ configurations globally.
