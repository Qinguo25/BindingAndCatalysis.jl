# 4–5. Regime topology: singularity and existence criteria

Notation is exactly that of `CDN intuition.md`, with the ROP
linearization of `01_rop_foundations.md`.  We continue in Stage 1
(heterodimers only); `07_homodimers.md` gives the homodimer extension,
where a self-loop changes a diagonal block of $F_f$ and the affine
constants and candidate offsets acquire the multiplicity term
$\log2-k_{ii}$.

Recall that a dominating configuration $f$ gives

$$
q=F_f x+c_f,
\tag{2.1}
$$

where $F_f$ is the dominating-species matrix (1.13) and $g$ is the
saturating-protein map (1.6).  We call the ROP regime **regular** when
the choice map of $f$ has no 2-cycle (equivalently, no row collision:
two proteins never choose the same dimer as their dominant species).
The exact nonlinear map $T_K$ is a global diffeomorphism by
Corollary 1.2 (the fixed-$K$ fibre of Theorem 1.1), so the word
*singular* below always refers to the
ROP/log-linear model (2.1) and to the matrix
$[P_f;N]$ of the ROP framework, not to the exact equilibrium map.
This is exactly the sense in which the original notes use
"singular in QK-space".

## 2.1 The choice map and its functional graph

Since a dimer row $f(i)=ij$ defines an ordered pair $(i,j)$, define
the **choice map** $\varphi$ of a Stage-1 configuration by

$$
\varphi(i)=
\begin{cases}
i, & f(i)=i\ \text{(monomer row)},\\
j, & f(i)=ij\ \text{(heterodimer row)}.
\end{cases}
\tag{2.2}
$$

The **heterodimer choice graph** $\Gamma_f$ has vertices
$1,\dots,n$ and an edge $i\to j$ whenever $f(i)=ij$ with $j\ne i$.
Monomer vertices have no outgoing edge.  Every vertex has outdegree
$0$ or $1$, so each connected component of $\Gamma_f$ is either

* an **in-tree** rooted at a monomer vertex (all arrows point toward
  the root), or
* a **directed cycle** with in-trees attached to its vertices.

This is the same graph as the dominating graph of
`01_rop_foundations.md`, except that we suppress the self-loop notation
and mark monomer roots.

## 2.2 Singularity criterion

### 2.2.1 Nullity of the ROP matrix

Let $F_f$ be the matrix (1.13).  Its **nullity** is
$$
\nu(f)=n-\operatorname{rank}F_f .
\tag{2.3}
$$

This is also the nullity of the ROP matrix $M_f=[P_f;N]$ obtained
before eliminating the dimer variables.  Here the variables are
$(x_i,x_{ij})$, $N$ is the matrix of equilibrium relations
$x_i+x_j-x_{ij}=k_{ij}$, and $P_f$ is the row-selection matrix of the
dominant species.  Since $N=[B\mid -I]$, its kernel is parameterized
by free increments $u=(u_i)$ with $v_{ij}=u_i+u_j$.  On this kernel,
$P_f$ acts by the monomer-level matrix $F_f$:
$$
P_f(u,v)=F_fu .
$$
Therefore $\ker M_f\cong\ker F_f$, and the two nullities coincide.

**Lemma 2.1 (rank of $F_f$).** For every Stage-1 configuration $f$,
$$
\nu(f)=\#\{\text{even-length directed cycles of }\Gamma_f\}.
\tag{2.4}
$$

*Proof.* Write $F_f=I+A_f$, where $A_f$ has a $1$ in position
$(i,f(i))$ when $f(i)\ne i$, and a zero row when $f(i)=i$.  This is the
adjacency matrix of $\Gamma_f$.  Consider one component of
$\Gamma_f$.

*If the component is an in-tree rooted at a monomer*, order vertices
so that every child precedes its parent.  Then $A_f$ on this component
is strictly upper triangular, so $F_f=I+A_f$ is unit upper triangular
and has determinant $1$.

*If the component contains a directed cycle*
$v_1\to v_2\to\cdots\to v_m\to v_1$, order the vertices so that all non-cycle vertices in
the in-trees come before the cycle vertices they eventually reach.
Then $A_f$ is block upper triangular with identity diagonal blocks for
the trees and the $m\times m$ cyclic permutation matrix $P_m$ on the
cycle block:
$$
P_m e_{v_a}=e_{v_{a+1}}\qquad(a\bmod m).
$$
Hence
$$
\det (I_m+P_m)=1+(-1)^{m+1}
=
\begin{cases}
2,&m\text{ odd},\\
0,&m\text{ even}.
\end{cases}
\tag{2.5}
$$
For $m$ even, $I_m+P_m$ is the incidence-type matrix of an even cycle;
its kernel is one-dimensional (for instance the alternating vector
$1,-1,1,-1,\dots$).  Therefore this component contributes nullity $1$
when $m$ is even, and nullity $0$ when $m$ is odd.  Since $F_f$ is
block triangular with these diagonal blocks, summing the contributions
proves (2.4).  $\square$

**Corollary 2.2 (singularity criterion).** For a Stage-1
configuration $f$, the ROP linear model (2.1) is singular, i.e.
$\nu(f)>0$, if and only if $\Gamma_f$ has an even directed cycle.
If in addition $f$ is full-dimensional (see Theorem 2.4 below), then
$\Gamma_f$ has no directed cycles of length $\ge3$.  In that case the
even cycles are precisely the collision 2-cycles, and

$$
\nu(f)=\#\{\text{2-cycles of }\Gamma_f\}
=\#\{\text{row collisions of }f\}.
\tag{2.6}
$$

In particular:

* singular and nullity $1$ $\iff$ there is exactly one collision
  2-cycle;
* singular and nullity $k$ $\iff$ there are exactly $k$ collision
  2-cycles.

*Proof.* The first assertion is Lemma 2.1.  The second is Theorem 2.4 (no choice cycle of length $\ge3$ can be full-dimensional), and
then the only even cycles available are 2-cycles.  A 2-cycle
$i\leftrightarrow j$ means $f(i)=f(j)=ij$, i.e. two rows choose the
same dimer; this is exactly the collision of the original text.  The
nullity count follows from (2.4).  $\square$

**Remark 2.3 ("exactly one 2-cycle").** Read literally, the sentence
"singular iff the graph contains exactly one 2-cycle" is too strong:
two disjoint collisions give nullity $2$, and a 4-cycle is singular
with no 2-cycle at all.  The correct interpretation of the original
statement is Corollary 2.2: among full-dimensional configurations the
only singular cycles are collision 2-cycles, and *nullity one*
corresponds to *exactly one* collision.  This is the form used by the
package: a collision gives a rank-one singular direction, two
collisions give a rank-two defect and no $H/H_0$ propagate.

### 2.2.2 Two examples

1. **Collision.** For $n=2$, take $f(1)=f(2)=12$.  Then
   $$
   \Gamma_f:\ 1\leftrightarrow 2,\qquad
   F_f=\begin{pmatrix}1&1\\1&1\end{pmatrix},
   $$
   so $\nu=1$.  The two rows give $q_1=q_2=x_1+x_2-k_{12}$, the
   familiar singular line of the two-node network.

2. **A non-full-dimensional even cycle.** For $n=4$, take
   $f=(2,3,4,1)$, i.e. $1\to2\to3\to4\to1$.  Then
   $$
   F_f=\begin{pmatrix}
   1&1&0&0\\
   0&1&1&0\\
   0&0&1&1\\
   1&0&0&1
   \end{pmatrix},
   $$
   and $\det F_f=0$, so $\nu=1$.  There is no 2-cycle; nevertheless
   Theorem 2.4 below shows that this configuration has no
   full-dimensional dominance cell.  Thus this is a singular
  *non-existent* strict regime: it has no full-dimensional cell.  Its
   non-strict closure, if nonempty, is a thin (lower-dimensional)
   face; the strict cell itself is empty.

## 2.3 Existence criterion

### 2.3.1 Choice cycles of length at least three are never full-dimensional

**Theorem 2.4 (existence/no-go).** Suppose that the choice graph
$\Gamma_f$ contains a directed cycle
$$
i_1\to i_2\to\cdots\to i_m\to i_1,
\qquad m\ge3 ,
$$
i.e. $f(i_a)=i_a i_{a+1}$ for all $a$ (indices modulo $m$).  Then the
strict dominance inequalities
$$
m_{i_a}^{f}(x)>m_{i_a}^{c}(x)
\qquad\text{for every competitor }c\ne f(i_a)
\tag{2.7}
$$
have no solution, for every $K>0$.  Consequently $f$ has no
full-dimensional regime cell in X-space, hence no full-dimensional
regime cell in QK-space.

*Proof.* For each $a$, row $i_a$ has dominant dimer
$D_{i_a i_{a+1}}$, and $D_{i_a i_{a-1}}$ is also one of its candidate
dimers (the edge $i_{a-1}i_a$ is allowed because row $i_{a-1}$ chose
it).  The strict inequality of (2.7) comparing these two candidates is
$$
x_{i_{a+1}}-k_{i_a i_{a+1}}
\;>\;
x_{i_{a-1}}-k_{i_a i_{a-1}} .
\tag{2.8}
$$
Rearranging and summing over $a=1,\dots,m$ gives
$$
\sum_{a=1}^m\bigl(x_{i_{a+1}}-x_{i_{a-1}}\bigr)
>
\sum_{a=1}^m
\bigl(k_{i_a i_{a+1}}-k_{i_a i_{a-1}}\bigr).
\tag{2.9}
$$
On the left, each $x_{i_b}$ occurs exactly once with a plus sign (as
$i_{a+1}$) and once with a minus sign (as $i_{a-1}$), so the left side
is $0$.  On the right, the first sum runs over the $m$ edges of the
cycle and the second is the same sum after the substitution
$a\mapsto a-1$; because $K_{uv}=K_{vu}$ the right side is also $0$.  Thus
(2.9) would read $0>0$, a contradiction.  Therefore no strict solution
exists.  $\square$

**Corollary 2.5.** A full-dimensional regime has a choice graph whose
only directed cycles are 2-cycles.  Equivalently, in Stage 1, every
component of $\Gamma_f$ is an in-tree rooted at a monomer, possibly
with one 2-cycle inserted.  Thus the hypotheses of Corollary 2.2 are
the natural ones.

### 2.3.2 The precise "function can pass through" criterion

Let $U_f\subset\mathbb R^n$ be the (possibly empty) full-dimensional
cell of configuration $f$ in $x$-coordinates, and let
$D_f=F_f(U_f)+c_f$ be its image in ROP $q$-coordinates.  By
Lemma 2.1,

$$
\dim D_f=\operatorname{rank}F_f=n-\nu(f)
\tag{2.10}
$$

whenever $U_f\ne\emptyset$.  Let $L$ be a one-parameter input line:
$q_1$ varies and $q_i$ is fixed for $i\ne1$.

**Theorem 2.6 (SISO pass-through criterion).** In the ROP
linearization:

1. If $f$ has a choice cycle of length $\ge3$, then the strict cell
   $U_f$ and its image $D_f$ are empty (Theorem 2.4).  Consequently a
   generic input line cannot meet $D_f$ at all.  The non-strict closure
   of such a regime is analyzed separately in the proof below.
2. If $f$ has no such cycle, has $k$ collision 2-cycles, and
   $U_f\ne\varnothing$, then $\operatorname{codim}D_f=k$.
   Consequently:
   * $k=0$: an input line whose fixed offsets lie in the open
     projection of $D_f$ meets $D_f$ in an open interval; these offsets
     form an open nonempty set.  Thus $x_{\mathrm{out}}$ has a genuine
     function branch through the regime;
   * $k=1$: a generic input line can meet $D_f$ only at an isolated
     value of $q_1$ (a singular point), never in an interval;
   * $k\ge2$: a generic input line misses $D_f$ altogether; such a
     regime is not visible to a generic one-parameter SISO protocol.

*Proof.* Part 1: By Theorem 2.4, if $f$ has a choice cycle of length
$\ge3$, then the strict cell $U_f$ is empty.  Hence
$D_f=F_f(U_f)+c_f=\varnothing$, and the assertions about a generic
input line meeting $D_f$ are vacuous.

For readers who want to include lower-dimensional crossings, write
$\operatorname{val}(c)$ for the normalized candidate value of
`03_constraint_graph.md` (in Stage 1 it is $0$ for the monomer and
$x_j-k_{ij}$ for a heterodimer $ij$), and define the closed
(non-strict) cell explicitly:
$$
V_f=\bigl\{x:\operatorname{val}(f(i))\ge\operatorname{val}(c)
\quad\text{for all }i\text{ and all }c\ne f(i)\bigr\},
\qquad
D_f^{\mathrm{cl}}=F_f(V_f)+c_f .
$$
Let $i_1\to i_2\to\cdots\to i_m\to i_1$ ($m\ge3$) be a choice
cycle, so row $i_a$ has dominant candidate $i_ai_{a+1}$ and competitor
$i_ai_{a-1}$.  Put
$$
\delta_a(x)
=\operatorname{val}(i_ai_{a+1})-\operatorname{val}(i_ai_{a-1})
=x_{i_{a+1}}-k_{i_ai_{a+1}}
 -x_{i_{a-1}}+k_{i_ai_{a-1}} .
$$
On $V_f$ we have $\delta_a\ge0$ for every $a$, while the sum
argument of Theorem 2.4 gives $\sum_a\delta_a=0$.  Therefore
$\delta_a=0$ on $V_f$ for every $a$; in particular $V_f$ is
contained in the proper affine hyperplane $\{\delta_1=0\}$, so
$\dim D_f^{\mathrm{cl}}\le n-1$.  By the generic-fiber theorem for
semialgebraic maps, the offsets $q_2,\dots,q_n$ whose fiber is
positive-dimensional form a semialgebraic subset of dimension at most
$n-2$.  Hence for a generic choice of these offsets the input line
meets $D_f^{\mathrm{cl}}$ in a finite set (or misses it), and it cannot
contain an interval.  Non-generic offsets
may give positive-dimensional intersections, and those are outside the
strict-cell statement of Part 1.

Part 2 follows from Theorem 2.4 and Lemma 2.1.  If there are exactly
$k$ collision 2-cycles and no longer cycles, then $\nu(f)=k$ by
(2.6); if $U_f\ne\varnothing$, then $D_f$ is open in an affine
subspace of codimension $k$.  For $k=0$ this
subspace is all of $\mathbb R^n$, so a line whose fixed offsets lie in
the open projection meets $D_f$ in an open interval.  For $k\ge1$,
write the affine hull as the solution set of $k$ independent affine
equations, and decompose the equation
$q_0+t e_1\in c+\operatorname{im}F_f$ into its components in the
$k$-dimensional normal space.  Let $v\in\mathbb R^k$ be the normal
component of the line direction $e_1$ and let $u_0\in\mathbb R^k$ be
the normal component of the fixed offset $q_0$.

* If $v\ne0$, the equation forces $t$ to lie on the affine line
  $\{u_0+t v=0\}$ in $\mathbb R^k$.  For $k=1$ this has a unique
  solution; for $k\ge2$ it has a solution only for the codimension-one
  set of offsets with $u_0\in\mathbb R v$, which is non-generic.
* If $v=0$, the line is parallel to the affine hull; it lies in the
  hull only when $u_0=0$, which imposes $k$ conditions on the offset
  and is non-generic for every $k\ge1$.

Thus for $k=1$ a generic line meeting the hull meets it in one isolated
point, and for $k\ge2$ a generic line misses the hull entirely.  This
proves the three cases.  $\square$

**Corollary 2.7 (the informal existence criterion).** In the ROP
linearization, and in the sense of a generic one-parameter input
protocol, a regime can contribute a function branch on an interval
only if its dominating graph has no
directed cycle of length $\ge3$ and no collision 2-cycle.  A single
collision is a codimension-one singular interface in the ROP model
(met at an isolated input value), and two or more collisions, or any
longer choice cycle, make the regime unobservable as an interval
branch along a generic SISO line.  In the exact model the one-collision
cell is full-dimensional; the codimension-one statement is a statement
about its ROP projection.  This is the precise version of the original
statement that a regime "does not exist" when there is a cycle of
length $\ge3$ or more than one 2-cycle.

**Remark 2.8 (exact nonlinear model).** By Theorem 1.1 and its fixed-$K$ case (Corollary 1.2), the exact
map $x\mapsto q$ is a diffeomorphism for every $K$.  Therefore, in the
exact model every positive $q$ has a unique positive $x$, and the
phenomena in Theorem 2.6 are properties of the piecewise-linear ROP
projection, i.e. of the collapse of different rows onto the same
dominant species.  In particular, if a one-collision cell is
nonempty, it has a full-dimensional exact $q$-image, while its ROP
image is the codimension-one singular interface; the exact correction and the
matching of a SISO path through that interface are described in
Section 5.3.3 of `05_siso_global_structure.md`.  This is why "singular
in QK-space" is a statement about $[P_f;N]$ and not about global
invertibility of the physical equilibrium.
