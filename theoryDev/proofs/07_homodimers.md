# 13. Homodimer extension

Notation is exactly that of `CDN intuition.md`.  This file extends the
foundations (`01_rop_foundations.md`), the topological criteria
(`02_regime_topology.md`), the constraint-graph theorem
(`03_constraint_graph.md`), the SISO response (`04_siso_local_response.md`),
and the global structure (`05_siso_global_structure.md`) to a network in
which some or all proteins may form homodimers in addition to
heterodimers.

The factor of two in the conserved totals is the main model-level
convention in this file: a homodimer contributes **two** monomers to the
conserved total $Q_i$.  Dominance is therefore defined by the size of
the contribution to $Q_i$, not by the raw species concentration.  This
convention agrees with the package (for example `cdn3_siso.jl` uses
$t_A=A+2AA+AB+AC$) and with the candidate log-coefficients
$\log(L_{i,c})$ used in the implementation.

## 7.1 Model and the X–QK bijection

Write $E_{\rm het}$ for the set of allowed heterodimer pairs and
$E_{\rm hom}$ for the set of allowed homodimers.

For every protein $i$ that is allowed to homodimerize, the equilibrium
relation is
$$
X_{ii}=\frac{X_i^2}{K_{ii}},
\qquad\text{equivalently}\qquad
x_{ii}=2x_i-k_{ii}.
\tag{7.1}
$$
For every allowed heterodimer $ij$ we still have
$$
X_{ij}=\frac{X_iX_j}{K_{ij}},
\qquad
x_{ij}=x_i+x_j-k_{ij}.
\tag{7.2}
$$
The total expression level of protein $i$ is
$$
Q_i
=X_i+2X_{ii}+\sum_{j\ne i}X_{ij}
=X_i\Bigl(1+\frac{2X_i}{K_{ii}}
 +\sum_{j\ne i}\frac{X_j}{K_{ij}}\Bigr),
\tag{7.3}
$$
where terms for disallowed species are omitted.  The coefficient $2$ in
front of $X_{ii}$ is not optional: a homodimer contains two molecules of
protein $i$.  In particular, if a homodimer is the dominant contribution
to row $i$, then the retained dominant term is $2X_{ii}$, not $X_{ii}$.

**Theorem 7.1 (X–QK bijection with homodimers).** Let $\Phi$ be the
map
$$
\Phi(X,K)=\bigl(Q(X,K),\,K\bigr),
\tag{7.4}
$$
where $Q(X,K)$ is given by (7.3).  Then $\Phi$ is a $C^1$
diffeomorphism onto the positive $(Q,K)$-orthant.  In particular, $K$
need not be fixed; for every fixed positive $K$ the fibre map
$X\mapsto Q(X,K)$ is a $C^1$ diffeomorphism of
$\mathbb R_{>0}^n$ onto $\mathbb R_{>0}^n$.

*Proof.* The Jacobian of $\Phi$ has the block form
$$
D\Phi(X,K)=
\begin{pmatrix}
J(X,K) & *\\[1mm]
0 & I
\end{pmatrix},
$$
where $J=\partial Q/\partial X$ at fixed $K$ is
$$
J_{ij}
=\begin{cases}
1+\dfrac{4X_i}{K_{ii}}+\displaystyle\sum_{j\ne i}\frac{X_j}{K_{ij}},
 & i=j,\\[3mm]
\dfrac{X_i}{K_{ij}}, & i\ne j\ \text{and }ij\text{ allowed},\\[1mm]
0,& \text{otherwise},
\end{cases}
$$
with homodimer/heterodimer terms omitted when not allowed.  The
diagonal homodimer term is $4X_i/K_{ii}$ because
$\partial(2X_i^2/K_{ii})/\partial X_i=4X_i/K_{ii}$.

Let $W=\operatorname{diag}(\sqrt{X_i})$.  Then $W^{-1}JW$ is symmetric
with the same diagonal entries and off-diagonal entries
$\sqrt{X_iX_j}/K_{ij}$.  For non-zero $u$,
$$
\begin{aligned}
u^\top(W^{-1}JW)u
&=\sum_i u_i^2
+\sum_{ii\text{ allowed homodimer}}\frac{4X_i}{K_{ii}}u_i^2
+\sum_{\{i,j\}\text{ allowed heterodimer}}
   \frac{1}{K_{ij}}
   \bigl(\sqrt{X_j}u_i+\sqrt{X_i}u_j\bigr)^2
>0 ,
\end{aligned}
$$
Indeed, the square for a heterodimer $\{i,j\}$ expands into its two
diagonal terms $X_j/K_{ij}$ and $X_i/K_{ij}$ plus the symmetric
cross-term; the homodimer contribution is already diagonal and
positive.  Thus $J$ is positive definite everywhere, so $\Phi$ is
a local diffeomorphism.

For properness, let $C$ be compact in the positive
$(Q,K)$-orthant.  Then on $C$,
$$
0<k_{\min}\le K_{ij}\le k_{\max},\qquad
0<q_{\min}\le Q_i\le q_{\max}.
$$
If $(X,K)\in\Phi^{-1}(C)$, then $K$ lies in a compact box and
$X_i\le Q_i\le q_{\max}$.  Also, from (7.3) and $X_j\le Q_j\le q_{\max}$,
$$
Q_i
\le X_i\Bigl(1+\sum_{j:\,\{i,j\}\in E_{\rm het}}\frac{q_{\max}}{k_{\min}}
+\frac{2q_{\max}}{k_{\min}}\mathbf 1_{ii\in E_{\rm hom}}\Bigr)
=:X_i\,C_i .
$$
Therefore $X_i$ is bounded below by
$q_{\min}/C_i>0$.  So the preimage is contained in a compact box and is
closed by continuity; hence it is compact.  Thus $\Phi$ is proper.

The image of $\Phi$ is open and closed and the target is connected;
therefore the image is the whole positive $(Q,K)$-orthant.  The
Hadamard argument used in Theorem 1.1 now gives that $\Phi$ is a
global diffeomorphism.  Restricting the global inverse to a fixed
$K$-slice gives the fibre statement.  $\square$

### 7.1.1 Candidate values and the exact correction

Let $\mathcal C_i$ be the set of allowed candidates in row $i$: the
monomer, the homodimer $ii$ when allowed, and the heterodimers $ij$
when allowed.  Define the **normalized candidate value**
$$
v_c(x)=
\begin{cases}
0, & c=i,\\[1mm]
x_i+\log 2-k_{ii}, & c=ii,\\[1mm]
x_j-k_{ij}, & c=ij\ (j\ne i).
\end{cases}
\tag{7.5}
$$
These are exactly the exponents obtained after factoring out $X_i$ from
(7.3):
$$
Q_i=e^{x_i}\sum_{c\in\mathcal C_i}e^{v_c(x)} .
\tag{7.6}
$$
Indeed, the monomer contributes $1$, the heterodimer $ij$ contributes
$X_j/K_{ij}=e^{x_j-k_{ij}}$, and the homodimer $ii$ contributes
$2X_i/K_{ii}=e^{x_i+\log 2-k_{ii}}$.  A configuration $f$ dominates
row $i$ precisely when
$$
v_{f(i)}(x)\ge v_c(x)
\qquad\text{for all }c\in\mathcal C_i,
\tag{7.7}
$$
with strict inequality for a full-dimensional cell.

If $d=f(i)$ and $m_i^f(x):=x_i+v_d(x)$ is the log of the dominant
contribution, then the exact total is
$$
q_i=m_i^f(x)+\rho_i^f(x),
\qquad
\rho_i^f(x)
=\log\Bigl(1+\sum_{\substack{c\in\mathcal C_i\\ c\ne d}}
 e^{\,v_c(x)-v_d(x)}\Bigr).
\tag{7.8}
$$
On the closed domination cell every exponent in the sum is $\le0$, so
$0\le\rho_i^f\le\log|\mathcal C_i|$.

For a homodimer row $f(i)=ii$, the dominant contribution is
$2X_i^2/K_{ii}$ and (7.8) reads
$$
\rho_i^f(x)
=\log\left(
1+\frac{K_{ii}}{2X_i}
+\frac{K_{ii}}{2X_i}\sum_{\substack{j\ne i\\ij\text{ allowed}}}
\frac{X_j}{K_{ij}}
\right).
\tag{7.9}
$$
Thus the homodimer correction has the reciprocal coefficient
$K_{ii}/(2X_i)$ and half-weighted heterodimer terms.  In particular it
is **not** obtained by the naive substitution
$X_{ii}=X_i^2/K_{ii}$ and then treating $X_{ii}$ as the retained total;
the multiplicity $2$ changes both the constant and the correction.

## 7.2 Matrix, dominating graph, and singularity

It follows from (7.6) and the definition of $m_i^f$ that the ROP
linearization has
$$
(F_f)_{i\cdot}=
\begin{cases}
e_i, & f(i)=i,\\
2e_i, & f(i)=ii,\\
e_i+e_j, & f(i)=ij,
\end{cases}
\qquad
(c_f)_i=
\begin{cases}
0, & f(i)=i,\\
\log 2-k_{ii}, & f(i)=ii,\\
-k_{ij}, & f(i)=ij.
\end{cases}
\tag{7.10}
$$
Thus $q=F_fx+c_f$ keeps the matrix row $2e_i$ for a homodimer, while
the affine constant contains the multiplicity correction
$\log 2-k_{ii}$.

The dominating graph still draws an edge for each row:

| row type | matrix row | graph |
|---|---|---|
| monomer $f(i)=i$ | $e_i$ | no outgoing edge |
| homodimer $f(i)=ii$ | $2e_i$ | self-loop $i\to i$ |
| heterodimer $f(i)=ij$ | $e_i+e_j$ | edge $i\to j$ |

Graph plus edge type recovers $F_f$.  The self-loop should be read
together with the constant $\log 2-k_{ii}$ in (7.10); the companion
candidate offset in the constraint graph is given in Section 7.3.

**Theorem 7.2 (singularity criterion with homodimers).** Let
$\Gamma_f^{\mathrm{het}}$ be the heterodimer choice graph: vertices
$1,\dots,n$, an edge $i\to j$ for every row $f(i)=ij$ with $j\ne i$.
Then
$$
\nu(f)=n-\operatorname{rank}F_f
=\#\{\text{even-length directed cycles of }\Gamma_f^{\mathrm{het}}\}.
\tag{7.11}
$$
In particular homodimer self-loops never create nullity, and if $f$ is
full-dimensional (so $\Gamma_f^{\mathrm{het}}$ has no cycles of length
$\ge3$), then
$$
\nu(f)=\#\{\text{collision 2-cycles}\}
=\#\{i<j:f(i)=f(j)=ij\}.
\tag{7.12}
$$
Thus the singularity criterion of
`02_regime_topology.md` is unchanged.

*Proof.* Write $F_f=I+A_f$.  For a monomer row, row $i$ of $A_f$ is
zero.  For a homodimer row, row $i$ of $A_f$ is $e_i$; hence on the
self-loop block $F_f$ is the $1\times1$ matrix $[2]$, with determinant
$2\ne0$.  For a heterodimer row $i\to j$, row $i$ of $A_f$ is $e_j$.
Order the heterodimer components as in Lemma 2.1, and treat each
homodimer self-loop vertex as a $1\times1$ cycle component with any
incoming non-cycle vertices ordered before it.  Then $F_f$ is block
upper triangular whose diagonal blocks are:

* $[2]$ for each homodimer self-loop,
* $I_m+P_m$ for each directed heterodimer cycle of length $m$,
* identity blocks $[1]$ for the rooted trees.

The self-loop blocks are invertible, the tree blocks are invertible,
and $\det(I_m+P_m)=0$ has nullity $1$ exactly when $m$ is even.
Summing gives (7.11).  The second statement follows from the
no-go Theorem 2.4, whose proof does not involve homodimers.  $\square$

**Theorem 7.3 (existence criterion with homodimers).** The full-dimensional
no-go theorem is unchanged:

1. If $\Gamma_f^{\mathrm{het}}$ has a directed cycle of length $\ge3$,
   then no $K$ gives $f$ a full-dimensional cell.
2. Homodimer self-loops add no heterodimer cycle.  They change one
   row block of $F_f$ from a diagonal $1$ to a diagonal $2$, so they do
   not affect the nullity count.  They do add new candidate inequalities
   because the homodimer offset is $\log 2-k_{ii}$; whether the enlarged
   strict system has a full-dimensional solution is decided by
   Theorem 7.4, not by the rank alone.
3. The ROP projection of the log-linear system to QK-space still
   loses one dimension per collision 2-cycle.  Hence the ROP SISO
   pass-through criterion of Theorem 2.6 holds verbatim, with
   "2-cycle" always meaning a heterodimer choice 2-cycle.

*Proof.* Part 1: apply the step-2 argument of Theorem 2.4 to the
length-$\ge3$ heterodimer cycle; homodimer rows are not used.  Part 2:
a homodimer row is one extra candidate among finitely many and adds no
equality between distinct monomer variables.  Part 3: the rank formula
is Theorem 7.2, and the dimension count is identical to the proof of
Theorem 2.6.  $\square$

## 7.3 Constraint graph with homodimers

The candidate-valued table of `01_rop_foundations.md` becomes

| candidate $c$ | node $a(c)$ | offset $o(c)$ |
|---|---|---|
| monomer $i$ | $0$ | $0$ |
| heterodimer $ij$ | $j$ | $-k_{ij}$ |
| homodimer $ii$ | $i$ | $\log 2-k_{ii}$ |

where $x_0=0$ and $\log$ is the natural logarithm.  Every candidate
value is
$$
\operatorname{val}(c)=x_{a(c)}+o(c)=v_c(x),
\tag{7.13}
$$
with $v_c$ from (7.5).  In particular the monomer is represented by
the value $0$, a heterodimer $ij$ by $x_j-k_{ij}$, and a homodimer
$ii$ by $x_i+\log2-k_{ii}$.

The constraint graph is built exactly as in Section 6.2: for a
dominant candidate $d=f(i)$ and each competing candidate $c\ne d$ in
row $i$, draw
$$
a(d)\longrightarrow a(c)
\qquad\text{with weight}\qquad
o(c)-o(d).
\tag{7.14}
$$
The meaning is still
$x_{a(d)}\ge x_{a(c)}+o(c)-o(d)$, i.e.
$\operatorname{val}(d)\ge\operatorname{val}(c)$.

**Theorem 7.4 (constraint-graph cycle theorem with homodimers).**
For fixed $K$, a configuration $f$ has a full-dimensional dominance
cell if and only if every directed cycle of its constraint graph has
total weight $<0$.  A (possibly lower-dimensional) cell exists iff
every directed cycle has total weight $\le0$.

*Proof.* The table (7.13) changes only the names and offsets of the
edges; the strict-difference-constraints Lemma 6.1 and its proof are
independent of how the edges were named.  Hence the proof of
Theorem 6.2 goes through verbatim, with the homodimer offset
$\log 2-k_{ii}$.  For the non-strict version use the standard
difference-constraints theorem with cycles of total weight $\le0$.
$\square$

## 7.4 SISO sign propagation with homodimers

Differentiate the row equations $q_i=(F_fx+c_f)_i$ from (7.10):

$$
dq_i=
\begin{cases}
dx_i, & f(i)=i,\\
2\,dx_i, & f(i)=ii,\\
dx_i+dx_j, & f(i)=ij .
\end{cases}
\tag{7.15}
$$

With $q_1$ as input and $q_i$ fixed for $i\ne1$, the homogeneous row
equations are
$$
\begin{cases}
dx_i=0, & f(i)=i\ \text{or }f(i)=ii,\\[1mm]
dx_i=-dx_j, & f(i)=ij,
\end{cases}
\qquad(i\ne1).
\tag{7.16}
$$

Thus monomer and homodimer rows are both stopping rows.  For the input
row,
$$
s_1=\frac{dx_1}{dq_1}=
\begin{cases}
1, & f(1)=1,\\[1mm]
\dfrac12, & f(1)=11,\\[1mm]
1, & f(1)=1j\quad\text{(regular forest)}.
\end{cases}
\tag{7.17}
$$
Indeed, if $f(1)=1j$ and the forward orbit of $j$ reached $1$, the
heterodimer choice graph would contain the cycle
$1\to j\to\cdots\to1$, which is impossible in a full-dimensional
regular regime; hence $dx_j=0$.

Define the forward orbit as in (4.6), with the rule that it stops at
any monomer or homodimer row.  Suppose $i\ne1$ and $f^d(i)=1$ with
$d$ minimal, i.e. the orbit reaches node $1$ after $d$ heterodimer
edges.  Then every edge on the path is an equation $dx=-dx$, so
$$
s_i=(-1)^d s_1
=
\begin{cases}
(-1)^d, & f(1)=1\ \text{or }f(1)=1j,\\[1mm]
\dfrac{(-1)^d}{2}, & f(1)=11.
\end{cases}
\tag{7.18}
$$
If the orbit stops instead at a monomer/homodimer root $r\ne1$, then
$s_r=0$ and the same backward induction as in Theorem 4.3 gives
$s_i=0$.  Consequently the output slopes are
$$
\frac{dx_i}{dq_1}=s_i,\qquad
\frac{dx_{ij}}{dq_1}=s_i+s_j,\qquad
\frac{dx_{ii}}{dq_1}=2s_i .
\tag{7.19}
$$

**Example 7.5 ($n=1$).** With one protein, either the monomer dominates
($f(1)=1$, $q_1=x_1$, $s_1=1$) or the homodimer dominates
($f(1)=11$, $q_1=2x_1+\log2-k_{11}$, $s_1=1/2$).  The two
contributions are equal when $X_1=K_{11}/2$, i.e. at
$q_1=k_{11}-\log2$.  As $q_1$ crosses $k_{11}-\log2$ from below, the
value of $x_1(q_1)$ is continuous while its slope drops from $1$ to
$1/2$.

**Example 7.6 (the peak/cascade example, continued).** If the
homodimer $11$ is added to the network of Section 5.2, then for
sufficiently large $q_1$ the row-1 monomer is replaced by the
homodimer $11$ (the threshold is $2X_{11}>X_1$, i.e.
$X_1>K_{11}/2$).  In the final regime
$$
f=(11,12,13,14)
$$
the input row contributes $s_1=1/2$, and rows $2,3,4$ have
$s_2=s_3=s_4=-1/2$.  Hence
$$
\frac{dx_{23}}{dq_1}=s_2+s_3=-1,
$$
so the peak of Theorem 5.3 has a further final descending segment of
slope $-1$.  The transition threshold is shifted by $\log2$ relative
to the naive species-level calculation.

### 7.4.1 Legal flips and global concatenation with homodimers

The exchange-graph construction of `06_regime_connectivity.md` uses
only the candidate-valued table.  With the table of Section 7.3, a row
$i$ may have the homodimer $ii$ as candidate, with node $i$ and offset
$\log2-k_{ii}$; a legal one-row flip may therefore be

* monomer $\leftrightarrow$ heterodimer,
* heterodimer $\leftrightarrow$ heterodimer,
* monomer $\leftrightarrow$ homodimer, or
* homodimer $\leftrightarrow$ heterodimer.

The exchange graph is built by the same rule (7.14), with the two tied
candidates relaxed to equality.  The proof of Theorem 11.1 uses only
the candidate-node-offset table and the strict difference-constraints
lemma, so it applies verbatim.  In particular "regular" still means
without collision 2-cycles; a homodimer self-loop is not a collision.
A flip to or from a homodimer has the tie equation
$x_i+\log2-k_{ii}=\operatorname{val}(c)$; the extra $\log2$ shifts the
K-threshold at which the flip becomes legal.

Likewise the global concatenation statements of
`05_siso_global_structure.md` extend: the exact curve is still a chain
of one-row transitions; on regular ROP stretches the transitions are
legal one-row flips; and the only new derivative feature is that an
input homodimer row contributes $s_1=1/2$ and a non-input homodimer
row is a stopping row with $s_i=0$.  Example 7.6 is precisely the
additional high-$q_1$ flip of the cascade provided by a row $1\to11$.

## 7.5 Saturation trend with homodimers

The proof of Theorem 5.1 is unchanged for $i\ne1$.  For row $1$ the
only new statement is:

* If the homodimer $11$ is allowed, then as $q_1\to+\infty$,
  the homodimer contribution $2X_{11}=2X_1^2/K_{11}$ dominates the
  monomer contribution $X_1$ and every heterodimer contribution
  $X_{1j}$; hence $f(1)=11$ and $g(1)=1$.
* As $q_1\to-\infty$, $2X_{11}/X_1=2X_1/K_{11}\to0$ and
  $2X_{11}/X_{1j}=2X_1K_{1j}/(K_{11}X_j)\to0$, so the homodimer cannot
  dominate row $1$; in particular $g(1)\ne1$ in this limit.

Thus, in a complete homodimer/heterodimer network, as $q_1\to+\infty$
*all* proteins are saturated by protein $1$:
$$
g(i)=1\qquad\text{for every }i=1,\dots,n.
\tag{7.20}
$$
This is the "including itself" part of the saturation trend.
