# 9, 10, 12. SISO global structure: saturation, peak/cascade, concatenation

Notation is exactly that of `CDN intuition.md`.  We work with the ROP
linearization of `01_rop_foundations.md`: $q=F_fx+c_f$, fixed $K$,
input $q_1$, and $q_2,\dots,q_n$ held constant.  Stage 1 means
heterodimers only; when homodimers are present we use the corrected
convention of `07_homodimers.md`, where a homodimer contributes
$2X_{ii}=2X_i^2/K_{ii}$ to $Q_i$.

## 5.1 Saturation trend

Let the allowed binding graph be arbitrary.  Fix positive
$Q_2,\dots,Q_n$ and let $q_1=\log Q_1$ vary.  For a node $i\ne1$ we
write $\{i,1\}\in E$ when the heterodimer $i1$ is allowed.  Recall
$g(i)=1$ exactly when $f(i)=i1$, i.e. when protein $1$ is the
saturating partner of row $i$.

**Theorem 5.1 (saturation trend).** In the exact model (hence also in
the ROP model as an asymptotic statement):

1. As $q_1\to-\infty$ (so $Q_1\to0$):
   * $X_1\to0$ and, for every $i\ne1$ with
     $\{i,1\}\in E$, $X_{i1}\to0$;
   * for every $i\ne1$, $f(i)\ne i1$, i.e. $g(i)\ne1$.
2. As $q_1\to+\infty$:
   * $X_1\to+\infty$;
   * for every $i\ne1$ with $\{i,1\}\in E$, eventually
     $f(i)=i1$, i.e. $g(i)=1$, and $X_i\to0$.  If the binding graph is
     complete (all heterodimers allowed), this holds for every
     $i\ne1$.
   * if no homodimer $11$ is allowed, eventually $f(1)=1$, i.e.
     $g(1)=0$; if the homodimer $11$ is allowed, eventually
     $f(1)=11$, i.e. $g(1)=1$.

*Proof.* Because $Q_i=X_i+2X_{ii}+\sum_jX_{ij}$ (with the
homodimer term omitted when it is not allowed) and every retained term
is non-negative,
$$
X_i\le Q_i\qquad(i=1,\dots,n).
\tag{5.1}
$$

**The low-input limit.**  As $Q_1\to0$, (5.1) gives $X_1\le Q_1\to0$,
so $X_1\to0$ and every dimer $X_{i1}=X_iX_1/K_{i1}\to0$
for $i\ne1$ with $\{i,1\}\in E$ (the remaining $i$ cannot have
$g(i)=1$ by definition).  For $i\ne1$, $Q_i$ is fixed.  Using
$X_i\le Q_i$ and $X_j\le Q_j$ in the finite sums,
$$
Q_i
=X_i\Bigl(1+\frac{2X_i}{K_{ii}}
+\sum_{\{i,j\}\in E_{\rm het}}\frac{X_j}{K_{ij}}\Bigr)
\le X_i\Bigl(1+\frac{2Q_i}{K_{ii}}
+\sum_{\{i,j\}\in E_{\rm het}}\frac{Q_j}{K_{ij}}\Bigr)
=:X_i\,C_i ,
$$
where the homodimer term is omitted if $ii$ is not allowed.  Therefore
$$
X_i\ge \frac{Q_i}{C_i}=:c_i>0 .
\tag{5.2}
$$
Thus, for small $Q_1$,
$$
X_{i1}=\frac{X_iX_1}{K_{i1}}\le \frac{Q_iX_1}{K_{i1}}<X_i ,
$$
so the monomer $X_i$ is strictly larger than the $i1$ dimer.  Hence
$D_{i1}$ cannot be the dominant contribution in row $i$.  Since
$g(i)=1\iff f(i)=i1$, we get $g(i)\ne1$.

**The high-input limit.**  First, $X_j\le Q_j$ for every $j$ and
$$
Q_1
=X_1\Bigl(1+\frac{2X_1}{K_{11}}
+\sum_{\{1,j\}\in E_{\rm het}}\frac{X_j}{K_{1j}}\Bigr)
\le X_1\Bigl(1+\frac{2X_1}{K_{11}}
+\sum_{\{1,j\}\in E_{\rm het}}\frac{Q_j}{K_{1j}}\Bigr),
\tag{5.3}
$$
with the $2X_1/K_{11}$ term omitted if the homodimer $11$ is not
allowed.  If $X_1$ stayed bounded along a sequence with $Q_1\to+\infty$,
the right-hand side of (5.3) would stay bounded, a contradiction.
Hence $X_1\to\infty$.
For $i\ne1$ with $\{i,1\}\in E$, use the row-$i$ total:
$$
Q_i\ge X_i+\frac{X_iX_1}{K_{i1}}\ge\frac{X_iX_1}{K_{i1}},
\qquad\text{so}\qquad
X_i\le \frac{K_{i1}Q_i}{X_1}\longrightarrow0 .
\tag{5.4}
$$
For every $j\ne1$, $X_j\le Q_j$ is bounded.  For each fixed
$i\ne1$ with $\{i,1\}\in E$, (5.4) gives $X_i\to0$; hence for every
allowed dimer $ij$ with $j\ne1$,
$$
X_{ij}=\frac{X_iX_j}{K_{ij}}\le X_i\,\frac{Q_j}{K_{ij}}
\longrightarrow0 .
$$
Consequently, for such an $i$, also
$X_{ii}=X_i^2/K_{ii}\to0$ if the homodimer $ii$ is allowed, and
$$
X_{i1}
=Q_i-X_i-2X_{ii}-\sum_{\substack{j\ne1\\j\ne i\\\{i,j\}\in E_{\rm het}}}X_{ij}
\longrightarrow Q_i>0 ,
\tag{5.5}
$$
while every other candidate contribution in row $i$ tends to $0$
(the homodimer contributes $2X_{ii}\to0$).  Therefore
$D_{i1}$ is strictly dominant for all sufficiently large $q_1$, so
$f(i)=i1$ and $g(i)=1$.

For row $1$, suppose first that no homodimer is allowed.  Every dimer
in row $1$ has the form $1j$ with $j\ne1$ a neighbour of $1$; from
(5.4),
$$
X_{1j}=\frac{X_1X_j}{K_{1j}}
\le X_1\frac{K_{j1}Q_j/X_1}{K_{1j}}
=\frac{K_{j1}Q_j}{K_{1j}}
$$
which is bounded, while the monomer $X_1\to\infty$.  Hence eventually
the monomer dominates row $1$, i.e. $f(1)=1$ and $g(1)=0$.

If the homodimer $11$ is allowed, its contribution to $Q_1$ is
$2X_{11}=2X_1^2/K_{11}\to\infty$, while
$$
\frac{2X_{11}}{X_1}=\frac{2X_1}{K_{11}}\to\infty .
$$
For any heterodimer $1j$,
$$
\frac{2X_{11}}{X_{1j}}
=\frac{2X_1^2/K_{11}}{X_1X_j/K_{1j}}
=\frac{2X_1K_{1j}}{K_{11}X_j}.
$$
If $j$ is a neighbour of $1$, then $X_j\to0$ by (5.4) and this ratio
also tends to $+\infty$.  If there is no $1j$ edge, the comparison
with heterodimers is absent.  Thus eventually the contribution
$2X_{11}$ dominates row $1$, i.e. $f(1)=11$ and $g(1)=1$.
$\square$

**Corollary 5.2 (eventual final regime).** In a complete heterodimer
network without homodimers, as $q_1\to+\infty$ the active configuration
is
$$
f(1)=1,\qquad f(i)=i1\quad(i=2,\dots,n).
\tag{5.6}
$$
If the homodimer $11$ is allowed, the row $1$ entry becomes
$f(1)=11$ for large enough $q_1$.

## 5.2 Peak/cascade example

The following is a completely explicit example in the ROP
linearization.  It realizes the peak/cascade pattern of
`CDN intuition.md` and gives the local slopes predicted there.

Take $n=4$, all six heterodimers allowed, and choose
$$
(k_{12},k_{13},k_{14},k_{23},k_{24},k_{34})
=\Bigl(5,\ \frac{11}{2},\ 1,\ 100,\ 0,\ 0\Bigr).
\tag{5.7}
$$
Fix
$$
q_2=q_3=1,\qquad q_4=5.
\tag{5.8}
$$

**Theorem 5.3 (peak/cascade).** In the ROP model with (5.7)–(5.8),
the strict full-dimensional branches along the input line are

$$
\begin{array}{c|c|c}
\text{interval} & f & x(q_1) \\ \hline
I_-=(-\infty,5) &
(14,24,34,4) &
(q_1-4,\,-4,\,-4,\,5) \\[1mm]
I_1=\bigl(5,\frac{11}{2}\bigr) &
(1,24,34,14) &
(q_1,\,q_1-5,\,q_1-5,\,6-q_1) \\[1mm]
I_2=\bigl(\frac{11}{2},\frac{23}{4}\bigr) &
(1,12,34,14) &
(q_1,\,6-q_1,\,q_1-5,\,6-q_1) \\[1mm]
I_3=\bigl(\frac{23}{4},\infty\bigr) &
(1,12,13,14) &
(q_1,\,6-q_1,\,\frac{13}{2}-q_1,\,6-q_1)
\end{array}
\tag{5.9}
$$
All displayed dominance inequalities are strict on the indicated open
intervals.  In particular the semi-infinite low-input branch
$I_-=(-\infty,5)$ was omitted in an earlier statement of this theorem;
it is a genuine ROP regime.

At $q_1=5$ there is a one-collision regime
$$
f_{\mathrm{col}}=(14,24,34,14),
\qquad
x(s)=(6-s,\,1-s,\,1-s,\,s),
\qquad 1<s<5 .
\tag{5.10}
$$
Its full ROP image is the codimension-one set $q_1=q_4$ in
$q$-space; imposing (5.8) gives $q_1=q_4=5$ and
$q_2=q_3=1$, so along the fixed input line the collision is met at the
single value $q_1=5$.  Its closure connects the low branch at $s=5$ to
the first high-input branch at $s=1$:
$$
x(5)=(1,-4,-4,5),\qquad x(1)=(5,0,0,1).
\tag{5.11}
$$

For the output species $23$ the branches are
$$
x_{23}=x_2+x_3-k_{23}
=
\begin{cases}
-108, & q_1\in I_-,\\[0.5mm]
-98-2s, & x=x(s)\ \text{on }f_{\mathrm{col}},\\[0.5mm]
2q_1-110, & q_1\in I_1,\\[0.5mm]
-99, & q_1\in I_2,\\[0.5mm]
-2q_1-\frac{175}{2}, & q_1\in I_3 .
\end{cases}
\tag{5.12}
$$
Thus the strict branch formulas meet the collision interval at its
endpoints: $x_{23}\to-108$ from the low branch $I_-$ and
$x_{23}\to-100$ from the first high branch $I_1$.  As $s$ runs over
$(1,5)$, the collision regime realizes every value in the interval
$(-108,-100)$, so it supplies the connecting piece; in the exact model
the correction selects a smooth path through this interval, as in
Section 5.3.3.  On the regular branches the leading slopes are $0$
(low plateau), $2$ (up to the peak $-99$ at $q_1=11/2$), $0$
(plateau), and $-2$ (final descent).

*Proof.* We solve the row equations in each branch.

**The low-input branch $I_-$.**  Take
$f=(14,24,34,4)$.  Row $4$ is the monomer, so $q_4=x_4=5$.  Rows
$2$ and $3$ give
$$
q_2=x_2+x_4=1\;\Longrightarrow\;x_2=-4,\qquad
q_3=x_3+x_4=1\;\Longrightarrow\;x_3=-4,
$$
and row $1$ gives
$$
q_1=x_1+x_4-k_{14}=x_1+4,
\qquad\text{so}\qquad x_1=q_1-4 .
$$
The normalized candidate values are $0$ for a monomer and
$x_j-k_{ij}$ for a heterodimer.  Since $q_1<5$,
$$
x_2-k_{12}=q_1-9<-4<0,\qquad
x_3-k_{13}=q_1-\frac{19}{2}< -\frac92<0,
$$
so in row $1$ the candidate $14$ (value $x_4-k_{14}=4$) beats both
heterodimers and the monomer.  In row $2$ the value
$x_4-k_{24}=5$ beats $x_1-k_{12}=q_1-9$ (which is $<-4$), the monomer
$0$, and $x_3-k_{23}=-104$.  Row $3$ is identical.  In row $4$ the
monomer value $0$ beats $x_1-k_{14}=q_1-5<0$, $x_2-k_{24}=-4$, and
$x_3-k_{34}=-4$.  Thus all inequalities are strict for every $q_1<5$.

**The collision at $q_1=5$.**  Take
$f_{\mathrm{col}}=(14,24,34,14)$.  Rows $1$ and $4$ select the same
heterodimer $14$, so their ROP equations coincide:
$$
q_1=x_1+x_4-k_{14}=x_1+x_4-1,
\qquad
q_4=x_1+x_4-1 .
$$
Hence the ROP image satisfies $q_1=q_4$; along $q_4=5$ it lies at
$q_1=5$.  Rows $2$ and $3$ give
$$
q_2=x_2+x_4=1\;\Longrightarrow\;x_2=1-x_4,\qquad
q_3=x_3+x_4=1\;\Longrightarrow\;x_3=1-x_4,
$$
and then $x_1=6-x_4$.  Writing $s=x_4$, the dominance inequalities are
$$
\begin{aligned}
\text{row }1:\quad & s-1>0,\quad s-1>-4-s,\quad s-1>-\frac92-s,\\
\text{row }2:\quad & s>0,\quad s>1-s,\quad s>-100+1-s,\\
\text{row }3:\quad & s>0,\quad s>\frac12-s,\quad s>-100+1-s,\\
\text{row }4:\quad & 5-s>0,\quad 5-s>1-s,\quad 5-s>1-s .
\end{aligned}
$$
They hold exactly for $1<s<5$.  This is a one-collision 2-cycle
($f(1)=f(4)=14$), so $F_{f_{\mathrm{col}}}$ has nullity one; the
parameter $s$ is the free mode.  The endpoints are (5.11).

**The high-input branches $I_1,I_2,I_3$.**  For $q_1>5$ the
configurations in (5.9) have $f(1)=1$, so $x_1=q_1$.  Solving rows
$2,3,4$ gives the table

| regime | $x_2$ | $x_3$ | $x_4$ |
|---|---|---|---|
| $I_1=(1,24,34,14)$ | $q_1-5$ | $q_1-5$ | $6-q_1$ |
| $I_2=(1,12,34,14)$ | $6-q_1$ | $q_1-5$ | $6-q_1$ |
| $I_3=(1,12,13,14)$ | $6-q_1$ | $\frac{13}{2}-q_1$ | $6-q_1$ |

For example, in $I_1$,
$$
q_2=x_2+x_4-k_{24}=(q_1-5)+(6-q_1)-0=1,
$$
$$
q_3=x_3+x_4-k_{34}=(q_1-5)+(6-q_1)-0=1,
\qquad
q_4=x_1+x_4-k_{14}=q_1+(6-q_1)-1=5 .
$$
The other rows are checked similarly.

For $I_1$, row $1$ is the monomer because
$x_2-k_{12}=q_1-10<0$,
$x_3-k_{13}=q_1-21/2<0$, and
$x_4-k_{14}=5-q_1<0$ when $q_1<11/2$; in row $2$, $x_4-k_{24}=6-q_1$
beats $x_1-k_{12}=q_1-5$ exactly when $q_1<11/2$; row $3$ remains
$34$ because $x_4-k_{34}=6-q_1$ beats $x_1-k_{13}=q_1-11/2$ exactly
when $q_1<23/4$; row $4$ has $14$ because
$x_1-k_{14}=q_1-1>0$ and it beats $x_2-k_{24}=q_1-5$ and
$x_3-k_{34}=q_1-5$.  This gives $f=(1,24,34,14)$ on $I_1$.
For $q_1>11/2$, row $2$ has switched to $12$; for $q_1>23/4$, row
$3$ switches to $13$.  The remaining comparisons are the same, so the
table in (5.9) follows.  At $q_1=11/2$ the candidates $24$ and $12$
tie; at $q_1=23/4$ the candidates $34$ and $13$ tie.  These are the
two regular cascade transitions.

**Derivatives.**  On the low branch $I_-$ the forward orbits are
$$
1\to4,\qquad 2\to4,\qquad 3\to4,\qquad 4\ \text{stopping},
$$
so $s_2=s_3=s_4=0$ and (for the input row) $s_1=1$; hence
$dx_{23}/dq_1=s_2+s_3=0$.

On $I_1$ the forward orbits are
$$
2\to4\to1,\qquad 3\to4\to1,\qquad 4\to1,
$$
so $s_2=(-1)^2=1$, $s_3=1$, and
$dx_{23}/dq_1=s_2+s_3=2$.  On $I_2$,
$$
2\to1,\qquad 3\to4\to1,\qquad 4\to1,
$$
so $s_2=-1$, $s_3=1$, and the slope is $0$.  On $I_3$,
$$
2\to1,\qquad 3\to1,\qquad 4\to1,
$$
so $s_2=s_3=-1$ and the slope is $-2$.  On the collision regime the
regular propagation rule does not apply; the free mode is $s$, and
$x_{23}=2(1-s)-100=-98-2s$, whose values on $1<s<5$ form the interval
$(-108,-100)$.  The displayed formulas in (5.12) follow by substituting
$k_{23}=100$.  $\square$

**Remark 5.4.** This example is an exact computation inside the ROP
model.  In the physical model the three high-input regimes and the
low-input branch occur over curved (not affine) intervals of $q_1$,
and they are joined through the collision near $q_1=5$; the output is
smooth.  The numbers $0,2,0,-2$ are the leading dominant-monomial
responses of the four strict ROP branches.  The exact derivative
contains in addition the derivative of the subdominant correction
$\rho_i^f$ of Proposition 1.4.  The correction can shift transition
locations and numerical slopes, and it selects the branch through the
collision; the ROP calculation identifies the cascade order and the
sign pattern of the leading response.

## 5.3 Global concatenation and connectivity

There are two levels of concatenation.  The first is exact and therefore
holds verbatim for the physical model of Theorem 1.1 and Corollary 1.2; the second is the
ROP/log-linear description, where the pieces are affine but collision
(codimension-one singular) interfaces can require the exact correction
to match.

### 5.3.1 Exact concatenation and one-row transitions

Fix a generic $K$ (so that no two distinct candidate equalities
define the same hyperplane in $x$-space) and fix $Q_i$ for $i\ne1$; let
$q_1$ vary.  By Corollary 1.2 the exact solution
$$
x(q_1)=T_K^{-1}(e^{q_1},Q_2,\dots,Q_n)
\tag{5.13}
$$
is a smooth curve in $x$-space.  The active configuration $f(x)$ changes
only when two candidate values in some row tie.  Each tie is a real
analytic hypersurface
$$
\operatorname{val}(c)=\operatorname{val}(d)
\tag{5.14}
$$
in $x$-space; its image under the diffeomorphism $T_K$ is a real
analytic hypersurface in $q$-space.  Call the line $L$ (i.e. the choice
of $Q_2,\dots,Q_n$) **generic** when it is not contained in any such
hypersurface, does not meet the pairwise intersection of any two
distinct such hypersurfaces, and meets every hypersurface it does meet
transversely.

**Theorem 5.5 (exact global concatenation).** Let $K$ and a generic
input line $L$ be fixed as above.  Then:

1. $x_{\mathrm{out}}(q_1)$ is a smooth function of $q_1$ for all
   $q_1$.  Hence there is no jump at any regime boundary.
2. The active configuration is piecewise constant along $L$, and at
   each transition value exactly one row of $f$ changes.  Consequently
   consecutive full-dimensional regimes along the line differ in
   exactly one row.
3. The global output is the concatenation of its restrictions to these
   intervals; the transition values are isolated (and finite on every
   compact subinterval of $q_1$).

*Proof.* Item 1 follows by composing the smooth inverse
$T_K^{-1}$ with the smooth curve $q_1\mapsto(e^{q_1},Q_2,\dots,Q_n)$ and
projecting to the output coordinate.  For items 2 and 3, the
$x$-space is partitioned by the finitely many tie hyperplanes (5.14)
into open dominance cells.  Their images under $T_K$ partition $q$-space
up to the lower-dimensional union of hypersurfaces.  A generic line
avoids all pairwise intersections, so at a crossing at most one row has
a tie.  If the tying pair is at the maximum of that row (the only case
that can change the active configuration), crossing changes exactly
that row; a tie between two non-maximal candidates does not change
$f$.  With this definition of transition value, the transition values
are isolated by generic transversality, and only finitely many can
occur on a compact interval.  $\square$

Theorem 5.5 is the exact answer to "the overall function is a
concatenation of regimes": in the physical model the concatenation is
automatic and continuous, and only one row changes at each generic
boundary.

### 5.3.2 ROP concatenation on regular strata

We now describe the ROP local response along the exact curve
$x(q_1)=T_K^{-1}(e^{q_1},Q_2,\dots,Q_n)$ of Section 5.3.1.  As in the
exact theorem, the $x$-space dominance cells partition $x$-space, and
the curve moves from one cell to another across codimension-one
facets.  Suppose a segment of the curve is such that all cells it
meets are **regular** full-dimensional ROP regimes.  Let $\mathcal R_K$
be the graph whose vertices are the full-dimensional regular regimes
at $K$, with an edge when two cells share a codimension-one face.  By
`06_regime_connectivity.md` this is equivalent to differing in one row
and satisfying the legal-flip condition (11.2).

**Theorem 5.6 (regular ROP concatenation).** Under the preceding
assumption, the segment meets a finite sequence of regular cells
$$
C_{f_1},\ C_{f_2},\ \dots,\ C_{f_M}
$$
separated by facet crossings.  Consecutive regimes $f_r,f_{r+1}$ differ
in exactly one row and satisfy the legal-flip condition (11.2), so
$f_1,\dots,f_M$ is a path in $\mathcal R_K$.  On $C_{f_r}$, the ROP
linearization $q=F_{f_r}x+c_{f_r}$ is invertible; differentiating it
with $q_2,\dots,q_n$ fixed gives an affine local response, and the
derivatives of all monomer and species logs are given by the
sign-propagation rule of Theorem 4.3.

*Proof.* The dominance cells partition the exact $x$-space; a generic
segment crosses only codimension-one facets and at most one facet at a
time (the codimension-two intersections are avoided by the generic
choice of the input line).  Hence the sequence is finite and
consecutive cells share a facet.  For regular full-dimensional cells,
Theorem 11.1 applies and gives the one-row legal-flip condition.  On
each cell $F_{f_r}$ is invertible; applying (4.4)–(4.5) to the ROP
linearization gives the stated sign propagation.  $\square$

In the exact model, the output itself is smooth across these facet
crossings by Theorem 5.5; the ROP assertion is that the local affine
response and its sign pattern are those of the regime's linearization.
Non-adjacent ROP cells may have overlapping $q$-images (the ROP map is
an approximation), so we state the concatenation in terms of the exact
$x$-curve, not as a tiling of $q$-space.

Once the curve leaves the regular set, however, the collision
interface has to be treated separately.

### 5.3.3 Collision interfaces and the missing null direction

Let $f$ have exactly one collision 2-cycle and no longer choice cycle.
By Theorem 2.6 its ROP image has codimension one, and by Theorem 4.3
the linear system determines all derivatives only up to one free mode:
the one-dimensional kernel of $F_f$.  In the exact model this cell is a
full-dimensional open region (Corollary 1.2), so a SISO line that meets
it traverses it over an interval of $q_1$.  The ROP image is only the codimension-one
locus obtained by dropping the subdominant terms, and a generic ROP
input line either misses that locus or meets it at an isolated value.
Differentiating the exact equations includes
the derivative of the correction $\rho^f$ of Proposition 1.4; the exact
Jacobian is invertible, so this derivative supplies the missing
equation that determines the kernel mode and makes the exact branch
smooth across the collision interval.  The ROP sign rules alone do not
determine the collision piece; this is the reason the informal ROP
statement allows a *single* 2-cycle to be crossed but forbids two or
more.

The simplest instance shows the matching quantitatively.

**Example 5.7 ($n=2$, collision crossing).**  Take $k_{12}=0$ and fix
$q_2=c>0$; the input is $q_1$.  In the ROP model the regular regimes
are
$$
(A,D):\quad q_1=x_1,\ q_2=x_1+x_2
\quad\Longrightarrow\quad
x_2=c-q_1,\quad \frac{dx_2}{dq_1}=-1,
\qquad(q_1>c),
$$
and
$$
(D,B):\quad q_1=x_1+x_2,\ q_2=x_2
\quad\Longrightarrow\quad
x_1=q_1-c,\quad \frac{dx_2}{dq_1}=0,
\qquad(q_1<c).
$$
The collision regime $f=(D,D)$ has ROP image $q_1=q_2=c$ and null
direction $x_1+x_2=c$, so its sign propagation leaves one free
parameter.  The line $q_2=c$ meets the exact collision region in an
interval; the ROP point $q_1=q_2=c$ is a representative interior point
of that interval, not itself an exact transition point.  The exact
one-row walls are where one of $X_1,X_2$ crosses $K_{12}$; for this
symmetric choice the active exact regular regimes immediately below
and above the collision interval are $(D,B)$ and $(A,D)$,
respectively.  For the exact model (in logs) the equations are
$$
q_1=x_1+\log\!\Bigl(1+\frac{e^{x_2}}{K_{12}}\Bigr),
\qquad
q_2=x_2+\log\!\Bigl(1+\frac{e^{x_1}}{K_{12}}\Bigr).
\tag{5.15}
$$
With $k_{12}=0$, so $K_{12}=1$, and $q_2=c$ fixed, differentiation
gives
$$
0=dx_2+\frac{e^{x_1}}{1+e^{x_1}}dx_1,
\qquad
dq_1=dx_1+\frac{e^{x_2}}{1+e^{x_2}}dx_2.
\tag{5.16}
$$
At the symmetric collision point $q_1=q_2=c$ uniqueness gives
$x_1=x_2=x$, where
$$
c=x+\log(1+e^x).
\tag{5.17}
$$
Writing $a=e^x/(1+e^x)$, equations (5.16) yield
$$
\frac{dx_2}{dq_1}
=-\frac{a}{1-a^2}
=-\frac{e^x(1+e^x)}{1+2e^x}.
\tag{5.18}
$$
For example, take $x=\log(3/2)$, so $e^x=3/2$ and
$c=\log(3/2)+\log(5/2)=\log(15/4)$.  The point is a strict collision
point ($X_1=X_2=3/2>K_{12}=1$), and (5.18) gives the exact slope
$-15/16$, which lies strictly between the two ROP one-sided slopes
$0$ and $-1$.  Thus the collision point is selected by the subdominant
terms, exactly as claimed.

### 5.3.4 Connectivity along an input line

Combining Theorems 5.5 and 5.6 gives the precise connectivity statement
used for SISO functions.

**Corollary 5.8 (connectivity and endpoints).** For generic $K$ and a
generic input line:

1. In the exact model the sequence of full-dimensional regimes is a
   connected chain of one-row transitions.
2. Within any maximal stretch that avoids collision regimes, the
   sequence is a path in the legal flip graph $\mathcal R_K$.
3. For a complete heterodimer network, the low-$q_1$ end has
   $g(i)\ne1$ for every $i\ne1$, and the high-$q_1$ end has $g(i)=1$
   for every $i\ne1$.  If the homodimer $11$ is allowed, the high end
   also has $g(1)=1$.

*Proof.* Item 1 follows from Theorem 5.5.  Item 2 is Theorem 5.6.
Item 3 is Theorem 5.1.  $\square$

**Remark 5.9 (scope).** The legal-flip graph controls regular pieces and
their affine slopes.  A collision piece is a genuine codimension-one
interface in the ROP model; it is traversed in the exact model and
selected by the correction $\rho$, as in Example 5.7.  Two or more
collisions have codimension at least two in the ROP $q$-image and are
missed by a generic SISO line.  A longer choice cycle has an empty
strict cell; its explicitly defined non-strict closure is
lower-dimensional and can be met by a generic line at most at isolated
parameter values (Theorem 2.6), so it cannot contribute an interval.
Hence in neither case does a concatenation problem over an interval
arise along a generic line.
