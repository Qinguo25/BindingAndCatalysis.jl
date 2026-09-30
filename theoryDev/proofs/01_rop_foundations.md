# 1–3. ROP foundations: X–QK bijection, regime linearization, dominating graph

Notation is exactly that of `CDN intuition.md`.

Throughout this file we are in Stage 1 of the notation policy: the
binding graph is a simple graph on proteins $1,\dots,n$ with one
heterodimer $ij$ for every allowed pair $\{i,j\}$; homodimers are
treated in `07_homodimers.md`.  Write

$$
X_i=\text{free monomer concentration},\qquad
X_{ij}=\text{dimer concentration},
$$

for $i<j$ an allowed edge, and write $Q_i$ for the total (expression)
level of protein $i$.  The dissociation constant of $i$ and $j$ is
$K_{ij}>0$ (the package convention: $K_{ij}=X_iX_j/X_{ij}$, so small
$K$ means tight binding).  Lower-case letters are logarithms:

$$
x_i=\log X_i,\quad x_{ij}=\log X_{ij},\quad
q_i=\log Q_i,\quad k_{ij}=\log K_{ij}.
$$

## 1.1 The X–QK bijection

Let $E$ be the set of allowed heterodimer edges and put $m=|E|$.  The
full X-space is
$$
\mathcal X
=\bigl\{X_i>0\ (i=1,\dots,n),\ X_{ij}>0\ (\{i,j\}\in E)\bigr\}
\cong\mathbb R_{>0}^{\,n+m},
$$
and the QK-space is
$$
\mathcal QK
=\bigl\{Q_i>0\ (i=1,\dots,n),\ K_{ij}>0\ (\{i,j\}\in E)\bigr\}
\cong\mathbb R_{>0}^{\,n+m}.
$$
The exact relation between the two descriptions is
$$
K_{ij}=\frac{X_iX_j}{X_{ij}},
\qquad
Q_i=X_i+\sum_{j:\,\{i,j\}\in E}X_{ij},
\tag{1.1}
$$
so the X–QK map is
$$
\Psi:\mathcal X\longrightarrow\mathcal QK,\qquad
\Psi(X_i,X_{ij})=(Q_i,K_{ij}).
\tag{1.2}
$$
In particular, $K$ is not fixed: it is one of the QK-coordinates.

To prove that $\Psi$ is a diffeomorphism, use the free-monomer/K
coordinates
$$
(X_i)_{i=1}^n>0,\qquad (K_{ij})_{\{i,j\}\in E}>0 .
\tag{1.3}
$$
The change to full species coordinates is
$$
\Theta(X,K)=\Bigl(X_i,\ \frac{X_iX_j}{K_{ij}}\Bigr)_{ij\in E},
\tag{1.4}
$$
with inverse $(X_i,X_{ij})\mapsto(X_i,\ X_iX_j/X_{ij})$; hence $\Theta$ is
a $C^1$ diffeomorphism onto $\mathcal X$.  Define also
$$
\Phi(X,K)=\bigl(T_K(X),\,K\bigr),
\qquad
\bigl(T_K(X)\bigr)_i
=X_i+\sum_{j:\,\{i,j\}\in E}\frac{X_iX_j}{K_{ij}} .
\tag{1.5}
$$
Then
$$
\Psi\circ\Theta=\Phi .
$$
Thus it suffices to prove that $\Phi$ is a global diffeomorphism.

**Theorem 1.1 (global X–QK bijection).** The maps
$\Phi:\mathbb R_{>0}^{\,n+m}\to\mathbb R_{>0}^{\,n+m}$ and
$\Psi:\mathcal X\to\mathcal QK$ are $C^1$ diffeomorphisms.  No value of
$K$ needs to be fixed.

*Proof.* Write $a_{ij}=1/K_{ij}$ for allowed edges and $a_{ij}=0$
otherwise.  Then
$$
Q_i=X_i\Bigl(1+\sum_j a_{ij}X_j\Bigr).
$$
The Jacobian of $\Phi$ has block form
$$
D\Phi(X,K)
=
\begin{pmatrix}
J(X,K) & *\\[1mm]
0 & I_m
\end{pmatrix},
\qquad
J(X,K)_{ij}
=\delta_{ij}\Bigl(1+\sum_l a_{il}X_l\Bigr)+X_i a_{ij}.
$$
With $W=\operatorname{diag}(\sqrt{X_1},\dots,\sqrt{X_n})$,
$W^{-1}JW$ is symmetric and, for non-zero $u$,
$$
\begin{aligned}
u^\top(W^{-1}JW)u
&=\sum_i\Bigl(1+\sum_l a_{il}X_l\Bigr)u_i^2
 +2\sum_{i<j}a_{ij}\sqrt{X_iX_j}\,u_iu_j\\
&=\sum_i u_i^2
 +\sum_{i<j}a_{ij}
   \bigl(\sqrt{X_j}\,u_i+\sqrt{X_i}\,u_j\bigr)^2
>0 .
\end{aligned}
$$
Hence $J$ is positive definite everywhere and $D\Phi$ is invertible
everywhere; $\Phi$ is a local diffeomorphism.

For properness, let $C\subset\mathbb R_{>0}^{\,n+m}$ be compact.  On
$C$ we have bounds
$$
0<K_{\min}\le K_{ij}\le K_{\max},
\qquad
0<Q_{\min}\le Q_i\le Q_{\max}.
$$
If $(X,K)\in\Phi^{-1}(C)$, then $K$ lies in a compact box and
$X_i\le Q_i\le Q_{\max}$.  Also the formula for $Q_i$ gives
$$
Q_i
\le X_i\Bigl(1+\sum_{j:\,\{i,j\}\in E}\frac{Q_{\max}}{K_{\min}}\Bigr),
$$
so
$$
X_i\ge
\frac{Q_{\min}}{1+\sum_{j:\,\{i,j\}\in E}Q_{\max}/K_{\min}}>0 .
$$
Thus $\Phi^{-1}(C)$ is bounded and bounded away from the boundary; it
is closed by continuity, hence compact.  Therefore $\Phi$ is proper.
A proper local diffeomorphism into the connected and simply connected
open set $\mathbb R_{>0}^{\,n+m}$ has an open and closed image; since
the target is connected, the image is all of
$\mathbb R_{>0}^{\,n+m}$, and the global inverse (Hadamard) theorem
makes $\Phi$ a diffeomorphism.  Since $\Psi=\Phi\circ\Theta^{-1}$
by construction and $\Theta$ is a diffeomorphism, $\Psi$ is a diffeomorphism
as well.  $\square$

**Corollary 1.2 (fixed-$K$ fibres).** For every fixed positive $K$,
$T_K:\mathbb R_{>0}^n\to\mathbb R_{>0}^n$ is a $C^1$ diffeomorphism.
It is the restriction of $\Phi$ to the slice $K=\text{constant}$.

*Proof.* The global inverse of $\Phi$ preserves the $K$-coordinate, so
its restriction to a $K$-slice is smooth and inverse to $T_K$.
$\square$

**Remark 1.3.** Fixing $K$ is therefore only a convenient fibre
statement, not a hypothesis of the bijection.  The singularities
studied in `02_regime_topology.md` are singularities of the
ROP/log-linear approximation, not of the exact maps $\Phi,\Psi$.

## 1.2 The ROP regime linearization

For a protein $i$ the possible dominant monomials in row $i$ are its free
monomer and its heterodimers:
$$
\mathcal C_i=\{i\}\cup\{ij:\{i,j\}\in E\}.
$$

A **dominating configuration** is a map $f$ on $\{1,\dots,n\}$ with
$f(i)\in\mathcal C_i$; equivalently, in Stage 1,
$$
f(i)=i\quad\text{(monomer dominates)}
\qquad\text{or}\qquad
f(i)=j\ne i\quad\text{(dimer $ij$ dominates row $i$)}.
$$

We use the saturating-protein notation of `CDN intuition.md`:
$$
g(i)=
\begin{cases}
j,&f(i)=ij\ \text{is a heterodimer},\\
i,&f(i)=ii\ \text{is a homodimer (Stage 2)},\\
0,&f(i)=i\ \text{is the monomer}.
\end{cases}
\tag{1.6}
$$

### 1.2.1 The exact log equations and the remainder

Define the **dominant monomial logarithm**

$$
m_i^f(x)=
\begin{cases}
x_i, & f(i)=i,\\[1mm]
x_i+x_j-k_{ij}, & f(i)=ij.
\end{cases}
\tag{1.7}
$$

(For a homodimer $ii$, which is used only in `07_homodimers.md`,
the contribution to $Q_i$ is $2X_{ii}=2X_i^2/K_{ii}$; accordingly
$m_i^f(x)=2x_i+\log2-k_{ii}$.  The extra $\log2$ is the logarithm of
the stoichiometric coefficient $2$, and it is part of the model rather
than a convention that can be dropped.)

**Proposition 1.4 (regime linearization).** On the closed dominance
region of $f$, the exact log totals are

$$
q_i=m_i^f(x)+\rho_i^f(x),
\tag{1.8}
$$

where $\rho_i^f$ is real analytic and satisfies

$$
0\le \rho_i^f(x)\le \log|\mathcal C_i|
\qquad\text{on the regime closure.}
\tag{1.9}
$$

For a heterodimer $f(i)=ij$,
$$
\rho_i^f(x)
=\log\!\left(
1+\frac{K_{ij}}{X_j}
+\sum_{\substack{l\in\mathcal C_i\\ l\ne i,j}}
\frac{X_l/K_{il}}{X_j/K_{ij}}
\right),
\tag{1.10}
$$
and every term in the parentheses is at most $1$ on the regime.

*Proof.* Consider the monomer case $f(i)=i$.  Dominance of the monomer
means
$$
x_j-k_{ij}\le 0
\quad\text{for every }j\text{ with }\{i,j\}\in E.
$$
Using (1.1),
$$
Q_i=X_i\Bigl(1+\sum_{j}\frac{X_j}{K_{ij}}\Bigr)
=X_i\Bigl(1+\sum_j e^{\,x_j-k_{ij}}\Bigr).
$$
Taking logarithms,
$$
q_i-x_i
=\log\Bigl(1+\sum_j e^{\,x_j-k_{ij}}\Bigr).
$$
The summands lie in $(0,1]$, hence the log lies in
$[0,\log(1+\deg(i))]$, which is (1.8)–(1.9) with
$m_i^f=x_i$.

Now let $f(i)=ij$ be a heterodimer.  Divide $Q_i$ by the dominant
monomial $X_iX_j/K_{ij}$:

$$
\begin{aligned}
\frac{Q_i}{X_iX_j/K_{ij}}
&=1+\frac{X_i}{X_iX_j/K_{ij}}
 +\sum_{\substack{l\in\mathcal C_i\\ l\ne i,j}}
       \frac{X_iX_l/K_{il}}{X_iX_j/K_{ij}}\\
&=1+\frac{K_{ij}}{X_j}
 +\sum_{\substack{l\ne i,j}}
       \frac{X_l/K_{il}}{X_j/K_{ij}} .
\end{aligned}
\tag{1.11}
$$

Dominance of $D_{ij}$ over the monomer gives $X_j/K_{ij}\ge1$, i.e.
$K_{ij}/X_j\le1$.  Dominance over $D_{il}$ gives
$X_j/K_{ij}\ge X_l/K_{il}$, so every remaining summand is at most $1$.
Taking logarithms gives (1.8), (1.10), and
$0\le\rho_i^f\le\log|\mathcal C_i|$.

For the homodimer case (used in `07_homodimers.md`), divide by the
actual dominant contribution $2X_i^2/K_{ii}$:
$$
\frac{Q_i}{2X_i^2/K_{ii}}
=1+\frac{K_{ii}}{2X_i}
+\frac{K_{ii}}{2X_i}\sum_{j\ne i}\frac{X_j}{K_{ij}},
$$
so the correction has the reciprocal coefficient $K_{ii}/(2X_i)$ and
half-weighted heterodimer terms, not the naive heterodimer form.  More
generally, if $\mathcal C_i$ includes homodimers and $v_c$ denotes the
normalized candidate values of `07_homodimers.md` (with
$v_{ii}=x_i+\log2-k_{ii}$), then
$$
\rho_i^f(x)=\log\Bigl(1+\sum_{c\ne f(i)}
e^{\,v_c(x)-v_{f(i)}(x)}\Bigr).
$$
$\square$

Thus the exact equation is the affine/tropical expression
$q_i=m_i^f(x)$ plus a **bounded, non-negative** correction.  Dropping the
correction gives the ROP regime linearization.

### 1.2.2 The linearized system

Collect the dominant monomial logarithms:

$$
m^f(x)=F_f\,x+c_f,
\tag{1.12}
$$

where the **dominating-species matrix** $F_f\in\mathbb R^{n\times n}$ has
rows

$$
(F_f)_{i\cdot}=
\begin{cases}
e_i, & f(i)=i,\\[1mm]
e_i+e_j, & f(i)=ij\ (j\ne i),\\[1mm]
2e_i, & f(i)=ii\ \text{(Stage 2)},
\end{cases}
\tag{1.13}
$$

and

$$
(c_f)_i=
\begin{cases}
0, & f(i)=i,\\
\log2-k_{ii}, & f(i)=ii\ \text{(Stage 2)},\\
-k_{ij}, & f(i)=ij.
\end{cases}
\tag{1.14}
$$

The ROP approximation of the equilibrium is therefore the linear system

$$
q=F_f\,x+c_f .
\tag{1.15}
$$

Equivalently, at the full species level the binding equations are
$N\log X=\log K$ and the conservation equations are $Q=LX$; eliminating
the dimer logs with $N$ leaves the monomer system (1.15).

Every dominance comparison is a comparison of two coordinates of
$m^f(x)$, hence an affine inequality in $x$ whose coefficients are
integers and whose constants are differences of the $k$'s.  By
Proposition 1.4 the *signs* of these comparisons are exactly the signs
of the corresponding differences of the exact species concentrations.
Consequently the regime decomposition of X-space is exactly the
decomposition cut out by the linear forms (1.12), while the correction
$\rho^f$ only perturbs the graph of the map from $x$ to $q$.

**Remark 1.5 (first-order meaning).** Equation (1.15) is the object
used in the SISO calculation of `CDN intuition.md`: it retains the
dominant monomial of each total and drops the bounded subdominant sum.
The derivative identities in `04_siso_local_response.md` are
identities of this piecewise-linear ROP model, not of the exact
diffeomorphism of Theorem 1.1.

## 1.3 The dominating graph and the matrix $F$

### 1.3.1 Graph from matrix

The **dominating graph** $D_f$ has vertices $1,\dots,n$.  For each row
$i$:

1. if $f(i)=i$ is a monomer, draw no outgoing edge from $i$;
2. if $f(i)=ii$ is a homodimer, draw the self-loop $i\to i$;
3. if $f(i)=ij$ is a heterodimer, draw the edge $i\to j$.

Cases 1 and 3 are the Stage-1 cases treated in this file; case 2 is the
homodimer extension of `07_homodimers.md`.

Equivalently,
$$
i\longrightarrow g(i)
\qquad\text{(with the convention that a monomer gives no edge).}
\tag{1.16}
$$

**Proposition 1.6 (matrix–graph correspondence in Stage 1).** The map
$f\mapsto D_f$ is a bijection between Stage-1 dominance configurations
(no homodimers) and directed graphs on $\{1,\dots,n\}$ in which every
vertex has outdegree $0$ or $1$ and every edge is a non-loop edge.
Moreover $F_f$ is recovered from $D_f$ by
$$
(F_f)_{i\cdot}=
\begin{cases}
e_i, & \text{no edge out of }i,\\
e_i+e_j, & \text{edge }i\to j,\ j\ne i.
\end{cases}
\tag{1.17}
$$

*Proof.* From $f$ we get $D_f$ by (1.16), with the homodimer case
excluded.  Conversely, outdegree $0$ at $i$ recovers $f(i)=i$; a
non-loop edge $i\to j$ recovers $f(i)=ij$.  These cases exhaust the
Stage-1 possibilities.  For the edge $i\to j$ with $j\ne i$, row $i$
of $F_f$ has a $1$ in columns $i$ and $j$; for an outdegree-zero vertex
it has $1$ in column $i$.  This is exactly (1.17).  $\square$

**Stage-2 extension (homodimers).** If homodimers are allowed, allow
self-loops $i\to i$ in the graph.  A self-loop encodes $f(i)=ii$, and
the corresponding row of $F_f$ is $2e_i$; the matching ROP constant is
$\log2-k_{ii}$, not $-k_{ii}$.  The combined correspondence (including
self-loops and this constant) is stated in `07_homodimers.md`; the
self-loop case is deliberately excluded from the Stage-1 bijection
above.

### 1.3.2 Boundary values of the graph

The direction of the edge records which node appears in the *competing*
monomials of row $i$: if $f(i)=ij$, the dominant normalized value is
$x_j-k_{ij}$, while the monomer value is $0$.  For a homodimer $ii$ the
normalized value is $x_i+\log2-k_{ii}$, because the homodimer
contributes $2X_{ii}$ to $Q_i$.  The graph therefore also encodes the
difference inequalities of `03_constraint_graph.md`.  For later use
record the candidate-valued table:

| candidate $c$ | node | offset |
|---|---|---|
| monomer $i$ | $0$ | $0$ |
| heterodimer $ij$ | $j$ | $-k_{ij}$ |
| homodimer $ii$ | $i$ | $\log2-k_{ii}$ |

Thus every candidate value has the form
$$
\operatorname{val}(c)=x_{\operatorname{node}(c)}+\operatorname{off}(c),
\qquad x_0=0.
\tag{1.18}
$$

This table is the common source of the constraint graph in
`03_constraint_graph.md`, the exchange graph in
`06_regime_connectivity.md`, and the homodimer extension in
`07_homodimers.md`.
