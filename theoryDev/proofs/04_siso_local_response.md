# 7–8. Dimer differential identity and SISO sign propagation

Notation is exactly that of `CDN intuition.md`.  We work in the ROP
linearization of `01_rop_foundations.md`, at fixed $K$, with input
$q_1$ and with $q_2,\dots,q_n$ held constant.  Stage 1 means
heterodimers only; the homodimer extension is in
`07_homodimers.md`.

Let $f$ be a **regular full-dimensional** regime in the sense of
`02_regime_topology.md`: its choice graph $\Gamma_f$ is a forest (no
2-cycles and no longer directed cycles).  Thus the log-linear map
$q=F_fx+c_f$ is invertible on the regime, and
$$
x(q)=F_f^{-1}(q-c_f)
\tag{4.1}
$$
is the local ROP solution.

## 4.1 The dimer differential identity

### 4.1.1 Statement

**Proposition 4.1 (dimer differential identity).** On the binding
manifold, for every allowed heterodimer $ij$,
$$
dx_{ij}=dx_i+dx_j .
\tag{4.2}
$$
For a homodimer $ii$,
$$
dx_{ii}=2\,dx_i .
\tag{4.3}
$$
Equivalently, the derivative of the log concentration of a dimer is
the sum of the derivatives of the logs of its constituent monomers.

*Proof.* By binding equilibrium,
$$
x_{ij}=x_i+x_j-k_{ij}.
$$
Differentiating along any parameterized state in which $K$ is fixed
(so $dk_{ij}=0$) gives (4.2).  The homodimer relation
$x_{ii}=2x_i-k_{ii}$ gives (4.3).  $\square$

**Corollary 4.2.** Every species log is an integer linear combination
of the monomer logs:
$$
x_{ij}=x_i+x_j-k_{ij}.
$$
Hence it is enough to determine the derivatives of the monomer logs
$dx_i$; all species derivatives follow by (4.2)–(4.3).

## 4.2 The SISO differential system

### 4.2.1 Row equations

Let $dx_i$ denote the derivative of $x_i$ with respect to $q_1$ along
the input path (when it is defined).  Since $q_i$ is constant for
$i\ne1$, differentiating row $i$ of (1.15) gives

$$
\begin{cases}
dx_i=0, & f(i)=i\ \text{(monomer)},\\[1mm]
2\,dx_i=0, & f(i)=ii\ \text{(homodimer)},\\[1mm]
dx_i+dx_j=0, & f(i)=ij\ \text{(heterodimer)}.
\end{cases}
\qquad (i\ne1)
\tag{4.4}
$$

For the input row $i=1$,
$$
\begin{cases}
dq_1=dx_1, & f(1)=1,\\[1mm]
dq_1=2\,dx_1, & f(1)=11,\\[1mm]
dq_1=dx_1+dx_j, & f(1)=1j.
\end{cases}
\tag{4.5}
$$

Thus in a heterodimer row the two endpoint derivatives have opposite
signs, while a monomer or homodimer row pins its own derivative to
zero.  This is the precise form of "each dominating-graph edge is a
sign flip".

### 4.2.2 Forward orbit and propagation

Define the **forward $f$-orbit** of a node $i$ recursively:
$$
i_0=i,\qquad i_{r+1}=f(i_r)\quad\text{as long as }f(i_r)\ne i_r .
\tag{4.6}
$$
A monomer row is a stopping node (no edge).  In Stage 1 a regular
full-dimensional regime has no heterodimer cycles, so the orbit of
every node eventually reaches a monomer root; the orbit either reaches
node $1$ or stops at a different monomer root $r\ne1$.

For $i\ne1$ put
$$
s_i:=\frac{dx_i}{dq_1}\quad\text{whenever the derivative is defined}.
$$

**Theorem 4.3 (SISO sign propagation).** Let $f$ be regular and
full-dimensional.  Then, for every $i\ne1$,

$$
s_i=
\begin{cases}
(-1)^d, & \text{if }f^d(i)=1\text{ for some }d\ge1
           \text{ and }f^r(i)\ne1\text{ for }0\le r<d,\\[1mm]
0, & \text{otherwise}.
\end{cases}
\tag{4.7}
$$

Moreover $s_1=1$ in Stage 1, and for any output species
$$
s_{ij}=s_i+s_j \quad(\text{heterodimer}),
\qquad
s_{ii}=2s_i \quad(\text{homodimer}).
\tag{4.8}
$$

*Proof.* Because $f$ is regular and full-dimensional, $\Gamma_f$ has no
directed cycles; hence every forward orbit either reaches node $1$ or
stops at a monomer root $r\ne1$.

Suppose first that the orbit of $i$ reaches node $1$ at
distance $d\ge1$:
$$
i=i_0\to i_1\to\cdots\to i_d=1,
\qquad f(i_r)=i_{r+1}.
$$
Since $d$ is minimal, $i_r\ne1$ for $r<d$.  For each $r=0,\dots,d-1$
the vertex $i_r$ is a non-input vertex, and its row is a heterodimer
row, so (4.4) gives
$$
dx_{i_r}=-dx_{i_{r+1}}.
$$
Composing,
$$
dx_i=(-1)^d dx_1,
\qquad\text{hence }s_i=(-1)^d s_1 .
\tag{4.9}
$$
(Since the orbit ends at the monomer row $1$, not at a homodimer, no
factor $2$ occurs in Stage 1.)

Suppose now that the orbit stops at a monomer root $r\ne1$.  For this
root, (4.4) gives $dx_r=0$.  Let $T_r$ be the set of vertices whose
orbit ends at $r$, ordered by distance from $r$.  If $u\in T_r$ and
$f(u)=v$, then $v\in T_r$ and, by induction on the distance to $r$,
$dx_v=0$; because row $u$ is a heterodimer row, (4.4) gives
$dx_u=-dx_v=0$.  Thus $dx_u=0$ for all $u\in T_r$, in particular for
$i$.

It remains to compute $s_1$.  In Stage 1, row $1$ is either monomer or
heterodimer.

* If $f(1)=1$, (4.5) gives $s_1=1$.
* If $f(1)=1j$, and if the orbit of $j$ reached $1$, then
  $1\to j\to\cdots\to1$ would be a directed heterodimer cycle in the
  regular forest, impossible.  Hence $dx_j=0$ by the preceding
  paragraph, and (4.5) gives $dx_1=dq_1$, i.e. $s_1=1$.

Finally, species derivatives follow from Corollary 4.2:
$dx_{ij}=dx_i+dx_j$ and $dx_{ii}=2dx_i$.  Divide by $dq_1$ to obtain
(4.8).  $\square$

**Corollary 4.4 (output slope formula).** In a regular Stage-1
regime,

$$
\frac{dx_{\mathrm{out}}}{dq_1}
=
\begin{cases}
s_i, & x_{\mathrm{out}}=x_i,\\[1mm]
s_i+s_j, & x_{\mathrm{out}}=x_{ij},\\[1mm]
2s_i, & x_{\mathrm{out}}=x_{ii}\ \text{(homodimer extension)},
\end{cases}
\tag{4.10}
$$
with $s_i$ given by (4.7).

### 4.2.3 Direction of the connection

The original informal rule says "for any node connected to node 1,
$dx_i/dx_1=\pm1$".  The computation shows that the precise meaning is
the **reverse/forward input tree**: one must follow the arrows
$i\to f(i)$ of the dominating graph until node $1$ is reached.  The
following example shows that ordinary weak connectivity is not enough.

**Example 4.5.** Let $n=2$, $f(1)=12$, $f(2)=2$.  The underlying
dominating graph has the edge $1\to2$, so nodes $1$ and $2$ are
weakly connected.  Yet row $2$ is a monomer row, so $q_2=x_2$ and
$dx_2=0$; row $1$ gives $dq_1=dx_1+dx_2=dx_1$, hence
$dx_1/dq_1=1$ and $dx_2/dq_1=0$.  Node $2$'s forward orbit is
$2\to2$, which never reaches $1$; (4.7) correctly gives $s_2=0$.
Thus the directed orbit condition is essential.

## 4.3 Singular regimes and branch ambiguity

If $f$ has exactly one collision 2-cycle, then $F_f$ has a
one-dimensional kernel.  The equations (4.4) no longer determine all
derivatives from $dq_1$: along a collision component disconnected from
the input a free zero mode remains.  In the ROP model such a regime has
codimension-one $q$-image by Theorem 2.6, so it occurs only at an
isolated input value; the free mode must be selected by the exact
correction, equivalently by the limiting branches on either side.  For
the concatenation statement in `05_siso_global_structure.md` we
therefore use the regular propagation rules (4.7)–(4.10) on regular
strata; the one-collision case is handled as a codimension-one
singular interface in Section 5.3.3.
