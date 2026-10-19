# Affine interfaces for regular and nullity-one regimes

Native source facets determine regime adjacency. A parameter-chart interface
must be derived from the joint source equations and the facet; a singular
regime's cached `H, H0` cannot be substituted as a finite inverse. This rule
applies to both binding and binding-catalysis networks.

All variables below are logarithmic. Write $u=\log_{10}x$ for species
coordinates and $p$ for the selected external parameters: for example,
$p=\log_{10}(w,K,k)$ in a BNC chart. A regime's selected binding and
steady-state equations have the form

$$
M u+M_0=Zp+Z_0.
$$

Here $M$ is square in the species coordinates. The affine map $Zp+Z_0$
includes the conversion from physical rate parameters to the effective
parameters used by the selected catalytic balance. A source facet is

$$
h(u,p)=a^\mathsf{T}u+d^\mathsf{T}p+c=0.
$$

The vector $d$ permits explicit rate-parameter terms in a native `xk` facet;
it is zero for a facet involving species alone. Let
$s(p)=Zp+Z_0-M_0$. We first compute the affine hull of the facet's parameter
image. Dominance inequalities still restrict the actual feasible image.

## Regular regimes: ordinary affine substitution

When $M$ is invertible,

$$
u=Hp+H_0,\qquad H=M^{-1}Z,\qquad H_0=M^{-1}(Z_0-M_0).
$$

Substitution into the source facet gives

$$
\left(a^\mathsf{T}H+d^\mathsf{T}\right)p
+a^\mathsf{T}H_0+c=0.
$$

Both the explicit parameter term and the facet intercept are required. If
the oriented source halfspace is $h(u,p)\geq0$, the same substitution also
determines its side in the parameter chart. A zero normal does not define a
parameter hyperplane: it describes either an identically satisfied condition
or an inconsistency.

Binding facets can have nonzero intercepts. For example,
$2E\rightleftharpoons D$ has total $qE=E+2D$ and a dominance boundary
$E=2D$, hence

$$
\log_{10}E-\log_{10}D-\log_{10}2=0.
$$

The distinction between binding and BNC therefore does not rest on the
presence of an intercept.

## Nullity one: compatibility and a free species direction

Suppose $\operatorname{rank}M=n-1$. Choose nonzero right and left null
vectors $r,\ell$:

$$
Mr=0,\qquad \ell^\mathsf{T}M=0.
$$

A solution exists exactly when

$$
g(p)=\ell^\mathsf{T}s(p)=0.
$$

For each compatible parameter point, all solutions are
$u=u_*(p)+tr$. The cache uses an oriented, possibly rescaled adjugate:

$$
A=\gamma r\ell^\mathsf{T},\qquad
H=AZ,\qquad H_0=A(Z_0-M_0),\qquad \gamma\ne0.
$$

Consequently,

$$
Hp+H_0=\gamma r\,g(p).
$$

This is rank-one compatibility/directional data. It is not a particular
solution $u_*(p)$ and vanishes at every compatible parameter point.

### Facet transverse to the free direction

If $a^\mathsf{T}r\ne0$, the facet fixes one point on each compatible
species fiber:

$$
t=-\frac{a^\mathsf{T}u_*(p)+d^\mathsf{T}p+c}
{a^\mathsf{T}r}.
$$

It imposes no additional affine parameter equation. Its parameter image has
the same compatibility support $g(p)=0$ as the singular regime, subject to
the remaining dominance inequalities. A normal for this support can be
extracted without choosing $u_*$:

$$
a^\mathsf{T}Hp+a^\mathsf{T}H_0=0.
$$

The source intercept $c$ and explicit term $d^\mathsf{T}p$ determine the
location along the free fiber. Adding either directly to this last equation
would change the compatibility support and is incorrect. Their effects may
already enter $M_0$, $Z$, and $Z_0$ through the selected steady-state
equations.

Transversality must be checked against the inner adjugate $A$, for example
$a^\mathsf{T}A\ne0$, before applying the physical parameter map $Z$.
The map $Z$ can restrict the physical parameters to the compatibility
support, making the final extracted parameter normal zero. In that case
there is no ambient codimension-one hyperplane to store.

### Facet parallel to the free direction

If $a^\mathsf{T}r=0$, moving along the fiber cannot reach the facet. In
addition to $g(p)=0$, compatibility with the facet requires

$$
a^\mathsf{T}u_*(p)+d^\mathsf{T}p+c=0.
$$

This is generically a second independent parameter equation. The rank-one
cache gives $a^\mathsf{T}H=0$ and
$a^\mathsf{T}H_0=0$, so it cannot recover this extra condition. It is
incorrect to keep only $d^\mathsf{T}p+c=0$. Use the joint affine system
to compute the image, or leave the single-hyperplane representation
unavailable. The native source adjacency remains meaningful.

## One identity for both cases

The inverse and adjugate branches are two forms of the same polynomial
identity. Define

$$
\Phi(p)=a^\mathsf{T}\operatorname{adj}(M)s(p)
+\det(M)(d^\mathsf{T}p+c).
$$

For a regular regime, $\Phi$ is $\det(M)$ times the ordinary substituted
facet equation. At nullity one, $\det(M)=0$, leaving only the adjugate
compatibility contraction. This explains why the direct facet terms belong
to the regular branch and disappear in the singular branch.

This identity describes a hyperplane only when the resulting parameter
normal is nonzero. In particular, it is identically zero for a facet
parallel to the singular fiber, and it does not replace general elimination
in that case. A nonzero scalar normalization preserves the hyperplane but
can reverse a halfspace sign; orientation must be handled separately.

The implementation can use its existing inverse/adjugate cache and branch
on nullity, without computing a determinant for each edge.

## Why the binding rank-one update already avoids double counting

Adjacent dominance regimes replace one selected equation. Start with a
regular regime $Mu=s(p)$ and a source facet
$h=a^\mathsf{T}u+d^\mathsf{T}p+c$. With a consistent orientation of
that replacement, the adjacent system is

$$
\widehat M=M+e_i a^\mathsf{T},\qquad
\widehat s(p)=s(p)-e_i(d^\mathsf{T}p+c).
$$

Define

$$
v=M^{-1}e_i,\qquad
\beta(p)=a^\mathsf{T}M^{-1}s(p)+d^\mathsf{T}p+c,\qquad
\delta=1+a^\mathsf{T}v.
$$

For $\delta\ne0$, the Sherman-Morrison formula gives

$$
\widehat u=M^{-1}s(p)-\frac{v\beta(p)}{\delta}.
$$

When $\delta=0$, the adjacent matrix has nullity one. Its compatibility
equation is exactly $\beta(p)=0$. The rank-one leading coefficient is
$-v\beta(p)$ up to a nonzero overall normalization. Because
$a^\mathsf{T}v=-1$,

$$
a^\mathsf{T}\bigl[-v\beta(p)\bigr]=\beta(p).
$$

Thus contracting the singular cache with the facet's species normal already
recovers the entire regular-side interface, including the original facet
intercept and explicit parameter term. Adding them again counts them twice.
The binding `_calc_dir` distinction between regular affine substitution and
the nullity-one contraction without a direct intercept reflects this
identity. The geometric argument also applies to catalytic equation
replacements.

### A two-species check with both direct and constant terms

Take the regular system $u_1=p_1$, $u_2=p_2$ and facet
$-u_1+u_2+p_3+c=0$, where $p_3=\log_{10}k$ is a log-rate parameter
and $c$ is a constant. Replacing the first equation yields

$$
\widehat M=\begin{bmatrix}0&1\\0&1\end{bmatrix},\qquad
\widehat s=\begin{bmatrix}p_1-p_3-c\\p_2\end{bmatrix},\qquad
\operatorname{adj}(\widehat M)=
\begin{bmatrix}1&-1\\0&0\end{bmatrix}.
$$

The singular system is compatible exactly when $p_1-p_2-p_3-c=0$.
Contract its adjugate data with the source normal
$a^\mathsf{T}=(-1,1)$:

$$
a^\mathsf{T}\operatorname{adj}(\widehat M)\widehat s
=-p_1+p_2+p_3+c.
$$

This is precisely the regular-side facet equation. Adding the direct
$p_3+c$ term again would incorrectly produce $-p_1+p_2+2p_3+2c$.

## General elimination and the limits of an edge record

A derivation independent of nullity starts from

$$
\begin{bmatrix}M\\a^\mathsf{T}\end{bmatrix}u
=\begin{bmatrix}s(p)\\-d^\mathsf{T}p-c\end{bmatrix}.
$$

For every left-null vector $(\lambda,\eta)$ of the stacked species
matrix, elimination gives

$$
\lambda^\mathsf{T}s(p)-\eta(d^\mathsf{T}p+c)=0.
$$

An independent basis of these equations describes the affine parameter
image. This is a useful reference calculation for tests. Full source
inequalities and any extra constraints are still needed to establish
feasibility and the relative dimension of a common interface.

A graph edge stores at most one hyperplane per chart. It can therefore
represent a genuine codimension-one interface or a singular compatibility
support, but it cannot encode an arbitrary lower-dimensional affine image.
A compatibility hyperplane shared by singular regimes does not, by itself,
establish which parameter side either regime occupies or the direction of a
physical parameter scan. Source adjacency, image support, and an oriented
parameter crossing are distinct pieces of information.

## Implementation correspondence

The shared `_affine_facet_coefficients` helper implements the regular and
nullity-one branches. It adds direct parameter coefficients and the source
intercept only for a regular contraction. The binding graph supplies its
facet contraction to this helper; the BNC graph additionally supplies the
explicit rate terms for the regular branch.

BNC graph conversion prefers a regular endpoint when one is available.
For a nullity-one endpoint, it checks $a^\mathsf{T}A\ne0$ with
`H_inner` and requires a nonzero physical parameter normal. If these checks
fail, or no endpoint has supported nullity, it keeps the native `xk` edge
without registering a `wKk` hyperplane. General elimination of parallel or
higher-codimension images is not implemented by this conversion. For an
edge represented only through singular endpoints, the resulting plane
records compatibility support; its stored sign alone must not be treated
as evidence of a physical parameter crossing.

For a nontrivial catalytic `F/F0` map, the reduced `xk` graph discovers
common facets through CDD polyhedron intersections. Those geometric facet
coefficients can be rescaled floating-point values. Before registering and
converting an edge, `_original_xk_bnc_interface` matches the discovered
plane against the source regime's original `xk` inequalities, using
`_matching_affine_row` to compare both the normal and the intercept up to a
common nonzero scale. A successful match restores the original rational
normal and original offset, preserving an `ExactLogExpr` offset when
present. The source inequality's known side also supplies the orientation.

This separates numerical geometric discovery from the algebra used for
chart conversion. For example, two exact $\log_{10}2$ terms can cancel to
zero rather than leave a residual after an approximate CDD intercept has
been rationalized. If no original row matches, the graph retains the
discovered plane and determines its side from the source polyhedron; exact
offset recovery is then unavailable. Restoring a matched row does not turn
the underlying numerical adjacency test into an exact geometric proof.

- `src/Mathcore/perm_graph_core.jl`: binding edge conversion and its
  nullity-dependent intercept handling.
- `src/Mathcore/matrix_inverse.jl`: inverse versus oriented adjugate
  construction.
- `src/BncRegime.jl`: steady-state inner affine data and rank-one updates.
- `src/RegimeCore.jl`: conversion from physical BNC parameters to the inner
  steady-state chart.
- `src/BncRegimeGraph.jl`: native `xk` adjacency and optional parameter-chart
  edge representations.

See the [user guide](user_guide.md) for the public graph and regime APIs and
the [architecture](../Architecture.md#regime-graphs) for the chart-storage
contract.
