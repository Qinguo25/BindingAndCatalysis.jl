# Getting Started

This page takes a new model from its physical equations to a finite binding
solution, a dominance approximation, and a catalytic steady-state check.
The [README](../README.md#installation) gives installation commands. Run the
scripts below from the repository root with its numerical project active.
The [user guide](user_guide.md) provides further workflows; the
[API navigation](api_reference.md) groups the public entry points.

## Define the model before naming its coordinates

For $n$ species, $r$ independent binding relations, and $d$ independent totals,
the package uses

$$
q=Lx,\qquad \log_{10}K=N\log_{10}x.
$$

`N` has shape `r × n`, `L` has shape `d × n`, and `qK` is `[q;K]`.
The standard binding case has `d+r=n`, independent rows, nonnegative `L`, and
`L*N'==0`. Use positive concentrations, totals, and constants. Rows of `N`
follow `K_sym`; rows of `L` follow `q_sym`; columns of both follow `x_sym`.
For explicitly supplied matrices, a useful small-model check is
`rank(vcat(L,N)) == n` together with `L*N' == zeros(d,r)` after
`using LinearAlgebra`.

For $S+E\rightleftharpoons C$, the row `[1 1 -1]` defines $K=SE/C$.
Reversing that row defines its reciprocal. The sign convention therefore
determines whether a named constant is a dissociation or association constant.

```julia
using BindingAndCatalysis

model = Bnc(
    N=[1 1 -1], L=[1 0 1; 0 1 1],
    x_sym=[:S, :E, :C], q_sym=[:qS, :qE], K_sym=[:K],
)
show_conservation(model) # qS = S+C; qE = E+C
show_equilibrium(model) # K = S*E/C
x_symbol(model)         # [:S,:E,:C]
qK_symbol(model)        # [:qS,:qE,:K]
```

If `L` is omitted, the package derives a conservation basis from `N`; assigning
names does not tell the constructor which physical totals those names mean.
Supply `L` when the physical total definitions and order matter. If only `L`
is supplied, the package derives `N`, so inspect the binding constant definitions
as well. Dependent `N` rows may be reduced; inspect the resulting model rather
than assuming the input row count is retained.

A second binding step illustrates a weighted total:

```julia
sequential = Bnc(
    N=[1 1 -1 0; 1 0 1 -1],
    L=[1 0 1 2; 0 1 1 1],
    x_sym=[:S, :E, :C1, :C2], q_sym=[:qS, :qE], K_sym=[:K1, :K2],
)
show_conservation(sequential) # qS=S+C1+2C2; qE=E+C1+C2
show_equilibrium(sequential) # K1=S*E/C1; K2=S*C1/C2
```

Here $C_2$ contains two substrate molecules. Its contribution to $qS$ is
$2C_2$, including when comparing dominant contributions.

## Solve a finite binding equilibrium

Use explicit coordinate modes. `input=:log` and `output=:log` mean base-10
logarithms; `:linear` means positive physical values. The default for `qK2x`
and `x2qK` is `:linear` for both. A log value `0` represents a physical value
`1`, not an absent species.

```julia
using LinearAlgebra
logqK = [0.0, -1.0, -1.0] # qS=1, qE=0.1, K=0.1
logx = qK2x(model, logqK; input=:log, output=:log)
exp10.(logx)
# approximately [0.909902, 0.00990195, 0.0900980], in [S,E,C] order

residual = qK2x_residual(model, logx, logqK; input=:log)
norm(residual, Inf) # about 3e-9 in the checked run
x2qK(model, logx; input=:log, output=:log) # recovers logqK

J = logder_x_qK(model; x=logx, input=:log)
size(J) # (3,3): species rows [S,E,C], parameter columns [qS,qE,K]
```

The finite derivative is $J_{ij}=\partial\log x_i/\partial\log(qK)_j$.
For the response to $qS$ at fixed $qE,K$, use `J[:,locate_sym_qK(model,:qS)]`.
`logder_qK_x` returns the opposite Jacobian. Both depend on the finite point;
neither is a catalog of constant regime exponents.

Omitting `method` selects `:free_energy` when `L*N'==0` and `:homotopy`
otherwise. Explicit `:free_energy` requests are redirected to `:homotopy` when
the condition fails. `:homotopy` follows a path in log-parameter space;
`x_traj_with_qK_change` exposes such a continuation path. Finite methods reject
unconverged full residuals. See the [solver contract](user_guide.md#4-converting-between-x-and-qk)
for tolerances and alternative methods.

## Inspect a dominance approximation

A binding regime selects one dominant contribution in each total.
Its affine map is an approximation in logarithmic coordinates:

```julia
id = assign_regime_qK_index(model, logqK; input=:log, asymptotic_only=false)
regime = get_binding_regime(model, id)
is_singular(regime) # false at this example point
H, H0 = get_affine_qK2x(regime)
size(H), size(H0)   # ((3,3),(3,))
predicted_logx = H*logqK + H0
exp10.(predicted_logx) # approximately [1,0.01,0.1]
dominance_labels(regime).q
```

`H` rows follow `x_symbol(model)` and columns follow `qK_symbol(model)`.
`H0` contains coefficient offsets. The finite solution above and this regime
prediction differ because dominance replaces sums with selected terms.
At a singular regime, these data may instead describe compatibility and
directions, so check nullity before applying a finite affine state formula.

Assignment helpers select one index or permutation; they do not return every
closed region containing a boundary point. The `qK` classifier can also raise
an ambiguity error, or use a best-fit fallback when no regular condition passes.
For all matching closures, use the explicit
[condition-membership recipe](user_guide.md#6-assigning-points-to-regimes).

## Adding catalysis

Consider binding $S+E\rightleftharpoons C_1$ and
$P+E\rightleftharpoons C_2$, with catalytic fluxes
$v_1=k_1C_1$ and $v_2=k_2C_2$. Catalysis converts substrate in both directions:
$\dot qP=v_1-v_2$ and $\dot qS=-v_1+v_2$.

```julia
catalytic = Bnc(
    N=[1 0 1 -1 0; 0 1 1 0 -1],
    L=[1 0 0 1 0; 0 1 0 0 1; 0 0 1 1 1],
    x_sym=[:S, :P, :E, :C1, :C2],
    q_sym=[:qS, :qP, :qE], K_sym=[:K1, :K2],
)
update_catalysis!(catalytic;
    Π=[1 0; 0 1], x_picked=[:C1, :C2],
    Γ=[1 -1; -1 1], q_picked=[:qP, :qS],
    k_sym=[:k1, :k2], v_sym=[:v1, :v2], w_sym=[:qTS],
)
q_symbol(catalytic)    # [:qS,:qP,:qE]
w_symbol(catalytic)    # [:qTS,:qE]
wKk_symbol(catalytic)  # [:qTS,:qE,:K1,:K2,:k1,:k2]
show_conservation(catalytic)
```

Before attachment, $qS=S+C_1$, $qP=P+C_2$, and $qE=E+C_1+C_2$.
The rows of `Γ` follow `q_picked`, columns follow the fluxes, and positive
entries produce the corresponding total. Columns of `Π` follow `x_picked`;
its rows follow the same flux order. Thus this `Γ` means the two signed
equations stated above.

The conserved substrate total is $qTS=qS+qP=S+P+C_1+C_2$.
Here `w=[qTS,qE]` collects the conserved substrate and enzyme totals.
At fixed $qTS$, $qS=qTS-qP$ and a finite binding state requires $0<qP<qTS$.
`get_steady_state_regimes(catalytic)` enumerates dominance regimes for these
conserved totals and the flux balances. The optional `qcat` keyword selects
coordinates for reduced dynamics. With a reduced chart, use
`q_symbol(physical_binding(catalytic))` for the original total order. This
view supports queries and solves. Apply definition updates to `catalytic`.

For new networks, the [catalysis reference](user_guide.md#9-adding-catalysis)
gives dimensions, defaults, and `F`/`F0` rate-sharing semantics.

## Verify a finite catalytic steady state

The [complete catalytic example](examples/catalysis_steady_state.jl) fixes
$qTS=1$, $qE=0.1$, $K_1=K_2=0.1$, and $k_1=k_2=1$.
It constructs each finite binding state with `qK2x`, then evaluates the physical
residual $v_1-v_2$. A scalar bracket search over $0.01\le qP\le0.99$ gives
$qP\simeq0.500000$ and $|v_1-v_2|<10^{-8}$. The finite species values are
approximately $[0.454951,0.454951,0.00990195,0.0450490,0.0450490]$.

The same script integrates from the original totals `q0=[0.9,0.1,0.1]`,
with $qP=0.1$ initially and $qP$ near $0.5$ at time 100. Its `q` matrix
has shape `(3,21)`. A second run starts at equilibrium and adds $0.2$ to $qS$
at time 1. Before and after the addition, $qP$ and $qE$ agree and the binding
species re-equilibrate at the new totals.
The residual check establishes the steady state; reaching a requested final
time alone establishes only trajectory completion.

The scalar bracket checks this particular root. To search for all isolated
positive steady states at fixed parameters, use the solver below. BNC regime
enumeration gives dominance approximations. Use
`matching_steady_state_regimes(catalytic; logwKk=z)` to find every branch
whose closed parameter domain contains `z`, in `wKk_symbol(catalytic)` order
and base-10 logarithms. For one or two dynamic totals, the optional
[`plot_qcat_slice_with_flux`](user_guide.md#finite-catalytic-roots-on-a-slice)
also returns numerically found roots. Grid and seed searches can miss roots;
always check the finite binding and physical catalytic residuals.

## Find isolated positive steady states

`finite_steady_states(model; w, K, k)` takes fixed **linear** parameter values
in the orders given by `w_symbol`, `K_symbol`, and `k_symbol`. Empty blocks
can be omitted. For a closed model with $T=A+B$:

```julia
cubic = Bnc(
    N=zeros(Int, 0, 2), L=[1 0; 0 1], x_sym=[:A, :B], q_sym=[:qA, :qB],
    Γ=[1 -1 1 -1; -1 1 -1 1], Π=[0 1; 1 0; 2 1; 3 0], w_sym=[:T],
)
result = finite_steady_states(cubic; w=[100.0], k=[0.06, 10.94, 0.06, 0.94])
result.completeness
[(r.x, r.det_sign, r.stability) for r in sort(result.roots; by=r -> r.x[1])]
```

On $B=100-A$, the flux balance is
$\dot A=-(A-1)(A-2)(A-3)$. The isolated roots $(A,B)=(1,99),(2,98),(3,97)$
have derivatives $-2,+1,-2$. They are respectively stable, unstable, and
stable to small perturbations that preserve $T$. In higher dimensions,
`det_sign` gives the orientation of the physical time Jacobian at fixed
conserved totals, in independent original total coordinates. Negative real
parts for all its eigenvalues give local
asymptotic stability. A positive real part gives instability.

The total-degree homotopy tracks complex paths, then checks positive real
candidates against the original equations. An isolated root has a neighborhood
containing no other steady state at the same parameter values. With
`r.isolation == :isolated`, the solver verified a unique positive real root
locally for the numerical polynomial system. An `:unresolved` candidate
passes the physical residual checks but could belong to a family.
`r.residuals` measures binding, conservation, and flux-balance errors. Small residuals near a multiple root can accompany larger errors in
concentrations. `:numerically_complete` reports numerical coverage. With
`:inconclusive`, inspect `result.diagnostics.reason` and the path counts
before interpreting the number of roots.

## Run the examples

These scripts require no plotting dependencies and can run independently in a
fresh Julia process. They use small models and bounded work:

```sh
julia --project=. --threads=1 docs/examples/binding_equilibrium.jl
julia --project=. --threads=1 docs/examples/binding_simo.jl
julia --project=. --threads=1 docs/examples/constrained_measure.jl
julia --project=. --threads=1 docs/examples/fiber_geometry.jl
julia --project=. --threads=1 docs/examples/catalysis_steady_state.jl
julia --project=. --threads=1 docs/examples/steady_state_fluxes.jl
julia --project=. --threads=1 docs/examples/linear_control.jl
```

| Script | Expected result |
| --- | --- |
| `binding_equilibrium.jl` | Finite concentrations above; residual below `1e-8`; finite derivative and affine matrix shapes `(3,3)` |
| `binding_simo.jl` | Two candidate, feasible, and generic paths; two-output RO matrices `(2,2)` and `(3,2)`; finite sweep `(3,13)` |
| `constrained_measure.jl` | One-region finite fraction about `0.68` in the checked seeded run; sampling error about `0.013`; inspect its status and interval |
| `fiber_geometry.jl` | Ambient/fiber/base dimensions `(3,2,1)`; a point `[0,-1,-1]` in the prescribed fiber |
| `catalysis_steady_state.jl` | Finite `qP≈0.5`; small physical flux residual; physical totals trajectory `(3,21)`, a substrate step, and species map `(5,6)` |
| `steady_state_fluxes.jl` | Two regimes for $A⇌B$ at fixed $C$, a stable $X+Y⇌C$ system with inflow and outflow, and three isolated roots in a closed cubic model |
| `linear_control.jl` | Matrix shapes `(1,1)`, `(1,6)`, `(5,1)`, `(5,6)`; doubling the timescale halves `A,B`, preserves DC gain, and satisfies the Gramian equation |

For optional static graph, partition, SIMO, and finite-root plots, install the
README's `Examples` environment and run:

```sh
julia --project=Examples --threads=1 docs/examples/visualization.jl /tmp/bnc-figures
```

The numeric measurement is a conditional support fraction, not a count of
stable states. The SIMO example uses binding equilibria at fixed remaining
parameters; general fiber objects represent geometry, while current path
enumeration supports a single coordinate-aligned binding input.

For the measured region, the denominator is `logqS>=logqE`; its symmetric-box
probability is $1/2$. The selected regime also requires `logqS>=logK`, whose
joint probability is $1/3$. The exact conditional benchmark is therefore
$(1/3)/(1/2)=2/3$, consistent with the sampled value and reported error.
