# CDN Intuition Notes

The attempt to develop a theory for competitive dimerization networks (CDNs) has yielded some useful results. Here I summarize the key findings and try to build intuition around them.

## ROP: Background

All the theory discussed here is based on the reaction-order polyhedron (ROP) framework developed by Dr. Fangzhou Xiao. In biological systems, most processes involve either binding or catalysis. Because binding occurs on a much faster timescale, it can be viewed as regulating catalysis. Moreover, in most cases we care more about its equilibrium than about its dynamics.

The equilibrium state of a binding system can be parameterized in two spaces:

1. The X-space, which contains the concentrations of all species in the system. We denote the concentration of monomer $i$ by $X_i$ and the concentration of dimer $ij$ by $X_{ij}$.
2. The QK-space, which contains the expression levels of each protein and the binding affinities of all interactions. We denote the expression level (or total concentration) of protein $i$ by $Q_i$, and the dissociation constant of the interaction between $i$ and $j$ by $K_{ij}$.

There is a bijection between these two spaces, but the actual mapping between them lies in the solution of a system of high-degree multivariable equations, given by $N\log X=\log K$ and $Q=LX$, where $N$ is the stoichiometry matrix and $L$ is the mass-conservation matrix. This system of equations is difficult to analyze, but ROP theory provides a practical framework for studying binding systems by applying tropical algebra to the problem.

In ROP theory, we divide the whole space (either X-space or QK-space) into a set of regimes by specifying the dominating contribution of each protein. Within each regime, the total expression level of a protein is approximated by its largest contribution,
$$Q_i\approx \nu_{f(i)}X_{f(i)},$$
where $f(i)$ denotes the dominating species of protein $i$, and $\nu_{f(i)}=2$ when the dominating contribution is a homodimer and $\nu_{f(i)}=1$ otherwise. The factor $2$ is the stoichiometric coefficient of a homodimer in the conserved total. When $f(i)=ij$ is a heterodimer, we define $g(i)=j$, the other monomer in that species; equivalently, $g(i)$ is the protein that saturates protein $i$. For completeness, we also adopt the conventions that $g(i)=i$ when $f(i)=ii$ is a homodimer, and $g(i)=0$ when $f(i)=i$ is the monomer, where node 0 is the logical non-protein node defined below; the monomer case is treated separately below. In logarithms the approximation reads $q_i\approx \log X_{f(i)}+\log\nu_{f(i)}$, so $\log Q$ is affine in $\log X$: $q\approx Fx+c$, where $F$ is the dominating-species matrix and $c$ collects the dissociation constants and the $\log2$ multiplicity terms. Taking a first-order approximation then turns this system of high-degree equations into a linear system: $Nx=k$ and $Fx+c=q$, where $x=\log X$, $k=\log K$, and $q=\log Q$.

## Three Graphs of a CDN

Because of the special properties of dimerization, we devised three useful graphs to help build intuition.

1. **Binding graph**

   This graph defines the interactions within a CDN. For a system of $n$ proteins, there are $n$ nodes, one for each protein. For every pair of proteins that can form a dimer, we draw an edge between their nodes. If a protein can form a homodimer, we add a self-loop (an edge whose two ends point to the same node) to its node.

2. **Dominating graph**

   This directed graph defines the dominating profile of a regime in a CDN. A dominating graph is in one-to-one correspondence with a dominating matrix $F$. For a system of $n$ proteins, there are $n$ nodes, one for each protein. For each node $i$, we proceed as follows:

   1. If the dominating species is the monomeric form of the protein, we draw no outgoing edge; $q_i=x_i$.
   2. If the dominating contribution is the homodimer of the protein, we draw a self-loop at node $i$; the retained contribution is $2X_{ii}$, so $q_i\approx x_{ii}+\log2=2x_i+\log2-k_{ii}$.
   3. If the heterodimer $ij$ is the dominating species of protein $i$, we draw an edge from $i$ to $j$; $q_i=x_{ij}$.

   Features of a regime, such as singularity and existence, can be read directly from the topology of this graph. A regime is singular in QK-space if and only if the graph contains exactly one 2-cycle, with an edge from node $i$ to node $j$ and an edge from node $j$ back to node $i$. Such a 2-cycle means that two proteins are dominated by the same species; therefore $q_i=q_j$, and the nullity is 1. A regime does not exist (that is, no function can pass through it when the log concentration of a species $x_{\mathrm{out}}$ is considered as a function of the expression level of a protein $q_{\mathrm{in}}$) if and only if there is a cycle of length $n\ge 3$ or more than one 2-cycle.

3. **Constraint graph**

   This directed graph is used to compute the constraints on K-space for each regime. For a system of $n$ proteins, there are $n+1$ nodes: one for each protein plus a logical non-protein node. Each regime has $n$ domination rows. For each row $i$ and each competing candidate $c$, the domination inequality is

   $$x_{a(f(i))}+o(f(i))\ge x_{a(c)}+o(c),$$

   where $a$ and $o$ are the candidate node and offset:
   the monomer has $a=0$, $o=0$; a heterodimer $ij$ has $a=j$, $o=-k_{ij}$; a homodimer $ii$ has $a=i$, $o=\log2-k_{ii}$.
   Here $x_0=0$, and the $\log2$ appears because a homodimer contributes $2X_{ii}$ to $Q_i$.  For each inequality, we draw an edge from $a(f(i))$ to $a(c)$, with weight $w=o(c)-o(f(i))$.

   Such a graph may contain multiple cycles. Whenever a cycle forms, summing the inequalities around the cycle gives an inequality containing no $x$ terms, which represents a constraint on K-space. One can prove that a regime is attainable if and only if, for every cycle in the constraint graph, the sum of the weights along it is less than 0.

## The Single-Input Single-Output (SISO) Function

It has already been shown numerically that a competitive dimerization network can implement multiple functions by tuning protein expression levels alone, with the expression level of one protein as the input and the concentration of a given species as the output. Reference: *Contextual computation by competitive protein dimerization networks*. DOI: [10.1016/j.cell.2025.01.036](https://doi.org/10.1016/j.cell.2025.01.036).

Without loss of generality, suppose $q_1$ is the input, and the output is one of three types: $x_2$, $x_{12}$, or $x_{23}$. Here we take the output $x_{23}$ as an example. Our goal is to determine the shape of the function, that is, $\frac{dx_{23}}{dq_1}$.

First, because binding always reaches equilibrium, we have

$$x_i+x_j=x_{ij}+k_{ij}, \qquad \text{so} \qquad dx_{ij}=dx_i+dx_j.$$

We can apply this relation to every dimer, so that only the monomer concentrations $x_i$ enter our analysis.

Second, for a given function we vary only the input $q_1$, holding all other expression levels constant: $dq_i=0$ for $i\ne 1$. Under the first-order approximation, $dx_{f(i)}=dq_i=0$. Thus $dx_i=-dx_{g(i)}$ when a heterodimer dominates, and $dx_i=0$ when a monomer or homodimer dominates. For a homodimer input row, $dq_1=2\,dx_1$, so $dx_1/dq_1=1/2$. In the dominating graph, each edge corresponds to a sign flip between the derivatives of the two monomers. We therefore obtain two rules: for any node $i$ connected to node 1 (the input node), $\frac{dx_i}{dx_1}=\pm1$; for any node $i$ not connected to node 1, $dx_i=0$.

With these two rules, we can easily calculate $\frac{dx_{23}}{dq_1}$ for each regime from the topology of the dominating graph alone. However, the overall function is a concatenation of multiple regimes, so we still need to study how the regimes connect in order to understand a CDN as a whole.

We do not yet know much about how regimes connect. However, we do know the trend: as $q_1\to-\infty$, $g(i)\ne1$ for $i\ne1$; and as $q_1\to\infty$, $g(i)=1$. Broadly speaking, as $q_1$ gradually increases, protein 1 progressively saturates all proteins (including itself). Therefore, a function with a peak can be constructed from four nodes. For low input the initial regime is $[x_{14},x_{24},x_{34},x_{4}]$, where
$RO=\frac{dx_2+dx_3}{dq_1}=0$ (the output $x_{23}$ is constant while $x_2$ and $x_3$ are constant). At the collision boundary $q_1=5$ a one-collision regime $[x_{14},x_{24},x_{34},x_{14}]$ supplies the transition. After it, the regime is $[x_1,x_{24},x_{34},x_{14}]$ with
$$RO=\frac{dx_{23}}{dq_1}=\frac{dx_2+dx_3}{dx_1}=2,$$
where the equality uses $dq_1=dx_1$ in a monomer input row. As $q_1$ increases, protein 1 saturates protein 2, yielding the regime $[x_1,x_{12},x_{34},x_{14}]$, where $RO=0$. As $q_1$ increases further, $f(3)$ becomes $x_{13}$, giving $RO=-2$.

## Open Questions

Many questions arise within this theoretical framework.

1. Can we gain some intuition about how regimes are connected? If "intuitively understandable" means principles and simple calculations, what are they? (Adjacent regimes share $n-1$ dominating species, meaning that crossing the interface between two regimes changes only one arrow. Which changes are allowed, and which are forbidden?)
   **Update (fixed-K legal flips).** At a generic fixed $K$, two regular regimes share a facet only if they differ in exactly one row. For a one-row change $f \to g$ in row $i$, let $a=f(i)$ and $b=g(i)$; the change is legal if and only if the exchange graph of the two rows' dominance inequalities, with the two direct edges between $a$ and $b$ relaxed to equality, has no positive lexicographic cycle. Equivalently, the two candidates tie on the common boundary, all other candidates in row $i$ stay strictly below the tie, and every other row keeps its strict dominance pattern. The condition is local and checkable in polynomial time, and the active legal flips depend on the K-chamber. See `theoryDev/proofs/06_regime_connectivity.md`.
2. What are singular regimes? Can a SISO function pass through two singular regimes consecutively?
3. How can we design a K-profile that makes the CDN expressive (that is, able to implement different functions by tuning protein expression levels)?
4. How can we balance the expressivity and robustness of a CDN? In real experiments, binding strengths are limited to a biologically plausible range, which implies a trade-off between the size of a regime and the number of regimes. If a regime is too small, fluctuations in protein expression levels can cause the system to cross regime boundaries, producing unwanted functions. If regimes are too large, the number of possible regimes within a biologically plausible parameter range will be small, making the CDN less expressive.
5. We can define type 2 robustness as robustness against unexpected interactions. Synthetic biology and bioengineering consistently face non-orthogonality. One of the main goals of bioengineering is orthogonality. However, orthogonality does not scale, because its requirements grow quadratically with the total number of species. Thus, a major question is how to keep a circuit functioning when unexpected interactions arise between the circuit and other intrinsic pathways in the host chassis. Because the theory presented here can be used to analyze such robustness by introducing extra nodes, it may also shed some light on this question.
6. Does this theory apply to all possible CDNs? Can every computation that a CDN performs be reduced to sign flipping?
7. Can we define a basic operation that a CDN performs? For example, can we represent a CDN by a complex number whose real and imaginary parts are $\frac{dx_2}{dx_1}$ and $\frac{dx_3}{dx_1}$ when $q_1$ is the input, $x_{23}$ is the output, and $q_1$ is dominated by $x_1$?
8. Based on this basic operation, what natural functions and design principles follow from it? This would be analogous to using logic gates to build computers.
9. ...
