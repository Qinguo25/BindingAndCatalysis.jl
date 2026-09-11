# Census of the REPAIRABLE sets: structure of the mask family per n-perm.
#
# For a level n+1 network, repairable(n) := { shadow(f) : f present at n+1 } \ complex(n).
# This script computes the true repairable sets by brute force at level n+1 and
# then asks structural questions about, for each h in complex(n), which subsets
# of h's dimer rows give a repairable perm.
#
# Questions:
#   Q1 Is the family of repairable masks closed under union / intersection?
#   Q2 Is it an up-set or a down-set?
#   Q3 Does it satisfy the documented prefix pruning (all converted rows above
#      every kept monomer row in L(*, n+1))?
#   Q4 Is repairability per-row independent (i.e. does the family factor)?
#   Q5 Is it an interval [Smin, Smax] (possibly with a monotone threshold per row)?
#
# Run:  ./run_julia.sh repair_census.jl

include("criterion.jl")
using LinearAlgebra
using StatsBase
using Random
Random.seed!(20260911)

NMAX = 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
epf(e) = findfirst(x -> x == e, full_edges)
lk_level(n) = [lk_full[epf(e)] for e in [(i, j) for i in 1:n for j in (i + 1):n]]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]
L(i, j) = lk_full[epf((min(i, j), max(i, j)))]

function row_options(n)
    [vcat([i], [n + pos for (pos, e) in enumerate(le(n)) if i in e]) for i in 1:n]
end
function all_configs(n)
    opts = row_options(n)
    out = Vector{Vector{Int}}()
    function rec(i, acc)
        i > n && (push!(out, copy(acc)); return)
        for o in opts[i]
            push!(acc, o); rec(i + 1, acc); pop!(acc)
        end
    end
    rec(1, Int[])
    return out
end

# shadow: (n+1)-perm -> n-perm
function shadow(f, n)
    g = Int[]
    for i in 1:n
        c = f[i]
        if c == i || c == col_of(n + 1, i, n + 1)
            push!(g, i)
        else
            e = edge_of_col(n + 1, c)
            j = e[1] == i ? e[2] : e[1]
            push!(g, col_of(n, i, j))
        end
    end
    return g
end

# ---------------------------------------------------------------- report
function analyse_level(n)
    println("="^78)
    println("LEVEL n = $n  ->  n+1 = $(n + 1)")
    println("="^78)

    cfgs_n = all_configs(n)
    complex_n = Set([f for f in cfgs_n if fulldim(f, n, lk_level(n))])
    cfgs_n1 = all_configs(n + 1)
    present_n1 = [f for f in cfgs_n1 if fulldim(f, n + 1, lk_level(n + 1))]
    shadows = Set(shadow(f, n) for f in present_n1)
    repairable = setdiff(shadows, complex_n)
    println("|complex($n)| = $(length(complex_n)),  present($(n+1)) = $(length(present_n1))," *
            "  |shadows| = $(length(shadows)) (= complex ∪ repairable),  |repairable| = $(length(repairable))")

    # ---- Q3: is every repairable h a mask of some complex perm? ----
    function dimer_rows(h)
        [j for j in 1:n if h[j] != j]
    end
    function mask_of(h, S)          # turn rows in S into monomers
        g = copy(h)
        for j in S
            g[j] = j
        end
        return g
    end
    function all_subsets(D::Vector{Int})
        out = Vector{Vector{Int}}()
        for m in 0:(2^length(D) - 1)
            push!(out, [D[t] for t in 1:length(D) if (m >> (t - 1)) & 1 == 1])
        end
        return out
    end

    closure_hits = 0
    closure_total = 0
    mask_families = Dict{Vector{Int},Vector{Set{Int}}}()
    for h in complex_n
        D = dimer_rows(h)
        isempty(D) && continue
        closure_total += 1
        fam = Vector{Set{Int}}()
        for S in all_subsets(D)
            isempty(S) && continue
            g = mask_of(h, S)
            if g in repairable
                push!(fam, Set(S))
            end
        end
        mask_families[h] = fam
        if !isempty(fam)
            closure_hits += 1
        end
    end

    # Q3a: how many repairable are covered by the monomer-closure of complex(n)?
    covered = Set{Vector{Int}}()
    for (h, fam) in mask_families, S in fam
        push!(covered, mask_of(h, S))
    end
    println("\nQ3  repairable ⊆ monomer-closure(complex($n)): ",
            covered == repairable, "   (covered $(length(covered)) / $(length(repairable)))")
    println("    complex perms with a nonempty repairable mask family: $closure_hits / $closure_total")

    # Q1/Q2/Q4/Q5 on the mask families
    nonempty_fams = [(h, fam) for (h, fam) in mask_families if !isempty(fam)]
    union_closed = 0; inter_closed = 0; upset = 0; downset = 0
    prefix_ok = 0; prefix_bad = 0
    for (h, fam) in nonempty_fams
        M = [j for j in 1:n if h[j] == j]           # kept monomer rows of h
        famset = Set(fam)
        # union/intersection closure
        uc = true; ic = true
        for a in fam, b in fam
            (Set(union(a, b)) in famset) || (uc = false)
            (Set(intersect(a, b)) in famset) || (ic = false)
        end
        union_closed += uc; inter_closed += ic
        # up-set: supersets (within dimer rows of h) of a member are members
        D = dimer_rows(h)
        up = true; down = true
        Dset = Set(D)
        for S in fam
            for j in D
                j in S && continue
                S2 = Set(union(S, [j]))
                up && !(S2 in famset) && (up = false)
            end
            for j in S
                S2 = Set(setdiff(S, [j]))
                isempty(S2) && continue
                down && !(S2 in famset) && (down = false)
            end
        end
        upset += up; downset += down
        # prefix pruning: every converted row above every kept monomer row in L(*,n+1)
        for S in fam
            good = all(L(j, n + 1) > L(i, n + 1) for j in S for i in M)
            good ? (prefix_ok += 1) : (prefix_bad += 1)
        end
    end
    println("\nQ1  union-closed:        $union_closed / $(length(nonempty_fams))")
    println("    intersection-closed: $inter_closed / $(length(nonempty_fams))")
    println("Q2  up-set:              $upset / $(length(nonempty_fams))")
    println("    down-set:            $downset / $(length(nonempty_fams))")
    println("Q3b prefix pruning (converted rows above kept monomers): " *
            "ok=$prefix_ok  bad=$prefix_bad")

    # Q4: factorisation — is membership determined row-wise?
    # Test: build for each row j the set of "co-occurrence signatures" and check
    # whether a product family reproduces the observed family.
    prod_exact = 0
    for (h, fam) in nonempty_fams
        D = dimer_rows(h)
        famset = Set(fam)
        # row j is "free" if both including and excluding it occur with some completion
        allowed = Dict{Int,Set{Bool}}()
        for j in D
            allowed[j] = Set{Bool}()
        end
        for S in fam, j in D
            push!(allowed[j], j in S)
        end
        # product with per-row allowed membership, intersected with all subsets
        prod = Set{Set{Int}}()
        for m in 0:(2^length(D) - 1)
            S = Set(D[t] for t in 1:length(D) if (m >> (t - 1)) & 1 == 1)
            isempty(S) && continue
            ok = all((j in S) in allowed[j] for j in D)
            ok && push!(prod, S)
        end
        prod_exact += (prod == famset)
    end
    println("Q4  per-row product reproduces the family exactly: " *
            "$prod_exact / $(length(nonempty_fams))")

    return repairable, complex_n, mask_families
end

for n in 4:5
    analyse_level(n)
end
