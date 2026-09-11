# The hard half of (SEED): is a container with the SAME dimer rows always available?
#
# Theorem K (proved, theoremK.jl) gives the easy half: every shadow is admissible.
# The hard half of (SEED) is the containment property
#
#   (C)  exists h0 in C_n with dimers(h0) subseteq dimers(g).
#
# rescue3.jl tested a narrower version, "h0 with the SAME dimer ROWS as g", using a
# lookup that required the row sets to be equal, and reported 894 failures. But
# "dimers(h0) subseteq dimers(g)" also allows h0 to have FEWER dimer rows. Here we
# test the middle case, which is the one a constructive proof would want:
#
#   (C-same)  exists h0 in C_n with dimers(h0) = dimers(g)  (same row set, targets
#             possibly different), OR g is already in C_n.
#
# and we do it by direct search over re-pointings of g's dimer rows (same rows, new
# targets), which is a much smaller space than searching all admissible configs.
#
# Run:  ./run_julia.sh same_rows.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
edge_of_col(n, c) = le(n)[c - n]
row_options(n) = [vcat([i], [n + pos for (pos, e) in enumerate(le(n)) if i in e]) for i in 1:n]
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
target_of(f, i, n) = f[i] == i ? 0 : (e = edge_of_col(n, f[i]); e[1] == i ? e[2] : e[1])
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
dset(f, n) = Set(dimer_rows(f, n))
function admissible(f, n)
    succ = Dict{Int,Int}()
    for i in 1:n
        f[i] == i && continue
        e = edge_of_col(n, f[i])
        succ[i] = e[1] == i ? e[2] : e[1]
    end
    for s in keys(succ)
        seen = Int[]; v = s
        while haskey(succ, v)
            k = findfirst(==(v), seen)
            if k !== nothing
                length(seen[k:end]) == 2 || return false
                break
            end
            push!(seen, v); v = succ[v]
        end
    end
    return true
end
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

# search h0 with the same dimer ROWS as g
function find_same_rows(g, n, C)
    rows = dimer_rows(g, n)
    if isempty(rows)
        return (g in C), 0
    end
    opts = row_options(n)
    h = copy(g)
    found = Ref(false)
    nodes = 0
    function rec(k)
        found[] && return
        if k > length(rows)
            nodes += 1
            admissible(h, n) && h in C && (found[] = true)
            return
        end
        i = rows[k]
        for o in opts[i]
            o == i && continue                      # same rows: must stay a dimer
            h[i] = o
            rec(k + 1)
            found[] && return
        end
        h[i] = g[i]
    end
    rec(1)
    return found[], nodes
end

function analyse(n, lk_full)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    C = Set([f for f in all_configs(n) if fulldim(f, n, lk_level(n))])
    P1 = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
    ntot = 0; nsame = 0; nfail = 0; nrows_max = 0
    for f in P1
        g = shadow(f, n)
        g in C && continue
        ntot += 1
        ok, _ = find_same_rows(g, n, C)
        if ok
            nsame += 1
        else
            nfail += 1
        end
        nrows_max = max(nrows_max, length(dimer_rows(g, n)))
    end
    println("n = $n -> $(n+1):  thin = $ntot,  same-rows container exists = $nsame," *
            "  failures = $nfail,  max dimer rows = $nrows_max")
    return nfail
end

tot = 0
for seed in [11, 22, 33, 99, 7, 123]
    Random.seed!(seed)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    println("### seed $seed")
    for n in 3:min(NMAX - 1, 5)
        global tot += analyse(n, lk_full)
    end
end
println("\nTOTAL same-rows failures: $tot")
