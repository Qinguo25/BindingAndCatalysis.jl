using BindingAndCatalysis
using Graphs
using LinearAlgebra
using StatsBase
using Polyhedra

function build_dimer_model(n::Int)
    d = n
    r = n * (n - 1) ÷ 2
    sp = n + r
    N = zeros(Int, r, sp)
    L = zeros(Int, d, sp)
    L[:, 1:n] = Matrix{Int}(I, n, n)
    row = 0
    for i in 1:n, j in (i+1):n
        row += 1
        N[row, i] = -1
        N[row, j] = -1
        N[row, n+row] = 1
        L[i, n+row] = 1
        L[j, n+row] = 1
    end
    x_sym = [Symbol("A", i) for i in 1:n]
    append!(x_sym, [Symbol("D", i, j) for i in 1:n for j in (i+1):n])
    q_sym = [Symbol("t", i) for i in 1:n]
    K_sym = [Symbol("K", i, j) for i in 1:n for j in (i+1):n]
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

function build_D(f::Vector{Int}, n::Int, logK::Vector{Float64})
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), edge_list)
                push!(edges, (j, 0, logK[pos]))
            end
        else
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            pos_ij = findfirst(ed -> ed == (min(i, j), max(i, j)), edge_list)
            push!(edges, (0, j, -logK[pos_ij]))
            for k in 1:n
                (k == i || k == j) && continue
                pos_ik = findfirst(ed -> ed == (min(i, k), max(i, k)), edge_list)
                push!(edges, (k, j, logK[pos_ik] - logK[pos_ij]))
            end
        end
    end
    return edges
end

function cycle_analysis(edges::Vector{Tuple{Int,Int,Float64}}, n::Int)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        key = (a, b)
        wmax[key] = max(get(wmax, key, -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    maxcycle = -Inf   # 0.0
    cycles = Float64[]
    visited = falses(n + 1)
    function dfs(v::Int, start::Int, total::Float64, len::Int)
        if len > 0 && v == start
            push!(cycles, total)
            maxcycle = max(maxcycle, total)
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            dfs(u, start, total + w, len + 1)
        end
        visited[v+1] = false
        return
    end
    for s in 0:n
        dfs(s, s, 0.0, 0)
    end
    return cycles, maxcycle
end

fulldim(f, n, logK) = cycle_analysis(build_D(f, n, logK), n)[2] < -1e-9
anydim(f, n, logK) = cycle_analysis(build_D(f, n, logK), n)[2] <= 1e-9

m4 = build_dimer_model(4)
find_all_regimes!(m4)
regs4 = m4.BindRegimes.vertices_data
d4 = 4

function present_at_LP(v, lk)
    C, C0 = get_C_C0_qK(v)
    C1 = Matrix(Float64.(C))[:, 1:d4]
    C2 = Matrix(Float64.(C))[:, (d4+1):end]
    c0 = C2 * lk .+ C0
    return !isempty(get_polyhedron(C1, c0, v.nullity))
end

generic_lk = Float64.([1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
rank_lk = Float64.([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

println("=== Theorem A cross-validation: any-dim criterion vs package LP ===")
for (name, lk) in [("generic rep (10^0..10^5)", generic_lk), ("rank rep (1..6)", rank_lk)]
    lp_set = Set([get_perm(m4, v.idx) for v in regs4 if present_at_LP(v, lk)])
    cr_set = Set([get_perm(m4, v.idx) for v in regs4 if anydim(get_perm(m4, v.idx), 4, lk)])
    println(name, ": LP=", length(lp_set), "  criterion(any-dim)=", length(cr_set),
            "  agree=", lp_set == cr_set)
    if lp_set != cr_set
        println("  LP-only: ", sort(collect(setdiff(lp_set, cr_set)))[1:min(5, end)])
        println("  crit-only: ", sort(collect(setdiff(cr_set, lp_set)))[1:min(5, end)])
    end
end

println("=== full-dim counts at generic rep: criterion vs package ===")
fd_gen = Set([get_perm(m4, v.idx) for v in regs4 if fulldim(get_perm(m4, v.idx), 4, generic_lk)])
println("full-dim at generic rep: ", length(fd_gen), " of 218")

println("=== the 38 non-package configs: all contain choice cycles? ===")
row_opts4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
all_configs = [[f1,f2,f3,f4] for f1 in row_opts4[1], f2 in row_opts4[2],
               f3 in row_opts4[3], f4 in row_opts4[4]]
pkg_set = Set([get_perm(m4, v.idx) for v in regs4])
nonpkg = [f for f in all_configs if !(f in pkg_set)]
edge_list = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
function has_choice_cycle(f::Vector{Int})
    g = Dict{Int,Int}()
    for i in 1:4
        if f[i] != i
            e = edge_list[f[i] - 4]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    for i in keys(g)
        seen = Set{Int}()
        cur = i
        while haskey(g, cur)
            cur in seen && return true
            push!(seen, cur)
            cur = g[cur]
        end
    end
    return false
end
bad = [f for f in nonpkg if !has_choice_cycle(f)]
println("non-package = ", length(nonpkg), ";  with NO choice cycle = ", length(bad))
anyfd = [f for f in nonpkg if fulldim(f, 4, generic_lk) || fulldim(f, 4, rank_lk)]
println("non-package ever full-dim (2 reps): ", length(anyfd))

println("=== 30-class catalog at generic reps (full-dim, all 256) ===")
function permutations(v::Vector{Int})
    isempty(v) && return [[]]
    return [[x; rest] for x in v for rest in permutations(filter(y -> y != x, v))]
end
edges4 = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]
allπ = [[1,2,3,4],[1,2,4,3],[1,3,2,4],[1,3,4,2],[1,4,2,3],[1,4,3,2],
        [2,1,3,4],[2,1,4,3],[2,3,1,4],[2,3,4,1],[2,4,1,3],[2,4,3,1],
        [3,1,2,4],[3,1,4,2],[3,2,1,4],[3,2,4,1],[3,4,1,2],[3,4,2,1],
        [4,1,2,3],[4,1,3,2],[4,2,1,3],[4,2,3,1],[4,3,1,2],[4,3,2,1]]
function canonical_tuple(assign::Vector{Int})
    best = Tuple(assign)
    for π in allπ
        t = Tuple(assign[findfirst(cand -> (sort(cand) == sort((π[ed[1]], π[ed[2]]))), edges4)] for ed in edges4)
        best = min(best, t)
    end
    return best
end
classes = Dict{Tuple,Vector{Int}}()
for perm in permutations(collect(1:6))
    assign = Int.(perm)
    c = canonical_tuple(assign)
    if !haskey(classes, c)
        classes[c] = assign
    end
end
patterns = Dict{Tuple,Set{Vector{Int}}}()
for (c, a) in sort(collect(classes))
    lk = Float64.([10.0^(k-1) for k in a])
    pres = Set([f for f in all_configs if fulldim(f, 4, lk)])
    patterns[c] = pres
    println("class ", c, "  full-dim: ", length(pres), "/256")
end
println("distinct full-dim patterns = ", length(Set(collect(values(patterns)))))
seen = Set{Tuple}()
for c1 in sort(collect(keys(patterns)))
    c1 in seen && continue
    eq = [c2 for c2 in keys(patterns) if c2 != c1 && patterns[c1] == patterns[c2]]
    if !isempty(eq)
        println("collapse: ", c1, " == ", eq)
        push!(seen, c1); foreach(c2 -> push!(seen, c2), eq)
    end
end
