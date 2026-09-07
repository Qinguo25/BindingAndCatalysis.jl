using BindingAndCatalysis
using Graphs
using LinearAlgebra
using StatsBase
using Polyhedra

# ---------------- model (for LP cross-checks) ----------------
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

# ---------------- difference-graph machinery ----------------
# edges as list of (from, to, weight); nodes 0..n (0 = dummy)

function build_D(f::Vector{Int}, n::Int, logK::Vector{Float64})
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i   # monomer row
            for j in 1:n
                j == i && continue
                pos = findfirst(e -> e == (min(i, j), max(i, j)), edge_list)
                push!(edges, (j, 0, logK[pos]))
            end
        else           # dimer row i -> j (f[i] = species column = n + edge pos)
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

function all_cycles_negative(edges::Vector{Tuple{Int,Int,Float64}}, n::Int)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        key = (a, b)
        wmax[key] = max(get(wmax, key, -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax
        adj[a+1][b] = w
    end
    neg = true
    visited = falses(n + 1)
    function dfs(v::Int, start::Int, total::Float64, len::Int)
        if len > 0 && v == start
            if total >= -1e-9
                neg = false
                return
            end
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u, w) in adj[v+1]
            dfs(u, start, total + w, len + 1)
            neg || return
        end
        visited[v+1] = false
        return
    end
    for s in 0:n
        dfs(s, s, 0.0, 0)
        neg || break
    end
    return neg
end

function full_dim_at(f::Vector{Int}, n::Int, logK::Vector{Float64})
    return all_cycles_negative(build_D(f, n, logK), n)
end

# ---------------- check 1: n=3 vs known LP tables ----------------
println("=== n=3 cross-check (criterion vs earlier LP results) ===")
n3 = 3
row_opts3 = [[1,4,5],[2,4,6],[3,5,6]]  # cols per row: monomer, dimers
lk1 = [-1.0, 0.0, 1.0]
expected_present = Set([[1,2,3],[1,2,5],[1,2,6],[1,4,5],[1,4,6],[1,6,3],[1,6,5],
    [1,6,6],[4,2,6],[4,4,5],[4,4,6],[4,6,6],[5,4,5],[5,6,3],[5,6,5],[5,6,6]])
criterion3 = Set{Vector{Int}}()
thin3 = Vector{Int}[]
for f1 in row_opts3[1], f2 in row_opts3[2], f3 in row_opts3[3]
    f = [f1, f2, f3]
    if full_dim_at(f, n3, lk1)
        push!(criterion3, f)
    end
end
println("criterion says present at ranking 1: ", length(criterion3))
println("agrees with LP table: ", criterion3 == expected_present)
tri = [[4,6,5],[5,4,6]]
for f in tri
    println("triangle perm ", f, " full-dim at any K? ", any(full_dim_at(f, n3, lk) for lk in
        [[-1.0,0.0,1.0],[1.0,0.0,-1.0],[0.0,-1.0,1.0]]), " (expect false: thin)")
end

# ---------------- check 2: n=4, criterion vs package LP on the 218 ----------------
println("=== n=4: criterion vs LP on package perms ===")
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

for (name, lk) in [("class (1,2,3,4,5,6)", [1.0,2.0,3.0,4.0,5.0,6.0]),
                   ("class (1,2,3,5,6,4)", [1.0,2.0,3.0,5.0,6.0,4.0])]
    lp_set = Set([get_perm(m4, v.idx) for v in regs4 if present_at_LP(v, lk)])
    cr_set = Set([get_perm(m4, v.idx) for v in regs4 if full_dim_at(get_perm(m4, v.idx), 4, lk)])
    println(name, ": LP=", length(lp_set), " criterion=", length(cr_set),
            "  agree=", lp_set == cr_set)
    if lp_set != cr_set
        println("  LP-only: ", sort(collect(setdiff(lp_set, cr_set))))
        println("  crit-only: ", sort(collect(setdiff(cr_set, lp_set))))
    end
end

# ---------------- check 3: the 4-cycle prediction ----------------
println("=== 4-cycle perms (quadratic wall) ===")
cyc4 = [[5,8,10,7], [6,5,9,10]]   # D12,D23,D34,D14  and  D13,D12,D24,D34
sides10_diag1 = Float64.([log(10), log(1), log(1), log(10), log(1), log(10)])
sides1_diag10 = Float64.([log(1), log(10), log(10), log(1), log(10), log(1)])
for f in cyc4
    in_pkg = any(get_perm(m4, v.idx) == f for v in regs4)
    println(f, " in package 218? ", in_pkg)
    println("  sides=10,diag=1: present=", full_dim_at(f, 4, sides10_diag1),
            " (expect true)")
    println("  sides=1,diag=10: present=", full_dim_at(f, 4, sides1_diag10),
            " (expect false)")
end

# ---------------- check 4: true 30-class catalog over all 256 configs ----------------
println("=== full 256-config catalog per class ===")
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

row_opts4 = [[1,5,6,7],[2,5,8,9],[3,6,8,10],[4,7,9,10]]
all_configs = [[f1,f2,f3,f4] for f1 in row_opts4[1], f2 in row_opts4[2],
               f3 in row_opts4[3], f4 in row_opts4[4]]
println("total configs = ", length(all_configs))

pkg_set = Set([get_perm(m4, v.idx) for v in regs4])
nonpkg = [f for f in all_configs if !(f in pkg_set)]
println("non-package configs = ", length(nonpkg), " : ", sort(nonpkg))

for (c, a) in sort(collect(classes))
    lk = log.(Float64.(a))
    pres = [f for f in all_configs if full_dim_at(f, 4, lk)]
    pres_nonpkg = count(f -> !(f in pkg_set), pres)
    println("class ", c, "  full-dim present: ", length(pres), "/256   (non-package: ", pres_nonpkg, ")")
end
