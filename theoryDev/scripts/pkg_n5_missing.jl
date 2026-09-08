using BindingAndCatalysis
using LinearAlgebra
using StatsBase

function build_dimer_model(n)
    d = n; r = n*(n-1)÷2; sp = n+r
    N = zeros(Int, r, sp); L = zeros(Int, d, sp)
    L[:,1:n] = Matrix{Int}(I,n,n)
    row = 0
    for i in 1:n, j in (i+1):n
        row += 1
        N[row,i] = -1; N[row,j] = -1; N[row,n+row] = 1
        L[i,n+row] = 1; L[j,n+row] = 1
    end
    x_sym = [Symbol("A",i) for i in 1:n]
    append!(x_sym, [Symbol("D",i,j) for i in 1:n for j in (i+1):n])
    q_sym = [Symbol("t",i) for i in 1:n]
    K_sym = [Symbol("K",i,j) for i in 1:n for j in (i+1):n]
    return Bnc(N=N, L=L, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
end

function min_choice_cycle_len(f::Vector{Int}, n::Int)
    edge_list = [(i, j) for i in 1:n for j in (i+1):n]
    g = Dict{Int,Int}()
    for i in 1:n
        if f[i] != i
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    best = typemax(Int)
    for i in keys(g)
        dist = Dict{Int,Int}()
        cur = i
        t = 0
        while haskey(g, cur)
            if haskey(dist, cur)
                best = min(best, t - dist[cur])
                break
            end
            dist[cur] = t
            cur = g[cur]
            t += 1
        end
    end
    return best == typemax(Int) ? 0 : best
end

n = 5
edge_list = [(i, j) for i in 1:n for j in (i+1):n]
row_opts = Vector{Vector{Int}}()
for i in 1:n
    opts = [i]
    for (pos, e) in enumerate(edge_list)
        i in e && push!(opts, n + pos)
    end
    push!(row_opts, opts)
end
all5 = [[f1,f2,f3,f4,f5] for f1 in row_opts[1], f2 in row_opts[2], f3 in row_opts[3], f4 in row_opts[4], f5 in row_opts[5]]
len2_all = [f for f in all5 if min_choice_cycle_len(f, n) == 2]
println("configs with min cycle length 2: ", length(len2_all))

m5 = build_dimer_model(5)
find_all_regimes!(m5)
pkg = Set([get_perm(m5, v.idx) for v in m5.BindRegimes.vertices_data])
missing = [f for f in len2_all if !(f in pkg)]
println("missing from package: ", length(missing))
for f in missing
    # describe: dimer rows and the 2-cycles
    g = Dict{Int,Int}()
    for i in 1:n
        if f[i] != i
            e = edge_list[f[i] - n]
            j = e[1] == i ? e[2] : e[1]
            g[i] = j
        end
    end
    println(f, "  dimer rows: ", sort(collect(g)))
end
