# How big is the rank defect?  Compare, for every configuration at n = 2, 3, 4:
#
#   (a) criterion.jl's fulldim  (cycle test on its build_D)
#   (b) the true cell dimension, from the model's own map:  rank( d log q / d u ) == n
#
# The cell is found by maximising the minimum slack of f's dominance inequalities
# (coordinate ascent from several starts).  L is the generic profile of seed 11.
#
# Run:  ./run_julia.sh check_rank_gap.jl [NMAX]

using LinearAlgebra, Random

le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))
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
function target_of(f, i, n)
    f[i] == i && return 0
    e = le(n)[f[i]-n]
    return e[1] == i ? e[2] : e[1]
end
function q_of(f, n, u, L)
    x = exp.(u)
    q = zeros(n)
    for i in 1:n
        q[i] = x[i]
        tl = target_of(f, i, n)
        tl != 0 && (q[i] += exp(L[i, tl]) * x[i] * x[tl])
    end
    q
end
function slack(f, n, u, L)
    s = Inf
    for i in 1:n
        tl = target_of(f, i, n)
        if tl == 0
            for j in 1:n
                j == i && continue
                s = min(s, -(u[j] + L[i, j]))
            end
        else
            s = min(s, u[tl] + L[i, tl])
            for k in 1:n
                (k == i || k == tl) && continue
                s = min(s, (u[tl] + L[i, tl]) - (u[k] + L[i, k]))
            end
        end
    end
    s
end
function find_cell_point(f, n, L)
    best = -Inf; bestu = zeros(n)
    starts = [zeros(n)]
    for t in 1:n
        v = zeros(n); v[t] = -2.0; push!(starts, v)
        v2 = zeros(n); v2[t] = 2.0; push!(starts, v2)
    end
    for st in starts
        u = copy(st)
        step = 0.1
        for _ in 1:6000
            g = zeros(n)
            for t in 1:n
                up = copy(u); up[t] += 1e-5
                g[t] = (slack(f, n, up, L) - slack(f, n, u, L)) / 1e-5
            end
            ng = norm(g)
            ng < 1e-13 && break
            u .+= step .* g ./ max(ng, 1e-9)
        end
        s = slack(f, n, u, L)
        s > best && (best = s; bestu = copy(u))
    end
    bestu, best
end
function jac_rank(f, n, u, L; h = 1e-5)
    q0 = log.(q_of(f, n, u, L))
    J = zeros(n, n)
    for t in 1:n
        up = copy(u); up[t] += h
        J[:, t] = (log.(q_of(f, n, up, L)) .- q0) ./ h
    end
    rank(J; rtol = 1e-6)
end

# criterion.jl's build_D, inlined so this script is self-contained
function build_D_crit(f::Vector{Int}, n::Int, logK::Vector{Float64})
    el = le(n)
    pos(a, b) = findfirst(e -> e == (min(a, b), max(a, b)), el)
    edges = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                push!(edges, (j, 0, logK[pos(i, j)]))
            end
        else
            e = el[f[i]-n]
            j = e[1] == i ? e[2] : e[1]
            push!(edges, (0, j, -logK[pos(i, j)]))
            for k in 1:n
                (k == i || k == j) && continue
                push!(edges, (k, j, logK[pos(i, k)] - logK[pos(i, j)]))
            end
        end
    end
    edges
end
function has_bad(edges, n)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax; adj[a+1][b] = w; end
    bad = false
    visited = falses(n + 1)
    function dfs(v, start, total, len)
        bad && return
        if len > 0 && v == start
            total >= -1e-9 && (bad = true)
            return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u2, w) in adj[v+1]
            dfs(u2, start, total + w, len + 1)
            bad && break
        end
        visited[v+1] = false
    end
    for s in 0:n
        bad && break
        dfs(s, s, 0.0, 0)
    end
    bad
end

function main()
    NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4
    Random.seed!(11)
    full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    for n in 2:NMAX
        L = zeros(n, n)
        for i in 1:n, j in 1:n
            i == j && continue
            L[i, j] = lk[epf((min(i, j), max(i, j)))]
        end
        nfull_crit = 0; nfull_rank = 0
        crit_only = Vector{Vector{Int}}(); rank_only = Vector{Vector{Int}}()
        for f in all_configs(n)
            a = !has_bad(build_D_crit(f, n, lk_level(n)), n)
            u, s = find_cell_point(f, n, L)
            b = s > 1e-6 && jac_rank(f, n, u, L) == n
            a && (nfull_crit += 1)
            b && (nfull_rank += 1)
            a && !b && push!(crit_only, f)
            b && !a && push!(rank_only, f)
        end
        println("n = $n :  criterion fulldim = $nfull_crit    rank-test fulldim = $nfull_rank",
                "    crit-only = $(length(crit_only))   rank-only = $(length(rank_only))")
        if n <= 3
            for f in crit_only; println("      criterion says FULL, rank says THIN: ", f); end
            for f in rank_only; println("      rank says FULL, criterion says THIN: ", f); end
        end
        flush(stdout)
    end
end
main()
