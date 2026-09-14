# Does adding the missing cross edge (k == i, the dimer-vs-own-monomer comparison,
# weight 0) make the cycle criterion agree with the true cell dimension?
#
# Ground truth here = rank( d log q / d u ) == n, computed from the model's own map
# (check_rank_gap.jl).  This script compares both cycle criteria against it.
#
# Run:  ./run_julia.sh check_fix.jl [NMAX]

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
target_of(f, i, n) = (f[i] == i ? 0 :
    (e = le(n)[f[i]-n]; e[1] == i ? e[2] : e[1]))

q_of(f, n, u, L) = begin
    x = exp.(u); q = zeros(n)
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
        for _ in 1:6000
            g = zeros(n)
            for t in 1:n
                up = copy(u); up[t] += 1e-5
                g[t] = (slack(f, n, up, L) - slack(f, n, u, L)) / 1e-5
            end
            ng = norm(g); ng < 1e-13 && break
            u .+= 0.1 .* g ./ max(ng, 1e-9)
        end
        s = slack(f, n, u, L); s > best && (best = s; bestu = copy(u))
    end
    bestu, best
end
function jac_rank(f, n, u, L; h = 1e-5)
    q0 = log.(q_of(f, n, u, L)); J = zeros(n, n)
    for t in 1:n
        up = copy(u); up[t] += h
        J[:, t] = (log.(q_of(f, n, up, L)) .- q0) ./ h
    end
    rank(J; rtol = 1e-6)
end
# cycle criteria
function edges_of(f, n, L; cross_i::Bool)
    el = le(n); pos(a, b) = findfirst(e -> e == (min(a, b), max(a, b)), el)
    E = Tuple{Int,Int,Float64}[]
    for i in 1:n
        if f[i] == i
            for j in 1:n
                j == i && continue
                push!(E, (j, 0, L[i, j]))
            end
        else
            e = el[f[i]-n]; j = e[1] == i ? e[2] : e[1]
            push!(E, (0, j, -L[i, j]))
            for k in 1:n
                k == j && continue
                k == i && !cross_i && continue
                push!(E, (k, j, k == i ? 0.0 : L[i, k] - L[i, j]))
            end
        end
    end
    E
end
function has_bad(edges, n)
    wmax = Dict{Tuple{Int,Int},Float64}()
    for (a, b, w) in edges
        wmax[(a, b)] = max(get(wmax, (a, b), -Inf), w)
    end
    adj = [Dict{Int,Float64}() for _ in 1:(n+1)]
    for ((a, b), w) in wmax; adj[a+1][b] = w; end
    bad = false; visited = falses(n + 1)
    function dfs(v, start, total, len)
        bad && return
        if len > 0 && v == start
            total >= -1e-9 && (bad = true); return
        end
        visited[v+1] && return
        visited[v+1] = true
        for (u2, w) in adj[v+1]
            dfs(u2, start, total + w, len + 1); bad && break
        end
        visited[v+1] = false
    end
    for s in 0:n
        bad && break; dfs(s, s, 0.0, 0)
    end
    bad
end

function main()
    NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
    Random.seed!(11)
    full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    for n in 2:NMAX
        L = zeros(n, n)
        for i in 1:n, j in 1:n
            i == j && continue
            L[i, j] = lk[epf((min(i, j), max(i, j)))]
        end
        a_ok = 0; b_ok = 0; tot = 0; ntrue = 0
        for f in all_configs(n)
            tot += 1
            u, s = find_cell_point(f, n, L)
            truth = s > 1e-6 && jac_rank(f, n, u, L) == n
            truth && (ntrue += 1)
            a = !has_bad(edges_of(f, n, L; cross_i = false), n)   # criterion.jl as-is
            b = !has_bad(edges_of(f, n, L; cross_i = true), n)    # with the missing edge
            a == truth && (a_ok += 1)
            b == truth && (b_ok += 1)
        end
        println("n = $n :  true full-dim = $ntrue / $tot",
                "    criterion-as-is agrees on $a_ok",
                "    criterion+missing-edge agrees on $b_ok")
        flush(stdout)
    end
end
main()
