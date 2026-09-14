# Decisive check: is the regime cell full-dimensional in (log q)-space, checked directly
# from the model's own equations (not from the cycle criterion)?
#
# For the dimer model, at free concentrations x (u = log x), the totals are
#     q_i(u) = x_i + sum_{j != i, f(i)=j} K_ij x_i x_j
# for the configuration f.  The cell is full-dimensional in log q-space iff the Jacobian
# d log q / d u has rank n at a generic point of the cell.
#
# We search the cell for a point (by maximising the minimum slack of f's own dominance
# inequalities via coordinate ascent) and compute the numerical rank there.
#
# Run:  ./run_julia.sh check_cell_rank.jl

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
# totals q(u) for configuration f
function q_of(f, n, u, L)
    x = exp.(u)
    q = zeros(n)
    for i in 1:n
        q[i] = x[i]
        tl = target_of(f, i, n)
        tl != 0 && (q[i] += exp(L[i, tl]) * x[i] * x[tl])
    end
    return q
end
# slacks of f's own dominance inequalities at u (>= 0 means u is in the cell)
function slack(f, n, u, L)
    s = Inf
    for i in 1:n
        tl = target_of(f, i, n)
        if tl == 0
            for j in 1:n
                j == i && continue
                s = min(s, -(u[j] + L[i, j]))       # monomer needs u_j + L_ij <= 0
            end
        else
            s = min(s, u[tl] + L[i, tl])            # dimer needs u_tl + L_i,tl >= 0
            for k in 1:n
                (k == i || k == tl) && continue
                s = min(s, (u[tl] + L[i, tl]) - (u[k] + L[i, k]))
            end
        end
    end
    return s
end
function jac_rank(f, n, u, L; h = 1e-5)
    J = zeros(n, n)
    q0 = log.(q_of(f, n, u, L))
    for t in 1:n
        up = copy(u); up[t] += h
        J[:, t] = (log.(q_of(f, n, up, L)) .- q0) ./ h
    end
    return rank(J; rtol = 1e-6)
end

function main()
    Random.seed!(11)
    L = zeros(2, 2)
    L[1, 2] = L[2, 1] = 1.5
    n = 2
    println("n = 2, L12 = 1.5   (model equations directly)")
    for f in all_configs(2)
        # find a point in the cell by a crude ascent on the slack
        best = -Inf; bestu = zeros(n)
        for start in ([0.0, 0.0], [-3.0, -3.0], [-1.5, -1.5], [2.0, -2.0], [-2.0, 2.0])
            u = copy(start)
            for _ in 1:4000
                g = zeros(n)
                for t in 1:n
                    up = copy(u); up[t] += 1e-4
                    g[t] = (slack(f, n, up, L) - slack(f, n, u, L)) / 1e-4
                end
                norm(g) < 1e-12 && break
                u .+= 0.05 .* g
            end
            s = slack(f, n, u, L)
            if s > best; best = s; bestu = copy(u); end
        end
        r = jac_rank(f, n, bestu, L)
        println("   f = ", f, "   best slack = ", round(best, digits = 4),
                "   rank(d log q/d u) = ", r, " / ", n,
                "   -> ", r == n ? "FULL-DIMENSIONAL" : "THIN (image collapses)")
    end
end
main()
