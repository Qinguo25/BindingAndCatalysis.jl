# The presence counts are KEY-INDEPENDENT, so for fixed d they are polynomials in n.
#
# Round 15/16 established that p(n,d) (and hence, with the combinatorial adm(n,d), also
# the present counts) is identical across generic K. Two consequences:
#
#   * pres(n,d) is a polynomial in n of degree at most 2d-? -- it is a combinatorial
#     count, so we can FIT it from the measured values at several n and then PREDICT at
#     the next n, where a brute-force check is still affordable (or not).
#   * finding the polynomial for each d is exactly the growth law, since
#     N(n) = sum_d pres(n,d).
#
# This script: measures pres(n,d) for n up to a given NMAX, then for each d fits the
# polynomial through the data (using exact rational interpolation via divided
# differences on integers) and reports the polynomial and whether it predicts the next
# value correctly.
#
# Run:  ./run_julia.sh prespoly.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random
using Printf

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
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

# exact polynomial fit through points (xs, ys) via the Vandermonde system,
# solved by rational Gaussian elimination (the previous Lagrange implementation was
# buggy: it produced the zero polynomial for the d=1 data, which is the line y = x;
# see notes/recurrence_v2.md 5.14).
function fit_poly(xs::Vector{Int}, ys::Vector{Rational{BigInt}})
    k = length(xs)
    # rows: [x^0 x^1 ... x^(k-1) | y],  coefficients in ascending order
    M = Matrix{Rational{BigInt}}(undef, k, k+1)
    for i in 1:k
        for t in 1:k
            M[i, t] = Rational{BigInt}(xs[i])^(t-1)
        end
        M[i, k+1] = ys[i]
    end
    # Gaussian elimination with partial pivoting in exact arithmetic
    for col in 1:k
        piv = 0
        for r in col:k
            if M[r, col] != 0
                piv = r; break
            end
        end
        piv == 0 && continue
        if piv != col
            M[col, :], M[piv, :] = M[piv, :], M[col, :]
        end
        M[col, :] ./= M[col, col]
        for r in 1:k
            r == col && continue
            M[r, :] .-= M[r, col] .* M[col, :]
        end
    end
    return [M[t, k+1] for t in 1:k]        # ascending order
end
function eval_poly(c, x)
    s = Rational{BigInt}(0)
    for t in length(c):-1:1
        s = s*x + c[t]
    end
    return s
end
function main()
    Random.seed!(11)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    pres = Dict{Int,Vector{Int}}()          # n -> counts by d
    for n in 3:NMAX
        cfgs = all_configs(n)
        dp = countmap([length(dimer_rows(f, n)) for f in cfgs if fulldim(f, n, lk_level(n))])
        pres[n] = [get(dp, d, 0) for d in 0:n]
        @printf("n=%d  pres by d: %s\n", n, join(pres[n], ", "))
        flush(stdout)
    end
    println()
    for d in 1:min(4, NMAX-2)
        ns = [n for n in 3:NMAX if d <= n]
        ys = Rational{BigInt}[pres[n][d+1] for n in ns]
        println("d = $d :  values at n = $(join(ns, ",")) :  $(join(ys, ", "))")
        if length(ns) >= 2
            # fit a polynomial of degree <= length(ns)-2 and check it predicts the last point
            if length(ns) >= 3
                c = fit_poly(ns[1:end-1], ys[1:end-1])
                pred = eval_poly(c, ns[end])
                println("      polynomial through n = $(join(ns[1:end-1], ",")) : ",
                        join([string(c[t]) for t in length(c):-1:1], " , "))
                println("      predicts n=$(ns[end]) -> $pred ; actual $(ys[end]) ; match = $(pred == ys[end])")
            end
            # full fit for the record
            cfull = fit_poly(ns, ys)
            println("      full fit (degree $(length(ns)-1)) : ",
                    join([string(cfull[t]) for t in length(cfull):-1:1], " , "))
        end
        println()
        flush(stdout)
    end
end
main()
