# Independent check (external verification of the 2026-09-11 theory update) of the
# presence laws of notes/recurrence_v2.md section 5.14:
#
#   (R1) pres(n,1) = n
#   (R2) pres(n,2) = n(n+1)/2
#   (R3) pres(n,d) - pres(n-1,d) = pres(n,d-1) for d = 2, 3
#   and the derived closed form pres(n,3) = (n-1)n(n+1)(n+2)/24.
#
# Computes pres(n,d) by direct enumeration of the (row set, targets) presentation and
# then dedupes to dominance configurations, which is much cheaper than n^n for small d.
# Also checks a few candidate closed forms.
#
# Run:  ./run_julia.sh check_presence_laws.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))

function count_pres(n, d, lk_level)
    C = Set{Vector{Int}}()
    rows = Vector{Int}(undef, d)
    tgt = Vector{Int}(undef, d)
    function rec_rows(t, start)
        if t > d
            function rec_tgt(k)
                if k > d
                    f = collect(1:n)
                    for q in 1:d
                        f[rows[q]] = col_of(n, rows[q], tgt[q])
                    end
                    fulldim(f, n, lk_level(n)) && push!(C, f)
                    return
                end
                for j in 1:n
                    j == rows[k] && continue
                    tgt[k] = j; rec_tgt(k + 1)
                end
            end
            rec_tgt(1)
            return
        end
        for r in start:(n - (d - t))
            rows[t] = r; rec_rows(t + 1, r + 1)
        end
    end
    d == 0 && (f = collect(1:n); fulldim(f, n, lk_level(n)) && push!(C, f); return length(C))
    rec_rows(1, 1)
    return length(C)
end

binomial_int(n, k) = k < 0 || k > n ? 0 : div(prod(n - i for i in 0:(k - 1)), factorial(k))

function main()
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]

    pres = Dict{Tuple{Int,Int},Int}()
    println("direct counts (seed $SEED):")
    for n in 3:NMAX
        row = String[]
        for d in 0:min(4, n)
            pres[(n, d)] = count_pres(n, d, lk_level)
            push!(row, "d=$d:$(pres[(n,d)])")
        end
        println("   n=$n   ", join(row, "  "))
        flush(stdout)
    end

    println()
    println("(R1) pres(n,1) = n ?          ",
            all(pres[(n, 1)] == n for n in 3:NMAX))
    println("(R2) pres(n,2) = n(n+1)/2 ?   ",
            all(pres[(n, 2)] == div(n * (n + 1), 2) for n in 3:NMAX))
    println("(R3) d=2: pres(n,2)-pres(n-1,2) == pres(n,1) ?  ",
            all(pres[(n, 2)] - pres[(n - 1, 2)] == pres[(n, 1)] for n in 4:NMAX))
    println("(R3) d=3: pres(n,3)-pres(n-1,3) == pres(n,2) ?  ",
            all(pres[(n, 3)] - pres[(n - 1, 3)] == pres[(n, 2)] for n in 4:NMAX))
    println()
    println("closed forms for d = 3 against the measured values:")
    for n in 4:NMAX
        got = pres[(n, 3)]
        candA = div((n - 1) * n * (n + 1) * (n + 2), 24)     # (R3) from pres(3,3)=?
        candB = binomial_int(n + 2, 3) - 1                    # n(n^2+3n-4)/6
        println("   n=$n  measured=$got   (n-1)n(n+1)(n+2)/24=", candA,
                " [", got == candA ? "ok" : "WRONG", "]",
                "   C(n+2,3)-1=", candB,
                " [", got == candB ? "ok" : "WRONG", "]")
    end
end
main()
