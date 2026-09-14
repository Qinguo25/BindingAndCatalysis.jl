# Independent count of present configurations with exactly d dimer rows for n = 3..12,
# written during an external check of the 2026-09-11 theory update (notes §5.14/§5.16).
#
#   pres(n,d) = #{(dimer-row set R, targets t) : the resulting dominance config is
#                 full-dimensional, collapsed over distinct configurations}
#
# The triple loop is written so the innermost (target) loop is the only one that runs
# often; the configuration is materialised only when the 2-cycle prefilter passes, and
# full-dimensionality is decided by criterion.jl's cycle test.
#
# Closed forms checked (all claimed or measured in the notes):
#   d = 0 : 1
#   d = 1 : n                                   (R1, proved)
#   d = 2 : n(n+1)/2                            (R2, proved)
#   d = 3 : C(n+2,3) - 1 = n(n-1)(n+4)/6         (candidate; notes claim (n-1)n(n+1)(n+2)/24)
#
# Run:  ./run_julia.sh check_prescounts.jl [NMAX] [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 10
SEED = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
le(n) = [(i, j) for i in 1:n for j in (i + 1):n]
col_of(n, i, j) = n + findfirst(x -> x == (min(i, j), max(i, j)), le(n))

function count_pres(n, d, lk_level)
    cols = [col_of(n, i, j) for i in 1:n for j in 1:n if i != j]  # unused scratch
    rows = Vector{Int}(undef, d)
    tgt = Vector{Int}(undef, d)
    f = collect(1:n)
    seen = Set{Vector{Int}}()
    function rec_tgt(k)
        if k > d
            fulldim(f, n, lk_level(n)) && push!(seen, copy(f))
            return
        end
        for j in 1:n
            j == rows[k] && continue
            tgt[k] = j
            f[rows[k]] = col_of(n, rows[k], j)
            rec_tgt(k + 1)
        end
        f[rows[k]] = rows[k]
    end
    function rec_rows(t, start)
        t > d && (rec_tgt(1); return)
        for r in start:(n - (d - t))
            rows[t] = r
            rec_rows(t + 1, r + 1)
        end
    end
    if d == 0
        fulldim(f, n, lk_level(n)) && push!(seen, copy(f))
        return length(seen)
    end
    rec_rows(1, 1)
    return length(seen)
end

function main()
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    lk_level(m) = [lk[epf(e)] for e in le(m)]
    dmax = min(4, NMAX - 2)
    println("seed $SEED, d = 0..$dmax")
    print("      n :")
    for n in 3:NMAX; print(rpad(n, 8)); end
    println()
    vals = Dict{Tuple{Int,Int},Int}()
    for d in 0:dmax
        print("  d = $d :")
        for n in 3:NMAX
            v = count_pres(n, d, lk_level)
            vals[(n, d)] = v
            print(rpad(v, 8))
            flush(stdout)
        end
        println()
    end
    println()
    println("checks:")
    println("   pres(n,0) == 1        : ", all(vals[(n, 0)] == 1 for n in 3:NMAX))
    println("   pres(n,1) == n        : ", all(vals[(n, 1)] == n for n in 3:NMAX))
    println("   pres(n,2) == n(n+1)/2 : ",
            all(vals[(n, 2)] == div(n * (n + 1), 2) for n in 3:NMAX))
    for n in 4:NMAX
        got = vals[(n, 3)]
        c1 = div((n - 1) * n * (n + 1) * (n + 2), 24)
        c2 = div(n * (n - 1) * (n + 4), 6)
        println("   n=$n pres(n,3)=$got   (n-1)n(n+1)(n+2)/24=$c1   n(n-1)(n+4)/6=$c2",
                "   [", got == c1 ? "notes ok" : "notes WRONG", " / ",
                got == c2 ? "candidate ok" : "candidate wrong", "]")
    end
    println("   (R3) d=2: pres(n,2)-pres(n-1,2)==pres(n,1): ",
            all(vals[(n, 2)] - vals[(n - 1, 2)] == vals[(n, 1)] for n in 4:NMAX))
    println("   (R3) d=3: pres(n,3)-pres(n-1,3)==pres(n,2): ",
            all(vals[(n, 3)] - vals[(n - 1, 3)] == vals[(n, 2)] for n in 4:NMAX),
            "   deltas: ", [vals[(n, 3)] - vals[(n - 1, 3)] for n in 4:NMAX],
            "  vs pres(n,2) = ", [vals[(n, 2)] for n in 4:NMAX])
end
main()
