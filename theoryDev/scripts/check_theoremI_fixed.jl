# Independent, convention-fixed version of the falsified "Theorem I" test, written
# during an external check of the 2026-09-11 theory update.
#
# The session's theorem_I.jl / counterexample.jl / validate_D.jl encode their
# hard-coded example f = [1,5,10,7] with an n=3 column convention at level n=4 (there,
# cell 5 means D_12 while in build_D it means D_13). This script works purely in the
# convention of criterion.jl / extend_g (a level-m config has m cells; cell c > m is
# le(m)[c-m]), enumerates the present configurations, and asks the two questions the
# notes conflate:
#
#   (I-identity)  is shadow(g) itself in C_n for every present (n+1)-configuration?
#   (MCL)         is shadow(g) a monomer-replacement of some element of C_n?
#
# Run:  ./run_julia.sh check_theoremI_fixed.jl [NMAX]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 6
full_edges = [(i, j) for i in 1:NMAX for j in (i + 1):NMAX]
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
dimer_rows(f, n) = [i for i in 1:n if f[i] != i]
# the target of row i, or 0 for a monomer row; cell c of a level-m config is le(m)[c-m]
function target_of(x, i, m)
    x[i] == i && return 0
    e = le(m)[x[i]-m]
    return e[1] == i ? e[2] : e[1]
end
# shadow: level-(n+1) config -> level-n config, rows redirected to nu monomerised
function shadow_of(x, n)
    g = zeros(Int, n)
    for i in 1:n
        t = target_of(x, i, n + 1)
        g[i] = (t == 0 || t == n + 1) ? i : col_of(n, i, t)
    end
    return g
end
function monomer_closure(C, n)
    S = Set{Vector{Int}}()
    for h in C
        D = dimer_rows(h, n)
        for m in 0:(2^length(D)-1)
            g = copy(h)
            for (t, i) in enumerate(D)
                (m >> (t - 1)) & 1 == 1 && (g[i] = i)
            end
            push!(S, g)
        end
    end
    return S
end
function is_monomerisation_of(g, h, n)
    for i in 1:n
        g[i] == h[i] && continue
        (h[i] != i && g[i] == i) || return false
    end
    return true
end

function main()
    tot_ident_bad = 0; tot_mcl_bad = 0
    for seed in [11, 22, 33, 99, 7, 123]
        Random.seed!(seed)
        epf(e) = findfirst(x -> x == e, full_edges)
        lk = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
        lk_level(m) = [lk[epf(e)] for e in le(m)]
        for n in 3:min(NMAX - 1, 6)
            C = [f for f in all_configs(n) if fulldim(f, n, lk_level(n))]
            Cset = Set(C)
            S = monomer_closure(C, n)
            P = [f for f in all_configs(n + 1) if fulldim(f, n + 1, lk_level(n + 1))]
            shadows = Dict{Vector{Int},Vector{Vector{Int}}}()
            for f in P
                g = shadow_of(f, n)
                push!(get!(shadows, g, Vector{Vector{Int}}()), f)
            end
            ident_bad = [(g, fs) for (g, fs) in shadows if !(g in Cset)]
            mcl_bad = [(g, fs) for (g, fs) in shadows if !(g in S)]
            tot_ident_bad += length(ident_bad); tot_mcl_bad += length(mcl_bad)
            println("seed $seed  n=$n -> $(n+1):  present = ", length(P),
                    "  |C_n| = ", length(C), "  distinct shadows = ", length(shadows),
                    "  shadows NOT in C_n = ", length(ident_bad),
                    "  shadows NOT in monomer-closure = ", length(mcl_bad))
            for (g, fs) in ident_bad
                owners = [h for h in C if is_monomerisation_of(g, h, n)]
                println("      g = $g  witnesses = $(fs[1:min(2, length(fs))])",
                        "  monomerisation of C_n elements: ", owners,
                        "   g in closure: ", g in S)
            end
            for (g, fs) in mcl_bad
                println("      MCL FAILS: g = $g  witnesses = $(fs[1:min(2, length(fs))])")
            end
            flush(stdout)
        end
    end
    println()
    println("(I-identity) verdict over 6 seeds: ",
            tot_ident_bad == 0 ? "HOLDS (0 shadows outside C_n)" :
            "FAILS ($tot_ident_bad shadow(s) outside C_n)")
    println("(MCL)        verdict over 6 seeds: ",
            tot_mcl_bad == 0 ? "HOLDS (0 shadows outside the monomer-closure)" :
            "FAILS ($tot_mcl_bad shadow(s) outside the closure)")
end
main()
