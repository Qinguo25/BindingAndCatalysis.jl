# Independent reconciliation script (added during an external check of the
# 2026-09-11 theory update).
#
# Two questions the notes answer inconsistently:
#   (Q1) notes/recurrence_v2.md section 4 exhibits f = [1,5,10,7] (n = 4) with
#        shadow g = [1,4,3] and says g is a thin n-cell absent from C_3, NOT a
#        monomer-replacement of any element of C_3.
#   (Q2) section 5.6 / 5.7 and monomer_seeds.jl say the monomer-closure of C_n
#        misses no true shadow (0 misses, several seeds) -- i.e. (MCL)/SEED-monomer.
# Both cannot hold at once. This script decides it by direct computation, and also
# reports whether any present level-4 config at this seed has a shadow outside the
# monomer-closure of C_3.
#
# Column convention: a level-m config is a vector of m cells; cell c > m denotes the
# dimer le(m)[c - m] with le(m) = [(i,j) : i<j <= m]. (This is what build_D and
# extend_g in the scripts mean, and the two disagree with the literal reading of
# section 4 of the notes: there, "column 5 of an n=4 config" is called D_12, whereas
# in the code D_12 at n = 4 is column 5 only if the edge list is the n=3 one.)
#
# Run:  ./run_julia.sh check_shadow_inconsistency.jl [seed]

include("criterion.jl")
using LinearAlgebra, StatsBase, Random

NMAX = 6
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
# does g arise from h by monomerising a subset of h's dimer rows?
function is_monomerisation_of(g, h, n)
    for i in 1:n
        g[i] == h[i] && continue
        (h[i] != i && g[i] == i) || return false
    end
    return true
end
# level-m config -> level-(m-1) shadow, code convention
function shadow_of_row(x, m, n)
    lev = le(m)
    g = zeros(Int, n)
    for i in 1:n
        c = x[i]
        if c == i
            g[i] = i
        else
            e = lev[c - m]
            p = e[1] == i ? e[2] : e[1]
            g[i] = p == m ? i : col_of(n, i, p)
        end
    end
    return g
end
function describe(name, cfg, n, lk_level)
    we = maximum(cycle_analysis(build_D(cfg, n, lk_level(n)), n); init = -Inf)
    println(rpad(name, 22), cfg, "   n=", n,
            "   full-dim = ", fulldim(cfg, n, lk_level(n)),
            "   max cycle weight = ", round(we, digits = 4))
end

function main()
    SEED = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 11
    Random.seed!(SEED)
    epf(e) = findfirst(x -> x == e, full_edges)
    lk_full = Float64.([(k - 1) + rand() for k in 1:length(full_edges)])
    Lf(a, b) = lk_full[epf((min(a, b), max(a, b)))]
    lk_level(m) = [lk_full[epf(e)] for e in le(m)]
    println("seed ", SEED, ":  L12=", round(Lf(1, 2), digits = 4),
            "  L13=", round(Lf(1, 3), digits = 4),
            "  L23=", round(Lf(2, 3), digits = 4))

    # ---- the documented example, under the notes' own reading -------------
    # notes say: f = [1,5,10,7] at n=4, with row 2 = D_12, row 3 = D_13, row 4 = D_23,
    # i.e. the n=3 edge list le(3) = [(1,2),(1,3),(2,3)] gives columns 4,5,6.
    # Under that reading the *code*-convention equivalent at n = 4 is
    #   row 2 -> col_of(4,1,2) = 5, row 3 -> col_of(4,1,3) = 6, row 4 -> col_of(4,2,3) = 9
    f_doc = [1, col_of(4, 1, 2), col_of(4, 1, 3), col_of(4, 2, 3)]
    println("\n-- documented example, translated to code columns --")
    println("notes' f = [1,5,10,7]  ==  code f = ", f_doc)
    describe("f", f_doc, 4, lk_level)
    g_doc = shadow_of_row(f_doc, 4, 3)
    println("its shadow = ", g_doc, "   (notes claim [1,4,3])")

    C3 = [h for h in all_configs(3) if fulldim(h, 3, lk_level(3))]
    S3 = monomer_closure(C3, 3)
    describe("g = [1,4,3]", [1, 4, 3], 3, lk_level)
    println("|C_3| = ", length(C3), "   |monomer-closure(C_3)| = ", length(S3))
    println("g in C_3: ", [1, 4, 3] in C3,
            "   g in monomer-closure(C_3): ", [1, 4, 3] in S3)
    println("h in C_3 that g is a monomerisation of: ",
            [h for h in C3 if is_monomerisation_of([1, 4, 3], h, 3)])

    # ---- the code-convention reading of the same literal vector ----------
    println("\n-- the literal vector [1,5,10,7] read in code columns (n = 4) --")
    f_lit = [1, 5, 10, 7]
    describe("f", f_lit, 4, lk_level)
    println("its shadow = ", shadow_of_row(f_lit, 4, 3))

    # ---- the ground truth at this seed -----------------------------------
    println("\n-- ground truth, seed ", SEED, " --")
    truth4 = [x for x in all_configs(4) if fulldim(x, 4, lk_level(4))]
    true_shadows = Set(shadow_of_row(x, 4, 3) for x in truth4)
    miss = sort(collect(setdiff(true_shadows, S3)))
    println("|present at n=4| = ", length(truth4),
            "   distinct shadows = ", length(true_shadows),
            "   |C_3| = ", length(C3))
    println("shadows NOT in monomer-closure(C_3): ", length(miss))
    for m in miss
        ws = [x for x in truth4 if shadow_of_row(x, 4, 3) == m]
        println("   missed shadow ", m, "   witnesses ", ws)
        for w in ws
            println("        witness max cycle weight = ",
                    round(maximum(cycle_analysis(build_D(w, 4, lk_level(4)), 4); init = -Inf),
                          digits = 4))
        end
    end
end
main()
