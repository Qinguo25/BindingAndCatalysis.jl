using BindingAndCatalysis, Graphs, Polyhedra, JuMP, Clarabel, Random, Printf, Serialization
import CDDLib

const RO_INF = typemax(Int) - 1
const RO_NINF = typemax(Int) - 2
const RO_NAN = typemax(Int) - 3

struct PathLP
    A::Matrix{Float64}
    b0::Vector{Float64}
    B::Matrix{Float64}
    nv::Int
    k::Int
end

const MONO = [:A, :B, :C, :D, :E]
n = 5
pairs_all = [(i, j) for i in 1:n for j in i:n]
m = length(pairs_all)
x_sym = Symbol[Symbol(string(mn)) for mn in MONO]
for (i, j) in pairs_all
    push!(x_sym, Symbol(string(MONO[i], MONO[j])))
end
q_sym = Symbol[Symbol("t", mn) for mn in MONO]
K_sym = Symbol[Symbol("K_", string(MONO[i], MONO[j])) for (i, j) in pairs_all]
N = zeros(Int, m, length(x_sym))
for (row, (i, j)) in enumerate(pairs_all)
    if i == j
        N[row, i] = 2
    else
        N[row, i] = 1
        N[row, j] = 1
    end
    N[row, n + row] = -1
end
model = Bnc(N = N, x_sym = x_sym, q_sym = q_sym, K_sym = K_sym)
find_all_regimes!(model)
for idx in 1:n_regimes(model)
    get_regime(model, idx; inv_info = true)
end
g = get_SISO_graph(model, :tA)
sources, sinks = get_sources_sinks(model, g)
tA_idx = locate_sym_qK(model, :tA)
bc_idx = locate_sym_x(model, :BC)

active = BindingAndCatalysis._reachable_from_sources(g, sources) .&
         BindingAndCatalysis._can_reach_sinks(g, sinks)
is_sink = falses(Graphs.nv(g))
for t in sinks
    is_sink[t] = true
end
topo = topological_sort_by_dfs(g)

function ro_code(model, v, out_idx, tA_idx)
    if !is_singular(model, v)
        return round(Int, 1000 * Float64(get_H(model, v)[out_idx, tA_idx]))
    end
    ord = Float64(get_H(model, v)[out_idx, tA_idx])
    return abs(ord) < 1e-6 ? RO_NAN : (ord > 0 ? RO_INF : RO_NINF)
end
function dedup_prepend(r, state)
    D, h = state
    if r == RO_NAN
        return (D, 1)
    end
    if isempty(D)
        return ((r,), 0)
    end
    if r == D[1]
        return (D, 0)
    end
    return h == 1 ? ((r, RO_NAN, D...), 0) : ((r, D...), 0)
end

ro = Vector{Int}(undef, Graphs.nv(g))
for v in Graphs.vertices(g)
    active[v] || continue
    ro[v] = ro_code(model, v, bc_idx, tA_idx)
end
profs = Vector{Dict{Tuple{Tuple{Vararg{Int}},Int},Tuple{UInt64,Vector{Int}}}}(undef, Graphs.nv(g))
for v in Iterators.reverse(topo)
    active[v] || continue
    if is_sink[v]
        state = ro[v] == RO_NAN ? ((), 1) : ((ro[v],), 0)
        profs[v] = Dict(state => (UInt64(1), [v]))
    else
        d = Dict{Tuple{Tuple{Vararg{Int}},Int},Tuple{UInt64,Vector{Int}}}()
        for nb in outneighbors(g, v)
            active[nb] || continue
            for (state, (c, ex)) in profs[nb]
                p = dedup_prepend(ro[v], state)
                entry = get(d, p, nothing)
                if entry === nothing
                    d[p] = (c, [v; ex])
                else
                    d[p] = (entry[1] + c, entry[2])
                end
            end
        end
        profs[v] = d
    end
end
total = Dict{Tuple{Vararg{Int}},Tuple{UInt64,Vector{Int}}}()
for s in sources
    active[s] || continue
    for ((D, h), (c, ex)) in profs[s]
        entry = get(total, D, nothing)
        if entry === nothing
            total[D] = (c, ex)
        else
            total[D] = (entry[1] + c, entry[2])
        end
    end
end

function sg(x)
    x == RO_INF && return 1
    x == RO_NINF && return -1
    x == RO_NAN && return 0
    return x > 0 ? 1 : (x < 0 ? -1 : 0)
end
function pattern(D)
    s = [sg(x) for x in D if sg(x) != 0]
    isempty(s) && return (0,)
    return tuple([s[1]; s[2:end][s[2:end] .!= s[1:end-1]]]...)
end

function build_prism_cache(model, tA_idx)
    cache = Dict{Tuple{Int,Int},Polyhedron}()
    lck = ReentrantLock()
    function get_prism(a, b)
        key = a <= b ? (a, b) : (b, a)
        got = Base.lock(lck) do
            get(cache, key, nothing)
        end
        got === nothing || return got
        prism = BindingAndCatalysis._get_interface_prism(model, key[1], key[2], tA_idx)
        prism = BindingAndCatalysis._clean_polyhedron!(prism)
        Base.lock(lck) do
            cache[key] = prism
        end
        return prism
    end
    return get_prism
end
function path_polyhedron(get_prism, path)
    length(path) <= 1 && return nothing
    acc = get_prism(path[1], path[2])
    isempty(acc) && return nothing
    for i in 2:(length(path)-1)
        p = get_prism(path[i], path[i+1])
        isempty(p) && return nothing
        acc = intersect(acc, p)
        BindingAndCatalysis._clean_polyhedron!(acc)
        isempty(acc) && return nothing
    end
    return acc
end
function minimal_inequalities(poly)
    BindingAndCatalysis._clean_polyhedron!(poly)
    hr = Polyhedra.hrep(poly)
    out = Tuple{Vector{Float64},Float64}[]
    for hs in Polyhedra.halfspaces(hr)
        push!(out, (collect(hs.a), hs.β))
    end
    return out
end
function chebyshev_center(ineqs; d = 19, box = 5.0)
    km = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(km)
    JuMP.@variable(km, x[1:d])
    JuMP.@variable(km, r >= 0)
    JuMP.@objective(km, Max, r)
    for (a, b) in ineqs
        na = sqrt(sum(a[j]^2 for j in 1:d))
        JuMP.@constraint(km, sum(a[j] * x[j] for j in 1:d) + r * na <= b)
    end
    for j in 1:d
        JuMP.@constraint(km, x[j] <= box)
        JuMP.@constraint(km, x[j] >= -box)
    end
    optimize!(km)
    st = JuMP.termination_status(km)
    if st == MOI.OPTIMAL || st == MOI.ALMOST_OPTIMAL
        return collect(JuMP.value.(x)), JuMP.value(r)
    end
    return nothing, 0.0
end
function regime_tA_interval(model, v, p; tol = 1e-7)
    poly = get_polyhedron(model, v)
    hr = Polyhedra.hrep(poly)
    lo = -Inf
    hi = Inf
    for hs in Polyhedra.halfspaces(hr)
        a = hs.a
        b = hs.β
        c = sum(a[j] * p[j-1] for j in 2:length(a))
        if abs(a[1]) < tol
            c > b + tol && return (-Inf, Inf, false)
            continue
        end
        bound = (b - c) / a[1]
        if a[1] > 0
            hi = min(hi, bound)
        else
            lo = max(lo, bound)
        end
    end
    return (lo, hi, lo <= hi + tol)
end
function chain_ok(model, path, p; tol = 1e-7)
    k = length(path)
    c = -Inf
    for i in 1:(k-1)
        lo1, hi1, ok1 = regime_tA_interval(model, path[i], p)
        lo2, hi2, ok2 = regime_tA_interval(model, path[i+1], p)
        (ok1 && ok2) || return false
        loI = max(lo1, lo2)
        hiI = min(hi1, hi2)
        c = max(c, loI)
        c > hiI + tol && return false
    end
    return true
end

get_prism = build_prism_cache(model, tA_idx)

const PATTERNS = [(-1,), (1, -1), (1, -1, 1, -1), (-1, 1, -1)]
by_pat = Dict{Tuple,Tuple{Vector{Tuple{Vararg{Int}}},Vector{Vector{Int}}}}()
for (D, (c, ex)) in total
    pat = pattern(D)
    if haskey(by_pat, pat)
        pv, xv = by_pat[pat]
        push!(pv, D)
        push!(xv, ex)
    else
        by_pat[pat] = ([D], [ex])
    end
end

# ---- library: regular-only, orderable paths ----
const N_LIB = 300
Random.seed!(7)
library = Dict{Tuple,Vector{Vector{Int}}}()
for pat in PATTERNS
    profl, pathl = by_pat[pat]
    idxs = collect(1:length(pathl))
    shuffle!(idxs)
    keep = Vector{Int}[]
    tried = 0
    for i in idxs
        length(keep) >= N_LIB && break
        tried >= 30000 && break
        p = pathl[i]
        all(v -> !is_singular(model, v), p) || continue
        poly = path_polyhedron(get_prism, p)
        poly === nothing && continue
        tried += 1
        ineqs = minimal_inequalities(poly)
        center19, r19 = chebyshev_center(ineqs; d = 19)
        center19 === nothing && continue
        chain_ok(model, p, center19) || continue
        push!(keep, p)
    end
    library[pat] = keep
    println(pat, ": ", length(keep), " regular orderable paths (tried ", tried, ")")
    flush(stdout)
end
serialize(joinpath(@__DIR__, "cdn5_bc_library300_reg.jls"), library)

# ---- K-projections (necessary condition) ----
function project_to_K(poly)
    p = poly
    for dim in [4, 3, 2, 1]
        p = eliminate(p, dim)
        BindingAndCatalysis._clean_polyhedron!(p)
        isempty(p) && return p
    end
    return p
end
function k_halfspaces(poly)
    BindingAndCatalysis._clean_polyhedron!(poly)
    hr = Polyhedra.hrep(poly)
    return [(collect(hs.a), hs.β) for hs in Polyhedra.halfspaces(hr)]
end
kproj = Dict{Tuple,Vector{Vector{Tuple{Vector{Float64},Float64}}}}()
t0 = time_ns()
for pat in PATTERNS
    projs = Vector{Vector{Tuple{Vector{Float64},Float64}}}()
    for path in library[pat]
        poly = path_polyhedron(get_prism, path)
        if poly === nothing
            push!(projs, Tuple{Vector{Float64},Float64}[])
            continue
        end
        kp = project_to_K(poly)
        push!(projs, isempty(kp) ? Tuple{Vector{Float64},Float64}[] : k_halfspaces(kp))
    end
    kproj[pat] = projs
    println("projections ", pat, " done (", round((time_ns() - t0) / 1e9; digits = 1), " s)")
    flush(stdout)
end
serialize(joinpath(@__DIR__, "cdn5_bc_kproj300_reg.jls"), kproj)

# ---- encode exact ordering LPs ----
function encode_path_lp(model, path; tlo = -2.0, thi = 2.0)
    k = length(path)
    nvars = (k - 1) + 4
    rowsA = Matrix{Float64}(undef, 0, nvars)
    rowsB = Matrix{Float64}(undef, 0, 15)
    b0 = Float64[]
    for i in 1:(k-1)
        for v in (path[i], path[i+1])
            hr = Polyhedra.hrep(get_polyhedron(model, v))
            for hs in Polyhedra.halfspaces(hr)
                a = hs.a
                b = hs.β
                row = zeros(nvars)
                row[i] = a[1]
                for j in 1:4
                    row[(k-1)+j] = a[1+j]
                end
                rowsA = vcat(rowsA, row')
                rowsB = vcat(rowsB, (-a[6:20])')
                push!(b0, b)
            end
        end
    end
    for i in 1:(k-2)
        row = zeros(nvars)
        row[i] = 1.0
        row[i+1] = -1.0
        rowsA = vcat(rowsA, row')
        rowsB = vcat(rowsB, zeros(1, 15))
        push!(b0, 0.0)
    end
    for j in 1:4
        row = zeros(nvars); row[(k-1)+j] = 1.0
        rowsA = vcat(rowsA, row'); rowsB = vcat(rowsB, zeros(1, 15)); push!(b0, thi)
        row = zeros(nvars); row[(k-1)+j] = -1.0
        rowsA = vcat(rowsA, row'); rowsB = vcat(rowsB, zeros(1, 15)); push!(b0, -tlo)
    end
    return PathLP(rowsA, b0, rowsB, nvars, k)
end
lib_lps = Dict{Tuple,Vector{PathLP}}()
for pat in PATTERNS
    lib_lps[pat] = [encode_path_lp(model, p) for p in library[pat]]
end

function feasible_lp(p::PathLP, logK)
    km = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(km)
    nv = p.nv
    JuMP.@variable(km, x[1:nv])
    JuMP.@variable(km, s >= 0)
    JuMP.@objective(km, Max, s)
    rhs = p.b0 + p.B * logK
    JuMP.@constraint(km, p.A * x .+ s .<= rhs)
    optimize!(km)
    st = JuMP.termination_status(km)
    if st == MOI.OPTIMAL || st == MOI.ALMOST_OPTIMAL
        return true, collect(JuMP.value.(x))
    elseif st == MOI.INFEASIBLE || st == MOI.INFEASIBILITY_CERTIFICATE
        return false, nothing
    end
    return true, collect(JuMP.value.(x))
end
function exact_patterns(logK)
    realized = Tuple[]
    for pat in PATTERNS
        for p in lib_lps[pat]
            ok, _ = feasible_lp(p, logK)
            if ok
                push!(realized, pat)
                break
            end
        end
    end
    return realized
end

function in_projection(logK, ineqs; tol = 1e-5)
    for (a, b) in ineqs
        v = 0.0
        @inbounds for j in 1:15
            v += a[j] * logK[j]
        end
        v > b + tol && return false
    end
    return true
end
function necessary_patterns(logK)
    realized = Tuple[]
    for pat in PATTERNS
        hit = false
        for p in kproj[pat]
            if !isempty(p) && in_projection(logK, p)
                hit = true
                break
            end
        end
        hit && push!(realized, pat)
    end
    return realized
end

# ---- screen ----
const KLO = -3.0
const KHI = 2.0
const N_SAMPLES = 500_000
counts = zeros(Int, 5)
best = Vector{Tuple{Int,Vector{Float64},Vector{Tuple}}}()
lck = ReentrantLock()
t_start = time_ns()
Threads.@threads for i in 1:N_SAMPLES
    rng = MersenneTwister(555000 + i)
    logK = KLO .+ (KHI - KLO) .* rand(rng, 15)
    realized = necessary_patterns(logK)
    c = length(realized)
    Base.lock(lck) do
        counts[c+1] += 1
        if c >= 2 && length(best) < 1000
            push!(best, (c, logK, realized))
        elseif c >= 2
            mi = argmin(x -> x[1], best)
            if best[mi][1] < c
                best[mi] = (c, logK, realized)
            end
        end
    end
    if i % 100000 == 0
        Base.lock(lck) do
            println("screen ", i, "/", N_SAMPLES, " counts(0..4) = ", counts,
                    " elapsed ", round((time_ns() - t_start) / 1e9; digits = 1), " s")
            flush(stdout)
        end
    end
end
println("screen done. necessary counts(0..4) = ", counts)

# ---- hill climbing ----
function hillclimb(seedK; steps = 400, sigma = 0.3)
    cur = copy(seedK)
    cur_count = length(necessary_patterns(cur))
    for stp in 1:steps
        cand = min.(max.(cur .+ sigma .* randn(MersenneTwister(888000 + stp * 13), 15), KLO), KHI)
        c = length(necessary_patterns(cand))
        if c >= cur_count
            cur = cand
            cur_count = c
        end
    end
    return cur, cur_count
end
sort!(best; by = x -> -x[1])
seeds = [b[2] for b in best[1:min(60, length(best))]]
climbs = Vector{Tuple{Vector{Float64},Int}}()
for (si, s) in enumerate(seeds)
    cK, cc = hillclimb(s)
    push!(climbs, (cK, cc))
    println("climb ", si, ": final necessary count = ", cc)
    flush(stdout)
end
sort!(climbs; by = x -> -x[2])
serialize(joinpath(@__DIR__, "cdn5_partA_climbs.jls"), (counts, climbs))
println("screen + climbs saved; counts(0..4) = ", counts)

# ---- exact confirm ----
function confirm_stage(climbs, best)
    confirmed = Vector{Tuple{Vector{Float64},Vector{Tuple},Int}}()
    checked = 0
    for (k, c) in climbs
        exact = exact_patterns(k)
        checked += 1
        println("confirm: necessary=", c, " exact=", length(exact), " ", exact)
        flush(stdout)
        length(exact) >= 3 && push!(confirmed, (k, exact, c))
        (length(confirmed) >= 25 || checked >= 60) && break
    end
    return confirmed
end
confirmed = confirm_stage(climbs, best)
serialize(joinpath(@__DIR__, "cdn5_partA_results.jls"), (counts, climbs, confirmed))
if !isempty(confirmed)
    sort!(confirmed; by = x -> -length(x[2]))
    println("BEST: K = ", round.(confirmed[1][1]; digits = 3))
    println("patterns = ", confirmed[1][2])
end
