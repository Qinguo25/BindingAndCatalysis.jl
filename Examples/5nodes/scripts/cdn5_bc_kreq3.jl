using BindingAndCatalysis, Graphs, Polyhedra, JuMP, Clarabel, Random, Printf
import CDDLib

const RO_INF = typemax(Int) - 1
const RO_NINF = typemax(Int) - 2
const RO_NAN = typemax(Int) - 3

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

K_NAMES = [K_sym[i] for i in 1:m]
FULL_NAMES = [q_sym[i] for i in 2:n] ∪ K_NAMES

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

Random.seed!(7)
results = Dict{Tuple,Vector{Tuple{Vector{Int},Vector{Float64},Float64,Polyhedron}}}()
for pat in PATTERNS
    profl, pathl = by_pat[pat]
    idxs = collect(1:length(pathl))
    shuffle!(idxs)
    keep = Tuple{Vector{Int},Vector{Float64},Float64,Polyhedron}[]
    tried = 0
    for i in idxs
        length(keep) >= 3 && break
        tried >= 60 && break
        p = pathl[i]
        poly = path_polyhedron(get_prism, p)
        poly === nothing && continue
        tried += 1
        ineqs = minimal_inequalities(poly)
        center19, r19 = chebyshev_center(ineqs; d = 19)
        center19 === nothing && continue
        chain_ok(model, p, center19) || continue
        push!(keep, (p, center19, r19, poly))
    end
    results[pat] = keep
    println(pat, ": ", length(keep), " orderable paths found (tried ", tried, ")")
end
flush(stdout)

# numeric verification (serialized via lock to avoid package thread races)
verify_lock = ReentrantLock()
function slope_bc(model, v)
    if !is_singular(model, v)
        return Float64(get_H(model, v)[bc_idx, tA_idx])
    end
    ord = Float64(get_H(model, v)[bc_idx, tA_idx])
    return abs(ord) < 1e-6 ? 0.0 : (ord > 0 ? Inf : -Inf)
end
function pattern_of(model, rgms)
    seq = Int[rgms[1]]
    for r in rgms[2:end]
        r != seq[end] && push!(seq, r)
    end
    signs = Int[]
    for v in seq
        s = slope_bc(model, v)
        sg = isnan(s) ? 0 : (abs(s) < 1e-4 ? 0 : (s > 0 ? 1 : -1))
        sg == 0 && continue
        isempty(signs) && push!(signs, sg)
        signs[end] == sg || push!(signs, sg)
    end
    return tuple(signs...)
end
function verify_point(logqK; loglo = -8.0, loghi = 8.0)
    return Base.lock(verify_lock) do
        start_logqK = copy(logqK)
        end_logqK = copy(logqK)
        start_logqK[1] = loglo
        end_logqK[1] = loghi
        traj = try
            x_traj_with_qK_change(model, start_logqK, end_logqK;
                input_logspace = true, output_logspace = true,
                npoints = 600, ensure_manifold = true)
        catch
            return nothing
        end
        rgms = Int[]
        for x in traj[2]
            try
                push!(rgms, assign_regime_x(model, x; input_logspace = true,
                                            asymptotic_only = false, return_idx = true))
            catch
                return nothing
            end
        end
        return pattern_of(model, rgms)
    end
end

function project_to_K(poly)
    p = poly
    for dim in [4, 3, 2, 1]
        p = eliminate(p, dim)
        BindingAndCatalysis._clean_polyhedron!(p)
        isempty(p) && return p
    end
    return p
end
function fmt_ineq(a, b; names = FULL_NAMES)
    terms = String[]
    for (i, c) in enumerate(a)
        abs(c) < 1e-9 && continue
        c = round(c; digits = 3)
        push!(terms, Printf.@sprintf("%+.3g·log(%s)", c, names[i]))
    end
    return join(terms, " ") * " ≤ " * Printf.@sprintf("%.3g", round(b; digits = 3))
end

open(joinpath(@__DIR__, "cdn5_bc_k_requirements2.md"), "w") do io
    println(io, "# BC (input tA): parameter requirements per inc/dec pattern (orderable paths)")
    println(io)
    for pat in PATTERNS
        println(io, "## Pattern ", pat)
        println(io)
        for (pi, (path, center19, r19, poly)) in enumerate(results[pat])
            ineqs = minimal_inequalities(poly)
            kproj = project_to_K(poly)
            println(io, "### path ", pi, " (", length(path), " regimes)")
            println(io, "perm sequence: ", join(["(" * join([string(x_sym[i]) for i in get_perm(model, v)], ",") * ")" for v in path], " -> "))
            println(io)
            println(io, "constraints in log(tB..tE, K) (", length(ineqs), "):")
            for (a, b) in ineqs
                println(io, "  ", fmt_ineq(a, b))
            end
            println(io)
            if !isempty(kproj)
                kineqs = minimal_inequalities(kproj)
                println(io, "K-only projection (", length(kineqs), " minimal constraints):")
                for (a, b) in kineqs
                    println(io, "  ", fmt_ineq(a, b; names = K_NAMES))
                end
                println(io)
            end
            logqK = vcat(0.0, center19)
            obs = verify_point(logqK)
            println(io, "realizing point log(tB..tE,K) = ", round.(center19; digits = 3), "  radius ", round(r19; digits = 3))
            println(io, "numeric verification pattern: ", obs, "  (expected ", pat, ")")
            println(io)
        end
    end
end
println("saved cdn5_bc_k_requirements2.md")
