using BindingAndCatalysis, Graphs, Polyhedra, JuMP, Clarabel, Random, Printf, Serialization
import CDDLib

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
bc_idx = locate_sym_x(model, :BC)
tA_idx = locate_sym_qK(model, :tA)
library = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_bc_library300_reg.jls")
kproj = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_bc_kproj300_reg.jls")
function in_proj(logK, ineqs; tol = 1e-5)
    for (a, b) in ineqs
        v = 0.0
        @inbounds for j in 1:15
            v += a[j] * logK[j]
        end
        v > b + tol && return false
    end
    return true
end
function paths_in_proj(pat, logK)
    out = Int[]
    for (i, p) in enumerate(kproj[pat])
        if !isempty(p) && in_proj(logK, p)
            push!(out, i)
        end
    end
    return out
end

function encode_path_lp(model, path; tlo = -2.0, thi = 2.0)
    k = length(path)
    nvars = (k - 1) + 4
    rowsA = Matrix{Float64}(undef, 0, nvars)
    rowsB = Matrix{Float64}(undef, 0, 15)
    b0 = Float64[]
    for i in 1:(k-1)
        for v in (path[i], path[i+1])
            for hs in Polyhedra.halfspaces(Polyhedra.hrep(get_polyhedron(model, v)))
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
const PATTERNS = [(-1,), (1, -1), (1, -1, 1, -1), (-1, 1, -1)]
lib_lps = Dict{Tuple,Vector{PathLP}}()
for pat in PATTERNS
    lib_lps[pat] = [encode_path_lp(model, p) for p in library[pat]]
end

function lp_witness(p::PathLP, logK)
    km = JuMP.Model(Clarabel.Optimizer)
    JuMP.set_silent(km)
    nv = p.nv
    JuMP.@variable(km, x[1:nv])
    JuMP.@variable(km, s >= 0)
    JuMP.@objective(km, Min, sum(x[(p.k-1)+j]^2 for j in 1:4) - 10*s)
    rhs = p.b0 + p.B * logK
    JuMP.@constraint(km, p.A * x .+ s .<= rhs)
    optimize!(km)
    st = JuMP.termination_status(km)
    if st == MOI.OPTIMAL || st == MOI.ALMOST_OPTIMAL
        return collect(JuMP.value.(x))
    end
    return nothing
end

function lp_feasible(p::PathLP, logK, totals)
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
    return (st == MOI.OPTIMAL || st == MOI.ALMOST_OPTIMAL)
end

function pat_lp_feasible(pat, logK, totals)
    for p in lib_lps[pat]
        lp_feasible(p, logK, totals) && return true
    end
    return false
end

function slope_bc(model, v)
    H = get_H(model, v)
    H === nothing && return 0.0
    ord = Float64(H[bc_idx, tA_idx])
    return isnan(ord) ? 0.0 : (abs(ord) < 1e-6 ? 0.0 : ord)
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

function numeric_pattern(logK; loglo = -8.0, loghi = 8.0)
    start_logqK = copy(logK)
    end_logqK = copy(logK)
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

PROFILES = [
    ([-0.086, 1.169, 1.807, -0.414, 1.82, -0.165, 2.0, 0.06, -2.469, 1.876, -1.083, -2.848, 0.831, -2.663, 1.118], "P1"),
    ([0.058, 0.954, 0.34, -0.586, 0.861, 0.653, -0.652, -0.056, -2.027, -1.478, -1.72, -2.74, 0.041, -2.603, 1.391], "P2"),
    ([1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078], "P3"),
    ([-0.192, 0.303, -0.438, -0.752, -0.116, -0.419, -0.911, 2.0, -2.086, -0.352, -1.627, -3.0, 2.0, -2.956, -0.687], "P4"),
    ([0.709, 0.678, 1.197, -0.302, 1.603, -0.927, 0.306, 1.207, -2.646, -0.07, -1.06, -2.848, 1.558, -2.892, -0.256], "P5"),
    ([0.177, 0.426, 1.217, -0.354, 0.721, -0.637, -0.613, 1.276, -2.565, -0.665, -0.897, -2.624, 0.979, -2.673, -1.194], "P6"),
    ([1.128, 1.423, 2.0, -0.411, 2.0, -0.177, 0.216, -0.453, -1.99, -0.517, -1.341, -2.423, 1.23, -2.484, -0.085], "P7"),
    ([0.059, 1.633, -0.587, -1.094, -0.229, -0.444, 1.744, 1.66, 0.149, 1.299, -1.241, -2.268, 1.136, -2.125, 1.073], "P8"),
]

results = Dict{String,Any}()
results_lock = ReentrantLock()
Threads.@threads for (kvec, name) in PROFILES
    logK = Float64.(kvec)
    realized = Dict{Tuple,Bool}()
    witness_pts = Dict{Tuple,Vector{Float64}}()
    for pat in PATTERNS
        got = false
        wfound = nothing
        rng = MersenneTwister(hash((name, pat)) % 100000)
        candidates = Vector{Float64}[]
        for pi in 1:length(lib_lps[pat])
            p = lib_lps[pat][pi]
            x = lp_witness(p, logK)
            x === nothing && continue
            t = x[(p.k-1)+1:(p.k-1)+4]
            push!(candidates, t)
            for tr in 1:5
                pt = t .+ (rand(rng, 4) .- 0.5) .* 0.6
                pt = min.(max.(pt, -1.98), 1.98)
                push!(candidates, pt)
            end
            length(candidates) >= 40 && break
        end
        for t in candidates
            obs = numeric_pattern(vcat(0.0, t, logK))
            obs === nothing && continue
            if obs == pat
                got = true
                wfound = t
                break
            end
        end
        realized[pat] = got
        if got
            witness_pts[pat] = wfound
        end
        println(name, " pattern ", pat, " : realized=", got, "  (candidates=", length(candidates), ")")
        flush(stdout)
    end
    n_real = count(values(realized))
    Base.lock(results_lock) do
        results[name] = (logK, realized, witness_pts)
    end
    println("==> ", name, " numerically realizes ", n_real, "/4 patterns")
    flush(stdout)
    n_real == 4 && Base.lock(results_lock) do
        serialize(joinpath(@__DIR__, "cdn5_numeric_confirm.jls"), results)
    end
end
serialize(joinpath(@__DIR__, "cdn5_numeric_confirm.jls"), results)
println("ALL DONE")