using BindingAndCatalysis, Graphs, Polyhedra, JuMP, Clarabel, Random, Printf, Serialization
import CDDLib
struct PathLP; A::Matrix{Float64}; b0::Vector{Float64}; B::Matrix{Float64}; nv::Int; k::Int; end
(counts, climbs, confirmed) = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_partA_results.jls")
println("confirmed profiles: ", length(confirmed))
for (i, (k, pats, c)) in enumerate(confirmed)
    println("  #", i, " n=", length(pats), " K=", round.(k; digits=3))
end
bestK, bestpats, _ = confirmed[argmax(length(x[2]) for x in confirmed)]
println("BEST K = ", round.(bestK; digits=4))
println("patterns = ", bestpats)

# witness totals per pattern at bestK (centered objective)
const MONO = [:A,:B,:C,:D,:E]; n = 5
pairs_all = [(i,j) for i in 1:n for j in i:n]; m = length(pairs_all)
x_sym = Symbol[Symbol(string(mn)) for mn in MONO]
for (i,j) in pairs_all; push!(x_sym, Symbol(string(MONO[i],MONO[j]))); end
q_sym = Symbol[Symbol("t",mn) for mn in MONO]
K_sym = Symbol[Symbol("K_",string(MONO[i],MONO[j])) for (i,j) in pairs_all]
N = zeros(Int, m, length(x_sym))
for (row,(i,j)) in enumerate(pairs_all)
    if i==j; N[row,i]=2; else; N[row,i]=1; N[row,j]=1; end
    N[row,n+row]=-1
end
model = Bnc(N=N, x_sym=x_sym, q_sym=q_sym, K_sym=K_sym)
find_all_regimes!(model)
for idx in 1:n_regimes(model); get_regime(model, idx; inv_info=true); end
bc_idx = locate_sym_x(model, :BC); tA_idx = locate_sym_qK(model, :tA)
library = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_bc_library300_reg.jls")

function encode_path_lp(model, path; tlo=-2.0, thi=2.0)
    k = length(path); nvars = (k-1)+4
    rowsA = Matrix{Float64}(undef,0,nvars); rowsB = Matrix{Float64}(undef,0,15); b0 = Float64[]
    for i in 1:(k-1)
        for v in (path[i], path[i+1])
            for hs in Polyhedra.halfspaces(Polyhedra.hrep(get_polyhedron(model, v)))
                a = hs.a; b = hs.β
                row = zeros(nvars); row[i] = a[1]
                for j in 1:4; row[(k-1)+j] = a[1+j]; end
                rowsA = vcat(rowsA, row'); rowsB = vcat(rowsB, (-a[6:20])'); push!(b0, b)
            end
        end
    end
    for i in 1:(k-2)
        row = zeros(nvars); row[i]=1.0; row[i+1]=-1.0
        rowsA = vcat(rowsA, row'); rowsB = vcat(rowsB, zeros(1,15)); push!(b0, -0.08)
    end
    for j in 1:4
        r1=zeros(nvars); r1[(k-1)+j]=1.0; rowsA=vcat(rowsA, r1'); rowsB=vcat(rowsB, zeros(1,15)); push!(b0, thi)
        r2=zeros(nvars); r2[(k-1)+j]=-1.0; rowsA=vcat(rowsA, r2'); rowsB=vcat(rowsB, zeros(1,15)); push!(b0, -tlo)
    end
    return PathLP(rowsA, b0, rowsB, nvars, k)
end
lib_lps = Dict{Tuple,Vector{PathLP}}()
for pat in [(-1,), (1,-1), (1,-1,1,-1), (-1,1,-1)]
    lib_lps[pat] = [encode_path_lp(model, p) for p in library[pat]]
end
function witness_lp(p::PathLP, logK)
    km = JuMP.Model(Clarabel.Optimizer); JuMP.set_silent(km)
    nv = p.nv
    JuMP.@variable(km, x[1:nv]); JuMP.@variable(km, s >= 0)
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
println("\nwitness totals (log10, box [-2,2]) at BEST K:")
witnesses = Dict{Tuple,Vector{Float64}}()
for pat in [(-1,), (1,-1), (1,-1,1,-1), (-1,1,-1)]
    found = nothing
    for p in lib_lps[pat]
        x = witness_lp(p, bestK)
        if x !== nothing
            t = x[(p.k-1)+1:(p.k-1)+4]
            # require crossings well-separated and within a moderate window
            cs = x[1:p.k-1]
            if all(diff(cs) .> 0.02) && minimum(cs) > -8 && maximum(cs) < 8
                witnesses[pat] = t
                println(pat, " : tB,tC,tD,tE = ", round.(t; digits=3),
                        "  crossings = ", round.(cs; digits=2))
                break
            end
        end
    end
end
serialize(joinpath(@__DIR__, "cdn5_final_best.jls"), (bestK, bestpats, witnesses))
println("saved cdn5_final_best.jls")

# numeric verification with wide sweep
function slope_bc(model, v)
    H = get_H(model, v); H === nothing && return 0.0
    ord = Float64(H[bc_idx, tA_idx])
    return isnan(ord) ? 0.0 : (abs(ord) < 1e-6 ? 0.0 : (ord > 0 ? ord : ord))
end
function pattern_of(model, rgms)
    seq = Int[rgms[1]]
    for r in rgms[2:end]; r != seq[end] && push!(seq, r); end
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
println("\nnumeric verification:")
for pat in [(-1,), (1,-1), (1,-1,1,-1), (-1,1,-1)]
    w = get(witnesses, pat, nothing)
    w === nothing && (println(pat, " : no good witness"); continue)
    logqK = vcat(0.0, w, bestK)
    start_logqK = copy(logqK); end_logqK = copy(logqK)
    start_logqK[1] = -8.0; end_logqK[1] = 8.0
    traj = try
        x_traj_with_qK_change(model, start_logqK, end_logqK;
            input_logspace=true, output_logspace=true, npoints=600, ensure_manifold=true)
    catch
        println(pat, " : trajectory failed"); continue
    end
    rgms = Int[]
    ok = true
    for x in traj[2]
        try
            push!(rgms, assign_regime_x(model, x; input_logspace=true, asymptotic_only=false, return_idx=true))
        catch
            ok = false; break
        end
    end
    obs = ok ? pattern_of(model, rgms) : nothing
    println(pat, " : numeric = ", obs, "  (expected ", pat, ")")
end
