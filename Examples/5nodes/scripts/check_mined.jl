using BindingAndCatalysis, Graphs, Polyhedra, JuMP, Clarabel, Random, Printf, Serialization
import CDDLib
struct PathLP; A::Matrix{Float64}; b0::Vector{Float64}; B::Matrix{Float64}; nv::Int; k::Int; end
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
        rowsA = vcat(rowsA, row'); rowsB = vcat(rowsB, zeros(1,15)); push!(b0, 0.0)
    end
    for j in 1:4
        r1=zeros(nvars); r1[(k-1)+j]=1.0; rowsA=vcat(rowsA, r1'); rowsB=vcat(rowsB, zeros(1,15)); push!(b0, thi)
        r2=zeros(nvars); r2[(k-1)+j]=-1.0; rowsA=vcat(rowsA, r2'); rowsB=vcat(rowsB, zeros(1,15)); push!(b0, -tlo)
    end
    return PathLP(rowsA, b0, rowsB, nvars, k)
end
const PATTERNS = [(-1,), (1,-1), (1,-1,1,-1), (-1,1,-1)]
lib_lps = Dict{Tuple,Vector{PathLP}}()
for pat in PATTERNS
    lib_lps[pat] = [encode_path_lp(model, p) for p in library[pat]]
end
function lp_witness(p::PathLP, logK)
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
function slope_bc(model, v)
    H = get_H(model, v); H === nothing && return 0.0
    ord = Float64(H[bc_idx, tA_idx])
    return isnan(ord) ? 0.0 : (abs(ord) < 1e-6 ? 0.0 : ord)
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
function numeric_pattern(logK; loglo = -8.0, loghi = 8.0)
    start_logqK = copy(logK); end_logqK = copy(logK)
    start_logqK[1] = loglo; end_logqK[1] = loghi
    traj = try
        x_traj_with_qK_change(model, start_logqK, end_logqK;
            input_logspace=true, output_logspace=true, npoints=600, ensure_manifold=true)
    catch
        return nothing
    end
    rgms = Int[]
    for x in traj[2]
        try
            push!(rgms, assign_regime_x(model, x; input_logspace=true, asymptotic_only=false, return_idx=true))
        catch
            return nothing
        end
    end
    return pattern_of(model, rgms)
end

# best P-series tuple: A:P6, B:P10, C:P11, D:P3, E:P9 ; medRD in PAIR order
medRD = [0.067, 0.068, 0.059, 0.413, 0.141, 0.07, 0.075, 0.205, 0.167, 0.067, 0.183, 0.195, 0.085, 1.646, 0.099]
logK0 = -log10.(medRD)
# scan a few global shifts (totals scale freedom)
for s in [0.4, 0.8, 1.2, 1.6]
    logK = logK0 .- s
    # also try a mild nonlinear stretch: keep simple
    realized = Tuple[]
    wits = Dict{Tuple,Vector{Float64}}()
    for pat in PATTERNS
        got = false
        rng = MersenneTwister(1234)
        for pi in 1:length(lib_lps[pat])
            p = lib_lps[pat][pi]
            x = lp_witness(p, logK)
            x === nothing && continue
            t = x[(p.k-1)+1:(p.k-1)+4]
            candidates = [t]
            for tr in 1:4
                pt = t .+ (rand(rng, 4) .- 0.5) .* 0.6
                push!(candidates, min.(max.(pt, -1.98), 1.98))
            end
            for cand in candidates
                obs = numeric_pattern(vcat(0.0, cand, logK))
                obs === nothing && continue
                if obs == pat
                    got = true; wits[pat] = cand; break
                end
            end
            got && break
            length(candidates) >= 0 && (pi > 40 && break)
        end
        realized = push!(realized, (pat, got))
    end
    println("shift s=", s, " -> ", realized)
end
