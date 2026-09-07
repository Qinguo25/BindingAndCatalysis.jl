using BindingAndCatalysis, Random, Printf, Serialization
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
function slope_bc(model, v)
    H = get_H(model, v); H === nothing && return 0.0
    ord = Float64(H[bc_idx, tA_idx])
    return isnan(ord) ? 0.0 : (abs(ord) < 1e-6 ? 0.0 : ord)
end
function trajectory_segments(logK; loglo=-6.0, loghi=6.0, npoints=800)
    start_logqK = copy(logK); end_logqK = copy(logK)
    start_logqK[1] = loglo; end_logqK[1] = loghi
    traj = try
        x_traj_with_qK_change(model, start_logqK, end_logqK;
            input_logspace=true, output_logspace=true, npoints=npoints, ensure_manifold=true)
    catch
        return nothing
    end
    u = traj[1]; ltA = loglo .+ u .* (loghi - loglo)
    rgms = Int[]
    for x in traj[2]
        try
            push!(rgms, assign_regime_x(model, x; input_logspace=true, asymptotic_only=false, return_idx=true))
        catch
            return nothing
        end
    end
    segs = Tuple{Float64,Float64,Int}[]
    i0 = 1
    for i in 2:length(rgms)
        if rgms[i] != rgms[i0]
            s = slope_bc(model, rgms[i0])
            sg = isnan(s) ? 0 : (abs(s) < 1e-4 ? 0 : (s > 0 ? 1 : -1))
            push!(segs, (ltA[i0], ltA[i], sg)); i0 = i
        end
    end
    s = slope_bc(model, rgms[i0])
    sg = isnan(s) ? 0 : (abs(s) < 1e-4 ? 0 : (s > 0 ? 1 : -1))
    push!(segs, (ltA[i0], ltA[end], sg))
    return segs
end
function crop_of(segs, a, b)
    signs = Int[]
    for (lo, hi, sg) in segs
        (hi <= a || lo >= b) && continue
        sg == 0 && continue
        isempty(signs) && push!(signs, sg)
        signs[end] == sg || push!(signs, sg)
    end
    return tuple(signs...)
end
function count_crops(logK; nsamples=200, wlo=0.0, whi=2.0)
    crops = Set{Tuple}()
    wits = Dict{Tuple,Vector{Float64}}()
    rng = MersenneTwister(42)
    for tr in 1:nsamples
        t = rand(rng, 4) .* 4.0 .- 2.0
        segs = trajectory_segments(vcat(0.0, t, logK))
        segs === nothing && continue
        c = crop_of(segs, wlo, whi)
        isempty(c) && (c = (0,))
        if !(c in crops)
            crops = push!(crops, c); wits[c] = t
        end
    end
    return crops, wits
end

MINED = [
    ("P-best", [0.067, 0.068, 0.059, 0.413, 0.141, 0.07, 0.075, 0.205, 0.167, 0.067, 0.183, 0.195, 0.085, 1.646, 0.099]),
    ("O-runner", [0.062, 0.061, 0.062, 2.65, 0.06, 0.069, 0.07, 0.083, 0.304, 0.063, 0.07, 0.078, 0.066, 0.073, 0.07]),
    ("P-runner", [0.05, 0.059, 0.051, 0.107, 0.065, 0.067, 0.106, 0.195, 0.434, 0.082, 0.165, 1.495, 0.099, 0.155, 0.102]),
]
out = Dict{String,Any}()
for (name, med) in MINED
    logK0 = -log10.(med)
    best_crops = Set{Tuple}()
    best_s = NaN
    for s in [0.2, 0.6, 1.0, 1.4, 1.8, 2.2]
        logK = logK0 .- s
        crops, wits = count_crops(logK; nsamples=150)
        println(name, " s=", s, " : ", length(crops), " crops ", sort!(collect(crops); by=repr))
        flush(stdout)
        if length(crops) > length(best_crops)
            best_crops = crops
            best_s = s
        end
    end
    out[name] = (best_s, sort!(collect(best_crops); by=repr))
    println("==> ", name, " best at s=", best_s, " : ", out[name][2])
    flush(stdout)
end
serialize(joinpath(@__DIR__, "cdn5_crops_mined.jls"), out)
