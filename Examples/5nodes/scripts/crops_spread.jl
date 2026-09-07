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

const PROFILES = [
    ([-0.086, 1.169, 1.807, -0.414, 1.82, -0.165, 2.0, 0.06, -2.469, 1.876, -1.083, -2.848, 0.831, -2.663, 1.118], "P1"),
    ([0.058, 0.954, 0.34, -0.586, 0.861, 0.653, -0.652, -0.056, -2.027, -1.478, -1.72, -2.74, 0.041, -2.603, 1.391], "P2"),
    ([1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078], "P3"),
    ([-0.192, 0.303, -0.438, -0.752, -0.116, -0.419, -0.911, 2.0, -2.086, -0.352, -1.627, -3.0, 2.0, -2.956, -0.687], "P4"),
    ([0.709, 0.678, 1.197, -0.302, 1.603, -0.927, 0.306, 1.207, -2.646, -0.07, -1.06, -2.848, 1.558, -2.892, -0.256], "P5"),
    ([0.177, 0.426, 1.217, -0.354, 0.721, -0.637, -0.613, 1.276, -2.565, -0.665, -0.897, -2.624, 0.979, -2.673, -1.194], "P6"),
    ([1.128, 1.423, 2.0, -0.411, 2.0, -0.177, 0.216, -0.453, -1.99, -0.517, -1.341, -2.423, 1.23, -2.484, -0.085], "P7"),
    ([0.059, 1.633, -0.587, -1.094, -0.229, -0.444, 1.744, 1.66, 0.149, 1.299, -1.241, -2.268, 1.136, -2.125, 1.073], "P8"),
]
r = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_crops.jls")
println("=== minimal expression spread per crop (250 samples; window [0,2]) ===")
allres = Dict{String,Any}()
for (kvec, name) in PROFILES
    logK = Float64.(kvec)
    crops, _ = r[name]
    for target_crop in sort!(collect(crops); by=repr)
        best_spread = Inf
        best_t = nothing
        rng = MersenneTwister(hash((name, target_crop)) % 100000)
        for tr in 1:250
            t = rand(rng, 4) .* 4.0 .- 2.0
            segs = trajectory_segments(vcat(0.0, t, logK))
            segs === nothing && continue
            c = crop_of(segs, 0.0, 2.0)
            isempty(c) && (c = (0,))
            c == target_crop || continue
            spread = maximum(t) - minimum(t)
            if spread < best_spread
                best_spread = spread
                best_t = t
            end
        end
        println(rpad(name * " " * repr(target_crop), 22), " min spread = ", round(best_spread; digits=2), " decades  totals = ", best_t === nothing ? "none" : string(round.(best_t; digits=2)))
        flush(stdout)
    end
end
