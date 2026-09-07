using BindingAndCatalysis, Random, Printf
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
function count_crops(logK, a, b; nsamples=300)
    crops = Set{Tuple}()
    rng = MersenneTwister(42)
    for tr in 1:nsamples
        t = rand(rng, 4) .* 4.0 .- 2.0
        segs = trajectory_segments(vcat(0.0, t, logK))
        segs === nothing && continue
        c = crop_of(segs, a, b)
        isempty(c) && (c = (0,))
        push!(crops, c)
    end
    return crops
end
P3 = [1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078]
for (a, b) in [(0.0, 2.0), (-1.0, 1.0), (-2.0, 0.0), (-0.5, 1.5)]
    c = count_crops(P3, a, b)
    println("window [", a, ", ", b, "] : ", length(c), " crops ", sort!(collect(c); by=repr))
    flush(stdout)
end
# also the P-runner mined set, s=1.0
med = [0.05, 0.059, 0.051, 0.107, 0.065, 0.067, 0.106, 0.195, 0.434, 0.082, 0.165, 1.495, 0.099, 0.155, 0.102]
logKm = -log10.(med) .- 1.0
for (a, b) in [(0.0, 2.0), (-1.0, 1.0)]
    c = count_crops(logKm, a, b)
    println("P-runner window [", a, ", ", b, "] : ", length(c), " crops ", sort!(collect(c); by=repr))
    flush(stdout)
end
