using BindingAndCatalysis, Random, Printf, Serialization, JSON3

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

function ro_val(model, v)
    H = get_H(model, v)
    H === nothing && return NaN
    return Float64(H[bc_idx, tA_idx])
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
    segs = Tuple{Float64,Float64,Float64}[]
    i0 = 1
    for i in 2:length(rgms)
        if rgms[i] != rgms[i0]
            push!(segs, (ltA[i0], ltA[i], ro_val(model, rgms[i0])))
            i0 = i
        end
    end
    push!(segs, (ltA[i0], ltA[end], ro_val(model, rgms[i0])))
    return segs
end
# returns (crop, quality_score, significant)
# significance: (a) every non-flat segment >= 2x ; (b) multi-phase crops must be
# balanced: smallest phase excursion >= 1/3 of the largest (a dominant phase with a
# tiny counter-phase is reclassified as the single-phase function).
function crop_stats(segs, a, b)
    excs = Float64[]
    signs = Int[]
    for (lo, hi, ro) in segs
        (hi <= a || lo >= b) && continue
        (isnan(ro) || abs(ro) < 1e-4) && continue
        c0 = max(lo, a); c1 = min(hi, b)
        d = c1 - c0
        sg = ro > 0 ? 1 : -1
        isempty(signs) && push!(signs, sg)
        signs[end] == sg || push!(signs, sg)
        push!(excs, abs(ro) * d)
    end
    c = isempty(signs) ? (0,) : tuple(signs...)
    c == (0,) && return c, 0.0, true
    # (a) per-segment strength
    all(excs .>= 0.301) || return c, sum(excs), false
    # (b) phase balance
    if length(excs) >= 2 && minimum(excs) < maximum(excs) / 3
        return c, sum(excs), false
    end
    q = sum(excs) - 10.0 * max(0.0, 0.301 - minimum(excs)) - 5.0 * max(0.0, maximum(excs) / 3 - minimum(excs))
    return c, q, true
end

function eval_set(name, logK; nsamples=250, refine_steps=12)
    rng = MersenneTwister(hash(name) % 100000)
    crops = Dict{Tuple,Tuple{Float64,Bool,Vector{Float64}}}()  # crop -> (max quality, significant?, totals)
    # phase 1: uniform sampling
    for tr in 1:nsamples
        t = rand(rng, 4) .* 4.0 .- 2.0
        segs = trajectory_segments(vcat(0.0, t, logK))
        segs === nothing && continue
        c, q, sig = crop_stats(segs, 0.0, 2.0)
        cur = get(crops, c, (0.0, false, t))
        if q > cur[1]
            crops[c] = (q, cur[2] || sig, t)
        elseif sig && !cur[2]
            crops[c] = (cur[1], true, cur[3])
        end
    end
    # phase 2: hill-climb each observed crop for amplitude + balance
    for (c, (q0, sig0, t0)) in collect(crops)
        bt = copy(t0); bq = q0; bsig = sig0
        for step in 1:refine_steps
            cand = bt .+ (rand(rng, 4) .- 0.5) .* 1.0
            cand = min.(max.(cand, -1.98), 1.98)
            segs = trajectory_segments(vcat(0.0, cand, logK))
            segs === nothing && continue
            c2, q2, sig2 = crop_stats(segs, 0.0, 2.0)
            c2 == c || continue
            if q2 > bq
                bt = cand; bq = q2; bsig = sig2
            elseif sig2 && !bsig
                bsig = true
            end
        end
        crops[c] = (bq, bsig, bt)
    end
    sigcrops = [(c, v[1], v[2], v[3]) for (c, v) in crops if v[2]]
    sort!(sigcrops; by = x -> -x[2])
    n_sig = length(sigcrops)
    tot_exc = sum(x[2] for x in sigcrops)
    return n_sig, tot_exc, sigcrops
end

# ---- candidates ----
json = JSON3.read(read("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/mining_results.json", String))
cand_list = Tuple{String,Vector{Float64}}[]
for pool in ["O_meas", "P_meas", "4H_meas"]
    for it in json[pool][1:8]
        vals = Float64.(it[4])
        name = pool * "_" * join(String.(it[2]), "-")
        push!(cand_list, (name, vals))
    end
end
# design profiles as reference
PROFILES = [
    ([1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078], "design-P3"),
    ([0.059, 1.633, -0.587, -1.094, -0.229, -0.444, 1.744, 1.66, 0.149, 1.299, -1.241, -2.268, 1.136, -2.125, 1.073], "design-P8"),
    ([0.058, 0.954, 0.34, -0.586, 0.861, 0.653, -0.652, -0.056, -2.027, -1.478, -1.72, -2.74, 0.041, -2.603, 1.391], "design-P2"),
]
for (k, nm) in PROFILES
    push!(cand_list, (nm, 10.0.^(-k)))   # convert logK -> K-like medRD proxy for uniform handling
end
# champion sets from the previous crop analysis (kept for comparison)
push!(cand_list, ("P-runner (prev champion)", [0.05, 0.059, 0.051, 0.107, 0.065, 0.067, 0.106, 0.195, 0.434, 0.082, 0.165, 1.495, 0.099, 0.155, 0.102]))
push!(cand_list, ("P-best (prev)", [0.067, 0.068, 0.059, 0.413, 0.141, 0.07, 0.075, 0.205, 0.167, 0.067, 0.183, 0.195, 0.085, 1.646, 0.099]))
push!(cand_list, ("O-runner (prev)", [0.062, 0.061, 0.062, 2.65, 0.06, 0.069, 0.07, 0.083, 0.304, 0.063, 0.07, 0.078, 0.066, 0.073, 0.07]))

results = Vector{Tuple{Int,Float64,String,Vector{Tuple{Tuple,Float64,Bool,Vector{Float64}}}}}()
for (name, vals) in cand_list
    logK = -log10.(vals) .- 1.0    # calibration s = 1.0, same convention as before
    n_sig, tot_exc, sigcrops = eval_set(name, logK; nsamples=250)
    push!(results, (n_sig, tot_exc, name, sigcrops))
    println(rpad(name, 40), " significant crops = ", n_sig, "  total excursion = ", round(tot_exc; digits=2), " decades")
    for (c, exc, sig, t) in sigcrops
        println("     ", rpad(repr(c), 14), " excursion = ", round(exc; digits=2), " decades  totals = ", round.(t; digits=2))
    end
    flush(stdout)
end
sort!(results; by = x -> (-x[1], -x[2]))
println("\n===== RANKING (significant crops, then total excursion) =====")
for (i, (n_sig, tot_exc, name, sigcrops)) in enumerate(results)
    println(i, ". ", rpad(name, 40), " sig=", n_sig, " exc=", round(tot_exc; digits=2))
end
serialize(joinpath(@__DIR__, "cdn5_amp_results.jls"), results)
