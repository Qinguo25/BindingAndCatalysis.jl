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
function ro_val(model, v)
    H = get_H(model, v); H === nothing && return NaN
    return Float64(H[bc_idx, tA_idx])
end
function show_segments(logK, t, label)
    println("\n=== ", label, "  (totals = ", round.(t; digits=2), ") ===")
    start_logqK = vcat(0.0, t, logK); end_logqK = copy(start_logqK)
    start_logqK[1] = -6.0; end_logqK[1] = 6.0
    traj = x_traj_with_qK_change(model, start_logqK, end_logqK;
        input_logspace=true, output_logspace=true, npoints=1200, ensure_manifold=true)
    u = traj[1]; ltA = -6.0 .+ u .* 12.0
    rgms = Int[]
    for x in traj[2]
        push!(rgms, assign_regime_x(model, x; input_logspace=true, asymptotic_only=false, return_idx=true))
    end
    segs = Tuple{Float64,Float64,Float64,Vector{Symbol}}[]
    i0 = 1
    for i in 2:length(rgms)
        if rgms[i] != rgms[i0]
            push!(segs, (ltA[i0], ltA[i], ro_val(model, rgms[i0]), [x_sym[j] for j in get_perm(model, rgms[i0])]))
            i0 = i
        end
    end
    push!(segs, (ltA[i0], ltA[end], ro_val(model, rgms[i0]), [x_sym[j] for j in get_perm(model, rgms[i0])]))
    net = 0.0
    for (lo, hi, ro, perm) in segs
        (hi <= 0.0 || lo >= 2.0) && continue
        c0 = max(lo, 0.0); c1 = min(hi, 2.0)
        d = c1 - c0
        if isnan(ro) || abs(ro) < 1e-4
            continue
        end
        fold = 10.0^(ro*d)
        net += ro*d
        println("  tA 1e", rpad(string(round(c0; digits=2)), 6), "-> 1e", rpad(string(round(c1; digits=2)), 6),
                "  RO=", rpad(string(round(ro; digits=3)), 6), "  x", rpad(fold >= 1 ? string(round(fold; sigdigits=3)) : string(round(fold; sigdigits=3)), 8),
                "  perm=(", join(perm, ","), ")")
    end
    println("  net = x", round(10.0^net; sigdigits=3))
end

r = deserialize("/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/cdn5_amp_results.jls")
# medRD for each candidate name we want to verify
MED = Dict(
    "P-best (prev)" => [0.067, 0.068, 0.059, 0.413, 0.141, 0.07, 0.075, 0.205, 0.167, 0.067, 0.183, 0.195, 0.085, 1.646, 0.099],
    "P_meas_P5-P5SC1-P7-P8-P9" => [0.054, 0.053, 0.11, 0.485, 0.091, 0.056, 0.143, 0.33, 0.075, 0.099, 0.165, 0.155, 0.082, 1.495, 0.102],
    "P_meas_P5-P5SC2-P7-P8-P9" => [0.057, 0.059, 0.096, 0.351, 0.093, 0.056, 0.143, 0.33, 0.075, 0.099, 0.165, 0.155, 0.082, 1.495, 0.102],
    "O_meas_O1-O10-O3-O4-O5" => [0.065, 0.063, 0.063, 0.677, 0.069, 0.062, 0.062, 0.235, 0.069, 0.065, 0.075, 4.521, 0.07, 0.073, 0.071],
    "O_meas_O10-O11-O12-O16-O2" => [0.062, 0.061, 0.062, 2.65, 0.06, 0.069, 0.07, 0.083, 0.304, 0.063, 0.07, 0.078, 0.066, 0.073, 0.07],
)
for (i, (n_sig, tot_exc, name, sigcrops)) in enumerate(r)
    name in keys(MED) || continue
    logK = -log10.(MED[name]) .- 1.0
    println("\n################ ", name, "  (sig=", n_sig, ", exc=", round(tot_exc; digits=2), ") ################")
    for (c, q, sig, t) in sigcrops
        show_segments(logK, t, repr(c))
        flush(stdout)
    end
end
