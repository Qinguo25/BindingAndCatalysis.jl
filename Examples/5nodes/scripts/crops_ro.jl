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

# full segment extraction with exact slopes and regime perms
function full_segments(logK; loglo=-6.0, loghi=6.0, npoints=1200)
    start_logqK = copy(logK); end_logqK = copy(logK)
    start_logqK[1] = loglo; end_logqK[1] = loghi
    traj = x_traj_with_qK_change(model, start_logqK, end_logqK;
        input_logspace=true, output_logspace=true, npoints=npoints, ensure_manifold=true)
    u = traj[1]; ltA = loglo .+ u .* (loghi - loglo)
    rgms = Int[]
    for x in traj[2]
        push!(rgms, assign_regime_x(model, x; input_logspace=true, asymptotic_only=false, return_idx=true))
    end
    segs = Vector{Tuple{Float64,Float64,Float64,Vector{Symbol}}}()
    i0 = 1
    for i in 2:length(rgms)
        if rgms[i] != rgms[i0]
            push!(segs, (ltA[i0], ltA[i], rawslope(model, rgms[i0]), perm_syms(model, rgms[i0])))
            i0 = i
        end
    end
    push!(segs, (ltA[i0], ltA[end], rawslope(model, rgms[i0]), perm_syms(model, rgms[i0])))
    return segs
end
function rawslope(model, v)
    H = get_H(model, v)
    H === nothing && return NaN
    return Float64(H[bc_idx, tA_idx])
end
function perm_syms(model, v)
    return [x_sym[i] for i in get_perm(model, v)]
end
function show_window(segs, a, b, label)
    println("\n== ", label, "  (window log10 tA [", a, ", ", b, "]) ==")
    tot_fold = 0.0
    for (lo, hi, s, perm) in segs
        (hi <= a || lo >= b) && continue
        c0 = max(lo, a); c1 = min(hi, b)
        d = c1 - c0
        fold = isnan(s) ? NaN : 10.0^(s * d)
        tot_fold += (isnan(s) ? 0.0 : s * d)
        println("  tA 1e", rpad(string(round(c0; digits=2)), 7), " -> 1e", rpad(string(round(c1; digits=2)), 7),
                "  RO = ", rpad(isnan(s) ? "NaN" : string(round(s; digits=3)), 6),
                "  BC change over ", round(d; digits=2), " decades = x", isnan(s) ? "-" : string(round(fold; sigdigits=3)),
                "    perm=", join(perm, ","))
    end
    println("  NET BC change over window = x", round(10.0^tot_fold; sigdigits=3), "  (", round(tot_fold; digits=2), " decades in log10)")
end

P3 = [1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078]
med = [0.05, 0.059, 0.051, 0.107, 0.065, 0.067, 0.106, 0.195, 0.434, 0.082, 0.165, 1.495, 0.099, 0.155, 0.102]
PR = -log10.(med) .- 1.0

println("############ DESIGN PROFILE P3 ############")
p3_wits = [
    ("P3 dec",        [-0.71, -1.09, -1.05, -1.13]),
    ("P3 flat",       [0.64, 0.53, 0.26, 0.68]),
    ("P3 peak",       [-0.23, -0.17, 0.90, -0.71]),
    ("P3 inc",        [-0.75, -0.80, -0.78, 0.24]),
    ("P3 dec->inc",   [-1.13, -1.56, 0.65, 0.63]),
    ("P3 valley",     [-0.75, -0.86, -0.18, -0.22]),
]
for (label, t) in p3_wits
    segs = full_segments(vcat(0.0, t, P3))
    show_window(segs, 0.0, 2.0, label)
    flush(stdout)
end

println("\n############ MINED P-RUNNER SET (s=1.0) ############")
pr_wits = [
    ("mined inc",     [-1.165, -0.149, -1.223, 1.227]),
    ("mined dec",     [0.843, -1.742, -0.089, -1.289]),
    ("mined peak",    [0.789, 0.938, 1.539, 0.247]),
    ("mined dec->inc",[0.002, -0.290, 1.130, 0.797]),
    ("mined valley",  [-0.054, -0.102, 0.708, 0.436]),
    ("mined flat",    [1.159, 1.421, -0.800, 1.272]),
]
for (label, t) in pr_wits
    segs = full_segments(vcat(0.0, t, PR))
    show_window(segs, 0.0, 2.0, label)
    flush(stdout)
end
