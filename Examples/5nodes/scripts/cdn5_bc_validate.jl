using BindingAndCatalysis, Random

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

const EXPECTED = Set([(-1,), (1, -1), (1, -1, 1, -1), (-1, 1, -1)])

function slope_code(model, v)
    if !is_singular(model, v)
        H = get_H(model, v)
        H === nothing && return 0.0
        return Float64(H[bc_idx, tA_idx])
    end
    H = get_H(model, v)
    H === nothing && return 0.0
    ord = Float64(H[bc_idx, tA_idx])
    return abs(ord) < 1e-6 ? 0.0 : (ord > 0 ? Inf : -Inf)
end

function pattern_of(model, rgms)
    seq = Int[rgms[1]]
    for r in rgms[2:end]
        r != seq[end] && push!(seq, r)
    end
    signs = Int[]
    for v in seq
        s = slope_code(model, v)
        sg = isnan(s) ? 0 : (abs(s) < 1e-4 ? 0 : (s > 0 ? 1 : -1))
        sg == 0 && continue
        isempty(signs) || signs[end] == sg || push!(signs, sg)
        isempty(signs) && push!(signs, sg)
    end
    return tuple(signs...)
end

function run_sample(model, seed; loglo = -3.0, loghi = 5.0)
    rng = MersenneTwister(seed)
    logqK = rand(rng, 20) .* 2.0 .- 1.0   # totals and K in 10^-1..10^1
    logqK[1] = loglo
    start_logqK = copy(logqK)
    end_logqK = copy(logqK)
    end_logqK[1] = loghi
    traj = try
        x_traj_with_qK_change(model, start_logqK, end_logqK;
            input_logspace = true, output_logspace = true,
            npoints = 250, ensure_manifold = true)
    catch
        return nothing
    end
    logx = traj[2]
    rgms = Int[]
    ok = true
    for x in logx
        try
            push!(rgms, assign_regime_x(model, x; input_logspace = true,
                                        asymptotic_only = false, return_idx = true))
        catch
            ok = false
            break
        end
    end
    ok || return nothing
    return pattern_of(model, rgms)
end

const N_SAMPLES = 200
results = Union{Nothing,Tuple}[nothing for _ in 1:N_SAMPLES]
locker = ReentrantLock()
t_start = time_ns()
Threads.@threads for i in 1:N_SAMPLES
    pat = run_sample(model, 1000 + i)
    results[i] = pat
    lock(locker) do
        done = count(!isnothing, results)
        if done % 25 == 0
            println("samples done: ", done, "/", N_SAMPLES,
                    " (", round((time_ns() - t_start) / 1e9; digits = 1), " s)")
            flush(stdout)
        end
    end
end

ok_count = count(!isnothing, results)
obs = Dict{Tuple,Int}()
bad = Dict{Tuple,Int}()
for pat in results
    pat === nothing && continue
    if pat in EXPECTED
        obs[pat] = get(obs, pat, 0) + 1
    else
        bad[pat] = get(bad, pat, 0) + 1
    end
end
println("successful samples: ", ok_count, " / ", N_SAMPLES)
println("observed patterns (expected set of 4):")
for (p, c) in sort!(collect(obs); by = kv -> -kv[2])
    println("  ", p, "  n=", c)
end
println("unexpected patterns: ", bad)
open(joinpath(@__DIR__, "cdn5_bc_validation.txt"), "w") do io
    println(io, "successful samples: ", ok_count, " / ", N_SAMPLES)
    for (p, c) in sort!(collect(obs); by = kv -> -kv[2])
        println(io, p, " n=", c)
    end
    println(io, "unexpected: ", bad)
end
println("saved cdn5_bc_validation.txt")
