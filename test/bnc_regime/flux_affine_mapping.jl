function _flux_mapping_documented_model(; F=nothing, F0=nothing, k_symbols=[:k1, :k2])
    # The S <-> P example in docs/examples/catalysis_steady_state.jl.
    model = Bnc(;
        N=[1 0 1 -1 0; 0 1 1 0 -1],
        L=[1 0 0 1 0; 0 1 0 0 1; 0 0 1 1 1],
        x_sym=[:S, :P, :E, :C1, :C2],
        q_sym=[:qS, :qP, :qE],
        K_sym=[:K1, :K2],
    )
    update_catalysis!(
        model;
        Π=[1 0; 0 1],
        x_picked=[:C1, :C2],
        Γ=[1 -1; -1 1],
        q_picked=[:qP, :qS],
        qcat=[:qP],
        k_sym=k_symbols,
        v_sym=[:v1, :v2],
        w_sym=[:qTS],
        F=F,
        F0=F0,
    )
    return model
end

@testset "BNC affine flux maps use the physical wKk coordinates once" begin
    offsets = ExactLogExpr[exact_log10(5), exact_log10(2)]
    scenarios = (
        (name="independent rates", F=nothing, F0=nothing,
            expected_F=[1 0; 0 1], expected_F0=zeros(ExactLogExpr, 2),
            symbols=[:k1, :k2]),
        (name="one shared rate", F=reshape([2, -1], 2, 1), F0=offsets,
            expected_F=reshape([2, -1], 2, 1), expected_F0=offsets,
            symbols=[:κ]),
        (name="three independent rates", F=[2 -1 1; -1 0 3], F0=offsets,
            expected_F=[2 -1 1; -1 0 3], expected_F0=offsets,
            symbols=[:κ1, :κ2, :κ3]),
        (name="fixed physical rates", F=zeros(Int, 2, 0), F0=offsets,
            expected_F=zeros(Int, 2, 0), expected_F0=offsets,
            symbols=Symbol[]),
    )

    for scenario in scenarios
        @testset "$(scenario.name)" begin
            model = _flux_mapping_documented_model(;
                F=scenario.F, F0=scenario.F0, k_symbols=scenario.symbols
            )
            cn = get_catalysis_network(model)
            n_k = length(scenario.symbols)
            @test cn.n_v == 2
            @test cn.n_k == n_k
            @test x_symbol(model) == [:S, :P, :E, :C1, :C2]
            @test q_symbol(model) == [:qP, :qTS, :qE]
            @test wKk_symbol(model) == vcat([:qTS, :qE, :K1, :K2], scenario.symbols)
            @test v_symbol(model) == [:v1, :v2]

            # qP≈P, qTS≈S, qE≈E. Solve the binding and flux-balance
            # equations by hand below, independently of any affine-map API.
            regime = get_dynamic_regime(model, [2, 1, 3], [1, 2]; check=true)
            @test get_binding_perm(regime) == [2, 1, 3]
            @test get_nullity(regime) == 0
            Hv, hv = get_affine_wKk2v(regime)
            @test size(Hv) == (2, 4 + n_k)
            @test length(hv) == 2

            # v1=k_eff1*S*E/K1 and v2=v1, where
            # log(k_eff)=F*log(k)+F0. Each independent rate appears once.
            expected_row = vcat(Rational{Int}[1, 1, -1, 0],
                Rational{Int}.(scenario.expected_F[1, :]))
            @test Matrix(Hv) == vcat(transpose(expected_row), transpose(expected_row))
            @test hv == fill(scenario.expected_F0[1], 2)

            Hx, hx = get_affine_wKk2x(regime)
            # Nonzero probes test the affine algebra, including its extension
            # outside the regime's dominance inequalities.
            for sample in 1:3
                logk = [(-1)^j * (sample + j) // (j + 2) for j in 1:n_k]
                p = vcat(Rational{Int}[
                    (sample + 2) // 10, -(sample + 6) // 10,
                    -(sample + 5) // 5, -(sample + 3) // 5,
                ], logk)
                rate1 = sum(scenario.expected_F[1, j] * logk[j] for j in 1:n_k;
                    init=zero(Rational{Int})) + scenario.expected_F0[1]
                rate2 = sum(scenario.expected_F[2, j] * logk[j] for j in 1:n_k;
                    init=zero(Rational{Int})) + scenario.expected_F0[2]
                logC1 = p[1] + p[2] - p[3]
                logC2 = logC1 + rate1 - rate2
                logP = logC2 - p[2] + p[4]
                hand_logx = [p[1], logP, p[2], logC1, logC2]
                @test Hx * p + hx == hand_logx

                # Physical flux definitions, with explicit species/rate order.
                # This is deliberately not a composition of production maps.
                hand_logv = [hand_logx[4] + rate1, hand_logx[5] + rate2]
                @test hand_logv[1] == hand_logv[2]
                @test Hv * p + hv == hand_logv
            end
        end
    end
end

@testset "BNC affine flux maps retain dominant-total logarithmic offsets" begin
    model = Bnc(;
        N=[1 1 0 -1 0; 0 1 0 1 -1],
        L=[0 0 1 0 0; 1 0 0 1 1; 0 1 1 1 2],
        x_sym=[:E1, :S1, :S2, :C1, :D],
        q_sym=[:qS2, :qE1, :qS],
        K_sym=[:K1, :K3],
        Γ=[1 -1],
        Π=[0 0 0 1 0; 0 0 1 0 0],
        q_picked=[:qS2], qcat=[:qS2],
        k_sym=[:κ],
        F=reshape([2, -1], 2, 1),
        F0=ExactLogExpr[exact_log10(5), exact_log10(2)],
    )
    @test wKk_symbol(model) == [:qE1, :qS, :K1, :K3, :κ]
    # qE1≈E1, qS≈2D. Consequently C1=(qE1*qS*K3/(2K1))^(1/2).
    regime = get_dynamic_regime(model, [3, 1, 5], [1, 2]; check=true)
    @test get_nullity(regime) == 0
    Hv, hv = get_affine_wKk2v(regime)
    @test size(Hv) == (2, 5)
    expected_row = Rational{Int}[1//2, 1//2, -1//2, 1//2, 2]
    @test Matrix(Hv) == vcat(transpose(expected_row), transpose(expected_row))
    @test hv == fill(exact_log10(5) - exact_log10(2) / 2, 2)

    for sample in 1:3
        p = Rational{Int}[sample//3, -sample//2, -2//3, 1//4, (sample + 1)//5]
        logD = p[2] - exact_log10(2)
        logS1 = (logD - p[1] + p[3] + p[4]) / 2
        logC1 = p[1] + logS1 - p[3]
        rate1 = 2p[5] + exact_log10(5)
        rate2 = -p[5] + exact_log10(2)
        logS2 = logC1 + rate1 - rate2
        hand_logv = [logC1 + rate1, logS2 + rate2]
        @test hand_logv[1] == hand_logv[2]
        @test Hv * p + hv == hand_logv
    end
end
