@testset "Three isolated positive steady states and their determinant signs" begin
    # dX/dt = 6 - 11X + 6X² - X³ = -(X-1)(X-2)(X-3).
    model = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1),
        Γ=reshape([1,-1,1,-1],1,4), Π=reshape(0:3,4,1))
    result = finite_steady_states(model; k=[6.,11.,6.,1.])
    @test result.completeness === :numerically_complete
    roots = sort(result.roots; by=r -> only(r.x))
    @test [only(r.x) for r in roots] ≈ [1.,2.,3.] atol=1e-7
    @test [r.det_sign for r in roots] == [-1,1,-1]
    @test [r.stability for r in roots] == [:stable,:unstable,:stable]
    for r in roots
        x = only(r.x)
        @test r.v ≈ [6,11x,6x^2,x^3] atol=1e-7
        @test abs(r.v[1]-r.v[2]+r.v[3]-r.v[4]) < 1e-7
        @test only(r.jacobian) ≈ -11+12x-3x^2 atol=1e-7
    end

    limited = finite_steady_states(model; k=[6.,11.,6.,1.], max_paths=2)
    @test limited.completeness === :inconclusive
    @test limited.diagnostics.reason === :path_limit &&
          limited.diagnostics.expected_paths == 3 && limited.diagnostics.tracked_paths == 0
    @test_throws DimensionMismatch finite_steady_states(model; k=ones(3))
    @test_throws ArgumentError finite_steady_states(model; k=[6.,-11.,6.,1.])
    @test_throws ArgumentError finite_steady_states(model; k=[6.,NaN,6.,1.])
end

@testset "Finite roots and conserved-leaf stability use the selected physical fluxes" begin
    # For the active columns (2,3), v = (κB,2κA).
    # At κ=3, K=AB/C=2 and w=A+B+2C=5 the unique root is (1,2,1).
    inputs = (; N=[1 1 -1], L=[1 0 1;0 1 1], q_sym=[:qA,:qB],
        Γ=[-1 1 -1;1 -1 1], Π=[1 0 0;0 1 0;1 0 0],
        F=[1 0;0 1;0 1], F0=ExactLogExpr[0,0,exact_log10(2)],
        v_sym=[:off,:ba,:ab], k_sym=[:off_rate,:κ])
    for chart in (nothing, [:qA], [:qB])
        model = Bnc(; inputs..., active_fluxes=[:ba,:ab], qcat=chart, w_sym=[:total])
        result = finite_steady_states(model; w=[5.], K=[2.], k=[3.])
        @test result.completeness === :numerically_complete
        r = only(result.roots)
        @test r.x ≈ [1.,2.,1.] atol=1e-7
        a,b,c = r.x
        @test a*b/c ≈ 2. atol=1e-7
        @test a+b+2c ≈ 5. atol=1e-7
        @test r.v ≈ [3b,6a] atol=1e-7
        @test abs(r.v[1]-r.v[2]) < 1e-7
        @test maximum(values(r.residuals)) < 1e-7

        # On this leaf dB/dA=-3/2, dqA/dA=5/4, and dqA/dt=3B-6A.
        @test size(r.jacobian) == (1,1)
        @test only(r.eigenvalues) ≈ -42/5 atol=1e-6
        @test r.det_sign == -1 && r.stability === :stable
    end

    binding_only = Bnc(; inputs..., active_fluxes=Int[])
    result = finite_steady_states(binding_only; w=[2.,3.], K=[2.])
    @test result.completeness === :numerically_complete
    r = only(result.roots)
    @test r.x ≈ [1.,2.,1.] atol=1e-7
    @test isempty(r.v) && size(r.jacobian) == (0,0) && isempty(r.eigenvalues)
end

@testset "Finite root filtering and inconclusive degeneracies" begin
    # X(X-1)(X+2)(X²+1) has just one strictly positive real root.
    model = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1),
        Γ=reshape([-1,1,-1,1,1],1,5), Π=reshape(1:5,5,1))
    result = finite_steady_states(model; k=[2.,1.,1.,1.,1.])
    r = only(result.roots)
    @test only(r.x) ≈ 1. atol=1e-7
    @test r.det_sign == 1 && r.stability === :unstable

    # An isolated center has positive determinant and no linear verdict
    # on asymptotic stability. At (1,1), its eigenvalues are ±i.
    center = Bnc(; N=zeros(Int,0,2), L=Matrix{Int}(I,2,2),
        Γ=[1 -1 0;0 1 -1], Π=[1 0;1 1;0 1])
    center_root = only(finite_steady_states(center; k=ones(3)).roots)
    @test center_root.x ≈ [1.,1.] atol=1e-7
    @test center_root.jacobian ≈ [0. -1.;1. 0.] atol=1e-7
    @test center_root.det_sign == 1 && center_root.stability === :indeterminate

    # 1+4-5 vanishes exactly for the supplied linear rates. A round trip
    # through their logarithms can spuriously make the balance inconsistent.
    continuum = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1),
        Γ=[1 1 -1], Π=zeros(Int,3,1))
    @test finite_steady_states(continuum; k=[1.,4.,5.]).completeness === :inconclusive

    # (X-1)² has a singular positive root.
    tangent = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1),
        Γ=[1 -1 1], Π=reshape(0:2,3,1))
    result = finite_steady_states(tangent; k=[1.,2.,1.])
    @test result.completeness === :inconclusive
    @test length(result.roots) <= 1
    for r in result.roots
        @test only(r.x) ≈ 1. atol=1e-5
        @test r.stability === :indeterminate && ismissing(r.det_sign)
    end
end
