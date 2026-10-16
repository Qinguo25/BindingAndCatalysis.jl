@testset "D-Stability Certificates And Cache States" begin
    D = BindingAndCatalysis.DStable
    tol = 1.0e-8

    @test D._obvious_not_hurwitz(
        sparse(reshape([-1.0e-9], 1, 1)); spectral_tol=tol
    ) === missing
    @test D._obvious_not_hurwitz(
        sparse(reshape([1.0e-7], 1, 1)); spectral_tol=tol
    ) === true

    @test D.d_class(reshape([-1.0], 1, 1); tol=tol) === true
    @test D.d_class(reshape([1.0], 1, 1); tol=tol) === false
    @test D.d_class(reshape([-1.0e-9], 1, 1); tol=tol) === missing
    @test D.d_class(reshape([1.0e-9], 1, 1); tol=tol) === missing
    @test D.d_class(reshape([0.0], 1, 1); tol=tol) === missing

    @test D.d_class(Matrix(Diagonal([-1.0, -2.0])); tol=tol) === true
    @test D.d_class(Matrix(Diagonal([1.0, -1.0])); tol=tol) === false
    @test D.d_class(Matrix(Diagonal([-1.0, -1.0e-9])); tol=tol) === missing
    @test D.d_class([1.0e-9 1.0; -1.0 -1.0]; tol=tol) === missing

    @test D.d_class(-Matrix{Float64}(I, 3, 3); tol=tol) === true
    @test D.d_class(Matrix{Float64}(I, 3, 3); tol=tol) === false
    @test D.d_class(Matrix(Diagonal([-1.0, -1.0, -1.0e-9])); tol=tol) === missing
    @test D.d_class(Matrix(Diagonal([-1.0, -1.0, 1.0e-9])); tol=tol) === missing
    @test D.d_class([1.0e-9 -3.0 2.0; 0.0 -1.0 0.0; -1.0 -3.0 -1.0]; tol=tol) ===
        missing

    @test judge_dstable(
        reshape([-1.0e-9], 1, 1); spectral_tol=tol, margin_tol=tol
    ) === missing

    model = minimal_catalysis_model()
    match_regimes!(model; warn_singular_propagation=false)
    rgm = first(get_bnc_regimes(model; feasible=nothing))
    bind_idx = get_idx(get_binding_regime(rgm))
    cat_idx = get_idx(get_catalysis_regime(rgm))
    @test isdefined(BindingAndCatalysis, :is_dstable)

    rgm.H_bd = spzeros(Float64, 1, 1)
    rgm.is_dstable = nothing

    @test ismissing(is_dstable(rgm; margin_tol=tol))
    @test ismissing(rgm.is_dstable)
    @test stability_code(rgm) == 0

    rgm.H_bd = sparse(reshape([-1.0], 1, 1))
    @test ismissing(is_dstable(rgm; margin_tol=tol))
    @test is_dstable(rgm; recompute=true, margin_tol=tol) === true
    @test rgm.is_dstable === true
    @test stability_code(rgm) == 1

    rgm.H_bd = sparse(reshape([1.0], 1, 1))
    @test is_dstable(rgm; margin_tol=tol) === true
    @test is_dstable(model, bind_idx, cat_idx; recompute=true, margin_tol=tol) === false
    @test rgm.is_dstable === false
    @test stability_code(rgm) == -1

    @testset "Deprecated D-Stability Query And Cache Aliases" begin
        for state in (true, false, missing)
            rgm.is_dstable = state
            @test is_dstable(rgm) === state
            @test is_dstable(model, bind_idx, cat_idx) === state
            @test_deprecated r"is_dstable" begin
                @test is_stable(rgm) === state
            end
            @test_deprecated r"is_dstable" begin
                @test is_stable(model, bind_idx, cat_idx) === state
            end
            @test_deprecated r"is_dstable" begin
                @test rgm.is_stable === state
            end

            rgm.is_dstable = nothing
            @test_deprecated r"is_dstable" (rgm.is_stable = state)
            @test rgm.is_dstable === state
        end

        @test_deprecated r"is_dstable" (rgm.is_stable = nothing)
        @test isnothing(rgm.is_dstable)
        rgm.H_bd = sparse(reshape([-1.0], 1, 1))
        @test_deprecated r"is_dstable" begin
            @test is_stable(rgm; recompute=true, margin_tol=tol) === true
        end
        @test rgm.is_dstable === true
    end

    @testset "Failure Of D-Stability Allows Some Hurwitz Scalings" begin
        # This is a certificate-matrix example, not an H_bd derived from this model.
        A = [1.0 2.0; -2.0 -0.5]
        rgm.H_bd = sparse(A)
        rgm.is_dstable = nothing
        @test maximum(real.(eigvals(A))) > tol
        @test is_dstable(rgm; margin_tol=tol) === false
        @test maximum(real.(eigvals(Diagonal([0.1, 1.0]) * A))) < -tol
    end

    rgm.H_bd = spzeros(Float64, 1, 1)
    rgm.is_dstable = nothing
    @test BindingAndCatalysis._get_filter(stable=true)(rgm) === false
    @test BindingAndCatalysis._get_filter(stable=false)(rgm) === false
end
