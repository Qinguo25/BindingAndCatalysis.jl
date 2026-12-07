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

    binding = get_binding_regimes(minimal_model())
    @test all(is_dstable, binding)

    A = [1.0 2.0; -2.0 -0.5]
    @test maximum(real.(eigvals(A))) > tol
    @test judge_dstable(A; margin_tol=tol) === false
    @test maximum(real.(eigvals(Diagonal([0.1, 1.0])*A))) < -tol
end
