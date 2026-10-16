@testset "Parameter coordinate identity and affine reduction" begin
    B = BindingAndCatalysis
    model = minimal_catalysis_model()
    original = wKk_symbol(model)
    n = length(original)
    identity_coordinates = parameter_coordinates(model; coordinates=:wKk)
    @test ParameterChart === ParameterCoordinates
    @test identity_coordinates isa ParameterCoordinates
    @test identity_coordinates.coordinates === :wKk
    @test identity_coordinates.chart === :wKk
    @test all(name -> hasproperty(identity_coordinates, name),
        (:coordinates, :chart, :basis, :offset, :symbols))
    @test identity_coordinates.reduced_symbols == original

    inequalities = parameter_constraints(
        model; coordinates=:wKk, inequalities=[(:k1, :<=, :k2)]
    )
    @test inequalities.basis == Matrix{Float64}(I, n, n)
    @test inequalities.offset == zeros(n)
    @test inequalities.reduced_symbols == original
    @test inequalities.source_symbols == original
    @test inequalities.basis_kind === :identity
    @test inequalities.coordinates === :wKk
    @test inequalities.parameter_coordinates === inequalities.parameter_chart
    @test inequalities.basis === inequalities.parameter_coordinates.F
    @test inequalities.offset === inequalities.parameter_coordinates.F0
    @test parent(inequalities.inequality_C) === inequalities.C
    @test parent(inequalities.inequality_C0) === inequalities.C0
    @test hasproperty(inequalities, :coordinates)
    @test hasproperty(inequalities, :parameter_coordinates)
    @test_throws ArgumentError parameter_coordinates(model; coordinates=:qK, chart=:wKk)
    @test_throws ArgumentError parameter_constraints(model; coordinates=:qK, chart=:wKk)
    catalyst = first(get_catalysis_regimes(model))
    @test parameter_coordinates(catalyst).coordinates === :wKk
    @test parameter_coordinates(catalyst; chart=:xk).coordinates === :xk
    @test parameter_constraints(catalyst; chart=:xk).coordinates === :xk

    k1 = findfirst(==(:k1), original)
    k2 = findfirst(==(:k2), original)
    equal = parameter_constraints(model; equalities=[:k1 => :k2])
    @test equal.compatible
    @test equal.basis_kind === :free_variables
    @test equal.reduced_symbols == original[setdiff(1:n, [k1])]
    shared_column = findfirst(==(:k2), equal.reduced_symbols)
    @test equal.basis[k1, shared_column] == 1
    @test equal.basis[k2, shared_column] == 1
    @test equal.equality_C * equal.basis ≈ zeros(1, n - 1)
    @test equal.equality_C * equal.offset + equal.equality_C0 ≈ zeros(1)
    @test parent(equal.equality_C) === equal.C
    @test parent(equal.equality_C0) === equal.C0

    named = parameter_coordinates(model; groups=[:k => [:k1, :k2]])
    matrix_coordinates = parameter_coordinates(
        model; F=named.F, F0=named.F0, reduced_symbols=named.reduced_symbols
    )
    @test matrix_coordinates.F == named.F
    @test matrix_coordinates.F0 == named.F0
    @test matrix_coordinates.reduced_symbols == named.reduced_symbols
    reduced_input = parameter_constraints(named; inequalities=[(:k, :<=, :K)])
    @test reduced_input.source_symbols == named.reduced_symbols
    @test reduced_input.symbols == original
    @test size(reduced_input.C, 2) == length(reduced_input.source_symbols)
    @test reduced_input.reduced_symbols == named.reduced_symbols

    orthonormal = parameter_constraints(
        model; equalities=[:k1 => :k2], basis=:orthonormal
    )
    @test orthonormal.basis' * orthonormal.basis ≈ Matrix{Float64}(I, n - 1, n - 1)
    @test orthonormal.reduced_symbols == [Symbol(:theta_, i) for i in 1:(n - 1)]
    @test orthonormal.equality_C * orthonormal.basis ≈ zeros(1, n - 1) atol=1e-12
    @test_throws ArgumentError parameter_constraints(model; basis=:unknown)

    binding = minimal_model()
    axes = qK_symbol(binding)
    E = [1.0 2.0 0.0; 2.0 4.0 0.0]
    affine = parameter_constraints(binding; C=E, C0=[-3.0, -6.0], nullity=2)
    @test affine.compatible
    @test affine.reduced_symbols == axes[2:3]
    @test affine.basis == [-2.0 0.0; 1.0 0.0; 0.0 1.0]
    @test affine.offset == [3.0, 0.0, 0.0]
    @test E * affine.basis == zeros(2, 2)
    @test E * affine.offset + affine.equality_C0 == zeros(2)
    inconsistent = parameter_constraints(binding; C=E, C0=[-3.0, -7.0], nullity=2)
    @test !inconsistent.compatible

    redundant = parameter_constraints(
        identity_coordinates; C=zeros(1, n), C0=[0.0], nullity=1
    )
    @test redundant.reduced_symbols == original
    @test redundant.basis == Matrix{Float64}(I, n, n)
    @test redundant.basis_kind === :identity
    composed = parameter_constraints(
        named; equalities=[:k => :K], inequalities=[(:k, :<=, :tS)]
    )
    @test composed.compatible
    @test composed.basis_kind === :composed
    @test size(composed.basis, 2) == n - 2

    fixed = parameter_coordinates(
        binding; F=zeros(3, 0), F0=[1.0, 2.0, 3.0], reduced_symbols=Symbol[]
    )
    fixed_constraints = parameter_constraints(fixed)
    @test size(fixed_constraints.basis) == (3, 0)
    @test isempty(fixed_constraints.reduced_symbols)
    @test fixed_constraints.offset == [1.0, 2.0, 3.0]
    fixed_by_equalities = parameter_constraints(
        binding; C=Matrix{Float64}(I, 3, 3), C0=[-1.0, -2.0, -3.0], nullity=3
    )
    @test fixed_by_equalities.basis == fixed_constraints.basis
    @test fixed_by_equalities.offset == fixed_constraints.offset
    @test isempty(fixed_by_equalities.reduced_symbols)
    @test parameter_constraints(fixed; basis=:orthonormal).compatible
    for equality_basis in (:free_variables, :orthonormal)
        @test parameter_constraints(
            fixed; C=zeros(1, 0), C0=[0.0], nullity=1, basis=equality_basis
        ).compatible
        @test !parameter_constraints(
            fixed; C=zeros(1, 0), C0=[1.0], nullity=1, basis=equality_basis
        ).compatible
    end

    @test_throws ArgumentError parameter_coordinates(binding; F=ones(3, 2))
    @test_throws ArgumentError parameter_coordinates(binding; F=fill(NaN, 3, 1))
    @test_throws ArgumentError parameter_coordinates(binding; F=zeros(3, 0), F0=fill(Inf, 3))
    @test_throws ArgumentError parameter_coordinates(
        binding; F=[1.0 0.0; 0.0 1.0; 0.0 0.0], reduced_symbols=[:k, :k]
    )
    @test_throws ArgumentError parameter_coordinates(
        binding; groups=[:shared => axes], reduced_symbols=[:shared, :unused]
    )
    @test_throws ArgumentError parameter_constraints(binding; C=fill(NaN, 1, 3))

    copied = B._copy_parameter_constraints(reduced_input)
    @test copied.model === model
    @test copied.parameter_coordinates.model === model
    for name in fieldnames(ParameterConstraints)
        value = getfield(reduced_input, name)
        if value isa AbstractArray
            @test getfield(copied, name) == value
            @test getfield(copied, name) !== value
        end
    end
    @test copied.parameter_coordinates.F !== reduced_input.parameter_coordinates.F
    @test copied.parameter_coordinates.reduced_symbols !==
        reduced_input.parameter_coordinates.reduced_symbols
    copied.basis[1, 1] += 1
    @test copied.basis != reduced_input.basis
    @test copied.basis === copied.parameter_coordinates.F
    push!(copied.notes, "independent copy")
    @test copied.notes != reduced_input.notes
end
