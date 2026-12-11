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
    cell = first(get_steady_state_regimes(model))
    @test parameter_coordinates(cell).coordinates === :wKk
    @test parameter_constraints(cell).coordinates === :wKk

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
    for groups in (Dict(:k => [:k1, :k2]), (:k => [:k1, :k2],), :k => [:k1, :k2])
        equivalent = parameter_coordinates(model; groups)
        @test equivalent.F == named.F
        @test equivalent.F0 == named.F0
        @test equivalent.reduced_symbols == named.reduced_symbols
    end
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

@testset "Affine coordinate options and compact accessors" begin
    model = minimal_model()
    original = qK_symbol(model)
    offset = [0.25, -0.5, log10(3 / 4)]
    identity_map = Matrix{Float64}(I, 3, 3)
    plain = parameter_coordinates(model; F0=offset)
    @test plain.F == identity_map
    @test plain.F0 == offset
    @test plain.reduced_symbols == original

    names = [:amount, :enzyme, :affinity]
    renamed = parameter_coordinates(model; F0=offset, reduced_symbols=names)
    @test renamed.original_symbols == original
    @test renamed.reduced_symbols == names
    @test renamed.F == identity_map
    positional = parameter_coordinates(model; reduced_symbols=reverse(original))
    @test positional.F == identity_map # Explicit names relabel positions, without guessing a permutation.
    @test positional.reduced_symbols == reverse(original)
    @test_throws ArgumentError parameter_coordinates(model; reduced_symbols=[:only_one])
    @test_throws ArgumentError parameter_coordinates(model; reduced_symbols=[:x, :x, :z])

    grouped = parameter_coordinates(model; groups=[:total => [:tE, :tS]], F0=offset)
    mapped = parameter_coordinates(model;
        map=[:tE => :total, :tS => :total], F0=offset)
    explicit = parameter_coordinates(model;
        F=grouped.F, F0=offset, reduced_symbols=grouped.reduced_symbols)
    @test grouped.F == mapped.F == explicit.F
    @test grouped.F0 == mapped.F0 == explicit.F0 == offset
    reordered = parameter_coordinates(model;
        groups=[:total => [:tE, :tS]], reduced_symbols=[:K, :total], F0=offset)
    @test reordered.F == grouped.F[:, [2, 1]]
    @test reordered.F0 == offset # Offsets stay in original row order.
    combined = parameter_coordinates(model;
        groups=[:total => [:tE, :tS]], map=[:tS => :total], F0=offset)
    @test combined.F == grouped.F
    @test_throws ArgumentError parameter_coordinates(model;
        groups=[:total => [:tE, :tS]], map=[:tS => :other])
    @test_throws ArgumentError parameter_coordinates(model;
        F=identity_map, map=[:tE => :amount])
    @test_throws ArgumentError parameter_coordinates(model;
        F=identity_map, groups=[:total => [:tE, :tS]])
    @test parameter_coordinates(model; F=identity_map, map=Pair[], groups=Pair[], F0=offset).F0 == offset
    @test_throws MethodError parameter_coordinates(model; basis=:orthonormal)
    @test_throws MethodError parameter_coordinates(model; F=identity_map, basis=:custom_label)

    for options in ((;), (; map=[:tE => :total, :tS => :total]),
        (; groups=[:total => [:tE, :tS]]), (; F=identity_map))
        @test_throws ArgumentError parameter_coordinates(model; options..., F0=[1.0])
        @test_throws ArgumentError parameter_coordinates(model; options..., F0=[0.0, Inf, 0.0])
        @test_throws ArgumentError parameter_coordinates(model; options..., F0=[NaN, 0.0, 0.0])
    end
    constraints = parameter_constraints(model; F0=offset,
        inequalities=[(:tE, :>=, :tS)])
    @test constraints.offset == offset
    @test constraints.reduced_inequality_C0 ≈ [offset[1] - offset[2]]
    poly = get_polyhedron([1.0 0.0 0.0], [0.0])
    restricted = restrict_polyhedron(poly, constraints)
    for object in (plain, constraints, restricted)
        @test object.coordinate_system === :qK
        @test object.coordinates === :qK
        @test object.parameter_coordinates isa ParameterCoordinates
        @test hasproperty(object, :coordinate_system)
        @test hasproperty(object, :parameter_coordinates)
        for shown in (sprint(show, object), sprint(show, MIME"text/plain"(), object))
            @test length(shown) < 256
            @test !occursin("Bnc{", shown)
            @test !occursin("Regimes(", shown)
        end
    end
    @test plain.parameter_coordinates === plain
    @test constraints.parameter_coordinates === constraints.parameter_chart
    @test restricted.parameter_coordinates === constraints.parameter_coordinates
    @test plain.chart === plain.coordinate_system
end

@testset "Affine inequality operands use logarithmic offsets" begin
    model = minimal_model()
    shift = log10(3 / 4)
    constraint = parameter_constraints(model;
        inequalities=[(:tE, :<=, (:tS, shift))])
    reversed = parameter_constraints(model;
        inequalities=[((:tS, shift), :>=, :tE)])
    @test constraint.inequality_C == reversed.inequality_C
    @test constraint.inequality_C0 == reversed.inequality_C0 == [shift]
    @test constraint.inequality_C * [shift - 0.1, 0.0, 0.0] + constraint.inequality_C0 ≈ [0.1]
    @test constraint.inequality_C * [shift + 0.1, 0.0, 0.0] + constraint.inequality_C0 ≈ [-0.1]
    @test_throws ArgumentError parameter_constraints(model;
        inequalities=[(:tE, :<=, (:tS, Inf))])
    @test_throws ArgumentError parameter_constraints(model;
        inequalities=[(:tE, :<=, (:tS, :not_a_number))])
end

@testset "Four independent sites preserve statistical offsets" begin
    # Macrostates B_i aggregate binomial(4, i) microscopic occupancies.
    # Their sequential dissociation constants are K_i = i/(5-i) * Kd.
    sites = 4
    N = zeros(Int, sites, sites + 2)
    for i in 1:sites
        N[i, 1] = 1
        N[i, i + 1] = 1
        N[i, i + 2] = -1
    end
    L = [1 0 1 2 3 4; 0 1 1 1 1 1]
    model = Bnc(; N=N, L=L,
        x_sym=[:A, :B0, :B1, :B2, :B3, :B4],
        q_sym=[:tA, :tB], K_sym=[:K1, :K2, :K3, :K4])
    offset = vcat(zeros(2), [log10(i / (sites - i + 1)) for i in 1:sites])
    groups = [:Kd => [:K1, :K2, :K3, :K4]]
    coordinates = parameter_coordinates(model; groups=groups, F0=offset)
    @test coordinates.reduced_symbols == [:tA, :tB, :Kd]
    @test coordinates.F0 == offset
    @test coordinates.F[3:6, 3] == ones(4)
    @test 10.0 .^ coordinates.F0[3:6] ≈ [1 / 4, 2 / 3, 3 / 2, 4]

    source = get_binding_regime(model, [1, 4]) # Free A and B2 dominate the two totals.
    shifted = restrict_regime(source, parameter_constraints(coordinates))
    explicit = restrict_regime(source, parameter_constraints(model;
        F=coordinates.F, F0=offset, reduced_symbols=coordinates.reduced_symbols))
    unshifted = restrict_regime(source,
        parameter_constraints(parameter_coordinates(model; groups=groups)))
    @test shifted.feasible && shifted.full_dim && shifted.strict_feasible
    @test shifted.dim == 3
    @test shifted.recession_dim == 2
    @test !shifted.asymptotic
    @test unshifted.feasible && !unshifted.full_dim
    @test unshifted.dim == 2
    @test !unshifted.strict_feasible
    @test shifted.C == explicit.C
    @test shifted.C0 ≈ explicit.C0
    @test shifted.geometry == explicit.geometry
end
