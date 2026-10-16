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
