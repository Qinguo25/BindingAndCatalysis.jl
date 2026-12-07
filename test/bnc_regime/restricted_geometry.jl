@testset "Restricted parameter geometry and recession cones" begin
    B = BindingAndCatalysis
    model = minimal_model()
    identity = parameter_constraints(model; coordinates=:qK)

    # Parameter support can gain ambient measure after restricting to its affine hull.
    support = B.get_polyhedron([1.0 -1.0 0.0; 0.0 0.0 1.0], [0.0, 0.0], 1)
    original = restrict_polyhedron(support, identity)
    shared = parameter_constraints(parameter_coordinates(
        model; coordinates=:qK, groups=Dict(:total => [:tE, :tS]),
    ))
    promoted = restrict_polyhedron(support, shared)
    @test original.dim == original.recession_dim == 2
    @test original.parameter_codim == 1
    @test original.asymptotic && !original.full_dim
    @test promoted.dim == promoted.recession_dim == promoted.ambient_dim == 2
    @test promoted.parameter_codim == 0
    @test is_full_dimensional(promoted) && is_asymptotic(promoted)

    # A finite-width direction changes geometric asymptoticity.
    quadrant = B.get_polyhedron([1.0 0.0 0.0; 0.0 1.0 0.0], [0.0, 0.0])
    bound = parameter_constraints(model; C=reshape([-1.0, 0.0, 0.0], 1, 3), C0=[1.0])
    strip = restrict_polyhedron(quadrant, bound)
    @test strip.feasible && strip.full_dim
    @test strip.dim == 3
    @test strip.recession_dim == 2
    @test !strip.asymptotic

    fixed = parameter_constraints(model;
        C=[1.0 0.0 0.0; -1.0 0.0 0.0], C0=[0.0, 1.0], nullity=1,
    )
    unbounded_face = restrict_polyhedron(quadrant, fixed)
    @test unbounded_face.full_dim && unbounded_face.asymptotic
    @test unbounded_face.dim == unbounded_face.recession_dim == 2

    # Opposing inequalities keep the original axes, even when the allowed set collapses.
    opposed = parameter_constraints(model;
        C=[1.0 0.0 0.0; -1.0 0.0 0.0], C0=[0.0, 0.0],
    )
    collapsed = restrict_polyhedron(quadrant, opposed)
    @test collapsed.ambient_dim == 3
    @test collapsed.parameter_codim == 1
    @test collapsed.asymptotic

    impossible = parameter_constraints(model;
        C=[1.0 0.0 0.0; -1.0 0.0 0.0], C0=[-1.0, 0.0],
    )
    empty = restrict_polyhedron(quadrant, impossible)
    @test !empty.feasible && !empty.asymptotic
    @test empty.dim == empty.recession_dim == -1

    # Strict growth of an original dominance term is a separate diagnostic.
    system = B._StrictJointSystem(
        ones(1, 1), reshape([0.0, 1.0], 1, 2), [0.0],
        [1.0 0.0; -1.0 0.0; 0.0 1.0], [0.0, 1.0, 0.0], ones(1, 1), [0.0],
    )
    @test B._strict_joint_status(system).strict_asymptotic

    find_all_regimes!(model)
    source = first(get_binding_regimes(model))
    rr = restrict_regime(source, identity)
    @test rr.state.nullity == get_nullity(source)
    @test is_singular(rr) == is_singular(source)
    @test dominance_labels(rr) === rr.labels
    @test rr.state.asymptotic == is_asymptotic(source)
    @test rr.source_index == get_idx(source)
    @test rr.labels.binding_perm == get_perm(source)
    @test rr.geometry.asymptotic == rr.asymptotic
    @test rr.dominance.strict_feasible == rr.strict_feasible
    @test_throws ArgumentError restrict_regime(source, parameter_constraints(minimal_model()))
    @test_throws ArgumentError restrict_regime(source, identity; chart=:qK, coordinates=:wKk)
end

@testset "Raw and physical restrictions retain a narrow rational interval" begin
    ε = 1//10^8
    # When x*10^ε wins in max(1, x*10^ε, x²)=k, log(k) spans [0,2ε].
    model = Bnc(; N=zeros(Int, 0, 1), L=ones(Int, 1, 1), Γ=[1 1 1 -1],
        Π=reshape([0,1,2,0], 4, 1), F=reshape([0,0,0,1], 4, 1),
        F0=[0,ε,0,0], k_sym=[:k])
    middle = only(r for r in get_steady_state_regimes(model) if r.flux_pos == [2])
    constraints = parameter_constraints(model)
    physical = restrict_regime(middle, constraints)
    raw = restrict_polyhedron(get_polyhedron(middle), constraints)
    for rr in (physical, raw)
        @test rr.feasible && rr.full_dim
        @test rr.dim == 1 && rr.recession_dim == 0
        @test eltype(rr.C0) <: Rational
        poly = get_polyhedron(rr)
        @test all(z -> [z] in poly, (0ε, ε, 2ε))
        @test all(z -> !([z] in poly), (-ε, 3ε))
    end

    endpoint = parameter_constraints(model; C=ones(Int, 1, 1), C0=[-2ε])
    for rr in (restrict_regime(middle, endpoint),
        restrict_polyhedron(get_polyhedron(middle), endpoint))
        @test rr.feasible && rr.dim == 0
        @test [2ε] in get_polyhedron(rr)
    end
end
