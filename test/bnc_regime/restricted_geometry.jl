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

@testset "Multistability reports unclassified geometric coverage" begin
    model = minimal_model()
    update_catalysis!(model; Γ=[1 1 -1], Π=[1 0 0; 1 0 0; 0 1 0],
        F=[1 0; 1 0; 0 1], k_sym=[:k, :d], q_picked=[:tE], qcat=[:tE])
    constraints = parameter_constraints(model)
    profile = multistability_profile(model; constraints, samples=100,
        max_draws=100, pair_intersections=false, mode=:asymptotic_R)
    @test !isempty(profile.boundary_only_regimes)
    @test isempty(profile.stable_regimes)
    @test profile.unclassified_samples > 0
    @test profile.unclassified_R > 0
    @test profile.count_semantics == :isolated_strict_regimes

    n = length(wKk_symbol(model))
    bounded = parameter_constraints(model;
        C=vcat(Matrix{Float64}(I, n, n), -Matrix{Float64}(I, n, n)), C0=ones(2n))
    no_angle = multistability_profile(model; constraints=bounded,
        samples=100, pair_intersections=false, mode=:asymptotic_R)
    @test no_angle.status == :zero_denominator_cone
    @test no_angle.draws == 0
    @test ismissing(no_angle.R_exact_stable_count[0])
end
