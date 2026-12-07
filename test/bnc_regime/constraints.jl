@testset "Physical Parameter Constraints" begin
    model = minimal_catalysis_model()

    constraints = parameter_constraints(
        model; equalities=[:k1 => :k2], inequalities=[(:K, :<, :tS)]
    )

    @test constraints.chart == :wKk
    @test constraints.compatible
    @test constraints.nullity == 1
    @test size(constraints.basis, 1) == length(wKk_symbol(model))
    @test size(constraints.basis, 2) == length(wKk_symbol(model)) - 1
    @test !isempty(constraints.notes)

    rgms = get_steady_state_regimes(model)
    restricted = restrict_regimes(
        rgms, constraints; singular=false, feasible=true, full_dim=nothing
    )
    @test all(rr.constraints === constraints for rr in restricted)
    @test all(rr.ambient_dim == size(constraints.basis, 2) for rr in restricted)
    sample = first(restricted)
    @test sample.parameter_coordinates === constraints.parameter_coordinates
    @test sample.full_dim == (sample.feasible && sample.dim == sample.ambient_dim)
    @test sample.asymptotic == (sample.feasible && sample.recession_dim == sample.dim)

    syms = wKk_symbol(model)
    mapped_chart = parameter_chart(
        model; map=Dict(syms[1] => :shared_parameter, syms[2] => :shared_parameter)
    )
    @test mapped_chart.chart == :wKk
    @test mapped_chart.basis_kind == :identified_parameters
    @test :shared_parameter in mapped_chart.reduced_symbols
    @test size(mapped_chart.F, 1) == length(syms)
    @test size(mapped_chart.F, 2) == length(syms) - 1
    @test mapped_chart.basis == mapped_chart.F
    @test mapped_chart.offset == mapped_chart.F0

    empty_map_chart = parameter_chart(model; map=Dict{Symbol, Symbol}())
    @test empty_map_chart.basis_kind == :identity
    @test empty_map_chart.reduced_symbols == syms
    @test empty_map_chart.F ≈ Matrix{Float64}(I, length(syms), length(syms))

    original_constraints = parameter_constraints(
        model;
        map=Dict(syms[1] => :shared_parameter, syms[2] => :shared_parameter),
        inequalities=[(syms[1], :<, syms[end])],
    )
    reduced_constraints = parameter_constraints(
        mapped_chart; inequalities=[(:shared_parameter, :<, syms[end])]
    )
    @test original_constraints.basis_kind == :identified_parameters
    @test reduced_constraints.basis_kind == :identified_parameters
    @test original_constraints.reduced_symbols == reduced_constraints.reduced_symbols
    @test original_constraints.reduced_inequality_C ≈
        reduced_constraints.reduced_inequality_C

    identity_chart = parameter_chart(
        model;
        F=Matrix{Float64}(I, length(syms), length(syms)),
        F0=zeros(length(syms)),
        reduced_symbols=syms,
    )
    @test identity_chart.basis_kind == :provided
    @test identity_chart.original_symbols == syms

end

@testset "Strict physical dominance on a parameter slice" begin
    B = BindingAndCatalysis
    # max(1,x²)=kx has two strict branches for k>1. At k=1 both are tied.
    # The conserved spectator total stays free throughout the slice.
    model = Bnc(; N=zeros(Int, 0, 2), L=[1 0; 0 1],
        Γ=[1 1 -1; 0 0 0], Π=[0 0; 2 0; 1 0],
        F=reshape([0,0,1],3,1), k_sym=[:k], q_sym=[:qX, :w])
    regimes = get_steady_state_regimes(model)
    @test length(regimes) == 2
    @test wKk_symbol(model) == [:w, :k]
    full = parameter_constraints(model)
    tie = parameter_constraints(model; C=[0 1], C0=[0], nullity=1)
    for cell in regimes
        rr = restrict_regime(cell, full)
        @test rr.feasible && rr.full_dim
        @test rr.strict_feasible && rr.strict_asymptotic
        tied = restrict_regime(cell, tie)
        @test tied.feasible && tied.full_dim && tied.dim == 1
        @test tied.boundary_only
        @test !tied.strict_feasible && !tied.strict_asymptotic
    end
    @test isempty(restrict_regimes(regimes, tie; strict_feasible=true))
    raw = restrict_polyhedron(get_polyhedron(first(regimes); chart=:wKk), tie)
    @test isnothing(raw.strict_feasible)
    @test isnothing(raw.strict_asymptotic)
    @test isnothing(raw.boundary_only)

    base_finite_only = B._StrictJointSystem(
        zeros(0, 1),
        zeros(0, 1),
        Float64[],
        zeros(0, 1),
        Float64[],
        reshape([1.0, -1.0], 2, 1),
        [1.0, 1.0],
    )
    zero_fixed_point_equality = B._StrictJointSystem(
        zeros(1, 1),
        zeros(1, 1),
        [0.0],
        zeros(0, 1),
        Float64[],
        reshape([1.0, -1.0], 2, 1),
        [1.0, 1.0],
    )
    redundant_user_constraint = B._StrictJointSystem(
        zeros(0, 1),
        zeros(0, 1),
        Float64[],
        zeros(1, 1),
        [0.0],
        reshape([1.0, -1.0], 2, 1),
        [1.0, 1.0],
    )
    base_status = B._strict_joint_status(base_finite_only)
    zero_equality_status = B._strict_joint_status(zero_fixed_point_equality)
    redundant_user_status = B._strict_joint_status(redundant_user_constraint)
    @test base_status == (; strict_feasible=true, strict_asymptotic=false)
    @test zero_equality_status == base_status
    @test redundant_user_status == base_status

    forced_tie = B._StrictJointSystem(
        zeros(0, 1), zeros(0, 0), Float64[], zeros(0, 0), Float64[], zeros(1, 1), [0.0]
    )
    forced_tie_status = B._strict_joint_status(forced_tie)
    @test !forced_tie_status.strict_feasible
    @test !forced_tie_status.strict_asymptotic
end

@testset "Binding Analysis Constraints Default to qK" begin
    model = minimal_model()
    constraints = parameter_constraints(model; equalities=[:tE => :tS])

    @test constraints.chart == :qK
    @test constraints.compatible
    @test size(constraints.basis, 1) == length(qK_symbol(model))
    @test size(constraints.basis, 2) == length(qK_symbol(model)) - 1
end
