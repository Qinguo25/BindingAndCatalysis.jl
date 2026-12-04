# Each original total has one inflow and one outflow. H specifies the
# difference between the exponent rows of those two rates, in species order.
function _paired_flux_model(H; N=zeros(Int,0,size(H,2)), L=Matrix{Int}(I,size(H)...))
    s = size(H,1)
    identity = Matrix{Int}(I,s,s)
    return Bnc(; N, L, Γ=hcat(identity,-identity), Π=vcat(max.(H,0),max.(-H,0)))
end

@testset "Oriented scalar stability with a shared dominant complex" begin
    # A+B ⇌ C, w=A+B+2C. At K=.01 and w=202, A=B=1 and C=100.
    # The qA and w rows of the old chart both choose C, but the physical
    # steady-state regime is regular. d=qA-qB=A-B is a coordinate on the leaf.
    for (orders, label) in (([0 1 0;1 0 0], :stable), ([2 1 0;1 2 0], :unstable))
        # In the first case d'=-2d; in the second d'=2ABd.
        inputs = (; N=[1 1 -1], L=[1 0 1;0 1 1], q_sym=[:qA,:qB],
            Γ=[-1 1 -1;1 -1 1], Π=vcat([1 0 0],orders), w_sym=[:total])
        for chart in (nothing, [:qA], [:qB])
            model = Bnc(; inputs..., qcat=chart, active_fluxes=[2,3])
            cell = only(filter(r -> r.w_perm == [3], get_bnc_regimes(model)))
            @test !is_singular(cell) && regime_stability(cell) === label
            if !isnothing(chart)
                @test is_singular(get_binding_regime(model, [3,3]))
            end
        end
        # Removing the inactive input column physically gives the same label.
        reduced = Bnc(; inputs..., Γ=inputs.Γ[:,2:3], Π=orders)
        @test regime_stability(only(filter(r -> r.w_perm == [3], get_bnc_regimes(reduced)))) === label
    end

    no_flux = Bnc(; N=zeros(Int,0,1), L=ones(Int,1,1), Γ=[1 -1],
        Π=reshape([0,1],2,1), active_fluxes=Int[])
    @test regime_stability(only(get_bnc_regimes(no_flux))) === :stable
    binding_only = Bnc(; N=[1 1 -1], L=[1 0 1;0 1 1], Γ=[1 -1; -1 1],
        Π=[1 0 0;0 1 0], active_fluxes=Int[])
    tied = only(filter(r -> r.w_perm == [3,3], get_bnc_regimes(binding_only)))
    @test is_singular(tied) && regime_stability(tied) === :stable
end

@testset "Two-dimensional stability includes every binding endpoint" begin
    N, L = [1 1 -1], [1 0 1;0 1 1]
    # For uncoupled constant inflows and linear A,B outflows, the inverse
    # balance rows for A,B,C are (-1,0), (0,-1), (-1,-1). Both diagonal
    # intervals stay negative, even though choosing C twice is singular.
    for (H, expected) in (([-1 0 0;0 -1 0], :stable), ([1 0 0;0 1 0], :unstable),
                          ([-1 0 0;0 1 0], :unstable),
                          ([-1 -3 0;1 2 0], :unknown))
        # In the final example the B/C choices yield -1 and +2 on diagonal 2.
        model = _paired_flux_model(H; N, L)
        cell = only(get_bnc_regimes(model))
        @test regime_stability(cell) === expected
        for label in (:stable,:unstable,:unknown)
            matches = get_bnc_regimes(model; stability=label)
            @test matches == (label === expected ? [cell] : [])
            @test n_bnc_regimes(model; stability=label) == length(matches)
        end
    end
    # A retained cell still uses the original binding rows after its owner
    # reorders the dynamic totals. Swapping just those rows reverses a determinant.
    model = _paired_flux_model([-1 0;0 -1])
    old_cell = only(get_bnc_regimes(model))
    update_catalysis!(model; Γ=[1 0 -1 0;0 1 0 -1], Π=[0 0;0 0;1 0;0 1], qcat=[2,1])
    @test regime_stability(old_cell) === :stable
    @test regime_stability(only(get_bnc_regimes(model))) === :stable

    center = only(get_bnc_regimes(_paired_flux_model([0 -1;1 0])))
    @test regime_stability(center) === :unknown

    unsupported = _paired_flux_model([-1 0 0;0 -1 0]; N, L=[1 0 1;0 2 1])
    @test regime_stability(only(get_bnc_regimes(unsupported))) === :unknown  # N*L' ≠ 0
end

@testset "Higher-dimensional stability uses a common diagonal certificate" begin
    # H⁻¹ has an off-diagonal 4. P=diag(1,8,1) works although P=I fails.
    model = _paired_flux_model([-1 -4 0;0 -1 0;0 0 -1])
    cell = only(get_bnc_regimes(model))
    @test regime_stability(cell; max_vertices=1) === :stable
    @test regime_stability(cell; max_vertices=0) === :unknown
    @test only(get_bnc_regimes(model; stability=:unknown, max_vertices=0)) === cell
    @test_throws ArgumentError regime_stability(cell; max_vertices=-1)
    @test_throws ArgumentError get_bnc_regimes(model; stability=:other)
    @test_throws ArgumentError get_bnc_regimes(model; stable=true)

    mixed = _paired_flux_model([1 2 0;-2 -1 0;0 0 -1])
    @test regime_stability(only(get_bnc_regimes(mixed))) === :unknown
    singular = only(get_bnc_regimes(_paired_flux_model([-1 0 0;0 -1 0;0 0 0])))
    @test is_singular(singular) && regime_stability(singular) === :unknown

    common = BindingAndCatalysis.DStable._common_diagonal_certificate
    U = Rational{BigInt}[-1 4 0;0 -1 4;0 0 -1;-1 3 0]
    supports = [[1,4],[2],[3]]
    @test common(U, supports, 2)
    @test !common(U, supports, 1)

    # Each 2×2 vertex (with the independent third mode) is Hurwitz.
    # Two triangular vertices require p₂/p₁>25/4 and <4/25, respectively.
    U = Rational{BigInt}[-1 5 0;0 -1 0;-1 0 0;-5 -1 0;0 0 -1]
    @test !common(U, [[1,3],[2,4],[5]], 4)
end
