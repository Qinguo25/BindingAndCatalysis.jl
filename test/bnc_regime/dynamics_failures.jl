@testset "Trajectory initialization validates physical totals" begin
    # q1=x1+x2 must be larger than q2=x1 at a positive equilibrium.
    model = Bnc(; L=[1 1 0;1 0 0], N=[0 0 1], q_sym=[:q1,:q2],
        Γ=[1 -1], Π=[1 0 0;0 1 0], q_picked=[:q1])
    settings = (; K=[1.], k=ones(2), tspan=(0.,0.01), saveat=[0.,0.01])
    # Newton can reject these totals through its residual check or a singular Jacobian.
    failure = Union{ErrorException,LinearAlgebra.SingularException}
    @test_throws failure simulate_catalysis_trajectory(model; q0=[0.1,1.], settings...)
    for init in ((; q0=[1.]), (; x0=ones(2)), (; q0=[1.,0.]),
        (; q0=[1.,NaN]), (; q0=[2.,1.], x0=ones(3)))
        @test_throws ArgumentError simulate_catalysis_trajectory(model; init..., settings...)
    end
end
