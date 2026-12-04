# From the repository root:
#   julia --project=. --threads=1 docs/examples/linear_control.jl
using BindingAndCatalysis
using LinearAlgebra

model = Bnc(
    N=[1 0 1 -1 0; 0 1 1 0 -1],
    L=[1 0 0 1 0; 0 1 0 0 1; 0 0 1 1 1],
    x_sym=[:S,:P,:E,:C1,:C2], q_sym=[:qS,:qP,:qE], K_sym=[:K1,:K2],
)
update_catalysis!(model;
    Γ=[1 -1;-1 1], Π=[1 0;0 1], x_picked=[:C1,:C2],
    q_picked=[:qP,:qS], qcat=[:qP], w_sym=[:qTS], k_sym=[:k1,:k2])

regime = first(get_dynamic_regimes(model;singular=false,stable=true))
ctrl = linear_control_model(regime;input=:all,output=:x)
@assert size(ctrl.A) == (1,1)
@assert size(ctrl.B) == (1,6)
@assert size(ctrl.C) == (5,1)
@assert size(ctrl.D) == (5,6)
@assert isapprox(ctrl.A,get_H_bd(regime);atol=1e-10)
@assert ctrl.stable

slower = linear_control_model(regime;input=:all,output=:x,timescale=[2.0])
@assert isapprox(slower.A,ctrl.A/2;atol=1e-10)
@assert isapprox(slower.B,ctrl.B/2;atol=1e-10)
dc = ctrl.D - ctrl.C*(ctrl.A \ ctrl.B)
@assert isapprox(steady_state_gain(ctrl),dc;atol=1e-10)
@assert isapprox(steady_state_gain(slower),dc;atol=1e-10)
W = controllability_gramian(ctrl)
@assert norm(ctrl.A*W+W*ctrl.A'+ctrl.B*ctrl.B',Inf) < 1e-8

println("state / input / output order = ", (q_cat_symbol(model),ctrl.input,ctrl.output))
println("A/B/C/D sizes = ", size.((ctrl.A,ctrl.B,ctrl.C,ctrl.D)))
println("normalized A = ", ctrl.A, "; timescale=2 A = ", slower.A)
println("Hurwitz stable / H_bd source = ", (ctrl.stable,ctrl.hbd_source))
println("DC gain size / Gramian = ", (size(dc),W))
