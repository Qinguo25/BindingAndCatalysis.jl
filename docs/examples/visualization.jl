# From the repository root, after instantiating the Examples environment:
#   julia --project=Examples --threads=1 docs/examples/visualization.jl /tmp/bnc-figures
using CairoMakie, GraphMakie, ImageFiltering
using BindingAndCatalysis

output_directory = isempty(ARGS) ? mktempdir() : abspath(first(ARGS))
mkpath(output_directory)
binding = Bnc(
    N=[1 1 -1], L=[1 0 1;0 1 1],
    x_sym=[:S,:E,:C],q_sym=[:qS,:qE],K_sym=[:K])

graph_figure, graph_axis, graph_plot = draw_graph(get_regimes_graph!(binding);chart=:qK)
save(joinpath(output_directory,"binding_graph.png"),graph_figure)

partition_figure, partition_axis, partition_data = plot_binding_regime_partition(binding;
    axes=[:qS,:qE],fixed=Dict(:K=>-1.0),ranges=(-3.0,1.0),n=32,chart=:x)
@assert size(partition_data.values) == (32,32)
partition_axis.xlabel = "log10(qS)"
partition_axis.ylabel = "log10(qE)"
save(joinpath(output_directory,"binding_partition.png"),partition_figure)

simo_figure, simo_axis = SIMO_plot(binding,[-1.0,-1.0],:qS;
    observe_x=[:S,:C],start=-3.0,stop=3.0,npoints=64,show_regime_label=true)
simo_axis.xlabel = "log10(qS)"
simo_axis.ylabel = "log10(x)"
save(joinpath(output_directory,"binding_simo.png"),simo_figure)

catalytic = Bnc(
    N=[1 0 1 -1 0;0 1 1 0 -1],
    L=[1 0 0 1 0;0 1 0 0 1;0 0 1 1 1],
    x_sym=[:S,:P,:E,:C1,:C2],q_sym=[:qS,:qP,:qE],K_sym=[:K1,:K2])
update_catalysis!(catalytic;
    Γ=[1 -1;-1 1],Π=[1 0;0 1],x_picked=[:C1,:C2],q_picked=[:qP,:qS],
    qcat=[:qP],w_sym=[:qTS],k_sym=[:k1,:k2])
root_figure, root_axis, root_data = plot_qcat_slice_with_flux(catalytic;
    wKk=[0.0,-1.0,-1.0,-1.0,0.0,0.0],ranges=(-2.0,-0.01),n=64,chart=:x)
root_axis.xlabel = "log10(qP)"
root_axis.ylabel = "scaled dqP/dt"
@assert !isempty(root_data.fixed_points)
for point in root_data.fixed_points
    qP = exp10(point.logqcat[1])
    logqK = [log10(qP),0.0,-1.0,-1.0,-1.0]
    logx = qK2x(catalytic,logqK;input=:log,output=:log)
    x = exp10.(logx)
    @assert maximum(abs.(qK2x_residual(catalytic,logx,logqK;input=:log))) < 1e-7
    @assert abs(x[4]-x[5]) < 1e-6 # k1=k2=1, so dqP/dt=C1-C2
end
save(joinpath(output_directory,"catalysis_flux_roots.png"),root_figure)

println("saved figures in ",output_directory)
println("partition values size = ",size(partition_data.values))
println("numeric finite roots = ",root_data.fixed_points)
