@testset "Summary matrix text remains unchanged" begin
    model = Bnc(; N=[1 1 -1])
    rendered = sprint(BindingAndCatalysis._print_bnc_summary, model)
    actual = filter(split(rendered, '\n')) do line
        startswith(line, "L matrix: ") || startswith(line, "N matrix: ")
    end
    expected = [
        sprint(print, "L matrix: ", model.L),
        sprint(print, "N matrix: ", model.N),
    ]
    @test actual == expected
end

@testset "Exact Symbolics Without Decimal Suffix" begin
    model = minimal_model()
    find_all_regimes!(model)
    exprs = vcat(
        string.(show_condition_qK(model, 4; log_space=false)),
        string.(show_expression_x(model, 1; log_space=false)),
        string.(show_expression_qK(model, 1; log_space=false)),
    )
    @test all(s -> !occursin(".0", s), exprs)

    cat_model = minimal_catalysis_model()
    find_all_regimes!(cat_model)
    find_catalysis_regimes!(cat_model)
    match_regimes!(cat_model)
    regular = first(filter(r -> r.nlt == 0, get_bnc_regimes(cat_model)))
    cat_exprs = vcat(
        string.(show_expression_qcat(regular; log_space=false)),
        string.(show_condition_wKk(regular; log_space=false)),
        string.(show_condition_qKk(regular; log_space=false)),
    )
    @test all(s -> !occursin(".0", s), cat_exprs)
end

@testset "BncRegime Catalysis Dynamics Use Binding Chart" begin
    model = minimal_catalysis_model()
    find_all_regimes!(model)
    find_catalysis_regimes!(model)
    match_regimes!(model)
    rgm = first(
        filter(
            r -> r.nlt == 0 && !is_singular(get_binding_regime(r)), get_bnc_regimes(model)
        ),
    )

    dyn = string.(show_catalysis_dynamics(rgm))
    red = string.(show_catalysis_dynamics(rgm; reduced=true))

    @test any(occursin.(r"tE\*k1|k1\*tE", dyn))
    @test any(occursin.(r"tS\*k2|k2\*tS", dyn))
    @test !any(occursin.(r"(?<!t)E\*k1|k1\*(?<!t)E", dyn))
    @test !any(occursin.(r"(?<!t)S\*k2|k2\*(?<!t)S", dyn))
    @test any(occursin.(r"tE\*k1|k1\*tE", red))
    @test any(occursin.(r"tS\*k2|k2\*tS", red))
end

@testset "Catalysis Dynamics Dispatch Distinguishes Regime Types" begin
    model = offset_catalysis_model()
    find_all_regimes!(model)
    find_catalysis_regimes!(model)
    match_regimes!(model)

    bind = get_regime(model, 1)
    cat = get_catalysis_regime(model, 1; check=true)
    bnc_rgm = first(
        filter(
            r -> r.nlt == 0 && !is_singular(get_binding_regime(r)), get_bnc_regimes(model)
        ),
    )

    bind_dyn = string.(show_catalysis_dynamics(bind))
    cat_dyn = string.(show_catalysis_dynamics(cat))
    bnc_dyn = string.(show_catalysis_dynamics(bnc_rgm))

    @test any(occursin.(r"k2\*tS|tS\*k2", bind_dyn))
    @test any(occursin.("C*k3", cat_dyn))
    @test !any(occursin.(r"k2\*tS|tS\*k2", cat_dyn))
    @test any(occursin.(r"k1\*tE|tE\*k1|k2\*tS|tS\*k2", bnc_dyn))
    @test !any(occursin.("C*k3", bnc_dyn))
end

@testset "SIMO Path Symbolics Smoke" begin
    model = Bnc(; N=[2 1 -1])
    find_all_regimes!(model)
    simo = SIMOPaths(model, 1)
    cond = string(only(show_condition(simo, 1; log_space=false)))
    @test occursin("K", cond)
    @test occursin("q", cond)
    @test occursin(">", cond) || occursin("<", cond) || occursin("~", cond)
end

struct PreviewOnlyPathIDs <: AbstractVector{Int}
    count::Int
    readable::Int
    reads::Vector{Int}
end
Base.size(ids::PreviewOnlyPathIDs) = (ids.count,)
function Base.getindex(ids::PreviewOnlyPathIDs, i::Int)
    checkbounds(ids, i)
    i <= ids.readable || error("The display read beyond the requested ID preview.")
    push!(ids.reads, i)
    return i
end

@testset "Path previews bound rendering before formatting IDs" begin
    huge_ids = PreviewOnlyPathIDs(1_000_000_000, 3, Int[])
    hidden_ids = PreviewOnlyPathIDs(1_000_000_000, 0, Int[])
    text = sprint() do io
        print_paths([collect(1:25), [26]];
                    ids=[huge_ids, hidden_ids], max_rows=1, max_items=3, io)
    end
    @test huge_ids.reads == [1, 2, 3]
    @test isempty(hidden_ids.reads)
    @test occursin("999999997 more IDs", text)
    @test occursin("22 more steps", text)
    @test occursin("1 more rows", text)
    @test ncodeunits(text) < 500

    # Direct printing retains its complete-output default.
    direct = sprint(io -> print_path(collect(1:12); id=collect(1:12), io))
    @test occursin(repr(collect(1:12)), direct)
    @test occursin("11 → 12", direct)
    @test !occursin("more", direct)
end

@testset "SIMO summaries provide bounded previews and complete output" begin
    base = SIMOPaths(minimal_model(), 1)
    repeated_paths = [copy(first(base.rgm_paths)) for _ in 1:25]
    paths = SIMOPaths(base.bn, 1; rgm_paths=repeated_paths)
    original_paths = deepcopy(paths.rgm_paths)

    preview = sprint(io -> summary(paths; io))
    @test occursin("SIMO paths: 25", preview)
    @test count(line -> startswith(line, "Path "), split(preview, '\n')) == 20
    @test occursin("5 more rows", preview)
    @test occursin("full=true", preview)
    @test ncodeunits(preview) < 10_000

    complete = sprint(io -> summary(paths; full=true, max_rows=1, max_items=1, io))
    @test count(line -> startswith(line, "Path "), split(complete, '\n')) == 25
    @test !occursin("more rows", complete)
    @test !occursin("Preview limits", complete)

    ro_preview = sprint(io -> summary_RO_path(paths; observe_x=1, io))
    @test occursin("Reaction-order groups: 1 from 25 paths", ro_preview)
    @test occursin("15 more IDs", ro_preview)
    @test ncodeunits(ro_preview) < 1_000
    ro_complete = sprint(io -> summary_RO_path(paths; observe_x=1, full=true, io))
    @test occursin(repr(collect(1:25)), ro_complete)
    @test !occursin("more IDs", ro_complete)

    zero_rows = sprint(io -> summary(paths; max_rows=0, io))
    @test occursin("25 more rows", zero_rows)
    @test !any(line -> startswith(line, "Path "), split(zero_rows, '\n'))
    @test_throws ArgumentError summary(paths; max_rows=-1, io=devnull)
    @test_throws ArgumentError summary_RO_path(paths; observe_x=1, max_items=-1, io=devnull)
    @test paths.rgm_paths == original_paths
    @test !any(paths.path_volume_is_calc)
end
