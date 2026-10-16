@testset "Weighted Binding and Birth-Death Dominance Labels" begin
    B = BindingAndCatalysis
    binding_model = Bnc(; N=[2 1 -1])
    binding_labels = dominance_labels.(get_binding_regimes(binding_model))
    @test any(entry.coefficient > 1 for labels in binding_labels for entry in labels.q)
    for labels in binding_labels
        @test isnothing(labels.catalysis_index)
        @test isnothing(labels.catalysis_perm)
        @test isempty(labels.f_plus) && isempty(labels.f_minus)
        @test length(labels.q) == binding_model.d
        for entry in labels.q
            @test iszero(B.Symbolics.simplify(entry.expression - entry.coefficient * entry.source))
            @test occursin(" ≃ ", entry.text)
            @test !occursin(".0", entry.text)
            @test !occursin("//1", entry.text)
        end
    end

    model = offset_catalysis_model()
    cat_regimes = get_catalysis_regimes(model)
    cat = only(filter(rgm -> get_catalysis_perm(rgm)[1] == 1, cat_regimes))
    labels = dominance_labels(cat)
    @test isempty(labels.q)
    @test isnothing(labels.binding_index)
    @test labels.catalysis_index == get_idx(cat)
    @test length(labels.f_plus) == length(labels.f_minus) == 1
    @test only(labels.f_plus).coefficient == 2
    @test only(labels.f_minus).coefficient == 1
    @test only(labels.f_plus).source_index == 1
    @test only(labels.f_minus).source_index == 3
    @test iszero(B.Symbolics.simplify(only(labels.f_plus).expression - 2v_sym(model)[1]))
    @test occursin("f⁺", only(labels.f_plus).text)
    @test occursin("f⁻", only(labels.f_minus).text)
    @test all(entry -> occursin(" ≃ ", entry.text), [labels.f_plus; labels.f_minus])
    @test all(entry -> !occursin(".0", entry.text), [labels.f_plus; labels.f_minus])
    @test all(entry -> !occursin("//1", entry.text), [labels.f_plus; labels.f_minus])

    original_perm = get_catalysis_perm(cat)
    labels.catalysis_perm[1] = 99
    @test get_catalysis_perm(cat) == original_perm

    match_regimes!(model; warn_singular_propagation=false)
    combined = get_bnc_regime(model, 1, get_idx(cat))
    joint = dominance_labels(combined)
    @test joint.binding_index == get_idx(get_binding_regime(combined))
    @test joint.catalysis_index == get_idx(cat)
    @test joint.binding_perm == get_binding_perm(combined)
    @test joint.catalysis_perm == get_catalysis_perm(combined)
    @test length(joint.q) == model.d
    @test only(joint.f_plus).coefficient == 2
    @test joint.q == dominance_labels(get_binding_regime(combined)).q
    @test joint.f_plus == dominance_labels(cat).f_plus
    @test joint.f_minus == dominance_labels(cat).f_minus

    # Labels describe each supplied regime, so neither side of a tie is selected.
    @test length(unique(only(dominance_labels(rgm).f_plus).source_index for rgm in cat_regimes)) == 2
end
