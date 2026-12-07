@testset "Weighted Binding and Physical Flux Dominance Labels" begin
    B = BindingAndCatalysis
    binding_model = Bnc(; N=[2 1 -1])
    binding_labels = dominance_labels.(get_binding_regimes(binding_model))
    @test any(entry.coefficient > 1 for labels in binding_labels for entry in labels.q)
    for labels in binding_labels
        @test length(labels.q) == binding_model.d
        for entry in labels.q
            @test iszero(B.Symbolics.simplify(entry.expression - entry.coefficient * entry.source))
            @test occursin(" ≃ ", entry.text)
            @test !occursin(".0", entry.text)
            @test !occursin("//1", entry.text)
        end
    end

    model = offset_catalysis_model()
    cells = get_steady_state_regimes(model)
    labels = dominance_labels(first(filter(r -> r.flux_pos == [1], cells)))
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

    @test Set(only(dominance_labels(r).f_plus).source_index for r in cells) == Set([1,2])
end
