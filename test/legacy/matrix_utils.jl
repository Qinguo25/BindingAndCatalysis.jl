@testset "Top-row perturbation indices" begin
    A = sparse([
        0.0 1.0 0.0
        1.0 0.0 0.0
        0.0 0.0 1.0
    ])

    idxs = BindingAndCatalysis.diag_indices(A, 2)
    @test length(idxs) == 2

    kept = copy(A)
    keep_mask = falses(length(kept.nzval))
    keep_mask[idxs] .= true
    for col in axes(kept, 2)
        for nzidx in kept.colptr[col]:(kept.colptr[col + 1] - 1)
            if kept.rowval[nzidx] <= 2 && !keep_mask[nzidx]
                kept.nzval[nzidx] = 0
            end
        end
    end
    dropzeros!(kept)

    @test rank(Matrix(kept)) == 3
    @test sort([A.rowval[idx] => findfirst(>(idx), A.colptr) - 1 for idx in idxs]) == [1 => 2, 2 => 1]
    @test isempty(BindingAndCatalysis.diag_indices(A, 0))
    @test_throws ArgumentError BindingAndCatalysis.diag_indices(spzeros(2, 2), 2)
end

@testset "Row and column matrix mapping" begin
    M = [1 2 3; 4 5 6]
    summarize(v) = [sum(v), maximum(v)]
    blas_threads = BLAS.get_num_threads()
    for multithread in (false, true)
        @test BindingAndCatalysis.matrix_iter(summarize, M; byrow=true, multithread) ==
            [6 3; 15 6]
        @test BindingAndCatalysis.matrix_iter(summarize, M; byrow=false, multithread) ==
            [5 7 9; 4 5 6]
        @test BLAS.get_num_threads() == blas_threads
    end
    try
        BLAS.set_num_threads(2)
        configured_threads = BLAS.get_num_threads()
        observed = BindingAndCatalysis.matrix_iter(_ -> [BLAS.get_num_threads()], M)
        @test all(==(configured_threads), observed)
    finally
        BLAS.set_num_threads(blas_threads)
    end
    for byrow in (false, true)
        empty_input = byrow ? zeros(0, 3) : zeros(3, 0)
        result = BindingAndCatalysis.matrix_iter(summarize, empty_input; byrow)
        @test size(result) == (0, 0)
        @test eltype(result) == Any
    end
end
