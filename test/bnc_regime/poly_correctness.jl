@testset "BNC Polyhedral Condition Correctness" begin
    B = BindingAndCatalysis

    @testset "condition blocks keep equalities first" begin
        C_bind = sparse([1.0 0.0; -1.0 0.0])
        C0_bind = [0.0, 1.0]
        C_cat = sparse([0.0 1.0; 0.0 -1.0])
        C0_cat = [0.0, 1.0]

        C, C0, nlt = B._stack_conditions(
            (C_bind, C0_bind, 0), (C_cat, C0_cat, 1)
        )

        @test nlt == 1
        @test Matrix(C) == [0.0 1.0; 1.0 0.0; -1.0 0.0; 0.0 -1.0]
        @test C0 == [0.0, 0.0, 1.0, 1.0]

        C_redundant, C0_redundant, nlt_redundant = B._stack_conditions(
            (sparse([1.0 0.0]), [2.0], 1),
            (sparse([2.0 0.0; 0.0 1.0]), [4.0, 3.0], 2),
        )
        @test nlt_redundant == 2
        @test rank(Matrix(C_redundant[1:nlt_redundant, :])) == nlt_redundant
        @test C0_redundant == [2.0, 3.0]

        C_empty, C0_empty, nlt_empty = B._stack_conditions(
            (sparse([1.0 0.0]), [0.0], 1),
            (sparse([1.0 0.0]), [1.0], 1),
        )
        @test nlt_empty == 0
        @test isempty(get_polyhedron(C_empty, C0_empty, nlt_empty))

        C_exact_empty, C0_exact_empty, nlt_exact_empty = B._stack_conditions(
            (sparse(reshape([1//1], 1, 1)), [0//1], 1),
            (sparse(reshape([1//1], 1, 1)), [1//10^12], 1),
        )
        @test nlt_exact_empty == 0
        @test isempty(get_polyhedron(C_exact_empty, C0_exact_empty, nlt_exact_empty))

        C_canonical, C0_canonical, nlt_canonical = B._maybe_remove_h_redundancy(
            C_exact_empty,
            C0_exact_empty,
            nlt_exact_empty;
            remove_h_redundancy=true,
        )
        @test nlt_canonical == 0
        @test size(C_canonical, 1) == 1
        @test C0_canonical == [-1//1]
    end
    @testset "empty polyhedra have an explicit infeasible status" begin
        empty_poly = get_polyhedron(spzeros(Float64, 1, 2), [-1.0], 0)
        status = B._poly_dim_status(empty_poly)
        @test status.feasible === false
        @test status.dim == -1
        @test status.full_dim === false
    end
end
