@testset "ExactLogExpr mixed muladd" begin
    x = ExactLogExpr(2//3, Dict(2 => 1//2, 3 => -2//5))
    y = ExactLogExpr(-1//7, Dict(2 => -3//4, 5 => 2//3))

    for c in (0, -2, 3//5, 0//1), accumulator in (y, 2, -5//7)
        z = accumulator isa ExactLogExpr ? accumulator : ExactLogExpr(accumulator)
        # Assemble the expected coefficients with ordinary rational arithmetic.
        primes = union(keys(x.coeffs), keys(z.coeffs))
        expected = ExactLogExpr(
            c * x.constant + z.constant,
            Dict(p => c * get(x.coeffs, p, 0//1) + get(z.coeffs, p, 0//1) for p in primes),
        )

        @test muladd(c, x, accumulator) isa ExactLogExpr
        @test muladd(c, x, accumulator) == expected
        @test muladd(x, c, accumulator) isa ExactLogExpr
        @test muladd(x, c, accumulator) == expected
    end

    @test iszero(muladd(-1, x, x))
    @test iszero(muladd(x, -1//1, x))
end

@testset "ExactLogExpr sparse matrix products" begin
    x = ExactLogExpr[
        ExactLogExpr(2//3, Dict(2 => 1//2, 3 => -2//5)),
        ExactLogExpr(-1//7, Dict(2 => -3//4, 5 => 2//3)),
        ExactLogExpr(5//6, Dict(3 => 1//3, 5 => -1//2)),
    ]
    rational_matrix = Rational{Int}[
        0 -3//2 2//3
        5//4 0 -2
        -1//3 4//5 0
        0 0 0
    ]
    integer_matrix = [
        0 -3 2
        5 0 -2
        -1 4 0
        0 0 0
    ]

    # Hand-computed constants and log coefficients are independent of matrix kernels.
    rational_expected = ExactLogExpr[
        ExactLogExpr(97//126, Dict(2 => 9//8, 3 => 2//9, 5 => -4//3)),
        ExactLogExpr(-5//6, Dict(2 => 5//8, 3 => -7//6, 5 => 1//1)),
        ExactLogExpr(-106//315, Dict(2 => -23//30, 3 => 2//15, 5 => 8//15)),
        0,
    ]
    integer_expected = ExactLogExpr[
        ExactLogExpr(44//21, Dict(2 => 9//4, 3 => 2//3, 5 => -3//1)),
        ExactLogExpr(5//3, Dict(2 => 5//2, 3 => -8//3, 5 => 1//1)),
        ExactLogExpr(-26//21, Dict(2 => -7//2, 3 => 2//5, 5 => 8//3)),
        0,
    ]

    rational_scaled_expected = ExactLogExpr[
        ExactLogExpr(179//756, Dict(2 => -3//4, 3 => -4//27, 5 => 8//9)),
        ExactLogExpr(-17//18, Dict(2 => -5//12, 3 => 7//9, 5 => -2//3)),
        ExactLogExpr(9353//3780, Dict(2 => 23//45, 3 => -4//45, 5 => -16//45)),
        -3,
    ]
    integer_scaled_expected = ExactLogExpr[
        ExactLogExpr(-25//21, Dict(2 => -9//2, 3 => -4//3, 5 => 6//1)),
        ExactLogExpr(-28//3, Dict(2 => -5//1, 3 => 16//3, 5 => -2//1)),
        ExactLogExpr(241//21, Dict(2 => 7//1, 3 => -4//5, 5 => -16//3)),
        -12,
    ]

    for (A, expected, scaled_expected, α, β) in (
        (rational_matrix, rational_expected, rational_scaled_expected, -2//3, 3//4),
        (integer_matrix, integer_expected, integer_scaled_expected, -2, 3),
    )
        for matrix in (A, sparse(A))
            result = matrix * x
            @test eltype(result) === ExactLogExpr
            @test result == expected

            destination = fill(zero(ExactLogExpr), size(A, 1))
            @test mul!(destination, matrix, x) === destination
            @test destination == expected

            destination = ExactLogExpr[1, -2, 3, -4]
            @test mul!(destination, matrix, x, α, β) === destination
            @test destination == scaled_expected

            @test mul!(destination, matrix, x, zero(α), zero(β)) === destination
            @test all(iszero, destination)
        end
    end
end
