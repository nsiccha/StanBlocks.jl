@testitem "slic: matrix_exp preserves separated rates and their coupling" tags=[:slic, :regression] setup=[JuliaCompatMatrixADFixtures] begin
    using StanBlocks.LinearAlgebra: Diagonal
    using StanBlocks.StaticArrays: SMatrix

    allocated(A) = (ad_exp_matrix(A, 1.0); @allocated ad_exp_matrix(A, 1.0))
    function check(A, expected)
        before = copy(A)
        E = ad_exp_matrix(A, 1.0)
        @test typeof(E) === typeof(A)
        @test A == before
        # Check each entry relatively, including couplings much smaller than eps().
        @test all(isapprox.(E, expected; rtol=1e-12, atol=0))
    end
    function check_both(A, expected)
        check(A, expected)
        check(SMatrix{size(A)...}(A), expected)
    end

    for r in (2.0, 2.0^70)
        rates = [-1.0, -r, -2.0]
        check_both(Matrix(Diagonal(rates)), Diagonal(exp.(rates)))
    end
    # Keeping only exp(A) - I throughout would round exp(-40) to zero.
    check_both([-40.0 0.0; 0.0 -2.0^70], Diagonal([exp(-40.0), 0.0]))

    # Successive divided differences give all three off-diagonal entries.
    # The path through the fast middle state contributes at order one.
    for r in (3.0, 2.0^30, 2.0^70)
        A = [-1.0 r 0.0; 0.0 -r 1.0; 0.0 0.0 -2.0]
        a, b, c = exp(-1.0), exp(-r), exp(-2.0)
        u, v = r * (a - b) / (r - 1), (c - b) / (r - 2)
        check_both(A, [a u (u - r*v); 0.0 b v; 0.0 0.0 c])
        @test allocated(SMatrix{3,3}(A)) == 0
    end

    # Two-way coupling. The eigenvalues are -λ and -μ, with λμ = r.
    r = 2.0^70
    gap = hypot(r, 2.0)
    μ = (r + 2 + gap) / 2
    λ = r / μ
    # exp(-μ) underflows, leaving just the slow spectral projector.
    check_both([-2.0 r; 1.0 -r], (exp(-λ) / gap) * [(μ - 2) r; 1.0 (2 - λ)])
end

@testitem "slic: matrix_exp differentiates separated rates" tags=[:slic, :ad, :regression] setup=[JuliaCompatMatrixADFixtures, EnzymeGradient] begin
    using StanBlocks.StaticArrays: SMatrix

    function check_derivative(A)
        value(t) = ad_exp_matrix(A, t)[1, 3]
        y, (dy,) = gradient(value, 1.0)
        # At r = 2^70, r/(r-1) and r/(r-2) both round to 1.
        # The (1,3) entry is exp(-t) - exp(-2t) to working precision.
        @test y ≈ exp(-1.0) - exp(-2.0) rtol=1e-12
        @test dy ≈ 2 * exp(-2.0) - exp(-1.0) rtol=1e-12
    end
    r = 2.0^70
    A = [-1.0 r 0.0; 0.0 -r 1.0; 0.0 0.0 -2.0]
    check_derivative(A)
    check_derivative(SMatrix{3,3}(A))
end
