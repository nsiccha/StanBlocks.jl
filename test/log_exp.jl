@testsnippet LogExpJuliaFixtures begin
    using StanBlocks
    @deffun @juliacompat softplus_value(x) = log1p_exp(x)
    @deffun @juliacompat log_logistic_value(x) = log_inv_logit(x)
    @deffun @juliacompat log_complement_value(x) = log1m_exp(x)
end

@testitem "slic: log-exp Julia builtins preserve values and containers" tags=[:slic, :regression] setup=[LogExpJuliaFixtures] begin
    using StanBlocks.StaticArrays: SVector

    # Independent high-precision formulas check the public Julia call path,
    # including the branch joins and tails where naive Float64 formulas fail.
    setprecision(BigFloat, 256) do
        for T in (Float16, Float32, Float64)
            points = T[-1000, -100, -40, -18, -1, -log(2), -0.0, 0.0, 1, 18, 33.3, 37, 100, 1000]
            append!(points, [prevfloat(zero(T)), nextfloat(zero(T))])
            for (f, ref) in ((softplus_value, x -> log1p(exp(x))),
                             (log_logistic_value, x -> -log1p(exp(-x))))
                expected = T[ref(BigFloat(x)) for x in points]
                @test all(isapprox.(f.(points), expected; rtol=4eps(T), atol=0))
                @test eltype(f.(points)) === T
                for x in (points, points', reshape(points, 2, 8), SVector{16}(points))
                    before = copy(x)
                    @test f(x) ≈ reshape(expected, size(x)) rtol=4eps(T) atol=0
                    @test x == before
                    @test size(f(x)) == size(x)
                end
                @test isnan(f(T(NaN)))
            end
            negative = T[-1000, -100, -1, prevfloat(T(-log(2))), T(-log(2)), nextfloat(T(-log(2))), -eps(T)]
            expected = T[log(-expm1(BigFloat(x))) for x in negative]
            @test log_complement_value(negative) ≈ expected rtol=4eps(T) atol=0
            @test log_complement_value(T(-Inf)) == 0
            @test log_complement_value(zero(T)) == -Inf
            @test log_complement_value(-zero(T)) == -Inf
            @test isnan(log_complement_value(T(NaN)))
            @test_throws DomainError log_complement_value(one(T))
            @test softplus_value(T(-Inf)) == 0
            @test softplus_value(T(Inf)) == Inf
            @test log_logistic_value(T(-Inf)) == -Inf
            @test log_logistic_value(T(Inf)) == 0
        end
        for x in (-10, 0, 10)
            @test softplus_value(x) ≈ Float64(log1p(exp(BigFloat(x))))
            @test log_logistic_value(x) ≈ Float64(-log1p(exp(-BigFloat(x))))
        end
        for x in BigFloat.((-100, -1, 0, 1, 100))
            @test softplus_value(x) ≈ log1p(exp(x))
            @test log_logistic_value(x) ≈ -log1p(exp(-x))
        end
    end

    model = @slic begin
        x ~ normal(0, 1)
        a = softplus_value(x)
        b = log_logistic_value(x)
        c = log_complement_value(-exp(x))
    end
    code = stan_code(model)
    @test occursin("log1p_exp(", code)
    @test occursin("log_inv_logit(", code)
    @test occursin("log1m_exp(", code)
end

@testitem "slic: log-exp Julia builtins have analytic first derivatives" tags=[:slic, :ad, :regression] setup=[LogExpJuliaFixtures, EnzymeGradient] begin
    for (f, derivative, points) in (
            (softplus_value, x -> inv(1 + exp(-x)), [-100.0, -37, -18, -1, -eps(), -0.0, 0.0, eps(), 1, 18, 33.3, 37, 100]),
            (log_logistic_value, x -> inv(1 + exp(x)), [-100.0, -37, -18, -1, -eps(), -0.0, 0.0, eps(), 1, 18, 33.3, 37, 100]),
            (log_complement_value, x -> -inv(expm1(-x)), [-100.0, -37, -1, prevfloat(-log(2)), -log(2), nextfloat(-log(2)), -eps()]))
        if f !== log_complement_value
            # Float64 LogExpFunctions approximation joins; loglogistic
            # evaluates log1pexp at the negated argument.
            for b in (-36.7368005696771, 18.021826694558577, 33.23111882352963)
                join = f === softplus_value ? b : -b
                append!(points, [prevfloat(join), join, nextfloat(join)])
            end
        end
        expected = Float64[derivative(BigFloat(x)) for x in points]
        for (x, dx) in zip(points, expected)
            value, (actual,) = gradient(f, x)
            @test value == f(x)
            @test actual ≈ dx rtol=2e-14 atol=0
        end
        value, (actual,) = gradient(x -> sum(f(x)), points)
        @test value ≈ sum(f(points)) rtol=4eps() # the order of adding may differ
        @test actual ≈ expected rtol=2e-14 atol=0
    end
end
