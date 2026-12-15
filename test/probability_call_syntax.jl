@testitem "slic: a Stan separator in a probability call shows the comma form" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    for (definition, correction) in (
        (:(@deffun @lpxf bad_lpdf(y::real, mu::real, s::real)::real = normal_lpdf(y | mu, s)),
            "normal_lpdf(y, mu, s)"),
        (:(@deffun @lpxf bad_lpdf(y::vector[n], mu::real, s::real)::real = normal_lpdf(y | mu, s)),
            "normal_lpdf(y, mu, s)"),
        (:(@deffun bad(y::int, p::real) = bernoulli_lpmf(y | p)),
            "bernoulli_lpmf(y, p)"),
        (:(@deffun bad(y::vector[n], mu, x, s) = normal_lcdf(y[1] | mu + x, exp(s))),
            "normal_lcdf(y[1], mu + x, exp(s))"),
        (:(@deffun bad(y, mu, s) = MyFamily.custom_lpdf(y | mu, s)),
            "MyFamily.custom_lpdf(y, mu, s)"),
    )
        @test_throws ["Use commas", "`$correction`", "inserts `|`"] macroexpand(@__MODULE__, definition)
    end
    # Decision 1w4xf49 keeps commas as the sole authoring syntax in both macros.
    model = @slic (; y = 0.25) begin
        mu ~ std_normal()
        lp = normal_lpdf(y | mu, 1.0)
    end
    @test_throws ["Use commas", "normal_lpdf(y, mu, 1.0)"] stan_code(model)

    # Only the first argument of a probability call can contain the separator.
    for body in (:(helper(x | y)), :(normal_lpdf(helper(x | y), mu, s)),
                 :(normal_lpdf(x, y | z, s)), :(bernoulli_lpmf(x || y, p)))
        @test macroexpand(@__MODULE__, :(@deffun keep(x, y, z, mu, s, p) = $body)) isa Expr
    end
end

@testitem "slic: Stan gets one separator for scalar and vector density calls" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports] begin
    @deffun begin
        @lpxf withcomma_lpdf(y::real, mu::real, s::real)::real = normal_lpdf(y, mu, s)
        withcomma_lpdf(y::vector[n], mu::real, s::real)::real = normal_lpdf(y, mu, s)
    end
    for y in (0.25, [0.25, -0.5])
        model = @slic (; y) begin
            mu ~ std_normal()
            result = withcomma_lpdf(y, mu, 1.0)
        end
        code = stan_code(model)
        @test occursin("normal_lpdf(y | mu, s)", code)
        @test stanc_check(code; warn_pedantic=false).ok
    end
end
