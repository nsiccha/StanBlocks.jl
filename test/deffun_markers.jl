@testitem "slic: @deffun markers wrap one definition or block" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    # The markers take one definition or one block (decision 00htntg).
    # A comma list used to lose every definition after the first.
    for (ex, marker, count) in (
        (:(@deffun @juliacompat(f(x) = x, g(x) = x)), "@juliacompat", 2),
        (:(@deffun @stanonly()), "@stanonly", 0),
        (:(@deffun begin
            @juliacompat()
        end), "@juliacompat", 0),
        (:(@deffun @juliacompat begin
            StanBlocks.@stanonly(f(x) = x, g(x) = x)
        end), "@stanonly", 2),
    )
        @test_throws [marker, "got $count", "begin … end"] macroexpand(@__MODULE__, ex)
    end

    # ValueUDF accepts a vector of individually marked overloads.
    scalar_def = :(@stanonly shift(x::real) = x + 1.0)
    vector_def = :(@stanonly shift(x::vector[n]) = x)
    @test length(ValueUDF(:shift, [scalar_def, vector_def], @__MODULE__).overloads) == 2
    pair = :(@stanonly(shift(x::real) = x + 1.0, shift(x::vector[n]) = x))
    @test_throws ["@stanonly", "vector"] ValueUDF(:shift, pair, @__MODULE__)
end

@testitem "slic: a mixed @deffun group keeps both Stan functions" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports] begin
    @deffun @juliacompat begin
        bump(x::real)::real = x + 1.0
        @stanonly twice(x::real)::real = 2.0 * x
    end
    @test bump(2.0) == 3.0
    @test !applicable(twice, 2.0)
    model = @slic begin
        a ~ std_normal()
        b ~ normal(twice(bump(a)), 1.0)
    end
    code = stan_code(model)
    @test occursin("bump(", code)
    @test occursin("twice(", code)
    @test stanc_check(code; warn_pedantic=false).ok
end
