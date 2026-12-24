"""
`Base.merge` matches a statement by the name on its left-hand side. A docstring in
front of a statement hid that name: fixing `"doc" theta ~ normal(mu, 1)` with
`(; theta=1.0)` kept the prior as a likelihood of the fixed value, a replacement was
appended beside the original, and a documented assignment failed on an assertion.
"""
@testitem "slic: Base.merge fixes and replaces documented statements" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    documented = @slic (; y = 0.3) begin
        mu ~ std_normal()
        "The effect."
        theta ~ normal(mu, 1)
        "The location."
        eta = 2 * theta
        y ~ normal(eta, 1)
    end
    plain = @slic (; y = 0.3) begin
        mu ~ std_normal()
        theta ~ normal(mu, 1)
        eta = 2 * theta
        y ~ normal(eta, 1)
    end
    statements(m, name) = filter(!startswith("//") ∘ strip, split(stan_block(stan_code(m), name), '\n'))
    for overlay in ((; theta = 1.0), (; eta = 1.0), (; theta = 1.0, eta = 2.0),
                    :(theta ~ normal(mu, 7)), :(eta = 3 * theta))
        a, b = Base.merge(documented, overlay), Base.merge(plain, overlay)
        for name in ("data", "parameters", "transformed parameters", "model", "generated quantities")
            @test statements(a, name) == statements(b, name)
        end
        @test stanc_compiles(a)
    end
    @test !occursin("theta ~", stan_code(Base.merge(documented, (; theta = 1.0))))

    # A replacement without a docstring or a declaration leaves both as they were,
    # and a documented replacement brings its own.
    # (A docstring on the first statement is the model's, so it comes second here.)
    sized = @slic (; y = [0.3, 0.1]) begin
        mu ~ std_normal()
        "The effects."
        theta::vector[2] ~ normal(0, 1)
        y ~ normal(theta, 1)
    end
    kept = stan_code(Base.merge(sized, :(theta ~ normal(0, 7))))
    @test occursin("vector[2] theta;", stan_block(kept, "parameters"))
    @test occursin("theta ~ normal(0, 7);", stan_block(kept, "model"))
    @test occursin("The effects.", kept)
    renamed = stan_code(Base.merge(sized, quote
        "Wide effects."
        theta ~ normal(0, 7)
    end))
    @test occursin("vector[2] theta;", stan_block(renamed, "parameters"))
    @test occursin("theta ~ normal(0, 7);", stan_block(renamed, "model"))
    @test occursin("Wide effects.", renamed)
    @test !occursin("The effects.", renamed)

    # A model overlay carries its documented statements along.
    overlay = @slic (;) begin
        mu ~ std_normal()
        "Wide effects."
        theta ~ normal(0, 7)
    end
    @test count("theta ~ ", stan_block(stan_code(Base.merge(plain, overlay)), "model")) == 1
end
