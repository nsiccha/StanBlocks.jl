"""
`beta` names two things in Stan: the distribution (`theta ~ beta(a, b)`) and
the beta function `beta(a, b)`. StanBlocks knew only the family, so a call in
an expression had no result type, and a helper that used it did not transpile:
"`tracetype` not defined for beta(::real, ::real)::anything" (snag
`deffun-stanonly-4ebe77d7`). A call with two scalars is now typed `real`. The
family keeps its meaning.
"""
@testmodule BetaFunctionFixtures begin
    using StanBlocks
    @deffun @stanonly scaled_beta(p::real, q::real)::real = beta(1 / p, q) * 2.0
    @deffun log_beta_twice(p::real, q::real)::real = lbeta(p, q) + log(beta(p, q))
    const D = (; y = [0.1, 0.2])
    const stanonly = @slic(D, begin
        p ~ lognormal(0, 1)
        y ~ normal(scaled_beta(p, 2.0), 1)
    end)
    const plain = @slic(D, begin
        p ~ lognormal(0, 1)
        y ~ normal(log_beta_twice(p, 2.0), 1)
    end)
    const model_scope = @slic(D, begin
        p ~ lognormal(0, 1)
        mu = beta(p, 2.0)
        y ~ normal(mu, 1)
    end)
    const family = @slic(D, begin
        a ~ lognormal(0, 1)
        theta ~ beta(a, 2.0)
        y ~ normal(theta, 1)
    end)
end

@testitem "slic: beta(a, b) in an expression is Stan's beta function" tags=[:slic, :deffun, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, BetaFunctionFixtures] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    F = BetaFunctionFixtures
    for model in (F.stanonly, F.plain, F.model_scope)
        @test stan_unc_names(model) == ["p"]
        @test stanc_compiles(model)
    end
    @test stan_unc_names(F.family) == ["a", "theta"]
    @test stanc_compiles(F.family)
    @test occursin("return (beta((1 / p), q) * 2.0);", stan_code(F.stanonly))
    @test occursin("return (lbeta(p, q) + log(beta(p, q)));", stan_code(F.plain))
    @test occursin("real mu = beta(p, 2.0);", stan_block(stan_code(F.model_scope), "transformed parameters"))
    # The family is still a distribution: a sampled parameter on (0, 1).
    family = stan_code(F.family)
    @test occursin(r"real<lower=0, *upper=1> theta;", stan_block(family, "parameters"))
    @test occursin("theta ~ beta(a, 2.0);", stan_block(family, "model"))
end

@testitem "slic: the beta function has Stan's values" tags=[:slic, :deffun, :regression, :bridgestan] setup=[StanBlocksImports, BetaFunctionFixtures] begin
    F = BetaFunctionFixtures
    y = [0.1, 0.2]
    normal_lp(y, mu) = -0.5 * (y - mu)^2 - 0.5 * log(2pi)
    # p = exp(u) with p ~ lognormal(0, 1), no Jacobian term.
    prior(u) = -u - 0.5 * log(2pi) - 0.5 * u^2
    # B(a, 2) = 1 / (a (a + 1)).
    B2(a) = 1 / (a * (a + 1))
    means = (
        (F.stanonly, u -> 2 * B2(exp(-u))),
        (F.plain, u -> 2 * log(B2(exp(u)))),
        (F.model_scope, u -> B2(exp(u))),
    )
    for (model, mean) in means
        p = instantiate(model)
        @test BridgeStan.param_unc_names(p.model) == ["p"]
        ref(u) = prior(u) + sum(normal_lp.(y, mean(u)))
        for u in (-0.5, 0.2, 1.1)
            lp, grad = BridgeStan.log_density_gradient(p.model, [u]; propto=false, jacobian=false)
            @test lp ≈ ref(u)
            h = 1e-6
            @test grad[1] ≈ (ref(u + h) - ref(u - h)) / 2h rtol = 1e-6
        end
    end
end
