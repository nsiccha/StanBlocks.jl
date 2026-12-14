"""
Stan's `ordered_logistic_lpmf` takes a scalar predictor only beside a scalar
outcome: stanc 2.39 `--dump-stan-math-signatures` lists `(int, real, vector)`,
`(array[] int, vector, vector)` and `(array[] int, vector, array[] vector)`,
and `ordered_logistic_rng(real, vector)` alone. An integer array that shares one
scalar predictor, such as the intercept-only `y ~ ordered_logistic(0, c)`,
failed to transpile for want of its sized draw (`tracetype not defined for y_gen
… ordered_logistic_rng(::array[] tokenof, ::int, ::vector)`, snag
`transpiling-a-br-4ceb7247`). The draw alone would not have been enough: stanc
refuses the density call, and the pointwise companion returned one `real` for
the whole array. All three now have a scalar-predictor overload.
"""
@testitem "slic: an integer array with one shared ordered-logistic predictor compiles" tags=[:slic, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    y, K = [1, 2, 3, 4, 2], 4

    # The reported shape: a literal integer zero, then the same value as data.
    zero_literal = @slic (; y, K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        y ~ ordered_logistic(0, c)
    end
    zero_data = @slic (; y, K, eta = 0) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        y ~ ordered_logistic(eta, c)
    end
    for (m, eta) in ((zero_literal, "0"), (zero_data, "eta"))
        code = stan_code(m)
        @test occursin("y ~ ordered_logistic($eta, c);", stan_block(code, "model"))
        gq = stan_block(code, "generated quantities")
        # One entry per observation, not one `real` for the array.
        @test occursin("vector[y_n] y_likelihood = ordered_logistic_lpmfs(y, $eta, c);", gq)
        @test occursin("array[y_n] int y_gen = ordered_logistic_int_rng(y_n, $eta, c);", gq)
        @test stanc_compiles(m)
    end
    d = stan_descriptor(zero_literal; name = :ordered_logistic_zero)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:y_gen].type == :int
    @test outs[:y_gen].size == (:y_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_likelihood].size == (:y_n,)
    @test outs[:y_likelihood].generative == :pointwise_loglik

    # Integer, real and vector predictors in one program: the overloads stand
    # beside Stan's own array density without hiding it.
    @test stanc_compiles(@slic (; y, y2 = y, y3 = y, K, x = [-1.0, 0.0, 1.0, 2.0, 0.5]) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        eta ~ normal(0.0, 1.0)
        y ~ ordered_logistic(0, c)
        y2 ~ ordered_logistic(eta, c)
        y3 ~ ordered_logistic(eta * x, c)
    end)
    # Callers that reach the companions through a combinator, a ragged group or
    # a prior-only re-draw.
    @test stanc_compiles(@slic (; y, K, w = [1.0, 0.5, 2.0, 1.0, 1.0]) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        eta ~ normal(0.0, 1.0)
        y ~ weighted(ordered_logistic, w, eta, c)
    end)
    @test stanc_compiles(@slic (; ys = [[1, 2], [3, 4, 1]], K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        eta ~ normal(0.0, 1.0)
        ys ~ ordered_logistic(eta, c)
    end)
    prior_only = @slic (; N = 5, K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        z::int[N] ~ ordered_logistic(0, c)
    end
    @test occursin("array[N] int z = ordered_logistic_int_rng(N, 0, c);",
        stan_block(stan_code(prior_only), "generated quantities"))
    @test stanc_compiles(prior_only)

    # A scalar outcome still uses Stan's own scalar functions.
    scalar = @slic (; y = 2, K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        y ~ ordered_logistic(0, c)
    end
    @test occursin("int y_gen = ordered_logistic_rng(0, c);", stan_block(stan_code(scalar), "generated quantities"))
    @test stanc_compiles(scalar)
end

@testitem "slic: a shared ordered-logistic predictor has the right density, pointwise terms and draws" tags=[:slic, :regression, :descriptor, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    sigmoid(x) = 1 / (1 + exp(-x))
    # P(y = k) for k in 1:K, from the cumulative form P(y <= k) = sigmoid(c[k] - eta).
    category_probabilities(eta, c) = diff([0.0; sigmoid.(c .- eta); 1.0])
    # Stan's `ordered` transform: the first coordinate, then log increments.
    cutpoints(u) = u[1] .+ [0.0; cumsum(exp.(u[2:end]))]
    log_prior(u) = sum(-0.5 .* (cutpoints(u) ./ 5.0) .^ 2) + sum(u[2:end])
    y, K = [1, 2, 3, 4, 2], 4

    shared = @slic (; y, K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        eta ~ normal(0.0, 1.0)
        y ~ ordered_logistic(eta, c)
    end
    zero_literal = @slic (; y, K) begin
        c::ordered[K-1] ~ normal(0.0, 5.0)
        y ~ ordered_logistic(0, c)
    end
    for (m, name, eta_of, qs) in (
        (shared, :ordered_shared, q -> q[4], ([-0.5, 0.2, -0.3, 0.7], [0.1, -0.4, 0.6, -1.2])),
        (zero_literal, :ordered_zero, q -> 0.0, ([-0.5, 0.2, -0.3], [0.1, -0.4, 0.6])),
    )
        log_posterior(q) = log_prior(q[1:3]) - 0.5 * eta_of(q)^2 +
            sum(log, category_probabilities(eta_of(q), cutpoints(q[1:3]))[y])
        p = instantiate(stan_model(m))
        q, q0 = qs
        # Stan drops additive constants, so compare differences.
        lp, grad = LogDensityProblems.logdensity_and_gradient(p, q)
        @test lp - LogDensityProblems.logdensity(p, q0) ≈ log_posterior(q) - log_posterior(q0) atol=1e-9
        h = 1e-5
        for i in eachindex(q)
            e = [j == i ? h : 0.0 for j in eachindex(q)]
            @test grad[i] ≈ (log_posterior(q .+ e) - log_posterior(q .- e)) / 2h atol=1e-6
        end

        d = stan_descriptor(m; name)
        probabilities = category_probabilities(eta_of(q), cutpoints(q[1:3]))
        pointwise = stan_execute(d, :pointwise_loglik; draws = reshape(q, :, 1), seed = 1)
        @test vec(pointwise.y_likelihood) ≈ log.(probabilities[y]) atol=1e-9
        # 5 × 4000 independent draws: a frequency's standard error is below 0.004.
        pred = stan_execute(d, :predict; draws = repeat(q, 1, 4000), seed = 2026)
        @test size(pred.y_gen) == (length(y), 4000)
        for k in 1:K
            @test abs(mean(pred.y_gen .== k) - probabilities[k]) < 0.02
        end
        # Each observation is its own draw, not one category repeated.
        @test any(j -> length(unique(view(pred.y_gen, :, j))) > 1, axes(pred.y_gen, 2))
    end

    # No observations: the likelihood adds nothing and the draw is empty.
    p = instantiate(stan_model(shared(; y = Int[])))
    q, q0 = [-0.5, 0.2, -0.3, 0.7], [0.1, -0.4, 0.6, -1.2]
    prior(q) = log_prior(q[1:3]) - 0.5 * q[4]^2
    @test LogDensityProblems.logdensity(p, q) - LogDensityProblems.logdensity(p, q0) ≈ prior(q) - prior(q0) atol=1e-9
    @test isfinite(sum(BridgeStan.param_constrain(p.model, q; include_gq = true, rng = BridgeStan.StanRNG(p.model, 1))))
end
