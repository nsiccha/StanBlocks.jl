# Near the Poisson limit, subtracting two rounded digammas loses the precision
# derivative. The chain rule then amplifies that error by phi (issue #74).
@testitem "slic: negative-binomial values and precision gradients near the Poisson limit" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports] begin
    setprecision(BigFloat, 256) do
        # Expand the rising factorial and its derivative as finite sums over
        # the count. These references use neither log-gamma nor digamma.
        function ref_lpmf(n, mu, phi)
            mu, phi = big(mu), big(phi)
            sum((log((phi + k) / (k + 1)) for k in 0:n-1); init = zero(phi)) +
                n * log(mu / phi) - (n + phi) * log1p(mu / phi)
        end
        function ref_dlogphi(n, mu, phi)
            mu, phi = big(mu), big(phi)
            phi * (sum((inv(phi + k) for k in 0:n-1); init = zero(phi)) -
                log1p(mu / phi) + (mu - n) / (mu + phi))
        end
        ref_dlogmu(n, mu, phi) = big(phi) * (n - big(mu)) / (big(mu) + big(phi))

        # Give each cell its own coordinates so errors cannot cancel between
        # counts or between the mean and log-mean parameterizations.
        grid = [(n, mu, phi) for n in (0, 1, 7, 150, 2000) for mu in (0.5, 30.0, 1e4)
                for phi in (0.01, 3.0, 9.5, 10.5, 50.0, 999.0, 1001.0, 1e5, 1e8, 1e12, 1e16)]
        K = length(grid)
        counts = first.(grid)
        y = [3, 0, 12, 7, 41, 5, 2, 19]
        means = [4.2, 0.7, 10.1, 8.3, 37.5, 6.6, 1.9, 22.0]
        model = @slic (; counts, counts2 = counts, K, y, means) begin
            lmu ~ flat(; n = K)
            lphi ~ flat(; n = K)
            counts ~ neg_binomial_2(exp(lmu), exp(lphi))
            eta ~ flat(; n = K)
            lphi2 ~ flat(; n = K)
            counts2 ~ neg_binomial_2_log(eta, exp(lphi2))
            lcv ~ flat()
            y ~ neg_binomial_2(means, 1 / exp(lcv)^2)
        end
        problem = instantiate(stan_model(model))
        lmu = log.(getindex.(grid, 2))
        lphi = log.(getindex.(grid, 3))
        theta(cv) = vcat(lmu, lphi, lmu, lphi, log(cv))
        _, g = LogDensityProblems.logdensity_and_gradient(problem, theta(1.0))
        names = BridgeStan.param_names(problem.model; include_gq = true)
        draws = BridgeStan.param_constrain(problem.model, theta(1.0);
            include_gq = true, rng = BridgeStan.StanRNG(problem.model, 1))
        pointwise(name) = draws[findall(startswith(name * "_likelihood."), names)]
        like, like2 = pointwise("counts"), pointwise("counts2")

        for (j, (n, mu, phi)) in enumerate(grid)
            @testset "n = $n, mu = $mu, phi = $phi" begin
                # Evaluate at the floats the kernels receive after exp.
                m, p = exp(lmu[j]), exp(lphi[j])
                value = Float64(ref_lpmf(n, m, p))
                dmu = Float64(ref_dlogmu(n, m, p))
                dphi = Float64(ref_dlogphi(n, m, p))
                # Scale by the terms, since the derivatives can approach zero.
                # Max scaled errors on Math 48f5650 were 1.1e-14 and 2.3e-15.
                scale = 1 + n + m
                @test like[j] ≈ value atol = 4e-14 * scale
                @test like2[j] ≈ value atol = 4e-14 * scale
                @test g[j] ≈ dmu atol = 1e-14 * scale
                @test g[2K + j] ≈ dmu atol = 1e-14 * scale
                @test g[K + j] ≈ dphi atol = 1e-14 * scale
                @test g[3K + j] ≈ dphi atol = 1e-14 * scale
            end
        end

        # With one shared precision, d/dlog(cv) = -2 d/dlog(phi).
        for cv in (0.3, 0.03, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 4e-8, 1e-9)
            @testset "cv = $cv" begin
                _, grad = LogDensityProblems.logdensity_and_gradient(problem, theta(cv))
                phi = 1 / exp(log(cv))^2
                expected = -2 * sum(ref_dlogphi(n, m, phi) for (n, m) in zip(y, means))
                @test grad[end] ≈ Float64(expected) atol = 1e-13
            end
        end

        # Isolate the fused GLM's normalized target. Its generated pointwise
        # likelihoods use an unfused kernel and miss the large-phi value bug.
        X = [1.0 0.2; 1.0 -0.4; 1.0 1.1; 1.0 0.0]
        obs = [2, 0, 5, 1]
        glm = @slic (; X, obs) begin
            beta ~ flat(; n = 2)
            log_phi ~ flat()
            obs ~ neg_binomial_2_log_glm(X, 0.0, beta, exp(log_phi))
        end
        logmeans = [1.43, -0.36, 2.31, 2.12, 3.62, 1.89, 0.64, 3.09]
        for (design, response, beta, phis) in (
                (X, obs, [0.3, -0.2], (5.0, 1e10)),
                (hcat(ones(length(y)), logmeans), y, [0.0, 1.0], 10.0 .^ (6:16)))
            fused = instantiate(stan_model(glm(; X = design, obs = response)))
            rows = zip(response, exp.(design * beta))
            for phi in phis
                @testset "GLM, beta = $beta, phi = $phi" begin
                    value, grad = BridgeStan.log_density_gradient(fused.model, [beta; log(phi)];
                        propto = false, jacobian = false)
                    p = exp(log(phi))
                    expected = sum(ref_lpmf(n, m, p) for (n, m) in rows)
                    dphi = sum(ref_dlogphi(n, m, p) for (n, m) in rows)
                    @test value ≈ Float64(expected) atol = 3e-12
                    @test grad[end] ≈ Float64(dphi) atol = 1e-13
                end
            end
        end
    end
end
