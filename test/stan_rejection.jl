"""
The `stan_instantiate` target answers `-Inf` where Stan's own samplers reject a
proposal, and only there (snag `gamma-prior-targ-e39e35b8`). Stan rejects when an
evaluation raises a `std::domain_error`. Here that happens because a positive
scale's unconstrained value is so large that `exp` overflows to `Inf`: with a
Gamma prior, `gamma_lpdf` raises; with an exponential prior, the likelihood's
location check does. The target used to answer `NaN`, which a sampler counts as
a bug in the target. BridgeStan.jl from BridgeStan's dogfood line raises that
class as `BridgeStan.StanDomainError` (snag `bridgestan-repor-a8186a3d`); the test
environment takes BridgeStan.jl from that line (`test/Project.toml` `[sources]`).
Points Stan evaluates keep BridgeStan's own values, bit for bit, and a failure
that is not a rejection (an index out of range) keeps `nan_on_error`'s answer.
"""
@testitem "native: a Stan rejection answers -Inf from the stan_instantiate target" tags=[:slic, :regression, :bridgestan] begin
    using StanBlocks, Logging
    import BridgeStan, LogDensityProblems
    const LDP = LogDensityProblems
    @test isdefined(BridgeStan, :StanDomainError)

    gamma_scale = @slic (; y=0.0) begin
        scale ~ gamma(2.0, 4.0; lower=0.0)
        z ~ std_normal()
        y ~ normal(scale * z, 1.0)
    end
    exponential_scale = @slic (; y=0.0) begin
        scale ~ exponential(4.0)
        z ~ std_normal()
        y ~ normal(scale * z, 1.0)
    end
    gamma_scales = @slic (; y=[0.0, 0.0]) begin
        scale ~ gamma(2.0, 4.0; lower=0.0, n=2)
        z ~ std_normal(; n=2)
        y ~ normal(scale .* z, 1.0)
    end
    # An unconstrained point with every scale coordinate at `u` and every `z` at `z`.
    point(target, u, z) = [startswith(name, "scale") ? u : z
        for name in BridgeStan.param_unc_names(target.model)]

    with_logger(NullLogger()) do
        for nan_on_error in (true, false), model in (gamma_scale, exponential_scale, gamma_scales)
            target = stan_instantiate(model; nan_on_error)
            @test target isa StanBlocks.StanTarget
            @test target.model isa BridgeStan.StanModel
            @test LDP.capabilities(typeof(target)) === LDP.LogDensityOrder{2}()
            n = LDP.dimension(target)
            @test n == BridgeStan.param_unc_num(target.model)
            for u in (0.0, 1.5), z in (0.0, 0.3)
                q = point(target, u, z)
                @test LDP.logdensity(target, q) === BridgeStan.log_density(target.model, q)
                @test LDP.logdensity_and_gradient(target, q) == BridgeStan.log_density_gradient(target.model, q)
            end
            for z in (0.0, 0.3)
                q = point(target, 1000.0, z)
                @test_throws BridgeStan.StanDomainError BridgeStan.log_density(target.model, q)
                @test LDP.logdensity(target, q) == -Inf
                value, gradient = LDP.logdensity_and_gradient(target, q)
                @test value == -Inf && length(gradient) == n && all(isnan, gradient)
            end
        end

        # Gamma(2, 4) on the log scale: the density difference to u = 0 is
        # 2u - 4(e^u - 1), and the score is 2 - 4e^u.
        target = stan_instantiate(gamma_scale)
        base = LDP.logdensity(target, point(target, 0.0, 0.0))
        for u in (0.0, 1.5)
            value, gradient = LDP.logdensity_and_gradient(target, point(target, u, 0.0))
            @test value - base ≈ 2u - 4expm1(u) atol=1e-12
            @test gradient[1] ≈ 2 - 4exp(u)
        end
    end

    # The first rejection a target meets is reported at info level, later ones at debug level.
    target = stan_instantiate(gamma_scale)
    q = point(target, 1000.0, 0.0)
    @test_logs (:info, r"Stan rejected an evaluation point") LDP.logdensity(target, q)
    @test_logs LDP.logdensity_and_gradient(target, q)
    @test_logs (:debug, r"Stan rejected an evaluation point") min_level=Logging.Debug LDP.logdensity(target, q)

    # An index out of range is not a rejection: NaN under the default, thrown otherwise.
    indexed = @slic (; i=1, y=0.0) begin
        mu ~ std_normal(; n=2)
        y ~ normal(mu[i], 1.0)
    end
    q = [0.1, -0.2]
    @test isfinite(LDP.logdensity(stan_instantiate(indexed), q))
    out_of_range = stan_model(indexed)(; i=3)
    @test_throws "out of range" BridgeStan.log_density(stan_instantiate(out_of_range).model, q)
    @test isnan(LDP.logdensity(stan_instantiate(out_of_range), q))
    value, gradient = LDP.logdensity_and_gradient(stan_instantiate(out_of_range), q)
    @test isnan(value) && all(isnan, gradient)
    strict = stan_instantiate(out_of_range; nan_on_error=false)
    @test_throws "out of range" LDP.logdensity(strict, q)
    @test_throws "out of range" LDP.logdensity_and_gradient(strict, q)

    # A finite target can survive a positive transform rounding to zero.
    # Reject only the typed Stan error, never a blanket representability check.
    boundary_scale = @slic (; y=0.25) begin
        tau ~ exponential(1.0)
        z ~ std_normal()
        y ~ normal(tau * z, 1.0)
    end
    stationary_ar = @slic (; obs=[0.2, -0.1], time=[1, 3]) begin
        eta ~ std_normal()
        phi = tanh(eta)
        @scan begin
            obs[1] ~ normal(0, 1 / sqrt(1 - phi^2))
            for t in 2:2
                gap = time[t] - time[t-1]
                obs[t] ~ normal(phi^gap * obs[t-1], sqrt((1 - phi^(2gap)) / (1 - phi^2)))
            end
        end
    end
    with_logger(NullLogger()) do
        for nan_on_error in (true, false)
            for (model, coordinate, finite_points, rejected_points) in (
                (boundary_scale, "tau", (-750.0, 0.0, 709.0), (710.0,)),
                (stationary_ar, "eta", (-19.0, 0.0, 19.0), (-30.0, 30.0)),
            )
                target = stan_instantiate(model; nan_on_error)
                n = LDP.dimension(target)
                index = only(findall(==(coordinate), BridgeStan.param_unc_names(target.model)))
                for value in (finite_points..., rejected_points...)
                    q = zeros(n)
                    q[index] = value
                    density, gradient = LDP.logdensity_and_gradient(target, q)
                    @test length(gradient) == n
                    if value in finite_points
                        @test isfinite(density) && all(isfinite, gradient)
                        @test (density, gradient) == BridgeStan.log_density_gradient(target.model, q)
                    else
                        @test_throws BridgeStan.StanDomainError BridgeStan.log_density_gradient(target.model, q)
                        @test density == -Inf && all(isnan, gradient)
                        @test LDP.logdensity(target, q) == -Inf
                    end
                end
            end
        end
    end
end
