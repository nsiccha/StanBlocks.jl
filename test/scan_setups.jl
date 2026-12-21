@testsnippet ScanSetupModels begin
    data = (; p=2, T=5, mu=[0.6, -0.3], S=[1.0 0.4; 0.4 1.0],
        y=[1.2, -0.7, 0.3, 0.9, -1.1])
    joint = @slic data begin
        phi ~ normal(0, 1)
        @scan begin
            y[1:p] ~ multi_normal(mu, S)
            for t in (p+1):T
                y[t] ~ normal(phi * y[t-1], 1)
            end
        end
    end
end

@testitem "slic: scan setup observations keep the family's pointwise grain" tags=[:slic, :scan, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, ScanSetupModels] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    factorized = @slic data begin
        phi ~ normal(0, 1)
        @scan begin
            y[1:p] ~ normal(mu, 1)
            for t in (p+1):T
                y[t] ~ normal(phi * y[t-1], 1)
            end
        end
    end
    for (model, count) in ((joint, 4), (factorized, 5))
        code = stan_code(model)
        @test stanc_compiles(model)
        @test occursin("phi * y[(t - 1)]", stan_block(code, "model"))
        gq = stan_block(code, "generated quantities")
        @test occursin("phi * y_gen[(t - 1)]", gq)
        @test occursin("phi * y[(t - 1)]", gq)
        outputs = Dict(o.name => (o.generative, o.source, o.dims) for o in stan_descriptor(model).outputs)
        @test outputs[:y_gen] == (:draw, :y, (5,))
        @test outputs[:y_likelihood] == (:pointwise_loglik, :y, (count,))
    end
end

@testitem "slic: scan setup densities and complete predictive histories" tags=[:slic, :scan, :bridgestan] setup=[StanBlocksImports, ScanSetupModels] begin
    (; y, mu, S, p, T) = data
    normal_lp(x) = -0.5 * (log(2pi) + x^2)
    # Direct bivariate normal via the marginal and conditional densities.
    function joint_lp(x)
        r = S[1, 2]
        a, b = x[1:p] .- mu
        s = sqrt(1 - r^2)
        normal_lp(a) + normal_lp((b - r*a) / s) - log(s)
    end
    mktempdir() do dir
        cd(dir) do
            for (model, init) in ((joint, [joint_lp(y)]),)
                bm = stan_instantiate(model).model
                names = BridgeStan.param_names(bm; include_tp=true, include_gq=true)
                slots(s) = findall(startswith(s * "."), names)
                function trajectory(phi)
                    out = BridgeStan.param_constrain(bm, [phi]; include_tp=true, include_gq=true,
                        rng=BridgeStan.StanRNG(bm, 91))
                    ll = [init; [normal_lp(y[t] - phi*y[t-1]) for t in p+1:T]]
                    @test out[slots("y_likelihood")] ≈ ll
                    lp, grad = BridgeStan.log_density_gradient(bm, [phi]; propto=false, jacobian=false)
                    @test lp ≈ normal_lp(phi) + sum(ll)
                    @test only(grad) ≈ -phi + sum(y[t-1]*(y[t] - phi*y[t-1]) for t in p+1:T)
                    out[slots("y_gen")]
                end
                # With the same seed, phi = 0 exposes the independent innovations.
                noise = trajectory(0.0)
                draws = trajectory(0.7)
                @test length(draws) == T
                @test draws[1:p] == noise[1:p]
                @test draws[p+1:T] ≈ noise[p+1:T] .+ 0.7 .* draws[p:T-1]
            end
        end
    end
end
