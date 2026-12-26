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
    independent = @slic data begin
        phi ~ normal(0, 1)
        @scan begin
            @plate for i in 1:p
                y[i] ~ normal(mu[i], 1)
            end
            for t in (p+1):T
                y[t] ~ normal(phi * y[t-1], 1)
            end
        end
    end
    nested = @slic (; data..., J=2, obs=[0.1, -0.5]) begin
        @plate for j in 1:J
            @scan begin
                h[1:p] ~ multi_normal(mu, S)
                @plate for i in 1:p
                    z[i] ~ normal(mu[i] + j, 1)
                end
                for t in (p+1):T
                    h[t] ~ normal(h[t-1], 1)
                    z[t] ~ normal(z[t-1], 1)
                end
            end
            obs[j] ~ normal(h[T] + z[T], 1)
        end
    end
    ys = [data.y, reverse(data.y[1:4])]
    groups = @slic (; ys, data.mu, data.S, data.p) begin
        phi ~ normal(0, 1)
        @plate for j in 1:2
            @scan begin
                ys[j][1:p] ~ multi_normal(mu, S)
                for t in (p+1):length(ys[j])
                    ys[j][t] ~ normal(phi * ys[j][t-1], 1)
                end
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
    for (model, count) in ((joint, 4), (independent, 5), (factorized, 5))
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
    code = stan_code(nested)
    @test occursin("h[1:p, j] ~ multi_normal", code)
    @test occursin("z[i, j] ~ normal", code)
    @test stanc_compiles(nested)
    states = Dict(o.name => o.dims for o in stan_descriptor(nested).outputs if o.kind == :parameter)
    @test states == Dict(:h => (5, 2), :z => (5, 2))
    # A prior draw must write straight to flat memory. A slice of a slice
    # is readable in a density, but is not a legal Stan assignment target.
    ragged = @slic (; data.mu, data.S, data.p, ns=[5, 4]) begin
        @plate for j in 1:2
            @scan begin
                h[1:p] ~ multi_normal(mu, S)
                @plate for i in 1:p
                    z[i] ~ normal(mu[i] + j, 1)
                end
                for t in (p+1):ns[j]
                    h[t] ~ normal(h[t-1], 1)
                    z[t] ~ normal(z[t-1], 1)
                end
            end
        end
    end
    @test stanc_compiles(ragged)
    gq = stan_block(stan_code(ragged), "generated quantities")
    @test occursin(r"h\[ragged_start\(h__pl_end, j\):[^\]]+\] = multi_normal_vector_rng", gq)
    states = Dict(o.name => (o.dims, o.segments) for o in stan_descriptor(ragged).outputs)
    @test states[:h] == states[:z] == ((9,), [5, 9])
    columns = @slic (; data..., Y=hcat(data.y, reverse(data.y))) begin
        phi ~ normal(0, 1)
        @plate for j in 1:2
            @scan begin
                @plate for i in 1:p
                    Y[i, j] ~ normal(mu[i], 1)
                end
                for t in (p+1):T
                    Y[t, j] ~ normal(phi * Y[t-1, j], 1)
                end
            end
        end
    end
    joint_columns = @slic (; data..., Y=hcat(data.y, reverse(data.y))) begin
        @plate for j in 1:2
            @scan begin
                Y[1:p, j] ~ multi_normal(mu, S)
                for t in (p+1):T
                    Y[t, j] ~ normal(Y[t-1, j], 1)
                end
            end
        end
    end
    for (model, stem, drawdims, lldims) in ((columns, :Y, (5, 2), (5, 2)),
            (joint_columns, :Y, (5, 2), (4, 2)), (groups, :ys, (9,), (7,)))
        @test stanc_compiles(model)
        outputs = Dict(o.name => o.dims for o in stan_descriptor(model).outputs)
        @test outputs[Symbol(stem, "_gen")] == drawdims
        @test outputs[Symbol(stem, "_likelihood")] == lldims
    end
    # Like other pointwise twins, segments still describe the source data.
    @test only(o.segments for o in stan_descriptor(groups).outputs if o.name == :ys_likelihood) == [5, 9]

    # A setup plate observes one step at a time, so each step retains the
    # ordinary missing-data or vector-step rules.
    partly = independent(; y=[1.0, missing, 0.2, 0.6, missing])
    @test stanc_compiles(partly)
    dims = Dict(o.name => o.dims for o in stan_descriptor(partly).outputs)
    @test (dims[:y_mis], dims[:y_gen], dims[:y_obs_likelihood]) == ((1,), (5,), (3,))
    vectors = @slic (; data..., V=[copy(data.mu) for _ in 1:5]) begin
        @scan begin
            @plate for i in 1:p
                V[i] ~ multi_normal(mu, S)
            end
            for t in (p+1):T
                V[t] ~ multi_normal(V[t-1], S)
            end
        end
    end
    @test stanc_compiles(vectors)
    dims = Dict(o.name => o.dims for o in stan_descriptor(vectors).outputs)
    @test (dims[:V_gen], dims[:V_likelihood]) == ((10,), (5,))
    @test_throws "fully observed series of scalar steps" stan_code(joint(; y=[1.0, missing, 0.2, 0.6, 0.1]))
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
            for (model, init) in ((joint, [joint_lp(y)]), (independent, normal_lp.(y[1:p] .- mu)))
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
            bm = stan_instantiate(nested).model
            names = BridgeStan.param_names(bm)
            x = collect(range(-0.9, 0.8; length=2*T*2))
            @test length(names) == length(x)
            series(n) = reshape(x[findall(startswith(n * "."), names)], T, 2)
            h, z = series("h"), series("z")
            ref = sum(1:2) do j
                joint_lp(h[:, j]) + sum(normal_lp.(z[1:p, j] .- mu .- j)) +
                    sum(normal_lp.(diff(h[p:T, j]))) + sum(normal_lp.(diff(z[p:T, j]))) +
                    normal_lp((0.1, -0.5)[j] - h[T, j] - z[T, j])
            end
            @test BridgeStan.log_density(bm, x; propto=false, jacobian=false) ≈ ref
            bm = stan_instantiate(groups).model
            names = BridgeStan.param_names(bm; include_tp=true, include_gq=true)
            phi = 0.3
            out = BridgeStan.param_constrain(bm, [phi]; include_tp=true, include_gq=true,
                rng=BridgeStan.StanRNG(bm, 91))
            ll = reduce(vcat, [[joint_lp(v); [normal_lp(v[t] - phi*v[t-1]) for t in p+1:length(v)]] for v in ys])
            @test out[findall(startswith("ys_likelihood."), names)] ≈ ll
            @test BridgeStan.log_density(bm, [phi]; propto=false, jacobian=false) ≈ normal_lp(phi) + sum(ll)
        end
    end
end

@testitem "slic: observed setup coverage and replay ordering" tags=[:slic, :scan, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, ScanSetupModels] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    # Setup statements can read data in any order. The generated trajectory
    # must fill the entire slice before reading either element of that slice.
    ordered = @slic data begin
        @scan begin
            y[3] ~ normal(y[p], 1)
            y[1:p] ~ multi_normal(mu, S)
            for t in 4:T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    @test stanc_compiles(ordered)
    gq = stan_block(stan_code(ordered), "generated quantities")
    @test first(findfirst("y_gen[1:p] =", gq)) < first(findfirst("y_gen[3] = normal_rng(y_gen[p]", gq))

    # Once the joint draw supplies both reads, the first statement takes
    # precedence over the independent draw that was ready from the start.
    priority = @slic data begin
        @scan begin
            y[4] ~ normal(y[1] + y[2], 1)
            y[1:p] ~ multi_normal(mu, S)
            y[3] ~ normal(0, 1)
            for t in 5:T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    priority_gq = stan_block(stan_code(priority), "generated quantities")
    @test first(findfirst("y_gen[1:p] =", priority_gq)) < first(findfirst("y_gen[4] =", priority_gq)) <
        first(findfirst("y_gen[3] =", priority_gq))

    # A setup observation can condition on a state from the same plate or
    # a preceding slice. A residual follows the simulation, a latent stays fixed.
    mixed = @slic data begin
        @scan begin
            @plate for i in 1:p
                x[i] ~ normal(0, 1)
                err[i] = y[i] - x[i]
                y[i] ~ normal(x[i], 1)
            end
            for t in (p+1):T
                x[t] ~ normal(x[t-1], 1)
                nu = x[t] + y[t-1] + err[t-1]
                err[t] = y[t] - nu
                y[t] ~ normal(nu, 1)
            end
        end
    end
    separate = @slic data begin
        @scan begin
            x[1:p] ~ multi_normal(mu, S)
            @plate for i in 1:p
                y[i] ~ normal(x[i], 1)
            end
            for t in (p+1):T
                x[t] ~ normal(x[t-1], 1)
                y[t] ~ normal(x[t] + y[t-1], 1)
            end
        end
    end
    for model in (mixed, separate)
        @test stanc_compiles(model)
        generated = stan_block(stan_code(model), "generated quantities")
        @test occursin("y_gen[i] = normal_rng(x[i], 1)", generated)
        @test occursin("y_likelihood[i] = normal_lpdfs(y[i], x[i], 1)", generated)
    end
    simulated = stan_block(stan_code(mixed), "generated quantities")
    @test first(findfirst("y_gen[i] =", simulated)) <
        first(findfirst("err_gen[i] = (y_gen[i] - x[i])", simulated))

    # The exactly-once and lag requirements of the scan block apply to both
    # setup forms, even when the bounds are supplied as data.
    gap = @slic data begin
        @scan begin
            @plate for i in 1:p
                y[i] ~ normal(mu[i], 1)
            end
            for t in (p+2):T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    overlap = @slic data begin
        @scan begin
            y[1:p] ~ multi_normal(mu, S)
            y[2] ~ normal(0, 1)
            for t in (p+1):T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    lag = @slic (; data..., k=3) begin
        @scan begin
            y[1:p] ~ multi_normal(mu, S)
            for t in (p+1):T
                y[t] ~ normal(y[t-k], 1)
            end
        end
    end
    cycle = @slic data begin
        @scan begin
            y[1:p] ~ normal(y[2], 1)
            for t in (p+1):T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    unfilled = @slic data begin
        @scan begin
            y[1] ~ normal(y[2], 1)
            for t in 2:T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    cross = @slic data begin
        @scan begin
            @plate for i in 1:p
                y[i] ~ normal(y[i-1], 1)
            end
            for t in (p+1):T
                y[t] ~ normal(y[t-1], 1)
            end
        end
    end
    twice = @slic data begin
        @scan begin
            y[1:p] ~ multi_normal(mu, S)
            for t in (p+1):T
                y[t] ~ normal(y[t-1], 1)
                y[t] ~ normal(y[t-2], 1)
            end
        end
    end
    @test_throws "the loop starts at `p + 2` = 4" stan_code(gap)
    @test_throws "twice" stan_code(overlap)
    @test_throws "reads before the setup" stan_code(lag)
    @test_throws "reads its own current value" stan_code(cycle)
    @test_throws "`y[2]` is read before it is filled by the scan" stan_code(unfilled)
    @test_throws "setup plate cells are independent" stan_code(cross)
    @test_throws "the recurrence observes `y[t]` twice" stan_code(twice)
end

@testitem "slic: reversed scan setups visit each dependency once" tags=[:slic, :scan, :regression] setup=[StanBlocksImports] begin
    # Count reference lookups through the same is_data callback used by the
    # tracer. This includes the fixed passes over the setup and recurrence.
    function replay(n, backwards)
        info = StanBlocks.StanModel()
        info[:y] = StanBlocks.maybedata(:y, zeros(n + 2))
        setup = Any[:(y[1] ~ normal(0, 1))]
        append!(setup, [:(y[$i] ~ normal(y[$(i-1)], 1)) for i in 2:n])
        backwards && reverse!(setup)
        body = Any[:(y[t] ~ normal(y[t-1], 1))]
        visits = Ref(0)
        is_data(name) = (visits[] += 1; name === :y)
        expanded = first(StanBlocks._observed_scan_shadow("@scan", setup, body, :t, is_data; info))
        @test expanded[1:n] == setup
        expanded[n+1:end], visits[]
    end
    counts = map((32, 64)) do n
        ordered, control = replay(n, false)
        reversed, visits = replay(n, true)
        @test reversed == ordered
        @test length(reversed) == n
        @test visits == control
        visits
    end
    @test counts[2] <= 2 * counts[1]
end
