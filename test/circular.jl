@testitem "slic: circular target increments preserve reserved user bindings" tags=[:slic, :regression, :stanc] begin
    using StanBlocks
    fitted = @slic (; y=0.3, slic_var_target_v=0.25) begin
        target::circular ~ von_mises(0.0, 2.0)
        angles::circular[2] ~ uniform(-pi, pi)
        y ~ normal(cos(target) + sum(sin.(angles)) + slic_var_target_v, 1.0)
    end
    source = stan_code(fitted)
    @test occursin("target += circular_radius_log_density(target_circular);", source)
    @test occursin("target += circular_radius_log_density(angles_circular);", source)
    @test !occursin("slic_var_target_v +=", source)
    @test occursin("real slic_var_target_v = circular_angle(target_circular);", source)
    @test occursin("real slic_var_slic_var_target_v_v;", source)
    @test StanBlocks.JSON.parse(stan_data_json(fitted))["slic_var_slic_var_target_v_v"] == 0.25
    result = StanBlocks.stanc_check(source; warn_pedantic=false)
    @test result.ok
    result.ok || @info result.output
end

@testitem "slic: circular declarations preserve angular laws and sampling coordinates" tags=[:slic, :regression, :descriptor, :stanc, :bridgestan] begin
    using StanBlocks, Random, Statistics, StanBlocks.SpecialFunctions
    import BridgeStan

    model(body; data...) = StanBlocks.SlicModel(body, (; data...), @__MODULE__)
    function checked(m)
        result = StanBlocks.stanc_check(stan_code(m); warn_pedantic=false)
        @test result.ok
        result.ok || error(result.output)
        m
    end
    function message(body; data...)
        try
            stan_code(model(body; data...))
            ""
        catch err
            sprint(showerror, err)
        end
    end
    fitted = checked(@slic (; n=2, mu=2.9, kappa=2.0, y=0.3) begin
        theta::circular ~ von_mises(mu, kappa)
        phi::circular[n] ~ uniform(-pi, pi)
        y ~ normal(cos(theta) + sum(sin.(phi)), 1.0)
    end)
    source = stan_code(fitted)
    @test occursin("vector[2] theta_circular;", source)
    @test occursin("array[n] vector[2] phi_circular;", source)
    @test !occursin("real<lower=0, upper=", source)
    d = stan_descriptor(fitted)
    out = Dict(o.name => o for o in d.outputs)
    @test out[:theta].type === :real
    @test out[:theta].kind === :transformed_parameter
    @test out[:phi].dims == (2,)
    @test out[:theta_circular].dims == (2,)
    @test out[:phi_circular].dims == (2, 2)
    bm = BridgeStan.StanModel(stan_library(source), stan_data_json(fitted))
    @test BridgeStan.param_unc_num(bm) == 6
    @test stan_unc_names(fitted) == BridgeStan.param_unc_names(bm)

    # Independent density and first derivative checks, including both sides
    # of the angle's display seam and widely different auxiliary radii.
    normal_log(x, m, s) = -0.5 * ((x-m)/s)^2 - log(s) - 0.5log(2pi)
    function reference(q)
        a = atan(q[2], q[1])
        p = [atan(q[4], q[3]), atan(q[6], q[5])]
        radial = sum(normal_log(hypot(q[i], q[i+1]), 1.0, 0.1) for i in (1, 3, 5))
        radial + 2cos(a-2.9) - log(2pi*besseli(0, 2.0)) - 2log(2pi) +
            normal_log(0.3, cos(a)+sum(sin, p), 1.0)
    end
    for r in (0.6, 1.0, 1.4), a in (-pi+1e-5, -0.8, pi-1e-5)
        q = [r*cos(a), r*sin(a), cos(0.4), sin(0.4), cos(-1.3), sin(-1.3)]
        lp, grad = BridgeStan.log_density_gradient(bm, q; propto=false, jacobian=true)
        @test lp ≈ reference(q) atol=2e-10
        eps = 1e-6
        fd = [(reference(q + eps*[i == j for j in eachindex(q)]) -
               reference(q - eps*[i == j for j in eachindex(q)]))/(2eps) for i in eachindex(q)]
        @test grad ≈ fd rtol=2e-6 atol=2e-6
    end
    # Integrating radial coordinates changes only an angular constant: the
    # relative angular density is independent of r, including at the seam.
    angular = checked(@slic (; mu=2.9, kappa=2.0, y=0.0) begin
        theta::circular ~ von_mises(mu, kappa)
        y ~ normal(sin(theta), 1.0)
    end)
    am = BridgeStan.StanModel(stan_library(stan_code(angular)), stan_data_json(angular))
    angles = range(-pi, pi; length=129)[1:end-1]
    reference_weights = exp.([2cos(a-2.9)-0.5sin(a)^2 for a in angles])
    reference_weights ./= sum(reference_weights)
    for r in (0.5, 1.0, 1.5)
        weights = exp.([BridgeStan.log_density(am, [r*cos(a), r*sin(a)]; propto=false) for a in angles])
        weights ./= sum(weights)
        @test weights ≈ reference_weights atol=1e-12
    end

    # Empty arrays retain their shape when rebinding, and contribute no raw
    # coordinates. The bare declaration has the uniform angular base measure.
    empty_model = checked(fitted(; n=0))
    @test stan_unc_names(empty_model) == ["theta_circular.1", "theta_circular.2"]
    bare = checked(@slic (; y=0.2) begin
        theta::circular
        y ~ normal(cos(theta), 1.0)
    end)
    @test stan_unc_names(bare) == ["theta_circular.1", "theta_circular.2"]

    # A same-named ordinary real is still the existing bounded declaration.
    ordinary = @slic (; y=0.2) begin
        theta ~ von_mises(0.0, 2.0)
        y ~ normal(cos(theta), 1.0)
    end
    @test occursin("real<lower=0, upper=6.283185307179586> theta;", stan_code(ordinary))
    @test occursin("does not take bound or affine kwargs", message(quote
        theta::circular ~ von_mises(0.0, 2.0; lower=0.0)
    end))
    @test occursin("one scalar integer size", message(quote
        theta::circular[2, 3] ~ uniform(-pi, pi)
    end))
    @test occursin("inside a plate or scan", message(quote
        theta ~ plate(; outer=2) do i
            x::circular ~ uniform(-pi, pi)
            x
        end
    end))
    for body in (quote
        theta::circular ~ von_mises(0.0, 2.0)
        theta_circular ~ normal(0.0, 1.0)
        y ~ normal(cos(theta) + theta_circular, 1.0)
    end, quote
        theta_circular ~ normal(0.0, 1.0)
        theta::circular ~ von_mises(0.0, 2.0)
        y ~ normal(cos(theta) + theta_circular, 1.0)
    end)
        @test occursin("compiler-owned `theta_circular`", message(body; y=0.0))
    end
end

@testitem "slic: circular priors re-draw on the principal interval" tags=[:slic, :regression, :bridgestan] begin
    using StanBlocks, Random, Statistics, StanBlocks.SpecialFunctions
    import BridgeStan
    prior = @slic (; n=2, mu=8.9, kappa=2.0) begin
        theta::circular ~ von_mises(mu, kappa)
        phi::circular[n] ~ uniform(-pi, pi)
    end
    @test isempty(stan_unc_names(prior))
    result = StanBlocks.stanc_check(stan_code(prior); warn_pedantic=false)
    @test result.ok
    result.ok || error(result.output)
    bm = BridgeStan.StanModel(stan_library(stan_code(prior)), stan_data_json(prior))
    @test BridgeStan.param_unc_num(bm) == 0
    rng = BridgeStan.StanRNG(bm, 812)
    names = BridgeStan.param_names(bm; include_tp=true, include_gq=true)
    draws = [BridgeStan.param_constrain(bm, Float64[]; include_tp=true, include_gq=true, rng) for _ in 1:3000]
    theta = [x[findfirst(==("theta"), names)] for x in draws]
    phi = [x[findfirst(==("phi.1"), names)] for x in draws]
    @test all(x -> -pi <= x <= pi, theta)
    @test all(x -> -pi <= x <= pi, phi)
    @test abs(mean(cos.(theta .- 8.9)) - besseli(1, 2.0)/besseli(0, 2.0)) < 0.04
    @test abs(mean(sin.(theta .- 8.9))) < 0.04
    @test abs(mean(cos, phi)) < 0.05
    @test abs(mean(sin, phi)) < 0.05

    # A native real-line family is truncated to the principal interval, so a
    # prior-only program draws it exactly, given its arguments, like any
    # other truncated prior.
    hierarchical = @slic begin
        mu ~ normal(0.0, 1.0)
        theta::circular ~ normal(mu, 1.0)
    end
    @test isempty(stan_unc_names(hierarchical))
    hm = BridgeStan.StanModel(stan_library(stan_code(hierarchical)), stan_data_json(hierarchical))
    hnames = BridgeStan.param_names(hm; include_tp=true, include_gq=true)
    hrng = BridgeStan.StanRNG(hm, 97)
    hdraws = [BridgeStan.param_constrain(hm, Float64[]; include_tp=true, include_gq=true, rng=hrng) for _ in 1:2000]
    @test all(x -> -pi <= x[findfirst(==("theta"), hnames)] <= pi, hdraws)
end

@testitem "slic: a circular real-line prior is truncated to the principal interval" tags=[:slic, :regression, :stanc, :bridgestan] begin
    using StanBlocks, StanBlocks.SpecialFunctions
    import BridgeStan
    function checked(m)
        result = StanBlocks.stanc_check(stan_code(m); warn_pedantic=false)
        @test result.ok
        result.ok || error(result.output)
        m
    end
    normal_log(x, m, s) = -0.5 * ((x-m)/s)^2 - log(s) - 0.5log(2pi)
    Phi(x) = 0.5erfc(-x/sqrt(2))

    # A parameter location moves the interval's mass: the fitted density
    # carries the normaliser, as a `lower=`/`upper=` bound would (todo 1l1odrx),
    # so `mu` keeps exactly its written prior.
    fitted = checked(@slic (; y=0.3) begin
        mu ~ normal(0.0, 1.0)
        theta::circular ~ normal(mu, 1.0)
        y ~ normal(cos(theta), 1.0)
    end)
    bm = BridgeStan.StanModel(stan_library(stan_code(fitted)), stan_data_json(fitted))
    @test BridgeStan.param_unc_names(bm) == ["mu", "theta_circular.1", "theta_circular.2"]
    function reference(q)
        mu, a, r = q[1], atan(q[3], q[2]), hypot(q[2], q[3])
        normal_log(mu, 0.0, 1.0) + normal_log(r, 1.0, 0.1) + normal_log(a, mu, 1.0) -
            log(Phi(pi - mu) - Phi(-pi - mu)) + normal_log(0.3, cos(a), 1.0)
    end
    for mu in (-2.5, 0.0, 1.7), a in (-3.0, 0.4, 3.1)
        q = [mu, 1.1cos(a), 1.1sin(a)]
        @test BridgeStan.log_density(bm, q; propto=false, jacobian=true) ≈ reference(q) rtol=1e-10
    end
    # A constant normaliser keeps the lean native statement.
    constant = checked(@slic (; y=0.3) begin
        theta::circular ~ normal(0.5, 1.0)
        y ~ normal(cos(theta), 1.0)
    end)
    @test !occursin("conditioning", stan_code(constant))
    # The family's own support bounds the angle where it lies inside the
    # interval: `exponential` is truncated only at pi.
    rate = checked(@slic (; y=0.3) begin
        lambda ~ gamma(2.0, 2.0)
        theta::circular ~ exponential(lambda)
        y ~ normal(cos(theta), 1.0)
    end)
    rm = BridgeStan.StanModel(stan_library(stan_code(rate)), stan_data_json(rate))
    for lam in (0.3, 2.0), a in (0.2, 3.0)
        q = [log(lam), cos(a), sin(a)]
        reference_rate = 2log(2.0) + log(lam) - 2lam + log(lam) +   # gamma(2, 2) with its log Jacobian
            normal_log(1.0, 1.0, 0.1) + log(lam) - lam*a - log1p(-exp(-lam*pi)) +
            normal_log(0.3, cos(a), 1.0)
        @test BridgeStan.log_density(rm, q; propto=false, jacobian=true) ≈ reference_rate rtol=1e-10
    end
end

@testitem "slic: circular data and circular submodel parameters" tags=[:slic, :regression, :stanc] begin
    using StanBlocks
    # Binding a circular name observes the angle: no auxiliary coordinates.
    bound = @slic (; theta=0.5, kappa=2.0) begin
        mu ~ normal(0.0, 1.0)
        theta::circular ~ von_mises(mu, kappa)
    end
    source = stan_code(bound)
    @test StanBlocks.stanc_check(source; warn_pedantic=false).ok
    @test stan_unc_names(bound) == ["mu"]
    @test !occursin("theta_circular", source)

    # A sub-model's circular parameter keeps its auxiliary coordinates.
    @slic heading(kappa) = begin
        angle::circular ~ von_mises(0.0, kappa)
        return angle
    end
    outer = @slic (; y=0.2) begin
        h ~ heading(2.0)
        y ~ normal(cos(h), 1.0)
    end
    @test StanBlocks.stanc_check(stan_code(outer); warn_pedantic=false).ok
    names = stan_unc_names(outer)
    @test length(names) == 2
    @test all(n -> occursin("_circular.", n), names)
end
