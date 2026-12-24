"""
A truncated density divides by the mass its bounds allow. Above the median that mass was
the difference of two CDFs near one, or a log CCDF that Stan Math computes as one minus
a CDF. Far enough out both round to zero mass, so the density was `+Inf`, which a sampler
accepts, while the draws of the same family were right. The density now takes the mass
from survival probabilities there, and rejects where floating point cannot hold it.

Every reference is computed here in `BigFloat`: a discrete family from the ratios of
neighbouring probabilities, a continuous one from its closed form.
"""
@testitem "slic: a truncated density keeps its value and gradient in the upper tail" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using BridgeStan
    # log P(Y = y) - log P(lo <= Y <= hi), with `ratio(k)` = P(Y = k + 1) / P(Y = k).
    conditional(ratio, y, lo, hi) = begin
        total = t = big(1.0)
        for k in y:(hi - 1); total += (t *= ratio(k)); end
        t = big(1.0)
        for k in (y - 1):-1:lo; total += (t /= ratio(k)); end
        -log(total)
    end
    nb2(y, lo, hi) = (mu, phi) -> conditional(k -> (k + phi) / (k + 1) * mu / (mu + phi), y, lo, hi)
    nb(y, lo, hi) = (a, b) -> conditional(k -> (k + a) / (k + 1) / (b + 1), y, lo, hi)
    bin(y, lo, hi) = odds -> conditional(k -> big(hi - k) / (k + 1) * odds, y, lo, hi)
    located(logpdf, upper, y, lo, hi) = (m, s) -> (z(x) = (big(x) - m) / s;
        logpdf(z(y)) - log(s) - log(upper(z(lo)) - upper(z(hi))))
    # P(Y > x) of a gamma(2, b) is exp(-b x) (1 + b x), of a beta(2, b) (1 - x)^b (1 + b x).
    gamma2(y, lo, hi) = b -> (S(x) = exp(-b * x) * (1 + b * x); 2log(b) + log(big(y)) - b * y - log(S(lo) - S(hi)))
    beta2(y, lo) = b -> log(b) + log(b + 1) + log(big(y)) + (b - 1) * log(1 - big(y)) - b * log(1 - big(lo)) - log(1 + b * lo)

    # P(Y > x) of a beta(a, 2) is 1 - x^a (1 + a (1 - x)).
    beta_a(y, lo) = a -> log(a) + log(a + 1) + (a - 1) * log(big(y)) + log(1 - big(y)) -
        log(1 - big(lo)^a * (1 + a * (1 - big(lo))))

    # An outcome, its law in positive parameters `a` and `b`, their values, and the
    # exact density. The mass above 249 is 5e-21 for the first law, and an upper bound of
    # ten million stands for none. The second has the same bounds in the bulk, where
    # Stan's CDF at the far bound has a wrong gradient. The last ends at the end of the
    # support, where Stan's CDF has no finite gradient.
    cases = [
        (300, :(truncated(neg_binomial_2, a, b; lower=250, upper=10_000_000)), [70.0, 50.0], nb2(300, 250, 3000)),
        (300, :(truncated(neg_binomial_2, a, b; lower=250, upper=10_000_000)), [300.0, 50.0], nb2(300, 250, 3000)),
        (300, :(truncated(neg_binomial_2, a, b; lower=250)), [70.0, 50.0], nb2(300, 250, 3000)),
        (300, :(truncated(neg_binomial_2, a, b; lower=250)), [300.0, 50.0], nb2(300, 250, 3000)),
        (260, :(truncated(neg_binomial_2, a, b; lower=250, upper=270)), [70.0, 50.0], nb2(260, 250, 270)),
        (70, :(truncated(neg_binomial, a, b; lower=60, upper=10_000)), [2.0, 1.0], nb(70, 60, 1500)),
        (42, :(truncated(binomial, 50, a / (1 + a); lower=40, upper=50)), [0.05 / 0.95], bin(42, 40, 50)),
        (42, :(truncated(binomial, 50, a / (1 + a); lower=40)), [0.05 / 0.95], bin(42, 40, 50)),
        (47.0, :(truncated(gamma, 2.0, a; lower=45.0, upper=60.0)), [1.0], gamma2(47, 45, 60)),
        (50.0, :(truncated(logistic, a, b; lower=45.0, upper=60.0)), [0.5, 1.1],
            located(z -> -z - 2log1p(exp(-z)), z -> 1 / (1 + exp(z)), 50, 45, 60)),
        (50.0, :(truncated(gumbel, a, b; lower=45.0, upper=60.0)), [0.5, 1.1],
            located(z -> -z - exp(-z), z -> -expm1(-exp(-z)), 50, 45, 60)),
        (2e17, :(truncated(cauchy, a, b; lower=1e17, upper=1e30)), [0.5, 1.1],
            located(z -> -log(big(pi)) - log1p(z^2), z -> atan(1 / z) / big(pi), 2e17, 1e17, 1e30)),
        (0.7, :(truncated(beta, 2.0, a; lower=0.5, upper=1.0)), [1.3], beta2(0.7, 0.5)),
        # A lower bound far below the bulk takes nothing away, and neither does its
        # gradient.
        (2000, :(truncated(neg_binomial_2, a, b; lower=1)), [2000.0, 1000.0], nb2(2000, 1, 6000)),
        (520, :(truncated(binomial, 1000, a / (1 + a); lower=1)), [0.52 / 0.48], bin(520, 1, 1000)),
        (0.3, :(truncated(beta, a, 2.0; lower=1e-6)), [2.0], beta_a(0.3, 1e-6)),
        (1001.0, :(truncated(gumbel, a, b; lower=0.0)), [1000.0, 1.4],
            located(z -> -z - exp(-z), z -> -expm1(-exp(-z)), 1001, 0, big"1e6")),
        (1001.0, :(truncated(gumbel, a, b; lower=0.0, upper=1010.0)), [1000.0, 1.4],
            located(z -> -z - exp(-z), z -> -expm1(-exp(-z)), 1001, 0, 1010)),
        # Shapes for which Stan's own gradient is NaN, in the bulk and in the tail,
        # and a whole one.
        (310, :(truncated(neg_binomial_2, a, b; lower=300)), [300.0, 100_000.0], nb2(310, 300, 1000)),
        (250, :(truncated(neg_binomial_2, a, b; lower=243, upper=100_000)), [70.0, 1000.0], nb2(250, 243, 1000)),
        (7, :(truncated(neg_binomial_2, a, b; lower=5)), [5.0, 1.0], nb2(7, 5, 1500)),
        (3, :(truncated(neg_binomial_2, a, b; upper=4)), [5.0, 1.0], nb2(3, 0, 4)),
        # An upper bound far out in the lower tail.
        (-2e17, :(truncated(cauchy, a, b; upper=-1e17)), [0.5, 1.1],
            (m, s) -> -log(big(pi)) - log1p(((m + big"2e17") / s)^2) - log(s) - log(atan(s / (m + big"1e17")) / big(pi))),
    ]
    # One program for all of them. Each law has its own parameters, so the gradient
    # separates them, and the predictive block their values.
    rename(x, i) = x
    rename(x::Symbol, i) = x in (:a, :b, :y) ? Symbol(x, :_, i) : x
    rename(x::Expr, i) = Expr(x.head, map(v -> rename(v, i), x.args)...)
    body = Expr(:block)
    for (i, (_, law, q, _)) in enumerate(cases)
        append!(body.args, [:($(rename(p, i)) ~ flat(; lower=0.0)) for p in (:a, :b)[eachindex(q)]])
        push!(body.args, :($(rename(:y, i)) ~ $(rename(law, i))))
    end
    data = Dict{Symbol,Any}(rename(:y, i) => first(case) for (i, case) in enumerate(cases))
    model = StanBlocks.SlicModel(body, data, @__MODULE__)
    bridge = mktempdir(dir -> cd(() -> stan_instantiate(model).model, dir))
    names = BridgeStan.param_unc_names(bridge)
    q = zeros(length(names))
    at(i, j) = findfirst(==(string((:a, :b)[j], :_, i)), names)
    for (i, case) in enumerate(cases), j in eachindex(case[3])
        q[at(i, j)] = log(case[3][j])
    end
    _, gradient = BridgeStan.log_density_gradient(bridge, q; propto=false, jacobian=false)
    outputs = BridgeStan.param_names(bridge; include_tp=true, include_gq=true)
    values = BridgeStan.param_constrain(bridge, q; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(bridge, 1))
    @testset "$(case[2]) at $(case[3])" for (i, case) in enumerate(cases)
        _, _, p, exact = case
        reference(u) = exact(exp.(u)...)
        u, h = log.(big.(p)), big"1e-25"
        step(j) = [k == j ? h : zero(h) for k in eachindex(u)]
        @test values[findfirst(==("y_$(i)_likelihood"), outputs)] ≈ Float64(reference(u)) rtol=1e-9
        @test [gradient[at(i, j)] for j in eachindex(p)] ≈
            [Float64((reference(u + step(j)) - reference(u - step(j))) / 2h) for j in eachindex(p)] rtol=1e-9 atol=1e-12
    end
end

@testitem "slic: a truncated density without representable mass is rejected" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using BridgeStan
    # A user's family with a CDF alone: past about 1e-16 of upper tail it has no mass.
    @deffun begin
        @lpxf tt_logistic_lpdf(y::real, m::real)::real = logistic_lpdf(y, m, 1.0)
        tt_logistic_lpdfs(y::real, m::real)::real = tt_logistic_lpdf(y, m)
        tt_logistic_lcdf(y::real, m::real)::real = logistic_lcdf(y, m, 1.0)
        tt_logistic_rng(m::real)::real = logistic_rng(m, 1.0)
    end
    problem(model) = mktempdir(dir -> cd(() -> stan_instantiate(model), dir))
    own = problem(@slic (; y=50.0) begin
        m ~ flat()
        y ~ truncated(tt_logistic, m; lower=45.0, upper=60.0)
    end)
    # Stan rejects the point, which the target answers with -Inf.
    @test LogDensityProblems.logdensity(own, [0.0]) == -Inf
    lp, _ = BridgeStan.log_density_gradient(own.model, [44.0]; propto=false, jacobian=false)
    @test lp ≈ -6 - 2log1p(exp(-6)) - log(1 / (1 + exp(1)) - 1 / (1 + exp(16)))
    below = problem(@slic (; y=0.9e-4) begin
        b ~ flat(; lower=0.0)
        y ~ truncated(inv_gamma, 2.0, b; upper=1e-4)
    end)
    @test LogDensityProblems.logdensity(below, [0.0]) == -Inf
end

@testitem "slic: truncated_normal is accurate far outside its limits" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using BridgeStan, QuadGK
    # log P(Z > c), relative to the density at c so that the integrand is of order one.
    lognormpdf(z) = -z^2 / 2 - log(2big(pi)) / 2
    logupper(c) = lognormpdf(c) + log(first(quadgk(t -> exp(-c * t - t^2 / 2), big(0.0), big(20.0); rtol=big"1e-30")))
    # The outcome at its lower limit, at its upper limit, and between them.
    cases = (
        ([-10.0], (m, s) -> logupper((m + 10) / s)),
        ([10.0], (m, s) -> logupper((10 - m) / s)),
        ([9.0], (m, s) -> lognormpdf((9 - m) / s) - log(s)),
    )
    bridges = mktempdir() do dir
        cd(dir) do
            map(cases) do (y, _)
                stan_instantiate(StanBlocks.SlicModel(quote
                    m ~ flat()
                    s ~ flat(; lower=0.0)
                    y ~ truncated_normal(rep_vector(m, 1), rep_vector(s, 1), lo, hi)
                end, Dict{Symbol,Any}(:y => y, :lo => [-10.0], :hi => [10.0]), @__MODULE__)).model
            end
        end
    end
    h, o = big"1e-10", big(0.0)
    for (bridge, (_, reference)) in zip(bridges, cases)
        lp, g = BridgeStan.log_density_gradient(bridge, [0.0, 0.0]; propto=false, jacobian=false)
        exact = Float64[(reference(h, 1 + o) - reference(-h, 1 + o)) / 2h, (reference(o, exp(h)) - reference(o, exp(-h))) / 2h]
        @test lp ≈ Float64(reference(o, 1 + o)) rtol=1e-12
        @test g ≈ exact rtol=1e-12
    end
end
