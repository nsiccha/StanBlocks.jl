"""
`restricted(family, args...; lower, upper)` is Stan's `real<lower=lo> x; x ~
family(args);`: the bounds go on the parameter declaration and the model block
keeps the family's plain kernel, with no truncation normaliser, whatever the
bounds and arguments read. It is the law a hand-written Stan model gets without
`T[,]`, and the one BayesianRegressionModels' `restricted(D, lo, hi)` prior
lowers to (BRM decision `0q18o98`). `truncated(...)` and a family's
`lower=`/`upper=` keep the normalised law. Before, a bounded scalar whose
normaliser moved with a parameter had no plain-kernel spelling at all (snag
`in-slic-declare-996328e0`).
"""
@testitem "slic: restricted(...) bounds the declaration and keeps the plain kernel" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles

    @deffun begin
        @lpxf plainfam_lpdf(y::real, mu::real) = normal_lpdf(y, mu, 1.)
        plainfam_lpdfs(y::real, mu::real) = normal_lpdf(y, mu, 1.)
        plainfam_rng(mu::real) = normal_rng(mu, 1.)
    end
    # name => (model, parameter declaration, model statement)
    shapes = [
        "token, parameter bound" => (@slic((; y=0.3), begin
            a ~ normal(0., 1.); x ~ restricted(normal, 0., 1.; lower=a); y ~ normal(x, 1.)
        end), "real<lower=a> x;", "x ~ normal(0.0, 1.0);"),
        "call, parameter bound" => (@slic((; y=0.3), begin
            a ~ normal(0., 1.); x ~ restricted(normal(0., 1.); lower=a); y ~ normal(x, 1.)
        end), "real<lower=a> x;", "x ~ normal(0.0, 1.0);"),
        "two-sided, parameter argument" => (@slic((; y=0.3), begin
            m ~ normal(0., 1.); x ~ restricted(normal(m, 1.); lower=-0.5, upper=0.5); y ~ normal(x, 1.)
        end), "real<lower=-0.5, upper=0.5> x;", "x ~ normal(m, 1.0);"),
        "upper only" => (@slic((; y=0.3), begin
            b ~ normal(0., 1.); x ~ restricted(normal(0., 1.); upper=b); y ~ normal(x, 1.)
        end), "real<upper=b> x;", "x ~ normal(0.0, 1.0);"),
        "typed vector" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.); x::vector[2] ~ restricted(normal(mu, 1.); lower=0.); y ~ normal(x, 1.)
        end), "vector<lower=0.0>[2] x;", "x ~ normal(mu, 1.0);"),
        "plate cell" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.)
            theta ~ plate(y; outer=(2,)) do yi
                t ~ restricted(normal(mu, 1.); lower=0.); yi ~ normal(t, 1.); t
            end
        end), "vector<lower=0.0>[2] theta_t;", "theta_t[plate_i__pl_1] ~ normal(mu, 1.0);"),
        "@plate for" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.)
            @plate for i in 1:2
                x[i] ~ restricted(normal(mu, 1.); lower=0.); y[i] ~ normal(x[i], 1.)
            end
        end), "vector<lower=0.0>[2] x;", "x[i] ~ normal(mu, 1.0);"),
        "vcat block" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.); tau ~ vcat(exponential(1.), restricted(normal(mu, 1.); lower=0.)); y ~ normal(tau, 1.)
        end), "vector<lower=0.0>[2] tau;", "tau[2] ~ normal(mu, 1.0);"),
        "slice under a flat declaration" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.)
            tau::vector[2] ~ flat(; lower=0.)
            tau[1] ~ restricted(normal(mu, 1.); lower=0.); tau[2] ~ exponential(1.)
            y ~ normal(tau, 1.)
        end), "vector<lower=0.0>[2] tau;", "tau[1] ~ normal(mu, 1.0);"),
        # No `_lcdf`/`_lccdf` companion: the plain kernel needs none.
        "custom family" => (@slic((; y=0.3), begin
            a ~ normal(0., 1.); m ~ normal(0., 1.); x ~ restricted(plainfam(m); lower=a); y ~ normal(x, 1.)
        end), "real<lower=a> x;", "x ~ plainfam(m);"),
        "positive_ordered" => (@slic((; y=[0.3, 0.2]), begin
            mu ~ normal(0., 1.); x::positive_ordered[2] ~ restricted(normal(mu, 1.); upper=3.); y ~ normal(x, 1.)
        end), "positive_ordered[2] x = lower_upper_bound_jacobian(x_free, 0.0, 3.0);", "x ~ normal(mu, 1.0);"),
        # A bound that restates the family's support is no restriction either.
        "restated support" => (@slic((; y=0.3), begin
            r ~ exponential(1.); x ~ restricted(exponential(r); lower=0.); y ~ normal(x, 1.)
        end), "real<lower=0.0> x;", "x ~ exponential(r);"),
    ]
    for (name, (m, decl, statement)) in shapes
        @testset "$name" begin
            code = stan_code(m)
            @test occursin(decl, code)
            @test occursin(statement, stan_block(code, "model"))
            @test !occursin("conditioning", stan_block(code, "model"))
            @test stanc_compiles(m)
        end
    end

    # The same bound written on the family keeps truncating; `restricted` changes
    # only its own statements.
    kwarg = @slic (; y=0.3) begin
        a ~ normal(0., 1.); x ~ normal(0., 1.; lower=a); w ~ restricted(normal(0., 1.); lower=a); y ~ normal(x + w, 1.)
    end
    model = stan_block(stan_code(kwarg), "model")
    @test occursin("x ~ lower_conditioning_normal(a, 0.0, 1.0);", model)
    @test occursin("w ~ normal(0.0, 1.0);", model)
end

"""
A restricted prior's law, given its arguments, is the truncated law, so a
re-draw in generated quantities is the truncated draw. Over a whole prior-only
program that draw is exact only when the normaliser P(lo <= x <= hi | θ) is a
constant; otherwise the program's joint is the plain kernel, which drops it,
and the prior stays a sampled parameter with everything its bounds and
arguments read. This is how a non-exchangeable `ordered` prior is handled
(decision `StanBlocks:ordered-redraw/decisions/2026-10-20T15-03-22-468-1cht6zo`).
"""
@testitem "slic: a restricted prior is re-drawn only where its law allows" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles

    # Constant normaliser: an exact fixed_param prior draw.
    constant = @slic (;) begin
        x ~ restricted(normal(0., 1.); lower=0.5)
    end
    code = stan_code(constant)
    @test strip(stan_block(code, "parameters")) == "{\n}"
    @test occursin("real x = lower_conditioning_normal_rng(0.5, 0.0, 1.0);", stan_block(code, "generated quantities"))
    @test stanc_compiles(constant)

    # A moving normaliser keeps the prior and its bound's source sampled; what
    # only reads them is still drawn.
    moving = @slic (;) begin
        a ~ normal(0., 1.); x ~ restricted(normal(0., 1.); lower=a); z ~ normal(a, 1.)
    end
    code = stan_code(moving)
    params = stan_block(code, "parameters")
    @test occursin("real a;", params)
    @test occursin("real<lower=a> x;", params)
    @test occursin("x ~ normal(0.0, 1.0);", stan_block(code, "model"))
    @test occursin("real z = normal_rng(a, 1.0);", stan_block(code, "generated quantities"))
    @test stanc_compiles(moving)
    moving_arg = @slic (;) begin
        m ~ normal(0., 1.); x ~ restricted(normal(m, 1.); lower=0.)
    end
    code = stan_code(moving_arg)
    @test occursin("real m;", stan_block(code, "parameters"))
    @test occursin("x ~ normal(m, 1.0);", stan_block(code, "model"))
    @test stanc_compiles(moving_arg)
    moving_cell = @slic (;) begin
        a ~ normal(0., 1.)
        theta ~ plate(; outer=(2,)) do i
            t ~ restricted(normal(0., 1.); lower=a); t
        end
    end
    code = stan_code(moving_cell)
    @test occursin("vector<lower=a>[2] theta_t;", stan_block(code, "parameters"))
    @test occursin("theta_t[plate_i__pl_1] ~ normal(0.0, 1.0);", stan_block(code, "model"))
    @test stanc_compiles(moving_cell)

    # Held out given a fit, it is re-drawn from its law given the fitted bound.
    base = @slic begin
        a ~ normal(0., 1.)
        x ~ restricted(normal(s, 1.); lower=a)
        y ~ normal(a, 1.)
    end
    held = base(; y=[0.1, 0.2], s=StanBlocks.stan.maybecv(:s, 0.3))
    code = stan_code(held)
    @test !occursin(" x;", stan_block(code, "parameters"))
    @test occursin("real x = lower_conditioning_normal_rng(a, s, 1.0);", stan_block(code, "generated quantities"))
    @test stanc_compiles(held)
end

@testitem "slic: restricted refuses an observation and malformed calls" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    message(f) = try
        stan_code(f())
        ""
    catch e
        sprint(showerror, e)
    end
    # refused: on an observation the plain kernel is the bare family, so the
    # bounds would change nothing but a support check; a truncated likelihood is
    # `truncated(...)` (snag `in-slic-declare-996328e0`).
    @test occursin("restricted: `y` is an observation", message(() -> @slic((; y=0.3), begin
        mu ~ normal(0., 1.); y ~ restricted(normal(mu, 1.); lower=0.)
    end)))
    # refused: a restriction without a bound is the bare family; say which.
    @test occursin("restricted: provide at least one of `lower=` or `upper=`", message(() -> @slic((; y=0.3), begin
        x ~ restricted(normal(0., 1.)); y ~ normal(x, 1.)
    end)))
    # refused: a misspelt bound silently dropped would change the model
    # (snag `in-cell-interval-c354f5f4`).
    @test occursin("restricted: no keyword argument `uper`", message(() -> @slic((; y=0.3), begin
        x ~ restricted(normal(0., 1.); uper=1.); y ~ normal(x, 1.)
    end)))
    # refused: a plain kernel of a normalised law has no single meaning; restrict
    # the base family, or truncate it.
    @test occursin("restricted: the family slot takes a base distribution family; `truncated` cannot be nested here",
        message(() -> @slic((; y=0.3), begin
            x ~ restricted(truncated(normal(0., 1.); lower=0.); upper=2.); y ~ normal(x, 1.)
        end)))
end

@testitem "slic: a restricted prior has Stan's plain-kernel log density" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using LogDensityProblems
    y = 0.3
    m = @slic (; y) begin
        a ~ normal(0., 1.)
        x ~ restricted(normal(0., 1.); lower=a)
        y ~ normal(x, 1.)
    end
    # Unconstrained (a, u) with x = a + exp(u); the Jacobian is u. No -log Φ(-a).
    hand(q) = begin
        a, x = q[1], q[1] + exp(q[2])
        -a^2 / 2 - x^2 / 2 - (y - x)^2 / 2 + q[2]
    end
    points = ([0.1, -0.3], [-1.5, 0.4], [2.0, -1.0])
    mktempdir() do dir
        cd(dir) do
            prob = stan_instantiate(m)
            for (p, q) in zip(points, points[2:end])
                @test LogDensityProblems.logdensity(prob, p) - LogDensityProblems.logdensity(prob, q) ≈
                    hand(p) - hand(q)
            end

            # The prior-only program samples the same plain-kernel joint.
            prior = @slic (;) begin
                a ~ normal(0., 1.)
                x ~ restricted(normal(0., 1.); lower=a)
            end
            pprob = stan_instantiate(prior)
            @test LogDensityProblems.dimension(pprob) == 2
            phand(q) = hand(q) + (y - (q[1] + exp(q[2])))^2 / 2
            for (p, q) in zip(points, points[2:end])
                @test LogDensityProblems.logdensity(pprob, p) - LogDensityProblems.logdensity(pprob, q) ≈
                    phand(p) - phand(q)
            end

            # Held out given a fit, it is drawn above the fitted bound.
            base = @slic begin
                a ~ normal(0., 1.)
                x ~ restricted(normal(s, 1.); lower=a)
                y ~ normal(a, 1.)
            end
            hprob = stan_instantiate(base(; y=[0.1, 0.2], s=StanBlocks.stan.maybecv(:s, 0.3)))
            rng = BridgeStan.StanRNG(hprob.model, 1234)
            names = BridgeStan.param_names(hprob.model; include_gq=true)
            ix = findfirst(==("x"), names)
            draws = [BridgeStan.param_constrain(hprob.model, [1.7]; include_gq=true, rng)[ix] for _ in 1:200]
            @test all(>=(1.7), draws)
        end
    end
end

"""
`restricted` takes a value family (`ValueFamily`, stanblocks-use §8.5) in its
family slot exactly as it takes a function family: the bounds go on the
declaration, the model block keeps the family's plain kernel, and no CDF
companion is needed unless the prior is re-drawn. A downstream module lowers a
scalar prior whose law integer data chooses to one generated value family and a
declaration bound that the same data chooses (`lower=x_lower`: 0 for the
lognormal branch, `-Inf` for the normal one), so one compiled program serves
every choice. Before, the value family was refused with `restricted: the family
slot takes a function family` (snag `restricted-over-6703b50a`).
"""
@testitem "slic: restricted takes a value family as it takes a function family" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles, eval_state
    strip_value_comments(code) = replace(code, r"^// value UDF .*\n"m => "")
    loud(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    kw(ps...) = Expr(:parameters, (Expr(:kw, k, v) for (k, v) in ps)...)

    # A law that integer data chooses: lognormal for 1, normal otherwise.
    dens = :(rvpick_lpdf(y::real, k::int, a::real, b::real)::real =
        k == 1 ? lognormal_lpdf(y, a, b) : normal_lpdf(y, a, b))
    ptws = :(rvpick_lpdfs(y::real, k::int, a::real, b::real)::real = rvpick_lpdf(y, k, a, b))
    rng = :(rvpick_rng(k::int, a::real, b::real)::real =
        k == 1 ? lognormal_rng(a, b) : normal_rng(a, b))
    cdf = :(rvpick_lcdf(y::real, k::int, a::real, b::real)::real =
        k == 1 ? lognormal_lcdf(y, a, b) : normal_lcdf(y, a, b))
    ccdf = :(rvpick_lccdf(y::real, k::int, a::real, b::real)::real =
        k == 1 ? lognormal_lccdf(y, a, b) : normal_lccdf(y, a, b))
    # Scaffolding twin: the same bodies through the method-registration surface.
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $dens
        $ptws
        $rng
        $cdf
        $ccdf
    end))
    vpick = ValueFamily(:rvpick, :lpdf, dens, ptws, rng, @__MODULE__; lcdf=cdf, lccdf=ccdf)

    data = Dict{Symbol,Any}(:k => 1, :x_lower => 0.0, :y => 0.7)
    code_of(stmts...; data=data) = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, stmts...), data, @__MODULE__)))
    call(F, args...) = Expr(:call, F, args...)
    # name => statements built from a family F (value or function twin)
    shapes(F) = [
        "call form, data bound" => (
            Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :x_lower), call(F, :k, 0.2, 0.5))),
            :(y ~ normal(x, 1.0))),
        "token form, data bound" => (
            Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :x_lower), F, :k, 0.2, 0.5)),
            :(y ~ normal(x, 1.0))),
        "parameter bound" => (:(a ~ normal(0.0, 1.0)),
            Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :a), call(F, :k, 0.2, 0.5))),
            :(y ~ normal(x, 1.0))),
        "two-sided, parameter argument" => (:(m ~ normal(0.0, 1.0)),
            Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => -0.5, :upper => 2.0), call(F, :k, :m, 0.5))),
            :(y ~ normal(x, 1.0))),
        "prior only, re-drawn" => (
            Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :x_lower), call(F, :k, 0.2, 0.5))),),
    ]
    for ((name, sv), (_, sf)) in zip(shapes(vpick), shapes(:rvpick))
        @testset "$name" begin
            d = name == "prior only, re-drawn" ? Dict{Symbol,Any}(:k => 1, :x_lower => 0.0) : data
            @test strip_value_comments(code_of(sv...; data=d)) == code_of(sf...; data=d)
        end
    end

    # The reported shape: the data-chosen bound on the declaration, the plain
    # kernel in the model block.
    m = StanBlocks.SlicModel(Expr(:block, last(first(shapes(vpick)))...), data, @__MODULE__)
    code = stan_code(m)
    @test occursin("real<lower=x_lower> x;", stan_block(code, "parameters"))
    @test occursin("x ~ rvpick(k, 0.2, 0.5);", stan_block(code, "model"))
    @test !occursin("conditioning", stan_block(code, "model"))
    @test stanc_compiles(m)
    pm = StanBlocks.SlicModel(Expr(:block, last(shapes(vpick)[3])...), data, @__MODULE__)
    @test occursin("x ~ rvpick(k, 0.2, 0.5);", stan_block(stan_code(pm), "model"))
    @test stanc_compiles(pm)

    # Prior only with a constant normaliser it is drawn, from the truncated law.
    prior = code_of(last(shapes(vpick)[5])...; data=Dict{Symbol,Any}(:k => 1, :x_lower => 0.0))
    @test occursin("real x = lower_conditioning_rvpick_rng(x_lower, k, 0.2, 0.5);", stan_block(prior, "generated quantities"))

    # The plain kernel needs no CDF companion; the re-draw names the one it needs.
    bare = ValueFamily(:rvpick, :lpdf, dens, ptws, rng, @__MODULE__)
    fitted = code_of(last(first(shapes(bare)))...)
    @test occursin("x ~ rvpick(k, 0.2, 0.5);", stan_block(fitted, "model"))
    msg = loud(() -> code_of(last(shapes(bare)[5])...; data=Dict{Symbol,Any}(:k => 1, :x_lower => 0.0)))
    @test occursin("requires companion `rvpick_lcdf`", msg)
    @test occursin("`lcdf=`", msg)

    # Prior only with a moving normaliser it stays a sampled parameter and is not
    # drawn, so no spelling asks for a CDF companion. Before, a custom family's
    # `restricted` prior here failed with `requires companion …_lcdf`: the draw
    # it never gets was traced anyway (function families too).
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs rvplain_lpdf(y::real, k::int, a::real, b::real)::real = rvpick_lpdf(y, k, a, b)
        rvplain_lpdfs(y::real, k::int, a::real, b::real)::real = rvpick_lpdf(y, k, a, b)
        rvplain_rng(k::int, a::real, b::real)::real = rvpick_rng(k, a, b)
    end))
    moving(F) = (:(a ~ normal(0.0, 1.0)),
        Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :a), call(F, :k, 0.2, 0.5))))
    for (F, label) in ((bare, "rvpick"), (:rvplain, "rvplain"))
        mm = StanBlocks.SlicModel(Expr(:block, moving(F)...), Dict{Symbol,Any}(:k => 1), @__MODULE__)
        c = stan_code(mm)
        @test occursin("real<lower=a> x;", stan_block(c, "parameters"))
        @test occursin("x ~ $label(k, 0.2, 0.5);", stan_block(c, "model"))
        @test !occursin("conditioning", c)
        @test stanc_compiles(mm)
    end

    # The same bound written on the value family's call is the truncated law, as
    # on a function family's (stanblocks-use §8.1); before, it reached the v1
    # boundary `reached a Julia-value position`.
    kwarg(F) = (:(a ~ normal(0.0, 1.0)),
        Expr(:call, :~, :x, Expr(:call, F, kw(:lower => :a), :k, 0.2, 0.5)), :(y ~ normal(x, 1.0)))
    kc = code_of(kwarg(vpick)...)
    @test strip_value_comments(kc) == code_of(kwarg(:rvpick)...)
    @test occursin("real<lower=a> x;", stan_block(kc, "parameters"))
    @test occursin("x ~ lower_conditioning_rvpick(a, k, 0.2, 0.5);", stan_block(kc, "model"))
    observed(F) = (:(m ~ normal(0.0, 1.0)), Expr(:call, :~, :y, Expr(:call, F, kw(:lower => 0.0), :k, :m, 0.5)))
    oc = code_of(observed(vpick)...)
    @test strip_value_comments(oc) == code_of(observed(:rvpick)...)
    @test occursin("y ~ lower_conditioning_rvpick(0.0, k, m, 0.5);", stan_block(oc, "model"))

    # The bounds meet the family's `support=` as they meet a builtin's implied
    # support: a value lognormal restricted above is the builtin's declaration.
    vpos = ValueFamily(:rvpos, :lpdf,
        :(rvpos_lpdf(y::real, a::real)::real = lognormal_lpdf(y, a, 1.0)),
        :(rvpos_lpdfs(y::real, a::real)::real = lognormal_lpdf(y, a, 1.0)),
        :(rvpos_rng(a::real)::real = lognormal_rng(a, 1.0)), @__MODULE__; support=(; lower=0.0))
    pos = code_of(Expr(:call, :~, :x, Expr(:call, :restricted, kw(:upper => 2.0), call(vpos, 0.2))),
        :(y ~ normal(x, 1.0)))
    builtin_pos = code_of(:(x ~ restricted(lognormal(0.2, 1.0); upper=2.0)), :(y ~ normal(x, 1.0)))
    @test stan_block(pos, "parameters") == stan_block(builtin_pos, "parameters")
    @test occursin("x ~ rvpos(0.2);", stan_block(pos, "model"))

    # Still a prior, still refused on an observation.
    msg = loud(() -> code_of(:(mu ~ normal(0.0, 1.0)),
        Expr(:call, :~, :y, Expr(:call, :restricted, kw(:lower => 0.0), call(vpick, :k, :mu, 0.5)))))
    @test occursin("restricted: `y` is an observation", msg)

    # Construction and tracing still define no bindings or methods.
    vfam2 = code2 = s1 = s0 = nothing
    s0 = eval_state(@__MODULE__, StanBlocks)
    vfam2 = ValueFamily(:rvpick, :lpdf, dens, ptws, rng, @__MODULE__; lcdf=cdf, lccdf=ccdf)
    code2 = code_of(last(first(shapes(vfam2)))...)
    s1 = eval_state(@__MODULE__, StanBlocks)
    @test s0 == s1
    @test code2 == code
end

"""
The value-family restricted prior of the item above has Stan's plain-kernel log
density for each choice of its law, with the data-chosen bound on the
declaration: `real<lower=0> x` under the lognormal, `real<lower=-inf> x` (no
bound) under the normal.
"""
@testitem "slic: a value-family restricted prior has the plain-kernel log density" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using LogDensityProblems
    kw(ps...) = Expr(:parameters, (Expr(:kw, k, v) for (k, v) in ps)...)
    vpick = ValueFamily(:rvpick, :lpdf,
        :(rvpick_lpdf(y::real, k::int, a::real, b::real)::real =
            k == 1 ? lognormal_lpdf(y, a, b) : normal_lpdf(y, a, b)),
        :(rvpick_lpdfs(y::real, k::int, a::real, b::real)::real = rvpick_lpdf(y, k, a, b)),
        :(rvpick_rng(k::int, a::real, b::real)::real =
            k == 1 ? lognormal_rng(a, b) : normal_rng(a, b)),
        @__MODULE__)
    body = Expr(:block,
        Expr(:call, :~, :x, Expr(:call, :restricted, kw(:lower => :x_lower), Expr(:call, vpick, :k, 0.2, 0.5))),
        :(y ~ normal(x, 1.0)))
    y = 0.7
    lognormal_kernel(x) = -log(x) - (log(x) - 0.2)^2 / (2 * 0.5^2)
    normal_kernel(x) = -(x - 0.2)^2 / (2 * 0.5^2)
    # Unconstrained u: x = exp(u) with Jacobian u under the lognormal, x = u under the normal.
    hands = (
        (1, 0.0, u -> (x = exp(u); lognormal_kernel(x) - (y - x)^2 / 2 + u)),
        (2, -Inf, u -> normal_kernel(u) - (y - u)^2 / 2),
    )
    points = ([-0.4], [0.3], [1.1])
    mktempdir() do dir
        cd(dir) do
            for (k, lower, hand) in hands
                m = StanBlocks.SlicModel(body, Dict{Symbol,Any}(:k => k, :x_lower => lower, :y => y), @__MODULE__)
                prob = stan_instantiate(m)
                @test LogDensityProblems.dimension(prob) == 1
                for (p, q) in zip(points, points[2:end])
                    @test LogDensityProblems.logdensity(prob, p) - LogDensityProblems.logdensity(prob, q) ≈
                        hand(p[1]) - hand(q[1])
                end
            end
        end
    end
end

@testitem "slic: repeating vector support keeps the family's sized draw" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block

    # Two beta draws on adjacent intervals. There is deliberately no scalar
    # draw or CDF: neither is needed to draw from the family's own support.
    lo, hi = [0.0, 1.0], [1.0, 2.0]
    family = ValueFamily(:adjacent, :lpdf,
        :(adjacent_lpdf(x::vector[n], a::real)::real = sum(adjacent_lpdfs(x, a))),
        :(adjacent_lpdfs(x::vector[n], a::real)::vector[n] =
            [beta_lpdf(x[1], a, 1.0), beta_lpdf(x[2] - 1.0, a, 1.0)]),
        :(adjacent_rng(vector[n], a::real)::vector[n] =
            [beta_rng(a, 1.0), 1.0 + beta_rng(a, 1.0)]),
        @__MODULE__; support=(; lower=lo, upper=hi))
    function program(rhs; fit=false)
        data = Dict{Symbol,Any}(:a0 => 2.0)
        fit && (data[:y] = 0.5)
        model = StanBlocks.SlicModel(quote
            a ~ exponential(1.0)
            w ~ $rhs
            y ~ normal(sum(w), 1.0)
        end, data, @__MODULE__)
        code = stan_code(model)
        @test stanc_check(code; warn_pedantic=false).ok
        code
    end
    for lower in (lo, :([0.0, 1.0]), :(to_vector([0.0, 1.0])))
        for arg in (:a0, :a), fit in (true, false)
            code = program(:(restricted($family, $arg; n=2, lower=$lower)); fit)
            if fit || arg === :a
                @test occursin("vector<lower=", stan_block(code, "parameters"))
                @test occursin("w ~ adjacent($arg);", stan_block(code, "model"))
            else
                @test occursin("w = adjacent_vector_rng(2, a0);", stan_block(code, "generated quantities"))
            end
            @test !occursin("conditioning", code)
        end
    end

    # The call form and an ordinary family call use the same comparison on
    # both sides. A difference in just one coordinate is still a real cut.
    plain = program(:($family(a0; n=2)))
    @test program(:(restricted($family(a0); n=2, upper=$hi))) == plain
    @test program(:($family(a0; n=2, lower=$lo, upper=[1.0, 2.0]))) == plain
    tighter = [0.0, 1.25]
    code = program(:(restricted($family, a; n=2, lower=$tighter)))
    @test occursin("vector<lower=[0.0, 1.25]', upper=[1.0, 2.0]'>[2] w;", stan_block(code, "parameters"))

    # A data input can change even when its current entries match the support.
    for bound in (StanBlocks._constraint_value(tighter), StanBlocks.maybedata(:limits, lo))
        rhs = StanBlocks.CanonicalExpr(family; lower=bound, upper=StanBlocks._constraint_value(hi))
        @test StanBlocks._truncation_bounds(rhs) == (; lower=bound)
    end
end
