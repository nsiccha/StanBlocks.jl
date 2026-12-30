using TestItemRunner

@testsnippet StanBlocksImports begin
    using Random, Statistics
    using StanBlocks
    using LogDensityProblems
    # BridgeStan directly (not just through `instantiate`) for gq draw assertions:
    # `param_names(...; include_gq=true)` + `param_constrain(...; rng=…)`.
    import BridgeStan
    import StanBlocks.stan: @deffun, full_cqual_eq, transpiles, stan_model, stan_code, stanc_check, instantiate
    # View usertypes are not exported; alias so @deffun signatures can name them.
    const RaggedVector = StanBlocks.RaggedVector
    const RaggedMatrix = StanBlocks.RaggedMatrix
    const NestedRaggedVector = StanBlocks.NestedRaggedVector
    using PosteriorDB
end

# Enzyme is the AD backend. `f` is `Const`: only the arguments are differentiated,
# and an unannotated closure would make Enzyme prove that it never writes what
# it captures, which tests nothing a `@juliacompat` method does.
#
# `ENZYME_DOGFOOD` names the ecosystem's dogfood line (`enzyme-use`), which runs
# only on the host that has its libEnzyme build, so CI runs registered Enzyme.
# Registered Enzyme raises `EnzymeRuntimeActivityError` where constant weights
# meet active data, as in `w .* f(y)` and `w' * f(y)`. It also cannot compile the
# derivative of `tgamma`, and gets `digamma`'s wrong at negative half-integers and
# `hypot`'s where the operands differ by more than about 1e8, and it loses
# gradients below about 1e-154 (`skew_emg_cdf.jl`). Dogfood differentiates all of
# them, `tgamma`, `digamma` and `hypot` from `76d5adf` on and the tiny gradients
# from `0be7fc2` on. Those checks stay as written, pinned broken on registered
# Enzyme.
@testsnippet EnzymeGradient begin
    import Enzyme
    const ENZYME_DOGFOOD = isdefined(Enzyme.Compiler, :RestoreSafepointEffectsPass)
    # `f(x...)` and the vector of its gradients, one per argument.
    function gradient(f, x...)
        result = Enzyme.gradient(Enzyme.ReverseWithPrimal, Enzyme.Const(f), x...)
        return result.val, collect(result.derivs)
    end
end

"""
Observation weighting is an ordinary distribution HOF specialised by one base
family token. The compiler-time family selectors must disappear, while the
specialised Stan wrapper retains the selected continuous/discrete suffix and
the original family supplies pointwise likelihoods and predictive draws.
"""
@testitem "slic: weighted observation HOF uses one base family token" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    y_val = [0.2, -0.1, 0.4]
    w_val = [0.5, 1.0, 2.0]
    normal_model = @slic (; y = y_val, w = w_val) begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(normal, w, mu, 1.0)
        mu
    end
    normal_code = stan_code(normal_model)
    normal_model_block = stan_block(normal_code, "model")
    normal_gq_block = stan_block(normal_code, "generated quantities")
    @test occursin("weighted_normal", normal_model_block)
    @test occursin("weighted_normal_lpdf", normal_code)
    @test occursin("weighted_normal_lpdfs", normal_code)
    @test occursin("weighted_vector_normal_rng", normal_gq_block)
    @test !occursin("density(", normal_code)
    @test !occursin("pointwise(", normal_code)
    @test !occursin("predictive(", normal_code)
    @test stanc_compiles(normal_model)

    normal_problem = instantiate(stan_model(normal_model))
    for mu_val in (-0.7, 0.3)
        weighted_loglik = _stan_normal.(y_val, mu_val, 1.0) .- 0.5log(2pi)
        expected = _stan_normal(mu_val, 0.0, 1.0) +
            sum(w_val .* weighted_loglik)
        @test LogDensityProblems.logdensity(normal_problem, [mu_val]) ≈ expected atol=1e-6
    end

    scalar_model = @slic (; y = 0.2, w = 2.5) begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(normal, w, mu, 1.0)
        mu
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("weighted_normal_lpdf", scalar_code)
    @test occursin("weighted_normal_lpdfs", scalar_code)
    @test occursin("weighted_normal_rng", scalar_code)
    @test stanc_compiles(scalar_model)

    poisson_model = @slic (; y = [0, 1, 3], w = [1.0, 0.25, 1.5]) begin
        log_rate ~ normal(0.0, 1.0)
        y ~ weighted(poisson, w, exp(log_rate))
        log_rate
    end
    poisson_code = stan_code(poisson_model)
    poisson_model_block = stan_block(poisson_code, "model")
    poisson_gq_block = stan_block(poisson_code, "generated quantities")
    @test occursin("weighted_poisson", poisson_model_block)
    @test occursin("weighted_poisson_lpmf", poisson_code)
    @test occursin("weighted_poisson_lpmfs", poisson_code)
    @test occursin("weighted_int_poisson_rng", poisson_gq_block)
    @test !occursin("weighted_poisson_lpdf", poisson_code)
    @test stanc_compiles(poisson_model)

    custom_model = @slic (; y = 0.3, w = 0.75, x = 1.2) begin
        y ~ weighted(simple, w, x)
    end
    custom_code = stan_code(custom_model)
    @test occursin("weighted_simple_lpdf", custom_code)
    @test occursin("weighted_simple_lpdfs", custom_code)
    @test occursin("weighted_simple_rng", custom_code)
    @test stanc_compiles(custom_model)

    weighted_prior_error = try
        stan_code(@slic (; w = 2.0) begin
            theta ~ weighted(normal, w, 0.0, 1.0)
            theta
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(weighted_prior_error) &&
        occursin("weighted priors are not supported", weighted_prior_error)

    parameter_weight_error = try
        stan_code(@slic (; y = 0.2) begin
            weight ~ lognormal(0.0, 1.0)
            y ~ weighted(normal, weight, 0.0, 1.0)
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(parameter_weight_error) &&
        occursin("parameter-dependent likelihood weights", parameter_weight_error)
end

"""
Verify `slic: maybecv takes no hold-out mask`.

`maybecv` marks quantities for population prediction given a fit; it never
holds out observations. The element hold-out mask `maybecv(:y, y; held_out =
mask)` was removed, and the keyword is refused with a pointer to fitting on the
kept rows.
"""
@testitem "slic: maybecv takes no hold-out mask" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    maybecv = StanBlocks.stan.maybecv
    y = [0.1, -0.3, 0.5]
    # refused: maybecv marks quantities for population prediction, never holds
    # out observations (user decision 1bwqnxs, principle 0ai5ovp)
    message = try
        maybecv(:y, y; held_out = [false, true, true])
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(message) && occursin("fit the model on the kept rows", message)
    @test_throws ErrorException maybecv(:y, y; mask = [false, true, true])
    m = @slic begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu, 1.0)
    end
    @test occursin("y_likelihood", stan_code(m(; y = maybecv(:y, y))))
end

"""
Verify `slic: an observed input stays held out through every read of it`.

Found with snag `element-hold-out-0f7241b8`. When cv contagion holds an
observation out, its observed input reports `held_out`. `backward!` rewrote the
input's entry from each occurrence it reached, and an occurrence traced before the
observation tainted the input (an earlier `ybar = mean(y)`, a `sum(y)` inside the
observation's own density) cleared the taint again, so the descriptor reported
`y` as not held out while `:fit` was gone. The taint now only grows; the emitted
Stan was already correct.
"""
@testitem "slic: an observed input stays held out through every read of it" tags=[:slic, :plate, :descriptor] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    maybecv = StanBlocks.stan.maybecv
    held_out(m) = only(i.held_out for i in stan_descriptor(m).inputs if i.name === :y)
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.1, -0.3, 0.5, 0.2, 0.4]
    early = @slic begin
        phi ~ normal(0.0, 1.0)
        ybar = mean(y)
        loc = phi .* x
        y ~ normal(loc .+ ybar, 1.0)
    end
    own = @slic begin
        phi ~ normal(0.0, 1.0)
        loc = phi .* x
        @plate for t in 1:5
            y[t] ~ normal(loc[t] + 0.1 * sum(y), 1.0)
        end
    end
    for m in (early, own)
        @test !held_out(m(; x, y))
        tainted = m(; x = maybecv(:x, x), y)
        @test held_out(tainted)
        @test :fit ∉ [op.name for op in stan_descriptor(tainted).operations]
    end
end

"""
Verify `slic: a held-out per-cell observation keeps its predictive twin`.

A held-out observation made inside a plate cell (`y[i] ~ …`) or by a joint
slice (`y[1:3] ~ multi_normal(…)`) lowers to a `y_gen` fill alone. No
`y_likelihood` reads `y`, so `y` leaves the data block and only its size `y_n`
stays. The descriptor used to classify the twin by its stem's data-block
membership, so it reported `y_gen` as `:derived` and offered no `:predict`. The
twin's declaration now carries the compiler's `obs_twin_source` stamp. The
bound models are the control: their descriptors are unchanged.
"""
@testitem "slic: a held-out per-cell observation keeps its predictive twin" tags=[:slic, :plate, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    maybecv = StanBlocks.stan.maybecv
    yv = [0.1, 0.2, -0.3]
    cell = @slic begin
        mu0 ~ std_normal()
        @plate for i in 1:3
            e = mu0 + 0.5
            y[i] ~ normal(e, 1.0)
        end
    end
    slice = @slic begin
        mu0 ~ std_normal()
        y[1:3] ~ multi_normal(rep_vector(mu0, 3), diag_matrix(rep_vector(1.0, 3)))
    end
    ops(d) = [op.name for op in d.operations]
    for m in (cell, slice)
        bound = stan_descriptor(m(; y = yv))
        held = stan_model(m(; y = maybecv(:y, yv)))
        dheld = stan_descriptor(held)
        for d in (bound, dheld)
            gen = only(o for o in d.outputs if o.name === :y_gen)
            @test (gen.generative, gen.source, gen.dims) == (:draw, :y, (3,))
        end
        @test ops(bound) == [:transpile, :instantiate, :fit, :predict]
        @test ops(dheld) == [:transpile, :instantiate, :predict]
        @test :y ∉ [i.name for i in dheld.inputs]
        # The semantic display classifies through the same rows.
        @test occursin("generated quantity / draw of y", sprint(show, MIME"text/plain"(), held))
    end
end

@testitem "slic: a held-out per-cell observation predicts through BridgeStan" tags=[:slic, :plate, :descriptor, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    maybecv = StanBlocks.stan.maybecv
    m = @slic (; y = maybecv(:y, [0.1, 0.2, -0.3])) begin
        mu0 ~ std_normal()
        @plate for i in 1:3
            e = mu0 + 0.5
            y[i] ~ normal(e, 1.0)
        end
    end
    d = stan_descriptor(m)
    pred = stan_execute(d, :predict; draws = [0.0], seed = 1)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == 3
    @test all(isfinite, pred.y_gen)
    @test size(stan_execute(d, :predict; draws = zeros(1, 4), seed = 2).y_gen) == (3, 4)
end

# snag `weighted-custom-33d611a8` (reported from BRM): `weighted(...)` over a
# custom `@lpxf` family whose pointwise twin is sized by one of its OWN arg
# tokens (not by `y`) transpiled-errored with `Typed assignment lp::vector[n] =
# ... is incompatible with inferred RHS type vector[dims(argK)[1]]`. The internal
# `lp` local in the four `y::anything[n]` weighted methods was over-annotated
# `::vector[n]`; a builtin family's pointwise happens to be sized by `y` so it
# unified, but a custom family sized by a different arg (runtime-equal but a
# distinct size token) could not. The wrapper's own runtime dim-guard already
# enforces `dims(weight)[1] == n`, so `lp` takes the pointwise result's own size.
@testitem "slic: weighted HOF over a custom family sized by a non-y arg" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    d_val = [1, 2, 0, 3]
    window_val = [0.5, 1.0, 1.5, 2.0]
    w_val = [1.0, 2.0, 1.0, 3.0]
    model = @slic (; d = d_val, window = window_val, w = w_val) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        d ~ weighted(wcustom, w, mu, sigma, window)
    end
    code = stan_code(model)
    @test occursin("weighted_wcustom_lpmf", code)
    @test occursin("weighted_wcustom_lpmfs", code)
    @test occursin("weighted_int_wcustom_rng", code)
    # The internal `lp` local is NOT forced to the wrapper's `n`; it takes the
    # pointwise result's own (window-sized) type. If a future edit re-adds the
    # `::vector[n]` annotation, `stan_code` above throws and this test errors.
    @test occursin("lp = wcustom_lpmfs", code)
    @test stanc_compiles(model)
end

"""
Location-first 3-arg continuous families (`skew_double_exponential`,
`skew_normal`, `exp_mod_normal`, `pareto_type_2`) sampled with a per-observation
VECTOR location — `y ~ dist(mu_vec, sigma_vec, tau)` — synthesize the sized-token
gq predictive draw `dist_rng(<token>, vector, vector, real)`. The sized-token
`@deffun` overloads must cover a vector LEADING arg (not only `student_t`'s
scalar dof), matching the family's native `@defsig` which already lists
`(vector[n], vector[n], real)`. Snag `stanblocks-skew`: without the vector-leading
overloads the draw matched no method and the generated-quantities block failed to
trace (`AssertionError: tracetype not defined for … skew_double_exponential_rng(
::array[] tokenof, ::vector, ::vector, ::real)`).
"""
@testitem "slic: location-first 3-arg rng gq draw with a vector location" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    y_val   = [0.2, -0.1, 0.4, 0.5]
    mu_val  = [1.0, 2.0, 3.0, 4.0]
    sig_val = [0.5, 0.6, 0.7, 0.8]

    # The sized-token gq draw for a vector location traces AND emits valid Stan.
    # (`stan_code` itself THREW pre-fix, so `stanc_compiles` returning is the
    #  regression signal; the `occursin` pins the specific `_rng` draw.)
    function check(model, dist)
        gq = stan_block(stan_code(model), "generated quantities")
        @test occursin(Regex(dist * raw"\w*_rng\("), gq)
        @test stanc_compiles(model)
    end

    check((@slic (; y = y_val, mu = mu_val, sigma = sig_val) begin
        a ~ normal(0.0, 1.0); y ~ skew_double_exponential(mu .+ a, sigma, 0.25); a
    end), "skew_double_exponential")
    check((@slic (; y = y_val, mu = mu_val, sigma = sig_val) begin
        a ~ normal(0.0, 1.0); y ~ skew_normal(mu .+ a, sigma, 0.25); a
    end), "skew_normal")
    check((@slic (; y = y_val, mu = mu_val, sigma = sig_val) begin
        a ~ normal(0.0, 1.0); y ~ exp_mod_normal(mu .+ a, sigma, 0.25); a
    end), "exp_mod_normal")
    check((@slic (; y = y_val, mu = mu_val, sigma = sig_val) begin
        a ~ normal(0.0, 1.0); y ~ pareto_type_2(mu .+ a, sigma, 1.5); a
    end), "pareto_type_2")

    # Regression guards for the still-scalar-leading paths: student_t keeps its
    # scalar dof, and an all-scalar location still draws.
    @test stanc_compiles(@slic (; y = y_val, mu = mu_val, sigma = sig_val) begin
        a ~ normal(0.0, 1.0); y ~ student_t(3.0, mu .+ a, sigma); a
    end)
    @test stanc_compiles(@slic (; y = y_val) begin
        a ~ normal(0.0, 1.0); s ~ normal(0.0, 1.0)
        y ~ skew_double_exponential(a, exp(s), 0.25); a
    end)
end

"""
Location-first 3-arg continuous families (`skew_double_exponential`,
`skew_normal`, `exp_mod_normal`, `pareto_type_2`) sampled with a per-observation
VECTOR location but a SCALAR scale — `y ~ dist(mu_vec, sigma, tau)`, the SBBRMI
regression shape — synthesize the sized-token gq predictive draw
`dist_rng(<token>, vector, real, real)`. That draw needs BOTH the sized-token
`@deffun` overloads for `(token, loc::vector[n], scale::real, b)` AND the
native `(vector[n], real, real)` / `(vector[n], real, vector[n])` `@defsig`
rows: without the overloads the 4-arg token call matches no method and the
generated-quantities block fails to trace (`AssertionError: tracetype not
defined for … skew_double_exponential_rng(::array[] tokenof, ::vector, ::real,
::real)`), and the `@defsig` rows alone do not fix it. Snag
`sbbrmi-response-f3ed0938`.
"""
@testitem "slic: location-first 3-arg rng gq draw with a scalar scale" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    y_val  = [0.2, -0.1, 0.4, 0.5]
    mu_val = [1.0, 2.0, 3.0, 4.0]

    # The sized-token gq draw for a vector location + scalar scale traces AND
    # emits valid Stan. (`stan_code` itself THREW pre-fix, so `stanc_compiles`
    # returning is the regression signal; the `occursin` pins the `_rng` draw.)
    function check(model, dist)
        gq = stan_block(stan_code(model), "generated quantities")
        @test occursin(Regex(dist * raw"\w*_rng\("), gq)
        @test stanc_compiles(model)
    end

    check((@slic (; y = y_val, mu = mu_val) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ skew_double_exponential(mu .+ a, sigma, 0.25); a
    end), "skew_double_exponential")
    check((@slic (; y = y_val, mu = mu_val) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ skew_normal(mu .+ a, sigma, 0.25); a
    end), "skew_normal")
    check((@slic (; y = y_val, mu = mu_val) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ exp_mod_normal(mu .+ a, sigma, 0.25); a
    end), "exp_mod_normal")
    check((@slic (; y = y_val, mu = mu_val) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ pareto_type_2(mu .+ a, sigma, 1.5); a
    end), "pareto_type_2")

    # The vector-third-arg row `(vector[n], real, vector[n])` behind the
    # untyped `b`: a per-observation tau draws and passes stanc.
    @test stanc_compiles(@slic (; y = y_val, mu = mu_val, tau = [0.1, 0.2, 0.3, 0.4]) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ skew_double_exponential(mu .+ a, sigma, tau); a
    end)

    # The zero-row shape transpiles and passes stanc through the same `n == 0`
    # guard the other sized companions carry.
    @test stanc_compiles(@slic (; y = Float64[], mu = Float64[]) begin
        a ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ skew_double_exponential(mu .+ a, sigma, 0.1); a
    end)
end

"""
Sized 3-arg `_rng` companions must guard empty segments (snag
`sized-rng-compan-225549a9`). Stan Math ≤5.3.0 sizes a vectorized draw off
ALL args with scalars counting as size 1, so a scalar arg beside empty
segments runs the draw loop once over a null data pointer (SIGSEGV —
proven for `student_t` under ASan; the scalar `nu` is the whole family
difference vs the safe `normal_rng`). The companions early-return the
empty draw when the size token is 0; the `else` branch is the exact
previous body, so non-empty draws are unchanged.
"""
@testitem "slic: sized 3-arg rng companions guard empty segments" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    # Catch-all (container args): the GQ draw still routes through the sized
    # companion, the companion carries the token-0 guard, the `else` branch
    # keeps the exact previous body, and the model passes stanc.
    container_model = @slic (; y = [0.2, -0.1], mu = [1.0, 2.0], sigma = [0.5, 0.6]) begin
        a ~ normal(0.0, 1.0); y ~ student_t(3.0, mu .+ a, sigma); a
    end
    container_code = stan_code(container_model)
    @test occursin("student_t_vector_rng(", stan_block(container_code, "generated quantities"))
    container_fns = stan_block(container_code, "functions")
    @test occursin("n == 0", container_fns)
    @test occursin("to_vector(student_t_rng(nu, a, b))", container_fns)
    @test stanc_compiles(container_model)

    # All-scalar args: same guard posture on the `rep_vector` overload.
    scalar_model = @slic (; y = [0.2, -0.1]) begin
        a ~ normal(0.0, 1.0); s ~ normal(0.0, 1.0)
        y ~ student_t(3.0, a, exp(s)); a
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("student_t_vector_rng(", stan_block(scalar_code, "generated quantities"))
    scalar_fns = stan_block(scalar_code, "functions")
    @test occursin("n == 0", scalar_fns)
    @test occursin("to_vector(student_t_rng(nu, rep_vector(a, n), b))", scalar_fns)
    @test stanc_compiles(scalar_model)

    # The zero-row shape itself: an empty observation vector transpiles and
    # passes stanc — pre-fix this emitted the unguarded native call.
    empty_model = @slic (; y = Float64[], mu = Float64[], sigma = Float64[]) begin
        a ~ normal(0.0, 1.0); y ~ student_t(3.0, mu .+ a, sigma); a
    end
    @test stanc_compiles(empty_model)

    # Live proof: instantiating the empty model and constraining with an RNG
    # executes the guarded GQ draw and returns only `a` — pre-fix this call
    # crashed the process inside `student_t_rng`.
    empty_problem = instantiate(stan_model(empty_model))
    empty_names = BridgeStan.param_names(empty_problem.model; include_tp = true, include_gq = true)
    @test "a" in empty_names
    empty_draw = BridgeStan.param_constrain(
        empty_problem.model, zeros(LogDensityProblems.dimension(empty_problem));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(empty_problem.model, 1234),
    )
    @test length(empty_draw) == LogDensityProblems.dimension(empty_problem)
end

"""
Generalized empty-segment audit (todo 19n8abc): every sized `_rng` companion
whose native call mixes scalar and container args early-returns the empty draw
when the size token is 0. Stan Math ≤5.3.0 sizes a vectorized draw off ALL args
with scalars counting as size 1, so a scalar beside an empty segment runs the
draw loop once over a null data pointer (the student-t SIGSEGV class, snag
sized-rng-compan-225549a9). Each companion's `else` branch keeps its exact
previous body, so non-empty draws are unchanged.
"""
@testitem "slic: sized rng companions guard empty segments (generalized audit)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    # 2-arg continuous, catch-all scalar mix — the exact student-t replay shape
    # (scalar scale beside a container location).
    normal_model = @slic (; y = [0.2, -0.1], mu = [1.0, 2.0]) begin
        a ~ normal(0.0, 1.0); s ~ normal(0.0, 1.0)
        y ~ normal(mu .+ a, exp(s)); a
    end
    normal_code = stan_code(normal_model)
    @test occursin("normal_vector_rng(", stan_block(normal_code, "generated quantities"))
    normal_fns = stan_block(normal_code, "functions")
    @test occursin("n == 0", normal_fns)
    @test occursin("to_vector(normal_rng(a, b))", normal_fns)
    @test stanc_compiles(normal_model)

    # 2-arg continuous, all-scalar args: same guard on the `rep_vector` overload.
    scalar_model = @slic (; y = [0.2, -0.1]) begin
        a ~ normal(0.0, 1.0); s ~ normal(0.0, 1.0)
        y ~ normal(a, exp(s)); a
    end
    scalar_fns = stan_block(stan_code(scalar_model), "functions")
    @test occursin("n == 0", scalar_fns)
    @test occursin("to_vector(normal_rng(rep_vector(a, n), b))", scalar_fns)
    @test stanc_compiles(scalar_model)

    # 2-arg discrete catch-all scalar mix.
    nb_model = @slic (; z = [2, 5, 3], mu = [1.0, 2.0, 3.0]) begin
        phi ~ normal(0.0, 1.0)
        z ~ neg_binomial_2(mu, exp(phi)); phi
    end
    nb_code = stan_code(nb_model)
    @test occursin("neg_binomial_2_int_rng(", stan_block(nb_code, "generated quantities"))
    nb_fns = stan_block(nb_code, "functions")
    @test occursin("n == 0", nb_fns)
    @test occursin("neg_binomial_2_rng(a, b)", nb_fns)
    @test stanc_compiles(nb_model)

    # binomial / beta_binomial / binomial_logit: scalar-mix natives.
    bin_model = @slic (; z = [2, 5, 3], N = [10, 10, 10]) begin
        theta ~ beta(1.0, 1.0)
        z ~ binomial(N, theta); theta
    end
    bin_fns = stan_block(stan_code(bin_model), "functions")
    @test occursin("n == 0", bin_fns)
    @test occursin("binomial_rng(N, p)", bin_fns)
    @test stanc_compiles(bin_model)

    bb_model = @slic (; z = [2, 5, 3], N = [10, 10, 10]) begin
        a ~ normal(0.0, 1.0); b ~ normal(0.0, 1.0)
        z ~ beta_binomial(N, exp(a), exp(b)); a
    end
    bb_fns = stan_block(stan_code(bb_model), "functions")
    @test occursin("n == 0", bb_fns)
    @test occursin("beta_binomial_rng(N, a, b)", bb_fns)
    @test stanc_compiles(bb_model)

    blogit_model = @slic (; z = [2, 5, 3], N = [10, 10, 10]) begin
        a ~ normal(0.0, 1.0)
        z ~ binomial_logit(N, a); a
    end
    blogit_fns = stan_block(stan_code(blogit_model), "functions")
    @test occursin("n == 0", blogit_fns)
    @test occursin("binomial_rng(N, inv_logit(eta))", blogit_fns)
    @test stanc_compiles(blogit_model)

    # GLM: a 0-row design matrix early-returns via `m == 0`.
    glm_model = @slic (; X = zeros(0, 2), y = Float64[]) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        sigma ~ exponential(1.0; lower = 0.0)
        y ~ normal_id_glm(X, 0.0, beta_pop, sigma)
    end
    glm_fns = stan_block(stan_code(glm_model), "functions")
    @test occursin("m == 0", glm_fns)
    @test occursin("normal_id_glm_rng(X, alpha, beta, sigma)", glm_fns)
    @test stanc_compiles(glm_model)

    # Sized std_normal draw: the vector-prior redraw routes through the guarded
    # companion (`normal_rng` with the scalar `1` beside the sized container).
    std_model = @slic (; n = 3) begin
        x ~ std_normal(; n = n)
        x
    end
    std_code = stan_code(std_model)
    @test occursin("std_normal_vector_rng(", stan_block(std_code, "generated quantities"))
    std_fns = stan_block(std_code, "functions")
    @test occursin("n == 0", std_fns)
    @test occursin("to_vector(normal_rng(rep_vector(0, n), 1))", std_fns)
    @test stanc_compiles(std_model)

    # `vector_std_normal_rng(n)` helper: same scalar-`1` mix, same guard.
    vsn_model = @slic (; n = 5, obs = [0.1, -0.2, 0.3, -0.4, 0.5]) begin
        mu ~ std_normal(; n = n)
        obs ~ normal(mu, 1.0)
        y_rep = vector_std_normal_rng(n)
    end
    vsn_fns = stan_block(stan_code(vsn_model), "functions")
    @test occursin("vector_std_normal_rng(", vsn_fns)
    @test occursin("n == 0", vsn_fns)
    @test stanc_compiles(vsn_model)

    # Live proof: the empty continuous + discrete model instantiates and the
    # RNG constrain executes both guarded GQ draws — pre-fix this crashed the
    # process inside the vectorized native.
    empty_model = @slic (; y = Float64[], mu = Float64[], z = Int[], mu2 = Float64[]) begin
        a ~ normal(0.0, 1.0)
        s ~ normal(0.0, 1.0)
        phi ~ normal(0.0, 1.0)
        y ~ normal(mu .+ a, exp(s))
        z ~ neg_binomial_2(mu2 .+ exp(a), exp(phi))
        a
    end
    @test stanc_compiles(empty_model)
    empty_problem = instantiate(stan_model(empty_model))
    empty_names = BridgeStan.param_names(empty_problem.model; include_tp = true, include_gq = true)
    @test "a" in empty_names
    empty_draw = BridgeStan.param_constrain(
        empty_problem.model, zeros(LogDensityProblems.dimension(empty_problem));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(empty_problem.model, 1234),
    )
    @test length(empty_draw) == LogDensityProblems.dimension(empty_problem)
end

"""
`vector_exponential_rng` is a single-native-arg companion, so the draw loop is
bound by that arg's own size — the same immunity as the 1-arg loops (audit todo
19n8abc), no `n == 0` guard. The `to_vector` wrapper is load-bearing instead:
the vectorized native returns `array[] real`, so without it stanc rejects the
emitted helper (snag replaying-a-zero-ab1b204c).
"""
@testitem "slic: vector_exponential_rng draws empty at n=0" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    exp_model = @slic (; n = 0) begin
        s ~ normal(0.0, 1.0)
        y_rep = vector_exponential_rng(exp(s), n)
        y_rep
    end
    exp_code = stan_code(exp_model)
    @test occursin("vector_exponential_rng(exp(s), n)", stan_block(exp_code, "generated quantities"))
    exp_fns = stan_block(exp_code, "functions")
    @test occursin("to_vector(exponential_rng(rep_vector(rate, n)))", exp_fns)
    @test stanc_compiles(exp_model)

    # Live proof: the empty GQ draw executes through the RNG constrain — the
    # single native arg binds the loop to zero iterations, no scalar to replay
    # the empty-segment SIGSEGV against.
    exp_problem = instantiate(stan_model(exp_model))
    exp_names = BridgeStan.param_names(exp_problem.model; include_tp = true, include_gq = true)
    @test "s" in exp_names
    exp_draw = BridgeStan.param_constrain(
        exp_problem.model, zeros(LogDensityProblems.dimension(exp_problem));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(exp_problem.model, 1234),
    )
    # The draw carries the GQ scalars: `s` only — the empty `y_rep` draw
    # contributes zero elements.
    @test length(exp_draw) == 1
    @test isfinite(exp_draw[1])

    # Non-empty control: the `to_vector` wrap leaves ordinary draws working.
    exp3_model = @slic (; n = 3) begin
        s ~ normal(0.0, 1.0)
        y_rep = vector_exponential_rng(exp(s), n)
        y_rep
    end
    @test stanc_compiles(exp3_model)
    exp3_problem = instantiate(stan_model(exp3_model))
    exp3_draw = BridgeStan.param_constrain(
        exp3_problem.model, zeros(LogDensityProblems.dimension(exp3_problem));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(exp3_problem.model, 1234),
    )
    # `s` plus the three exponential draws, all positive reals.
    @test length(exp3_draw) == 4
    @test all(x -> isfinite(x) && x > 0, exp3_draw[2:4])
end

"""
Truncation, threshold censoring, and interval observations are distribution
HOFs selected from one base-family token. Optional bounds are compile-time
syntax: omission and explicit `nothing` choose the same side-specific Stan
family, while no `Nothing` value or selector call survives code generation.
"""
@testitem "slic: truncated/censored/interval-censored distribution HOFs" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: cdf_normal, stanc_compiles, stan_block

    # The same-day semantic spellings were removed, not retained as aliases.
    for old_name in (:conditioned, :clamped, :interval_evidence)
        @test !isdefined(StanBlocks, old_name)
        @test !isdefined(StanBlocks.builtin, old_name)
    end

    lower_omitted = @slic (; y = 0.2) begin
        theta ~ truncated(normal, 0.0, 1.0; lower = 0.0)
        y ~ normal(theta, 1.0)
        theta
    end
    lower_explicit = @slic (; y = 0.2) begin
        theta ~ truncated(normal, 0.0, 1.0; lower = 0.0, upper = nothing)
        y ~ normal(theta, 1.0)
        theta
    end
    for model in (lower_omitted, lower_explicit)
        code = stan_code(model)
        @test occursin("real<lower=0.0> theta", code)
        @test occursin("lower_conditioning_normal_lpdf", code)
        @test !occursin("upper_conditioning_normal_lpdf", code)
        @test !occursin("Nothing", code)
        @test !occursin("nothing", code)
        @test stanc_compiles(model)
    end

    typed_prior = @slic (; y = 0.2) begin
        theta::real ~ truncated(normal, 0.0, 1.0; upper = 1.0)
        y ~ normal(theta, 1.0)
        theta
    end
    typed_code = stan_code(typed_prior)
    @test occursin("real<upper=1.0> theta", typed_code)
    @test occursin("upper_conditioning_normal_lpdf", typed_code)
    @test stanc_compiles(typed_prior)

    missing_bounds_error = try
        stan_code(@slic begin
            theta ~ truncated(normal, 0.0, 1.0)
            theta
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(missing_bounds_error)
    @test occursin("provide at least one of `lower=` or `upper=`", missing_bounds_error)

    for (name, build) in (
        ("censored", () -> stan_code(@slic begin
            theta ~ censored(normal, 0.0, 1.0; lower = -1.0, upper = 1.0)
            theta
        end)),
        ("interval_censored", () -> stan_code(@slic begin
            theta ~ interval_censored(normal, -1.0, 1.0, 0.0, 1.0)
            theta
        end)),
    )
        prior_error = try
            build()
            nothing
        catch err
            sprint(showerror, err)
        end
        @test !isnothing(prior_error)
        @test occursin("$name priors are not supported", prior_error)
    end

    unsupported_error = try
        stan_code(@slic (; y = 1) begin
            y ~ truncated(categorical, [0.4, 0.6]; lower = 1)
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(unsupported_error)
    @test occursin(r"no Stan `categorical_lc(c)?df` companion", unsupported_error)

    normal_y = [-1.0, -0.2, 1.0]
    normal_model = @slic (; y = normal_y, lo = [-1.0, -0.5, 0.0]) begin
        mu ~ normal(0.0, 1.0)
        y ~ censored(normal, mu, 1.0; lower = lo, upper = 1.0)
        mu
    end
    normal_code = stan_code(normal_model)
    @test occursin("clamping_normal_lpdf", normal_code)
    @test occursin("clamping_normal_lpdfs", normal_code)
    @test occursin("clamping_vector_normal_rng", normal_code)
    @test !occursin("density(", normal_code)
    @test !occursin("pointwise(", normal_code)
    @test !occursin("predictive(", normal_code)
    @test !occursin("logcdf(", normal_code)
    @test !occursin("logccdf(", normal_code)
    @test occursin("censored: lower bound must be less than upper bound", normal_code)
    @test occursin("y_likelihood", stan_block(normal_code, "generated quantities"))
    @test stanc_compiles(normal_model)

    poisson_model = @slic (; y = [0, 2, 3]) begin
        log_rate ~ normal(0.0, 1.0)
        y ~ truncated(poisson, exp(log_rate); upper = 3)
        log_rate
    end
    poisson_code = stan_code(poisson_model)
    @test occursin("upper_conditioning_poisson_lpmf", poisson_code)
    @test occursin("upper_conditioning_poisson_lpmfs", poisson_code)
    @test occursin("upper_conditioning_int_poisson_rng", poisson_code)
    @test !occursin("upper_conditioning_poisson_lpdf", poisson_code)
    @test stanc_compiles(poisson_model)

    lower_clamped_poisson = @slic (; y = 2) begin
        log_rate ~ normal(0.0, 1.0)
        y ~ censored(poisson, exp(log_rate); lower = 2)
        log_rate
    end
    lower_clamped_code = stan_code(lower_clamped_poisson)
    @test occursin("lower_clamping_poisson_lpmf", lower_clamped_code)
    @test occursin("lower_clamping_poisson_lpmfs", lower_clamped_code)
    @test occursin("lower_clamping_poisson_rng", lower_clamped_code)
    @test stanc_compiles(lower_clamped_poisson)
    lower_clamped_problem = instantiate(stan_model(lower_clamped_poisson))
    for log_rate in (-0.3, 0.4)
        lambda = exp(log_rate)
        lower_atom = exp(-lambda) * (1.0 + lambda + lambda^2 / 2.0)
        expected = _stan_normal(log_rate, 0.0, 1.0) + log(lower_atom)
        @test LogDensityProblems.logdensity(lower_clamped_problem, [log_rate]) ≈ expected atol=1e-6
    end

    upper_clamped_poisson = @slic (; y = 3) begin
        log_rate ~ normal(0.0, 1.0)
        y ~ censored(poisson, exp(log_rate); upper = 3)
        log_rate
    end
    upper_clamped_code = stan_code(upper_clamped_poisson)
    @test occursin("upper_clamping_poisson_lpmf", upper_clamped_code)
    @test occursin("upper_clamping_poisson_lpmfs", upper_clamped_code)
    @test occursin("upper_clamping_poisson_rng", upper_clamped_code)
    @test stanc_compiles(upper_clamped_poisson)
    upper_clamped_problem = instantiate(stan_model(upper_clamped_poisson))
    for log_rate in (-0.3, 0.4)
        lambda = exp(log_rate)
        through_two = exp(-lambda) * (1.0 + lambda + lambda^2 / 2.0)
        upper_atom = 1.0 - through_two
        expected = _stan_normal(log_rate, 0.0, 1.0) + log(upper_atom)
        @test LogDensityProblems.logdensity(upper_clamped_problem, [log_rate]) ≈ expected atol=1e-6
    end

    interval_model = @slic (; marker = [0, 0, 0], lo = [0, 1, 2], hi = [1, 2, 4]) begin
        log_rate ~ normal(0.0, 1.0)
        marker ~ interval_censored(poisson, lo, hi, exp(log_rate))
        log_rate
    end
    interval_code = stan_code(interval_model)
    @test occursin("interval_evidence_impl_poisson_lpmf", interval_code)
    @test occursin("interval_evidence_impl_poisson_lpmfs", interval_code)
    @test occursin("interval_evidence_impl_int_poisson_rng", interval_code)
    @test occursin("interval_censored: lower bound must be less than upper bound", interval_code)
    @test stanc_compiles(interval_model)

    custom_model = @slic (; y = [-0.4, 0.3]) begin
        y ~ truncated(cdf_normal, 0.0, 1.0; lower = -1.0, upper = 1.0)
    end
    custom_code = stan_code(custom_model)
    @test occursin("conditioning_cdf_normal_lpdf", custom_code)
    @test occursin("cdf_normal_lcdf", custom_code)
    @test occursin("conditioning_vector_cdf_normal_rng", custom_code)
    @test stanc_compiles(custom_model)
    custom_lower_model = @slic (; y = 0.2) begin
        y ~ truncated(cdf_normal, 0.0, 1.0; lower = -1.0)
    end
    custom_lower_code = stan_code(custom_lower_model)
    @test occursin("cdf_normal_lccdf", custom_lower_code)
    @test stanc_compiles(custom_lower_model)

    # BridgeStan validates the probability identities rather than only their
    # emitted names. Explicit base-family calls inside a UDF retain constants.
    truncated_numeric = @slic (; y = 0.2, z = 0.1) begin
        theta ~ normal(0.0, 1.0)
        z ~ normal(theta, 1.0)
        y ~ truncated(normal, 0.0, 1.0; lower = -1.0, upper = 1.0)
        theta
    end
    truncated_problem = instantiate(stan_model(truncated_numeric))
    interval_probability = 0.6826894921370859
    for theta in (-0.7, 0.3)
        expected = _stan_normal(theta, 0.0, 1.0) +
            _stan_normal(0.1, theta, 1.0) +
            _stan_normal(0.2, 0.0, 1.0) - 0.5log(2pi) - log(interval_probability)
        @test LogDensityProblems.logdensity(truncated_problem, [theta]) ≈ expected atol=1e-6
    end

    censored_numeric = @slic (; y = -1.0, z = 0.1) begin
        theta ~ normal(0.0, 1.0)
        z ~ normal(theta, 1.0)
        y ~ censored(normal, 0.0, 1.0; lower = -1.0, upper = 1.0)
        theta
    end
    censored_problem = instantiate(stan_model(censored_numeric))
    for theta in (-0.7, 0.3)
        expected = _stan_normal(theta, 0.0, 1.0) +
            _stan_normal(0.1, theta, 1.0) + log(0.15865525393145707)
        @test LogDensityProblems.logdensity(censored_problem, [theta]) ≈ expected atol=1e-6
    end

    interval_numeric = @slic (; marker = 0, z = 0.1) begin
        theta ~ normal(0.0, 1.0)
        z ~ normal(theta, 1.0)
        marker ~ interval_censored(poisson, 1, 3, 2.0)
        theta
    end
    interval_problem = instantiate(stan_model(interval_numeric))
    # Genuine interval semantics are (1, 3], hence exactly P(X=2)+P(X=3).
    poisson_interval_probability = exp(-2.0) * (2.0 + 4.0 / 3.0)
    for theta in (-0.7, 0.3)
        expected = _stan_normal(theta, 0.0, 1.0) +
            _stan_normal(0.1, theta, 1.0) + log(poisson_interval_probability)
        @test LogDensityProblems.logdensity(interval_problem, [theta]) ≈ expected atol=1e-6
    end

    invalid_bound_problem = instantiate(stan_model(@slic (; y = 0.0) begin
        theta ~ normal(0.0, 1.0)
        y ~ truncated(normal, theta, 1.0; lower = 1.0, upper = -1.0)
        theta
    end))
    # The runtime guard raises Stan's `reject`, a rejection, so the target
    # answers -Inf as Stan's samplers do, and BridgeStan itself raises the
    # guard's message. This exercises the guard rather than merely matching text.
    @test LogDensityProblems.logdensity(invalid_bound_problem, [0.0]) == -Inf
    @test_throws "lower bound must be less than upper bound" BridgeStan.log_density(invalid_bound_problem.model, [0.0])

    # Predictive twins exercise both sized RNG specialisations. Truncated
    # draws remain inside the interval; censored draws can land on either atom
    # but never outside it.
    truncated_gq = instantiate(stan_model(@slic (; y = [-0.2, 0.2, 0.4]) begin
        y ~ truncated(normal, 0.0, 1.0; lower = -0.5, upper = 0.5)
    end))
    truncated_names = BridgeStan.param_names(
        truncated_gq.model; include_tp = true, include_gq = true,
    )
    truncated_idx = findall(n -> startswith(n, "y_gen"), truncated_names)
    truncated_draw = BridgeStan.param_constrain(
        truncated_gq.model, zeros(LogDensityProblems.dimension(truncated_gq));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(truncated_gq.model, 1234),
    )
    @test length(truncated_idx) == 3
    @test all(x -> -0.5 <= x <= 0.5, truncated_draw[truncated_idx])

    censored_gq = instantiate(stan_model(@slic (; y = [-0.5, 0.0, 0.5]) begin
        y ~ censored(normal, 0.0, 3.0; lower = -0.5, upper = 0.5)
    end))
    censored_names = BridgeStan.param_names(censored_gq.model; include_tp = true, include_gq = true)
    censored_idx = findall(n -> startswith(n, "y_gen"), censored_names)
    censored_draw = BridgeStan.param_constrain(
        censored_gq.model, zeros(LogDensityProblems.dimension(censored_gq));
        include_tp = true, include_gq = true,
        rng = BridgeStan.StanRNG(censored_gq.model, 4321),
    )
    @test length(censored_idx) == 3
    @test all(x -> -0.5 <= x <= 0.5, censored_draw[censored_idx])
end

@testitem "slic: distribution HOFs accept a family call in the token position" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag hof-call-form-fa-b2bfce08: `y ~ censored(normal(mu, sigma); lower=lo)`
    # died with `` `tracetype` not defined for _argN_1::anything! `` because the
    # expansion-time rewrite re-traced before likelihood lowering's loud family
    # check could run. The call form now desugars to the token form at expansion
    # time, so each pair below emits byte-identical Stan (the token side stays
    # covered by the :stanc/:bridgestan HOF items).
    censored_call = stan_code(@slic (; y = 0.2) begin
        mu ~ normal(0.0, 1.0)
        y ~ censored(normal(mu, 1.0); lower = -1.0)
        mu
    end)
    censored_token = stan_code(@slic (; y = 0.2) begin
        mu ~ normal(0.0, 1.0)
        y ~ censored(normal, mu, 1.0; lower = -1.0)
        mu
    end)
    @test censored_call == censored_token
    @test occursin("y_likelihood", censored_call)

    truncated_call = stan_code(@slic (; y = 0.2) begin
        theta ~ truncated(normal(0.0, 1.0); lower = 0.0)
        y ~ normal(theta, 1.0)
        theta
    end)
    truncated_token = stan_code(@slic (; y = 0.2) begin
        theta ~ truncated(normal, 0.0, 1.0; lower = 0.0)
        y ~ normal(theta, 1.0)
        theta
    end)
    @test truncated_call == truncated_token

    interval_call = stan_code(@slic (; y = 0.2) begin
        mu ~ normal(0.0, 1.0)
        y ~ interval_censored(normal(mu, 1.0), -1.0, 1.0)
        mu
    end)
    interval_token = stan_code(@slic (; y = 0.2) begin
        mu ~ normal(0.0, 1.0)
        y ~ interval_censored(normal, -1.0, 1.0, mu, 1.0)
        mu
    end)
    @test interval_call == interval_token

    weighted_call = stan_code(@slic (; y = 0.2, w = 2.5) begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(normal(mu, 1.0), w)
        mu
    end)
    weighted_token = stan_code(@slic (; y = 0.2, w = 2.5) begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(normal, w, mu, 1.0)
        mu
    end)
    @test weighted_call == weighted_token

    custom_call = stan_code(@slic (; y = 0.3, w = 0.75, x = 1.2) begin
        y ~ weighted(simple(x), w)
    end)
    custom_token = stan_code(@slic (; y = 0.3, w = 0.75, x = 1.2) begin
        y ~ weighted(simple, w, x)
    end)
    @test custom_call == custom_token

    missing_family_error = try
        stan_code(@slic (; y = 0.2) begin
            y ~ censored(; lower = -1.0)
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(missing_family_error) &&
        occursin("missing family argument", missing_family_error)

    nontoken_error = try
        stan_code(@slic (; y = 0.2) begin
            mu ~ normal(0.0, 1.0)
            y ~ censored(mu; lower = -1.0)
            mu
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(nontoken_error) &&
        occursin("expected a base distribution function token", nontoken_error)
    @test !occursin("tracetype", nontoken_error)

    family_kwargs_error = try
        stan_code(@slic (; y = 0.2) begin
            mu ~ normal(0.0, 1.0)
            y ~ censored(normal(mu, 1.0; lower = 0.0); lower = -1.0)
            mu
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(family_kwargs_error) &&
        occursin("takes only positional arguments", family_kwargs_error)

    weighted_nontoken_error = try
        stan_code(@slic (; y = 0.2, w = 2.5) begin
            mu ~ normal(0.0, 1.0)
            y ~ weighted(mu, w)
            mu
        end)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(weighted_nontoken_error) &&
        occursin("expected a base distribution function token", weighted_nontoken_error)
end

@testitem "slic: weighted HOF over a bounded combinator" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    # Snag weighted-over-ce-a55869f3: a power-weighted censored / truncated /
    # interval-censored observation failed at transpile in both spellings —
    # `censored is missing lpxf_expr` (token form) and "the family call
    # `lower_clamping(...)` takes only positional arguments" (call form).
    # `weighted`'s family slot now also takes a bounded combinator: density and
    # pointwise are scaled by `w`, the draw is the combinator's own.
    y = [0.1, 0.6, 1.0, 0.3]
    lo = [0.1, 0.2, 0.15, 0.3]
    hi = [1.0, 1.0, 1.0, 1.0]
    w = [1.0, 0.5, 0.0, 2.0]
    data = (; y, lo, hi, w)
    spellings = (
        censored = (
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(censored(normal(mu, sigma); lower = lo), w)
            end),
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(censored, w, normal, mu, sigma; lower = lo)
            end),
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(censored, w, normal(mu, sigma); lower = lo, upper = nothing)
            end),
        ),
        truncated = (
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(truncated(normal(mu, sigma); lower = lo, upper = hi), w)
            end),
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(truncated, w, normal, mu, sigma; lower = lo, upper = hi)
            end),
        ),
        interval = (
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(interval_censored(normal(mu, sigma), lo, hi), w)
            end),
            @slic(data, begin
                mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
                y ~ weighted(interval_censored, w, normal, lo, hi, mu, sigma)
            end),
        ),
    )
    wrappers = (
        censored = "weighted_lower_clamping_normal",
        truncated = "weighted_conditioning_normal",
        interval = "weighted_interval_evidence_impl_normal",
    )
    for (name, models) in pairs(spellings)
        codes = map(stan_code, models)
        @test all(==(first(codes)), codes)
        code = first(codes)
        wrapper = getproperty(wrappers, name)
        @test occursin("y ~ $wrapper(", stan_block(code, "model"))
        @test occursin("$(wrapper)_lpdfs", code)
        @test occursin(replace(wrapper, "weighted_" => "weighted_vector_", count = 1) * "_rng",
            stan_block(code, "generated quantities"))
        for selector in ("density(", "pointwise(", "predictive(", "logcdf(", "logccdf(")
            @test !occursin(selector, code)
        end
        @test stanc_compiles(first(models))
    end

    # The weighted density and pointwise likelihood are the unweighted
    # combinator's, scaled per observation by `w`.
    gq(problem, x; seed = 1) = Dict(zip(
        BridgeStan.param_names(problem.model; include_tp = true, include_gq = true),
        BridgeStan.param_constrain(problem.model, x; include_tp = true, include_gq = true,
            rng = BridgeStan.StanRNG(problem.model, seed)),
    ))
    pick(d, stem, n) = [d["$stem.$i"] for i in 1:n]
    unweighted = @slic(data, begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ censored(normal(mu, sigma); lower = lo)
    end)
    weighted_problem = instantiate(stan_model(first(spellings.censored)))
    unweighted_problem = instantiate(stan_model(unweighted))
    for x in ([0.2, -0.3], [-0.5, 0.4])
        ll = pick(gq(unweighted_problem, x), "y_likelihood", 4)
        expected = LogDensityProblems.logdensity(unweighted_problem, x) - sum(ll) + sum(w .* ll)
        @test LogDensityProblems.logdensity(weighted_problem, x) ≈ expected atol = 1e-8
        @test pick(gq(weighted_problem, x), "y_likelihood", 4) ≈ w .* ll atol = 1e-10
    end
    # The draw ignores the weight and keeps the censored law: never below `lo`.
    draws = reduce(vcat, [pick(gq(weighted_problem, [0.2, -0.3]; seed), "y_gen", 4) for seed in 1:50])
    @test all(draws .>= repeat(lo, 50))
    @test any(draws .== repeat(lo, 50))

    # A per-cell observation (scalar weight) is the same law.
    plate_problem = instantiate(stan_model(@slic(data, begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        @plate for i in 1:4
            y[i] ~ weighted(censored(normal(mu, sigma); lower = lo[i]), w[i])
        end
    end)))
    @test LogDensityProblems.logdensity(plate_problem, [0.2, -0.3]) ≈
        LogDensityProblems.logdensity(weighted_problem, [0.2, -0.3]) atol = 1e-8

    # A ragged observation takes the same law per group, in both spellings and
    # in a plate cell. The ragged broadcast slices only top-level arguments, so
    # a family CALL is spliced to the token form first; before this snag even
    # a plain `censored(normal(mu, s); lower=lo)` failed on a ragged observation.
    groups(v) = [v[1:2], v[3:3], v[4:4]]
    ragged_data = (; yr = groups(y), lor = groups(lo), wr = groups(w))
    ragged_call = @slic(ragged_data, begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        yr ~ weighted(censored(normal(mu, sigma); lower = lor), wr)
    end)
    ragged_token = @slic(ragged_data, begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        yr ~ weighted(censored, wr, normal, mu, sigma; lower = lor)
    end)
    @test stan_code(ragged_call) == stan_code(ragged_token)
    ragged_problem = instantiate(stan_model(ragged_call))
    ll = pick(gq(unweighted_problem, [0.2, -0.3]), "y_likelihood", 4) .* w
    @test LogDensityProblems.logdensity(ragged_problem, [0.2, -0.3]) ≈
        LogDensityProblems.logdensity(weighted_problem, [0.2, -0.3]) atol = 1e-8
    @test pick(gq(ragged_problem, [0.2, -0.3]), "yr_likelihood", 3) ≈
        [ll[1] + ll[2], ll[3], ll[4]] atol = 1e-10
    @test stanc_compiles(@slic((; yr = groups(y), lor = groups(lo)), begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        yr ~ censored(normal(mu, sigma); lower = lor)
    end))
    cell_code = stan_code(@slic(ragged_data, begin
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        pred ~ plate(yr, lor, wr; outer = 3) do yi, li, wi
            yi ~ weighted(censored(normal(mu, sigma); lower = li), wi)
        end
    end))
    @test occursin("yr_gen", stan_block(cell_code, "generated quantities"))
    @test occursin("yr_likelihood", stan_block(cell_code, "generated quantities"))
    @test first(stanc_check(cell_code))

    # A declared-unbound response draws with the combinator's shape: the
    # censoring bound, not the weight, sets the axis.
    prior = StanBlocks.SlicModel(quote
        mu ~ normal(0.0, 1.0); sigma ~ exponential(1.0)
        y ~ weighted(censored(normal(mu, sigma); lower = lo), w)
    end, Dict{Symbol,Any}(:lo => lo, :w => w), @__MODULE__, (:y,))
    prior_code = stan_code(prior)
    @test occursin("vector[lo_n] y = weighted_vector_lower_clamping_normal_rng(",
        stan_block(prior_code, "generated quantities"))
    @test stanc_compiles(prior)

    # A discrete base family selects the `_lpmf` wrappers and integer draws.
    counts_model = @slic((; k = [2, 3, 2, 5], w), begin
        log_rate ~ normal(0.0, 1.0)
        k ~ weighted(censored(poisson(exp(log_rate)); lower = 2), w)
    end)
    counts_code = stan_code(counts_model)
    @test occursin("weighted_lower_clamping_poisson_lpmf", counts_code)
    @test occursin("weighted_int_lower_clamping_poisson_rng", counts_code)
    @test stanc_compiles(counts_model)

    refusal(build) = try
        build()
        nothing
    catch err
        sprint(showerror, err)
    end
    # refused: a bound on `weighted` with a base family names no combinator
    # (truncated or censored?); it was silently dropped before this snag (dev §1).
    base_bound = refusal(() -> stan_code(@slic(data, begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(normal, w, mu, 1.0; lower = lo)
    end)))
    @test !isnothing(base_bound) && occursin("alone is a base family", base_bound)
    # refused: a bound written both on `weighted` and on its combinator call
    # must not silently resolve to either.
    double_bound = refusal(() -> stan_code(@slic(data, begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(censored(normal(mu, 1.0); lower = lo), w; lower = lo)
    end)))
    @test !isnothing(double_bound) && occursin("no `truncated`/`censored` token to bound", double_bound)
    # refused: weighting tempers evidence and has no CDF or law of its own, so
    # there is nothing for a combinator to censor.
    censored_weighted = refusal(() -> stan_code(@slic(data, begin
        mu ~ normal(0.0, 1.0)
        y ~ censored(weighted(normal(mu, 1.0), w); lower = lo)
    end)))
    @test !isnothing(censored_weighted) && occursin("`weighted` cannot be nested here", censored_weighted)
    # refused: the nested token form keeps `censored`'s own at-least-one-bound rule.
    missing_bound = refusal(() -> stan_code(@slic(data, begin
        mu ~ normal(0.0, 1.0)
        y ~ weighted(censored, w, normal, mu, 1.0)
    end)))
    @test !isnothing(missing_bound) && occursin("provide at least one of `lower=` or `upper=`", missing_bound)
end

"""
Verify `slic: interval_censored takes the interval by keyword; combinators refuse unknown keywords`.

Snag `in-cell-interval-c354f5f4` (from BRM, decision `0jz7uw4`).
`y ~ interval_censored(normal(mu, s); upper = hi)` is BRM's spelling of the
interval `(y, hi]`: the observation is the lower endpoint, and `lower = lo` names
another one. StanBlocks took the interval positionally only. It read `mu` and `s`
as the endpoints, called `normal` with no arguments and dropped `upper=`, so a
ragged in-cell observation failed with a misleading "no SIZED predictive
companion". The keyword call now lowers to the positional form, so it emits the
same Stan, in plate cells too. Any keyword a combinator does not take is refused,
where it used to be dropped silently.
"""
@testitem "slic: interval_censored takes the interval by keyword; combinators refuse unknown keywords" tags=[:slic, :regression, :ragged, :plate, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y = [0.1, -0.2, 0.3]
    lo = [-0.1, -0.3, -0.3]
    hi = [0.6, 0.7, 0.5]
    w = [1.0, 0.5, 2.0]
    # Per-subject groups, one of them empty.
    ys = [[-0.2, 0.3], Float64[], [0.1]]
    his = [[0.6, 0.7], Float64[], [0.5]]
    ts = [[0.2, 0.5], Float64[], [0.7]]
    G = 3

    # The keyword spelling emits exactly the positional one.
    same(a, b) = stan_code(a) == stan_code(b)
    @test same(
        @slic((; y, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8); upper = hi) end),
        @slic((; y, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8), y, hi) end))
    @test same(
        @slic((; y, lo, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8); lower = lo, upper = hi) end),
        @slic((; y, lo, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8), lo, hi) end))
    @test same(
        @slic((; y, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8); lower = nothing, upper = hi) end),
        @slic((; y, hi), begin mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8), y, hi) end))
    @test same(
        @slic((; ys, his), begin mu ~ normal(0.0, 1.0); ys ~ interval_censored(normal(mu, 0.8); upper = his) end),
        @slic((; ys, his), begin mu ~ normal(0.0, 1.0); ys ~ interval_censored(normal(mu, 0.8), ys, his) end))
    @test same(
        @slic((; y, hi, w), begin mu ~ normal(0.0, 1.0); y ~ weighted(interval_censored(normal(mu, 0.8); upper = hi), w) end),
        @slic((; y, hi, w), begin mu ~ normal(0.0, 1.0); y ~ weighted(interval_censored(normal(mu, 0.8), y, hi), w) end))
    # The plate cell BRM emits: do-parameters shadowing the model's names.
    cell_data = (; t = ts, y_ragged = ys, hi_ragged = his, n_cells = G)
    keyword_cell = @slic(cell_data, begin
        theta ~ normal(0.0, 1.0; n = 3)
        pred ~ plate(theta, t, y_ragged, hi_ragged; outer = (n_cells,)) do theta, t, y, hi
            pred = t * theta
            y ~ interval_censored(normal(pred, 0.8); upper = hi)
            pred
        end
    end)
    @test same(keyword_cell, @slic(cell_data, begin
        theta ~ normal(0.0, 1.0; n = 3)
        pred ~ plate(theta, t, y_ragged, hi_ragged; outer = (n_cells,)) do theta, t, y, hi
            pred = t * theta
            y ~ interval_censored(normal(pred, 0.8), y, hi)
            pred
        end
    end))
    # Under `@plate for` the lower endpoint is read through the slice the
    # observation itself reads; the positional `ys[i]` reads it through
    # `getindex_RaggedVector`. Same values, so compare densities below.
    indexed_cell = @slic((; ts, ys, his, G), begin
        theta ~ normal(0.0, 1.0; n = G)
        @plate for i in 1:G
            pred[i] = ts[i] * theta[i]
            ys[i] ~ interval_censored(normal(pred[i], 0.8); upper = his[i])
        end
    end)
    @test stanc_compiles(keyword_cell)
    @test stanc_compiles(indexed_cell)

    # The density is the interval mass log(Φ(hi) - Φ(y)) plus the prior.
    normal_pdf(x, m, s) = exp(-0.5 * abs2((x - m) / s)) / (s * sqrt(2pi))
    mass(a, b, m, s; n = 2000) = begin   # Simpson's rule
        h = (b - a) / n
        h / 3 * sum((i == 0 || i == n ? 1 : iseven(i) ? 2 : 4) * normal_pdf(a + i * h, m, s) for i in 0:n)
    end
    oracle(theta) = sum(-0.5 * log(2pi) - 0.5 * th^2 for th in theta) +
        sum(log(mass(ys[i][j], his[i][j], ts[i][j] * theta[i], 0.8)) for i in 1:G for j in eachindex(ys[i]))
    d = stan_descriptor(keyword_cell; name = :interval_keyword_cell)
    @test issubset([:fit, :predict, :pointwise_loglik], [o.name for o in d.operations])
    twins = Dict(o.name => (o.generative, o.source, o.segments) for o in d.outputs if o.name in (:y_ragged_gen, :y_ragged_likelihood))
    @test twins == Dict(
        :y_ragged_gen => (:draw, :y_ragged, [2, 2, 3]),
        :y_ragged_likelihood => (:pointwise_loglik, :y_ragged, [2, 2, 3]),
    )
    cell_problem = stan_execute(d, :fit)
    indexed_problem = instantiate(stan_model(indexed_cell))
    for theta in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.5])
        @test BridgeStan.log_density(cell_problem.model, theta; propto = false) ≈ oracle(theta) atol = 1e-10
        @test BridgeStan.log_density(indexed_problem.model, theta; propto = false) ≈ oracle(theta) atol = 1e-10
    end

    # Omitting a declared observation keeps the same statement for prediction.
    unbound(body, data) = StanBlocks.SlicModel(body, Dict{Symbol,Any}(pairs(data)...), @__MODULE__, (:y,))
    @test stanc_compiles(unbound(quote
        mu ~ normal(0.0, 1.0)
        y ~ interval_censored(normal(mu, 0.8); upper = hi)
    end, (; hi)))
    @test stanc_compiles(unbound(quote
        mu ~ normal(0.0, 1.0)
        y ~ interval_censored(normal(mu, 0.8); lower = lo, upper = hi)
    end, (; lo, hi)))

    # refused: an unknown keyword changed the model silently by being dropped (dev §1).
    @test_throws "censored: no keyword argument `foo`" stan_code(@slic((; y, lo), begin
        mu ~ normal(0.0, 1.0); y ~ censored(normal(mu, 0.8); lower = lo, foo = lo)
    end))
    @test_throws "truncated: no keyword argument `uper`" stan_code(@slic((; y, lo, hi), begin
        mu ~ normal(0.0, 1.0); y ~ truncated(normal(mu, 0.8); lower = lo, uper = hi)
    end))
    @test_throws "truncated: no keyword argument `foo`" stan_code(@slic((; y), begin
        s ~ truncated(normal(0.0, 1.0); lower = 0.0, foo = 2.0); y ~ normal(0.0, s)
    end))
    @test_throws "weighted: no keyword argument `foo`" stan_code(@slic((; y, w), begin
        mu ~ normal(0.0, 1.0); y ~ weighted(normal(mu, 0.8), w; foo = 3.0)
    end))
    @test_throws "interval_censored: no keyword argument `foo`" stan_code(@slic((; y, lo, hi), begin
        mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8), lo, hi; foo = 1.0)
    end))
    # refused: with interval keywords the token form cannot tell its endpoints
    # from the family's arguments; the keywords belong on the family call.
    @test_throws "taken only with one family call" stan_code(@slic((; y, hi), begin
        mu ~ normal(0.0, 1.0); y ~ interval_censored(normal, mu, 0.8; upper = hi)
    end))
    @test_throws "taken only with one family call" stan_code(@slic((; y, lo, hi), begin
        mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8), lo; upper = hi)
    end))
    # refused: an interval has an upper endpoint.
    @test_throws "needs its upper endpoint" stan_code(@slic((; y, lo), begin
        mu ~ normal(0.0, 1.0); y ~ interval_censored(normal(mu, 0.8); lower = lo)
    end))
    @test_throws "weighted(interval_censored(normal(mu, s); upper = hi), w)" stan_code(@slic((; y, hi, w), begin
        mu ~ normal(0.0, 1.0); y ~ weighted(interval_censored, w, normal, mu, 0.8; upper = hi)
    end))
    # Shape keywords and omitted bounds still pass.
    @test stanc_compiles(@slic((; y), begin
        s ~ truncated(normal(0.0, 1.0); lower = 0.0, n = 3); y ~ normal(0.0, s)
    end))
    @test stanc_compiles(@slic((; y, lo), begin
        mu ~ normal(0.0, 1.0); y ~ censored(normal(mu, 0.8); lower = lo, upper = nothing)
    end))
end

@testmodule StanBlocksTestSetup begin
    using Random, Statistics
    using StanBlocks
    using LogDensityProblems
    # BridgeStan directly (not just through `instantiate`) for gq draw assertions:
    # `param_names(...; include_gq=true)` + `param_constrain(...; rng=…)`.
    import BridgeStan
    import StanBlocks.stan: @deffun, full_cqual_eq, transpiles, stan_model, stan_code, stanc_check, instantiate
    # View usertypes are not exported; alias so @deffun signatures can name them.
    const RaggedVector = StanBlocks.RaggedVector
    using PosteriorDB

    function stanc_compiles(model; re::Bool=true)
        result = stanc_check(stan_code(model); warn_pedantic=false)
        result.ok && return true
        re && error("stanc rejected generated Stan:\n$(result.output)")
        return false
    end

    # Build BridgeStan `make_args` for a provisioned Torsten tree (`~/.local/opt/torsten`).
    # Resolving `realpath` keeps symlink targets distinct and appends `SRC=` when the
    # tree carries matched BridgeStan sources (`bridgestan/src/`) beside `cmdstan/`.
    function torsten_make_args(torsten::AbstractString)
        root = realpath(torsten)
        args = [
            "STAN_THREADS=true",
            "STAN=$root/cmdstan/stan/",
            "MATH=$root/cmdstan/stan/lib/stan_math/",
            "STANC=$root/cmdstan/bin/stanc",
        ]
        isdir(joinpath(root, "bridgestan", "src")) && push!(args, "SRC=$root/bridgestan/src/")
        args
    end


    # ──────────────────────────────────────────────────────────────────────────────
    # Module-level definitions needed by tests (structs, @deffun, sub-models, etc.)
    # ──────────────────────────────────────────────────────────────────────────────

    # --- slic.jl helpers ---

    msg(e::ErrorException) = e.msg
    msg(e::AssertionError) = e.msg
    msg(e::MethodError) = e.msg

    # Eval-free proof helper (snag `value-based-dist`): snapshot the (binding
    # count, method count) of the modules a value trace could register into. A
    # raw `get_world_counter()` pin is NOT portable — Julia 1.12 bumps the
    # counter on every top-level eval — but ambient bumps add no bindings or
    # methods, so this snapshot is stable across versions while still catching
    # any `Core.eval` (new globals, types, or methods on existing functions).
    function eval_state(mods...)
        total_names = 0
        total_methods = 0
        for mod in mods
            ns = names(mod; all=true)
            total_names += length(ns)
            for n in ns
                isdefined(mod, n) || continue
                f = getproperty(mod, n)
                f isa Function || continue
                total_methods += length(methods(f))
            end
        end
        (total_names, total_methods)
    end

    # `@lpxf` opts a `_lpdf`-named @deffun into the base-callable + lpxf/rng/likelihood
    # triad registration: it binds the base fn (`simple`, `vararg`, `fof`, `srs2`) and
    # wires `lpxf_expr`/`rng_expr`/`likelihood_expr` so the name is usable both as a
    # `y ~ simple(...)` distribution AND as a `::typeof(simple)` dispatch tag below.
    # This registration was NAME-driven until 31772b4 (2026-04-24, "Add @lhs opt-in")
    # made it an explicit `@lpxf`/`@lhs` opt-in; a plain `@deffun simple_lpdf` no longer
    # binds `simple`, so the `::typeof(simple)` methods here threw `UndefVarError: simple`
    # and blocked the whole include. Annotate only the heads actually used as base
    # distributions; `my_lpdf` stays plain (`my` is only ever called, never `~ my(...)`).
    @deffun begin
        @stanonly begin
        @lpxf simple_lpdf(y, x) = 0.
        simple_lpdfs(y, x) = 0.
        simple_rng(x) = 0.
        # CDF-capable custom family used to verify that the generic
        # conditioning/clamping HOFs select all five companions from one base
        # token. These wrappers deliberately delegate to Stan's normal family.
        @lpxf cdf_normal_lpdf(y, mu, sigma) = normal_lpdf(y, mu, sigma)
        cdf_normal_lpdfs(y, mu, sigma) = normal_lpdf(y, mu, sigma)
        cdf_normal_rng(mu, sigma) = normal_rng(mu, sigma)
        cdf_normal_rng(vector[n], mu, sigma)::vector[n] =
            to_vector(normal_rng(rep_vector(mu, n), sigma))
        cdf_normal_lcdf(y, mu, sigma)::real = normal_lcdf(y, mu, sigma)
        cdf_normal_lccdf(y, mu, sigma)::real = normal_lccdf(y, mu, sigma)
        # A family with only a SCALAR `_rng`. A RAGGED group is a Stan `vector`,
        # so its per-group predictive draw needs the sized
        # `foo_rng(vector[n], …)::vector[n]` companion; without it the draw must
        # fail LOUDLY naming the family and the signature to add, not from deep
        # inside `tracetype`.
        @lpxf scalarrng_lpdf(y::real, mu::real, s::real)::real = normal_lpdf(y, mu, s)
        scalarrng_lpdfs(y::real, mu::real, s::real)::real = normal_lpdf(y, mu, s)
        scalarrng_rng(mu::real, s::real)::real = normal_rng(mu, s)
        @lpxf vararg_lpdf(y, args...) = 0.
        vararg_lpdfs(y, args...) = 0.
        vararg_rng(args...) = 0.

        my_lpdf(y, fargs...) = reject(1)
        my_lpdfs(args...) = reject(1)
        my_rng(args...) = reject(1)
        my_lpdf(y, ::typeof(simple), args...) = simple_lpdf(y, args...)
        my_lpdfs(y, ::typeof(simple), args...) = simple_lpdfs(y, args...)
        my_rng(::typeof(simple), args...) = simple_rng(args...)
        my_lpdf(y, ::typeof(vararg), args...) = vararg_lpdf(y, args...)

        @lpxf fof_lpdf(y, f, args...) = my_lpdf(y, f, args...)
        fof_lpdfs(y, f, args...) = my_lpdfs(y, f, args...)
        fof_rng(f, args...) = my_rng(f, args...)
        @lpxf generic_interval_lpdf(y, lpxf, lcdf, lccdf, rng, lo, hi, args...) =
            lpxf(y, args...) - log_diff_exp(lcdf(hi, args...), lcdf(lo, args...))
        generic_interval_lpdfs(y, lpxf, lcdf, lccdf, rng, lo, hi, args...) =
            generic_interval_lpdf(y, lpxf, lcdf, lccdf, rng, lo, hi, args...)
        generic_interval_rng(lpxf, lcdf, lccdf, rng, lo, hi, args...) = rng(args...)
        generic_interval_rng(vector[n], lpxf, lcdf, lccdf, rng, lo, hi, args...)::vector[n] =
            rng(vector[n], args...)
        @lpxf generic_passthrough_lpmf(y, lpmf, lpmfs, rng, args...) = lpmf(y, args...)
        generic_passthrough_lpmfs(y, lpmf, lpmfs, rng, args...) = lpmfs(y, args...)
        generic_passthrough_rng(lpmf, lpmfs, rng, args...) = rng(args...)
        @lpxf srs2_lpdf(y, f, args...) = simple_reduce_sum(srs2_helper, rep_array(y, 1), f, args...)
        srs2_helper(y, f, args...) = my_lpdf(y, f, args...)
        srs2_lpdfs(y, f, args...) = 0.
        srs2_rng(f, args...) = 0.
        # A custom @lpxf family whose pointwise `_lpmfs` twin is sized by its OWN
        # `window::vector[N]` arg, NOT by `y`. Under `weighted(..., w)` the emitted
        # wrapper binds an internal `lp` from that pointwise result, whose inferred
        # size token (`dims(<window-arg>)[1]`) is runtime-equal to but distinct from
        # the wrapper's `n` (= `dims(y)[1]`). Forcing `lp::vector[n]` on that local
        # rejected the case at trace time — snag `weighted-custom-33d611a8`
        # (reported from BRM's `weighted(dic_lognormal(...), fweights(n))`).
        @lhs @lpxf wcustom_lpmf(d::int[N], mu::real, sigma::real, window::vector[N])::real = begin
            rv = 0.
            for i in 1:N
                rv += lognormal_lpdf(window[i] + d[i], mu, sigma)
            end
            rv
        end
        wcustom_lpmfs(d::int[N], mu::real, sigma::real, window::vector[N])::vector[N] = begin
            out::vector[N]
            for i in 1:N
                out[i] = lognormal_lpdf(window[i] + d[i], mu, sigma)
            end
            out
        end
        wcustom_rng(int[N], mu::real, sigma::real, window::vector[N])::int[N] = begin
            out::int[N]
            for i in 1:N
                out[i] = 1
            end
            out
        end
        # A custom family whose sized `_rng` RESULT is sized through another
        # argument (`A`), not through its leading size token. A re-drawn prior
        # `z::vector[k] ~ sizedby(A)` then names `k` only inside that token:
        # `vector[A_m] z = sizedby_vector_rng(k, A)` (snag `gq-re-draw-size-91350b2e`).
        @lhs @lpxf sizedby_lpdf(x::vector[n], A::matrix[p, q])::real = std_normal_lpdf(x)
        sizedby_lpdfs(x::vector[n], A::matrix[p, q])::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = std_normal_lpdf(x[i])
            end
            out
        end
        sizedby_rng(vector[n], A::matrix[p, q])::vector[p] = begin
            out::vector[p]
            for i in 1:p
                out[i] = normal_rng(0., 1.)
            end
            out
        end
        @lhs sizedby_lpdf(x::matrix[m, n], A::matrix[p, q])::real = std_normal_lpdf(to_vector(x))
        sizedby_lpdfs(x::matrix[m, n], A::matrix[p, q])::vector[m] = begin
            out::vector[m]
            for i in 1:m
                out[i] = std_normal_lpdf(to_vector(x[i, :]))
            end
            out
        end
        sizedby_rng(matrix[m, n], A::matrix[p, q])::matrix[m, p] = begin
            out::matrix[m, p]
            for i in 1:m, j in 1:p
                out[i, j] = normal_rng(0., 1.)
            end
            out
        end
        end
    end

    # --- issue @deffun definitions (hoisted to module level) ---

    @deffun begin
        issue10a(::vector[n]) = 0.
        issue10b(_::vector[n]) = 0.
    end

    # UDF signature dimensions are bound in the emitted Stan body only when
    # this definition uses them. Repeated dimensions remain runtime-checked.
    @deffun begin
        udf_dead_size(x::vector[dead_n])::real = sum(x)
        udf_body_size(x::vector[body_n])::real = sum(x) / body_n
        udf_return_size(x::vector[return_n])::vector[return_n] = x
        udf_checked_size(x::vector[checked_n], y::vector[checked_n])::real = dot_product(x, y)
    end

    # An `@lhs` UDF whose observation argument carries a dimension the BODY never
    # mentions (`lhs_hidden_n` / `lhs_chol_hidden_n`). The base tracetype `@lhs`
    # emits returns the observation's DECLARED shape, so it must bind those names
    # even though the liveness analysis above (correctly) keeps them out of the
    # emitted Stan preamble. Sharing one hidden set threw `UndefVarError` at trace
    # time — snag `deffun-hidden-si-facb90e5`.
    @deffun begin
        @lhs @lpxf lhs_hidden_dim_lpdf(x::vector[lhs_m, lhs_hidden_n])::real = begin
            rv = 0.
            for i in 1:lhs_m
                rv += std_normal_lpdf(x[i, :])::real
            end
            rv
        end
        @lhs @lpxf lhs_hidden_chol_lpdf(L::cholesky_factor_corr[lhs_chol_m, lhs_chol_hidden_n], eta::real)::real = begin
            rv = 0.
            for i in 1:lhs_chol_m
                rv += lkj_corr_cholesky_lpdf(L[i, :, :], eta)::real
            end
            rv
        end
        @lhs @lpxf lhs_all_hidden_lpdf(x::vector[lhs_all_m, lhs_all_n])::real = begin
            std_normal_lpdf(x[1, :])::real
        end
    end

    # --- computed type annotations (@deffun container inference; todo 1v94weu) ---
    # `rv::typeof(f(x[1]))[dims]` infers the output container from `f`'s per-element
    # return type: a `real` element → native `vector[n]`, an `int` element →
    # `array[] int` (stays int, usable as an index), `real` + 2 dims → `matrix[n,n]`.
    # So ONE definition covers both int- and real-valued element functions. Covers
    # BOTH the body-decl form (`umap`) and the `::ret` form (`umap_r`); HOF-aware —
    # `f` is a closure arg, lifted per call. Exercised by the "computed type
    # annotations" testset (commits `03aef9c` body decls + `a11934a` `::ret`).
    @deffun umap(f, x::anything[n]) = begin
        rv::typeof(f(x[1]))[n]
        for i in 1:n
            rv[i] = f(x[i])
        end
        rv
    end
    @deffun umap_r(f, x::anything[n])::typeof(f(x[1]))[n] = begin
        rv::typeof(f(x[1]))[n]
        for i in 1:n
            rv[i] = f(x[i])
        end
        rv
    end
    @deffun umap_mat(f, x::anything[n]) = begin
        rv::typeof(f(x[1]))[n,n]
        for i in 1:n
            for j in 1:n
                rv[i,j] = f(x[i])
            end
        end
        rv
    end
    # Error-path fixture: the annotation base is a VALUE (`x[1]::real`), not a type
    # token → `_decl_computed_type` must error loudly at trace time (reject sub-test).
    @deffun @stanonly bad_computed_ann(x::anything[n]) = begin
        rv::(x[1])[n]
        rv[1] = x[1]
        rv
    end

    # --- typed assignment compatibility ---
    @deffun typed_assign_symbolic(x::vector[n]) = begin
        rv::vector[n] = x * 2.0
        rv
    end
    @deffun typed_assign_computed(x::anything[n]) = begin
        rv::typeof(x) = x
        rv
    end
    @deffun typed_assign_bad_center(x::vector[n]) = begin
        rv::matrix[n,n] = x
        rv
    end
    @deffun typed_assign_bad_dim(x::vector[n]) = begin
        rv::vector[n+1] = x
        rv
    end
    # --- signature dim sourced from a NON-FIRST argument ---
    # A whole-vector `normal_rng(loc, scale)` sizes off `scale`, the SECOND
    # `vector[n]` arg, so the inferred RHS type carries `dims(scale)[1]` while the
    # declaration says `n`. The emitted UDF binds `int n = dims(loc)[1];` AND
    # rejects at runtime unless `dims(scale)[1] == n`, so equating the two at
    # trace time asserts exactly what the generated Stan already enforces.
    # The `_rng` suffix is load-bearing: Stan only permits an RNG call inside a
    # UDF whose name ends in `_rng`, so without it stanc rejects the body on
    # grounds that have nothing to do with the shape check under test.
    @deffun @stanonly typed_assign_nonfirst_rng(loc::vector[n], scale::vector[n])::vector[n] = begin
        draws::vector[n] = to_vector(normal_rng(loc, scale))
        draws
    end
    # NEGATIVE control: DISTINCT signature dims are never equated — no runtime
    # check relates `m` to `n`, so nothing backs such an equality.
    @deffun @stanonly typed_assign_nonfirst_bad_rng(loc::vector[n], scale::vector[m])::vector[n] = begin
        draws::vector[n] = to_vector(normal_rng(loc, scale))
        draws
    end
    # --- BARE whole-vector local (no size annotation) with a broadcast RHS ---
    # The intermediate local's inferred size is the arg-placeholder fragment
    # `dims(a)[1]` (a `StanExpr{String}` of center `int`). It must emit UNQUOTED
    # (`vector[dims(a)[1]]`), not the invalid quoted `vector["dims(a)[1]"]`.
    # Single-arg (unambiguous dim) and multi-arg (repeated dim, size sourced
    # from a non-first arg) both exercise the render path.
    @deffun bare_vec_local_single(a::vector[n]) = begin
        xi = exp(a) .* a
        xi
    end
    @deffun bare_vec_local_multi(a::vector[n], b::vector[n], c::vector[n]) = begin
        xi = (a - b) .* exp(c)
        xi
    end
    # --- INTEGER-LITERAL dimension in a @deffun ARG declaration ---
    # `vector[4]` is a compile-time-constant size: unlike the symbolic `vector[n]`
    # form there is no size NAME to bind, so the literal dim destructures to `_`
    # and the emitted UDF is byte-identical to the symbolic one modulo its name.
    # (Regressed as an `ensure_xlhs(::Int64)` MethodError at macro-expand before
    # the `ensure_xlhs(::Integer)` method in functions.jl.)
    @deffun litdim_scale(x::vector[4]) = x * 2.0
    @deffun symdim_scale(x::vector[n]) = x * 2.0
    # A raw `matrix` keeps its final two dimensions as the native matrix core;
    # every leading dimension is a Stan array prefix. `@juliacompat` Julia
    # emission represents the same rectangular value as an equal-rank dense array.
    @deffun @juliacompat nested_matrix_result(x::matrix[n, j])::matrix[2, n, j] = begin
        out::matrix[2, n, j]
        for k in 1:2
            for i in 1:n
                for q in 1:j
                    out[k, i, q] = x[i, q]
                end
            end
        end
        out
    end
    @deffun @juliacompat nested_matrix_input(x::matrix[m, two, n, j])::real = begin
        sum(x[1, 1, :, :])
    end
    # --- COMPOSITE (named-tuple) return whose ELEMENT sizes name the params ---
    # A ragged-map HOF: the returned `(;ends, mem)` has `mem` sized by a CALL over
    # the function's own params (`sum(ntd_sub_lengths(f, x, args...))`). At a call
    # site those params are anonymized to `_arg<tok>_<i>`, and the placeholders
    # live in the ntup's `info.arg_types`, NOT in its (empty) `stan_size` — so
    # `deanon_type` has to recurse into the element types or they reach Stan
    # verbatim (undeclared identifier in a size position + a phantom `data` decl).
    # The shape of a generic group-by-value index helper (a ragged integer map).
    @deffun begin
        ntd_filter_n(f, x::anything[n], args...) = begin
            rv = 0
            for i in 1:n
                if f(x[i], args...)
                    rv += 1
                end
            end
            rv
        end
        ntd_filter_idxs(f, x::anything[m], args...) = begin
            rv::int[ntd_filter_n(f, x, args...)]
            rvi = 1
            for i in 1:m
                if f(x[i], args...)
                    rv[rvi] = i
                    rvi += 1
                end
            end
            rv
        end
        ntd_sub_length(f, xi, args...) = size(f(xi, args...))
        ntd_sub_lengths(f, x::anything[n], args...) = begin
            rv::int[n]
            for i in 1:n
                rv[i] = ntd_sub_length(f, x[i], args...)
            end
            rv
        end
        ntd_ragged_imap1(f, x::anything[n], args...) = begin
            ends::int[n] = cumulative_sum(ntd_sub_lengths(f, x, args...))
            mem::int[sum(ntd_sub_lengths(f, x, args...))]
            rvi = 1
            for i in 1:n
                mem[rvi:ends[i]] = f(x[i], args...)
                rvi .= ends[i]+1
            end
            (;ends, mem)
        end
        ntd_filter_idxs2(arg, f, x::anything[m]) = ntd_filter_idxs(f, x, arg)
        # 2-arg form: the leak surfaces on the UDF-body local `tmp`.
        ntd_group_idxs(y::anything[n], uy::anything[m]) = begin
            ends::int[m]
            mem::int[n]
            tmp = ntd_ragged_imap1(ntd_filter_idxs2, uy, ==, y)
            ends .= tmp.ends
            mem .= tmp.mem
            (;ends, mem)
        end
        # 1-arg wrapper: the leak surfaces on the MODEL-scope declaration, and the
        # unresolved placeholder is then picked up by `fetch_data!` as a phantom
        # `data` variable — a second, independent symptom of the same miss.
        ntd_prefix_n(x::anything[m])::int = m
        ntd_prefix(x::anything[m]) = begin
            rv::int[ntd_prefix_n(x)]
            for i in 1:ntd_prefix_n(x)
                rv[i] = x[i]
            end
            rv
        end
        ntd_group_idxs(y::anything[n]) = ntd_group_idxs(y, ntd_prefix(y))
    end
    # --- bounded array comprehensions in @deffun ---
    # A scalar expression over one or more explicit `lo:hi` ranges. Fixtures cover
    # real/int result inference, non-1 lower bounds, N-D (multi-generator) results,
    # nested and chained (ragged) forms, and the still-rejected filtered shape.
    @deffun comprehension_square(x::vector[n]) = [x[i] * x[i] for i in 1:n]
    @deffun comprehension_int_shift(x::int[n]) = [x[i] + 1 for i in 1:n]
    @deffun comprehension_slice(x::vector[n], lo::int, hi::int) = [x[i] for i in lo:hi]
    @deffun comprehension_filtered(x::vector[n]) = [x[i] for i in 1:n if x[i] > 0]
    # Multi-generator (`for i …, j …`) lowers to a 2-D result (matrix[n,m] here).
    @deffun comprehension_multiple(x::vector[n], m::int) = [x[i] + j for i in 1:n, j in 1:m]
    # A vector element builds a RaggedVector, and chained generators (`for i … for
    # j …`) its flat memory (test/ragged_comprehensions.jl).
    @deffun comprehension_nested(x::vector[n]) = [[x[i] + j for j in 1:2] for i in 1:n]
    @deffun comprehension_flatten(x::vector[n], m::int) = [x[i] + j for i in 1:n for j in 1:m]
    # enumerate / zip destructuring + N-D / nested iteration (devibe 2eb42c2).
    @deffun iter_enum(x::vector[n]) = [i * xi for (i, xi) in enumerate(x)]                 # → vector[n]
    @deffun iter_enum_col(X::matrix[m, k]) = [j * sum(c) for (j, c) in enumerate(EachCol(X))]
    @deffun iter_enum_acc(x::vector[n])::real = begin
        acc = 0.0
        for (i, xi) in enumerate(x); acc .= acc + i * xi; end
        acc
    end
    @deffun iter_zip(a::vector[n], b::vector[n]) = [ai * bi for (ai, bi) in zip(a, b)]      # → vector[n]
    @deffun iter_zip3(a::vector[n], b::vector[n], c::vector[n]) =
        [ai + bi + ci for (ai, bi, ci) in zip(a, b, c)]
    @deffun iter_nd(x::vector[n], y::vector[m]) = [x[i] * y[j] for i in 1:n, j in 1:m]      # → matrix[n,m]
    @deffun iter_nd_int(x::int[n], y::int[m]) = [x[i] + y[j] for i in 1:n, j in 1:m]        # → array[n,m] int
    @deffun iter_nested(X::matrix[n, m])::real = begin
        acc = 0.0
        for i in 1:n, j in 1:m; acc .= acc + X[i, j]; end
        acc
    end
    @deffun iter_nd3(x::int[n]) = [i + j + k for i in 1:n, j in 1:n, k in 1:n]              # 3-D → reject
    # value-iteration generators `[expr for xi in <container>]` desugar to index
    # iteration `[expr for _vi in 1:length(container)]` with `xi = container[_vi]`.
    @deffun comprehension_iterable(x::vector[n]) = [xi for xi in x]
    @deffun comprehension_iter_square(x::vector[n]) = [xi * xi for xi in x]
    @deffun comprehension_iter_eachcol(X::matrix[m, k]) = [sum(c) for c in EachCol(X)]
    @deffun comprehension_iter_ragged(g::RaggedVector) = [sum(gi) for gi in g]
    @deffun comprehension_stepped(x::vector[n]) = [x[i] for i in 1:2:n]
    # value-iteration FOR loop with `.=` accumulation (the `=` form hits the SSA
    # single-assignment gate — a pre-existing @deffun limitation, index loops too).
    @deffun for_iter_sum(x::vector[n])::real = begin
        acc = 0.0
        for xi in x
            acc .= acc + xi
        end
        acc
    end
    # --- public transpile-time return-type query ---
    @deffun return_type_scalar(x::real)::real = square(x)
    @deffun return_type_vector(x::vector[n])::vector[n] = x
    @deffun @stanonly copy_via_return_type(x::vector[n]) = begin
        rv::return_type_of(return_type_scalar, x[1])[n]
        for i in 1:n
            rv[i] = x[i]
        end
        rv
    end
    ordinary_return_type_probe(x) = x
    # Keyword and `@inline` callables for the keyword return-type query (snag
    # `return-type-of-c-58a2f9e9`): defaults, a required keyword, a result a
    # keyword sizes, overloads chosen by positional shape with an untyped keyword
    # a helper dispatches on, and a function-valued argument.
    @deffun return_type_kw_scalar(x::real; by::real=1.0)::real = by * x
    @deffun return_type_kw_pair(x::vector[n]; by::real=1.0, shift::real=0.0)::vector[n] = by * x .+ shift
    @deffun return_type_kw_required(x::vector[n]; by::real)::vector[n] = by * x
    @deffun return_type_kw_sized(x::real; k::int)::vector[k] = rep_vector(x, k)
    @deffun return_type_int_sized(x::real, k::int)::vector[k] = rep_vector(x, k)
    @deffun return_type_kw_cell(w::real, g::int)::real = w
    @deffun return_type_kw_cell(w::vector[P], g::int)::real = w[g]
    @deffun return_type_kw_shape(a::vector[G], b::vector[T]; w = 1.0)::vector[T] =
        (a[1] * return_type_kw_cell(w, 1)) * b
    @deffun return_type_kw_shape(a::vector[G], b::vector[N], c::matrix[H, P]; w = 1.0)::vector[N] = begin
        out::vector[N]
        for i in 1:N
            out[i] = a[1] * b[i] * c[1, 1] * return_type_kw_cell(w, 1)
        end
        out
    end
    @deffun return_type_kw_shape(f, b::vector[T], G::int; w::real = 1.0)::vector[T] = begin
        out::vector[T]
        for t in 1:T
            out[t] = w * b[t] * f(G)
        end
        out
    end
    @deffun @inline return_type_inline_twice(x::vector[n])::vector[n] = begin
        twice = 2.0 * x
        twice
    end
    @deffun @stanonly copy_via_keyword_return_type(x::vector[n]) = begin
        rv::return_type_of(return_type_kw_scalar, x[1]; by=2.0)[n]
        doubled::return_type_of(return_type_inline_twice, x)
        doubled = return_type_inline_twice(x)
        for i in 1:n
            rv[i] = return_type_kw_scalar(doubled[i]; by=2.0)
        end
        rv
    end

    # Determinism regression: an inline UDF whose locals are renamed `<name>__il_<id>`.
    @deffun @inline det_polish(x::vector[n])::vector[n] = begin
        z = x * 2
        return z + 1
    end

    # Determinism regression model — exercises BOTH a session-counter-dependent
    # Stan-output site: an inlined UDF (`__il_<id>` local rename) AND a lifted
    # closure (`// lifted closure (id <id>)` + `closure_<id>` fn name). Transpiled
    # twice in one session it must be byte-identical (per-trace counters, not
    # session-global ones).
    det_model = @slic (;n=5, ts=collect(1.0:5.0)) begin
        lambda ~ std_normal(;lower=0.)
        mu     ~ std_normal(;n=n)
        obs    = det_polish(mu)
        y      = ode_rk45((t, y_state) -> -lambda * y_state, [1.0], 0.0, to_array_1d(ts))
    end

    # Snag `ode-closure-capt` regression model — the Torsten/Stan idiom of a
    # parameter CAPTURED by an ODE-RHS closure whose solve feeds a DOWNSTREAM
    # likelihood. `lambda` must stay a sampled parameter (in `parameters`, `~`
    # in `model`), NOT be optimised into `generated quantities` as a
    # `std_normal_rng()` draw while still emitted as a trailing solver arg in
    # `transformed parameters` (out-of-scope Stan). `det_model` above only
    # covers the PRIOR-PREDICTIVE path (ODE output unused → `lambda` correctly
    # lands in GQ); this model forces the ODE output into transformed
    # parameters and so exercises the `backward!(closure)` capture-following fix.
    det_lik_model = @slic (;ts=[1.0], yobs=0.37) begin
        lambda ~ std_normal(;lower=0.)
        y      = ode_rk45((t, y_state) -> -lambda * y_state, [1.0], 0.0, to_array_1d(ts))
        pred   = y[1][1]
        yobs   ~ normal(pred, 0.05)
    end

    # Snag `ode-closure-capt`, DATA-side twin — a DATA value (`k`) captured ONLY
    # inside a lifted ODE-RHS closure. The emitter threads `k` as a trailing
    # solver arg, so `fetch_data!(closure)` must follow captures and emit `k`'s
    # `data` declaration; otherwise dead-data elimination drops it and the solve
    # references an out-of-scope `k`. `k` appears NOWHERE outside the closure, so
    # only the capture-following path can declare it.
    det_datacap_model = @slic (;ts=[1.0], yobs=0.37, k=2.0) begin
        lambda ~ std_normal(;lower=0.)
        y      = ode_rk45((t, y_state) -> -lambda * k * y_state, [1.0], 0.0, to_array_1d(ts))
        pred   = y[1][1]
        yobs   ~ normal(pred, 0.05)
    end

    # Built-in math constants (`pi`, `ℯ`) resolve to their Float64 value in a model
    # body (user decision 3bbtrv); arbitrary module-level numbers must NOT.
    @deffun @inline _scale_by_consts(x::vector[n])::vector[n] = (4. / pi) * x .+ ℯ
    consts_model = @slic (;n=5) begin
        x ~ std_normal(;n)
        s = _scale_by_consts(x)
    end
    # The constant-FUNCTION spelling `pi()` (Stan's spelling of pi) is REJECTED
    # with an actionable error — the DSL stays Julia-idiomatic, so write bare `pi`
    # (user decision `0wlv7e2`, snag `stan-pi-builtin`).
    @deffun @inline _scale_by_const_call(x::vector[n])::vector[n] = (4. / pi()) * x
    consts_call_model = @slic (;n=5) begin
        x ~ std_normal(;n)
        s = _scale_by_const_call(x)
    end
    CONSTS_TEST_NUM = 2.5
    consts_bad_model = @slic (;n=5) begin
        x ~ std_normal(;n)
        s = CONSTS_TEST_NUM .* x
    end

    # --- required @deffun kwargs (no default) ---
    # A kwarg declared without a default is *required*: omitting it at the
    # call site errors at trace time (the SLIC analogue of Julia's
    # `UndefKeywordError`). `kw_req_opt` mixes a required kwarg (`a`) with an
    # optional one (`b`), so the two paths coexist in one shim.
    @deffun kw_scale(x::vector[n]; scale)::vector[n] = scale * x
    @deffun kw_req_opt(x::vector[n]; a, b=2.0)::vector[n] = a * x .+ b
    @deffun @juliacompat kw_prior_scale(value::real; extra=0.0)::real = value + extra
    # required kwarg provided → transpiles
    kw_required_model = @slic (;n=3) begin
        x ~ std_normal(;n)
        s = kw_scale(x; scale=2.0)
    end
    # mixed required+optional, both provided
    kw_mixed_model = @slic (;n=3) begin
        x ~ std_normal(;n)
        s = kw_req_opt(x; a=1.5, b=0.5)
    end
    # mixed, optional omitted → falls back to the registered default `b=2.0`
    kw_opt_default_model = @slic (;n=3) begin
        x ~ std_normal(;n)
        s = kw_req_opt(x; a=1.5)
    end
    # One optional kwarg must cross the Stan UDF boundary as a scalar because
    # Stan has no one-element tuple type. This mirrors the reporter's exact
    # parameter-dependent call shape and keeps the explicit decimal value.
    kw_single_optional_model = @slic (;y=[0.1, -0.1]) begin
        sigma ~ lognormal(0.0, 0.3)
        location ~ normal(0.0, kw_prior_scale(sigma; extra=0.2))
        y ~ normal(location, 1.0)
    end

    # issue 12 sub-models
    sm12a = @slic begin
        x ~ std_normal(;n)
        return x .* x
    end
    sm12b = @slic begin
        x ~ std_normal(;n)
        return x
    end

    # issue 15 sub-models
    sm15a = @slic begin
        x = rep_vector(0., n)
        return x
    end
    sm15b = @slic begin
        x = rep_vector(0., n)
        xx = append_row(x, x)
        return xx
    end

    # chained + variable-bound splice (the crowdsource.qmd composition pattern).
    # The 916f100 migration converted the inline splice sites but overlooked
    # crowdsource.qmd, whose transforms are SEPARATELY-BOUND `quote` blocks doing
    # ASSIGNMENT (`=`) overrides, CHAINED through `Base.merge`. issue12/issue15
    # cover only a single INLINE `Base.merge(base, quote…end)`; this fixture drives
    # the chained + variable-bound + assignment-override shape.
    sm_splice_base = @slic begin
        lambda = rep_vector(1, n)
        delta  = rep_vector(2, n)
        x ~ std_normal(;n)
        return x .* lambda .* delta
    end
    splice_t1 = quote
        lambda = rep_vector(0, n)
    end
    splice_t2 = quote
        delta = rep_vector(1, n)
    end

    @deffun begin
        @lhs @lpxf issue17_lpdf(y::vector[n]) = begin
            rv = 0.
            for i in 1:n
                rv += y[i]
            end
            for i in 1:n-1
                rv += y[i]
            end
            for i in 1:dims(y)[1]
                rv += y[i]
            end
            rv
        end
    end

    @deffun begin
        @stanonly @lpxf issue18_lpdf(y) = normal_cdf(y, 0, 1) + normal_lcdf(y, 0, 1) + normal_lccdf(y, 0, 1)
    end

    # issue 19 sub-models
    sm19a = @slic begin
        x = rep_vector(0., n)
        xx = x .* x
        return xx
    end
    sm19b = @slic begin
        x = rep_vector(0., n)
        xx = append_row(x,x)
        return xx
    end

    # issue 20 module
    module m20
        using StanBlocks
        @deffun begin
            f(x) = begin
                return x
            end
        end
        model = @slic begin
            x ~ std_normal(;n)
            return x
        end
        modela = @slic begin
            x ~ model(;n)
        end
        modelb = @slic begin
            x ~ model(;n)
            y = f(x)
        end
    end

    @deffun begin
        @lhs @lpxf issue9_lpdf(x::vector[n], n) = 0.
        issue9_rng(n) = rep_vector(0., n)
        issue9_rng(vector[n], n)::vector[n] = issue9_rng(n)
    end

    # --- logdensity.jl helpers ---

    _stan_std_normal(x) = -0.5*x^2
    _stan_normal(x, mu, sigma) = -log(sigma) - 0.5*((x-mu)/sigma)^2
    _stan_binomial(k, n, p) = k*log(p) + (n-k)*log(1.0-p)

    # --- builtin_shapes.jl helpers ---

    function check_type(model, var::Symbol, expected_sigtype::AbstractString)
        code = stan_code(model)
        pat = Regex("\\b$(expected_sigtype)(?:\\[[^\\]]*\\])+ (?:\\w+ )?$var\\b")
        occursin(pat, code)
    end

    # ──────────────────────────────────────────────────────────────────────────────
    # Tests
    # ──────────────────────────────────────────────────────────────────────────────

    # === slic.jl tests ===








    # --- `@slic f(…)=…` named sub-model functions (SubmodelFn) ---
    # The @deffun-analogue for models: a named callable whose POSITIONAL args bind
    # by name into the sub-model's data, embedded via `~`-rhs-is-SlicModel. Typed
    # args drive native @deffun-style multiple-dispatch on the StanExpr center-type.
    # Mirrors the `web/sandbox/submodelfn_{positional,2arg,dispatch}.jl` snippets so
    # the feature has a CI regression as well as the dashboard smoke surface (§R14).
    @slic linpred(slope) = begin
        intercept ~ normal(0, 1)
        return intercept + slope
    end
    @slic affine(a, b) = begin
        z ~ normal(0, 1)
        return a + b * z
    end
    @slic dcase(s::real) = begin
        z ~ normal(0, 1)
        return z + s
    end
    @slic dcase(s::int) = begin
        z ~ normal(0, 5)
        return z + s
    end


    @deffun begin
        @stanonly preconditioned_normal_lpdf(xi::matrix[m, n], loc::vector[m], scale::vector[m], prescale::matrix[m,m], n) = begin
            multi_normal_cholesky_lpdf(eachcol(xi), mdivide_left_tri_low(prescale, loc), mdivide_left_tri_low(prescale, diag_matrix(scale)))
        end
    end







    # An in-body `@doc` lowers to a DocumentExpr; `forward!` wraps the docstring
    # String into a `StanExpr{String}`, so render must dispatch
    # `commentstring(::StanExpr)` (not just `::String`).
    doc_model = @slic (;n=5) begin
        y ~ std_normal(;n)
        @doc "documented local declaration" z = y .* 2
    end







    # === partly-missing-vector imputation tests ===








    # === logdensity.jl tests ===






    # A bare `::` declaration has two deliberately scope-sensitive meanings:
    # model/sub-model scope declares an improper-uniform parameter, while a non-inline
    # `@deffun` body keeps the established Stan function-local declaration semantics.
    @deffun bare_parameter_local_copy(x::vector[n])::vector[n] = begin
        out::vector[n]
        for i in 1:n
            out[i] = x[i]
        end
        return out
    end
    bare_parameter_submodel = @slic begin
        offset::real
        return offset
    end




    # === builtin_shapes.jl tests ===














    # --- regression: @deffun symbolic-size operand-type propagation through HOFs ---
    # A symbolic-size UDF return type (here `gslice`'s `vector[max(0, ends-start+1)]`)
    # threaded through a higher-order `size(f(...))` layer used to corrupt the size
    # expression's operands: every anonymization level reused `_arg1`, `_arg2`, … so
    # an inner `deanon_size` re-substituted an enclosing UDF param's placeholder with
    # the wrong arg, aliasing a scalar index to a 2-D value and surfacing as
    # `tracetype not defined for (anything - anything)` (and an infinite-loop hang on
    # the direct path). Per-call placeholder namespacing (`_arg<tok>_<i>`) fixes it.
    # Reproduces with ZERO `@inline` — it is a `@deffun` size-propagation defect.
    @deffun begin
        hd_rstart(x, i) = if i == 1; 1; else 1 + x.ends[i-1] end
        hd_rend(x, i) = x.ends[i]
        hd_gslice(x::vector[_], start, ends)::vector[max(0, ends-start+1)] = if ends < start
            rep_vector(0., 0)
        else
            x[start:ends]
        end
        hd_rvec(x, i) = hd_gslice(x.mem, hd_rstart(x, i), hd_rend(x, i))
        # symbolic-size 2-D core (sizes from arg shapes) — the necessary ingredient
        hd_core_sym(a::vector[m], b::vector[n])::int[m, n] = rep_array(0, m, n)
        # concrete-size 2-D core — control: must stay clean (and did pre-fix)
        hd_core_concrete(a::vector[m], b::vector[n])::int[2, 3] = rep_array(0, 2, 3)
        hd_wrap_sym(subject, ut, dt) = to_array_1d(hd_core_sym(hd_rvec(ut, subject), hd_rvec(dt, subject)))
        hd_wrap_concrete(subject, ut, dt) = to_array_1d(hd_core_concrete(hd_rvec(ut, subject), hd_rvec(dt, subject)))
        # double-HOF: f threaded through `size(f(...))` (sub_lens -> sub_len)
        hd_sublen(f, xi, a, b) = size(f(xi, a, b))
        hd_sublens(f, x::anything[n], a, b) = begin
            rv::int[n]
            for i in 1:n
                rv[i] = hd_sublen(f, x[i], a, b)
            end
            rv
        end
    end


    # --- regression: compiler-injected fresh-result slice-fills (case-3 layers 2+3) ---
    # An `@inline` UDF that declares its own result vector and fills it element/slice-wise
    # (`out::vector[n]; out[i]=…; return out`) injects a bare declaration + those fills into
    # the *model* body. They reach `distribute!` wrapped as NON-void StanExprs, which the
    # generic method rejected. `forward!` now PROMOTES the base var's qual across the fills
    # (`_promote_qual`); `backward!(::StanExpr{<:DeclExpr})` stays INERT so the promoted qual
    # survives; `distribute!` routes the decl + every fill to ONE block by that finalized qual
    # (`_qual_blocks`). The read-only gate still rejects filling a SAMPLED parameter. Commit
    # e52344e (todos 168mbms + 1fncg6j). GATE ON stanc_compiles() — transpiles()/stan_code alone
    # accept invalid Stan (primer §@deffun-gotchas); the original piece was only verified with
    # stan_code (codegen), never stanc.
    @deffun @inline c3_freshfill(x::vector[n])::vector[n] = begin
        out::vector[n]
        out[1] = x[1] * x[1]
        out[2] = x[2] + x[3]
        return out
    end
    @deffun @inline c3_nestedfill(x::vector[n])::vector[n] = begin
        return c3_freshfill(x)
    end
    @deffun @inline c3_mapinto!(out::vector[n], f, x::vector[n])::vector[n] = begin
        for i in 1:n
            out[i] = f(x[i])
        end
        return out
    end
    @deffun c3_softplus(x::real)::real = log1p(exp(x))
    @deffun c3_build_eta(alpha::real, beta::vector[k], X::matrix[n, k])::vector[n] = begin
        eta = rep_vector(alpha, n)
        smooth = rep_vector(0., n)
        c3_mapinto!(smooth, c3_softplus, eta)
        return eta + smooth
    end
    @deffun @inline c3_set_first!(buf::vector[n])::vector[n] = begin
        buf[1] = 42.
        return buf
    end



    # --- regression: cert-marker read-only gate for compiler-injected slice-fills (case-3) ---
    # The gate in `backward!(::AssignmentExpr)` (passes.jl) routes a compiler-injected
    # slice-fill IFF its base was declared FRESH via `::` (`fresh_decl`, stamped by
    # `forward!(::DeclExpr)`); EVERY other base is read-only for element assignment in a
    # model block and must reject. Commit a6bf5a3 (todo 4dhw3f) GENERALISED the earlier
    # parameter-only gate to also catch two cases the testset above never exercised (it
    # predates the cert marker): a DATA input, and a PRE-COMMITTED/derived local. Assert the
    # error *message* too, so a regression that rejects for the WRONG reason — or silently
    # mis-routes/accepts — surfaces here, not just a bare `!transpiles`. All four models use
    # the `c3_set_first!` mutating helper defined above (`buf[1]=42.; return buf`).
    _cert_reject_msg(m) = try; stan_code(m); nothing; catch e; sprint(showerror, e); end

    # --- regression: compiler-injected for-loop + range-indexed fresh-result fills ---
    # (case-3 deltas C.1 / C.2; commit 29c3b59 + todos 17cynmi / 1u392rh).
    # C.1 (ForExpr routing): an `@inline` UDF whose body is a `for`-loop fresh-result
    # fill (`out::vector[n]; for i in 1:n; out[i]=…; end; return out`), called DIRECTLY
    # from a model body, injects a REAL Stan `for` into the *model* body — where `info`
    # is the top-level StanModel. That path was never exercised before 29c3b59 (existing
    # injected loops only inline into forward-only @deffun bodies) and needed five gaps
    # fixed: `pop!(::StanModel)`, a `:data` qual on the loop index (else `:undefined`
    # poisoned `maximum(qual, args)` and mis-routed the loop to generated quantities),
    # `backward!`/`distribution_blocks`/`fetch_data!(::StanExpr{<:ForExpr})`. The loop
    # routes by the coarse (max) qual over the base vars its body fills and emits verbatim
    # via `show(::ForExpr)`, co-located with its decl + result-bind in ONE block.
    # C.2 (range-indexed LHS): a range fresh-result fill (`out[1:2]=x[1:2]`) coarse-grains
    # its range-getindex LHS to the base var (`_base_lhs_symbol(::CanonicalExpr)`), routing
    # exactly like a scalar fill (no code change — verify-only, todo 1u392rh).
    # GATE ON stanc_compiles() (stanc): the qual-poisoning bug 29c3b59 fixed
    # mis-routed the loop while STILL passing stan_code/transpiles (primer §compiles-not-
    # codegen); the `!occursin("for(", generated quantities)` check guards that regression.

    # Extract a top-level Stan block's body (braces included) by brace-matching from its
    # header — robust to the nested braces of a `for(...){...}` loop body, which a
    # `…\{[^}]*…` regex (as used by the case-3 testset above) would truncate at the loop's
    # first inner `}`.
    function stan_block(code::AbstractString, name::AbstractString)
        r = findfirst(name * " {", code)
        isnothing(r) && return ""
        i = last(r); depth = 0; start = i
        while i <= lastindex(code)
            c = code[i]
            c == '{' && (depth += 1)
            c == '}' && (depth -= 1; depth == 0 && return code[start:i])
            i = nextind(code, i)
        end
        code[start:end]
    end

    @deffun @inline c3_forfill(x::vector[n])::vector[n] = begin
        out::vector[n]
        for i in 1:n
            out[i] = x[i] * x[i]
        end
        return out
    end
    @deffun @inline c3_rangefill(x::vector[n])::vector[n] = begin
        out::vector[n]
        out[1:2] = x[1:2]
        return out
    end

    # Test-only producer for the shared do-block plate ROUTING contract. The public
    # `rv ~ plate(...) do ... end` emitter is a separate feature; this hook injects
    # exactly its agreed lower-level shape: outer declarations followed by one
    # symbolic loop containing fresh indexed samples, a transformed result fill, a
    # data fill, and an indexed observation. Keeping the producer synthetic lets
    # this regression isolate the shared forward/backward/distribution machinery.
    function c3_plate_router_probe end
    function StanBlocks.stan.expand_inline_or_trace(
            call::StanBlocks.stan.CanonicalExpr{typeof(c3_plate_router_probe)};
            info)
        n, obs = call.args
        injected = quote
            plate_x::vector[$n]
            plate_y::vector[$n]
            plate_prior::vector[$n]
            plate_flat::real
            plate_rv::vector[$n]
            plate_data_copy::vector[$n]
            for plate_i in 1:$n
                plate_x[plate_i] ~ normal(0.0, 1.0)
                plate_y[plate_i] ~ normal(plate_x[plate_i] + plate_flat, 1.0)
                plate_prior[plate_i] ~ normal(0.0, 1.0)
                plate_rv[plate_i] = plate_x[plate_i] + plate_y[plate_i]
                plate_data_copy[plate_i] = $obs[plate_i]
                $obs[plate_i] ~ normal(plate_rv[plate_i], 1.0)
            end
        end
        StanBlocks.stan.forward!(StanBlocks.stan.canonical(injected); info)
    end

    c3_plate_router_submodel = @slic (;obs=randn(4), n=4) begin
        c3_plate_router_probe(n, obs)
        return plate_rv
    end
    c3_plate_router_model = @slic (;) begin
        routed ~ c3_plate_router_submodel
    end

    # Public plate regression: the do-block calls a named @slic submodel whose own
    # sample and derived local are not visible in the plate's raw AST.  The plate
    # discovery trace must find all three flattened bindings (`cell_z`,
    # `cell_shifted`, `cell`), and the emit trace must promote every definition and
    # reference to the current outer index.
    @slic c3_plate_ncp(mu::real, sigma::real) = begin
        z ~ std_normal()
        shifted = mu + sigma * z
        return shifted
    end
    c3_plate_submodel_model = @slic (;y=randn(6), mu0=0.5) begin
        sigma ~ normal(0.0, 1.0; lower=0.0)
        theta ~ plate(y; outer=(6,)) do yi
            cell ~ c3_plate_ncp(mu0, sigma)
            yi ~ normal(cell, sigma)
            cell
        end
    end

    # Snag `plate-context-le-919f23dc`: a registered (non-inline) UDF called
    # from a plate cell traces its body in a function-local OrderedDict.  That
    # scope must remain outside the caller's emit-time plate promotion context;
    # only the call result (`conc`) and later cell locals are plate-promoted.
    @deffun c3_plate_udf_locs(x::vector[n], log_Vc, log_k10) = begin
        log_CL = log_Vc + log_k10
        locs = x .* exp(log_CL)
        locs
    end
    c3_plate_udf_model = @slic (;
        xs=[[0.5, 0.7, 0.9], [0.4, 0.6]],
        ys=[[-0.6, -0.2, 0.1], [-0.7, -0.3]],
        nsub=2,
    ) begin
        log_Vc ~ normal(0.0, 1.0)
        log_k10 ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        pk_loc ~ plate(xs, ys; outer=(nsub,)) do x, y
            conc = c3_plate_udf_locs(x, log_Vc, log_k10)
            qt_loc = log(conc)
            y ~ normal(qt_loc, sigma)
            conc
        end
    end
    c3_plate_udf_flat_model = @slic (;
        xs=[[0.5, 0.7, 0.9], [0.4, 0.6]],
        ys=[[-0.6, -0.2, 0.1], [-0.7, -0.3]],
        nsub=2,
    ) begin
        log_Vc ~ normal(0.0, 1.0)
        log_k10 ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        pk_loc ~ plate(xs, ys; outer=(nsub,)) do x, y
            log_CL = log_Vc + log_k10
            locs = x .* exp(log_CL)
            conc = locs
            qt_loc = log(conc)
            y ~ normal(qt_loc, sigma)
            conc
        end
    end

    # The same promotion must preserve a vector-valued submodel cell: the internal
    # vector parameter and returned value collect as matrices and are indexed by
    # column in the emitted loop.
    @slic c3_plate_vector_ncp(k::int) = begin
        z::vector[k] ~ std_normal()
        return z
    end
    c3_plate_vector_submodel_model = @slic (;n=3, k=2) begin
        theta ~ plate(; outer=(n,)) do _i
            cell ~ c3_plate_vector_ncp(k)
            cell
        end
    end

    # Heterogeneous vector cells use one data-sized flat-memory carrier per
    # discovered binding. Discovery must retain the actual plate index inside
    # `K[g]`, including across a called submodel boundary.
    @slic c3_plate_ragged_ncp(k::int) = begin
        z::vector[k] ~ std_normal()
        return z
    end
    @slic c3_plate_ragged_correlated_cell(k::int, L::matrix[k, k]) = begin
        z::vector[k] ~ std_normal()
        return L * z
    end
    c3_plate_ragged_model = @slic (;K=[2, 3, 4], y=0.3) begin
        b ~ plate(; outer=length(K)) do g
            z::vector[K[g]] ~ std_normal()
            z
        end
        y ~ normal(sum(b[1]), 1.0)
    end
    c3_plate_ragged_submodel_model = @slic (;K=[2, 3, 4], y=0.3) begin
        b ~ plate(; outer=length(K)) do g
            cell ~ c3_plate_ragged_ncp(K[g])
            cell
        end
        y ~ normal(sum(b[2]), 1.0)
    end
    # Snag regression (ragged-dist-arg-dcffbc1b): a plate collects per-cell VECTORS
    # of differing lengths into a ragged result `mu`, then a TOP-LEVEL obs model is
    # applied to the WHOLE ragged result (obs-outside). It BROADCASTS across groups.
    c3_plate_ragged_obs_outside_model = @slic (;
        ts=[[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]],
        ys=[[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]],
        nsub=3,
    ) begin
        sigma ~ exponential(1)
        mu ~ plate(ts; outer=(nsub,)) do t
            m::typeof(t) = 2.0 .* t
            m
        end
        ys ~ normal(mu, sigma)
    end
    # Obs-in-cell twin — the reference the broadcast form must be NUMERICALLY equal to.
    c3_plate_ragged_obs_incell_model = @slic (;
        ts=[[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]],
        ys=[[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]],
        nsub=3,
    ) begin
        sigma ~ exponential(1)
        mu ~ plate(ts, ys; outer=(nsub,)) do t, y
            m::typeof(t) = 2.0 .* t
            y ~ normal(m, sigma)
            m
        end
    end
    # Vector-valued (multi_normal) ragged obs: the ragged structure MUST be preserved
    # — each group is ONE multivariate observation, never a flattened backing.
    # Equal-length groups so a shared covariance applies.
    c3_ragged_obs_broadcast_mvn_model = @slic (;
        ym=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        mm=[[0.0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8]],
        Sig=[1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
    ) begin
        scale ~ exponential(1)
        ym ~ multi_normal(mm, Sig)
    end
    c3_plate_ragged_brm_model = @slic (;K=[1, 2, 3], y=0.3) begin
        L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)
        b ~ plate(; outer=length(K)) do g
            cell ~ c3_plate_ragged_correlated_cell(K[g], L[g])
            cell
        end
        y ~ normal(sum(b[3]), 1.0)
    end

    # Snag regression (plate-called-cel-c38a50e8): a called cell declaring a plain
    # `matrix[k, k]` argument must accept a FIXED-width top-level Stan constrained
    # square-matrix value (`cholesky_factor_corr[k]`).  Unlike
    # `c3_plate_ragged_brm_model`, whose ragged `L[g]` reconstructs a plain `matrix`
    # (ndim 2), here `L` stays `cholesky_factor_corr` (ndim 1, `r_ndim(square_matrix)`)
    # and previously failed plate-discovery dispatch with a `SubmodelFn` MethodError
    # on the `ndims` type parameter (value 1 ≠ decl 2), even though
    # `cholesky_factor_corr <: matrix`.  The value flows into the cell verbatim, so
    # its constrained declaration is preserved at the caller.
    @slic c3_plate_fixed_correlated_cell(k::int, L::matrix[k, k], tau::vector[k]) = begin
        z::vector[k] ~ std_normal()
        return diag_pre_multiply(tau, L) * z
    end
    c3_plate_fixed_correlated_model = @slic (;n_groups=5, k=3, y=[0.2, -0.1, 0.3, 0.0, 0.4]) begin
        L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
        tau::vector[k] ~ normal(0.0, 1.0; lower=0.0)
        b::matrix[k, n_groups] ~ plate(y; outer=(n_groups,)) do yi
            cell ~ c3_plate_fixed_correlated_cell(k, L, tau)
            yi ~ normal(cell[1], 0.5)
            cell
        end
    end

    # Snag regression (plate-inside-cal-69cec8bc): a fixed-vector plate INSIDE a
    # called `@slic` submodel body. Previously threw
    # `TypeError: ... expected StanModel, got SubModel` at `_plate_discover`,
    # because discovery + outer-decl emission assumed a top-level `StanModel` info.
    # Now the probe MIRRORS the SubModel structure, fresh cell collections discover
    # and emit under their flattened (global) names at the root, and the `rv` result
    # keeps its local alias for the submodel's `return`. This is BRM's
    # `ranef_correlated_draws`-as-a-plate migration shape: submodel-scope params
    # (`L`, `tau`) feed a per-group correlated draw.
    @slic c3_plate_in_sub_draws(n_groups::int, k::int) = begin
        L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
        tau::vector[k] ~ std_normal(; lower=0.0)
        b::matrix[k, n_groups] ~ plate(; outer=(n_groups,)) do g
            z::vector[k] ~ std_normal()
            diag_pre_multiply(tau, L) * z
        end
        return b
    end
    c3_plate_in_submodel_model = @slic (;n_groups=4, k=3, y=[0.2, -0.1, 0.3, 0.0]) begin
        b ~ c3_plate_in_sub_draws(n_groups, k)
        y ~ normal(to_vector(b'[:, 1]), 0.5)
    end
    # Top-level equivalent: identical parameters + target, so the two must yield an
    # identical log density and gradient. Guards the SubModel promotion path against
    # ever diverging from the already-verified top-level plate path.
    c3_plate_in_submodel_reference = @slic (;n_groups=4, k=3, y=[0.2, -0.1, 0.3, 0.0]) begin
        L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
        tau::vector[k] ~ std_normal(; lower=0.0)
        b::matrix[k, n_groups] ~ plate(; outer=(n_groups,)) do g
            z::vector[k] ~ std_normal()
            diag_pre_multiply(tau, L) * z
        end
        y ~ normal(to_vector(b'[:, 1]), 0.5)
    end
    # Snag regression (plate-submodel-c-f792c57a): the SAME submodel, but the CALLER
    # names the group count `G` and term count `P` — DIFFERENT from the submodel's
    # `n_groups`/`k`. A submodel data arg ALIASES the caller's binding (`n_groups` ⇒
    # `G`, `k` ⇒ `P`) rather than gaining a `<sub>_` prefix, so the raw local names
    # do NOT exist at the root scope. The fresh cell's root decl AND the `rv` decl
    # must therefore be sized by `P`/`G`. The matching-names model above only passed
    # because the caller happened to reuse `n_groups`/`k`, masking this.
    c3_plate_in_submodel_renamed = @slic (;G=4, P=3, y=[0.2, -0.1, 0.3, 0.0]) begin
        b ~ c3_plate_in_sub_draws(G, P)
        y ~ normal(to_vector(b'[:, 1]), 0.5)
    end
    # Top-level equivalent with the caller-scope names, for log-density/gradient
    # parity against the renamed submodel path.
    c3_plate_in_submodel_renamed_reference = @slic (;G=4, P=3, y=[0.2, -0.1, 0.3, 0.0]) begin
        L::cholesky_factor_corr[P] ~ lkj_corr_cholesky(2.0)
        tau::vector[P] ~ std_normal(; lower=0.0)
        b::matrix[P, G] ~ plate(; outer=(G,)) do g
            z::vector[P] ~ std_normal()
            diag_pre_multiply(tau, L) * z
        end
        y ~ normal(to_vector(b'[:, 1]), 0.5)
    end

    # N-dimensional plate regressions: preserve the shipped dense 1-D shapes,
    # route one compiler-owned loop per outer axis, and keep logical cell dimensions
    # first while Stan array prefixes carry outer axes beyond the vector/matrix core.
    c3_plate_outer_int_model = @slic (;y=randn(4)) begin
        theta ~ plate(y; outer=4) do yi
            z ~ normal(0.0, 1.0)
            yi ~ normal(z, 1.0)
            z
        end
    end
    c3_plate_outer_2d_scalar_model = @slic (;y=randn(2, 3)) begin
        theta ~ plate(y; outer=(2, 3)) do yi
            z ~ normal(0.0, 1.0)
            yi ~ normal(z, 1.0)
            z
        end
    end
    c3_plate_outer_2d_vector_model = @slic (;y=randn(2, 3), k=4) begin
        theta ~ plate(y; outer=(2, 3)) do yi
            z::vector[k] ~ std_normal()
            yi ~ normal(z[1], 1.0)
            z
        end
    end
    c3_plate_outer_3d_scalar_model = @slic (;y=randn(2, 3)) begin
        theta ~ plate(; outer=(2, 3, 4)) do i, j, k
            z ~ normal(0.0, 1.0)
            y[i, j] ~ normal(z, 1.0)
            z + 0.0 * k
        end
    end
    c3_plate_outer_4d_scalar_model = @slic (;y=randn(2, 3)) begin
        theta ~ plate(; outer=(2, 3, 4, 5)) do i, j, k, l
            z ~ normal(0.0, 1.0)
            y[i, j] ~ normal(z, 1.0)
            z + 0.0 * k + 0.0 * l
        end
    end

    # Folded `lwchee` regression: one public model exercises the registered
    # transform builtin, compiler-certified range fill, symbolic TP loop, and the
    # compile-time RaggedVector representation together.
    c3_ragged_simplex_model = @slic (;K=[2, 3, 4], y=0.3) begin
        p::simplex[K] ~ flat()
        y ~ normal(sum(p[1]), 0.1)
    end
    c3_ragged_simplex_informative_model = @slic (;
        K=[2, 3, 4],
        alpha=[[1.5, 2.0], [1.2, 1.4, 1.6], [1.1, 1.3, 1.5, 1.7]],
        y=0.3,
    ) begin
        p::simplex[K] ~ dirichlet(alpha)
        y ~ normal(sum(p[1]), 0.1)
    end
    c3_ragged_ordered_informative_model = @slic (;K=[2, 3, 4], y=0.3) begin
        p::ordered[K] ~ normal(0.0, 1.0)
        y ~ normal(sum(p[1]), 0.1)
    end

    # Matrix-valued ragged constraints use a flat RaggedMatrix carrier.  Start at
    # K=1 so the correlation family also exercises its zero-coordinate first group.
    c3_ragged_cholesky_corr_model = @slic (;K=[1, 2, 3], y=0.3) begin
        L::cholesky_factor_corr[K] ~ flat()
        y ~ normal(sum(to_vector(L[2])), 0.1)
    end
    c3_ragged_cholesky_cov_model = @slic (;K=[1, 2, 3], y=0.3) begin
        L::cholesky_factor_cov[K] ~ flat()
        y ~ normal(sum(to_vector(L[2])), 0.1)
    end
    c3_ragged_cholesky_corr_informative_model = @slic (;K=[1, 2, 3], y=0.3) begin
        L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)
        y ~ normal(sum(to_vector(L[2])), 0.1)
    end



    # Public `rv ~ plate(...) do ... end` emitter (Feature 2, surface n35u3c).
    # The routing testset above exercises the shared lower-level contract via a
    # synthetic producer; THIS testset drives the real public surface end-to-end,
    # promoting the `web/sandbox/plate_*.jl` regression snippets into the suite so
    # the trace-then-promote rework (1vujeta) cannot silently regress the MVP.






    # === posteriordb.jl tests ===

    # Generate per-model test functions for PosteriorDB
  for _name in names(@__MODULE__; all=true, imported=false)
      _text = String(_name)
      Base.isidentifier(_text) || continue
      startswith(_text, "#") && continue
      _name in (:StanBlocksTestSetup, :eval, :include, :_name, :_text) && continue
      @eval export $_name
  end
end

@testmodule JuliaEmissionFixtures begin
    using StanBlocks

    const julia_emission_fixture_module = @__MODULE__

    @deffun @juliacompat begin
        julia_shift(x::real, a::real)::real = x + a
        julia_apply(f, x::vector[n], args...)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = f(x[i], args...)
            end
            out
        end
        julia_nested(x::vector[n], a::real)::vector[n] = julia_apply(julia_shift, x, a)
        julia_branch_mutate(x::vector[n], y::vector[n])::vector[n] = begin
            out::vector[n]
            for i in 1:n
                if x[i] > 0
                    out[i] = x[i] + y[i]
                else
                    out[i] = y[i]
                end
            end
            out
        end
        julia_initialized(x::vector[n])::vector[n] = begin
            out::vector[n] = exp(x)
            out
        end
        julia_defaults(x::real, a::real=2.0; b=1.0)::real = a * x + b
        @stanonly julia_stan_only(x::real)::real = exp(x)
        julia_signature_only(x::real)::real
        julia_sized_token(vector[n], x::vector[n])::vector[n] = x
    end

    @deffun julia_default_stan_only(x::real)::real = x + 1.0

    @deffun @stanonly julia_branch_mutate_stanonly(
        x::vector[n], y::vector[n]
    )::vector[n] = begin
        out::vector[n]
        for i in 1:n
            if x[i] > 0
                out[i] = x[i] + y[i]
            else
                out[i] = y[i]
            end
        end
        out
    end

    # Probability-family definitions auto-skip the Julia target by name, so a
    # downstream `@deffun` that calls probability primitives loads unannotated.
    # Shape mirrors the zero-inflated Poisson family that BRM ships.
    @deffun begin
        @lpxf julia_zip_lpmf(y::int, lambda::real, zi::real)::real = begin
            if y == 0
                log_sum_exp(log(zi), log1m(zi) + poisson_lpmf(0::int, lambda))
            else
                log1m(zi) + poisson_lpmf(y, lambda)
            end
        end
        julia_zip_lpmf(y::int[n], lambda::vector[n], zi::vector[n])::real = begin
            rv = 0.
            for i in 1:n
                rv += julia_zip_lpmf(y[i], lambda[i], zi[i])::real
            end
            rv
        end
        julia_zip_lpmfs(y::int[n], lambda, zi) = begin
            rv::vector[n]
            for i in 1:n
                rv[i] = julia_zip_lpmf(y[i], lambda[i], zi[i])
            end
            rv
        end
        # Sized-token `_rng` companion for the auto-generated predictive draw.
        # Already auto-skipped via the type token; the `_rng` name now says so
        # independently.
        julia_zip_rng(int[n], lambda::vector[n], zi::vector[n])::int[n] = begin
            rv::int[n]
            for i in 1:n
                if bernoulli_rng(zi[i]) == 1
                    rv[i] = 0
                else
                    rv[i] = poisson_rng(lambda[i])
                end
            end
            rv
        end
    end

    existing_julia_function(x::AbstractString) = length(x)
    @deffun existing_julia_function(x::real)::real = x

    module JuliaExtensionTarget
    function extension end
    end
    @deffun JuliaExtensionTarget.extension(x::real)::real = x

    dual_model = @slic (;n=3, x=[1.0, 2.0, 3.0], y=[4.0, 5.0, 6.0]) begin
        z = julia_branch_mutate(x, y)
    end
    stanonly_model = @slic (;n=3, x=[1.0, 2.0, 3.0], y=[4.0, 5.0, 6.0]) begin
        z = julia_branch_mutate_stanonly(x, y)
    end

    for _name in names(@__MODULE__; all=true, imported=false)
        _text = String(_name)
        Base.isidentifier(_text) || continue
        startswith(_text, "#") && continue
        _name in (:JuliaEmissionFixtures, :eval, :include, :_name, :_text) && continue
        @eval export $_name
    end
end

"""
Verify explicit bounded Julia emission from `@deffun @juliacompat` in an isolated test item.
"""
@testitem "slic: explicit bounded Julia emission from @deffun @juliacompat" tags=[:slic, :stanc] setup=[StanBlocksImports, JuliaEmissionFixtures] begin
    @test julia_shift(2.0, 3.0) == 5.0
    @test julia_nested([1.0, 2.0, 3.0], 0.5) == [1.5, 2.5, 3.5]
    @test julia_branch_mutate([1.0, -2.0], [3.0, 4.0]) == [4.0, 4.0]
    @test julia_initialized([0.0, log(2.0)]) ≈ [1.0, 2.0]
    @test julia_defaults(3.0) == 7.0
    @test julia_defaults(3.0, 4.0; b=2.0) == 14.0

    err = try
        julia_branch_mutate([1.0, 2.0], [3.0])
        nothing
    catch e
        e
    end
    @test err isa DimensionMismatch
    @test occursin("julia_branch_mutate", sprint(showerror, err))
    # Same enrichment as the Stan-emission `reject`: name the inference source
    # and list every site's size (user request 2026-08-14).
    err_msg = sprint(showerror, err)
    @test occursin("does not match `n` (= 2)", err_msg)
    @test occursin("inferred from `x` dim 1", err_msg)
    @test occursin("`n` sizes: `x` dim 1 (= 2), `y` dim 1 (= 1).", err_msg)

    @test !hasmethod(julia_stan_only, Tuple{Float64})
    @test !hasmethod(julia_default_stan_only, Tuple{Float64})
    @test !hasmethod(julia_signature_only, Tuple{Float64})
    @test isempty(methods(julia_sized_token))
    @test existing_julia_function("abc") == 3
    @test !hasmethod(existing_julia_function, Tuple{Float64})
    @test isempty(methods(JuliaExtensionTarget.extension))

    collision = try
        Core.eval(julia_emission_fixture_module, quote
            @deffun begin
                @juliacompat julia_collision(x::vector[n])::vector[n] = x
                @juliacompat julia_collision(x::row_vector[n])::row_vector[n] = x
            end
        end)
        nothing
    catch e
        e
    end
    @test occursin("Julia emission collision", sprint(showerror, collision))
    @test occursin("Remove `@juliacompat`", sprint(showerror, collision))

    # A *deterministically named* definition that reaches for a probability
    # primitive still errors: the name says it was meant to be callable, so a
    # silent skip would hide the mistake.
    unsupported = try
        Core.eval(
            julia_emission_fixture_module,
            :(@deffun @juliacompat julia_bad_draw(x::real)::real = normal_rng(x, 1.0)),
        )
        nothing
    catch e
        e
    end
    @test occursin("does not implement `normal_rng`", sprint(showerror, unsupported))
    @test occursin("remove the explicit `@juliacompat` opt-in", sprint(showerror, unsupported))

    # …but a probability-family *definition* is outside the layer by
    # construction, so it loads unannotated and simply gets no Julia method.
    @test !hasmethod(julia_zip_lpmf, Tuple{Int,Float64,Float64})
    @test !hasmethod(julia_zip_lpmf, Tuple{Vector{Int},Vector{Float64},Vector{Float64}})
    @test !hasmethod(julia_zip_lpmfs, Tuple{Vector{Int},Vector{Float64},Vector{Float64}})

    # The Stan side of those definitions is untouched by the skip.
    zip_model = @slic (;n=3, y=[0, 1, 2]) begin
        lambda ~ lognormal(0., 1.; n=3)
        zi ~ beta(2., 2.; n=3)
        y ~ julia_zip(lambda, zi)
    end
    zip_code = stan_code(zip_model)
    @test occursin("julia_zip_lpmf", zip_code)
    @test stanc_check(zip_code; warn_pedantic=false).ok

    dual_code = stan_code(dual_model)
    stanonly_code = replace(
        stan_code(stanonly_model),
        "julia_branch_mutate_stanonly" => "julia_branch_mutate",
    )
    @test dual_code == stanonly_code
    @test stanc_check(dual_code; warn_pedantic=false).ok

    @test StanBlocks.builtin.biomarker_time_response(
        [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0],
    ) ≈ [0.25, inv(1 + exp(-1.0)) * inv(1 + exp(1.0))]
    @test StanBlocks.builtin.biomarker_dose_response(
        [0.0, 1.0], [0.0, 0.0], [0.0, 0.0],
    ) ≈ [-log(2.0), -log1p(exp(-1.0))]
    @test StanBlocks.builtin.linear_idxs([1, 2, 1], [1, 1, 2]) == [1, 2, 3]
end

"""
Verify `@juliacompat` Julia methods infer concrete result types.

Regression for snag `called-a-stanblo-24d1dbd0`. A `@juliacompat` body routes
each global call through `jcall(Val(name), scope, ...)`, which resolves the
callee in the definition module. That module used to arrive as a `Module`
value, which inference never propagates into a callee, so every call in the
body dispatched dynamically and a helper without a declared return type
inferred `Any` for every caller. The definition module now rides in the scope's
type, so ordinary callees, nested helpers and the Stan compatibility shims all
infer.
"""
@testitem "slic: @juliacompat Julia methods infer concrete result types" tags=[:slic] setup=[StanBlocksImports] begin
    helpers = Module(:JuliaCompatInference)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        plain_julia_square(x) = x * x
        @deffun @juliacompat begin
            infer_scale(log_a, log_b) = exp(log_a + log_b)
            infer_decay(state::vector[k], dt::real)::vector[k] = begin
                rv::vector[k]
                for i in 1:k
                    rv[i] = state[i] * exp(-dt)
                end
                rv
            end
            # No declared return type; the result size is computed from an
            # argument, as a recurrence cell's read buffer is.
            infer_reads(
                kind::int[n], dt::vector[n], amount::vector[n], read_idx::int[n],
                log_a, log_b,
            ) = begin
                scale = infer_scale(log_a, log_a + log_b)
                n_reads = max(read_idx)
                state = rep_vector(0., 2)
                given = 0.
                reads = rep_vector(0., 2 * max(read_idx))
                for j in 1:n
                    state .= infer_decay(state, dt[j])
                    if kind[j] == 1
                        reads[read_idx[j]] = state[2] / scale
                        reads[n_reads + read_idx[j]] = (given - sum(state)) / scale
                    else
                        dose = amount[j] * exp(log_b)
                        state[1] = state[1] + dose
                        given += dose
                    end
                end
                reads
            end
            infer_mirror(x::vector[n])::vector[2 * n] = append_row(x, -x)
            infer_plain(x::vector[n], a::real) = plain_julia_square(a) * (x + a)
        end
    end)
    f(name) = getproperty(helpers, name)
    call(name, args...) = Base.invokelatest(f(name), args...)

    @test Base.return_types(f(:infer_scale), (Float64, Float64)) == [Float64]
    @test Base.return_types(f(:infer_decay), (Vector{Float64}, Float64)) == [Vector{Float64}]
    reads_types = (Vector{Int}, Vector{Float64}, Vector{Float64}, Vector{Int}, Float64, Float64)
    @test Base.return_types(f(:infer_reads), reads_types) == [Vector{Float64}]
    @test Base.return_types(f(:infer_mirror), (Vector{Float64},)) == [Vector{Float64}]
    @test Base.return_types(f(:infer_plain), (Vector{Float64}, Float64)) == [Vector{Float64}]

    @test call(:infer_scale, 0.5, -0.25) ≈ exp(0.25)
    @test call(:infer_decay, [1.0, 2.0], log(2.0)) ≈ [0.5, 1.0]
    kind, dt, amount, read_idx = [2, 1, 2, 1], [0.1, 0.2, 0.3, 0.4], [1.0, 0.0, 2.0, 0.0], [0, 1, 0, 2]
    log_a, log_b = 0.1, -0.2
    reads = let scale = exp(log_a + log_a + log_b), state = zeros(2), given = 0.0, reads = zeros(4)
        for j in eachindex(kind)
            state .*= exp(-dt[j])
            if kind[j] == 1
                reads[read_idx[j]] = state[2] / scale
                reads[2 + read_idx[j]] = (given - sum(state)) / scale
            else
                state[1] += amount[j] * exp(log_b)
                given += amount[j] * exp(log_b)
            end
        end
        reads
    end
    @test call(:infer_reads, kind, dt, amount, read_idx, log_a, log_b) ≈ reads
    @test call(:infer_mirror, [1.0, 2.0]) == [1.0, 2.0, -1.0, -2.0]
    @test call(:infer_plain, [1.0, 2.0], 3.0) == [36.0, 45.0]

    # The compatibility shims dispatch on the typed scope and on a plain
    # module alike (descriptor layout evaluation passes a module value).
    scope = StanBlocks._JuliaCallScope{helpers}()
    @test Base.return_types(StanBlocks.jcall, (Val{:+}, typeof(scope), Float64, Float64)) == [Float64]
    @test StanBlocks.jcall(Val(:max), scope, [1, 4, 2]) == 4
    @test StanBlocks.jcall(Val(:max), helpers, [1, 4, 2]) == 4
    @test StanBlocks.jcall(Val(:+), helpers, [1.0, 2.0], 1.0) == [2.0, 3.0]
    @test StanBlocks.jcall(Val(:plain_julia_square), helpers, 3.0) == 9.0
end

"""
Verify a `@juliacompat` typed local infers over mixed argument types.

Regression for snag `called-the-julia-391794fa`. A real-valued typed local
such as `y::vector[n]` allocates with the promotion of the helper's numeric
argument types. That promotion broadcast over the argument tuple, which
inference widened to `Any` once the arguments spanned four distinct types (a
matrix, a vector, a real and an int). The local was then an abstract `Vector`
and the helper inferred `Any`, although each statement of its body inferred
on its own.
"""
@testitem "slic: @juliacompat typed locals infer over mixed argument types" tags=[:slic] setup=[StanBlocksImports] begin
    using InteractiveUtils: code_typed
    helpers = Module(:JuliaCompatMixedArgs)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            mixed_iterate(A::matrix[n, n], x::vector[n], shift, steps::int, pin::int)::vector[n] = begin
                y::vector[n]
                y .= x
                y[pin] += shift
                for s in 1:steps
                    y = A * y
                end
                y
            end
        end
    end)
    f = getproperty(helpers, :mixed_iterate)
    types = (Matrix{Float64}, Vector{Float64}, Float64, Int, Int)
    @test Base.return_types(f, types) == [Vector{Float64}]
    # No local infers `Any` (what `@code_warntype` flags), and the typed local
    # is a concrete vector.
    body = first(only(code_typed(f, types; optimize=false)))
    @test !any(==(Any), body.slottypes)
    @test body.slottypes[only(findall(==(:y), body.slotnames))] == Vector{Float64}
    A, x = [0.5 0.1; 0.2 0.7], [1.0, 2.0]
    expected = let y = copy(x)
        y[2] += 0.25
        for _ in 1:3
            y = A * y
        end
        y
    end
    @test Base.invokelatest(f, A, x, 0.25, 3, 2) ≈ expected

    # The element type keeps its meaning: integers and non-numeric arguments
    # promote to Float64, wider or narrower floats are kept.
    real_type = StanBlocks._deffun_julia_real_type
    @test real_type() === Float64
    @test real_type(1, [2, 3], true) === Float64
    @test real_type(1f0, 2) === Float32
    @test real_type([1f0], 2.0) === Float64
    @test real_type([1.0], :a, "b", Any[1]) === Float64
    @test real_type(big(1.0), 1) === BigFloat
    many = (zeros(2, 2), zeros(2), 1.0, 1, 1f0, [1, 2], true, :a)
    @test Base.return_types(real_type, typeof.(many)) == [Type{Float64}]
end

"""
Verify nested `@juliacompat` helpers dispatch statically.

Regression for snag `juliacompat-inne-4b5d98b3`. Every lowered call went
through `jcall`, whose `; kwargs...` signature put Julia's generated
keyword-body function before each callee. Once helpers called helpers, that
same pair nested, inference's recursion limit widened it, and calls inside the
helpers' loops dispatched at run time: a closed-form response evaluated over
many lags ran 6-7x slower than the same code written in Julia. A higher-order
argument was passed to `jcall` rather than called, so its helper compiled for
`::Function` and dispatched per element. `jcall` now has no keyword body, and
a local callee is called as written.

The return types alone do not show this: the results land in typed buffers,
so the helpers inferred their declared types on the old code too.
"""
@testitem "slic: nested @juliacompat helpers dispatch statically" tags=[:slic] setup=[StanBlocksImports] begin
    using InteractiveUtils: code_typed
    helpers = Module(:JuliaCompatNested)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            nest_weights(a, b, c)::vector[2] = [a + b, b * c]
            nest_series(s, w)::real = begin
                term = 1. / s
                acc = term
                n = 1
                while n <= 16
                    term = term * w / (s + n)
                    acc = acc + term
                    n = n + 1
                end
                acc
            end
            nest_mode(lambda, t, rate, shape, c1, c2)::real = begin
                y = 0.
                if t > 0.
                    y = c1 * exp(-lambda * t) * nest_series(shape, rate * t) + c2
                end
                y
            end
            nest_response(ts::vector[n], a, b, c, rate, shape)::vector[n] = begin
                d = nest_weights(a, b, c)
                rv = rep_vector(0., n)
                for i in 1:n
                    rv[i] = d[1] * nest_mode(d[2], ts[i], rate, shape, a, b)
                end
                rv
            end
            nest_scaled(ts::vector[n], a; scale)::vector[n] = scale * nest_response(ts, a, a, a, 1.0, 2.0)
            nest_keyword(ts::vector[n], a)::vector[n] = nest_scaled(ts, a; scale = 2.0)
            nest_apply(f, x::vector[n])::real = begin
                acc = 0.
                for i in 1:n
                    acc = acc + f(x[i], 0.5)
                end
                acc
            end
            nest_shift(x, c) = x * x + c
            nest_hof(x::vector[n])::real = nest_apply(nest_shift, x)
        end
    end)
    f(name) = getproperty(helpers, name)
    call(name, args...; kwargs...) = Base.invokelatest(f(name), args...; kwargs...)
    # A statement that still dispatches at run time: a call to anything but a
    # builtin, or a splat (`Core._apply_iterate`) of a tuple of unknown length.
    runtime_calls(name, types) = [
        s for s in first(only(code_typed(f(name), types))).code
        if Meta.isexpr(s, :call) && !(s.args[1] isa Core.IntrinsicFunction) &&
           !(s.args[1] isa GlobalRef && s.args[1].name !== :_apply_iterate &&
             getglobal(s.args[1].mod, s.args[1].name) isa Core.Builtin)
    ]

    response_types = (Vector{Float64}, Float64, Float64, Float64, Float64, Float64)
    @test isempty(runtime_calls(:nest_response, response_types))
    @test isempty(runtime_calls(:nest_keyword, (Vector{Float64}, Float64)))
    @test isempty(runtime_calls(:nest_hof, (Vector{Float64},)))
    @test Base.return_types(f(:nest_response), response_types) == [Vector{Float64}]

    series(s, w) = (term = 1 / s; acc = term; for n in 1:16; term *= w / (s + n); acc += term; end; acc)
    mode(lambda, t, rate, shape, c1, c2) = t > 0 ? c1 * exp(-lambda * t) * series(shape, rate * t) + c2 : 0.0
    response(ts, a, b, c, rate, shape) = [(a + b) * mode(b * c, t, rate, shape, a, b) for t in ts]
    ts = [0.0, 0.5, 1.5, 4.0]
    @test call(:nest_response, ts, 0.3, 0.2, 0.7, 1.1, 2.5) ≈ response(ts, 0.3, 0.2, 0.7, 1.1, 2.5)
    @test call(:nest_keyword, ts, 0.3) ≈ 2 .* response(ts, 0.3, 0.3, 0.3, 1.0, 2.0)
    x = [0.5, -1.0, 2.0]
    @test call(:nest_hof, x) ≈ sum(xi -> xi^2 + 0.5, x)

    # The higher-order helper compiles for the function it is given, never
    # for `::Function`.
    apply_types = [mi.specTypes for mi in Base.specializations(only(methods(f(:nest_apply))))
                   if mi isa Core.MethodInstance]
    @test !isempty(apply_types)
    @test all(T -> T.parameters[2] !== Function, apply_types)

    # Keyword calls through `jcall` reach the binding, with a typed scope or
    # the plain module descriptor layout evaluation passes.
    scope = StanBlocks._JuliaCallScope{helpers}()
    @test StanBlocks.jcall(Val(:nest_scaled), scope, ts, 0.3; scale = 2.0) ≈ call(:nest_keyword, ts, 0.3)
    @test StanBlocks.jcall(Val(:nest_scaled), helpers, ts, 0.3; scale = 2.0) ≈ call(:nest_keyword, ts, 0.3)
    @test StanBlocks.jcall(f(:nest_scaled), ts, 0.3; scale = 2.0) ≈ call(:nest_keyword, ts, 0.3)
end

"""
Verify `@juliacompat` matrix builders reach Julia's own `hcat`/`reshape`.

Regression for snag `juliacompat-appe-8a38f4f3`. `StanBlocks` rebinds some
Base names to SLIC builtins (`hcat`, `reshape`), and those builtins'
`@juliacompat` bodies route back through `jcall`. The `append_col`, `hcat`,
`to_matrix`, `to_array_2d` and `reshape` compatibility shims called the
rebound names bare, so every Julia-side matrix build recursed until
`StackOverflowError`. The guard below covers every present and future shim.
"""
@testitem "slic: @juliacompat matrix builders reach Julia's hcat and reshape" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    shims = Module(:JuliaCompatMatrixShims)
    Core.eval(shims, :(using StanBlocks))
    Core.eval(shims, quote
        @deffun @juliacompat begin
            shim_append_col2(a::vector[n], b::vector[n])::matrix[n, 2] = append_col(a, b)
            shim_append_col3(a::vector[n], b::vector[n], c::vector[n])::matrix[n, 3] = append_col(a, b, c)
            shim_append_col_mv(x::matrix[n, k], b::vector[n])::matrix[n, k + 1] = append_col(x, b)
            shim_hcat1(a::vector[n])::matrix[n, 1] = hcat(a)
            shim_hcat3(a::vector[n], b::vector[n], c::vector[n])::matrix[n, 3] = hcat(a, b, c)
            shim_to_matrix(v::vector[n])::matrix[2, 2] = to_matrix(v, 2, 2)
            shim_reshape(v::vector[n])::matrix[2, 2] = reshape(v, 2, 2)
            shim_append_row3(a::vector[n], b::vector[n], c::vector[n])::vector[3 * n] = append_row(a, b, c)
            shim_append_row_mr(x::matrix[n, k], r::row_vector[k])::matrix[n + 1, k] = append_row(x, r)
            shim_append_row_rm(r::row_vector[k], x::matrix[n, k])::matrix[n + 1, k] = append_row(r, x)
            shim_rep_matrix_rv(b::vector[k], m::int)::matrix[m, k] = rep_matrix(b', m)
            shim_stack2(x::row_vector[n], y::row_vector[n])::matrix[2, n] = append_row(x, y)
            shim_stack_local(x::vector[n])::matrix[2, n] = begin
                r::row_vector[n] = to_row_vector(x)
                append_row(r, r)
            end
        end
    end)
    call(f, args...) = Base.invokelatest(getproperty(shims, f), args...)

    a, b, c = [-1.0, 1.0, 0.0], [0.0, -2.5, 0.5], [0.0, 0.25, -0.25]
    v = [1.0, 2.0, 3.0, 4.0]
    @test call(:shim_append_col2, a, b) == [a b]
    @test call(:shim_append_col3, a, b, c) == [a b c]
    @test call(:shim_append_col_mv, [a b], c) == [a b c]
    @test call(:shim_hcat1, a) == reshape(a, 3, 1)
    @test call(:shim_hcat3, a, b, c) == [a b c]
    # Stan fills `to_matrix`/`reshape` results column-major, as Julia does.
    @test call(:shim_to_matrix, v) == [1.0 3.0; 2.0 4.0]
    @test call(:shim_reshape, v) == [1.0 3.0; 2.0 4.0]
    @test call(:shim_append_row3, a, b, c) == vcat(a, b, c)
    # Row vectors stack into a matrix, one row each, as in Stan (todo 15foikj).
    @test call(:shim_stack2, [1.0, 2.0], [3.0, 4.0]) == [1.0 2.0; 3.0 4.0]
    @test call(:shim_stack_local, [1.0, 2.0]) == [1.0 2.0; 1.0 2.0]
    @test call(:shim_append_row_mr, [a b], [1.0, 2.0]) == [a b; 1.0 2.0]
    @test call(:shim_append_row_rm, [1.0, 2.0], [a b]) == [1.0 2.0; a b]
    # `b'` reaches Julia as a one-row matrix; Stan stacks `m` copies of it.
    @test call(:shim_rep_matrix_rv, [1.0, 2.0], 3) == [1.0 2.0; 1.0 2.0; 1.0 2.0]
    @test_throws DimensionMismatch StanBlocks.jcall(Val(:rep_matrix), shims, [a b], 2)

    # The package builtins' own Julia methods reach the same shims.
    @test StanBlocks.builtin.append_col(a, b, c) == [a b c]
    @test StanBlocks.builtin.hcat(a) == reshape(a, 3, 1)
    @test StanBlocks.builtin.hcat(a, b) == [a b]
    @test StanBlocks.builtin.hcat([a b], c) == [a b c]
    @test StanBlocks.builtin.hcat(a, b, c) == [a b c]
    @test StanBlocks.builtin.reshape(v, 2, 2) == [1.0 3.0; 2.0 4.0]

    # The helpers are ordinary Stan functions too; the fix leaves that side alone.
    model = Core.eval(shims, quote
        @slic (; n=3, a=[-1.0, 1.0, 0.0], b=[0.0, -2.5, 0.5], c=[0.0, 0.25, -0.25]) begin
            m = shim_append_col3(a, b, c)
        end
    end)
    code = stan_code(model)
    @test occursin("shim_append_col3(a, b, c)", code)
    @test stanc_check(code; warn_pedantic=false).ok

    # Guard: no `jcall` method may resolve a Base name this package rebinds.
    rebound = IdDict{Any,Symbol}(
        getfield(StanBlocks, s) => s for s in names(StanBlocks; all=true)
        if isdefined(Base, s) && isdefined(StanBlocks, s) &&
           getfield(StanBlocks, s) !== getfield(Base, s)
    )
    @test haskey(rebound, StanBlocks.hcat) && haskey(rebound, StanBlocks.reshape)
    resolved(x::GlobalRef) = isdefined(x.mod, x.name) ? Any[getfield(x.mod, x.name)] : Any[]
    resolved(x::Expr) = reduce(vcat, map(resolved, x.args); init=Any[])
    resolved(x) = Any[x]
    rebound_callees(m::Method) = Symbol[
        rebound[r] for st in Base.uncompressed_ir(m).code for r in resolved(st)
        if haskey(rebound, r)
    ]
    # Positive control: the detector sees a bare rebound callee and accepts
    # the `Base.`-qualified spelling.
    probe = Module(:ReboundCalleeProbe)
    Core.eval(probe, quote
        const hcat = $(StanBlocks.hcat)
        bare(xs...) = hcat(xs...)
        qualified(xs...) = Base.hcat(xs...)
    end)
    @test rebound_callees(only(methods(probe.bare))) == [:hcat]
    @test isempty(rebound_callees(only(methods(probe.qualified))))
    offenders = [
        (string(m.file), m.line, s) for m in methods(StanBlocks.jcall)
        for s in rebound_callees(m)
    ]
    @test isempty(offenders)
end

"""
An opted-in deterministic helper can use Stan's matrix exponential and
nonnegative integer matrix power in Julia, with the same authored calls in Stan.
"""
@testitem "slic: @juliacompat matrix exponential and power" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports] begin
    helpers = Module(:JuliaCompatMatrixFunctions)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            exp_matrix(A::matrix[n,n], t::real)::matrix[n,n] = matrix_exp(A * t)
            power_matrix(A::matrix[n,n], k::int)::matrix[n,n] = matrix_power(A, k)
        end
    end)
    call(f, args...) = Base.invokelatest(getproperty(helpers, f), args...)

    A = [-0.3 0.2 0.1; 0.1 -0.4 0.2; 0.05 0.1 -0.25]
    B = [1.0 0.0 0.2; 0.0 1.0 0.3; 0.0 0.0 1.0]
    @test call(:exp_matrix, A, 0.2) ≈ StanBlocks.LinearAlgebra.exp(0.2A) atol=1e-12
    @test call(:power_matrix, B, 0) == Matrix{Float64}(StanBlocks.LinearAlgebra.I, 3, 3)
    @test call(:power_matrix, B, 3) ≈ [1.0 0.0 0.6; 0.0 1.0 0.9; 0.0 0.0 1.0]
    # Refused by Stan Math's matrix_power contract: the exponent is nonnegative.
    @test_throws DomainError call(:power_matrix, B, -1)
    # Stan Math rejects nonfinite matrix entries, including for a zero power.
    @test_throws DomainError call(:power_matrix, [NaN 0.0; 0.0 1.0], 0)
    # Refused by the declared matrix[n,n] arguments in both targets.
    @test_throws DimensionMismatch call(:exp_matrix, ones(2, 3), 0.2)
    @test_throws DimensionMismatch call(:power_matrix, ones(2, 3), 2)

    model = Core.eval(helpers, quote
        @slic (; A = $A, B = $B, k = 3, y = 1.2) begin
            rate ~ normal(0.0, 1.0)
            E = exp_matrix(A, rate)
            P = power_matrix(B, k)
            y ~ normal(E[1, 1] + P[1, 3], 1.0)
        end
    end)
    code = stan_code(model)
    @test occursin("matrix_exp((A * t))", code)
    @test occursin("matrix_power(A, k)", code)
    @test stanc_check(code; warn_pedantic=false).ok

    # Compare the native Stan density and gradient against the Julia helper
    # chain. Taking density differences removes any normalization convention.
    problem = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(problem) == 1
    julia_lp(x) = -0.5x^2 - 0.5(1.2 - (call(:exp_matrix, A, x)[1, 1] + call(:power_matrix, B, 3)[1, 3]))^2
    x0, x1 = 0.0, 0.2
    lp0 = LogDensityProblems.logdensity(problem, [x0])
    lp1, grad1 = LogDensityProblems.logdensity_and_gradient(problem, [x1])
    @test lp1 - lp0 ≈ julia_lp(x1) - julia_lp(x0) atol=1e-7
    h = 1e-6
    @test grad1[1] ≈ (julia_lp(x1 + h) - julia_lp(x1 - h)) / (2h) atol=1e-6
end

@testsnippet JuliaCompatMatrixADFixtures begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        ad_exp_matrix(A::matrix[n,n], t::real)::matrix[n,n] = matrix_exp(A * t)
        ad_power_matrix(A::matrix[n,n], k::int)::matrix[n,n] = matrix_power(A, k)
    end
end

"""
Enzyme differentiates the Julia methods emitted for both matrix primitives.
"""
@testitem "slic: @juliacompat matrix primitives are Enzyme differentiable" tags=[:slic, :ad] setup=[StanBlocksImports, EnzymeGradient, JuliaCompatMatrixADFixtures] begin
    A = [-0.3 0.2 0.1; 0.1 -0.4 0.2; 0.05 0.1 -0.25]
    exp_value(t) = ad_exp_matrix(A, t)[1, 1]
    value, (grad,) = gradient(exp_value, 0.2)
    h = 1e-6
    @test value ≈ exp_value(0.2) atol=1e-12
    @test grad ≈ (exp_value(0.2 + h) - exp_value(0.2 - h)) / (2h) atol=1e-6

    B = [1.0 0.0 0.2; 0.0 1.0 0.3; 0.0 0.0 1.0]
    power_value(M) = sum(ad_power_matrix(M, 3))
    power, (power_grad,) = gradient(power_value, B)
    offset = zeros(3, 3)
    offset[1, 1] = h
    @test power ≈ power_value(B) atol=1e-12
    @test power_grad[1, 1] ≈ (power_value(B + offset) - power_value(B - offset)) / (2h) atol=1e-6
end

"""
An opted-in deterministic helper can call Stan's `log_sum_exp` in Julia, in
every shape SLIC registers, with Stan Math's overflow-safe special cases; the
same authored calls emit Stan. Regression for snag `juliacompat-log-983e7fe9`.
"""
@testitem "slic: @juliacompat log_sum_exp" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports] begin
    helpers = Module(:JuliaCompatLogSumExp)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            lse_pair(a::real, b::real)::real = log_sum_exp(a, b)
            lse_vector(x::vector[n])::real = log_sum_exp(x)
            lse_row(x::row_vector[n])::real = log_sum_exp(x)
            lse_matrix(x::matrix[m, n])::real = log_sum_exp(x)
            lse_array(x::real[n])::real = log_sum_exp(x)
            lse_elementwise(x::vector[n], y::vector[n])::vector[n] = log_sum_exp(x, y)
            lse_loop(rate::vector[n], w::real)::vector[n] = begin
                rv::vector[n]
                for i in 1:n
                    rv[i] = log_sum_exp(log1m(w) - rate[i], log(w))
                end
                rv
            end
        end
    end)
    call(f, args...) = Base.invokelatest(getproperty(helpers, f), args...)
    naive(xs) = log(sum(exp, xs))

    @test call(:lse_pair, 0.1, -0.7) ≈ naive((0.1, -0.7)) atol=1e-15
    @test call(:lse_pair, -0.7, 0.1) ≈ naive((0.1, -0.7)) atol=1e-15
    @test call(:lse_pair, 2, 3) ≈ naive((2.0, 3.0)) atol=1e-15
    # Factoring out the maximum keeps large arguments finite.
    @test call(:lse_pair, 1000.0, 1000.0) ≈ 1000 + log(2) atol=1e-12
    @test call(:lse_pair, -1000.0, 1000.0) == 1000.0
    # Stan Math's special cases.
    @test call(:lse_pair, -Inf, 0.5) == 0.5
    @test call(:lse_pair, 0.5, -Inf) == 0.5
    @test call(:lse_pair, -Inf, -Inf) == -Inf
    @test call(:lse_pair, Inf, Inf) == Inf
    @test call(:lse_pair, Inf, 1.0) == Inf
    @test isnan(call(:lse_pair, NaN, 1.0))
    @test isnan(call(:lse_pair, 1.0, NaN))

    x = [0.3, -1.2, 2.5, 0.0]
    @test call(:lse_vector, x) ≈ naive(x) atol=1e-14
    @test call(:lse_row, x) ≈ naive(x) atol=1e-14
    @test call(:lse_array, x) ≈ naive(x) atol=1e-14
    @test call(:lse_array, [1, 2, 3]) ≈ naive([1.0, 2.0, 3.0]) atol=1e-14
    X = [0.3 -1.2 0.4; 2.5 0.0 -3.0]
    @test call(:lse_matrix, X) ≈ naive(X) atol=1e-14
    @test call(:lse_vector, fill(1000.0, 3)) ≈ 1000 + log(3) atol=1e-12
    @test call(:lse_vector, Float64[]) == -Inf
    @test call(:lse_vector, [-Inf, -Inf]) == -Inf
    @test call(:lse_vector, [Inf, 1.0]) == Inf
    y = [-0.4, 0.8, 2.5, -5.0]
    @test call(:lse_elementwise, x, y) ≈ [naive((x[i], y[i])) for i in eachindex(x)] atol=1e-14
    # Refused by the declared shared `vector[n]` dimension in both targets.
    @test_throws DimensionMismatch call(:lse_elementwise, x, y[1:3])
    rate, w = [0.0, 0.4, 1.1], 0.15
    @test call(:lse_loop, rate, w) ≈ log.((1 - w) .* exp.(-rate) .+ w) rtol=1e-12

    model = Core.eval(helpers, quote
        @slic (; x = $x, X = $X, rate = $rate, y = 1.7) begin
            theta ~ normal(0.0, 1.0)
            w = inv_logit(theta)
            mu = lse_pair(theta, 0.3) + lse_vector(x * theta) + lse_matrix(X * theta) +
                 sum(lse_elementwise(x, x * theta)) + sum(lse_loop(rate, w))
            y ~ normal(mu, 1.0)
        end
    end)
    code = stan_code(model)
    @test occursin("log_sum_exp(a, b)", code)
    @test occursin("log_sum_exp(x)", code)
    @test occursin("log_sum_exp(x, y)", code)
    @test stanc_check(code; warn_pedantic=false).ok

    # Compare the native Stan density and gradient against the Julia helper
    # chain. Taking density differences removes any normalization convention.
    problem = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(problem) == 1
    julia_mu(t) = call(:lse_pair, t, 0.3) + call(:lse_vector, x * t) + call(:lse_matrix, X * t) +
        sum(call(:lse_elementwise, x, x * t)) + sum(call(:lse_loop, rate, 1 / (1 + exp(-t))))
    julia_lp(t) = -0.5t^2 - 0.5(1.7 - julia_mu(t))^2
    t0, t1 = 0.0, 0.3
    lp0 = LogDensityProblems.logdensity(problem, [t0])
    lp1, grad1 = LogDensityProblems.logdensity_and_gradient(problem, [t1])
    @test lp1 - lp0 ≈ julia_lp(t1) - julia_lp(t0) atol=1e-9
    h = 1e-6
    @test grad1[1] ≈ (julia_lp(t1 + h) - julia_lp(t1 - h)) / (2h) atol=1e-6
end

@testsnippet JuliaCompatLogSumExpADFixtures begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        ad_lse_pair(a::real, b::real)::real = log_sum_exp(a, b)
        ad_lse_vector(x::vector[n])::real = log_sum_exp(x)
        ad_lse_elementwise(x::vector[n], y::vector[n])::vector[n] = log_sum_exp(x, y)
        ad_lse_loop(rate::vector[n], w::real)::vector[n] = begin
            rv::vector[n]
            for i in 1:n
                rv[i] = log_sum_exp(log1m(w) - rate[i], log(w))
            end
            rv
        end
    end
end

"""
Enzyme differentiates the Julia `log_sum_exp` methods with Stan Math's
gradients: logistic weights for two arguments (1/2 each at a tie) and the
softmax for a reduction.
"""
@testitem "slic: @juliacompat log_sum_exp is Enzyme differentiable" tags=[:slic, :ad] setup=[StanBlocksImports, EnzymeGradient, JuliaCompatLogSumExpADFixtures] begin
    sigmoid(z) = 1 / (1 + exp(-z))

    for (a, b) in ((0.4, -1.3), (-1.3, 0.4), (0.25, 0.25), (1000.0, 999.0))
        value, (da, db) = gradient(ad_lse_pair, a, b)
        @test value ≈ ad_lse_pair(a, b) atol=1e-12
        @test da ≈ sigmoid(a - b) atol=1e-12
        @test db ≈ sigmoid(b - a) atol=1e-12
    end

    x = [0.3, -1.2, 2.5, 0.0]
    value, (dx,) = gradient(ad_lse_vector, x)
    @test value ≈ ad_lse_vector(x) atol=1e-12
    @test dx ≈ exp.(x .- value) atol=1e-12
    @test sum(dx) ≈ 1 atol=1e-12
    # The maximum's own terms cancel, so a tied maximum still gives the softmax.
    tied = [2.0, 2.0, -1.0]
    tied_value, (dtied,) = gradient(ad_lse_vector, tied)
    @test dtied ≈ exp.(tied .- tied_value) atol=1e-12

    y = [-0.4, 0.8, 2.5, -5.0]
    elementwise_sum(x, y) = sum(ad_lse_elementwise(x, y))
    _, (dex, dey) = gradient(elementwise_sum, x, y)
    @test dex ≈ sigmoid.(x .- y) atol=1e-12
    @test dey ≈ sigmoid.(y .- x) atol=1e-12

    rate = [0.0, 0.4, 1.1]
    loop_sum(w) = sum(ad_lse_loop(rate, w))
    loop_value, (dw,) = gradient(loop_sum, 0.15)
    h = 1e-6
    @test loop_value ≈ loop_sum(0.15) atol=1e-12
    @test dw ≈ (loop_sum(0.15 + h) - loop_sum(0.15 - h)) / (2h) atol=1e-6
end

"""
An opted-in deterministic helper can call Stan's dot-product family in Julia:
`dot_product`, `dot_self`, and the `rows_`/`columns_` products and self
products. The same authored calls emit Stan. A row vector, whether a matrix
row or an adjoint `x'`, dots with a vector or another row vector. Regressions
for snags `called-a-stanblo-1cc2d09d` and `in-a-deffun-juli-2c77962a`.
"""
@testitem "slic: @juliacompat dot-product family" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports] begin
    helpers = Module(:JuliaCompatDotProducts)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            dp(x::vector[n], y::vector[n])::real = dot_product(x, y)
            ds(x::vector[n])::real = dot_self(x)
            rdp(x::matrix[m, n], y::matrix[m, n])::vector[m] = rows_dot_product(x, y)
            cdp(x::matrix[m, n], y::matrix[m, n])::row_vector[n] = columns_dot_product(x, y)
            rds(x::matrix[m, n])::vector[m] = rows_dot_self(x)
            cds(x::matrix[m, n])::row_vector[n] = columns_dot_self(x)
            # Independently sized arguments leave the size check to the builtin.
            dp_free(x::vector[n], y::vector[k])::real = dot_product(x, y)
            rdp_free(x::matrix[m, n], y::matrix[p, q])::vector[m] = rows_dot_product(x, y)
            cdp_free(x::matrix[m, n], y::matrix[p, q])::row_vector[n] = columns_dot_product(x, y)
            # A matrix row is a row vector. The untyped return feeds the
            # caller's arithmetic, so the Stan side needs the call's type.
            row_products(A::matrix[r, n], B::matrix[n, s]) = begin
                M = rep_matrix(0.0, r, s)
                for i in 1:r
                    for j in 1:s
                        M[i, j] = dot_product(A[i, :], B[:, j])
                    end
                end
                M
            end
            dp_rv(x::vector[n], y::vector[n]) = dot_product(x', y)
            dp_vr(x::vector[n], y::vector[n]) = dot_product(x, y')
            dp_rr(x::vector[n], y::vector[n]) = dot_product(x', y')
            ds_r(x::vector[n]) = dot_self(x')
            dp_free_r(x::vector[n], y::vector[k])::real = dot_product(x', y)
        end
    end)
    call(f, args...) = Base.invokelatest(getproperty(helpers, f), args...)

    x, y = [0.2, -0.5, 1.5], [1.0, 2.0, 3.0]
    X = [1.0 2.0 3.0; -1.0 0.5 2.0]
    Y = [0.5 0.0 -1.0; 2.0 1.0 1.0]
    @test call(:dp, x, y) ≈ 3.7 atol=1e-14
    @test call(:dp, [1, 2], [3, 4]) == 11
    @test call(:ds, x) ≈ 2.54 atol=1e-14
    @test call(:rdp, X, Y) ≈ [-2.5, 0.5] atol=1e-14
    @test call(:cdp, X, Y) ≈ [-1.5, 0.5, -1.0] atol=1e-14
    @test call(:rds, X) ≈ [14.0, 5.25] atol=1e-14
    @test call(:cds, X) ≈ [2.0, 4.25, 13.0] atol=1e-14
    @test call(:dp, Float64[], Float64[]) == 0.0
    @test call(:rdp, zeros(2, 0), zeros(2, 0)) == [0.0, 0.0]
    @test call(:cds, zeros(0, 2)) == [0.0, 0.0]
    # Refused by Stan Math's matching-size check, including a singleton
    # dimension that broadcasting would otherwise stretch.
    @test_throws DimensionMismatch call(:dp_free, x, y[1:2])
    @test_throws DimensionMismatch call(:rdp_free, X, Y[:, 1:2])
    @test_throws DimensionMismatch call(:rdp_free, X, Y[1:1, :])
    @test_throws DimensionMismatch call(:cdp_free, X, Y[1:1, :])
    @test_throws DimensionMismatch call(:cdp_free, X, Y[:, 1:1])
    @test call(:row_products, X, Y') ≈ X * Y' atol=1e-14
    for f in (:dp_rv, :dp_vr, :dp_rr)
        @test call(f, x, y) ≈ 3.7 atol=1e-14
    end
    @test call(:ds_r, x) ≈ 2.54 atol=1e-14
    @test_throws DimensionMismatch call(:dp_free_r, x, y[1:2])

    model = Core.eval(helpers, quote
        @slic (; x = $x, y = $y, X = $X, Y = $Y, obs = 1.3) begin
            theta ~ normal(0.0, 1.0)
            mu = dp(x, x * theta) + ds(x * theta) + sum(rdp(X * theta, Y)) +
                 sum(cdp(X, Y * theta)) + sum(rds(X * theta)) + sum(cds(Y * theta)) +
                 sum(row_products(X * theta, Y')) + dp_rv(x * theta, y) +
                 2 * dp_vr(x, y * theta) + 3 * dp_rr(x * theta, x) + ds_r(y * theta)
            obs ~ normal(mu, 10.0)
        end
    end)
    code = stan_code(model)
    for call_text in ("dot_product(x, y)", "dot_self(x)", "rows_dot_product(x, y)",
                      "columns_dot_product(x, y)", "rows_dot_self(x)", "columns_dot_self(x)",
                      "dot_product(A[i, :], B[:, j])", "dot_product((x'), y)",
                      "dot_product(x, (y'))", "dot_product((x'), (y'))", "dot_self((x'))")
        @test occursin(call_text, code)
    end
    @test stanc_check(code; warn_pedantic=false).ok

    # Compare the native Stan density and gradient against the Julia helper
    # chain. Taking density differences removes any normalization convention.
    problem = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(problem) == 1
    julia_mu(t) = call(:dp, x, x * t) + call(:ds, x * t) + sum(call(:rdp, X * t, Y)) +
        sum(call(:cdp, X, Y * t)) + sum(call(:rds, X * t)) + sum(call(:cds, Y * t)) +
        sum(call(:row_products, X * t, Y')) + call(:dp_rv, x * t, y) +
        2 * call(:dp_vr, x, y * t) + 3 * call(:dp_rr, x * t, x) + call(:ds_r, y * t)
    julia_lp(t) = -0.5t^2 - 0.5((1.3 - julia_mu(t)) / 10)^2
    t0, t1 = 0.0, 0.4
    lp0 = LogDensityProblems.logdensity(problem, [t0])
    lp1, grad1 = LogDensityProblems.logdensity_and_gradient(problem, [t1])
    @test lp1 - lp0 ≈ julia_lp(t1) - julia_lp(t0) atol=1e-9
    h = 1e-6
    @test grad1[1] ≈ (julia_lp(t1 + h) - julia_lp(t1 - h)) / (2h) atol=1e-6
end

@testsnippet JuliaCompatDotProductADFixtures begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        ad_dp(x::vector[n], y::vector[n])::real = dot_product(x, y)
        ad_ds(x::vector[n])::real = dot_self(x)
        ad_rdp(x::matrix[m, n], y::matrix[m, n])::vector[m] = rows_dot_product(x, y)
        ad_cdp(x::matrix[m, n], y::matrix[m, n])::row_vector[n] = columns_dot_product(x, y)
        ad_rds(x::matrix[m, n])::vector[m] = rows_dot_self(x)
        ad_cds(x::matrix[m, n])::row_vector[n] = columns_dot_self(x)
        ad_dp_rv(x::vector[n], y::vector[n])::real = dot_product(x', y)
        ad_ds_r(x::vector[n])::real = dot_self(x')
    end
end

"""
Enzyme differentiates the Julia dot-product methods, and each infers a
concrete result type.
"""
@testitem "slic: @juliacompat dot-product family is Enzyme differentiable" tags=[:slic, :ad] setup=[StanBlocksImports, EnzymeGradient, JuliaCompatDotProductADFixtures] begin

    x, y = [0.2, -0.5, 1.5], [1.0, 2.0, 3.0]
    X = [1.0 2.0 3.0; -1.0 0.5 2.0]
    Y = [0.5 0.0 -1.0; 2.0 1.0 1.0]
    w_rows, w_cols = [0.7, -1.1], [0.3, 1.2, -0.4]

    value, (dx, dy) = gradient(ad_dp, x, y)
    @test value ≈ ad_dp(x, y) atol=1e-12
    @test dx ≈ y atol=1e-12
    @test dy ≈ x atol=1e-12
    _, (dself,) = gradient(ad_ds, x)
    @test dself ≈ 2x atol=1e-12
    # A row vector `x'` reaches the shim as an adjoint.
    value, (dx, dy) = gradient(ad_dp_rv, x, y)
    @test value ≈ ad_dp_rv(x, y) atol=1e-12
    @test dx ≈ y atol=1e-12
    @test dy ≈ x atol=1e-12
    _, (dself,) = gradient(ad_ds_r, x)
    @test dself ≈ 2x atol=1e-12

    # Weighted sums give every output element a distinct cotangent.
    if ENZYME_DOGFOOD
        _, (dX, dY) = gradient((A, B) -> w_rows' * ad_rdp(A, B), X, Y)
        @test dX ≈ w_rows .* Y atol=1e-12
        @test dY ≈ w_rows .* X atol=1e-12
        _, (dX, dY) = gradient((A, B) -> w_cols' * ad_cdp(A, B), X, Y)
        @test dX ≈ w_cols' .* Y atol=1e-12
        @test dY ≈ w_cols' .* X atol=1e-12
        _, (dX,) = gradient(A -> w_rows' * ad_rds(A), X)
        @test dX ≈ 2w_rows .* X atol=1e-12
        _, (dX,) = gradient(A -> w_cols' * ad_cds(A), X)
        @test dX ≈ 2w_cols' .* X atol=1e-12
    else
        @test_broken gradient(A -> w_rows' * ad_rds(A), X)[2][1] ≈ 2w_rows .* X atol=1e-12
    end

    for f in (ad_dp, ad_dp_rv)
        @test Base.return_types(f, (Vector{Float64}, Vector{Float64})) == [Float64]
    end
    for f in (ad_ds, ad_ds_r)
        @test Base.return_types(f, (Vector{Float64},)) == [Float64]
    end
    for f in (ad_rdp, ad_cdp)
        @test Base.return_types(f, (Matrix{Float64}, Matrix{Float64})) == [Vector{Float64}]
    end
    for f in (ad_rds, ad_cds)
        @test Base.return_types(f, (Matrix{Float64},)) == [Vector{Float64}]
    end
end

"""
An opted-in deterministic helper can call Stan's gamma family in Julia:
`lgamma`, `tgamma`, `digamma` and `trigamma`, on a scalar and elementwise on a
vector, row vector, real array or matrix. The Julia values match Stan Math's,
including negative arguments where `Γ(x) < 0` and the poles at zero and the
negative integers. Regression for snag `juliacompat-lgam-9741765a`.
"""
@testitem "slic: @juliacompat gamma family" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports] begin
    helpers = Module(:JuliaCompatGamma)
    Core.eval(helpers, :(using StanBlocks))
    Core.eval(helpers, quote
        @deffun @juliacompat begin
            lg(x::real)::real = lgamma(x)
            tg(x::real)::real = tgamma(x)
            dg(x::real)::real = digamma(x)
            trg(x::real)::real = trigamma(x)
            lg_vector(x::vector[n])::vector[n] = lgamma(x)
            tg_vector(x::vector[n])::vector[n] = tgamma(x)
            dg_vector(x::vector[n])::vector[n] = digamma(x)
            trg_vector(x::vector[n])::vector[n] = trigamma(x)
            lg_row(x::row_vector[n])::row_vector[n] = lgamma(x)
            dg_array(x::real[n])::real[n] = digamma(x)
            trg_matrix(x::matrix[m, n])::matrix[m, n] = trigamma(x)
            gamma_log_density(t::real, rate::real, shape::real)::real =
                shape * log(rate) - lgamma(shape) + (shape - 1.0) * log(t) - rate * t
        end
    end)
    call(f, args...) = Base.invokelatest(getproperty(helpers, f), args...)

    @test call(:lg, 5.0) ≈ log(24) atol=1e-14
    @test call(:lg, 5) ≈ log(24) atol=1e-14
    @test call(:lg, 0.5) ≈ log(sqrt(pi)) atol=1e-14
    @test call(:tg, 5.0) ≈ 24 atol=1e-12
    @test call(:tg, 5) == 24
    @test call(:tg, 0.5) ≈ sqrt(pi) atol=1e-14
    @test call(:dg, 1.0) ≈ -Base.MathConstants.eulergamma atol=1e-14
    @test call(:trg, 1.0) ≈ pi^2 / 6 atol=1e-14
    @test call(:gamma_log_density, 1.5, 2.0, 3.0) ≈ log(2.0^3 / 2 * 1.5^2 * exp(-3.0)) atol=1e-14
    # Γ(-0.5) = -2√π: Stan's lgamma is log|Γ(x)|, finite where Γ(x) < 0.
    @test call(:lg, -0.5) ≈ log(2sqrt(pi)) atol=1e-14
    @test call(:tg, -0.5) ≈ -2sqrt(pi) atol=1e-14
    # The poles, where Stan Math's lgamma is +Inf, tgamma rejects, digamma is
    # NaN and trigamma is +Inf. Stan's `floor(x) == x` test counts -Inf too.
    for x in (0.0, -1.0, -3.0, 0, -2, -Inf)
        @test call(:lg, x) == Inf
        @test_throws DomainError call(:tg, x)
        @test isnan(call(:dg, x))
        @test call(:trg, x) == Inf
    end
    @test call(:lg, Inf) == Inf
    @test call(:tg, Inf) == Inf
    @test all(isnan, (call(:lg, NaN), call(:tg, NaN), call(:dg, NaN), call(:trg, NaN)))

    # Elementwise over every registered container shape.
    x = [0.3, 1.7, 4.2, 12.5, -0.5, -1.5, -2.5]
    X = [0.3 1.7 -0.5; 4.2 12.5 -2.5]
    @test call(:lg_vector, x) == map(v -> call(:lg, v), x)
    @test call(:tg_vector, x) == map(v -> call(:tg, v), x)
    @test call(:dg_vector, x) == map(v -> call(:dg, v), x)
    @test call(:trg_vector, x) == map(v -> call(:trg, v), x)
    @test call(:lg_row, x) == map(v -> call(:lg, v), x)
    @test call(:dg_array, x) == map(v -> call(:dg, v), x)
    @test call(:trg_matrix, X) == map(v -> call(:trg, v), X)
    @test call(:lg_vector, [2, 3]) ≈ [0.0, log(2)] atol=1e-15
    @test_throws DomainError call(:tg_vector, [1.5, 0.0])

    # Stan evaluates the same calls: in the model block through the helpers,
    # and directly in generated quantities, which `theta = 0` evaluates at the
    # data points exactly.
    poles = [0.0, -1.0, -3.0]
    z = [0.4, 1.1, 2.3]
    model = Core.eval(helpers, quote
        @slic (; x = $x, poles = $poles, z = $z, t = 1.5, obs = 1.3) begin
            theta ~ normal(0.0, 1.0)
            shape = 2.0 + exp(theta)
            mu = gamma_log_density(t, 2.0, shape) + lg(shape) + tg(shape) + dg(shape) +
                 sum(lg_vector(z * shape))
            obs ~ normal(mu, 10.0)
            lg_x = lgamma(x + theta)
            tg_x = tgamma(x + theta)
            dg_x = digamma(x + theta)
            trg_x = trigamma(x + theta)
            lg_poles = lgamma(poles + theta)
            dg_poles = digamma(poles + theta)
            trg_poles = trigamma(poles + theta)
        end
    end)
    code = stan_code(model)
    for call_text in ("lgamma(", "tgamma(", "digamma(", "trigamma(")
        @test occursin(call_text, code)
    end
    @test stanc_check(code; warn_pedantic=false).ok

    problem = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(problem) == 1
    draw = Dict(zip(
        BridgeStan.param_names(problem.model; include_tp=true, include_gq=true),
        BridgeStan.param_constrain(problem.model, [0.0]; include_tp=true, include_gq=true,
            rng=BridgeStan.StanRNG(problem.model, 1)),
    ))
    stan_values(stem, n) = [draw["$stem.$i"] for i in 1:n]
    # Equal non-finite values, else within `rtol`.
    agrees(a, b; rtol) = length(a) == length(b) &&
        all(isequal(u, v) || isapprox(u, v; rtol) for (u, v) in zip(a, b))
    @test agrees(stan_values("lg_x", length(x)), call(:lg_vector, x); rtol=1e-14)
    @test agrees(stan_values("tg_x", length(x)), call(:tg_vector, x); rtol=1e-14)
    # Boost's digamma differs by a few ulps, most where reflection cancels.
    @test agrees(stan_values("dg_x", length(x)), call(:dg_vector, x); rtol=1e-13)
    # Stan Math's trigamma is a truncated asymptotic series, off by up to
    # about 3e-9 relative; SpecialFunctions' is accurate to rounding.
    @test agrees(stan_values("trg_x", length(x)), call(:trg_vector, x); rtol=1e-8)
    @test agrees(stan_values("lg_poles", 3), call(:lg_vector, poles); rtol=0.0)
    @test agrees(stan_values("dg_poles", 3), call(:dg_vector, poles); rtol=0.0)
    @test agrees(stan_values("trg_poles", 3), call(:trg_vector, poles); rtol=0.0)

    # Compare the native Stan density and gradient against the Julia helper
    # chain. Taking density differences removes any normalization convention.
    # `trigamma` stays out of it: its values are compared above.
    julia_mu(th) = begin
        shape = 2.0 + exp(th)
        call(:gamma_log_density, 1.5, 2.0, shape) + call(:lg, shape) + call(:tg, shape) +
            call(:dg, shape) + sum(call(:lg_vector, z * shape))
    end
    julia_lp(th) = -0.5th^2 - 0.5((1.3 - julia_mu(th)) / 10)^2
    t0, t1 = 0.0, 0.4
    lp0 = LogDensityProblems.logdensity(problem, [t0])
    lp1, grad1 = LogDensityProblems.logdensity_and_gradient(problem, [t1])
    @test lp1 - lp0 ≈ julia_lp(t1) - julia_lp(t0) atol=1e-9
    h = 1e-6
    @test grad1[1] ≈ (julia_lp(t1 + h) - julia_lp(t1 - h)) / (2h) atol=1e-6
end

@testsnippet JuliaCompatGammaADFixtures begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        ad_lg(x::real)::real = lgamma(x)
        ad_tg(x::real)::real = tgamma(x)
        ad_dg(x::real)::real = digamma(x)
        ad_trg(x::real)::real = trigamma(x)
        ad_lg_vector(x::vector[n])::vector[n] = lgamma(x)
    end
end

"""
Enzyme differentiates the Julia gamma-family methods, each derivative being
the next member of the family, and each method infers a concrete result type.
`tgamma` on older versions of Enzyme, and `digamma` at negative half-integers,
are pinned broken until Enzyme can differentiate them.
"""
@testitem "slic: @juliacompat gamma family is Enzyme differentiable" tags=[:slic, :ad] setup=[StanBlocksImports, EnzymeGradient, JuliaCompatGammaADFixtures] begin
    h = 1e-6
    central(f, x) = (f(x + h) - f(x - h)) / (2h)

    # -0.5 lies where Γ(x) < 0, so lgamma differentiates log|Γ(x)|.
    for x in (0.7, 2.5, 9.0, -0.5)
        value, (d,) = gradient(ad_lg, x)
        @test value ≈ ad_lg(x) atol=1e-12
        @test d ≈ ad_dg(x) atol=1e-12
        # Registered Enzyme before 0.13.243 cannot compile the derivative of `gamma`: it needs a
        # C `digamma` that no library provides (Enzyme snag `gamma-derivative-e2043b60`).
        @test gradient(ad_tg, x)[2][1] ≈ ad_tg(x) * ad_dg(x) rtol=1e-12 broken=(!ENZYME_DOGFOOD && pkgversion(Enzyme) < v"0.13.243")
        value, (d,) = gradient(ad_dg, x)
        @test value ≈ ad_dg(x) atol=1e-12
        # Registered Enzyme's derivative of `digamma` is NaN at negative
        # half-integers (Enzyme snag `digamma-derivati-d3be2196`).
        @test d ≈ ad_trg(x) rtol=1e-12 broken=(x == -0.5 && !ENZYME_DOGFOOD)
        value, (d,) = gradient(ad_trg, x)
        @test value ≈ ad_trg(x) atol=1e-12
        @test d ≈ central(ad_trg, x) rtol=1e-6
    end

    x = [0.3, 1.7, 4.2, -0.5]
    value, (dx,) = gradient(v -> sum(ad_lg_vector(v)), x)
    @test value ≈ sum(ad_lg_vector(x)) atol=1e-12
    @test dx ≈ ad_dg.(x) atol=1e-12

    for f in (ad_lg, ad_tg, ad_dg, ad_trg)
        @test Base.return_types(f, (Float64,)) == [Float64]
    end
    @test Base.return_types(ad_lg_vector, (Vector{Float64},)) == [Vector{Float64}]
end

"""
Verify `slic: normal(loc,scale)` in an isolated test item.
"""
@testitem "slic: normal(loc,scale)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        scale ~ std_normal(;lower=0.)
        obs ~ normal(loc, scale)
    end)
end

@testitem "slic: required @deffun kwarg" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Required kwarg provided at the call site → transpiles.
    @test transpiles(kw_required_model)
    # Omitting a required kwarg (no default) errors at trace time — the SLIC
    # analogue of Julia's `UndefKeywordError`. The `@slic` form constructs
    # fine; the error surfaces when the model is traced (`stan_code`).
    @test_throws Exception stan_code(@slic (;n=3) begin
        x ~ std_normal(;n)
        s = kw_scale(x)
    end)
end

@testitem "slic: required + optional @deffun kwargs" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Required (`a`) + optional (`b`) kwargs coexist in one shim: both provided,
    # and the optional omitted (falls back to the registered default) both work.
    @test transpiles(kw_mixed_model)
    @test transpiles(kw_opt_default_model)
    # Omitting the *required* kwarg still errors even when the optional is given.
    @test_throws Exception stan_code(@slic (;n=3) begin
        x ~ std_normal(;n)
        s = kw_req_opt(x; b=1.0)
    end)
end

@testitem "slic: each @deffun kwarg is its own Stan argument" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    optional_code = stan_code(kw_single_optional_model)
    required_code = stan_code(kw_required_model)
    mixed_code = stan_code(kw_mixed_model)

    # A single kwarg, optional or required. Preserve the explicit call-site
    # value, and retain Julia keyword behavior for the `@juliacompat` surface.
    @test !occursin("tuple(real) kw", optional_code)
    @test !occursin("tuple(real) kw", required_code)
    @test occursin("kwcall_kw_prior_scale(0.2, sigma)", optional_code)
    @test kw_prior_scale(1.0; extra=0.2) == 1.2
    @test stanc_check(optional_code; warn_pedantic=false).ok
    @test stanc_check(required_code; warn_pedantic=false).ok

    # Multiple kwargs are separate Stan arguments too, in declaration order.
    @test occursin("kwcall2_kw_req_opt(1.5, 0.5, x)", mixed_code)
    @test !occursin("tuple(", mixed_code)
    @test stanc_check(mixed_code; warn_pedantic=false).ok
end

"""
Verify `slic: typed-LHS sampling requires LHS-RHS support agreement` in an isolated test item.

Regression for decision `0909w6i` ("the lhs is always right"): a typed-LHS
`name::T ~ dist(...)` must have `T` PRODUCIBLE by the distribution's support.
Two mismatches are unconditional and previously either crashed inside RNG
emission or silently overrode the annotation (`_check_lhs_rhs_support`,
`forward.jl`):
  1. ELEMENT KIND — a discrete (`_lpmf`) distribution cannot fill a continuous
     LHS, nor a continuous (`_lpdf`) one an integer LHS. The signal is the
     distribution head's lpxf family (`_probability_kind`), because the natural
     tracetype is `anything` for scalar-support distributions at forward time.
  2. CONTAINER support — a `vector`-valued support (`dirichlet`) cannot fill a
     SCALAR LHS.
Broadcast (`x::vector[n] ~ std_normal()`) and native-constrained containers
(`p::simplex[K] ~ dirichlet`) stay valid — the LHS drives the RHS path.
"""
@testitem "slic: typed-LHS sampling requires LHS-RHS support agreement" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    # --- NEGATIVE: element-kind + shape mismatches must error cleanly ---------
    # discrete dist (poisson) into a continuous vector LHS (was: internal crash)
    m_pois = @slic (; N = 3, lambda = 2.0) begin
        n::vector[N] ~ poisson(lambda)
        n
    end
    @test !transpiles(m_pois; re=false)
    @test occursin("produces integer (discrete) draws", errmsg(m_pois))

    # discrete dist (categorical_logit) into a continuous vector LHS (was: crash)
    m_cat = @slic (; N = 4, K = 3, logits = zeros(3)) begin
        y::vector[N] ~ categorical_logit(logits)
        y
    end
    @test !transpiles(m_cat; re=false)
    @test occursin("produces integer (discrete) draws", errmsg(m_cat))

    # continuous dist (normal) into an integer LHS (was: silent override to real)
    m_norm = @slic (; N = 3) begin
        z::int[N] ~ normal(0, 1)
        z
    end
    @test !transpiles(m_norm; re=false)
    @test occursin("produces continuous draws", errmsg(m_norm))

    # container support (dirichlet -> vector) into a scalar LHS (was: override)
    m_dir = @slic (;) begin
        p::real ~ dirichlet([1.0, 1.0, 1.0])
        p
    end
    @test !transpiles(m_dir; re=false)
    @test occursin("a scalar LHS cannot hold it", errmsg(m_dir))

    # --- POSITIVE: the LHS still drives valid broadcast / container paths -----
    # scalar-support distribution broadcasts over a container LHS
    @test transpiles(@slic (; n = 4) begin
        x::vector[n] ~ std_normal()
        x
    end)
    # container support into a matching native-constrained container LHS
    @test transpiles(@slic (; K = 3, alpha = ones(3)) begin
        p::simplex[K] ~ dirichlet(alpha)
        p
    end)
    # discrete dist into a matching integer LHS
    @test transpiles(@slic (; N = 3, lambda = 2.0) begin
        nn::int[N] ~ poisson(lambda)
        nn
    end)
    # constrained broadcast keeps working
    @test transpiles(@slic (; K = 3) begin
        tau::vector[K] ~ normal(0, 1; lower = 0)
        tau
    end)
end

"""
Regression for snag `deffun-numeric-c-016cfc57` (reported from BRM's Kalman
`@deffun`s): a bare module-level numeric `const` referenced in a model or
`@deffun` body is DELIBERATELY not resolved (user decision `3bbtrv` — only
built-in `Irrational`s do). The rejection must be loud AND actionable — name
the deliberate design and the supported named-constant idiom (a zero-arg
`@deffun`), rather than the opaque `Found X in <mod>, but is of type Float64!`
the reporter hit twice. The idiom itself must transpile.
"""
@testitem "slic: numeric const rejection is actionable; zero-arg @deffun idiom works" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    const NUMERIC_CONST = 1.8378770664093453

    # --- NEGATIVE: a Float64 const referenced directly in the @slic body ------
    m_slic = @slic (; y = [0.1, -0.2, 0.3]) begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu + NUMERIC_CONST, 1.0)
    end
    @test !transpiles(m_slic; re=false)
    msg_slic = errmsg(m_slic)
    @test occursin("3bbtrv", msg_slic)
    @test occursin("@deffun", msg_slic)          # points at the idiom
    @test occursin("1.8378770664093453", msg_slic)

    # --- NEGATIVE: the same const referenced inside a @deffun body ------------
    @deffun begin
        scale_with_const(base::real)::real = base + NUMERIC_CONST
    end
    m_deffun = @slic (; y = [0.1, -0.2, 0.3]) begin
        mu ~ normal(0.0, 1.0)
        s = scale_with_const(1.0)
        y ~ normal(mu, s)
    end
    @test !transpiles(m_deffun; re=false)
    @test occursin("3bbtrv", errmsg(m_deffun))

    # --- POSITIVE: the documented remedy — a zero-arg @deffun constant --------
    @deffun begin
        num_const()::real = 1.8378770664093453
        scale_with_fn(base::real)::real = base + num_const()
    end
    m_fn = @slic (; y = [0.1, -0.2, 0.3]) begin
        mu ~ normal(0.0, 1.0)
        s = scale_with_fn(1.0)
        y ~ normal(mu, s)
    end
    @test transpiles(m_fn)
    code = stan_code(m_fn)
    @test occursin("num_const", code)
    @test occursin("1.8378770664093453", code)   # baked in the emitted function
end

"""
A Join-less `autoprint` argument list that renders past the 100-char line
limit must emit the line unbroken — there is no join point to break at.

Snag `stanblocks-ragge-ca3c9b73`: a 1-dim `tokenof` sized by a long
`ragged_start`/`ragged_end` bounds expression (a joint-response BRM model
lowered through the StanBlocks backend) crashed emission with
`MethodError: no method matching -(::Nothing, ::Int64)`, because
`findfirst(_is_join, args)` returned `nothing` and the wrap path indexed
`args[1:idx-1]` unconditionally.
"""
@testitem "slic: autoprint emits a Join-less long line unbroken" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    function stan_render(value)
        io = IOBuffer()
        show(StanBlocks.StanIO(io), value)
        String(take!(io))
    end

    # The reported path (show.jl 1-dim tokenof): a single size expression
    # rendering past the line limit, with no Join in the argument list.
    longname = Symbol("brm_joint_y1__y2_observed_ends_" * "0123456789_abcdefghij"^4)
    @assert length(string(longname)) > 100
    size_expr = StanBlocks.StanExpr(longname, StanBlocks.StanType(StanBlocks.types.int))
    tok = StanBlocks.StanExpr(
        :sometoken,
        StanBlocks.StanType(StanBlocks.types.tokenof{StanBlocks.types.int}, (size_expr,)),
    )
    @test stan_render(tok) == string(longname)

    # The same fallback through autoprint directly.
    buf = IOBuffer()
    StanBlocks.autoprint(StanBlocks.StanIO(buf), "x"^150)
    @test String(take!(buf)) == "x"^150

    # Control: a Join-carrying long line still wraps at the join point.
    wrapbuf = IOBuffer()
    StanBlocks.autoprint(
        StanBlocks.StanIO(wrapbuf), "(", StanBlocks.Join(("x"^60, "y"^60), ", "), ")",
    )
    @test occursin("\n", String(take!(wrapbuf)))
end

"""
Verify `slic: plate result LHS must name the collected type` in an isolated test item.

Regression for decision `0909w6i` FULL CUTOVER: the per-cell plate annotation
(`b::vector[K] ~ plate(…)`, where the LHS names one CELL but binds the collected
`matrix[K,N]`) is now a hard error directing to the collected spelling or the
bare form (`_plate_resolve_cell_type`, `forward.jl`). The collected and bare
forms both still transpile.
"""
@testitem "slic: plate result LHS must name the collected type" tags=[:slic, :plate] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    # per-cell annotation (vector[k] cell, collected as matrix[k, n]) now errors,
    # with a hint naming the collected spelling to write instead.
    m_percell = @slic (; n = 5, k = 3) begin
        b::vector[k] ~ plate(; outer = (n,)) do g
            z::vector[k] ~ std_normal()
            z
        end
        b
    end
    @test !transpiles(m_percell; re=false)
    let e = errmsg(m_percell)
        @test occursin("must name the COLLECTED type", e)
        @test occursin("matrix[k, n]", e)          # copy-pasteable migration hint
    end

    # the collected spelling transpiles
    @test transpiles(@slic (; n = 5, k = 3) begin
        b::matrix[k, n] ~ plate(; outer = (n,)) do g
            z::vector[k] ~ std_normal()
            z
        end
        b
    end)

    # dropping the annotation (bare form) transpiles
    @test transpiles(@slic (; n = 5, k = 3) begin
        b ~ plate(; outer = (n,)) do g
            z::vector[k] ~ std_normal()
            z
        end
        b
    end)

    # a typed annotation on a MULTI-AXIS outer errors (no collected spelling) and
    # directs to the bare form.
    m_multi = @slic (; n = 3, m = 2, k = 3) begin
        b::vector[k] ~ plate(; outer = (n, m)) do g, h
            z::vector[k] ~ std_normal()
            z
        end
        b
    end
    @test !transpiles(m_multi; re=false)
    @test occursin("multi-axis", errmsg(m_multi))
end

"""
Verify `slic: simple` in an isolated test item.
"""
@testitem "slic: simple" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        obs ~ simple(loc)
    end)
end

"""
Verify `slic: vararg` in an isolated test item.
"""
@testitem "slic: vararg" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        obs ~ vararg(loc)
    end)
end

"""
Verify `slic: fof(simple)` in an isolated test item.
"""
@testitem "slic: fof(simple)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        obs ~ fof(simple, loc)
    end)
end

"""
Verify that probability-function tokens specialise an `@lpxf` HOF without
changing the outer density/pointwise/RNG suffix or the model-call base name.
"""
@testitem "slic: @lpxf HOF probability-function tokens" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    continuous = @slic (;obs=0.2) begin
        loc ~ std_normal()
        obs ~ generic_interval(
            normal_lpdf, normal_lcdf, normal_lccdf, normal_rng,
            -1., 1., loc, 1.,
        )
    end
    continuous_code = stan_code(continuous)
    continuous_base = "generic_interval_normal_lpdf_normal_lcdf_normal_lccdf_normal_rng"
    @test occursin("real $(continuous_base)_lpdf(", continuous_code)
    @test occursin("real $(continuous_base)_lpdfs(", continuous_code)
    @test occursin("real $(continuous_base)_rng(", continuous_code)
    @test occursin("obs ~ $(continuous_base)(-1.0, 1.0, loc, 1.0);", continuous_code)
    @test !occursin("generic_interval_normal_normal_lcdf", continuous_code)
    @test stanc_compiles(continuous)

    continuous_vector = @slic (;obs=[0.2, 0.3]) begin
        loc ~ std_normal()
        obs ~ generic_interval(
            normal_lpdf, normal_lcdf, normal_lccdf, normal_rng,
            -1., 1., loc, 1.,
        )
    end
    @test stanc_compiles(continuous_vector)

    discrete = @slic (;obs=2) begin
        log_rate ~ std_normal()
        obs ~ generic_passthrough(poisson_lpmf, poisson_lpmfs, poisson_rng, exp(log_rate))
    end
    discrete_code = stan_code(discrete)
    discrete_base = "generic_passthrough_poisson_lpmf_poisson_lpmfs_poisson_rng"
    @test occursin("real $(discrete_base)_lpmf(", discrete_code)
    @test occursin("real $(discrete_base)_lpmfs(", discrete_code)
    @test occursin("int $(discrete_base)_rng(", discrete_code)
    @test occursin("obs ~ $(discrete_base)(exp(log_rate));", discrete_code)
    @test stanc_compiles(discrete)
end

"""
Verify `slic: srs2(vararg)` in an isolated test item.
"""
@testitem "slic: srs2(vararg)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        obs ~ srs2(vararg, loc)
    end)
end

"""
Verify `slic: srs2(vararg, extra)` in an isolated test item.
"""
@testitem "slic: srs2(vararg, extra)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;obs=0.) begin
        loc ~ std_normal()
        obs ~ srs2(vararg, loc, (1, 2, 3))
    end)
end

"""
Verify `slic: stan_model re-data` in an isolated test item.
"""
@testitem "slic: stan_model re-data" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(stan_model(@slic (;obs=randn(5)) begin
        loc ~ std_normal()
        scale ~ std_normal(;lower=0.)
        obs ~ normal(loc, scale)
    end)(;obs=randn(10)))
end

"""
Verify `slic: @slic f(…)=… sub-model functions` in an isolated test item.
"""
@testitem "slic: @slic f(…)=… sub-model functions" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # positional 1-arg: `mu ~ linpred(x)` binds x into the sub-model's data.
    @test stanc_compiles(@slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        mu ~ linpred(x)
        y ~ normal(mu, 1)
    end)
    # positional 2-arg.
    @test stanc_compiles(@slic (; p=1.0, q=2.0, y=[1.0, 2.0]) begin
        w ~ affine(p, q)
        y ~ normal(w, 1)
    end)
    # typed-arg native dispatch: a `::real` arg and an `::int` arg select
    # DISTINCT methods of the SAME `dcase`, so BOTH priors must appear in the
    # emitted Stan — the load-bearing proof that @deffun-style dispatch resolved.
    disp = @slic (; sc=2.0, si=3, y=[1.0, 2.0]) begin
        a ~ dcase(sc)   # sc::real -> normal(0, 1) method
        b ~ dcase(si)   # si::int  -> normal(0, 5) method
        y ~ normal(a + b, 1)
    end
    @test transpiles(disp)
    disp_code = stan_code(disp)
    @test occursin("normal(0, 1)", disp_code)   # ::real method body
    @test occursin("normal(0, 5)", disp_code)   # ::int  method body
end

"""
Verify `issue9` in an isolated test item.
"""
@testitem "issue9" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;n=10) begin
        x ~ issue9(n)
    end)
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ issue9(n)
        y ~ vararg(x)
    end)
end

"""
Verify `issue10` in an isolated test item.
"""
@testitem "issue10" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;n=10) begin
        y ~ std_normal(;n)
        x = issue10a(y)
    end)
    @test stanc_compiles(@slic (;n=10) begin
        y ~ std_normal(;n)
        x = issue10b(y)
    end)
end

"""
Verify dead UDF signature dimensions are not emitted while required bindings remain.
"""
@testitem "slic: UDF signature dimension use analysis" tags=[:slic, :regression, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    model = @slic (;x=randn(3), y=randn(3)) begin
        dead = udf_dead_size(x)
        body_used = udf_body_size(x)
        return_used = udf_return_size(x)
        checked = udf_checked_size(x, y)
        p ~ normal(dead + body_used + sum(return_used) + checked, 1.0)
    end

    @test stanc_compiles(model)
    functions = stan_block(stan_code(model), "functions")
    @test occursin("udf_dead_size", functions)
    @test !occursin("int dead_n = dims(x)[1];", functions)
    @test occursin("int body_n = dims(x)[1];", functions)
    @test occursin("int return_n = dims(x)[1];", functions)
    @test occursin("int checked_n = dims(x)[1];", functions)
    @test occursin("if (dims(y)[1] != checked_n) reject", functions)
    # The equal-size rejection names WHERE the dim was inferred and lists every
    # site's runtime size (user request 2026-08-14).
    @test occursin("does not match `checked_n`", functions)
    @test occursin("inferred from `x` dim 1", functions)
    @test occursin("`checked_n` sizes: `x` dim 1 (= ", functions)
    @test occursin(", `y` dim 1 (= ", functions)
end

"""
Verify an `@lhs` observation dimension the UDF body never reads still resolves.
"""
@testitem "slic: @lhs base tracetype binds body-unused observation dimensions" tags=[:slic, :regression, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    # Snag `deffun-hidden-si-facb90e5`: `lhs_hidden_n` appears ONLY in the
    # observation's declared shape, never in the body, so the signature-dimension
    # liveness analysis hid it — and the `@lhs` base tracetype, which returns that
    # declared shape, then referenced an unbound name (`UndefVarError: n`) before
    # any Stan was emitted. Reported against `x::vector[m, n]`; the same shape
    # reaches `cholesky_factor_corr[m, n]`.
    vec_model = @slic (; y = [1.0]) begin
        z::vector[3, 2] ~ lhs_hidden_dim()
        y ~ normal(sum(z[1, :]), 1.0)
    end
    @test stanc_compiles(vec_model)
    vec_functions = stan_block(stan_code(vec_model), "functions")
    # The fix must NOT re-introduce the dead local the liveness analysis removed:
    # `lhs_m` is read by the body and bound, `lhs_hidden_n` is neither.
    @test occursin("int lhs_m = dims(x)[1];", vec_functions)
    @test !occursin("lhs_hidden_n", vec_functions)
    @test occursin("array[3] vector[2] z;", stan_block(stan_code(vec_model), "parameters"))

    chol_model = @slic (; y = [1.0]) begin
        L::cholesky_factor_corr[3, 2] ~ lhs_hidden_chol(2.0)
        y ~ normal(L[1, 1, 1], 1.0)
    end
    @test stanc_compiles(chol_model)
    chol_functions = stan_block(stan_code(chol_model), "functions")
    @test occursin("int lhs_chol_m = dims(L)[1];", chol_functions)
    @test !occursin("lhs_chol_hidden_n", chol_functions)
    @test occursin("array[3] cholesky_factor_corr[2] L;", stan_block(stan_code(chol_model), "parameters"))

    # Every signature dimension hidden: the emitted UDF binds none of them.
    all_hidden_model = @slic (; y = [1.0]) begin
        z::vector[3, 2] ~ lhs_all_hidden()
        y ~ normal(sum(z[1, :]), 1.0)
    end
    @test stanc_compiles(all_hidden_model)
    all_hidden_functions = stan_block(stan_code(all_hidden_model), "functions")
    @test occursin("lhs_all_hidden_lpdf", all_hidden_functions)
    @test !occursin("lhs_all_m", all_hidden_functions)
    @test !occursin("lhs_all_n", all_hidden_functions)
end

@testitem "slic: cholesky_factor scalar element access has a tracetype (D5)" tags=[:slic, :regression, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    # Defect D5: a single natively-constrained square matrix
    # (`cholesky_factor_corr` / `cholesky_factor_cov`, sized `<ct>[K]` — one size
    # dim, since `r_ndim(square_matrix) == 1`) had no getindex tracetype for scalar
    # element access, so `L[i, j]` degraded to `anything` and USING the element
    # threw "tracetype not defined" before any Stan was emitted. It is logically
    # K-by-K: `L[i, j]` must be a `real`, exactly as the plain `matrix[K, K]` control.
    # (The plate case `array[G] cholesky_factor_corr[K]` — indexed `L[g, i, j]` —
    # already worked via the `[m, n]` signature; this guards the single value.)
    corr_model = @slic (; y = 0.3) begin
        L::cholesky_factor_corr[3] ~ lkj_corr_cholesky(2.0)
        y ~ normal(L[2, 1], 1.0)
    end
    corr_code = stan_code(corr_model)
    @test occursin("cholesky_factor_corr[3] L;", stan_block(corr_code, "parameters"))
    @test stanc_compiles(corr_model)

    cov_model = @slic (; y = 0.3) begin
        L::cholesky_factor_cov[3] ~ flat()
        y ~ normal(L[2, 1], 1.0)
    end
    cov_code = stan_code(cov_model)
    @test occursin("cholesky_factor_cov[3] L;", stan_block(cov_code, "parameters"))
    @test stanc_compiles(cov_model)
end

"""
Verify `issue12` in an isolated test item.
"""
@testitem "issue12" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stan_code(Base.merge(sm12a, quote
        return x
    end)(; n=10)) == stan_code(sm12b(; n=10))
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ sm12a(;n)
        y ~ simple(x)
    end)
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ sm12b(;n)
        y ~ simple(x)
    end)
end

"""
Verify `issue15` in an isolated test item.
"""
@testitem "issue15" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stan_code(Base.merge(sm15a, quote
        xx = append_row(x, x)
        return xx
    end)(; n=10)) == stan_code(sm15b(; n=10))
    @test stanc_compiles(sm15a(;n=10))
    @test stanc_compiles(sm15b(;n=10))
end

"""
Verify `slic: chained + variable-bound Base.merge splice (crowdsource pattern)` in an isolated test item.
"""
@testitem "slic: chained + variable-bound Base.merge splice (crowdsource pattern)" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # single variable-bound splice: the `lambda` assignment is overridden to
    # rep_vector(0, n); the original rep_vector(1, n) must be gone. (Match the
    # assignment `lambda = …`, not a bare `rep_vector(0, n)` — the latter also
    # appears in the std_normal RNG helper body, which would be vacuous.)
    single = Base.merge(sm_splice_base, splice_t1)
    @test transpiles(single(; n=3))
    single_code = stan_code(single(; n=3))
    @test occursin("lambda = rep_vector(0, n)", single_code)    # override applied
    @test !occursin("lambda = rep_vector(1, n)", single_code)   # original gone
    @test occursin("delta = rep_vector(2, n)", single_code)     # untouched statement kept
    # chained: BOTH overrides applied — lambda→0 AND delta→1 — original delta gone.
    chained = Base.merge(Base.merge(sm_splice_base, splice_t1), splice_t2)
    @test transpiles(chained(; n=3))
    chained_code = stan_code(chained(; n=3))
    @test occursin("lambda = rep_vector(0, n)", chained_code)   # lambda→0
    @test occursin("delta = rep_vector(1, n)", chained_code)    # delta→1
    @test !occursin("delta = rep_vector(2, n)", chained_code)   # original delta gone
    # each Base.merge returns a NEW model — the base is unchanged by the merges.
    # (crowdsource.qmd consumes each merged model directly via `stan_code(posterior)`,
    # which is exactly what the transpiles/stan_code checks above exercise.)
    base_code = stan_code(sm_splice_base(; n=3))
    @test occursin("lambda = rep_vector(1, n)", base_code)
    @test occursin("delta = rep_vector(2, n)", base_code)
end

"""
`Base.merge(model, (; x=value))` fixes a model name rather than conditioning on
it: the matching sampling or assignment statement disappears, the concrete
value becomes data, and downstream statements continue to refer to `x`.
Statement splices and fixed bindings may be supplied together; fixed bindings
are final, so a same-name spliced statement cannot survive as a likelihood.
"""
@testitem "slic: Base.merge fixed-value bindings replace statements with data" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    base = @slic begin
        theta :: vector[2] ~ normal(0.0, 1.0)
        mu = 2.0 * theta
        y ~ normal(mu, 1.0)
    end

    fixed = Base.merge(base, (; theta=[0.25, -0.5]))(; y=[0.1, -0.2])
    fixed_code = stan_code(fixed)
    @test stanc_compiles(fixed)
    @test occursin("vector[theta_n] theta;", stan_block(fixed_code, "data"))
    @test !occursin("theta ~ normal", fixed_code)
    @test occursin("mu = (2.0 * theta)", fixed_code)
    @test StanBlocks.data(fixed)[:theta] == [0.25, -0.5]

    rebound = fixed(; theta=[1.0, 2.0])
    @test StanBlocks.data(rebound)[:theta] == [1.0, 2.0]
    @test stan_code(rebound) == fixed_code

    # A structural override and fixed bindings compose in one merge. Even when
    # the quote mentions the same name, the concrete fixed value is final.
    mixed = Base.merge(base, quote
        theta ~ std_normal()
        y ~ student_t(4.0, mu, 1.0)
    end, (; theta=[0.25, -0.5]))(; y=[0.1, -0.2])
    mixed_code = stan_code(mixed)
    @test stanc_compiles(mixed)
    @test !occursin("theta ~", mixed_code)
    @test occursin("y ~ student_t(4.0, mu, 1.0)", mixed_code)

    # Fixing a derived name replaces its assignment by the data binding too.
    assigned_base = @slic begin
        theta = 2.0 * seed
        y ~ normal(theta, 1.0)
    end
    fixed_assignment = Base.merge(assigned_base, (; theta=0.75))(; y=0.1)
    assigned_code = stan_code(fixed_assignment)
    @test stanc_compiles(fixed_assignment)
    @test !occursin("theta = (2.0 * seed)", assigned_code)
    @test occursin("real theta;", stan_block(assigned_code, "data"))

    # Every merge is functional: the base still declares and samples theta.
    base_code = stan_code(base(; y=[0.1, -0.2]))
    @test occursin("theta ~ normal(0.0, 1.0)", base_code)
end

"""
`Base.merge(base, other::SlicModel)` composes two WHOLE models: `other`'s body
statements splice in (same-LHS override + append, exactly like a spliced
statement AST), and `other`'s bound data merges into the result. Unlike a fixed
NamedTuple binding, a merged model's data names KEEP their likelihood statements
— they are observations, not parameters pinned to a value.
"""
@testitem "slic: Base.merge composes two whole sb models" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    m1 = @slic (; y1 = [0.1, 0.2, -0.1]) begin
        mu ~ normal(0.0, 1.0)
        y1 ~ normal(mu, 1.0)
    end
    m2 = @slic (; y2 = [0.3, -0.4]) begin
        sigma ~ normal(0.0, 1.0; lower = 0.0)
        y2 ~ normal(0.0, sigma)
    end

    merged = Base.merge(m1, m2)
    merged_code = stan_code(merged)
    @test stanc_compiles(merged)
    # Both models' parameters and data survive the merge…
    params = stan_block(merged_code, "parameters")
    @test occursin("real mu;", params)
    @test occursin("real<lower=0.0> sigma;", params)
    dat = stan_block(merged_code, "data")
    @test occursin("vector[y1_n] y1;", dat)
    @test occursin("vector[y2_n] y2;", dat)
    # …and BOTH likelihoods are kept (a merged model's data is not `fixed`).
    @test occursin("y1 ~ normal(mu, 1.0)", merged_code)
    @test occursin("y2 ~ normal(0.0, sigma)", merged_code)
    # Both models' bound data lands in the merged model's data.
    @test StanBlocks.data(merged)[:y1] == [0.1, 0.2, -0.1]
    @test StanBlocks.data(merged)[:y2] == [0.3, -0.4]

    # The overlay wins on a same-LHS collision, exactly like a spliced statement.
    m2b = @slic (; y2 = [0.3, -0.4]) begin
        mu    ~ normal(5.0, 0.1)
        sigma ~ normal(0.0, 1.0; lower = 0.0)
        y2    ~ normal(mu, sigma)
    end
    overridden = Base.merge(m1, m2b)
    overridden_code = stan_code(overridden)
    @test stanc_compiles(overridden)
    @test occursin("mu ~ normal(5.0, 0.1)", overridden_code)
    @test !occursin("mu ~ normal(0.0, 1.0)", overridden_code)

    # A model overlay composes with a statement overlay in one call; later wins.
    mixed = Base.merge(m1, m2, :(mu ~ normal(1.0, 0.5)))
    mixed_code = stan_code(mixed)
    @test stanc_compiles(mixed)
    @test occursin("mu ~ normal(1.0, 0.5)", mixed_code)
    @test occursin("y2 ~ normal(0.0, sigma)", mixed_code)

    # Every merge is functional: the inputs are unmutated.
    @test occursin("mu ~ normal(0.0, 1.0)", stan_code(m1))
    @test !occursin("sigma", stan_code(m1))
end

"""
A sub-model spliced into a generated body as a VALUE must behave exactly like a
Symbol naming the same sub-model. This is the only way to embed a `Base.merge`
result from an emitting package: the merged model exists only as a value at
emission time and has no name. Head resolution used to route such a head into
the EAGER `forward!(::SlicModel)` tracer, which traced the sub-model body before
any kwarg had bound its data inputs, so every data reference died with
`Could not find <name> in model, builtin, … or Main!`.
Snag `slicmodel-value-8e7afcdb`, reported by BayesianRegressionModels.
"""
@testitem "slic: a SlicModel VALUE in call position embeds like a named sub-model" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    X_val = reshape(collect(1.0:6.0), 3, 2)
    y_val = [0.1, 0.2, 0.3]

    prior_base = @slic begin
        n_covariates = dims(X)[2]
        beta_pop ~ std_normal(; n=n_covariates)
        return X * beta_pop
    end
    merged = Base.merge(prior_base, :(beta_pop ~ normal(0.5, 2.0; n=n_covariates)))

    outer(callee) = StanBlocks.SlicModel(
        Expr(:block, :(mu ~ $callee(; X = Xdat)), :(y ~ normal(mu, 1.0))),
        Dict{Symbol,Any}(:Xdat => X_val, :y => y_val),
        @__MODULE__,
    )
    # The control names the SAME merged model through a module-level binding.
    global VALUE_SPLICE_CONTROL = merged
    control = stan_code(outer(:VALUE_SPLICE_CONTROL))
    spliced = stan_code(outer(merged))

    @test spliced == control
    @test occursin("mu_beta_pop ~ normal(0.5, 2.0);", spliced)
    # The kwarg really bound the sub-model's data input (`X` -> the outer `Xdat`).
    @test occursin("mu = (Xdat * mu_beta_pop)", spliced)

    # A named sub-model FUNCTION spliced as a value takes the same head path.
    @slic value_splice_shift(s::real) = begin
        z ~ normal(0.0, s)
        return z
    end
    fn = value_splice_shift
    fn_model = StanBlocks.SlicModel(
        Expr(:block, :(w ~ $fn(2.0)), :(yy ~ normal(w, 1.0))),
        Dict{Symbol,Any}(:yy => 0.5),
        @__MODULE__,
    )
    @test transpiles(fn_model)
end

"""
A Julia docstring before a named sub-model, `"doc" @slic f(args…) = body`,
documents that method of `f`, as a docstring documents a function method: it is
filed under the method's positional signature, so typed overloads keep their own
docstrings. It used to abort the load with `cannot document the following
expression: (StanBlocks.slic_eval)(…)`, because the definition evaluates through
a `slic_eval` call that Julia's `@doc` cannot attach to. A leading string INSIDE
the body stays the model's `// …` Stan comment.
Snag `put-a-docstring-fc7e83ed`, reported by a downstream module.
"""
@testitem "slic: a docstring documents a named sub-model method" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    Docs = Base.Docs
    workspace = Module(gensym(:SubmodelDocs))
    Core.eval(workspace, :(using StanBlocks))
    include_string(workspace, """
    \"\"\"Shifted standard-normal effect.\"\"\"
    @slic doc_shift(k, j) = begin
        z ~ normal(0, 1)
        return z + k
    end
    \"\"\"Real-argument method.\"\"\"
    @slic doc_case(s::real) = begin z ~ normal(0, 1); return z + s end
    @doc "Int-argument method." StanBlocks.@slic doc_case(s::int) = begin
        z ~ normal(0, 5)
        return z + s
    end
    @slic doc_plain(s) = begin z ~ normal(0, 1); return z + s end
    \"\"\"Julia documentation.\"\"\"
    @slic doc_both(s) = begin
        "Stan comment."
        z ~ normal(0, 1)
        return z + s
    end
    const doc_parent = @slic (; x = 0.5, i = 2, y = [1.0, 2.0]) begin
        mu ~ doc_shift(x, 1)
        a ~ doc_case(x)
        b ~ doc_case(i)
        c ~ doc_plain(x)
        y ~ normal(mu + a + b + c, 1)
    end
    """, "submodel-docs")
    text(name, sig) = only(Docs.docstr(Docs.Binding(workspace, name), sig).text)
    docs = Docs.meta(workspace)

    @test text(:doc_shift, Tuple{Any,Any}) == "Shifted standard-normal effect."
    @test !haskey(docs[Docs.Binding(workspace, :doc_shift)].docs, Union{})
    # Each typed overload keeps its own docstring, keyed on its signature.
    case_sigs = docs[Docs.Binding(workspace, :doc_case)].order
    @test length(case_sigs) == 2
    @test [text(:doc_case, sig) for sig in case_sigs] == ["Real-argument method.", "Int-argument method."]
    # An undocumented definition files nothing, and no placeholder entry remains.
    @test !haskey(docs, Docs.Binding(workspace, :doc_plain))
    @test !haskey(docs, Docs.Binding(StanBlocks, :_SLIC_DOC_SLOT))
    # The Julia docstring is not the Stan comment; the body string is.
    @test text(:doc_both, Tuple{Any}) == "Julia documentation."
    both_code = stan_code(Base.invokelatest(workspace.doc_both, 0.5))
    @test startswith(both_code, "// Stan comment.\n")
    @test !occursin("Julia documentation", both_code)

    # Documented sub-models embed and dispatch as before.
    code = stan_code(workspace.doc_parent)
    @test occursin("a_z ~ normal(0, 1);", code)
    @test occursin("b_z ~ normal(0, 5);", code)
end

"""
`compile_slic_bundle` owns the fresh-module / ordered-`@deffun` / ordered-`@slic`
integration that interactive authoring consumers otherwise have to reproduce
with synthetic macrocalls and `Core.eval`. It traces once, then returns the
ordinary model, descriptor, and source surfaces used for a single anonymous
model.
Snag `first-class-slic-d83cfbea`, reported by SlicTranspiler.
Snag `compile-slic-bun-83d3bfe1`, reported by SlicTranspiler.
"""
@testitem "slic: compile a trusted bundle of named submodels and a parent" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    udf_definitions = [
        "bundle-offset" => :(bundle_offset(x::real)::real = begin
            x + 0.25
        end),
        "bundle-shift" => :(bundle_shift(x::real)::real = begin
            bundle_offset(x)
        end),
    ]
    definitions = [
        :(bundle_latent(scale) = begin
            z ~ normal(bundle_shift(0.0), scale)
            return z
        end),
        :(bundle_shifted(scale, offset) = begin
            z ~ bundle_latent(scale)
            return z + offset
        end),
    ]
    body = quote
        mu ~ bundle_shifted(1.0, 0.5)
        y ~ normal(mu, 1.0)
    end

    result = compile_slic_bundle((; y=[0.1, -0.2, 0.4]), definitions, body;
        udf_definitions, name=:bundle_parent)

    @test result.model isa StanBlocks.StanModel
    @test result.descriptor isa StanBlocks.ModelDescriptor
    @test result.descriptor.name == :bundle_parent
    @test result.code == stan_code(result.model)
    @test occursin("real bundle_offset(real x)", result.code)
    @test occursin("real bundle_shift(real x)", result.code)
    @test occursin("mu_z_z ~ normal(bundle_shift(0.0), 1.0);", result.code)
    @test occursin("y ~ normal(mu, 1.0);", result.code)
    @test StanBlocks.required_inputs(result.descriptor) == (:y,)
    @test stanc_compiles(result.model)

    # CONTROL: this is the consumer-owned integration the bundle API replaces.
    # Installing the same parsed parts manually must produce byte-identical Stan.
    control_udf = :(bundle_control_shift(x::real)::real = begin
        x + 0.25
    end)
    control_body = quote
        mu ~ normal(bundle_control_shift(0.0), 1.0)
        y ~ normal(mu, 1.0)
    end
    control_data = (; y=[0.1, -0.2, 0.4])
    workspace = Module(gensym(:SlicBundleControl))
    Core.eval(workspace, Expr(
        :macrocall, GlobalRef(StanBlocks, Symbol("@deffun")),
        LineNumberNode(0, Symbol("bundle-control-udf")), control_udf,
    ))
    manual_slic = Core.eval(workspace, Expr(
        :macrocall, GlobalRef(StanBlocks, Symbol("@slic")),
        LineNumberNode(0, :slic_bundle), QuoteNode(control_data), control_body,
    ))
    manual_code = stan_code(manual_slic)
    api_code = compile_slic_bundle(control_data, Expr[], control_body;
        udf_definitions=["bundle-control-udf" => control_udf]).code
    @test api_code == manual_code

    # Each trusted workspace part carries its own editor identity through the
    # ordinary structured-diagnostic path.
    bad_udf = "bundle-udf" => :(bundle_bad(x::real)::real = begin
        definitely_missing_bundle_udf(x)
    end)
    udf_err = try
        compile_slic_bundle((; y=0.1), Expr[], "bundle-parent" => quote
            mu = bundle_bad(0.0)
            y ~ normal(mu, 1.0)
        end; udf_definitions=[bad_udf])
        nothing
    catch e
        e
    end
    @test diagnostic(udf_err).source_part == "bundle-udf"

    definition_err = try
        compile_slic_bundle((; y=0.1), ["bundle-definition" => :(bundle_bad_model() = begin
            z ~ definitely_missing_bundle_distribution(0.0)
            return z
        end)], "bundle-parent" => quote
            mu ~ bundle_bad_model()
            y ~ normal(mu, 1.0)
        end)
        nothing
    catch e
        e
    end
    @test diagnostic(definition_err).source_part == "bundle-definition"

    parent_err = try
        compile_slic_bundle((; y=0.1), Expr[], "bundle-parent" => quote
            y ~ definitely_missing_bundle_parent(0.0)
        end)
        nothing
    catch e
        e
    end
    @test diagnostic(parent_err).source_part == "bundle-parent"

    # Validate the whole definition list before mutating a workspace.
    bad = Any[first(definitions), :(not_a_definition)]
    err = try
        compile_slic_bundle((; y=0.0), bad, :(y ~ normal(0, 1)))
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("definition 2 must be a named SLIC definition", sprint(showerror, err))
    @test_throws ErrorException compile_slic_bundle(
        (; y=0.0), definitions, body; udf_definitions=[:not_an_expression])
    @test_throws ErrorException compile_slic_bundle(
        (; y=0.0), [42 => first(definitions)], body)
    @test_throws ErrorException compile_slic_bundle((; y=0.0), definitions, :not_an_expr)
end

"""
Bundle UDFs resolve the same public transpile-time helpers as ordinary
`@deffun` authoring without relying on exports that happen to be bound in
`Main`. The public `return_type_of` spelling must produce the same Stan as the
direct `typeof` spelling for this scalar-element copy and remain stanc-valid.
Snag `compile-slic-bun-b7eb93b5`, reported by SlicTranspiler.
"""
@testitem "slic: bundle UDFs resolve public transpile-time helpers" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    data = (; x=[0.1, -0.2], y=[0.0, 0.1])
    body = quote
        mu = bundle_copy_vec(x)
        y ~ normal(mu, 1.0)
    end
    element_type_udf = "bundle-element-type" =>
        :(bundle_element_type(x::real)::real = x)
    copy_udf = "bundle-copy-vec" => :(bundle_copy_vec(x::vector[n]) = begin
        out::return_type_of(bundle_element_type, x[1])[n]
        for i in 1:n
            out[i] = x[i]
        end
        out
    end)
    workaround_udf = "bundle-copy-vec-workaround" =>
        :(bundle_copy_vec(x::vector[n]) = begin
            out::typeof(x[1])[n]
            for i in 1:n
                out[i] = x[i]
            end
            out
        end)

    result = compile_slic_bundle(data, Expr[], body;
        udf_definitions=[element_type_udf, copy_udf])
    workaround = compile_slic_bundle(data, Expr[], body;
        udf_definitions=[element_type_udf, workaround_udf])

    @test result.code == workaround.code
    @test occursin("vector[n] out;", result.code)
    @test stanc_compiles(result.model)
end

"""
`compile_slic_bundle` accepts anonymous sub-model bodies and values as explicit
workspace dependencies. The parent names each dependency structurally; callers
do not need to evaluate `@slic` themselves or rewrite an anonymous model as a
named method. Source and value inputs retain ordinary free-name kwarg binding
and hygienic namespaces.
Snag `compile-slic-bun-08d0bcdc`, reported by SlicTranspiler.
"""
@testitem "slic: compile anonymous submodel dependencies in a trusted bundle" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    data = (; y=0.2)
    body = quote
        left ~ local_prior(; mu=0.0, scale=1.0)
        right ~ local_prior(; mu=1.0, scale=2.0)
        y ~ normal(left + right, 1.0)
    end

    # Before the dependency channel, the parent symbol is intentionally absent
    # from the owned workspace and cannot resolve a caller-local value.
    missing = try
        compile_slic_bundle(data, Expr[], body)
        nothing
    catch e
        e
    end
    @test missing isa StanBlocksError
    @test occursin("Could not find local_prior", sprint(showerror, missing))

    source_dependency = "bundle-local-prior" => (:local_prior => quote
        beta ~ normal(mu, scale)
        return beta
    end)
    source_result = compile_slic_bundle(data, Expr[], body;
        anonymous_submodels=[source_dependency], name=:anonymous_bundle)
    @test source_result.descriptor.name == :anonymous_bundle
    @test occursin("left_beta ~ normal(0.0, 1.0);", source_result.code)
    @test occursin("right_beta ~ normal(1.0, 2.0);", source_result.code)
    @test StanBlocks.required_inputs(source_result.descriptor) == (:y,)
    @test stanc_compiles(source_result.model)

    # CONTROL: direct value interpolation was the semantics-preserving
    # workaround. Source and value dependencies must emit the identical model.
    local_prior_value = @slic begin
        beta ~ normal(mu, scale)
        return beta
    end
    control_body = quote
        left ~ $local_prior_value(; mu=0.0, scale=1.0)
        right ~ $local_prior_value(; mu=1.0, scale=2.0)
        y ~ normal(left + right, 1.0)
    end
    control_code = compile_slic_bundle(data, Expr[], control_body).code
    value_code = compile_slic_bundle(data, Expr[], body;
        anonymous_submodels=[:local_prior => local_prior_value]).code
    @test source_result.code == control_code == value_code

    # A body source is evaluated after the bundle UDFs and captures the owned
    # workspace as its defining module.
    udf_code = compile_slic_bundle(data, Expr[], body;
        udf_definitions=[:(bundle_prior_location(x::real)::real = begin x + 0.25 end)],
        anonymous_submodels=[:local_prior => quote
            beta ~ normal(bundle_prior_location(mu), scale)
            return beta
        end]).code
    @test occursin("left_beta ~ normal(bundle_prior_location(0.0), 1.0);", udf_code)

    bad_body = "anonymous-prior-part" => (:bad_prior => quote
        z ~ definitely_missing_anonymous_distribution(0.0)
        return z
    end)
    bad_err = try
        compile_slic_bundle((; y=0.0), Expr[], quote
            mu ~ bad_prior()
            y ~ normal(mu, 1.0)
        end; anonymous_submodels=[bad_body])
        nothing
    catch e
        e
    end
    @test diagnostic(bad_err).source_part == "anonymous-prior-part"

    bad_value = @slic begin
        z ~ definitely_missing_anonymous_value_distribution(0.0)
        return z
    end
    bad_value_err = try
        compile_slic_bundle((; y=0.0), Expr[], quote
            mu ~ bad_prior_value()
            y ~ normal(mu, 1.0)
        end; anonymous_submodels=[
            "anonymous-value-part" => (:bad_prior_value => bad_value),
        ])
        nothing
    catch e
        e
    end
    @test diagnostic(bad_value_err).source_part == "anonymous-value-part"

    @test_throws ErrorException compile_slic_bundle(
        data, Expr[], body; anonymous_submodels=[:local_prior => 42])
    @test_throws ErrorException compile_slic_bundle(
        data, Expr[], body; anonymous_submodels=["part" => ("not-a-symbol" => quote end)])
    @test_throws ErrorException compile_slic_bundle(
        data, Expr[], body; anonymous_submodels=[
            :local_prior => local_prior_value,
            :local_prior => local_prior_value,
        ])
    @test_throws ErrorException compile_slic_bundle(
        data, [:(local_prior() = begin z ~ normal(0, 1); return z end)], body;
        anonymous_submodels=[:local_prior => local_prior_value])
end

"""
`compile_slic_bundle` preserves inline `@deffun` distribution annotations in
its fresh module. A local density used through `~` needs the same explicit
`@lhs @lpxf` registration and pointwise/predictive companions as a direct
`@slic` model; the bundle must emit all three UDFs and stanc-valid generated
quantities. Snag `compile-slic-bun-4bc9aa10`, reported by SlicTranspiler.
"""
@testitem "slic: compile a local distribution triad in a trusted bundle" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    udf_definitions = ["bundle-garch" => :(@stanonly begin
        @lhs @lpxf bundle_garch_lpdf(
            y::vector[T], mu::real, alpha0::real, alpha1::real, beta1::real,
        )::real = begin
            sigma2 = alpha0
            rv = 0.0
            for t in 1:T
                rv += normal_lpdf(y[t], mu, sqrt(sigma2))
                sigma2 = alpha0 + alpha1 * square(y[t] - mu) + beta1 * sigma2
            end
            return rv
        end

        bundle_garch_lpdfs(
            y::vector[T], mu::real, alpha0::real, alpha1::real, beta1::real,
        )::vector[T] = begin
            sigma2 = alpha0
            rv::vector[T]
            for t in 1:T
                rv[t] = normal_lpdf(y[t], mu, sqrt(sigma2))
                sigma2 = alpha0 + alpha1 * square(y[t] - mu) + beta1 * sigma2
            end
            return rv
        end

        bundle_garch_rng(
            vector[T], mu::real, alpha0::real, alpha1::real, beta1::real,
        )::vector[T] = begin
            sigma2 = alpha0
            rv::vector[T]
            for t in 1:T
                rv[t] = normal_rng(mu, sqrt(sigma2))
                sigma2 = alpha0 + alpha1 * square(rv[t] - mu) + beta1 * sigma2
            end
            return rv
        end
    end)]
    body = quote
        mu ~ std_normal()
        alpha0 ~ std_normal(; lower=0.0)
        alpha1 ~ uniform(0.0, 1.0)
        beta1 ~ uniform(0.0, 1.0)
        y ~ bundle_garch(mu, alpha0, alpha1, beta1)
    end

    result = compile_slic_bundle((; y=randn(8)), Expr[], body;
        udf_definitions, name=:bundle_garch_parent)

    @test occursin("real bundle_garch_lpdf(", result.code)
    @test occursin("vector bundle_garch_lpdfs(", result.code)
    @test occursin("vector bundle_garch_vector_rng(", result.code)
    @test occursin("y ~ bundle_garch(mu, alpha0, alpha1, beta1);", result.code)
    @test occursin("y_likelihood = bundle_garch_lpdfs(", result.code)
    @test occursin("y_gen = bundle_garch_vector_rng(", result.code)
    @test stanc_check(result.code; warn_pedantic=false).ok
end

"""
`compile_slic_bundle` accepts validated, macro-free metadata for trusted UDF
annotations and assertions, then lowers it to the existing `@deffun` forms.
The structured form must emit byte-identical Stan to the macro-bearing
workaround while preserving inline, runtime-assertion, and local-distribution
registration semantics. Snag `compile-slic-bun-0d501bc1`, reported by
SlicTranspiler.
"""
@testitem "slic: compile macro-free UDF marker metadata" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    inline_definition = :(bundle_safe_scale(x::real)::real = begin
        sqrt(square(x) + 0.01)
    end)
    lpdfs_definition = :(bundle_safe_lpdfs(
        y::vector[T], mu::real, sigma::real,
    )::vector[T] = begin
        rv::vector[T]
        for t in 1:T
            rv[t] = normal_lpdf(y[t], mu, sigma)
        end
        return rv
    end)
    rng_definition = :(bundle_safe_rng(
        vector[T], mu::real, sigma::real,
    )::vector[T] = begin
        rv::vector[T]
        for t in 1:T
            rv[t] = normal_rng(mu, sigma)
        end
        return rv
    end)
    lpdf_definition = :(bundle_safe_lpdf(
        y::vector[T], mu::real, sigma::real,
    )::real = begin
        return normal_lpdf(y, mu, sigma)
    end)
    assertion_macrocall = Expr(
        :macrocall,
        GlobalRef(StanBlocks, Symbol("@stan_assert")),
        LineNumberNode(0, Symbol("bundle-lpdf")),
        :(sigma > 0),
        "bundle_safe_lpdf: sigma must be positive",
    )
    default_assertion_macrocall = Expr(
        :macrocall,
        GlobalRef(StanBlocks, Symbol("@stan_assert")),
        LineNumberNode(0, Symbol("bundle-lpdf")),
        :(sigma < 100),
    )
    macro_udfs = [
        "bundle-inline" => :(@stanonly @inline $inline_definition),
        "bundle-lpdfs" => :(@stanonly $lpdfs_definition),
        "bundle-rng" => :(@stanonly $rng_definition),
        "bundle-lpdf" => :(@stanonly @lhs @lpxf bundle_safe_lpdf(
            y::vector[T], mu::real, sigma::real,
        )::real = begin
            $assertion_macrocall
            $default_assertion_macrocall
            return normal_lpdf(y, mu, sigma)
        end),
    ]
    metadata_udfs = [
        "bundle-inline" => (;
            definition=inline_definition,
            markers=(:stanonly, :inline),
        ),
        "bundle-lpdfs" => (;
            definition=lpdfs_definition,
            markers=:stanonly,
        ),
        "bundle-rng" => (;
            definition=rng_definition,
            markers=:stanonly,
        ),
        "bundle-lpdf" => (;
            definition=lpdf_definition,
            markers=(:stanonly, :lhs, :lpxf),
            assertions=((;
                condition=:(sigma > 0),
                message="bundle_safe_lpdf: sigma must be positive",
            ), (; condition=:(sigma < 100))),
        ),
    ]
    body = quote
        mu ~ std_normal()
        sigma ~ std_normal(; lower=0.0)
        y ~ bundle_safe(mu, bundle_safe_scale(sigma))
    end
    data = (; y=randn(6))

    workaround = compile_slic_bundle(data, Expr[], body;
        udf_definitions=macro_udfs, name=:bundle_macro_markers)
    structured = compile_slic_bundle(data, Expr[], body;
        udf_definitions=metadata_udfs, name=:bundle_metadata_markers)

    @test structured.code == workaround.code
    @test occursin("bundle_safe_lpdf: sigma must be positive", structured.code)
    @test occursin("assertion failed: sigma < 100", structured.code)
    @test !occursin("bundle_safe_scale(", structured.code)
    @test occursin("y ~ bundle_safe(mu,", structured.code)
    @test occursin("y_likelihood = bundle_safe_lpdfs(", structured.code)
    @test occursin("y_gen = bundle_safe_vector_rng(", structured.code)
    @test stanc_check(structured.code; warn_pedantic=false).ok

    metadata_error(spec) = try
        compile_slic_bundle(data, Expr[], body; udf_definitions=[spec])
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("unknown field `surprise`", metadata_error((;
        definition=inline_definition, surprise=true,
    )))
    @test occursin("unknown marker `eval`", metadata_error((;
        definition=inline_definition, markers=(:inline, :eval),
    )))
    @test occursin("assertion 1 message must be a string", metadata_error((;
        definition=lpdf_definition,
        assertions=((; condition=:(sigma > 0), message=42),),
    )))
end

"""
`Base.merge` keys a spliced statement on what its LHS NAMES, so a typed-LHS
override replaces the base's plain-LHS statement instead of being appended, and
the merged body stays raw Julia AST so it can be printed for inspection.
Snag `slicmodel-value-8e7afcdb`, reported by BayesianRegressionModels.
"""
@testitem "slic: Base.merge typed-LHS override + printable spliced body" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    plain_base = @slic begin
        log_rho ~ std_normal(; n=n_axes)
        return log_rho
    end
    # Typed-LHS override against a PLAIN-LHS base: keyed on `log_rho`, so it
    # REPLACES rather than being appended (which used to raise a bare
    # `MethodError: no method matching usedin(::CanonicalExpr{Val{:(::)}}, …)`).
    typed_override = Base.merge(plain_base, :(log_rho :: vector[n_axes] ~ normal(0.5, 2.0)))
    printed = sprint(print, StanBlocks.model(typed_override))
    @test occursin("normal(0.5, 2.0)", printed)
    @test !occursin("std_normal", printed)
    @test transpiles(typed_override(; n_axes=3))

    # A spliced body is plain Julia AST — printable, with no traced-only node
    # leaking into it (printing one used to die in the Stan emitter).
    typed_base = @slic begin
        log_rho :: vector[n_axes] ~ std_normal()
        return log_rho
    end
    typed_typed = Base.merge(typed_base, :(log_rho :: vector[n_axes] ~ normal(0.5, 2.0)))
    typed_printed = sprint(print, StanBlocks.model(typed_typed))
    @test occursin("normal(0.5, 2.0)", typed_printed)
    @test StanBlocks.model(typed_typed) isa Expr
    @test all(a -> a isa Union{Expr,LineNumberNode}, StanBlocks.model(typed_typed).args)

    # A non-statement splice is refused loudly rather than silently appended.
    @test_throws ErrorException Base.merge(plain_base, :(log_rho + 1))
end

"""
The mirror of the case above: a PLAIN-LHS override against a TYPED-LHS base.
Keying on the bare name makes the two match (as it must), but replacing the
statement wholesale then dropped the base's declaration — which does not fail,
it silently RESCOPES the parameter to a scalar and blows up passes later in
whatever first consumes the wrong shape, naming neither the parameter nor the
merge. An override's LHS DECLARES; omitting one means "unchanged", so the
override supplies the RHS and the base supplies the declaration.
Snag `merge-plain-over-f228c5b2`, reported by BayesianRegressionModels.
"""
@testitem "slic: Base.merge plain-LHS override inherits the base's declaration" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    X_val = reshape(collect(1.0:12.0), 6, 2)
    y_val = collect(1.0:6.0)
    outer(callee) = StanBlocks.SlicModel(
        Expr(:block, :(mu ~ $callee(; X = Xdat)), :(y ~ normal(mu, 1.0))),
        Dict{Symbol,Any}(:Xdat => X_val, :y => y_val),
        @__MODULE__,
    )

    typed_base = @slic begin
        n_axes = dims(X)[2]
        rho :: vector[n_axes] ~ lognormal(0.0, 1.0; lower=0.0)
        return X * rho
    end

    plain_override = Base.merge(typed_base, :(rho ~ inv_gamma(5.0, 5.0)))
    printed = sprint(print, StanBlocks.model(plain_override))
    @test occursin("rho::vector[n_axes]~inv_gamma(5.0,5.0)", replace(printed, " " => ""))
    @test !occursin("lognormal", printed)

    # The emitted program is byte-identical to repeating the declaration by
    # hand, which is what a caller had to do before this. That equality is the
    # point: it is what lets an emitting package drop its per-sub-model
    # knowledge of each declared form.
    spelled_out = stan_code(outer(Base.merge(
        typed_base, :(rho :: vector[n_axes] ~ inv_gamma(5.0, 5.0; lower=0.0)))))
    @test stan_code(outer(plain_override)) == spelled_out
    @test occursin("vector<lower=0.0>[mu_n_axes] mu_rho;", spelled_out)

    # An override that wants a DIFFERENT declaration still writes its own, so
    # nothing became inexpressible.
    retyped = sprint(print, StanBlocks.model(
        Base.merge(typed_base, :(rho :: real ~ inv_gamma(5.0, 5.0)))))
    @test occursin("rho::real", replace(retyped, " " => ""))

    # Assignments take the same path as sampling statements.
    assign_base = @slic begin
        n_axes = dims(X)[2]
        rho :: vector[n_axes] ~ std_normal()
        scaled :: vector[n_axes] = 2.0 * rho
        return X * scaled
    end
    assign_override = Base.merge(assign_base, :(scaled = 3.0 * rho))
    @test occursin("scaled::vector[n_axes]=",
                   replace(sprint(print, StanBlocks.model(assign_override)), " " => ""))
    @test transpiles(outer(assign_override))

    # A plain base is untouched — there is no declaration to inherit — and a
    # reusable override Expr is never mutated by an earlier merge.
    shared = :(rho ~ inv_gamma(5.0, 5.0))
    Base.merge(typed_base, shared)
    @test shared == :(rho ~ inv_gamma(5.0, 5.0))
    plain_base2 = @slic begin
        n_axes = dims(X)[2]
        rho ~ std_normal(; n=n_axes)
        return X * rho
    end
    @test !occursin("::", sprint(print, StanBlocks.model(Base.merge(plain_base2, shared))))
end

"""
Verify `determinism: inline UDF + lifted closure` in an isolated test item.
"""
@testitem "determinism: inline UDF + lifted closure" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    a = stan_code(stan_model(det_model))
    b = stan_code(stan_model(det_model))
    # non-vacuous: the model must actually exercise both counter-dependent sites
    @test occursin("__il_", a)
    @test occursin("// lifted closure", a)
    # transpiling twice in one session must be byte-identical
    @test a == b

    # Each concurrent transpilation owns its counters and scratch buffers. This
    # exercises real parallelism when the test Julia has multiple threads and
    # remains a separate-Task isolation check on a single-threaded runner.
    concurrent = fetch.([
        Threads.@spawn stan_code(stan_model(det_model)) for _ in 1:max(4, Threads.nthreads())
    ])
    @test all(==(a), concurrent)

    # Keep the architectural requirement executable: no compiler source may
    # silently reintroduce ambient Task-local state.
    slic_src = joinpath(dirname(pathof(StanBlocks)), "slic_stan")
    source_files = filter(endswith(".jl"), readdir(slic_src; join=true))
    @test all(!occursin("task_local_storage", read(file, String)) for file in source_files)
end

"""
Verify `slic: ODE closure-captured param feeding a likelihood stays a parameter`
in an isolated test item.
"""
@testitem "slic: ODE closure-captured param feeding a likelihood stays a parameter" tags=[:slic, :regression, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag `ode-closure-capt`: a parameter captured by an ODE-RHS closure whose
    # solve feeds a downstream likelihood must remain a SAMPLED parameter. The
    # §9 prior-but-no-downstream-use → GQ `_rng` analysis must follow the closure
    # capture (the emitter threads it as a trailing solver arg), else `lambda` is
    # GQ-lowered yet used in `transformed parameters` → stanc "not in scope".
    @test stanc_compiles(det_lik_model)
    sc = stan_code(det_lik_model)
    # `lambda` stayed a sampled parameter: `~` in the model block, no GQ rng draw.
    @test occursin("lambda ~ std_normal()", sc)
    @test !occursin("std_normal_rng", sc)
    # Instantiating (not just transpiling) confirms it: `lambda` is the sole
    # sampler dimension and the density evaluates finitely.
    p = instantiate(stan_model(det_lik_model))
    @test LogDensityProblems.dimension(p) == 1
    @test isfinite(LogDensityProblems.logdensity(p, [0.5]))
end

"""
Verify `slic: ODE closure-captured DATA value is declared in the data block`
in an isolated test item.
"""
@testitem "slic: ODE closure-captured DATA value is declared in the data block" tags=[:slic, :regression, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag `ode-closure-capt` DATA-side twin: a data value (`k`) captured only
    # inside a lifted ODE-RHS closure is threaded as a trailing solver arg, so
    # `fetch_data!(closure)` must follow captures and declare it — else dead-data
    # elimination drops `real k;` and the solve references an out-of-scope `k`.
    @test stanc_compiles(det_datacap_model)
    sc = stan_code(det_datacap_model)
    @test occursin("real k;", sc)                     # k declared in the data block
    @test occursin("to_array_1d(ts), k", sc)          # and threaded into the solve
    # Instantiating confirms the data binding round-trips.
    p = instantiate(stan_model(det_datacap_model))
    @test LogDensityProblems.dimension(p) == 1
    @test isfinite(LogDensityProblems.logdensity(p, [0.5]))
end

@testitem "slic: sequential_marginalize sequential HOF (scalar belief) + capture dedup" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # General sequential-marginalization combinator: `y ~ sequential_marginalize(b0, predict,
    # observe, simulate)` — a forward filter integrating out a latent state. Here
    # an AR(1) marginal likelihood with a scalar belief. This ALSO guards the
    # closure capture-dedup fix (functions.jl `func_args` / `expand_call_args`):
    # `observe` and `simulate` both close over `sigma`, so a naive per-closure
    # capture splice would emit a UDF with a duplicate `sigma` parameter that stanc
    # rejects ("All function arguments must have distinct identifiers").
    model = @slic (; y = [0.5, -0.3, 1.2, 0.1, 0.8, -0.2]) begin
        rho ~ std_normal()
        sigma ~ std_normal()
        y ~ sequential_marginalize(0.0,
            bb -> rho * bb,
            (bb, yy) -> (bb + yy, normal_lpdf(yy, bb, exp(sigma))),
            bb -> (bb + normal_rng(bb, exp(sigma)), normal_rng(bb, exp(sigma))))
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("sequential_marginalize", sc)
    @test occursin("_lpdfs(", sc)   # per-observation one-step-ahead conditionals
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 2
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.3, 0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: kalman filter (univariate obs, k-state)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Matrix-parameterized linear-Gaussian Kalman marginal likelihood. Declared
    # matrix dims keep the state size in UDF scope (the closure route's captured-
    # matrix size gap does not apply here). Local-linear-trend: k=2 state, scalar
    # observation yₜ = c'·zₜ + N(0, r).
    A  = [1.0 1.0; 0.0 1.0]
    c  = [1.0, 0.0]
    m0 = [0.0, 0.0]
    P0 = [1.0 0.0; 0.0 1.0]
    y  = [0.2, 0.5, 0.3, 0.9, 1.1, 1.0, 1.4]
    model = @slic (; y, m0, P0, A, c) begin
        logq ~ std_normal()
        logr ~ std_normal()
        y ~ kalman(m0, P0, A, exp(logq) * diag_matrix(rep_vector(1.0, 2)), c, exp(logr))
    end
    @test stanc_compiles(model)
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 2
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1, 0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: kalman filter (multivariate obs)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Multivariate-observation overload of `kalman`: C::matrix[d,K], R::matrix[d,d],
    # y::matrix[T,d] (row t = yₜ = C·zₜ + N(0, R)). Shares the base `kalman` family
    # with the scalar overload (dispatch selects on the matrix argument shapes) and
    # is immune to the captured-matrix size gap (declared matrix dims).
    A  = [1.0 1.0; 0.0 1.0]
    C  = [1.0 0.0; 0.0 1.0]
    m0 = [0.0, 0.0]
    P0 = [1.0 0.0; 0.0 1.0]
    y  = [0.2 0.1; 0.5 0.3; 0.3 0.4; 0.9 0.7; 1.1 0.6]   # T=5, d=2
    model = @slic (; y, m0, P0, A, C) begin
        logq ~ std_normal()
        logr ~ std_normal()
        y ~ kalman(m0, P0, A, exp(logq) * diag_matrix(rep_vector(1.0, 2)),
                   C, exp(logr) * diag_matrix(rep_vector(1.0, 2)))
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("multi_normal_lpdf", sc)   # multivariate innovation density
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 2
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1, 0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: sequential_marginalize captured-matrix belief (capture-dim binds)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # A belief sized by a CAPTURED matrix through the general HOF: `predict = b -> A*b`
    # closes over the data matrix `A`. `func_args` hoists that capture into the receiver
    # UDF's signature as a bare (unsized) `matrix A`, so a belief size derived from it —
    # `vector[A_m] bp = A*b;`, where `A_m` is A's ORIGINAL data-block dim symbol —
    # referenced an identifier out of scope inside the Stan function and stanc rejected
    # it. The fix (`_capture_dim_binds` in `Base.show(::StanFunction3)`, functions.jl)
    # materializes the referenced capture dim at the body top (`int A_m = dims(A)[1];`),
    # mirroring the declared-arg preamble; it guards both the `_lpdfs` (density) and
    # `_rng` (forward-sim) bodies.
    A  = [0.9 0.0; 0.1 0.8]
    b0 = [0.0, 0.0]
    y  = [0.5, -0.3, 1.2, 0.1, 0.8, -0.2]
    model = @slic (; y, A, b0) begin
        sigma ~ std_normal()
        y ~ sequential_marginalize(b0,
            b -> A * b,
            (b, yy) -> (b, normal_lpdf(yy, b[1], exp(sigma))),
            b -> (b, normal_rng(b[1], exp(sigma))))
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("int A_m = dims(A)[1];", sc)   # the capture-dim bind lands
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 1
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: matrix-covariance Kalman through the sequential_marginalize HOF" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # The headline the captured-matrix fix unlocks: a full matrix-covariance Kalman
    # filter — belief `(mean::vector, cov::matrix)` — expressed through the GENERAL
    # `sequential_marginalize` HOF (rather than the built-in `kalman` family). `predict`
    # closes over the transition `A` / process noise `Q`; the belief's mean and
    # covariance sizes derive from those captured matrices, exercising the capture-dim
    # binding (`int A_m`/`Q_m`/`Q_n = dims(...);`). It ALSO names the observation-noise
    # capture `r`, guarding the internal-name-hygiene fix: the HOF's own body locals are
    # `sm_`-prefixed, so a capture named `r` no longer collides with the per-step result
    # local ("Identifier r is already in use").
    A  = [0.9 0.0; 0.1 0.8]
    Q  = [0.1 0.0; 0.0 0.1]
    c  = [1.0, 0.0]
    m0 = [0.0, 0.0]
    P0 = [1.0 0.0; 0.0 1.0]
    y  = [0.5, -0.3, 1.2, 0.1, 0.8, -0.2]
    model = @slic (; y, A, Q, c, m0, P0) begin
        logr ~ std_normal()
        r = exp(logr)
        y ~ sequential_marginalize((m0, P0),
            b -> (A * b[1], A * b[2] * A' + Q),
            (b, yy) -> begin
                yhat = c' * b[1]
                S = c' * b[2] * c + r
                K = b[2] * c / S
                ((b[1] + K * (yy - yhat), b[2] - K * (c' * b[2])), normal_lpdf(yy, yhat, sqrt(S)))
            end,
            b -> begin
                yhat = c' * b[1]
                S = c' * b[2] * c + r
                yd = normal_rng(yhat, sqrt(S))
                K = b[2] * c / S
                ((b[1] + K * (yd - yhat), b[2] - K * (c' * b[2])), yd)
            end)
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("int Q_m = dims(Q)[1];", sc)   # captured-matrix dims bind
    @test occursin("sm_step", sc)                 # hygienic internal locals (no `r` clash)
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 1
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: hmm_forward discrete emission (Poisson HMM)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # SAME bare spelling over count data: Stan resolves `y ~ hmm_forward(…)` to
    # the `_lpmf` specialization by the int variate, while the fetch pulls that
    # specialization instead of the `_lpdf` one (`_dual_lpmf_call`). Integer `y`
    # routes the GQ redraw through the `int[T]` rng overload (a real draw into
    # an int carrier has no valid Stan form). Emission scale is captured.
    Gamma = [0.9 0.1; 0.2 0.8]
    rho = [0.5, 0.5]
    lam = [1.0, 5.0]
    y = [1, 0, 2, 6, 4, 1]
    model = @slic (; y, Gamma, rho, lam) begin
        logr ~ std_normal()
        s = exp(logr)
        y ~ hmm_forward(rho, Gamma,
            yt -> [poisson_lpmf(yt, lam[1] * s), poisson_lpmf(yt, lam[2] * s)],
            k -> poisson_rng(lam[k] * s))
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("hmm_forward", sc)
    @test occursin("_lpmf(", sc)   # discrete specialization behind the bare `~`
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 1
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

@testitem "slic: hmm_forward emission-closure family (Gaussian HMM)" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Option-A family (decision 07j39xa): the user supplies only the emission
    # closure `emit(yₜ)::vector[K]`; the package owns the log-space forward
    # recursion + `_lpdf` / `_lpdfs` / `_rng` triad. K=2 Gaussian HMM; `sigma`
    # is a captured parameter (the emission-couples-y+params case the fixed-arg
    # `kalman` mold cannot take).
    Gamma = [0.9 0.1; 0.2 0.8]
    rho = [0.5, 0.5]
    mu = [-1.0, 2.0]
    y = [0.3, -0.8, 1.9, 2.2, -1.1, 0.1]
    model = @slic (; y, Gamma, rho, mu) begin
        logsigma ~ std_normal()
        s = exp(logsigma)
        y ~ hmm_forward(rho, Gamma,
            yt -> [normal_lpdf(yt, mu[1], s), normal_lpdf(yt, mu[2], s)],
            k -> normal_rng(mu[k], s))
    end
    @test stanc_compiles(model)
    sc = stan_code(model)
    @test occursin("hmm_forward", sc)
    @test occursin("_lpdfs(", sc)   # per-observation one-step-ahead conditionals
    p = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(p) == 1
    lp, g = LogDensityProblems.logdensity_and_gradient(p, [0.1])
    @test isfinite(lp)
    @test all(isfinite, g)
end

"""
Verify `in-body @doc docstring renders (StanExpr unwrap)` in an isolated test item.
"""
@testitem "in-body @doc docstring renders (StanExpr unwrap)" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(doc_model)
    @test occursin("// documented local declaration", stan_code(stan_model(doc_model)))
end

"""
Verify `documented submodel call transpiles at any doc-stacking depth` in an
isolated test item. A `#`/`@doc` comment before a submodel CALL (`mu ~
linpred(x)`, whose body inlines to a multi-statement `:block`) accrues one
`:document` wrapper per surviving comment. With ≥2 wrappers around the inlined
block, `distribute!` used to route the nested document through
`distribution_blocks`, which bottomed out at `distribution_blocks(::BlockExpr)`
— undefined, so transpilation crashed with an internal `MethodError` (snag
`doc-submodel-cal`). Every stacking depth must now transpile, the emitted Stan
must be identical to the undocumented model apart from the surviving `//`
comment line, and a documented submodel call preceded by another statement
(which adds a wrapper) must also transpile.
"""
@testitem "documented submodel call transpiles at any doc-stacking depth" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    strip_comments(code) = join(
        filter(l -> !startswith(strip(l), "//"), split(code, '\n')), '\n'
    )
    undoc_code = stan_code(@slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        mu ~ linpred(x)
        y ~ normal(mu, 1)
    end)

    d1 = @slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        @doc "one" mu ~ linpred(x)
        y ~ normal(mu, 1)
    end
    d2 = @slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        @doc "one" @doc "two" mu ~ linpred(x)
        y ~ normal(mu, 1)
    end
    d3 = @slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        @doc "one" @doc "two" @doc "three" mu ~ linpred(x)
        y ~ normal(mu, 1)
    end
    # Regression floor: `d3` (and `preceded` below) crashed before the fix.
    for m in (d1, d2, d3)
        @test transpiles(m)
        # Emitted Stan differs from the undocumented model ONLY by `//` comment
        # lines — the fix changes nothing semantic, it just stops the crash.
        @test strip_comments(stan_code(m)) == strip_comments(undoc_code)
    end
    @test occursin("// one", stan_code(d3))

    # A preceding statement adds another `:document` wrapper around the inlined
    # block; this variant also used to crash with only two `@doc`s.
    preceded = @slic (; x=0.7, y=[1.0, 2.0, 3.0]) begin
        s ~ normal(0, 1)
        @doc "one" @doc "two" mu ~ linpred(x)
        y ~ normal(mu + s, 1)
    end
    @test transpiles(preceded)
end

"""
Verify `built-in constants resolve (pi, ℯ); arbitrary const errors` in an isolated test item.
"""
@testitem "built-in constants resolve (pi, ℯ); arbitrary const errors" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(consts_model)
    code = stan_code(stan_model(consts_model))
    @test occursin("3.14159", code)   # pi
    @test occursin("2.71828", code)   # ℯ
    # arbitrary module-level number is NOT a built-in constant → loud failure
    @test !transpiles(consts_bad_model; re=false)
    # Constant-FUNCTION spelling `pi()` is REJECTED with an ACTIONABLE error
    # (user decision `0wlv7e2`, snag `stan-pi-builtin`): the DSL stays
    # Julia-idiomatic — write bare `pi`. Before the fix `pi()` failed with the
    # opaque `tracetype not defined for (…::anything * ::real)`, naming neither
    # `pi` nor the real problem.
    @test !transpiles(consts_call_model; re=false)
    call_err = try
        stan_code(stan_model(consts_call_model)); nothing
    catch e
        sprint(showerror, e)
    end
    @test call_err !== nothing
    @test occursin("pi", call_err)                 # names the offending constant
    @test occursin("bare", call_err)               # points at the bare form
    @test !occursin("tracetype not defined", call_err)  # NOT the opaque error
end

"""
Julia's short-circuit AST heads must lower directly to Stan `&&` / `||` inside
`@deffun` bodies. They are not callable Base functions and must not fall through
the ordinary function-head resolver (which used to fail with `Could not find &&`).
"""
@testitem "slic: @deffun short-circuit boolean operators" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports] begin
    @deffun @juliacompat begin
        # Mirrors helpful_stan_functions@583d31de's gpareto_lpdf support check.
        @stanonly short_circuit_guard(x::vector[n], ymin::real, k::real, sigma::real)::real = begin
            inv_k = inv(k)
            if k < 0 && max(x - ymin) / sigma > -inv_k
                return -1.0
            end
            if sigma <= 0 || ymin < 0
                return 0.0
            end
            1.0
        end

        # The `@juliacompat` Julia emission must keep Julia's lazy RHS evaluation too.
        short_circuit_julia_or(x::real)::real = begin
            if x > 0 || error("short-circuit OR evaluated its RHS")
                return x
            end
            0.0
        end
        short_circuit_julia_and(x::real)::real = begin
            if x < 0 && error("short-circuit AND evaluated its RHS")
                return -x
            end
            x
        end
    end

    model = @slic (; x=[0.1, 0.2, 0.3], y=0.0) begin
        k ~ std_normal()
        sigma ~ lognormal(0.0, 1.0)
        y ~ normal(short_circuit_guard(x, 0.0, k, sigma), 1.0)
    end
    code = stan_code(model)
    @test occursin(" && ", code)
    @test occursin(" || ", code)
    @test stanc_check(code; warn_pedantic=false).ok

    @test short_circuit_julia_or(1.0) == 1.0
    @test short_circuit_julia_and(1.0) == 1.0
    @test_throws ErrorException short_circuit_julia_or(-1.0)
    @test_throws ErrorException short_circuit_julia_and(-1.0)

    # A `@slic` model body takes the same operators as value expressions (snag
    # `scan-step-local-f116f0d2`, `model_conditionals.jl`), lowered to Stan's
    # `&&` directly, never through the function-head resolver.
    slic_code = stan_code(@slic (;) begin
        z = 1 < 2 && 2 < 3
        y ~ normal(z, 1.0)
    end)
    @test occursin(" && ", slic_code)
    @test stanc_check(slic_code; warn_pedantic=false).ok
end

"""
Verify scalar-array elementwise arithmetic against the shipped generalized lowering.
"""
@testitem "slic: scalar-array elementwise arithmetic" tags=[:slic, :regression, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Array-operand elementwise arithmetic on scalar arrays (`array[] int` /
    # `array[] real`) lowers to the `jbroadcasted` element loop and preserves
    # the element kind (int → array[] int, real → vector). Guarded by stanc,
    # NOT just `transpiles`:
    # the pre-fix bug transpiled PASS but stanc REJECTed (StanBlocks fcb0f64 / dfd588a).
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin d = Ks .+ 1; x ~ normal(1.0*sum(d), 1.) end)       # array .+ scalar
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin d = 1 .+ Ks; x ~ normal(1.0*sum(d), 1.) end)       # commutative scalar-first reorder
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin d = Ks .- 1; x ~ normal(1.0*sum(d), 1.) end)       # array .- scalar
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin d = Ks .* Ks; x ~ normal(1.0*sum(d), 1.) end)      # array .* array
    @test stanc_compiles(@slic (;rs=[1.0,2.0,3.0]) begin g = rs + rs; x ~ normal(1.0*sum(g), 1.) end) # real array + real array
    # reporter's flagship `fe - Ks + 1` on int-array operands (closes the int-array snag)
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin fe = cumulative_sum(Ks); fs = fe - Ks + 1; x ~ normal(1.0*sum(fs), 1.) end)
    # Integer elementwise arithmetic stays integer and remains index-usable.
    int_code = stan_code(@slic (;Ks=[2,3,1]) begin d = Ks .+ 1; x ~ normal(1.0*sum(d), 1.) end)
    @test occursin(r"array\[[^]]+\] int d", int_code)

    # Generalized lowering handles scalar-first dotted operators directly.
    @test stanc_compiles(@slic (;Ks=[2,3,1]) begin d = 1 ./ Ks; x ~ normal(sum(d), 1.) end)

    # Matmul/dimension operators do NOT lower and must reject loudly.
    @test !transpiles(@slic (;Ks=[2,3,1]) begin d = Ks * Ks; x ~ normal(1.0*sum(d), 1.) end; re=false)  # plain `*` = matmul, not elementwise
    @test !transpiles(@slic (;Ks=[2,3,1]) begin d = Ks / 2; x ~ normal(1.0*sum(d), 1.) end; re=false)   # plain `/`
    @test !transpiles(@slic (;Ks=[2,3,1]) begin d = Ks ^ 2; x ~ normal(1.0*sum(d), 1.) end; re=false)   # plain `^`

    # Vector arithmetic (scalar⊗vector, vector⊗vector) is unaffected by the new dispatch:
    @test transpiles(@slic (;) begin a ~ std_normal(; n=3); c = a .* a; y ~ normal(sum(c), 1.) end)
    @test transpiles(@slic (;) begin a ~ std_normal(; n=3); c = 3*a; y ~ normal(sum(c), 1.) end)
end

"""
Verify `issue17` in an isolated test item.
"""
@testitem "issue17" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ issue17(;n)
        y ~ simple(x)
    end)
end

"""
Verify `issue18` in an isolated test item.
"""
@testitem "issue18" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ issue18(;n)
        y ~ simple(x)
    end)
end

"""
Verify `issue19` in an isolated test item.
"""
@testitem "issue19" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ sm19a(;n)
        y ~ simple(x)
    end)
    @test stanc_compiles(@slic (;n=10, y=1.) begin
        x ~ sm19b(;n)
        y ~ simple(x)
    end)
end

"""
Verify `issue20` in an isolated test item.
"""
@testitem "issue20" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(m20.model(;n=10))
    @test stanc_compiles(m20.modela(;n=10))
    @test stanc_compiles(m20.modelb(;n=10))
end

"""
Verify `partly-missing: basic scalar-dist transpiles` in an isolated test item.
"""
@testitem "partly-missing: basic scalar-dist transpiles" tags=[:slic, :missing] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(@slic (;y=[1.0, missing, 3.0, missing, 5.0]) begin
        mu    ~ normal(0., 10.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(mu, sigma)
    end)
end

"""
Verify the partly-missing scalar-distribution model is accepted by stanc.
"""
@testitem "partly-missing: basic scalar-dist passes stanc" tags=[:slic, :missing, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;y=[1.0, missing, 3.0, missing, 5.0]) begin
        mu    ~ normal(0., 10.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(mu, sigma)
    end)
end

"""
Verify `partly-missing: logdensity equals obs-only model` in an isolated test item.
"""
@testitem "partly-missing: logdensity equals obs-only model" tags=[:slic, :missing, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # y_mis goes to generated_quantities (GQ rng draw), not sampler params.
    # So the sampler dimension is 2: mu (unconstrained) + log_sigma (lower=0).
    # Rigorous check: logdensity must equal an explicit obs-only model at the
    # same unconstrained params — proves missing entries are excluded correctly.
    m_miss = @slic (;y=[1., missing, 3., missing, 5.]) begin
        mu    ~ normal(0., 10.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(mu, sigma)
    end
    m_obs = @slic (;y=[1., 3., 5.]) begin
        mu    ~ normal(0., 10.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(mu, sigma)
    end
    p_miss = instantiate(stan_model(m_miss))
    p_obs  = instantiate(stan_model(m_obs))
    @test LogDensityProblems.dimension(p_miss) == 2
    @test LogDensityProblems.dimension(p_obs)  == 2
    for v in [[-1.0, 0.5], [0.0, 0.0], [1.5, -0.3]]
        @test LogDensityProblems.logdensity(p_miss, v) ≈
              LogDensityProblems.logdensity(p_obs,  v) atol=1e-6
    end
    # y_mis appears in generated quantities (GQ rng draw), not parameters
    sc = stan_code(m_miss)
    @test occursin("generated quantities", sc) && occursin("y_mis", sc)
    @test occursin("merge_missing", sc)
end

"""
Verify `partly-missing: vector dist arg (regression check)` in an isolated test item.
"""
@testitem "partly-missing: vector dist arg (regression check)" tags=[:slic, :regression, :missing, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # This exercises the getindex branch of maybe_index — previously broken
    # because the node was built with Symbol :getindex instead of Function.
    m = @slic (;x=collect(1.:6.), y=[1., missing, 3., missing, 5., missing]) begin
        a     ~ normal(0., 1.)
        b     ~ normal(0., 1.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(a .+ b .* x, sigma)
    end
    @test stanc_compiles(m)
    @test LogDensityProblems.dimension(instantiate(stan_model(m))) == 3
    sc = stan_code(m)
    @test occursin("y_ii_obs", sc) && occursin("y_ii_mis", sc)
end

"""
Verify `partly-missing: error on joint dist` in an isolated test item.
"""
@testitem "partly-missing: error on joint dist" tags=[:slic, :missing] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test_throws Exception stan_model(@slic (;y=[1.0, missing, 3.0]) begin
        mu  ~ std_normal(;n=3)
        cov = diag_matrix(rep_vector(1., 3))
        y   ~ multi_normal(mu, cov)
    end)
end

"""
Verify `partly-missing: error on missing not used as LHS` in an isolated test item.
"""
@testitem "partly-missing: error on missing not used as LHS" tags=[:slic, :missing] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test_throws Exception stan_model(@slic (;y=[1.0, missing, 3.0]) begin
        mu ~ normal(0., 10.)
    end)
end

"""
Verify `partly-missing: regression — all-observed vector unaffected` in an isolated test item.
"""
@testitem "partly-missing: regression — all-observed vector unaffected" tags=[:slic, :regression, :missing, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test stanc_compiles(@slic (;y=[1.0, 2.0, 3.0]) begin
        mu    ~ normal(0., 10.)
        sigma ~ gamma(2., 1.)
        y     ~ normal(mu, sigma)
    end)
end

"""
Verify `logdensity: unconstrained scalar` in an isolated test item.
"""
@testitem "logdensity: unconstrained scalar" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    obs_val = 0.5
    problem = instantiate(stan_model(@slic (;obs=obs_val) begin
        mu ~ std_normal()
        obs ~ normal(mu, 1.0)
    end))
    @test LogDensityProblems.dimension(problem) == 1
    for mu_val in [-2.0, 0.0, 1.5]
        expected = _stan_std_normal(mu_val) + _stan_normal(obs_val, mu_val, 1.0)
        @test LogDensityProblems.logdensity(problem, [mu_val]) ≈ expected atol=1e-6
    end
end

"""
Verify `logdensity: lower-bounded scalar` in an isolated test item.
"""
@testitem "logdensity: lower-bounded scalar" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    obs_val = 1.0
    problem = instantiate(stan_model(@slic (;obs=obs_val) begin
        sigma ~ std_normal(;lower=0.)
        obs ~ normal(0., sigma)
    end))
    @test LogDensityProblems.dimension(problem) == 1
    for θ_val in [-1.0, 0.0, 1.0]
        sigma_val = exp(θ_val)
        expected = (
            _stan_std_normal(sigma_val) + θ_val
            + _stan_normal(obs_val, 0.0, sigma_val)
        )
        @test LogDensityProblems.logdensity(problem, [θ_val]) ≈ expected atol=1e-6
    end
end

"""
Verify `logdensity: interval-bounded scalar (beta prior)` in an isolated test item.
"""
@testitem "logdensity: interval-bounded scalar (beta prior)" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    k_val, n_val = 3, 10
    problem = instantiate(stan_model(@slic (;k=k_val, n=n_val) begin
        theta ~ beta(1., 1.)
        k ~ binomial(n, theta)
    end))
    @test LogDensityProblems.dimension(problem) == 1
    for θ_val in [-2.0, 0.0, 1.5]
        p = 1.0 / (1.0 + exp(-θ_val))
        log_jac = log(p) + log(1.0 - p)
        expected = (
            0.0 + log_jac
            + _stan_binomial(k_val, n_val, p)
        )
        @test LogDensityProblems.logdensity(problem, [θ_val]) ≈ expected atol=1e-6
    end
end

"""
Verify `logdensity: unconstrained vector` in an isolated test item.
"""
@testitem "logdensity: unconstrained vector" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    obs_val = [0.5, -0.3, 1.2]
    n = length(obs_val)
    problem = instantiate(stan_model(@slic (;obs=obs_val) begin
        mu ~ std_normal(;n=length(obs))
        obs ~ normal(mu, 1.0)
    end))
    @test LogDensityProblems.dimension(problem) == n
    mu_val = [0.1, -0.5, 0.8]
    expected = (
        sum(_stan_std_normal.(mu_val))
        + sum(_stan_normal.(obs_val, mu_val, 1.0))
    )
    @test LogDensityProblems.logdensity(problem, mu_val) ≈ expected atol=1e-6
end

"""
Verify `logdensity: linear regression, flat prior` in an isolated test item.
"""
@testitem "logdensity: linear regression, flat prior" tags=[:slic, :regression, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    x_val = [1.0, 2.0, 3.0]
    y_val = [2.1, 3.9, 6.2]
    problem = instantiate(stan_model(@slic (;y=y_val, x=x_val) begin
        alpha ~ flat()
        beta  ~ flat()
        y ~ normal(alpha + beta * to_vector(x), 1.0)
    end))
    @test LogDensityProblems.dimension(problem) == 2
    for (alpha_val, beta_val) in [(0.0, 2.0), (1.0, 1.5), (-0.5, 2.1)]
        predicted = alpha_val .+ beta_val .* x_val
        expected  = sum(_stan_normal.(y_val, predicted, 1.0))
        @test LogDensityProblems.logdensity(problem, [alpha_val, beta_val]) ≈ expected atol=1e-6
    end
end

"""
Verify `slic: standalone bare typed model parameters` in an isolated test item.
"""
@testitem "slic: standalone bare typed model parameters" tags=[:slic, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    y = [0.2, -0.1, 0.4]
    model = @slic (;y) begin
        alpha::real
        beta::vector[3]
        unused::real
        mu = bare_parameter_local_copy(alpha + beta)
        y ~ normal(mu, 1.0)
    end

    @test transpiles(model)
    @test stanc_compiles(model)
    code = stan_code(model)
    let parameters = stan_block(code, "parameters")
        @test occursin(r"\breal alpha;", parameters)
        @test occursin(r"\bvector\[3\] beta;", parameters)
        @test occursin(r"\breal unused;", parameters)
        @test !occursin("out", parameters)
    end
    let functions = stan_block(code, "functions")
        @test occursin("bare_parameter_local_copy", functions)
        @test occursin(r"\bvector\[n\] out;", functions)
    end
    @test !occursin("flat", code)
    @test !occursin(r"\b(alpha|beta|unused)\s*~", stan_block(code, "model"))

    problem = instantiate(stan_model(model))
    @test LogDensityProblems.dimension(problem) == 5
    theta = [0.25, -0.1, 0.2, 0.4, 17.0]
    expected = sum(_stan_normal.(y, theta[1] .+ theta[2:4], 1.0))
    @test LogDensityProblems.logdensity(problem, theta) ≈ expected atol=1e-6

    embedded = @slic (;y=0.3) begin
        mu ~ bare_parameter_submodel
        y ~ normal(mu, 1.0)
    end
    @test transpiles(embedded)
    @test stanc_compiles(embedded)
    embedded_code = stan_code(embedded)
    @test occursin(r"\breal mu_offset;", stan_block(embedded_code, "parameters"))
    @test !occursin(r"\bmu_offset\s*~", stan_block(embedded_code, "model"))

    # User-authored model-body declare-then-fill stays rejected before `forward!`;
    # only compiler-injected indexed fills carry the reclassification certificate.
    bad = @slic (;) begin
        target::vector[2]
        target[1] = 0.0
    end
    err = try
        stan_code(bad)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing
    @test occursin("Indexed/slice assignment", err)
end

"""
Verify `logdensity: hierarchical (normal-normal)` in an isolated test item.
"""
@testitem "logdensity: hierarchical (normal-normal)" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    n = 3
    y_val = [0.2, -0.1, 0.8]
    problem = instantiate(stan_model(@slic (;y=y_val) begin
        mu    ~ std_normal()
        sigma ~ std_normal(;lower=0.)
        theta ~ normal(mu, sigma; n=length(y))
        y     ~ normal(theta, 1.)
    end))
    @test LogDensityProblems.dimension(problem) == n + 2
    mu_unc    = 0.3
    log_sigma = 0.1
    theta_unc = [0.5, -0.2, 0.6]
    θ = [mu_unc; log_sigma; theta_unc]
    sigma_val = exp(log_sigma)
    expected = (
        _stan_std_normal(mu_unc)
        + _stan_std_normal(sigma_val) + log_sigma
        + sum(_stan_normal.(theta_unc, mu_unc, sigma_val))
        + sum(_stan_normal.(y_val, theta_unc, 1.0))
    )
    @test LogDensityProblems.logdensity(problem, θ) ≈ expected atol=1e-6
end

"""
Verify `logdensity: dimension from data` in an isolated test item.
"""
@testitem "logdensity: dimension from data" tags=[:slic, :logdensity, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    for n in [1, 5, 20]
        obs = randn(n)
        problem = instantiate(stan_model(@slic (;obs=obs) begin
            mu ~ std_normal(;n=length(obs))
            obs ~ normal(mu, 1.0)
        end))
        @test LogDensityProblems.dimension(problem) == n
    end
end

"""
Verify `shapes: vector creation` in an isolated test item.
"""
@testitem "shapes: vector creation" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "rep_vector(v, n) :: vector[n]" begin
        model = @slic (;n=5, obs=randn(5)) begin
            v   = rep_vector(0., n)
            obs ~ normal(v, 1.)
        end
        @test check_type(model, :v, "vector")
        @test stanc_compiles(model)
    end
    @testset "linspaced_vector(n, lo, hi) :: vector[n]" begin
        model = @slic (;n=5, obs=randn(5)) begin
            v   = linspaced_vector(n, 0., 1.)
            obs ~ normal(v, 1.)
        end
        @test check_type(model, :v, "vector")
        @test stanc_compiles(model)
    end
end

"""
Verify `shapes: matrix creation` in an isolated test item.
"""
@testitem "shapes: matrix creation" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "rep_matrix(x::real, m, n) :: matrix[m,n]" begin
        model = @slic (;m=3, n=4, obs=randn(3)) begin
            A   = rep_matrix(0., m, n)
            obs ~ normal(A * rep_vector(0., n), 1.)
        end
        @test check_type(model, :A, "matrix")
        @test stanc_compiles(model)
    end
    @testset "rep_matrix(v::vector[m], n) :: matrix[m,n]" begin
        model = @slic (;m=3, n=4, obs=randn(3)) begin
            v   = rep_vector(1., m)
            A   = rep_matrix(v, n)
            obs ~ normal(A * rep_vector(0., n), 1.)
        end
        @test check_type(model, :A, "matrix")
        @test stanc_compiles(model)
    end
    # Snag `rep-matrix-row-v-e9979018`: Stan's `rep_matrix(row_vector, int)`
    # stacks `m` copies of the row; it had no signature row.
    @testset "rep_matrix(rv::row_vector[n], m) :: matrix[m,n]" begin
        model = @slic (;m=3, n=4, obs=randn(3)) begin
            rv  = rep_row_vector(1., n)
            A   = rep_matrix(rv, m)
            obs ~ normal(A * rep_vector(0., n), 1.)
        end
        @test check_type(model, :A, "matrix")
        @test stanc_compiles(model)
    end
    @testset "diag_matrix(v::vector[n]) :: matrix[n,n]" begin
        model = @slic (;n=4, obs=randn(4)) begin
            v   = rep_vector(2., n)
            D   = diag_matrix(v)
            obs ~ normal(D * rep_vector(1., n), 1.)
        end
        @test check_type(model, :D, "matrix")
        @test stanc_compiles(model)
    end
    @testset "to_matrix(v, m, n) :: matrix[m,n]" begin
        model = @slic (;m=2, n=3, obs=randn(2)) begin
            A   = to_matrix(rep_vector(0., m*n), m, n)
            obs ~ normal(A * rep_vector(0., n), 1.)
        end
        @test check_type(model, :A, "matrix")
        @test stanc_compiles(model)
    end
    @testset "csr_matrix_times_vector(m,n,w,v,u,b) :: vector[m]" begin
        # A*b for a sparse m x n matrix A in compressed-row form. Here a 3x4
        # banded basis (spline-Rt shape): row i has cols (i, i+1) each 0.5.
        model = @slic (;
            w = [0.5,0.5, 0.5,0.5, 0.5,0.5],  # nonzero values (nnz=6)
            v = [1,2, 2,3, 3,4],              # 1-based column indices
            u = [1,3,5,7],                    # 1-based row pointers (rows+1)
            y = [0.1, 0.2, 0.3], n_days = 3, n_basis = 4,
        ) begin
            beta :: vector[n_basis] ~ std_normal()
            log_rt = csr_matrix_times_vector(n_days, n_basis, w, v, u, beta)
            y ~ normal(log_rt, 0.1)
        end
        @test check_type(model, :log_rt, "vector")
        @test stanc_compiles(model)
    end
end

"""
Verify `shapes: conversions` in an isolated test item.
"""
@testitem "shapes: conversions" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "to_vector(x) :: vector[n]" begin
        model = @slic (;x=randn(5), obs=randn(5)) begin
            v   = to_vector(x)
            obs ~ normal(v, 1.)
        end
        @test check_type(model, :v, "vector")
        @test stanc_compiles(model)
    end
    @testset "to_row_vector(x) :: row_vector[n]" begin
        model = @slic (;x=randn(5)) begin rv = to_row_vector(x) end
        @test transpiles(model)
        @test check_type(model, :rv, "row_vector")
    end
    @testset "to_int(x::real) :: int and to_int(x::real[n]) :: int[n]" begin
        # Data-side real->int (e.g. dPCR partition counts). Stan's `to_int`
        # requires a data-qualified argument; a deterministic function of data
        # lands in `transformed data`, so the contract is satisfied.
        scalar = @slic (;conc=5.7, obs=0.) begin
            n_pos = to_int(round(conc))
            obs   ~ normal(0.1 * n_pos, 1.)
        end
        @test occursin(r"\bint n_pos\b", stan_code(scalar))
        @test stanc_compiles(scalar)
        arr = @slic (;concs=[5.7, 2.3, 8.9], obs=0.) begin
            counts = to_int(round(to_array_1d(concs)))
            obs    ~ normal(0.1 * sum(counts), 1.)
        end
        @test occursin(r"\barray\[[^\]]*\] int counts\b", stan_code(arr))
        @test stanc_compiles(arr)
    end
end

"""
Verify `shapes: append functions` in an isolated test item.
"""
@testitem "shapes: append functions" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "append_col(v::vector[n], w::vector[n]) :: matrix[n,2]" begin
        model = @slic (;n=4, obs=randn(4)) begin
            v   = rep_vector(0., n)
            w   = rep_vector(1., n)
            A   = append_col(v, w)
            obs ~ normal(A * rep_vector(0., 2), 1.)
        end
        @test check_type(model, :A, "matrix")
        @test stanc_compiles(model)
    end
    @testset "append_col(A::matrix[m,n1], B::matrix[m,n2]) :: matrix[m,n1+n2]" begin
        model = @slic (;m=3, n1=2, n2=3, obs=randn(3)) begin
            A1  = rep_matrix(0., m, n1)
            A2  = rep_matrix(0., m, n2)
            C   = append_col(A1, A2)
            obs ~ normal(C * rep_vector(0., n1+n2), 1.)
        end
        @test stanc_compiles(model)
    end
    @testset "append_row(v::vector[m], x::real) :: vector[m+1]" begin
        model = @slic (;n=4, obs=randn(5)) begin
            v   = rep_vector(0., n)
            v2  = append_row(v, 1.)
            obs ~ normal(v2, 1.)
        end
        @test check_type(model, :v2, "vector")
        @test stanc_compiles(model)
    end
    @testset "append_row(v1::vector[m], v2::vector[n]) :: vector[m+n]" begin
        model = @slic (;m=3, n=2, obs=randn(5)) begin
            v1  = rep_vector(0., m)
            v2  = rep_vector(1., n)
            v3  = append_row(v1, v2)
            obs ~ normal(v3, 1.)
        end
        @test check_type(model, :v3, "vector")
        @test stanc_compiles(model)
    end
    @testset "append_row(r::row_vector[n], A::matrix[m,n]) / (A, r) :: matrix[m+1,n]" begin
        # Regression for snag `append-row-row-v-8cf94e09`: Stan's
        # append_row(row_vector, matrix) had no tracetype, so stacking an
        # ordered first row on top of a matrix failed at transpile.
        prepend_model = @slic (;K=4, m=2, obs=randn(12)) begin
            first_row::ordered[K] ~ normal(0., 1.5)
            rest_v::vector[m * K] ~ normal(0., 1.)
            rest   = to_matrix(rest_v, m, K)
            M      = append_row(first_row', rest)
            obs   ~ normal(to_vector(M), 1.)
        end
        @test check_type(prepend_model, :M, "matrix")
        @test occursin("append_row((first_row'), rest)", stan_code(prepend_model))
        @test stanc_compiles(prepend_model)
        append_model = @slic (;K=4, m=2, obs=randn(12)) begin
            last_row::ordered[K] ~ normal(0., 1.5)
            rest_v::vector[m * K] ~ normal(0., 1.)
            rest   = to_matrix(rest_v, m, K)
            M      = append_row(rest, last_row')
            obs   ~ normal(to_vector(M), 1.)
        end
        @test check_type(append_model, :M, "matrix")
        @test stanc_compiles(append_model)
    end
    @testset "append_col(r1::row_vector[m], r2::row_vector[n]) :: row_vector[m+n]" begin
        # Two row_vectors concatenate COLUMN-wise into a longer row_vector, NOT
        # a matrix (that would be append_row's row-stacking). Regression for the
        # grey-seal IPM `multinomial_allocation` chain: reference_logit[1] ++
        # logits[3] -> row_vector[4], then softmax(logits')' back to row_vector.
        model = @slic (;m=1, n=3, obs=randn(4)) begin
            r1     = rep_row_vector(0., m)
            r2     = rep_row_vector(1., n)
            logits = append_col(r1, r2)
            alloc  = softmax(logits')'
            obs   ~ normal(alloc', 1.)
        end
        @test check_type(model, :logits, "row_vector")
        @test check_type(model, :alloc, "row_vector")
        @test stanc_compiles(model)
    end
    @testset "append_col(r::row_vector[n], x::real) / (x::real, r::row_vector[n]) :: row_vector[n+1]" begin
        append_model = @slic (;n=3, obs=randn(4)) begin
            r   = rep_row_vector(0., n)
            r2  = append_col(r, 1.)
            obs ~ normal(r2', 1.)
        end
        @test check_type(append_model, :r2, "row_vector")
        @test stanc_compiles(append_model)
        prepend_model = @slic (;n=3, obs=randn(4)) begin
            r   = rep_row_vector(0., n)
            r2  = append_col(1., r)
            obs ~ normal(r2', 1.)
        end
        @test check_type(prepend_model, :r2, "row_vector")
        @test stanc_compiles(prepend_model)
    end
end

"""
Verify `shapes: linear algebra` in an isolated test item.
"""
@testitem "shapes: linear algebra" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "dot_product(v, w) :: real" begin
        model = @slic (;n=4, obs=0.) begin
            v   = rep_vector(1., n)
            obs ~ normal(dot_product(v, v), 1.)
        end
        @test stanc_compiles(model)
    end
    @testset "rows_dot_product(A, B) :: vector[m]" begin
        let model = @slic (;m=3, n=4) begin
                A = rep_matrix(1., m, n)
                d = rows_dot_product(A, A)
            end
        @test check_type(model, :d, "vector")
        end
        @test stanc_compiles(@slic (;m=3, n=4, obs=randn(3)) begin
            A   = rep_matrix(1., m, n)
            obs ~ normal(rows_dot_product(A, A), 1.)
        end)
    end
    @testset "cumulative_sum(v) :: vector[n]" begin
        let model = @slic (;n=5) begin v = rep_vector(1., n); cs = cumulative_sum(v) end
        @test check_type(model, :cs, "vector")
        end
        @test stanc_compiles(@slic (;n=5, obs=randn(5)) begin
            v   = rep_vector(1., n)
            obs ~ normal(cumulative_sum(v), 1.)
        end)
    end
    @testset "mdivide_left_tri_low(L, b) :: vector[n]" begin
        model = @slic (;n=3, obs=randn(3)) begin
            L   = diag_matrix(rep_vector(1., n))
            b   = rep_vector(1., n)
            obs ~ normal(mdivide_left_tri_low(L, b), 1.)
        end
        let m2 = @slic (;n=3) begin L = diag_matrix(rep_vector(1., n)); x = mdivide_left_tri_low(L, rep_vector(1., n)) end
        @test check_type(m2, :x, "vector")
        end
        @test stanc_compiles(model)
    end
    @testset "diag_pre/post_multiply" begin
        @test stanc_compiles(@slic (;m=3, n=4, obs=randn(3)) begin
            v   = rep_vector(1., m)
            A   = rep_matrix(1., m, n)
            obs ~ normal(diag_pre_multiply(v, A) * rep_vector(0., n), 1.)
        end)
        @test stanc_compiles(@slic (;m=3, n=4, obs=randn(3)) begin
            v   = rep_vector(1., n)
            A   = rep_matrix(1., m, n)
            obs ~ normal(diag_post_multiply(A, v) * rep_vector(0., n), 1.)
        end)
    end
end

"""
Stan's dot-product family takes vectors and row vectors as well as matrices:
`dot_product` in either orientation on either side or over two real arrays,
and the `rows_`/`columns_` products and self products over a vector (`n`
one-element rows) or a row vector (one `n`-element row). Each result gets
Stan's type and size, and the native density matches the closed form.
Regression for snag `in-a-deffun-juli-2c77962a`.
"""
@testitem "shapes: dot-product family over vectors and row vectors" tags=[:slic, :shapes, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    x, y, w = [0.2, -0.5, 1.5], [1.0, 2.0, 3.0], [0.7, -1.1, 0.3]
    k = [1, 2, 3]
    model = @slic (; x, y, w, k, obs = 1.3) begin
        t ~ normal(0.0, 1.0)
        xt = x * t
        a = dot_product(xt, y')
        b = dot_product(xt', y)
        c = dot_product(xt', y')
        d = dot_product(to_array_1d(xt), to_array_1d(y))
        e = dot_product(k, to_array_1d(xt))
        rv = rows_dot_product(xt, y)
        rr = rows_dot_product(xt', y')
        cv = columns_dot_product(xt, y)
        cr = columns_dot_product(xt', y')
        sv = rows_dot_self(xt)
        sr = rows_dot_self(xt')
        qv = columns_dot_self(xt)
        qr = columns_dot_self(xt')
        mu = a + 2b + 3c + 4d + 5e + dot_product(w, rv) + 6rr[1] + 7cv[1] + cr * w +
             dot_product(w, sv) + 8sr[1] + 9qv[1] + qr * w
        obs ~ normal(mu, 10.0)
    end
    code = stan_code(model)
    for name in (:a, :b, :c, :d, :e)
        @test occursin("real $name = dot_product(", code)
    end
    @test check_type(model, :rv, "vector")
    @test check_type(model, :sv, "vector")
    @test check_type(model, :cr, "row_vector")
    @test check_type(model, :qr, "row_vector")
    for decl in ("vector[1] rr", "row_vector[1] cv", "vector[1] sr", "row_vector[1] qv")
        @test occursin(decl, code)
    end
    @test stanc_compiles(model)

    # Taking density differences removes any normalization convention.
    xy, xx, kx = sum(x .* y), sum(x .* x), sum(k .* x)
    julia_mu(t) = 23t * xy + 5t * kx + 2t * sum(w .* x .* y) +
                  17t^2 * xx + 2t^2 * sum(w .* x .* x)
    julia_lp(t) = -0.5t^2 - 0.5((1.3 - julia_mu(t)) / 10)^2
    problem = instantiate(stan_model(model))
    t0, t1 = 0.0, 0.4
    lp0 = LogDensityProblems.logdensity(problem, [t0])
    lp1, grad1 = LogDensityProblems.logdensity_and_gradient(problem, [t1])
    @test lp1 - lp0 ≈ julia_lp(t1) - julia_lp(t0) atol=1e-9
    h = 1e-6
    @test grad1[1] ≈ (julia_lp(t1 + h) - julia_lp(t1 - h)) / (2h) atol=1e-6
end

"""
Verify `shapes: introspection` in an isolated test item.
"""
@testitem "shapes: introspection" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "dims(v) :: int[1]" begin
        model = @slic (;n=4, obs=randn(4)) begin
            v   = rep_vector(0., n)
            w   = rep_vector(1., dims(v)[1])
            obs ~ normal(w, 1.)
        end
        @test stanc_compiles(model)
    end
    @testset "rows / cols" begin
        @test stanc_compiles(@slic (;m=3, n=4, obs=0.) begin
            A   = rep_matrix(0., m, n)
            obs ~ normal(rows(A) + cols(A), 1.)
        end)
    end
end

"""
Verify `shapes: scalar math` in an isolated test item.
"""
@testitem "shapes: scalar math" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "inv_logit / logit" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            x   = inv_logit(0.)
            obs ~ normal(x, 1.)
        end)
        @test stanc_compiles(@slic (;obs=0.) begin
            x   = logit(0.5)
            obs ~ normal(x, 1.)
        end)
    end
    @testset "log1m" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            x   = log1m(0.5)
            obs ~ normal(x, 1.)
        end)
    end
    @testset "log_inv_logit" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            x   = log_inv_logit(0.)
            obs ~ normal(x, 1.)
        end)
    end
    @testset "log1m_exp" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            x   = log1m_exp(-1.)
            obs ~ normal(x, 1.)
        end)
    end
end

"""
Verify `shapes: arrays` in an isolated test item.
"""
@testitem "shapes: arrays" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "rep_array(x::real, n) :: real[n]" begin
        let model = @slic (;n=5) begin a = rep_array(1., n) end
        @test transpiles(model)
        @test check_type(model, :a, "array")
        end
    end
    @testset "to_array_1d" begin
        @test transpiles(@slic (;x=randn(3)) begin
            a = to_array_1d(to_vector(x))
        end)
    end
    @testset "append_array(a, b) :: real[m+n]" begin
        @test transpiles(@slic (;n=3, m=2) begin
            a = rep_array(1., n)
            b = rep_array(2., m)
            c = append_array(a, b)
        end)
    end
end

"""
Verify `slic: scalar-array elementwise broadcasting (jbroadcasted)` in an isolated test item.
"""
@testitem "slic: scalar-array elementwise broadcasting (jbroadcasted)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Generalised trace-level `jbroadcasted` (f4b601f): elementwise arithmetic on
    # scalar arrays (`array[] int` / `array[] real` — what a `Vector{Int}` /
    # `Vector{Float64}` data input becomes; NOT a native `vector`) has no Stan
    # operator, so it lowers to an element loop whose output CONTAINER is inferred
    # from `f`'s per-element return type — `int` stays `array[] int` (usable as an
    # index), `real` → `vector[n]`. Native `vector` operands keep Stan's built-in
    # scalar-vector ops (no lowering). GATE ON `compiles`, NOT `transpiles`: the
    # pre-generalisation bug transpiled PASS but stanc REJECTed (StanBlocks primer,
    # `4b45a5ac` scalar-array section).
    @testset "int array stays int (reporter: fs = fe - Ks + 1)" begin
        model = @slic (;fe=[3,4,5], Ks=[1,1,1]) begin
            fs = fe - Ks + 1
            mu ~ std_normal()
            mu
        end
        code = stan_code(model)
        # int container preserved — NOT silently coerced to a real `vector`
        @test occursin(r"array\[\w*\] int (?:\w+ )?fs\b", code)
        @test !occursin(r"vector\[\w*\] (?:\w+ )?fs\b", code)
        @test occursin("jbroadcasted_add", code)
        @test occursin("jbroadcasted_sub", code)
        @test stanc_compiles(model)
    end
    @testset "real scalar-array → vector" begin
        model = @slic (;n=4) begin
            ra = rep_array(1.5, n)   # array[n] real
            z  = 2.0 .- ra           # scalar-array real → jbroadcasted → vector
            mu ~ std_normal()
            mu
        end
        @test occursin("jbroadcasted_sub", stan_code(model))
        @test check_type(model, :z, "vector")
        @test stanc_compiles(model)
    end
    @testset "scalar-first ./ and .^ on a real array lower (any arg position)" begin
        # Previously fell through to the loud reject (no commute/negate identity);
        # the generalised any-position jbroadcasted lowers them directly.
        model = @slic (;n=4) begin
            ra = rep_array(2.0, n)
            q  = 3.0 ./ ra
            p  = 3.0 .^ ra
            mu ~ std_normal()
            mu
        end
        @test occursin("jbroadcasted", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "plain scalar * scalar array lowers as Julia scalar scaling" begin
        # Downstream regression: comparison broadcasting intentionally returns
        # an index-capable `array[] int` mask. Multiplying that mask by a real
        # coefficient is nevertheless ordinary Julia scalar scaling, not
        # array-array multiplication, and must produce a Stan vector.
        left = @slic (;cmt=[1,2,1], y=zeros(3)) begin
            beta ~ std_normal()
            mask = jbroadcasted(==, cmt, 1)
            eta = beta * mask
            y ~ normal(eta, 1.0)
        end
        right = @slic (;cmt=[1,2,1], y=zeros(3)) begin
            beta ~ std_normal()
            mask = jbroadcasted(==, cmt, 1)
            eta = mask * beta
            y ~ normal(eta, 1.0)
        end
        for model in (left, right)
            code = stan_code(model)
            @test occursin("jbroadcasted_eq", code)
            @test occursin("jbroadcasted_mul", code)
            @test check_type(model, :eta, "vector")
            @test stanc_compiles(model)
        end
    end
    @testset "native vector operand keeps built-in scalar-vector op (no lowering)" begin
        model = @slic (;w=[1.0,2.0,3.0]) begin   # Vector{Float64} → Stan vector
            z = 2.0 .- w
            mu ~ std_normal()
            mu
        end
        @test !occursin("jbroadcasted", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "regression: binomial_lpmfs caller keeps real vector[n]" begin
        # jbroadcasted backs every `*_lpmfs` distribution — the container inference
        # must keep the real-element path a `vector[n]`, not flip it to `array[] int`.
        model = @slic (;y=[0,1,1,0,1], N=[2,2,2,2,2]) begin
            p ~ std_normal(;lower=0., upper=1.)
            y ~ binomial(N, p)
            p
        end
        @test occursin(r"vector\[\w*\] (?:\w+ )?y_likelihood\b", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "reject floor: array-array * is still loudly rejected" begin
        # Array-array `*` is NOT elementwise — must stay rejected, never silently
        # miscompiled. The scalar-scaling case above is deliberately narrower.
        @test_throws Exception stan_code(@slic (;a=[1,2,3], b=[1,2,3]) begin
            c = a * b
            mu ~ std_normal()
            mu
        end)
    end
end

@testitem "slic: dotted function calls lower elementwise (jbroadcasted)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Dotted CALLS (`exp.(t)`) share the `:.,` head with property access
    # (`obj.field`) but carry a tuple-headed second arg. They used to fall into
    # the property-access assertion (`Trying to access property ... of object
    # of type without named properties (func)!` + a type dump); now a
    # non-scalar arg lowers through the generalised `jbroadcasted` element
    # loop, and an all-scalar call re-traces as the undotted call (snag
    # `dotted-function-1e6f1764`). GATE ON `stanc_compiles`: the loop must emit
    # valid Stan, not merely transpile. A builtin Stan vectorizes over a native
    # `vector` (`exp`) emits that vectorized call instead of the loop (snag
    # `dotted-call-over-fc81a4d9`); `log_sum_exp` below still runs the loop.
    @testset "snag minimal: exp.(t) over a plate-sliced column" begin
        model = @slic (;nsub=2, tcol=[[0.1,0.2,0.3],[0.4,0.5,0.6]]) begin
            pred ~ plate(tcol; outer=(nsub,)) do t
                exp.(t)
            end
        end
        @test occursin(r"\bexp\(", stan_code(model))
        @test !occursin("jbroadcasted_exp", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "nested dotted call over a dotted operator: exp.(-k .* t)" begin
        model = @slic (;nsub=2, tcol=[[0.1,0.2,0.3],[0.4,0.5,0.6]]) begin
            k ~ normal(0, 1)
            pred ~ plate(tcol; outer=(nsub,)) do t
                exp.(-k .* t)
            end
        end
        @test occursin(r"\bexp\(", stan_code(model))
        @test !occursin("jbroadcasted_exp", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "outside any plate: y = exp.(v)" begin
        model = @slic (;v=[1.0,2.0,3.0]) begin
            y = exp.(v)
            z ~ normal(y, 1.0)
        end
        @test occursin(r"\bexp\(", stan_code(model))
        @test !occursin("jbroadcasted_exp", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "multi-arg dotted call: log_sum_exp.(a, b)" begin
        model = @slic (;a=[1.0,2.0], b=[0.5,0.5]) begin
            v = log_sum_exp.(a, b)
            z ~ normal(0, 1)
        end
        @test occursin("jbroadcasted_log_sum_exp", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "all-scalar dotted call emits exactly the undotted call" begin
        dotted = @slic (;a=1.0) begin
            y = exp.(a)
            z ~ normal(y, 1.0)
        end
        undotted = @slic (;a=1.0) begin
            y = exp(a)
            z ~ normal(y, 1.0)
        end
        @test stan_code(dotted) == stan_code(undotted)
        @test stanc_compiles(dotted)
    end
    @testset "property access still routes to getfield (not the call lane)" begin
        # `idxs.ends[1]` is surface `:.,` with a QuoteNode second arg — the
        # shape the broadcast-call check must NOT claim.
        model = @slic (;subject=[1, 1, 2, 2, 2, 3], uy=[1, 2, 3]) begin
            idxs = ntd_group_idxs(subject, uy)
            mu ~ normal(idxs.ends[1], 1)
        end
        @test transpiles(model)
        @test stanc_compiles(model)
    end
    # A matrix and a row vector used to stop here naming the undotted call; they
    # lower elementwise now (snag `dotted-call-over-fc81a4d9`, covered in
    # test/dotted_containers.jl).
    @testset "matrix and row_vector args lower elementwise" begin
        model = @slic (;M=[1.0 2.0; 3.0 4.0], w=[1.0,2.0,3.0]) begin
            rv = to_row_vector(w)
            Y = exp.(M)
            R = exp.(rv)
            z ~ normal(sum(Y) + sum(R), 1)
        end
        @test occursin("exp(M)", stan_code(model))
        @test stanc_compiles(model)
    end
    @testset "reject floor: _lpdf callee names the undotted spelling" begin
        # The loop would return a `vector` from a `_lpdf`-named function, which
        # stanc rejects — fail closed at trace time, not at stanc time.
        err = try
            stan_code(@slic (;y=[1.0,2.0], mu=[0.0,0.0]) begin
                lp = normal_lpdf.(y, mu, 1.0)
                z ~ normal(0, 1)
            end)
            nothing
        catch e
            e
        end
        @test err !== nothing
        @test occursin("undotted call `normal_lpdf(...)`", sprint(showerror, err))
    end
end

@testitem "slic: boolean-mask indexing via comparison broadcast + findall" tags=[:slic, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Stan has no boolean-mask indexing (`v[mask]`). Instead, element-wise
    # comparison on a DATA scalar array (`cmt .== 1`, cmt an `array[] int`) lowers
    # via `jbroadcasted` to a 0/1 `array[] int` mask, and `findall(mask)`
    # materialises the true-positions as a data-sized `int[sum(mask)]` array in
    # transformed data. `y[findall(cmt .== 1)]` is then ordinary integer-array
    # indexing — the mask precomputes for free (cmt is data) and one index array is
    # shared by every use at zero runtime/gradient cost. GATE ON `compiles`.
    @testset "BRM-shaped: y[findall(cmt .== 1)] ~ normal(mu[...], sd)" begin
        # `sd` is lower-bounded so any unconstrained test point maps to a valid
        # (positive) normal scale — the gradient check below must be deterministic.
        model = @slic (;n=8, cmt=[1,2,1,2,1,2,1,2], y=randn(8), mu=randn(8)) begin
            idx = findall(cmt .== 1)
            sd ~ std_normal(;lower=0.)
            y[idx] ~ normal(mu[idx], sd)
        end
        code = stan_code(model)
        # mask lowers to an int-container jbroadcasted; idx is data-sized in tdata.
        @test occursin("jbroadcasted_eq", code)
        @test occursin(r"array\[[^\]]*\] int idx = findall\(", code)
        @test occursin("y[idx] ~ normal(mu[idx]", code)
        @test stanc_compiles(model)
        # gradient-correct end to end (BridgeStan), at a fixed valid point.
        prob = instantiate(model)
        lp, g = LogDensityProblems.logdensity_and_gradient(prob, [0.4])
        @test isfinite(lp) && all(isfinite, g)
    end
    @testset "all six comparison operators broadcast to an int mask" begin
        for form in (
            :(findall(cmt .== 2)), :(findall(cmt .!= 2)), :(findall(cmt .< 2)),
            :(findall(cmt .<= 2)), :(findall(cmt .> 2)), :(findall(cmt .>= 2)),
        )
            body = Expr(:block, Expr(:(=), :idx, form), :(z::real ~ normal(0,1)))
            model = StanBlocks.stan.SlicModel(body, (;n=6, cmt=[1,2,3,1,2,3]), @__MODULE__)
            @test stanc_compiles(model)
        end
    end
    @testset "mask usable as a plain count: sum(cmt .== 1)" begin
        model = @slic (;n=6, cmt=[1,2,1,2,1,2]) begin
            k = sum(cmt .== 1)
            z::real ~ normal(0,1)
            z
        end
        @test stanc_compiles(model)
    end
    @testset "element-wise comparison on a native vector fails loudly (no silent miscompile)" begin
        # `vector .> scalar` has no int-mask lowering (only scalar arrays do); it
        # must error, never emit invalid Stan silently.
        @test_throws Exception stan_code(@slic (;n=6, x=randn(6)) begin
            idx = findall(x .> 0.5)
            z::real ~ normal(0,1)
            z
        end)
    end
    @testset "bool-type auto-sugar: y[cmt .== 1] indexes directly with the mask" begin
        # A comparison broadcast yields a `bool[n]` (a subtype of `int`), and
        # `getindex` on a `bool[n]` mask lowers to `v[findall(mask)]` — so the
        # full `y[cmt .== 1] ~ normal(mu[cmt .== 1], sd)` sugar works with no
        # explicit `findall`. The findall is HOISTED to a transformed-data binding
        # (zero per-iteration cost), and the model block is plain integer indexing.
        model = @slic (;n=8, cmt=[1,2,1,2,1,2,1,2], y=randn(8), mu=randn(8)) begin
            sd ~ std_normal(;lower=0.)
            y[cmt .== 1] ~ normal(mu[cmt .== 1], sd)
        end
        code = stan_code(model)
        @test occursin(r"array\[[^\]]*\] int boolmask_idx_\d+ = findall\(", code)   # hoisted to tdata
        @test occursin(r"y\[boolmask_idx_\d+\] ~ normal\(mu\[boolmask_idx_\d+\]", code)
        @test !occursin("findall", split(code, "model {")[2])   # NOT recomputed in the model block
        @test stanc_compiles(model)
        # Auto-sugar is numerically identical to the explicit findall form.
        explicit = @slic (;n=8, cmt=[1,2,1,2,1,2,1,2], y=randn(8), mu=randn(8)) begin
            idx = findall(cmt .== 1)
            sd ~ std_normal(;lower=0.)
            y[idx] ~ normal(mu[idx], sd)
        end
        # same data seed so the two log-densities must coincide
        Random.seed!(7); cmt=[1,2,1,2,1,2,1,2]; y=randn(8); mu=randn(8)
        ms = @slic (;n=8, cmt=cmt, y=y, mu=mu) begin
            sd ~ std_normal(;lower=0.); y[cmt .== 1] ~ normal(mu[cmt .== 1], sd)
        end
        me = @slic (;n=8, cmt=cmt, y=y, mu=mu) begin
            idx = findall(cmt .== 1); sd ~ std_normal(;lower=0.); y[idx] ~ normal(mu[idx], sd)
        end
        ps = instantiate(ms); pe = instantiate(me)
        xx = [0.3]
        @test LogDensityProblems.logdensity(ps, xx) ≈ LogDensityProblems.logdensity(pe, xx)
        g = LogDensityProblems.logdensity_and_gradient(ps, xx)[2]
        @test all(isfinite, g)
    end
    @testset "bool is an int everywhere except getindex" begin
        # sum(mask) counts, mask arithmetic stays int — `bool <: int`.
        model = @slic (;n=6, cmt=[1,2,1,2,1,2]) begin
            k = sum(cmt .== 1)          # bool[] sums as int
            m2 = (cmt .== 1) + (cmt .== 2)   # int arithmetic on masks
            z::real ~ normal(0,1)
            z
        end
        @test stanc_compiles(model)
    end
end

"""
Verify `slic: bounded one-dimensional @deffun comprehensions` in an isolated test item.
"""
@testitem "slic: bounded one-dimensional @deffun comprehensions" tags=[:slic, :shapes, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block
    # Results counted off an argument (snag stanblocks-use-r-2989df94, below).
    @deffun counted_ones(x::vector[n]) = rep_vector(1.0, length(x)) + x
    @deffun counted_flat(X::matrix[m, k]) = rep_vector(0.0, length(X))
    @testset "canonicalization preserves the comprehension/generator structure" begin
        c = StanBlocks.stan.canonical(Meta.parse("[x[i] * x[i] for i in 1:n]"))
        @test c isa StanBlocks.stan.ComprehensionExpr
        @test length(c.args) == 1
        @test c.args[1] isa StanBlocks.stan.GeneratorExpr
        @test length(c.args[1].args) == 2
        @test c.args[1].args[2] isa StanBlocks.stan.AssignmentExpr
    end

    @testset "real and int comprehensions lower to typed locals + symbolic loops" begin
        real_model = @slic (;x=[1.0, 2.0, 3.0], y=[1.0, 4.0, 9.0]) begin
            mu = comprehension_square(x)
            y ~ normal(mu, 1.0)
        end
        real_code = stan_code(real_model)
        @test occursin(r"vector\[[^]]+\] comprehension_result__lc_\d+;", real_code)
        @test occursin(r"for\(i in 1:n\)", real_code)
        @test occursin(r"comprehension_result__lc_\d+\[i\] = \(x\[i\] \* x\[i\]\)", real_code)
        @test stanc_compiles(real_model)

        int_model = @slic (;x=[1, 2, 3]) begin
            shifted = comprehension_int_shift(x)
            mu ~ normal(shifted[1], 1.0)
        end
        int_code = stan_code(int_model)
        @test occursin(r"array\[[^]]+\] int comprehension_result__lc_\d+;", int_code)
        @test stanc_compiles(int_model)
    end

    @testset "non-1 lower bound uses a dense output index" begin
        model = @slic (;x=[1.0, 2.0, 3.0, 4.0], y=[2.0, 3.0, 4.0]) begin
            mu = comprehension_slice(x, 2, 4)
            y ~ normal(mu, 1.0)
        end
        code = stan_code(model)
        @test occursin(r"for\(i in lo:hi\)", code)
        @test occursin(r"comprehension_result__lc_\d+\[\(\(i - lo\) \+ 1\)\] = x\[i\]", code)
        @test stanc_compiles(model)
    end

    comprehension_error(f) = try
        stan_code(f())
        nothing
    catch e
        sprint(showerror, e)
    end

    @testset "unsupported generator forms reject explicitly" begin
        filtered = comprehension_error() do
            @slic (;x=[-1.0, 2.0]) begin
                z = comprehension_filtered(x)
                mu ~ normal(z[1], 1.0)
            end
        end
        @test filtered !== nothing
        @test occursin("filtered generators are not supported", filtered)

        # stepped ranges stay rejected via the same (non-bounded-`lo:hi`) gate.
        stepped = comprehension_error() do
            @slic (;x=[1.0, 2.0, 3.0, 4.0]) begin
                z = comprehension_stepped(x)
                mu ~ normal(z[1], 1.0)
            end
        end
        @test stepped !== nothing
        @test occursin("bounded `lo:hi` range", stepped)
    end

    @testset "nested and chained comprehensions build ragged results" begin
        # Formerly refused; the full matrix lives in test/ragged_comprehensions.jl.
        @test stanc_compiles(@slic (;x=[1.0, 2.0]) begin
            z = comprehension_nested(x)
            mu ~ normal(sum(z[2]), 1.0)
        end)
        @test stanc_compiles(@slic (;x=[1.0, 2.0]) begin
            z = comprehension_flatten(x, 2)
            mu ~ normal(z[1], 1.0)
        end)
    end

    @testset "multi-generator comprehensions lower to N-D results" begin
        # `[x[i] + j for i in 1:n, j in 1:m]` now lowers to nested fill loops over
        # an N-D result (was rejected as "multiple generators"); real → matrix.
        real_nd = @slic (;x=[1.0, 2.0, 3.0]) begin
            M = comprehension_multiple(x, 2)
            mu ~ normal(M[1, 1], 1.0)
        end
        nd_code = stan_code(real_nd)
        @test occursin(r"matrix\[[^]]+, ?[^]]+\] comprehension_result__lc_\d+;", nd_code)
        @test occursin(r"for\(i in 1:n\)", nd_code)
        @test occursin(r"comprehension_result__lc_\d+\[i, ?j\] =", nd_code)
        @test stanc_compiles(real_nd)
    end

    @testset "value-iteration generators lower to index loops" begin
        # `[xi for xi in x]` desugars to `[x[_vi] for _vi in 1:length(x)]`.
        vec_model = @slic (;x=[1.0, 2.0, 3.0], y=6.0) begin
            w ~ std_normal(; n=2)
            z = comprehension_iter_square(x)
            y ~ normal(sum(z) + w[1], 0.5)
        end
        vcode = stan_code(vec_model)
        @test occursin(r"for\(value_index__vi_\d+ in 1:", vcode)
        @test stanc_compiles(vec_model)
        vprob = instantiate(vec_model)
        vlp, vgrad = LogDensityProblems.logdensity_and_gradient(
            vprob, fill(0.1, LogDensityProblems.dimension(vprob)))
        @test isfinite(vlp)
        @test all(isfinite, vgrad)

        # value-iteration over the EachCol view usertype: `[sum(c) for c in EachCol(X)]`.
        col_model = @slic (;X=[1.0 2.0; 3.0 4.0; 5.0 6.0], y=6.0) begin
            w ~ std_normal(; n=3)
            cs = comprehension_iter_eachcol(X)
            y ~ normal(sum(cs) + w[1], 0.5)
        end
        @test occursin("col(X", stan_code(col_model))
        @test stanc_compiles(col_model)
        cprob = instantiate(col_model)
        clp, cgrad = LogDensityProblems.logdensity_and_gradient(
            cprob, fill(0.1, LogDensityProblems.dimension(cprob)))
        @test isfinite(clp)
        @test all(isfinite, cgrad)

        # value-iteration over a ragged-data RaggedVector: `[sum(gi) for gi in g]`.
        rag_model = @slic (;g=[[1.0, 2.0, 3.0], [4.0, 5.0]], y=6.0) begin
            w ~ std_normal(; n=2)
            gs = comprehension_iter_ragged(g)
            y ~ normal(sum(gs) + w[1], 0.5)
        end
        @test stanc_compiles(rag_model)
        rprob = instantiate(rag_model)
        rlp, rgrad = LogDensityProblems.logdensity_and_gradient(
            rprob, fill(0.1, LogDensityProblems.dimension(rprob)))
        @test isfinite(rlp)
        @test all(isfinite, rgrad)
    end

    @testset "a result counted off a parameter argument is sized by its declaration" begin
        # Snag stanblocks-use-r-2989df94: inside the function the result of
        # `[xi * xi for xi in x]` is sized `num_elements(x)`. At the call site
        # that size is the argument's declared shape (`K`), never
        # `num_elements(theta)`, which Stan refuses as the size of a
        # `transformed parameters` declaration.
        on_param = @slic (; K = 3, J = 2, y = randn(3)) begin
            theta::vector[K] ~ normal(0.0, 1.0)
            A::matrix[K, J] ~ normal(0.0, 1.0)
            z = comprehension_iter_square(theta)
            u = counted_ones(theta[2:3])
            w = counted_flat(A)
            c = comprehension_iter_eachcol(A)
            y ~ normal(z + rep_vector(sum(u) + sum(w) + sum(c), K), 1.0)
        end
        code = stan_code(on_param)
        tp = stan_block(code, "transformed parameters")
        @test !occursin("num_elements(theta", tp)
        @test !occursin("num_elements(A", tp)
        @test !occursin("cols(A", tp)
        @test occursin(r"vector\[\(1 \+ \(K - 1\)\)\] z = comprehension_iter_square\(theta\);", tp)
        @test occursin(r"vector\[\(K \* J\)\] w = counted_flat\(A\);", tp)
        @test occursin(r"vector\[\(1 \+ \(J - 1\)\)\] c = comprehension_iter_eachcol\(A\);", tp)
        @test stanc_compiles(on_param)
        prob = instantiate(on_param)
        lp, grad = LogDensityProblems.logdensity_and_gradient(
            prob, fill(0.1, LogDensityProblems.dimension(prob)))
        @test isfinite(lp)
        @test all(isfinite, grad)
    end

    @testset "value-iteration for-loop with `.=` accumulation" begin
        # `for xi in x; acc .= acc + xi` desugars to `for _vi in 1:length(x)` with
        # `xi = x[_vi]`; `.=` (not `=`) is required for the accumulation itself.
        model = @slic (;y=6.0) begin
            x ~ std_normal(; n=3)
            s = for_iter_sum(x)
            y ~ normal(s, 0.5)
        end
        code = stan_code(model)
        @test occursin(r"for\(value_index__vi_\d+ in 1:", code)
        @test stanc_compiles(model)
        prob = instantiate(model)
        lp, grad = LogDensityProblems.logdensity_and_gradient(
            prob, fill(0.1, LogDensityProblems.dimension(prob)))
        @test isfinite(lp)
        @test all(isfinite, grad)
    end

    @testset "model-level comprehension remains rejected" begin
        err = comprehension_error() do
            @slic (;x=[1.0, 2.0]) begin
                z = [x[i] for i in 1:2]
                mu ~ normal(z[1], 1.0)
            end
        end
        @test err !== nothing
        @test occursin("`comprehension` control flow is not supported in @slic model bodies", err)
    end
end

"""
Verify the enumerate/zip/N-D/nested iteration-protocol extensions (devibe
`2eb42c2`): tuple-destructuring sources and multi-axis comprehensions/loops in
`@deffun` bodies, gated on `stanc_compiles` with BridgeStan lp/gradient spot
checks, plus the 3-D rejection.
"""
@testitem "slic: enumerate / zip / N-D comprehension iteration" tags=[:slic, :shapes, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    iter_error(f) = try (f(); nothing) catch e sprint(showerror, e) end

    @testset "enumerate binds (index, element)" begin
        # comprehension: index is the 1-based position (data int), element is x[i].
        m = @slic (;x=[1.0, 2.0, 3.0], y=6.0) begin
            w ~ std_normal(; n=2)
            z = iter_enum(x)
            y ~ normal(sum(z) + w[1], 0.5)
        end
        code = stan_code(m)
        @test occursin("iter_enum", code)
        @test stanc_compiles(m)
        prob = instantiate(m)
        lp, g = LogDensityProblems.logdensity_and_gradient(prob, fill(0.1, LogDensityProblems.dimension(prob)))
        @test isfinite(lp) && all(isfinite, g)

        # enumerate over the EachCol view + a for-loop accumulation form.
        col = @slic (;X=[1.0 2.0; 3.0 4.0; 5.0 6.0], y=6.0) begin
            w ~ std_normal(; n=2)
            cs = iter_enum_col(X)
            acc = iter_enum_acc(cs)
            y ~ normal(acc + w[1], 0.5)
        end
        @test occursin("col(X", stan_code(col))
        @test stanc_compiles(col)
        cprob = instantiate(col)
        clp, cg = LogDensityProblems.logdensity_and_gradient(cprob, fill(0.1, LogDensityProblems.dimension(cprob)))
        @test isfinite(clp) && all(isfinite, cg)
    end

    @testset "zip iterates parallel containers" begin
        m = @slic (;a=[1.0, 2.0, 3.0], b=[4.0, 5.0, 6.0], y=6.0) begin
            w ~ std_normal(; n=2)
            z = iter_zip(a, b)
            y ~ normal(sum(z) + w[1], 0.5)
        end
        @test occursin("iter_zip", stan_code(m))
        @test stanc_compiles(m)
        prob = instantiate(m)
        lp, g = LogDensityProblems.logdensity_and_gradient(prob, fill(0.1, LogDensityProblems.dimension(prob)))
        @test isfinite(lp) && all(isfinite, g)

        m3 = @slic (;a=[1.0, 2.0], b=[3.0, 4.0], c=[5.0, 6.0], y=6.0) begin
            w ~ std_normal(; n=2)
            z = iter_zip3(a, b, c)
            y ~ normal(sum(z) + w[1], 0.5)
        end
        @test stanc_compiles(m3)
    end

    @testset "N-D comprehensions and one-line nested loops" begin
        # real → matrix[n,m], with nested fill loops.
        nd = @slic (;x=[1.0, 2.0, 3.0], y=[4.0, 5.0], obs=6.0) begin
            w ~ std_normal(; n=2)
            M = iter_nd(x, y)
            obs ~ normal(M[1, 1] + w[1], 0.5)
        end
        ndc = stan_code(nd)
        @test occursin(r"matrix\[[^]]+, ?[^]]+\] comprehension_result__lc_\d+;", ndc)
        @test occursin(r"for\(i in 1:n\)", ndc)
        @test occursin(r"for\(j in 1:m\)", ndc)
        @test stanc_compiles(nd)
        ndprob = instantiate(nd)
        ndlp, ndg = LogDensityProblems.logdensity_and_gradient(ndprob, fill(0.1, LogDensityProblems.dimension(ndprob)))
        @test isfinite(ndlp) && all(isfinite, ndg)

        # int → array[n,m] int.
        ndi = @slic (;x=[1, 2, 3], y=[4, 5]) begin
            M = iter_nd_int(x, y)
            mu ~ normal(M[1, 1], 1.0)
        end
        @test occursin(r"array\[[^]]+, ?[^]]+\] int comprehension_result__lc_\d+;", stan_code(ndi))
        @test stanc_compiles(ndi)

        # one-line nested for-loop (statement) accumulating a matrix sum.
        nested = @slic (;X=[1.0 2.0; 3.0 4.0], obs=6.0) begin
            w ~ std_normal(; n=2)
            s = iter_nested(X)
            obs ~ normal(s + w[1], 0.5)
        end
        @test stanc_compiles(nested)
        nprob = instantiate(nested)
        nlp, ng = LogDensityProblems.logdensity_and_gradient(nprob, fill(0.1, LogDensityProblems.dimension(nprob)))
        @test isfinite(nlp) && all(isfinite, ng)
    end

    @testset "unsupported iteration shapes reject loudly" begin
        # 3-D comprehension (SLIC containers are ≤ 2-D).
        d3 = iter_error() do
            stan_code(@slic (;x=[1, 2]) begin
                M = iter_nd3(x); mu ~ normal(M[1, 1, 1], 1.0)
            end)
        end
        @test d3 !== nothing
        @test occursin("dimensional comprehensions are unsupported", d3)
    end
end

"""
Verify `return_type_of(f, args...)` exposes the existing SLIC inference table
both as a direct public query and as a computed `@deffun` type annotation.
"""
@testitem "slic: public return_type_of transpile-time query" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    scalar_rt = return_type_of(return_type_scalar, 1.0)
    vector_rt = return_type_of(return_type_vector, [1.0, 2.0, 3.0])

    @test scalar_rt isa StanBlocks.StanType
    @test sprint(show, scalar_rt) == "real"
    @test sprint(show, vector_rt) == "vector[3]"

    model = @slic (;x=[1.0, 2.0, 3.0]) begin
        y = copy_via_return_type(x)
        mu ~ std_normal()
        mu
    end
    @test check_type(model, :y, "vector")
    @test stanc_compiles(model)

    err = try
        return_type_of(ordinary_return_type_probe, 1.0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Only @deffun functions (keyword and @inline ones included) and @defsig-registered SLIC callables are supported", sprint(showerror, err))
end

"""
Verify `return_type_of(f, args...; kwargs...)` types a keyword call as a SLIC call
site does (snag `return-type-of-c-58a2f9e9`): omitted keywords take their declared
defaults, an undeclared or a missing required keyword is refused rather than
dropped, an integer that sizes the result gives the size its value, overloads are
chosen by their positional shapes, and the in-body token takes keywords too.
"""
@testitem "slic: return_type_of types keyword and @inline calls" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    x = [1.0, 2.0, 3.0]
    shown(rt) = sprint(show, rt)
    message(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end

    # Defaults, explicit values, and one keyword of two.
    @test shown(return_type_of(return_type_kw_scalar, 1.0)) == "real"
    @test shown(return_type_of(return_type_kw_scalar, 1.0; by=2.0)) == "real"
    @test shown(return_type_of(return_type_kw_pair, x)) == "vector[3]"
    @test shown(return_type_of(return_type_kw_pair, x; shift=1.0)) == "vector[3]"
    @test shown(return_type_of(return_type_kw_pair, x; by=2.0, shift=1.0)) == "vector[3]"
    @test shown(return_type_of(return_type_kw_required, x; by=2.0)) == "vector[3]"
    # An integer keyword or argument that sizes the result gives the size its value.
    @test shown(return_type_of(return_type_kw_sized, 1.0; k=4)) == "vector[4]"
    @test shown(return_type_of(return_type_int_sized, 1.0, 4)) == "vector[4]"
    # Overloads by positional shape; the untyped keyword is a scalar or a vector.
    a, b, c = [0.2, 0.5, 0.3], ones(5), ones(4, 2)
    @test shown(return_type_of(return_type_kw_shape, a, b)) == "vector[5]"
    @test shown(return_type_of(return_type_kw_shape, a, b; w=10.0)) == "vector[5]"
    @test shown(return_type_of(return_type_kw_shape, a, ones(10), c)) == "vector[10]"
    @test shown(return_type_of(return_type_kw_shape, a, ones(10), c; w=[1.0, 2.0])) == "vector[10]"
    # A function-valued argument, a closure or a named function.
    @test shown(return_type_of(return_type_kw_shape, s -> exp(-s), b, 3)) == "vector[5]"
    @test shown(return_type_of(return_type_kw_shape, exp, b, 3; w=2.0)) == "vector[5]"
    # A plain `@inline` UDF.
    @test shown(return_type_of(return_type_inline_twice, x)) == "vector[3]"

    # Keywords the call cannot take are refused, never dropped.
    @test occursin("unknown kwarg `nope`", message(() -> return_type_of(return_type_kw_pair, x; nope=1.0)))
    @test occursin("required keyword argument `by`", message(() -> return_type_of(return_type_kw_required, x)))
    @test occursin("has no keyword argument `by`", message(() -> return_type_of(return_type_vector, x; by=2.0)))

    # The in-body token takes keywords too; the queried @inline body leaves no
    # statement in the emitted function.
    model = @slic (;x=[1.0, 2.0, 3.0]) begin
        y = copy_via_keyword_return_type(x)
        mu ~ std_normal()
        mu
    end
    @test check_type(model, :y, "vector")
    code = stan_code(model)
    @test occursin("kwcall_return_type_kw_scalar(2.0, doubled[i])", code)
    @test count("2.0 * x", code) == 1
    @test stanc_compiles(model)
end

"""
Verify `slic: computed type annotations (@deffun container inference)` in an isolated test item.
"""
@testitem "slic: computed type annotations (@deffun container inference)" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # `@deffun` accepts a COMPUTED type annotation — `typeof(f(x[1]))[dims]` — in
    # both a body decl (`umap`) and the `::ret` position (`umap_r`). The output
    # container is INFERRED from `f`'s per-element return type: a `real` element →
    # native `vector[n]`, an `int` element → `array[] int` (stays int, usable as an
    # index), `real` + 2 dims → `matrix[n,n]`. So ONE definition covers both int-
    # and real-valued element functions, subsuming the separate `map`/`imap` (j*/i*)
    # variants (todo `1v94weu`, commits `03aef9c` body decls + `a11934a` `::ret`).
    # GATE ON `compiles`, NOT `transpiles` — an @deffun body can transpile yet be
    # rejected by stanc (StanBlocks primer §5 of stanblocks-use; the umap fixtures
    # are defined at module level above).
    @testset "body decl: real element → vector[n]" begin
        model = @slic (;v=[1.0,2.0,3.0]) begin
            w = umap(a -> a*2.0, v)
            mu ~ std_normal()
            mu
        end
        @test check_type(model, :w, "vector")
        @test stanc_compiles(model)
    end
    @testset "body decl: int element → array[] int (stays int, index-usable)" begin
        model = @slic (;a=[1,2,3]) begin
            b = umap(x -> x + 1, a)
            mu ~ std_normal()
            mu
        end
        code = stan_code(model)
        # int container preserved — NOT silently coerced to a real `vector`
        @test occursin(r"array\[\w*\] int (?:\w+ )?b\b", code)
        @test !occursin(r"vector\[\w*\] (?:\w+ )?b\b", code)
        @test stanc_compiles(model)
    end
    @testset "::ret form: real → vector[n], int → array[] int" begin
        mr = @slic (;v=[1.0,2.0,3.0]) begin
            w = umap_r(a -> a*2.0, v)
            mu ~ std_normal()
            mu
        end
        mi = @slic (;a=[1,2,3]) begin
            b = umap_r(x -> x + 1, a)
            mu ~ std_normal()
            mu
        end
        @test check_type(mr, :w, "vector")
        @test occursin(r"array\[\w*\] int (?:\w+ )?b\b", stan_code(mi))
        @test stanc_compiles(mr)
        @test stanc_compiles(mi)
    end
    @testset "2 dims: real element → matrix[n,n]" begin
        model = @slic (;v=[1.0,2.0,3.0]) begin
            w = umap_mat(a -> a*2.0, v)
            mu ~ std_normal()
            mu
        end
        @test check_type(model, :w, "matrix")
        @test stanc_compiles(model)
    end
    @testset "reject: annotation base must be a type token, not a value" begin
        # `rv::(x[1])[n]` — `x[1]` is a real VALUE, not a `typeof(...)` token — so
        # `_decl_computed_type` errors loudly at trace time instead of miscompiling.
        @test_throws Exception stan_code(@slic (;v=[1.0,2.0,3.0]) begin
            w = bad_computed_ann(v)
            mu ~ std_normal()
            mu
        end)
    end
end

"""
Verify `slic: typed assignment compatibility` in an isolated test item.
"""
@testitem "slic: typed assignment compatibility" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    good = @slic (;x=[1.0, 2.0, 3.0], ii=[1, 2, 3]) begin
        # Known-value equality: the literal 3 matches the data-size symbol x_n.
        direct::vector[3] = x
        symbolic = typed_assign_symbolic(x)
        computed_real = typed_assign_computed(x)
        computed_int = typed_assign_computed(ii)
        filled = bare_parameter_local_copy(x)
        widened::real = ii[1]
        mu ~ normal(sum(direct + symbolic + computed_real + filled), 1.0)
        idx = computed_int[1]
        result = mu + idx + widened
    end
    @test transpiles(good)
    @test stanc_compiles(good)
    code = stan_code(good)
    @test occursin(r"array\[\w*\] int (?:\w+ )?computed_int\b", code)

    center_bad = @slic (;x=[1.0, 2.0, 3.0]) begin
        rv = typed_assign_bad_center(x)
        mu ~ std_normal()
        mu
    end
    center_err = try
        stan_code(center_bad)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test center_err !== nothing
    @test occursin("Typed assignment", center_err)
    # The message names the types as the model spells them, not as Julia prints them.
    @test occursin(r"RHS center `\w+` is not assignable to declared center `\w+`", center_err)

    dim_bad = @slic (;x=[1.0, 2.0, 3.0]) begin
        rv = typed_assign_bad_dim(x)
        mu ~ std_normal()
        mu
    end
    dim_err = try
        stan_code(dim_bad)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test dim_err !== nothing
    @test occursin("Typed assignment", dim_err)
    @test occursin("dimension 1", dim_err)
end

@testitem "slic: integer-literal @deffun arg dimensions lower like symbolic dims" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # A `@deffun` argument declared with an integer-literal dimension
    # (`litdim_scale(x::vector[4])`) must macro-expand and lower exactly like the
    # symbolic `symdim_scale(x::vector[n])`. Before the `ensure_xlhs(::Integer)`
    # method in functions.jl, the literal dim threw `MethodError:
    # ensure_xlhs(::Int64; hidden=…)` at macro-expansion (the `make_deconstruct`
    # arg-shape deconstruction).
    litdim = @slic (; x = [1.0, 2.0, 3.0, 4.0]) begin
        y = litdim_scale(x)
        mu ~ normal(sum(y), 1.0)
        mu
    end
    symdim = @slic (; x = [1.0, 2.0, 3.0, 4.0]) begin
        y = symdim_scale(x)
        mu ~ normal(sum(y), 1.0)
        mu
    end
    @test transpiles(litdim)
    @test stanc_compiles(litdim)
    # The literal-dim UDF emits Stan byte-identical to the symbolic one modulo
    # the function name — the whole point of admitting the literal dimension.
    normname(code) = replace(code, "litdim_scale" => "F", "symdim_scale" => "F")
    @test normname(stan_code(litdim)) == normname(stan_code(symdim))
end

@testitem "slic: @deffun nested array-of-matrix signatures" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    x = reshape(collect(1.0:6.0), 2, 3)
    result = nested_matrix_result(x)
    @test size(result) == (2, 2, 3)
    @test result[1, :, :] == x
    @test result[2, :, :] == x

    nested = reshape(collect(1.0:48.0), 2, 2, 3, 4)
    @test nested_matrix_input(nested) == sum(nested[1, 1, :, :])

    function synthetic_arg(name, center, sizes)
        dims = map(sizes) do size
            StanBlocks.StanExpr(size, StanBlocks.StanType(StanBlocks.types.int))
        end
        StanBlocks.StanExpr(name, StanBlocks.StanType(center, Tuple(dims)))
    end
    function stan_render(value)
        io = IOBuffer()
        show(StanBlocks.StanIO(io), value)
        String(take!(io))
    end

    matrix_arg = synthetic_arg(:x, StanBlocks.types.matrix, (:n, :j))
    nested_arg = synthetic_arg(:x, StanBlocks.types.matrix, (:m, :two, :n, :j))
    result_udf = stan_render(StanBlocks.fundef(StanBlocks.CanonicalExpr(nested_matrix_result, matrix_arg)))
    input_udf = stan_render(StanBlocks.fundef(StanBlocks.CanonicalExpr(nested_matrix_input, nested_arg)))
    @test occursin("array[] matrix nested_matrix_result(", result_udf)
    @test occursin("real nested_matrix_input(array[, ] matrix x)", input_udf)

    code = "functions {\n$result_udf\n$input_udf\n}\nmodel {}\n"
    checked = stanc_check(code; warn_pedantic=false)
    @test checked.ok
end

@testitem "slic: typed assignment sized from a non-first signature arg" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Regression for the signature-dimension alias gap: the all-vector `_rng`
    # idiom `draws::vector[n] = to_vector(normal_rng(loc, scale))` infers its size
    # from `scale` — the SECOND `vector[n]` arg — and the alias table used to
    # record `n` only against the FIRST arg mentioning it, so the declared `n` and
    # the inferred `dims(scale)[1]` were unequatable and this threw at transpile
    # time. Both directions matter, so the negative control below is the test that
    # actually keeps the shape check honest.
    ok = @slic (;loc=[0.0, 1.0, 2.0], scale=[1.0, 1.0, 1.0]) begin
        mu ~ std_normal()
        out = typed_assign_nonfirst_rng(loc, scale)
        result = mu + out[1]
    end
    @test transpiles(ok)
    @test stanc_compiles(ok)
    code = stan_code(ok)
    @test occursin("vector[n] draws = to_vector(normal_rng(loc, scale));", code)
    # SOUNDNESS COUPLING — the point of the whole change. Accepting
    # `dims(scale)[1] == n` at trace time is only truthful because the emitted
    # function REJECTS at runtime when it is false. If that guard is ever dropped,
    # the alias must go with it, and this assertion is what says so.
    @test occursin("if (dims(scale)[1] != n) reject(", code)

    # DISTINCT signature dims stay distinct: nothing in the emitted Stan relates
    # `m` to `n`, so the shape check must still throw.
    bad = @slic (;loc=[0.0, 1.0, 2.0], scale=[1.0, 1.0, 1.0]) begin
        mu ~ std_normal()
        out = typed_assign_nonfirst_bad_rng(loc, scale)
        result = mu + out[1]
    end
    bad_err = try
        stan_code(bad)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test bad_err !== nothing
    @test occursin("Typed assignment", bad_err)
    @test occursin("dimension 1", bad_err)

    # TOKEN carve-out: a sized-token `_rng` (reached through the auto-GQ
    # predictive draw) binds its dim from the TOKEN slot, for which NO runtime
    # check is emitted — so a token occurrence must never be aliased on an
    # unchecked assumption. Every subsequent NON-token arg is guarded as usual.
    tok = @slic (;y=[0.0, 0.5, -0.5], lloq=[-3.0, -3.0, -3.0], uloq=[3.0, 3.0, 3.0]) begin
        mu ~ std_normal()
        sigma ~ std_normal()
        y ~ truncated_normal(rep_vector(mu, 3), rep_vector(exp(sigma), 3), lloq, uloq)
    end
    @test transpiles(tok)
    @test stanc_compiles(tok)
    tok_code = stan_code(tok)
    @test occursin(r"int n = anontok__\d+;", tok_code)
    @test occursin("if (dims(loc)[1] != n) reject(", tok_code)
    @test !occursin(r"anontok__\d+ != n\) reject", tok_code)
    @test !occursin(r"!= anontok__\d+\) reject", tok_code)
end

@testitem "slic: bare whole-vector local (broadcast RHS) emits unquoted size" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Regression for the inferred whole-vector-local snag: a bare (un-annotated)
    # intermediate local whose RHS is a broadcast must emit a VALID unquoted size
    # `vector[dims(a)[1]]`, not the invalid quoted `vector["dims(a)[1]"]` that
    # transpiles() accepts but stanc rejects.
    single = @slic (;yy=randn(4)) begin
        a ~ std_normal(;n=4)
        out = bare_vec_local_single(a)
        yy ~ normal(out, 1.0)
    end
    @test transpiles(single)
    @test stanc_compiles(single)
    single_code = stan_code(single)
    @test occursin("vector[dims(a)[1]]", single_code)
    @test !occursin("\"dims(", single_code)

    # Repeated dim, size sourced from a non-first arg (`c`): even here the bare
    # form works because it declares with the RHS type directly (no assertion).
    multi = @slic (;a=randn(4), b=randn(4), yy=randn(4)) begin
        c ~ std_normal(;n=4)
        out = bare_vec_local_multi(a, b, c)
        yy ~ normal(out, 1.0)
    end
    @test transpiles(multi)
    @test stanc_compiles(multi)
    @test !occursin("\"dims(", stan_code(multi))
    # A 3-site shared dim: each equal-size reject names the inference source
    # (`a`) and lists ALL three sizes (user request 2026-08-14).
    multi_functions = stan_block(stan_code(multi), "functions")
    @test occursin("inferred from `a` dim 1", multi_functions)
    @test occursin("`n` sizes: `a` dim 1 (= ", multi_functions)
    @test occursin(", `b` dim 1 (= ", multi_functions)
    @test occursin(", `c` dim 1 (= ", multi_functions)
end

@testitem "slic: composite return type deanonymizes nested element sizes" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Regression for the leaked-gensym snag: a `@deffun` returning a (named)
    # tuple whose ELEMENT sizes are calls over its own params. Those sizes live
    # in the type's `info.arg_types`; the tup/ntup's own `stan_size` is empty, so
    # deanonymization must recurse or the per-call placeholders `_arg<tok>_<i>`
    # are emitted verbatim (stanc: "Invalid character found").
    two = @slic (;subject=[1, 1, 2, 2, 2, 3], uy=[1, 2, 3]) begin
        idxs = ntd_group_idxs(subject, uy)
        mu ~ normal(idxs.ends[1], 1)
    end
    @test transpiles(two)
    two_code = stan_code(two)
    @test !occursin(r"_arg\d+_\d+", two_code)
    # The UDF-body local `tmp` names the caller's own params, not placeholders.
    @test occursin("sum(ntd_sub_lengths_ntd_filter_idxs2_eq(uy, y))", two_code)
    @test stanc_compiles(two)

    # 1-arg wrapper: the model-scope declaration carries the nested size, and an
    # unresolved placeholder there also materialised as a phantom `data` var.
    one = @slic (;subject=[1, 1, 2, 2, 2, 3]) begin
        idxs = ntd_group_idxs(subject)
        mu ~ normal(idxs.ends[1], 1)
    end
    @test transpiles(one)
    one_code = stan_code(one)
    @test !occursin(r"_arg\d+_\d+", one_code)
    @test occursin("array[ntd_prefix_n(subject)] int", one_code)
    @test stanc_compiles(one)
end

"""
Verify `slic: jmap (inference-driven element-wise map)` in an isolated test item.
"""
@testitem "slic: jmap (inference-driven element-wise map)" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # `jmap(f, x::anything[n])` maps `f` over `x`, inferring the output CONTAINER
    # from `f`'s per-element return type (`typeof(f(x[1]))`): a `real`-returning
    # `f` → `vector[n]`, an `int`-returning `f` → `array[] int`. ONE definition
    # covers both element kinds — no separate real `map` / int `imap` (prong 3,
    # commit `7279601`, decision `1mk4gqh`; enabler `03aef9c`/`a11934a`). GATE ON
    # `compiles`, NOT `transpiles` — a `@deffun` body can transpile yet stanc-REJECT.
    @testset "real f over a vector → vector[n]" begin
        model = @slic (;w=[1.0,2.0,3.0]) begin   # Vector{Float64} → Stan vector
            z = jmap(a -> a * 2.0, w)
            mu ~ std_normal()
            mu
        end
        @test check_type(model, :z, "vector")
        @test stanc_compiles(model)
    end
    @testset "int f over an int array → array[] int (container preserved)" begin
        model = @slic (;k=[3,4,5]) begin        # Vector{Int} → array[] int
            r = jmap(a -> a + 1, k)
            mu ~ std_normal()
            mu
        end
        code = stan_code(model)
        # int container preserved — NOT silently coerced to a real `vector`
        @test occursin(r"array\[\w*\] int (?:\w+ )?r\b", code)
        @test !occursin(r"vector\[\w*\] (?:\w+ )?r\b", code)
        @test stanc_compiles(model)
    end
    @testset "real f over an int array → vector[n] (element type from f, not x)" begin
        # The OUTPUT container follows `f`'s return type, not the input element
        # type: a real-returning `f` over an int array still yields a `vector`.
        model = @slic (;k=[3,4,5]) begin
            r = jmap(a -> a * 1.5, k)
            mu ~ std_normal()
            mu
        end
        @test check_type(model, :r, "vector")
        @test stanc_compiles(model)
    end
    @testset "reuse: two identical closure literals don't collide" begin
        # Regression for a closure-lift dedup/naming mismatch (fixed `harden.43kmku8o`,
        # functions.jl `sig_expr(::StanExpr2{<:types.closure})`): two DISTINCT
        # `a->a*2.0` literals get distinct closure ids → distinct Stan fn names
        # `jmap_closure_1`/`_2`, but the function-dedup key had dropped the id and
        # collapsed both to ONE definition, leaving the 2nd call site referencing
        # an undeclared `jmap_closure_2` (stanc reject). Binding the closure to a
        # name (one `:->` site → one id) was the only working form before the fix.
        model = @slic (;w=[1.0,2.0,3.0], v=[4.0,5.0,6.0]) begin
            z1 = jmap(a -> a * 2.0, w)
            z2 = jmap(a -> a * 2.0, v)
            mu ~ std_normal()
            mu
        end
        @test stanc_compiles(model)
    end
end

"""
Verify `shapes: RNG` in an isolated test item.
"""
@testitem "shapes: RNG" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "vector_std_normal_rng(n) :: vector[n]" begin
        @test stanc_compiles(@slic (;n=5, obs=randn(5)) begin
            mu     ~ std_normal(;n=n)
            obs    ~ normal(mu, 1.)
            y_rep  = vector_std_normal_rng(n)
        end)
    end
end

"""
Verify `shapes: distributions` in an isolated test item.
"""
@testitem "shapes: distributions" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @testset "normal" begin
        @test stanc_compiles(@slic (;obs=1.5) begin
            mu    ~ std_normal()
            sigma ~ std_normal(;lower=0.)
            obs   ~ normal(mu, sigma)
        end)
        @test stanc_compiles(@slic (;obs=randn(10)) begin
            mu    ~ std_normal()
            sigma ~ std_normal(;lower=0.)
            obs   ~ normal(mu, sigma)
        end)
    end
    @testset "student_t" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            mu  ~ std_normal()
            obs ~ student_t(3., mu, 1.)
        end)
    end
    @testset "cauchy" begin
        @test stanc_compiles(@slic (;obs=0.) begin
            mu  ~ std_normal()
            obs ~ cauchy(mu, 1.)
        end)
    end
    @testset "lognormal" begin
        @test stanc_compiles(@slic (;obs=1.) begin
            mu    ~ std_normal()
            sigma ~ std_normal(;lower=0.)
            obs   ~ lognormal(mu, sigma)
        end)
    end
    @testset "gamma" begin
        @test stanc_compiles(@slic (;obs=1.) begin
            alpha ~ std_normal(;lower=0.)
            beta  ~ std_normal(;lower=0.)
            obs   ~ gamma(alpha, beta)
        end)
    end
    @testset "beta" begin
        @test stanc_compiles(@slic (;obs=0.5) begin
            alpha  ~ std_normal(;lower=0.)
            beta_p ~ std_normal(;lower=0.)
            obs    ~ beta(alpha, beta_p)
        end)
    end
    @testset "exponential" begin
        @test stanc_compiles(@slic (;obs=1.) begin
            lambda ~ std_normal(;lower=0.)
            obs    ~ exponential(lambda)
        end)
    end
    @testset "uniform" begin
        @test stanc_compiles(@slic (;obs=0.5) begin
            obs ~ uniform(0., 1.)
        end)
    end
    @testset "bernoulli / bernoulli_logit" begin
        @test stanc_compiles(@slic (;obs=1) begin
            theta ~ beta(1., 1.)
            obs   ~ bernoulli(theta)
        end)
        @test stanc_compiles(@slic (;obs=1) begin
            logit_theta ~ std_normal()
            obs         ~ bernoulli_logit(logit_theta)
        end)
    end
    @testset "binomial" begin
        @test stanc_compiles(@slic (;k=3, n=10) begin
            theta ~ beta(1., 1.)
            k     ~ binomial(n, theta)
        end)
    end
    @testset "neg_binomial / neg_binomial_2" begin
        @test stanc_compiles(@slic (;obs=[2, 5, 3]) begin
            alpha ~ std_normal(;lower=0.)
            beta  ~ std_normal(;lower=0.)
            obs   ~ neg_binomial(alpha, beta)
        end)
        @test stanc_compiles(@slic (;obs=5) begin
            mu  ~ std_normal(;lower=0.)
            phi ~ std_normal(;lower=0.)
            obs ~ neg_binomial_2(mu, phi)
        end)
    end
    @testset "multi_normal" begin
        @test stanc_compiles(@slic (;obs=randn(3)) begin
            mu  ~ std_normal(;n=3)
            cov = diag_matrix(rep_vector(1., 3))
            obs ~ multi_normal(mu, cov)
        end)
    end
end

"""
Verify `regression: @deffun symbolic-size operand propagation through HOFs` in an isolated test item.
"""
@testitem "regression: @deffun symbolic-size operand propagation through HOFs" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    D = (; us=[1, 2], ut=[[0., 1.], [0., 1., 2.]], dt=[[0.], [0., 5.]])
    # double-HOF + symbolic-size core: was `tracetype not defined for (anything - anything)`
    m_hof = @slic D begin
        r = hd_sublens(hd_wrap_sym, us, ut, dt)
        p ~ normal(1.0 * sum(r), 1.0)
    end
    @test transpiles(m_hof)
    # direct (0-HOF) symbolic-size call: was an infinite-loop hang
    m_direct = @slic D begin
        idx = hd_wrap_sym(1, ut, dt)
        p ~ normal(1.0 * sum(idx), 1.0)
    end
    @test transpiles(m_direct)
    # control: concrete-size core stays clean (no regression)
    m_concrete = @slic D begin
        r = hd_sublens(hd_wrap_concrete, us, ut, dt)
        p ~ normal(1.0 * sum(r), 1.0)
    end
    @test transpiles(m_concrete)
end

"""
Verify `slic: compiler-injected fresh-result slice-fills (case-3)` in an isolated test item.
"""
@testitem "slic: compiler-injected fresh-result slice-fills (case-3)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # PARAM input: fresh result filled from a parameter → transformed parameters.
    param_model = @slic (;y=randn(3)) begin
        x ~ std_normal(;n=3)
        r = c3_freshfill(x)
        y ~ normal(r, 1.0)
    end
    @test transpiles(param_model)
    @test stanc_compiles(param_model)
    @test occursin(r"transformed parameters\s*\{[^}]*\bout__il_\d+", stan_code(param_model))

    # DATA input: fresh result filled from data → transformed data.
    data_model = @slic (;xd=randn(3)) begin
        r = c3_freshfill(xd)
        p ~ std_normal()
    end
    @test transpiles(data_model)
    @test stanc_compiles(data_model)
    @test occursin(r"transformed data\s*\{[^}]*\bout__il_\d+", stan_code(data_model))

    # NESTED INLINE: the fresh declaration is revealed only during the nested
    # re-trace, so sibling-statement lookahead cannot classify it. Its first
    # certified data fill must reset the provisional parameter qual to data.
    nested_data_model = @slic (;xd=randn(3)) begin
        r = c3_nestedfill(xd)
        p ~ std_normal()
    end
    @test transpiles(nested_data_model)
    @test stanc_compiles(nested_data_model)
    @test occursin(r"transformed data\s*\{[^}]*\bout__il_\d+", stan_code(nested_data_model))

    # QUANTITIES input: a cv-tainted parameter is predictive-only from the
    # forward pass onward, so its first fill reclassifies the fresh declaration
    # directly into generated quantities (not parameters/TP).
    cv_n = StanBlocks.stan.maybecv(:n, 3)
    quantities_model = @slic (;n=cv_n) begin
        x ~ std_normal(;n=n)
        r = c3_freshfill(x)
    end
    @test transpiles(quantities_model)
    @test stanc_compiles(quantities_model)
    quantities_code = stan_code(quantities_model)
    @test occursin(r"generated quantities\s*\{[^}]*\bout__il_\d+", quantities_code)
    @test !occursin(r"parameters\s*\{[^}]*\bout__il_\d+", quantities_code)

    # regression: inline UDF with a for-loop fill that USES the size param `n`
    # (layer-0 inline size resolution) still transpiles AND compiles.
    build_eta_model = @slic (;y=randn(20), X=randn(20,3)) begin
        alpha ~ std_normal()
        beta  ~ std_normal(;n=3)
        sigma ~ std_normal(;lower=0.)
        mu    = c3_build_eta(alpha, beta, X)
        y     ~ normal(mu, sigma)
    end
    @test transpiles(build_eta_model)
    @test stanc_compiles(build_eta_model)

    # gate: inlining a mutating helper ONTO a sampled parameter must still be rejected
    # (Stan parameters are read-only in the model block).
    reject_model = @slic (;y=randn(4)) begin
        theta ~ std_normal(;n=4)
        s = c3_set_first!(theta)
        y ~ normal(s, 1.0)
    end
    @test !transpiles(reject_model; re=false)
end

"""
Verify `slic: ragged lowering adopts a bare free parameter` in an isolated test item.
"""
@testitem "slic: ragged lowering adopts a bare free parameter" tags=[:slic, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    ragged_model = @slic (;Ks=[2, 3], y=0.2) begin
        p::simplex[Ks] ~ flat()
        y ~ normal(sum(p[1]), 1.0)
    end
    @test transpiles(ragged_model)
    @test stanc_compiles(ragged_model)
    code = stan_code(ragged_model)
    @test LogDensityProblems.dimension(instantiate(stan_model(ragged_model))) == 3

    let parameters = stan_block(code, "parameters")
        @test occursin(r"\bvector\[[^]]+\] p_free__rc_\d+;", parameters)
        @test !occursin("p_mem__rc_", parameters)
    end
    let tp = stan_block(code, "transformed parameters")
        @test occursin(r"\bvector\[[^]]+\] p_mem__rc_\d+;", tp)
        @test occursin(r"p_mem__rc_\d+\[", tp)
    end
    let model_block = stan_block(code, "model")
        @test !occursin(r"p_free__rc_\d+\s*~", model_block)
        @test occursin("y ~ normal", model_block)
    end
end

"""
Verify `slic: cert-marker read-only gate (case-3)` in an isolated test item.
"""
@testitem "slic: cert-marker read-only gate (case-3)" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # SAMPLED parameter (untyped `~`): read-only ⇒ the parameter message.
    m_param = @slic (;y=randn(4)) begin
        theta ~ std_normal(;n=4)
        s = c3_set_first!(theta)
        y ~ normal(s, 1.0)
    end
    e_param = _cert_reject_msg(m_param)
    @test e_param !== nothing
    @test occursin("parameter `theta`", e_param) && occursin("read-only", e_param)

    # SAMPLED parameter with a TYPED LHS (`theta::vector[n] ~ ...`): same reject. The
    # typed-LHS trace path builds the type differently — it must NOT leak `fresh_decl`
    # onto a sampled parameter (which would wrongly *accept* the fill).
    m_typed = @slic (;y=randn(4)) begin
        theta::vector[4] ~ std_normal()
        s = c3_set_first!(theta)
        y ~ normal(s, 1.0)
    end
    @test !transpiles(m_typed; re=false)

    # DATA input: Stan data is read-only; filling it via an inlined mutating helper
    # previously emitted invalid `xd[i] = ...` — now a clear reject (the DATA case,
    # NEW in a6bf5a3). `xd` (a signature input) has no `fresh_decl`, so the gate fires.
    m_data = @slic (;xd=randn(4)) begin
        s = c3_set_first!(xd)
        p ~ normal(s[1], 1.0)
    end
    e_data = _cert_reject_msg(m_data)
    @test e_data !== nothing
    @test occursin("`xd`", e_data) && occursin("not a fresh declaration", e_data) && occursin("data", e_data)

    # PRE-COMMITTED / derived local (`w = 2 .* theta`): its qual is committed at its
    # assignment — one-pass tracing can't un-commit it, so a later element-fill rejects
    # (the settled SSA bar, NEW in a6bf5a3). Derived-from-parameter ⇒ `:parameter` qual,
    # so the base is not `fresh_decl` and the gate fires.
    m_derived = @slic (;y=randn(4)) begin
        theta ~ std_normal(;n=4)
        w = 2.0 .* theta
        s = c3_set_first!(w)
        y ~ normal(s, 1.0)
    end
    @test !transpiles(m_derived; re=false)
end

"""
Verify `slic: compiler-injected for-loop + range fresh-result fills (case-3 C.1/C.2)` in an isolated test item.
"""
@testitem "slic: compiler-injected for-loop + range fresh-result fills (case-3 C.1/C.2)" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # C.1 PARAM: for-loop fresh fill from a parameter → loop+decl+bind in transformed parameters.
    forfill_param = @slic (;y=randn(3)) begin
        x ~ std_normal(;n=3)
        r = c3_forfill(x)
        y ~ normal(r, 1.0)
    end
    @test transpiles(forfill_param)
    @test stanc_compiles(forfill_param)
    let tp = stan_block(stan_code(forfill_param), "transformed parameters")
        @test occursin("for(", tp)             # loop emitted symbolically (not unrolled)
        @test occursin(r"\bout__il_\d+", tp)   # fresh-result decl co-located in the same block
    end
    # qual-routing guard (29c3b59): the loop must NOT land in generated quantities.
    @test !occursin("for(", stan_block(stan_code(forfill_param), "generated quantities"))

    # C.1 DATA: for-loop fresh fill from data → transformed data.
    forfill_data = @slic (;xd=randn(3)) begin
        r = c3_forfill(xd)
        p ~ std_normal()
    end
    @test transpiles(forfill_data)
    @test stanc_compiles(forfill_data)
    let td = stan_block(stan_code(forfill_data), "transformed data")
        @test occursin("for(", td)
        @test occursin(r"\bout__il_\d+", td)
    end

    # C.2 PARAM: range-indexed fresh fill from a parameter → transformed parameters,
    # base-coarse-grained (out[1:2] routes by base `out`, like a scalar fill).
    rangefill_param = @slic (;y=randn(3)) begin
        x ~ std_normal(;n=3)
        r = c3_rangefill(x)
        y ~ normal(r[1], 1.0)
    end
    @test transpiles(rangefill_param)
    @test stanc_compiles(rangefill_param)
    @test occursin(r"out__il_\d+\[1:2\]\s*=", stan_block(stan_code(rangefill_param), "transformed parameters"))

    # C.2 DATA: range-indexed fresh fill from data → transformed data.
    rangefill_data = @slic (;xd=randn(3)) begin
        r = c3_rangefill(xd)
        p ~ std_normal()
    end
    @test transpiles(rangefill_data)
    @test stanc_compiles(rangefill_data)
    @test occursin(r"out__il_\d+\[1:2\]\s*=", stan_block(stan_code(rangefill_data), "transformed data"))
end

"""
Verify `slic: mixed sampling/fill routing in compiler-owned plate loop` in an isolated test item.
"""
@testitem "slic: mixed sampling/fill routing in compiler-owned plate loop" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_plate_router_model)
    @test stanc_compiles(c3_plate_router_model)
    code = stan_code(c3_plate_router_model)
    # The sub-model's own data `obs`, `n` is the call's: `routed_obs`, `routed_n`.
    @test occursin("int routed_n;", stan_block(code, "data")) && !occursin(r"\bint n;", code)

    let parameters = stan_block(code, "parameters")
        @test occursin("vector[routed_n] routed_plate_x", parameters)
        @test occursin("vector[routed_n] routed_plate_y", parameters)
        @test occursin("real routed_plate_flat", parameters)
        @test !occursin("routed_plate_rv", parameters)
    end
    let td = stan_block(code, "transformed data")
        @test occursin("for(routed_plate_i in 1:routed_n)", td)
        @test occursin("routed_plate_data_copy[routed_plate_i] = routed_obs[routed_plate_i]", td)
    end
    let tp = stan_block(code, "transformed parameters")
        @test occursin("for(routed_plate_i in 1:routed_n)", tp)
        @test occursin("routed_plate_rv[routed_plate_i] =", tp)
    end
    let model_block = stan_block(code, "model")
        @test occursin("for(routed_plate_i in 1:routed_n)", model_block)
        @test occursin("routed_plate_x[routed_plate_i] ~ normal", model_block)
        @test occursin("routed_plate_y[routed_plate_i] ~ normal", model_block)
        @test occursin("routed_obs[routed_plate_i] ~ normal", model_block)
        @test !occursin("routed_plate_rv[routed_plate_i] =", model_block)
    end
    let gq = stan_block(code, "generated quantities")
        @test occursin("vector[routed_n] routed_plate_prior", gq)
        @test occursin("for(routed_plate_i in 1:routed_n)", gq)
        @test occursin("routed_plate_prior[routed_plate_i] = normal_rng", gq)
    end
end

"""
Regression (snag plate-untyped-ve-819ecfff): an UNTYPED fresh `~` cell whose
ELEMENTWISE family broadcasts over vector-shaped arguments
(`yj ~ normal(hvec, 1.0)`, `hvec::vector[T]`) infers a `vector[T]` sampled shape
— identical to the typed `yj::vector[T]` spelling and to the joint families
(`multi_normal`/`dirichlet`), instead of being mis-typed SCALAR and silently
emitting stanc-invalid Stan wherever consumed. Guards both the plate collection
and a consumed top-level binding, plus the non-regression of scalar-argument and
scalar-sample (`categorical`) families.
"""
@testitem "slic: untyped vector-shaped elementwise ~ infers the broadcast shape" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # 1. Plate, prior-only: untyped cell collects as matrix[T, S] and stanc-passes,
    #    byte-identically to the typed spelling (the annotation was purely ergonomic).
    untyped = @slic (; S = 3, T = 4) begin
        hvec ~ normal(0.0, 1.0; n = T)
        yy ~ plate(; outer = (S,)) do j
            yj ~ normal(hvec, 1.0)
            yj
        end
    end
    typed = @slic (; S = 3, T = 4) begin
        hvec ~ normal(0.0, 1.0; n = T)
        yy ~ plate(; outer = (S,)) do j
            yj::vector[T] ~ normal(hvec, 1.0)
            yj
        end
    end
    @test transpiles(untyped)
    @test stanc_compiles(untyped)
    @test stan_code(untyped) == stan_code(typed)
    @test occursin("matrix[T, S] yy_yj", stan_code(untyped))

    # 2. Top-level, consumed downstream (yj reaches a likelihood → a vector param).
    toplevel = @slic (; T = 4, w = 0.5) begin
        hvec ~ normal(0.0, 1.0; n = T)
        yj ~ normal(hvec, 1.0)
        w ~ normal(sum(yj), 1.0)
    end
    @test transpiles(toplevel)
    @test stanc_compiles(toplevel)
    @test occursin(r"vector\[T\] yj", stan_block(stan_code(toplevel), "parameters"))

    # 3. No over-widening: a scalar-argument family stays scalar.
    scalar = @slic (;) begin
        z ~ normal(0.0, 1.0)
        return z
    end
    @test stanc_compiles(scalar)
    @test occursin("real z", stan_code(scalar))

    # 4. No false-widening: `categorical` samples a scalar `int` from a vector
    #    argument — only the DRAW shape drives inference, not an argument's shape.
    cat = @slic (; K = 3) begin
        theta::simplex[K] ~ dirichlet(rep_vector(1.0, K))
        c ~ categorical(theta)
        return c
    end
    @test stanc_compiles(cat)
    @test occursin("int c", stan_code(cat))
end

"""
Verify `slic: public plate() do-block emitter` in an isolated test item.
"""
@testitem "slic: public plate() do-block emitter" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # 1. Scalar-per-cell plate with a live per-cell likelihood → vector result.
    doblock = @slic (; y = randn(6), mu0 = 0.5) begin
        sigma ~ normal(0.0, 1.0; lower = 0.0)
        theta ~ plate(y; outer = (6,)) do yi
            t ~ normal(mu0, 1.0)              # fresh per-cell param (mu0 captured)
            yi ~ normal(t, sigma)             # observation on the sliced input
            t                                 # cell output → theta[i]
        end
    end
    @test transpiles(doblock)
    @test stanc_compiles(doblock)
    let code = stan_code(doblock)
        params = stan_block(code, "parameters")
        @test occursin("vector[6] theta_t", params)    # fresh cell-local, namespaced under `theta`
        @test occursin(r"real<lower=0\.0> sigma", params)
        @test !occursin("theta;", params)              # theta is a fill, not a param (theta_t is the cell)
        # Nothing downstream consumes `theta`, so its return fill is a prior-only
        # assignment: it lands in generated quantities (off the gradient tape),
        # exactly as an unconsumed whole-variable assignment would — the
        # per-cell sample it reads is a parameter regardless (the likelihood
        # reaches it), and generated quantities can read parameters.
        @test strip(stan_block(code, "transformed parameters")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin("vector[6] theta;", gq)
        @test occursin(r"theta\[plate_i\w*\] = theta_t\[plate_i", gq)
        mb = stan_block(code, "model")
        @test occursin(r"theta_t\[plate_i\w*\] ~ normal\(mu0", mb)
        @test occursin(r"y\[plate_i\w*\] ~ normal\(theta_t\[plate_i", mb)
    end
    # sampler dims = sigma + t[6]; theta is a deterministic fill, not a dim.
    @test LogDensityProblems.dimension(instantiate(doblock)) == 7

    # 2. Vector-per-cell plate (BRM #1): typed fresh `vector[K]` param + typed
    #    vector cell output, each collected as `matrix[K, N]` (cells in columns).
    vec_cell = @slic (; n_series = 8) begin
        L::cholesky_factor_corr[6] ~ lkj_corr_cholesky(2.0)   # shared, captured
        tau::vector[6] ~ normal(0.0, 1.0; lower = 0.0)        # shared, captured
        b::matrix[6, n_series] ~ plate(; outer = (n_series,)) do s
            z::vector[6] ~ std_normal()                       # fresh per-cell vector
            diag_pre_multiply(tau, L) * z                     # vector[6] cell output
        end
    end
    @test transpiles(vec_cell)
    @test stanc_compiles(vec_cell)
    let code = stan_code(vec_cell)
        # No likelihood anywhere: a prior-predictive program. The shared `L`/`tau`
        # draws, the hoisted invariant, the per-column cell re-draw and the
        # collected `b` all lower to generated quantities; nothing is sampled.
        @test strip(stan_block(code, "parameters")) == "{\n}"
        @test strip(stan_block(code, "transformed parameters")) == "{\n}"
        @test strip(stan_block(code, "model")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin("matrix[6, n_series] b_z;", gq)         # per-cell vector → matrix column
        @test occursin("matrix[6, n_series] b;", gq)
        @test occursin("vector[6] tau = lower_conditioning_vector_normal_rng(6, 0.0, 0.0, 1.0);", gq)
        # LICM: `diag_pre_multiply(tau, L)` does not depend on the cell, so the
        # emitter binds it ONCE before the compiler-owned loop rather than
        # re-evaluating it per cell — in whichever block the plate lands. Snag
        # benchmarked-brm-20aa0361 measured ~2x per-gradient on a 1000-group
        # correlated random effect purely from where this landed (the fitted
        # case is pinned by `slic: plate hoists loop-invariant cell-body
        # expressions`).
        @test occursin(r"matrix\[6, 6\] b__pl_inv\d+ = diag_pre_multiply\(tau, L\);", gq)
        @test occursin(r"b\[:, plate_i\w*\] = \(b__pl_inv\d+ \* b_z\[:, plate_i", gq)
        # …and the loop itself is left with no copy of the invariant.
        let li = findfirst("for(", gq)
            @test li !== nothing && !occursin("diag_pre_multiply", gq[first(li):end])
        end
        @test occursin(r"b_z\[:, plate_i\w*\] = std_normal_vector_rng\(6\);", gq)  # re-drawn per column
    end
    @test LogDensityProblems.dimension(instantiate(vec_cell)) == 0

    # 3. A FULLY prior-only dead plate (no likelihood anywhere AND its output
    #    unused) is a prior-predictive program: the WHOLE plate — its fresh
    #    per-cell sample, the collected result and the compiler-owned loop — lowers
    #    to generated quantities together with everything it reads, so
    #    `parameters {}` and `model {}` are EMPTY and the program is a
    #    `fixed_param` simulator. Two earlier states of this test are history:
    #    before aef6a42 the sample was GQ-lowered while the return fill stayed in
    #    transformed parameters (stanc: "Identifier w not in scope"); aef6a42 then
    #    pinned the sample as a PARAMETER instead, which made a likelihood-free
    #    program sample its prior with NUTS (snag prior-predictive-7e463983). The
    #    fill now follows its sources to GQ. `stanc_compiles` guards the scope
    #    half; the block assertions guard the routing half.
    priordead = @slic (;) begin
        tau ~ normal(0.0, 1.0; lower = 0.0)
        z ~ plate(; outer = (4,)) do i
            w ~ normal(0.0, tau)              # fresh per-cell param — re-drawn in GQ
            w                                 # cell output → z[i] (also GQ)
        end
    end
    @test transpiles(priordead)
    @test stanc_compiles(priordead)
    let code = stan_code(priordead)
        @test strip(stan_block(code, "parameters")) == "{\n}"
        @test strip(stan_block(code, "transformed parameters")) == "{\n}"
        @test strip(stan_block(code, "model")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        # tau's USER bound is a truncation of its prior: the re-draw goes through
        # the `truncated` rejection sampler, never a bare `normal_rng(0, 1)`.
        @test occursin("real tau = lower_conditioning_normal_rng(0.0, 0.0, 1.0);", gq)
        @test occursin("vector[4] z_w;", gq)
        @test occursin("vector[4] z;", gq)
        @test occursin(r"z_w\[plate_i\w*\] = normal_rng\(0\.0, tau\);", gq)
        @test occursin(r"z\[plate_i\w*\] = z_w\[plate_i", gq)
    end
    # Zero sampler dimensions: the whole program is generated quantities.
    @test LogDensityProblems.dimension(instantiate(priordead)) == 0

    # 4. Control: the moment the plate output feeds a likelihood, the fresh
    #    sample is a parameter and the return fill lands in transformed
    #    parameters — the prior-only lowering above does not disturb the common
    #    (non-dead) path.
    priorlive = @slic (; obs = randn(4)) begin
        tau ~ normal(0.0, 1.0; lower = 0.0)
        z ~ plate(; outer = (4,)) do i
            w ~ normal(0.0, tau)
            w
        end
        obs ~ normal(z, 1.0)
    end
    @test transpiles(priorlive)
    @test stanc_compiles(priorlive)
    let code = stan_code(priorlive)
        @test occursin("vector[4] z_w", stan_block(code, "parameters"))
        @test occursin("vector[4] z", stan_block(code, "transformed parameters"))
        @test occursin(r"obs ~ normal\(z", stan_block(code, "model"))
    end
    @test LogDensityProblems.dimension(instantiate(priorlive)) == 5
end

"""
A closure literal inside a plate cell captures what any other reference in the
cell reads: a cell-local value's element of its promoted carrier, not the whole
carrier. The lifted `ode_rk45` right-hand side therefore takes the cell's scalar,
threaded as a trailing solver argument; it used to take the `vector` carrier,
which stanc rejected.
"""
@testitem "slic: a closure in a plate cell captures the cell's element" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    m = @slic (; ts = [0.5, 1.0], obs = [0.55, 0.35]) begin
        ke ~ lognormal(0.0, 0.5)
        eta ~ normal(rep_vector(0.0, 2), 0.3)
        pred ~ plate(; outer = 2) do i
            ke_i = ke * exp(eta[i])
            selected = to_vector(ode_rk45((t, y) -> -ke_i * y, rep_vector(1.0, 1), 0.0, to_array_1d(ts))[:, 1])
            obs[i] ~ normal(selected[1], 0.1)
            selected
        end
    end
    @test transpiles(m)
    @test stanc_compiles(m)
    code = stan_code(m)
    @test occursin(r"vector closure_\d+\(real t, vector y, real pred_ke_i\)", stan_block(code, "functions"))
    @test occursin(r"ode_rk45\(closure_\d+, [^;]*, pred_ke_i\[plate_i__pl_\d+\]\)", code)
end

"""
An ODE solver returns `array[] vector`. Plate collects that deterministic local
with the plate axes prepended, then indexes those axes to recover the original
trajectory inside the cell before selecting a state.
"""
@testitem "slic: plate collects an ODE array-vector cell local" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    @deffun plate_array_vector_rhs(t::real, y::vector[ny], ke::real)::vector[ny] = begin
        dy::vector[ny]
        dy[1] = -ke * y[1]
        dy
    end

    data = (; ts = [0.5, 1.0], obs = [0.55, 0.35])
    raw_local = @slic data begin
        ke ~ lognormal(0.0, 0.5)
        pred ~ plate(; outer = 2) do i
            pd_pred_trajectory = ode_rk45_tol(
                plate_array_vector_rhs,
                rep_vector(1.0 * i, 1),
                0.0,
                to_array_1d(ts),
                1.0e-6,
                1.0e-6,
                100_000,
                ke,
            )
            selected = to_vector(pd_pred_trajectory[:, 1])
            obs[i] ~ normal(selected[1], 0.1)
            selected
        end
    end
    @test transpiles(raw_local)
    @test stanc_compiles(raw_local)
    raw_code = stan_code(raw_local)
    raw_tp = stan_block(raw_code, "transformed parameters")
    @test occursin("array[2, ts_n] vector[1] pred_pd_pred_trajectory;", raw_tp)
    @test occursin(r"pred_pd_pred_trajectory\[plate_i__pl_\d+\] = ode_rk45_tol\(", raw_tp)
    @test occursin(r"to_vector\(pred_pd_pred_trajectory\[plate_i__pl_\d+\]\[:, 1\]\)", raw_code)

    raw_result = @slic data begin
        ke ~ lognormal(0.0, 0.5)
        trajectories ~ plate(; outer = 2) do i
            ode_rk45_tol(
                plate_array_vector_rhs,
                rep_vector(1.0 * i, 1),
                0.0,
                to_array_1d(ts),
                1.0e-6,
                1.0e-6,
                100_000,
                ke,
            )
        end
        obs ~ normal(to_vector(trajectories[1][:, 1]), 0.1)
    end
    @test transpiles(raw_result)
    @test stanc_compiles(raw_result)
    @test occursin(
        "array[2, ts_n] vector[1] trajectories;",
        stan_block(stan_code(raw_result), "transformed parameters"),
    )

    multi_axis = @slic (; ts = data.ts) begin
        ke ~ lognormal(0.0, 0.5)
        pred ~ plate(; outer = (2, 2)) do i, j
            trajectory = ode_rk45_tol(
                plate_array_vector_rhs,
                rep_vector(1.0 * (i + j), 1),
                0.0,
                to_array_1d(ts),
                1.0e-6,
                1.0e-6,
                100_000,
                ke,
            )
            to_vector(trajectory[:, 1])
        end
    end
    @test transpiles(multi_axis)
    @test stanc_compiles(multi_axis)
    # Likelihood-free, so the carrier fill routes to generated quantities
    # (§28: the return fill lands where a likelihood can read it, else GQ).
    @test occursin(
        "array[2, 2, ts_n] vector[1] pred_trajectory;",
        stan_block(stan_code(multi_axis), "generated quantities"),
    )

    inline_selection = @slic data begin
        ke ~ lognormal(0.0, 0.5)
        pred ~ plate(; outer = 2) do i
            selected = to_vector(ode_rk45_tol(
                plate_array_vector_rhs,
                rep_vector(1.0 * i, 1),
                0.0,
                to_array_1d(ts),
                1.0e-6,
                1.0e-6,
                100_000,
                ke,
            )[:, 1])
            obs[i] ~ normal(selected[1], 0.1)
            selected
        end
    end
    @test transpiles(inline_selection)
    @test stanc_compiles(inline_selection)
end

"""
Torsten's functor event solvers (`pmx_solve_rk45`/`bdf`/`adams` and the coupled
`pmx_solve_{onecpt,twocpt}_{rk45,bdf}`) call the right-hand side with Torsten's
fixed signature `f(t, y, theta, x_r, x_i)` (coupled: `f(t, y, y_pk, theta, x_r,
x_i)`), not Stan's variadic ODE one, so the `@deffun` must be emitted at exactly
that signature and named in the solver's function slot. Snag
`torsten-functor-96ddfe89`. A closure capturing values is emitted as a generated
adapter at that signature: the captures are packed onto the end of `theta`
(autodiff reals), `x_r` (data reals) and `x_i` (ints) and re-read in its body.
The Torsten stanc and BridgeStan halves run only where the fleet Torsten build is
provisioned (`~/.local/opt/torsten`).
"""
@testitem "slic: Torsten functor pmx solvers emit the fixed-signature RHS" tags=[:slic, :stanc, :bridgestan, :torsten] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, torsten_make_args

    @deffun begin
        pmx_test_theta(cl::real, v::real, ka::real)::real[3] = begin
            th::real[3]
            th[1] = cl
            th[2] = v
            th[3] = ka
            th
        end
        pmx_test_rhs(t::real, y::vector[n], theta::real[k], x_r::real[m], x_i::int[l])::vector[n] = begin
            dy::vector[n]
            dy[1] = -theta[3] * y[1]
            dy[2] = theta[3] * y[1] - theta[1] / theta[2] * y[2]
            dy
        end
        # `y' = K y` for the same one-compartment system, for `pmx_solve_linode`.
        pmx_test_K(cl::real, v::real, ka::real)::matrix[2, 2] = begin
            K = rep_matrix(0.0, 2, 2)
            K[1, 1] = -ka
            K[2, 1] = ka
            K[2, 2] = -cl / v
            K
        end
        # `pmx_test_rhs` with its parameters as trailing arguments, which Torsten's
        # stanc refuses as a right-hand side; a short closure calls it.
        pmx_test_rhs_v(t::real, y::vector[n], cl::real, v::real, ka::real)::vector[n] = begin
            dy::vector[n]
            dy[1] = -ka * y[1]
            dy[2] = ka * y[1] - cl / v * y[2]
            dy
        end
        # Effect compartment driven by the closed-form central amount `y_pk[2]`.
        pmx_test_effect_rhs(t::real, y::vector[n], y_pk::vector[p], theta::real[k], x_r::real[m], x_i::int[l])::vector[n] = begin
            dy::vector[n]
            dy[1] = theta[4] * (y_pk[2] - y[1])
            dy
        end
    end

    time = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.5, 16.0, 24.0]
    N = length(time)
    data = Dict{Symbol,Any}(
        :time => time, :amt => [100.0; zeros(N - 1)], :rate => zeros(N),
        :ii => [12.0; zeros(N - 1)], :evid => [1; zeros(Int, N - 1)],
        :cmt => [1; fill(2, N - 1)], :addl => [1; zeros(Int, N - 1)],
        :ss => zeros(Int, N), :obs => collect(2:N),
        :y => [0.6, 1.0, 1.4, 1.5, 1.0, 1.9, 1.4, 0.6],
        :xrm => ones(N, 1), :xi => ones(Int, N, 1), :wt => 70.0, :nt => 1,
    )
    pk_model(call) = StanBlocks.SlicModel(quote
        cl ~ lognormal(log(5.0), 0.5)
        v ~ lognormal(log(50.0), 0.5)
        ka ~ lognormal(log(1.2), 0.5)
        sigma ~ exponential(10.0)
        ta = to_array_1d(time)
        aa = to_array_1d(amt)
        ra = to_array_1d(rate)
        ia = to_array_1d(ii)
        th = pmx_test_theta(cl, v, ka)
        the = to_array_1d(append_row(to_vector(th), 0.7))
        xr = to_array_2d(xrm)
        x = $call
        cp = to_vector(x[2, :]) / v
        y ~ lognormal(log(cp[obs]), sigma)
    end, copy(data), @__MODULE__)

    rhs_sig = r"vector pmx_test_rhs\(\s*real t,\s*vector y,\s*array\[\] real theta,\s*array\[\] real x_r,\s*array\[\] int x_i\s*\)"
    effect_sig = r"vector pmx_test_effect_rhs\(\s*real t,\s*vector y,\s*vector y_pk,\s*array\[\] real theta,\s*array\[\] real x_r,\s*array\[\] int x_i\s*\)"
    # `pmx_test_rhs` as a closure that captures the parameter `ka`, the data real
    # `wt` and the data int `nt` (`wt / 70.0` and `nt` are both 1 here).
    closure_rhs = :((t, yy, tht, xrr, xii) -> begin
        dy = rep_vector(0.0, 2)
        dy[1] = -ka * yy[1]
        dy[2] = ka * yy[1] - nt * tht[1] / (tht[2] * wt / 70.0) * yy[2]
        dy
    end)
    effect_closure = :((t, yy, ypk, tht, xrr, xii) -> rep_vector(ka * (ypk[2] - yy[1]) * wt / 70.0, 1))
    cases = Pair{String,Any}[
        "rk45" => :(pmx_solve_rk45(pmx_test_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th)),
        "rk45+theta-tol" => :(pmx_solve_rk45(pmx_test_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            1e-8, 1e-8, 100000)),
        "bdf+tol" => :(pmx_solve_bdf(pmx_test_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            rep_array(1.0, 2), rep_array(0.0, 2), 1e-8, 1e-8, 100000)),
        "adams+x_r/x_i" => :(pmx_solve_adams(pmx_test_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            rep_array(1.0, 2), rep_array(0.0, 2), xr, xi)),
        "linode" => :(pmx_solve_linode(ta, aa, ra, ia, evid, cmt, addl, ss,
            pmx_test_K(cl, v, ka), rep_array(1.0, 2), rep_array(0.0, 2))),
        "onecpt_effcpt" => :(pmx_solve_onecpt_effcpt(ta, aa, ra, ia, evid, cmt, addl, ss, the)),
        "onecpt_rk45" => :(pmx_solve_onecpt_rk45(pmx_test_effect_rhs, 1, ta, aa, ra, ia, evid, cmt, addl, ss,
            the, rep_array(1.0, 3), rep_array(0.0, 3))),
        "twocpt_bdf" => :(pmx_solve_twocpt_bdf(pmx_test_effect_rhs, 1, ta, aa, ra, ia, evid, cmt, addl, ss,
            to_array_1d(append_row(append_row(to_vector(th), 1.0), the[4])), rep_array(1.0, 4), rep_array(0.0, 4))),
        "closure" => :(pmx_solve_rk45($closure_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th)),
        "closure+x_r/x_i+tol" => :(pmx_solve_adams($closure_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            rep_array(1.0, 2), rep_array(0.0, 2), xr, xi, 1e-8, 1e-8, 100000)),
        "closure+per-event theta" => :(pmx_solve_bdf($closure_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss,
            rep_array(th, size(ta)))),
        "closure coupled" => :(pmx_solve_onecpt_rk45($effect_closure, 1, ta, aa, ra, ia, evid, cmt, addl, ss,
            th, rep_array(1.0, 3), rep_array(0.0, 3))),
        "short closure" => :(pmx_solve_rk45((t, yy) -> pmx_test_rhs_v(t, yy, cl, v, ka), 2,
            ta, aa, ra, ia, evid, cmt, addl, ss)),
        "short closure+data+tol" => :(pmx_solve_bdf((t, yy) -> nt * pmx_test_rhs_v(t, yy, cl, v * wt / 70.0, ka), 2,
            ta, aa, ra, ia, evid, cmt, addl, ss, rep_array(1.0, 2), rep_array(0.0, 2), 1e-8, 1e-8, 100000)),
        "short closure without captures" => :(pmx_solve_adams((t, yy) -> -0.1 * yy, 2,
            ta, aa, ra, ia, evid, cmt, addl, ss)),
        "short coupled" => :(pmx_solve_onecpt_rk45((t, yy, ypk) -> rep_vector(ka * (ypk[2] - yy[1]), 1), 1,
            ta, aa, ra, ia, evid, cmt, addl, ss, th, rep_array(1.0, 3), rep_array(0.0, 3))),
    ]
    codes = Dict(label => stan_code(pk_model(call)) for (label, call) in cases)

    # The RHS is emitted once, at Torsten's fixed signature, and named in the
    # solver's function slot — no captures or trailing parameters are threaded.
    for label in ("rk45", "rk45+theta-tol", "bdf+tol", "adams+x_r/x_i")
        @test occursin(rhs_sig, stan_block(codes[label], "functions"))
        @test occursin(r"matrix\[2, time_n\] x = pmx_solve_(rk45|bdf|adams)\(\s*pmx_test_rhs,\s*2,", codes[label])
    end
    @test occursin(r"pmx_solve_adams\([^;]*,\s*xr,\s*xi\s*\)", codes["adams+x_r/x_i"])
    # The coupled solvers return the closed-form PK compartments plus nOde.
    @test occursin(effect_sig, stan_block(codes["onecpt_rk45"], "functions"))
    @test occursin(r"matrix\[\(2 \+ 1\), time_n\] x = pmx_solve_onecpt_rk45\(\s*pmx_test_effect_rhs,\s*1,", codes["onecpt_rk45"])
    @test occursin(r"matrix\[\(3 \+ 1\), time_n\] x = pmx_solve_twocpt_bdf\(", codes["twocpt_bdf"])
    @test occursin("matrix[2, time_n] x = pmx_solve_linode(", codes["linode"])
    @test occursin("matrix[3, time_n] x = pmx_solve_onecpt_effcpt(", codes["onecpt_effcpt"])

    # A capturing closure becomes an adapter at Torsten's signature. Its captures
    # ride the end of `theta` (the parameter `ka`), `x_r` (the data real `wt`)
    # and `x_i` (the data int `nt`); the adapter re-reads them and re-binds the
    # closure's own `theta` to the leading part.
    adapter_sig = r"vector closure_\d+\(\s*real t,\s*vector yy,\s*array\[\] real theta_ext,\s*array\[\] real x_r_ext,\s*array\[\] int x_i_ext\s*\)"
    for label in ("closure", "closure+x_r/x_i+tol", "closure+per-event theta")
        fns = stan_block(codes[label], "functions")
        @test occursin(adapter_sig, fns)
        @test occursin("int theta_end = (size(theta_ext) - 1);", fns)
        @test occursin("tht = theta_ext[1:theta_end];", fns)
        @test occursin("real ka = theta_ext[(theta_end + 1)];", fns)
        @test occursin("real wt = x_r_ext[(x_r_end + 1)];", fns)
        @test occursin("int nt = x_i_ext[(x_i_end + 1)];", fns)
        @test occursin(r"matrix\[2, time_n\] x = pmx_solve_(rk45|adams|bdf)\(\s*closure_\d+,\s*2,", codes[label])
    end
    # Without `x_r`/`x_i` in the call, Torsten's defaults `biovar = 1`, `tlag = 0`
    # are inserted to reach them, and the data captures repeat once per event.
    @test occursin(r"append_array\(th, to_array_1d\(\[ka\]'\)\),\s*rep_array\(1\.0, 2\),\s*rep_array\(0\.0, 2\),\s*rep_array\(to_array_1d\(\[wt\]'\), size\(ta\)\),\s*rep_array\(rep_array\(nt, 1\), size\(ta\)\)\s*\)", codes["closure"])
    # The call's own per-event rows are extended, and its tolerances stay last.
    @test occursin(r"pmx_append_each\(xr, to_array_1d\(\[wt\]'\)\),\s*pmx_append_each\(xi, rep_array\(nt, 1\)\),\s*1\.0e-8,\s*1\.0e-8,\s*100000\s*\)", codes["closure+x_r/x_i+tol"])
    @test occursin(r"array\[, \] real pmx_append_each\(", stan_block(codes["closure+x_r/x_i+tol"], "functions"))
    @test occursin(r"array\[, \] int pmx_append_each\(", stan_block(codes["closure+x_r/x_i+tol"], "functions"))
    @test occursin("pmx_append_each(rep_array(th, size(ta)), to_array_1d([ka]'))", codes["closure+per-event theta"])
    # A coupled solver forwards no `x_r`/`x_i`, so its data real rides `theta` too.
    coupled_fns = stan_block(codes["closure coupled"], "functions")
    @test occursin(r"vector closure_\d+\(\s*real t,\s*vector yy,\s*vector ypk,\s*array\[\] real theta_ext,\s*array\[\] real xrr,\s*array\[\] int xii\s*\)", coupled_fns)
    @test occursin(r"x = pmx_solve_onecpt_rk45\(\s*closure_\d+,\s*1,[^;]*append_array\(th, to_array_1d\(\[wt, ka\]'\)\)", codes["closure coupled"])

    # A short closure `(t, y)` takes everything else by capture, and the ODE
    # family's call then omits `theta`: the packed captures are all of it. A
    # `@deffun` with trailing parameters is called through one.
    short_sig(theta, x_r, x_i) = Regex(string(raw"vector closure_\d+\(\s*real t,\s*vector yy,\s*array\[\] real ",
        theta, raw",\s*array\[\] real ", x_r, raw",\s*array\[\] int ", x_i, raw"\s*\)"))
    short_fns = stan_block(codes["short closure"], "functions")
    @test occursin(short_sig("theta_ext", "x_r", "x_i"), short_fns)
    @test occursin("return pmx_test_rhs_v(t, yy, cl, v, ka);", short_fns)
    @test occursin(r"vector pmx_test_rhs_v\(", short_fns)
    @test occursin(r"x = pmx_solve_rk45\(\s*closure_\d+,\s*2,\s*ta,[^;]*,\s*ss,\s*to_array_1d\(\[cl, v, ka\]'\)\s*\);", codes["short closure"])
    @test occursin(short_sig("theta_ext", "x_r_ext", "x_i_ext"), stan_block(codes["short closure+data+tol"], "functions"))
    @test occursin(r"ss,\s*to_array_1d\(\[cl, v, ka\]'\),\s*rep_array\(1\.0, 2\),\s*rep_array\(0\.0, 2\),\s*rep_array\(to_array_1d\(\[wt\]'\), size\(ta\)\),\s*rep_array\(rep_array\(nt, 1\), size\(ta\)\),\s*1\.0e-8,\s*1\.0e-8,\s*100000\s*\)", codes["short closure+data+tol"])
    # Without captures the adapter still supplies Torsten's slots. Torsten refuses
    # an empty `theta`, so it gets a one-element placeholder.
    @test occursin(short_sig("theta", "x_r", "x_i"), stan_block(codes["short closure without captures"], "functions"))
    @test occursin(r"ss,\s*rep_array\(0\.0, 1\)\s*\);", codes["short closure without captures"])
    # A coupled solver keeps `theta`: its closed-form PK compartments read it.
    @test occursin(r"vector closure_\d+\(\s*real t,\s*vector yy,\s*vector ypk,\s*array\[\] real theta_ext,", stan_block(codes["short coupled"], "functions"))
    @test occursin(r"x = pmx_solve_onecpt_rk45\(\s*closure_\d+,\s*1,[^;]*,\s*ss,\s*append_array\(th, to_array_1d\(\[ka\]'\)\),\s*rep_array\(1\.0, 3\)", codes["short coupled"])

    refusal(f) = try
        f()
        nothing
    catch err
        sprint(showerror, err)
    end
    # refused: Torsten forwards no `x_i` to a coupled solver's right-hand side
    # and its `theta` is real, so an int capture has no slot to ride.
    coupled_int = refusal(() -> stan_code(pk_model(:(pmx_solve_onecpt_rk45(
        (t, yy, ypk, tht, xrr, xii) -> rep_vector(nt * (ypk[2] - yy[1]), 1), 1, ta, aa, ra, ia,
        evid, cmt, addl, ss, th, rep_array(1.0, 3), rep_array(0.0, 3))))))
    @test !isnothing(coupled_int) && occursin("captures the int `nt`", coupled_int)
    # refused: the adapter re-reads each capture from the end of `theta`/`x_r`/`x_i`
    # inside a Stan function, which cannot see a data size (decision `1fp6sdv`,
    # prong `sizes`); capturing the elements as scalars is the supported form.
    data_size = refusal(() -> stan_code(pk_model(:(pmx_solve_rk45(
        (t, yy) -> -(ka * y[1]) * yy, 2, ta, aa, ra, ia, evid, cmt, addl, ss)))))
    @test !isnothing(data_size) && occursin("captures `y` of type `vector`, whose size is not a literal", data_size)
    # refused: a `(t, y)` closure cannot read the per-event `x_r`/`x_i` the call
    # passes, and silently dropping the caller's data would hide the mistake.
    short_data = refusal(() -> stan_code(pk_model(:(pmx_solve_rk45(
        (t, yy) -> -ka * yy, 2, ta, aa, ra, ia, evid, cmt, addl, ss,
        rep_array(1.0, 2), rep_array(0.0, 2), xr, xi)))))
    @test !isnothing(short_data) && occursin("cannot read the `x_r`/`x_i`", short_data)
    # refused: Torsten calls the right-hand side as `(t, y, theta, x_r, x_i)` and its
    # stanc refuses trailing arguments, so a `@deffun` taking other arguments has no
    # method for that call; it is called through a closure (decision `1fp6sdv`,
    # prong `variadic`) instead of reaching stanc as an undeclared identifier.
    variadic = refusal(() -> stan_code(pk_model(:(pmx_solve_rk45(pmx_test_rhs_v, 2,
        ta, aa, ra, ia, evid, cmt, addl, ss, th)))))
    @test !isnothing(variadic) && occursin("`pmx_test_rhs_v` has no method for Torsten's call", variadic)

    # Inside a plate cell a capture reads the cell's element of a cell-local value.
    plate_model = StanBlocks.SlicModel(quote
        cl ~ lognormal(log(5.0), 0.5)
        v ~ lognormal(log(50.0), 0.5)
        ka ~ lognormal(log(1.2), 0.5)
        sigma ~ exponential(10.0)
        eta ~ normal(rep_vector(0.0, 2), 0.3)
        ta = to_array_1d(time)
        aa = to_array_1d(amt)
        ra = to_array_1d(rate)
        ia = to_array_1d(ii)
        pred ~ plate(; outer = 2) do i
            ka_i = ka * exp(eta[i])
            cp = to_vector(pmx_solve_rk45((t, yy) -> pmx_test_rhs_v(t, yy, cl, v, ka_i), 2,
                ta, aa, ra, ia, evid, cmt, addl, ss)[2, :]) / v
            ypeak[i] ~ lognormal(log(cp[3]), sigma)
            cp
        end
    end, merge(copy(data), Dict{Symbol,Any}(:ypeak => [1.4, 1.1])), @__MODULE__)
    plate_code = stan_code(plate_model)
    @test occursin("real pred_ka_i = theta_ext[(theta_end + 3)];", stan_block(plate_code, "functions"))
    @test occursin(r"to_array_1d\(\[cl, v, pred_ka_i\[plate_i__pl_\d+\]\]'\)", plate_code)

    mktempdir() do tmp
        legacy = joinpath(tmp, "torsten-legacy")
        matched = joinpath(tmp, "torsten-matched")
        mkpath(legacy)
        mkpath(joinpath(matched, "bridgestan", "src"))
        legacy_root = realpath(legacy)
        matched_root = realpath(matched)
        expected_legacy = [
            "STAN_THREADS=true",
            "STAN=$legacy_root/cmdstan/stan/",
            "MATH=$legacy_root/cmdstan/stan/lib/stan_math/",
            "STANC=$legacy_root/cmdstan/bin/stanc",
        ]
        expected_matched = [
            "STAN_THREADS=true",
            "STAN=$matched_root/cmdstan/stan/",
            "MATH=$matched_root/cmdstan/stan/lib/stan_math/",
            "STANC=$matched_root/cmdstan/bin/stanc",
            "SRC=$matched_root/bridgestan/src/",
        ]
        @test torsten_make_args(legacy) == expected_legacy
        @test torsten_make_args(matched) == expected_matched
        if !Sys.iswindows()
            link = joinpath(tmp, "torsten")
            symlink(legacy, link)
            @test torsten_make_args(link) == expected_legacy
            rm(link)
            symlink(matched, link)
            @test torsten_make_args(link) == expected_matched
        end
    end

    torsten = joinpath(homedir(), ".local/opt/torsten")
    if !isdir(torsten)
        @test_skip "Torsten build not provisioned at $torsten"
    else
        torsten = realpath(torsten)
        tstanc = joinpath(torsten, "cmdstan/bin/stanc")
        for (label, code) in (codes..., "plate" => plate_code)
            result = withenv("STANC_PATH" => tstanc) do
                stanc_check(code; warn_pedantic=false)
            end
            result.ok || @info "Torsten stanc rejected $label" result.output
            @test result.ok
        end

        # The same one-compartment model through the ODE solver and the
        # closed-form one: log density and gradient agree to solver tolerance.
        make_args = torsten_make_args(torsten)
        ode = instantiate(pk_model(:(pmx_solve_rk45(pmx_test_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            rep_array(1.0, 2), rep_array(0.0, 2), 1e-10, 1e-10, 1000000))); make_args)
        closed = instantiate(pk_model(:(pmx_solve_onecpt(ta, aa, ra, ia, evid, cmt, addl, ss, th))); make_args)
        @test LogDensityProblems.dimension(ode) == LogDensityProblems.dimension(closed) == 4
        # The capturing closure solves the same system as `pmx_test_rhs`, with
        # `ka`, `wt` and `nt` read back from `theta`, `x_r` and `x_i`.
        closure = instantiate(pk_model(:(pmx_solve_rk45($closure_rhs, 2, ta, aa, ra, ia, evid, cmt, addl, ss, th,
            1e-10, 1e-10, 1000000))); make_args)
        # The short form packs `theta` as `[cl, v, ka]`, which is exactly `th`.
        short = instantiate(pk_model(:(pmx_solve_rk45((t, yy) -> pmx_test_rhs_v(t, yy, cl, v, ka), 2,
            ta, aa, ra, ia, evid, cmt, addl, ss, rep_array(1.0, 2), rep_array(0.0, 2), 1e-10, 1e-10, 1000000))); make_args)
        @test LogDensityProblems.dimension(closure) == LogDensityProblems.dimension(short) == 4
        for q in ([0.1, -0.2, 0.05, -0.3], [-0.3, 0.2, 0.4, 0.1])
            lo, go = LogDensityProblems.logdensity_and_gradient(ode, q)
            lc, gc = LogDensityProblems.logdensity_and_gradient(closed, q)
            lf, gf = LogDensityProblems.logdensity_and_gradient(closure, q)
            ls, gs = LogDensityProblems.logdensity_and_gradient(short, q)
            @test lo ≈ lc atol=1e-6
            @test go ≈ gc atol=1e-5
            @test lf ≈ lo atol=1e-6
            @test gf ≈ go atol=1e-5
            @test ls ≈ lo atol=1e-12
            @test gs ≈ go atol=1e-12
        end
    end
end

@testitem "slic: plate context stops at registered UDF bodies" tags=[:slic, :plate, :ragged, :stanc, :descriptor] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    @test transpiles(c3_plate_udf_model)
    @test stanc_compiles(c3_plate_udf_model)
    code = stan_code(c3_plate_udf_model)

    # UDF locals remain function-local.  Flattening the UDF into the plate cell
    # would instead promote these names into outer per-cell storage.
    functions = stan_block(code, "functions")
    @test occursin("real log_CL = (log_Vc + log_k10);", functions)
    @test occursin("vector[dims(x)[1]] locs = (x .* exp(log_CL));", functions)
    @test !occursin("pk_loc_log_CL", code)
    @test !occursin("pk_loc_locs", code)

    # The source-level workaround does transpile, but changes the program: UDF
    # locals become model outputs with per-cell storage.  Keep that measurable
    # cost pinned so the supported form stays the registered UDF call.
    @test transpiles(c3_plate_udf_flat_model)
    flat_code = stan_code(c3_plate_udf_flat_model)
    @test occursin("pk_loc_log_CL", flat_code)
    @test occursin("pk_loc_locs", flat_code)

    descriptor = stan_descriptor(c3_plate_udf_model; name=:plate_udf)
    outputs = Dict(output.name => output for output in descriptor.outputs)
    @test outputs[:ys_gen].source == :ys
    @test outputs[:ys_likelihood].source == :ys
end

"""
Verify `slic: plate hoists loop-invariant cell-body expressions` in an isolated test
item. The cell body is emitted INSIDE the compiler-owned `for` loop, so anything in
it that does not depend on the cell — `diag_pre_multiply(tau, L)`, `rep_vector(0., K)`
— used to be re-evaluated and re-AD-taped `prod(outer)` times per gradient. Snag
`benchmarked-brm-20aa0361` measured that at 1.99x (non-centered) and 1.48x (centered)
per-gradient on a BRM correlated random effect with `n_groups=1000, K=5`, purely from
where the emitter put the expression: binding the SAME scale to a local by hand
before the plate already emitted the fast form. These assertions pin the automatic
version — and, just as importantly, pin that it changes nothing observable: the
hoisted spelling and the hand-hoisted spelling must agree to the bit on `lp` and on
every gradient component.

The complementary NEGATIVE coverage lives in `slic: public plate promotes
called-submodel bindings`: both submodel fixtures there are called with fully
cell-invariant arguments, and their internal samples must nonetheless stay per-cell
(`vector[6] theta_cell_z`, `matrix[k, n] theta_cell_z`) — a `~`-bearing submodel call
is never lifted, however invariant its arguments look.
"""
@testitem "slic: plate hoists loop-invariant cell-body expressions" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # 1. NON-CENTERED (BRM `ranef_correlated`): the scale is written inline in the
    #    cell body. It must be bound once before the loop, and the result must be
    #    indistinguishable from writing that binding by hand.
    # Every model here observes `obs ~ normal(b[:, 1], 1.0)`: without a likelihood
    # the whole plate is a prior-predictive program and lowers to generated
    # quantities (the hoist included, off the tape), which is not what these
    # transformed-parameters assertions are about.
    obs3 = [0.1, -0.2, 0.3]
    inline_nc = @slic (; n_terms = 3, n_groups = 5, obs = obs3) begin
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(2.0)
        tau::vector[n_terms] ~ normal(0.0, 1.0; lower = 0.0)
        b::matrix[n_terms, n_groups] ~ plate(; outer = (n_groups,)) do g
            z::vector[n_terms] ~ std_normal()
            diag_pre_multiply(tau, L) * z
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    hoisted_nc = @slic (; n_terms = 3, n_groups = 5, obs = obs3) begin
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(2.0)
        tau::vector[n_terms] ~ normal(0.0, 1.0; lower = 0.0)
        S = diag_pre_multiply(tau, L)                 # the hand-hoisted spelling
        b::matrix[n_terms, n_groups] ~ plate(; outer = (n_groups,)) do g
            z::vector[n_terms] ~ std_normal()
            S * z
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    @test transpiles(inline_nc)
    @test stanc_compiles(inline_nc)
    let tp = stan_block(stan_code(inline_nc), "transformed parameters")
        # `tau`/`L` are parameters, so the hoist is parameter-qualified and lands in
        # `transformed parameters` — the same block the hand-hoisted spelling uses.
        @test occursin(r"matrix\[n_terms, n_terms\] b__pl_inv\d+ = diag_pre_multiply\(tau, L\);", tp)
        @test occursin(r"b\[:, plate_i\w*\] = \(b__pl_inv\d+ \* b_z\[:, plate_i", tp)
        let li = findfirst("for(", tp)
            @test li !== nothing && !occursin("diag_pre_multiply", tp[first(li):end])
        end
    end

    # 2. CENTERED: BOTH arguments of the per-cell `multi_normal_cholesky` are
    #    cell-invariant. `rep_vector(0.0, n_terms)` is data-qualified, so it hoists
    #    all the way to `transformed data` (evaluated once ever, never taped); the
    #    scale is parameter-qualified and stops at `transformed parameters`. The
    #    direct sample is then emitted ONCE against an `array[n_groups]
    #    vector[n_terms]` carrier, so Stan pays the shared Cholesky log determinant
    #    once instead of once per group. The public plate result remains the same
    #    `matrix[n_terms,n_groups]`; only its internal sampled carrier changes.
    inline_c = @slic (; n_terms = 3, n_groups = 5, obs = obs3) begin
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(2.0)
        tau::vector[n_terms] ~ normal(0.0, 1.0; lower = 0.0)
        b::matrix[n_terms, n_groups] ~ plate(; outer = (n_groups,)) do g
            bc::vector[n_terms] ~ multi_normal_cholesky(rep_vector(0.0, n_terms), diag_pre_multiply(tau, L))
            bc
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    hoisted_c = @slic (; n_terms = 3, n_groups = 5, obs = obs3) begin
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(2.0)
        tau::vector[n_terms] ~ normal(0.0, 1.0; lower = 0.0)
        mu0 = rep_vector(0.0, n_terms)
        S = diag_pre_multiply(tau, L)
        b::matrix[n_terms, n_groups] ~ plate(; outer = (n_groups,)) do g
            bc::vector[n_terms] ~ multi_normal_cholesky(mu0, S)
            bc
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    @test transpiles(inline_c)
    @test stanc_compiles(inline_c)
    let code = stan_code(inline_c)
        @test occursin("array[n_groups] vector[n_terms] b_bc;",
                       stan_block(code, "parameters"))
        @test occursin(r"vector\[n_terms\] b__pl_inv\d+ = rep_vector\(0\.0, n_terms\);",
                       stan_block(code, "transformed data"))
        @test occursin(r"matrix\[n_terms, n_terms\] b__pl_inv\d+ = diag_pre_multiply\(tau, L\);",
                       stan_block(code, "transformed parameters"))
        let mb = stan_block(code, "model")
            @test occursin(r"b_bc ~ multi_normal_cholesky\(b__pl_inv\d+, b__pl_inv\d+\);", mb)
            @test !occursin(r"b_bc\[", mb)
            @test !occursin("for(", mb)
            @test !occursin("rep_vector", mb)
            @test !occursin("diag_pre_multiply", mb)
        end
        let tp = stan_block(code, "transformed parameters")
            @test occursin(r"b\[:, plate_i\w*\] = b_bc\[plate_i\w*\];", tp)
            @test !occursin("multi_normal_cholesky", tp)
        end
    end

    # 3. A hoist must be a pure code MOTION: identical `lp` and identical gradient.
    #    Both spellings declare `L`, `tau` and the plate carrier in the same order,
    #    so one unconstrained draw feeds both.
    for (a, b) in ((inline_nc, hoisted_nc), (inline_c, hoisted_c))
        pa, pb = instantiate(a), instantiate(b)
        @test LogDensityProblems.dimension(pa) == LogDensityProblems.dimension(pb)
        theta = randn(Xoshiro(20361), LogDensityProblems.dimension(pa))
        lpa, ga = LogDensityProblems.logdensity_and_gradient(pa, theta)
        lpb, gb = LogDensityProblems.logdensity_and_gradient(pb, theta)
        @test lpa == lpb
        @test ga == gb
    end

    # 4. PASS A: a cell-invariant ASSIGNMENT written inside the cell body is lifted
    #    WHOLE — one shared `matrix[n_terms, n_terms]`, not an `n_groups`-wide
    #    per-cell collection plus a fill loop.
    passA = @slic (; n_terms = 3, n_groups = 5, obs = obs3) begin
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(2.0)
        tau::vector[n_terms] ~ normal(0.0, 1.0; lower = 0.0)
        b::matrix[n_terms, n_groups] ~ plate(; outer = (n_groups,)) do g
            S = diag_pre_multiply(tau, L)             # invariant, but written per-cell
            z::vector[n_terms] ~ std_normal()
            S * z
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    @test transpiles(passA)
    @test stanc_compiles(passA)
    let tp = stan_block(stan_code(passA), "transformed parameters")
        @test occursin("matrix[n_terms, n_terms] b_S = diag_pre_multiply(tau, L);", tp)
        @test !occursin("matrix[n_terms, n_groups] b_S", tp)   # NOT collected per cell
        @test !occursin("b_S[:, plate_i", tp)                  # NOT filled per cell
        @test occursin(r"b\[:, plate_i\w*\] = \(b_S \* b_z\[:, plate_i", tp)
    end

    # 5. NEGATIVE CONTROL: a cell-VARYING cell body is emitted exactly as before —
    #    nothing is bound outside the loop.
    varying = @slic (; y = randn(4)) begin
        sigma ~ normal(0.0, 1.0; lower = 0.0)
        theta ~ plate(y; outer = (4,)) do yi
            t ~ normal(0.0, 1.0)
            yi ~ normal(t, sigma)
            sigma * t                                 # depends on the cell
        end
    end
    @test transpiles(varying)
    @test stanc_compiles(varying)
    @test !occursin("__pl_inv", stan_code(varying))

    # 6. The collapse is semantic, not "one sample + return" syntax alone.
    #    A cell-varying multivariate argument must keep the matrix carrier and
    #    indexed loop, and a vectorised UNIVARIATE family is outside this pass.
    obs2 = [0.1, -0.2]
    varying_mv = @slic (; scales = ones(4), n_terms = 2, obs = obs2) begin
        b::matrix[n_terms, length(scales)] ~ plate(scales; outer = length(scales)) do s
            bc::vector[n_terms] ~ multi_normal_cholesky(
                rep_vector(0.0, n_terms),
                diag_matrix(rep_vector(s, n_terms)),
            )
            bc
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    iid_uni = @slic (; n_groups = 4, n_terms = 2, obs = obs2) begin
        b::matrix[n_terms, n_groups] ~ plate(; outer = n_groups) do g
            z::vector[n_terms] ~ normal(0.0, 1.0)
            z
        end
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    for (m, carrier) in ((varying_mv, "b_bc"), (iid_uni, "b_z"))
        @test transpiles(m)
        @test stanc_compiles(m)
        code = stan_code(m)
        @test occursin(Regex(raw"matrix\[n_terms, [^]]+\] " * carrier * ";"),
                       stan_block(code, "parameters"))
        @test occursin(Regex(carrier * raw"\[:, plate_i\w*\] ~"), stan_block(code, "model"))
        @test !occursin(Regex(raw"array\[[^]]+\] vector\[n_terms\] " * carrier * ";"), code)
    end

    # 7. A plate inside a called submodel resolves its local dimensions and
    #    flattened names before the same vectorised sample is emitted at root.
    @slic centered_plate(k::int, n::int, mu::vector[k], S::matrix[k,k]) = begin
        b::matrix[k, n] ~ plate(; outer = n) do g
            bc::vector[k] ~ multi_normal_cholesky(mu, S)
            bc
        end
        return b
    end
    called = @slic (; n_terms = 2, n_groups = 4, obs = obs2) begin
        mu = rep_vector(0.0, n_terms)
        S::matrix[n_terms,n_terms] = diag_matrix(rep_vector(1.0, n_terms))
        b ~ centered_plate(n_terms, n_groups, mu, S)
        obs ~ normal(b[:, 1], 1.0)                    # a likelihood keeps the plate on the gradient tape
    end
    @test transpiles(called)
    @test stanc_compiles(called)
    let code = stan_code(called)
        @test occursin("array[n_groups] vector[n_terms] b_b_bc;",
                       stan_block(code, "parameters"))
        @test occursin(r"b_b_bc ~ multi_normal_cholesky\(mu, S\);",
                       stan_block(code, "model"))
        @test occursin(r"b_b\[:, b_plate_i\w*\] = b_b_bc\[b_plate_i\w*\];",
                       stan_block(code, "transformed parameters"))
    end
end

"""
Verify `slic: multiple plates reuse cell-local names hygienically` in an isolated
test item. Two sequential independent plates that each use the SAME fresh cell-local
name (`z ~ std_normal()`) must scope hygienically into two INDEPENDENT parameter
carriers, not collide. Before the multiple-plate-l snag fix the second plate's
discovery saw the first plate's leaked `z` and rejected `z ~ …` as "LHS bound to a
parameter-qualified value". Regression for the BRM crossed-effects use case.
"""
@testitem "slic: multiple plates reuse cell-local names hygienically" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # BRM crossed-effects shape: two grouping factors, each its own plate, both
    # using the natural fresh cell-local name `z`, then a JOINT likelihood.
    crossed = @slic (; y = [0.2, -0.1, 0.3, 0.0], subject = [1, 1, 2, 2], item = [1, 2, 1, 2]) begin
        b_subject ~ plate(; outer = (2,)) do s
            z ~ std_normal()
            z
        end
        b_item ~ plate(; outer = (2,)) do i
            z ~ std_normal()
            z
        end
        y ~ normal(b_subject[subject] + b_item[item], 1.0)
    end
    @test transpiles(crossed)
    @test stanc_compiles(crossed)
    let params = stan_block(stan_code(crossed), "parameters")
        # Two INDEPENDENT carriers, each namespaced under its plate's result name.
        @test occursin(r"vector\[2\] b_subject_z;", params)
        @test occursin(r"vector\[2\] b_item_z;", params)
    end
    let mb = stan_block(stan_code(crossed), "model")
        @test occursin(r"b_subject_z\[plate_i\w*\] ~ std_normal", mb)
        @test occursin(r"b_item_z\[plate_i\w*\] ~ std_normal", mb)
        @test occursin(r"y ~ normal\(\(b_subject\[subject\] \+ b_item\[item\]\)", mb)
    end
    # Independence at the sampler: 2 + 2 = 4 scalar dims (the two vector[2]
    # carriers), b_subject/b_item are deterministic transformed-parameter fills.
    @test LogDensityProblems.dimension(instantiate(crossed)) == 4

    # Same hygiene must reach a CALLED submodel's internal fresh name: two plates
    # bound to the same direct name `cell`, each calling the same submodel whose
    # internal fresh name is `z`, must not collide.
    @slic mp_ncp(k::int) = begin
        z::vector[k] ~ std_normal()
        return z
    end
    crossed_sub = @slic (; a = 1.0) begin
        g1 ~ plate(; outer = (2,)) do s
            cell ~ mp_ncp(3)
            cell
        end
        g2 ~ plate(; outer = (2,)) do s
            cell ~ mp_ncp(3)
            cell
        end
        # Each plate result is a matrix[3, 2] with one column per cell, so cell 1
        # is the column `g1[:, 1]`. A bare `g1[1]` is untyped: Julia reads it as one
        # element and Stan as row 1, and an untyped value used inside `sum` fails
        # at trace time.
        a ~ normal(sum(g1[:, 1]) + sum(g2[:, 1]), 1.0)
    end
    @test transpiles(crossed_sub)
    @test stanc_compiles(crossed_sub)
    let params = stan_block(stan_code(crossed_sub), "parameters")
        @test occursin(r"matrix\[3, 2\] g1_cell_z;", params)
        @test occursin(r"matrix\[3, 2\] g2_cell_z;", params)
    end

    # Ragged cell-locals reusing the same name across plates stay independent too.
    crossed_ragged = @slic (; K = [2, 3, 4], y = 0.3) begin
        r1 ~ plate(; outer = length(K)) do g
            z::vector[K[g]] ~ std_normal()
            z
        end
        r2 ~ plate(; outer = length(K)) do g
            z::vector[K[g]] ~ std_normal()
            z
        end
        y ~ normal(sum(r1[1]) + sum(r2[2]), 1.0)
    end
    @test transpiles(crossed_ragged)
    @test stanc_compiles(crossed_ragged)
end

"""
Verify `slic: public plate promotes called-submodel bindings` in an isolated test item.
"""
@testitem "slic: public plate promotes called-submodel bindings" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_plate_submodel_model)
    @test stanc_compiles(c3_plate_submodel_model)
    code = stan_code(c3_plate_submodel_model)

    let parameters = stan_block(code, "parameters")
        # Submodel-internal `z` is namespaced under the plate result `theta` via
        # the direct binding `cell` (`theta` + `cell` + `z`).
        @test occursin("vector[6] theta_cell_z", parameters)
        @test occursin("real<lower=0.0> sigma", parameters)
    end
    let tp = stan_block(code, "transformed parameters")
        @test occursin(r"theta_cell_shifted\[plate_i__pl_\d+\]\s*=", tp)
        @test occursin(r"theta_cell\[plate_i__pl_\d+\]\s*=", tp)
        # The collected `theta` feeds nothing (the likelihood reads the cell), so
        # its return fill is prior-only and lands in generated quantities.
        @test !occursin(r"theta\[plate_i__pl_\d+\]\s*=", tp)
    end
    @test occursin(r"theta\[plate_i__pl_\d+\]\s*=\s*theta_cell\[plate_i__pl_\d+\]", stan_block(code, "generated quantities"))
    let model_block = stan_block(code, "model")
        @test occursin(r"theta_cell_z\[plate_i__pl_\d+\]\s*~\s*std_normal", model_block)
        @test occursin(r"y\[plate_i__pl_\d+\]\s*~\s*normal\(theta_cell\[plate_i__pl_\d+\]", model_block)
    end

    @test transpiles(c3_plate_vector_submodel_model)
    @test stanc_compiles(c3_plate_vector_submodel_model)
    vector_code = stan_code(c3_plate_vector_submodel_model)
    # This model has no likelihood at all: a prior-predictive program, so the
    # promoted submodel vector parameter re-draws per column in generated
    # quantities and the collected result is filled there too.
    @test strip(stan_block(vector_code, "parameters")) == "{\n}"
    @test strip(stan_block(vector_code, "model")) == "{\n}"
    let gq = stan_block(vector_code, "generated quantities")
        @test occursin("matrix[k, n] theta_cell_z", gq)
        @test occursin(r"theta_cell_z\[:, plate_i__pl_\d+\]\s*=\s*std_normal_vector_rng\(k\)", gq)
        @test occursin(r"theta\[:, plate_i__pl_\d+\]\s*=\s*theta_cell\[:, plate_i__pl_\d+\]", gq)
    end
    # …and with a likelihood on the result it is the sampled matrix parameter.
    vector_fit = Base.merge(c3_plate_vector_submodel_model, quote
        obs ~ normal(theta[:, 1], 1.0)
    end)(; obs = [0.1, -0.2])
    let fit_code = stan_code(vector_fit)
        @test occursin("matrix[k, n] theta_cell_z", stan_block(fit_code, "parameters"))
        @test occursin(r"theta_cell_z\[:, plate_i__pl_\d+\]\s*~\s*std_normal", stan_block(fit_code, "model"))
        @test occursin(r"theta\[:, plate_i__pl_\d+\]\s*=\s*theta_cell\[:, plate_i__pl_\d+\]", stan_block(fit_code, "transformed parameters"))
    end
end

"""
Verify `slic: public plate emits N-dimensional outer loops` in an isolated test item.
"""
@testitem "slic: public plate emits N-dimensional outer loops" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_plate_outer_int_model)
    @test stanc_compiles(c3_plate_outer_int_model)
    int_code = stan_code(c3_plate_outer_int_model)
    @test occursin("vector[4] theta_z", stan_block(int_code, "parameters"))
    # The collected `theta` feeds no likelihood (the cell does), so its fill is a
    # generated quantity in every shape below; the sample stays a parameter.
    @test occursin("vector[4] theta;", stan_block(int_code, "generated quantities"))
    @test occursin(r"for\(plate_i__pl_\d+ in 1:4\)", stan_block(int_code, "model"))

    @test transpiles(c3_plate_outer_2d_scalar_model)
    @test stanc_compiles(c3_plate_outer_2d_scalar_model)
    scalar2_code = stan_code(c3_plate_outer_2d_scalar_model)
    @test occursin("matrix[2, 3] theta_z", stan_block(scalar2_code, "parameters"))
    @test occursin("matrix[2, 3] theta;", stan_block(scalar2_code, "generated quantities"))
    let model_block = stan_block(scalar2_code, "model")
        @test occursin(r"for\(plate_i1__pl_\d+ in 1:2\)", model_block)
        @test occursin(r"for\(plate_i2__pl_\d+ in 1:3\)", model_block)
        @test occursin(r"y\[plate_i1__pl_\d+, plate_i2__pl_\d+\]\s*~\s*normal", model_block)
        @test occursin(r"theta_z\[plate_i1__pl_\d+, plate_i2__pl_\d+\]\s*~\s*normal", model_block)
    end

    @test transpiles(c3_plate_outer_2d_vector_model)
    @test stanc_compiles(c3_plate_outer_2d_vector_model)
    vector2_code = stan_code(c3_plate_outer_2d_vector_model)
    @test occursin("array[3] matrix[k, 2] theta_z", stan_block(vector2_code, "parameters"))
    @test occursin("array[3] matrix[k, 2] theta;", stan_block(vector2_code, "generated quantities"))
    @test occursin(
        r"theta_z\[plate_i2__pl_\d+, :, plate_i1__pl_\d+\]\s*~\s*std_normal",
        stan_block(vector2_code, "model"),
    )

    @test transpiles(c3_plate_outer_3d_scalar_model)
    @test stanc_compiles(c3_plate_outer_3d_scalar_model)
    scalar3_code = stan_code(c3_plate_outer_3d_scalar_model)
    @test occursin("array[4] matrix[2, 3] theta_z", stan_block(scalar3_code, "parameters"))
    @test occursin(
        r"theta_z\[plate_i3__pl_\d+, plate_i1__pl_\d+, plate_i2__pl_\d+\]\s*~\s*normal",
        stan_block(scalar3_code, "model"),
    )

    @test transpiles(c3_plate_outer_4d_scalar_model)
    @test stanc_compiles(c3_plate_outer_4d_scalar_model)
    scalar4_code = stan_code(c3_plate_outer_4d_scalar_model)
    @test occursin("array[4, 5] matrix[2, 3] theta_z", stan_block(scalar4_code, "parameters"))
    @test occursin(
        r"theta_z\[plate_i3__pl_\d+, plate_i4__pl_\d+, plate_i1__pl_\d+, plate_i2__pl_\d+\]\s*~\s*normal",
        stan_block(scalar4_code, "model"),
    )

    @test !transpiles(@slic (;) begin
        theta ~ plate(; outer=()) do i
            i
        end
    end; re=false)
    @test !transpiles(@slic (;) begin
        theta ~ plate(; outer=(2, 3)) do i
            i
        end
    end; re=false)
end

"""
Verify `slic: plate positionals must match their outer axis lengths` in an isolated test item.

Regression for snag `slic-plate-with-94c68761`: a positional whose length
provably differs from its outer axis (or from a sibling positional) is
ill-typed — cell `g` silently read element `g` of the longer vector (BRM's
`gr()` plate read ROW strata instead of GROUP strata, posterior off by 0.0033
with no warning), while a shorter one emitted a Stan runtime out-of-bounds.
`_plate_check_iterable_lengths` (forward.jl) resolves each side to a concrete
Integer from traced type `value`s and errors on PROVEN mismatch only, naming
the plate, the positional, and both lengths.
"""
@testitem "slic: plate positionals must match their outer axis lengths" tags=[:slic, :plate] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    # --- NEGATIVE: proven mismatches error, naming plate/positional/lengths --
    # The snag: length-6 positional into `outer=(n_groups,)` with n_groups=4.
    m_long = @slic (; stratum=[1, 2, 1, 2, 1, 2], n_groups=4) begin
        theta ~ plate(stratum; outer=(n_groups,)) do s
            mu ~ normal(0.0, 1.0)
            mu + s
        end
    end
    @test !transpiles(m_long; re=false)
    @test occursin("plate `theta`", errmsg(m_long))
    @test occursin("positional `stratum` (param `s`) has length 6", errmsg(m_long))
    @test occursin("`outer=(n_groups,)` needs 4 cells", errmsg(m_long))

    # The exact reported shape: an indexed expression as the positional.
    m_indexed = @slic (;
        stratum_idx=[10, 20, 30, 40, 50, 60],
        group_idx=[1, 2, 3, 4, 1, 2],
        n_groups=4,
    ) begin
        theta ~ plate(stratum_idx[group_idx]; outer=(n_groups,)) do s
            mu ~ normal(0.0, 1.0)
            mu + s
        end
    end
    @test !transpiles(m_indexed; re=false)
    @test occursin("positional `stratum_idx[group_idx]`", errmsg(m_indexed))
    @test occursin("has length 6", errmsg(m_indexed))

    # A SHORTER positional also errors (was: Stan runtime out-of-bounds).
    m_short = @slic (; v=[1, 2], n=4) begin
        theta ~ plate(v; outer=(n,)) do s
            mu ~ normal(0.0, 1.0)
            mu + s
        end
    end
    @test !transpiles(m_short; re=false)
    @test occursin("has length 2", errmsg(m_short))

    # Siblings cross-validate when `outer` is derived (hence unresolvable).
    m_siblings = @slic (; xs=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ys=[1.0, 2.0, 3.0, 4.0]) begin
        theta ~ plate(xs, ys) do x, y
            mu ~ normal(0.0, 1.0)
            mu + x + y
        end
    end
    @test !transpiles(m_siblings; re=false)
    @test occursin("same cell index", errmsg(m_siblings))

    # Ragged carriers count groups: 2 groups into 3 cells errors.
    m_ragged = @slic (; xs=[[0.5, 0.7, 0.9], [0.4, 0.6]], nsub=3) begin
        theta ~ plate(xs; outer=(nsub,)) do x
            mu ~ normal(0.0, 1.0)
            mu + sum(x)
        end
    end
    @test !transpiles(m_ragged; re=false)
    @test occursin("has 2 groups", errmsg(m_ragged))

    # EachCol counts columns: 5 columns into 3 cells errors.
    m_eachcol = @slic (; X=[1.0 2.0 3.0 4.0 5.0; 6.0 7.0 8.0 9.0 10.0]) begin
        theta ~ plate(EachCol(X); outer=3) do xj
            mu ~ normal(0.0, 1.0)
            mu + sum(xj)
        end
    end
    @test !transpiles(m_eachcol; re=false)
    @test occursin("has 5 columns", errmsg(m_eachcol))

    # --- POSITIVE: matching + unresolvable sides keep working -----------------
    @test transpiles(@slic (; stratum=[1, 2, 1, 2], n_groups=4) begin
        theta ~ plate(stratum; outer=(n_groups,)) do s
            mu ~ normal(0.0, 1.0)
            mu + s
        end
    end)
    # A `length(...)` outer carries no trace-time value: unchecked, as before.
    @test transpiles(@slic (; K=[2, 3, 4]) begin
        theta ~ plate(K; outer=(length(K),)) do s
            mu ~ normal(0.0, 1.0)
            mu + s
        end
    end)
    @test transpiles(@slic (; xs=[[0.5, 0.7], [0.4, 0.6]], nsub=2) begin
        theta ~ plate(xs; outer=(nsub,)) do x
            mu ~ normal(0.0, 1.0)
            mu + sum(x)
        end
    end)
end

"""
Verify `slic: public plate emits heterogeneous vector cells` in an isolated test item.
"""
@testitem "slic: public plate emits heterogeneous vector cells" tags=[:slic, :plate, :ragged, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    for model in (c3_plate_ragged_model, c3_plate_ragged_submodel_model)
        @test transpiles(model)
        @test stanc_compiles(model)
    end

    direct = stan_code(c3_plate_ragged_model)
    let td = stan_block(direct, "transformed data")
        # rv `b`, fresh cell-local `z` → `b_z`; ragged carriers keep the `__pl_*` suffixes.
        @test occursin(r"array\[num_elements\(K\)\] int b_z__pl_len", td)
        @test occursin(r"b_z__pl_len\[plate_i__pl_\d+\] = K\[plate_i__pl_\d+\]", td)
        @test occursin("cumulative_sum", td)
    end
    @test occursin(r"vector\[sum\(b_z__pl_len\)\] b_z\b", stan_block(direct, "parameters"))
    @test occursin(
        r"b_z\[ragged_start\(.*\):ragged_end\(.*\)\] ~ std_normal",
        stan_block(direct, "model"),
    )
    @test occursin(r"vector\[sum\(b__pl_len\)\] b\b", stan_block(direct, "transformed parameters"))

    called = stan_code(c3_plate_ragged_submodel_model)
    @test occursin(r"vector\[sum\(b_cell_z__pl_len\)\] b_cell_z\b", stan_block(called, "parameters"))
    @test occursin(r"(?s)b_cell_z\[.*?\]\s*~\s*std_normal", stan_block(called, "model"))
    @test occursin(r"(?s)\bb\[.*?\]\s*=\s*b_cell\[", stan_block(called, "transformed parameters"))

    # Descriptor ownership is per emitted carrier, not per plate or first input:
    # two named members may have different ragged axes, while dense members stay
    # unsegmented.  The returned `b` follows the axis of the value it collects.
    layouts = @slic (; K = [2, 3, 4], J = [1, 4, 2]) begin
        b ~ plate(; outer = length(K)) do g
            z::vector[K[g]] ~ std_normal()
            w::vector[J[g]] ~ std_normal()
            q ~ std_normal()
            z
        end
    end
    outputs = collect(stan_descriptor(layouts; name = :ragged_layouts).outputs)
    carrier(stem) = only(filter(o -> o.name === Symbol(stem), outputs))
    @test carrier("b_z").segments == [2, 5, 9]
    @test carrier("b_w").segments == [1, 5, 7]
    @test carrier("b").segments == [2, 5, 9]
    @test only(filter(o -> o.name == :b_q, outputs)).segments === nothing

    # Segment values are evaluated against the current data, not frozen at the
    # original trace. Re-binding changes each carrier independently.
    rebound = StanBlocks.stan_model(layouts)(; K = [1, 1, 3], J = [2, 2, 2])
    rebound_outputs = collect(stan_descriptor(rebound; name = :rebound_layouts).outputs)
    rebound_carrier(stem) = only(filter(
        o -> o.name === Symbol(stem), rebound_outputs,
    ))
    @test rebound_carrier("b_z").segments == [1, 2, 5]
    @test rebound_carrier("b_w").segments == [2, 4, 6]
    @test rebound_carrier("b").segments == [1, 2, 5]

    # A nested-vector input is represented internally as `(mem, ends)`, but its
    # SLIC `length` is the number of logical groups — not the tuple field count.
    # This is the common BRM shape: a result/member inherits each input slice's
    # length, and a rebind can change both boundaries and group count.
    input_shaped = @slic (; xs = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) begin
        a ~ std_normal()
        y ~ plate(xs; outer = length(xs)) do x
            z::typeof(x) = a .* x
            z
        end
    end
    input_outputs = collect(stan_descriptor(input_shaped; name = :input_shaped).outputs)
    input_carrier(stem) = only(filter(
        o -> o.name === Symbol(stem), input_outputs,
    ))
    @test input_carrier("y_z").segments == [2, 3, 6]
    @test input_carrier("y").segments == [2, 3, 6]

    rebound_input = StanBlocks.stan_model(input_shaped)(;
        xs = [[1.0], [2.0, 3.0, 4.0]],
    )
    rebound_input_outputs = collect(stan_descriptor(
        rebound_input; name = :rebound_input_shaped,
    ).outputs)
    rebound_input_carrier(stem) = only(filter(
        o -> o.name === Symbol(stem), rebound_input_outputs,
    ))
    @test rebound_input_carrier("y_z").segments == [1, 4]
    @test rebound_input_carrier("y").segments == [1, 4]

    # Reporter-shaped layout: a named dense workspace is sized with Stan's
    # collection `max`, then projected onto the ragged observation indices.
    # The workspace and projection deliberately have different group axes.
    max_shaped = @slic (;
        qt_idx = [[3], [3, 4], [3, 4, 5]],
    ) begin
        qbase ~ std_normal()
        pk_loc ~ plate(qt_idx; outer = length(qt_idx)) do qidx
            dense_conc = rep_vector(qbase, max(qidx))
            dense_conc[qidx]
        end
    end
    max_outputs = collect(stan_descriptor(max_shaped; name = :max_shaped).outputs)
    max_carrier(stem) = only(filter(
        o -> o.name === Symbol(stem), max_outputs,
    ))
    @test max_carrier("pk_loc_dense_conc").segments == [3, 7, 12]
    @test max_carrier("pk_loc").segments == [1, 3, 6]

    rebound_max = StanBlocks.stan_model(max_shaped)(;
        qt_idx = [[2], [2, 3, 4, 5]],
    )
    rebound_max_outputs = collect(stan_descriptor(
        rebound_max; name = :rebound_max_shaped,
    ).outputs)
    rebound_max_carrier(stem) = only(filter(
        o -> o.name === Symbol(stem), rebound_max_outputs,
    ))
    @test rebound_max_carrier("pk_loc_dense_conc").segments == [2, 7]
    @test rebound_max_carrier("pk_loc").segments == [1, 5]
end

"""
Verify `slic: positional-only ragged plate carriers describe their inferred outer`.

Snag stan-descriptor-18cffc24: without `outer=`, a plate infers its axis as
`length(<first positional>)`. A parameter-dependent varying-length result then
gets a flat-memory carrier whose retained layout recipe held that inferred
outer as a raw Julia `Expr`, so `stan_descriptor` rejected it as a
"non-integer outer size" although the explicit `outer=(length(y),)` spelling
described fine. Both spellings now emit the same program and publish the same
`segments`, also after rebinding the data and when the first positional is a
dense vector sliced alongside a ragged one.
"""
@testitem "slic: positional-only ragged plate carriers describe their inferred outer" tags=[:slic, :plate, :ragged, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    y = [[0.6, 0.2], Float64[], [1.0, 0.8, 0.3]]
    ref = [[0.1, 0.0], Float64[], [0.2, -0.1, 0.05]]
    inferred = @slic (; y, ref) begin
        sigma ~ exponential(1.0)
        s ~ normal(0.0, 1.0)
        m ~ plate(y, ref) do yo, r
            r .* s + 0.0 .* yo
        end
        y ~ normal(m, sigma)
    end
    explicit = @slic (; y, ref) begin
        sigma ~ exponential(1.0)
        s ~ normal(0.0, 1.0)
        m ~ plate(y, ref; outer = (length(y),)) do yo, r
            r .* s + 0.0 .* yo
        end
        y ~ normal(m, sigma)
    end
    @test stan_code(inferred) == stan_code(explicit)

    segmented(model) = Dict(
        o.name => (o.kind, o.segments)
        for o in stan_descriptor(model).outputs if o.segments !== nothing
    )
    expected = Dict(
        :m => (:transformed_parameter, [2, 2, 5]),
        :y_gen => (:generated_quantity, [2, 2, 5]),
        :y_likelihood => (:generated_quantity, [2, 2, 5]),
    )
    @test segmented(inferred) == expected
    @test segmented(explicit) == expected

    # The inferred outer is evaluated against the CURRENT data, so a rebind
    # changes the group count and boundaries together.
    rebound = StanBlocks.stan_model(inferred)(;
        y = [[1.0], [2.0, 3.0, 4.0]], ref = [[0.5], [0.1, 0.2, 0.3]],
    )
    @test segmented(rebound) == Dict(
        :m => (:transformed_parameter, [1, 4]),
        :y_gen => (:generated_quantity, [1, 4]),
        :y_likelihood => (:generated_quantity, [1, 4]),
    )

    # A dense first positional sizes the axis; the ragged second sizes cells.
    # Nothing observes `m`, so its parameter-dependent carrier is a generated
    # quantity, still described with its own segments.
    dense_first = @slic (; w = [0.5, 1.5, 2.5], ref) begin
        s ~ normal(0.0, 1.0)
        m ~ plate(w, ref) do wi, r
            wi .* r .* s
        end
    end
    @test segmented(dense_first) == Dict(:m => (:generated_quantity, [2, 2, 5]))
end

"""
Verify `slic: ragged plate carriers over another plate's ragged result describe their segments`.

Snag stan-descriptor-1dcd538a: a plate iterating an earlier plate's ragged
result records `outer = length(loc)` and cell sizes over `loc`'s
transformed-data ends. Neither has a data value, so `stan_descriptor` threw
`MethodError: no method matching length(::Symbol)`. The descriptor now lays the
carrier out from the iterated carrier's own segments, recursively along a
chain, against the current data, including an omitted ragged response whose
scale is such a carrier.
"""
@testitem "slic: ragged plate carriers over another plate's ragged result describe their segments" tags=[:slic, :plate, :ragged, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    segmented(model) = Dict(
        Symbol(replace(string(o.name), r"__(pl|obs)_mem_\d+$" => s"__\1_mem")) => o.segments
        for o in stan_descriptor(model).outputs if o.segments !== nothing
    )
    chained = @slic (; xs = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) begin
        a ~ std_normal()
        loc ~ plate(xs) do x
            a .* x
        end
        s ~ plate(loc) do l
            exp.(l)
        end
        t ~ plate(s) do v
            v .+ a
        end
    end
    @test segmented(chained) == Dict(
        :loc => [2, 3, 6], :s => [2, 3, 6], :t => [2, 3, 6],
    )
    rebound = StanBlocks.stan_model(chained)(; xs = [[1.0], [2.0, 3.0, 4.0]])
    @test segmented(rebound) == Dict(
        :loc => [1, 4], :s => [1, 4], :t => [1, 4],
    )

    # Reporter-shaped: an omitted ragged response whose censored law reads the
    # first plate's location and a second plate's per-cell scale over it.
    omitted = StanBlocks.SlicModel(quote
        sigma_add ~ exponential(1.0)
        sigma_prop ~ exponential(1.0)
        loc ~ plate(ts; outer = length(ts)) do t
            2.0 .* t
        end
        sd ~ plate(loc) do l
            sqrt.(sigma_add^2 .+ (sigma_prop .* l) .^ 2)
        end
        y ~ censored(normal, loc, sd; lower = lo)
    end, Dict{Symbol,Any}(
        :ts => [[1.0, 2.0], Float64[], [3.0, 4.0, 5.0]],
        :lo => [[0.1, 0.1], Float64[], [0.1, 0.1, 0.1]],
    ), @__MODULE__, (:y,))
    d = stan_descriptor(omitted)
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test segmented(omitted) == Dict(
        :sd => [2, 2, 5], :y__obs_mem => [2, 2, 5], :y_gen => [2, 2, 5],
    )
    rebound_omitted = StanBlocks.stan_model(omitted)(;
        ts = [[1.0], [2.0, 3.0]], lo = [[0.1], [0.1, 0.1]],
    )
    @test segmented(rebound_omitted) == Dict(
        :sd => [1, 3], :y__obs_mem => [1, 3], :y_gen => [1, 3],
    )
end

"""
Verify `slic: descriptor outputs report their resolved dims`.

Snag stan-descriptor-aa56f7f3 (from BRM): `ModelOutput.size` reports emitted
size expressions, and nothing public evaluated a composite one (`n_levels - 1`)
or one naming a transformed-data value (`J = maximum(subject)`, not an input).
A consumer matching outputs to BridgeStan's names could not tell a legitimately
empty output from a stale one. `ModelOutput.dims` now carries every size
evaluated against the current data, the transformed-data definitions it reads
and the ragged-plate layouts. Native-only sizes are tested separately. The
same evaluation resolves a ragged plate whose `outer` is a transformed-data
value, for which `stan_descriptor` and printing the model used to throw.
"""
@testitem "slic: descriptor outputs report their resolved dims" tags=[:slic, :plate, :ragged, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Compiler-owned carrier names end in a trace counter; drop it.
    dims(m) = Dict(
        Symbol(replace(string(o.name), r"_\d+$" => "")) => o.dims
        for o in stan_descriptor(m).outputs
    )

    # The reported shape (a one-level factor's contrast vector is empty), plus a
    # transformed-data size and another composite one; rebinding re-evaluates.
    factor = @slic (; n_levels = 1, subject = [1, 2, 2, 3], y = [0.1, -0.2, 0.3, 0.0]) begin
        beta ~ std_normal(; n = n_levels - 1)
        J = maximum(subject)
        alpha ~ normal(0, 1; n = J)
        z::vector[n_levels + 2] ~ std_normal()
        sigma ~ exponential(1.0)
        y ~ normal(alpha[subject] .+ sum(beta) .+ sum(z), sigma)
    end
    d = stan_descriptor(factor)
    beta = only(o for o in d.outputs if o.name === :beta)
    @test beta.size isa Tuple{StanBlocks.CanonicalExpr}
    @test beta.dims == (0,)
    @test only(o for o in d.outputs if o.name === :alpha).size == (:J,)
    @test :J ∉ [i.name for i in d.inputs]
    @test dims(factor) == Dict(
        :beta => (0,), :alpha => (3,), :z => (3,), :sigma => (),
        :y_likelihood => (4,), :y_gen => (4,),
    )
    rebound = StanBlocks.stan_model(factor)(; n_levels = 3, subject = [1, 5, 2], y = [0.1, 0.2, 0.3])
    @test dims(rebound) == Dict(
        :beta => (2,), :alpha => (5,), :z => (5,), :sigma => (),
        :y_likelihood => (3,), :y_gen => (3,),
    )

    # Ragged plate carriers are sized `sum(<lens>)`, a transformed-data array
    # filled in a loop: their dims come from the carrier's own layout.
    plated = @slic (; K = [2, 3, 4], J = [1, 4, 2]) begin
        b ~ plate(; outer = length(K)) do g
            z::vector[K[g]] ~ std_normal()
            w::vector[J[g]] ~ std_normal()
            q ~ std_normal()
            z
        end
    end
    @test dims(plated) == Dict(:b => (9,), :b_z => (9,), :b_w => (7,), :b_q => (3,))
    @test dims(StanBlocks.stan_model(plated)(; K = [1, 0, 3], J = [2, 2, 2])) ==
        Dict(:b => (4,), :b_z => (4,), :b_w => (6,), :b_q => (3,))
    chained = @slic (; xs = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) begin
        a ~ std_normal()
        loc ~ plate(xs) do x
            a .* x
        end
        s ~ plate(loc) do l
            exp.(l)
        end
    end
    @test dims(chained) == Dict(:a => (), :loc => (6,), :s => (6,))
    # A plate whose `outer` is a transformed-data value: before this, both
    # `stan_descriptor` and printing the model threw `non-integer outer size n_g`.
    td_outer = @slic (; Ks = [2, 3, 2, 4], y = [0.1, 0.2, 0.3, 0.4]) begin
        n_g = length(Ks)
        b ~ plate(; outer = (n_g,)) do g
            z::vector[Ks[g]] ~ std_normal()
            sum(z)
        end
        y ~ normal(b, 1.0)
    end
    @test only(o.segments for o in stan_descriptor(td_outer).outputs if o.segments !== nothing) == [2, 5, 7, 11]
    @test dims(td_outer)[:b_z] == (11,)
    @test occursin(r"\bb_z\b", sprint(show, MIME"text/plain"(), StanBlocks.stan_model(td_outer)))

    # Ragged observation twins, auto-imputation, `@scan` innovations, a ragged
    # constrained parameter (`sum(Ks .- 1)` lowers to `jbroadcasted`), and an
    # array of matrices.
    @test dims(@slic (; ys = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) begin
        mu ~ std_normal()
        ys ~ normal(mu, 1.0)
    end) == Dict(:mu => (), :ys_gen => (6,), :ys_likelihood => (3,))
    @test dims(@slic (; y = [1.2, missing, 0.8, missing, 2.1], x = [0.1, 0.2, 0.3, 0.4, 0.5]) begin
        a ~ std_normal()
        sigma ~ exponential(1)
        y ~ normal(a .* x, sigma)
    end) == Dict(
        :a => (), :sigma => (), :y_arg => (5,), :y_mis => (2,),
        :y_obs_likelihood => (3,), :y_obs_gen => (3,), :y => (5,),
    )
    @test dims(@slic (; y = [0.1, 0.2, 0.3, 0.4, 0.5], T = 5) begin
        phi ~ normal(0, 0.5)
        s ~ exponential(1)
        @scan begin
            e1 ~ normal(0, 1)
            h[1] = e1
            for t in 2:T
                eps ~ std_normal()
                h[t] = phi * h[t-1] + s * eps
            end
        end
        y ~ normal(h, 1)
    end)[:loop_t_eps] == (4,)
    @test dims(@slic (; Ks = [2, 3, 4], y = 0.3) begin
        p::simplex[Ks] ~ flat()
        y ~ normal(sum(p[1]), 0.1)
    end) == Dict(:p_free__rc => (6,), :p_mem__rc => (9,), :y_likelihood => (), :y_gen => ())
    @test dims(@slic (; n = 3) begin
        L::cholesky_factor_corr[n, 2] ~ lkj_corr_cholesky(2.0)
    end)[:L] == (3, 2, 2)

    # A constrained square matrix declared by one size has two axes of that size
    # (snag modeloutput-dims-5ab23309): `dims` is the value's shape, matching the
    # K×K entries BridgeStan lists, not one entry per `size` entry.
    square = @slic (; y = [0.1, -0.2, 0.3], K = 3) begin
        Lc::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)
        Lv::cholesky_factor_cov[K]
        Sg::cov_matrix[K]
        C::corr_matrix[K]
        La::cholesky_factor_corr[2, K] ~ lkj_corr_cholesky(2.0)
        y ~ normal(sum(Lc) + sum(Lv) + sum(Sg) + sum(C) + sum(La[1]) + sum(La[2]), 1.0)
    end
    square_outputs = stan_descriptor(square).outputs
    @test only(o for o in square_outputs if o.name === :Lc).size == (:K,)
    @test only(o for o in square_outputs if o.name === :La).size == (2, :K)
    @test dims(square) == Dict(
        :Lc => (3, 3), :Lv => (3, 3), :Sg => (3, 3), :C => (3, 3), :La => (2, 3, 3),
        :y_likelihood => (3,), :y_gen => (3,),
    )
    @test dims(StanBlocks.stan_model(square)(; K = 2))[:La] == (2, 2, 2)

    # The Julia `jbroadcasted` runs its Stan element loop: a matrix argument
    # contributes its rows, scalars pass through.
    @test StanBlocks.jcall(Val(:jbroadcasted), StanBlocks, -, [2, 3, 4], 1) == [1, 2, 3]
    @test StanBlocks.jcall(Val(:jbroadcasted), StanBlocks, sum, [1 2; 3 4]) == [3, 7]

    # Printing remains structural; an available Julia twin evaluates directly.
    @deffun dims_positive_count(x::vector[n])::int = begin
        k = 0
        for i in 1:n
            if x[i] > 0
                k += 1
            end
        end
        k
    end
    @deffun @juliacompat dims_positive_count_jc(x::vector[n])::int = begin
        k = 0
        for i in 1:n
            if x[i] > 0
                k += 1
            end
        end
        k
    end
    stan_only = @slic (; x = [1.0, -1.0, 2.0]) begin
        k = dims_positive_count(x)
        b ~ std_normal(; n = k)
    end
    # Printing the model never evaluates `dims`, so it still works.
    @test occursin("outputs", sprint(show, MIME"text/plain"(), StanBlocks.stan_model(stan_only)))
    @test dims(@slic (; x = [1.0, -1.0, 2.0]) begin
        k = dims_positive_count_jc(x)
        b ~ std_normal(; n = k)
    end)[:b] == (2,)
end

"""
Verify `slic: descriptor lists a typed assignment like an untyped one`.

Snag stan-descriptor-19ef14e6 (from BRM): a typed `r::vector[3] = exp(z)` is
traced whole, so its statement is a `StanExpr` around the assignment with the
declaration as LHS. The descriptor's statement walkers read only a bare
assignment with a bare-name LHS. `d.outputs` therefore lacked a typed
transformed parameter or generated quantity although the emitted Stan declared
it, and a typed transformed-data size (`J::int = maximum(subject)`) made
`stan_descriptor` throw resolving the `dims` it sizes. Each typed spelling must
describe exactly as its untyped twin does.
"""
@testitem "slic: descriptor lists a typed assignment like an untyped one" tags=[:slic, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    rows(m) = [
        (o.name, o.kind, o.type, o.size, o.constraints, o.generative, o.source, o.segments, o.dims)
        for o in stan_descriptor(m).outputs
    ]
    same(typed, untyped) =
        rows(typed) == rows(untyped) &&
        stan_descriptor(typed).operations == stan_descriptor(untyped).operations
    kind(m, name) = only(o.kind for o in stan_descriptor(m).outputs if o.name === name)
    y = [0.1, 0.2, 0.3]

    # The reported shape: a typed transformed parameter.
    tp_typed = @slic (; y) begin
        z::vector[3] ~ normal(0.0, 1.0)
        r::vector[3] = exp(z)
        y ~ normal(r, 1.0)
    end
    tp_untyped = @slic (; y) begin
        z::vector[3] ~ normal(0.0, 1.0)
        r = exp(z)
        y ~ normal(r, 1.0)
    end
    @test kind(tp_typed, :r) === :transformed_parameter
    @test same(tp_typed, tp_untyped)
    scalar_typed = @slic (; y) begin
        a ~ normal(0.0, 1.0)
        b::real = exp(a)
        y ~ normal(b, 1.0)
    end
    scalar_untyped = @slic (; y) begin
        a ~ normal(0.0, 1.0)
        b = exp(a)
        y ~ normal(b, 1.0)
    end
    @test kind(scalar_typed, :b) === :transformed_parameter
    @test same(scalar_typed, scalar_untyped)

    # Nothing reads it: a generated quantity.
    gq_typed = @slic (; y) begin
        z::vector[3] ~ normal(0.0, 1.0)
        r::vector[3] = exp(z)
        y ~ normal(z, 1.0)
    end
    gq_untyped = @slic (; y) begin
        z::vector[3] ~ normal(0.0, 1.0)
        r = exp(z)
        y ~ normal(z, 1.0)
    end
    @test kind(gq_typed, :r) === :generated_quantity
    @test same(gq_typed, gq_untyped)

    # The prior-only and cv-held-out programs of the reported model.
    prior_typed = @slic begin
        z::vector[3] ~ normal(0.0, 1.0)
        r::vector[3] = exp(z)
        y ~ normal(r, 1.0)
    end
    prior_untyped = @slic begin
        z::vector[3] ~ normal(0.0, 1.0)
        r = exp(z)
        y ~ normal(r, 1.0)
    end
    @test kind(prior_typed, :r) === :generated_quantity
    @test same(prior_typed, prior_untyped)
    @test same(
        tp_typed(; y = StanBlocks.stan.maybecv(:y, y)),
        tp_untyped(; y = StanBlocks.stan.maybecv(:y, y)),
    )

    # Inside a called submodel, the namespaced `e_r`.
    inner_typed = @slic begin
        z::vector[3] ~ normal(0.0, 1.0)
        r::vector[3] = exp(z)
        return r
    end
    inner_untyped = @slic begin
        z::vector[3] ~ normal(0.0, 1.0)
        r = exp(z)
        return r
    end
    nested_typed = @slic (; y) begin
        e ~ inner_typed()
        y ~ normal(e, 1.0)
    end
    nested_untyped = @slic (; y) begin
        e ~ inner_untyped()
        y ~ normal(e, 1.0)
    end
    @test kind(nested_typed, :e_r) === :transformed_parameter
    @test same(nested_typed, nested_untyped)

    # A typed transformed-data value sizing an output resolves its dims.
    td_typed = @slic (; subject = [1, 2, 2, 3], y = [0.1, 0.2, 0.3, 0.4]) begin
        J::int = maximum(subject)
        alpha ~ normal(0, 1; n = J)
        y ~ normal(alpha[subject], 1.0)
    end
    td_untyped = @slic (; subject = [1, 2, 2, 3], y = [0.1, 0.2, 0.3, 0.4]) begin
        J = maximum(subject)
        alpha ~ normal(0, 1; n = J)
        y ~ normal(alpha[subject], 1.0)
    end
    @test only(o.dims for o in stan_descriptor(td_typed).outputs if o.name === :alpha) == (3,)
    @test same(td_typed, td_untyped)
end

"""
Verify `slic: descriptor dims match BridgeStan's param_names`.

Snag stan-descriptor-aa56f7f3: `prod(dims)` is the number of `param_names`
entries a non-tuple output has, so a consumer can tell an empty output (no
`name` / `name.i` entry, e.g. `vector[n_levels - 1]` at `n_levels == 1`) from a
missing one. Snag modeloutput-dims-5ab23309: that includes the constrained
square matrices declared by one size (`cholesky_factor_corr[K]` lists K×K
names), arrays of them, a transformed-parameter matrix and a prior-only re-draw.
"""
@testitem "slic: descriptor dims match BridgeStan's param_names" tags=[:slic, :ragged, :descriptor, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    entries(names, o) = count(s -> s == string(o.name) || startswith(s, string(o.name, ".")), names)
    for m in (
        @slic((; n_levels = 1, subject = [1, 2, 2, 3], y = [0.1, -0.2, 0.3, 0.0]), begin
            beta ~ std_normal(; n = n_levels - 1)
            J = maximum(subject)
            alpha ~ normal(0, 1; n = J)
            sigma ~ exponential(1.0)
            y ~ normal(alpha[subject] .+ sum(beta), sigma)
        end),
        @slic((; K = [2, 0, 4], Ks = [2, 3], y = 0.3, ys = [[1.0, 2.0], [3.0]]), begin
            b ~ plate(; outer = length(K)) do g
                z::vector[K[g]] ~ std_normal()
                z
            end
            p::simplex[Ks] ~ flat()
            y ~ normal(sum(p[1]), 0.1)
            mu ~ std_normal()
            ys ~ normal(mu, 1.0)
        end),
        @slic((; y = [0.1, -0.2, 0.3], K = 3), begin
            Lc::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)
            Lv::cholesky_factor_cov[K]
            Sg::cov_matrix[K]
            C::corr_matrix[K]
            La::cholesky_factor_corr[2, K] ~ lkj_corr_cholesky(2.0)
            Lg::cholesky_factor_corr[4] ~ lkj_corr_cholesky(2.0)
            Om = multiply_lower_tri_self_transpose(Lc)
            y ~ normal(sum(Om) + sum(Lv) + sum(Sg) + sum(C) + sum(La[1]) + sum(La[2]), 1.0)
        end),
    )
        d = stan_descriptor(m)
        names = BridgeStan.param_names(stan_execute(d, :instantiate).model; include_tp = true, include_gq = true)
        for o in d.outputs
            @test entries(names, o) == prod(o.dims)
            # The names run first index fastest, so `reshape(values, dims)`
            # rebuilds the value.
            indices = [Tuple(parse.(Int, split(s, ".")[2:end])) for s in names if startswith(s, string(o.name, "."))]
            isempty(o.dims) || @test indices == vec([Tuple(c) for c in CartesianIndices(o.dims)])
        end
    end
end

"""
Verify `slic: ragged obs broadcasts a distribution across groups (obs-outside)`.

Snag ragged-dist-arg-dcffbc1b: a plate collects per-cell VECTORS of differing
lengths into a ragged `mu` (`tuple(vector, array[] int)`); the user then applies a
TOP-LEVEL observation model to the WHOLE ragged result — `ys ~ normal(mu, sigma)` —
instead of keeping the obs in-cell. Previously this aborted at TRACING time: the
auto-generated posterior-predictive `_rng` draw hit
`normal_rng(::tuple(vector, array[] int), ::real)`, which has no tracetype.

The obs is now BROADCAST ACROSS the ragged groups (never flattened): it lowers to a
compiler-owned per-group loop `for g in 1:length(ys): ys[g] ~ dist(mu[g], …)`
(ragged distribution args sliced per group via `_ragged_group_arg`; shared
scalar/dense args pass through), reusing the ragged-prior density-loop machinery.

This item pins the MODEL block only. The generated-quantities half — the
`<obs>_gen` / `<obs>_likelihood` twins added by decision
`2026-07-29T17-18-58-036-0w0r1yf` — is `slic: ragged observation twins`.

Correctness for BOTH:
- univariate `normal` reduces to the same per-group density as the obs-in-cell
  twin — numerically identical log density (checked via BridgeStan);
- vector-valued `multi_normal` KEEPS the ragged structure — each `ys[g]` is ONE
  multivariate observation with its own group vector `mu[g]`, NOT a flattened
  backing (which would silently change the model).
"""
@testitem "slic: ragged obs broadcasts a distribution across groups (obs-outside)" tags=[:slic, :plate, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # (A) univariate normal — per-group broadcast, equal to the obs-in-cell twin.
    model = c3_plate_ragged_obs_outside_model
    @test transpiles(model)
    @test stanc_compiles(model)
    let mb = stan_block(stan_code(model), "model")
        # Per-group loop over the ragged obs — NOT a flattened `.mem` density.
        @test occursin(r"for\(g__ro_\d+ in 1:num_elements_RaggedVector\(ys\)\)", mb)
        @test occursin(r"getindex_RaggedVector\(ys, g__ro_\d+\) ~ normal\(mu\[", mb)
    end
    # Numerically identical to the obs-in-cell twin, end-to-end through BridgeStan.
    p_out = instantiate(model)
    p_in  = instantiate(c3_plate_ragged_obs_incell_model)
    @test LogDensityProblems.dimension(p_out) == 1
    let x = [0.3]
        lp_out, g_out = LogDensityProblems.logdensity_and_gradient(p_out, x)
        @test isfinite(lp_out)
        @test all(isfinite, g_out)
        @test lp_out ≈ LogDensityProblems.logdensity(p_in, x)
    end

    # (B) vector-valued multi_normal — the ragged structure MUST be preserved: each
    # group is ONE multivariate observation `ys[g] ~ multi_normal(mm[g], Sig)`.
    mvn = c3_ragged_obs_broadcast_mvn_model
    @test transpiles(mvn)
    @test stanc_compiles(mvn)
    let mb = stan_block(stan_code(mvn), "model")
        @test occursin(r"for\(g__ro_\d+ in 1:num_elements_RaggedVector\(ym\)\)", mb)
        @test occursin(
            r"getindex_RaggedVector\(ym, g__ro_\d+\) ~ multi_normal\(getindex_RaggedVector\(mm, g__ro_\d+\), Sig\)",
            mb,
        )
    end
end

"""
Verify `slic: ragged observation twins`.

Snag ragged-observati-6a26481b, decision `2026-07-29T17-18-58-036-0w0r1yf`
(resolved "yes, go" by the user): a ragged observation lowered to a MODEL-ONLY
per-group density loop, so a `RaggedVector` observation advertised neither
`:predict` nor `:pointwise_loglik` — the only observation shape in SLIC that
produced no predictive draw. Root cause: `_is_gen_declarable` (passes.jl)
rejects a `RaggedVector` base, so `distribution_blocks` routed the whole
sampling statement to `(:model,)`.

The resolved design is the HYBRID: the compiler owns the STORAGE and the loops
(a flat `<obs>_gen` over the ragged memory, a per-group `<obs>_likelihood`, both
filled by a second compiler-owned loop pinned to generated quantities), while
the FAMILY REGISTRY owns the semantics (`rng_expr` for the draw, `lpxf_expr` for
the density). Author syntax is unchanged. Contract defaults:

- **A** — one AGGREGATE density per group (`lpxf_expr`, never `_lpdfs`), because
  a joint family like `multi_normal` has no per-element factorisation. Optional
  per-element loglik for factorising families is the non-blocking follow-up
  `2026-07-29T17-26-05-795-1kf2m4c`, deliberately NOT in this landing.
- **B** — the flat draw plus `ModelOutput.segments` (the carrier's own inclusive
  1-based `ends`), so a consumer cuts the draw back into groups without reaching
  into the `(mem, ends)` tuple.
- **C** — the sized-token RNG protocol every other vector-shaped predictive draw
  already uses, so a custom family only needs its ordinary
  `foo_rng(vector[n], …)::vector[n]` companion; missing it fails loudly, naming
  the family and the signature.
- **D** — the model block is byte-for-byte unchanged.
- **E** — a discrete family over a ragged carrier is rejected (a `RaggedVector`
  stores its groups in a real `vector`, so there is no integer carrier yet).
"""
@testitem "slic: ragged observation twins" tags=[:slic, :plate, :ragged, :descriptor, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    ys = [[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]]
    nlpdf(y, m, s) = -0.5 * log(2pi) - log(s) - 0.5 * abs2((y - m) / s)

    # (A) univariate normal ---------------------------------------------------
    model = c3_plate_ragged_obs_outside_model
    let gq = stan_block(stan_code(model), "generated quantities")
        # Storage: the draw is FLAT over the ragged memory; the loglik is one
        # scalar per GROUP.
        @test occursin("vector[num_elements(ys.1)] ys_gen;", gq)
        @test occursin("vector[num_elements_RaggedVector(ys)] ys_likelihood;", gq)
        # Semantics come from the family registry: the SIZED rng for the draw,
        # the AGGREGATE `_lpdf` (never `_lpdfs`) for the density.
        @test occursin(r"ys_gen\[ragged_start\(ys\.2, g__rq_\d+\):ragged_end\(ys\.2, g__rq_\d+\)\] = normal_vector_rng\(", gq)
        @test occursin(r"ys_likelihood\[g__rq_\d+\] = normal_lpdf\(getindex_RaggedVector\(ys, g__rq_\d+\) \|", gq)
        @test !occursin("normal_lpdfs", gq)
    end
    # (D) the model block stays a PURE density loop — the twins are additive, so
    # nothing predictive leaks into it (Stan forbids `_rng` there anyway).
    let mb = stan_block(stan_code(model), "model")
        @test !occursin("_rng", mb)
        @test !occursin("ys_gen", mb)
        @test !occursin("ys_likelihood", mb)
    end

    d = stan_descriptor(model; name = :ragged_twins)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:ys_gen].generative == :draw && outs[:ys_gen].source == :ys
    @test outs[:ys_likelihood].generative == :pointwise_loglik
    let ops = [op.name for op in d.operations]
        @test :predict in ops && :pointwise_loglik in ops
    end
    # (B) group boundaries — inclusive 1-based ends of groups 3, 2 and 4 long.
    @test outs[:ys_gen].segments == [3, 5, 9]

    # (F) The identical logical observation kept INSIDE the plate cell gets the
    # same ragged storage contract. This is a distinct compiler path from the
    # top-level broadcast above: the plate has already lowered `yy` to the exact
    # backing-memory slice by the time distribution routing sees it.
    dv = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    incell = @slic (; dv) begin
        sigma ~ exponential(1.0)
        cell_sum ~ plate(dv; outer = length(dv)) do yy
            yy ~ normal(0.0, sigma)
            sum(yy)
        end
    end
    let gq = stan_block(stan_code(incell), "generated quantities")
        @test occursin("vector[num_elements(dv.1)] dv_gen;", gq)
        @test occursin("vector[num_elements(dv.2)] dv_likelihood;", gq)
        @test occursin(r"dv_gen\[ragged_start\(dv\.2, plate_i\w*\):ragged_end\(dv\.2, plate_i\w*\)\] = normal_vector_rng\(", gq)
        @test occursin(r"dv_likelihood\[plate_i\w*\] = normal_lpdf\(dv\.1\[", gq)
        @test !occursin("normal_lpdfs", gq)
    end
    id = stan_descriptor(incell; name = :ragged_incell_twins)
    iouts = Dict(o.name => o for o in id.outputs)
    @test [o.name for o in id.outputs if o.generative == :draw] == [:dv_gen]
    @test [o.name for o in id.outputs if o.generative == :pointwise_loglik] == [:dv_likelihood]
    @test iouts[:dv_gen].source == :dv
    @test iouts[:dv_likelihood].source == :dv
    @test iouts[:dv_gen].segments == [3, 6, 9]
    @test iouts[:dv_likelihood].segments == [3, 6, 9]
    @test Set(op.name for op in id.operations) ⊇ Set((:predict, :pointwise_loglik))

    # Consumer-facing execution shape: one flat draw over all nine values and
    # one aggregate log density for each of the three logical groups.
    ip = stan_execute(id, :fit)
    idim = LogDensityProblems.dimension(ip)
    ipred = stan_execute(id, :predict; problem = ip, draws = zeros(idim), seed = 6758)
    ill = stan_execute(id, :pointwise_loglik; problem = ip, draws = zeros(idim), seed = 6758)
    @test keys(ipred) == (:dv_gen,)
    @test keys(ill) == (:dv_likelihood,)
    @test length(ipred.dv_gen) == 9
    @test length(ill.dv_likelihood) == 3
    @test all(isfinite, ipred.dv_gen)
    @test all(isfinite, ill.dv_likelihood)

    # End-to-end through BridgeStan.
    p = instantiate(model)
    sm = p.model
    names = BridgeStan.param_names(sm; include_tp = true, include_gq = true)
    gi = findall(n -> startswith(n, "ys_gen"), names)
    li = findall(n -> startswith(n, "ys_likelihood"), names)
    @test length(gi) == sum(length, ys)     # ONE flat draw over every element
    @test length(li) == length(ys)          # ONE aggregate density per group
    let c = BridgeStan.param_constrain(
            sm, [0.3];
            include_tp = true, include_gq = true, rng = BridgeStan.StanRNG(sm, 4321),
        )
        @test all(isfinite, c[gi])
        @test all(isfinite, c[li])
        sigma = c[findfirst(==("sigma"), names)]
        # `normal` factorises, so the GROUP density is the sum of its elements'.
        # (What the follow-up would additionally expose is those summands.)
        for g in eachindex(ys)
            @test c[li[g]] ≈ sum(nlpdf(ys[g][i], 2.0 * ts[g][i], sigma) for i in eachindex(ys[g]))
        end
        # The published segments cut the flat draw back into the ragged shape.
        segs = outs[:ys_gen].segments
        flat = c[gi]
        starts = [g == 1 ? 1 : segs[g-1] + 1 for g in eachindex(segs)]
        @test [length(flat[starts[g]:segs[g]]) for g in eachindex(segs)] == length.(ys)
    end

    # (A, joint family) multi_normal — a group is ONE multivariate observation,
    # so it has ONE density and no per-element factorisation to expose at all.
    let mvn = c3_ragged_obs_broadcast_mvn_model,
        ym = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        mm = [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8]]

        gq = stan_block(stan_code(mvn), "generated quantities")
        @test occursin(r"= multi_normal_vector_rng\(", gq)
        @test occursin(r"ym_likelihood\[g__rq_\d+\] = multi_normal_lpdf\(", gq)
        pm = instantiate(mvn)
        nm = BridgeStan.param_names(pm.model; include_tp = true, include_gq = true)
        @test count(n -> startswith(n, "ym_gen"), nm) == 9
        @test count(n -> startswith(n, "ym_likelihood"), nm) == 3
        # `scale` has a prior but no likelihood, so SLIC lowers it to a gq
        # `exponential_rng` and the sampler dimension is ZERO — the whole model
        # is the ragged observation.
        @test LogDensityProblems.dimension(pm) == 0
        cm = BridgeStan.param_constrain(
            pm.model, Float64[];
            include_tp = true, include_gq = true, rng = BridgeStan.StanRNG(pm.model, 99),
        )
        lim = findall(n -> startswith(n, "ym_likelihood"), nm)
        # `Sig` is the identity here, so the joint density coincides with the
        # elementwise sum — which pins the group DIMENSION (3, not 1 and not 9).
        for g in eachindex(ym)
            @test cm[lim[g]] ≈ sum(nlpdf(ym[g][i], mm[g][i], 1.0) for i in eachindex(ym[g]))
        end
    end

    # (C) distribution HOFs over a ragged obs. The base family is resolved ONE
    # level through the HOF (`_ragged_base_family`), because the HOF itself has
    # no `lpxf_expr`; the draw still goes through the sized-token protocol.
    let wt = @slic (; ys = ys, w = 2.0) begin
            sigma ~ exponential(1)
            ys ~ weighted(normal, w, 0.0, sigma)
        end
        @test transpiles(wt)
        @test stanc_compiles(wt)
        gq = stan_block(stan_code(wt), "generated quantities")
        @test occursin(r"= weighted_vector_normal_rng\(", gq)
        @test occursin(r"ys_likelihood\[g__rq_\d+\] = weighted_normal_lpdf\(", gq)
    end
    # A HOF carries its control values in KWARGS, and a per-group censoring bound
    # is ragged like any other per-group quantity: it must be SLICED in the
    # generated-quantities loop exactly as in the model loop. Left unsliced this
    # transpiled but emitted Stan comparing a `real` to a
    # `tuple(vector, array[] int)`, which only stanc caught.
    let scalar_bound = @slic (; ys = ys, lloq = 0.45) begin
            sigma ~ exponential(1)
            ys ~ censored(normal, 0.0, sigma; lower = lloq)
        end
        @test stanc_compiles(scalar_bound)
        @test occursin("lloq", stan_block(stan_code(scalar_bound), "generated quantities"))
    end
    let ragged_bound = @slic (;
            ys = ys,
            lo = [[0.45, 0.45, 0.45], [0.45, 0.45], [0.45, 0.45, 0.45, 0.45]],
        ) begin
            sigma ~ exponential(1)
            ys ~ censored(normal, 0.0, sigma; lower = lo)
        end
        @test stanc_compiles(ragged_bound)
        code = stan_code(ragged_bound)
        @test occursin(r"getindex_RaggedVector\(lo, g__ro_\d+\)", stan_block(code, "model"))
        @test occursin(
            r"getindex_RaggedVector\(lo, g__rq_\d+\)",
            stan_block(code, "generated quantities"),
        )
    end

    # (C, failure) a family whose only `_rng` is SCALAR cannot build a group
    # draw. The error names the family and the exact overload to add, instead of
    # surfacing as an internal `` `tracetype` not defined for …::anything ``.
    let bad = @slic (; ys = ys) begin
            s ~ exponential(1)
            ys ~ scalarrng(0.0, s)
        end
        @test_throws "no SIZED predictive companion" stan_code(bad)
        @test_throws "scalarrng_rng(vector[n]" stan_code(bad)
    end

    # (E) a discrete family has no ragged carrier: a `RaggedVector`'s groups live
    # in a real `vector`, so an integer-valued ragged draw has nowhere to land.
    let discrete = @slic (; ks = [[1.0, 2.0], [3.0, 4.0, 5.0]]) begin
            lam ~ exponential(1)
            ks ~ poisson(lam)
        end
        @test_throws "is discrete" stan_code(discrete)
    end
end

"""
Verify `slic: @plate for indexed ragged observation gets the do-form twins`.

Todo `2026-10-19T09-38-39-930-088qhmi` (found while handling snag
`weighted-over-ce-a55869f3`): inside `@plate for i in 1:G`, an indexed
observation `yr[i] ~ …` of RAGGED data (`Vector{Vector}`) read its group through
`getindex_RaggedVector`. The twin pass recognises only the compiler-owned slice
`yr.mem[ragged_start(yr.ends, i):ragged_end(yr.ends, i)]`, so the cell got its
density but no `yr_gen` / `yr_likelihood`, while the do-form spelling of the same
cell emitted both. `@plate for` now observes the group through that same slice,
so the two spellings emit the same Stan up to the loop variable's name — for a
plain family and for a distribution HOF (`censored`).
"""
@testitem "slic: @plate for indexed ragged observation gets the do-form twins" tags=[:slic, :plate, :ragged, :descriptor, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    yr = [[0.1, 0.2, 0.3], [0.4, 0.5], [0.6, 0.7, 0.8, 0.9]]
    lor = [0.0, 0.0, 0.0]
    G = 3
    # The do-form names its loop variable `plate_i__pl_<id>` and line-wraps the
    # longer calls; normalise both away before comparing.
    norm(s) = replace(replace(s, r"plate_i__pl_\d+" => "i"), r"\s+" => "")
    blocks(m) = (code = stan_code(m); norm.((stan_block(code, "model"), stan_block(code, "generated quantities"))))
    twins(m) = (d = stan_descriptor(m; name = :indexed_ragged);
        Dict(o.name => (o.generative, o.source, o.segments) for o in d.outputs if o.name in (:yr_gen, :yr_likelihood)))

    indexed = @slic (; yr, G) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        @plate for i in 1:G
            yr[i] ~ normal(mu, sigma)
        end
    end
    doform = @slic (; yr, G) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        pred ~ plate(yr; outer = G) do yi
            yi ~ normal(mu, sigma)
        end
    end
    indexed_hof = @slic (; yr, lor, G) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        @plate for i in 1:G
            yr[i] ~ censored(normal(mu, sigma); lower = lor[i])
        end
    end
    doform_hof = @slic (; yr, lor, G) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        pred ~ plate(yr, lor; outer = G) do yi, li
            yi ~ censored(normal(mu, sigma); lower = li)
        end
    end

    expected = Dict(
        :yr_gen => (:draw, :yr, [3, 5, 9]),
        :yr_likelihood => (:pointwise_loglik, :yr, [3, 5, 9]),
    )
    for (a, b) in ((indexed, doform), (indexed_hof, doform_hof))
        @test blocks(a) == blocks(b)
        @test twins(a) == expected
        @test twins(b) == expected
        @test stanc_compiles(a)
    end
    let gq = stan_block(stan_code(indexed), "generated quantities")
        @test occursin("vector[num_elements(yr.1)] yr_gen;", gq)
        @test occursin("vector[num_elements(yr.2)] yr_likelihood;", gq)
        @test occursin("yr_gen[ragged_start(yr.2, i):ragged_end(yr.2, i)] = normal_vector_rng(", gq)
        @test occursin("yr_likelihood[i] = normal_lpdf(yr.1[ragged_start(yr.2, i):ragged_end(yr.2, i)] | mu, sigma);", gq)
    end

    # One aggregate density per group: at the unconstrained zero draw
    # (mu = 0, sigma = exp(0) = 1) each entry is that group's summed normal lpdf.
    nlpdf(y) = -0.5 * log(2pi) - 0.5 * abs2(y)
    d = stan_descriptor(indexed; name = :indexed_ragged)
    p = stan_execute(d, :fit)
    ll = stan_execute(d, :pointwise_loglik; problem = p, draws = zeros(LogDensityProblems.dimension(p)), seed = 88)
    @test keys(ll) == (:yr_likelihood,)
    @test ll.yr_likelihood ≈ [sum(nlpdf, g) for g in yr]
end

"""
Verify `slic: discrete family over an integer ragged observation`.

Snag `ragged-int-obser-771dd259` (from BRM `:ssm` — a per-subject binary/count
indicator). A `Vector{Vector{Int}}` observation ingests with an INTEGER-backed
`RaggedVector` (`mem::array[] int`), so a discrete family (`bernoulli_logit`,
`poisson_log`, …) over it now lowers exactly like a real one instead of being
rejected: the group getindex (`typeof(rv.mem[1])`-computed return) reads the group
as `array[] int`, the sized-token RNG picks the discrete `foo_rng(int[n],…)::int[n]`
overload, and the `<obs>_gen` twin is declared `array[] int`. `<obs>_likelihood`
stays real (per-group density scalars). The carrier/family MISMATCH stays a loud,
carrier-aware error: a discrete family on a REAL ragged obs, and a continuous
family on an INTEGER ragged obs, both reject at tracing. Covers the in-cell
(plate-cell) and obs-outside spellings.
"""
@testitem "slic: discrete family over an integer ragged observation" tags=[:slic, :plate, :ragged, :descriptor, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    smoked = [[1, 0, 1], [0, 1], [1, 1, 0, 1]]      # per-subject binary indicator

    # (A) obs-outside: `smoked ~ bernoulli_logit(eta)` over an integer ragged obs.
    outside = @slic (; ts = ts, smoked = smoked, nsub = 3) begin
        l31 ~ normal(0.0, 1.0)
        eta ~ plate(ts; outer = (nsub,)) do t
            m::typeof(t) = l31 .* t
            m
        end
        smoked ~ bernoulli_logit(eta)
    end
    @test transpiles(outside)
    @test stanc_compiles(outside)
    let gq = stan_block(stan_code(outside), "generated quantities")
        # The predictive draw carrier is an INTEGER array (not `vector`), filled
        # by the discrete sized RNG; the per-group loglik is a real scalar.
        @test occursin("int smoked_gen", gq)
        @test !occursin("vector[num_elements(smoked.1)] smoked_gen", gq)
        @test occursin(r"smoked_gen\[.*\] = bernoulli_logit_int_rng\(", gq)
        @test occursin(r"smoked_likelihood\[.*\] = bernoulli_logit_lpmf\(", gq)
    end
    let mb = stan_block(stan_code(outside), "model")
        @test !occursin("_rng", mb)
    end
    d = stan_descriptor(outside; name = :ragged_int_obs)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:smoked_gen].generative == :draw && outs[:smoked_gen].source == :smoked
    @test outs[:smoked_gen].segments == [3, 5, 9]
    @test outs[:smoked_likelihood].generative == :pointwise_loglik
    let ops = [op.name for op in d.operations]
        @test :fit in ops && :predict in ops && :pointwise_loglik in ops
    end
    # End-to-end: finite log-density + gradient, and the predictive draws are
    # integers over the flat backing memory.
    p = instantiate(outside)
    lp, grad = LogDensityProblems.logdensity_and_gradient(p, 0.1 .* randn(LogDensityProblems.dimension(p)))
    @test isfinite(lp) && all(isfinite, grad)
    let sm = p.model,
        names = BridgeStan.param_names(p.model; include_tp = true, include_gq = true)
        gi = findall(n -> startswith(n, "smoked_gen"), names)
        @test length(gi) == sum(length, smoked)            # flat over every element
        c = BridgeStan.param_constrain(sm, [0.2]; include_tp = true, include_gq = true,
            rng = BridgeStan.StanRNG(sm, 771))
        @test all(v -> v == round(v), c[gi])               # integer draws (0/1)
    end

    # (B) in-cell: the identical observation kept inside the plate cell.
    incell = @slic (; ts = ts, smoked = smoked, nsub = 3) begin
        threshold ~ normal(0.0, 1.0); l31 ~ normal(0.0, 1.0)
        mu ~ plate(ts, smoked; outer = (nsub,)) do t, sm
            m::typeof(t) = l31 .* t
            sm ~ bernoulli_logit(m .+ threshold)
            m
        end
    end
    @test transpiles(incell)
    @test stanc_compiles(incell)
    let gq = stan_block(stan_code(incell), "generated quantities")
        @test occursin("int smoked_gen", gq)
        @test occursin("bernoulli_logit_int_rng(", gq)
    end
    let ip = instantiate(incell)
        ilp, igrad = LogDensityProblems.logdensity_and_gradient(ip, 0.1 .* randn(LogDensityProblems.dimension(ip)))
        @test isfinite(ilp) && all(isfinite, igrad)
    end

    # (C) `poisson_log` — the capability is general across discrete families.
    counts = [[1, 0, 2], [3, 1], [0, 1, 2, 4]]
    pois = @slic (; ts = ts, counts = counts, nsub = 3) begin
        l ~ normal(0.0, 1.0)
        eta ~ plate(ts; outer = (nsub,)) do t
            m::typeof(t) = l .* t
            m
        end
        counts ~ poisson_log(eta)
    end
    @test transpiles(pois)
    @test stanc_compiles(pois)
    @test occursin("int counts_gen", stan_block(stan_code(pois), "generated quantities"))

    # (D) MISMATCH stays a loud, carrier-aware error, both directions.
    #  discrete family on a REAL ragged obs …
    let bad = @slic (; ys = [[0.6, 0.8], [0.5, 0.7, 0.9]]) begin
            lam ~ exponential(1)
            ys ~ poisson_log(lam)
        end
        @test_throws "real-valued" stan_code(bad)
    end
    #  … and a continuous family on an INTEGER ragged obs.
    let bad = @slic (; ks = [[1, 2], [3, 4, 5]]) begin
            mu ~ normal(0.0, 1.0); sigma ~ exponential(1)
            ks ~ normal(mu, sigma)
        end
        @test_throws "integer-valued" stan_code(bad)
    end
end

"""
Verify `slic: ragged obs cv-taint routes the held-out density loop out of the model block`.

Snag ragged-obs-not-c-5b1180c7. A top-level ragged observation `ys ~ dist(mu, …)`
whose density argument `mu` is a ragged plate result sized from a CV-marked group
count: under resample (`maybecv` on the group count) the plate parameter — hence
`mu`'s flat backing (the Stan variable `mu`) — moves to `generated quantities`.
The per-group MODEL-block density loop
`getindex_RaggedVector(ys, g) ~ dist(mu[…], …)` then referenced a
GQ-only symbol and stanc rejected the program (`Identifier not in scope`), while
the FIT (no cv) is stanc-valid.

The fix mirrors the scalar (`SamplingExpr{Symbol,<:StanExpr}`) and indexed
(`_forward_indexed_sampling!`) cv paths: `_forward_ragged_obs_broadcast!` marks the
ragged response cv when its density argument is cv, so `distribution_blocks` leaves
the held-out per-group density loop OUT of the model block. The density statement
STAYS in the trace, so `backward!` keeps every population parameter it touches (here
the noise scale `sigma`) in the sampled set — exactly as the obs-in-cell control
does — and the gq twins (`ys_gen` / `ys_likelihood`) carry the held-out prediction.
The non-cv path is byte-unchanged.
"""
@testitem "slic: ragged obs cv-taint routes the held-out density loop out of the model block" tags=[:slic, :plate, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    maybecv = StanBlocks.stan.maybecv
    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    ys = [[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]]

    # A ragged plate result `mu` derived from a per-cell PARAMETER `b`, observed by a
    # TOP-LEVEL ragged obs. Marking the group count `nsub` cv (resample) moves the
    # plate parameter — and `mu`'s backing — to generated quantities.
    outside = @slic (; ts, ys, nsub = 3) begin
        sigma ~ exponential(1)
        mu ~ plate(ts; outer = (nsub,)) do t
            b ~ normal(0.0, 1.0)
            m::typeof(t) = b .* t
            m
        end
        ys ~ normal(mu, sigma)
    end
    # The reporter's working CONTROL: the SAME observation kept INSIDE the plate cell.
    incell = @slic (; ts, ys, nsub = 3) begin
        sigma ~ exponential(1)
        mu ~ plate(ts, ys; outer = (nsub,)) do t, y
            b ~ normal(0.0, 1.0)
            m::typeof(t) = b .* t
            y ~ normal(m, sigma)
            m
        end
    end

    # FIT (no cv): the held-out density loop IS the model likelihood, stanc-valid.
    @test occursin(
        r"getindex_RaggedVector\(ys, g__ro_\d+\) ~ normal\(mu\[",
        stan_block(stan_code(outside), "model"),
    )
    @test stanc_compiles(outside)

    # RESAMPLE (group count cv): the backing moves to generated quantities and the
    # held-out density loop is DROPPED from the model block — stanc-valid.
    resampled = outside(; nsub = maybecv(:nsub, 3))
    code = stan_code(resampled)
    @test first(stanc_check(code; warn_pedantic = false))
    let mb = stan_block(code, "model"),
        tp = stan_block(code, "transformed parameters"),
        gq = stan_block(code, "generated quantities"),
        par = stan_block(code, "parameters")

        # the held-out per-group density loop is gone from the model block ...
        @test !occursin("getindex_RaggedVector(ys", mb)
        @test !occursin(r"\bmu\b", mb)
        # ... and its backing is declared ONLY in generated quantities.
        @test occursin(r"vector\[sum\(mu__pl_len\)\] mu;", gq)
        @test !occursin(r"\bmu\b", tp)
        # The population noise scale stays SAMPLED (reused from the original fit): the
        # density statement survived `backward!` even though it is not emitted.
        @test occursin("real<lower=0.0> sigma;", par)
        @test occursin("sigma ~ exponential(1)", mb)
        # The held-out prediction + pointwise loglik remain in generated quantities.
        @test occursin(r"ys_gen\[.*\] = normal_vector_rng\(", gq)
        @test occursin(
            r"ys_likelihood\[g__rq_\d+\] = normal_lpdf\(getindex_RaggedVector\(ys, g__rq_\d+\)",
            gq,
        )
    end

    # Semantic equivalence to the working obs-in-cell control: the top-level form now
    # resamples to a stanc-valid program with the SAME sampled parameter set.
    incell_rs = incell(; nsub = maybecv(:nsub, 3))
    @test first(stanc_check(stan_code(incell_rs); warn_pedantic = false))
    @test stan_block(code, "parameters") == stan_block(stan_code(incell_rs), "parameters")
end

@testitem "slic: cmt-keyed boolean-mask obs inside a plate cell" tags=[:slic, :plate, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag plate-cell-int: a per-cell `findall`/boolean-mask INDEX array (`array[] int`)
    # feeding cmt-keyed multi-output do-block obs. Both the auto-sugar `y[c .== 1]` and
    # the explicit `idx = findall(c .== 1)` forms used to abort with `plate: unsupported
    # per-cell type array[] int` — the index array was discovered as a fresh cell binding
    # and promoted to an unrepresentable outer collection. The sugar's index has no binding
    # and is recomputed inline in the block that uses it; the explicit binding is data-only,
    # so it is stored once in transformed data as flat `array[] int` memory and read back
    # per cell (snag use-a-native-sli-0c201703). Neither may be a loop-local stranded in the
    # data-loop copy that the model-loop copy references (stanc "Identifier not in scope").
    data = (;
        ts  = [[0.5, 0.7, 0.9, 0.4], [0.6, 0.8, 0.3, 0.9]],
        ys  = [[0.6, 0.8, 1.0, 0.5], [0.7, 0.9, 0.4, 1.1]],
        cs  = [[1, 1, 2, 2], [1, 1, 2, 2]],
        nsub = 2,
    )
    sugar = @slic data begin
        sd_pk ~ exponential(1); sd_pd ~ exponential(1)
        mu ~ plate(ts, ys, cs; outer=(nsub,)) do t, y, c
            m::typeof(t) = 2.0 .* t
            y[c .== 1] ~ normal(m[c .== 1], sd_pk)
            y[c .== 2] ~ normal(m[c .== 2], sd_pd)
            m
        end
    end
    explicit = @slic data begin
        sd_pk ~ exponential(1); sd_pd ~ exponential(1)
        mu ~ plate(ts, ys, cs; outer=(nsub,)) do t, y, c
            m::typeof(t) = 2.0 .* t
            ipk = findall(c .== 1); ipd = findall(c .== 2)
            y[ipk] ~ normal(m[ipk], sd_pk)
            y[ipd] ~ normal(m[ipd], sd_pd)
            m
        end
    end
    # Reference: SAME data, fixed slicing (cs=[1,1,2,2] ⇒ PK=1:2, PD=3:4). Numerically
    # identical to the cmt-keyed forms — the workaround the reporter wants to shed.
    ref = @slic data begin
        sd_pk ~ exponential(1); sd_pd ~ exponential(1)
        mu ~ plate(ts, ys; outer=(nsub,)) do t, y
            m::typeof(t) = 2.0 .* t
            y[1:2] ~ normal(m[1:2], sd_pk)
            y[3:4] ~ normal(m[3:4], sd_pd)
            m
        end
    end
    for m in (sugar, explicit)
        @test transpiles(m)
        @test stanc_compiles(m)
        @test !occursin("boolmask_idx", stan_block(stan_code(m), "transformed data"))
    end
    # The sugar's findall is recomputed INLINE in the model block.
    @test occursin(r"findall\(\s*jbroadcasted_eq\(cs\.1\[", stan_block(stan_code(sugar), "model"))
    # The explicit index arrays are filled once in transformed data and read per cell.
    let code = stan_code(explicit), td = stan_block(code, "transformed data")
        @test occursin("array[sum(mu_ipk__pl_len)] int mu_ipk;", td)
        @test occursin("array[sum(mu_ipd__pl_len)] int mu_ipd;", td)
        @test occursin("] = findall(jbroadcasted_eq(cs.1[", td)
        @test !occursin("findall", stan_block(code, "model"))
        @test occursin("mu_ipk[ragged_start(mu_ipk__pl_end, plate_i__pl_1):ragged_end(mu_ipk__pl_end, plate_i__pl_1)]",
            stan_block(code, "model"))
    end
    # End-to-end BridgeStan: both forms match the fixed-slice reference logdensity AND
    # are gradient-finite.
    p_ref = instantiate(ref)
    @test LogDensityProblems.dimension(p_ref) == 2
    for m in (sugar, explicit)
        p = instantiate(m)
        @test LogDensityProblems.dimension(p) == 2
        for x in ([0.1, -0.2], [0.5, 0.5], [1.2, -0.7])
            lp, g = LogDensityProblems.logdensity_and_gradient(p, x)
            @test isfinite(lp)
            @test all(isfinite, g)
            @test lp ≈ LogDensityProblems.logdensity(p_ref, x)
        end
    end
end

@testitem "slic: ragged plate result rejects whole-object arithmetic with an actionable error" tags=[:slic, :plate, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag plate-return-tup-5c3fa1c8 (reported by BRM): a plate cell whose width is
    # inferred to vary per cell (it slices a ragged input) collects to a RaggedVector
    # (`tuple(vector, array[] int)`). The author's downstream `pred * w` / `pred .* w`
    # then failed with the OPAQUE `tracetype not defined for (... .* ...)` / `::anything`,
    # naming neither the RaggedVector nor the remedy. It must now reject with a message
    # that names the RaggedVector AND the fix (annotate the collected matrix type).
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    # The reporter's downstream shape: ragged pred, then broadcast by a weight vector.
    ragged_broadcast = @slic (; nsub = 2, tcol = [[0.1, 0.2, 0.3], [0.4, 0.5]], w = [1.0, 1.0]) begin
        a ~ std_normal()
        pred ~ plate(tcol; outer = (nsub,)) do t
            a .* t
        end
        I_agg = pred .* w
        I_agg
    end
    let e = errmsg(ragged_broadcast)
        @test occursin("RaggedVector", e)
        @test occursin("as_matrix", e)             # the downstream cast remedy
        @test occursin("matrix[K, N]", e)          # the annotate-collected-type remedy
        @test !occursin("tracetype not defined", e) # no longer the opaque floor message
    end

    # Plain `*` (matmul) on the ragged result gets the same actionable error.
    ragged_matmul = @slic (; nsub = 2, tcol = [[0.1, 0.2, 0.3], [0.4, 0.5]], w = [1.0, 1.0]) begin
        a ~ std_normal()
        pred ~ plate(tcol; outer = (nsub,)) do t
            a .* t
        end
        I_agg = pred * w
        I_agg
    end
    @test occursin("RaggedVector", errmsg(ragged_matmul))

    # The remedy transpiles: annotating the COLLECTED matrix type forces a fixed-width
    # `matrix[K, N]` result that supports `*` (data is balanced: 4 rows per subject).
    remedy = @slic (; nsub = 2, nt = 4, ntot = 8, rows_mat = [1 2 3 4; 5 6 7 8],
                       w = [1.0, 2.0], y = [0.1, 0.2, 0.3, 0.4]) begin
        log_rt::vector[ntot] ~ std_normal()
        pred::matrix[nt, nsub] ~ plate(; outer = (nsub,)) do g
            log_rt[rows_mat[g]]
        end
        I_agg = pred * w
        y ~ normal(I_agg, 1.0)
    end
    @test transpiles(remedy)

    # The DOWNSTREAM cast: `as_matrix(pred)` on a ragged plate result — no annotation —
    # views it as a `matrix[K, N]` (column i = group i) and supports `* w`. The result
    # size is the DATA `ends`, so stanc accepts the `matrix[ragged_length(ends,1), n]` decl.
    downstream = @slic (; nsub = 2, tcol = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                          w = [1.0, 2.0], y = [0.1, 0.2, 0.3]) begin
        a ~ std_normal()
        pred ~ plate(tcol; outer = (nsub,)) do t
            a .* t                       # ragged cell — pred is a RaggedVector
        end
        I_agg = as_matrix(pred) * w      # cast downstream; NO annotation
        y ~ normal(I_agg, 1.0)
    end
    @test transpiles(downstream)
    @test occursin("matrix as_matrix(", stan_code(downstream))          # emitted cast fn
    @test occursin("reject(", stan_code(downstream))                     # runtime equal-width guard
    # The cast fn declares `matrix[ragged_length(ends, 1), n]` off the DATA ends, so the
    # collected result never puts the parameter `mem` in a size declaration.
    @test !occursin("ragged_length((", stan_code(downstream))            # not sized off the tuple

    # Regressions: ordinary matrix*vector and RaggedVector indexing are NOT caught.
    @test transpiles(@slic (; X = [1.0 2.0; 3.0 4.0; 5.0 6.0], y = [0.1, 0.2, 0.3]) begin
        beta::vector[2] ~ std_normal()
        y ~ normal(X * beta, 1.0)
    end)
    @test transpiles(@slic (; doses = [[1.0, 2.0, 3.0], [4.0]], g = 1) begin
        a ~ std_normal()
        d = doses[g]
        a
    end)
end

"""
Verify `slic: elementwise arithmetic on RaggedVector operands`.

Snag raggedvector-ari-19d214fa (reported by BRM): `2.0 * rv` on a RaggedVector
died in `_reject_ragged_vector_arithmetic`, even as a direct law argument
(`y ~ normal(mu, 2.0 * x)`), so a scale computed from parameters and ragged data
could not reach an `@inline` RaggedVector UDF. Elementwise arithmetic now maps
`mem` and keeps `ends`, and `rv[g]` of the result slices each operand before the
arithmetic. Two RaggedVector operands must share their group ends: transpile
rejects differing known values, and Stan rejects differing rebound data. Forms
with no elementwise meaning keep the actionable rejection.
"""
@testitem "slic: elementwise arithmetic on RaggedVector operands" tags=[:slic, :plate, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    y    = [[1.0, 2.0], [3.0], [0.5, 0.2, 0.1]]
    x    = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    x2   = [[1.1, 1.2], [1.3], [1.4, 1.5, 1.6]]
    xbad = [[1.1], [1.2, 1.3], [1.4, 1.5, 1.6]]   # same length, other groups
    data = (; y, x, x2, xbad)
    ragged_scale(scale) = StanBlocks.stan.SlicModel(quote
        mu ~ std_normal(); a ~ std_normal(); b ~ exponential(1.0)
        y ~ normal(mu, $scale)
    end, data, @__MODULE__)

    for scale in (
        :(2.0 * x), :(x * 2.0), :(x / 2.0), :(a + (b - a) * x), :(a * b * x), :(a + b + x),
        :(2.0 .* x), :(x .* 2.0), :(1.0 ./ x), :(x .^ 2), :(x - 1.0), :(x + x2), :(x - x2),
        :(x .* x2), :(x ./ x2), :(x .^ x2), :(-(-x)),
    )
        @test stanc_compiles(ragged_scale(scale))
    end
    # A group slice is the arithmetic over each operand's group slice. Identical
    # ends need no check; a second RaggedVector's own boundaries are checked per group.
    let mb = stan_block(stan_code(ragged_scale(:(2.0 * x .* x))), "model")
        @test occursin(r"2\.0 \* getindex_RaggedVector\(x, g__ro_\d+\)", mb)
        @test !occursin("x.1", mb)
        @test !occursin("ragged_matched_group", mb)
    end
    @test occursin(
        r"getindex_RaggedVector\(x2, ragged_matched_group\(x\.2, x2\.2, g__ro_\d+\)\)",
        stan_code(ragged_scale(:(x + x2))),
    )
    # The result is a RaggedVector everywhere, not only as a law argument.
    @test stanc_compiles(StanBlocks.stan.SlicModel(quote
        mu ~ std_normal()
        z = 2.0 * x + x2
        y ~ normal(mu + sum(z[2]) + length(z), z)
    end, data, @__MODULE__))

    let e = errmsg(ragged_scale(:(x + xbad)))
        @test occursin("different group ends", e)
        @test occursin("[2, 3, 6]", e) && occursin("[1, 3, 6]", e)
    end
    # No elementwise meaning: matrix product, scalar divided by a RaggedVector,
    # non-dotted power, and a dense operand (per group or per element?).
    for scale in (:(x * x), :(2.0 / x), :(x ^ 2), :(x .* w))
        e = errmsg(StanBlocks.stan.SlicModel(quote
            mu ~ std_normal()
            y ~ normal(mu, $scale)
        end, (; data..., w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), @__MODULE__))
        @test occursin("RaggedVector", e)
        @test occursin("no elementwise meaning", e)
    end

    # End to end through BridgeStan, against the same law over flat vectors (a
    # factorising family's per-group sum IS the flat sum).
    yv, xv, x2v = vcat(y...), vcat(x...), vcat(x2...)
    arith = @slic (; y, x, x2) begin
        mu ~ std_normal(); a ~ std_normal(); b ~ std_normal()
        y ~ normal(mu + a * x - x2 / 4.0, exp(b) .* x2 ./ 2.0 + x .^ 2)
    end
    arith_flat = @slic (; yv, xv, x2v) begin
        mu ~ std_normal(); a ~ std_normal(); b ~ std_normal()
        yv ~ normal(mu + a * xv - x2v / 4.0, exp(b) .* x2v ./ 2.0 + xv .^ 2)
    end
    # The reporter's shape: a ragged plate result and an arithmetic RaggedVector
    # passed to an `@inline` RaggedVector UDF inside the ragged law.
    @deffun @inline rv_scale(loc::RaggedVector, add::RaggedVector, prop::real) =
        RaggedVector(add.mem + prop * exp(loc.mem), loc.ends)
    udf = @slic (; y, x, x2, nsub = 3) begin
        a ~ std_normal(); b ~ std_normal()
        pred ~ plate(x; outer = (nsub,)) do t
            a .* t
        end
        y ~ normal(pred, rv_scale(pred, exp(a) + (exp(b) - exp(a)) * x2, exp(b)))
    end
    udf_flat = @slic (; yv, xv, x2v) begin
        a ~ std_normal(); b ~ std_normal()
        yv ~ normal(a * xv, exp(a) + (exp(b) - exp(a)) * x2v + exp(b) * exp(a * xv))
    end
    for (m, ref, xs) in (
        (arith, arith_flat, ([0.1, -0.2, 0.3], [1.0, 0.5, -0.4])),
        (udf, udf_flat, ([0.1, -0.2], [1.0, 0.5])),
    )
        p, p_ref = instantiate(m), instantiate(ref)
        for θ in xs
            lp, g = LogDensityProblems.logdensity_and_gradient(p, θ)
            @test all(isfinite, g)
            @test lp ≈ LogDensityProblems.logdensity(p_ref, θ)
        end
    end
    # Rebinding data does not re-trace, so Stan checks the group ends itself.
    # The check is a `@stan_assert`, Stan's `reject`: BridgeStan raises its
    # message, and the target answers -Inf in either `nan_on_error` mode.
    p_bad = instantiate(stan_model(arith)(; x2 = xbad); nan_on_error = false)
    @test_throws "different group ends" BridgeStan.log_density(p_bad.model, [0.1, -0.2, 0.3])
    @test LogDensityProblems.logdensity(p_bad, [0.1, -0.2, 0.3]) == -Inf
end

"""
Verify `slic: a computed RaggedVector law memory is evaluated once, not once per group`.

Todo `0myytmj`: a ragged law argument built by an `@inline` RaggedVector UDF
(`RaggedVector(exp(x.mem), x.ends)`) was sliced in place per group, so its whole
memory was evaluated once per group, O(N·G) per log density. It is now bound once
ahead of the group loops (user decision `1evjvh0`, option A): in `transformed data`
when it reads only data, otherwise as a model-block local and again inside a local
`{ … }` scope around the generated-quantities twin loop, never as an output. The
same holds for such a UDF result as an operand of elementwise arithmetic.
"""
@testitem "slic: a computed RaggedVector law memory is evaluated once, not once per group" tags=[:slic, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    @deffun @inline exp_rv(x::RaggedVector) = RaggedVector(exp(x.mem), x.ends)
    y  = [[1.0, 2.0], [3.0], [0.5, 0.2, 0.1]]
    x  = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    z  = [[1.1, 1.2], [1.3], [1.4, 1.5, 1.6]]
    lo = 0.05
    outputs(m) = sort([o.name for o in stan_descriptor(m).outputs])

    # Data-only memory: one `transformed data` value, sliced in both loops.
    data_only = @slic (; y, x) begin
        mu ~ std_normal(); y ~ normal(mu, exp_rv(x))
    end
    let code = stan_code(data_only)
        @test stanc_compiles(data_only)
        @test occursin(r"y__law_mem_\d+_1 = exp\(x\.1\)", stan_block(code, "transformed data"))
        @test !occursin("exp(", stan_block(code, "model"))
        @test !occursin("exp(", stan_block(code, "generated quantities"))
    end

    # Parameter-dependent memory: a model-block local ahead of the density loop, and
    # a local scope around the twin loop; neither is an output. The argument may be
    # written inline, bound to a name first, or sit in a distribution HOF.
    reference = @slic (; y, x) begin
        mu ~ std_normal(); b ~ std_normal(); y ~ normal(mu, b * x)
    end
    for m in (
        @slic((; y, x), begin
            mu ~ std_normal(); b ~ std_normal(); y ~ normal(mu, exp_rv(b * x))
        end),
        @slic((; y, x), begin
            mu ~ std_normal(); b ~ std_normal(); s = exp_rv(b * x); y ~ normal(mu, s)
        end),
        @slic((; y, x, lo), begin
            mu ~ std_normal(); b ~ std_normal()
            y ~ censored(normal(mu, exp_rv(b * x)); lower = lo)
        end),
    )
        code = stan_code(m)
        @test stanc_compiles(m)
        mb, gq = stan_block(code, "model"), stan_block(code, "generated quantities")
        @test count("exp(", mb) == 1
        @test occursin(r"y__law_mem_\d+_1 = exp\([^\n]*\n\s*for\(g__ro_\d+", mb)
        @test count("exp(", gq) == 1
        @test occursin(r"\{\n\s*vector\[[^\]]+\] y__law_mem_\d+_1 = exp\([^\n]*\n\s*for\(g__rq_\d+", gq)
        @test !occursin("law_mem", stan_block(code, "transformed parameters"))
        @test outputs(m) == outputs(reference)
    end

    # A UDF result as an elementwise operand (the docs example): bound once, while
    # the other operand is still pushed down per group. End to end against the same
    # law over flat vectors, density and the generated-quantities twins.
    hoisted = @slic (; y, x, z) begin
        mu ~ std_normal(); a ~ std_normal(); b ~ std_normal()
        y ~ normal(mu, exp_rv(a + (b - a) * x) + z .^ 2)
    end
    yv, xv, zv = vcat(y...), vcat(x...), vcat(z...)
    flat = @slic (; yv, xv, zv) begin
        mu ~ std_normal(); a ~ std_normal(); b ~ std_normal()
        yv ~ normal(mu, exp(a + (b - a) * xv) + zv .^ 2)
    end
    let code = stan_code(hoisted)
        @test stanc_compiles(hoisted)
        @test count("exp(", stan_block(code, "model")) == 1
        @test count("exp(", stan_block(code, "generated quantities")) == 1
    end
    p, p_ref = instantiate(hoisted), instantiate(flat)
    sm = p.model
    names = BridgeStan.param_names(sm; include_tp = true, include_gq = true)
    li = findall(n -> startswith(n, "y_likelihood"), names)
    @test length(li) == length(y)
    nlpdf(v, m, s) = -0.5 * log(2π) - log(s) - (v - m)^2 / (2s^2)
    for θ in ([0.1, -0.2, 0.3], [1.0, 0.5, -0.4])
        lp, g = LogDensityProblems.logdensity_and_gradient(p, θ)
        @test all(isfinite, g)
        @test lp ≈ LogDensityProblems.logdensity(p_ref, θ)
        mu, a, b = θ
        c = BridgeStan.param_constrain(sm, θ; include_tp = true, include_gq = true,
            rng = BridgeStan.StanRNG(sm, 4321))
        for k in eachindex(y)
            @test c[li[k]] ≈ sum(nlpdf(y[k][i], mu, exp(a + (b - a) * x[k][i]) + z[k][i]^2)
                for i in eachindex(y[k]))
        end
    end
end

"""
Snag build-a-declarat-ab2d2471 (reported by BRM): a declaration-driven prior /
posterior generative artifact needs two things StanBlocks did not give it.

(A) A per-cell DATA observation inside a plate produced NO generated quantity at
all — the indexed data-LHS `~` routed to `(:model,)` because the whole-LHS
`_gen`/`_likelihood` expansion cannot write one cell of a read-only Stan data
variable. It now also emits a gq clone of the loop that fills a compiler-owned
`<obs>_gen` twin, declared with the observation's OWN type.

(B) `lkj_corr_cholesky_rng` was declared without a return type, so the auto-GQ
redraw of a cv-tainted `L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(eta)` died
in `stan_code` with `tracetype not defined for L::anything = …_rng(…)` — the trap
already recorded in the primer's cv section ("mark the group count, NEVER
n_terms").

Out of scope by design and asserted as such: the pointwise `<obs>_likelihood`
companion, and RAGGED observation bases (a RaggedVector is a compile-time view
over flat memory with no declarable Stan twin, so it keeps the model-only route).
"""
@testitem "slic: plate per-cell observations emit a _gen twin; lkj gq redraw" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # (A) per-cell observation inside a plate → `y_gen` in generated quantities.
    obs_plate = @slic (; n_groups = 5, k = 3, y = [0.2, -0.1, 0.3, 0.0, 0.4]) begin
        L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
        tau::vector[k] ~ normal(0.0, 1.0; lower = 0.0)
        b::matrix[k, n_groups] ~ plate(y; outer = (n_groups,)) do yi
            cell ~ c3_plate_fixed_correlated_cell(k, L, tau)
            yi ~ normal(cell[1], 0.5)
            cell
        end
    end
    @test transpiles(obs_plate)
    @test stanc_compiles(obs_plate)
    let code = stan_code(obs_plate)
        gq = stan_block(code, "generated quantities")
        @test occursin("vector[y_n] y_gen", gq)
        @test occursin(r"y_gen\[plate_i\w*\] = normal_rng\(", gq)
        # The observation still contributes its density to the model block, and the
        # twin is a gq OUTPUT — never a re-declared data input.
        @test occursin(r"y\[plate_i\w*\] ~ normal\(", stan_block(code, "model"))
        @test !occursin("y_gen", stan_block(code, "data"))
        # Out of scope: the pointwise likelihood companion.
        @test !occursin("y_likelihood", code)
    end
    # End-to-end: the draws are real gq output and finite.
    let p = instantiate(obs_plate), d = LogDensityProblems.dimension(p)
        names = BridgeStan.param_names(p.model; include_tp = true, include_gq = true)
        idx = findall(n -> startswith(n, "y_gen"), names)
        @test length(idx) == 5
        drawn = BridgeStan.param_constrain(
            p.model, zeros(d);
            include_tp = true, include_gq = true, rng = BridgeStan.StanRNG(p.model, 1234),
        )
        @test all(isfinite, drawn[idx])
    end

    # A RAGGED observation base gets its twins from the compiler-owned ragged
    # loop instead of `_push_obs_gen_decl!` — the `_gen` retarget this item pins
    # still must not fire on it (`_getindex_chain_base` stays getindex-only), so
    # the declaration is the ragged one, sized over the FLAT memory.
    let code = stan_code(c3_plate_ragged_obs_outside_model)
        @test occursin("vector[num_elements(ys.1)] ys_gen;", code)
    end

    # A COMPOUND data-qualified LHS is not an indexed observation. The twin
    # matcher must not descend into it the way `_base_lhs_symbol` does for a
    # compiler-injected fill — doing so found the innermost leaf `v` and emitted
    # the nonsense `(sum(v_gen) + c) = normal_rng(...)`.
    compound_lhs = @slic (; v = [0.1, 0.2, 0.3], c = 1.0) begin
        mu ~ std_normal()
        (sum(v) + c) ~ normal(mu, 1.0)
    end
    @test transpiles(compound_lhs)
    @test stanc_compiles(compound_lhs)
    @test !occursin("v_gen", stan_code(compound_lhs))

    # (B) cv-tainted lkj prior redraws in generated quantities instead of blowing
    # up at render time; `matrix`, not `cholesky_factor_corr`, matching the
    # dirichlet/simplex precedent for a gq redraw's container.
    lkj_base = @slic (; K = 3, eta = 2.0, y = 0.3) begin
        L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(eta)
        y ~ normal(sum(to_vector(L)), 0.1)
    end
    @test transpiles(lkj_base)
    @test stanc_compiles(lkj_base)
    let cv_model = lkj_base(; eta = StanBlocks.stan.maybecv(:eta, 2.0)),
        code = stan_code(cv_model)
        @test stanc_compiles(cv_model)
        @test !occursin("L", stan_block(code, "parameters"))
        @test occursin(r"matrix\[K, K\] L = lkj_corr_cholesky_\w*rng\(K, eta\)",
                       stan_block(code, "generated quantities"))
    end
end

"""
Verify `slic: plate supports dense native-constrained vector cells` in an isolated test item.

Snag plate-constraine-90607054: a native-constrained per-cell parameter inside a
plate (`cell::simplex[k] ~ dirichlet(…)`) used to report `transpiles() == true`
while emitting invalid Stan — an UNCONSTRAINED `matrix[k,n]` cell decl (dropping
the constraint + jacobian) plus an `anything`-returning `dirichlet_lpdfs` helper
that `stanc` rejects. It now emits a native Stan `array[N…] <ct>[K]` parameter, so
Stan applies the constraint transform + jacobian per cell. Dense simplex / ordered
/ positive_ordered vector cells (fixed `K`, any `outer` rank) are supported;
ragged constrained cells (`K` per plate index) and constrained MATRIX families
(cholesky_*) remain rejected pending follow-up.
"""
@testitem "slic: plate supports dense native-constrained vector cells" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    simplex_cell = @slic (; n = 3, k = 3) begin
        p ~ plate(; outer = (n,)) do g
            cell::simplex[k] ~ dirichlet(rep_vector(1.0, k))
            cell
        end
    end
    @test transpiles(simplex_cell)
    @test stanc_compiles(simplex_cell)
    let code = stan_code(simplex_cell)
        # No likelihood: a prior-predictive program. The native `array[n]
        # simplex[k]` cell declaration survives the move to generated quantities,
        # where the cell (namespaced under the plate result `p` → `p_cell`)
        # re-draws from the family's constrained rng.
        @test strip(stan_block(code, "parameters")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin(r"array\[n\] simplex\[k\] p_cell", gq)
        @test occursin(r"p_cell\[plate_i\w*\] = dirichlet_\w*rng\(k, ", gq)
        @test !occursin("anything", code)           # the bug: anything-typed _lpdfs helper
    end
    @test LogDensityProblems.dimension(instantiate(simplex_cell)) == 0
    # With a likelihood on the collected result it is the sampled parameter Stan
    # constrains per cell: n cells × (k-1) free coords each.
    simplex_fit = Base.merge(simplex_cell, quote
        obs ~ normal(p[1], 0.5)
    end)(; obs = [0.2, 0.3, 0.5])
    @test stanc_compiles(simplex_fit)
    let code = stan_code(simplex_fit)
        @test occursin(r"array\[n\] simplex\[k\] p_cell", stan_block(code, "parameters"))
        @test occursin(r"p_cell\[plate_i\w*\] ~ dirichlet", stan_block(code, "model"))
    end
    @test LogDensityProblems.dimension(instantiate(simplex_fit)) == 3 * (3 - 1)

    # `ordered` family: N cells × K free coords each.
    ordered_cell = @slic (; n = 2, k = 4) begin
        p ~ plate(; outer = (n,)) do g
            c::ordered[k] ~ normal(0.0, 1.0)
            c
        end
    end
    @test stanc_compiles(ordered_cell)
    # No likelihood: the exchangeable `ordered` prior re-draws per cell as the
    # sorted iid draw (snag ordered-prior-re-c3734f49), into the native
    # `array[n] ordered[k]` declaration in gq.
    let code = stan_code(ordered_cell)
        @test strip(stan_block(code, "parameters")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin(r"array\[n\] ordered\[k\] p_c;", gq)
        @test occursin(r"p_c\[plate_i\w*\] = sort_asc\(normal_vector_rng\(k, 0\.0, 1\.0\)\);", gq)
    end
    @test LogDensityProblems.dimension(instantiate(ordered_cell)) == 0
    # With a likelihood on the collected result it is the sampled parameter:
    # N cells × K free coords each.
    ordered_fit = Base.merge(ordered_cell, quote
        obs ~ normal(p[1][1], 0.5)
    end)(; obs = [0.2])
    @test stanc_compiles(ordered_fit)
    @test occursin(r"array\[n\] ordered\[k\] p_c;", stan_block(stan_code(ordered_fit), "parameters"))
    @test LogDensityProblems.dimension(instantiate(ordered_fit)) == 2 * 4

    # N-dimensional outer: `array[a, b] simplex[k]`.
    nd_cell = @slic (; a = 2, b = 2, k = 3) begin
        p ~ plate(; outer = (a, b)) do i, j
            c::simplex[k] ~ dirichlet(rep_vector(1.0, k))
            c
        end
    end
    @test stanc_compiles(nd_cell)
    # prior-only ⇒ the N-D constrained cell declaration lives in gq …
    @test occursin(r"array\[a, b\] simplex\[k\] p_c;", stan_block(stan_code(nd_cell), "generated quantities"))
    # … and is the sampled parameter once a likelihood consumes the result.
    nd_fit = Base.merge(nd_cell, quote
        obs ~ normal(p[1, 1], 0.5)
    end)(; obs = [0.2, 0.3, 0.5])
    @test stanc_compiles(nd_fit)
    @test occursin(r"array\[a, b\] simplex\[k\]", stan_block(stan_code(nd_fit), "parameters"))

    # Control: an UNCONSTRAINED `vector[k]` cell keeps the dense `matrix[k,n]` packing.
    plain_cell = @slic (; n = 3, k = 3) begin
        p ~ plate(; outer = (n,)) do g
            z::vector[k] ~ std_normal()
            z
        end
    end
    @test transpiles(plain_cell)
    @test occursin("matrix[k, n] p_z", stan_block(stan_code(plain_cell), "generated quantities"))

    # Still-unsupported constrained cells reject cleanly (no invalid Stan):
    #   ragged simplex — Stan cannot declare `array[n] simplex[K[g]]` (varying K).
    @test !transpiles(@slic (; K = [2, 3, 4]) begin
        p ~ plate(; outer = length(K)) do g
            c::simplex[K[g]] ~ dirichlet(rep_vector(1.0, K[g]))
            c
        end
    end; re = false)

    # A constrained MATRIX family cell now COLLECTS as
    # `array[n] cholesky_factor_corr[k]` (snag stanblocks-plate-248f67d3 — the
    # rejection asserted here before the capability landed).
    let chol_cell = @slic (; n = 2, k = 3) begin
            p ~ plate(; outer = (n,)) do g
                L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
                L
            end
        end
        @test transpiles(chol_cell)
        # Prior-only program: the whole plate lowers to generated quantities
        # (the same rule the plain-vector control above follows).
        @test occursin(
            "array[n] cholesky_factor_corr[k] p_L",
            stan_block(stan_code(chol_cell), "generated quantities"),
        )
    end
end

"""
Verify `slic: BRM-shaped ragged constraints compose with plate` in an isolated test item.
"""
@testitem "slic: BRM-shaped ragged constraints compose with plate" tags=[:slic, :plate, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_plate_ragged_brm_model)
    @test stanc_compiles(c3_plate_ragged_brm_model)
    code = stan_code(c3_plate_ragged_brm_model)

    let parameters = stan_block(code, "parameters")
        @test occursin("p_free__rcm_", parameters)
        @test occursin(r"vector\[sum\(b_cell_z__pl_len\)\] b_cell_z\b", parameters)
    end
    let tp = stan_block(code, "transformed parameters")
        @test occursin("cholesky_factor_corr_jacobian", tp)
        @test occursin("to_matrix", tp)
        @test occursin(r"(?s)cell\[.*?\]\s*=\s*\(.*?to_matrix.*?\*.*?cell_z\b", tp)
    end
    let model_block = stan_block(code, "model")
        @test occursin("~ lkj_corr_cholesky(2.0)", model_block)
        @test occursin(r"(?s)cell_z\[.*?\]\s*~\s*std_normal", model_block)
        @test occursin(r"y ~ normal\(sum\(b\[", model_block)
    end
end

"""
Verify `slic: fixed-width constrained matrix accepted by matrix-typed plate cell` in an isolated test item.
"""
@testitem "slic: fixed-width constrained matrix accepted by matrix-typed plate cell" tags=[:slic, :plate, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_plate_fixed_correlated_model)
    @test stanc_compiles(c3_plate_fixed_correlated_model)
    code = stan_code(c3_plate_fixed_correlated_model)
    # Constraint metadata preserved at the caller: `L` keeps its cholesky
    # declaration and lkj prior, and the matrix-typed cell inlines against it.
    @test occursin("cholesky_factor_corr[k] L", stan_block(code, "parameters"))
    @test occursin("~ lkj_corr_cholesky(2.0)", stan_block(code, "model"))
    @test occursin("diag_pre_multiply(tau, L)", stan_block(code, "transformed parameters"))
end

"""
Verify `slic: public plate inside a called submodel` in an isolated test item.
"""
@testitem "slic: public plate inside a called submodel" tags=[:slic, :plate, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag regression (plate-inside-cal-69cec8bc): a fixed-vector plate in a CALLED
    # submodel body. Previously threw `TypeError: ... expected StanModel, got
    # SubModel` at `_plate_discover`. Fresh cell collections discover + emit under
    # their flattened (global) names at the root; `rv` keeps its local alias.
    @test transpiles(c3_plate_in_submodel_model)
    @test stanc_compiles(c3_plate_in_submodel_model)
    code = stan_code(c3_plate_in_submodel_model)
    # The submodel-internal cell `z` is a root parameter under its flattened name.
    # Namespaced under the inner plate result `b` (→ `b_z`), then flattened by the
    # submodel binding `b` (→ `b_b_z`).
    @test occursin(r"matrix\[k, n_groups\] b_b_z", stan_block(code, "parameters"))
    @test occursin(r"b_b_z\[:, b_plate_i__pl_\d+\]\s*~\s*std_normal", stan_block(code, "model"))
    let tp = stan_block(code, "transformed parameters")
        @test occursin(r"b_b\[:, b_plate_i__pl_\d+\]\s*=", tp)
        @test occursin(r"matrix\[k, n_groups\] b\s*=\s*b_b", tp)
    end

    # Identical parameters + target as the top-level plate ⇒ identical log density
    # and gradient. The top-level plate path is already covered above.
    p_sub = instantiate(stan_model(c3_plate_in_submodel_model))
    p_ref = instantiate(stan_model(c3_plate_in_submodel_reference))
    @test LogDensityProblems.dimension(p_sub) == LogDensityProblems.dimension(p_ref)
    for v in (
        cos.(1:LogDensityProblems.dimension(p_sub)) .* 0.7,
        sin.(1:LogDensityProblems.dimension(p_sub)),
        fill(0.15, LogDensityProblems.dimension(p_sub)),
        collect(range(-1.0, 1.0; length=LogDensityProblems.dimension(p_sub))),
    )
        @test LogDensityProblems.logdensity(p_sub, v) ≈
              LogDensityProblems.logdensity(p_ref, v) atol=1e-8
        _, g_sub = LogDensityProblems.logdensity_and_gradient(p_sub, v)
        _, g_ref = LogDensityProblems.logdensity_and_gradient(p_ref, v)
        @test g_sub ≈ g_ref atol=1e-8
    end

    # Snag regression (plate-submodel-c-f792c57a): caller names ≠ submodel arg names.
    # Both the fresh cell `b_b_z` (`z` namespaced under the plate result `b`, then
    # flattened by the submodel binding `b`) and the `rv` `b_b` must be sized by the
    # CALLER's `P`/`G`, never the raw submodel-local `k`/`n_groups` (absent at the root).
    @test transpiles(c3_plate_in_submodel_renamed)
    @test stanc_compiles(c3_plate_in_submodel_renamed)
    let rcode = stan_code(c3_plate_in_submodel_renamed)
        @test occursin(r"matrix\[P, G\] b_b_z", stan_block(rcode, "parameters"))
        let tp = stan_block(rcode, "transformed parameters")
            @test occursin(r"b_b\[:, b_plate_i__pl_\d+\]\s*=", tp)
            @test occursin(r"matrix\[P, G\] b\s*=\s*b_b", tp)
        end
        # The raw submodel-local size names must NOT leak into the emitted Stan.
        @test !occursin("n_groups", rcode)
        @test !occursin(r"\[k,|, k\]", rcode)
    end
    p_ren = instantiate(stan_model(c3_plate_in_submodel_renamed))
    p_ren_ref = instantiate(stan_model(c3_plate_in_submodel_renamed_reference))
    @test LogDensityProblems.dimension(p_ren) == LogDensityProblems.dimension(p_ren_ref)
    for v in (
        cos.(1:LogDensityProblems.dimension(p_ren)) .* 0.7,
        sin.(1:LogDensityProblems.dimension(p_ren)),
        collect(range(-1.0, 1.0; length=LogDensityProblems.dimension(p_ren))),
    )
        @test LogDensityProblems.logdensity(p_ren, v) ≈
              LogDensityProblems.logdensity(p_ren_ref, v) atol=1e-8
        _, g_ren = LogDensityProblems.logdensity_and_gradient(p_ren, v)
        _, g_ren_ref = LogDensityProblems.logdensity_and_gradient(p_ren_ref, v)
        @test g_ren ≈ g_ren_ref atol=1e-8
    end

    # Ragged vector cells inside a submodel (snag `emit-stan-code-f-2c7ed92c`)
    # store the call's flat memory under its flattened names, sized by the
    # cell's data size read through the loop index (not invalid Stan such as
    # `matrix[K[sub_g], …]`, nor the do-parameter's flattened name `b_g`): the
    # same parameters, density and gradient as the plate written at model scope.
    @slic c3_plate_ragged_in_sub(K::int[3]) = begin
        b ~ plate(; outer=length(K)) do g
            z::vector[K[g]] ~ std_normal()
            z
        end
        return b
    end
    ragged_called = @slic (;K=[2, 3, 4], y=0.3) begin
        b ~ c3_plate_ragged_in_sub(K)
        y ~ normal(sum(b[1]), 1.0)
    end
    ragged_written = @slic (;K=[2, 3, 4], y=0.3) begin
        b_b ~ plate(; outer=length(K)) do g
            z::vector[K[g]] ~ std_normal()
            z
        end
        y ~ normal(sum(b_b[1]), 1.0)
    end
    @test stanc_compiles(ragged_called)
    @test occursin("vector[sum(b_b_z__pl_len)] b_b_z;", stan_block(stan_code(ragged_called), "parameters"))
    p_rag = instantiate(stan_model(ragged_called))
    p_rag_ref = instantiate(stan_model(ragged_written))
    @test LogDensityProblems.dimension(p_rag) == LogDensityProblems.dimension(p_rag_ref) == 9
    for v in (cos.(1:9) .* 0.7, sin.(1:9))
        @test LogDensityProblems.logdensity_and_gradient(p_rag, v) ==
              LogDensityProblems.logdensity_and_gradient(p_rag_ref, v)
    end
end

"""
Verify `slic: ragged simplex uses TP-inlined constraint transforms` in an isolated test item.
"""
@testitem "slic: ragged simplex uses TP-inlined constraint transforms" tags=[:slic, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @test transpiles(c3_ragged_simplex_model)
    @test stanc_compiles(c3_ragged_simplex_model)
    code = stan_code(c3_ragged_simplex_model)

    @test occursin(r"vector\[sum\(jbroadcasted_sub", stan_block(code, "parameters"))
    let tp = stan_block(code, "transformed parameters")
        @test occursin("simplex_jacobian", tp)
        @test occursin("for(", tp)
        @test !occursin("tuple(", tp)
        @test !occursin(r"array\[.*\]\s+int", tp)
    end

    @test transpiles(c3_ragged_simplex_informative_model)
    @test stanc_compiles(c3_ragged_simplex_informative_model)
    informative_code = stan_code(c3_ragged_simplex_informative_model)
    let model_block = stan_block(informative_code, "model")
        @test occursin(r"for\(g__rc_\d+ in 1:num_elements\(K\)\)", model_block)
        @test occursin(r"p_mem__rc_\d+\[.*\] ~ dirichlet", model_block)
        @test occursin("alpha", model_block)
    end
end

"""
Verify `slic: ragged Cholesky factors use flattened matrix carriers` in an isolated test item.
"""
@testitem "slic: ragged Cholesky factors use flattened matrix carriers" tags=[:slic, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    cases = (
        (c3_ragged_cholesky_corr_model, "cholesky_factor_corr_jacobian", 4),
        (c3_ragged_cholesky_cov_model, "cholesky_factor_cov_jacobian", 10),
    )
    for (model, jacobian, expected_dimension) in cases
        @test transpiles(model)
        problem = instantiate(model)
        @test LogDensityProblems.dimension(problem) == expected_dimension
        @test isfinite(LogDensityProblems.logdensity(problem, zeros(expected_dimension)))

        code = stan_code(model)
        @test occursin("p_free__rcm_", stan_block(code, "parameters"))
        let tp = stan_block(code, "transformed parameters")
            @test occursin(jacobian, tp)
            @test occursin("to_vector", tp)
            @test occursin("for(", tp)
            @test !occursin("tuple(", tp)
            @test !occursin(r"array\[.*\]\s+int", tp)
        end
        @test occursin("to_matrix", stan_block(code, "model"))
    end
    @test transpiles(c3_ragged_cholesky_corr_informative_model)
    @test stanc_compiles(c3_ragged_cholesky_corr_informative_model)
    # The emitter LINE-WRAPS any multi-argument call, so `.` (which does not
    # match a newline) can never span this one and the old single-line regex
    # asserted a shape the emitter had stopped producing. MEASURED model block:
    #
    #     for(g__rcm_1 in 1:num_elements(K)) {
    #         to_matrix(
    #             p_mem__rcm_1[ragged_start(c_end__rcm_1, g__rcm_1):ragged_end(c_end__rcm_1, g__rcm_1)],
    #             K[g__rcm_1],
    #             K[g__rcm_1]
    #         ) ~ lkj_corr_cholesky(2.0);
    #     }
    #
    # The wrap is GENERAL pretty-printing, not something specific to this call
    # or to the ragged path: the sibling `y ~ normal(sum(to_vector(...)), 0.1)`
    # in the same block wraps identically, and the model still passes
    # `stanc_compiles` (asserted two lines above). So relaxing the assertion is
    # not papering over an emission change — the Stan is right and the test was
    # stale.
    #
    # `(?s)` + lazy quantifiers is the house style for a wrapped call (see the
    # `b_cell` assertion in the plate item). Tightened while here: name
    # the ragged memory slice and BOTH square dimensions, so this now checks the
    # informative prior lands on the reconstructed per-group matrix rather than
    # merely that some `to_matrix` appears somewhere before the `~`.
    @test occursin(
        r"(?s)to_matrix\(\s*p_mem__rcm_\d+\[.*?\],\s*K\[.*?\],\s*K\[.*?\]\s*\)\s*~\s*lkj_corr_cholesky\(2\.0\)",
        stan_block(stan_code(c3_ragged_cholesky_corr_informative_model), "model"),
    )
end

"""
Verify `slic: ragged ordered constrained parameters` in an isolated test item.
"""
@testitem "slic: ragged ordered constrained parameters" tags=[:slic, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    Ks = [1, 2, 4]
    ordered_model = @slic (;Ks, y=0.2) begin
        p::ordered[Ks] ~ flat()
        y ~ normal(sum(p[1]), 1.0)
    end
    positive_model = @slic (;Ks, y=0.2) begin
        p::positive_ordered[Ks] ~ flat()
        y ~ normal(sum(p[1]), 1.0)
    end

    for (model, jacobian) in (
        (ordered_model, "ordered_jacobian"),
        (positive_model, "positive_ordered_jacobian"),
    )
        @test transpiles(model)
        @test stanc_compiles(model)
        code = stan_code(model)
        @test LogDensityProblems.dimension(instantiate(stan_model(model))) == sum(Ks)

        let parameters = stan_block(code, "parameters")
            @test occursin(r"\bvector\[[^]]+\] p_free__rc_\d+;", parameters)
            @test !occursin("p_mem__rc_", parameters)
        end
        let tp = stan_block(code, "transformed parameters")
            @test occursin(r"\bvector\[[^]]+\] p_mem__rc_\d+;", tp)
            @test occursin(jacobian, tp)
        end
        @test !occursin(r"p_free__rc_\d+\s*~", stan_block(code, "model"))
    end

    @test transpiles(c3_ragged_ordered_informative_model)
    @test stanc_compiles(c3_ragged_ordered_informative_model)
    @test occursin(
        r"p_mem__rc_\d+\[.*\] ~ normal\(0\.0, 1\.0\)",
        stan_block(stan_code(c3_ragged_ordered_informative_model), "model"),
    )

    unsupported_matrix_family = @slic (;Ks, y=0.2) begin
        p::corr_matrix[Ks] ~ flat()
        y ~ normal(p[1, 1], 1.0)
    end
    @test !transpiles(unsupported_matrix_family; re=false)
end

"""
Verify `slic: computed observation LHS whose first operand is a literal`.

A data-only LHS expression is a legal observation (`(sum(v) + c) ~ normal(…)`).
When its FIRST operand is a literal — `(2.0 * sum(v))`, `(1.0 + sum(v))` — the
sampling passes found the observed base by descending `args[1]` with the fill-only
`_base_lhs_symbol`, reached the `Float64`, and died in transpile with
`MethodError: no method matching _base_lhs_symbol(::Float64)`, naming neither the
LHS nor a remedy (todo `2026-10-19T11-41-40-279-1lj0zue`). Such an LHS is a computed
observation with no base variable (`_sampling_lhs_key` → `nothing`): it lands in
the model block, gets no `_gen` twin, and marks no input observed.
"""
@testitem "slic: computed observation LHS whose first operand is a literal" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    obs(d) = [i.name for i in d.inputs if i.observed]
    for (model, line) in (
        (@slic((; v = [0.1, 0.2, 0.3]), begin
            mu ~ std_normal()
            (2.0 * sum(v)) ~ normal(mu, 1.0)
        end), "(2.0 * sum(v)) ~ normal(mu, 1.0);"),
        (@slic((; v = [0.1, 0.2, 0.3]), begin
            mu ~ std_normal()
            (1.0 + sum(v)) ~ normal(mu, 1.0)
        end), "(1.0 + sum(v)) ~ normal(mu, 1.0);"),
        # The literal sits two levels down: `+(*(2.0, sum(v)), c)`.
        (@slic((; v = [0.1, 0.2, 0.3], c = 1.0), begin
            mu ~ std_normal()
            (2.0 * sum(v) + c) ~ normal(mu, 1.0)
        end), "((2.0 * sum(v)) + c) ~ normal(mu, 1.0);"),
    )
        @test transpiles(model)
        @test stanc_compiles(model)
        code = stan_code(model)
        @test occursin(line, stan_block(code, "model"))
        @test !occursin("v_gen", code)
        @test isempty(obs(stan_descriptor(model; name = :computed)))
    end

    # The draw-in-likelihood refusal still names the draw for such an LHS; its
    # hold-out remedy needs a variable to hold out, so it offers only the other one.
    # refused: a likelihood term reading an `_rng` draw is not a log density
    # (snag `rng-draw-read-by-9ad81a23`).
    err = try
        stan_code(@slic((; v = [0.1, 0.2, 0.3]), begin
            mu0 ~ std_normal()
            b = normal_rng(mu0, 1.0)
            (2.0 * sum(v)) ~ normal(b, 1.0)
        end))
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing
    @test occursin("is a likelihood term, but it reads `b`: a random draw", err)
    @test occursin("Compute the location without an `_rng` call.", err)
    @test !occursin("maybecv", err)
    @test !occursin("MethodError", err)
end

"""
Verify `slic: ragged data indexes as a first-class container outside a plate`.

Decision `2026-07-17T00-14-01-598-1g0cf6y` (approach B, commit 197f5be): ragged
`Vector{Vector{<:Real}}` DATA now mints a NOMINAL `RaggedVector` usertype at ingest
(`stan_type`, builtin.jl), so `y[g]` slices to the g-th group vector and `length(y)`
counts groups in ANY model body — not only inside a plate. Backward-compatible by
construction: `RaggedVector <: types.usertype <: types.ntup` with `(:mem, :ends)`
arg_types, so every certified-ntup consumer (`_ragged_group_arg`, the plate ragged
slicer) keeps matching; the NEW `y[g]`-anywhere capability comes from RaggedVector's
own getindex/length UDFs firing on a bound (non-construction) data name. This is the
non-plate regression the plate testitems above never exercised (their ragged carriers
are PARAMETERS built by the plate, not ingested `Vector{Vector}` DATA).
"""
@testitem "slic: ragged data indexes as a first-class container outside a plate" tags=[:slic, :ragged, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    ragged = [[0.1, 0.2], [0.3, 0.4, 0.5], [0.6]]

    # `y[g]` (literal AND data-driven index) + `length(y)`, all OUTSIDE any plate.
    model = @slic (; y=ragged, g=2) begin
        mu ~ std_normal()
        first_group = y[1]
        driven_group = y[g]
        n_groups = length(y)
        (sum(first_group) + sum(driven_group) + n_groups) ~ normal(mu, 1.0)
    end

    @test transpiles(model)
    @test stanc_compiles(model)

    code = stan_code(model)
    # Ragged data materialises as a SINGLE `tuple(vector, array[] int)` data var —
    # both components are DATA, so Stan's "no integer (transformed) parameter tuple"
    # restriction does not apply.
    @test occursin(r"tuple\(vector\[y_mem_n\], array\[y_ends_n\] int\) y;", stan_block(code, "data"))
    let td = stan_block(code, "transformed data")
        # `y[g]` routes through RaggedVector's getindex UDF (a bound data name is NOT a
        # construction), sized by the data-qualified per-group length. A real-backed
        # group reads as a `vector` (the UDF's element type is now computed from the
        # carrier — `typeof(rv.mem[1])` — so an int-backed group would read as
        # `array[] int`; snag ragged-int-obser-771dd259). The size expression is the
        # group length, whether spelled as the `ragged_length_RaggedVector(y, 1)` UDF
        # call or its inlined `ragged_end - ragged_start + 1` equivalent.
        @test occursin("getindex_RaggedVector(y, 1)", td)
        @test occursin("getindex_RaggedVector(y, g)", td)
        @test occursin(r"vector\[[^\n]*RaggedVector\(y, 1\)[^\n]*\] first_group", td)
        # `length(y)` counts groups via `size(ends)`.
        @test occursin("num_elements_RaggedVector(y)", td)
    end

    # End-to-end through BridgeStan: one free parameter (`mu`), finite lp + gradient.
    problem = instantiate(model)
    @test LogDensityProblems.dimension(problem) == 1
    lp, grad = LogDensityProblems.logdensity_and_gradient(problem, [0.5])
    @test isfinite(lp)
    @test all(isfinite, grad)
end

"""
Verify `slic: EachCol / EachRow are first-class column/row matrix views`.

Decision `2026-07-17T02-25-53-568-igj5dy` (commit 38bbada): `EachCol(X)` / `EachRow(X)`
make a matrix's columns / rows a first-class indexable container everywhere — the
eachcol/eachrow analogue of the ragged-data `RaggedVector` (item above). A construction
is a zero-cost COMPILE-TIME view (verbatim-bound, no wrapper tuple): `EachCol(X)[j]`
lowers to Stan's native `col(X, j)`, `EachRow(X)[i]` to `row(X, i)`, and
`length(EachCol(X))` to `cols(X)`. Pairs with `plate` to broadcast a submodel over
columns. (EachSlice deferred — it would need 3-D+ container support.)
"""
@testitem "slic: EachCol / EachRow are first-class column/row matrix views" tags=[:slic, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    X = reshape(collect(1.0:15.0), 3, 5)   # deterministic 3×5

    # (1) column/row indexing OUTSIDE a plate, end-to-end through BridgeStan.
    model = @slic (; X=X, y=0.3) begin
        beta ~ std_normal(; n=3)           # sized == rows(X)
        w    ~ std_normal(; n=5)           # sized == cols(X)
        a = EachCol(X)[1]' * beta          # col(X,1)' * beta  (scalar)
        b = EachRow(X)[2] * w              # row(X,2) * w      (scalar)
        y ~ normal(a + b, 1.0)
    end
    @test transpiles(model)
    @test stanc_compiles(model)
    code = stan_code(model)
    # Zero-cost view: the matrix materialises directly, no wrapper tuple.
    @test occursin(r"matrix\[X_m, X_n\] X;", stan_block(code, "data"))
    @test !occursin("tuple(", code)
    # `[j]`/`[i]` lower to Stan-native col/row.
    @test occursin("col(X, 1)", code)
    @test occursin("row(X, 2)", code)
    # dim = beta(3) + w(5); finite lp + gradient.
    problem = instantiate(model)
    @test LogDensityProblems.dimension(problem) == 8
    lp, grad = LogDensityProblems.logdensity_and_gradient(problem, fill(0.2, 8))
    @test isfinite(lp)
    @test all(isfinite, grad)

    # (2) `length(EachCol(X))` == cols(X), usable as a parameter size.
    sized = @slic (; X=X, y=0.3) begin
        n = length(EachCol(X))
        w ~ std_normal(; n=n)
        y ~ normal(sum(w), 1.0)
    end
    @test transpiles(sized)
    @test stanc_compiles(sized)
    @test occursin("cols(X)", stan_code(sized))

    # (3) plate broadcasts a submodel over columns — `EachCol(X)` as the iterable.
    plated = @slic (; X=X, y=0.3) begin
        beta ~ std_normal(; n=3)
        s ~ plate(EachCol(X); outer=5) do xj
            dot_product(xj, beta)
        end
        y ~ normal(sum(s), 1.0)
    end
    @test transpiles(plated)
    @test stanc_compiles(plated)
    @test occursin(
        r"s\[plate_i\w*\] = dot_product\(col\(X, plate_i\w*\), beta\)",
        stan_block(stan_code(plated), "transformed parameters"),
    )
end

"""
Run stanc over every PosteriorDB model for which StanBlocks ships a SLIC implementation.
"""
@testitem "posteriordb: implemented models pass stanc" tags=[:posteriordb, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    pdb = PosteriorDB.database()
    failures = Pair{String,String}[]
    for posterior_name in PosteriorDB.posterior_names(pdb)
        post = StanBlocks.slic_implementation(PosteriorDB.posterior(pdb, posterior_name))
        isnothing(post) && continue
        try
            result = stanc_check(stan_code(post); warn_pedantic=false)
            result.ok || push!(failures, posterior_name => result.output)
        catch err
            push!(failures, posterior_name => sprint(showerror, err))
        end
    end
    if !isempty(failures)
        summaries = map(failures) do (name, message)
            compact = replace(strip(message), r"\s+" => " ")
            "$(name): $(first(compact, min(length(compact), 300)))"
        end
        error("$(length(failures)) PosteriorDB implementations failed stanc:\n" * join(summaries, "\n"))
    end
    @test isempty(failures)
end

"""
Verify that ordinary model display is semantic observation, never an implicit
trace or Stan-source rendering pass. The invalid declaration is deliberately a
valid `SlicModel` but cannot be traced; every default MIME must still render it.
"""
@testitem "slic: model display is semantic and non-transpiling" tags=[:slic, :display] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    untraced = @slic (; y = [1.0]) begin
        if true
            y ~ normal(0.0, 1.0)
        end
    end

    compact = sprint(show, untraced)
    plain = sprint(show, MIME"text/plain"(), untraced)
    markdown = sprint(show, MIME"text/markdown"(), untraced)
    html = sprint(show, MIME"text/html"(), untraced)

    @test occursin("SlicModel", compact) && occursin("untraced", compact)
    @test occursin("bound inputs", plain) && occursin("y", plain)
    @test occursin("Model declaration", markdown)
    @test occursin("data-stanblocks-stage=\"untraced\"", html)
    @test occursin("data-stanblocks-input=\"y\"", html)
    @test !occursin("hx-", html)
    @test all(out -> !occursin("parameters {", out), (compact, plain, markdown, html))
    @test showable(MIME"text/markdown"(), untraced)
    @test showable(MIME"text/html"(), untraced)
    @test_throws StanBlocksError stan_code(untraced)

    traced = stan_model(@slic (; obs = 0.0) begin
        loc ~ std_normal()
        obs ~ normal(loc, 1.0)
    end)
    traced_plain = sprint(show, MIME"text/plain"(), traced)
    traced_markdown = sprint(show, MIME"text/markdown"(), traced)
    traced_html = sprint(show, MIME"text/html"(), traced)

    @test occursin("StanModel", sprint(show, traced))
    @test occursin("observed", traced_plain)
    @test occursin("outputs:", traced_plain) && occursin("operations:", traced_plain)
    @test occursin("#### Outputs", traced_markdown)
    @test occursin("data-stanblocks-stage=\"traced\"", traced_html)
    @test occursin("data-stanblocks-operation=\"fit\"", traced_html)
    @test !occursin("hx-", traced_html)
    @test all(out -> !occursin("parameters {", out),
        (traced_plain, traced_markdown, traced_html))

    code = stan_code(traced)
    @test occursin("parameters {", code)
    @test occursin("model {", code)
end

"""
Verify that `stan_descriptor` exposes the exact ordered Stan-functions
inventory used by emission, including legal stable names for leading-underscore
Julia bindings, source spans, direct dependency links, and a fail-closed
transitive-closure selector.

The nested helpers live in this test item's generated module (not `Main`) so
the probe also exercises the user-module sibling-resolution path that BRM uses.
"""
@testitem "slic: descriptor exposes included definition inventory and closure" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun _sb_descriptor_leaf(x::real)::real = x + 0.25
    @deffun _sb_descriptor_inner(x::real)::real = 2.0 * _sb_descriptor_leaf(x)
    @deffun _sb_descriptor_outer(x::real)::real = _sb_descriptor_inner(x) - 1.0
    @deffun _sb_descriptor_other(x::real)::real = square(x)

    model = @slic (; y = [0.25, -0.1]) begin
        theta ~ normal(0.0, 1.0)
        y ~ normal(
            _sb_descriptor_outer(theta) + _sb_descriptor_other(theta),
            1.0,
        )
    end
    code = stan_code(model)
    d = stan_descriptor(model; name = :definition_inventory)
    names = [f.name for f in d.definitions]

    outer_i = only(findall(==(:u_sb_descriptor_outer), names))
    inner_i = only(findall(==(:u_sb_descriptor_inner), names))
    leaf_i = only(findall(==(:u_sb_descriptor_leaf), names))
    other_i = only(findall(==(:u_sb_descriptor_other), names))
    @test outer_i < inner_i < leaf_i
    @test other_i ∉ (outer_i, inner_i, leaf_i)

    outer = stan_definition(d, :u_sb_descriptor_outer)
    inner = stan_definition(d, "u_sb_descriptor_inner")
    leaf = stan_definition(d, :u_sb_descriptor_leaf)
    @test outer.name == :u_sb_descriptor_outer
    @test outer.binding == :_sb_descriptor_outer
    @test outer.kind == :function
    @test outer.signature == "real u_sb_descriptor_outer(real x)"
    @test outer.dependencies == (:u_sb_descriptor_inner,)
    @test outer.dependency_signatures == (inner.signature,)
    @test inner.binding == :_sb_descriptor_inner
    @test leaf.binding == :_sb_descriptor_leaf
    @test inner.dependencies == (:u_sb_descriptor_leaf,)
    @test inner.dependency_signatures == (leaf.signature,)
    @test isempty(leaf.dependencies) && isempty(leaf.dependency_signatures)

    # Source is rendered through StanIO (no trace-time `::type` annotations),
    # and every span points back into the exact full source returned publicly.
    @test !occursin("::", outer.source)
    @test all(d.definitions) do f
        String(SubString(code, first(f.span), last(f.span))) == f.source
    end
    @test first(outer.span) < first(inner.span) < first(leaf.span)

    closure = stan_definition_closure(d, :u_sb_descriptor_outer)
    @test [f.name for f in closure] == [
        :u_sb_descriptor_outer,
        :u_sb_descriptor_inner,
        :u_sb_descriptor_leaf,
    ]
    @test :u_sb_descriptor_other ∉ [f.name for f in closure]
    @test stan_definition_closure(d, (outer,)) == closure
    @test stanc_compiles(model)

    # The emitted name can differ from the author binding for specialised
    # helpers; expose both so consumers never reverse-engineer mangling.
    broadcasted = stan_definition(d, :jbroadcasted_normal_lpdfs)
    @test broadcasted.binding == :jbroadcasted
    @test broadcasted.binding != broadcasted.name

    missing_err = try
        stan_definition(d, :_sb_descriptor_absent)
    catch e
        sprint(showerror, e)
    end
    @test occursin("has no included definition `_sb_descriptor_absent`", missing_err)
    @test occursin("`u_sb_descriptor_outer`", missing_err)
    @test_throws ErrorException stan_definition_closure(d, :_sb_descriptor_absent)
end

"""
Verify the descriptor surface — `stan_descriptor` / `stan_operation` /
`stan_execute` — reflects one `@slic` declaration as identity + inputs + outputs
+ DERIVED operations, and fails closed on the cases a consumer cannot recover
from (an operation the model does not offer, a name that is both an input and an
output, an unbound required input).

Todo `Expose descriptor-bearing executable semantic models`: downstream
(BRM / SbPMX) must mount a StanBlocks model without maintaining its own parallel
operation list, so every assertion here is about something being DERIVED rather
than declared twice.
"""
@testitem "slic: model descriptor reflects inputs, outputs and derived operations" tags=[:slic, :descriptor] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    base = @slic (; x = [1.0, 2.0, 3.0, 4.0, 5.0], y = [0.2, -0.1, 0.3, 0.0, 0.4]) begin
        sigma ~ exponential(1.0)
        beta ~ normal(0.0, 10.0)
        y ~ normal(beta * x, sigma)
    end
    d = stan_descriptor(base; name = :demo)

    # --- identity ------------------------------------------------------------
    @test d.name == :demo
    # Content-derived, so reflecting the same model twice agrees, and it agrees
    # with the key `instantiate` caches the compiled artifact under.
    @test d.id == stan_descriptor(base).id
    @test d.id == string(hash(stan_code(base)); base = 16)
    # The gensym'd model name must NOT leak into the identity.
    @test stan_descriptor(base; name = :other).id == d.id
    changed = @slic (; x = [1.0, 2.0, 3.0, 4.0, 5.0], y = [0.2, -0.1, 0.3, 0.0, 0.4]) begin
        sigma ~ exponential(2.0)
        beta ~ normal(0.0, 10.0)
        y ~ normal(beta * x, sigma)
    end
    @test stan_descriptor(changed).id != d.id

    # --- inputs --------------------------------------------------------------
    ins = Dict(i.name => i for i in d.inputs)
    @test haskey(ins, :y) && haskey(ins, :x)
    # `y` is what the model conditions on; `x` is a covariate. That distinction
    # comes from walking the traced `~` statements, not from any naming rule.
    @test ins[:y].observed
    @test !ins[:x].observed
    @test ins[:y].type == :vector && ins[:x].type == :vector
    @test ins[:y].value == [0.2, -0.1, 0.3, 0.0, 0.4]
    @test !ins[:y].held_out
    @test !any(i -> i.inlined, d.inputs)
    # `y_n` IS a data-block entry (it reaches the JSON), but it is another
    # input's declared size — re-binding `y` re-derives it, so a generated form
    # must never ask for it.
    @test ins[:y].size == (:y_n,)
    @test ins[:y_n].derived && !ins[:y].derived
    @test StanBlocks.required_inputs(d) == (:y, :x)

    # --- outputs + generative semantics --------------------------------------
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:sigma].kind == :parameter && outs[:sigma].generative == :posterior
    @test outs[:beta].kind == :parameter
    # `exponential` implies a positive support; the descriptor reports the
    # constraint the declaration actually carries.
    @test outs[:sigma].constraints.lower == 0.0
    # The compiler-owned twins are labelled by ROLE and point back at the
    # observation they derive from — a consumer never parses the `_gen` suffix.
    @test outs[:y_gen].kind == :generated_quantity
    @test outs[:y_gen].generative == :draw
    @test outs[:y_gen].source == :y
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test outs[:y_likelihood].source == :y
    @test [o.name for o in d.outputs if o.generative == :draw] == [:y_gen]

    # --- operations are DERIVED, not listed ----------------------------------
    opnames = [op.name for op in d.operations]
    @test opnames == [:transpile, :instantiate, :fit, :predict, :pointwise_loglik]
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)
    @test :y in stan_operation(d, :fit).inputs
    @test stan_operation(d, :transpile).inputs == ()
    @test stan_execute(d, :transpile) == stan_code(base)

    # A prior-predictive model has no likelihood, hence no `:fit` — and no
    # observation, hence no `:predict`.
    prior_only = @slic (;) begin
        sigma ~ exponential(1.0)
        beta ~ normal(0.0, 10.0)
    end
    pd = stan_descriptor(prior_only; name = :prior_only)
    @test [op.name for op in pd.operations] == [:transpile, :instantiate]

    # cv-held-out: the ONLY observation moves to generated quantities, so the
    # model can still be instantiated but there is nothing left to fit.
    heldout = base(; y = StanBlocks.stan.maybecv(:y, [0.2, -0.1, 0.3, 0.0, 0.4]))
    hd = stan_descriptor(heldout; name = :heldout)
    @test Dict(i.name => i for i in hd.inputs)[:y].held_out
    @test :fit ∉ [op.name for op in hd.operations]
    @test :predict in [op.name for op in hd.operations]

    # --- fail closed ---------------------------------------------------------
    # (a) an operation the model does not offer names the ones it does.
    err = try; stan_operation(pd, :fit); catch e; sprint(showerror, e); end
    @test occursin("has no `fit` operation", err)
    @test occursin("`transpile`", err) && occursin("`instantiate`", err)
    @test_throws ErrorException stan_execute(pd, :predict; draws = [0.0], seed = 1)

    # (b) `:transpile` takes no keywords — silently ignoring them would look
    #     like a data re-bind that never happened.
    @test_throws ErrorException stan_execute(d, :transpile; y = [1.0])

    # (c) a data variable colliding with a compiler-owned twin cannot be
    #     resolved automatically: every consumer keys on the name.
    collide = @slic (; y = [0.2, -0.1], y_gen = [1.0, 2.0]) begin
        mu ~ normal(sum(y_gen), 1.0)
        y ~ normal(mu, 1.0)
    end
    cerr = try; stan_descriptor(collide); catch e; sprint(showerror, e); end
    @test occursin("BOTH a data input and a model output", cerr)
end

"""
Regression for the legacy `neg_binomial(alpha, beta)` SLIC family used by BRM:
an integer-vector observation must synthesize a typed pointwise log-likelihood,
just like the already-covered `neg_binomial_2(mu, phi)` family.
"""
@testitem "slic: negative-binomial descriptor has typed pointwise likelihood" tags=[:slic, :descriptor] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    model = @slic (; counts = [1, 3, 2]) begin
        alpha ~ exponential(1.0)
        beta ~ exponential(1.0)
        counts ~ neg_binomial(alpha, beta)
    end

    d = stan_descriptor(model; name = :negative_binomial)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:counts_likelihood].type == :vector
    @test outs[:counts_likelihood].size == (:counts_n,)
    @test outs[:counts_likelihood].generative == :pointwise_loglik
    @test stan_operation(d, :pointwise_loglik).outputs == (:counts_likelihood,)
    code = stan_code(model)
    @test occursin("neg_binomial_lpmfs", code)
    @test !occursin("neg_binomial_lpdf", code)
end

"""
Regression for the log-mean `neg_binomial_2_log(eta, phi)` SLIC family used by
BRM. Both scalar and vector observations must lower through the discrete
`_lpmf`, synthesize predictive draws, and expose pointwise log likelihoods.
"""
@testitem "slic: log-mean negative-binomial spans model, GQ and pointwise paths" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    scalar_model = @slic (; count = 2) begin
        eta ~ normal(0.0, 1.0)
        phi ~ exponential(1.0)
        count ~ neg_binomial_2_log(eta, phi)
    end
    vector_model = @slic (; counts = [1, 3, 2]) begin
        eta ~ normal(0.0, 1.0)
        phi ~ exponential(1.0)
        counts ~ neg_binomial_2_log(eta, phi)
    end

    for (name, model, observation) in (
        (:negative_binomial_2_log_scalar, scalar_model, :count),
        (:negative_binomial_2_log_vector, vector_model, :counts),
    )
        @test stanc_compiles(model)
        descriptor = stan_descriptor(model; name)
        outputs = Dict(output.name => output for output in descriptor.outputs)
        @test outputs[Symbol(observation, :_gen)].generative == :draw
        @test outputs[Symbol(observation, :_likelihood)].generative == :pointwise_loglik
        @test stan_operation(descriptor, :predict).outputs == (Symbol(observation, :_gen),)
        @test stan_operation(descriptor, :pointwise_loglik).outputs == (Symbol(observation, :_likelihood),)

        code = stan_code(model)
        @test occursin("neg_binomial_2_log_lpmf", code)
        @test occursin("neg_binomial_2_log_rng", code)
        @test occursin("neg_binomial_2_log_lpmfs", code)
        @test !occursin("neg_binomial_2_log_lpdf", code)
    end

    vector_outputs = Dict(output.name => output for output in
        stan_descriptor(vector_model).outputs)
    @test vector_outputs[:counts_gen].size == (:counts_n,)
    @test vector_outputs[:counts_likelihood].type == :vector
    @test vector_outputs[:counts_likelihood].size == (:counts_n,)
end

"""
Regression for a vector-valued native Binomial observation with scalar trials.
The generated-quantities draw carries the observation's sized token, so its RNG
signature is `(int[n], int, real)` even when both distribution arguments are
scalar. The scalar trial count must be expanded to make Stan return `int[n]`.
"""
@testitem "slic: binomial scalar trials generate vector predictions" tags=[:slic, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    fixed = @slic (; y = [0, 2, 4]) begin
        y ~ binomial(5, 0.35)
    end
    fixed_d = stan_descriptor(fixed; name = :binomial_scalar_args)
    fixed_outs = Dict(o.name => o for o in fixed_d.outputs)
    @test fixed_outs[:y_gen].type == :int
    @test fixed_outs[:y_gen].size == (:y_n,)
    @test fixed_outs[:y_gen].generative == :draw
    @test fixed_outs[:y_gen].source == :y
    @test fixed_outs[:y_likelihood].type == :vector
    @test fixed_outs[:y_likelihood].size == (:y_n,)
    @test fixed_outs[:y_likelihood].generative == :pointwise_loglik
    @test fixed_outs[:y_likelihood].source == :y
    @test stan_operation(fixed_d, :predict).outputs == (:y_gen,)
    @test stan_operation(fixed_d, :pointwise_loglik).outputs == (:y_likelihood,)
    @test stanc_compiles(fixed)

    model = @slic (; y = [0, 2, 4]) begin
        p ~ beta(2.0, 2.0)
        y ~ binomial(5, p)
    end
    d = stan_descriptor(model; name = :binomial_scalar_trials)
    problem = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(problem)
    @test dim == 1
    pred = stan_execute(d, :predict; problem, draws = zeros(dim), seed = 2026)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == 3
    @test all(draw -> isinteger(draw) && 0 <= draw <= 5, pred.y_gen)
    ll = stan_execute(d, :pointwise_loglik; problem, draws = zeros(dim), seed = 2026)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == 3
    @test all(isfinite, ll.y_likelihood)
end

"""
Regression for a vector-valued native beta-binomial observation with scalar
trials. Its generated-quantities draw carries the observation's sized token,
so the scalar trial count must be expanded before calling the native RNG.
"""
@testitem "slic: beta-binomial scalar trials generate vector predictions" tags=[:slic, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    fixed = @slic (; y = [1, 2, 3]) begin
        y ~ beta_binomial(8, 0.4, 5.0)
    end
    fixed_d = stan_descriptor(fixed; name = :beta_binomial_scalar_args)
    fixed_outs = Dict(o.name => o for o in fixed_d.outputs)
    @test fixed_outs[:y_gen].type == :int
    @test fixed_outs[:y_gen].size == (:y_n,)
    @test fixed_outs[:y_gen].generative == :draw
    @test fixed_outs[:y_gen].source == :y
    @test fixed_outs[:y_likelihood].type == :vector
    @test fixed_outs[:y_likelihood].size == (:y_n,)
    @test fixed_outs[:y_likelihood].generative == :pointwise_loglik
    @test fixed_outs[:y_likelihood].source == :y
    @test stan_operation(fixed_d, :predict).outputs == (:y_gen,)
    @test stan_operation(fixed_d, :pointwise_loglik).outputs == (:y_likelihood,)
    fixed_code = stan_code(fixed)
    @test occursin("beta_binomial_int_rng(y_n, 8, 0.4, 5.0)",
                   stan_block(fixed_code, "generated quantities"))
    @test occursin("beta_binomial_rng(rep_array(N, n), a, b)",
                   stan_block(fixed_code, "functions"))
    @test stanc_compiles(fixed)

    model = @slic (; y = [1, 2, 3]) begin
        log_alpha ~ normal(0.0, 1.0)
        log_beta ~ normal(0.0, 1.0)
        y ~ beta_binomial(8, exp(log_alpha), exp(log_beta))
    end
    d = stan_descriptor(model; name = :beta_binomial_scalar_trials)
    problem = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(problem)
    @test dim == 2
    pred = stan_execute(d, :predict; problem, draws = zeros(dim), seed = 2026)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == 3
    @test all(draw -> isinteger(draw) && 0 <= draw <= 8, pred.y_gen)
    ll = stan_execute(d, :pointwise_loglik; problem, draws = zeros(dim), seed = 2026)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == 3
    @test all(isfinite, ll.y_likelihood)

    varying_alpha = @slic (; y = [1, 2, 3], alpha = [0.4, 0.8, 1.2]) begin
        y ~ beta_binomial(8, alpha, 5.0)
    end
    varying_alpha_d = stan_descriptor(varying_alpha; name = :beta_binomial_vector_alpha)
    varying_alpha_outs = Dict(o.name => o for o in varying_alpha_d.outputs)
    @test varying_alpha_outs[:y_gen].type == :int
    @test varying_alpha_outs[:y_gen].size == (:y_n,)
    @test stanc_compiles(varying_alpha)

    varying_trials = @slic (; y = [1, 2, 3], trials = [8, 8, 8]) begin
        y ~ beta_binomial(trials, 0.4, 5.0)
    end
    varying_d = stan_descriptor(varying_trials; name = :beta_binomial_vector_trials)
    varying_outs = Dict(o.name => o for o in varying_d.outputs)
    @test varying_outs[:y_gen].type == :int
    @test varying_outs[:y_gen].size == (:trials_n,)
    @test stanc_compiles(varying_trials)
end

"""
Regression for a vector-valued binomial-logit observation with scalar trials.
The generated-quantities draw carries the observation's sized token, so its RNG
signature is `(int[n], int, vector[n])` even though Stan broadcasts the scalar
trial count across the vector linear predictor.
"""
@testitem "slic: binomial-logit scalar trials generate vector predictions" tags=[:slic, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    model = @slic (; x = [-1.0, 0.0, 1.0], y = [3, 10, 17], trials = 20) begin
        alpha ~ normal(0.0, 1.0)
        beta ~ normal(0.0, 1.0)
        log_odds = alpha + beta * x
        y ~ binomial_logit(trials, log_odds)
    end

    d = stan_descriptor(model; name = :binomial_logit_scalar_trials)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:y_gen].type == :int
    @test outs[:y_gen].size == (:y_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_gen].source == :y
    @test outs[:y_likelihood].type == :vector
    @test outs[:y_likelihood].size == (:y_n,)
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test outs[:y_likelihood].source == :y
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)
    @test stanc_compiles(model)

    problem = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(problem)
    @test dim == 2
    pred = stan_execute(d, :predict; problem, draws = zeros(dim), seed = 2026)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == 3
    # BridgeStan exposes generated integers through its numeric matrix API, so
    # they arrive as integer-valued reals rather than Julia `Integer`s.
    @test all(draw -> isinteger(draw) && 0 <= draw <= 20, pred.y_gen)
    ll = stan_execute(d, :pointwise_loglik; problem, draws = zeros(dim), seed = 2026)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == 3
    @test all(isfinite, ll.y_likelihood)

    # The same token overload must still produce `int[y_n]` when both
    # distribution arguments are scalar; expanding `trials` supplies the
    # output shape that a native scalar/scalar RNG call would otherwise lack.
    iid = @slic (; y = [3, 10, 17], trials = 20) begin
        log_odds ~ normal(0.0, 1.0)
        y ~ binomial_logit(trials, log_odds)
    end
    iid_d = stan_descriptor(iid; name = :binomial_logit_scalar_args)
    iid_outs = Dict(o.name => o for o in iid_d.outputs)
    @test iid_outs[:y_gen].type == :int
    @test iid_outs[:y_gen].size == (:y_n,)
    @test stanc_compiles(iid)

    # Symmetric mixed shape: vector trials with a scalar logit uses the older
    # token overload and remains valid beside the new scalar-trials method.
    varying_trials = @slic (; y = [3, 10, 17], trials = [10, 20, 30]) begin
        log_odds ~ normal(0.0, 1.0)
        y ~ binomial_logit(trials, log_odds)
    end
    varying_d = stan_descriptor(varying_trials; name = :binomial_logit_vector_trials)
    varying_outs = Dict(o.name => o for o in varying_d.outputs)
    @test varying_outs[:y_gen].type == :int
    @test varying_outs[:y_gen].size == (:trials_n,)
    @test stanc_compiles(varying_trials)
end

"""
Snag regression (categorical-logi-263e52bb): varying categorical logits use
the same orientation as every vector-valued plate result, `matrix[K, N]`, with
one observation's K logits in each column. The top-level observation must drive
all three paths: density, auto-RNG prediction, and pointwise log likelihood.
"""
@testitem "slic: categorical-logit varying columns support density prediction and pointwise likelihood" tags=[:slic, :descriptor, :plate, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    N = 4
    K = 3
    model = @slic (; x = [-1.0, -0.25, 0.5, 1.25], y = [1, 2, 3, 2], N, K) begin
        beta::vector[K-1] ~ std_normal()
        logits::matrix[K,N] ~ plate(x; outer = (N,)) do xi
            append_row(0.0, beta * xi)
        end
        y ~ categorical_logit(logits)
    end

    d = stan_descriptor(model; name = :categorical_logit_varying)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:logits].type == :matrix
    @test outs[:logits].size == (:K, :N)
    @test outs[:y_gen].type == :int
    @test outs[:y_gen].size == (:N,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_gen].source == :y
    @test outs[:y_likelihood].type == :vector
    @test outs[:y_likelihood].size == (:N,)
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test outs[:y_likelihood].source == :y
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)

    code = stan_code(model)
    @test occursin("y ~ categorical_logit(logits);", code)
    @test occursin("categorical_logit_int_rng(y_n, logits)", code)
    @test occursin("categorical_logit_lpmfs(y, logits)", code)
    @test stanc_compiles(model)

    problem = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(problem)
    @test dim == K - 1
    @test isfinite(LogDensityProblems.logdensity(problem, zeros(dim)))

    pred = stan_execute(d, :predict; problem, draws = zeros(dim), seed = 2026)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == N
    @test all(draw -> isinteger(draw) && 1 <= draw <= K, pred.y_gen)

    ll = stan_execute(d, :pointwise_loglik; problem, draws = zeros(dim), seed = 2026)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == N
    @test all(isfinite, ll.y_likelihood)
end

"""
Snag regression (sbbrmi-of-s-diri-78c6f9e7): plain categorical over a SHARED
simplex vector (`s ~ dirichlet(…); y::int[n] ~ categorical(s)`) drives all
three paths: density, auto-RNG prediction, and pointwise log likelihood. The
GQ `y_likelihood` twin calls `categorical_lpmfs`, which had no builtin
definition (only the singular `categorical_lpmf` existed), so any such model
failed transpile with `tracetype not defined for y_likelihood`.
"""
@testitem "slic: shared-simplex categorical supports density prediction and pointwise likelihood" tags=[:slic, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    N = 5
    K = 3
    model = @slic (; y = [1, 2, 3, 2, 1], K) begin
        s::simplex[K] ~ dirichlet(rep_vector(1.0, K))
        y ~ categorical(s)
    end

    d = stan_descriptor(model; name = :categorical_shared)
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:y_gen].type == :int
    @test outs[:y_gen].size == (:y_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_gen].source == :y
    @test outs[:y_likelihood].type == :vector
    @test outs[:y_likelihood].size == (:y_n,)
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test outs[:y_likelihood].source == :y
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)

    code = stan_code(model)
    @test occursin("y ~ categorical(s);", code)
    @test occursin("categorical_int_rng(y_n, s)", code)
    @test occursin("categorical_lpmfs(y, s)", code)
    @test stanc_compiles(model)

    problem = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(problem)
    @test dim == K - 1
    @test isfinite(LogDensityProblems.logdensity(problem, zeros(dim)))

    pred = stan_execute(d, :predict; problem, draws = zeros(dim), seed = 2026)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == N
    @test all(draw -> isinteger(draw) && 1 <= draw <= K, pred.y_gen)

    ll = stan_execute(d, :pointwise_loglik; problem, draws = zeros(dim), seed = 2026)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == N
    @test all(isfinite, ll.y_likelihood)

    # Scalar observation exercises the scalar-fallback twin.
    scalar = @slic (; y = 2, K) begin
        s::simplex[K] ~ dirichlet(rep_vector(1.0, K))
        y ~ categorical(s)
    end
    @test transpiles(scalar)
    @test stanc_compiles(scalar)
    @test occursin("categorical_lpmfs(y, s)", stan_code(scalar))
end

"""
Snag regression (built-brm-s-desc-55d6d48c). A RAGGED, plate-sliced observation
is still an observation: the descriptor must report the column as `observed` and
offer `:fit`. It previously reported NEITHER, because the base walk stopped at
the `getfield` in `dv.mem[ragged_start(dv.ends, i):ragged_end(dv.ends, i)]` — so
every PKPD-shaped per-subject plate model rendered with no Fit button while
fitting perfectly well.

Pins the exact BLAST RADIUS measured when fixing it: only the in-cell ragged
form was broken. The top-level ragged form (obs-outside, snag ragged-dist-arg)
and the DENSE per-cell plate form were already correct, and must stay so.
"""
@testitem "slic: descriptor sees a ragged plate-sliced observation" tags=[:slic, :descriptor, :ragged, :plate] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    obs(d) = [i.name for i in d.inputs if i.observed]
    ops(d) = [op.name for op in d.operations]

    # (1) THE SNAG: a per-cell observation whose LHS is a ragged plate slice.
    d = stan_descriptor(c3_plate_ragged_obs_incell_model; name = :incell)
    @test obs(d) == [:ys]
    @test :fit in ops(d)
    # The covariate is ALSO a RaggedVector — being ragged is not what makes a
    # column observed; appearing left of a `~` is.
    @test !Dict(i.name => i for i in d.inputs)[:ts].observed
    # The plate accessor certifies the logical group boundaries, so the compiler
    # can now expose a flat draw and one aggregate likelihood per group.
    outs = Dict(o.name => o for o in d.outputs)
    @test outs[:ys_gen].source == :ys
    @test outs[:ys_likelihood].source == :ys
    @test outs[:ys_gen].segments == [3, 5, 9]
    @test outs[:ys_likelihood].segments == [3, 5, 9]
    @test :predict in ops(d)
    @test :pointwise_loglik in ops(d)

    # (2) Already-correct sibling: top-level ragged obs, broadcast across groups.
    do_ = stan_descriptor(c3_plate_ragged_obs_outside_model; name = :outside)
    @test obs(do_) == [:ys]
    @test :fit in ops(do_)

    # (3) Already-correct sibling: a DENSE per-cell plate obs gets a `_gen`
    # twin but deliberately no likelihood companion. The ragged-specific path
    # must not change that contract.
    dense = @slic (; ys = [1.0, 2.0, 3.0], nsub = 3) begin
        sigma ~ exponential(1)
        mu ~ plate(; outer = (nsub,)) do i
            z ~ normal(0.0, 1.0)
            ys[i] ~ normal(z, sigma)
            z
        end
    end
    dd = stan_descriptor(dense; name = :dense_cell)
    @test obs(dd) == [:ys]
    @test :fit in ops(dd)
    douts = Dict(o.name => o for o in dd.outputs)
    @test haskey(douts, :ys_gen)
    @test !haskey(douts, :ys_likelihood)
    @test :predict in ops(dd)
    @test :pointwise_loglik ∉ ops(dd)

    # A compound (non-projection) sampling LHS must still NOT mark a base
    # observed — the walk was widened to structural projections only, not to
    # arbitrary data-qualified expressions.
    compound = @slic (; a = [1.0, 2.0], n = 3.0) begin
        mu ~ normal(0.0, 1.0)
        (sum(a) + n) ~ normal(mu, 1.0)
    end
    @test isempty(obs(stan_descriptor(compound; name = :compound)))
end

"""
Verify the descriptor's operations actually EXECUTE through the normal
StanBlocks → BridgeStan path: `:fit` yields the differentiable log-density a
sampler consumes, and `:predict` / `:pointwise_loglik` draw exactly the
generated quantities the descriptor advertised, addressed by the descriptor's
own names rather than by BridgeStan's flattened `name.i` spelling.
"""
@testitem "slic: descriptor operations execute through BridgeStan" tags=[:slic, :descriptor, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    m = @slic (; x = [1.0, 2.0, 3.0, 4.0, 5.0], y = [0.2, -0.1, 0.3, 0.0, 0.4]) begin
        sigma ~ exponential(1.0)
        beta ~ normal(0.0, 10.0)
        y ~ normal(beta * x, sigma)
    end
    d = stan_descriptor(m; name = :demo)

    prob = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(prob)
    @test dim == 2
    @test isfinite(LogDensityProblems.logdensity(prob, zeros(dim)))

    # One draw → one vector per advertised output, sized by the declaration.
    pred = stan_execute(d, :predict; problem = prob, draws = zeros(dim), seed = 1234)
    @test keys(pred) == (:y_gen,)
    @test length(pred.y_gen) == 5
    @test all(isfinite, pred.y_gen)

    ll = stan_execute(d, :pointwise_loglik; problem = prob, draws = zeros(dim), seed = 1234)
    @test keys(ll) == (:y_likelihood,)
    @test length(ll.y_likelihood) == 5
    @test all(isfinite, ll.y_likelihood)

    # Several draws → one column each.
    multi = stan_execute(d, :predict; problem = prob, draws = zeros(dim, 3), seed = 7)
    @test size(multi.y_gen) == (5, 3)
    # Same seed, same draws ⇒ reproducible.
    @test stan_execute(d, :predict; problem = prob, draws = zeros(dim), seed = 99).y_gen ==
          stan_execute(d, :predict; problem = prob, draws = zeros(dim), seed = 99).y_gen

    # Without `problem` the operation compiles for itself (same cached artifact).
    @test length(stan_execute(d, :predict; draws = zeros(dim), seed = 1234).y_gen) == 5

    # A generated quantity is an RNG draw: refuse rather than silently pick a seed.
    @test_throws ErrorException stan_execute(d, :predict; problem = prob, draws = zeros(dim))
    @test_throws ErrorException stan_execute(d, :predict; problem = prob, seed = 1)

    # Data re-binding flows through the executor, so a consumer never has to
    # rebuild the model by hand to predict on new data.
    rebound = stan_execute(d, :predict;
        y = [1.0, 1.0, 1.0], x = [1.0, 2.0, 3.0], draws = zeros(dim), seed = 5)
    @test length(rebound.y_gen) == 3
end

"""
Verify the descriptor over the PLATE shape — the case `e4f0964`'s two testitems
did not reach. A per-cell observation inside a compiler-owned plate loop gets
its `<base>_gen` twin from `_push_obs_gen_decl!` INSIDE a `ForExpr`, while
`_output_symbols` deliberately does not descend into such a loop (the base is
declared separately). That interaction, the RAGGED observation's own pair of
twins, and the distinction between a gq observation-twin and a gq prior RE-DRAW
are what this item pins down.

Todo `2026-07-22T11-53-04-745-0ly84er`, from decision `0a6ftf8` resolving "no
preference": the two gaps I had flagged are reachable from pure `@slic`, so
none of this needs BRM.

The ragged half was a deliberate CARVE-OUT until decision
`2026-07-29T17-18-58-036-0w0r1yf` (snag ragged-observati-6a26481b): a ragged
observation lowered to a model-only density loop, so it advertised neither
`:predict` nor `:pointwise_loglik`. It now emits both twins and publishes the
group boundaries as `ModelOutput.segments`.
"""
@testitem "slic: descriptor over plate observations, ragged twins and gq re-draws" tags=[:slic, :descriptor, :plate] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # --- per-cell plate observation: the twin is reached through a loop -------
    obs_plate = @slic (; n_groups = 5, k = 3, y = [0.2, -0.1, 0.3, 0.0, 0.4]) begin
        L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.0)
        tau::vector[k] ~ normal(0.0, 1.0; lower = 0.0)
        b::matrix[k, n_groups] ~ plate(y; outer = (n_groups,)) do yi
            cell ~ c3_plate_fixed_correlated_cell(k, L, tau)
            yi ~ normal(cell[1], 0.5)
            cell
        end
    end
    d = stan_descriptor(obs_plate; name = :obs_plate)
    outs = Dict(o.name => o for o in d.outputs)

    # The twin is classified even though the `~` it came from lives inside a
    # compiler-owned loop and was rewritten to an assignment on the way in.
    @test haskey(outs, :y_gen)
    @test outs[:y_gen].kind == :generated_quantity
    @test outs[:y_gen].generative == :draw
    @test outs[:y_gen].source == :y
    @test outs[:y_gen].size == (:y_n,)
    # `y` is the observation, reached through the getindex chain of `y[plate_i…]`.
    @test Dict(i.name => i for i in d.inputs)[:y].observed

    # The loop index is NOT an output: `_output_symbols` must not descend into a
    # compiler-owned `for`, or every plate would advertise a phantom quantity.
    @test !any(o -> occursin("plate_i", string(o.name)), d.outputs)

    # A per-cell observation gets the DRAW but deliberately no pointwise
    # log-likelihood companion (the cell shape does not fix its container —
    # `d243f24`). The operation set must reflect that, not assume the pair.
    @test !haskey(outs, :y_likelihood)
    opnames = [op.name for op in d.operations]
    @test :predict in opnames
    @test :pointwise_loglik ∉ opnames
    @test stan_operation(d, :predict).outputs == (:y_gen,)

    # Derived sizes stay out of what a consumer must supply; the plate's own
    # scalars stay in.
    @test Set(StanBlocks.required_inputs(d)) == Set([:n_groups, :k, :y])

    # The plate's own carriers are bare `out::T` declarations too, and were
    # dropped by the same bug that dropped `y_gen` — assert them so a future
    # skip-the-DeclExpr regression fails here loudly rather than silently
    # shrinking every plate model's output set.
    # The likelihood reads the cell, not the collected `b`: `b` is an unconsumed
    # fill and therefore a (derived) generated quantity; the cell chain is sampled.
    @test outs[:b].kind == :generated_quantity
    @test outs[:b].generative == :derived
    @test outs[:b_cell].kind == :transformed_parameter
    @test outs[:b_cell_z].kind == :parameter

    # --- ragged observation: BOTH twins, plus the group boundaries ------------
    rd = stan_descriptor(c3_plate_ragged_obs_outside_model; name = :ragged)
    routs = Dict(o.name => o for o in rd.outputs)
    @test routs[:ys_gen].kind == :generated_quantity
    @test routs[:ys_gen].generative == :draw && routs[:ys_gen].source == :ys
    @test routs[:ys_likelihood].generative == :pointwise_loglik
    @test routs[:ys_likelihood].source == :ys
    @test [o.name for o in rd.outputs if o.generative == :draw] == [:ys_gen]
    let ops = [op.name for op in rd.operations]
        @test :predict in ops && :pointwise_loglik in ops && :fit in ops
    end
    @test stan_operation(rd, :predict).outputs == (:ys_gen,)
    @test stan_operation(rd, :pointwise_loglik).outputs == (:ys_likelihood,)
    # Contract B of `0w0r1yf`: `ys_gen` is emitted FLAT (one `vector` holding
    # every group end to end), so the descriptor publishes the group boundaries
    # — the carrier's own inclusive 1-based `ends` — and a consumer cuts the
    # draw back into groups without reaching into the `(mem, ends)` tuple.
    # Groups here are 3, 2 and 4 elements long.
    @test routs[:ys_gen].segments == [3, 5, 9]
    @test routs[:ys_likelihood].segments == [3, 5, 9]
    # `ys_gen` is flat over the memory; `ys_likelihood` is one scalar per group.
    @test occursin("num_elements_RaggedVector", string(routs[:ys_likelihood].size[1]))
    @test !occursin("RaggedVector", string(routs[:ys_gen].size[1]))
    # Pass (1) still sees the model-block `~` — the two passes are not redundant,
    # and a ragged obs is the only shape where pass (1) is the sole signal for
    # the `observed` flag (its LHS reaches the cell through a `getfield`).
    @test Dict(i.name => i for i in rd.inputs)[:ys].observed
    # A DENSE observation has no segmentation to report.
    @test outs[:y_gen].segments === nothing

    # --- a gq prior RE-DRAW is :derived, not :draw ---------------------------
    # cv-tainting `eta` flips `L` out of `parameters` into a generated-quantities
    # re-draw. That is a latent, not a predictive draw of an observation, and a
    # consumer plotting posterior predictions must be able to tell them apart.
    lkj_base = @slic (; K = 3, eta = 2.0, y = 0.3) begin
        L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(eta)
        y ~ normal(sum(to_vector(L)), 0.1)
    end
    cd = stan_descriptor(lkj_base(; eta = StanBlocks.stan.maybecv(:eta, 2.0)); name = :cv_lkj)
    couts = Dict(o.name => o for o in cd.outputs)
    @test couts[:L].kind == :generated_quantity
    @test couts[:L].generative == :derived
    @test couts[:L].source === nothing
    # `y` is untainted, so its own twins are unaffected and still :draw.
    @test couts[:y_gen].generative == :draw && couts[:y_gen].source == :y
    @test [o.name for o in cd.outputs if o.generative == :draw] == [:y_gen]
    # `held_out` is CONTAGION-aware, not a record of what the user marked. Only
    # `eta` was passed through `maybecv`, but cv propagates through every
    # expression it reaches, so `y`'s own likelihood contribution is dropped too
    # — which is exactly why `:fit` is gone. Reporting `y` as un-held-out here
    # would contradict the operation set.
    cins = Dict(i.name => i for i in cd.inputs)
    @test cins[:eta].held_out && cins[:y].held_out
    @test :fit ∉ [op.name for op in cd.operations]
end

"""
Verify `slic: unresolved sampling distribution fails loudly` in an isolated test item.

Regression for snag `truncated-normal-84fc4089` (reported by BRM). A `~` statement
is emitted VERBATIM as Stan while the `dist_lpdf` UDF behind it is pulled in by
`fetch_functions!`. When no `@deffun` signature matches the ARGUMENT SHAPES, the
UDF half silently produced nothing (`fundef` → `nothing`) while the `~` half still
emitted — so the model transpiled to Stan that stanc then rejected with a message
naming neither SLIC nor the shape mismatch. Inside a RAGGED plate cell nothing
raised at all, because the auto-GQ path (whose assertion catches this at top level)
is skipped for a ragged plate-sliced obs.
"""
@testitem "slic: unresolved sampling distribution fails loudly" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    ys = [randn(3) for _ in 1:4]
    xs = [randn(3) for _ in 1:4]

    # Provenance is derived from exact-signature marker METHODS, not a mutable
    # process-global registry. Multiple overloads of one function contribute
    # multiple methods; the name-level query still distinguishes UDF-only,
    # native-only, and mixed families.
    sb = StanBlocks.stan
    @test !isdefined(sb, :_marked_backed)
    @test sb.udf_backed(sb.builtin.truncated_normal_lpdf)
    @test !sb.native_backed(sb.builtin.truncated_normal_lpdf)
    @test !sb.udf_backed(sb.builtin.poisson_lpmf)
    @test sb.native_backed(sb.builtin.poisson_lpmf)
    # Mixed: `normal_lpdf` is native for its Stan shapes and a UDF for its
    # matrix variate (`builtin.jl`, snag matrix-parameter-94e1f96c).
    @test sb.udf_backed(sb.builtin.normal_lpdf)
    @test sb.native_backed(sb.builtin.normal_lpdf)
    @test sb.udf_backed(sb.builtin.lkj_corr_cholesky_lpdf)
    @test sb.native_backed(sb.builtin.lkj_corr_cholesky_lpdf)

    # --- POSITIVE: the registered ALL-VECTOR signature still resolves --------
    # Both in a ragged plate cell and at top level: the UDF is emitted and stanc
    # accepts. These are the shapes the guard must NOT touch.
    plate_ok = @slic (; ys, xs, lloqs = [fill(-3., 3) for _ in 1:4],
                        uloqs = [fill(3., 3) for _ in 1:4],
                        sigmas = [fill(.5, 3) for _ in 1:4]) begin
        theta ~ plate(ys, xs, lloqs, uloqs, sigmas; outer = (4,)) do yi, xi, li, ui, si
            t ~ normal(0., 1.)
            yi ~ truncated_normal(t * xi, si, li, ui)
            t
        end
    end
    @test transpiles(plate_ok)
    @test occursin("truncated_normal_lpdf", stan_code(plate_ok))
    @test stanc_compiles(plate_ok)

    top_ok = @slic (; y = randn(6), x = randn(6), lloq = fill(-3., 6),
                      uloq = fill(3., 6), sig = fill(.5, 6)) begin
        mu ~ normal(0., 1.)
        y ~ truncated_normal(mu * x, sig, lloq, uloq)
    end
    @test transpiles(top_ok)
    @test occursin("truncated_normal_lpdf", stan_code(top_ok))
    @test stanc_compiles(top_ok)

    # --- NEGATIVE: an unmatched shape now raises a SLIC error ----------------
    # vector obs + vector loc but SCALAR scale/lloq/uloq matches no registered
    # `truncated_normal_lpdf` overload. Before the fix this transpiled silently
    # (no `truncated_normal_lpdf` anywhere in the output) and only stanc caught
    # it. The error must name the signature that failed to resolve.
    plate_bad = @slic (; ys, xs, lloq = -3., uloq = 3.) begin
        sigma ~ normal(0., 1.; lower = 0.)
        theta ~ plate(ys, xs; outer = (4,)) do yi, xi
            t ~ normal(0., 1.)
            yi ~ truncated_normal(t * xi, sigma, lloq, uloq)
            t
        end
    end
    @test_throws "unresolved sampling distribution" stan_code(plate_bad)
    @test_throws "truncated_normal_lpdf" stan_code(plate_bad)

    # The same shape at TOP level already failed (via the auto-GQ `_lpdfs`
    # assertion), but with an opaque message. It now reports the same, earlier.
    top_bad = @slic (; y = randn(6), x = randn(6), lloq = -3., uloq = 3.) begin
        mu ~ normal(0., 1.)
        sigma ~ normal(0., 1.; lower = 0.)
        y ~ truncated_normal(mu * x, sigma, lloq, uloq)
    end
    @test_throws "unresolved sampling distribution" stan_code(top_bad)

    # --- FALSE-POSITIVE GUARD: NATIVE Stan distributions are unaffected ------
    # `normal_lpdf(::vector | ::real, ::real)` is a real Stan signature: it types
    # concretely and legitimately has NO `fundef`. Mixing vector and scalar args
    # is perfectly valid there, so the guard must stay silent — both at top level
    # and in a plate cell.
    native_top = @slic (; y = randn(6), x = randn(6)) begin
        mu ~ normal(0., 1.)
        sigma ~ normal(0., 1.; lower = 0.)
        y ~ normal(mu * x, sigma)                      # vector loc, SCALAR scale
    end
    @test transpiles(native_top)
    @test stanc_compiles(native_top)

    native_plate = @slic (; ys, xs) begin
        sigma ~ normal(0., 1.; lower = 0.)
        theta ~ plate(ys, xs; outer = (4,)) do yi, xi
            t ~ normal(0., 1.)
            yi ~ normal(t * xi, sigma)                 # vector loc, SCALAR scale
            t
        end
    end
    @test transpiles(native_plate)
    @test stanc_compiles(native_plate)

    # The sharp case: `lkj_corr_cholesky_lpdf` is BOTH native (a body-less
    # `(cholesky_factor_corr, real)` signature) AND `@deffun`-bodyful (an
    # array-of-factors helper). Here it traces to `anything` with no `fundef` —
    # exactly the fingerprint of the negative cases above — yet stanc resolves it
    # natively. Only the `udf_backed && !native_backed` pair tells them apart; a
    # `udf_backed`-only check breaks this model.
    native_both = @slic (;) begin
        L::cholesky_factor_corr[3] ~ lkj_corr_cholesky(2.)
    end
    @test transpiles(native_both)
    @test stanc_compiles(native_both)
end

"""
A module's own `@deffun` resolves past a same-named builtin on arity mismatch.

Regression for snag `module-deffun-sh-c54067c8` (reported downstream). Symbol
resolution is info → builtin → mod → Main, so a DIRECT `_lpdf`/`_rng` call to a
name the builtin owns NEVER consulted the defining module — even when no
builtin overload matched the argument shapes. The call then traced to
`anything` with no `fundef`, no definition was emitted, and (unlike the `~`
form, which `_check_lpxf_resolves` guards) nothing raised: a module's 4-arg
`truncated_normal_lpdf` call inside its own `@deffun` was shadowed by the 5-arg
builtin into Stan that stanc rejected as an undeclared identifier.

The fix re-traces such a call against the module's binding when the builtin
yields `anything` with no `fundef` for a udf-only name; when the module's
overloads match nothing either it fails loudly naming both definitions.
"""
@testitem "slic: module @deffun resolves past a same-named builtin on arity mismatch" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    # A synthetic module family in this item's own module: a 4-arg left-censored
    # `truncated_normal_lpdf` + 3-arg rng next to the builtin's 5-arg
    # (lloq+uloq) overload of the same name, called DIRECTLY from a wrapper
    # family's `@deffun` bodies.
    @deffun @lhs @lpxf truncated_normal_lpdf(y::real, loc::real, scale::real, lloq::real)::real =
        if y <= lloq
            normal_lcdf(lloq, loc, scale)
        else
            normal_lpdf(y, loc, scale)
        end
    @deffun mymax(a::real, b::real)::real = if a > b
        a
    else
        b
    end
    @deffun truncated_normal_rng(loc::real, scale::real, lloq::real)::real =
        mymax(normal_rng(loc, scale), lloq)
    @deffun lcwrap_lpdfs(y::real, loc::real, scale::real, lloq::real)::real =
        truncated_normal_lpdf(y, loc, 2 * scale, lloq)
    @deffun lcwrap_lpdfs(y::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = lcwrap_lpdfs(y[i], loc[i], scale[i], lloq[i])
        end
        rv
    end
    @deffun @lhs @lpxf lcwrap_lpdf(y::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n])::real =
        sum(lcwrap_lpdfs(y, loc, scale, lloq))
    @deffun lcwrap_rng(loc::real, scale::real, lloq::real)::real =
        truncated_normal_rng(loc, 2 * scale, lloq)
    @deffun lcwrap_rng(loc::vector[n], scale::vector[n], lloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = lcwrap_rng(loc[i], scale[i], lloq[i])
        end
        rv
    end
    @deffun lcwrap_rng(vector[n], loc::vector[n], scale::vector[n], lloq::vector[n])::vector[n] =
        lcwrap_rng(loc, scale, lloq)

    # --- POSITIVE: the module's definitions are emitted, stanc accepts ------
    m = @slic (; y = [0.5, -0.2], lloq = [-1.0, -1.0]) begin
        mu ~ normal(0.0, 1.0)
        locv = mu .+ [0.0, 0.0]
        y ~ lcwrap(locv, [0.5, 0.5], lloq)
        mu
    end
    code = stan_code(m)
    @test occursin("real truncated_normal_lpdf(", code)
    @test occursin("real truncated_normal_rng(", code)
    # The MODULE's left-censored body — not the builtin's two-sided one.
    @test occursin("if((y <= lloq))", code)
    @test occursin("normal_lcdf(lloq | loc, scale)", code)
    @test !occursin("normal_lccdf", code)
    @test stanc_compiles(m)

    # --- DIRECTION PIN: a matching builtin call is untouched by the retry ----
    # From the SAME colliding module, the 5-arg shape still resolves to the
    # builtin (its body uses `normal_lccdf`, which the module's never does).
    @deffun both_lpdfs(y::real, loc::real, s::real, lo::real, hi::real)::real =
        truncated_normal_lpdf(y, loc, s, lo, hi)
    @deffun both_lpdfs(y::vector[n], loc::vector[n], s::vector[n], lo::vector[n], hi::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = both_lpdfs(y[i], loc[i], s[i], lo[i], hi[i])
        end
        rv
    end
    @deffun @lhs @lpxf both_lpdf(y::vector[n], loc::vector[n], s::vector[n], lo::vector[n], hi::vector[n])::real =
        sum(both_lpdfs(y, loc, s, lo, hi))
    @deffun both_rng(mu::real, s::real, lo::real, hi::real)::real = normal_rng(mu, s)
    @deffun both_rng(mu::vector[n], s::vector[n], lo::vector[n], hi::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = both_rng(mu[i], s[i], lo[i], hi[i])
        end
        rv
    end
    @deffun both_rng(vector[n], mu::vector[n], s::vector[n], lo::vector[n], hi::vector[n])::vector[n] =
        both_rng(mu, s, lo, hi)
    m5 = @slic (; y = [0.5, -0.2]) begin
        mu ~ normal(0.0, 1.0)
        locv = mu .+ [0.0, 0.0]
        y ~ both(locv, [0.5, 0.5], [-1.0, -1.0], [2.0, 2.0])
        mu
    end
    code5 = stan_code(m5)
    @test occursin("normal_lccdf", code5)
    @test stanc_compiles(m5)

    # --- NEGATIVE: no match in EITHER module fails loudly, naming both ------
    # A 3-arg call matches neither the builtin 5-arg nor the module 4-arg
    # overload. Before the fix this emitted an undefined call (stanc's problem);
    # now tracing itself refuses with both definitions named.
    @deffun bad_lpdfs(y::real, loc::real, s::real)::real =
        truncated_normal_lpdf(y, loc, s)
    @deffun bad_lpdfs(y::vector[n], loc::vector[n], s::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = bad_lpdfs(y[i], loc[i], s[i])
        end
        rv
    end
    @deffun @lhs @lpxf bad_lpdf(y::vector[n], loc::vector[n], s::vector[n])::real =
        sum(bad_lpdfs(y, loc, s))
    @deffun bad_rng(mu::real, s::real)::real = normal_rng(mu, s)
    @deffun bad_rng(mu::vector[n], s::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = bad_rng(mu[i], s[i])
        end
        rv
    end
    @deffun bad_rng(vector[n], mu::vector[n], s::vector[n])::vector[n] =
        bad_rng(mu, s)
    bad_m = @slic (; y = [0.5, -0.2]) begin
        mu ~ normal(0.0, 1.0)
        locv = mu .+ [0.0, 0.0]
        y ~ bad(locv, [0.5, 0.5])
        mu
    end
    @test_throws "no registered signature matches" stan_code(bad_m)
    @test_throws "truncated_normal_lpdf" stan_code(bad_m)
    @test_throws "builtin" stan_code(bad_m)
end

@testitem "slic: cv-tainted typed-LHS size re-draws the parameter in gq" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    # Two DOCUMENTED-EQUIVALENT spellings of ONE model (stanblocks-use §4:
    # `name::Type[dims] ~ dist(...)` desugars to `name ~ dist(...; n=...)`). Under
    # CV the size `J = maximum(subject)` is held out, so nothing informs `alpha`
    # and it must leave `parameters` and re-draw in generated quantities — exactly
    # as the `n=` spelling already did. The typed-LHS forward pass read cv off the
    # DISTRIBUTION ARGS only (`mu, tau`), never off the declared size, so it stayed
    # a fitted parameter: a prior draw dressed up as a fit (snag typed-lhs-size).
    subject = [1, 1, 2, 2, 3, 3]
    y = [0.2, -0.1, 0.3, 0.0, 0.4, -0.2]
    typed = @slic (; y, subject) begin
        J = maximum(subject); mu ~ normal(0, 1); tau ~ exponential(1)
        alpha :: vector[J] ~ normal(mu, tau)
        sigma ~ exponential(1); y ~ normal(alpha[subject], sigma)
    end
    kwarg = @slic (; y, subject) begin
        J = maximum(subject); mu ~ normal(0, 1); tau ~ exponential(1)
        alpha ~ normal(mu, tau; n = J)
        sigma ~ exponential(1); y ~ normal(alpha[subject], sigma)
    end
    mark(m) = m(; y = y, subject = StanBlocks.stan.maybecv(:subject, subject))
    plain(m) = m(; y = y, subject = subject)

    # --- UNMARKED: an ordinary fit is untouched; `alpha` stays a parameter. ------
    let code = stan_code(plain(typed))
        @test stanc_compiles(plain(typed))
        @test occursin("vector[J] alpha", stan_block(code, "parameters"))
        @test occursin(r"alpha ~ normal\(mu, tau\)", stan_block(code, "model"))
        @test occursin(r"y ~ normal\(alpha\[subject\], sigma\)", stan_block(code, "model"))
    end
    # The two spellings agree WITHOUT cv too — the fix must not perturb the fit.
    @test stan_code(plain(typed)) == stan_code(plain(kwarg))

    # --- MARKED: the typed-LHS spelling now matches the `n=` spelling exactly. ---
    @test stan_code(mark(typed)) == stan_code(mark(kwarg))
    let code = stan_code(mark(typed))
        @test transpiles(mark(typed))
        @test stanc_compiles(mark(typed))
        params, gq, mdl = stan_block(code, "parameters"),
                          stan_block(code, "generated quantities"),
                          stan_block(code, "model")
        # `alpha` leaves `parameters` and re-draws from its hyperprior in gq.
        @test !occursin("alpha", params)
        @test occursin(r"vector\[J\] alpha = normal_vector_rng\(J, mu, tau\)", gq)
        # The held-out likelihood and the prior `~` both leave the model block.
        @test !occursin("alpha ~", mdl)
        @test !occursin(r"y ~ normal", mdl)
        # The untainted hyperparameters stay fitted.
        @test occursin("real mu", params)
        @test occursin("tau", params)
        @test occursin("sigma", params)
    end
end

"""
Snag held-out-observa-5ca873e1 (reported by BRM) expected a `maybecv`-marked
response to move the parameters only it reads into generated quantities. That is
the omitted-response transformation, not the cross-validation one. A cv program
re-draws what the mark taints given an earlier fit; everything untainted stays a
parameter so the fitted draws can be supplied for it by unconstrained name. A
marked response drops its likelihood, but what it reads is not tainted, so it
stays a parameter. Omitting the response is what moves everything no remaining
likelihood reaches into generated quantities. This item pins both behaviors side
by side.
"""
@testitem "slic: a cv-marked response keeps its parameters; an omitted one re-draws them" tags=[:slic, :plate, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    maybecv = StanBlocks.stan.maybecv
    y = [0.1, 0.8, 1.7, 2.6]
    z = [-0.2, 0.4, 1.2, 2.1]

    m = @slic begin
        mu ~ std_normal()
        sigma_y ~ std_normal(; lower = 0.)
        sigma_z ~ std_normal(; lower = 0.)
        y ~ normal(mu, sigma_y)
        z ~ normal(mu, sigma_z)
    end
    marked, omitted = m(; y, z = maybecv(:z, z)), m(; y)
    let code = stan_code(marked)
        @test stanc_compiles(marked)
        params, mdl, gq = stan_block(code, "parameters"), stan_block(code, "model"),
                          stan_block(code, "generated quantities")
        @test occursin("real<lower=0.0> sigma_z;", params)
        @test occursin("real mu", params) && occursin("sigma_y", params)
        @test !occursin(r"\bz ~", mdl)
        @test occursin("z_likelihood = normal_lpdfs(z, mu, sigma_z)", gq)
        @test occursin("z_gen = normal_vector_rng(z_n, mu, sigma_z)", gq)
        d = stan_descriptor(marked)
        outs = Dict(o.name => o for o in d.outputs)
        @test outs[:sigma_z].kind == :parameter
        # `maybecv` is only for prediction given a fit, never for fitting (snag
        # stanblocks-use-3-5eb79cd7, decision 0ixbb9d), including after re-binding.
        @test [op.name for op in d.operations] == [:transpile, :instantiate, :predict, :pointwise_loglik]
        @test_throws "never for fitting" stan_operation(d, :fit)
        rebound = stan_model(marked)(; y = y .+ 0.1)
        @test :fit ∉ [op.name for op in stan_descriptor(rebound).operations]
    end
    let code = stan_code(omitted)
        @test stanc_compiles(omitted)
        params, gq = stan_block(code, "parameters"), stan_block(code, "generated quantities")
        @test !occursin("sigma_z", params)
        @test occursin("real mu", params) && occursin("sigma_y", params)
        @test occursin("real sigma_z = lower_conditioning_normal_rng(0.0, 0.0, 1.0);", gq)
        @test :fit in [op.name for op in stan_descriptor(omitted).operations]
    end

    # The same split for a per-cell response in an annotated plate. Note `q`
    # leaves the `data` block (only `q_n` remains), yet `:fit` is still omitted.
    p = @slic begin
        mu ~ std_normal()
        sigma_y ~ std_normal(; lower = 0.)
        sigma_q ~ std_normal(; lower = 0.)
        y ~ normal(mu, sigma_y)
        @plate for i in 1:N
            t[i] ~ normal(mu, 1)
            q[i] ~ normal(t[i], sigma_q)
        end
    end
    let model = p(; y, N = 4, q = maybecv(:q, z)), code = stan_code(model)
        @test stanc_compiles(model)
        params, gq = stan_block(code, "parameters"), stan_block(code, "generated quantities")
        @test occursin("sigma_q", params) && occursin(r"vector\[N\] t;", params)
        @test occursin(r"q_gen\[i\] = normal_rng\(t\[i\], sigma_q\)", gq)
        @test :fit ∉ [op.name for op in stan_descriptor(model).operations]
    end
    let model = StanBlocks.SlicModel(p.model, Dict{Symbol,Any}(:y => y, :N => 4), p.mod, (:q,)),
        code = stan_code(model)
        @test stanc_compiles(model)
        params, gq = stan_block(code, "parameters"), stan_block(code, "generated quantities")
        @test !occursin("sigma_q", params) && !occursin(r"\bt;", params)
        @test occursin(r"t\[i\] = normal_rng\(", gq)
        @test :fit in [op.name for op in stan_descriptor(model).operations]
    end

    # A `maybecv` mark passed into an embedded submodel also suppresses `:fit`
    # (positive control: the same submodel without `maybecv` keeps `:fit`).
    sub_obs = @slic begin
        sigma_z ~ std_normal(; lower = 0.)
        z ~ normal(mu, sigma_z)
    end
    with_sub_cv = @slic (; y, z = maybecv(:z, z)) begin
        mu ~ std_normal()
        sigma_y ~ std_normal(; lower = 0.)
        y ~ normal(mu, sigma_y)
        s ~ sub_obs(; mu, z)
    end
    with_sub_plain = @slic (; y, z) begin
        mu ~ std_normal()
        sigma_y ~ std_normal(; lower = 0.)
        y ~ normal(mu, sigma_y)
        s ~ sub_obs(; mu, z)
    end
    @test :fit ∉ [op.name for op in stan_descriptor(with_sub_cv).operations]
    @test :fit in [op.name for op in stan_descriptor(with_sub_plain).operations]
end

"""
Snag rng-draw-read-by-9ad81a23 (reported by a downstream module): a random draw
is a generated quantity, and so is everything computed from it.

Stan allows a random number generator only in transformed data, generated
quantities and `*_rng` functions. A draw's qualifier used to be the maximum of its
arguments', so `b = normal_rng(mu0, 1.0)` was `:parameter`: whenever a likelihood
read `b`, the draw landed in `transformed parameters` and stanc rejected the
program. That held for a held-out (cv) observation as well, whose twins are the
only readers. The draw is now `:quantities` (`_rng_qual`, passes.jl), so the chain
follows it to generated quantities while the parameters it reads stay sampled.

A sampled parameter whose prior reads a draw is re-drawn in generated quantities,
as a cv-tainted one is. A likelihood that is not held out cannot read a draw; that
is a trace-time error naming the draw. A draw is also never cell-invariant: the
plate loop-invariant hoist used to lift `normal_rng(mu0, 1.0)` out of the cell
loop, silently sharing one draw across all cells. A draw from data alone is a
generated quantity too: in transformed data it was one fixed draw per run that no
output carried, while the `~` spelling of the same draw is already re-drawn in
generated quantities.
"""
@testitem "slic: a random draw is a generated quantity" tags=[:slic, :plate, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    maybecv = StanBlocks.stan.maybecv
    @deffun begin
        draw_shift_rng(m::real)::real = normal_rng(m, 1.0)
    end
    y = [0.1, 0.2, -0.3]
    heldout = maybecv(:y, y)

    # Held-out observation: the draw, its transform and both twins land in
    # generated quantities; the parameter the draw reads stays sampled.
    for spelling in (
        @slic(begin
            mu0 ~ std_normal()
            b = draw_shift_rng(mu0)
            c = b + 1.0
            y ~ normal(c, 1.0)
        end),
        @slic(begin
            mu0 ~ std_normal()
            b = normal_rng(mu0, 1.0)
            c = b + 1.0
            y ~ normal(c, 1.0)
        end),
    )
        model = spelling(; y = heldout)
        code = stan_code(model)
        @test stanc_compiles(model)
        params, tp, mdl, gq = stan_block(code, "parameters"), stan_block(code, "transformed parameters"),
            stan_block(code, "model"), stan_block(code, "generated quantities")
        @test occursin("real mu0;", params)
        @test !occursin("_rng", tp) && !occursin("_rng", mdl)
        @test occursin(r"real b = (draw_shift_rng\(mu0\)|normal_rng\(mu0, 1\.0\));", gq)
        @test occursin("real c = (b + 1.0);", gq)
        @test occursin("y_likelihood = normal_lpdfs(y, c, 1.0)", gq)
        @test occursin("y_gen = normal_vector_rng(y_n, c, 1.0)", gq)
        d = stan_descriptor(model)
        @test [o.name for o in d.operations] == [:transpile, :instantiate, :predict, :pointwise_loglik]
        @test only(o for o in d.outputs if o.name == :mu0).kind == :parameter
    end

    # A sampled parameter whose prior reads a draw is re-drawn from that prior.
    let model = @slic((; y = heldout), begin
            mu0 ~ std_normal()
            b = normal_rng(mu0, 1.0)
            z::real ~ normal(b, 1.0)
            y ~ normal(z, 1.0)
        end), code = stan_code(model)
        @test stanc_compiles(model)
        @test !occursin(r"\bz;", stan_block(code, "parameters"))
        @test occursin("real z = normal_rng(b, 1.0);", stan_block(code, "generated quantities"))
    end

    # refused: a likelihood term is evaluated in the model block, where Stan forbids
    # random number generators, and a target that depends on a fresh draw at every
    # evaluation is not a log density (Stan's block semantics).
    for (spelling, read) in (
        (@slic(begin
            mu0 ~ std_normal()
            b = normal_rng(mu0, 1.0)
            y ~ normal(b, 1.0)
        end), "`b`"),
        (@slic(begin
            mu0 ~ std_normal()
            y ~ normal(draw_shift_rng(mu0), 1.0)
        end), "`draw_shift_rng(mu0)`"),
        (@slic(begin
            mu0 ~ std_normal()
            b = normal_rng(mu0, 1.0)
            z ~ normal(b, 1.0)
            y ~ normal(z, 1.0)
        end), "`z`"),
        (@slic(begin
            k = poisson_rng(3.0)
            z ~ std_normal(; n = k)
            y ~ normal(sum(z), 1.0)
        end), "`z`"),
    )
        err = try
            stan_code(spelling(; y))
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        @test occursin("is a likelihood term, but it reads $read: a random draw", err)
        @test occursin("StanBlocks.stan.maybecv(:y, y)", err)
    end

    # A draw inside a plate cell is drawn once per cell, never hoisted as invariant
    # (as a `@plate for` local it is a local of the loop, `1rgglep`).
    for (model, block) in (
        (@slic((; n = 3), begin
            mu0 ~ std_normal()
            @plate for i in 1:n
                e = normal_rng(mu0, 1.0)
                x[i] = e + 0.5
            end
        end), "generated quantities"),
        (@slic((; n = 3, obs = y), begin
            mu ~ std_normal()
            obs ~ normal(mu, 1.0)
            @plate for i in 1:n
                e = normal_rng(0.0, 1.0)
                x[i] = e + 0.5
            end
        end), "generated quantities"),
    )
        code = stan_code(model)
        @test stanc_compiles(model)
        @test occursin(r"real loop_i_e = normal_rng\((mu0|0\.0), 1\.0\);", stan_block(code, block))
        @test !occursin("__pl_inv", code)
    end
    let model = @slic((; y = heldout), begin
            mu0 ~ std_normal()
            theta ~ plate(; outer = (3,)) do i
                normal_rng(mu0, 1.0)
            end
            y ~ normal(theta, 1.0)
        end), code = stan_code(model)
        @test stanc_compiles(model)
        @test occursin(r"theta\[plate_i__pl_\d+\] = normal_rng\(mu0, 1\.0\);", stan_block(code, "generated quantities"))
    end

    # A draw from data alone is a generated quantity too, written to the output.
    let model = @slic((; n = 3, obs = y), begin
            mu ~ std_normal(; n = n)
            obs ~ normal(mu, 1.0)
            y_rep = vector_std_normal_rng(n)
        end), code = stan_code(model)
        @test stanc_compiles(model)
        @test !occursin("_rng", stan_block(code, "transformed data"))
        @test occursin("vector[n] y_rep = vector_std_normal_rng(n);", stan_block(code, "generated quantities"))
        @test only(o for o in stan_descriptor(model).outputs if o.name == :y_rep).kind == :generated_quantity
    end

    # refused: a likelihood cannot condition on a draw (it is a generated quantity);
    # simulated data comes from the prior-predictive program, bound back as data.
    err = try
        stan_code(@slic((; n = 3), begin
            mu ~ std_normal()
            y_sim = vector_std_normal_rng(n)
            y_sim ~ normal(mu, 1.0)
        end))
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing
    @test occursin("observes `y_sim`, which holds a random draw", err)
end

"""
Snag plate-silently-i-e41ed2f0 (reported by BRM, found handling its own cv snag
build-a-cv-out-o-5a22814d): a cv-tainted size reaching a plate-internal FRESH
parameter was mis-lowered SILENTLY.

Sizing a plate's `outer=` from a cv-marked input and expecting the plate-internal
fresh parameter to flip to a generated-quantities re-draw — exactly as the
equivalent FLAT spelling does — instead left the per-cell parameter in
`parameters` and its whole chain in `transformed parameters`, while dropping ONLY
the likelihood from the model block. The emitted program was stanc-clean and
sampled happily: per-group random effects that NOTHING informs, i.e. a prior draw
dressed up as a fit, reported as a CV result. Nothing warned, nothing errored.

Cause, in two halves that had to be fixed TOGETHER:
  * `forward.jl` `_forward_indexed_sampling!` — the plate producer's declaration
    certificate qualified every fresh cell parameter `:parameter` unconditionally,
    never consulting `cv`, unlike the bare-Symbol path it mirrors.
  * `passes.jl` `backward!(::SamplingExpr)` — decided the plate qual from
    likelihood reachability (`lqual`) ALONE. Reachability is computed over the
    UNCONDITIONED trace, so a held-out likelihood still reads `:affects_likelihood`
    while cv has already dropped the term that made it one.
Fixing only the `backward!` half moves the cell parameter and leaves its
collected result behind in `transformed parameters`, referencing a name declared
later in `generated quantities` — stanc REJECTS that, which is why the taint has
to be decided in the forward pass and propagate through the collection.

The unmarked emission must stay byte-identical; the flat spelling is the control.
"""
@testitem "slic: cv-tainted plate outer size re-draws the cell parameter in gq" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    n_obs, n_terms, n_g = 40, 2, 5
    gidx = repeat(1:n_g, inner = div(n_obs, n_g))
    Zm, yv = randn(n_obs, n_terms), randn(n_obs)
    data = (; group_idx = gidx, n_terms = n_terms, Z = Zm, y = yv)

    # Two spellings of ONE model, identical in value; only the plate's `outer=`
    # versus the flat `n=` carries the group count.
    flat = @slic (; data...) begin
        n_g    = maximum(group_idx)
        L      ~ lkj_corr_cholesky(1.; n = n_terms)
        tau    ~ std_normal(; n = n_terms, lower = 0.)
        z_flat ~ std_normal(; n = n_terms * n_g)
        z = reshape(z_flat, n_terms, n_g)
        mu = rows_dot_product(Z, ((diag_pre_multiply(tau, L) * z)')[group_idx, :])
        y ~ normal(mu, 1.)
    end
    plate_model = @slic (; data...) begin
        n_g = maximum(group_idx)
        L   ~ lkj_corr_cholesky(1.; n = n_terms)
        tau ~ std_normal(; n = n_terms, lower = 0.)
        b_cols ~ plate(; outer = (n_g,)) do g
            z::vector[n_terms] ~ std_normal()
            diag_pre_multiply(tau, L) * z
        end
        mu = rows_dot_product(Z, (b_cols')[group_idx, :])
        y ~ normal(mu, 1.)
    end
    mark(m) = m(; group_idx = StanBlocks.stan.maybecv(:group_idx, gidx))

    # --- UNMARKED: a plain fit is untouched by any of this --------------------
    @test stanc_compiles(plate_model)
    let code = stan_code(plate_model)
        @test occursin("matrix[n_terms, n_g] b_cols_z", stan_block(code, "parameters"))
        @test occursin("matrix[n_terms, n_g] b_cols", stan_block(code, "transformed parameters"))
        @test occursin(r"y ~ normal\(mu, 1\.0\)", stan_block(code, "model"))
        @test !occursin("b_cols_z", stan_block(code, "generated quantities"))
    end

    # --- CONTROL: the FLAT spelling under the same mark -----------------------
    # This is what the plate is required to match. It also proves the mark is
    # actually taking: if `maybecv` were a no-op, this control fails too.
    let code = stan_code(mark(flat))
        @test stanc_compiles(mark(flat))
        @test !occursin("z_flat", stan_block(code, "parameters"))
        @test occursin(r"z_flat = std_normal_vector_rng\(", stan_block(code, "generated quantities"))
        @test !occursin(r"y ~ normal\(mu", stan_block(code, "model"))
    end

    # --- MARKED PLATE: same semantics, and stanc-clean ------------------------
    let cvm = mark(plate_model), code = stan_code(cvm)
        @test transpiles(cvm)
        @test stanc_compiles(cvm)
        params, tp, gq, mdl = stan_block(code, "parameters"),
                              stan_block(code, "transformed parameters"),
                              stan_block(code, "generated quantities"),
                              stan_block(code, "model")
        # The per-group standardised draw LEAVES `parameters` and is re-drawn.
        @test !occursin("b_cols_z", params)
        @test occursin("matrix[n_terms, n_g] b_cols_z", gq)
        @test occursin(r"b_cols_z\[:, plate_i\w*\] = std_normal_vector_rng\(", gq)
        # ... and its whole downstream chain follows it, rather than being left
        # behind referencing a name declared later (the stanc-reject shape).
        @test occursin("matrix[n_terms, n_g] b_cols", gq)
        # Word-bounded: `transformed parameters` legitimately holds the plate's
        # hoisted loop-invariant `b_cols__pl_inv1_1 = diag_pre_multiply(tau, L)`,
        # which is a function of the UNTAINTED `tau`/`L` (asserted below) and so
        # belongs there — gq reads it. `\b` distinguishes that from the collected
        # result `b_cols` itself being left behind, which is the actual bug.
        # (`\b` also stops the `mu` probe matching inside `diag_pre_multiply` —
        # a false positive the bare substring would have hit regardless.)
        @test !occursin(r"\bb_cols\b", tp)
        @test occursin("mu = rows_dot_product", gq)
        @test !occursin(r"\bmu\b", tp)
        # The likelihood is held out, and the cell prior is no longer a model
        # statement at all — the silent-wrong-model fingerprint was the `~`
        # surviving here while `y ~ ...` vanished.
        @test !occursin(r"y ~ normal\(mu", mdl)
        @test !occursin("b_cols_z", mdl)
        # `L`/`tau` are NOT tainted: they stay fitted parameters.
        @test occursin("cholesky_factor_corr[n_terms] L", params)
        @test occursin("tau", params)
    end

    # A cv-tainted RHS (rather than a cv-tainted outer size) reaching the same
    # fresh cell parameter must route the same way.
    cv_rhs = @slic (; n_groups = 4, s = 1.0, w = 0.5) begin
        b ~ plate(; outer = (n_groups,)) do g
            t ~ normal(0., s)
            t
        end
        mu = sum(b)
        w ~ normal(mu, 1.)
    end
    @test stanc_compiles(cv_rhs)
    @test occursin("vector[n_groups] b_t", stan_block(stan_code(cv_rhs), "parameters"))
    let tainted = cv_rhs(; s = StanBlocks.stan.maybecv(:s, 1.0)),
        code = stan_code(tainted)
        @test stanc_compiles(tainted)
        @test !occursin("b_t", stan_block(code, "parameters"))
        @test occursin(r"b_t\[plate_i\w*\] = normal_rng\(", stan_block(code, "generated quantities"))
    end

    # A per-cell OBSERVATION under a cv-tainted outer size. Before the fix this
    # shape ignored the mark completely: the marked emission was byte-identical
    # to the unmarked one, so the held-out `y[i] ~ normal(t[i], s)` stayed in the
    # model block and `t` stayed a fitted parameter — the same silent wrongness
    # as the headline case, reached by a different route. It is a distinct hole:
    # the LHS expression is snapshotted before the cv decision, and
    # `distribution_blocks` routes a sampling statement by reading `cv` off that
    # emitted LHS rather than off `info`.
    yv = randn(6)
    obs_in_cell = @slic (; y = yv, n_g = 6) begin
        s ~ std_normal(; lower = 0.)
        b ~ plate(y; outer = (n_g,)) do yi
            t ~ std_normal()
            yi ~ normal(t, s)
            t
        end
    end
    @test stanc_compiles(obs_in_cell)
    @test occursin("vector[n_g] b_t", stan_block(stan_code(obs_in_cell), "parameters"))
    let tainted = obs_in_cell(; n_g = StanBlocks.stan.maybecv(:n_g, 6)),
        code = stan_code(tainted)
        @test stanc_compiles(tainted)
        # The cell parameter re-draws in gq, and the held-out per-cell
        # observation leaves the model block with it.
        @test !occursin("b_t", stan_block(code, "parameters"))
        @test occursin(r"b_t\[plate_i\w*\] = std_normal_rng\(", stan_block(code, "generated quantities"))
        @test !occursin("~ normal(", stan_block(code, "model"))
        # `s` is untainted and stays fitted.
        @test occursin("s", stan_block(code, "parameters"))
    end

    # A CONSTRAINED cell type must survive the same routing: the gq re-draw has
    # to use the constrained `_rng` and keep the `array[...] simplex[K]` shape.
    gidx = repeat(1:4, inner = 5)
    simplex_cell = @slic (; group_idx = gidx, alpha = ones(3), y = randn(20)) begin
        n_g = maximum(group_idx)
        K = length(alpha)
        p ~ plate(; outer = (n_g,)) do g
            theta::simplex[K] ~ dirichlet(alpha)
            theta[1]
        end
        mu = p[group_idx]
        y ~ normal(mu, 1.)
    end
    @test stanc_compiles(simplex_cell)
    @test occursin("simplex[K] p_theta", stan_block(stan_code(simplex_cell), "parameters"))
    let tainted = simplex_cell(; group_idx = StanBlocks.stan.maybecv(:group_idx, gidx)),
        code = stan_code(tainted),
        gq = stan_block(code, "generated quantities")
        @test stanc_compiles(tainted)
        @test !occursin("p_theta", stan_block(code, "parameters"))
        @test occursin("array[n_g] simplex[K] p_theta", gq)
        @test occursin(r"p_theta\[plate_i\w*\] = dirichlet_simplex_rng\(K, alpha\);", gq)
        @test occursin("return dirichlet_rng(alpha);", code)
    end

    # A RAGGED cell under the same mark: the re-draw runs over the plate's
    # ragged backing memory rather than a rectangular slice.
    Ks = [2, 3, 2, 4]
    ragged_cell = @slic (; Ks = Ks, y = randn(4)) begin
        n_g = length(Ks)
        b ~ plate(; outer = (n_g,)) do g
            z::vector[Ks[g]] ~ std_normal()
            sum(z)
        end
        y ~ normal(b, 1.)
    end
    @test stanc_compiles(ragged_cell)
    let tainted = ragged_cell(; Ks = StanBlocks.stan.maybecv(:Ks, Ks)),
        code = stan_code(tainted),
        gq = stan_block(code, "generated quantities")
        @test stanc_compiles(tainted)
        @test !occursin(r"\bb_z\b", stan_block(code, "parameters"))
        @test occursin("std_normal_vector_rng(", gq)
        @test occursin("vector[sum(b_z__pl_len)] b_z;", gq)
    end
end

@testitem "slic: constrained-matrix (Cholesky) plate cells collect, sample, and route cv" tags=[:slic, :plate, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag stanblocks-plate-248f67d3 (BRM): the stratified correlated ranef
    # `(e | gr(g, by=b))` needs ONE `cholesky_factor_corr[n_terms]` cell per
    # stratum, collected as Stan `array[n_strata] cholesky_factor_corr[n_terms]`
    # — the constrained-matrix analogue of the `:constrained_vector` increment
    # (`921afb1`). Both cell spellings must reach the same promotion: the typed
    # declaration and the untyped `n=`-kwarg family call.
    n_strata, n_terms, n_groups, n_obs = 2, 2, 8, 40
    sidx = repeat(1:n_strata; outer = div(n_groups, n_strata))
    gidx = repeat(1:n_groups; inner = div(n_obs, n_groups))
    data = (; stratum_idx = sidx, n_strata, n_terms, n_groups,
              Z = randn(n_obs, n_terms), y = randn(n_obs), group_idx = gidx)

    function stratified(decl)
        if decl
            @slic (; data...) begin
                n_g = maximum(group_idx)
                L ~ plate(; outer = (n_strata,)) do s
                    L_s::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(1.)
                    L_s
                end
                tau ~ std_normal(; n = n_terms, lower = 0.)
                b_cols ~ plate(; outer = (n_g,)) do g
                    z_g::vector[n_terms] ~ std_normal()
                    diag_pre_multiply(tau, L[stratum_idx[g]]) * z_g
                end
                mu = rows_dot_product(Z, (b_cols')[group_idx, :])
                y ~ normal(mu, 1.)
            end
        else
            @slic (; data...) begin
                n_g = maximum(group_idx)
                L ~ plate(; outer = (n_strata,)) do s
                    L_s ~ lkj_corr_cholesky(1.; n = n_terms)
                    L_s
                end
                tau ~ std_normal(; n = n_terms, lower = 0.)
                b_cols ~ plate(; outer = (n_g,)) do g
                    z_g::vector[n_terms] ~ std_normal()
                    diag_pre_multiply(tau, L[stratum_idx[g]]) * z_g
                end
                mu = rows_dot_product(Z, (b_cols')[group_idx, :])
                y ~ normal(mu, 1.)
            end
        end
    end

    for decl in (true, false)
        m = stratified(decl)
        code = stan_code(m)
        params = stan_block(code, "parameters")
        tp = stan_block(code, "transformed parameters")
        mdl = stan_block(code, "model")
        # The cell storage is an ARRAY of constrained matrices: Stan applies the
        # per-cell constraint transform + jacobian; the collected result copy in
        # `transformed parameters` is validate-only.
        @test occursin("array[n_strata] cholesky_factor_corr[n_terms]", params)
        @test occursin("array[n_strata] cholesky_factor_corr[n_terms]", tp)
        @test occursin(r"~ lkj_corr_cholesky\(1\.0\)", mdl)
        @test stanc_compiles(m)
    end

    # End-to-end: the constrained array carries a finite log-density and finite
    # analytic gradients through BridgeStan.
    let problem = instantiate(stan_model(stratified(true)))
        x0 = zeros(LogDensityProblems.dimension(problem))
        @test isfinite(LogDensityProblems.logdensity(problem, x0))
        lp2, grad = LogDensityProblems.logdensity_and_gradient(problem, x0)
        @test isfinite(lp2)
        @test all(isfinite, grad)
    end

    # cv: the STRATUM cells are not held out, so they stay fitted parameters;
    # only the per-group draws (whose outer size is cv-tainted via
    # `maximum(group_idx)`) re-draw in generated quantities.
    let cv_model = stratified(true)(; group_idx = StanBlocks.stan.maybecv(:group_idx, gidx)),
        code = stan_code(cv_model)
        @test stanc_compiles(cv_model)
        @test occursin("array[n_strata] cholesky_factor_corr[n_terms]", stan_block(code, "parameters"))
        @test occursin("b_cols_z", stan_block(code, "generated quantities"))
        @test !occursin("b_cols_z", stan_block(code, "parameters"))
    end

    # A varying-size constrained cell has no Stan declaration — refuse loudly
    # instead of emitting `array[...] <ct>[K[plate_i]]` for stanc to reject.
    let ragged_cholesky = @slic (; Ks = [2, 3]) begin
            L ~ plate(; outer = (2,)) do g
                L_g ~ lkj_corr_cholesky(1.; n = Ks[g])
                L_g
            end
        end
        err = try
            stan_code(ragged_cholesky); nothing
        catch e
            e
        end
        @test err !== nothing
        @test occursin("varying-size constrained cell", sprint(showerror, err))
    end

    # Snag stanblocks-use-r-2989df94: gathering whole cells by an int array
    # (`L[stratum_idx]`) keeps the cell type, as Stan's array multi-indexing
    # does: an `array[N] cholesky_factor_corr[K]` for `N` indices, passed as a
    # plate positional, bound, or gathered again. It had no type ("tracetype
    # not defined for … ::array[] matrix[::array[] int]").
    let gathered = @slic (; data...) begin
            L ~ plate(; outer = (n_strata,)) do s
                L_s::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(1.)
                L_s
            end
            tau ~ std_normal(; n = n_terms, lower = 0.)
            b_cols ~ plate(L[stratum_idx]; outer = (n_groups,)) do Lc
                z_g::vector[n_terms] ~ std_normal()
                diag_pre_multiply(tau, Lc) * z_g
            end
            Lg = L[stratum_idx]
            Lo = L[stratum_idx[group_idx]]
            mu = rows_dot_product(Z, (b_cols')[group_idx, :]) .+ (Lg[1][2, 1] + Lo[1][2, 1])
            y ~ normal(mu, 1.)
        end
        tp = stan_block(stan_code(gathered), "transformed parameters")
        @test occursin("L[stratum_idx[plate_i__pl_", tp)
        @test occursin("array[stratum_idx_n] cholesky_factor_corr[n_terms] Lg = L[stratum_idx];", tp)
        @test occursin(r"array\[\w+\] cholesky_factor_corr\[n_terms\] Lo = L\[stratum_idx\[group_idx\]\];", tp)
        @test stanc_compiles(gathered)
    end
    # The same for unconstrained matrix cells, and for a range of cells.
    let plain = @slic (; data..., M = [1.0 0.5; 0.5 1.0]) begin
            Ms ~ plate(; outer = (n_strata,)) do s
                a ~ normal(0., 1.)
                a * M
            end
            Mg = Ms[stratum_idx]
            Mr = Ms[1:2]
            y ~ normal(Mg[1][1, 1] + Mr[2][1, 2], 1.)
        end
        tp = stan_block(stan_code(plain), "transformed parameters")
        @test occursin(r"array\[stratum_idx_n\] matrix\[[^]]+\] Mg = Ms\[stratum_idx\];", tp)
        @test stanc_compiles(plain)
    end
end

"""
Verify `slic: error formatter never destroys the error it formats` in an
isolated test item.
"""
@testitem "slic: error formatter never destroys the error it formats" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # The `While processing:` expression stack holds RAW, un-forwarded SLIC
    # nodes: `forward!` pushes the node and only swaps in the resolved form
    # once head *and* args have traced. An unresolvable callee therefore
    # throws while its lambda argument is still an un-canonicalised
    # `CanonicalExpr{Val{:->}}` over bare `Expr`s — and rendering that with
    # the Stan emitter's own `show` hits `func_name(::Expr)`, which rejects a
    # `:tuple`/`:block` head. Before the fix that throw escaped `showerror`
    # itself, replacing a perfectly good diagnostic with an unrelated crash
    # (and killing Julia's top-level error printer outright).
    # Reported via snag `error-formatter-79e40522`.
    unrenderable = @slic begin
        x::real ~ normal(0, 1)
        y ~ definitely_not_a_slic_function(g -> g + x)
    end
    err = try; stan_code(unrenderable); nothing; catch e; e; end
    @test err isa StanBlocksError

    # `showerror` must not throw, and the REAL cause must survive.
    shown = sprint(showerror, err)
    @test occursin("Could not find definitely_not_a_slic_function", shown)
    @test occursin("While processing:", shown)
    # The entry that cannot render degrades to a bounded one-line marker that
    # still names the offending node, instead of taking the diagnostic with it.
    @test occursin("<unrenderable", shown)
    @test occursin("definitely_not_a_slic_function", shown)
    # The marker is rendered into a scratch buffer and committed whole, so it
    # is a single bounded line — no half-written entry left in the stream.
    let marker = only(filter(contains("<unrenderable"), split(shown, '\n')))
        @test endswith(strip(marker), ">") || occursin("> at ", marker)
    end
    @test StanBlocks.unwrap_error(err) isa ErrorException

    # CONTROL: an ordinary transpile error whose stack entries all render is
    # unchanged — the guard must not turn every entry into a marker.
    ordinary = @slic begin
        x::real ~ normal(0, 1)
        y ~ normal(x, definitely_not_a_slic_variable)
    end
    oerr = try; stan_code(ordinary); nothing; catch e; e; end
    @test oerr isa StanBlocksError
    oshown = sprint(showerror, oerr)
    @test occursin("Could not find definitely_not_a_slic_variable", oshown)
    @test occursin("While processing:", oshown)
    @test !occursin("<unrenderable", oshown)
end

"""
Verify `slic: int/real 2-d array row-slice + sub-array getindex` in an isolated
test item.
"""
@testitem "slic: int/real 2-d array row-slice + sub-array getindex" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # `y[i, :]` on an `int[m,n]` / `real[m,n]` array desugars (functions.jl
    # colon rules) to `getindex(<arr>[m,n], int, int[o])`, and `y[a, b]` to
    # `(<arr>[m,n], int[o], int[p])`. Those rows mirror the `matrix[m,n]` ones
    # but were missing for the array center types, so a row-slice degraded to
    # `anything` and an int-array row-slice ASSIGNMENT inside a custom `_rng`
    # (e.g. `y[i,:] = multinomial_rng(...)`) failed to transpile. Snag
    # `multinomial-cust-59569d79`.
    @deffun begin
        ia_row(y::int[m,n], i::int)::int[n]  = y[i, :]
        ia_col(y::int[m,n], j::int)::int[m]  = y[:, j]
        isub(y::int[m,n], a::int[o], b::int[p])::int[o,p] = y[a, b]
    end
    @test string(StanBlocks.return_type_of(ia_row, zeros(Int,2,3), 1)) == "array[3] int"
    @test string(StanBlocks.return_type_of(ia_col, zeros(Int,2,3), 1)) == "array[2] int"
    @test string(StanBlocks.return_type_of(isub, zeros(Int,3,4), [1,2], [1,2,3])) == "array[2, 3] int"

    # `real[m,n]` (array-of-real) is not constructible from a Julia value (a
    # Matrix{Float64} is Stan `matrix`), so exercise its slice rows through a
    # @deffun arg typed `real[m,n]` and transpile a model that reads them.
    @deffun begin
        rrow(y::real[m,n], i::int)::real[n]                 = y[i, :]
        rsub(y::real[m,n], a::int[o], b::int[p])::real[o,p] = y[a, b]
    end
    m = @slic (; rr = [1,2], cc = [1,2]) begin
        Xa :: real[2,3]
        r  = rrow(Xa, 1)          # real[3]
        s  = rsub(Xa, rr, cc)     # real[2,2]
        mu :: real ~ normal(sum(r) + sum(s[1, :]), 1.0)
    end
    @test transpiles(m)

    # The int-array row-slice rng from the snag now transpiles end to end.
    @deffun begin
        @lhs @lpxf mnomx_lpmf(obs::int[n_obs, K], probs::vector[K], row_N::int[n_obs])::real = begin
            lp = 0.0
            for i in 1:n_obs; lp += multinomial_lpmf(obs[i, :], probs); end
            lp
        end
        mnomx_lpmfs(obs::int[n_obs, K], probs::vector[K], row_N::int[n_obs])::vector[n_obs] = begin
            ll::vector[n_obs]
            for i in 1:n_obs; ll[i] = multinomial_lpmf(obs[i, :], probs); end
            ll
        end
        # Auto-GQ deliberately forwards only the density arguments. A count
        # total needed by the RNG must therefore be an explicit family argument,
        # even when the density body itself can infer it from the observation.
        mnomx_rng(int[n_obs, K], probs::vector[K], row_N::int[n_obs])::int[n_obs, K] = begin
            y::int[n_obs, K]
            for i in 1:n_obs; y[i, :] = multinomial_rng(probs, row_N[i]); end
            y
        end
    end
    mm = @slic (; obs = [3 5 2; 4 4 2], row_N = [10, 10], K = 3) begin
        probs :: simplex[K] ~ dirichlet(rep_vector(1.0, K))
        obs ~ mnomx(probs, row_N)
    end
    code = stan_code(mm)
    @test occursin(r"obs_gen\s*=\s*mnomx_int_rng\([^;]*probs, row_N\)", code)
    @test transpiles(mm)

    # The RNG contract cannot depend on an observed LHS existing. Exercise the
    # sized call directly with only its type token and explicit family args.
    token = StanBlocks.stan_call(
        getindex, StanBlocks.stan_expr(StanBlocks.types.int), 2, 3)
    draw = StanBlocks.stan_call(mnomx_rng, token, fill(1 / 3, 3), [10, 10])
    @test StanBlocks.center_type(draw) === StanBlocks.types.int
    @test length(StanBlocks.stan_size(draw)) == 2

    # The built-in multinomial family provides the same explicit-N contract, so
    # the common row-batched case needs no custom @lpxf wrapper. Its density
    # validates each supplied total, pointwise GQ emits one value per row, and
    # predictive GQ can draw from family arguments alone.
    builtin_mm = @slic (; builtin_obs = [3 5 2; 4 4 2], row_N = [10, 10], K = 3) begin
        probs :: simplex[K] ~ dirichlet(rep_vector(1.0, K))
        builtin_obs ~ multinomial(probs, row_N)
    end
    builtin_code = stan_code(builtin_mm)
    @test occursin("builtin_obs ~ multinomial(probs, row_N);", builtin_code)
    @test occursin("multinomial_lpmfs(builtin_obs, probs, row_N)", builtin_code)
    @test occursin(r"builtin_obs_gen\s*=\s*multinomial_int_rng\([^;]*probs, row_N\)", builtin_code)
    @test transpiles(builtin_mm)

    single_mm = @slic (; counts = [3, 5, 2], N = 10, K = 3) begin
        probs :: simplex[K] ~ dirichlet(rep_vector(1.0, K))
        counts ~ multinomial(probs, N)
    end
    single_code = stan_code(single_mm)
    @test occursin("counts ~ multinomial(probs, N);", single_code)
    @test occursin(r"counts_gen\s*=\s*multinomial_int_rng\([^;]*probs, N\)", single_code)
    @test occursin("multinomial: explicit N must equal sum(obs)", single_code)
    @test transpiles(single_mm)

    # No observed LHS is required: @lhs infers int[K] from (probs, N), and the
    # prior-predictive model draws the fresh composition directly in GQ.
    prior_mm = @slic (; N = 10, K = 3) begin
        probs :: simplex[K] ~ dirichlet(rep_vector(1.0, K))
        counts ~ multinomial(probs, N)
    end
    prior_code = stan_code(prior_mm)
    @test occursin(r"counts\s*=\s*multinomial_int_rng\([^;]*probs, N\)", prior_code)
    @test transpiles(prior_mm)

    prior_batch_mm = @slic (; row_N = [10, 12], K = 3) begin
        probs :: simplex[K] ~ dirichlet(rep_vector(1.0, K))
        counts ~ multinomial(probs, row_N)
    end
    prior_batch_code = stan_code(prior_batch_mm)
    @test occursin(r"counts\s*=\s*multinomial_int_rng\([^;]*probs, row_N\)", prior_batch_code)
    @test transpiles(prior_batch_mm)
end

@testitem "slic: plain-tuple getindex `p[i]` agrees with getfield" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    # Julia allows `p[i]` on a tuple, and it must behave exactly like
    # `getfield(p, i)`: BOTH the emitted Stan (positional `p.N`, never the
    # generic `p[i]` bracket, which stanc rejects on a tuple) AND the resolved
    # element type (the tuple's `arg_types[i]`, not `anything`). Before the fix
    # `p[i]` fell to the generic getindex rule: it emitted an invalid bracket
    # AND typed the element as `anything`, so it transpiled but stanc-failed in a
    # `sum(...)` context and threw a cryptic `anything`-arithmetic tracetype
    # error the moment the element was used directly (e.g. `p[1] .+ p[2]`).
    # Snag `tuple-getindex-e-32be6638`.
    @deffun pair_test(x::vector[n]) = (x .+ 1.0, x .* 2.0)
    xv = [1.0, 2.0, 3.0]; yv = [0.5, 0.6, 0.7]

    # (a) scalar `sum(p[i])` context — needs the emission fix.
    m_sum = @slic (; x = xv, y = yv) begin
        mu ~ normal(0.0, 1.0)
        p = pair_test(x)
        y ~ normal(mu + sum(p[1]) + sum(p[2]), 1.0)
        mu
    end
    code_sum = stan_code(m_sum)
    @test occursin("p.1", code_sum)
    @test occursin("p.2", code_sum)
    @test !occursin("p[1]", code_sum)
    @test !occursin("p[2]", code_sum)
    @test stanc_compiles(m_sum)

    # (b) direct element use `p[1] .+ p[2]` — needs the tracetype fix (the
    # element must resolve to `vector`, not `anything`).
    m_vec = @slic (; x = xv, y = yv) begin
        mu ~ normal(0.0, 1.0)
        p = pair_test(x)
        y ~ normal(mu .+ p[1] .+ p[2], 1.0)
        mu
    end
    @test transpiles(m_vec)
    @test stanc_compiles(m_vec)

    # (c) `p[i]` and `getfield(p, i)` emit identical Stan.
    m_gf = @slic (; x = xv, y = yv) begin
        mu ~ normal(0.0, 1.0)
        p = pair_test(x)
        y ~ normal(mu + sum(getfield(p, 1)) + sum(getfield(p, 2)), 1.0)
        mu
    end
    @test stan_code(m_gf) == code_sum
end

"""
Verify `slic: tracetype-not-defined assignment formats without crashing` in an
isolated test item.
"""
@testitem "slic: tracetype-not-defined assignment formats without crashing" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # The generic `tracetype(::CanonicalExpr)` fallback (functions.jl) builds its
    # "tracetype not defined" message by rendering a `short_expr` copy of the
    # offending node, whose rhs becomes a `StringStanType` placeholder. Rendering
    # a `= ` assignment with such a placeholder must NOT crash on
    # `center_type(::StringStanType)`; the guard in `show(::AssignmentExpr{...})`
    # skips the code-emission assert for the display placeholder. Same class as
    # `slic: error formatter never destroys the error it formats` (snag
    # `error-formatter-79e40522`); reported via snag `multinomial-cust-59569d79`.
    lhs  = StanBlocks.StanExpr(:y_gen, StanBlocks.StanType(StanBlocks.types.anything))
    rhs  = StanBlocks.StanExpr(:draw,
        StanBlocks.StanType(StanBlocks.types.int,
            (StanBlocks.StanExpr(3, StanBlocks.StanType(StanBlocks.types.int)),)))
    node = StanBlocks.CanonicalExpr(:(=), lhs, StanBlocks.short_expr(rhs))
    rendered = string(node)                   # regressed => MethodError here errors the item
    @test occursin("y_gen", rendered)         # the offending lhs still named
end

"""
An untyped call result (no `tracetype` row, no matching `@defsig` signature, no
matching `@deffun` overload) must fail at trace time wherever it is used in
another expression, not only when it is bound to a name. Before the fix, a
signature with an untyped formal (`Base.sum(x)::real`, `normal_lpdf(args...)`)
matched the `anything` argument and returned a concrete type. So
`z ~ normal(sum(f(M)), 1.0)` and `r = sum(f(M))` transpiled unchecked, and an
unmatched `@deffun` was called without being emitted into `functions {}`, so
only stanc reported the error.
"""
@testitem "slic: untyped call result used in another expression fails at trace time" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun begin
        vector_only_total(x::vector[n])::real = sum(x)
        guarded_total(x::vector[n], c::int)::real = begin
            print("x = ", x)
            if x[1] > 1e10
                reject("too large: ", x[1])
            elseif x[1] < -1e10
                print("too small")
            end
            c > 0 ? sum(x) : 0.0
        end
        branch_total(x::matrix[m, n], c::int)::real = c > 0 ? vector_only_total(x) : 0.0
    end
    trace_error(m) = try
        stan_code(m); nothing
    catch e
        sprint(showerror, e)
    end
    M = [1.0 2.0; 3.0 4.0]

    # refused: an untyped value used in another expression is emitted unchecked
    # and only stanc objects (dev §1, never silently swallow errors). Every
    # nested position fails like the bound `r = vector_only_total(M)` does.
    bound = trace_error(@slic (; M, z = 0.5) begin
        r = vector_only_total(M)
        z ~ normal(r, 1.0)
    end)
    @test bound !== nothing && occursin("tracetype not defined", bound)
    for (label, m) in (
        "nested in a ~ argument" => (@slic (; M, z = 0.5) begin
            z ~ normal(sum(vector_only_total(M)), 1.0)
        end),
        "nested in an assignment" => (@slic (; M, z = 0.5) begin
            r = sum(vector_only_total(M))
            z ~ normal(r, 1.0)
        end),
        "direct ~ argument" => (@slic (; M, z = 0.5) begin
            z ~ normal(vector_only_total(M), 1.0)
        end),
        "ternary branch" => (@slic (; M, z = 0.5, c = 1) begin
            z ~ normal(branch_total(M, c), 1.0)
        end),
    )
        err = trace_error(m)
        @test err !== nothing
        err === nothing && continue
        @test occursin("`tracetype` not defined for vector_only_total(::matrix)::anything", err)
        @test occursin("used in another expression", err)
        @test !occursin(r"_arg\d+_\d+", err)  # names the call, not an anonymized placeholder
    end

    # String literals and statement nodes carry `anything` by construction and
    # stay accepted: `print`/`reject` messages, an `elseif` branch, and a ternary
    # over typed branches.
    code = stan_code(@slic (; n = 3, z = 0.5, c = 1) begin
        x ~ normal(0.0, 1.0; n = n)
        z ~ normal(guarded_total(x, c), 1.0)
    end)
    @test occursin("print(\"x = \", x);", code)
    @test occursin("} else if(", code)
    @test occursin("((c > 0) ? sum(x) : 0.0)", code)
end

"""
Verify `slic: structured diagnostics preserve source-part provenance` in an
isolated test item.
"""
@testitem "slic: structured diagnostics preserve source-part provenance" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Parser diagnostics come from JuliaSyntax's structured byte location, not
    # from the rendered `# Error @ none:L:C` text. The offset maps the trusted
    # leading `begin` wrapper back onto the submitted editor source.
    parse_err = try
        Meta.parse("begin\nx = )\nend")
        nothing
    catch err
        err
    end
    parsed = diagnostic(parse_err; source_part="parent", line_offset=-1)
    @test parsed isa StanBlocksDiagnostic
    @test parsed.source_part == "parent"
    @test parsed.line == 1
    @test parsed.column == 5
    @test parsed.code == :slic_parse_error
    @test occursin("unexpected `)`", parsed.message)
    @test diagnostic(ArgumentError("outside StanBlocks")) === nothing

    # Existing three-element cause tuples remain readable; callers adopting
    # the new accessor do not require every producer to switch atomically.
    legacy = StanBlocksError(
        :transpile,
        "model",
        (ErrorException("legacy transpile failure"), nothing, Any[]),
    )
    legacy_diag = diagnostic(legacy; source_part="legacy-part")
    @test legacy_diag.source_part == "legacy-part"
    @test legacy_diag.code == :slic_transpile_error
    @test legacy_diag.message == "legacy transpile failure"

    eval_slic(part, source) = Core.eval(
        @__MODULE__,
        Expr(:macrocall, Symbol("@slic"), LineNumberNode(0, Symbol(part)), Meta.parse(source)),
    )

    # A tracing failure points at the editor part supplied on the trusted
    # macrocall. Julia's lowered AST has line numbers but no expression columns,
    # so `column === nothing` is the honest structured value.
    trace_model = eval_slic("parent-model", """begin
        theta ~ normal(0.0, 1.0)
        y ~ definitely_missing_diagnostic_call(theta)
    end""")
    trace_err = try
        stan_code(trace_model)
        nothing
    catch err
        err
    end
    traced = diagnostic(trace_err; line_offset=-1)
    @test trace_err isa StanBlocksError
    @test traced.source_part == "parent-model"
    @test traced.line == 2
    @test traced.column === nothing
    @test traced.code == :slic_trace_error
    @test occursin("definitely_missing_diagnostic_call", traced.message)

    # A failure after forward tracing has completed is classified separately as
    # lowering. A bare non-void expression is traceable but cannot be assigned
    # to a Stan block at statement position.
    lower_model = eval_slic("lowering-part", """begin
        1 + 2
    end""")
    lower_err = try
        stan_code(lower_model)
        nothing
    catch err
        err
    end
    lowered = diagnostic(lower_err; line_offset=-1)
    @test lower_err isa StanBlocksError
    @test lowered.source_part == "lowering-part"
    @test lowered.line == 1
    @test lowered.code == :slic_lowering_error

    # Named @slic definitions and @deffun bodies inherit their own macrocall
    # source part even when their parsed child LineNumberNodes said `none`.
    sub_def = Meta.parse("""diagnostic_submodel(x::real) = begin
        z ~ definitely_missing_submodel_call(x)
    end""")
    Core.eval(@__MODULE__, Expr(
        :macrocall, Symbol("@slic"), LineNumberNode(0, Symbol("submodel-definition")), sub_def,
    ))
    sub_parent = eval_slic("submodel-parent", """begin
        child ~ diagnostic_submodel(0.0)
    end""")
    sub_err = try
        stan_code(sub_parent)
        nothing
    catch err
        err
    end
    sub_diag = diagnostic(sub_err; line_offset=-1)
    @test sub_diag.source_part == "submodel-definition"
    @test sub_diag.line == 1
    @test sub_diag.code == :slic_trace_error

    udf_def = Meta.parse("""diagnostic_udf(x::real)::real = begin
        definitely_missing_udf_call(x)
    end""")
    Core.eval(@__MODULE__, Expr(
        :macrocall, Symbol("@deffun"), LineNumberNode(0, Symbol("udf-definition")), udf_def,
    ))
    udf_parent = eval_slic("udf-parent", """begin
        mu = diagnostic_udf(0.0)
        y ~ normal(mu, 1.0)
    end""")
    udf_err = try
        stan_code(udf_parent)
        nothing
    catch err
        err
    end
    udf_diag = diagnostic(udf_err; line_offset=-1)
    @test udf_diag.source_part == "udf-definition"
    @test udf_diag.line == 1
    @test udf_diag.code == :slic_lowering_error
end

@testitem "slic: plate carries cell constraints through promotion" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block, msg
    G, lamv = 4, fill(0.5, 4)
    obs_pos, obs_any = abs.(randn(G)), randn(G)

    # `lower`/`upper`/`offset`/`multiplier` live in the cell StanType's `info`,
    # not in its center type, so `_plate_outer_decl`'s shape/size/center rebuild
    # used to drop them SILENTLY: stanc accepted the unconstrained declaration
    # and sampled a different posterior with no diagnostic anywhere.
    lower_model = @slic (; G, obs = obs_pos, lamv) begin
        m0 ~ normal(sum(lamv), 1.)
        s ~ plate(lamv; outer = G) do l
            c::real ~ normal(m0, 1.; lower = 0.)
            c
        end
        obs ~ normal(s, 1.)
        s
    end
    lower_code = stan_code(lower_model)
    @test occursin("lower=0.0", stan_block(lower_code, "parameters"))
    @test stanc_compiles(lower_model)

    affine_model = @slic (; G, obs = obs_any, lamv) begin
        m0  ~ normal(0., 1.)
        tau ~ normal(0., 1.; lower = 0.)
        s ~ plate(lamv; outer = G) do l
            c::real ~ normal(m0, tau; offset = m0, multiplier = tau)
            c
        end
        obs ~ normal(s, 1.)
        s
    end
    affine_params = stan_block(stan_code(affine_model), "parameters")
    @test occursin("offset=m0", affine_params)
    @test occursin("multiplier=tau", affine_params)
    @test stanc_compiles(affine_model)

    # D2b: a constraint reaching the plate's per-cell position through DATA (here
    # `l` slices the data vector `lamv`, so `exp(l)` is data-computable) is HOISTED:
    # the whole `multiplier` is materialised over the outer axis in `transformed
    # data`, and the promoted `vector[G]` declaration references that carrier BY
    # NAME. The pre-D2b behaviour was a loud refusal; the wrong alternative — a
    # silent drop — samples a different posterior with no diagnostic.
    hoisted_model = @slic (; G, obs = obs_pos, lamv) begin
        m0 ~ normal(sum(lamv), 1.)
        s ~ plate(lamv; outer = G) do l
            c::real ~ normal(m0, 1.; multiplier = exp(l))
            c
        end
        obs ~ normal(s, 1.)
        s
    end
    hoisted_code   = stan_code(hoisted_model)
    hoisted_tdata  = stan_block(hoisted_code, "transformed data")
    hoisted_params = stan_block(hoisted_code, "parameters")
    # The carrier is declared and filled over the outer axis in transformed data…
    @test occursin(r"vector\[G\] s_c__pl_multiplier_\d+;", hoisted_tdata)
    @test occursin("exp(lamv[", hoisted_tdata)
    # …and referenced by NAME on the promoted declaration, never re-inlined into
    # the parameters block (a per-cell constraint expression there is not valid Stan).
    @test occursin(r"vector<multiplier=s_c__pl_multiplier_\d+>\[G\] s_c;", hoisted_params)
    @test !occursin("exp(lamv", hoisted_params)
    @test stanc_compiles(hoisted_model)

    # A constraint that is index-dependent AND references a PARAMETER (`tau`) cannot
    # be materialised as transformed data — Stan requires a promoted constraint to be
    # data-computable. Refuse loudly (D3's rule on the plate path) rather than emit a
    # model that compiles and is wrong.
    param_dependent = try
        stan_code(@slic (; G, obs = obs_pos, lamv) begin
            m0  ~ normal(sum(lamv), 1.)
            tau ~ normal(0., 1.; lower = 0.)
            s ~ plate(lamv; outer = G) do l
                c::real ~ normal(m0, 1.; multiplier = tau * l)
                c
            end
            obs ~ normal(s, 1.)
            s
        end)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test param_dependent !== nothing
    @test occursin("parameter", param_dependent)
    @test occursin("multiplier", param_dependent)

    # Negative control: a constraint-free plate is untouched by any of this.
    plain_model = @slic (; G, obs = obs_any, lamv) begin
        m0 ~ normal(sum(lamv), 1.)
        s ~ plate(lamv; outer = G) do l
            c::real ~ normal(m0, 1.)
            c
        end
        obs ~ normal(s, 1.)
        s
    end
    plain_params = stan_block(stan_code(plain_model), "parameters")
    @test occursin("vector[G] s_c;", plain_params)
    @test !occursin("lower", plain_params)
    @test !occursin("multiplier", stan_code(plain_model))
    @test stanc_compiles(plain_model)
end

@testitem "slic: data referenced only in a constraint reaches the data block" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    J, lam = 5, fill(0.5, 5)
    gidx, y = repeat(1:5, inner = 4), randn(20)

    # `fetch_data!(::StanType)` descended only into `stan_size`, never into the
    # constraint expressions carried in the same type's `info`. So data named
    # ONLY inside `lower`/`upper`/`offset`/`multiplier` never reached the `data`
    # block and stanc rejected the model with `Identifier … not in scope`.
    only_in_constraint = @slic (; y, gidx, J, lam) begin
        mu  ~ normal(0., 5.)
        tau ~ normal(0., 1.; lower = 0.)
        theta::vector[J] ~ normal(mu, tau; offset = mu, multiplier = tau .^ (1. .- lam))
        y ~ normal(theta[gidx], 1.)
        theta
    end
    code = stan_code(only_in_constraint)
    @test occursin(r"\blam\b", stan_block(code, "data"))
    @test occursin("multiplier=(tau .^ (1.0 - lam))", stan_block(code, "parameters"))
    @test stanc_compiles(only_in_constraint)

    # Control: the same model with `lam` ALSO named in the body always worked.
    also_in_body = @slic (; y, gidx, J, lam) begin
        mu  ~ normal(sum(lam), 5.)
        tau ~ normal(0., 1.; lower = 0.)
        theta::vector[J] ~ normal(mu, tau; offset = mu, multiplier = tau .^ (1. .- lam))
        y ~ normal(theta[gidx], 1.)
        theta
    end
    @test occursin(r"\blam\b", stan_block(stan_code(also_in_body), "data"))
    @test stanc_compiles(also_in_body)

    # Control: a literal constraint pulls nothing extra into `data`.
    literal_only = @slic (; y) begin
        s ~ normal(0., 1.; lower = 0.)
        y ~ normal(0., s)
        s
    end
    @test !occursin("lam", stan_code(literal_only))
    @test occursin("lower=0.0", stan_block(stan_code(literal_only), "parameters"))
    @test stanc_compiles(literal_only)

    # Control: a DISTRIBUTION-implied bound. `autokwargs` supplies these as raw
    # Julia values (`exponential`→`lower=0.0`), not as StanExprs like an
    # author-written `lower=` — so descending into constraints hit
    # `fetch_data! not defined for value 0.0` on every implied-bound
    # distribution. The author-written control above does NOT cover this: it
    # reaches the constraint already wrapped.
    for (nm, m) in ("exponential" => (@slic (; y) begin
                        s ~ exponential(1.); y ~ normal(0., s); s end),
                    "gamma" => (@slic (; y) begin
                        s ~ gamma(2., 2.); y ~ normal(0., s); s end),
                    "beta" => (@slic (; y) begin
                        p ~ beta(2., 2.); y ~ normal(p, 1.); p end))
        @test occursin("lower=0", stan_block(stan_code(m), "parameters"))
        @test stanc_compiles(m)
    end
end

@testitem "slic: custom-family vector autokwargs preserve coordinate bounds" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using LogDensityProblems
    import BridgeStan

    @deffun begin
        @lpxf coordinate_bound_lpdf(x::vector[n])::real = std_normal_lpdf(x)
        coordinate_bound_lpdfs(x::vector[n])::vector[n] = std_normal_lpdfs(x)
        coordinate_bound_rng(vector[n])::vector[n] = begin
            @stan_assert n == 2
            out::vector[n]
            out[1] = uniform_rng(0.2, 0.8)
            out[2] = uniform_rng(0.3, 0.9)
            out
        end
    end
    StanBlocks.autokwargs(::StanBlocks.CanonicalExpr{typeof(coordinate_bound)}) =
        (; lower=adjoint([0.2, 0.3]), upper=adjoint([0.8, 0.9]))

    fitted = @slic (; y=[0.]) begin
        beta ~ coordinate_bound(; n=2)
        y ~ normal(sum(beta), 1.)
        beta
    end
    typed = @slic (; y=[0.]) begin
        beta::vector[2] ~ coordinate_bound()
        y ~ normal(sum(beta), 1.)
        beta
    end
    expected_decl = "vector<lower=[0.2, 0.3]', upper=[0.8, 0.9]'>[2] beta;"
    for model in (fitted, typed)
        code = stan_code(model)
        @test occursin(expected_decl, stan_block(code, "parameters"))
        @test stanc_compiles(model)
    end

    # Plain runtime vectors and syntax-producing extensions are normalised
    # through the same fold; `Expr(:vect, ...)` must not survive as Stan array
    # syntax.
    for raw_bounds in ((; lower=[0.2, 0.3], upper=[0.8, 0.9]),
                       (; lower=Expr(:vect, 0.2, 0.3),
                          upper=Expr(:vect, 0.8, 0.9)))
        bounds = StanBlocks._fold_constraints(:beta, raw_bounds)
        bound_type = StanBlocks.StanType(StanBlocks.types.vector,
            (StanBlocks.stan_expr(2, 2),); bounds...)
        @test sprint(print, bound_type) ==
            "vector<lower=[0.2, 0.3]', upper=[0.8, 0.9]'>[2]"
    end

    # Prior-only lowering has no constrained parameter declaration and remains
    # a zero-dimensional generated-quantities program.
    prior = @slic begin
        beta ~ coordinate_bound(; n=2)
        beta
    end
    prior_code = stan_code(prior)
    @test !occursin("beta", stan_block(prior_code, "parameters"))
    @test occursin("vector[2] beta = coordinate_bound_vector_rng(2)", prior_code)
    @test stanc_compiles(prior)

    mktempdir() do dir
        cd(dir) do
            problem = stan_instantiate(fitted)
            @test LogDensityProblems.dimension(problem) == 2
            @test BridgeStan.param_names(problem.model) == ["beta.1", "beta.2"]

            # Stan applies each bound pair to the corresponding unconstrained
            # coordinate. q = (0, 0) maps to the coordinate-wise midpoints;
            # the asymmetric control detects a swapped or scalarised bound.
            @test BridgeStan.param_constrain(problem.model, [0., 0.]) ≈ [0.5, 0.6] atol=1e-12
            q = [-log(2.), log(3.)]
            @test BridgeStan.param_constrain(problem.model, q) ≈ [0.4, 0.75] atol=1e-12
            @test isfinite(LogDensityProblems.logdensity(problem, q))
        end
    end
end

@testitem "slic: data named only in a re-draw's size token reaches the data block" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    A, y = [1.0 0.0; 0.0 1.0], [0.1, -0.2]

    # A prior no likelihood reads is re-drawn in generated quantities from the
    # sized token of its declaration: `fam_rng(<size>, args…)`. `fetch_data!`
    # skipped the compiler-built token (`StanExpr{<:DataType}`), so data named
    # ONLY in that size never reached the `data` block. `sizedby_rng` sizes its
    # RESULT through `A`, so the re-draw's declaration (`vector[A_m] z`) does not
    # name `k` either, and stanc rejected `Identifier "k" not in scope` (snag
    # `gq-re-draw-size-91350b2e`). One-dim token: printed as a bare int.
    vector_redraw = @slic (; k = 2, A, y) begin
        z::vector[k] ~ sizedby(A)
        s ~ std_normal()
        y ~ normal(s, 1.)
    end
    code = stan_code(vector_redraw)
    @test occursin(r"\bint k;", stan_block(code, "data"))
    @test occursin(r"(?s)vector\[A_m\] z = sizedby\w*_rng\(\s*k,\s*A\s*\)", stan_block(code, "generated quantities"))
    @test stanc_compiles(vector_redraw)

    # Two-dim token: printed as a Stan tuple literal `(ng, nk)`, the reported
    # shape (a generated matrix block re-drawn through a custom matrix `_rng`).
    # `ng` also sizes the result; `nk` appears only in the token.
    matrix_redraw = @slic (; ng = 3, nk = 2, A, y) begin
        z::matrix[ng, nk] ~ sizedby(A)
        s ~ std_normal()
        y ~ normal(s, 1.)
    end
    code = stan_code(matrix_redraw)
    @test occursin(r"\bint nk;", stan_block(code, "data"))
    @test occursin(r"(?s)sizedby\w*_rng\(\s*\(ng, nk\),\s*A\s*\)", stan_block(code, "generated quantities"))
    @test stanc_compiles(matrix_redraw)

    # Control: a likelihood reads `z`, so it stays a parameter whose declaration
    # names `nk` — this always reached the data block.
    fitted = @slic (; ng = 3, nk = 2, A, y) begin
        z::matrix[ng, nk] ~ sizedby(A)
        y ~ normal(sum(z), 1.)
    end
    code = stan_code(fitted)
    @test occursin(r"\bint nk;", stan_block(code, "data"))
    @test occursin("matrix[ng, nk] z;", stan_block(code, "parameters"))
    @test stanc_compiles(fitted)
end

"""
Stan has no infinity or NaN literal, so a non-finite Julia float that reaches
Stan text prints as `negative_infinity()` / `positive_infinity()` /
`not_a_number()`. The case that needs it is a coordinate-specific support
bound with an unbounded coordinate, `lower=[-Inf, 0.0]`: Stan applies the
identity transform with no Jacobian term to the infinite coordinate. Before
snag `coordinate-speci-a6a09904` the bound printed as `[-Inf, 0.0]'`, which
stanc rejects (`Identifier "Inf" not in scope`).
"""
@testitem "slic: non-finite bounds render as Stan infinity builtins" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    stan_text(x) = sprint(io -> show(StanBlocks.StanIO(io), x))
    @test stan_text(Inf) == "positive_infinity()"
    @test stan_text(-Inf) == "negative_infinity()"
    @test stan_text(NaN) == "not_a_number()"
    @test stan_text(-Inf32) == "negative_infinity()"
    @test stan_text(Inf16) == "positive_infinity()"
    # Finite floats keep Julia's spelling.
    @test stan_text(0.5) == "0.5"
    @test stan_text(-2.0) == "-2.0"
    @test stan_text(1.0e-5) == "1.0e-5"

    # Every bound spelling folds through the same printer: adjoint vectors,
    # plain vectors, numeric `Expr(:vect, ...)` and scalars.
    two_sided = "vector<lower=[negative_infinity(), 0.0]', upper=[positive_infinity(), 2.0]'>[2]"
    for (raw_bounds, expected) in (
            (; lower=adjoint([-Inf, 0.0]), upper=adjoint([Inf, 2.0])) => two_sided,
            (; lower=[-Inf, 0.0], upper=[Inf, 2.0]) => two_sided,
            (; lower=Expr(:vect, -Inf, 0.0), upper=Expr(:vect, Inf, 2.0)) => two_sided,
            (; lower=-Inf) => "vector<lower=negative_infinity()>[2]")
        bounds = StanBlocks._fold_constraints(:beta, raw_bounds)
        bound_type = StanBlocks.StanType(StanBlocks.types.vector,
            (StanBlocks.stan_expr(2, 2),); bounds...)
        @test sprint(print, bound_type) == expected
    end

    @deffun begin
        @lpxf partly_bounded_lpdf(x::vector[n])::real = std_normal_lpdf(x)
        partly_bounded_lpdfs(x::vector[n])::vector[n] = std_normal_lpdfs(x)
        partly_bounded_rng(vector[n])::vector[n] = begin
            @stan_assert n == 2
            out::vector[n]
            out[1] = normal_rng(0., 1.)
            out[2] = uniform_rng(0., 2.)
            out
        end
    end
    StanBlocks.autokwargs(::StanBlocks.CanonicalExpr{typeof(partly_bounded)}) =
        (; lower=adjoint([-Inf, 0.0]), upper=adjoint([Inf, 2.0]))
    vd = :(@lhs @lpxf partly_value_lpdf(x::vector[n])::real = std_normal_lpdf(x))
    vp = :(partly_value_lpdfs(x::vector[n])::vector[n] = std_normal_lpdfs(x))
    vr = :(partly_value_rng(vector[n])::vector[n] = begin
        out::vector[n]
        out[1] = normal_rng(0., 1.)
        out[2] = uniform_rng(0., 2.)
        out
    end)
    vfam = ValueFamily(:partly_value, :lpdf, vd, vp, vr, @__MODULE__;
        support=(; lower=[-Inf, 0.0], upper=[Inf, 2.0]))

    base = @slic begin
        beta::vector[n]
        y ~ normal(sum(beta), 1.)
        return beta
    end
    method_prior = Base.merge(base, :(beta ~ partly_bounded()))(; n=2)
    value_prior = Base.merge(base, Expr(:call, :~, :beta, Expr(:call, vfam)))(; n=2)
    expected_decl = "vector<lower=[negative_infinity(), 0.0]', upper=[positive_infinity(), 2.0]'>[n] beta;"
    for prior in (method_prior, value_prior)
        fitted = prior(; y=0.5)
        code = stan_code(fitted)
        @test occursin(expected_decl, stan_block(code, "parameters"))
        @test !occursin(r"\b(Inf|NaN)\b", code)
        @test stanc_compiles(fitted)
        # Prior-only: the family's own RNG fills `beta` in generated quantities.
        @test !occursin("beta", stan_block(stan_code(prior), "parameters"))
        @test stanc_compiles(prior)
    end

    logistic(u) = 1 / (1 + exp(-u))
    mktempdir() do dir
        cd(dir) do
            problem = stan_instantiate(method_prior(; y=0.5))
            @test BridgeStan.param_names(problem.model) == ["beta.1", "beta.2"]
            qs = ([0., 0.], [-1.3, 0.7], [2.1, -1.9], [0.4, 3.])
            # Coordinate 1 is unconstrained (identity); coordinate 2 maps into
            # (0, 2). A dropped or scalarised bound fails the second entry.
            for q in qs
                @test BridgeStan.param_constrain(problem.model, q) ≈
                    [q[1], 2 * logistic(q[2])] atol=1e-12
            end
            # Only coordinate 2 contributes a log-Jacobian, so the density
            # differs from this hand computation by a constant alone.
            manual(q) = begin
                b = [q[1], 2 * logistic(q[2])]
                -sum(abs2, b) / 2 - (0.5 - sum(b))^2 / 2 +
                    log(2) + log(logistic(q[2])) + log(1 - logistic(q[2]))
            end
            offsets = [LogDensityProblems.logdensity(problem, q) - manual(q) for q in qs]
            @test maximum(offsets) - minimum(offsets) < 1e-10
        end
    end
end

@testitem "slic: a bound and an affine transform cannot share a declaration" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y, K = randn(20), 3
    # `StanBlocksError` wraps the cause, so match on the rendered text — the
    # same shape the other rejection items in this file use.
    reject(f) = try; f(); nothing; catch e; sprint(showerror, e) end

    # `real<lower=0, multiplier=s> x;` is a stanc SYNTAX error, so left to reach
    # the emitter it surfaced as an unattributed parse failure on generated
    # source the author never wrote. Both folding paths must reject it at trace
    # time — the bare-LHS one (`autotype`) and the typed-LHS one.
    bare = reject(() -> stan_code(@slic (; y) begin
        m ~ normal(0., 1.)
        s ~ normal(0., 1.; lower = 0., multiplier = m)
        y ~ normal(0., s); s
    end))
    @test bare !== nothing
    @test occursin("cannot combine a bound with an affine transform", bare)
    @test occursin("`lower=`", bare)
    @test occursin("`multiplier=`", bare)

    typed = reject(() -> stan_code(@slic (; y, K) begin
        m ~ normal(0., 1.)
        s::vector[K] ~ normal(0., 1.; lower = 0., multiplier = m)
        y ~ normal(0., sum(s)); s
    end))
    @test typed !== nothing
    @test occursin("cannot combine a bound with an affine transform", typed)
    @test occursin("on `s`", typed)   # typed path names the parameter

    upoff = reject(() -> stan_code(@slic (; y) begin
        m ~ normal(0., 1.)
        s ~ normal(0., 1.; upper = 1., offset = m)
        y ~ normal(0., s); s
    end))
    @test upoff !== nothing
    @test occursin("`upper=`", upoff)
    @test occursin("`offset=`", upoff)

    # A DISTRIBUTION-implied bound collides just as really, but blaming the
    # author for a `lower=` they never wrote is the confusing half.
    impl = reject(() -> stan_code(@slic (; y) begin
        m ~ normal(0., 1.)
        s ~ exponential(1.; multiplier = m)
        y ~ normal(0., s); s
    end))
    @test impl !== nothing
    @test occursin("implied by the distribution", impl)

    # Controls: each family alone is legal, and both must still compile.
    bound_only = @slic (; y) begin
        s ~ normal(0., 1.; lower = 0., upper = 1.); y ~ normal(0., s); s
    end
    @test occursin("lower=0.0", stan_block(stan_code(bound_only), "parameters"))
    @test stanc_compiles(bound_only)

    affine_only = @slic (; y) begin
        m ~ normal(0., 1.)
        t ~ normal(0., 1.; lower = 0.)
        s ~ normal(m, t; offset = m, multiplier = t)
        y ~ normal(s, 1.); s
    end
    affine_params = stan_block(stan_code(affine_only), "parameters")
    @test occursin("offset=m", affine_params)
    @test occursin("multiplier=t", affine_params)
    @test !occursin("lower=0.0>[", affine_params)   # `s` itself stays unbounded
    @test stanc_compiles(affine_only)
end

@testitem "slic: parameter constraints reject transformed-parameter dependencies" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y = randn(20)
    reject(f) = try; f(); nothing; catch e; sprint(showerror, e) end

    # Both declarations are `:parameter`-qualified while tracing, but `shifted`
    # is emitted in transformed parameters and therefore is not in scope from a
    # parameter declaration. Exercise one bound and one affine constraint so
    # the rule covers the full declaration-constraint family independently of
    # the bound+affine combination check above.
    bound = reject(() -> stan_code(@slic (; y) begin
        a ~ normal(0., 1.)
        shifted = exp(a)
        b ~ normal(0., 1.; lower = shifted)
        y ~ normal(b, 1.); b
    end))
    @test bound !== nothing
    @test occursin("Parameter `b`", bound)
    @test occursin("`lower=shifted`", bound)
    @test occursin("depends on `shifted`", bound)
    @test occursin("transformed-parameter value", bound)

    affine = reject(() -> stan_code(@slic (; y) begin
        a ~ normal(0., 1.)
        shifted = exp(a)
        b ~ normal(0., 1.; multiplier = shifted)
        y ~ normal(b, 1.); b
    end))
    @test affine !== nothing
    @test occursin("`multiplier=shifted`", affine)

    # Positive controls: direct data, transformed data, and an earlier sampled
    # parameter are all available when Stan declares a later parameter.
    earlier_parameter = @slic (; y) begin
        a ~ normal(0., 1.; lower = 0.)
        b ~ normal(0., 1.; lower = a)
        y ~ normal(a + b, 1.); b
    end
    earlier_params = stan_block(stan_code(earlier_parameter), "parameters")
    @test occursin("real<lower=a> b;", earlier_params)
    @test stanc_compiles(earlier_parameter)

    transformed_data = @slic (; y) begin
        lo = y[1]
        b ~ normal(0., 1.; lower = lo)
        y ~ normal(b, 1.); b
    end
    @test occursin("real<lower=lo> b;", stan_block(stan_code(transformed_data), "parameters"))
    @test stanc_compiles(transformed_data)
end

@testitem "slic: parameter constraint dependencies stay in the inferred density closure" tags=[:slic, :regression, :stanc, :bridgestan, :logdensity] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    y = [0.1, 0.5]
    fitted = @slic (; y) begin
        location ~ normal(0, 1)
        bounded ~ normal(0.2, 0.7; lower = location, upper = location + 2)
        y ~ normal(bounded, 0.8)
    end
    code = stan_code(fitted)
    parameters = stan_block(code, "parameters")
    model_block = stan_block(code, "model")
    generated_quantities = stan_block(code, "generated quantities")

    # `location` is used only by `bounded`'s declaration constraints. Those
    # constraints define the unconstrained transform, so both variables must
    # remain sampled parameters even though no artificial likelihood argument
    # mentions `location`.
    location_decl = findfirst("real location;", parameters)
    bounded_decl = findfirst("real<lower=location, upper=(location + 2)> bounded;", parameters)
    @test location_decl !== nothing
    @test bounded_decl !== nothing
    @test first(location_decl) < first(bounded_decl)
    @test occursin("location ~ normal(0, 1);", model_block)
    # The bounds move with `location`, so `bounded`'s prior is the truncated
    # density, normaliser included (decision 2026-10-20T14-59-36-177-0w4wyro).
    @test occursin("bounded ~ conditioning_normal(location, (location + 2), 0.2, 0.7);", model_block)
    @test !occursin("location = normal_rng", generated_quantities)
    @test stanc_compiles(fitted)

    problem = instantiate(stan_model(fitted))
    @test LogDensityProblems.dimension(problem) == 2
    @test BridgeStan.param_names(problem.model) == ["location", "bounded"]
    Phi(z) = StanBlocks.SpecialFunctions.erfc(-z / sqrt(2)) / 2
    expected_logdensity(unconstrained) = begin
        location = unconstrained[1]
        unit = inv(1 + exp(-unconstrained[2]))
        bounded = location + 2unit
        log_jacobian = log(2unit * (1 - unit))
        log_normaliser = log(Phi((location + 2 - 0.2) / 0.7) - Phi((location - 0.2) / 0.7))
        _stan_normal(location, 0, 1) +
            _stan_normal(bounded, 0.2, 0.7) - log_normaliser +
            sum(_stan_normal.(y, bounded, 0.8)) + log_jacobian
    end
    reference = [0.0, 0.0]
    reference_density = LogDensityProblems.logdensity(problem, reference)
    reference_expected = expected_logdensity(reference)
    for unconstrained in ([-0.4, 0.3], [0.7, -0.8])
        # Stan's sampling statements may drop a fixed normalizing constant.
        # Density differences retain every parameter-dependent prior,
        # likelihood, transform, and moving-bound Jacobian contribution.
        @test LogDensityProblems.logdensity(problem, unconstrained) - reference_density ≈
            expected_logdensity(unconstrained) - reference_expected atol=1e-6
    end

    # With no likelihood, the same dependency chain remains prior-only. Source
    # order must put `location` before the bounded RNG, and every draw must obey
    # the dynamic interval without introducing sampler dimensions.
    prior_only = @slic begin
        location ~ normal(0, 1)
        bounded ~ normal(0.2, 0.7; lower = location, upper = location + 2)
    end
    prior_code = stan_code(prior_only)
    prior_parameters = stan_block(prior_code, "parameters")
    @test !occursin("location", prior_parameters)
    @test !occursin("bounded", prior_parameters)
    prior_gq = stan_block(prior_code, "generated quantities")
    location_draw = findfirst("real location = normal_rng(0, 1);", prior_gq)
    bounded_draw = findfirst(
        "real bounded = conditioning_normal_rng(location, (location + 2), 0.2, 0.7);",
        prior_gq,
    )
    @test location_draw !== nothing
    @test bounded_draw !== nothing
    @test first(location_draw) < first(bounded_draw)
    @test stanc_compiles(prior_only)

    prior_problem = instantiate(stan_model(prior_only))
    @test LogDensityProblems.dimension(prior_problem) == 0
    names = BridgeStan.param_names(prior_problem.model; include_tp=true, include_gq=true)
    @test names == ["location", "bounded"]
    rng = BridgeStan.StanRNG(prior_problem.model, 7301)
    draws = [
        BridgeStan.param_constrain(
            prior_problem.model, Float64[]; include_tp=true, include_gq=true, rng,
        ) for _ in 1:128
    ]
    @test all(draw -> draw[1] <= draw[2] <= draw[1] + 2, draws)
end

"""
Snag regression (skew-double-expo-e093bd49): the native Stan
`skew_double_exponential` family must complete the observation triad for a
vector observation: model density, predictive RNG, and pointwise log likelihood.
"""
@testitem "slic: skew-double-exponential supports the full observation triad" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    model = @slic (; y = [-1.0, 0.0, 1.0]) begin
        y ~ skew_double_exponential(0.0, 1.0, 0.25)
    end

    d = stan_descriptor(model; name = :skew_double_exponential)
    outs = Dict(output.name => output for output in d.outputs)
    @test outs[:y_gen].type == :vector
    @test outs[:y_gen].size == (:y_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_likelihood].type == :vector
    @test outs[:y_likelihood].size == (:y_n,)
    @test outs[:y_likelihood].generative == :pointwise_loglik

    code = stan_code(model)
    @test occursin("y ~ skew_double_exponential(0.0, 1.0, 0.25);", code)
    @test occursin(r"y_gen\s*=\s*skew_double_exponential_vector_rng\(", code)
    @test occursin(r"y_likelihood\s*=\s*skew_double_exponential_lpdfs\(y,", code)
    @test stanc_compiles(model)
end

"""
Snag regression (multi-normal-cho-25292199): the native Stan
`multi_normal_cholesky` family must complete the observation triad for one
vector observation. Grouped observations use the supported top-level ragged
shape and retain one joint likelihood scalar per group.
"""
@testitem "slic: multi-normal-cholesky supports density pointwise and predictive paths" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    single = @slic (; y = [0.1, -0.2], mu = [0.0, 0.0], L = [1.0 0.0; 0.2 0.9]) begin
        y ~ multi_normal_cholesky(mu, L)
    end

    d = stan_descriptor(single; name = :multi_normal_cholesky)
    outs = Dict(output.name => output for output in d.outputs)
    @test outs[:y_gen].type == :vector
    @test outs[:y_gen].size == (:mu_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_likelihood].type == :real
    @test outs[:y_likelihood].size == ()
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)

    code = stan_code(single)
    @test occursin("y ~ multi_normal_cholesky(mu, L);", code)
    @test occursin(r"y_gen\s*=\s*multi_normal_cholesky_vector_rng\(", code)
    @test occursin(r"y_likelihood\s*=\s*multi_normal_cholesky_lpdfs\(y,", code)
    @test stanc_compiles(single)

    grouped = @slic (;
        ys = [[0.1, -0.2], [0.3, 0.4]],
        mus = [[0.0, 0.0], [0.0, 0.0]],
        L = [1.0 0.0; 0.2 0.9],
    ) begin
        ys ~ multi_normal_cholesky(mus, L)
    end

    gd = stan_descriptor(grouped; name = :grouped_multi_normal_cholesky)
    gouts = Dict(output.name => output for output in gd.outputs)
    @test gouts[:ys_gen].type == :vector
    @test gouts[:ys_gen].segments == [2, 4]
    @test gouts[:ys_gen].generative == :draw
    @test gouts[:ys_likelihood].type == :vector
    @test occursin("num_elements_RaggedVector", string(gouts[:ys_likelihood].size[1]))
    @test gouts[:ys_likelihood].segments == [2, 4]
    @test gouts[:ys_likelihood].generative == :pointwise_loglik

    grouped_code = stan_code(grouped)
    grouped_gq = stan_block(grouped_code, "generated quantities")
    @test occursin(r"ys_likelihood\[g__rq_\d+\]\s*=\s*multi_normal_cholesky_lpdf\(", grouped_gq)
    @test occursin(r"ys_gen\[ragged_start\(", grouped_gq)
    @test stanc_compiles(grouped)
end

"""
Snag regression (missing-multi-no-54b27d39): the native Stan
`multi_normal_prec` family must complete the observation triad for one
vector observation. Before the fix the GQ likelihood twin had no tracetype
(`tracetype not defined for y_likelihood::anything =
multi_normal_prec_lpdfs(…)`); the reporter's one-line `_lpdfs` proposal alone
only moved the crash to the predictive twin (`y_gen … =
multi_normal_prec_rng(…)`), which Stan Math does not ship — the draw routes
through `multi_normal_rng(loc, inverse(prec))` instead. Grouped (ragged)
observations are a separate gap (same error class as the other newly
completed families) and are not covered here.
"""
@testitem "slic: multi-normal-prec supports density pointwise and predictive paths" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    single = @slic (; y = [0.1, -0.2], mu = [0.0, 0.0], Om = [1.0 0.0; 0.0 1.0]) begin
        y ~ multi_normal_prec(mu, Om)
    end

    d = stan_descriptor(single; name = :multi_normal_prec)
    outs = Dict(output.name => output for output in d.outputs)
    @test outs[:y_gen].type == :vector
    @test outs[:y_gen].size == (:mu_n,)
    @test outs[:y_gen].generative == :draw
    @test outs[:y_likelihood].type == :real
    @test outs[:y_likelihood].size == ()
    @test outs[:y_likelihood].generative == :pointwise_loglik
    @test stan_operation(d, :predict).outputs == (:y_gen,)
    @test stan_operation(d, :pointwise_loglik).outputs == (:y_likelihood,)

    code = stan_code(single)
    @test occursin("y ~ multi_normal_prec(mu, Om);", code)
    @test occursin(r"y_gen\s*=\s*multi_normal_prec_vector_rng\(", code)
    @test occursin(r"y_likelihood\s*=\s*multi_normal_prec_lpdfs\(y,", code)
    @test occursin("inverse(prec)", code)
    @test stanc_compiles(single)
end

"""
Snag regression (missing-multi-no-54b27d39): the remaining joint families
with Stan-native densities and draws complete the same observed-data triad
(model density, pointwise likelihood, predictive draw) as `multi_normal`,
`multi_normal_cholesky` and `dirichlet` already did. Each previously aborted
transpile with `tracetype not defined for <obs>_likelihood::anything =
<family>_lpdfs(…)`, then — once the `_lpdfs` twin existed — with the same
assertion on the `<obs>_gen` predictive twin.
"""
@testitem "slic: joint families complete the observed-data triad" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    @testset "multi_student_t" begin
        m = @slic (; y = [0.1, -0.2], mu = [0.0, 0.0], Sig = [1.0 0.0; 0.0 1.0], nu = 4.0) begin
            y ~ multi_student_t(nu, mu, Sig)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"y_likelihood\s*=\s*multi_student_t_lpdfs\(y,", code)
        @test occursin(r"y_gen\s*=\s*multi_student_t_vector_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "multi_student_t_cholesky" begin
        m = @slic (; y = [0.1, -0.2], mu = [0.0, 0.0], L = [1.0 0.0; 0.2 0.9], nu = 4.0) begin
            y ~ multi_student_t_cholesky(nu, mu, L)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"y_likelihood\s*=\s*multi_student_t_cholesky_lpdfs\(y,", code)
        @test occursin(r"y_gen\s*=\s*multi_student_t_cholesky_vector_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "wishart" begin
        m = @slic (; W = [1.0 0.0; 0.0 1.0], nu = 5.0, S = [1.0 0.0; 0.0 1.0]) begin
            W ~ wishart(nu, S)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"W_likelihood\s*=\s*wishart_lpdfs\(W,", code)
        @test occursin(r"W_gen\s*=\s*wishart_matrix_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "inv_wishart" begin
        m = @slic (; W = [1.0 0.0; 0.0 1.0], nu = 5.0, S = [1.0 0.0; 0.0 1.0]) begin
            W ~ inv_wishart(nu, S)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"W_likelihood\s*=\s*inv_wishart_lpdfs\(W,", code)
        @test occursin(r"W_gen\s*=\s*inv_wishart_matrix_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "wishart_cholesky" begin
        m = @slic (; Lw = [1.0 0.0; 0.2 0.9], nu = 5.0, Ls = [1.0 0.0; 0.2 0.9]) begin
            Lw ~ wishart_cholesky(nu, Ls)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"Lw_likelihood\s*=\s*wishart_cholesky_lpdfs\(Lw,", code)
        @test occursin(r"Lw_gen\s*=\s*wishart_cholesky_matrix_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "inv_wishart_cholesky" begin
        m = @slic (; Lw = [1.0 0.0; 0.2 0.9], nu = 5.0, Ls = [1.0 0.0; 0.2 0.9]) begin
            Lw ~ inv_wishart_cholesky(nu, Ls)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"Lw_likelihood\s*=\s*inv_wishart_cholesky_lpdfs\(Lw,", code)
        @test occursin(r"Lw_gen\s*=\s*inv_wishart_cholesky_matrix_rng\(", code)
        @test stanc_compiles(m)
    end

    @testset "lkj_corr" begin
        m = @slic (; C = [1.0 0.2; 0.2 1.0], eta = 2.0) begin
            C ~ lkj_corr(eta)
        end
        @test transpiles(m)
        code = stan_code(m)
        @test occursin(r"C_likelihood\s*=\s*lkj_corr_lpdfs\(C,", code)
        @test occursin(r"C_gen\s*=\s*lkj_corr_matrix_rng\(", code)
        @test stanc_compiles(m)
    end
end

"""
Snag regression (joint-mvn-choles-bac744cf): a grouped (ragged)
`multi_normal_cholesky` observation whose generated-quantities size token
renders past the 100-char line limit must still emit. The 1-dim `tokenof`
call-site form has no `Join` to break at, so before `10f2539` this crashed
with `MethodError: -(::Nothing, ::Int64)` — the exact failure a BRM
joint-response (`brm_joint_...`) model hit at StanBlocks pin `9a958f9`, where
the long `ragged_end(...) - ragged_start(...) + 1` size expression is the
token. The long names here stand in for that lowering; the crash fix itself
is covered at the unit level by
`slic: autoprint emits a Join-less long line unbroken`.
"""
@testitem "slic: grouped multi_normal_cholesky emits a long-token GQ draw" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    long_grouped = @slic (;
        brm_joint_concentration__response_observed = [[0.1, -0.2], [0.3, 0.4]],
        brm_joint_concentration__response_means = [[0.0, 0.0], [0.0, 0.0]],
        L_res = [1.0 0.0; 0.2 0.9],
    ) begin
        brm_joint_concentration__response_observed ~ multi_normal_cholesky(
            brm_joint_concentration__response_means, L_res)
    end

    long_code = stan_code(long_grouped)
    long_gq = stan_block(long_code, "generated quantities")
    @test occursin(r"multi_normal_cholesky_vector_rng\(", long_gq)
    # The pin: the size-token line must actually exceed the wrap limit, or
    # this test no longer exercises the Join-less path it guards.
    @test any(
        line -> length(line) > 100 && occursin("ragged_end", line),
        split(long_gq, "\n"),
    )
    @test stanc_compiles(long_grouped)
end

"""
Snag regression (gp-exp-quad-mult-43b54b48): Stan's multidimensional
`gp_exp_quad_cov` consumes `array[] vector` locations and supports both
self/cross covariance with scalar or per-axis length scales. SLIC spells an
`array[N] vector[D]` as `vector[N,D]`. Stan's native per-axis scale is
`array[D] real`; a SLIC `vector[D]` goes through the explicit conversion UDF.
"""
@testitem "slic: multidimensional exponentiated-quadratic GP covariance signatures" tags=[:slic, :shapes, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    model = @slic (; N = 3, M = 2, D = 2, obs = 0.0) begin
        x1::vector[N,D] ~ multi_normal(
            rep_vector(0.0, D), diag_matrix(rep_vector(1.0, D)))
        x2::vector[M,D] ~ multi_normal(
            rep_vector(0.0, D), diag_matrix(rep_vector(1.0, D)))
        length_scale::vector[D] = rep_vector(0.75, D)
        length_scale_array = to_array_1d(length_scale)

        K_self_scalar = gp_exp_quad_cov(x1, 1.25, 0.5)
        K_self_array = gp_exp_quad_cov(x1, 1.25, length_scale_array)
        K_self_vector = gp_exp_quad_cov(x1, 1.25, length_scale)
        K_cross_scalar = gp_exp_quad_cov(x1, x2, 1.25, 0.5)
        K_cross_array = gp_exp_quad_cov(x1, x2, 1.25, length_scale_array)
        K_cross_vector = gp_exp_quad_cov(x1, x2, 1.25, length_scale)

        mu = K_self_scalar[1,1] + K_self_array[1,1] + K_self_vector[1,1] +
             K_cross_scalar[1,1] + K_cross_array[1,1] + K_cross_vector[1,1]
        obs ~ normal(mu, 1.0)
    end

    code = stan_code(model)
    params = stan_block(code, "parameters")
    @test occursin("array[N] vector[D] x1;", params)
    @test occursin("array[M] vector[D] x2;", params)
    for suffix in ("scalar", "array", "vector")
        @test occursin("matrix[N, N] K_self_$suffix = gp_exp_quad_cov(", code)
        @test occursin("matrix[N, M] K_cross_$suffix = gp_exp_quad_cov(", code)
    end
    @test occursin("to_array_1d(length_scale)", stan_block(code, "functions"))
    @test stanc_compiles(model)
end

"""
Regression for the three GLM families whose fused likelihood Stan ships but
whose RNG it does NOT. `stanc --dump-stan-math-signatures` (2.39.0) lists
exactly two `*_glm_rng` overloads, both `bernoulli_logit_glm_rng`; there is no
`normal_id_glm_rng`, `poisson_log_glm_rng` or `neg_binomial_2_log_glm_rng`.
A data-LHS `y ~ <family>_glm(...)` synthesizes a sized-token predictive draw,
so each family needs BOTH a token overload and a plain form that lowers to the
base family's RNG over `alpha + X * beta` — the `binomial_logit_rng` treatment.
Emitting a native call instead transpiles green and is rejected by stanc, so
this item gates on `stanc_compiles`, not `transpiles`.
"""
@testitem "slic: GLM families without a native rng lower their predictive draw" tags=[:slic, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    X = [1.0 0.5; 0.25 -1.0; -0.5 0.75; 2.0 0.1]
    y_real = [0.3, -1.2, 0.7, 1.9]
    y_int = [1, 0, 3, 2]
    alpha_vec = [0.1, -0.2, 0.3, 0.0]

    normal_model = @slic (; X = X, y = y_real) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        sigma ~ exponential(1.0; lower = 0.0)
        y ~ normal_id_glm(X, 0.0, beta_pop, sigma)
    end
    poisson_model = @slic (; X = X, y = y_int) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        y ~ poisson_log_glm(X, 0.0, beta_pop)
    end
    negbin_model = @slic (; X = X, y = y_int) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        phi ~ exponential(1.0; lower = 0.0)
        y ~ neg_binomial_2_log_glm(X, 0.0, beta_pop, phi)
    end
    # A vector intercept must dispatch to the non-`rep_vector` plain form.
    normal_vector_alpha = @slic (; X = X, y = y_real, a = alpha_vec) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        sigma ~ exponential(1.0; lower = 0.0)
        y ~ normal_id_glm(X, a, beta_pop, sigma)
    end

    for (family, base_rng, model) in (
        ("normal_id_glm", "normal_rng", normal_model),
        ("poisson_log_glm", "poisson_log_rng", poisson_model),
        ("neg_binomial_2_log_glm", "neg_binomial_2_log_rng", negbin_model),
        ("normal_id_glm", "normal_rng", normal_vector_alpha),
    )
        code = stan_code(model)
        functions = stan_block(code, "functions")
        # The token wrapper exists and delegates to the plain form...
        @test occursin("$(family)_rng(", functions)
        # ...whose body draws from the BASE family, never a native `*_glm_rng`.
        @test occursin("$(base_rng)(", functions)
        outputs = Dict(output.name => output for output in stan_descriptor(model).outputs)
        @test outputs[:y_gen].generative == :draw
        @test outputs[:y_gen].size == (:X_m,)
        @test outputs[:y_likelihood].generative == :pointwise_loglik
        # stanc is the real gate: a phantom native call transpiles but does not compile.
        @test stanc_compiles(model)
    end

    # Bernoulli is the one family Stan DOES ship an rng for; its token overload
    # must still bottom out in the native call, not a lowered composition.
    bernoulli_model = @slic (; X = X, y = [1, 0, 1, 0]) begin
        beta_pop ~ std_normal(; n = dims(X)[2])
        y ~ bernoulli_logit_glm(X, 0.0, beta_pop)
    end
    bernoulli_functions = stan_block(stan_code(bernoulli_model), "functions")
    @test occursin("return bernoulli_logit_glm_rng(X, rep_vector(alpha, m), beta);", bernoulli_functions)
    @test stanc_compiles(bernoulli_model)
end

"""
`inv_sqrt` is a native element-wise Stan Math function. Register it in both
the `@builtin_module` name manifest and the shared unary-math `@defsig` Union
so `@stanonly @deffun` bodies can call it. Regression for Helpful Stan
Functions' `variance_adjusted_sgt`, whose infinite-q branch calls
`inv_sqrt(real)`.
"""
@testitem "slic: native inv_sqrt builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    @deffun begin
        @stanonly variance_adjusted_sgt_scale(q::real)::real = inv_sqrt(q)
        @stanonly inv_sqrt_vec(x::vector[n])::vector[n] = inv_sqrt(x)
    end

    scalar_model = @slic (; y = 0.5) begin
        q ~ lognormal(0., 1.)
        adjusted = variance_adjusted_sgt_scale(q)
        y ~ normal(adjusted, 1.)
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("return inv_sqrt(q);", scalar_code)
    @test stanc_check(scalar_code; warn_pedantic=false).ok

    vector_model = @slic (; y = [0.5, 1.0, 1.5]) begin
        q ~ lognormal(0., 1.; n = 3)
        adjusted = inv_sqrt_vec(q)
        y ~ normal(adjusted, 1.)
    end
    vector_code = stan_code(vector_model)
    @test occursin("return inv_sqrt(x);", vector_code)
    @test stanc_check(vector_code; warn_pedantic=false).ok
end

"""
`lambert_w0` is a native Stan Math function (element-wise: real / vector /
row_vector / array / matrix). It must be registered on the builtin surface —
in the `@builtin_module` name manifest AND the shared unary-math `@defsig`
Union — so a Stan-only `@deffun` body may call it and lower to `lambert_w0(...)`.
Regression for the `quarto-migration` monster port, whose exact
Michaelis-Menten step (`exact_michaelis_menten_solution`) needs the closed-form
`lambert_w0` rather than a numerical ODE fallback.
"""
@testitem "slic: native lambert_w0 builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    # A `@defsig`-only native (no Julia method); the default Stan-only emission
    # therefore accepts each definition without an annotation. Three statements,
    # `exact_mm_step` cross-referencing the scalar `lambert_w0_exp` — the shape
    # the monster model uses.
    @deffun begin
        lambert_w0_exp(earg::real)::real = lambert_w0(exp(earg))
        exact_mm_step(K::real, earg::real)::real = K * lambert_w0_exp(earg)
        lambert_w0_vec(x::vector[n])::vector[n] = lambert_w0(x)
    end

    # Scalar: the closed-form Michaelis-Menten step.
    scalar_model = @slic (; y = 1.5) begin
        earg ~ normal(0., 1.)
        K ~ lognormal(0., 1.)
        mm = exact_mm_step(K, earg)
        y ~ normal(mm, 1.0)
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("lambert_w0(", scalar_code)
    @test occursin("return lambert_w0(exp(earg));", scalar_code)
    @test stanc_check(scalar_code; warn_pedantic=false).ok

    # Vectorized element-wise form.
    vector_model = @slic (; n = 3, yv = [1.0, 2.0, 3.0]) begin
        xv ~ normal(0., 1.; n = 3)
        wv = lambert_w0_vec(xv)
        yv ~ normal(wv, 1.0)
    end
    vector_code = stan_code(vector_model)
    @test occursin("lambert_w0(", vector_code)
    @test occursin("return lambert_w0(x);", vector_code)
    @test stanc_check(vector_code; warn_pedantic=false).ok
end

"""
`log_modified_bessel_first_kind(v, z)` is a native Stan Math function — the
log-space twin of `modified_bessel_first_kind`, but with a REAL order `v` and
vectorised over both arguments. It must be registered on the builtin surface —
in the `@builtin_module` name manifest AND a binary-elementwise `@defsig`
group — so a Stan-only `@deffun` body may call it and lower to
`log_modified_bessel_first_kind(...)`. Regression for BRM's periodic
Hilbert-space GP basis (`hsgp(x; cov=:periodic)`), whose spectral weights are
`exp(base + 0.5 * log_modified_bessel_first_kind(harmonic, 1/rho^2))` — the
log-space form so a small length scale cannot overflow `exp(1/rho^2)`. Before
registration the trace failed with
`Could not find log_modified_bessel_first_kind in model, builtin, … or Main!`
(snag `log-modified-bes-60f43dd8`).

Registered shapes: `(real, real) => real` — and because `types.int <:
types.real` that one row also admits every `(int, real)` / `(real, int)` /
`(int, int)` scalar mix; `(real, vector[n])` / `(vector[n], real)` /
`(vector[n], vector[n]) => vector[n]`; `(real, real[n])` / `(real[n], real)` /
`(real[n], real[n]) => real[n]`, so an `int[n]` harmonic array vectorises in
either slot — stanc lists `(array[] int, real) => array[] real` and accepts the
mixed `(array[] int, array[] real)` pair by int->real array promotion.
"""
@testitem "slic: native log_modified_bessel_first_kind builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    # `@defsig`-only natives (no Julia method): the default Stan-only emission
    # accepts each definition without an annotation.
    @deffun begin
        # BRM's exact periodic-HSGP shape: per-harmonic loop, int order.
        hsgp_periodic_weights(rho::real, harmonics::int[k], base::real)::vector[k] = begin
            a = 1.0 / (rho * rho)
            rv::vector[k]
            for b in 1:k
                rv[b] = exp(base + 0.5 * log_modified_bessel_first_kind(harmonics[b], a))
            end
            rv
        end
        # The loop-free spelling: (array[] int, real) => array[] real.
        hsgp_periodic_logw(rho::real, harmonics::int[k])::real[k] =
            log_modified_bessel_first_kind(harmonics, 1.0 / (rho * rho))
        # Real (non-integer) order — the shape `modified_bessel_first_kind(int, real)` cannot express.
        log_bessel_real_order(v::real, z::real)::real = log_modified_bessel_first_kind(v, z)
        log_bessel_vec(v::real, z::vector[n])::vector[n] = log_modified_bessel_first_kind(v, z)
        log_bessel_vec2(v::vector[n], z::vector[n])::vector[n] = log_modified_bessel_first_kind(v, z)
        # Mixed int-array order / real-array argument: the `(real[n], real[n])`
        # row admits it, and stanc compiles it by array promotion.
        log_bessel_mixed(v::int[n], z::vector[n])::real[n] =
            log_modified_bessel_first_kind(v, to_array_1d(z))
    end

    loop_model = @slic (; harmonics = [1, 2, 3], y = [0.1, -0.2, 0.3]) begin
        rho ~ lognormal(0.0, 1.0)
        w = hsgp_periodic_weights(rho, harmonics, 0.5)
        y ~ normal(w, 1.0)
    end
    loop_code = stan_code(loop_model)
    @test occursin("log_modified_bessel_first_kind(harmonics[b], a)", loop_code)
    @test stanc_check(loop_code; warn_pedantic=false).ok

    array_model = @slic (; harmonics = [1, 2, 3], y = [0.1, -0.2, 0.3]) begin
        rho ~ lognormal(0.0, 1.0)
        lw = hsgp_periodic_logw(rho, harmonics)
        y ~ normal(to_vector(lw), 1.0)
    end
    array_code = stan_code(array_model)
    @test occursin("return log_modified_bessel_first_kind(harmonics, (1.0 / (rho * rho)));", array_code)
    @test stanc_check(array_code; warn_pedantic=false).ok

    scalar_model = @slic (; y = 0.4) begin
        z ~ lognormal(0.0, 1.0)
        v = log_bessel_real_order(0.5, z)
        y ~ normal(v, 1.0)
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("return log_modified_bessel_first_kind(v, z);", scalar_code)
    @test stanc_check(scalar_code; warn_pedantic=false).ok

    vector_model = @slic (; y = [0.1, -0.2, 0.3], n = 3) begin
        zv ~ lognormal(0.0, 1.0; n = 3)
        v1 = log_bessel_vec(0.5, zv)
        v2 = log_bessel_vec2(zv, zv)
        y ~ normal(v1 + v2, 1.0)
    end
    vector_code = stan_code(vector_model)
    @test count("return log_modified_bessel_first_kind(v, z);", vector_code) == 2
    @test stanc_check(vector_code; warn_pedantic=false).ok

    mixed_model = @slic (; hs = [1, 2], zs = [0.5, 1.5], y = 0.4) begin
        s ~ lognormal(0.0, 1.0)
        v = log_bessel_mixed(hs, zs)
        y ~ normal(s + sum(v), 1.0)
    end
    mixed_code = stan_code(mixed_model)
    @test occursin("return log_modified_bessel_first_kind(v, to_array_1d(z));", mixed_code)
    @test stanc_check(mixed_code; warn_pedantic=false).ok
end

"""
`not_a_number()` is a zero-argument native Stan function. It must be registered
in both the builtin name manifest and the native signature block so a
`@stanonly @deffun` body can resolve and emit the call.
"""
@testitem "slic: native not_a_number builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    @deffun begin
        @stanonly not_a_number_probe(x::real)::real = if is_inf(x)
            not_a_number()
        else
            x
        end
    end

    model = @slic (; y = 0.0) begin
        theta ~ normal(0.0, 1.0)
        y ~ normal(not_a_number_probe(theta), 1.0)
    end
    code = stan_code(model)
    @test occursin("return not_a_number();", code)
    @test stanc_check(code; warn_pedantic=false).ok
end

"""
Stan overloads `log2`: `log2(x)` is the ordinary unary logarithm, while
zero-argument `log2()` is the real constant `log(2)`. The shared unary-math
signature covers only the former, so the latter needs its own native signature.
Regression for Helpful Stan Functions' student-t log-CDF/log-CCDF helpers.
"""
@testitem "slic: native zero-argument log2 builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    @deffun begin
        @stanonly student_t_tail_probe(lval::real)::real = lval - log2()
        @stanonly unary_log2_probe(x::real)::real = log2(x)
    end

    model = @slic (; y = 0.0) begin
        theta ~ lognormal(0.0, 1.0)
        y ~ normal(student_t_tail_probe(theta) + unary_log2_probe(theta), 1.0)
    end
    code = stan_code(model)
    @test occursin("return (lval - log2());", code)
    @test occursin("return log2(x);", code)
    @test stanc_check(code; warn_pedantic=false).ok
end

"""
Statement `if`/`elseif`/`else` chains in a Stan-only `@deffun` must render as
Stan's ordinary `else if` syntax.  The equivalent nested-`if` workaround stays
valid, but should retain its visibly nested block structure.  The chain must
also render when it sits INSIDE a `for` loop with compound-assign branches under
`@lhs @lpxf` (BRM's `brm_ranef_sd_lpdf` shape) — that path never reaches the
tail-position `ensure_xreturn` normalisation the `return`-branch probes exercise.
"""
@testitem "slic: Stan-only @deffun elseif chains render and compile" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports] begin
    @deffun begin
        @stanonly hsf_elseif_probe(x::real, df::real)::real = begin
            if is_inf(x)
                return x
            elseif is_inf(df)
                return df
            else
                return x + df
            end
        end

        @stanonly hsf_nested_if_probe(x::real, df::real)::real = begin
            if is_inf(x)
                return x
            else
                if is_inf(df)
                    return df
                else
                    return x + df
                end
            end
        end

        # Snag `deffun-elseif-em-7310340a`: the chain nested inside a `for` loop,
        # `+=` branches, implicit tail return, `@lhs @lpxf` — verbatim the shape
        # of BRM's `brm_ranef_sd_lpdf` (sbimpl.jl), which a joint downstream spec
        # emits for any shared-`|ID|` `sd(...)`.
        @lhs @lpxf elseif_loop_sd_lpdf(tau::vector[n], family::vector[n],
                                        rate::vector[n])::real = begin
            rv = 0.
            for i in 1:n
                if family[i] == 0
                    rv += std_normal_lpdf(tau[i])::real
                elseif family[i] == 1
                    rv += exponential_lpdf(tau[i], rate[i])::real
                else
                    rv += normal_lpdf(tau[i], 0., rate[i])::real
                end
            end
            rv
        end
    end

    elseif_model = @slic (; y = 0.0) begin
        x ~ normal(0.0, 1.0)
        df ~ lognormal(0.0, 1.0)
        y ~ normal(hsf_elseif_probe(x, df), 1.0)
    end
    nested_if_model = @slic (; y = 0.0) begin
        x ~ normal(0.0, 1.0)
        df ~ lognormal(0.0, 1.0)
        y ~ normal(hsf_nested_if_probe(x, df), 1.0)
    end

    elseif_loop_model = @slic (; sd_family = [0.0, 1.0, 2.0], sd_rate = [1.0, 2.0, 3.0], n_terms = 3, y = 0.0) begin
        tau ~ elseif_loop_sd(sd_family, sd_rate; n=n_terms, lower=0.)
        y ~ normal(sum(tau), 1.0)
    end

    elseif_code = stan_code(elseif_model)
    nested_if_code = stan_code(nested_if_model)
    elseif_loop_code = stan_code(elseif_loop_model)
    @test occursin(" else if(", elseif_code)
    @test !occursin(" else if(", nested_if_code)
    @test occursin(" else if(", elseif_loop_code)
    @test stanc_check(elseif_code; warn_pedantic=false).ok
    @test stanc_check(nested_if_code; warn_pedantic=false).ok
    @test stanc_check(elseif_loop_code; warn_pedantic=false).ok
end

"""
Julia parses an `elseif` condition as a block holding it. A condition that is a
bare name or literal, such as a Bool local bound before the chain, is no
statement, and tracing the block dropped it: `stan_code` failed with "expected
one expression in an elseif condition, got 0" (snag `deffun-elseif-co-7d5c37fa`).
A condition that calls an `@inline` helper failed the same way ("got 2"): the
helper's body landed in the condition. It now runs in the `else` branch, before
an ordinary `if`, so it runs only once the earlier conditions failed, as in
Julia; an `if` condition's still runs before the `if`.
"""
@testitem "slic: @deffun elseif conditions may be a bare name, a literal or an inlined call" tags=[:slic, :deffun, :regression, :stanc] setup=[StanBlocksImports] begin
    @deffun @inline cond_sq(a::real)::real = begin
        t = 2 * a
        t * t
    end
    @deffun begin
        cond_local(x::real, a::real, b::real)::real = begin
            flag = (a > 1) && (b > 2)
            if x <= 1
                return x
            elseif flag
                return a
            else
                return b
            end
        end
        cond_local_stmt(x::real, a::real, b::real)::real = begin
            flag = (a > 1) && (b > 2)
            r = 0.0
            if x <= 1
                r = x
            elseif flag
                r = a
            else
                r = b
            end
            r
        end
        cond_arg(x::real, k::int)::real = begin
            if x <= 1
                return x
            elseif k
                return 2 * x
            else
                return 3 * x
            end
        end
        cond_literal(x::real)::real = begin
            if x <= 1
                return x
            elseif true
                return 2 * x
            else
                return 3 * x
            end
        end
        cond_call(x::real, a::real)::real = begin
            if x <= 1
                return x
            elseif cond_sq(a) > 1
                return a
            elseif a < -1
                return 2 * a
            else
                return 3 * a
            end
        end
    end
    model = @slic (; y = 0.0, k = 1) begin
        x ~ normal(0.0, 1.0)
        a ~ normal(0.0, 1.0)
        b ~ normal(0.0, 1.0)
        y ~ normal(cond_local(x, a, b) + cond_local_stmt(x, a, b) + cond_arg(x, k) +
            cond_literal(x) + cond_call(x, a), 1.0)
    end
    code = stan_code(model)
    fn(name) = match(Regex("(?s)real $name\\(.*?\\n\\}"), code).match
    @test occursin("} else if(flag) {\n        return a;", fn("cond_local"))
    @test occursin("} else if(flag) {\n        r = a;", fn("cond_local_stmt"))
    @test occursin("} else if(k) {", fn("cond_arg"))
    @test occursin("} else if(1) {", fn("cond_literal"))
    # The inlined helper's binding opens the `else` branch, then the rest of the
    # chain continues inside it.
    call = fn("cond_call")
    @test occursin(r"\} else \{\n        real t__il_\d+ = \(2 \* a\);\n        if\(\(\(t__il_\d+ \* t__il_\d+\) > 1\)\) \{", call)
    @test occursin("} else if((a < -1)) {", call)
    @test count("if(", call) == 3
    @test stanc_check(code; warn_pedantic=false).ok
end

"""
A nested `if` DIRECTLY in the else slot (no wrapping block, no `:elseif`
node) — the shape programmatic generators emit for K-way dispatch chains —
must render as Stan's ordinary `else if` chain. Surface syntax cannot spell
this shape, so the chain is built as `Expr(:if, ...)` and eval'd through
`@deffun`, exactly like BRM's `_sb_mixture_family` RNG dispatch, whose K>=3
mixtures failed in `_else_branch` (snag `k-5-mixturemodel-6105de92`).
Pure branch bodies keep the probe stanc-clean; the nesting shape is the
verbatim generator shape.
"""
@testitem "slic: programmatic nested-if dispatch chain renders as else-if" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports] begin
    comp(k) = Expr(:call, :exp, Symbol(:c, k))
    then(k) = Expr(:block, comp(k))
    branch = foldr(1:4, init=then(5)) do k, acc
        Expr(:if, Expr(:call, :(==), :k, k), then(k), acc)
    end
    formals = Any[Expr(:(::), :k, :int),
        (Expr(:(::), Symbol(:c, k), :real) for k in 1:5)...]
    sig = Expr(:(::), Expr(:call, :mix_chain5_probe, formals...), :real)
    defs = Expr(:block, Expr(:(=), sig, Expr(:block, branch)))
    Core.eval(@__MODULE__,
        Expr(:macrocall, Symbol("@deffun"), LineNumberNode(1), defs))
    model = @slic (; y = 0.0) begin
        c1 ~ normal(0.0, 1.0)
        c2 ~ normal(0.0, 1.0)
        c3 ~ normal(0.0, 1.0)
        c4 ~ normal(0.0, 1.0)
        c5 ~ normal(0.0, 1.0)
        y ~ normal(mix_chain5_probe(3, c1, c2, c3, c4, c5), 1.0)
    end
    code = stan_code(model)
    @test count(" else if(", code) == 3
    @test stanc_check(code; warn_pedantic=false).ok
end

@testitem "slic: prior-only program lowers plates, fills and bounded priors to generated quantities" tags=[:slic, :plate, :ragged, :stanc, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    # Snag prior-predictive-7e463983 (reported from a downstream prior-only
    # program). With NO likelihood, every parameter must be an `_rng` draw in
    # generated quantities, in dependency order, followed by the transforms —
    # `parameters {}` and `model {}` empty, so the program runs as `fixed_param`.
    # Before the fix a prior-only compiler-injected slice fill (a plate's return
    # fill / cell-local `=`, an inlined helper's `out[i] = …`) recursed into its
    # RHS in `backward!` and pinned every source as a parameter: nearly every
    # parameter of that program stayed sampled behind a transformed parameters
    # block.
    empty_block(code, name) = strip(stan_block(code, name)) == "{\n}"

    # (a) The reporter's shape: correlated random-effect block, population
    #     coefficients, a transformed-parameter chain, and a RAGGED plate with a
    #     cell-local `=` plus a return fill. No likelihood ⇒ everything is GQ.
    xs = [[0.1, 0.2, 0.3], [0.4, 0.5]]
    prior_shape = @slic (; xs, subject_idx = [1, 2], n_subject = 2, X = [1.0 0.5; 1.0 -0.5]) begin
        L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(2.0)
        tau::vector[2] ~ exponential(1.5)
        z_flat ~ std_normal(; n = 2 * n_subject)
        z = reshape(z_flat, 2, n_subject)
        b = (diag_pre_multiply(tau, L) * z)'
        beta_pop::vector[2] ~ normal([0.0, 0.0], [1.0, 0.5])
        pop = X * beta_pop
        r = b[subject_idx, 1]
        k = exp(pop + r)
        rho ~ uniform(0.4, 2.0)
        sigma ~ exponential(1.0)
        pred ~ plate(xs, k; outer = (n_subject,)) do xi, ki
            conc = ki * xi * rho
            conc
        end
    end
    @test transpiles(prior_shape)
    @test stanc_compiles(prior_shape)
    let code = stan_code(prior_shape)
        @test empty_block(code, "parameters")
        @test empty_block(code, "transformed parameters")
        @test empty_block(code, "model")
        gq = stan_block(code, "generated quantities")
        # every prior is an rng draw, in source (= dependency) order …
        @test occursin("matrix[2, 2] L = lkj_corr_cholesky_cholesky_factor_corr_rng(2, 2.0);", gq)
        @test occursin("vector[2] tau = exponential_vector_rng(2, 1.5);", gq)
        @test occursin("real rho = uniform_rng(0.4, 2.0);", gq)
        @test occursin("real sigma = exponential_rng(1.0);", gq)
        # … the transforms follow them …
        @test findfirst("matrix[n_subject, 2] b = ", gq) > findfirst("vector[2] tau = ", gq)
        @test occursin("vector[X_m] k = exp(", gq)
        # … and the ragged plate's carrier + loop are in GQ too.
        @test occursin(r"vector\[sum\(pred__pl_len\)\] pred;", gq)
        @test occursin(r"for\(plate_i__pl_\d+ in 1:n_subject\)", gq)
    end
    d = stan_descriptor(prior_shape; name = :prior_shape)
    @test [op.name for op in d.operations] == [:transpile, :instantiate]
    @test all(o.kind == :generated_quantity for o in d.outputs)

    # (b) Control: a likelihood on the plate result keeps the whole chain sampled.
    ys = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    fit_shape = Base.merge(prior_shape, quote
        ys ~ normal(pred, sigma)
    end)(; ys)
    @test stanc_compiles(fit_shape)
    let code = stan_code(fit_shape)
        params = stan_block(code, "parameters")
        for decl in ("cholesky_factor_corr[2] L;", "vector<lower=0.0>[2] tau;", "vector[2] beta_pop;",
                     "real<lower=0.4, upper=2.0> rho;", "real<lower=0.0> sigma;")
            @test occursin(decl, params)
        end
        @test occursin(r"vector\[sum\(pred__pl_len\)\] pred;", stan_block(code, "transformed parameters"))
        @test occursin("~ normal(", stan_block(code, "model"))
    end
    @test :fit in [op.name for op in stan_descriptor(fit_shape; name = :fit_shape).operations]

    # (c) An inlined mutating helper's `out[i] = …` fill is the same shape as a
    #     plate fill: prior-only ⇒ the fill AND its source `u` land in GQ.
    @deffun @inline pp_sq_fill!(x::vector[n])::vector[n] = begin
        out::vector[n]
        for i in 1:n
            out[i] = x[i] * x[i]
        end
        return out
    end
    inline_prior = @slic (;) begin
        u ~ normal(0.0, 1.0; n = 4)
        v = pp_sq_fill!(u)
        s ~ exponential(1.0)
        t = v * s
    end
    @test stanc_compiles(inline_prior)
    let code = stan_code(inline_prior)
        @test empty_block(code, "parameters") && empty_block(code, "transformed parameters")
        gq = stan_block(code, "generated quantities")
        @test occursin("vector[4] u = normal_vector_rng(4, 0.0, 1.0);", gq)
        @test occursin(r"out__il_\d+\[i__il_\d+\] = \(u\[i__il_\d+\] \* u\[i__il_\d+\]\);", gq)
    end

    # (d) Mixed: a plate feeding a likelihood stays sampled while a DEAD chain
    #     beside it (`u` → inlined fill → `dead_fill`) lowers to GQ — the loop
    #     grouping keeps each statement in its own block.
    mixed = @slic (; obs = [0.1, -0.2, 0.3, 0.0]) begin
        tau ~ normal(0.0, 1.0; lower = 0.0)
        z ~ plate(; outer = (4,)) do i
            w ~ normal(0.0, tau)
            w
        end
        obs ~ normal(z, 1.0)
        u ~ normal(0.0, 1.0; n = 4)
        dead_fill = pp_sq_fill!(u)
    end
    @test stanc_compiles(mixed)
    let code = stan_code(mixed)
        params = stan_block(code, "parameters")
        @test occursin("real<lower=0.0> tau;", params) && occursin("vector[4] z_w;", params)
        @test !occursin("vector[4] u;", params)
        @test occursin(r"z\[plate_i\w*\] = z_w\[plate_i", stan_block(code, "transformed parameters"))
        gq = stan_block(code, "generated quantities")
        @test occursin("vector[4] u = normal_vector_rng(4, 0.0, 1.0);", gq)
        @test occursin(r"vector\[n__il_\d+\] dead_fill = out__il_\d+;", gq)
    end

    # (e) A sampled symbol's USER bound is a truncation of its prior. A re-draw
    #     must come from the truncated law — `normal_rng(0, 1)` for a `<lower=0>`
    #     half-normal is negative half the time. Scalar, typed-LHS vector, sized
    #     kwarg vector, two-sided, a non-implied bound on a bounded family, and a
    #     plate cell prior all route through the `truncated` rejection sampler;
    #     a family-implied bound (`exponential` ⇒ `lower=0`) is NOT re-truncated.
    bounded = @slic (; n_cell = 3) begin
        tau ~ normal(0.0, 1.0; lower = 0.0)
        v::vector[2] ~ normal(0.0, 1.0; lower = 0.0)
        w ~ normal(0.0, 1.0; lower = -1.0, upper = 1.0, n = 2)
        ex ~ exponential(1.0; lower = 0.5)
        plain ~ exponential(2.0)
        restated ~ exponential(2.0; lower = 0.0)
        q ~ plate(; outer = (n_cell,)) do i
            t ~ normal(0.0, tau; lower = 0.0)
            t
        end
        s = v[1] + w[2] + tau + ex
    end
    @test stanc_compiles(bounded)
    let gq = stan_block(stan_code(bounded), "generated quantities")
        @test occursin("real tau = lower_conditioning_normal_rng(0.0, 0.0, 1.0);", gq)
        @test occursin("vector[2] v = lower_conditioning_vector_normal_rng(2, 0.0, 0.0, 1.0);", gq)
        @test occursin("vector[2] w = conditioning_vector_normal_rng(2, -1.0, 1.0, 0.0, 1.0);", gq)
        @test occursin("real ex = lower_conditioning_exponential_rng(0.5, 1.0);", gq)
        @test occursin("real plain = exponential_rng(2.0);", gq)
        @test occursin("real restated = exponential_rng(2.0);", gq)
        @test occursin(r"q_t\[plate_i\w*\] = lower_conditioning_normal_rng\(0\.0, 0\.0, tau\);", gq)
    end

    # (f) The same holds for a cv-flipped re-draw: `backward!` rebuilds the
    #     sampling rhs, and the bound used to be lost with its kwargs.
    cv_base = @slic (; subject = [1, 1, 2, 2, 3], y = [0.1, 0.2, -0.1, 0.0, 0.3]) begin
        mu ~ std_normal()
        J = maximum(subject)
        alpha ~ normal(mu, 1.0; n = J, lower = -2.0)
        y ~ normal(alpha[subject], 1.0)
    end
    cv_bounded = cv_base(; subject = StanBlocks.stan.maybecv(:subject, [1, 1, 2, 2, 3]))
    @test stanc_compiles(cv_bounded)
    let code = stan_code(cv_bounded)
        @test occursin("real mu;", stan_block(code, "parameters"))
        @test occursin("vector[J] alpha = lower_conditioning_vector_normal_rng(J, -2.0, mu, 1.0);",
            stan_block(code, "generated quantities"))
    end

    # (g) `std_normal` is the one zero-argument family; inside a HOF rng body its
    #     `predictive(family)` call is the token-returning selector form, so the
    #     documented `tau ~ std_normal(; lower = 0.)` prior predictive used to die
    #     in `sig_expr`. The rng call spells it as `normal(0, 1)`; the density
    #     side (a fitted `truncated(std_normal; lower=…)`) is untouched.
    radon_pp = @slic (; subject = [1, 1, 2, 2, 3]) begin
        mu    ~ std_normal()
        tau   ~ std_normal(; lower = 0.)
        J     = maximum(subject)
        alpha ~ normal(mu, tau; n = J)
        sigma ~ std_normal(; lower = 0.)
        y     ~ normal(alpha[subject], sigma)
    end
    @test stanc_compiles(radon_pp)
    let gq = stan_block(stan_code(radon_pp), "generated quantities")
        @test occursin("real mu = std_normal_rng();", gq)
        @test occursin("real tau = lower_conditioning_normal_rng(0.0, 0.0, 1.0);", gq)
        @test occursin("real sigma = lower_conditioning_normal_rng(0.0, 0.0, 1.0);", gq)
        # `y ~ normal(alpha[subject], sigma)` is an untyped fresh cell whose
        # elementwise family broadcasts over the vector `alpha[subject]`, so its
        # sampled shape is `vector[subject_n]` — the SAME type `y` carries as a
        # data outcome in the posterior spelling (case f), now that the fresh-`~`
        # autotype infers the broadcast shape (snag plate-untyped-ve-819ecfff).
        # Previously it was mis-typed scalar and emitted `array[subject_n] real`,
        # valid here only because nothing consumes `y`; the vector spelling is the
        # consistent one and draws identically.
        @test occursin("vector[subject_n] y = normal_vector_rng(subject_n, alpha[subject], sigma);", gq)
    end
    fitted_trunc = @slic (; y = [0.1, 0.2]) begin
        tau ~ truncated(std_normal; lower = 0.0)
        y ~ normal(0.0, tau)
    end
    @test stanc_compiles(fitted_trunc)
    @test occursin("real lower_conditioning_std_normal_lpdf(", stan_code(fitted_trunc))

    # (h) A custom family without an `_rng` for the re-drawn shape fails at
    #     trace time with the family, the reason and the signature to add —
    #     not as an internal `tracetype not defined` assertion at emission.
    @deffun begin
        @lhs @lpxf pp_halfnorm_sd_lpdf(x::vector[n], rate::real)::real = normal_lpdf(x, 0.0, rate)
    end
    no_rng = @slic (; n_sub = 2) begin
        tau::vector[2] ~ pp_halfnorm_sd(1.5)
        zz ~ plate(; outer = (n_sub,)) do i
            w ~ normal(0.0, tau[1])
            w
        end
    end
    err = try; stan_code(no_rng); nothing; catch e; sprint(showerror, e); end
    @test err !== nothing
    @test occursin("`tau ~ pp_halfnorm_sd(…)` is re-drawn in generated quantities", err)
    @test occursin("@deffun pp_halfnorm_sd_rng(vector[n], <the family's args…>)::vector[n]", err)

    # (i) An IMPROPER `flat()` prior has nothing to draw from: a likelihood-free
    #     program cannot simulate it, and it says so (it used to die as an
    #     internal `tracetype not defined … flat_rng` assertion at emission).
    flat_prior = @slic (;) begin
        p::vector[2] ~ flat(; lower = 0.0)
        q = p * 2.0
    end
    err = try; stan_code(flat_prior); nothing; catch e; sprint(showerror, e); end
    @test err !== nothing
    @test occursin("`p ~ flat(…)` is an improper prior", err)
    @test occursin("nothing to draw from", err)
end

"""
Snag ordered-prior-re-c3734f49 (reported from a downstream model that kept a
hand-written ordered family only for its sorting `_rng`). `c::ordered[k] ~ f(θ)`
has the density ∏ f(c_i | θ) on the ordered region. When that product is
exchangeable — a native elementwise family whose every argument is a scalar —
its normaliser is 1/k! for every θ, so `c` is distributed exactly as k sorted
iid draws. A prior-only, cv-held-out or draw-reading program now re-draws it
that way in generated quantities; before, a prior-only one stayed a sampled
parameter and a cv-held-out one re-drew as an UNSORTED `vector`.
"""
@testitem "slic: an exchangeable ordered prior re-draws as the sorted iid draw" tags=[:slic, :plate, :stanc, :descriptor, :bridgestan, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    empty_block(code, name) = strip(stan_block(code, name)) == "{\n}"
    redraw_error(m) = try; stan_code(m); nothing; catch e; sprint(showerror, e); end

    # (a) Hierarchical scalar location/scale: a fixed_param prior program.
    hier = @slic begin
        loc ~ normal(0, 1)
        scale ~ exponential(1)
        c::ordered[3] ~ normal(loc, scale)
    end
    @test stanc_compiles(hier)
    let code = stan_code(hier)
        @test empty_block(code, "parameters") && empty_block(code, "model")
        @test occursin("ordered[3] c = sort_asc(normal_vector_rng(3, loc, scale));",
            stan_block(code, "generated quantities"))
    end
    d = stan_descriptor(hier; name = :hier)
    @test [op.name for op in d.operations] == [:transpile, :instantiate]
    let c = only(o for o in d.outputs if o.name == :c)
        @test c.kind == :generated_quantity && c.type == :ordered
    end

    # The draw is the order statistics of k iid normals: exact moments of the
    # sorted triple are loc + scale .* (-3/(2√π), 0, 3/(2√π)).
    fixed = @slic (; loc = 0.5, scale = 2.0) begin
        c::ordered[3] ~ normal(loc, scale)
    end
    prob = instantiate(fixed)
    @test LogDensityProblems.dimension(prob) == 0
    @test BridgeStan.param_names(prob.model; include_tp = true, include_gq = true) == ["c.1", "c.2", "c.3"]
    rng = BridgeStan.StanRNG(prob.model, 1234)
    n_draws = 20_000
    draws = reduce(hcat, [BridgeStan.param_constrain(prob.model, Float64[];
        include_tp = true, include_gq = true, rng) for _ in 1:n_draws])
    @test all(issorted, eachcol(draws))
    e1 = 3 / (2 * sqrt(pi))
    se = vec(std(draws; dims = 2)) ./ sqrt(n_draws)
    @test all(abs.(vec(mean(draws; dims = 2)) .- (0.5 .+ 2.0 .* [-e1, 0.0, e1])) .< 6 .* se)

    # (b) Every native elementwise family qualifies, zero-argument std_normal included.
    for (rhs, draw) in (
            (:(std_normal()), "sort_asc(std_normal_vector_rng(4))"),
            (:(student_t(3.0, 0.0, 1.0)), "sort_asc(student_t_vector_rng(4, 3.0, 0.0, 1.0))"))
        m = StanBlocks.SlicModel(Expr(:block, :(c::ordered[4] ~ $rhs)), Dict{Symbol,Any}(), @__MODULE__)
        @test stanc_compiles(m)
        @test occursin("ordered[4] c = $draw;", stan_block(stan_code(m), "generated quantities"))
    end

    # (c) positive_ordered draws inside lower=0: natively for a family that
    #     implies it, through the truncated sampler otherwise. Its declaration
    #     carries no bound — `positive_ordered<lower=0.0>` is a stanc syntax
    #     error, and used to be emitted for `exponential` even when fitted.
    pos_exp = @slic begin
        c::positive_ordered[3] ~ exponential(1.0)
    end
    pos_normal = @slic begin
        c::positive_ordered[3] ~ normal(0.0, 1.0)
    end
    @test stanc_compiles(pos_exp) && stanc_compiles(pos_normal)
    @test occursin("positive_ordered[3] c = sort_asc(exponential_vector_rng(3, 1.0));",
        stan_block(stan_code(pos_exp), "generated quantities"))
    @test occursin("positive_ordered[3] c = sort_asc(lower_conditioning_vector_normal_rng(3, 0.0, 0.0, 1.0));",
        stan_block(stan_code(pos_normal), "generated quantities"))
    for rhs in (:(exponential(1.0)), :(lognormal(0.0, 1.0)), :(normal(0.0, 1.0; lower = 0.0)))
        fit = StanBlocks.SlicModel(quote
            c::positive_ordered[3] ~ $rhs
            y ~ normal(c[1], 1.0)
        end, Dict{Symbol,Any}(:y => [0.5]), @__MODULE__)
        @test stanc_compiles(fit)
        @test occursin("positive_ordered[3] c;", stan_block(stan_code(fit), "parameters"))
    end

    # (d) A non-exchangeable prior has no exact sorted draw: prior-only, it
    #     stays a sampled parameter, as before.
    vec_loc = @slic (; mu = [0.0, 1.0, 2.0]) begin
        c::ordered[3] ~ normal(mu, 1.0)
    end
    joint = @slic (; mu = [0.0, 0.0], S = [1.0 0.5; 0.5 1.0]) begin
        c::ordered[2] ~ multi_normal(mu, S)
    end
    @test occursin("ordered[3] c;", stan_block(stan_code(vec_loc), "parameters"))
    @test occursin("ordered[2] c;", stan_block(stan_code(joint), "parameters"))

    # (e) A plate cell re-draws per cell; the program has no sampler dimension.
    cells = @slic (; n = 2, k = 3) begin
        s ~ exponential(1)
        p ~ plate(; outer = (n,)) do g
            c::positive_ordered[k] ~ gamma(2.0, s)
            c
        end
    end
    @test stanc_compiles(cells)
    let gq = stan_block(stan_code(cells), "generated quantities")
        @test occursin(r"array\[n\] positive_ordered\[k\] p_c;", gq)
        @test occursin(r"p_c\[plate_i\w*\] = sort_asc\(gamma_vector_rng\(k, 2\.0, s\)\);", gq)
    end
    @test LogDensityProblems.dimension(instantiate(cells)) == 0

    # (f) A cv-held-out exchangeable prior re-draws sorted from the fitted
    #     population; `mu` stays a parameter. It used to be
    #     `vector[n] c = normal_ordered_rng(n, mu, 1.0)`: unsorted, stanc-clean.
    held_out = @slic (; idx = StanBlocks.stan.maybecv(:idx, [1, 2, 3, 2]), y = [0.1, 0.2, 0.3, 0.4]) begin
        n = maximum(idx)
        mu ~ normal(0, 1)
        c::ordered[n] ~ normal(mu, 1.0)
        y ~ normal(c[idx], 1.0)
    end
    @test stanc_compiles(held_out)
    let code = stan_code(held_out)
        @test occursin("real mu;", stan_block(code, "parameters"))
        @test occursin("ordered[n] c = sort_asc(normal_vector_rng(n, mu, 1.0));",
            stan_block(code, "generated quantities"))
    end

    # (g) A cv-held-out NON-exchangeable prior has no sorted iid draw; it
    #     re-draws by rejection (item `slic: a non-exchangeable ordered prior
    #     re-draws by rejection when it must be re-drawn`).
    held_out_vec = @slic (; idx = StanBlocks.stan.maybecv(:idx, [1, 2, 3, 2]), y = [0.1, 0.2, 0.3, 0.4], m0 = [0.0, 1.0, 2.0]) begin
        n = maximum(idx)
        c::ordered[n] ~ normal(m0[1:n], 1.0)
        y ~ normal(c[idx], 1.0)
    end
    @test transpiles(held_out_vec; re = false)
    @test redraw_error(held_out_vec) === nothing
end

@testitem "slic: a non-exchangeable ordered prior re-draws by rejection when it must be re-drawn" tags=[:slic, :plate, :stanc, :bridgestan, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    # Todo StanBlocks:ordered-redraw/todos/2026-10-20T00-14-28-178-1spkwc8.
    # Conditional on its arguments, `c::ordered[k] ~ f(θ)` is f restricted to the
    # ordered region. Without exchangeability no sorted iid draw has that law
    # (sorting the draw is a different law), and a cv-held-out or draw-reading
    # prior must still be re-drawn: repeat the family's own vector draw until it
    # is strictly increasing. It used to fail at trace time; before that it
    # re-drew an unsorted `vector`.
    empty_block(code, name) = strip(stan_block(code, name)) == "{\n}"
    gq(m) = stan_block(stan_code(m), "generated quantities")
    idx = StanBlocks.stan.maybecv(:idx, [1, 2, 3, 2])
    y = [0.1, 0.2, 0.3, 0.4]

    # (a) Elementwise family with a vector argument: the exact restricted law.
    held_out = @slic (; idx, y, m0 = [0.0, 1.0, 2.0]) begin
        n = maximum(idx)
        c::ordered[n] ~ normal(m0[1:n], 1.0)
        y ~ normal(c[idx], 1.0)
    end
    @test stanc_compiles(held_out)
    let code = stan_code(held_out)
        @test empty_block(code, "parameters") && empty_block(code, "model")
        @test occursin("ordered[n] c = ordered_rejection_vector_normal_rng_rng(n, m0[1:n], 1.0);",
            stan_block(code, "generated quantities"))
        @test occursin("while((ordered_rejection_unsorted(draw) == 1))", stan_block(code, "functions"))
    end
    # 20k BridgeStan draws against an independent Julia rejection sampler of the
    # same law. The naive `sort_asc` of the non-identical draw differs by ≈ 0.14
    # in the first coordinate's mean (≈ 23 standard errors), so this tells the
    # two apart.
    prob = instantiate(held_out)
    @test LogDensityProblems.dimension(prob) == 0
    names_gq = BridgeStan.param_names(prob.model; include_tp = true, include_gq = true)
    cols = [findfirst(==("c.$i"), names_gq) for i in 1:3]
    rng = BridgeStan.StanRNG(prob.model, 4321)
    n_draws = 20_000
    draws = reduce(hcat, [BridgeStan.param_constrain(prob.model, Float64[];
        include_tp = true, include_gq = true, rng)[cols] for _ in 1:n_draws])
    @test all(issorted, eachcol(draws))
    ref_rng = Xoshiro(1)
    ref = Vector{Float64}[]
    while length(ref) < 200_000
        x = [0.0, 1.0, 2.0] .+ randn(ref_rng, 3)
        x[1] < x[2] < x[3] && push!(ref, x)
    end
    ref = reduce(hcat, ref)
    se = sqrt.(vec(var(draws; dims = 2)) ./ n_draws .+ vec(var(ref; dims = 2)) ./ size(ref, 2))
    @test all(abs.(vec(mean(draws; dims = 2)) .- vec(mean(ref; dims = 2))) .< 6 .* se)
    @test all(abs.(vec(std(draws; dims = 2)) .- vec(std(ref; dims = 2))) .< 0.05)

    # (b) The parameter the prior reads stays fitted; only `c` is re-drawn.
    hier = @slic (; idx, y, m0 = [0.0, 1.0, 2.0]) begin
        n = maximum(idx)
        mu ~ normal(0, 1)
        c::ordered[n] ~ normal(mu .+ m0[1:n], 1.0)
        y ~ normal(c[idx], 1.0)
    end
    @test stanc_compiles(hier)
    let code = stan_code(hier)
        @test occursin("real mu;", stan_block(code, "parameters"))
        @test occursin("ordered[n] c = ordered_rejection_vector_normal_rng_rng(n, (mu + m0[1:n]), 1.0);",
            stan_block(code, "generated quantities"))
    end

    # (c) Only the family's own draw is needed: a joint family, a `truncated`
    #     prior, and `positive_ordered` (drawn inside `lower=0`, truncated where
    #     the family does not imply it).
    joint = @slic (; idx, y, m0 = [0.0, 1.0, 2.0], S = [1.0 0.5 0.2; 0.5 1.0 0.5; 0.2 0.5 1.0]) begin
        n = maximum(idx)
        c::ordered[n] ~ multi_normal(m0[1:n], S[1:n, 1:n])
        y ~ normal(c[idx], 1.0)
    end
    trunc = @slic (; idx, y, m0 = [0.0, 1.0, 2.0]) begin
        n = maximum(idx)
        c::ordered[n] ~ truncated(normal, m0[1:n], 1.0; lower = -1.0)
        y ~ normal(c[idx], 1.0)
    end
    pos_normal = @slic (; idx, y, m0 = [0.0, 1.0, 2.0]) begin
        n = maximum(idx)
        c::positive_ordered[n] ~ normal(m0[1:n], 1.0)
        y ~ normal(c[idx], 1.0)
    end
    pos_exp = @slic (; idx, y, r0 = [3.0, 1.0, 0.5]) begin
        n = maximum(idx)
        c::positive_ordered[n] ~ exponential(r0[1:n])
        y ~ normal(c[idx], 1.0)
    end
    for (m, line) in (
            (joint, "ordered[n] c = ordered_rejection_vector_multi_normal_rng_rng(n, m0[1:n], S[1:n, 1:n]);"),
            (trunc, "ordered[n] c = ordered_rejection_vector_lower_conditioning_rng_normal_rng(n, -1.0, m0[1:n], 1.0);"),
            (pos_normal, "positive_ordered[n] c = ordered_rejection_vector_lower_conditioning_rng_normal_rng(n, 0.0, m0[1:n], 1.0);"),
            (pos_exp, "positive_ordered[n] c = ordered_rejection_vector_exponential_rng_rng(n, r0[1:n]);"))
        @test stanc_compiles(m)
        @test occursin(line, gq(m))
    end

    # (d) A prior that reads a random draw is re-drawn without any cv mark.
    reads_draw = @slic (; m0 = [0.0, 1.0, 2.0]) begin
        s = normal_rng(0.0, 1.0)
        c::ordered[3] ~ normal(m0 .+ s, 1.0)
    end
    @test stanc_compiles(reads_draw)
    @test occursin("ordered[3] c = ordered_rejection_vector_normal_rng_rng(3, (m0 + s), 1.0);", gq(reads_draw))

    # (e) A plate cell re-draws per cell.
    cells = @slic (; group_idx = StanBlocks.stan.maybecv(:group_idx, [1, 2, 2]), y = [0.1, 0.2, 0.3], m0 = [0.0, 1.0, 2.0]) begin
        n_g = maximum(group_idx)
        s ~ exponential(1)
        p ~ plate(; outer = (n_g,)) do g
            c::ordered[3] ~ normal(m0, s)
            c[1]
        end
        y ~ normal(p[group_idx], 1.0)
    end
    @test stanc_compiles(cells)
    let code = gq(cells)
        @test occursin(r"array\[n_g\] ordered\[3\] p_c;", code)
        @test occursin(r"p_c\[plate_i\w*\] = ordered_rejection_vector_normal_rng_rng\(3, m0, s\);", code)
    end

    # (f) Prior-only, a non-exchangeable prior still stays a sampled parameter:
    #     with a parameter argument the fitted joint drops P(sorted | θ), which a
    #     whole-program draw cannot reproduce.
    prior_only = @slic (; m0 = [0.0, 1.0, 2.0]) begin
        mu ~ normal(0, 1)
        c::ordered[3] ~ normal(mu .+ m0, 1.0)
    end
    @test occursin("ordered[3] c;", stan_block(stan_code(prior_only), "parameters"))

    # (g) No increasing draw within the budget fails loudly at draw time.
    hopeless = @slic (; idx, y, m0 = [2.0, 1.0, 0.0]) begin
        n = maximum(idx)
        c::ordered[n] ~ normal(m0[1:n], 0.05)
        y ~ normal(c[idx], 1.0)
    end
    let prob = instantiate(hopeless), rng = BridgeStan.StanRNG(prob.model, 1)
        err = try
            BridgeStan.param_constrain(prob.model, Float64[]; include_tp = true, include_gq = true, rng)
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing && occursin("found no increasing draw in 100000 attempts", err)
    end
end

@testitem "slic: array-of-vector multivariate priors re-draw in generated quantities" tags=[:slic, :plate, :stanc, :bridgestan, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    # Snag centered-ranef-p-892a7790 (reported from a downstream centred
    # random-effect block). A plate whose single cell is a shared-argument
    # multivariate prior samples ONE `array[n_groups] vector[n_terms]` carrier
    # (`_plate_vectorized_sample`). Without a likelihood that carrier is re-drawn
    # in generated quantities, and the family had no `array[] vector`
    # predictive companion: the prior-only program failed at trace time.
    empty_block(code, name) = strip(stan_block(code, name)) == "{\n}"
    gidx = repeat(1:4, 2)
    cells = (
        multi_normal_cholesky = :(bc::vector[K] ~ multi_normal_cholesky(rep_vector(0.0, K), diag_pre_multiply(tau, L))),
        multi_normal = :(bc::vector[K] ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(diag_pre_multiply(tau, L)))),
        multi_normal_prec = :(bc::vector[K] ~ multi_normal_prec(rep_vector(0.0, K), multiply_lower_tri_self_transpose(diag_pre_multiply(tau, L)))),
        multi_student_t = :(bc::vector[K] ~ multi_student_t(4.0, rep_vector(0.0, K), multiply_lower_tri_self_transpose(diag_pre_multiply(tau, L)))),
        multi_student_t_cholesky = :(bc::vector[K] ~ multi_student_t_cholesky(4.0, rep_vector(0.0, K), diag_pre_multiply(tau, L))),
    )
    plate_model(cell) = StanBlocks.SlicModel(quote
        L ~ lkj_corr_cholesky(1.0; n = K)
        tau ~ std_normal(; n = K, lower = 0.0)
        b_cols ~ plate(; outer = (G,)) do g
            $cell
            bc
        end
        y ~ normal(b_cols[1, group_idx], 1.0)
    end, Dict{Symbol,Any}(:G => 4, :K => 2, :group_idx => gidx), @__MODULE__)

    # (a) Every vectorised family: the fitted program samples the array carrier,
    #     and the prior program (response omitted) re-draws it under the SAME name.
    for (family, cell) in pairs(cells)
        m = plate_model(cell)
        fitted = stan_code(m(; y = randn(Xoshiro(1), 8)))
        @test occursin("array[G] vector[K] b_cols_bc;", stan_block(fitted, "parameters"))
        prior = stan_code(m)
        @test empty_block(prior, "parameters")
        @test empty_block(prior, "model")
        @test occursin("array[G] vector[K] b_cols_bc = $(family)_vector_rng((G, K), ",
                       stan_block(prior, "generated quantities"))
        @test stanc_compiles(m)
    end

    # (b) The same carrier written by hand, with a shared location and with
    #     per-row locations, re-draws when prior-only and when cv-held-out.
    Sigma = [1.0 0.3; 0.3 2.0]
    families = (
        multi_normal_cholesky = loc -> :(multi_normal_cholesky($loc, L)),
        multi_normal = loc -> :(multi_normal($loc, Sigma)),
        multi_normal_prec = loc -> :(multi_normal_prec($loc, Sigma)),
        multi_student_t = loc -> :(multi_student_t(4.0, $loc, Sigma)),
        multi_student_t_cholesky = loc -> :(multi_student_t_cholesky(4.0, $loc, L)),
    )
    for (family, rhs) in pairs(families)
        shared = StanBlocks.SlicModel(quote
            L ~ lkj_corr_cholesky(1.0; n = K)
            b::vector[G, K] ~ $(rhs(:(rep_vector(0.0, K))))
            y ~ normal(b[1, 1], 1.0)
        end, Dict{Symbol,Any}(:G => 4, :K => 2, :Sigma => Sigma), @__MODULE__)
        per_row = StanBlocks.SlicModel(quote
            L ~ lkj_corr_cholesky(1.0; n = K)
            mus::vector[G, K] ~ multi_normal_cholesky(rep_vector(0.0, K), L)
            b::vector[G, K] ~ $(rhs(:mus))
            y ~ normal(b[1, 1], 1.0)
        end, Dict{Symbol,Any}(:G => 4, :K => 2, :Sigma => Sigma), @__MODULE__)
        for m in (shared, per_row)
            gq = stan_block(stan_code(m), "generated quantities")
            @test occursin("array[G] vector[K] b = $(family)_vector_rng((G, K), ", gq)
            @test stanc_compiles(m)
            @test stanc_compiles(m(; y = 0.3))
        end
    end
    held_out = @slic begin
        L ~ lkj_corr_cholesky(1.0; n = K)
        b::vector[G, K] ~ multi_normal_cholesky(rep_vector(0.0, K), L)
        y ~ normal(b[1, 1], 1.0)
    end
    held_out = held_out(; K = 2, G = StanBlocks.stan.maybecv(:G, 4), y = 0.3)
    held_code = stan_code(held_out)
    @test !occursin("vector[K] b;", stan_block(held_code, "parameters"))
    @test occursin("array[G] vector[K] b = multi_normal_cholesky_vector_rng((G, K), ",
                   stan_block(held_code, "generated quantities"))
    @test stanc_compiles(held_out)

    # (c) The prior program is fixed_param and its rows follow the family: with
    #     L and tau fixed, each group's draws have covariance diag(tau) L L' diag(tau).
    Lfix = [1.0 0.0; 0.6 0.8]                 # Cholesky factor of [1 0.6; 0.6 1]
    taufix = [0.5, 2.0]
    target = [0.25 0.6; 0.6 4.0]              # diag(tau) * Lfix * Lfix' * diag(tau)
    fixed = Base.merge(plate_model(cells.multi_normal_cholesky), (; L = Lfix, tau = taufix))
    problem = instantiate(fixed)
    @test LogDensityProblems.dimension(problem) == 0
    names = BridgeStan.param_names(problem.model; include_tp = true, include_gq = true)
    cols = [findfirst(==("b_cols_bc.$g.$j"), names) for g in 1:4, j in 1:2]
    @test all(!isnothing, cols)
    rng = BridgeStan.StanRNG(problem.model, 892)
    draws = reduce(hcat, [BridgeStan.param_constrain(problem.model, Float64[];
        include_tp = true, include_gq = true, rng) for _ in 1:20_000])
    for g in 1:4
        @test maximum(abs.(cov(draws[cols[g, :], :]') .- target)) < 0.2
        @test maximum(abs.(mean(draws[cols[g, :], :]; dims = 2))) < 0.1
    end
end

"""
Todo `1puhj2t`. Stan declares no bound or affine transform on `ordered` /
`positive_ordered`, so a typed `c::ordered[k] ~ f(…; lower = …)`, or one whose
family implies a bound (`exponential`, `uniform`, `beta`), declared a
stanc-invalid `ordered<lower=…>[k]` that `transpiles` reported green. A sampled
one now lowers to an `ordered` free vector `c_free` and the transformed
parameter `c` that a Stan constraint transform makes of it; a plate carrier
lowers the same way, and its collected result and re-drawn carrier are declared
without the bound.
"""
@testitem "slic: a bounded ordered parameter is a constraint transform of an ordered free vector" tags=[:slic, :plate, :stanc, :bridgestan, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    fitted(stmt; obs = :(c[1])) = StanBlocks.SlicModel(quote
        a ~ normal(0, 1)
        $stmt
        y ~ normal($obs, 1.0)
    end, Dict{Symbol,Any}(:y => [0.5]), @__MODULE__)
    trace_error(m) = try; stan_code(m); nothing; catch e; sprint(showerror, e); end

    # (a) Every bound, written or implied by the family, is one transform of `c_free`.
    for (stmt, decl, value) in (
            (:(c::ordered[3] ~ exponential(1.0)), "ordered", "lower_bound_jacobian(c_free, 0.0)"),
            (:(c::ordered[3] ~ normal(0, 1; lower = -1.0)), "ordered", "lower_bound_jacobian(c_free, -1.0)"),
            (:(c::ordered[3] ~ normal(0, 1; upper = 2.0)), "ordered", "upper_bound_jacobian((-c_free), 2.0)"),
            (:(c::ordered[3] ~ uniform(0.0, 1.0)), "ordered", "lower_upper_bound_jacobian(c_free, 0.0, 1.0)"),
            (:(c::ordered[3] ~ normal(0, 1; lower = a)), "ordered", "lower_bound_jacobian(c_free, a)"),
            (:(c::ordered[3] ~ normal(0, 1; offset = 1.0, multiplier = 2.0)), "ordered",
                "offset_multiplier_jacobian(c_free, 1.0, 2.0)"),
            (:(c::positive_ordered[3] ~ beta(2, 2)), "positive_ordered", "lower_upper_bound_jacobian(c_free, 0.0, 1)"),
            (:(c::positive_ordered[3] ~ normal(0, 1; upper = 3.0)), "positive_ordered",
                "lower_upper_bound_jacobian(c_free, 0.0, 3.0)"),
            (:(c::positive_ordered[3] ~ normal(0, 1; lower = 1.0)), "positive_ordered",
                "lower_bound_jacobian(c_free, 1.0)"))
        m = fitted(stmt)
        @test stanc_compiles(m)
        code = stan_code(m)
        @test occursin(r"^\s*ordered\[3\] c_free;"m, stan_block(code, "parameters"))
        @test occursin("$decl[3] c = $value;", stan_block(code, "transformed parameters"))
    end
    # Prior-only, the same exchangeable priors still re-draw sorted inside the bound.
    prior = StanBlocks.SlicModel(:(c::ordered[3] ~ normal(0, 1; lower = -1.0)), Dict{Symbol,Any}(), @__MODULE__)
    @test occursin("ordered[3] c = sort_asc(lower_conditioning_vector_normal_rng(3, -1.0, 0, 1));",
        stan_block(stan_code(prior), "generated quantities"))

    # (b) A `positive_ordered` lower bound at or below 0 restates its support:
    #     nothing is lowered, and a re-draw stays positive.
    restated = fitted(:(c::positive_ordered[3] ~ normal(0, 1; lower = -1.0)))
    @test stanc_compiles(restated)
    @test occursin("positive_ordered[3] c;", stan_block(stan_code(restated), "parameters"))
    restated_prior = StanBlocks.SlicModel(:(c::positive_ordered[3] ~ normal(0, 1; lower = -1.0)),
        Dict{Symbol,Any}(), @__MODULE__)
    @test occursin("positive_ordered[3] c = sort_asc(lower_conditioning_vector_normal_rng(3, 0.0, 0, 1));",
        stan_block(stan_code(restated_prior), "generated quantities"))

    # (c) A plate cell lowers its `array[n] ordered[k]` carrier; the collected
    #     result, and a prior-only re-drawn carrier, are declared without the bound.
    cells(cell; fit) = begin
        body = quote
            s ~ exponential(1)
            p ~ plate(; outer = (n,)) do g
                $cell
                c
            end
        end
        fit && push!(body.args, :(y ~ normal(p[1][1], 1.0)))
        StanBlocks.SlicModel(body, Dict{Symbol,Any}(:n => 2, :k => 3, (fit ? (:y => [0.5],) : ())...), @__MODULE__)
    end
    plate_fit = cells(:(c::positive_ordered[k] ~ beta(2.0, s)); fit = true)
    @test stanc_compiles(plate_fit)
    let code = stan_code(plate_fit)
        @test occursin("array[n] ordered[k] p_c_free;", stan_block(code, "parameters"))
        tp = stan_block(code, "transformed parameters")
        @test occursin("array[n] positive_ordered[k] p_c = lower_upper_bound_jacobian(p_c_free, 0.0, 1);", tp)
        @test occursin("array[n] positive_ordered[k] p;", tp)
    end
    plate_prior = cells(:(c::ordered[k] ~ normal(0.0, s; lower = 0.5)); fit = false)
    @test stanc_compiles(plate_prior)
    @test occursin("array[n] ordered[k] p_c;", stan_block(stan_code(plate_prior), "generated quantities"))

    # (d) The constrained values lie inside the bound, and the log-Jacobian the
    #     model adds is that of the map from the unconstrained point to `c`
    #     (every other parameter kept), by central differences.
    for (m, name, lo, hi) in ((fitted(:(c::ordered[3] ~ normal(0, 1; upper = 2.0))), "c", -Inf, 2.0),
                              (plate_fit, "p_c", 0.0, 1.0))
        model = instantiate(m).model
        names = BridgeStan.param_names(model; include_tp = true)
        np = BridgeStan.param_num(model)
        @test any(n -> startswith(n, "$(name)_free."), names[1:np])
        out = vcat(findall(n -> !occursin("_free", n), names[1:np]),
                   findall(n -> startswith(n, "$name."), names))
        constrain(θ) = BridgeStan.param_constrain(model, θ; include_tp = true)[out]
        d = BridgeStan.param_unc_num(model)
        @test length(out) == d
        rng = Xoshiro(1)
        for _ in 1:5
            θ = randn(rng, d)
            values = BridgeStan.param_constrain(model, θ; include_tp = true)[findall(n -> startswith(n, "$name."), names)]
            @test all(v -> lo < v < hi, values)
            h = 1e-6
            J = reduce(hcat, [(constrain(θ .+ h .* (1:d .== j)) .- constrain(θ .- h .* (1:d .== j))) ./ 2h for j in 1:d])
            logjac = BridgeStan.log_density(model, θ; jacobian = true) -
                BridgeStan.log_density(model, θ; jacobian = false)
            @test logjac ≈ first(StanBlocks.LinearAlgebra.logabsdet(J)) atol = 1e-4
        end
    end

    # (e) What one elementwise transform cannot keep ordered fails at trace time.
    for (stmt, message) in (
            (:(c::ordered[3] ~ normal(0, 1; lower = [0.0, 1.0, 2.0])), "has `lower=` that is not a scalar"),
            (:(c::positive_ordered[3] ~ normal(0, 1; offset = 1.0)), "Declare `c::ordered[…]` with the `offset=`"),
            (:(c::positive_ordered[3] ~ normal(0, 1; lower = a)), "with `lower = fmax(0, …)` instead"))
        err = trace_error(fitted(stmt))
        @test err !== nothing && occursin(message, err)
    end
end

"""
A constrained square matrix (`cholesky_factor_corr[K]`, `cholesky_factor_cov[K]`,
`cov_matrix[K]`, `corr_matrix[K]`) carries ONE declared size but is a K×K Stan
`matrix`, so every matrix builtin types it exactly as it types a plain
`matrix[K, K]` (todo `1jt0ldf`). The plain-matrix family is the positive control:
every call below is one that already works for `matrix[K, K]`. The likelihood
on `z` keeps the matrix out of the prior-only re-draw path, which is a separate
`_rng` coverage question.
"""
@testitem "slic: constrained square matrices type as matrix[K, K] in matrix builtins" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    # `X` is the matrix under test.
    calls = [
        "tcrossprod(X)", "crossprod(X)", "inverse(X)", "inverse_spd(X)", "chol2inv(X)",
        "symmetrize_from_lower_tri(X)", "generalized_inverse(X)", "matrix_power(X, 2)",
        "trace(X)", "determinant(X)", "log_determinant(X)", "log_determinant_spd(X)",
        "eigenvalues_sym(X)", "eigenvectors_sym(X)", "cholesky_decompose(X)",
        "mdivide_left_spd(X, y)", "mdivide_right_spd(y', X)", "diag_post_multiply(X, y)",
        "diag_pre_multiply(y, X)", "X'", "transpose(X)", "X[1, 2]", "X[:, 1]", "X[1, :]",
        "quad_form(X, y)", "quad_form_diag(X, y)", "quad_form_sym(X, y)", "trace_quad_form(X, y)",
        "diagonal(X)", "rows_dot_self(X)", "columns_dot_self(X)", "col(X, 1)", "row(X, 1)",
        "X + X", "X - X", "X * y", "X * X", "y' * X", "2.0 * X", "X * 2.0", "exp(X)",
        "multiply_lower_tri_self_transpose(X)", "matrix_exp_multiply(X, X)",
    ]
    S0 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    y = [0.1, -0.3, 0.5]
    build(decl, X) = begin
        lines = [decl; "z ~ normal($X[1, 1], 1.0)"; ["r$i = " * replace(c, "X" => X) for (i, c) in enumerate(calls)]]
        Core.eval(@__MODULE__, Expr(:macrocall, Symbol("@slic"), LineNumberNode(@__LINE__, Symbol(@__FILE__)),
            :((; K = 3, G = 2, y = $y, S0 = $S0, z = 0.2)), Meta.parse("begin\n" * join(lines, "\n") * "\nend")))
    end
    families = [
        ("plain matrix[K, K]", "L ~ lkj_corr_cholesky(2.0; n = K)\nA = multiply_lower_tri_self_transpose(L)", "A"),
        ("cholesky_factor_corr", "A ~ lkj_corr_cholesky(2.0; n = K)", "A"),
        ("cholesky_factor_cov", "A::cholesky_factor_cov[K] ~ lkj_corr_cholesky(2.0)", "A"),
        ("cov_matrix", "A::cov_matrix[K] ~ wishart(4.0, S0)", "A"),
        ("corr_matrix", "A::corr_matrix[K] ~ lkj_corr(2.0)", "A"),
        # An element of an array of constrained matrices is itself one.
        ("cov_matrix array element", "As::cov_matrix[G, K] ~ flat()", "As[1]"),
        ("cholesky_factor_corr array element", "As::cholesky_factor_corr[G, K] ~ flat()", "As[2]"),
    ]
    @testset "$label" for (label, decl, X) in families
        m = build(decl, X)
        @test !occursin("anything", stan_code(m))
        @test stanc_compiles(m)
    end

    # A `@deffun` `matrix[m, n]` formal binds a constrained square matrix as K×K
    # (both size names read K), in a regular and an inlined UDF.
    @deffun sqmat_rowsums(x::matrix[m, n])::vector[m] = x * rep_vector(1.0, n)
    @deffun @inline sqmat_scaled(x::matrix[m, n], s::real)::matrix[m, n] = x * s
    udf = @slic (; K = 3, S0, z = 0.2) begin
        S::cov_matrix[K] ~ wishart(4.0, S0)
        L ~ lkj_corr_cholesky(2.0; n = K)
        z ~ normal(sqmat_rowsums(S)[1] + sqmat_rowsums(L)[2] + sqmat_scaled(L, 2.0)[1, 1], 1.0)
    end
    udf_code = stan_code(udf)
    @test count("vector sqmat_rowsums(", udf_code) == 1
    @test !occursin("anything", udf_code)
    @test stanc_compiles(udf)

    # An ARRAY of constrained matrices has as many dims as a `matrix[m, n]`
    # formal but is not a matrix, so it no longer matches one (it used to be
    # typed as a `G×K` matrix and emitted stanc-invalid Stan). The results are
    # bound, because only a bound result is type-checked.
    # refused: Stan has no matrix signature taking `array[] matrix` (decision `123gb1g`)
    refusal(m) = try
        stan_code(m)
        nothing
    catch err
        err isa StanBlocksError ? sprint(showerror, err) : rethrow()
    end
    builtin_on_array = refusal(@slic (; K = 3, G = 2, z = 0.2) begin
        As::cholesky_factor_corr[G, K] ~ flat()
        R = tcrossprod(As)
        z ~ normal(sum(R), 1.0)
    end)
    @test !isnothing(builtin_on_array) && occursin("tcrossprod", builtin_on_array)
    udf_on_array = refusal(@slic (; K = 3, G = 2, z = 0.2) begin
        As::cov_matrix[G, K] ~ flat()
        R = sqmat_rowsums(As)
        z ~ normal(sum(R), 1.0)
    end)
    @test !isnothing(udf_on_array) && occursin("sqmat_rowsums", udf_on_array)
end

"""
A natively-constrained square matrix (`cholesky_factor_corr`, `cholesky_factor_cov`,
`cov_matrix`, `corr_matrix`) is sized by one dim but is a Stan `matrix`: matrix
builtins type it as `matrix[K, K]`, and generated companions sign it as `matrix`
and share one definition with a plain-`matrix` argument.
"""
@testitem "slic: constrained square-matrix arguments type and sign as matrix" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y = [0.1, -0.3, 0.5]
    # (a) `multiply_lower_tri_self_transpose` on a constrained factor is a
    #     `matrix[K, K]`, not `anything`: its `multi_normal` companions take a
    #     `matrix` covariance and stanc accepts them.
    corr = @slic (; K = 3, y) begin
        L ~ lkj_corr_cholesky(1.0; n = K)
        y ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(L))
    end
    cov = @slic (; K = 3, y) begin
        L::cholesky_factor_cov[K] ~ lkj_corr_cholesky(1.0)
        y ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(L))
    end
    for m in (corr, cov)
        fns = stan_block(stan_code(m), "functions")
        @test !occursin("anything", fns)
        @test occursin("matrix args3", fns)
        @test occursin("matrix cov", fns)
        @test stanc_compiles(m)
    end
    # (b) The same call inside a typed array-of-vector prior traces, both
    #     prior-only (re-drawn in generated quantities) and with a likelihood.
    prior = @slic (; K = 3, G = 4) begin
        L ~ lkj_corr_cholesky(1.0; n = K)
        b::vector[G, K] ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(L))
    end
    @test occursin("array[G] vector[K] b = multi_normal_vector_rng((G, K), ",
                   stan_block(stan_code(prior), "generated quantities"))
    @test stanc_compiles(prior)
    fitted = @slic (; K = 3, G = 4, z = 0.2) begin
        L ~ lkj_corr_cholesky(1.0; n = K)
        b::vector[G, K] ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(L))
        z ~ normal(b[1][1], 1.0)
    end
    @test occursin("array[G] vector[K] b;", stan_block(stan_code(fitted), "parameters"))
    @test stanc_compiles(fitted)
    # (c) A constrained matrix passed straight to a family signs its companion
    #     argument as `matrix` (Stan function signatures take no constraints).
    S0 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    direct = (
        cov_matrix = @slic((; K = 3, y, S0), begin
            S::cov_matrix[K] ~ wishart(4.0, S0)
            y ~ multi_normal(rep_vector(0.0, K), S)
        end),
        corr_matrix = @slic((; K = 3, y), begin
            C::corr_matrix[K] ~ lkj_corr(2.0)
            y ~ multi_normal(rep_vector(0.0, K), C)
        end),
    )
    for (ct, m) in pairs(direct)
        fns = stan_block(stan_code(m), "functions")
        @test !occursin(string(ct), fns)
        @test occursin("matrix args3", fns)
        @test stanc_compiles(m)
    end
    # (d) A constrained and a plain `matrix` argument render the same Stan
    #     signature, so they share ONE companion definition.
    mixed = @slic (; K = 3, y, y2 = y, y3 = y, S0) begin
        S::cov_matrix[K] ~ wishart(4.0, S0)
        L ~ lkj_corr_cholesky(1.0; n = K)
        tau ~ exponential(1.0; n = K)
        y ~ multi_normal(rep_vector(0.0, K), S)
        y2 ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(diag_pre_multiply(tau, L)))
        y3 ~ multi_normal(rep_vector(0.0, K), multiply_lower_tri_self_transpose(L))
    end
    mixed_code = stan_code(mixed)
    @test count("real multi_normal_lpdfs(", mixed_code) == 1
    @test count("vector multi_normal_vector_rng(", mixed_code) == 1
    @test stanc_compiles(mixed)
end

"""
`stanc_check` leaves nothing behind in the temporary directory. stanc writes the
generated `<name>.hpp` beside its input, and every call used to leak one.
"""
@testitem "stanc_check leaves no temporary files behind" tags=[:stanc, :regression] setup=[StanBlocksImports] begin
    accepted = "parameters { real x; }\nmodel { x ~ normal(0, 1); }\n"
    rejected = "model { y ~ normal(0, 1); }\n"
    mktempdir() do dir
        withenv("TMPDIR" => dir) do
            @test tempdir() == dir
            ok = stanc_check(accepted; warn_pedantic=false)
            @test ok.ok
            bad = stanc_check(rejected; warn_pedantic=false)
            @test !bad.ok
            @test occursin("y", bad.output)
        end
        @test isempty(readdir(dir))
    end
end

"""
Every natively-constrained square-matrix family samples a single matrix or an
ARRAY of them (`As::<ct>[G, K] ~ family(...)`, a looping `_lpdf` overload), and a
parameter that no likelihood reaches is re-drawn in generated quantities as a
plain `matrix` (or `array[] matrix`).
"""
@testitem "slic: constrained-matrix families sample arrays and re-draw prior-only" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    S0 = [1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0]
    L0 = [1.0 0.0 0.0; 0.2 sqrt(0.96) 0.0; 0.0 0.0 1.0]
    data = Dict{Symbol,Any}(:K => 3, :G => 2, :S0 => S0, :L0 => L0, :y => [0.1, 0.2, 0.3], :y2 => [-0.2, 0.0, 0.4])
    families = (
        (:cov_matrix, :(wishart(5.0, S0)), :wishart),
        (:cov_matrix, :(inv_wishart(5.0, S0)), :inv_wishart),
        (:cholesky_factor_cov, :(wishart_cholesky(5.0, L0)), :wishart_cholesky),
        (:cholesky_factor_cov, :(inv_wishart_cholesky(5.0, L0)), :inv_wishart_cholesky),
        (:corr_matrix, :(lkj_corr(2.0)), :lkj_corr),
        (:cholesky_factor_corr, :(lkj_corr_cholesky(2.0)), :lkj_corr_cholesky),
        (:cholesky_factor_cov, :(lkj_corr_cholesky(2.0)), :lkj_corr_cholesky),
    )
    for (ct, rhs, family) in families
        mvn = ct in (:cholesky_factor_cov, :cholesky_factor_corr) ? :multi_normal_cholesky : :multi_normal
        model(body) = StanBlocks.SlicModel(body, data, @__MODULE__)
        single_prior = model(quote A::$ct[K] ~ $rhs end)
        single_fit = model(quote A::$ct[K] ~ $rhs; y ~ $mvn(rep_vector(0.0, K), A) end)
        array_prior = model(quote As::$ct[G, K] ~ $rhs end)
        array_fit = model(quote As::$ct[G, K] ~ $rhs; y ~ $mvn(rep_vector(0.0, K), As[1]) end)
        # (a) Prior-only: the parameter is re-drawn from the sized token of its
        #     declared family, as a plain matrix / array of matrices.
        @test occursin("matrix[K, K] A = $(family)_$(ct)_rng(K, ",
                       stan_block(stan_code(single_prior), "generated quantities"))
        @test occursin("array[G] matrix[K, K] As = $(family)_$(ct)_rng((G, K), ",
                       stan_block(stan_code(array_prior), "generated quantities"))
        # (b) Fitted array prior: the sampling statement stays verbatim and
        #     resolves to the looping `array[] matrix` overload.
        fit_code = stan_code(array_fit)
        @test occursin("As ~ $(family)(", stan_block(fit_code, "model"))
        @test occursin("real $(family)_lpdf(\n    array[] matrix L,", stan_block(fit_code, "functions"))
        for m in (single_prior, single_fit, array_prior, array_fit)
            @test stanc_compiles(m)
        end
    end
    # (c) The explicit-size spelling `lkj_corr_cholesky(eta, G, K)` delegates to
    #     the array overload.
    explicit = StanBlocks.SlicModel(quote
        As::cholesky_factor_corr[G, K] ~ lkj_corr_cholesky(2.0, G, K)
        y ~ multi_normal_cholesky(rep_vector(0.0, K), As[1])
    end, data, @__MODULE__)
    @test stanc_compiles(explicit)
end

"""
The array overload's density equals the sum of per-matrix densities, and the
prior-only re-draws follow their family.
"""
@testitem "slic: constrained-matrix array priors and re-draws agree natively" tags=[:slic, :bridgestan, :regression] setup=[StanBlocksImports] begin
    S0 = [1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0]
    data = Dict{Symbol,Any}(:K => 3, :G => 2, :S0 => S0, :y => [0.1, 0.2, 0.3], :y2 => [-0.2, 0.0, 0.4])
    model(body) = StanBlocks.SlicModel(body, data, @__MODULE__)
    # (a) Same unconstrained coordinates (As[1] then As[2] versus A1 then A2),
    #     same log density up to a constant: `A ~ family(...)` on a native density
    #     drops its normalising constant, while the array overload, like every
    #     StanBlocks UDF density, sums the normalised element `_lpdf`.
    density_offsets(a, b) = begin
        pa, pb = instantiate(a), instantiate(b)
        d = LogDensityProblems.dimension(pa)
        @test d == LogDensityProblems.dimension(pb)
        rng = Xoshiro(7)
        map(1:20) do _
            x = 0.5 .* randn(rng, d)
            LogDensityProblems.logdensity(pa, x) - LogDensityProblems.logdensity(pb, x)
        end
    end
    same_density(a, b) = (offsets = density_offsets(a, b); maximum(offsets) - minimum(offsets) < 1e-8)
    @test same_density(
        model(quote As::cov_matrix[G, K] ~ wishart(5.0, S0); y ~ multi_normal(rep_vector(0.0, K), As[1]); y2 ~ multi_normal(rep_vector(0.0, K), As[2]) end),
        model(quote A1::cov_matrix[K] ~ wishart(5.0, S0); A2::cov_matrix[K] ~ wishart(5.0, S0); y ~ multi_normal(rep_vector(0.0, K), A1); y2 ~ multi_normal(rep_vector(0.0, K), A2) end))
    @test same_density(
        model(quote As::cholesky_factor_corr[G, K] ~ lkj_corr_cholesky(2.0); y ~ multi_normal_cholesky(rep_vector(0.0, K), As[1]); y2 ~ multi_normal_cholesky(rep_vector(0.0, K), As[2]) end),
        model(quote A1::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0); A2::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0); y ~ multi_normal_cholesky(rep_vector(0.0, K), A1); y2 ~ multi_normal_cholesky(rep_vector(0.0, K), A2) end))
    @test all(iszero, density_offsets(
        model(quote As::cholesky_factor_corr[G, K] ~ lkj_corr_cholesky(2.0, G, K); y ~ multi_normal_cholesky(rep_vector(0.0, K), As[1]); y2 ~ multi_normal_cholesky(rep_vector(0.0, K), As[2]) end),
        model(quote As::cholesky_factor_corr[G, K] ~ lkj_corr_cholesky(2.0); y ~ multi_normal_cholesky(rep_vector(0.0, K), As[1]); y2 ~ multi_normal_cholesky(rep_vector(0.0, K), As[2]) end)))
    # (b) Prior-only programs are fixed_param; their draws follow the family.
    draws(m) = begin
        p = instantiate(m)
        @test LogDensityProblems.dimension(p) == 0
        names = BridgeStan.param_names(p.model; include_tp = true, include_gq = true)
        rng = BridgeStan.StanRNG(p.model, 892)
        names, reduce(hcat, [BridgeStan.param_constrain(p.model, Float64[];
            include_tp = true, include_gq = true, rng) for _ in 1:20_000])
    end
    col(names, name) = findfirst(==(name), names)
    names, D = draws(model(quote As::cov_matrix[G, K] ~ wishart(5.0, S0) end))
    for g in 1:2   # E[W] = nu * S
        @test maximum(abs(mean(D[col(names, "As.$g.$i.$j"), :]) - 5 * S0[i, j]) for i in 1:3, j in 1:3) < 0.15
    end
    names, D = draws(model(quote As::cholesky_factor_corr[G, K] ~ lkj_corr_cholesky(2.0) end))
    for g in 1:2, t in 1:100   # a correlation Cholesky factor: lower triangular, unit rows
        L = [D[col(names, "As.$g.$i.$j"), t] for i in 1:3, j in 1:3]
        @test maximum(abs.(sum(L .^ 2; dims = 2) .- 1)) < 1e-10
        @test L[1, 2] == L[1, 3] == L[2, 3] == 0
    end
end

"""
Annotated top-level model loops — `@plate for … end` and `@scan begin … end` —
are sugar over the shared compiler-owned-loop inliner (`_forward_loop_core!`),
never HOFs: the tracer inlines both (decisions `10mrh0f`, `1375uo5`). Arrays
indexed by the loop variable are model-scope arrays; bare fresh names are
per-iteration locals (`1rgglep`); a scan's setup is its initial state
(`1ntdzr8`); scan lowers to a plain Stan model-block loop with backward-only
lag reads (`17cilkc`).
"""
@testitem "slic: annotated @plate for / @scan loops emit and stanc-compile" tags=[:slic, :plate, :scan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    import StanBlocks.stan: maybecv

    # 1. `@plate for`: a model-scope array (own name), a hoisted local (hygienic
    #    name, constraint carried), an observation; the user's loop variable is
    #    the emitted index.
    pf = @slic (; y = randn(6), mu0 = 0.5) begin
        sigma ~ normal(0.0, 1.0; lower = 0.0)
        @plate for i in 1:6
            x[i] ~ normal(mu0, 1.0)
            t ~ exponential(1.0)
            y[i] ~ normal(x[i] + t, sigma)
        end
        z ~ normal(sum(x), 1.0)
    end
    @test transpiles(pf)
    @test stanc_compiles(pf)
    let code = stan_code(pf)
        params = stan_block(code, "parameters")
        @test occursin("vector[6] x;", params)
        @test occursin("vector<lower=0.0>[6] loop_i_t;", params)
        mb = stan_block(code, "model")
        @test occursin("for(i in 1:6)", mb)
        @test occursin("x[i] ~ normal(mu0, 1.0);", mb)
        @test occursin("loop_i_t[i] ~ exponential(1.0);", mb)
        @test occursin("y[i] ~ normal((x[i] + loop_i_t[i]), sigma);", mb)
        # `z` reaches no likelihood: a generated quantity reading the collected array.
        @test occursin("real z = normal_rng(sum(x), 1.0);", stan_block(code, "generated quantities"))
    end

    # 2. `@scan`: AR(1) with the observation outside — the hand-written Stan.
    ar1_model(data) = @slic data begin
        phi ~ normal(0.0, 0.5)
        s ~ exponential(1.0)
        @scan begin
            h[1] ~ normal(0.0, 1.0)
            for t in 2:T
                h[t] ~ normal(phi * h[t-1], s)
            end
        end
        y ~ normal(h, 1.0)
    end
    ar1 = ar1_model((; y = randn(5), T = 5))
    @test transpiles(ar1)
    @test stanc_compiles(ar1)
    let code = stan_code(ar1)
        @test occursin("vector[T] h;", stan_block(code, "parameters"))
        mb = stan_block(code, "model")
        @test occursin("h[1] ~ normal(0.0, 1.0);", mb)
        @test occursin("for(t in 2:T)", mb)
        @test occursin("h[t] ~ normal((phi * h[(t - 1)]), s);", mb)
        @test occursin("y ~ normal(h, 1.0);", mb)
    end

    # 3. Prior-only (`y` unbound): the whole block re-draws in generated
    #    quantities in step order; nothing is sampled.
    prior = ar1_model((; T = 5))
    @test stanc_compiles(prior)
    let code = stan_code(prior)
        @test strip(stan_block(code, "parameters")) == "{\n}"
        @test strip(stan_block(code, "model")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        i1 = findfirst("h[1] = normal_rng(0.0, 1.0);", gq)
        i2 = findfirst("h[t] = normal_rng((phi * h[(t - 1)]), s);", gq)
        @test i1 !== nothing && i2 !== nothing && first(i1) < first(i2)
    end

    # 4. cv-tainted size: the chain leaves `parameters`, `y ~` leaves the model
    #    block, the predictive twins remain (the plate rule, applied as one unit).
    cvm = ar1_model((; y = randn(5), T = maybecv(:T, 5)))
    @test stanc_compiles(cvm)
    let code = stan_code(cvm)
        @test !occursin("h[t] ~", stan_block(code, "model"))
        gq = stan_block(code, "generated quantities")
        @test occursin("h[t] = normal_rng((phi * h[(t - 1)]), s);", gq)
        @test occursin("y_gen", gq) && occursin("y_likelihood", gq)
    end

    # 5. Two carried states, lag 2, setup fills `1:2`, loop from 3.
    two = @slic (; y1 = randn(6), y2 = randn(6), T = 6) begin
        a ~ normal(0.0, 1.0); b ~ normal(0.0, 1.0); s ~ exponential(1.0)
        @scan begin
            u[1] ~ normal(0.0, 1.0); v[1] ~ normal(0.0, 1.0)
            u[2] ~ normal(0.0, 1.0); v[2] ~ normal(0.0, 1.0)
            for t in 3:T
                u[t] ~ normal(u[t-1] + a * v[t-2], s)
                v[t] ~ normal(v[t-1] + b * u[t-1], s)
            end
        end
        y1 ~ normal(u, 0.5); y2 ~ normal(v, 0.5)
    end
    @test stanc_compiles(two)
    let mb = stan_block(stan_code(two), "model")
        @test occursin("for(t in 3:T)", mb)
        @test occursin("u[t] ~ normal((u[(t - 1)] + (a * v[(t - 2)])), s);", mb)
        @test occursin("v[t] ~ normal((v[(t - 1)] + (b * u[(t - 1)])), s);", mb)
    end

    # 6. Non-centered: the per-step local innovation is sized by the ITERATION
    #    count and indexed with the offset — no never-sampled coordinate.
    nc = @slic (; y = randn(5), T = 5) begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @scan begin
            eps1 ~ std_normal()
            x[1] = s * eps1
            for t in 2:T
                eps ~ std_normal()
                x[t] = phi * x[t-1] + s * eps
            end
        end
        y ~ normal(x, 1.0)
    end
    @test stanc_compiles(nc)
    let code = stan_code(nc)
        params = stan_block(code, "parameters")
        @test occursin("vector[(T - 1)] loop_t_eps;", params)
        @test occursin("real eps1;", params)
        tp = stan_block(code, "transformed parameters")
        @test occursin("vector[T] x;", tp)
        @test occursin("x[1] = (s * eps1);", tp)
        @test occursin("x[t] = ((phi * x[(t - 1)]) + (s * loop_t_eps[(t - 1)]));", tp)
        @test occursin("loop_t_eps[(t - 1)] ~ std_normal();", stan_block(code, "model"))
    end

    # 7. N-D `@plate for`, and value iteration over a ragged container with the
    #    observation on the per-cell slice.
    nd = @slic (; y = randn(3, 2), N = 3, M = 2) begin
        @plate for i in 1:N, j in 1:M
            w[i, j] ~ normal(0.0, 1.0)
            y[i, j] ~ normal(w[i, j], 1.0)
        end
    end
    @test stanc_compiles(nd)
    @test occursin("matrix[N, M] w;", stan_block(stan_code(nd), "parameters"))
    vi = @slic (; doses = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) begin
        @plate for d in doses
            m ~ normal(0.0, 1.0)
            d ~ normal(m, 1.0)
        end
    end
    @test stanc_compiles(vi)

    # 8. Rejections — every contract violation is a loud trace-time error.
    rejects(m, needle) = try
        stan_code(m); false
    catch e
        occursin(needle, sprint(showerror, e))
    end
    bare_for = @slic (; y = randn(3)) begin
        for i in 1:3; y[i] ~ normal(0.0, 1.0); end
    end
    @test rejects(bare_for, "`@plate for i in 1:N … end`")
    plate_lag = @slic (; T = 4) begin
        @plate for i in 1:T; x[i] ~ normal(0.0, 1.0); z[i] = x[i-1]; end
    end
    @test rejects(plate_lag, "plate cells are independent; use `@scan`")
    scan_fwd = @slic (; T = 4) begin
        @scan begin; x[1] ~ normal(0.0, 1.0); for i in 2:T; x[i] ~ normal(x[i+1], 1.0); end; end
    end
    @test rejects(scan_fwd, "forward and non-index reads are not a scan")
    outer_write = @slic (; T = 4) begin
        sigma ~ exponential(1.0)
        @plate for i in 1:T; sigma ~ exponential(2.0); x[i] ~ normal(0.0, sigma); end
    end
    @test rejects(outer_write, "SB models never mutate")
    double_fill = @slic (; T = 4) begin
        @plate for i in 1:T; x[i] ~ normal(0.0, 1.0); x[i] ~ normal(1.0, 1.0); end
    end
    @test rejects(double_fill, "assigned twice")
    lag_beyond = @slic (; T = 4) begin
        @scan begin; x[1] ~ normal(0.0, 1.0); for i in 2:T; x[i] ~ normal(x[i-2], 1.0); end; end
    end
    @test rejects(lag_beyond, "reads before the setup")
    bad_start = @slic (; T = 4) begin
        @scan begin; x[1] ~ normal(0.0, 1.0); for i in 3:T; x[i] ~ normal(x[i-1], 1.0); end; end
    end
    @test rejects(bad_start, "the loop must start at 2")
    bare_read = @slic (; T = 4) begin
        @plate for i in 1:T; x[i] ~ normal(0.0, 1.0); z[i] = sum(x); end
    end
    @test rejects(bare_read, "read it indexed")
end

"""
A `@scan` setup fills the carried arrays' first elements over a slice
(`x[1:p] ~ …`) or with a setup `@plate for i in 1:p` block, both forms of
decision `1ntdzr8` (snag stanblocks-use-r-2989df94), with the same coverage
and lag checks as literal setups.
"""
@testitem "slic: @scan setups fill by slice or by a setup @plate for" tags=[:slic, :scan, :plate, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    data = (; T = 8, p = 2, K = 3, y = randn(8))

    # A slice drawn jointly: the draw's leading axis has the slice's length, so
    # the steps are its entries (scalar steps).
    joint = @slic data begin
        phi1 ~ normal(0.0, 0.5)
        phi2 ~ normal(0.0, 0.5)
        s ~ exponential(1.0)
        @scan begin
            x[1:2] ~ multi_normal(rep_vector(0.0, 2), diag_matrix(rep_vector(1.0, 2)))
            for t in 3:T
                x[t] ~ normal(phi1 * x[t-1] + phi2 * x[t-2], s)
            end
        end
        y ~ normal(x, 1.0)
    end
    let code = stan_code(joint)
        @test occursin("vector[T] x;", stan_block(code, "parameters"))
        mb = stan_block(code, "model")
        @test occursin("x[1:2] ~ multi_normal(rep_vector(0.0, 2), diag_matrix(rep_vector(1.0, 2)));", mb)
        @test occursin("for(t in 3:T)", mb)
    end
    @test stanc_compiles(joint)

    # A slice up to a data int, vectorized; and the same steps from a setup
    # `@plate for`. Both are one Stan statement per form, before the loop.
    sliced = @slic data begin
        phi ~ normal(0.0, 0.5)
        @scan begin
            x[1:p] ~ normal(0.0, 2.0)
            for t in (p+1):T
                x[t] ~ normal(phi * x[t-1], 1.0)
            end
        end
        y ~ normal(x, 1.0)
    end
    plated = @slic data begin
        phi ~ normal(0.0, 0.5)
        @scan begin
            @plate for i in 1:p
                x[i] ~ normal(0.0, 2.0)
            end
            for t in (p+1):T
                x[t] ~ normal(phi * x[t-1], 1.0)
            end
        end
        y ~ normal(x, 1.0)
    end
    @test occursin("x[1:p] ~ normal(0.0, 2.0);", stan_block(stan_code(sliced), "model"))
    let mb = stan_block(stan_code(plated), "model")
        @test occursin(r"for\(i in 1:p\) \{\s*x\[i\] ~ normal\(0\.0, 2\.0\);\s*\}", mb)
        @test occursin("for(t in (p + 1):T)", mb)
    end
    for m in (sliced, plated)
        @test stanc_compiles(m)
        problem = instantiate(m)
        @test LogDensityProblems.dimension(problem) == 1 + data.T
        @test isfinite(LogDensityProblems.logdensity(problem, fill(0.1, 1 + data.T)))
    end

    # A setup `@plate for` with a deterministic fill (non-centered AR(1)).
    noncentered = @slic data begin
        phi ~ normal(0.0, 0.5)
        s ~ exponential(1.0)
        s0 ~ exponential(1.0)
        @scan begin
            @plate for i in 1:2
                eps[i] ~ std_normal()
                x[i] = s0 * eps[i]
            end
            for t in 3:T
                eps[t] ~ std_normal()
                x[t] = phi * x[t-1] + s * eps[t]
            end
        end
        y ~ normal(x, 1.0)
    end
    let code = stan_code(noncentered)
        @test occursin("vector[T] eps;", stan_block(code, "parameters"))
        tp = stan_block(code, "transformed parameters")
        @test occursin("x[i] = (s0 * eps[i]);", tp)
        @test occursin("x[t] = ((phi * x[(t - 1)]) + (s * eps[t]));", tp)
    end
    @test stanc_compiles(noncentered)

    # A step of a slice that is not the slice itself: one draw per step,
    # vectorized over the slice (`vector[K]` steps).
    vector_steps = @slic data begin
        a ~ normal(0.0, 0.5)
        @scan begin
            x[1:2] ~ multi_normal(rep_vector(0.0, K), diag_matrix(rep_vector(1.0, K)))
            for t in 3:T
                x[t] ~ multi_normal(a * x[t-1], diag_matrix(rep_vector(1.0, K)))
            end
        end
        y ~ normal(a, 1.0)
    end
    @test occursin("array[T] vector[K] x;", stan_code(vector_steps))
    @test stanc_compiles(vector_steps)

    # Each setup form keeps its own support: the first steps are positive, the
    # recurrence is not.
    for m in (
        @slic(data, begin
            phi ~ normal(0.0, 0.5)
            @scan begin
                x[1:2] ~ exponential(1.0)
                for t in 3:T; x[t] ~ normal(phi * x[t-1], 1.0); end
            end
            y ~ normal(x, 1.0)
        end),
        @slic(data, begin
            phi ~ normal(0.0, 0.5)
            @scan begin
                @plate for i in 1:p; x[i] ~ exponential(1.0); end
                for t in (p+1):T; x[t] ~ normal(phi * x[t-1], 1.0); end
            end
            y ~ normal(x, 1.0)
        end),
    )
        code = stan_code(m)
        @test occursin("vector<lower=x__lower>[T] x;", stan_block(code, "parameters"))
        @test occursin("negative_infinity()", stan_block(code, "transformed data"))
        @test stanc_compiles(m)
    end

    # Coverage and lags are checked as for literal setups; a setup `@plate`
    # fills only the scan's arrays, from `1`, each cell on its own.
    rejects(m, needle) = try
        stan_code(m); false
    catch e
        occursin(needle, sprint(showerror, e))
    end
    gap = @slic data begin
        @scan begin; x[2:3] ~ normal(0.0, 1.0); for t in 4:T; x[t] ~ normal(x[t-1], 1.0); end; end
        y ~ normal(x, 1.0)
    end
    @test rejects(gap, "must fill `1:m` contiguously")
    late_start = @slic data begin
        @scan begin; x[1:p] ~ normal(0.0, 1.0); for t in (p+2):T; x[t] ~ normal(x[t-1], 1.0); end; end
        y ~ normal(x, 1.0)
    end
    @test rejects(late_start, "the loop starts at `p + 2` = 4 but the setup fills `x[1:2]`")
    lag_past = @slic data begin
        @scan begin; x[1:2] ~ normal(0.0, 1.0); for t in 3:T; x[t] ~ normal(x[t-3], 1.0); end; end
        y ~ normal(x, 1.0)
    end
    @test rejects(lag_past, "reads before the setup")
    foreign = @slic data begin
        @scan begin
            @plate for i in 1:2; z[i] ~ normal(0.0, 1.0); end
            x[1] ~ normal(0.0, 1.0)
            for t in 2:T; x[t] ~ normal(x[t-1], 1.0); end
        end
        y ~ normal(x, 1.0)
    end
    @test rejects(foreign, "fills only the scan's own arrays (x)")
    from_two = @slic data begin
        @scan begin
            x[1] ~ normal(0.0, 1.0)
            @plate for i in 2:3; x[i] ~ normal(0.0, 1.0); end
            for t in 4:T; x[t] ~ normal(x[t-1], 1.0); end
        end
        y ~ normal(x, 1.0)
    end
    @test rejects(from_two, "fills the scan's first elements, `i in 1:p`")
    cross_cell = @slic data begin
        @scan begin
            @plate for i in 1:2; x[i] ~ normal(x[1], 1.0); end
            for t in 3:T; x[t] ~ normal(x[t-1], 1.0); end
        end
        y ~ normal(x, 1.0)
    end
    @test rejects(cross_cell, "plate cells are independent; read `x[i]`")
    # The same two forms on an observed series keep the scalar law per step.
    obs_data = (; y = randn(6), T = 6)
    obs_slice = @slic obs_data begin
        phi ~ uniform(-1, 1); s ~ exponential(1)
        @scan begin
            y[1:2] ~ normal(0.0, 1.0)
            for t in 3:T; y[t] ~ normal(phi * y[t-1], s); end
        end
    end
    @test stanc_compiles(obs_slice)
    obs_plate = @slic obs_data begin
        phi ~ uniform(-1, 1); s ~ exponential(1)
        @scan begin
            @plate for i in 1:2; y[i] ~ normal(0.0, 1.0); end
            for t in 3:T; y[t] ~ normal(phi * y[t-1], s); end
        end
    end
    @test stanc_compiles(obs_plate)
end

"""
Annotated loops build through BridgeStan with the expected sampler dimension:
model-scope arrays and per-iteration locals are real parameters, a scan's
prior-only program has none, and a scan's local innovations count only the
iterations that run.
"""
@testitem "slic: annotated loops instantiate with the expected dimensions" tags=[:slic, :plate, :scan, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    ar1_model(data) = @slic data begin
        phi ~ normal(0.0, 0.5)
        s ~ exponential(1.0)
        @scan begin
            h[1] ~ normal(0.0, 1.0)
            for t in 2:T
                h[t] ~ normal(phi * h[t-1], s)
            end
        end
        y ~ normal(h, 1.0)
    end
    ar1 = ar1_model((; y = randn(5), T = 5))
    p = instantiate(ar1)
    @test LogDensityProblems.dimension(p) == 2 + 5          # phi, s, h[1:5]
    @test isfinite(LogDensityProblems.logdensity(p, 0.1 .* randn(7)))
    @test LogDensityProblems.dimension(instantiate(ar1_model((; T = 5)))) == 0   # prior-only: fixed_param
    nc = @slic (; y = randn(5), T = 5) begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @scan begin
            eps1 ~ std_normal()
            x[1] = s * eps1
            for t in 2:T
                eps ~ std_normal()
                x[t] = phi * x[t-1] + s * eps
            end
        end
        y ~ normal(x, 1.0)
    end
    @test LogDensityProblems.dimension(instantiate(nc)) == 2 + 1 + 4   # phi, s, eps1, eps[2:5]
    nested = @slic (; y = randn(4, 3), S = 3, T = 4) begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @plate for j in 1:S
            @scan begin
                h[1] ~ normal(0.0, 1.0)
                for t in 2:T
                    h[t] ~ normal(phi * h[t-1], s)
                end
            end
            y[:, j] ~ normal(h, 1.0)
        end
    end
    pn = instantiate(nested)
    @test LogDensityProblems.dimension(pn) == 2 + 4 * 3               # phi, s, h[T, S]
    @test isfinite(LogDensityProblems.logdensity(pn, 0.1 .* randn(14)))
end

"""
Annotated loops nest: a `@scan` inside a `@plate for` is the per-subject
state-space shape. The enclosing loop discovers the inner loop's arrays and
locals in its probe pass and promotes them to per-subject storage; in its emit
pass the inner loop re-declares nothing and its indices COMPOSE with the
enclosing accessor (`h[t]` under `h[:, j]` → `h[t, j]`), so all three modes
(posterior / prior-only / cv population prediction) hold as one unit.
"""
@testitem "slic: annotated loops nest — a @scan inside a @plate for" tags=[:slic, :plate, :scan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    import StanBlocks.stan: maybecv
    nest_model(data) = @slic data begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @plate for j in 1:S
            @scan begin
                h[1] ~ normal(0.0, 1.0)
                for t in 2:T
                    h[t] ~ normal(phi * h[t-1], s)
                end
            end
            y[:, j] ~ normal(h, 1.0)
        end
    end
    # posterior: one matrix parameter, composed indices, the observation per column
    post = nest_model((; y = randn(4, 3), S = 3, T = 4))
    @test stanc_compiles(post)
    let code = stan_code(post)
        @test occursin("matrix[T, S] h;", stan_block(code, "parameters"))
        mb = stan_block(code, "model")
        @test occursin("for(j in 1:S)", mb)
        @test occursin("h[1, j] ~ normal(0.0, 1.0);", mb)
        @test occursin("h[t, j] ~ normal((phi * h[(t - 1), j]), s);", mb)
        @test occursin("y[:, j] ~ normal(h[:, j], 1.0);", mb)
        @test occursin("y_gen[:, j] = normal_vector_rng(y_m, h[:, j], 1.0);", stan_block(code, "generated quantities"))
    end
    # cv-tainted subject count: the whole per-subject chain re-draws in gq
    cvm = nest_model((; y = randn(4, 3), S = maybecv(:S, 3), T = 4))
    @test stanc_compiles(cvm)
    let code = stan_code(cvm)
        @test !occursin("h[t, j] ~", stan_block(code, "model"))
        gq = stan_block(code, "generated quantities")
        @test occursin("h[1, j] = normal_rng(0.0, 1.0);", gq)
        @test occursin("h[t, j] = normal_rng((phi * h[(t - 1), j]), s);", gq)
    end
    # prior-only with an UNTYPED observation cell: the vector-shaped fresh `~`
    # cell infers `vector[T]` (snag plate-untyped-ve-819ecfff, fixed 8086402)
    prior = @slic (; S = 3, T = 4) begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @plate for j in 1:S
            @scan begin
                h[1] ~ normal(0.0, 1.0)
                for t in 2:T
                    h[t] ~ normal(phi * h[t-1], s)
                end
            end
            y[:, j] ~ normal(h, 1.0)
        end
    end
    @test stanc_compiles(prior)
    let code = stan_code(prior)
        @test strip(stan_block(code, "parameters")) == "{\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin("matrix[T, S] y;", gq)
        @test occursin("y[:, j] = normal_vector_rng(T, h[:, j], 1.0);", gq)
    end
    # non-centered inside the plate: per-subject locals, sized by the iteration count
    nc = @slic (; y = randn(4, 3), S = 3, T = 4) begin
        phi ~ normal(0.0, 0.5); s ~ exponential(1.0)
        @plate for j in 1:S
            @scan begin
                e1 ~ std_normal()
                x[1] = s * e1
                for t in 2:T
                    eps ~ std_normal()
                    x[t] = phi * x[t-1] + s * eps
                end
            end
            y[:, j] ~ normal(x, 1.0)
        end
    end
    @test stanc_compiles(nc)
    let code = stan_code(nc)
        params = stan_block(code, "parameters")
        @test occursin("vector[S] e1;", params)
        @test occursin("matrix[(T - 1), S] loop_t_eps;", params)
        tp = stan_block(code, "transformed parameters")
        @test occursin("x[1, j] = (s * e1[j]);", tp)
        @test occursin("x[t, j] = ((phi * x[(t - 1), j]) + (s * loop_t_eps[(t - 1), j]));", tp)
        mb = stan_block(code, "model")
        @test occursin("e1[j] ~ std_normal();", mb)
        @test occursin("loop_t_eps[(t - 1), j] ~ std_normal();", mb)
    end
end

"""
`inv_cloglog` is a native Stan Math function (the inverse complementary
log-log link, element-wise over real / vector / row_vector / array / matrix).
It must be registered on the builtin surface — in the `@builtin_module` name
manifest AND the shared unary-math `@defsig` Union — so a `@deffun` body may
call it and lower to `inv_cloglog(...)`. Regression for snag
stanblocks-trace-e1235cb1: a consumer `@lpxf` Bernoulli family calling
`inv_cloglog(mu)` on a vector aborted at trace time with
`tracetype not defined for p = inv_cloglog(::vector)::anything!`, because the
bare name skipped the absent builtin and resolved to the consumer's own Julia
fallback.
"""
@testitem "slic: native inv_cloglog builtin emits and compiles" tags=[:slic, :stanc] setup=[StanBlocksImports] begin
    # A `@defsig`-only native (no Julia method); the default Stan-only emission
    # therefore accepts each definition without an annotation.
    @deffun begin
        cloglog_p(mu::real)::real = inv_cloglog(mu)
        cloglog_vec(mu::vector[n])::vector[n] = inv_cloglog(mu)
    end

    # Scalar: the inverse-link evaluation.
    scalar_model = @slic (; y = 1.5) begin
        mm ~ normal(0., 1.)
        ps = cloglog_p(mm)
        y ~ normal(ps, 1.0)
    end
    scalar_code = stan_code(scalar_model)
    @test occursin("inv_cloglog(", scalar_code)
    @test occursin("return inv_cloglog(mu);", scalar_code)
    @test stanc_check(scalar_code; warn_pedantic=false).ok

    # Vectorized element-wise form.
    vector_model = @slic (; n = 3, yv = [1, 0, 1]) begin
        xv ~ normal(0., 1.; n = 3)
        pv = cloglog_vec(xv)
        yv ~ bernoulli(pv)
    end
    vector_code = stan_code(vector_model)
    @test occursin("inv_cloglog(", vector_code)
    @test occursin("return inv_cloglog(mu);", vector_code)
    @test stanc_check(vector_code; warn_pedantic=false).ok
end

@testitem "slic: _write_stan_source invalidates a stale .stan file" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    using Logging
    write_source = StanBlocks._write_stan_source
    mktempdir() do dir
        path = joinpath(dir, "model.stan")
        v1 = "parameters { real logitp; }\n"
        v2 = "parameters { real eta; }\n"
        # Fresh path: written without complaint.
        fresh_logs = TestLogger(; min_level=Logging.Info)
        fresh_wrote = with_logger(fresh_logs) do
            write_source(path, v1)
        end
        @test fresh_wrote === true
        @test read(path, String) == v1
        @test isempty(fresh_logs.logs)
        # Identical content: untouched (mtime preserved, no warning).
        m0 = mtime(path)
        same_logs = TestLogger(; min_level=Logging.Info)
        same_wrote = with_logger(same_logs) do
            write_source(path, v1)
        end
        @test same_wrote === false
        @test mtime(path) == m0
        @test isempty(same_logs.logs)
        # Differing content: overwritten, with a warning naming the path.
        @test_logs (:warn, r"overwriting stale Stan source") write_source(path, v2)
        @test read(path, String) == v2
    end
end

@testitem "slic: default instantiate path lives outside the cwd" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    # A default-path compile must never drop a stray `tmp/` into the process
    # cwd (e.g. a package worktree a bench runs from). The default is absolute
    # and rooted at tempdir()/stanblocks, honouring STANBLOCKS_BUILD_DIR.
    sc = "parameters { real mu; }\n"
    defaulted = withenv("STANBLOCKS_BUILD_DIR" => nothing) do
        StanBlocks._default_build_path(sc)
    end
    @test isabspath(defaulted)
    @test dirname(dirname(defaulted)) == joinpath(tempdir(), "stanblocks")
    @test startswith(basename(defaulted), "model_") && endswith(defaulted, ".stan")
    mktempdir() do dir
        @test withenv("STANBLOCKS_BUILD_DIR" => dir) do
            StanBlocks._default_build_dir()
        end == dir
        relocated = withenv("STANBLOCKS_BUILD_DIR" => dir) do
            StanBlocks._default_build_path(sc)
        end
        @test dirname(dirname(relocated)) == dir
        @test basename(relocated) != basename(defaulted)
    end
end

@testitem "slic: stan_instantiate follows model edits on a shared explicit path" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports] begin
    # Same explicit `path`, model changes between calls (param rename): the
    # on-disk source must follow the NEW model — never silently compile and
    # sample the stale program.
    v1 = @slic (; y = [1.0, 2.0]) begin
        logitp ~ std_normal()
        y ~ normal(logitp, 1.0)
    end
    v2 = @slic (; y = [1.0, 2.0]) begin
        eta ~ std_normal()
        y ~ normal(eta, 1.0)
    end
    mktempdir() do dir
        path = joinpath(dir, "evolving.stan")
        p1 = instantiate(v1; path=path)
        @test read(path, String) == stan_code(v1)
        @test BridgeStan.param_names(p1.model) == ["logitp"]
        # Same path, changed model, previous build already loaded in this
        # session: the file follows the new model and the compiled problem is
        # the NEW program, loaded from its immutable artifact.
        p2 = @test_logs (:warn, r"overwriting stale Stan source") instantiate(v2; path=path)
        @test read(path, String) == stan_code(v2)
        @test BridgeStan.param_names(p2.model) == ["eta"]
        # Identical source must resolve the same NEW artifact on every call.
        p2_again = instantiate(v2; path=path)
        @test BridgeStan.param_names(p2_again.model) == ["eta"]
        # An existing source alias follows the model even before it has ever
        # been passed to instantiate; compilation still uses immutable storage.
        other = joinpath(dir, "other.stan")
        write(other, stan_code(v1))
        p3 = @test_logs (:warn, r"overwriting stale Stan source") instantiate(v2; path=other)
        @test read(other, String) == stan_code(v2)
        @test BridgeStan.param_names(p3.model) == ["eta"]
    end
end

@testitem "slic: declared unbound observations emit a _gen twin covered by :predict" tags=[:slic, :descriptor, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # Snag `unbound-observat-d32ac924` (BRM's one prior spelling: the response
    # column omitted). An unbound `z ~ family(…)` is syntactically identical
    # to a prior, so the producer DECLARES it
    # (`StanBlocks.SlicModel(body, data, mod, (:z,))`); the compiler then emits
    # the same `<obs>_gen` twin a bound observation has — aliasing the one
    # forward-simulated draw, with NO `_likelihood` (pointwise needs observed
    # values) — and the descriptor covers it under `:predict`. The emitted
    # programs' stanc acceptance is pinned by the companion `:stanc` item.
    mixed_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0], y = [0.1, 0.8, 1.7, 2.6]) begin
        mu = x .* 1.0
        sigma_y ~ exponential(1.0)
        sigma_z ~ exponential(1.0)
        y ~ normal(mu, sigma_y)
        z ~ normal(mu, sigma_z)
    end
    declare(model, observations) =
        StanBlocks.SlicModel(model.model, model.data, model.mod, observations)

    # Without the declaration the status quo holds exactly: `z`
    # forward-simulates under its own name (`:derived`) and `:predict` covers
    # the bound twin only. Nothing is inferred.
    plain_code = stan_code(mixed_base)
    @test !occursin("z_gen", plain_code)
    plain_d = stan_descriptor(mixed_base; name = :mixed_plain)
    plain_outs = Dict(o.name => o for o in plain_d.outputs)
    @test plain_outs[:z].generative == :derived
    @test stan_operation(plain_d, :predict).outputs == (:y_gen,)

    # Declared: the twin aliases the draw, joins `:predict`, and no
    # `_likelihood` appears; priors (`sigma_z`) correctly stay twinless.
    mixed = declare(mixed_base, (:z,))
    mixed_code = stan_code(mixed)
    @test occursin(r"vector\[x_n\] z_gen = z;", mixed_code)
    @test !occursin("z_likelihood", mixed_code)
    @test !occursin("sigma_z_gen", mixed_code)
    mixed_d = stan_descriptor(mixed; name = :mixed_declared)
    mixed_outs = Dict(o.name => o for o in mixed_d.outputs)
    @test mixed_outs[:z_gen].kind == :generated_quantity
    @test mixed_outs[:z_gen].generative == :draw
    @test mixed_outs[:z_gen].source == :z
    @test mixed_outs[:z_gen].size == mixed_outs[:z].size
    @test stan_operation(mixed_d, :predict).outputs == (:y_gen, :z_gen)
    @test stan_operation(mixed_d, :pointwise_loglik).outputs == (:y_likelihood,)
    @test :fit in [op.name for op in mixed_d.operations]

    # Fully unconditioned (prior) program: empty `parameters`, no `:fit`, no
    # `:pointwise_loglik` — but the twin and `:predict` appear.
    prior_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
    end
    prior = declare(prior_base, (:y,))
    prior_code = stan_code(prior)
    @test occursin(r"parameters\s*\{\s*\}", prior_code)
    @test occursin(r"vector\[x_n\] y_gen = y;", prior_code)
    @test !occursin("y_likelihood", prior_code)
    prior_d = stan_descriptor(prior; name = :prior_declared)
    @test [op.name for op in prior_d.operations] ==
        [:transpile, :instantiate, :predict]
    @test stan_operation(prior_d, :predict).outputs == (:y_gen,)

    # A declared stem that IS bound takes the ordinary bound path (twin +
    # `_likelihood`); the declaration is ignored, never duplicated.
    bound = declare(mixed_base, (:y, :z))
    bound_code = stan_code(bound)
    @test length(collect(eachmatch(r"y_gen", bound_code))) == 1
    @test occursin("y_likelihood", bound_code)
    bound_d = stan_descriptor(bound; name = :bound_declared)
    @test stan_operation(bound_d, :predict).outputs == (:y_gen, :z_gen)

    # A declared stem that stays a sampled parameter (it feeds a bound
    # likelihood) gets no twin: posterior draws of it come from the sampler.
    latent_base = @slic (; x = [1.0, 2.0], w = [0.5, 1.5]) begin
        mu = x .* 1.0
        z ~ normal(mu, 1.0)
        w ~ normal(z, 0.5)
    end
    latent = declare(latent_base, (:z,))
    latent_code = stan_code(latent)
    @test !occursin("z_gen", latent_code)
    latent_d = stan_descriptor(latent; name = :latent_declared)
    latent_outs = Dict(o.name => o for o in latent_d.outputs)
    @test latent_outs[:z].kind == :parameter
    @test stan_operation(latent_d, :predict).outputs == (:w_gen,)

    # Chained unbound observations both twin, and the downstream twin reads
    # the draw (the bare symbol must stay emitted).
    chain_base = @slic (; x = [1.0, 2.0]) begin
        mu = x .* 1.0
        z ~ normal(mu, 1.0)
        w ~ normal(z, 0.5)
    end
    chain = declare(chain_base, (:z, :w))
    chain_code = stan_code(chain)
    @test occursin(r"z_gen = z;", chain_code)
    @test occursin(r"w_gen = w;", chain_code)
    chain_d = stan_descriptor(chain; name = :chain_declared)
    @test stan_operation(chain_d, :predict).outputs == (:z_gen, :w_gen)

    # A declared stem with no `~` statement is silently ignored.
    dangling = declare(mixed_base, (:nope,))
    @test !occursin("nope_gen", stan_code(dangling))
    dangling_d = stan_descriptor(dangling; name = :dangling_declared)
    @test stan_operation(dangling_d, :predict).outputs == (:y_gen,)

    # The declaration survives re-data and `Base.merge` (unioned); fixing a
    # name removes its statement, so the fixed stem drops out.
    @test mixed(; x = [-1.0, 0.0, 1.0, 2.0]).observations == (:z,)
    other = declare(prior_base, (:w,))
    @test Set(Base.merge(mixed, other).observations) == Set([:z, :w])
    @test Base.merge(mixed, (; z = [1.0, 2.0, 3.0, 4.0])).observations == ()
    # A bare `Symbol` declares one stem; anything else fails loudly.
    @test declare(mixed_base, :z).observations == (:z,)
    @test_throws "must be `Symbol`s" declare(mixed_base, ("z",))

    # A user variable colliding with the twin fails fast at trace time naming
    # the twin — instead of a duplicate Stan declaration only stanc rejects.
    collide_base = @slic (; x = [1.0, 2.0]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        z ~ normal(mu, sigma)
        z_gen = mu .* sigma
    end
    collide = declare(collide_base, (:z,))
    @test_throws "Cannot emit the compiler-owned twin `z_gen`" stan_code(collide)

    # The same fail-fast rule guards the bound twins uniformly: a user
    # generated-quantity colliding with either twin errors at trace time.
    bound_gen_collide = @slic (; x = [1.0, 2.0], y = [0.5, 1.5]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
        y_gen = mu .* sigma
    end
    @test_throws "Cannot emit the compiler-owned twin `y_gen`" stan_code(bound_gen_collide)
    bound_lik_collide = @slic (; x = [1.0, 2.0], y = [0.5, 1.5]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
        y_likelihood = mu .* sigma
    end
    @test_throws "Cannot emit the compiler-owned twin `y_likelihood`" stan_code(bound_lik_collide)
end

@testitem "slic: declared unbound twins stanc-compile" tags=[:slic, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    # Stanc acceptance for the programs the companion `:predict` item pins
    # (kept separate so the transpile/descriptor pins run on the portable CI
    # job, which skips `:stanc`).
    declare(model, observations) =
        StanBlocks.SlicModel(model.model, model.data, model.mod, observations)
    mixed_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0], y = [0.1, 0.8, 1.7, 2.6]) begin
        mu = x .* 1.0
        sigma_y ~ exponential(1.0)
        sigma_z ~ exponential(1.0)
        y ~ normal(mu, sigma_y)
        z ~ normal(mu, sigma_z)
    end
    @test stanc_compiles(declare(mixed_base, (:z,)))
    prior_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
    end
    @test stanc_compiles(declare(prior_base, (:y,)))
    chain_base = @slic (; x = [1.0, 2.0]) begin
        mu = x .* 1.0
        z ~ normal(mu, 1.0)
        w ~ normal(z, 0.5)
    end
    @test stanc_compiles(declare(chain_base, (:z, :w)))
end

@testitem "slic: declared unbound twins execute through :predict" tags=[:slic, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # End-to-end companion to the `:predict` item above: the declared twin is
    # served through the standard operation like any bound twin. Mirrors the
    # `:predict` execution shape of "descriptor operations execute through
    # BridgeStan" (NOT run on hosts without the BridgeStan toolchain; the
    # stan CI job covers it).
    mixed_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0], y = [0.1, 0.8, 1.7, 2.6]) begin
        mu = x .* 1.0
        sigma_y ~ exponential(1.0)
        sigma_z ~ exponential(1.0)
        y ~ normal(mu, sigma_y)
        z ~ normal(mu, sigma_z)
    end
    mixed = StanBlocks.SlicModel(
        mixed_base.model, mixed_base.data, mixed_base.mod, (:z,))
    d = stan_descriptor(mixed; name = :mixed_predict_exec)

    prob = stan_execute(d, :fit)
    dim = LogDensityProblems.dimension(prob)
    @test isfinite(LogDensityProblems.logdensity(prob, zeros(dim)))

    pred = stan_execute(d, :predict; problem = prob, draws = zeros(dim), seed = 1234)
    @test keys(pred) == (:y_gen, :z_gen)
    @test length(pred.z_gen) == 4
    @test all(isfinite, pred.z_gen)
    multi = stan_execute(d, :predict; problem = prob, draws = zeros(dim, 3), seed = 7)
    @test size(multi.z_gen) == (4, 3)

    # Fixed_param (fully unconditioned) program: `:predict` draws the twin
    # over an empty parameter vector, like the §34 manual recipe.
    prior_base = @slic (; x = [-1.0, 0.0, 1.0, 2.0]) begin
        mu = x .* 1.0
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
    end
    prior = StanBlocks.SlicModel(
        prior_base.model, prior_base.data, prior_base.mod, (:y,))
    pd = stan_descriptor(prior; name = :prior_predict_exec)
    pprob = stan_execute(pd, :instantiate)
    @test LogDensityProblems.dimension(pprob) == 0
    ppred = stan_execute(pd, :predict; problem = pprob, draws = Float64[], seed = 5)
    @test keys(ppred) == (:y_gen,)
    @test length(ppred.y_gen) == 4
    @test all(isfinite, ppred.y_gen)
end

"""
Verify a plate-local alias preserves the per-cell size of a vector-valued UDF.
"""
@testitem "slic: plate-local alias retains ragged UDF result size" tags=[:slic, :plate, :ragged, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    @deffun si_alias_cell(reads::int[n])::vector[max(reads)] = rep_vector(1.0, max(reads))

    data = (; reads = [[1, 2], [1, 2, 3]], y = [1.0, 1.0])
    aliased = @slic (; data...) begin
        out ~ plate(reads, y; outer = (2,)) do cell_reads, cell_y
            local_reads = cell_reads
            conc = si_alias_cell(local_reads)
            cell_y ~ normal(conc[1], 1.0)
            conc[2]
        end
    end
    direct = @slic (; data...) begin
        out ~ plate(reads, y; outer = (2,)) do cell_reads, cell_y
            conc = si_alias_cell(cell_reads)
            cell_y ~ normal(conc[1], 1.0)
            conc[2]
        end
    end
    chained = @slic (; data...) begin
        out ~ plate(reads, y; outer = (2,)) do cell_reads, cell_y
            local_reads = cell_reads
            again = local_reads
            conc = si_alias_cell(again)
            cell_y ~ normal(conc[1], 1.0)
            conc[2]
        end
    end
    @test stanc_compiles(direct)
    @test stanc_compiles(aliased)
    @test stanc_compiles(chained)
    code = stan_code(aliased)
    @test code == stan_code(direct)
    @test code == stan_code(chained)
    @test occursin(r"out_conc\b", code)
    @test !occursin("matrix[max(out_local_reads)", stan_block(code, "transformed data"))

    # Keep the public do-block spelling too: the cell parameter may have the
    # same name as its outer iterable, so the size resolver must preserve the
    # outer binding while following the local alias.
    shadowed_alias = @slic data begin
        out ~ plate(reads, y; outer = (2,)) do reads, y
            local_reads = reads
            conc = si_alias_cell(local_reads)
            y ~ normal(conc[1], 1.0)
            conc[2]
        end
    end
    shadowed_direct = @slic data begin
        out ~ plate(reads, y; outer = (2,)) do reads, y
            conc = si_alias_cell(reads)
            y ~ normal(conc[1], 1.0)
            conc[2]
        end
    end
    @test stanc_compiles(shadowed_alias)
    @test stanc_compiles(shadowed_direct)
    @test stan_code(shadowed_alias) == stan_code(shadowed_direct)
    @test stan_code(shadowed_alias) == code
end

"""
Verify `slic: an observation samples data, not a name defined by =`.

Snag `plate-observatio-2b5c02f8`: `a = y; a ~ dist(…)` — observing a name the same
body defines with `=` — compiled at model scope and aborted with an internal
"transformed fill target" error inside a plate cell. A plate cell now refuses any
such name, and model scope refuses a pure alias (`a = y`, `a = y[i]`), each with
an error naming the direct spelling. Model scope still observes transformed data
(`log_y = log(y); log_y ~ …`), the idiom the posteriordb ports use. An observation must sample the data
itself, so that omitting the data turns the same model into a prior simulation;
a name defined by `=` has nothing to draw (user feedback on decision
`2026-10-12T14-27-45-196-00nwka8`). The direct spellings, and the prior
simulation they give with the data omitted, are unchanged.
"""
@testitem "slic: an observation samples data, not a name defined by =" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    ys = [[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]]

    # refused: a `~` on a name defined by `=` cannot become a prior draw when its
    # data is omitted (snag plate-observatio-2b5c02f8; user feedback on decision
    # 2026-10-12T14-27-45-196-00nwka8).
    @test_throws "which this model defines as `a = y`" stan_code(@slic((; y = [1.0, 2.0]), begin
        s ~ exponential(1.0)
        a = y
        a ~ normal(0.0, s)
    end))
    @test_throws "observe the data `a` is computed from instead" stan_code(@slic((; y = [1.0, 2.0, 3.0]), begin
        sigma ~ exponential(1.0)
        out ~ plate(y; outer = 3) do yi
            t ~ normal(0.0, 1.0)
            a = 2.0 * yi
            a ~ normal(t, sigma)
            t
        end
    end))
    # Model scope still observes transformed data (`log_y = log(y); log_y ~ …`,
    # the Stan idiom the posteriordb ports use); only a pure alias is refused there.
    @test stanc_compiles(@slic((; y = [1.0, 2.0]), begin
        s ~ exponential(1.0)
        log_y = log.(y)
        log_y ~ normal(0.0, s)
    end))
    @test_throws "write `y ~ …` instead" stan_code(@slic((; y = [1.0, 2.0]), begin
        s ~ exponential(1.0)
        a::vector[2] = y
        a[1] ~ normal(0.0, s)
    end))
    @test_throws "which this plate cell defines as `a = yi`" stan_code(@slic((; y = [1.0, 2.0, 3.0]), begin
        sigma ~ exponential(1.0)
        out ~ plate(y; outer = 3) do yi
            t ~ normal(0.0, 1.0)
            a = yi
            a ~ normal(t, sigma)
            t
        end
    end))
    @test_throws "write `ys[i] ~ …` instead" stan_code(@slic((; ts, ys, nsub = 3), begin
        sigma ~ exponential(1.0)
        @plate for i in 1:nsub
            b ~ normal(0.0, 1.0)
            m::typeof(ts[i]) = b .* ts[i]
            obs = ys[i]
            obs ~ normal(m, sigma)
            pred[i] = m
        end
    end))
    alias_sub = @slic begin
        a = y
        a ~ normal(mu, 1.0)
    end
    @test_throws "write `y ~ …` instead" stan_code(@slic((; yy = [1.0, 2.0]), begin
        mu ~ normal(0.0, 1.0)
        r ~ alias_sub(; y = yy, mu)
    end))

    # The direct spelling, and the prior simulation it becomes without the data.
    direct(d) = @slic d begin
        sigma ~ exponential(1.0)
        @plate for i in 1:nsub
            b ~ normal(0.0, 1.0)
            m::typeof(ts[i]) = b .* ts[i]
            ys[i] ~ normal(m, sigma)
            pred[i] = m
        end
    end
    @test stanc_compiles(direct((; ts, ys, nsub = 3)))
    let prior = direct((; ts, nsub = 3)), d = stan_descriptor(prior)
        @test stanc_compiles(prior)
        @test isempty([o.name for o in d.outputs if o.kind == :parameter])
    end
end

"""
Verify `slic: @plate for over eachindex(x) iterates the index range`.

`@plate for i in eachindex(x)` used to treat `eachindex(x)` as a container of
elements, so `i` was an element and the loop's own index a hidden
`plate_i__pl_<id>`. A fill `out[i] = …` was then rejected as written away from the
loop index, with an error asking for that hidden name. `eachindex(x)` now lowers
to the index range `1:length(x)`, so `i` is the loop index.
"""
@testitem "slic: @plate for over eachindex(x) iterates the index range" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    scalar = @slic (; y = [1.0, 2.0, 3.0]) begin
        sigma ~ exponential(1.0)
        @plate for i in eachindex(y)
            t ~ normal(0.0, 1.0)
            y[i] ~ normal(t, sigma)
            out[i] = 2 * t
        end
    end
    ranged = @slic (; y = [1.0, 2.0, 3.0]) begin
        sigma ~ exponential(1.0)
        @plate for i in 1:length(y)
            t ~ normal(0.0, 1.0)
            y[i] ~ normal(t, sigma)
            out[i] = 2 * t
        end
    end
    @test stanc_compiles(scalar)
    @test stan_code(scalar) == stan_code(ranged)
    @test occursin("for(i in 1:num_elements(y))", stan_block(stan_code(scalar), "model"))

    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    ys = [[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]]
    ragged = @slic (; ts, ys) begin
        sigma ~ exponential(1.0)
        @plate for i in eachindex(ys)
            b ~ normal(0.0, 1.0)
            m::typeof(ts[i]) = b .* ts[i]
            ys[i] ~ normal(m, sigma)
            pred[i] = m
        end
    end
    @test stanc_compiles(ragged)
end

"""
Verify `slic: a plate cell ending in a statement collects no result`.

Snag `result-less-do-f-3076f098` (a downstream regression DSL): a cell that only
observes had no `plate` do-form spelling, because the body had to end in a
value. The consumer collected a prediction nothing read, which added a
generated-quantities copy of every per-observation value. A cell whose last
line is a `~`/`=` statement, or `nothing`, now collects no result: the plate
LHS only namespaces the cell's fresh bindings and is neither declared nor bound.
"""
@testitem "slic: a plate cell ending in a statement collects no result" tags=[:slic, :plate, :ragged, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
    resultless = @slic (; y) begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
    end
    explicit_nothing = @slic (; y) begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
            nothing
        end
    end
    collected = @slic (; y) begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
            t
        end
    end
    code = stan_code(resultless)
    @test stanc_compiles(resultless)
    @test occursin(r"vector\[6\] theta_t;", stan_block(code, "parameters"))
    @test !occursin(r"\btheta\b", code)
    @test stan_code(explicit_nothing) == code
    # The collecting spelling differs only by the result's declaration and fill.
    @test code == replace(stan_code(collected),
        r"\n *vector\[6\] theta;" => "",
        r"\n *theta\[plate_i__pl_\d+\] = theta_t\[plate_i__pl_\d+\];" => "")

    ts = [[0.5, 0.7, 0.9], [0.4, 0.6], [0.3, 0.8, 1.0, 1.2]]
    ys = [[0.6, 0.8, 1.0], [0.5, 0.7], [0.4, 0.9, 1.1, 1.3]]
    ragged_resultless = @slic (; ts, ys) begin
        sigma ~ exponential(1.0)
        cp ~ plate(ts, ys) do t, yobs
            b ~ normal(0.0, 1.0)
            m = b .* t
            yobs ~ normal(m, sigma)
        end
    end
    ragged_collected = @slic (; ts, ys) begin
        sigma ~ exponential(1.0)
        cp ~ plate(ts, ys) do t, yobs
            b ~ normal(0.0, 1.0)
            m = b .* t
            yobs ~ normal(m, sigma)
            m
        end
    end
    @test stanc_compiles(ragged_resultless)
    let d = stan_descriptor(ragged_resultless), with = stan_descriptor(ragged_collected)
        # Only the unread collected copy of every prediction disappears.
        @test :cp in [o.name for o in with.outputs]
        @test [o.name for o in d.outputs] == [o.name for o in with.outputs if o.name !== :cp]
        @test only(o for o in d.outputs if o.name === :cp_m).segments == [3, 5, 9]
        @test [op.name for op in d.operations] == [op.name for op in with.operations]
    end

    # Prior-only: the whole result-less plate lowers to generated quantities.
    let prior = @slic((; n = 6), begin
            sigma ~ normal(0, 1; lower = 0)
            theta ~ plate(; outer = n) do i
                t ~ normal(0, 1)
                u ~ normal(t, sigma)
                v = 2 * u
            end
        end), pcode = stan_code(prior)
        @test stanc_compiles(prior)
        @test !occursin(r"\w", stan_block(pcode, "parameters"))
        @test occursin(r"vector\[n\] theta_u;", stan_block(pcode, "generated quantities"))
        @test occursin(r"vector\[n\] theta_v;", stan_block(pcode, "generated quantities"))
        @test !occursin(r"\btheta\b", pcode)
    end

    # Inside a called sub-model, the namespace composes with the sub-model's.
    obs_only = @slic begin
        obs ~ plate(yy; outer = n) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, s)
        end
    end
    let m = @slic((; y), begin
            sigma ~ normal(0, 1; lower = 0)
            node ~ obs_only(; yy = y, n = 6, s = sigma)
        end)
        @test stanc_compiles(m)
        @test occursin(r"vector\[6\] node_obs_t;", stan_block(stan_code(m), "parameters"))
    end

    # refused: a typed result LHS names a collected type, and a result-less
    # cell collects nothing.
    @test_throws "so collects no result. Drop the annotation" stan_code(@slic((; y), begin
        sigma ~ normal(0, 1; lower = 0)
        theta::vector[6] ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
    end))
    # refused: the LHS of a result-less plate binds nothing to read, like the
    # LHS of a sub-model without `return`; the error names the reason.
    @test_throws "names a plate whose cell collects no result" stan_code(@slic((; y), begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
        w ~ normal(sum(theta), 1.0)
    end))
    # refused: one name, one plate (decision `0oim59p`). The name labels the
    # carriers of its cell bindings, so a second plate under it is a rebinding,
    # as a second collecting `theta ~ plate(…)` is — whatever the cells bind.
    @test_throws "`theta` already names an earlier plate" stan_code(@slic((; y, z = y), begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
        theta ~ plate(z; outer = 6) do zi
            t ~ normal(0, 1)
            zi ~ normal(t, sigma)
        end
    end))
    @test_throws "`theta` already names an earlier plate" stan_code(@slic((; y, z = y), begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
        theta ~ plate(z; outer = 6) do zi
            u ~ normal(0, 1)
            zi ~ normal(u, sigma)
        end
    end))
    @test_throws "`theta` already names an earlier plate" stan_code(@slic((; y, z = y), begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
        end
        theta ~ plate(z; outer = 6) do zi
            u ~ normal(0, 1)
            zi ~ normal(u, sigma)
            u
        end
    end))
    # A sub-model called twice names two plates (`node1_obs`, `node2_obs`).
    let m = @slic((; y), begin
            sigma ~ normal(0, 1; lower = 0)
            node1 ~ obs_only(; yy = y, n = 6, s = sigma)
            node2 ~ obs_only(; yy = y, n = 6, s = sigma)
        end), params = stan_block(stan_code(m), "parameters")
        @test stanc_compiles(m)
        @test occursin(r"vector\[6\] node1_obs_t;", params)
        @test occursin(r"vector\[6\] node2_obs_t;", params)
    end
end

"""
Verify `slic: a bound carrier name gets a numbered suffix`.

StanBlocks todo `1nws1vv`: the names the compiler makes up for a plate can
collide although the author's names do not. Two array-less `@plate for i`
loops both namespace their locals and hoisted invariants under `loop_i`; a data
input `theta_t` takes the carrier of plate `theta`'s cell binding `t`. A bound
name now gets a numbered suffix (`loop_i_t_2`), and the names of a model
without a collision are unchanged.
"""
@testitem "slic: a bound carrier name gets a numbered suffix" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
    two_loops = @slic (; y, z = y) begin
        sigma ~ normal(0, 1; lower = 0)
        @plate for i in 1:6
            t ~ normal(0, 1)
            y[i] ~ normal(t, sigma)
        end
        @plate for i in 1:6
            t ~ normal(0, 1)
            z[i] ~ normal(t, sigma)
        end
    end
    @test stanc_compiles(two_loops)
    let code = stan_code(two_loops), params = stan_block(code, "parameters")
        @test occursin(r"vector\[6\] loop_i_t;", params)
        @test occursin(r"vector\[6\] loop_i_t_2;", params)
        @test occursin("z[i] ~ normal(loop_i_t_2[i], sigma);", code)
    end
    # Without the second loop, the first keeps its name.
    @test occursin(r"vector\[6\] loop_i_t;", stan_code(@slic((; y), begin
        sigma ~ normal(0, 1; lower = 0)
        @plate for i in 1:6
            t ~ normal(0, 1)
            y[i] ~ normal(t, sigma)
        end
    end)))

    carrier_named_data = @slic (; y, theta_t = y) begin
        sigma ~ normal(0, 1; lower = 0)
        theta ~ plate(y; outer = 6) do yi
            t ~ normal(0, 1)
            yi ~ normal(t, sigma)
            t
        end
    end
    @test stanc_compiles(carrier_named_data)
    @test occursin(r"vector\[6\] theta_t_2;", stan_block(stan_code(carrier_named_data), "parameters"))

    # Hoisted invariants share the namespace too: `loop_i__pl_inv1` twice
    # was an internal assertion failure.
    hoisted = @slic (; y, z = y, a = 0.5) begin
        sigma ~ normal(0, 1; lower = 0)
        @plate for i in 1:6
            t ~ normal(exp(a), 1)
            y[i] ~ normal(t, sigma)
        end
        @plate for i in 1:6
            u ~ normal(log1p(a), 1)
            z[i] ~ normal(u, sigma)
        end
    end
    @test stanc_compiles(hoisted)
    let td = stan_block(stan_code(hoisted), "transformed data")
        @test occursin("loop_i__pl_inv1 = exp(a);", td)
        @test occursin("loop_i__pl_inv1_2 = log1p(a);", td)
    end

    # Nested loops are traced twice (the enclosing loop's discovery, then its
    # emit), and both traces must choose the same names: two sibling inner
    # loops keep distinct carriers, and an inner loop after a top-level one
    # over the same index takes the next name.
    Y = reshape(collect(1.0:12.0), 3, 4)
    siblings = @slic (; Y, Z = Y, a = 0.5) begin
        sigma ~ normal(0, 1; lower = 0)
        @plate for j in 1:4
            @plate for i in 1:3
                t ~ normal(exp(a), 1)
                Y[i, j] ~ normal(t, sigma)
            end
            @plate for i in 1:3
                t ~ normal(log1p(a), 1)
                Z[i, j] ~ normal(t, sigma)
            end
        end
    end
    @test stanc_compiles(siblings)
    let code = stan_code(siblings)
        @test occursin("loop_i_t[i, j] ~ normal(loop_i__pl_inv1[j], 1);", code)
        @test occursin("Y[i, j] ~ normal(loop_i_t[i, j], sigma);", code)
        @test occursin("loop_i_t_2[i, j] ~ normal(loop_i__pl_inv1_2[j], 1);", code)
        @test occursin("Z[i, j] ~ normal(loop_i_t_2[i, j], sigma);", code)
    end
    after_top_level = @slic (; y = [0.1, 0.2, 0.3], Y) begin
        sigma ~ normal(0, 1; lower = 0)
        @plate for i in 1:3
            t ~ normal(0, 1)
            y[i] ~ normal(t, sigma)
        end
        @plate for j in 1:4
            @plate for i in 1:3
                t ~ normal(0, 1)
                Y[i, j] ~ normal(t, sigma)
            end
        end
    end
    @test stanc_compiles(after_top_level)
    let params = stan_block(stan_code(after_top_level), "parameters")
        @test occursin(r"vector\[3\] loop_i_t;", params)
        @test occursin(r"matrix\[3, 4\] loop_i_t_2;", params)
    end
end

"""
Verify `slic: deffun result size routed through a function-local`.

Snag `deffun-result-si-9d9eaab2` (a downstream per-cell read kernel): a
`@deffun` whose result size is spelled through a FUNCTION-LOCAL int
(`n_reads = max(op_read_idx); reads = rep_vector(0., 2 * n_reads)`)
transpiled clean but emitted invalid Stan — the local's bare name escaped
into the caller's storage declaration (`matrix[(2 * n_reads), N]`, which
stanc rejects with `Identifier "n_reads" not in scope`), and the plate read
the index-free size as cell-invariant so it promoted a FIXED `matrix[K, N]`
instead of ragged memory. The inferred return type now substitutes each
body-local def back to the arguments before it escapes (so the plate sees
exactly what the arg-spelled sibling spells), and refuses loudly — naming
the local and the function — when a size cannot be expressed in arguments
(a reassigned/loop-carried local).
"""
@testitem "slic: deffun result size routed through a function-local" tags=[:slic, :plate, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block

    @deffun begin
        si_read_cell(op_read_idx::int[n_ops], x::vector[n_ops]) = begin
            n_reads = max(op_read_idx)
            reads = rep_vector(0., 2 * n_reads)
            for j in 1:n_ops
                reads[n_reads + op_read_idx[j]] = x[j]
            end
            reads
        end
        si_read_cell_direct(op_read_idx::int[n_ops], x::vector[n_ops]) = begin
            n_reads = max(op_read_idx)
            reads = rep_vector(0., 2 * max(op_read_idx))
            for j in 1:n_ops
                reads[n_reads + op_read_idx[j]] = x[j]
            end
            reads
        end
        si_read_cell_chain(op_read_idx::int[n_ops], x::vector[n_ops]) = begin
            n_reads = max(op_read_idx)
            m = 2 * n_reads
            reads = rep_vector(0., m)
            for j in 1:n_ops
                reads[n_reads + op_read_idx[j]] = x[j]
            end
            reads
        end
        si_read_cell_reassign(op_read_idx::int[n_ops], x::vector[n_ops]) = begin
            a = 1
            for j in 1:n_ops
                a = a + 1
            end
            y = rep_vector(0., a)
            y
        end
    end

    D = (; read_idx = [[1, 2], [2, 1, 2]], xs = [[1.0, 2.0], [3.0, 1.0, 2.0]])
    local_model = @slic (; D...) begin
        pk_reads ~ plate(read_idx, xs; outer = length(read_idx)) do ridx, xv
            pr = si_read_cell(ridx, xv)
            pr
        end
    end
    @test transpiles(local_model)
    @test stanc_compiles(local_model)
    code = stan_code(local_model)
    # The plate sizes storage from the local's DEFINITION (`2 * max(...)`
    # over the cell slice) and promotes ragged memory — never the bare
    # local, never a fixed matrix.
    @test occursin(r"__pl_len\[plate_i\w+\] = \(2 \* max\(read_idx", code)
    @test occursin(
        r"vector\[sum\(pk_reads_pr__pl_len\)\] pk_reads_pr\b", code,
    )
    td = stan_block(code, "transformed data")
    @test !occursin("matrix[", td)
    @test !occursin("n_reads", td)
    # The emitted Stan function itself still uses the local — substitution
    # applies to the escaping result size, not to the function body.
    fns = stan_block(code, "functions")
    @test occursin("int n_reads = max(op_read_idx);", fns)
    @test occursin("vector[(2 * n_reads)] reads", fns)

    # The local-spelled cell emits byte-identical plate storage to the
    # arg-spelled sibling (modulo the UDF name): the fix converges on the
    # documented workaround, it does not invent a second lowering.
    sib_model = @slic (; D...) begin
        pk_reads ~ plate(read_idx, xs; outer = length(read_idx)) do ridx, xv
            pr = si_read_cell_direct(ridx, xv)
            pr
        end
    end
    @test transpiles(sib_model)
    @test stanc_compiles(sib_model)
    sib_td = stan_block(stan_code(sib_model), "transformed data")
    @test replace(td, "si_read_cell" => "READCELL") ==
          replace(sib_td, "si_read_cell_direct" => "READCELL")

    # A size routed through a CHAIN of locals resolves transitively.
    chain_model = @slic (; D...) begin
        pk_reads ~ plate(read_idx, xs; outer = length(read_idx)) do ridx, xv
            pr = si_read_cell_chain(ridx, xv)
            pr
        end
    end
    @test transpiles(chain_model)
    @test stanc_compiles(chain_model)
    @test occursin(r"__pl_len\[plate_i\w+\] = \(2 \* max\(read_idx", stan_code(chain_model))

    # The same substitution applies outside a plate: a top-level caller's
    # declaration carries the arg-expressed size.
    top_model = @slic (; ridx = [1, 2], xv = [1.0, 2.0]) begin
        pr = si_read_cell(ridx, xv)
        s = sum(pr)
        s ~ normal(0.0, 1.0)
    end
    @test transpiles(top_model)
    @test stanc_compiles(top_model)
    @test occursin("vector[(2 * max(ridx))] pr = si_read_cell(ridx, xv);", stan_code(top_model))

    # A size routed through a REASSIGNED local cannot be expressed in the
    # arguments: refuse loudly, naming the local and the function.
    re_model = @slic (; D...) begin
        pk_reads ~ plate(read_idx, xs; outer = length(read_idx)) do ridx, xv
            pr = si_read_cell_reassign(ridx, xv)
            pr
        end
    end
    threw, msg = let
        t = false
        m = ""
        try
            stan_code(re_model)
        catch e
            t = true
            m = sprint(showerror, e)
        end
        t, m
    end
    @test threw
    @test occursin("function-local `a`", msg)
    @test occursin("si_read_cell_reassign", msg)
end

"""
Value families (`ValueFamily`/`ValueUDF`, snag `value-based-dist-5d5cd3ab`)
carry the distribution triad as data: no `Core.eval`, no Julia methods, no
module bindings. The twin below is built TWICE from ONE quoted def source —
once through `@deffun` (scaffolding eval, what values replace) and once
through the value constructor — and both must emit identical Stan.
"""
@testitem "slic: value families lower without method registration" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, eval_state
    vd = :(@lhs @lpxf tw_hetero_lpdf(x::vector[n], mu::vector[n])::real = begin
        if minimum(x) < 0
            return negative_infinity()
        end
        normal_lpdf(x[1], mu[1], 1.0) + exponential_lpdf(x[2], 1.0)
    end)
    vp = :(tw_hetero_lpdfs(x::vector[n], mu::vector[n])::vector[n] = begin
        out::vector[n]
        out[1] = normal_lpdf(x[1], mu[1], 1.0)
        out[2] = exponential_lpdf(x[2], 1.0)
        out
    end)
    vr = :(tw_hetero_rng(vector[n], mu::vector[n])::vector[n] = begin
        out::vector[n]
        out[1] = abs(normal_rng(mu[1], 1.0))
        out[2] = exponential_rng(1.0)
        out
    end)
    # Scaffolding twin: the method-registration surface, eval'd here so the
    # value path is measured against identical bodies. Everything below the
    # twin setup runs without defining a method (asserted via world age).
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        $vd
        $vp
        $vr
    end))
    Core.eval(@__MODULE__, :(StanBlocks.autokwargs(
        ::StanBlocks.CanonicalExpr{typeof(tw_hetero)}) = (; lower=0.0)))
    vfam = ValueFamily(:tw_hetero, :lpdf, vd, vp, vr, @__MODULE__; support=(; lower=0.0))

    base_body = :(begin
        tau::vector[n]
        y ~ normal(sum(tau), 1.0)
        return tau
    end)
    data = Dict{Symbol,Any}(:y => 0.5, :mu => [0.0, 0.0])
    m_fn = Base.merge(
        StanBlocks.SlicModel(base_body, data, @__MODULE__), :(tau ~ tw_hetero(mu)))(; n=2)
    m_val = Base.merge(StanBlocks.SlicModel(base_body, data, @__MODULE__),
        Expr(:call, :~, :tau, Expr(:call, vfam, :mu)))(; n=2)
    code_fn = stan_code(stan_model(m_fn))
    code_val = stan_code(stan_model(m_val))

    # One native parameter declaration with intrinsic support (the BRM H1 shape).
    @test occursin("vector<lower=0.0>[n] tau;", stan_block(code_val, "parameters"))
    @test occursin("tau ~ tw_hetero(mu);", stan_block(code_val, "model"))
    @test occursin("real tw_hetero_lpdf(", code_val)
    # One body emits one Stan function whichever surface defines it (modulo
    # the value provenance comments).
    strip_value_comments(code) =
        replace(code, r"^// value UDF .*\n"m => "")
    @test strip_value_comments(code_val) == code_fn
    # Descriptor parity: same outputs, operations, and definitions.
    d_fn, d_val = stan_descriptor(stan_model(m_fn)), stan_descriptor(stan_model(m_val))
    @test getproperty.(d_val.outputs, :name) == getproperty.(d_fn.outputs, :name)
    @test getproperty.(d_val.operations, :name) == getproperty.(d_fn.operations, :name)
    defkey(d) = Tuple([(x.name, x.signature) for x in d.definitions])
    @test defkey(d_val) == defkey(d_fn)

    # The no-eval proof: construction + tracing define no bindings or methods.
    # (Warmed once above so lazy init cannot pollute the snapshot. Snapshot
    # counts, not the world counter — ambient top-level evals bump the counter
    # on Julia 1.12+ without defining anything. Pre-bind the region's own
    # globals: top-level assignment creates bindings — including `s0` itself.)
    vfam2 = m_val2 = code_val2 = s1 = s0 = nothing
    s0 = eval_state(@__MODULE__, StanBlocks)
    vfam2 = ValueFamily(:tw_hetero, :lpdf, vd, vp, vr, @__MODULE__; support=(; lower=0.0))
    m_val2 = Base.merge(StanBlocks.SlicModel(base_body, data, @__MODULE__),
        Expr(:call, :~, :tau, Expr(:call, vfam2, :mu)))(; n=2)
    code_val2 = stan_code(stan_model(m_val2))
    s1 = eval_state(@__MODULE__, StanBlocks)
    @test s0 == s1
    @test code_val2 == code_val
end

@testitem "slic: value mixture overloads lower like @deffun" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    scal_d = :(tw_mix_lpdf(y::real, w::vector[K], a::real, b::real)::real =
        log_sum_exp([log(w[1]) + normal_lpdf(y, a, 1.0),
            log(w[2]) + normal_lpdf(y, b, 1.0)]))
    vec_d = :(tw_mix_lpdf(y::vector[n], w::vector[K], a::vector[n], b::vector[n])::real = begin
        rv = 0.0
        for i in 1:n
            rv = rv + tw_mix_lpdf(y[i], w, a[i], b[i])::real
        end
        rv
    end)
    vec_p = :(tw_mix_lpdfs(y::vector[n], w::vector[K], a::vector[n], b::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = tw_mix_lpdf(y[i], w, a[i], b[i])
        end
        rv
    end)
    dlg_p = :(tw_mix_lpdfs(args...) = tw_mix_lpdf(args...))
    scal_r = :(tw_mix_rng(w::vector[K], a::real, b::real)::real = a)
    vec_r = :(tw_mix_rng(vector[n], w::vector[K], a::vector[n], b::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = tw_mix_rng(w, a[i], b[i])
        end
        rv
    end)
    # Scaffolding twin (see the item above): same defs through `@deffun`.
    # Every density def of a value family is samplable (the role implies
    # `@lhs`), so the twin marks every samplable shape; the hooks register
    # once (`@lpxf` on one def). An unmarked `vec_d` would leave the vector
    # family call to the `anything` fallback — same Stan, but data-decl order
    # (and the sampled type) would differ from the value path by annotation,
    # not by implementation.
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $scal_d
        @lhs $vec_d
        $vec_p
        $dlg_p
        $scal_r
        $vec_r
    end))
    vfam = ValueFamily(:tw_mix, :lpdf, Any[scal_d, vec_d], Any[vec_p, dlg_p],
        Any[scal_r, vec_r], @__MODULE__)

    data_v = Dict{Symbol,Any}(:y => [0.1, -0.2], :w => [0.4, 0.6],
        :a => [0.0, 0.0], :b => [1.0, 1.0])
    mv_fn = StanBlocks.SlicModel(:(y ~ tw_mix(w, a, b)), data_v, @__MODULE__)
    mv_val = StanBlocks.SlicModel(
        Expr(:block, Expr(:call, :~, :y, Expr(:call, vfam, :w, :a, :b))), data_v, @__MODULE__)
    code_fn = stan_code(stan_model(mv_fn))
    code_val = stan_code(stan_model(mv_val))
    strip_value_comments(code) =
        replace(code, r"^// value UDF .*\n"m => "")
    @test strip_value_comments(code_val) == code_fn
    # Stan-native overloading: one label, scalar + vector definitions.
    @test count("real tw_mix_lpdf(", code_val) == 2
    @test occursin("tw_mix_vector_rng(", code_val)
    @test occursin("y ~ tw_mix(w, a, b);", code_val)

    # Scalar observations take the vararg pointwise delegation + scalar RNG.
    data_s = Dict{Symbol,Any}(:ys => 0.3, :w => [0.4, 0.6], :as => 0.0, :bs => 1.0)
    ms_fn = StanBlocks.SlicModel(:(ys ~ tw_mix(w, as, bs)), data_s, @__MODULE__)
    ms_val = StanBlocks.SlicModel(
        Expr(:block, Expr(:call, :~, :ys, Expr(:call, vfam, :w, :as, :bs))), data_s, @__MODULE__)
    code_s_fn = stan_code(stan_model(ms_fn))
    code_s_val = stan_code(stan_model(ms_val))
    @test strip_value_comments(code_s_val) == code_s_fn
    @test occursin("real ys_likelihood = tw_mix_lpdfs(ys, w, as, bs);", code_s_val)
    @test occursin("real ys_gen = tw_mix_rng(w, as, bs);", code_s_val)
end

@testitem "slic: value families support obs-only sizes" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block
    # The BRM whole-vector-prior shape: `n` lives ONLY on the observation
    # formal; the family call carries scalar args (length comes from the typed
    # LHS / `n` keyword). The `@lhs` reconstruct rule seeds obs sizes from a
    # missing-size placeholder instead of erroring (snag value-based-dist).
    vd = :(szprobe_lpdf(x::vector[n], mu::real)::real = normal_lpdf(x, mu, 1.0))
    vp = :(szprobe_lpdfs(x::vector[n], mu::real)::vector[n] = normal_lpdfs(x, mu, 1.0))
    vr = :(szprobe_rng(vector[n], mu::real)::vector[n] = normal_rng(vector[n], mu, 1.0))
    # Scaffolding twin (see the items above): same defs through `@deffun`.
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $vd
        $vp
        $vr
    end))
    vfam = ValueFamily(:szprobe, :lpdf, vd, vp, vr, @__MODULE__)

    data = Dict{Symbol,Any}(:y => [0.2, -0.3])
    lhs = Expr(:(::), :theta, :(vector[2]))
    body_fn = Expr(:block, Expr(:call, :~, lhs, :(szprobe(0.0; n=2))),
        :(y ~ normal(theta, 1.0)))
    body_val = Expr(:block,
        Expr(:call, :~, lhs,
            Expr(:call, vfam, Expr(:parameters, Expr(:kw, :n, 2)), 0.0)),
        :(y ~ normal(theta, 1.0)))
    code_fn = stan_code(stan_model(StanBlocks.SlicModel(body_fn, data, @__MODULE__)))
    code_val = stan_code(stan_model(StanBlocks.SlicModel(body_val, data, @__MODULE__)))
    @test occursin("vector[2] theta;", stan_block(code_val, "parameters"))
    @test occursin("theta ~ szprobe(0.0);", stan_block(code_val, "model"))
    strip_value_comments(code) =
        replace(code, r"^// value UDF .*\n"m => "")
    @test strip_value_comments(code_val) == code_fn
end

@testitem "slic: value families resolve by module binding; typeof dispatch" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    d = :(vbern_lpmf(y::int, theta::real)::real = bernoulli_lpmf(y, theta))
    p = :(vbern_lpmfs(y::int, theta::real)::real = bernoulli_lpmf(y, theta))
    r = :(vbern_rng(theta::real)::int = bernoulli_rng(theta))
    # Scaffolding only: bind the value so surface syntax resolves it. (The
    # product path splices values into generated ASTs and never evals.)
    Core.eval(@__MODULE__, :(const vbern = $(ValueFamily(:vbern, :lpmf, d, p, r, @__MODULE__))))
    code = stan_code(stan_model(StanBlocks.SlicModel(
        :(y ~ vbern(theta)), Dict{Symbol,Any}(:y => 1, :theta => 0.3), @__MODULE__)))
    @test occursin("int y;", code)
    @test occursin("y ~ vbern(theta);", code)
    @test occursin("real y_likelihood = vbern_lpmfs(y, theta);", code)
    @test occursin("int y_gen = vbern_rng(theta);", code)

    # `::typeof(f)` formals dispatch on a plain Julia function value.
    myfn(x) = x
    ud = :(vtag_lpdf(y::real, ::typeof(myfn), s::real)::real = normal_lpdf(y, 0.0, s))
    up = :(vtag_lpdfs(y::real, ::typeof(myfn), s::real)::real = normal_lpdf(y, 0.0, s))
    ur = :(vtag_rng(::typeof(myfn), s::real)::real = normal_rng(0.0, s))
    ftype = ValueFamily(:vtag, :lpdf, ud, up, ur, @__MODULE__)
    code_t = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, Expr(:call, :~, :y, Expr(:call, ftype, myfn, :s))),
        Dict{Symbol,Any}(:y => 0.5, :s => 1.0), @__MODULE__)))
    @test occursin("real vtag_myfn_lpdf(real y, real s)", code_t)
    # Function args mangle into the call name and drop from the arg list
    # (the `@deffun` fof shape).
    @test occursin("y ~ vtag_myfn(s);", code_t)
end

@testitem "slic: value-family v1 boundaries fail loudly" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    vd = :(vbnd_lpdf(x::real, mu::real)::real = normal_lpdf(x, mu, 1.0))
    vp = :(vbnd_lpdfs(x::real, mu::real)::real = normal_lpdf(x, mu, 1.0))
    vr = :(vbnd_rng(mu::real)::real = normal_rng(mu, 1.0))
    fam = ValueFamily(:vbnd, :lpdf, vd, vp, vr, @__MODULE__)
    Core.eval(@__MODULE__, :(const vbnd = $fam))
    loud(f) = try
        f()
        ("", false)
    catch e
        (sprint(showerror, e), true)
    end

    # Explicit user bounds on a redrawn (prior-only) param re-draw from the
    # truncated law, as for a function family (snag `restricted-over-6703b50a`;
    # until then the truncated-HOF rewrite had no value form), so a family built
    # without the CDF companion names it and its constructor keyword.
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            :(tau ~ vbnd(mu; lower=0.0)), Dict{Symbol,Any}(:mu => 0.0), @__MODULE__)))
    @test threw
    @test occursin("requires companion `vbnd_lcdf`", msg)
    @test occursin("`lcdf=`", msg)
    # A bounded HOF over a value family built without CDF companions names the
    # missing one and its constructor keyword (the slot itself takes values
    # since snag valuefamily-as-t-c50cc47d).
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            :(y ~ censored(vbnd, mu; lower=-1.0)),
            Dict{Symbol,Any}(:y => 0.2, :mu => 0.0), @__MODULE__)))
    @test threw
    @test occursin("requires companion `vbnd_lcdf`", msg)
    @test occursin("`lcdf=`", msg)
    # Selector over a value family.
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            :(begin
                r = predictive(vbnd, mu)
                y ~ normal(r, 1.0)
            end), Dict{Symbol,Any}(:y => 0.5, :mu => 0.0), @__MODULE__)))
    @test threw
    @test occursin("documented follow-ups", msg)
    # Same label, different bodies, one trace: ambiguous emission.
    dalt = :(vbnd_lpdf(x::real, mu::real)::real = normal_lpdf(x, mu, 99.0))
    palt = :(vbnd_lpdfs(x::real, mu::real)::real = normal_lpdf(x, mu, 99.0))
    ralt = :(vbnd_rng(mu::real)::real = normal_rng(mu, 99.0))
    falt = ValueFamily(:vbnd, :lpdf, dalt, palt, ralt, @__MODULE__)
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            Expr(:block, Expr(:call, :~, :y, Expr(:call, fam, :mu)),
                Expr(:call, :~, :z, Expr(:call, falt, :mu))),
            Dict{Symbol,Any}(:y => 0.5, :z => 0.6, :mu => 0.0), @__MODULE__)))
    @test threw
    @test occursin("two different bodies", msg)
    # Same label, same content, one trace: dedups to one definition.
    same = ValueFamily(:vbnd, :lpdf, vd, vp, vr, @__MODULE__)
    code_dup = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, Expr(:call, :~, :y, Expr(:call, fam, :mu)),
            Expr(:call, :~, :z, Expr(:call, same, :mu))),
        Dict{Symbol,Any}(:y => 0.5, :z => 0.6, :mu => 0.0), @__MODULE__)))
    @test count("real vbnd_lpdf(", code_dup) == 1
    # No matching overload: names actuals + overloads.
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            Expr(:block, Expr(:call, :~, :y, Expr(:call, fam, :mu, :extra))),
            Dict{Symbol,Any}(:y => 0.5, :mu => 0.0, :extra => 1.0), @__MODULE__)))
    @test threw
    @test occursin("no overload matches", msg)
    # Ragged observations over value families: loud, never silent.
    msg, threw = loud(() -> stan_model(StanBlocks.SlicModel(
            Expr(:block,
                Expr(:call, :~, :sigma, Expr(:call, :exponential, 1.0)),
                Expr(:call, :~, :y, Expr(:call, fam, :mu, :sigma))),
            Dict{Symbol,Any}(:mu => [[1.0, 2.0], [3.0]]), @__MODULE__, (:y,))))
    @test threw
    @test occursin("no overload matches", msg)
    # Constructor rejections: kwarg formals, nullary density, bad kind/label.
    msg, threw = loud(() -> ValueUDF(:kwf,
        :(kwf(x::real; k::real=1.0)::real = x + k), @__MODULE__))
    @test threw
    @test occursin("keyword formals", msg)
    msg, threw = loud(() -> ValueFamily(:nod, :lpdf,
        :(nod_lpdf()::real = 1.0), vp, vr, @__MODULE__))
    @test threw
    @test occursin("observation", msg)
    msg, threw = loud(() -> ValueFamily(:bk, :lcdf, vd, vp, vr, @__MODULE__))
    @test threw
    @test occursin(":lpdf", msg)
    msg, threw = loud(() -> ValueFamily(:bad_lpdf, :lpdf, vd, vp, vr, @__MODULE__))
    @test threw
    @test occursin("ends in", msg)
end

"""
Verify `slic: value families stand in the distribution-HOF family slot`.

Snag `valuefamily-as-t-c50cc47d` (reported from a downstream module that builds
its mixture families as values): a `ValueFamily` in the family slot of
`weighted`, `truncated`, `censored` or `interval_censored` failed at transpile in
both spellings. The token form failed with `ValueFamily … has no Stan expression
outside call-head position`, the call form with `expected a base distribution
function token`, and the constructor could not carry the `_lcdf`/`_lccdf`
companions the bounded forms select. The slot now reads the value as a family
token and the constructor takes `lcdf=`/`lccdf=`: every spelling emits what the
same bodies emit through `@deffun`, scalar-only overloads broadcast over vector
arguments in both spellings, and a missing companion names its keyword.
"""
@testitem "slic: value families stand in the distribution-HOF family slot" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: eval_state, stan_block
    strip_value_comments(code) = replace(code, r"^// value UDF .*\n"m => "")
    loud(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end

    # A two-component normal mixture with scalar and vector overloads.
    dens = Any[
        :(hmix_lpdf(y::real, w::real, m1::real, m2::real, s::real)::real =
            log_sum_exp(log1m(w) + normal_lpdf(y, m1, s), log(w) + normal_lpdf(y, m2, s))),
        :(hmix_lpdf(y::vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::real = begin
            rv = 0.0
            for i in 1:n
                rv = rv + hmix_lpdf(y[i], w[i], m1[i], m2[i], s[i])::real
            end
            rv
        end),
    ]
    ptws = :(hmix_lpdfs(y::vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = hmix_lpdf(y[i], w[i], m1[i], m2[i], s[i])
        end
        rv
    end)
    rngs = Any[
        :(hmix_rng(w::real, m1::real, m2::real, s::real)::real =
            uniform_rng(0, 1) < w ? normal_rng(m2, s) : normal_rng(m1, s)),
        :(hmix_rng(vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::vector[n] = begin
            rv::vector[n]
            for i in 1:n
                rv[i] = hmix_rng(w[i], m1[i], m2[i], s[i])
            end
            rv
        end),
    ]
    cdf = :(hmix_lcdf(y::real, w::real, m1::real, m2::real, s::real)::real =
        log_sum_exp(log1m(w) + normal_lcdf(y, m1, s), log(w) + normal_lcdf(y, m2, s)))
    ccdf = :(hmix_lccdf(y::real, w::real, m1::real, m2::real, s::real)::real =
        log_sum_exp(log1m(w) + normal_lccdf(y, m1, s), log(w) + normal_lccdf(y, m2, s)))
    # Scaffolding twin: the same bodies through the method-registration surface.
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $(dens[1])
        @lhs $(dens[2])
        $ptws
        $(rngs[1])
        $(rngs[2])
        $cdf
        $ccdf
    end))
    vmix = ValueFamily(:hmix, :lpdf, dens, ptws, rngs, @__MODULE__; lcdf=cdf, lccdf=ccdf)

    data = Dict{Symbol,Any}(:y => [-2.0, -1.0, 0.5, 2.0], :w => fill(0.3, 4),
        :lo => fill(-2.0, 4), :hi => fill(2.5, 4), :wt => [1.0, 0.5, 2.0, 1.0])
    code_of(rhs) = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, :(mu ~ normal(0.0, 1.0)), Expr(:call, :~, :y, rhs)), data, @__MODULE__)))
    args = Any[:w, :(rep_vector(mu, 4)), :(rep_vector(mu + 1.0, 4)), :(rep_vector(1.0, 4))]
    kw(ps...) = Expr(:parameters, (Expr(:kw, k, v) for (k, v) in ps)...)
    spellings(F) = [
        Expr(:call, :weighted, F, :wt, args...),
        Expr(:call, :censored, kw(:lower => :lo), F, args...),
        Expr(:call, :censored, kw(:upper => :hi), F, args...),
        Expr(:call, :censored, kw(:lower => :lo, :upper => :hi), F, args...),
        Expr(:call, :truncated, kw(:lower => :lo), F, args...),
        Expr(:call, :truncated, kw(:upper => :hi), F, args...),
        Expr(:call, :truncated, kw(:lower => :lo, :upper => :hi), F, args...),
        Expr(:call, :interval_censored, F, :lo, :hi, args...),
        Expr(:call, :weighted, Expr(:call, F, args...), :wt),
        Expr(:call, :censored, kw(:lower => :lo), Expr(:call, F, args...)),
        Expr(:call, :truncated, kw(:lower => :lo, :upper => :hi), Expr(:call, F, args...)),
        Expr(:call, :interval_censored, Expr(:call, F, args...), :lo, :hi),
        Expr(:call, :interval_censored, kw(:upper => :hi), Expr(:call, F, args...)),
        Expr(:call, :weighted, Expr(:call, :censored, kw(:lower => :lo), Expr(:call, F, args...)), :wt),
        Expr(:call, :weighted, kw(:lower => :lo), :censored, :wt, F, args...),
    ]
    for (rv, rf) in zip(spellings(vmix), spellings(:hmix))
        @test strip_value_comments(code_of(rv)) == code_of(rf)
    end
    code = code_of(Expr(:call, :censored, kw(:lower => :lo), Expr(:call, vmix, args...)))
    @test occursin("y ~ lower_clamping_hmix(", stan_block(code, "model"))
    @test occursin("// value UDF hmix_lcdf\nreal hmix_lcdf(", code)
    @test occursin("lower_clamping_vector_hmix_rng(", stan_block(code, "generated quantities"))

    # Scalar-only overloads broadcast over vector arguments, call and token form;
    # a truncated parameter takes the bound onto its declaration.
    sd = :(hsn_lpdf(y::real, mu::real, s::real)::real = normal_lpdf(y, mu + 0.5, s))
    sp = :(hsn_lpdfs(y::real, mu::real, s::real)::real = normal_lpdf(y, mu + 0.5, s))
    sr = :(hsn_rng(mu::real, s::real)::real = normal_rng(mu + 0.5, s))
    sc = :(hsn_lcdf(y::real, mu::real, s::real)::real = normal_lcdf(y, mu + 0.5, s))
    scc = :(hsn_lccdf(y::real, mu::real, s::real)::real = log1m_exp(hsn_lcdf(y, mu, s)))
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $sd
        $sp
        $sr
        $sc
        $scc
    end))
    vsn = ValueFamily(:hsn, :lpdf, sd, sp, sr, @__MODULE__; lcdf=sc, lccdf=scc)
    data_s = Dict{Symbol,Any}(:y => [0.3, -1.0, 0.9], :lo => [-1.0, -1.0, 0.0], :m => 0.1)
    code_s(rhs) = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, :(mu ~ normal(0.0, 1.0)), Expr(:call, :~, :y, rhs)), data_s, @__MODULE__)))
    for (rv, rf) in (
        (Expr(:call, :censored, kw(:lower => :lo), Expr(:call, vsn, :(rep_vector(mu, 3)), 1.0)),
            :(censored(hsn(rep_vector(mu, 3), 1.0); lower = lo))),
        (Expr(:call, :censored, kw(:lower => :lo), vsn, :(rep_vector(mu, 3)), 1.0),
            :(censored(hsn, rep_vector(mu, 3), 1.0; lower = lo))),
    )
        cv = code_s(rv)
        @test strip_value_comments(cv) == code_s(rf)
        @test occursin("jbroadcasted_lower_clamping_lpdf_hsn(", cv)
    end
    prior(rhs) = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, Expr(:call, :~, :theta, rhs)), Dict{Symbol,Any}(:m => 0.1), @__MODULE__)))
    cp = prior(Expr(:call, :truncated, kw(:lower => 0.0), vsn, :m, 1.0))
    @test strip_value_comments(cp) == prior(:(truncated(hsn, m, 1.0; lower = 0.0)))
    @test occursin("real theta = lower_conditioning_hsn_rng(0.0, m, 1.0);", cp)

    # A discrete value family selects the `_lpmf` wrappers.
    zd = :(hzp_lpmf(y::int, lam::real)::real = poisson_lpmf(y, lam))
    zp = :(hzp_lpmfs(y::int, lam::real)::real = poisson_lpmf(y, lam))
    zr = :(hzp_rng(lam::real)::int = poisson_rng(lam))
    zc = :(hzp_lcdf(y::int, lam::real)::real = poisson_lcdf(y, lam))
    zcc = :(hzp_lccdf(y::int, lam::real)::real = poisson_lccdf(y, lam))
    Core.eval(@__MODULE__, :(@deffun @stanonly begin
        @lpxf @lhs $zd
        $zp
        $zr
        $zc
        $zcc
    end))
    vzp = ValueFamily(:hzp, :lpmf, zd, zp, zr, @__MODULE__; lcdf=zc, lccdf=zcc)
    data_d = Dict{Symbol,Any}(:k => [0, 2, 3], :lo => [0, 1, 1], :hi => [3, 3, 4])
    code_d(rhs) = stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, :(lam ~ exponential(1.0)), Expr(:call, :~, :k, rhs)), data_d, @__MODULE__)))
    for (rv, rf) in (
        (Expr(:call, :censored, kw(:lower => :lo), Expr(:call, vzp, :(rep_vector(lam, 3)))),
            :(censored(hzp(rep_vector(lam, 3)); lower = lo))),
        (Expr(:call, :censored, kw(:upper => :hi), vzp, :lam), :(censored(hzp, lam; upper = hi))),
        (Expr(:call, :truncated, kw(:lower => :lo, :upper => :hi), vzp, :lam),
            :(truncated(hzp, lam; lower = lo, upper = hi))),
    )
        cv = code_d(rv)
        @test strip_value_comments(cv) == code_d(rf)
        @test occursin("_hzp_lpmf(", cv)
    end

    # A missing companion names its keyword; `weighted` needs none.
    bare = ValueFamily(:hmix, :lpdf, dens, ptws, rngs, @__MODULE__)
    @test occursin("y ~ weighted_hmix(", code_of(Expr(:call, :weighted, bare, :wt, args...)))
    msg = loud(() -> code_of(Expr(:call, :censored, kw(:lower => :lo), Expr(:call, bare, args...))))
    @test occursin("requires companion `hmix_lcdf`", msg)
    @test occursin("`lcdf=`", msg)
    msg = loud(() -> code_of(Expr(:call, :truncated, kw(:lower => :lo), bare, args...)))
    @test occursin("requires companion `hmix_lccdf`", msg)
    # A family call takes positional arguments only, as for a function family.
    msg = loud(() -> code_s(Expr(:call, :censored, kw(:lower => :lo),
        Expr(:call, vsn, kw(:n => 3), :mu, 1.0))))
    @test occursin("the family call `hsn(...)` takes only positional arguments", msg)

    # Same label, same content: one wrapper. Different content: loud.
    two(a, b) = Expr(:block, :(mu ~ normal(0.0, 1.0)),
        Expr(:call, :~, :y, Expr(:call, :censored, kw(:lower => :lo), a, :(rep_vector(mu, 3)), 1.0)),
        Expr(:call, :~, :z, Expr(:call, :censored, kw(:lower => :lo), b, :(rep_vector(mu, 3)), 1.0)))
    data_t = merge(data_s, Dict{Symbol,Any}(:z => [0.1, 0.2, 0.3]))
    same = ValueFamily(:hsn, :lpdf, sd, sp, sr, @__MODULE__; lcdf=sc, lccdf=scc)
    code_t = stan_code(stan_model(StanBlocks.SlicModel(two(vsn, same), data_t, @__MODULE__)))
    @test count("real hsn_lcdf(", code_t) == 1
    @test count("vector lower_clamping_hsn_lpdfs(", code_t) == 1
    other = ValueFamily(:hsn, :lpdf, sd, sp, sr, @__MODULE__;
        lcdf=:(hsn_lcdf(y::real, mu::real, s::real)::real = normal_lcdf(y, mu, s)), lccdf=scc)
    msg = loud(() -> stan_code(stan_model(StanBlocks.SlicModel(two(vsn, other), data_t, @__MODULE__))))
    @test occursin("two different bodies", msg)

    # Ragged observations over a value family stay a loud v1 boundary.
    msg = loud(() -> stan_code(stan_model(StanBlocks.SlicModel(
        Expr(:block, :(mu ~ normal(0.0, 1.0)),
            Expr(:call, :~, :y, Expr(:call, :censored, kw(:lower => -1.0), Expr(:call, vsn, :mu, 1.0)))),
        Dict{Symbol,Any}(:y => [[0.1, 0.2], [0.3]]), @__MODULE__))))
    @test occursin("documented follow-ups", msg)

    # Construction and tracing still define no bindings or methods.
    vfam2 = code2 = s1 = s0 = nothing
    s0 = eval_state(@__MODULE__, StanBlocks)
    vfam2 = ValueFamily(:hmix, :lpdf, dens, ptws, rngs, @__MODULE__; lcdf=cdf, lccdf=ccdf)
    code2 = code_of(Expr(:call, :censored, kw(:lower => :lo), Expr(:call, vfam2, args...)))
    s1 = eval_state(@__MODULE__, StanBlocks)
    @test s0 == s1
    @test code2 == code
end

"""
Verify `slic: value families in distribution HOFs compile and evaluate`.

Companion to the item above (snag `valuefamily-as-t-c50cc47d`): stanc accepts
`weighted`, `censored` and `truncated` over a value mixture family, and the
BridgeStan log density equals the mixture law computed by hand: a threshold atom
at the censoring bound, the interval normaliser for truncation, and the weights.
"""
@testitem "slic: value families in distribution HOFs compile and evaluate" tags=[:slic, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    dens = Any[
        :(hmix_lpdf(y::real, w::real, m1::real, m2::real, s::real)::real =
            log_sum_exp(log1m(w) + normal_lpdf(y, m1, s), log(w) + normal_lpdf(y, m2, s))),
        :(hmix_lpdf(y::vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::real = begin
            rv = 0.0
            for i in 1:n
                rv = rv + hmix_lpdf(y[i], w[i], m1[i], m2[i], s[i])::real
            end
            rv
        end),
    ]
    ptws = :(hmix_lpdfs(y::vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = hmix_lpdf(y[i], w[i], m1[i], m2[i], s[i])
        end
        rv
    end)
    rngs = Any[
        :(hmix_rng(w::real, m1::real, m2::real, s::real)::real =
            uniform_rng(0, 1) < w ? normal_rng(m2, s) : normal_rng(m1, s)),
        :(hmix_rng(vector[n], w::vector[n], m1::vector[n], m2::vector[n], s::vector[n])::vector[n] = begin
            rv::vector[n]
            for i in 1:n
                rv[i] = hmix_rng(w[i], m1[i], m2[i], s[i])
            end
            rv
        end),
    ]
    cdf = :(hmix_lcdf(y::real, w::real, m1::real, m2::real, s::real)::real =
        log_sum_exp(log1m(w) + normal_lcdf(y, m1, s), log(w) + normal_lcdf(y, m2, s)))
    ccdf = :(hmix_lccdf(y::real, w::real, m1::real, m2::real, s::real)::real =
        log_sum_exp(log1m(w) + normal_lccdf(y, m1, s), log(w) + normal_lccdf(y, m2, s)))
    vmix = ValueFamily(:hmix, :lpdf, dens, ptws, rngs, @__MODULE__; lcdf=cdf, lccdf=ccdf)

    y = [-2.0, -1.0, 0.5, 2.0]
    wt = [1.0, 0.5, 2.0, 1.0]
    lo, hi = -2.0, 2.5
    data = Dict{Symbol,Any}(:y => y, :w => fill(0.3, 4), :lo => fill(lo, 4), :hi => hi, :wt => wt)
    model(rhs) = StanBlocks.SlicModel(
        Expr(:block, :(mu ~ normal(0.0, 1.0)), Expr(:call, :~, :y, rhs)), data, @__MODULE__)
    mixargs = (Expr(:call, vmix, :w, :(rep_vector(mu, 4)), :(rep_vector(mu + 1.0, 4)), :(rep_vector(1.0, 4))),)
    kw(ps...) = Expr(:parameters, (Expr(:kw, k, v) for (k, v) in ps)...)

    Φ(z) = 0.5 * StanBlocks.SpecialFunctions.erfc(-z / sqrt(2))
    mixpdf(x, mu) = 0.7 * exp(-0.5 * (x - mu)^2) / sqrt(2pi) + 0.3 * exp(-0.5 * (x - mu - 1)^2) / sqrt(2pi)
    mixcdf(x, mu) = 0.7 * Φ(x - mu) + 0.3 * Φ(x - mu - 1)
    cases = (
        (Expr(:call, :censored, kw(:lower => :lo), mixargs...),
            mu -> sum(x == lo ? log(mixcdf(lo, mu)) : log(mixpdf(x, mu)) for x in y)),
        (Expr(:call, :truncated, kw(:lower => :lo, :upper => :hi), mixargs...),
            mu -> sum(log(mixpdf(x, mu)) - log(mixcdf(hi, mu) - mixcdf(lo, mu)) for x in y)),
        (Expr(:call, :weighted, mixargs..., :wt),
            mu -> sum(wt .* log.(mixpdf.(y, mu)))),
    )
    for (rhs, loglik) in cases
        m = model(rhs)
        @test stanc_compiles(m)
        problem = instantiate(stan_model(m))
        for mu in (-0.4, 0.7)
            @test LogDensityProblems.logdensity(problem, [mu]) ≈ -0.5mu^2 + loglik(mu) atol=1e-8
        end
    end

    # Censored predictive draws sit on or above the threshold atom.
    problem = instantiate(stan_model(model(first(first(cases)))))
    names = BridgeStan.param_names(problem.model; include_tp=true, include_gq=true)
    idx = findall(n -> startswith(n, "y_gen"), names)
    draw = BridgeStan.param_constrain(problem.model, [0.3]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(problem.model, 1234))
    @test length(idx) == 4
    @test all(>=(lo), draw[idx])
end

@testitem "slic: concurrent value-family builds are serial-identical" tags=[:slic] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: eval_state
    # Expr-built defs (no parser metadata — the programmatic consumer path).
    function makefam(i)
        label = Symbol("vfam", i)
        d = Expr(:(=), Expr(:(::), Expr(:call, Symbol(label, :_lpdf),
                Expr(:(::), :y, :real), Expr(:(::), :mu, :real)), :real),
            Expr(:block, Expr(:call, :normal_lpdf, :y, :mu, 0.1 * i)))
        p = Expr(:(=), Expr(:(::), Expr(:call, Symbol(label, :_lpdfs),
                Expr(:(::), :y, :real), Expr(:(::), :mu, :real)), :real),
            Expr(:block, Expr(:call, :normal_lpdf, :y, :mu, 0.1 * i)))
        r = Expr(:(=), Expr(:(::), Expr(:call, Symbol(label, :_rng),
                Expr(:(::), :mu, :real)), :real),
            Expr(:block, Expr(:call, :normal_rng, :mu, 0.1 * i)))
        ValueFamily(label, :lpdf, d, p, r, @__MODULE__)
    end
    function tracemodel(fam, i)
        stan_code(stan_model(StanBlocks.SlicModel(
            Expr(:block, Expr(:call, :~, :y, Expr(:call, fam, :mu))),
            Dict{Symbol,Any}(:y => 0.5 + 0.01 * i, :mu => 0.0), @__MODULE__)))
    end
    refs = [tracemodel(makefam(i), i) for i in 1:4]
    # Warm the exact `@spawn` site once so first-use task-thunk compilation
    # (Julia runtime, not StanBlocks) cannot pollute the snapshot below.
    runall() = Base.fetch.([Base.Threads.@spawn tracemodel(makefam(i), i) for i in 1:4])
    runall()
    # Pre-bind the region's own globals (see the item above).
    outs = s1 = s0 = nothing
    s0 = eval_state(@__MODULE__, StanBlocks)
    outs = runall()
    s1 = eval_state(@__MODULE__, StanBlocks)
    @test s0 == s1
    for i in 1:4
        @test outs[i] == refs[i]
        @test occursin("vfam$(i)_lpdf", outs[i])
        for j in 1:4
            j == i && continue
            @test !occursin("vfam$(j)_lpdf", outs[i])
        end
    end
end

"""
Verify `slic: @deffun loop-local bindings end with their loop body`.

Snag `deffun-sibling-l-01df6260` (reported from a downstream module): a plain
`=` to a fresh name inside a `for`/`while` body declares that name inside the
emitted Stan loop block, but the tracer kept the binding after the body ended.
A later plain `=` to the same name, in a sibling loop or after the loop, then
traced as a reassignment and emitted a bare `name = rhs;`. `transpiles()`
accepted it and stanc rejected it (`Identifier "acc" not in scope`). Each loop
body is now its own scope, as in Julia, so the later binding declares afresh.
A name bound before the loop is still reassigned inside it and visible after
it, and a `return` inside a loop body still sets the function's result.
"""
@testitem "slic: @deffun loop-local bindings end with their loop body" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    @deffun begin
        loop_scope_sibling_for(x::vector[n], m::int)::vector[n] = begin
            out = rep_vector(0.0, n)
            for g in 1:2
                for i in 1:n
                    acc = x[i] / g
                    for p in 1:(i - 1)
                        acc = acc - x[p]
                    end
                    out[i] = acc
                end
                for r in 1:m
                    acc = 0.0
                    for p in 1:n
                        acc = acc + x[p]
                    end
                    out[r] = out[r] + acc
                end
            end
            out
        end
        loop_scope_sibling_while(x::vector[n])::real = begin
            s = 0.0
            k = 1
            while k <= n
                t = x[k]
                s = s + t
                k = k + 1
            end
            k = 1
            while k <= n
                t = 2.0 * x[k]
                s = s + t
                k = k + 1
            end
            s
        end
        loop_scope_after_loop(x::vector[n])::real = begin
            s = 0.0
            for i in 1:n
                t = x[i]
                s = s + t
            end
            t = 2.0 * s
            t
        end
        loop_scope_value_iteration(x::vector[n])::real = begin
            s = 0.0
            for xi in x
                t = xi
                s = s + t
            end
            for (i, xi) in enumerate(x)
                t = i * xi
                s = s + t
            end
            s
        end
        loop_scope_outer_acc(x::vector[n])::real = begin
            acc = 0.0
            for i in 1:n
                acc = acc + x[i]
            end
            acc
        end
        loop_scope_return_in_loop(x::vector[n])::real = begin
            for i in 1:n
                v = x[i]
                if v > 0
                    return v
                end
            end
            0.0
        end
    end

    xs = [-0.1, 0.2, 0.3]
    sibling_for = @slic (; x = xs, m = 2, y = [1.0, 2.0, 3.0]) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_sibling_for(x, m) .+ mu, 1.0)
    end
    code = stan_code(sibling_for)
    # One declaration per sibling loop; the inner accumulations stay bare.
    @test count("real acc = ", code) == 2
    @test occursin("real acc = 0.0;", code)
    @test occursin("acc = (acc + x[p]);", code)
    @test stanc_compiles(sibling_for)

    sibling_while = @slic (; x = xs, y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_sibling_while(x) + mu, 1.0)
    end
    value_iteration = @slic (; x = xs, y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_value_iteration(x) + mu, 1.0)
    end
    for model in (sibling_while, value_iteration)
        @test count("real t = ", stan_code(model)) == 2
        @test stanc_compiles(model)
    end

    after_loop = @slic (; x = xs, y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_after_loop(x) + mu, 1.0)
    end
    @test occursin("real t = (2.0 * s);", stan_code(after_loop))
    @test stanc_compiles(after_loop)

    # Controls: an accumulator bound before the loop is reassigned inside it
    # and read after it; a `return` inside a loop body keeps the result type.
    outer_acc = @slic (; x = xs, y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_outer_acc(x) + mu, 1.0)
    end
    outer_code = stan_code(outer_acc)
    @test count("real acc = ", outer_code) == 1
    @test occursin("acc = (acc + x[i]);", outer_code)
    @test stanc_compiles(outer_acc)
    return_in_loop = @slic (; x = xs, y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(loop_scope_return_in_loop(x) + mu, 1.0)
    end
    @test occursin("return v;", stan_code(return_in_loop))
    @test stanc_compiles(return_in_loop)
end

"""
Verify `slic: @deffun if-branch bindings are hoisted when read after the if`.

Julia's `if` introduces no scope: a name first bound inside a branch may be
bound in several branches and read after the `if`. Each branch of the emitted
Stan `if` is a block of its own, and the tracer kept one flat binding table
across the branches, so it declared the name inside the first branch and
reassigned it bare in the next one. `transpiles()` accepted that and stanc
rejected it (`Identifier "t" not in scope`). Each branch now has its own
binding scope. A fresh name that is read after the `if` is declared once
before it, with `int` and `real` bindings widened to `real`, and every
in-branch binding becomes a reassignment. A name nothing reads after the `if`
keeps its in-branch declaration.
"""
@testitem "slic: @deffun if-branch bindings are hoisted when read after the if" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles

    @deffun begin
        branch_hoist_both(x::real)::real = begin
            if x > 0
                t = x
            else
                t = -x
            end
            t
        end
        branch_hoist_one(x::real)::real = begin
            if x > 0
                t = 2.0 * x
            end
            t
        end
        branch_hoist_elseif(x::real)::real = begin
            if x > 5
                return x
            elseif x > 1
                t = x
            elseif x > 0
                w = 2.0
            else
                t = -x
            end
            2.0 * t
        end
        branch_hoist_nested(x::real)::real = begin
            if x > 0
                if x > 1
                    t = x
                else
                    t = 1.0
                end
                u = t + 1.0
            else
                t = -x
                u = 0.0
            end
            t + u
        end
        branch_hoist_widened(x::real)::real = begin
            if x > 0
                t = x
            else
                t = 0
            end
            t
        end
        branch_hoist_typed(x::real)::real = begin
            if x > 0
                t::real = x
            else
                t::real = -x
            end
            t
        end
        branch_hoist_vector(x::vector[n])::real = begin
            if sum(x) > 0
                v = x .* 2.0
            else
                v = x
            end
            sum(v)
        end
        branch_hoist_in_loop(x::vector[n])::real = begin
            s = 0.0
            for i in 1:n
                if x[i] > 0
                    v = x[i]
                else
                    v = 0.0
                end
                s = s + v
            end
            s
        end
        branch_hoist_read_in_while(x::real)::real = begin
            k = 0
            if x > 0
                t = x
            end
            while k < 2
                t = t + 1.0
                k = k + 1
            end
            t
        end
        branch_local_temps(x::real)::real = begin
            s = 0.0
            if x > 0
                u = x * x
                s = s + u
            else
                u = -x
                s = s - u
            end
            if x < 1
                tmp = 1
                s = s + tmp
            end
            if x < 2
                tmp = 2.0
                s = s - tmp
            end
            if x > 0
                k = 2
                s = s + k
            end
            for k in 1:3
                s = s + k
            end
            if x > 0
                r = 1
                s = s + r
            end
            r = 2.5 * s
            r
        end
    end
    @deffun @inline branch_hoist_inline(x::real)::real = begin
        if x > 0
            t = x
        else
            t = -x
        end
        t + 1.0
    end
    @deffun branch_hoist_inline_twice(x::real)::real = branch_hoist_inline(x) + branch_hoist_inline(-2.0 * x)

    scalar_model(f) = @eval @slic (; y = 1.0) begin
        mu ~ std_normal()
        y ~ normal($f(mu), 1.0)
    end
    vector_model(f) = @eval @slic (; x = [0.5, -0.2, 0.3], y = 1.0) begin
        mu ~ std_normal()
        y ~ normal($f(x) + mu, 1.0)
    end

    both = stan_code(scalar_model(:branch_hoist_both))
    @test occursin("real t;\n    if((x > 0)) {\n        t = x;\n    } else {\n        t = (-x);\n    }\n    return t;", both)
    @test stanc_compiles(scalar_model(:branch_hoist_both))

    for f in (:branch_hoist_one, :branch_hoist_elseif, :branch_hoist_nested, :branch_hoist_widened,
            :branch_hoist_typed, :branch_hoist_read_in_while, :branch_hoist_inline_twice)
        code = stan_code(scalar_model(f))
        @test !occursin("real t =", code)
        @test stanc_compiles(scalar_model(f))
    end
    @test occursin("real w = 2.0;", stan_code(scalar_model(:branch_hoist_elseif)))
    nested = stan_code(scalar_model(:branch_hoist_nested))
    @test count("real t;", nested) == 1 && count("real u;", nested) == 1
    # `int` in one branch, `real` in the other: declared `real`.
    @test occursin("real t;", stan_code(scalar_model(:branch_hoist_widened)))
    @test occursin("t = 0;", stan_code(scalar_model(:branch_hoist_widened)))
    # Each inline expansion hoists its own renamed local.
    inline = stan_code(scalar_model(:branch_hoist_inline_twice))
    @test count(r"real t__il_\d+;", inline) == 2

    vector_hoist = stan_code(vector_model(:branch_hoist_vector))
    @test occursin("vector[dims(x)[1]] v;\n    if(", vector_hoist)
    @test stanc_compiles(vector_model(:branch_hoist_vector))
    # Hoisted to the loop body, not past it.
    in_loop = stan_code(vector_model(:branch_hoist_in_loop))
    @test occursin("for(i in 1:n) {\n        real v;\n        if(", in_loop)
    @test stanc_compiles(vector_model(:branch_hoist_in_loop))

    # Names nothing reads after their `if` keep their in-branch declarations:
    # a temporary bound in both branches, temporaries reused by later `if`s, a
    # later loop variable, and a name rebound before it is read again.
    temps = stan_code(scalar_model(:branch_local_temps))
    @test count("real u = ", temps) == 2
    @test occursin("int tmp = 1;", temps) && occursin("real tmp = 2.0;", temps)
    # The loop variable is another variable than the `k` of the branch, and has a name of its own.
    @test occursin("int k = 2;", temps) && occursin("for(k__loop in 1:3)", temps)
    @test occursin("int r = 1;", temps) && occursin("real r = (2.5 * s);", temps)
    @test !occursin(r"(real|int) (u|tmp|k|r);", temps)
    @test stanc_compiles(scalar_model(:branch_local_temps))
end

"""
Verify `slic: @deffun if-branch hoisting refuses undeclarable bindings`.

A name hoisted out of an `if` is declared once, before the `if`, so its
branches must agree on what that declaration is. Branches binding values of
different shapes, a size bound inside the branch, and an `int` binding that
is widened to `real` and then read back in its branch cannot be declared
faithfully, so each is refused with a message naming the name and the fix.
"""
@testitem "slic: @deffun if-branch hoisting refuses undeclarable bindings" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun begin
        branch_hoist_bad_types(x::vector[n])::real = begin
            if sum(x) > 0
                t = x
            else
                t = 1.0
            end
            sum(t)
        end
        branch_hoist_bad_size(x::vector[n])::real = begin
            if sum(x) > 0
                m = n + 1
                t = rep_vector(0.0, m)
            end
            sum(t)
        end
        branch_hoist_bad_widened_read(x::real)::real = begin
            if x > 0
                t = 1
                u = t + 1
            else
                t = x
            end
            t
        end
    end
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    model(f) = @eval @slic (; x = [0.5, -0.2, 0.3], y = 1.0) begin
        mu ~ std_normal()
        y ~ normal($f(x) + mu, 1.0)
    end

    # refused: a Stan local has one declared type (todo `03y3dhn`)
    msg = errmsg(model(:branch_hoist_bad_types))
    @test occursin("`t` is read after the `if`", msg) && occursin("incompatible Stan types", msg)
    # refused: the declaration before the `if` cannot size by a branch-local name (todo `03y3dhn`)
    msg = errmsg(model(:branch_hoist_bad_size))
    @test occursin("refers to `m`, which is bound inside the branch", msg)
    # refused: the widened declaration would retype the branch's own `int` read (todo `03y3dhn`)
    scalar = @slic (; y = 1.0) begin
        mu ~ std_normal()
        y ~ normal(branch_hoist_bad_widened_read(mu), 1.0)
    end
    msg = errmsg(scalar)
    @test occursin("branch 1 binds it to `int` and reads it back", msg)
end

@testitem "slic: an expression node's type names a nested call by its head only" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    # A node type that spelled out its whole sub-tree made every compiler walker
    # compile once per sub-expression shape, for every new model: almost all of a
    # mid-size model's transpile time was JIT (snag `stanblocks-trans-f759fe4f`).
    # A traced node may name its argument calls one level down, which is what
    # `tracetype` / `@defsig` dispatch on, but never those calls' own arguments.
    deep = Any[]
    heads = Set{Any}()
    head_of(E::UnionAll) = head_of(E.body)
    head_of(E::DataType) = E.parameters[1]
    walk(x) = nothing
    walk(x::Union{Tuple,AbstractVector}) = foreach(walk, x)
    walk(x::NamedTuple) = foreach(walk, values(x))
    walk(x::StanBlocks.CanonicalExpr) = (walk(x.args); walk(x.kwargs))
    walk(x::StanBlocks.StanExpr) = begin
        E = typeof(x).parameters[1]
        if E <: StanBlocks.CanonicalExpr
            push!(heads, head_of(E))
            isconcretetype(E) && push!(deep, typeof(x))
        end
        walk(StanBlocks.expr(x))
    end
    m = @slic begin
        a ~ normal(0., 1.)
        b ~ normal(0., 1.)
        c ~ normal(0., 1.)
        y ~ normal(a + b * exp(c), 1.)
    end
    model = stan_model(m(; y = 1.0))
    for block in StanBlocks.blocks(model), stmt in values(StanBlocks.content(block))
        walk(stmt)
    end
    # The walk reached the nested calls, so an empty `deep` is not vacuous.
    @test issubset((typeof(+), typeof(*), typeof(exp)), heads)
    @test isempty(deep)

    real_t = StanBlocks.StanType(StanBlocks.types.real)
    leaf(name) = StanBlocks.StanExpr(name, real_t)
    product = StanBlocks.StanExpr(StanBlocks.CanonicalExpr(*, leaf(:b), StanBlocks.StanExpr(StanBlocks.CanonicalExpr(exp, leaf(:c)), real_t)), real_t)
    sum_node = StanBlocks.CanonicalExpr(+, leaf(:a), product)
    @test typeof(product) == StanBlocks.StanExpr{StanBlocks.CanonicalExpr{typeof(*)},typeof(real_t)}
    @test typeof(sum_node).parameters[2] == Tuple{typeof(leaf(:a)),typeof(product)}
end
