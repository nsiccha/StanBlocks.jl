@testitem "slic: forward parameters separate a submodel declaration from its feedback input" tags=[:slic, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    component = @slic begin
        scale ~ std_normal(; lower=0.0)
        value = supplied
        return scale * value
    end
    composed = @slic (; y=0.4) begin
        supplied = effect_scale + 1.0
        effect ~ component(; supplied)
        y ~ normal(effect, 1.0)
    end
    expanded = @slic (; y=0.4) begin
        effect_scale ~ std_normal(; lower=0.0)
        supplied = effect_scale + 1.0
        effect_value = supplied
        effect = effect_scale * effect_value
        y ~ normal(effect, 1.0)
    end
    # Complete program equality checks declaration, prior, data, transforms,
    # likelihood and predictive companions, rather than just name availability.
    @test stan_code(composed) == stan_code(expanded)
    @test stanc_compiles(composed)
    @test count("real<lower=0.0> effect_scale;", stan_code(composed)) == 1
    prior = StanBlocks.SlicModel(composed.model, (;), @__MODULE__)
    expanded_prior = StanBlocks.SlicModel(expanded.model, (;), @__MODULE__)
    @test stan_code(prior) == stan_code(expanded_prior)
    @test strip(stan_block(stan_code(prior), "parameters")) == "{\n}"
    @test stanc_compiles(prior)
    # A repeat trace owns fresh scratch; no declaration cache survives it.
    @test stan_code(composed) == stan_code(expanded)

    independent = @slic begin
        scale ~ std_normal(; lower=0.0)
        z ~ std_normal()
        return scale * z
    end
    before = @slic (; y=0.4) begin
        doubled = 2.0 * effect_scale
        effect ~ independent()
        y ~ normal(effect + doubled, 1.0)
    end
    after = @slic (; y=0.4) begin
        effect ~ independent()
        doubled = 2.0 * effect_scale
        y ~ normal(effect + doubled, 1.0)
    end
    @test stan_block(stan_code(before), "parameters") == stan_block(stan_code(after), "parameters")
    @test stanc_compiles(before)
    @test stanc_compiles(after)

    # A joint calculation reads parameters of two later instances and sends
    # its components back into each body. Neither whole call can move first.
    paired = @slic (; y=[0.4, -0.2]) begin
        joint = left_scale .* rep_vector(1.0, 2) .+ right_scale
        left ~ component(; supplied=joint[1])
        right ~ component(; supplied=joint[2])
        y ~ normal(left + right, 1.0)
    end
    @test count("real<lower=0.0> left_scale;", stan_code(paired)) == 1
    @test count("real<lower=0.0> right_scale;", stan_code(paired)) == 1
    @test stanc_compiles(paired)
    @test stanc_compiles(StanBlocks.SlicModel(paired.model, (;), @__MODULE__))
end

@testitem "slic: forward parameters retain nested scope, dimensions and constraints" tags=[:slic, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    leaf = @slic begin
        n = length(xs)
        weights::vector[n] ~ normal(0.0, 1.0; lower=bound)
        return dot_product(weights, supplied)
    end
    wrapper = @slic begin
        inner ~ leaf(; xs, bound, supplied)
        return inner
    end
    nested = @slic (; xs=[1.0, 2.0], bound=0.0, y=0.3) begin
        supplied = outer_inner_weights .+ 1.0
        outer ~ wrapper(; xs, bound, supplied)
        y ~ normal(outer, 1.0)
    end
    code = stan_code(nested)
    @test count("outer_inner_weights;", stan_block(code, "parameters")) == 1
    @test occursin("lower=bound", stan_block(code, "parameters"))
    @test stanc_compiles(nested)
    @test stanc_compiles(StanBlocks.SlicModel(nested.model, (; xs=[1.0, 2.0], bound=0.0), @__MODULE__))

    # A named submodel still selects its typed positional overload; its
    # keyword can depend on the parameter declared by that selected body.
    @slic forward_named(xs::vector[n]) = begin
        weights ~ normal(0.0, 1.0; n=length(xs))
        return dot_product(weights, supplied)
    end
    @slic forward_named(xs::real) = begin
        weight ~ normal(0.0, 1.0)
        return weight * supplied
    end
    named = @slic (; xs=[1.0, 2.0], y=0.3) begin
        supplied = result_weights .+ 1.0
        result ~ forward_named(xs; supplied)
        y ~ normal(result, 1.0)
    end
    @test stanc_compiles(named)
    @test occursin("result_weights;", stan_block(stan_code(named), "parameters"))

    # GlobalRef heads preserve the callee's module for helper resolution.
    mod = Module(gensym(:ForwardParameterModule))
    Core.eval(mod, :(using StanBlocks))
    Core.eval(mod, quote
        @deffun forward_shift(x::real)::real = x + 1.0
        const component = @slic begin
            scale ~ normal(0.0, 1.0)
            return forward_shift(scale) * supplied
        end
    end)
    head = GlobalRef(mod, :component)
    scoped = StanBlocks.SlicModel(quote
        supplied = effect_scale + 1.0
        effect ~ $head(; supplied)
        y ~ normal(effect, 1.0)
    end, (; y=0.4), @__MODULE__)
    @test stanc_compiles(scoped)
end

@testitem "slic: forward parameter dependency order preserves replay activity" tags=[:slic, :cv, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    component = @slic begin
        scale ~ std_normal(; lower=0.0)
        z ~ normal(0.0, 1.0; n=groups)
        return scale * supplied + sum(z)
    end
    # Only z reads the held-out size. scale remains a fitted parameter even
    # though the returned value is tainted and used by a held-out likelihood.
    replay = @slic (; groups=StanBlocks.stan.maybecv(:groups, 2), y=0.5) begin
        supplied = effect_scale + 1.0
        effect ~ component(; groups, supplied)
        y ~ normal(effect, 1.0)
    end
    code = stan_code(replay)
    @test occursin("effect_scale;", stan_block(code, "parameters"))
    @test !occursin("effect_z;", stan_block(code, "parameters"))
    @test occursin("effect_z =", stan_block(code, "generated quantities"))
    @test stanc_compiles(replay)

    # A later parameter can itself depend on another later parameter.
    hierarchy = @slic (; y=0.5) begin
        prediction = theta + sigma
        theta ~ normal(0.0, sigma)
        sigma ~ std_normal(; lower=0.0)
        y ~ normal(prediction, 1.0)
    end
    @test stanc_compiles(hierarchy)
    @test stanc_compiles(StanBlocks.SlicModel(hierarchy.model, (;), @__MODULE__))
end

@testitem "slic: forward parameters reject computed results and true dependency cycles" tags=[:slic, :submodel, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    message(m) = try
        stan_code(m)
        ""
    catch err
        sprint(showerror, err)
    end
    computed = @slic begin
        first = later + 1.0
        later = 2.0
    end
    @test occursin("Could not find later", message(computed))
    component = @slic begin
        scale ~ normal(0.0, 1.0)
        computed = scale + 1.0
        return computed
    end
    for value in (:effect, :effect_computed, :unknown)
        m = StanBlocks.SlicModel(quote
            early = $value + 1.0
            effect ~ $component()
        end, (;), @__MODULE__)
        @test occursin("Could not find", message(m))
    end
    cycle = @slic begin
        first ~ normal(second, 1.0)
        second ~ normal(first, 1.0)
    end
    @test occursin("Cyclic parameter dependency", message(cycle))
    dependent = @slic begin
        scale ~ normal(supplied, 1.0)
        return scale
    end
    feedback_cycle = @slic begin
        supplied = effect_scale + 1.0
        effect ~ dependent(; supplied)
    end
    @test occursin("Cyclic parameter dependency", message(feedback_cycle))
end

@testitem "slic: forward parameter composition matches the expanded native density" tags=[:slic, :submodel, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    component = @slic begin
        scale ~ std_normal(; lower=0.0)
        return scale * supplied
    end
    composed = @slic (; y=0.4) begin
        supplied = effect_scale + 1.0
        effect ~ component(; supplied)
        y ~ normal(effect, 1.0)
    end
    expanded = @slic (; y=0.4) begin
        effect_scale ~ std_normal(; lower=0.0)
        supplied = effect_scale + 1.0
        effect = effect_scale * supplied
        y ~ normal(effect, 1.0)
    end
    a, b = stan_instantiate(composed).model, stan_instantiate(expanded).model
    @test BridgeStan.param_names(a) == BridgeStan.param_names(b)
    for th in ([-1.0], [0.0], [0.7])
        @test BridgeStan.log_density(a, th) ≈ BridgeStan.log_density(b, th)
        @test BridgeStan.log_density_gradient(a, th)[2] ≈ BridgeStan.log_density_gradient(b, th)[2]
        draw(m) = BridgeStan.param_constrain(m, th; include_tp=true, include_gq=true,
            rng=BridgeStan.StanRNG(m, 17))
        @test draw(a) ≈ draw(b)
    end
end

# A call head and a distribution HOF's family slot name a callee, so a parameter
# named like its family keeps the family there (snag `parameter-named-c73ee917`:
# 0.2.83 resolved the head to the parameter its own `~` was tracing and reported
# a dependency cycle). An earlier value of that name does not capture it either.
@testitem "slic: a parameter named like its family keeps the family in call position" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    message(m) = try
        stan_code(m)
        ""
    catch err
        sprint(showerror, err)
    end
    model_lines(m) = filter(!isempty, strip.(split(stan_block(stan_code(m), "model"), '\n')))
    reference = @slic (; y=0.4) begin
        phi ~ beta(2, 2)
        y ~ normal(phi, 1.0)
    end
    same_name = [
        @slic((; y=0.4), begin
            beta ~ beta(2, 2)
            y ~ normal(beta, 1.0)
        end),
        @slic((; y=0.4), begin
            beta ~ beta(2, 2; lower=0.0, upper=1.0)
            y ~ normal(beta, 1.0)
        end),
        @slic((; y=0.4), begin
            beta ~ restricted(beta, 2, 2; lower=0.0, upper=1.0)
            y ~ normal(beta, 1.0)
        end),
        # Read before its statement: the read demands the parameter, the
        # demanded statement's head still names the family.
        @slic((; y=0.4), begin
            y ~ normal(beta, 1.0)
            beta ~ beta(2, 2)
        end),
    ]
    for m in same_name
        @test message(m) == ""
        @test "beta ~ beta(2, 2);" in model_lines(m)
        @test stanc_compiles(m)
    end
    @test stan_code(same_name[1]) == replace(stan_code(reference), "phi" => "beta")

    # A later parameter of the family's name is not demanded by a head that
    # names the family, and an earlier one does not capture the family slot.
    later = @slic (; y=0.4) begin
        phi ~ beta(2, 2)
        y ~ normal(phi + beta, 1.0)
        beta ~ std_normal()
    end
    earlier = @slic (; y=0.4) begin
        beta ~ std_normal()
        phi ~ restricted(beta, 2, 2; lower=0.0, upper=1.0)
        psi ~ beta(2, 2)
        y ~ normal(phi + psi + beta, 1.0)
    end
    for m in (later, earlier)
        @test message(m) == ""
        @test "phi ~ beta(2, 2);" in model_lines(m)
        @test "beta ~ std_normal();" in model_lines(m)
        @test stanc_compiles(m)
    end
    @test "psi ~ beta(2, 2);" in model_lines(earlier)

    # A data input named like a function does not shadow it either.
    data_named = @slic (; y=0.4, exp=0.5) begin
        mu ~ std_normal()
        y ~ normal(mu + exp(exp), 1.0)
    end
    @test message(data_named) == ""
    @test stanc_compiles(data_named)

    # A value that is called, with no function of its name, says so.
    called_value = @slic (; y=0.4) begin
        level ~ std_normal()
        y ~ normal(level(2.0), 1.0)
    end
    @test occursin("`level` is a real value here and cannot be called", message(called_value))
end

# 0.2.83 looked ahead for a flattened parameter before the function of the same
# name, and the look-ahead itself could fail: a later `effect ~ plate(…)` has no
# binding called `plate`, and a later `effect ~ component(xs)` needs `xs`.
@testitem "slic: looking ahead for a parameter does not reject a function sharing its prefix" tags=[:slic, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun effect_shift(x::real)::real = x + 1.0
    @deffun other_shift(x::real)::real = x + 1.0
    @slic prefix_component(xs::vector[n]) = begin
        weights ~ normal(0.0, 1.0; n=length(xs))
        return dot_product(weights, xs)
    end
    ys = [0.1, -0.2, 0.3]
    declare(body, data) = StanBlocks.SlicModel(body, Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    # `f` is called, or passed by name; its spelling must not change the program.
    bodies(f) = (
        :(begin
            a = $f(0.5)
            effect ~ plate(ys; outer=3) do yi
                t ~ normal(a, 1.0)
                yi ~ normal(t, 1.0)
            end
        end),
        :(begin
            effect ~ plate(ys; outer=3) do yi
                t ~ normal(0.0, 1.0)
                yi ~ normal(t, 1.0)
                t
            end
            z ~ normal(sum(jmap($f, effect)), 1.0)
        end),
        :(begin
            a = $f(0.5)
            scaled = a .* ys
            effect ~ prefix_component(scaled)
            z ~ normal(effect, 1.0)
        end),
        :(begin
            a = jmap($f, ys)
            scaled = a .* ys
            effect ~ prefix_component(scaled)
            z ~ normal(effect, 1.0)
        end),
        :(begin
            effect ~ prefix_component(jmap($f, ys))
            z ~ normal(effect, 1.0)
        end),
    )
    for (shared, other) in zip(bodies(:effect_shift), bodies(:other_shift))
        m = declare(shared, (; ys, z=0.4))
        @test stanc_compiles(m)
        @test replace(stan_code(m), "effect_shift" => "other_shift") == stan_code(declare(other, (; ys, z=0.4)))
    end
    # The same for a builtin: `beta` is a plate, `beta_binomial` a family.
    builtin = @slic (; k=2) begin
        beta ~ plate(; outer=3) do i
            t ~ normal(0.0, 1.0)
            t
        end
        k ~ beta_binomial(5, exp(beta[1]), exp(beta[2]))
    end
    @test stanc_compiles(builtin)
    @test occursin("k ~ beta_binomial(", stan_block(stan_code(builtin), "model"))
end

@testitem "slic: a later plate's collected result is a forward parameter, its cell names are not" tags=[:slic, :plate, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    message(m) = try
        stan_code(m)
        ""
    catch err
        sprint(showerror, err)
    end
    declare(stmts...) = StanBlocks.SlicModel(Expr(:block, stmts...),
        Dict{Symbol,Any}(:y => [0.1, -0.2, 0.3], :z => 0.4), @__MODULE__)
    plate(lhs, result...) = :($lhs ~ plate(y; outer=3) do yi
        t ~ normal(0.0, 1.0)
        yi ~ normal(t, 1.0)
        $(result...)
    end)
    total, likelihood = :(total = sum(theta)), :(z ~ normal(total, 1.0))
    for lhs in (:theta, :(theta::vector[3])), result in (:t, :(2.0 * t))
        early = declare(total, plate(lhs, result), likelihood)
        @test stan_code(early) == stan_code(declare(plate(lhs, result), total, likelihood))
        @test stanc_compiles(early)
    end
    for stmts in ((total, plate(:theta), likelihood), (plate(:theta), total, likelihood))
        @test occursin("names a plate whose cell collects no result", message(declare(stmts...)))
    end
    for name in (:theta_t, :theta_unknown)
        @test occursin("Could not find $name in", message(declare(:(total = sum($name)), plate(:theta), likelihood)))
    end
end

# A cycle goes through another value. A statement that reads its own name reads
# an unbound one, usually an observation whose data was not passed.
@testitem "slic: a statement reading its own name reports the unbound name" tags=[:slic, :submodel, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    message(body) = try
        stan_code(StanBlocks.SlicModel(body, Dict{Symbol,Any}(), @__MODULE__))
        ""
    catch err
        sprint(showerror, err)
    end
    independent = @slic begin
        scale ~ std_normal(; lower=0.0)
        return scale * supplied
    end
    dependent = @slic begin
        scale ~ normal(supplied, 1.0)
        return scale
    end
    for rhs in (:(normal(y, 1.0)), :(normal(0.0, 1.0; lower=y)), :($independent(; supplied=y)))
        @test occursin("Could not find y in", message(:(y ~ $rhs)))
    end
    # Its own call may read a parameter the component declares, unless that
    # parameter needs the input.
    @test message(:(effect ~ $independent(; supplied=effect_scale + 1.0))) == ""
    @test occursin("Cyclic parameter dependency",
        message(:(effect ~ $dependent(; supplied=effect_scale + 1.0))))
end

# The input opens the sub-model to declare the parameter, and the call has to finish that one.
@testitem "slic: an input that reads a parameter of its own sub-model leaves each prior once" tags=[:slic, :submodel, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using BridgeStan, StanBlocks
    using .StanBlocksTestSetup: stan_block
    import StanBlocks.stan: @deffun, instantiate, stan_model
    P = Module(gensym(:OwnParameter))
    Core.eval(P, :(using StanBlocks; import StanBlocks.stan: @deffun))
    Core.eval(P, :(@deffun @inline shifted(v) = begin w = v + 1.0; w end))
    Core.eval(P, :(@slic component(v) = begin scale ~ normal(v, 1.0); return scale * supplied end))
    Core.eval(P, :(@slic outer(v) = begin inner ~ component(v; supplied = given); return inner + 1.0 end))
    model(body) = Core.eval(P, :(@slic (; y = 0.4) begin a ~ normal(0.0, 1.0); $(body.args...); y ~ normal(effect, 1.0) end))
    density(m) = begin
        problem = Base.invokelatest(instantiate, Base.invokelatest(stan_model, m))
        [BridgeStan.log_density(problem.model, [a, scale]; propto=false) for (a, scale) in ((0.3, -0.7), (-1.2, 0.5))]
    end
    for (call, parameter, value) in (
            (:(component(a; supplied = effect_scale + 1.0)), :effect_scale, :(effect_scale * (effect_scale + 1.0))),
            (:(component(a; supplied = effect_scale)), :effect_scale, :(effect_scale * effect_scale)),
            (:(component(a; supplied = shifted(effect_scale))), :effect_scale, :(effect_scale * (effect_scale + 1.0))),
            (:(outer(a; given = 2.0 * effect_inner_scale)), :effect_inner_scale, :(effect_inner_scale * 2.0 * effect_inner_scale + 1.0)))
        composed = model(:(begin effect ~ $call end))
        code = Base.invokelatest(stan_code, composed)
        @test count("$parameter ~ normal(a, 1.0);", stan_block(code, "model")) == 1
        @test density(composed) ≈ density(model(:(begin $parameter ~ normal(a, 1.0); effect = $value end)))
    end
end
