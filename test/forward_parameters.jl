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
