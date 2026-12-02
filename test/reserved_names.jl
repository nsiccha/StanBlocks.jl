@testitem "slic: reserved identifiers escape without collisions" tags=[:slic, :regression, :stanc] begin
    import StanBlocks as SB

    # Check every keyword at the emitter boundary, including words Julia's
    # parser does not permit as source bindings. C++-only keywords stay legal.
    model = SB.StanModel(:reserved_names)
    originals = [sort!(collect(SB._STAN_RESERVED_IDENTIFIERS));
        :offset_; :slic_var_offset_v; :slic_var_slic_var_offset_v_v;
        :value__; :density_lupdf; :density_lupmf; :public; :class; :double]
    for name in originals
        SB.content(SB.block(model, :data))[name] =
            SB.StanExpr(name, SB.StanType(SB.types.real; value=0.25, qual=:data))
    end
    emitted = SB._stan_identifier.(originals)
    @test length(unique(emitted)) == length(originals)
    @test SB._stan_identifier(:offset) == :slic_var_offset_v
    @test SB._stan_identifier(:offset_) == :offset_
    @test SB._stan_identifier.([:public, :class, :double]) == [:public, :class, :double]
    code = stan_code(model)
    check = SB.stanc_check(code)
    @test check.ok
    check.ok || @info check.output

    ragged = @slic (; lower=[[0.1], [0.2, 0.3]]) begin
        offset ~ normal(0, 1)
        lower ~ normal(offset, 1)
    end
    ri = stan_interface(ragged)
    @test only(o["segments_rule"] for o in ri["outputs"] if o["name"] == "lower_gen") ==
        Dict("rule" => "groups_of", "of" => "slic_var_lower_v")
    @test only(o["segments"] for o in ri["outputs"] if o["name"] == "lower_gen") == [1, 3]
    @test SB.stanc_check(stan_code(ragged)).ok
    @test Set(keys(SB.stan_data(model))) == Set(emitted)
    @test all(n -> occursin("real $n;", code), emitted)
    @test stan_code(model) == code
    @test collect(keys(SB.content(SB.block(model, :data)))) == originals
end

@testitem "slic: reserved bindings preserve SLIC data and descriptor names" tags=[:slic, :descriptor, :interface, :regression, :stanc] begin
    import StanBlocks as SB
    component = @slic begin
        error ~ normal(0, 1)
        return error
    end
    ordinary_component = @slic begin
        offset ~ normal(0, 1)
        return offset
    end
    models = [
        @slic(begin offset ~ normal(0, 1) end),
        @slic((; lower=0.25), begin x ~ normal(lower, 1) end),
        @slic(begin x ~ normal(0, 1); upper = x + 1; return upper end),
        @slic(begin fatal ~ component() end),
        @slic(begin node ~ ordinary_component() end),
        @slic(begin shift ~ normal(0, 1) end),
        @slic((; y=[[.1,.2],Float64[]], at=[[1,2],Int[]], signal=[[1.,2.],[3.,4.,5.]]), begin
            offset ~ normal(0, 1)
            loc ~ plate(y, at, signal) do ys, picks, xs
                fitted = offset .+ xs[picks]
                ys ~ normal(fitted, 1)
                fitted
            end
            return loc
        end),
    ]
    for m in models
        check = SB.stanc_check(stan_code(m))
        @test check.ok
        check.ok || @info check.output
    end
    @test occursin(r"real slic_var_fatal_error_v[ ;=]", stan_code(models[4]))
    @test occursin(r"real node_offset[ ;=]", stan_code(models[5]))
    @test occursin(r"real shift[ ;=]", stan_code(models[6]))

    m = @slic (; lower=[0.1, 0.2], upper=2, slic_var_offset_v=0.3) begin
        offset::vector[upper] ~ normal(0, 1)
        offset_ ~ normal(slic_var_offset_v, 1)
        lower ~ normal(offset .+ offset_, 1)
    end
    traced = SB.stan_model(m)
    code = stan_code(traced)
    d = stan_descriptor(traced)
    @test only(i.stan_name for i in d.inputs if i.name == :lower) == :slic_var_lower_v
    @test only(o.stan_name for o in d.outputs if o.name == :offset) == :slic_var_offset_v
    @test :lower in SB.required_inputs(d)
    @test :offset in stan_operation(d, :fit).outputs
    @test stan_unc_names(d) == ["slic_var_offset_v.1", "slic_var_offset_v.2", "offset_"]
    data = SB.JSON.parse(stan_data_json(d))
    @test data["slic_var_lower_v"] == [0.1, 0.2]
    @test data["slic_var_slic_var_offset_v_v"] == 0.3
    iface = stan_interface(d)
    @test only(i["name"] for i in iface["data"] if i["slic_name"] == "lower") == "slic_var_lower_v"
    @test only(o["size"] for o in iface["outputs"] if o["slic_name"] == "offset") == ["slic_var_upper_v"]
    @test only(o["source"] for o in iface["outputs"] if o["name"] == "lower_gen") == "slic_var_lower_v"
    @test only(i["computed"]["of"] for i in iface["data"] if i["name"] == "lower_n") == "slic_var_lower_v"
    rebound = traced(; lower=[0.4, 0.5, 0.6], upper=3, slic_var_offset_v=0.7)
    @test stan_code(rebound) == code
    @test SB.JSON.parse(stan_data_json(rebound))["slic_var_lower_v"] == [0.4, 0.5, 0.6]
    @test stan_unc_names(rebound) == ["slic_var_offset_v.1", "slic_var_offset_v.2", "slic_var_offset_v.3", "offset_"]
    @test SB.JSON.parse(stan_data_json(traced)) == data
    check = SB.stanc_check(code)
    @test check.ok
    check.ok || @info check.output
end

@testitem "slic: reserved UDF arguments locals and dimensions" tags=[:slic, :regression, :stanc] begin
    import StanBlocks as SB
    @deffun reserved_sum(lower::vector[upper], extra::vector[upper])::real = begin
        offset = 0.0
        for multiplier in 1:upper
            offset += lower[multiplier] + extra[multiplier]
        end
        if offset < 0
            print("offset lower upper")
        end
        return offset
    end
    m = @slic (; lower=[0.1, 0.2], extra=[0.3, 0.4], y=0.5) begin
        offset ~ normal(reserved_sum(lower, extra), 1; lower=0)
        y ~ normal(offset, 1)
    end
    code = stan_code(m)
    check = SB.stanc_check(code)
    @test check.ok
    check.ok || @info check.output
    @test occursin("real<lower=0>", code)
    @test occursin("\"offset lower upper\"", code)
    @test occursin("vector slic_var_lower_v", code)
    @test occursin("int slic_var_upper_v", code)

    @deffun reserved_apply(f, x::real)::real = f(x)
    captured = @slic (; lower=[0.1, 0.2], y=0.5) begin
        offset ~ normal(0, 1)
        z = reserved_apply(t -> sum(lower) + offset * t, 0.3)
        y ~ normal(z, 1)
    end
    check = SB.stanc_check(stan_code(captured))
    @test check.ok
    check.ok || @info check.output
end

@testitem "slic: escaped names execute and return logical generated names" tags=[:slic, :descriptor, :interface, :regression, :bridgestan] begin
    import StanBlocks as SB
    import BridgeStan
    import LogDensityProblems
    m = @slic (; lower=0.25, slic_var_obs=[0.1, 0.2]) begin
        offset ~ normal(lower, 1)
        slic_var_obs ~ normal(offset, 1)
    end
    d = stan_descriptor(m)
    p = stan_execute(d, :instantiate; nan_on_error=false)
    @test BridgeStan.param_unc_names(p.model) == stan_unc_names(d)
    @test BridgeStan.param_names(p.model) == ["slic_var_offset_v"]
    # The density problem drops parameter-independent normalizing constants.
    expected = -((0.4 - 0.25)^2 + (0.1 - 0.4)^2 + (0.2 - 0.4)^2)/2
    @test LogDensityProblems.logdensity(p, [0.4]) ≈ expected
    pred = stan_execute(d, :predict; problem=p, draws=[0.4], seed=123)
    @test keys(pred) == (:slic_var_obs_gen,)
    @test length(pred.slic_var_obs_gen) == 2
    ll = stan_execute(d, :pointwise_loglik; problem=p, draws=[0.4], seed=123)
    @test keys(ll) == (:slic_var_obs_likelihood,)
    @test ll.slic_var_obs_likelihood ≈ [-log(2pi)/2 - (y-0.4)^2/2 for y in [0.1, 0.2]]
    rebound = SB.stan_model(m)(; lower=-0.5, slic_var_obs=[0.6])
    rd = stan_descriptor(rebound)
    rp = stan_execute(rd, :instantiate; nan_on_error=false)
    @test LogDensityProblems.logdensity(rp, [0.4]) ≈ -((0.4 + 0.5)^2 + (0.6 - 0.4)^2)/2
    @test length(stan_execute(rd, :predict; problem=rp, draws=[0.4], seed=123).slic_var_obs_gen) == 1
end
