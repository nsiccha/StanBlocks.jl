"""
`/` on two integers is real division, as in Julia (decision 12ehvh9, todo
14vbs5d). It used to emit Stan's truncating `k / 2`, so a `@deffun` body,
a model-scope binding or a bound meant `1` where its source reads `1.5`, even
with a declared `::real` result. The quotient is now emitted with a promoted
numerator, `(k * 1.0) / 2`, and the Julia layer agrees. Integer division is `÷`
(Stan's `%/%`). Where an integer is needed from `/`, the program fails at trace
time naming `÷`: a size, `m = m / 2` and `m /= 2` on an integer local, and the
positions of the second item below.
"""
@testitem "slic: two integers divide as in Julia, and ÷ is integer division" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun @juliacompat iq_half(k::int)::real = k / 2
    @deffun iq_quot(k::int)::int = k ÷ 2
    @deffun iq_rebind(k::int)::int = begin
        m = k
        m = m / 2
        m
    end
    @deffun iq_update(k::int)::int = begin
        m = k
        m /= 2
        m
    end
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    m = @slic (; k = 3, v = [3, 1, 2], y = 0.3) begin
        h = k / 2
        s ~ normal(0.0, 1.0)
        half = s + k / 2
        neg = s + -k / 2
        mag = s + abs(k) / 2
        product = s + prod(v[1:2]) / 2
        part = s + segment(v, 1, 2)[1] / 2
        y ~ normal(s + h + iq_half(k) + iq_quot(k), 1.0)
    end
    code = stan_code(m)
    @test occursin("real h = ((k * 1.0) / 2);", code)
    @test occursin("return ((k * 1.0) / 2);", stan_block(code, "functions"))
    @test occursin("return (k %/% 2);", stan_block(code, "functions"))
    @test stanc_compiles(m)
    # The Julia method agrees with the emitted Stan.
    @test Base.invokelatest(iq_half, 3) === 1.5
    # BridgeStan reads the quotients back at `s = 0`: 1.5, not 1. An integer that
    # was typed `real` (`-k`, `abs(k)`, `prod(v)`, `segment(v, i, n)`) skipped the
    # promotion, and Stan truncated its quotient.
    p = instantiate(stan_model(m))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    values = BridgeStan.param_constrain(p.model, [0.0]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    at_zero(name) = values[findfirst(==(name), names)]
    @test at_zero("half") == 1.5
    @test at_zero("neg") == -1.5
    @test at_zero("mag") == 1.5
    @test at_zero("product") == 1.5
    @test at_zero("part") == 1.5

    # Refused where an integer is needed from `/`.
    @test occursin("stores a real into the integer `m`", errmsg(@slic((; k = 3, y = 0.3), begin
        y ~ normal(iq_rebind(k), 1.0)
    end)))
    @test occursin("`m /= …` divides the integer `m`", errmsg(@slic((; k = 3, y = 0.3), begin
        y ~ normal(iq_update(k), 1.0)
    end)))
    @test occursin("a size must be an integer", errmsg(@slic((; k = 4, y = [0.3, 0.1]), begin
        v ~ normal(0.0, 1.0; n = k / 2); y ~ normal(v, 1.0)
    end)))
    @test occursin("a size must be an integer", errmsg(@slic((; k = 4, y = [0.3, 0.1]), begin
        v::vector[k / 2] ~ normal(0.0, 1.0); y ~ normal(v, 1.0)
    end)))
    halved = @slic (; k = 4, y = [0.3, 0.1]) begin
        v::vector[k ÷ 2] ~ normal(0.0, 1.0); y ~ normal(v, 1.0)
    end
    @test occursin("vector[(k %/% 2)] v;", stan_code(halved))
    @test stanc_compiles(halved)
end

"""
A dot between two numbers changes nothing in Julia, so `n ./ k` on two integers
is the real quotient too (snag `dotted-integer-q-41eefc8a`). It was emitted as
Stan's `n ./ k`, which rounds toward zero, and `n .* k` was typed `real`, so
`(n .* k) / m` skipped the promotion and was rounded as well.
"""
@testitem "slic: two integers divide as in Julia with a dot too" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun @juliacompat iqd_quot(n::int, k::int)::real = n ./ k
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end

    n, k, m, c, d = 1, 8, 3, [7, 2], [2, 3]
    model = @slic (; n, k, m, c, d, y = 0.3) begin
        b ~ normal(0.0, 1.0)
        product = n .* k
        literals = b + 1 ./ 8
        quotient = b + n ./ k
        negative = b + -k ./ m
        entries = b + c[1] ./ c[2]
        of_product = b + (n .* k) ./ m
        undotted = b + (n .* k) / m
        nested = b + (k ./ m) ./ m
        arrays = b + sum(c ./ d)
        scaled = b + sum(c ./ 2)
        called = b + iqd_quot(n, k)
        y ~ normal(b * (1 ./ 8) + b * (n ./ k), 1.0)
    end
    code = stan_code(model)
    @test occursin("((1 * 1.0) / 8)", code)
    @test occursin("((n * 1.0) / k)", code)
    @test occursin("return ((n * 1.0) / k);", stan_block(code, "functions"))
    @test occursin("int product = (n .* k);", code)
    @test stanc_compiles(model)
    @test Base.invokelatest(iqd_quot, n, k) === 0.125

    p = instantiate(stan_model(model))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    values = BridgeStan.param_constrain(p.model, [0.0]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    at_zero(name) = values[findfirst(==(name), names)]
    @test at_zero("literals") == 1 ./ 8
    @test at_zero("quotient") == n ./ k
    @test at_zero("negative") ≈ -k ./ m
    @test at_zero("entries") == c[1] ./ c[2]
    @test at_zero("of_product") ≈ (n .* k) ./ m
    @test at_zero("undotted") ≈ (n .* k) / m
    @test at_zero("nested") ≈ (k ./ m) ./ m
    @test at_zero("arrays") ≈ sum(c ./ d)
    @test at_zero("scaled") ≈ sum(c ./ 2)
    @test at_zero("called") == 0.125
    # The density reads the quotient: the mean at `b = 2` is 0.5, not 0.
    logpdf(x, mu) = -0.5 * (x - mu)^2 - 0.5 * log(2pi)
    @test BridgeStan.log_density(p.model, [2.0]; propto=false) ≈ logpdf(2.0, 0.0) + logpdf(0.3, 0.5)

    # A place that needs an integer refuses the quotient, naming `÷`, and takes
    # the product.
    message = errmsg(@slic((; m = 2, y = 0.3), begin
        x ~ std_normal(; n = 4); y ~ normal(x[4 ./ m], 1.0)
    end))
    @test occursin("The index of `x`", message)
    @test occursin("write `÷` for integer division", message)
    @test stanc_compiles(@slic((; m = 2, y = 0.3), begin
        x ~ std_normal(; n = 4); y ~ normal(x[2 .* m], 1.0)
    end))
end

"""
A range bound, an index, a declared or built size and an `::int` result need an
integer too (snag `integer-slash-as-1d583c5c`). A real there traced and only
stanc refused it, against the generated program. Each refusal has a `÷` twin
that stanc accepts, and integer-valued calls stay valid bounds.
"""
@testitem "slic: a real range bound, index, size or int result is refused, naming ÷" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        iqp_upper(x::vector[n], m::int)::real = begin; s = 0.0; for j in 1:(n / m); s += x[j]; end; s; end
        iqp_upper_int(x::vector[n], m::int)::real = begin; s = 0.0; for j in 1:(n ÷ m); s += x[j]; end; s; end
        iqp_lower(x::vector[n], m::int)::real = begin; s = 0.0; for j in (n / m):n; s += x[j]; end; s; end
        iqp_lower_int(x::vector[n], m::int)::real = begin; s = 0.0; for j in (n ÷ m):n; s += x[j]; end; s; end
        iqp_collect(x::vector[n], m::int)::real = sum([x[j] for j in 1:(n / m)])
        iqp_collect_int(x::vector[n], m::int)::real = sum([x[j] for j in 1:(n ÷ m)])
        iqp_index(x::vector[n], m::int)::real = x[n / m]
        iqp_index_int(x::vector[n], m::int)::real = x[n ÷ m]
        iqp_store(x::vector[n], m::int)::real = begin; z = x; z[n / m] = 1.0; sum(z); end
        iqp_store_int(x::vector[n], m::int)::real = begin; z = x; z[n ÷ m] = 1.0; sum(z); end
        iqp_local(x::vector[n], m::int)::real = begin; z::vector[n / m]; z .= x[1:m]; sum(z); end
        iqp_local_int(x::vector[n], m::int)::real = begin; z::vector[n ÷ m]; z .= x[1:m]; sum(z); end
        iqp_built(x::vector[n], m::int)::real = sum(rep_vector(1.0, n / m))
        iqp_built_int(x::vector[n], m::int)::real = sum(rep_vector(1.0, n ÷ m))
        iqp_result(x::vector[n], m::int)::int = begin; if m > 1; return n / m; end; return 1; end
        iqp_result_int(x::vector[n], m::int)::int = begin; if m > 1; return n ÷ m; end; return 1; end
        # `while` takes a condition, not an integer: a real comparison is valid.
        iqp_while(x::vector[n], m::int)::real = begin
            j = 1
            s = 0.0
            while j <= n / m
                s += x[j]
                j += 1
            end
            s
        end
        # Integer-valued calls stay integers, so they stay valid bounds.
        iqp_integers(x::vector[n], m::int, k::int[p])::real = begin
            s = 0.0
            for j in abs(-m):(-m + 4); s += x[j]; end
            for j in 1:prod(k); s += x[j]; end
            for j in 1:max(segment(k, 1, 2)); s += x[j]; end
            s
        end
    end
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    model(f) = @slic (; f, y = 0.3) begin
        x ~ std_normal(; n = 4)
        y ~ normal(f(x, 2), 1.0)
    end
    for (f, f_int, what) in (
        (iqp_upper, iqp_upper_int, "The end of a range is the real `((n * 1.0) / m)`, but a range bound"),
        (iqp_lower, iqp_lower_int, "The start of a range is the real `((n * 1.0) / m)`, but a range bound"),
        (iqp_collect, iqp_collect_int, "The end of a range"),
        (iqp_index, iqp_index_int, "The index of `x` is the real `((n * 1.0) / m)`, but an index"),
        (iqp_store, iqp_store_int, "The index of `z`"),
        (iqp_local, iqp_local_int, "The size of `z` is the real `((n * 1.0) / m)`, but a size"),
        (iqp_built, iqp_built_int, "The size of `rep_vector(::real, ::real)`"),
        (iqp_result, iqp_result_int, "The result of `iqp_result`"),
    )
        message = errmsg(model(f))
        @test occursin(what, message)
        @test occursin("must be an integer. `/` gives a real (as in Julia); write `÷`", message)
        @test stanc_compiles(model(f_int))
    end
    @test stanc_compiles(model(iqp_while))
    @test stanc_compiles(@slic((; k = [2, 1], y = 0.3), begin
        x ~ std_normal(; n = 4); y ~ normal(iqp_integers(x, 2, k), 1.0)
    end))

    # The same positions in a model body.
    @test occursin("The end of a range", errmsg(@slic((; m = 2, y = 0.3), begin
        x ~ std_normal(; n = 4); y ~ normal(sum(x[1:(4 / m)]), 1.0)
    end)))
    @test occursin("The index of `x`", errmsg(@slic((; m = 2, y = 0.3), begin
        x ~ std_normal(; n = 4); y ~ normal(x[4 / m], 1.0)
    end)))
    @test occursin("The end of a range", errmsg(@slic((; m = 2, y = [0.3, 0.1]), begin
        s ~ std_normal()
        @plate for i in 1:(4 / m); y[i] ~ normal(s, 1.0); end
    end)))
    @test occursin("The size of `x`", errmsg(@slic((; m = 2, y = 0.3), begin
        x::vector[4 / m]; x[1:2] ~ std_normal(); y ~ normal(sum(x), 1.0)
    end)))
end
