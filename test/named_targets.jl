"""
`(; r, s) = t` takes the fields `r` and `s` of `t`, wherever they stand in it.

A tuple in Stan has no names. The emitted code was `(r, s) = t;`, which goes by place, so with
`t = (; s = m, r = 3.0 * m)` a model computed with `r` and `s` exchanged, without a message, while the
Julia method of the same function took them by name (todo 0ixsinq).
"""
@testmodule NamedTargets begin
    using StanBlocks
    import StanBlocks.stan: @deffun, ValueUDF, instantiate, stan_code, stan_model
    import BridgeStan
    const BODIES = (
        # The order of the fields, for variables that have a value already and for new ones.
        order=:(begin r = 0.0; s = 0.0; t = (; s = m, r = 3.0 * m); (; r, s) = t; r + 10.0 * s end),
        same_order=:(begin r = 0.0; s = 0.0; t = (; s = m, r = 3.0 * m); (; s, r) = t; r + 10.0 * s end),
        fresh=:(begin t = (; s = m, r = 3.0 * m); (; r, s) = t; r + 10.0 * s end),
        fresh_same_order=:(begin t = (; s = m, r = 3.0 * m); (; s, r) = t; r + 10.0 * s end),
        # Fields that nobody asks for.
        one_of_three=:(begin t = (; s = m, r = 3.0 * m, q = a); (; r) = t; r end),
        two_of_three=:(begin q = 0.0; t = (; s = m, r = 3.0 * m, q = a); (; q, s) = t; q + 10.0 * s end),
        # A record that is written there, or comes from a function.
        written=:(begin r = 0.0; s = 0.0; (; r, s) = (; s = a, r = 3.0 * m); r + 10.0 * s end),
        written_fresh=:(begin (; r, s) = (; s = a, r = 3.0 * m); r + 10.0 * s end),
        called=:(begin r = 0.0; s = 0.0; (; r, s) = nt_make(a, m); r + 10.0 * s end),
        called_fresh=:(begin (; r, s) = nt_make(a, m); r + 10.0 * s end),
        kinds=:(begin (; v, r) = (; r = a, v = [m, 2.0 * m]); v[2] + 10.0 * r end),
        # Julia computes all of the right side before it assigns anything.
        exchanged=:(begin r = a; s = m; (; r, s) = (; s = r, r = s); r + 10.0 * s end),
        from_both=:(begin r = a; s = m; (; r, s) = (; s = r + s, r = r - s); r + 10.0 * s end),
        # `s` is the array `w` itself, also after a function has written into it.
        array_written=:(begin w = [m, 2.0]; (; s, r) = (; s = w, r = nt_bump!(w)); s[1] + 100.0 * r end),
        left_out_call=:(begin w = [m, 2.0]; (; s) = (; s = a, r = nt_bump!(w)); s + w[1] end),
        repeated=:(begin r = a; (; r, r) = (; r = r + 1.0); r end),
        documented=:(begin
            r = 0.0
            s = 0.0
            "The two rates."
            (; r, s) = nt_make(a, m)
            r + 10.0 * s
        end),
        with_function=:(begin (; f, b) = (; f = v -> v + 1.0, b = 2.0 * m); f(b) end),
        # The function `nt_use` takes a record apart, and its argument reads a variable from here.
        captured=:(begin r = 2.0 * a; record = m; nt_use(z -> z * r + record, a, m) end),
        nested=:(begin t = ((; s = a, r = 3.0 * m), 1.0); ((; r, s), k) = t; r + 10.0 * s + k end),
        in_loop=:(begin r = m; s = a; for i in 1:2; (; r, s) = (; s = s + r, r = 3.0 * r); end; r + 10.0 * s end),
        in_branch=:(begin r = a; s = 0.0; if m > 0.0; (; r, s) = (; s = a, r = 3.0 * m); end; r + 10.0 * s end),
        in_closure=:(begin r = a; s = 0.0; g = z -> begin (; r, s) = (; s = z, r = 3.0 * z); r end; g(m) + 10.0 * s end),
    )
    @deffun @juliacompat begin
        nt_make(a::real, m::real) = begin (; s = a, r = 3.0 * m) end
        @inline nt_bump!(w) = begin w[1] += 10.0; w[1] end
        @inline nt_start!(w) = begin w[1] = 1.0; w[2] = 2.0; end
        @inline nt_read!(w, z) = begin e = w[1] * z; w[1] = w[1] + 1.0; e end
        nt_use(f, a::real, m::real)::real = begin (; r, s) = nt_make(a, m); f(r) + 10.0 * s end
        nt_apply(f, a::real, m::real)::real = begin f(nt_make(a, m)) end
    end
    # A function that is a value goes its own way through the compiler.
    const nt_value = ValueUDF(:nt_value, [:(nt_value(a::real, m::real)::real = begin
        r = 0.0; s = 0.0; (; r, s) = (; s = a, r = 3.0 * m); r + 10.0 * s end)], @__MODULE__)
    # Each as a Stan function of its own and written into the model. Both have a Julia method. In a
    # model, no `@inline` function can write into an entry of its local array.
    const WRITES = (:array_written, :left_out_call)
    for (name, body) in pairs(BODIES)
        @eval @deffun @juliacompat $(Symbol(:nf_, name))(a::real, m::real)::real = $body
        name in WRITES || @eval @deffun @juliacompat @inline $(Symbol(:ni_, name))(a, m) = $body
    end
    const CALLS = [Symbol(prefix, name) for name in keys(BODIES) for prefix in (name in WRITES ? (:nf_,) : (:nf_, :ni_))]
    model_of(statements) = Core.eval(@__MODULE__,
        :(@slic (; y = 0.2, x = [1.0, 2.0, 3.0], z = [0.1, 0.2, 0.3], rec = (; s = 2.0, r = 3.0)) begin a ~ exponential(1.0); m ~ normal(0.0, 1.0); $(statements...) end))
    posterior(model) = Base.invokelatest(() -> instantiate(stan_model(model)))
end

@testitem "slic: `(; r, s) = t` takes the fields by name, as in Julia" tags=[:slic, :deffun, :bridgestan, :regression] setup=[NamedTargets] begin
    import BridgeStan
    N = NamedTargets
    values = [:($(Symbol(:v_, f)) = $f(a, m)) for f in N.CALLS]
    p = N.posterior(N.model_of([values; :(y ~ normal($(Expr(:call, :+, (Symbol(:v_, f) for f in N.CALLS)...)), 1.0))]))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    @testset "m = $m" for (a, m) in ((0.7, -1.3), (1.9, 0.6))
        draw = BridgeStan.param_constrain(p.model, [log(a), m]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        @testset "$f" for f in N.CALLS
            @test draw[findfirst(==("v_$f"), names)] ≈ getproperty(N, f)(a, m)
        end
    end
end

@testitem "slic: a model takes the fields of a record by name" tags=[:slic, :bridgestan, :regression] setup=[NamedTargets] begin
    import BridgeStan
    N = NamedTargets
    # Every model next to the one that has the values written out.
    models = (
        variable=(:(begin t = (; s = m, r = 3.0 * a); (; r, s) = t; y ~ normal(r + 10.0 * s, 1.0) end),
            :(begin r = 3.0 * a; s = m; y ~ normal(r + 10.0 * s, 1.0) end)),
        call=(:(begin (; r, s) = nt_make(a, m); y ~ normal(r + 10.0 * s, 1.0) end),
            :(begin r = 3.0 * m; s = a; y ~ normal(r + 10.0 * s, 1.0) end)),
        value=(:(begin y ~ normal(nt_value(a, m), 1.0) end), :(begin y ~ normal(3.0 * m + 10.0 * a, 1.0) end)),
        data=(:(begin (; r, s) = rec; y ~ normal(r + 10.0 * s * m, a) end), :(begin y ~ normal(3.0 + 20.0 * m, a) end)),
        plate=(:(begin @plate for i in 1:3; (; r, s) = nt_make(a, x[i] * m); z[i] ~ normal(r + 10.0 * s, 1.0); end end),
            :(begin @plate for i in 1:3; r = 3.0 * x[i] * m; s = a; z[i] ~ normal(r + 10.0 * s, 1.0); end end)),
        plate_local=(:(begin r = 2.0 * a; @plate for i in 1:3; local (; r, s) = nt_make(a, x[i] * m); z[i] ~ normal(r + 10.0 * s, 1.0); end end),
            :(begin @plate for i in 1:3; z[i] ~ normal(3.0 * x[i] * m + 10.0 * a, 1.0); end end)),
        plate_closure=(:(begin q = 2.0 * a; @plate for i in 1:3; local q = nt_apply(t -> begin r = 0.0; s = 0.0; (; r, s) = t; r - s end, a, x[i] * m); z[i] ~ normal(q, 1.0); end end),
            :(begin @plate for i in 1:3; z[i] ~ normal(3.0 * x[i] * m - a, 1.0); end end)),
        plate_draw=(:(begin @plate for i in 1:3; local q ~ normal(nt_apply(t -> begin r = 0.0; s = 0.0; (; r, s) = t; r - s end, a, x[i] * m), 1.0); z[i] ~ normal(q, 1.0); end end),
            :(begin @plate for i in 1:3; local q ~ normal(3.0 * x[i] * m - a, 1.0); z[i] ~ normal(q, 1.0); end end)),
    )
    @testset "$name" for (name, both) in pairs(models)
        named, plain = map(b -> N.posterior(N.model_of(b.args)), both)
        for q in ([0.3, -0.7, 0.2, -0.4, 0.9], [-1.1, 1.9, 0.0, 0.3, 1.2])
            q = q[1:BridgeStan.param_unc_num(named.model)]
            @test BridgeStan.log_density(named.model, q) ≈ BridgeStan.log_density(plain.model, q)
        end
    end
    # A record that is written in a model is no variable of its own, so its fields don't share what one
    # of them is: `ly` is data here, and `mu` isn't held out with `group`.
    code(body) = replace(Base.invokelatest(N.stan_code, Core.eval(N, :(@slic (; y = [0.1, 0.2], z = [0.3, 0.4], group = $(StanBlocks.maybecv)(:group, [1, 2])) begin
        a ~ exponential(1.0); b ~ normal(0.0, 1.0; n = 2); $(body.args...) end))), r"\s+" => " ")
    @test code(:(begin (; ly, mu) = (; mu = 2.0 * a, ly = log(z)); ly ~ normal(mu, 1.0) end)) ==
        code(:(begin ly = log(z); mu = 2.0 * a; ly ~ normal(mu, 1.0) end))
    @test code(:(begin (; mu, nu) = (; nu = b[group], mu = 2.0 * a); y ~ normal(mu, 1.0); z ~ normal(nu, 1.0) end)) ==
        code(:(begin nu = b[group]; mu = 2.0 * a; y ~ normal(mu, 1.0); z ~ normal(nu, 1.0) end))
    @test code(:(begin o ~ plate(y, group) do yi, k; (; mu, nu) = (; nu = b[k], mu = 2.0 * a); yi ~ normal(mu, 1.0); nu end; z ~ normal(o, 1.0) end)) ==
        code(:(begin o ~ plate(y, group) do yi, k; nu = b[k]; mu = 2.0 * a; yi ~ normal(mu, 1.0); nu end; z ~ normal(o, 1.0) end))
    # The fields are computed in their order, also one that no name takes.
    @test code(:(begin w::vector[2]; nt_start!(w); (; r, s) = (; s = nt_read!(w, a), r = w[1] * a); y ~ normal(r + s, 1.0) end)) ==
        code(:(begin w::vector[2]; nt_start!(w); s = nt_read!(w, a); r = w[1] * a; y ~ normal(r + s, 1.0) end))
    @test code(:(begin w::vector[2]; nt_start!(w); (; r) = (; s = nt_read!(w, a), r = 2.0 * a); y ~ normal(r + w[1], 1.0) end)) ==
        code(:(begin w::vector[2]; nt_start!(w); s__field = nt_read!(w, a); r = 2.0 * a; y ~ normal(r + w[1], 1.0) end))
    # `merge` replaces such a statement as a whole.
    call = N.model_of(models.call[1].args)
    merged, plain = N.posterior(merge(call, :((; r, s) = nt_make(m, a)))), N.posterior(N.model_of([:(y ~ normal(3.0 * a + 10.0 * m, 1.0))]))
    @test BridgeStan.log_density(merged.model, [0.3, -0.7]) ≈ BridgeStan.log_density(plain.model, [0.3, -0.7])
end

@testitem "slic: a field that a record doesn't have stops with a message" tags=[:slic, :regression] setup=[NamedTargets] begin
    N = NamedTargets
    code(b) = Base.invokelatest(N.stan_code, N.model_of(b.args))
    @test_throws "`rec` has no field `q`. Its fields are `s` and `r`." code(:(begin (; r, q) = rec; y ~ normal(r + q, a) end))
    @test_throws "The right side of `(; …, q, …) = …` has no field `q`" code(:(begin (; r, q) = nt_make(a, m); y ~ normal(r + q, a) end))
    @test_throws "the right side has no field `q`" code(:(begin (; r, q) = (; r = m, s = a); y ~ normal(r + q, a) end))
end
