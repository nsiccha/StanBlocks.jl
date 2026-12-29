"""
`(; r, s) = t` takes the fields `r` and `s` of `t`, wherever they stand in it.

A tuple in Stan has no names. The emitted code was `(r, s) = t;`, which goes by place, so with
`t = (; s = m, r = 3.0 * m)` a model computed with `r` and `s` exchanged, without a message, while the
Julia method of the same function took them by name (todo 0ixsinq).
"""
@testmodule NamedTargets begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_code, stan_model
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
        nested=:(begin t = ((; s = a, r = 3.0 * m), 1.0); ((; r, s), k) = t; r + 10.0 * s + k end),
        in_loop=:(begin r = m; s = a; for i in 1:2; (; r, s) = (; s = s + r, r = 3.0 * r); end; r + 10.0 * s end),
        in_branch=:(begin r = a; s = 0.0; if m > 0.0; (; r, s) = (; s = a, r = 3.0 * m); end; r + 10.0 * s end),
        in_closure=:(begin r = a; s = 0.0; g = z -> begin (; r, s) = (; s = z, r = 3.0 * z); r end; g(m) + 10.0 * s end),
    )
    @deffun @juliacompat nt_make(a::real, m::real) = begin (; s = a, r = 3.0 * m) end
    # Each as a Stan function of its own and written into the model. Both have a Julia method.
    for (name, body) in pairs(BODIES)
        @eval @deffun @juliacompat $(Symbol(:nf_, name))(a::real, m::real)::real = $body
        @eval @deffun @juliacompat @inline $(Symbol(:ni_, name))(a, m) = $body
    end
    const CALLS = [Symbol(prefix, name) for name in keys(BODIES) for prefix in (:nf_, :ni_)]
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
    likelihood = :(y ~ normal(r + 10.0 * s, 1.0))
    # Every model next to the one that has the values written out.
    pairs = (
        variable=([:(t = (; s = m, r = 3.0 * a)), :((; r, s) = t), likelihood], [:(r = 3.0 * a), :(s = m), likelihood]),
        call=([:((; r, s) = nt_make(a, m)), likelihood], [:(r = 3.0 * m), :(s = a), likelihood]),
        data=([:((; r, s) = rec), :(y ~ normal(r + 10.0 * s * m, a))], [:(y ~ normal(3.0 + 20.0 * m, a))]),
        plate=([:(@plate for i in 1:3; (; r, s) = nt_make(a, x[i] * m); z[i] ~ normal(r + 10.0 * s, 1.0); end)],
            [:(@plate for i in 1:3; r = 3.0 * x[i] * m; s = a; z[i] ~ normal(r + 10.0 * s, 1.0); end)]),
    )
    @testset "$name" for (name, both) in Base.pairs(pairs)
        named, plain = map(N.posterior ∘ N.model_of, both)
        for q in ([0.3, -0.7], [-1.1, 1.9])
            @test BridgeStan.log_density(named.model, q) ≈ BridgeStan.log_density(plain.model, q)
        end
    end
end
