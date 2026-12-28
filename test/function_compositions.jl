"""
In Stan code, `(sin ∘ exp)(v)` was `(v)`, without a message: a call of a value that is computed where
it is called lost that value (todo 1wk7s57).
"""
@testmodule FunctionCompositions begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    const X = [0.3, -0.4]
    @deffun begin
        @juliacompat @inline fc_scaled(z) = begin v -> begin v * z end end
        @juliacompat fc_minus(a::real, b::real)::real = begin a - 2.0 * b end
        @juliacompat fc_any(a::real)::real = begin 3.0 * a end
        @juliacompat fc_any(a::real, b::real)::real = begin a * b end
        # One's own under a name of Stan's.
        @juliacompat square(v::real)::real = begin 100.0 * v end
        @juliacompat fc_default(v::vector[k], g = sin ∘ square)::real = begin sum(jmap(g, v)) end
        # Here `g` gets two arguments, and above one.
        @juliacompat fc_other(g, a::real, b::real)::real = begin g(a, b) end
        @juliacompat @inline fc_same(v) = begin v end
        @juliacompat @inline fc_two(a, b) = begin a[1] = 50.0; b[1] end
    end
    const CASES = (
        called = (x -> sin(exp(x[1])), :((sin ∘ exp)(x[1]))),
        three = (x -> sin(exp(cos(x[1]))), :((sin ∘ exp ∘ cos)(x[1]))),
        grouped = (x -> sin(exp(cos(x[1]))), :((sin ∘ (exp ∘ cos))(x[1]))),
        # The last function takes all arguments.
        two_arguments = (x -> exp(x[1] - 2.0 * x[2]), :((exp ∘ fc_minus)(x[1], x[2]))),
        assigned = (x -> sin(exp(x[1])) + sin(exp(x[2])), :(begin h = sin ∘ exp; h(x[1]) + h(x[2]) end)),
        mapped = (x -> sum(sin.(exp.(x))), :(sum(jmap(sin ∘ exp, x)))),
        dotted = (x -> sum(sin.(exp.(x))), :(sum((sin ∘ exp).(x)))),
        in_comprehension = (x -> sum(sin.(exp.(x))), :(sum([(sin ∘ exp)(v) for v in x]))),
        closures = (x -> 3.0 * exp(2.0 * x[1]), :(begin p = v -> 3.0 * v; (p ∘ exp ∘ (v -> 2.0 * v))(x[1]) end)),
        made = (x -> 3.0 * exp(x[1]), :((fc_scaled(3.0) ∘ exp)(x[1]))),
        # A name takes as many arguments as its calls have.
        named_two = (x -> exp(x[1] - 2.0 * x[2]), :(begin h = exp ∘ fc_minus; h(x[1], x[2]) end)),
        named_any = (x -> exp(3.0 * x[1]) + exp(x[1] * x[2]), :(begin h = exp ∘ fc_any; h(x[1]) + h(x[1], x[2]) end)),
        own = (x -> 100.0 * exp(x[1]), :((square ∘ exp)(x[1]))),
        own_named = (x -> 100.0 * exp(x[1]), :(begin h = square ∘ exp; h(x[1]) end)),
        own_dotted = (x -> 100.0 * sum(exp.(x)), :(sum((square ∘ exp).(x)))),
        own_default = (x -> sum(sin.(100.0 .* x)), :(fc_default(x))),
        broadcast_two = (x -> sum(exp.(x .- 2.0 .* x)), :(sum((exp ∘ fc_minus).(x, x)))),
        broadcast_named = (x -> sum(exp.(x .- 2.0 .* x)), :(begin h = exp ∘ fc_minus; sum(h.(x, x)) end)),
        # `sum(x)` is computed once.
        computed = (x -> sum(sum(x) .* exp.(x)), :(sum(jmap(fc_scaled(sum(x)) ∘ exp, x)))),
        computed_named = (x -> sum(x) * exp(x[1]), :(begin h = fc_scaled(sum(x)) ∘ exp; h(x[1]) end)),
        same_name = (x -> 2.0 * exp(x[1]), :(begin composed_arg = 2.0; h = (v -> v * composed_arg) ∘ exp; h(x[1]) end)),
        nested = (x -> sin(2.0 * exp(cos(x[1]))), :(begin h = (sin ∘ fc_scaled(2.0)) ∘ (exp ∘ cos); h(x[1]) end)),
        gives_back = (x -> 50.0, :(begin w = x; fc_two(w, (fc_same ∘ fc_same)(w)) end)),
        writes = (x -> x[1] + 50.0 + sin(x[1]), :(begin w = x; e = (sin ∘ (v -> begin w[1] = 5.0; v[1] end))(to_vector(w)); x[1] + 10.0 * w[1] + e end)),
        in_block = (x -> sin(x[1]), :((begin sin end)(x[1]))),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:fc_call_, name))(x::vector[k])::real = begin $call end))
    end
    stan_values() = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal((sin ∘ exp)(x[1]), 1.0)
            in_model = (square ∘ exp)(x[1])
            $([:($(Symbol(:v_, i)) = $(Symbol(:fc_call_, name))(x)) for (i, name) in enumerate(keys(CASES))]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== name]) for name in (string.("v_", 1:length(CASES))..., "in_model")]
    end
end

@testitem "a composition `f ∘ g` calls both functions in Stan code" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[FunctionCompositions] begin
    F = FunctionCompositions
    values = F.stan_values()
    @test last(values) ≈ 100.0 * exp(F.X[1])
    @testset "$name" for (name, (want, _), stan) in zip(keys(F.CASES), F.CASES, values)
        @test getproperty(F, Symbol(:fc_call_, name))(F.X) ≈ want(F.X)
        @test stan ≈ want(F.X)
    end
end

@testitem "a computed value that is called is refused" tags=[:slic, :regression] begin
    import StanBlocks.stan: @deffun, @slic, stan_code
    code(call) = begin
        M = Module(gensym(:Refused))
        Core.eval(M, :(using StanBlocks; import StanBlocks.stan: @deffun))
        Core.eval(M, :(@deffun f(x::vector[k])::real = begin $call end))
        string(Base.invokelatest(stan_code, Core.eval(M, :(@slic (; K=2, obs=0.2) begin x::vector[K] ~ normal(0.0, 1.0); obs ~ normal(f(x), 1.0) end))))
    end
    @test_throws "but it is a real value" code(:((x[1] + x[2])(x[1])))
    @test_throws "but it is a vector" code(:(sum((to_vector(x))(x))))
    @test_throws "one of several functions" code(:((x[1] > 0.0 ? sin : exp)(x[1])))
    @test_throws "block of several statements" code(:((begin a = 1.0; sin end)(x[1])))
    @test occursin("sin(x[1]) : exp(x[1])", code(:(x[1] > 0.0 ? sin(x[1]) : exp(x[1]))))
end
