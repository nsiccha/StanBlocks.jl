"""
What the default of an argument reads: the arguments before it, their sizes and what the
module of the function defines, in Julia and in Stan, whatever variables the caller has.
"""
@testmodule DefaultScope begin
    using StanBlocks
    const ds_number = 2.0
    # The caller's variables below have these names too.
    const n = 5
    @deffun @juliacompat begin
        ds_twice(z::real)::real = begin 2.0 * z end
        ds_apply(h, a::real)::real = begin h(a) end
        ds_keyword(s::vector[n]; y = 2.0 * sum(s))::real = begin y + sum(s) end
        ds_keywords(s::vector[n]; a = sum(s), b = a * 10.0)::real = begin a + b end
        ds_position(s::vector[n], a = sum(s), b = a * 10.0)::real = begin a + b end
        ds_both(s::vector[n], a = sum(s); b = a * 10.0)::real = begin a + b end
        ds_size(s::vector[n]; y = 1.0 * n)::real = begin y end
        ds_position_size(s::vector[n], y = 1.0 * n)::real = begin y end
        ds_sizes(s::vector[n]; w::vector[m] = [1.0, 1.0, 1.0], y = 1.0 * m + n)::real = begin y end
        ds_row_size(r::row_vector[n]; y = 1.0 * n * r)::real = begin sum(y) end
        ds_call(s::vector[n]; y = ds_twice(sum(s)))::real = begin y end
        ds_closure(s::vector[n]; h = z -> z * sum(s))::real = begin h(2.0) end
        ds_position_closure(s::vector[n], h = z -> z * sum(s))::real = begin h(2.0) end
        ds_closure_argument(s::vector[n]; h = s -> 3.0 * s)::real = begin h(2.0) end
        ds_closure_position(s::vector[n], h = s -> 3.0 * s)::real = begin h(2.0) end
        ds_closure_keyword(s::vector[n]; a = 5.0, h = z -> z * a + n)::real = begin h(2.0) end
        ds_list(s::vector[n]; v = [z + 1.0 for z in s])::real = begin sum(v) end
        ds_loop(s::vector[n]; v = [s * 2.0 for s in s])::real = begin sum(v) end
        ds_block(s::vector[n]; y = begin t = 2.0 * s; t[1] = 0.0; sum(t) end)::real = begin y + sum(s) end
        ds_constant(s::vector[n]; y = 2.0 * pi)::real = begin y end
        ds_mixed(s::vector[n], a = 2.0, b = a + n; c = b * a)::real = begin a + 10.0 * b + 100.0 * c end
        @inline ds_inline(s::vector[n]) = ds_apply(z -> z * sum(s), 2.0)
        # The names of the function that receives a closure are not those of the closure.
        ds_receiver(s::vector[n]; h = z -> z * pi + n, pi = 5.0)::real = begin h(2.0) + pi end
        ds_receiver_local(s::vector[n]; h = z -> z * pi)::real = begin pi = 40.0; h(2.0) + pi end
        ds_receiver_function(s::vector[n]; h = z -> ds_twice(z), ds_twice = z -> 9.0 * z)::real = begin h(2.0) + ds_twice(1.0) end
        @inline ds_inline_receiver(s::vector[n]) = ds_with_pi(z -> z * pi, 2.0)
        ds_with_pi(h, a::real)::real = begin pi = 40.0; h(a) + pi end
        # Calls that are known by their name, and a method of this module beside one of StanBlocks.
        @inline ds_pairs(s::vector[n]) = ds_apply(z -> sum([i * e * z for (i, e) in enumerate(s)]), 2.0)
        ds_pairs_default(s::vector[n]; h = z -> sum([e * f * z for (e, f) in zip(s, s)]))::real = begin h(2.0) end
        circular_wrap(s::vector[n], w::real)::real = begin 100.0 * w + sum(s) end
        @inline ds_module_method(s::vector[n]) = ds_apply(z -> circular_wrap(s, z), 2.0)
        # A helper with statements of its own in the condition of a loop.
        @inline ds_next(i::real) = begin step = i + 1.0; step end
        ds_while(s::vector[n])::real = begin i = 0.0; while ds_next(i) <= 4.0; i += 1.0; end; i + sum(s) end
        # An argument that has the name of the function, or that of an earlier size.
        ds_named(s::vector[n], ds_named = 2.0)::real = begin ds_named * sum(s) end
        ds_named_keyword(s::vector[n]; ds_named_keyword = 2.0)::real = begin ds_named_keyword * sum(s) end
        ds_named_size(s::vector[n], n::int = 2)::real = begin n * sum(s) end
        ds_size_loop(s::vector[n]; v = [1.0 * n for n in 1:n])::real = begin sum(v) end
    end
    # What a default or an `@inline` body reads and Stan code cannot have.
    @deffun begin
        ds_number_read(s::vector[n]; y = ds_number * sum(s))::real = begin y end
        ds_number_position(s::vector[n], y = ds_number * sum(s))::real = begin y end
        ds_later(s::vector[n]; a = b, b = 5.0)::real = begin a + b end
        @inline ds_number_inline(s::vector[n]) = ds_number * sum(s)
        ds_receiver_number(s::vector[n]; h = z -> z * ds_number, ds_number = 5.0)::real = begin h(2.0) + ds_number end
        ds_spread(u::real; v = u)::real = begin u - v end
        ds_drawn_rng(u::real, v = normal_rng(u, 1.0), w = v)::real = begin v - w end
        ds_drawn_size(u::vector[n], v = 1.0 * n)::real = begin v end
        ds_keyword_rng(a::real; b = 1.0)::real = begin normal_rng(a, b) end
        @inline ds_apart(u::real, v::real) = ds_scaled(z -> z * (u - v), 1.0)
        @inline ds_together(u::real) = u - ds_scaled(z -> z * u, 1.0)
        ds_scaled(h, a::real)::real = begin h(a) end
        # Each round needs a new draw. With one draw for all of them this never ends.
        ds_rounds_rng(s::real)::real = begin
            rounds = 0.0
            while abs(ds_sum_twice(normal_rng(s, 1.0))) < 3.0 && rounds < 1000.0
                rounds += 1.0
            end
            rounds
        end
        @inline ds_sum_twice(u::real) = u + u
    end
    # Each call from a function that has other values under all of these names.
    const cases = (ds_keyword=(:(ds_keyword(x)), 9.0), ds_given=(:(ds_keyword(x; y=s[1])), 13.0),
        ds_keywords=(:(ds_keywords(x)), 33.0), ds_one_given=(:(ds_keywords(x; a=1.0)), 11.0),
        ds_position=(:(ds_position(x)), 33.0), ds_position_given=(:(ds_position(x, 1.0)), 11.0),
        ds_both=(:(ds_both(x)), 33.0), ds_both_given=(:(ds_both(x, 1.0)), 11.0), ds_both_keyword=(:(ds_both(x; b=1.0)), 4.0),
        ds_size=(:(ds_size(x)), 2.0), ds_position_size=(:(ds_position_size(x)), 2.0), ds_sizes=(:(ds_sizes(x)), 5.0),
        ds_row_size=(:(ds_row_size(x')), 6.0), ds_call=(:(ds_call(x)), 6.0),
        ds_closure=(:(ds_closure(x)), 6.0), ds_position_closure=(:(ds_position_closure(x)), 6.0),
        ds_closure_argument=(:(ds_closure_argument(x)), 6.0), ds_closure_position=(:(ds_closure_position(x)), 6.0),
        ds_closure_keyword=(:(ds_closure_keyword(x)), 12.0), ds_list=(:(ds_list(x)), 5.0), ds_loop=(:(ds_loop(x)), 6.0),
        ds_block=(:(ds_block(x)), 7.0), ds_constant=(:(ds_constant(x)), 2pi),
        ds_mixed=(:(ds_mixed(x)), 842.0), ds_mixed_one=(:(ds_mixed(x, 1.0)), 331.0), ds_mixed_all=(:(ds_mixed(x, 1.0, 2.0; c=0.0)), 21.0),
        ds_inline=(:(ds_inline(x)), 6.0), ds_receiver=(:(ds_receiver(x)), 2pi + 7.0), ds_receiver_local=(:(ds_receiver_local(x)), 2pi + 40.0),
        ds_receiver_function=(:(ds_receiver_function(x)), 13.0), ds_inline_receiver=(:(ds_inline_receiver(x)), 2pi + 40.0),
        ds_pairs=(:(ds_pairs(x)), 10.0), ds_pairs_default=(:(ds_pairs_default(x)), 10.0),
        ds_module_method=(:(ds_module_method(x)), 203.0), ds_while=(:(ds_while(x)), 7.0),
        ds_named=(:(ds_named(x)), 6.0), ds_named_keyword=(:(ds_named_keyword(x)), 6.0),
        ds_named_size=(:(ds_named_size(x)), 6.0), ds_size_loop=(:(ds_size_loop(x)), 3.0))
    caller(name) = Symbol(:from_, name)
    others = :(s = 10.0 * x; n = 70.0; m = 75.0; a = 80.0; b = 85.0; t = 90.0; z = 50.0; pi = 40.0; sum = 30.0; h = 20.0; ds_number = 60.0)
    for (name, (call, _)) in pairs(cases)
        @eval @deffun @juliacompat $(caller(name))(x::vector[k])::real = begin
            $(others.args...)
            $call + 0.0 * (s[1] + n + m + a + b + t + z + pi + sum + h + ds_number)
        end
        name === :ds_given || @eval @deffun @juliacompat $(Symbol(:alone_, name))(x::vector[k])::real = begin $call end
    end
end

@testitem "slic: a default reads the arguments before it, not the caller's variables" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[DefaultScope, DeffunDraws] begin
    D = DefaultScope
    x = [1.0, 2.0]
    functions = [f => value for (name, (_, value)) in pairs(D.cases) for f in (D.caller(name), Symbol(:alone_, name)) if isdefined(D, f)]
    stan = DeffunDraws.named(D, x, first.(functions))
    @testset "$f" for (f, value) in functions
        @test getproperty(D, f)(x) ≈ value
        @test stan[f] ≈ value
    end
end

"""
A closure as a default that calls a function of Stan's, with one's own function of that name
defined later, first, or not at all (todo 1txuewv).
"""
@testmodule DefaultStanCalls begin
    using StanBlocks
    module Later
        using StanBlocks
        @deffun @juliacompat dc_position(v::vector[k], g = q -> square(q))::real = begin sum(jmap(g, v)) end
        @deffun @juliacompat dc_keyword(v::vector[k]; g = q -> square(q))::real = begin sum(jmap(g, v)) end
        @deffun @juliacompat square(v::real)::real = begin 100.0 * v end
    end
    module Alone
        using StanBlocks
        @deffun @juliacompat dc_position(v::vector[k], g = q -> square(q))::real = begin sum(jmap(g, v)) end
        @deffun @juliacompat dc_keyword(v::vector[k]; g = q -> square(q))::real = begin sum(jmap(g, v)) end
    end
    module First
        using StanBlocks
        @deffun @juliacompat square(v::real)::real = begin 100.0 * v end
        @deffun @juliacompat dc_position(v::vector[k], g = q -> square(q))::real = begin sum(jmap(g, v)) end
        @deffun @juliacompat dc_keyword(v::vector[k]; g = q -> square(q))::real = begin sum(jmap(g, v)) end
    end
end

@testitem "slic: a closure as a default calls the same function in Julia and in Stan" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[DefaultStanCalls, DeffunDraws] begin
    x = [1.0, 2.0]
    @testset "$(nameof(D))" for (D, value) in ((DefaultStanCalls.Later, 5.0), (DefaultStanCalls.Alone, 5.0), (DefaultStanCalls.First, 300.0))
        stan = DeffunDraws.named(D, x, (:dc_position, :dc_keyword))
        @testset "$f" for f in (:dc_position, :dc_keyword)
            @test getproperty(D, f)(x) ≈ value
            @test stan[f] ≈ value
        end
        @test D.dc_position(x, q -> 3.0 * q) ≈ 9.0
    end
end

"""
A function calls the same `square` and `exp` in Julia and in Stan code, whether one's own is defined
after it, before it, or not at all. By their names, the Julia method called one's own that came
later (todo 0pooczp).
"""
@testmodule OwnFunctionOrder begin
    using StanBlocks
    const CALLS = :(@deffun @juliacompat begin
        of_apply(f, a::real)::real = begin f(a) end
        of_dotted(v::vector[k])::real = begin sum(square.(v)) end
        of_dotted_base(v::vector[k])::real = begin sum(exp.(v)) end
        of_called(v::vector[k])::real = begin square(v[1]) + exp(v[1]) end
        of_closure(v::vector[k])::real = begin of_apply(z -> square(z) + exp(z), v[1]) end
        of_operator(v::vector[k])::real = begin sum(square.(2.0 .* v)) end
        # StanBlocks has this one, and `using StanBlocks` doesn't give it to a module.
        of_unexported(v::vector[k])::real = begin normal_lcdf_stable(v[1], 1.0, 1.0) end
        of_comprehension(v::vector[k])::real = begin sum([square(z) + exp(z) for z in v]) end
        @inline of_dotted_inline(v) = begin sum(square.(v)) + sum(exp.(v)) end
        @inline of_called_inline(v) = begin square(v[1]) + exp(v[1]) end
        @inline of_closure_inline(v) = begin of_apply(z -> square(z) + exp(z), v[1]) end
    end)
    # A function that is passed on by its name is one's own, also if that comes later. Julia has no
    # `square` without one.
    const PASSES = :(@deffun @juliacompat begin
        of_passed(v::vector[k])::real = begin of_apply(square, v[2]) end
        of_both(v::vector[k])::real = begin of_apply(z -> square(z), v[1]) + of_apply(square, v[2]) end
        @inline of_both_inline(v) = begin of_apply(z -> square(z), v[1]) + of_apply(square, v[2]) end
        @inline of_beside_inline(v) = begin square(v[1]) + of_apply(square, v[2]) end
        @inline of_both_base_inline(v) = begin of_apply(z -> exp(z), v[1]) + of_apply(exp, v[2]) end
    end)
    const OWN = :(@deffun @juliacompat begin
        square(v::real)::real = begin 100.0 * v end
        exp(v::real)::real = begin 1000.0 * v end
        normal_lcdf_stable(v::real, m::real, s::real)::real = begin 10.0 * v end
    end)
    made(name, blocks...) = Core.eval(@__MODULE__, Expr(:module, true, name, Expr(:block, :(using StanBlocks), blocks...)))
    made(:Later, CALLS, PASSES, OWN)
    made(:Alone, CALLS)
    made(:First, OWN, CALLS, PASSES)
    const E1, E2 = Base.exp(1.0), Base.exp(2.0)
    const STANS = (of_dotted=5.0, of_dotted_base=E1 + E2, of_called=1.0 + E1, of_closure=1.0 + E1, of_operator=20.0, of_unexported=-Base.log(2.0),
        of_comprehension=5.0 + E1 + E2, of_dotted_inline=5.0 + E1 + E2, of_called_inline=1.0 + E1, of_closure_inline=1.0 + E1)
    const OWNS = (of_dotted=300.0, of_dotted_base=3000.0, of_called=1100.0, of_closure=1100.0, of_operator=600.0, of_unexported=10.0,
        of_comprehension=3300.0, of_dotted_inline=3300.0, of_called_inline=1100.0, of_closure_inline=1100.0)
    const VALUES = (
        Later=(; STANS..., of_passed=200.0, of_both=201.0, of_both_inline=201.0, of_beside_inline=201.0, of_both_base_inline=E1 + 2000.0),
        Alone=STANS,
        First=(; OWNS..., of_passed=200.0, of_both=300.0, of_both_inline=300.0, of_beside_inline=300.0, of_both_base_inline=3000.0))
end

@testitem "slic: a function calls the same function in Julia and in Stan, wherever one's own is defined" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnFunctionOrder, DeffunDraws] begin
    x = [1.0, 2.0]
    @testset "$order" for (order, values) in pairs(OwnFunctionOrder.VALUES)
        M = getproperty(OwnFunctionOrder, order)
        stan = DeffunDraws.named(M, x, keys(values))
        @testset "$f" for (f, value) in pairs(values)
            @test getproperty(M, f)(x) ≈ value
            @test stan[f] ≈ value
        end
    end
end

@testitem "slic: a default reads no variable of the model" tags=[:slic, :bridgestan, :regression] setup=[DefaultScope, DeffunDraws] begin
    using StanBlocks
    D = DefaultScope
    # The model itself is the caller here, with parameters and data of these names.
    model = Core.eval(D, :(@slic (; n=7, a=80.0, obs=0.2, later=0.1) begin
        s ~ normal(0.0, 1.0)
        x = [1.0, 2.0]
        obs ~ normal(s, 1.0)
        v_keyword = ds_keyword(x) + 0.0 * s
        v_both = ds_both(x) + 0.0 * (a + s)
        v_size = ds_size(x) + 0.0 * (n + s)
        v_closure = ds_position_closure(x) + 0.0 * s
        b ~ normal(v_keyword + v_both, 1.0)
        later ~ normal(b, 1.0)
    end))
    draw = DeffunDraws.draw(model, [0.5, 0.25])
    values = (v_keyword=9.0, v_both=33.0, v_size=2.0, v_closure=6.0)
    @testset "$name" for (name, value) in pairs(values)
        @test draw[string(name)] ≈ value
    end
end

@testitem "slic: a default that Stan code cannot have says so" tags=[:slic, :regression] setup=[DefaultScope, DeffunDraws] begin
    using StanBlocks
    D = DefaultScope
    message(call) = try
        statements = [:(ds_number = 60.0), :(b = 70.0), :(v = $call + 0.0 * (ds_number + b))]
        stan_code(DeffunDraws.vector_model(D, 2, statements))
        "no error"
    catch e
        sprint(showerror, e)
    end
    # A number of the module is refused in every body (decision `3bbtrv`).
    @testset "$call" for call in (:(ds_number_read(x)), :(ds_number_position(x)), :(ds_number_inline(x)), :(ds_receiver_number(x)))
        @test occursin("Found `ds_number`", message(call))
    end
    @test occursin("the default of `a` in `ds_later` reads `b`, which is neither an argument before it nor defined in", message(:(ds_later(x))))
    # The closure is read in the function that receives it, which has a `ds_number` of its own.
    alone = Core.eval(D, :(@slic (; K=2) begin x::vector[K] ~ normal(0.0, 1.0); v = ds_receiver_number(x) end))
    @test_throws "Found `ds_number`" stan_code(alone)
end

@testitem "slic: an argument that is a random draw is drawn once" tags=[:slic, :bridgestan, :regression] setup=[DefaultScope, DeffunDraws] begin
    using StanBlocks
    D = DefaultScope
    model = Core.eval(D, :(@slic (; obs=0.2) begin
        s ~ normal(0.0, 1.0)
        obs ~ normal(s, 1.0)
        v_spread = ds_spread(normal_rng(s, 1.0))
        v_default = ds_drawn_rng(s)
        v_keyword = ds_spread(ds_keyword_rng(s; b = 2.0))
        v_together = ds_together(normal_rng(s, 1.0))
        v_apart = ds_apart(normal_rng(s, 1.0), normal_rng(s, 1.0))
        v_size = ds_drawn_size(rep_vector(normal_rng(s, 1.0), 3))
        v_rounds = ds_rounds_rng(0.0 * s)
        @plate for i in 1:3
            v_cells[i] = ds_together(normal_rng(s, i))
        end
    end))
    draw = DeffunDraws.draw(model, [0.5])
    @testset "$name" for name in ("v_spread", "v_default", "v_keyword", "v_together")
        @test draw[name] == 0.0
    end
    # Two draws with the same arguments are two draws.
    @test draw["v_apart"] != 0.0
    @test draw["v_size"] == 3.0
    @test 0.0 <= draw["v_rounds"] < 1000.0
    @test all(draw["v_cells.$i"] == 0.0 for i in 1:3)
end

"""
An argument pack `args...` is one Stan variable for each argument, `args1`, `args2`, …, so an index
into it has to tell which one. `args[3]` failed with a `MethodError` (todo 1taozae).
"""
@testmodule ArgumentPacks begin
    using StanBlocks
    @deffun @juliacompat begin
        pk_third(args...) = begin y = 1.0 * args[3]; y end
        @inline pk_third_inline(args...) = begin y = 1.0 * args[3]; y end
        pk_last(args...) = begin 1.0 * args[end] end
        @inline pk_last_inline(args...) = begin y = 1.0 * args[end - 1]; y + args[end] end
        pk_number(z::real, args...) = begin z * args[begin][2] * args[2] end
        pk_at(i::int, args...) = begin 1.0 * args[i] end
        @inline pk_at_inline(i, args...) = begin 1.0 * args[i] end
        pk_loop(args...) = begin s = 0.0; for i in 1:2; s = s + args[i][1]; end; s end
        @inline pk_put_inline(args...) = begin args[1][1] = 7.0; args[1][1] end
        pk_put(args...) = begin args[1][1] = 7.0; args[1][1] end
        # Its copy of an argument is its own.
        pk_written(args...) = begin u = 1.0 * args[1]; u[1] = 7.0; u[1] + 10.0 * args[1][1] end
    end
    const CASES = (
        third = (3.0, :(pk_third(x, 2.0 * x, 3.0 * x)[1])),
        third_inline = (3.0, :(pk_third_inline(x, 2.0 * x, 3.0 * x)[1])),
        last = (2.0, :(pk_last(x, 2.0 * x)[1])),
        last_inline = (3.0, :(pk_last_inline(x, 2.0 * x)[1])),
        number = (30.0, :(pk_number(5.0, x, 3.0))),
        at_inline = (2.0, :(pk_at_inline(2, x, 2.0 * x)[1])),
        written = (17.0, :(pk_written(x, 2.0 * x))),
        closure = (2.0, :(begin h = (as...) -> begin as[2] end; h(x[1], x[2]) end)),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:pk_call_, name))(x::vector[k])::real = begin $call end))
    end
end

@testitem "slic: a number in the index picks an argument of a pack" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ArgumentPacks, DeffunDraws] begin
    using StanBlocks
    P, x = ArgumentPacks, [1.0, 2.0]
    names = map(name -> Symbol(:pk_call_, name), keys(P.CASES))
    stan = DeffunDraws.named(P, x, names)
    @testset "$f" for (f, (want, _)) in zip(names, P.CASES)
        @test getproperty(P, f)(x) ≈ want
        @test stan[f] ≈ want
    end
    code(call) = Core.eval(P, :(stan_code(@slic (; x=[1.0, 2.0], y=0.2) begin m ~ std_normal(); y ~ normal(m * $call, 1.0) end)))
    for call in (:(pk_loop(x, x)), :(pk_at(2, x, x)[1]))
        @test_throws "An index into the arguments `args...` has to be a number" code(call)
    end
    for call in (:(pk_put_inline(1.0 * x, x)), :(pk_put(1.0 * x, x)))
        @test_throws "Give that argument a name of its own" code(call)
    end
    for call in (:(pk_third(x, x)[1]), :(pk_third_inline(x, x)[1]))
        @test_throws "The arguments `args...` have no entry 3: the call gives 2 of them" code(call)
    end
end
