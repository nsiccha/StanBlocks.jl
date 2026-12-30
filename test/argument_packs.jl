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
