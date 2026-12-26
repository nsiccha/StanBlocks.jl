"The value of `f(x)` in Julia and, as the generated quantity `v_f`, in compiled Stan."
@testsnippet OwnNames begin
    using StanBlocks, BridgeStan
    import StanBlocks.stan: @deffun, instantiate, stan_model
    ownnames = Module(:OwnNames)
    Core.eval(ownnames, :(using StanBlocks; import StanBlocks.stan: @deffun))
    in_julia(f, x) = Base.invokelatest(getproperty(ownnames, f), x)
    function in_stan(fs, x)
        model = Core.eval(ownnames, Expr(:macrocall, Symbol("@slic"), LineNumberNode(@__LINE__, @__FILE__), :((; K=3, obs=0.2)), Expr(:block,
            :(x::vector[K] ~ normal(0.0, 1.0)), :(obs ~ normal(x[1], 1.0)), [:($(Symbol(:v_, f)) = $f(x)) for f in fs]...)))
        problem = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(problem.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(problem.model, x; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(problem.model, 1))
        Dict(f => only(draw[names .== "v_$f"]) for f in fs)
    end
end

@testitem "slic: a loop variable is its own where the name is taken" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnNames] begin
    Core.eval(ownnames, quote
        @deffun @juliacompat begin
            on_pair(x::vector[k])::vector[2, k] = begin
                a::vector[2, k]
                a[1] = x
                a[2] = 2.0 * x
                a
            end
            on_number(x::vector[k])::real = begin e = 5.0; s = 0.0; for e in x; s += e; end; s + 100.0 * e end
            on_vector(x::vector[k])::real = begin e = 5.0 * x; s = 0.0; for e in on_pair(x); s += e[1]; end; s + 100.0 * e[1] end
            on_types(x::vector[k])::real = begin e = 5.0; s = 0.0; for e in on_pair(x); s += e[1]; end; s + 100.0 * e end
            on_index(x::vector[k])::real = begin i = 5.0; s = 0.0; for i in 1:k; s += x[i]; end; s + 100.0 * i end
            on_argument(x::vector[k])::real = begin s = 0.0; for x in x; s += x; end; s + 100.0 * x[1] end
            on_size(x::vector[k])::real = begin s = 0.0; for k in x; s += k; end; s + 100.0 * k end
            on_enumerate(x::vector[k])::real = begin i = 7.0; e = 5.0; s = 0.0; for (i, e) in enumerate(x); s += i * e; end; s + 100.0 * e + 1000.0 * i end
            on_zip(x::vector[k])::real = begin e = 5.0; s = 0.0; for (e, f) in zip(x, 2.0 * x); s += e * f; end; s + 100.0 * e end
            on_several(x::vector[k])::real = begin j = 5.0; s = 0.0; for i in 1:k, j in 1:i; s += x[j]; end; s + 100.0 * j end
            on_comprehension(x::vector[k])::real = begin e = 5.0; v = [2.0 * e for e in x]; sum(v) + 100.0 * e end
            on_nested(x::vector[k])::real = begin e = 5.0; s = 0.0; for e in x; for e in x; s += e; end; s += 10.0 * e; end; s + 100.0 * e end
            on_after(x::vector[k])::real = begin s = 0.0; for e in x; s += e; end; e = 5.0; for e in x; s += e; end; s + 100.0 * e end
            on_twice(x::vector[k])::real = begin s = 0.0; for e in x; s += e; end; for e in x; s += 2.0 * e; end; s end
        end
    end)
    x = [1.0, 2.0, 4.0]
    values = (on_number=507.0, on_vector=503.0, on_types=503.0, on_index=507.0, on_argument=107.0, on_size=307.0,
        on_enumerate=7517.0, on_zip=542.0, on_several=511.0, on_comprehension=514.0, on_nested=591.0, on_after=514.0, on_twice=21.0)
    stan = in_stan(keys(values), x)
    @testset "$f" for (f, value) in pairs(values)
        @test in_julia(f, x) == value
        @test stan[f] ≈ value
    end
end

@testitem "slic: a function can have the name of a piece of syntax" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnNames] begin
    # The last ones are words of the Stan language, which stanc doesn't take as the name of a
    # function: Stan code gives it another one (todo 0rlb15d).
    names = (:kw, :vect, :braces, :call, :ref, :block, :comprehension, :macrocall, :nt, :ternary,
        :parameters, :data, :model, :transformed, :generated, :functions, :quantities, :target, :array)
    for name in names
        Core.eval(ownnames, :(@deffun @juliacompat $name(r) = begin 2.0 * r end))
        Core.eval(ownnames, :(@deffun @juliacompat $(Symbol(:oc_, name))(x::vector[k])::real = begin sum($name(x)) + $name(x[1]) end))
    end
    # A name that the body binds itself is the body's.
    Core.eval(ownnames, :(@deffun @juliacompat oc_given(x::vector[k])::real = begin vect = 3.0 * x; sum(vect) + kw(vect[1]) end))
    Core.eval(ownnames, :(@deffun @juliacompat oc_dotted(x::vector[k])::real = begin sum(vect.(x)) + vect.(2.0) end))
    Core.eval(ownnames, :(@deffun @juliacompat oc_literal(x::vector[k])::real = begin sum([x[1], x[2]]) + sum(vect(x)) end))
    x = [1.0, 2.0, 4.0]
    values = (; (Symbol(:oc_, name) => 16.0 for name in names)..., oc_given=27.0, oc_dotted=18.0, oc_literal=17.0)
    stan = in_stan(keys(values), x)
    @testset "$f" for (f, value) in pairs(values)
        @test in_julia(f, x) == value
        @test stan[f] ≈ value
    end
    # A new definition is used by the functions that call it.
    Core.eval(ownnames, :(@deffun @juliacompat kw(r) = begin 3.0 * r end))
    @test in_julia(:oc_kw, x) == 24.0
    @test in_stan((:oc_kw,), x)[:oc_kw] ≈ 24.0
end
