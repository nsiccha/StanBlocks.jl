"""
The Julia method of a `@deffun @juliacompat` function is lowered when the function is defined, and that looks at
each closure, each second name and each loop of the body. The cost of a definition has to grow in step with the
length of the body. Memory tells that without a clock: twice the body may allocate about twice as much, while
work that goes over the whole body for each statement needs four times as much.
"""
@testitem "deffun: the cost of a definition grows in step with its body" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    defs = Module(:DefinitionCost)
    Core.eval(defs, :(using StanBlocks; import StanBlocks.stan: @deffun))
    slic_eval(defs, :(@deffun @juliacompat @inline dc_scaled(x) = 1.0 * x))
    x(i) = Symbol(:x, i)
    second_names(n) = [:($(x(i)) = $(x(i - 1))) for i in 1:n]
    bodies = (
        closures = (:(x0::real), n -> [[:($(x(i)) = z -> z + x0) for i in 1:n]; Expr(:call, :+, (:($(x(i))(1.0)) for i in 1:n)...)]),
        closure_chain = (:(x0::real), n -> [:(x1 = z -> z + x0); [:($(x(i)) = z -> $(x(i - 1))(z) + 1.0) for i in 2:n]; :($(x(n))(1.0))]),
        function_names = (:(x0::real), n -> [:(x1 = z -> z + x0); second_names(n)[2:end]; :($(x(n))(1.0))]),
        second_names = (:(x0::real), n -> [second_names(n); :(dc_scaled($(x(n))))]),
        # What a name is, is known only after the name that it is given below.
        later_names = (:(x0::real), n -> [[:($(x(i)) = x0) for i in 1:n]; reverse(second_names(n)); :(dc_scaled($(x(n))))]),
        written_names = (:(x0::vector[k]), n -> [second_names(n); :($(x(n))[1] = 2.0); :(sum($(x(n))) + sum(x0))]),
        loops = (:(x0::vector[k]), n -> [:(s = 0.0); [:(for i in 1:k; s += x0[i]; end) for _ in 1:n]; :s]),
    )
    cost(kind, n) = begin
        arg, make = bodies[kind]
        name, body = Symbol(:dc_, kind, :_, n), Expr(:block, make(n)...)
        @allocated slic_eval(defs, :(@deffun @juliacompat $name($arg)::real = $body))
    end
    @testset "$kind" for kind in keys(bodies)
        # Compiles what the lowering needs for such a body.
        cost(kind, 10)
        @test cost(kind, 200) < 2.6 * cost(kind, 100)
    end
    # The names still stand for what they stood for.
    value(kind, x) = Base.invokelatest(getglobal(defs, Symbol(:dc_, kind, :_100)), x)
    @test value(:closures, 2.0) == 100 * 3.0
    @test value(:closure_chain, 2.0) == 3.0 + 99
    @test value(:function_names, 2.0) == 3.0
    @test value(:second_names, 2.0) == value(:later_names, 2.0) == 2.0
    v = [1.0, 2.0]
    @test value(:loops, v) == 100 * 3.0
    @test value(:written_names, v) == 4.0 + 3.0
    @test v == [1.0, 2.0]
end
