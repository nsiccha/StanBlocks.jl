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

@testitem "deffun: closures returning a modified array generate code in proportion to the chain" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    defs = Module(:ArrayChain)
    Core.eval(defs, :(using StanBlocks; import StanBlocks.stan: @deffun))
    x(i) = Symbol(:x, i)
    chain(n, mode) = begin
        name = Symbol(:dc_, mode, :_, n)
        call = :($(x(n))(1.0))
        body = Expr(:block, :(y = 2.0 * x0), :(x1 = z -> y),
            (:($(x(i)) = z -> $(x(i - 1))(z)) for i in 2:n)...)
        mode === :saved && push!(body.args, :(old = $call))
        mode === :read || push!(body.args, :(y[1] = 3.0))
        push!(body.args, mode === :saved ? :(10.0 * sum(old) + sum($call)) : :(sum($call)))
        :(@deffun @juliacompat $name(x0::vector[k])::real = $body)
    end
    # The expansion quotes the generated Julia method. Counting its syntax catches a copy
    # check with an ever longer list of names even when allocation grows almost linearly.
    nodes(x) = 1
    nodes(x::QuoteNode) = nodes(x.value)
    nodes(x::Expr) = 1 + sum(nodes, x.args; init=0)
    code(n, mode) = nodes(macroexpand(defs, chain(n, mode)))
    @testset "$mode" for (mode, expected) in ((:read, 6.0), (:write, 7.0), (:saved, 67.0))
        @test code(80, mode) < 5 * code(20, mode)
        # A call retains access to y, but saving its result makes an independent value.
        slic_eval(defs, chain(5, mode))
        v = [1.0, 2.0]
        @test Base.invokelatest(getglobal(defs, Symbol(:dc_, mode, :_5)), v) == expected
        @test v == [1.0, 2.0]
    end
    # Copy checks inside a closure still apply when it writes the captured array itself.
    @deffun @juliacompat dc_inside(x::vector[k])::real = begin
        y = 2.0 * x
        read_y = z -> y
        change = z -> begin
            old = read_y(z)
            y[1] = z
            sum(old)
        end
        before = change(3.0)
        10.0 * before + sum(read_y(1.0))
    end
    v = [1.0, 2.0]
    @test dc_inside(v) == 67.0
    @test v == [1.0, 2.0]
end
