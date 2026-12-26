@testitem "slic: separating typed locals scales with the statements and bindings" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports] begin
    function allocated(body)
        args = [:x]
        StanBlocks._deffun_julia_apart(body, args)
        @allocated StanBlocks._deffun_julia_apart(body, args)
    end
    flat(n) = Expr(:block, :(acc::real = x), [:(acc = acc + x) for _ in 1:n-2]..., :acc)
    function branches(n)
        body = Expr(:block)
        for i in 1:n
            a, b = Symbol(:a, i), Symbol(:b, i)
            push!(body.args, :(if x > 0
                $a::real = x
                $b::real = -x
            else
                $a = -x
                $b = x
            end))
            push!(body.args, :(v -> ($a = v)))
        end
        # The closure captures a future binding of a. A new assignment to b
        # makes the two b's branch-local, whereas the first read lifts a.
        for i in 1:n
            a, b = Symbol(:a, i), Symbol(:b, i)
            push!(body.args, :($a = $a + x), :($b = x))
        end
        body
    end
    function wide(n)
        names = [Symbol(:a, i) for i in 1:n]
        left = Expr(:block, [:($a::real = x) for a in names]...)
        right = Expr(:block, [:($a = -x) for a in names]...)
        Expr(:block, Expr(:if, :(x > 0), left, right), :x)
    end

    # Allow for hash table growth and different Julia versions. Four times
    # the input used to allocate about sixteen times as much.
    for (build, n) in ((flat, 512), (branches, 32), (wide, 32))
        small, large = allocated(build(n)), allocated(build(4n))
        @test large <= 7 * small
    end
end

@testitem "slic: typed locals in recorded source respect branches and captures" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports] begin
    apart(body) = StanBlocks._deffun_julia_apart(body, [:x])
    # A conditional rebind does not hide the read after it.
    body = quote
        if x > 0
            a::real = x
        else
            a = -x
        end
        if x > 2
            a = 1.0
        elseif x < -2
            a = 2.0
        end
        b -> (a = b)
        a = a + x
    end
    @test apart(body) == body
    # A closure assignment to a name also bound later is a capture.
    capture = :(begin f = v -> (a = v); a::real = x; f(x); a end)
    @test apart(capture) == capture

    # The same expression occurs twice. Before the second if, the first
    # value is dead on every path. The second value is read after the loop,
    # even when the loop runs zero times.
    branch = :(if x > 0; a::real = x; else; a = -x; end)
    repeated = Expr(:block, branch, branch, :(while x > 2; a = x; end), :a)
    before = deepcopy(repeated)
    result = apart(repeated)
    @test result.args[1] != branch
    @test result.args[2] == branch
    @test repeated == before

    # A field label in the inner loop takes no occurrences away from the outer one.
    field(extra) = :(for i in 1:2
        for j in 1:2
            d = (a=x,)
            $extra
        end
        a::real = x
    end)
    @test apart(field(:x)) == field(:x)
    # Expanding shorthand to an explicit keyword still leaves one label.
    @test :(a::real = x) in apart(field(:(f = (; a)))).args[2].args

    # Both names are fresh in the loop. Shadowing one at a time must
    # preserve the other capture and the field names in the named tuple.
    loop = :(for i in 1:2
        a::real = x
        b::real = -x
        f = a -> a + b
        g = [a + b for b in 1:2]
        (; a, b)
    end)
    original = Expr(:block, loop, :(a = x), :(b = x))
    renamed = Base.remove_linenums!(apart(deepcopy(original))).args[1].args[2]
    a, b = (s.args[1].args[1] for s in renamed.args[1:2])
    @test a != :a && b != :b && a != b
    @test renamed == Base.remove_linenums!(quote
        $a::real = x
        $b::real = -x
        f = a -> a + $b
        g = [$a + b for b in 1:2]
        (; a=$a, b=$b)
    end)

    @deffun @juliacompat from_branches(x::real)::real = begin
        if x > 0
            a::real = 2.0
        else
            a = 3.0
        end
        if x > 4
            a = 5.0
        end
        a + x
    end
    # The first A is an array of vectors. The second is a matrix.
    @deffun @juliacompat from_loops(x::vector[k], M::matrix[k, k])::real = begin
        s = 0.0
        for i in 1:2
            A::vector[2, k]
            A[1] = x
            A[2] = i * x
            s += rows(A[2])
        end
        for i in 1:2
            A = 2.0 * M
            s += 10.0 * rows(A[1])
        end
        s
    end
    function recorded(f, types)
        _, args, source = StanBlocks._deffun_julia_source(which(f, types).sig)
        Core.eval(@__MODULE__, Expr(:->, Expr(:tuple, args...), source))
    end
    branches = recorded(from_branches, Tuple{Float64})
    for (x, expected) in ((-1.0, 2.0), (1.0, 3.0), (6.0, 11.0))
        @test from_branches(x) == Base.invokelatest(branches, x) == expected
    end
    loops = recorded(from_loops, Tuple{Vector{Float64},Matrix{Float64}})
    x, M = [1.0, 2.0], [1.0 2.0; 3.0 4.0]
    @test from_loops(x, M) == Base.invokelatest(loops, x, M) == 24.0
end
