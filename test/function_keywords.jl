"""
An `@deffun` with several keywords packed them into one Stan tuple, which cannot
hold a function. So a function-valued keyword worked only as the single keyword
(snag `function-valued-3d11a3cb`): a closure beside a second keyword stopped with
`MethodError: kwcall(…, ::typeof(fetch_data!), …) is ambiguous`, and an omitted
function default with `tracetype not defined for (::real)::anything`. Each keyword
now is a parameter of its own, and a function is resolved at compile time there as
it is in positional position.

The values are checked as well as the emission: BridgeStan evaluates the emitted
transformed parameters at a random point, and each must equal Julia's result.
"""
@testitem "slic: a function-valued keyword works beside other keywords" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan, LogDensityProblems, Random
    using .StanBlocksTestSetup: stan_block

    @deffun begin
        fk_same(x::real)::real = x
        # The callee tells an omitted function from a passed one by its type.
        fk_apply(::typeof(fk_same), x::real)::real = x
        fk_apply(f, x::real)::real = f(x) + 100.0
        fk_scaled(x::vector[n]; f = fk_same, a::real = 1.0)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = a * f(x[i])
            end
            out
        end
        fk_required(x::vector[n]; f, a::real = 1.0)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = a * f(x[i])
            end
            out
        end
        fk_ruled(x::vector[n]; pop = 3.0, rule = fk_same)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = pop + fk_apply(rule, x[i])
            end
            out
        end
        # Two functions and no value, and functions handed on by keyword.
        fk_both(x::vector[n]; f = fk_same, g = fk_same)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = f(x[i]) - 2.0 * g(x[i])
            end
            out
        end
        fk_outer(x::vector[n]; f = fk_same, a::real = 1.0)::vector[n] =
            fk_scaled(x; f = f, a = a) + fk_scaled(x; a = a)
    end
    model = @slic (; x = [0.5, 1.5, -0.7], y = 0.3) begin
        s ~ std_normal()
        t ~ std_normal()
        z = s * x
        A = fk_required(x; f = v -> s * v, a = 2.0)
        B = fk_required(x; f = v -> s * v)
        C = fk_scaled(z)
        D = fk_scaled(z; a = t)
        E = fk_scaled(x; f = v -> s * v + t)
        F = fk_scaled(x; a = t, f = v -> s * v)
        G = fk_scaled(z; f = square, a = t)
        H = fk_ruled(z)
        I = fk_ruled(z; pop = t)
        J = fk_ruled(x; rule = v -> s * v)
        K = fk_ruled(x; rule = v -> s * v, pop = t)
        L = fk_both(x; f = v -> s * v, g = v -> t + v)
        M = fk_both(z)
        N = fk_outer(x; f = v -> s * v, a = t)
        y ~ normal(sum(A) + sum(B) + sum(C) + sum(D) + sum(E) + sum(F) + sum(G) +
                   sum(H) + sum(I) + sum(J) + sum(K) + sum(L) + sum(M) + sum(N), 1.0)
    end
    functions = stan_block(stan_code(model), "functions")
    @test !occursin("tuple(", functions)
    # A function names the specialised Stan function, its captures and the other
    # keywords are ordinary parameters, and no function reaches Stan as a value.
    @test occursin(r"vector kwcall2_fk_same_fk_scaled\(\s*real a,\s*vector x\s*\)", functions)
    @test occursin(r"vector kwcall2_closure_\d+_fk_required\(\s*real s,\s*real a,\s*vector x\s*\)", functions)
    @test !occursin("func", functions)

    p = StanBlocks.instantiate(model; nan_on_error=false)
    names = BridgeStan.param_names(p.model; include_tp=true)
    theta = randn(Random.Xoshiro(20261213), LogDensityProblems.dimension(p))
    draw = Dict(zip(names, BridgeStan.param_constrain(p.model, theta; include_tp=true)))
    column(name) = [draw["$name.$i"] for i in 1:3]
    x, s, t = [0.5, 1.5, -0.7], draw["s"], draw["t"]
    @test column("A") ≈ 2 .* s .* x
    @test column("B") ≈ s .* x
    @test column("C") ≈ s .* x
    @test column("D") ≈ t .* s .* x
    @test column("E") ≈ s .* x .+ t
    @test column("F") ≈ t .* s .* x
    @test column("G") ≈ t .* (s .* x) .^ 2
    @test column("H") ≈ 3 .+ s .* x
    @test column("I") ≈ t .+ s .* x
    @test column("J") ≈ 103 .+ s .* x
    @test column("K") ≈ t .+ 100 .+ s .* x
    @test column("L") ≈ s .* x .- 2 .* (t .+ x)
    @test column("M") ≈ -s .* x
    @test column("N") ≈ t .* s .* x .+ t .* x
end

"""
With several keywords, the tuple that carried them dropped their annotations: the
`m` of `b::vector[m]` was unbound in the body, and `a::real` took a vector. A
keyword's annotation now reads the same however many keywords there are, and as a
positional argument's does.
"""
@testitem "slic: a keyword's annotation applies beside other keywords" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun begin
        ka_shift(x::vector[n]; a::real = 1.0, b::vector[m])::vector[n] = a * x + sum(b) / m
        # A keyword the body rebinds is read through a local copy, as any argument.
        ka_rebound(x::vector[n]; a = 1.0, b = 2.0)::vector[n] = begin
            a = a + 1.0
            a * x + b
        end
    end
    data = (; x = [0.5, 1.5], w = [1.0, 2.0, 3.0], y = [0.1, 0.2])
    model(rhs) = StanBlocks.stan.SlicModel(quote
        s ~ std_normal()
        mu = $rhs
        y ~ normal(mu, 1.0)
    end, data, @__MODULE__)
    sized = model(:(ka_shift(s * x; b = w)))
    @test occursin(r"int m = dims\(b\)\[1\];", stan_block(stan_code(sized), "functions"))
    @test stanc_compiles(sized)
    # An int is a real, as in positional position; a vector is not.
    @test stanc_compiles(model(:(ka_shift(s * x; a = 2, b = w))))
    @test_throws "tracetype" stan_code(model(:(ka_shift(s * x; a = x, b = w))))
    @test stanc_compiles(model(:(ka_rebound(s * x))))
    @test stanc_compiles(model(:(ka_rebound(s * x; b = s))))
end

"""
A size computed by a helper with several keywords had no `dims`: the descriptor
read the keyword names inside the tuple as data inputs and stopped with
"`a` is neither a data input nor a transformed-data value".
"""
@testitem "slic: a size computed by a helper with several keywords has dims" tags=[:slic, :descriptor, :regression, :bridgestan] setup=[StanBlocksImports] begin
    @deffun begin
        @juliacompat kd_size(k::int; a::int = 1, b::int = 2)::int = k + a * b
        kd_pick(k::int; f = kd_size, b::int = 2)::int = f(k) * b
    end
    @test kd_size(2; b = 1) == 3
    model = @slic (; k = 2, y = 0.0) begin
        u::vector[kd_size(k; b = 1)] ~ std_normal()
        v::vector[kd_size(k)] ~ std_normal()
        w::vector[kd_pick(k; b = 3)] ~ std_normal()
        y ~ normal(sum(u) + sum(v) + sum(w), 1.0)
    end
    dims(m) = Dict(o.name => o.dims for o in stan_descriptor(m).outputs if o.name in (:u, :v, :w))
    @test dims(model) == Dict(:u => (3,), :v => (4,), :w => (12,))
    rebound = StanBlocks.stan_model(model)(; k = 1, y = 0.0)
    @test dims(rebound) == Dict(:u => (2,), :v => (3,), :w => (9,))
end

"""
Stan tells overloads apart by their argument types alone, and keywords are
arguments there: without the keyword count in the emitted name, both methods of
`ko_mix` would be `(real, real, real)`, and so would both of `ko_rule`, one of
which takes a function.
"""
@testitem "slic: methods that differ in their keyword count stay distinct Stan functions" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using .StanBlocksTestSetup: stan_block
    @deffun begin
        ko_mix(x::real; a = 2.0, b = 3.0)::real = a * x + b
        ko_mix(x::real, y::real; a = 5.0)::real = a * x * y
        ko_rule(x::real; f = square, a = 2.0, b = 3.0)::real = a * f(x) + b
        ko_rule(x::real, y::real; f = square, a = 5.0)::real = a * f(x) * y
    end
    model = @slic (; y = 0.3) begin
        s ~ std_normal()
        A = ko_mix(s)
        B = ko_mix(s, 7.0)
        C = ko_rule(s)
        D = ko_rule(s, 7.0)
        y ~ normal(A + B + C + D, 1.0)
    end
    functions = stan_block(stan_code(model), "functions")
    for name in ("kwcall2_ko_mix", "kwcall_ko_mix", "kwcall3_square_ko_rule", "kwcall2_square_ko_rule")
        @test count("real $name(", functions) == 1
    end
    p = StanBlocks.instantiate(model; nan_on_error=false)
    draw = Dict(zip(BridgeStan.param_names(p.model; include_tp=true),
                    BridgeStan.param_constrain(p.model, [0.4]; include_tp=true)))
    @test draw["A"] ≈ 2 * 0.4 + 3
    @test draw["B"] ≈ 5 * 0.4 * 7
    @test draw["C"] ≈ 2 * 0.4^2 + 3
    @test draw["D"] ≈ 5 * 0.4^2 * 7
end

"""
`f(; x)` is `f(; x = x)`: the label names the callee's keyword and only the value
belongs to the caller. An `@inline` body's arguments are replaced by the values of
the call, and that used to replace the label as well, so `ks_shifted(x; shift)`
became `ks_shifted(s; t)`.
"""
@testitem "slic: a shorthand keyword keeps its label in an inlined body" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        ks_shifted(x::real; shift::real = 0.0)::real = x + shift
        @inline ks_short(x::real, shift::real)::real = ks_shifted(x; shift)
        @inline ks_long(x::real, shift::real)::real = ks_shifted(x; shift = shift)
    end
    short = @slic (; y = 0.3) begin
        s ~ std_normal()
        t ~ std_normal()
        y ~ normal(ks_short(s, t), 1.0)
    end
    long = @slic (; y = 0.3) begin
        s ~ std_normal()
        t ~ std_normal()
        y ~ normal(ks_long(s, t), 1.0)
    end
    @test stan_code(short) == stan_code(long)
    @test stanc_compiles(short)
end
