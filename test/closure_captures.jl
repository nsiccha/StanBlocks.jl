"""
A closure's captures belong to the scope the closure was written in, as in Julia
(snag `closure-capture-cc03b368`). A function that receives a closure takes its
captures as Stan parameters, and they used to keep the caller's names there: a
capture named like one of the callee's own arguments, sizes or locals gave a
duplicate parameter or a redeclared variable, which stanc refuses, and two
variables that share a name became one parameter.

The functions below run in Julia too, so every value Stan computes is compared
with the one Julia computes from the same source.
"""
@testmodule ClosureCaptureFixtures begin
    using StanBlocks
    import BridgeStan
    export scaled, keyword_map, local_scale, size_plus, vararg_plus, two_maps, halved,
        handed_on, beside, around, captured_length, filled, applied, rebound, draws

    @deffun @juliacompat begin
        scaled(f, a::real, x::vector[n])::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = a * f(x[i])
            end
            out
        end
        keyword_map(x::vector[n]; f)::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = f(x[i])
            end
            out
        end
        local_scale(f, x::vector[n])::vector[n] = begin
            s = 3.0
            out::vector[n]
            for i in 1:n
                out[i] = s * f(x[i])
            end
            out
        end
        size_plus(f, x::vector[N])::vector[N] = begin
            out::vector[N]
            for i in 1:N
                out[i] = N + f(x[i])
            end
            out
        end
        two_args(a, b)::real = a + 10 * b
        vararg_plus(f, args...)::real = f(1.0) + two_args(args...)
        two_maps(f, g, x::vector[n])::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = f(x[i]) + 10 * g(x[i])
            end
            out
        end
        half(v::real)::real = v / 2
        halved(f, x::vector[n])::vector[n] = begin
            out::vector[n]
            for i in 1:n
                out[i] = half(f(x[i]))
            end
            out
        end
        # Hands its closure to two helpers with their own `a` and `s`.
        handed_on(f, a::real, x::vector[n])::vector[n] = scaled(f, 2 * a, x) + local_scale(f, x)
        # Passes a closure of its own, with its own `s`, beside the received one …
        beside(f, s::real, x::vector[n])::vector[n] = two_maps(f, v -> s * v, x)
        # … and around it.
        around(f, s::real, x::vector[n])::vector[n] = scaled(v -> s * f(v), 5.0, x)
        # `n` is the length of `x`, not of what `f` returns.
        captured_length(f, x::vector[n])::real = begin
            z = f(x)
            length(z) + 100 * n + sum(z)
        end
        filled(f, x::vector[n])::vector[n] = begin
            out::vector[n] = f(x)
            out
        end
        applied(f, x::vector[n])::real = sum(f(x))
        # Binds the function it receives to a name of its own.
        rebound(f, x::vector[n])::real = begin
            g = f
            sum(g(x))
        end
    end

    # The transformed parameters of `model` at `theta`, by name.
    draws(model, theta) = begin
        p = StanBlocks.instantiate(model; nan_on_error=false)
        Dict(zip(BridgeStan.param_names(p.model; include_tp=true),
                 BridgeStan.param_constrain(p.model, theta; include_tp=true)))
    end
    draws(drawn::Dict, name, n) = [drawn["$name.$i"] for i in 1:n]
end

@testitem "slic: a closure may capture a name its callee uses" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    xs = [0.5, 1.5]
    model = @slic (; x = xs, N = 7.0, y = 0.0) begin
        a ~ std_normal()
        s ~ std_normal()
        i ~ std_normal()
        args1 ~ std_normal()
        half ~ std_normal()
        argument = scaled(v -> a * v, 2.0, x)
        keyword = keyword_map(s * x; f = v -> x[1] * v)
        localvar = local_scale(v -> s * v, x)
        size_name = size_plus(v -> s * v / N, x)
        loop = scaled(v -> i * v, 2.0, x)
        variadic = vararg_plus(v -> args1 * v, 2.0, 3.0)
        callee = halved(v -> half * v, x)
        passed = handed_on(v -> a * v + s, 2.0, x)
        next_to = beside(v -> s * v, 2.0, x)
        wrapped = around(v -> s * v, 2.0, x)
        y ~ normal(sum(argument + keyword + localvar + size_name + loop + callee + passed + next_to + wrapped) + variadic, 1.0)
    end
    a, s, i, args1, half = theta = [0.3, -1.2, 0.7, 1.1, -0.4]
    drawn = draws(model, theta)
    @test draws(drawn, :argument, 2) ≈ scaled(v -> a * v, 2.0, xs)
    @test draws(drawn, :keyword, 2) ≈ keyword_map(s * xs; f = v -> xs[1] * v)
    @test draws(drawn, :localvar, 2) ≈ local_scale(v -> s * v, xs)
    @test draws(drawn, :size_name, 2) ≈ size_plus(v -> s * v / 7.0, xs)
    @test draws(drawn, :loop, 2) ≈ scaled(v -> i * v, 2.0, xs)
    @test drawn["variadic"] ≈ vararg_plus(v -> args1 * v, 2.0, 3.0)
    @test draws(drawn, :callee, 2) ≈ halved(v -> half * v, xs)
    @test draws(drawn, :passed, 2) ≈ handed_on(v -> a * v + s, 2.0, xs)
    @test draws(drawn, :next_to, 2) ≈ beside(v -> s * v, 2.0, xs)
    @test draws(drawn, :wrapped, 2) ≈ around(v -> s * v, 2.0, xs)
end

"""
A name bound to a function (`h = square`) is that function: calling it, passing
it on and capturing it in a closure all call `square`. Through 0.2.114 the
binding took the path of a Stan value, which lost the function, and none of the
three transpiled (todo `14g69y5`).
"""
@testitem "slic: a name bound to a function calls that function" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    xs = [0.5, 1.5]
    model = @slic (; x = xs, y = 0.0) begin
        a ~ std_normal()
        h = square
        captured = applied(v -> a * h(v), x)
        direct = a * sum(h(x))
        passed = a * applied(h, x)
        inside = rebound(h, x) + rebound(v -> a * v, x)
        y ~ normal(captured + direct + passed + inside, 1.0)
    end
    a = 0.3
    drawn = draws(model, [a])
    @test drawn["captured"] ≈ a * sum(abs2, xs)
    @test drawn["direct"] ≈ a * sum(abs2, xs)
    @test drawn["passed"] ≈ a * sum(abs2, xs)
    @test drawn["inside"] ≈ sum(abs2, xs) + a * sum(xs)
    @test applied(v -> a .* v, xs) ≈ rebound(v -> a .* v, xs) ≈ a * sum(xs)
    # The name stays the function's: binding it again is refused by name.
    err = try
        stan_code(@slic (; x = xs, y = 0.0) begin
            h = square
            h = exp
            y ~ normal(sum(h(x)), 1.0)
        end)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing && occursin("rebinding `h` to a function is not supported", err)
end

@testitem "slic: a captured value keeps its own sizes in the callee" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    model = @slic (; n = 3, m = 2, y = 0.0) begin
        w::vector[n] ~ std_normal()
        x::vector[m] ~ std_normal()
        u::vector[m] ~ std_normal()
        # `captured_length` has an `n` of its own, the length of `x`.
        longer = captured_length(v -> w + sum(v), x)
        both = captured_length(v -> w + rep_vector(sum(v), n), x)
        # A result sized by a capture fills a local sized by an argument. Stan
        # compares the two lengths when it runs.
        vec = filled(v -> u + sum(v), x)
        made = filled(v -> rep_vector(sum(v), m), x)
        y ~ normal(longer + both + sum(vec + made), 1.0)
    end
    w, x, u = [0.1, -0.2, 0.4], [1.5, -0.5], [0.6, 0.8]
    drawn = draws(model, [w; x; u])
    @test drawn["longer"] ≈ captured_length(v -> w .+ sum(v), x) ≈ 3 + 100 * 2 + sum(w) + 3 * sum(x)
    @test drawn["both"] ≈ drawn["longer"]
    @test draws(drawn, :vec, 2) ≈ filled(v -> u .+ sum(v), x)
    @test draws(drawn, :made, 2) ≈ filled(v -> fill(sum(v), 2), x)
end

@testitem "slic: variables that share a name stay two captures" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    xs = [0.5, 1.5]
    # The submodel's `s` and the model's `s`, each captured by one closure.
    inner = @slic begin
        s ~ std_normal()
        return two_maps(f, v -> s * v, x)
    end
    model = @slic (; x = xs, y = [0.1, 0.2]) begin
        s ~ std_normal()
        q ~ inner(; x, f = v -> s * v)
        y ~ normal(q, 1.0)
    end
    s, q_s = theta = [0.3, -1.2]
    @test draws(draws(model, theta), :q, 2) ≈ two_maps(v -> s * v, v -> q_s * v, xs)
    # One closure that reads its own `s` and, through the closure it calls, the model's.
    solved = @slic begin
        s ~ std_normal()
        sol = ode_rk45((t, u) -> -exp(s) * f(u), rep_vector(1.0, 1), 0.0, ts)
        return sol[1][1]
    end
    nested = @slic (; ts = [0.5], y = 0.1) begin
        s ~ std_normal()
        q ~ solved(; ts = to_array_1d(ts), f = v -> s * v)
        y ~ normal(q, 1.0)
    end
    @test draws(nested, theta)["q"] ≈ exp(-exp(q_s) * s * 0.5) rtol=1e-5
end

@testitem "slic: a closure may capture another closure" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    xs = [0.5, 1.5]
    model = @slic (; x = xs, ts = [0.5, 1.5], y = 0.0) begin
        a ~ std_normal()
        k ~ std_normal()
        f = v -> a * v
        mu = scaled(v -> f(v) + 1.0, 2.0, x)
        # The same for a function that Stan's solver calls.
        rate = u -> -exp(k) * u
        sol = ode_rk45((t, u) -> rate(u), rep_vector(1.0, 1), 0.0, to_array_1d(ts))
        y ~ normal(sum(mu) + sol[1][1] + sol[2][1], 1.0)
    end
    a, k = theta = [0.3, -1.2]
    drawn = draws(model, theta)
    @test draws(drawn, :mu, 2) ≈ scaled(v -> a * v + 1.0, 2.0, xs)
    @test [drawn["sol.$i.1"] for i in 1:2] ≈ exp.(-exp(k) .* [0.5, 1.5]) rtol=1e-5
end

@testitem "slic: a generated function leaves a closure's names alone" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ClosureCaptureFixtures] begin
    using .ClosureCaptureFixtures
    xs = [0.5, 1.5]
    # A dotted call's function has an `n`, an `i`, an `rv` and an `x1` of its own.
    model = @slic (; x = xs, y = [0.1, 0.2]) begin
        n ~ std_normal()
        i ~ std_normal()
        rv ~ std_normal()
        x1 ~ std_normal()
        mu = (v -> n * v + i * rv - x1).(x)
        y ~ normal(mu, 1.0)
    end
    n, i, rv, x1 = theta = [0.3, -1.2, 0.7, 1.1]
    @test draws(draws(model, theta), :mu, 2) ≈ (v -> n * v + i * rv - x1).(xs)

    # `sequential_marginalize` takes the observations as `y` and the first belief as `b0`.
    filter = @slic (; y = [0.5, -0.3, 1.2]) begin
        b0 ~ std_normal()
        y ~ sequential_marginalize(
            0.0, b -> b0 * b, (b, yt) -> (b + yt, normal_lpdf(yt, b + y[1], 1.0)),
            b -> (b, normal_rng(b + y[1], 1.0)))
    end
    code = stan_code(filter)
    result = StanBlocks.stan.stanc_check(code; warn_pedantic=false)
    @test result.ok || error(result.output)
end

@testitem "slic: captures without a clash keep their names and stay one parameter" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup, ClosureCaptureFixtures] begin
    using .StanBlocksTestSetup: stan_block
    using .ClosureCaptureFixtures
    functions(model) = stan_block(stan_code(model), "functions")
    shared = @slic (; x = [0.5, 1.5], y = [0.1, 0.2]) begin
        r ~ std_normal()
        mu = two_maps(v -> r * v, v -> r + v, x)
        y ~ normal(mu, 1.0)
    end
    @test occursin(r"two_maps_closure_\d+_closure_\d+\(\s*real r,\s*vector x\s*\)", functions(shared))
    # Only the capture that clashes gets another name.
    clash = @slic (; x = [0.5, 1.5], y = [0.1, 0.2]) begin
        r ~ std_normal()
        a ~ std_normal()
        mu = scaled(v -> a * v + r, 2.0, x)
        y ~ normal(mu, 1.0)
    end
    signature = match(r"scaled_closure_\d+\(([^)]*)\)", functions(clash))[1]
    @test sort(strip.(split(signature, ','))) == ["real a", "real a_1", "real r", "vector x"]
end
