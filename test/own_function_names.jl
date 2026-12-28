"""
Verify `slic: a module's own function is used where the built-in of its name does not fit`.

`weighted`, `censored` and `truncated` are also StanBlocks' likelihood combinators. A
combinator refused an argument that is no distribution family before the module's own
function was considered, and `reduce_sum` and the solvers looked the name up before they
knew what they call it with. The two `weighted` methods differ by a factor of two, so a
call that reached the other one would change the density.
"""
@testitem "slic: a module's own function is used where the built-in of its name does not fit" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        weighted(y::vector[n], p::real)::real = sum(y) * p
        weighted(y::real[n], start::int, stop::int, p::real)::real = 2 * sum(to_vector(y)) * p
        censored(t::real, y::vector[n], k::real)::vector[n] = -k * y
        censored(y::real)::real = 7 * y
        truncated(u::vector[n], k::real)::vector[n] = u - k
        @inline restricted(y::vector[n])::real = sum(y)
        weighted(y::real, p::real)::real = 3 * y * p
        @inline restricted(y::real, p::real)::real = 5 * y * p
    end
    squash(code) = replace(code, r"\s+" => "")

    own = @slic (; y = [1.0, 2.0], o = 0.1) begin
        b ~ normal(0, 1)
        o ~ normal(weighted(y, b) + 3 * reduce_sum(weighted, to_array_1d(y), 1, b) + restricted(y), 1)
    end
    problem = instantiate(own)
    at(b) = LogDensityProblems.logdensity(problem, [b])
    density(b) = -abs2(b) / 2 - abs2(0.1 - (3b + 3 * 2 * 3b + 3)) / 2
    for b in (-0.4, 1.3)
        @test at(b) - at(0.2) ≈ density(b) - density(0.2) rtol = 1e-6
    end

    # The element loops: a dotted call over a vector and a matrix, `jmap` and
    # `simple_reduce_sum`. `weighted` triples each product, `restricted` is inline.
    mapped = @slic (; y = [1.0, 2.0], M = [1.0 2.0; 3.0 4.0], o = 0.1) begin
        b ~ normal(0, 1)
        o ~ normal(sum(weighted.(y, b)) + sum(restricted.(y, b)) + sum(weighted.(M, b)) +
            simple_reduce_sum(weighted, y, b) + sum(jmap(censored, y)), 1)
    end
    problem = instantiate(mapped)
    slope = 3 * 3 + 5 * 3 + 3 * 10 + 3 * 3
    density(b) = -abs2(b) / 2 - abs2(0.1 - (slope * b + 7 * 3)) / 2
    for b in (-0.4, 1.3)
        @test at(b) - at(0.2) ≈ density(b) - density(0.2) rtol = 1e-6
    end

    solved = @slic (; y = [1.0, 2.0], ts = [0.5, 1.0], o = 0.1) begin
        k ~ lognormal(0, 1)
        u = ode_rk45(censored, y, 0.0, to_array_1d(ts), k)
        v = solve_newton(truncated, y, k)
        o ~ normal(sum(u[1]) + sum(v), 1)
    end
    solved_code = squash(stan_code(solved))
    @test occursin("vectorcensored__2(", solved_code) && occursin("ode_rk45(censored__2,", solved_code)
    @test occursin("vectortruncated__2(", solved_code) && occursin("solve_newton(truncated__2,", solved_code)
    @test stanc_compiles(solved)

    # In the same module, a call that names a family is still the combinator's.
    combined = @slic (; y = [1.0, 2.0], z = [1.0, 2.0], w = [1.0, 2.0]) begin
        b ~ truncated(normal(0, 1); lower = 0.0)
        y ~ weighted(normal(b, 1.0), w)
        z ~ weighted(censored(normal(b, 1.0); lower = 0.0), w)
    end
    @test !occursin("sum(y)*p", squash(stan_code(combined)))
    @test stanc_compiles(combined)

    # A call that fits neither names both.
    message(f) = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    for refused in (
            () -> stan_code(@slic (; y = [1.0, 2.0], o = 0.1) begin
                b ~ normal(0, 1)
                o ~ normal(weighted(b, y, 2), 1)
            end),
            () -> stan_code(@slic (; y = [1.0, 2.0], o = 0.1) begin
                b ~ normal(0, 1)
                o ~ normal(reduce_sum(weighted, to_array_1d(y), 1, b, b), 1)
            end),
            () -> stan_code(@slic (; y = [1.0, 2.0], o = 0.1) begin
                b ~ normal(0, 1)
                o ~ normal(sum(weighted.(y, b, b)), 1)
            end),
        )
        text = message(refused)
        @test occursin("no registered signature matches", text)
        @test occursin("StanBlocks.builtin.weighted", text) && occursin(string(@__MODULE__), text)
    end
end
