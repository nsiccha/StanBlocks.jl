"""
Verify `slic: methods that differ only in a record get distinct Stan names`.

Stan does not see a record's field names, and sees a one-component record as its
component. Two methods of one function that differ only there were declared
twice with one signature, which stanc rejects (todo `0qs0j1q`).
"""
@testitem "slic: methods that differ only in a record get distinct Stan names" tags=[:slic, :descriptor, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        both(x::ntup)::real = sum(x.a)
        both(x::vector[n])::real = 2 * sum(x)
        first_part(x)::real = sum(x[1])
        scaled(x::ntup; k)::real = k * sum(x.a)
        scaled(x::vector[n]; k)::real = 2 * k * sum(x)
        shown(x)::real = begin
            print(x)
            return 1.0
        end
    end

    m = @slic (; df = (; a = [1.0, 2.0]), y = [1.0, 2.0]) begin
        b ~ normal(both(df) + both(y) + shown(df) + shown(y), 1)
    end
    code = stan_code(m)
    @test occursin("both(df)", code) && occursin("both__2(y)", code)
    @test occursin("print(x)", code)
    @test stanc_compiles(m)
    @test Set(d.name for d in stan_descriptor(m).definitions if d.binding === :both) == Set([:both, :both__2])
    @test all(d -> occursin(d.source, code), stan_descriptor(m).definitions)

    # Field names alone, on records of one and of two components.
    for (p, q) in (((; a = [1.0]), (; b = [2.0])), ((; a = [1.0], s = 1.0), (; b = [2.0], t = 1.0)), ((; a = [1.0]), ([2.0],)))
        renamed = @slic (; p, q) begin
            b ~ normal(first_part(p) + first_part(q), 1)
        end
        @test occursin("first_part__2(q)", stan_code(renamed))
        @test stanc_compiles(renamed)
    end

    keyword = @slic (; df = (; a = [1.0, 2.0]), y = [1.0, 2.0]) begin
        b ~ normal(scaled(df; k = 2.0) + scaled(y; k = 2.0), 1)
    end
    @test occursin("kwcall_scaled(", stan_code(keyword)) && occursin("kwcall__2_scaled(", stan_code(keyword))
    # The definition of a keyword method is bound to `kwcall`, whatever its name.
    @test Set(d.name for d in stan_descriptor(keyword).definitions if d.binding === :kwcall) == Set([:kwcall_scaled, :kwcall__2_scaled])
    @test stanc_compiles(keyword)

    # One of the two alone keeps the function's name.
    alone = stan_code(@slic (; df = (; a = [1.0, 2.0])) begin
        b ~ normal(both(df), 1)
    end)
    @test occursin("both(df)", alone) && !occursin("both__", alone)
end

"""
Verify `slic: a function value is named by the record method it calls`.

Families and their companions, `reduce_sum` and an ODE solver take the function
by name, so the name has to pick the method. `reduce_sum` also has to pick
between two modules' functions of one name.
"""
@testitem "slic: a function value is named by the record method it calls" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        @lhs @lpxf shifted_lpdf(y::real, p::ntup)::real = normal_lpdf(y, sum(p.mu), 1.0)
        shifted_lpdf(y::real, mu::vector[n])::real = normal_lpdf(y, sum(mu), 2.0)
        shifted_lpdfs(y::real, p::ntup)::real = shifted_lpdf(y, p)
        shifted_lpdfs(y::real, mu::vector[n])::real = shifted_lpdf(y, mu)
        shifted_rng(p::ntup)::real = normal_rng(sum(p.mu), 1.0)
        shifted_rng(mu::vector[n])::real = normal_rng(sum(mu), 2.0)
        part(y::real[n], start::int, stop::int, p::ntup)::real = normal_lpdf(to_vector(y), p.mu, 1.0)
        part(y::real[n], start::int, stop::int, mu::real)::real = normal_lpdf(to_vector(y), mu, 2.0)
        decay(t::real, y::vector[n], p::ntup)::vector[n] = -p.k * y
        decay(t::real, y::vector[n], k::real)::vector[n] = -2 * k * y
    end

    family = @slic (; y = 0.1, z = 0.2, v = [0.1, 0.2]) begin
        b ~ normal(0, 1)
        w ~ normal(0, 1; n = 2)
        y ~ shifted((; mu = w))
        z ~ shifted(w)
    end
    reduced = @slic (; y = [0.1, 0.2]) begin
        b ~ normal(0, 1)
        c ~ normal(reduce_sum(part, to_array_1d(y), 1, (; mu = b)) + reduce_sum(part, to_array_1d(y), 1, b), 1)
    end
    solved = @slic (; y0 = [1.0, 2.0], ts = [0.5, 1.0]) begin
        k ~ lognormal(0, 1)
        u = ode_rk45(decay, y0, 0.0, to_array_1d(ts), (; k = k))
        w = ode_rk45(decay, y0, 0.0, to_array_1d(ts), k)
        c ~ normal(sum(u[1]) + sum(w[1]), 1)
    end
    squash(code) = replace(code, r"\s+" => "")
    family_code, reduced_code, solved_code = squash.(stan_code.((family, reduced, solved)))
    @test occursin("shifted__2_lpdf", family_code) && occursin("z~shifted__2(w)", family_code)
    @test occursin("shifted__2_rng(w)", family_code)
    @test occursin("part__2", reduced_code)
    @test occursin("reduce_sum(reduce_sum_reconstruct_part,", reduced_code)
    @test occursin("ode_rk45(decay,", solved_code) && occursin("ode_rk45(decay__2,", solved_code)
    @test all(stanc_compiles, (family, reduced, solved))

    partial(scale) = begin
        mod = Module(:PartialSum)
        Core.eval(mod, :(using StanBlocks))
        Core.eval(mod, :(@deffun shared_part(y::real[n], start::int, stop::int, mu::real)::real =
            normal_lpdf(to_vector(y), mu, $scale)))
        mod.shared_part
    end
    f, g = partial(1.25), partial(2.75)
    modules = stan_code(StanBlocks.stan.SlicModel(quote
        b ~ normal(0, 1)
        c ~ normal(reduce_sum($f, to_array_1d(y), 1, b) + reduce_sum($g, to_array_1d(y), 1, b), 1)
    end, Dict{Symbol,Any}(:y => [0.1, 0.2]), @__MODULE__))
    @test occursin("reduce_sum(shared_part,", squash(modules)) && occursin("reduce_sum(shared_part__2,", squash(modules))
end

"""
Verify `slic: each record method keeps its own body in the density`.

The two methods of each function differ by a factor of two, so a call that
reached the other one would change the density.
"""
@testitem "slic: each record method keeps its own body in the density" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports] begin
    @deffun begin
        both(x::ntup)::real = sum(x.a)
        both(x::vector[n])::real = 2 * sum(x)
        part(y::real[n], start::int, stop::int, p::ntup)::real = normal_lpdf(to_vector(y), p.mu, 1.0)
        part(y::real[n], start::int, stop::int, mu::real)::real = normal_lpdf(to_vector(y), mu, 2.0)
        # Stan passes a partial sum the components of its records. Here two calls agree in
        # them, and only the field names or the grouping tell the records apart.
        named(y::real[n], start::int, stop::int, p::ntup)::real = sum(to_vector(y)) * p[1]
        grouped(y::real[n], start::int, stop::int, p::ntup, c::real)::real = sum(to_vector(y)) * p[1]
        grouped(y::real[n], start::int, stop::int, c::real, p::ntup)::real = 2 * sum(to_vector(y)) * p[1]
        decay(t::real, y::vector[n], p::ntup)::vector[n] = -p.k * y
        decay(t::real, y::vector[n], k::real)::vector[n] = -2 * k * y
        @lhs @lpxf shifted_lpdf(y::real, p::ntup)::real = normal_lpdf(y, p.mu, 1.0)
        shifted_lpdf(y::real, mu::real)::real = normal_lpdf(y, mu, 2.0)
        shifted_lpdfs(y::real, p::ntup)::real = shifted_lpdf(y, p)
        shifted_lpdfs(y::real, mu::real)::real = shifted_lpdf(y, mu)
        shifted_rng(p::ntup)::real = normal_rng(p.mu, 1.0)
        shifted_rng(mu::real)::real = normal_rng(mu, 2.0)
    end
    clash = @slic (; df = (; a = [1.0, 2.0]), y = [3.0, 4.0], ts = [0.5, 1.0], z1 = 0.3, z2 = 0.3, z3 = 0.3, z4 = 0.3, z5 = 0.3, z6 = 0.3) begin
        b ~ normal(both(df) + 3 * both(y), 1)
        u = ode_rk45(decay, y, 0.0, to_array_1d(ts), (; k = b))
        w = ode_rk45(decay, y, 0.0, to_array_1d(ts), b)
        z1 ~ normal(reduce_sum(part, to_array_1d(y), 1, (; mu = b)) + 3 * reduce_sum(part, to_array_1d(y), 1, b), 10)
        z2 ~ normal(sum(u[1]) + 3 * sum(w[1]), 1)
        z3 ~ shifted((; mu = b))
        z4 ~ shifted(b)
        z5 ~ normal(reduce_sum(named, to_array_1d(y), 1, (; u = b, v = 2.0)) +
            3 * reduce_sum(named, to_array_1d(y), 1, (; v = 2.0, u = b)), 10)
        z6 ~ normal(reduce_sum(grouped, to_array_1d(y), 1, (; u = b, v = 2.0), 5.0) +
            3 * reduce_sum(grouped, to_array_1d(y), 1, b, (; u = 2.0, v = 5.0)), 10)
    end
    normal_density(y, mu, sigma) = -abs2((y - mu) / sigma) / 2 - log(sigma) - log(2pi) / 2
    density(b) = begin
        y = [3.0, 4.0]
        sums = sum(normal_density.(y, b, 1.0)) + 3 * sum(normal_density.(y, b, 2.0))
        solved = sum(y) * exp(-b * 0.5) + 3 * sum(y) * exp(-2b * 0.5)
        normal_density(b, 3.0 + 3 * 2 * sum(y), 1) + normal_density(0.3, sums, 10) +
            normal_density(0.3, solved, 1) + normal_density(0.3, b, 1) + normal_density(0.3, b, 2) +
            normal_density(0.3, sum(y) * b + 3 * sum(y) * 2, 10) +
            normal_density(0.3, sum(y) * b + 3 * 2 * sum(y) * 2, 10)
    end
    problem = instantiate(clash)
    @test LogDensityProblems.dimension(problem) == 1
    at(b) = LogDensityProblems.logdensity(problem, [b])
    for b in (-0.4, 1.3)
        @test at(b) - at(0.2) ≈ density(b) - density(0.2) rtol = 1e-6
    end
end
