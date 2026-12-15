"""
The predictive twin `y_gen` of a bound vector observation `y ~ foo(mu)` draws
`foo_rng(vector[n], mu)`: a bare size token, then the family's arguments
(stanblocks-use §8). A custom family without an overload for that call failed at
emission with the internal `tracetype not defined for y_gen::anything =
foo_rng(::array[] tokenof, ::real)::anything!` (todo 0nhfoxq, a hint proposed in
the June audit). It now names the call that was built and the overload to add,
as the re-draw and ragged paths already did, without claiming that no sized
overload exists when one with other argument types does.
"""
@testitem "slic: a bound vector observation's twin names a missing sized rng overload" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        # Only the scalar companion.
        @lpxf twinscalar_lpdf(y::vector[n], mu::real)::real = normal_lpdf(y, mu, 1.0)
        twinscalar_lpdfs(y::vector[n], mu::real)::vector[n] = begin
            lp::vector[n]
            for i in 1:n
                lp[i] = normal_lpdf(y[i], mu, 1.0)
            end
            lp
        end
        twinscalar_rng(mu::real)::real = normal_rng(mu, 1.0)
        # A sized companion whose token slot is named, so it is no token slot.
        @lpxf twinnamed_lpdf(y::vector[n], mu::real)::real = normal_lpdf(y, mu, 1.0)
        twinnamed_lpdfs(y::vector[n], mu::real)::vector[n] = begin
            lp::vector[n]
            for i in 1:n
                lp[i] = normal_lpdf(y[i], mu, 1.0)
            end
            lp
        end
        twinnamed_rng(t::vector[n], mu::real)::vector[n] = to_vector(normal_rng(rep_vector(mu, n), 1.0))
        # A sized companion for other argument types.
        @lpxf twinmismatch_lpdf(y::vector[n], mu::real)::real = normal_lpdf(y, mu, 1.0)
        twinmismatch_lpdfs(y::vector[n], mu::real)::vector[n] = begin
            lp::vector[n]
            for i in 1:n
                lp[i] = normal_lpdf(y[i], mu, 1.0)
            end
            lp
        end
        twinmismatch_rng(vector[n], mu::vector[n])::vector[n] = to_vector(normal_rng(mu, 1.0))
        # Positive control: the sized companion the call needs.
        @lpxf twinsized_lpdf(y::vector[n], mu::real)::real = normal_lpdf(y, mu, 1.0)
        twinsized_lpdfs(y::vector[n], mu::real)::vector[n] = begin
            lp::vector[n]
            for i in 1:n
                lp[i] = normal_lpdf(y[i], mu, 1.0)
            end
            lp
        end
        twinsized_rng(vector[n], mu::real)::vector[n] = to_vector(normal_rng(rep_vector(mu, n), 1.0))
    end
    message(m) = try
        stan_code(m)
        ""
    catch e
        sprint(showerror, e)
    end
    y = [0.1, 0.2, 0.3]
    scalar_only = @slic (; y) begin
        mu ~ std_normal()
        y ~ twinscalar(mu)
    end
    named_token = @slic (; y) begin
        mu ~ std_normal()
        y ~ twinnamed(mu)
    end
    mismatch = @slic (; y) begin
        mu ~ std_normal()
        y ~ twinmismatch(mu)
    end
    sized = @slic (; y) begin
        mu ~ std_normal()
        y ~ twinsized(mu)
    end
    for (family, model) in (("twinscalar", scalar_only), ("twinnamed", named_token), ("twinmismatch", mismatch))
        @testset "$family" begin
            msg = message(model)
            @test occursin("`y ~ $family(…)` observes a `vector[n]`", msg)
            @test occursin("predictive twin `y_gen` draws `$(family)_rng(vector[n], ", msg)
            @test occursin("No `$(family)_rng` overload takes that call", msg)
            @test occursin("@deffun $(family)_rng(vector[n], <the family's args…>)::vector[n] = …", msg)
            @test occursin("The token slot is bare: `vector[n]`, not `name::vector[n]`.", msg)
            @test !occursin("tracetype not defined", msg)
        end
    end
    @test stanc_compiles(sized)
    @test occursin(r"y_gen = twinsized\w*_rng\(y_n, mu\)", stan_code(sized))
end
