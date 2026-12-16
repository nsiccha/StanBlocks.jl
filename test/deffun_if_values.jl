"""
`m = if … else … end` in a `@deffun` body binds the value of the branch that
runs, as in Julia. Stan has no `if` expression, so the compiler assigns `m` at
the end of every branch and declares it once before the `if`. Before this fix
the form failed with "tracetype not defined for m = if(...)" (todo `0cqahac`).

The helpers also run in Julia (`@juliacompat`), so every value Stan computes is
compared with the one Julia computes from the same source.
"""
@testmodule IfValueFixtures begin
    using StanBlocks
    import BridgeStan
    export smaller, clamped_excess, signed_copy, nested_pick, assigned_tail, constrained

    @deffun @juliacompat begin
        smaller(a::real, b::real)::real = begin
            m = if a < b
                a
            else
                b
            end
            2 * m
        end
        # An `elseif` chain whose first branch computes before its value.
        clamped_excess(x::real, lo::real, hi::real)::real = begin
            e = if x < lo
                d = lo - x
                -d
            elseif x > hi
                x - hi
            else
                0.0
            end
            e + 10 * x
        end
        # A vector value, sized by an argument.
        signed_copy(s::real, x::vector[n])::vector[n] = begin
            v = if s > 0
                x
            else
                -x
            end
            2 * v
        end
        # An `if` as a branch's value, bound with a type.
        nested_pick(a::real, b::real)::real = begin
            p::real = if a > 0
                if b > 0
                    a + b
                else
                    a - b
                end
            else
                b
            end
            3 * p
        end
        # A branch ending with an assignment has the assigned value.
        assigned_tail(a::real)::real = begin
            m = if a > 0
                t = a * a
            else
                t = -a
            end
            m + 10 * t
        end
    end

    # The transformed parameters of a built model at `theta`, by name.
    constrained(p, theta) = Dict(zip(BridgeStan.param_names(p.model; include_tp=true),
                                     BridgeStan.param_constrain(p.model, theta; include_tp=true)))
end

@testitem "slic: a @deffun local may bind an if-expression" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, IfValueFixtures] begin
    using .IfValueFixtures
    using .StanBlocksTestSetup: stanc_compiles
    xs = [0.5, -1.5]
    model = @slic (; x = xs, lo = -0.5, hi = 0.5, y = 0.0) begin
        a ~ std_normal()
        b ~ std_normal()
        s1 = smaller(a, b)
        s2 = clamped_excess(a, lo, hi)
        s3 = signed_copy(b, x)
        s4 = nested_pick(a, b)
        s5 = assigned_tail(a)
        y ~ normal(s1 + s2 + sum(s3) + s4 + s5, 1.0)
    end
    @test stanc_compiles(model)
    p = StanBlocks.instantiate(model; nan_on_error=false)
    # Together the points take every branch of every helper.
    for (a, b) in ((0.3, -1.2), (-0.8, 0.6), (1.1, 0.4))
        drawn = constrained(p, [a, b])
        @test drawn["s1"] ≈ smaller(a, b)
        @test drawn["s2"] ≈ clamped_excess(a, -0.5, 0.5)
        @test [drawn["s3.$i"] for i in 1:2] ≈ signed_copy(b, xs)
        @test drawn["s4"] ≈ nested_pick(a, b)
        @test drawn["s5"] ≈ assigned_tail(a)
    end
end

@testitem "slic: an if-expression without a value in every branch is refused" tags=[:slic, :regression] setup=[StanBlocksImports] begin
    # `@deffun` reads its body when it is defined, so the definition is refused.
    errmsg(definition) = try
        Core.eval(@__MODULE__, definition)
        nothing
    catch e
        sprint(showerror, e)
    end
    err = errmsg(:(@deffun no_else(a::real)::real = begin
        m = if a > 0
            a
        end
        2 * m
    end))
    @test err !== nothing && occursin("`m = if … end` has no `else` branch", err)
    err = errmsg(:(@deffun loop_tail(a::real, n::int)::real = begin
        m = if a > 0
            a
        else
            for i in 1:n
                a
            end
        end
        2 * m
    end))
    @test err !== nothing && occursin("a branch ends with a `for` loop", err)
    # A model body chooses a value with the ternary only, as before.
    err = try
        stan_code(StanBlocks.stan.SlicModel(quote
            a ~ std_normal()
            m = if a > 0
                a
            else
                -a
            end
            y ~ normal(m, 1.0)
        end, (; y = 0.3), @__MODULE__))
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing && occursin("To choose a value, write the expression `x = cond ? a : b`", err)
end
