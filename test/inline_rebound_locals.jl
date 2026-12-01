"""
An `@deffun @inline` helper's body runs at the call site, so at model scope (or
in a plate cell) its locals are model-scope bindings, `name__il_<id>`. A helper
that rebinds one of them, `acc += x[i] * b` or `acc = acc + …` in a loop,
failed to transpile there: "distribution_blocks not defined for non-void
StanExpr" for a compound update, `name ∉ keys(info)` for a plain rebind. The
same helper as a Stan function always worked (todo 1w10ifc).

Such a local's qualifier is now the maximum over its writes, and its binding,
updates and loops land in one block. Every helper below is defined twice, as a
Stan function and inlined, and each model is traced with both: the two programs
must have the same unconstrained coordinates and the same density.
"""
@testmodule InlineReboundFixtures begin
    using StanBlocks
    # Each helper's value for `x = [1, 2]`, as a function of `b`: (value, slope).
    const HELPERS = (
        h_pluseq = (b -> 3b, 3.0, :(h_pluseq(x::vector[n], b::real)::real = begin
            acc = 0.0
            for i in 1:n
                acc += x[i] * b
            end
            acc
        end)),
        h_rebind = (b -> 3b, 3.0, :(h_rebind(x::vector[n], b::real)::real = begin
            acc = 0.0
            for i in 1:n
                acc = acc + x[i] * b
            end
            acc
        end)),
        # `t += s` reads the `s` of the previous iteration.
        h_carried = (b -> 4b, 4.0, :(h_carried(x::vector[n], b::real)::real = begin
            s = 0.0
            t = 0.0
            for i in 1:n
                t += s
                s += x[i] * b
            end
            t + s
        end)),
        h_ops = (b -> (b - 1) / 2, 0.5, :(h_ops(x::vector[n], b::real)::real = begin
            acc = 1.0
            acc *= b
            acc -= x[1]
            acc /= 2.0
            acc
        end)),
        # A fresh binding inside the loop body.
        h_tmp = (b -> 5b, 5.0, :(h_tmp(x::vector[n], b::real)::real = begin
            s = 0.0
            t = 0.0
            for i in 1:n
                tmp = s * 2.0
                t += tmp
                s += x[i] * b
            end
            t + s
        end)),
        h_valiter = (b -> 3b, 3.0, :(h_valiter(x::vector[n], b::real)::real = begin
            acc = 0.0
            for v in x
                acc += v * b
            end
            acc
        end)),
        h_nested = (b -> 9b, 9.0, :(h_nested(x::vector[n], b::real)::real = begin
            acc = 0.0
            for i in 1:n
                for j in 1:n
                    acc += x[i] * x[j] * b
                end
            end
            acc
        end)),
        h_dotted = (b -> 3 + 2b, 2.0, :(h_dotted(x::vector[n], b::real)::real = begin
            v = x .* 1.0
            v .= v .+ b
            sum(v)
        end)),
    )
    const D = (; x = [1.0, 2.0], y = [0.1, 0.2, 0.3])
    # One observed series per helper, all with the same values.
    const YS = Tuple(Symbol(:y_, k) for k in keys(HELPERS))
    const DALL = merge((; x = D.x, N = 3), NamedTuple{YS}(Tuple(D.y for _ in YS)))
    # The models of one helper set, by context and helper name.
    models_for(mod) = begin
        ev(ex) = Core.eval(mod, ex)
        per = Dict{Tuple{Symbol,Symbol},Any}()
        for f in keys(HELPERS)
            per[(:model, f)] = ev(:(@slic($D, begin
                b ~ normal(0, 1)
                mu = $f(x, b)
                y ~ normal(mu, 1)
            end)))
            per[(:plate, f)] = ev(:(@slic($D, begin
                b ~ normal(0, 1)
                shared ~ plate(y) do yi
                    mu = $f(x, b)
                    yi ~ normal(mu, 1)
                    mu
                end
            end)))
            member = ev(:(@slic begin
                s = $f(x, b)
                return s
            end))
            per[(:submodel, f)] = ev(:(@slic($D, begin
                b ~ normal(0, 1)
                m ~ $member(; x, b)
                y ~ normal(m, 1)
            end)))
            # No likelihood reads the helper: it and its source `c` follow to
            # generated quantities.
            per[(:gq_only, f)] = ev(:(@slic($D, begin
                b ~ normal(0, 1)
                c ~ normal(0, 1)
                mu = $f(x, c)
                y ~ normal(b, 1)
                return mu
            end)))
            per[(:data_only, f)] = ev(:(@slic($D, begin
                b ~ normal(0, 1)
                mu = $f(x, 2.0) * b
                y ~ normal(mu, 1)
            end)))
        end
        # Every helper in one program, at model scope and in one plate cell.
        obs = [:($(Symbol(:y_, f)) ~ normal($f(x, b), 1)) for f in keys(HELPERS)]
        cell = [:($(Symbol(:y_, f))[i] ~ normal($f(x, b), 1)) for f in keys(HELPERS)]
        all_model = ev(:(@slic($DALL, begin
            b ~ normal(0, 1)
            $(obs...)
        end)))
        all_plate = ev(:(@slic($DALL, begin
            b ~ normal(0, 1)
            @plate for i in 1:N
                $(cell...)
            end
        end)))
        (; per, all_model, all_plate)
    end
    module Plain
        using StanBlocks
        import ..HELPERS
        for (_, _, def) in HELPERS
            Core.eval(@__MODULE__, :(@deffun $def))
        end
    end
    module Inline
        using StanBlocks
        import ..HELPERS
        for (_, _, def) in HELPERS
            Core.eval(@__MODULE__, :(@deffun @inline $def))
        end
    end
    const PLAIN = models_for(Plain)
    const INLINE = models_for(Inline)
end

@testitem "slic: an inlined helper may rebind its own locals at model scope" tags=[:slic, :deffun, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, InlineReboundFixtures] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using .InlineReboundFixtures: PLAIN, INLINE
    for key in sort!(collect(keys(INLINE.per)))
        @testset "$(key[1]) $(key[2])" begin
            inline, plain = INLINE.per[key], PLAIN.per[key]
            @test stan_unc_names(inline) == stan_unc_names(plain)
            code = stan_code(inline)
            @test !occursin("__il_", stan_block(code, "parameters"))
            @test stanc_compiles(inline)
        end
    end
    for f in keys(InlineReboundFixtures.HELPERS)
        @test stan_unc_names(INLINE.per[(:model, f)]) == ["b"]
        # The source of a helper no likelihood reads is drawn, not sampled.
        @test stan_unc_names(INLINE.per[(:gq_only, f)]) == ["b"]
        # Data-only: the helper's locals are bound and updated in transformed data.
        data_code = stan_code(INLINE.per[(:data_only, f)])
        @test !occursin(r"__il_\d+ [-+*/]?=", stan_block(data_code, "transformed parameters"))
        @test occursin(r"__il_\d+ [-+*/]?=", stan_block(data_code, "transformed data"))
    end
    # A loop-carried accumulator lands in one loop, not one per block.
    code = stan_code(INLINE.per[(:model, :h_carried)])
    @test !occursin("for(", stan_block(code, "transformed data"))
    @test count("for(", stan_block(code, "transformed parameters")) == 1
    @test stanc_compiles(INLINE.all_model)
    @test stanc_compiles(INLINE.all_plate)
end

@testitem "slic: inlined helpers that rebind their locals keep the helper-call density" tags=[:slic, :deffun, :regression, :bridgestan] setup=[StanBlocksImports, InlineReboundFixtures] begin
    using .InlineReboundFixtures: INLINE, HELPERS
    # b ~ normal(0, 1); each of y_<helper> ~ normal(helper(b), 1).
    normal_lp(y, mu) = -0.5 * (y - mu)^2 - 0.5 * log(2pi)
    y = [0.1, 0.2, 0.3]
    expected(b) = begin
        lp, grad = normal_lp(b, 0.0), -b
        for (mean, slope, _) in HELPERS
            lp += sum(normal_lp.(y, mean(b)))
            grad += sum(y .- mean(b)) * slope
        end
        lp, grad
    end
    for (name, model) in ((:model, INLINE.all_model), (:plate, INLINE.all_plate))
        @testset "$name" begin
            p = instantiate(model)
            @test BridgeStan.param_unc_names(p.model) == ["b"]
            for b in (-0.4, 0.3, 0.9)
                lp, grad = BridgeStan.log_density_gradient(p.model, [b]; propto=false, jacobian=false)
                lp_ref, grad_ref = expected(b)
                @test lp ≈ lp_ref
                @test grad ≈ [grad_ref]
            end
        end
    end
end
