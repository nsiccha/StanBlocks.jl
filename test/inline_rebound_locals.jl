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

A helper `while` loop had no model-scope route at all (todo 13n9w1n). It is
emitted whole in one block, because its condition reads what its body carries
between iterations, and the locals it writes take the condition's qualifier
too. Stan allows no integer at the top of transformed parameters, so a loop
with an integer counter bound outside it runs in the model block, with
everything that reads its locals. The same holds for a real accumulator whose
update reads an integer accumulator in a `for` loop (`h_intacc`): its binding
and that update were split over two blocks before.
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
        # An integer counter bound before the loop.
        h_while = (b -> 3b, 3.0, :(h_while(x::vector[n], b::real)::real = begin
            acc = 0.0
            i = 1
            while i <= n
                acc += x[i] * b
                i += 1
            end
            acc
        end)),
        # A plain rebind only; the condition reads the rebound real local.
        h_while_rebind = (b -> b + ceil(3 - b), 1.0, :(h_while_rebind(x::vector[n], b::real)::real = begin
            acc = b
            while acc < 3.0
                acc = acc + x[1]
            end
            acc
        end)),
        # Only the condition reads the parameter: the trip count depends on it.
        h_while_cond = (b -> ceil(b + 2.5), 0.0, :(h_while_cond(x::vector[n], b::real)::real = begin
            acc = 0.0
            while acc < b + 2.5
                acc += x[1]
            end
            acc
        end)),
        # A fresh binding in the body and a loop-carried pair.
        h_while_carried = (b -> 4b, 4.0, :(h_while_carried(x::vector[n], b::real)::real = begin
            s = 0.0
            t = 0.0
            i = 1
            while i <= n
                xi = x[i]
                t += s
                s += xi * b
                i += 1
            end
            t + s
        end)),
        h_while_for = (b -> 6b, 6.0, :(h_while_for(x::vector[n], b::real)::real = begin
            acc = 0.0
            r = 0
            while r < 2
                for i in 1:n
                    acc += x[i] * b
                end
                r += 1
            end
            acc
        end)),
        # The counter is bound inside the `for` body: a local of that body.
        h_for_while = (b -> 4b, 4.0, :(h_for_while(x::vector[n], b::real)::real = begin
            acc = 0.0
            for i in 1:n
                j = 1
                while j <= i
                    acc += x[j] * b
                    j += 1
                end
            end
            acc
        end)),
        # A real accumulator whose update reads an integer accumulator.
        h_intacc = (b -> 5b, 5.0, :(h_intacc(x::vector[n], b::real)::real = begin
            acc = 0.0
            k = 0
            for i in 1:n
                k += 1
                acc += k * x[i] * b
            end
            acc
        end)),
        # The same through a fresh binding in the loop body.
        h_intacc_tmp = (b -> 10b, 10.0, :(h_intacc_tmp(x::vector[n], b::real)::real = begin
            acc = 0.0
            k = 0
            for i in 1:n
                k += 1
                w = k * 2.0
                acc += w * x[i] * b
            end
            acc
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
    # A `while` loop is emitted once, whole, in the block of the locals it writes.
    loops(f, block; ctx=:model) = count("while(", stan_block(stan_code(INLINE.per[(ctx, f)]), block))
    for f in (:h_while_rebind, :h_while_cond)
        @test loops(f, "transformed parameters") == 1
        @test loops(f, "transformed data") == 0
        @test loops(f, "model") == 0
    end
    # An integer counter bound at model scope: the loop, its locals and their
    # reader `mu` are model-block locals, recomputed in generated quantities.
    for f in (:h_while, :h_while_carried, :h_while_for)
        code = stan_code(INLINE.per[(:model, f)])
        @test !occursin("__il_", stan_block(code, "transformed parameters"))
        @test !occursin("mu", stan_block(code, "transformed parameters"))
        @test count("while(", stan_block(code, "model")) == 1
        @test count("while(", stan_block(code, "generated quantities")) == 1
    end
    # A counter bound in a `for` body is a local of that body, in any block.
    @test loops(:h_for_while, "transformed parameters") == 1
    @test loops(:h_for_while, "model") == 0
    for f in keys(InlineReboundFixtures.HELPERS)
        startswith(String(f), "h_while") || continue
        @test loops(f, "transformed parameters"; ctx=:plate) == 1
        @test loops(f, "generated quantities"; ctx=:gq_only) == 1
        @test loops(f, "model"; ctx=:gq_only) == 0
        @test loops(f, "transformed data"; ctx=:data_only) == 1
    end
    # A binding and the updates that read an integer accumulator share a block.
    for f in (:h_intacc, :h_intacc_tmp)
        code = stan_code(INLINE.per[(:model, f)])
        @test !occursin("acc__il_", stan_block(code, "transformed parameters"))
        @test occursin(r"real acc__il_\d+ = 0.0;", stan_block(code, "model"))
    end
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
