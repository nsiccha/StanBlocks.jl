"""
One's own function under a name of Stan's, such as `square`, is what `@deffun` and `@slic` code
calls, as in Julia (decision 0osud4e). Stan's is called where one's own doesn't take the arguments.
The calls that StanBlocks writes itself keep reaching Stan's.
"""
@testsnippet OwnStanFunctions begin
    using StanBlocks, BridgeStan, Test
    import StanBlocks.stan: @deffun, instantiate, stan_model
    fresh_module() = (P = Module(gensym(:OwnStan)); Core.eval(P, :(using StanBlocks; import StanBlocks.stan: @deffun)); P)
    # Defines `name => (value, body)` as `name(x::vector[k])::real` and compares its value at
    # `x = [1, 2]` in Julia and in compiled Stan.
    function check_own(P, cases; juliacompat=true)
        for (name, (_, body)) in pairs(cases)
            definition = :($name(x::vector[k])::real = begin $body end)
            Core.eval(P, juliacompat ? :(@deffun @juliacompat $definition) : :(@deffun $definition))
        end
        model = Core.eval(P, :(@slic (; K = 2, obs = 0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, name)) = $name(x)) for name in keys(cases)]...)
        end))
        problem = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(problem.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(problem.model, [1.0, 2.0]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(problem.model, 1))
        @testset "$name" for (name, (value, _)) in pairs(cases)
            juliacompat && @test Base.invokelatest(getglobal(P, name), [1.0, 2.0]) ≈ value
            @test only(draw[names .== "v_$name"]) ≈ value
        end
    end
end

@testitem "slic: one's own function comes before Stan's of the same name" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, quote
        @deffun @juliacompat begin
            square(v::vector[k])::vector[k] = begin 3.0 * v end
            reverse(v::vector[k])::vector[k] = begin 2.0 * v end
            mean(v::vector[k])::vector[k] = begin 4.0 * v end
            row(v::vector[k])::vector[k] = begin 5.0 * v end
            normal(v::vector[k])::vector[k] = begin 6.0 * v end
            dot_self(v::vector[k])::real = begin 100.0 * sum(v) end
            @inline inv_logit(v::vector[k]) = begin 7.0 * v end
            softmax(v::vector[k]; a = 2.0)::vector[k] = begin a * v end
            inv(v::real)::real = begin 10.0 * v end
            hypot(v::real, w::real)::real = begin 11.0 * v end
            exp(v::vector[k])::vector[k] = begin 8.0 * v end
            expm1(r::row_vector[k])::row_vector[k] = begin 9.0 * r end
            # It calls another own function, of the same block.
            cumulative_sum(v::vector[k])::vector[k] = begin square(v) + v end
        end
    end)
    check_own(P, (;
        os_square = (9.0, :(sum(square(x)))), os_number = (4.0, :(square(x[2]))), os_both = (13.0, :(sum(square(x)) + square(x[2]))),
        os_reverse = (42.0, :(begin v = reverse(x); v[1] + 10.0 * v[2] end)), os_mean = (12.0, :(sum(mean(x)))), os_row = (15.0, :(sum(row(x)))),
        os_normal = (18.0, :(sum(normal(x)))), os_self = (300.0, :(dot_self(x))), os_inline = (21.0, :(sum(inv_logit(x)))),
        os_keyword = (9.0, :(sum(softmax(x; a = 3.0)))), os_default = (6.0, :(sum(softmax(x)))), os_exp = (24.0, :(sum(exp(x)))),
        os_nested = (12.0, :(sum(cumulative_sum(x)))), os_alias = (9.0, :(begin h = square; sum(h(x)) end)), os_dotted = (5.0, :(sum(square.(x)))),
        os_dotted_own = (30.0, :(sum(inv.(x)))), os_dotted_two = (33.0, :(sum(hypot.(x, 1.0)))),
        os_not_for_row = (5.0, :(sum(square(x')))), os_for_row = (27.0, :(sum(expm1(x')))), os_not_for_column = (exp(1.0) + exp(2.0) - 2.0, :(sum(expm1(x)))),
        os_variable = (9.0, :(begin square = 2.0; sum(x) + 3.0 * square end)), os_stan = (3.0, :(sum(x)))))
end

@testitem "slic: one's own matrix function under a name of Stan's" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat square(x::vector[k])::matrix[k, k] = begin
        L::matrix[k, k]
        for i in 1:k, j in 1:k; L[i, j] = 2.0 * (i - 1) + j; end
        L
    end))
    Core.eval(P, :(@deffun @juliacompat matrix(x::vector[k])::vector[k] = begin 2.0 * x end))
    check_own(P, (; oq_rows = (307.0, :(begin L = square(x); sum(L[2]) + 100.0 * sum(L[1]) end)), oq_matrix = (6.0, :(sum(matrix(x))))))
end

@testitem "slic: one's own function under a name of Julia's is called in its own block" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    # To look at `Base.exp` there would keep the module from defining an `exp` of its own.
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        exp(v::vector[k])::vector[k] = begin 8.0 * v end
        ob_after(v::vector[k])::real = begin sum(exp(v)) end
        ob_before(v::vector[k])::real = begin sum(reverse(v)) + exp(v[1]) end
        reverse(v::vector[k])::vector[k] = begin 2.0 * v end
    end))
    check_own(P, (; oc_after = (24.0, :(ob_after(x))), oc_before = (6.0 + exp(1.0), :(ob_before(x)))))
end

@testitem "slic: one's own density under a name of Stan's" tags=[:slic, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    # The density with a name of Stan's, and what StanBlocks calls itself, stay Stan's.
    P = fresh_module()
    Core.eval(P, :(@deffun reject(v::vector[k])::vector[k] = begin 2.0 * v end))
    Core.eval(P, :(@deffun rep_vector(v::vector[k])::vector[k] = begin 5.0 * v end))
    check_own(P, (; or_reject = (6.0, :(sum(reject(x)))), or_rep = (15.0, :(sum(rep_vector(x)))), or_stan = (4.0, :(sum(rep_vector(2.0, 2)))),
        or_sample = (3.0, :(sum(x)))); juliacompat=false)
end

@testitem "slic: a later function under a name of Stan's warns about earlier callers" tags=[:slic, :deffun] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun ow_first(x::vector[k])::real = begin sum(square(x)) end))
    @test_logs (:warn, r"`square` is defined after `ow_first`, where a call of `square` means Stan's function") Core.eval(P,
        :(@deffun square(v::vector[k])::vector[k] = begin 3.0 * v end))
    # Once for each caller, and never for one that is defined afterwards or in the same block.
    @test_logs Core.eval(P, :(@deffun square(v::matrix[m, k])::matrix[m, k] = begin 3.0 * v end))
    @test_logs Core.eval(P, :(@deffun begin
        ow_second(x::vector[k])::real = begin sum(softmax(x)) end
        softmax(v::vector[k])::vector[k] = begin 3.0 * v end
    end))
end

@testitem "slic: the list of Stan's functions is complete" tags=[:slic, :stanc] begin
    using StanBlocks
    signatures = readlines(`$(StanBlocks._stanc_bin()) --dump-stan-math-signatures`)
    listed = Set(Symbol(first(split(line, '('))) for line in signatures if occursin("=>", line))
    @test length(listed) > 500
    named(name) = StanBlocks._is_builtin_name(name) || name in StanBlocks._STAN_LIBRARY_NAMES || name in StanBlocks._STAN_RESERVED_IDENTIFIERS
    @test sort!(collect(filter(!named, listed))) == Symbol[]
end

@testitem "slic: the helper for `.+` keeps its name" tags=[:slic, :regression] begin
    using StanBlocks
    # In the names of helpers `+` is `add`, which Stan has as well.
    model = @slic (; k = [2, 3, 4], y = 0.3) begin
        m ~ normal(0.0, 1.0)
        n = k .+ 1
        y ~ normal(m * sum(n), 1.0)
    end
    @test occursin("jbroadcasted_add(", string(StanBlocks.stan.stan_code(model)))
end
