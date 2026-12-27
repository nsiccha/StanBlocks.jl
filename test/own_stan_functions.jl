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

@testitem "slic: a model before one's own function under a name of Stan's gets a warning" tags=[:slic, :deffun] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@slic (; obs = 0.2) begin s ~ normal(0.0, 1.0); obs ~ normal(square(s), 1.0) end))
    @test_logs (:warn, r"`square` is defined after a model, where a call of `square` means Stan's function") Core.eval(P,
        :(@deffun square(v::vector[k])::vector[k] = begin 3.0 * v end))
end

@testitem "slic: a distribution keeps its meaning beside one's own function of that name" tags=[:slic, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    own = fresh_module()
    Core.eval(own, :(@deffun begin
        logistic(a::real)::real = begin inv_logit(a) end
        gamma(a::real)::real = begin tgamma(a) end
        exponential(d::matrix[n, n], l::real)::matrix[n, n] = begin exp.(-d / l) end
        normal(v::vector[k])::vector[k] = begin 6.0 * v end
    end))
    density(P, value) = begin
        model = Core.eval(P, :(@slic (; K = 2, o1 = 0.2, o2 = 0.2, o3 = 0.2, o4 = 0.2, yv = [0.1, 0.4], w = [1.0, 2.0]) begin
            m ~ normal(0.0, 1.0)
            s1 ~ gamma(2.0, 1.0; lower=0.1)
            s2 ~ exponential(1.0; n=K)
            s3 ~ logistic(0.0, 1.0; lower=0.0)
            s4 ~ exponential(1.0)
            s5 ~ restricted(normal, 0.0, 1.0; lower=0.0)
            o1 ~ truncated(normal(m, s4); lower=0.0)
            o2 ~ truncated(normal, m, s1; lower=0.0)
            o3 ~ censored(normal(m, s3); lower=0.0)
            o4 ~ normal($value, s5)
            yv ~ weighted(normal(m, s2[1]), w)
        end))
        problem = Base.invokelatest(instantiate, Base.invokelatest(stan_model, model))
        BridgeStan.log_density(problem.model, [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, 0.6]; propto=false)
    end
    # A call that is no distribution's is one's own.
    @test density(own, :(logistic(m))) ≈ density(fresh_module(), :(inv_logit(m)))
end

@testitem "slic: a variable hides one's own function only where it is bound" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        sd(v::vector[k])::real = begin 9.0 * v[1] end
        square(v::vector[k])::vector[k] = begin 3.0 * v end
        # A default is worked out before its argument is bound.
        on_positional(v::vector[k], sd = sd(v))::real = begin sd end
        on_keyword(v::vector[k]; sd = sd(v))::real = begin sd end
        on_later(v::vector[k], s = sd(v), sd = -8.0)::real = begin s + sd end
    end))
    check_own(P, (;
        on_closure = (15.0, :(begin t = sum(jmap(sd -> 2.0 * sd, x)); t + sd(x) end)),
        on_called = (12.0, :(begin h = square -> square + 1.0; h(2.0) + sum(square(x)) end)),
        on_loop = (12.0, :(begin s = 0.0; for square in 1:2; s += square; end; s + sum(square(x)) end)),
        on_comprehension = (12.0, :(begin t = sum([square * 1.0 for square in x]); t + sum(square(x)) end)),
        on_assigned = (9.0, :(begin sd = sd(x); sd end)),
        on_call = (9.0 + exp(1.0), :(begin sd = exp(x[1]); m = sd(x); sd + m end)),
        on_twice = (27.0, :(begin sd = sd(x); m = sd(2.0 * x); sd + m end)),
        on_branch = (18.0, :(begin if k > 5; sd = sd(x); else; sd = sd(2.0 * x); end; sd end)),
        on_while = (27.0, :(begin n = 0; s = 0.0; while n < 2; sd = sd(x); s += sd; n += 1; end; s + sd(x) end)),
        on_break = (9.0, :(begin s = 0.0; for i in 1:3; s += sum(square(x)); if s > 5.0; break; end; end; s end)),
        on_continue = (18.0, :(begin s = 0.0; for i in 1:3; if i == 2; continue; end; s += sd(x); end; s end)),
        on_empty = (9.0, :(begin begin end; if k > 5; end; sd(x) end)),
        on_before = (36.0, :(begin t = sum(jmap(v -> v * sd(x), x)); sd = sd(x); t + sd end)),
        on_sources = (27.0, :(sum([square * b for square in x, b in square(x)]))),
        on_default = (19.0, :(on_positional(x) + on_keyword(x) + on_later(x))),
        on_function = (8.0, :(begin square = v -> v + 1.0; square(x[1]) + 3.0 * x[2] end)),
        on_at_once = (9.0, :(sum((v -> square(v))(x))))))
end

@testitem "slic: a call of a variable that may hold a function stops beside one's own function" tags=[:slic, :deffun] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat inv(a::real)::real = begin 100.0 * a end))
    unclear = r"`inv` is a variable here and also a function of yours"
    for body in (:(begin fs = (v -> v + 1.0, v -> v + 2.0); inv = fs[1]; inv(x[1]) end), :(begin p = (; f = v -> v + 1.0); inv = p.f; inv(x[1]) end))
        @test_throws unclear Core.eval(P, :(@deffun @juliacompat oc_unclear(x::vector[k])::real = begin $body end))
    end
    # An argument that holds a number, and one that holds a function.
    Core.eval(P, :(@slic oc_sub(inv, x) = begin m = inv(x); return m end))
    code(value) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; obs = 0.2) begin
        a ~ normal(0.0, 1.0); h = $value; s ~ oc_sub(h, a); obs ~ normal(s, 1.0) end))))
    @test_throws unclear code(:(2.0 * a))
    @test occursin("exp(a)", code(:(v -> exp(v))))
end

@testitem "slic: one's own function of one number is called for each number of a matrix" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        inv_logit(a::real)::real = begin 10.0 * a end
        hypot(a::real, b::real)::real = begin 10.0 * a + b end
    end))
    check_own(P, (; oe_matrix = (90.0, :(sum(inv_logit.(x * x')))), oe_two = (94.0, :(sum(hypot.(x * x', 1.0)))),
        oe_vector = (30.0, :(sum(inv_logit.(x))))))
end

@testitem "slic: one's own function gives a size" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        square(n::int)::int = begin 2 * n end
        max(v::vector[k])::real = begin v[1] end
        rows(v::vector[k])::int = begin k + 1 end
    end))
    check_own(P, (; oz_local = (4.0, :(begin w::vector[square(k)]; for i in 1:square(k); w[i] = 1.0; end; sum(w) end)),
        oz_call = (4.0, :(begin w = rep_vector(1.0, square(k)); sum(w) end)), oz_matrix = (8.0, :(begin m = rep_matrix(1.0, square(k), k); sum(m) end)),
        oz_stan = (3.0, :(begin w::vector[max(k, 3)]; for i in 1:max(k, 3); w[i] = 1.0; end; sum(w) end)),
        oz_rows = (3.0, :(begin w = rep_vector(1.0, rows(x)); sum(w) end))))
end

@testitem "slic: a package's function under a name of Stan's arrives with `using`" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(module Lib
        using ..StanBlocks
        import ..StanBlocks.stan: @deffun
        export square
        @deffun @juliacompat square(v::vector[k])::vector[k] = begin 3.0 * v end
    end))
    Core.eval(P, :(using .Lib))
    check_own(P, (; ou_square = (9.0, :(sum(square(x)))), ou_stan = (4.0, :(square(x[2])))))
end

@testitem "slic: a plate counts entries beside one's own `length`" tags=[:slic, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun length(v::vector[k])::int = begin 1 end))
    density(P) = begin
        model = Core.eval(P, :(@slic (; yv = [0.5, 1.5, 2.5]) begin m ~ normal(0.0, 1.0); @plate for v in yv; v ~ normal(m, 1.0); end end))
        BridgeStan.log_density(Base.invokelatest(instantiate, Base.invokelatest(stan_model, model)).model, [1.0]; propto=false)
    end
    @test density(P) ≈ density(fresh_module())
end

@testitem "slic: a name that two packages export stops with a message" tags=[:slic, :deffun] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(module Lib
        using ..StanBlocks
        import ..StanBlocks.stan: @deffun
        export square
        @deffun square(v::vector[k])::vector[k] = begin 3.0 * v end
    end))
    Core.eval(P, :(module Other; export square; square(v) = v; end))
    Core.eval(P, :(using .Lib, .Other))
    @test_throws r"both `.*` export `square`\. Write `using .*: square`" Core.eval(P, :(@deffun ot_call(x::vector[k])::real = begin sum(square(x)) end))
end

@testitem "slic: Julia calls one's own function for an array where Stan would not" tags=[:slic, :juliacompat] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        mean(v::vector[k])::real = begin 7.0 * v[1] end
        sd(a::real[k])::real = begin 9.0 * a[1] end
        softmax(v::simplex[k])::vector[k] = begin 7.0 * v end
        variance(n::int[k])::real = begin 5.0 * n[1] end
        oa_array(v::vector[k])::real = begin mean(to_array_1d(v)) end
        oa_vector(v::vector[k])::real = begin sd(v) end
        oa_simplex(v::vector[k])::real = begin sum(softmax(v)) end
        oa_int(v::vector[k])::real = begin variance(v) end
        oa_matrix(M::matrix[k, k])::real = begin mean(M) end
    end))
    code(value) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; K = 2, obs = 0.2) begin
        x::vector[K] ~ normal(0.0, 1.0); L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0); obs ~ normal($value, 1.0) end))))
    for (value, name) in ((:(oa_array(x)), "mean"), (:(oa_vector(x)), "sd"), (:(oa_simplex(x)), "softmax"))
        @test_throws Regex("is Stan's `$name` in Stan code, since your function `$name` doesn't take these types") code(value)
    end
    @test occursin("mean__2(", code(:(mean(x))))
    # In these, Julia calls Stan's too.
    @test occursin("return variance(v)", code(:(oa_int(x))))
    @test occursin("return mean(M)", code(:(oa_matrix(L))))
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
