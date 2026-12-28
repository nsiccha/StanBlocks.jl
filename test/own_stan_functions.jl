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

@testitem "slic: a closure in an earlier function keeps calling Stan's" tags=[:slic, :juliacompat, :regression] setup=[OwnStanFunctions] begin
    # A default and a closure that an `@inline` body passes on are read in the caller.
    for own in (:(square(v::real)::real = begin 100.0 * v end), :(square(v::vector[k])::vector[k] = begin 100.0 * v end))
        P = fresh_module()
        Core.eval(P, :(@deffun @juliacompat begin
            ol_apply(f, v::real)::real = begin f(v) end
            ol_default(v::vector[k], g = q -> square(q))::real = begin sum(jmap(g, v)) end
            ol_keyword(v::vector[k]; g = q -> square(q))::real = begin sum(jmap(g, v)) end
            ol_mapped(v::vector[k], w = sum(jmap(q -> square(q), v)))::real = begin w end
        end))
        Core.eval(P, :(@deffun @juliacompat @inline ol_inline(v) = begin sum(jmap(q -> square(q), v)) end))
        Core.eval(P, :(@deffun @juliacompat @inline ol_block(v) = begin sum(jmap(q -> square(q), v)) + square(v[1]) - v[1] end))
        Core.eval(P, :(@deffun @inline ol_passed(v) = begin ol_apply(square, v[1]) end))
        @test_logs (:warn, r"`square` is defined after .*means Stan's") match_mode=:any Core.eval(P, :(@deffun @juliacompat $own))
        code(call) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; obs = 0.2, w = [1.0, 2.0]) begin
            a ~ normal(0.0, 1.0); m = $call; obs ~ normal(m * a, 1.0) end))))
        for f in (:ol_default, :ol_keyword, :ol_mapped, :ol_inline, :ol_block)
            # Julia works out a default that reads no argument itself.
            f in (:ol_default, :ol_keyword) || @test Core.eval(P, :($f([1.0, 2.0]))) == 5.0
            @test occursin(r"\bsquare\(", code(:($f(w)))) && !occursin("square__2", code(:($f(w))))
        end
        # What a function hands on is one's own, as in Julia, where `square` is looked up when it runs.
        own.args[1].args[1].args[2].args[2] === :real && @test occursin("square__2(", code(:(ol_passed(w))))
    end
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
            gamma = w[1]
            s6 ~ gamma(gamma, 2.0)
            yv ~ weighted(normal(m, s2[1]), w)
        end))
        problem = Base.invokelatest(instantiate, Base.invokelatest(stan_model, model))
        BridgeStan.log_density(problem.model, [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, 0.6, 0.7]; propto=false)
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
        on_one(v::vector[k])::real = begin v[1] end
        cbrt(a::real)::real = begin 100.0 * a end
        on_applied(cbrt, a::real)::real = begin
            cbrt(a) + sum(jmap(q -> cbrt(q), [a, a]))
        end
        @inline on_spliced(cbrt, a) = begin cbrt(a) + 1.0 end
        # What the caller passes counts, not the default.
        on_given(a::real, cbrt = 2.0)::real = begin cbrt(a) end
        on_named(a::real; cbrt = 2.0)::real = begin cbrt(a) end
        on_first(cbrt, a::real, b = cbrt(1.0))::real = begin cbrt(a) + b end
        on_number(sd, v::vector[k])::real = begin sd(v) * sd end
        @inline on_taken(p, a) = begin cbrt = p[1]; cbrt(a) end
        @inline on_field(p, a) = begin cbrt = p.f; cbrt(a) end
        @inline on_all(cbrt, v) = begin sum(cbrt.(v)) end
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
        on_entry = (9.0, :(begin sd = x[1]; sd(x) * sd end)),
        on_range = (18.0, :(begin sd = 2.0 * x[1:2]; sd(sd) end)),
        on_declared = (9.0, :(begin sd::real = x[1]; sd(x) * sd end)),
        on_helper = (10.0, :(begin sd = on_one(x); sd(x) + sd end)),
        on_changed = (18.0, :(begin sd = x[1]; for i in 1:2; sd += 0.0; end; sd(x) + 9.0 * sd end)),
        # A new variable of a loop's body is gone after it, and one from outside is not.
        on_round = (302.0, :(begin s = 0.0; n = 1; while n < 2; cbrt = v -> v + 101.0; s += cbrt(x[1]); n += 1; end; s + cbrt(x[2]) end)),
        on_local = (4.0, :(begin s = 0.0; for i in 1:1; h = q -> cbrt(q); cbrt = q -> q + 1.0; s += h(x[1]) + cbrt(x[1]); end; s end)),
        on_argument = (40.0, :(on_applied(q -> q + 1.0, x[2]) + on_applied(q -> 2.0 * x[1] + q, x[1]) + on_spliced(q -> q + 20.0, x[1]))),
        on_defaults = (205.0, :(on_given(x[1], q -> q + 1.5) + on_given(x[1]) + on_named(x[1]; cbrt = q -> q + 1.5) + on_named(x[1]))),
        on_signature = (5.0, :(on_first(q -> q + 1.5, x[1]))),
        on_passed = (18.0, :(on_number(2.0, x))),
        on_pair = (5.0, :(on_taken((q -> q + 1.5, 2.0), x[1]) + on_field((; f = q -> q + 1.5, b = 2.0), x[1]))),
        on_numbers = (100.0, :(on_taken((3.0, 2.0), x[1]))),
        on_dotted = (306.0, :(on_all(q -> q + 1.5, x) + on_all(3.0, x))),
        on_inner = (6.0, :(begin h = cbrt -> cbrt(x[1]); h(v -> v + 1.0) + h(v -> v + 3.0) end)),
        on_function = (8.0, :(begin square = v -> v + 1.0; square(x[1]) + 3.0 * x[2] end)),
        on_at_once = (9.0, :(sum((v -> square(v))(x))))))
end

@testitem "slic: a call of a variable means what the variable holds beside one's own function" tags=[:slic, :deffun, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat inv(a::real)::real = begin 100.0 * a end))
    define(signature, body) = Core.eval(P, :(@deffun $signature = begin $body end))
    define(:(oc_untyped(inv, v::real)::real), :(inv(v)))
    define(:(oc_closure(inv::closure, v::real)::real), :(inv(v)))
    define(:(oc_number(inv::real, v::real)::real), :(inv(v)))
    define(:(oc_result(inv, v::vector[n])::typeof(inv(v[1]))[n]), :(jmap(q -> inv(q), v)))
    code(value) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; obs = 0.2, w = [1.0, 2.0]) begin a ~ normal(0.0, 1.0); obs ~ normal($value, 1.0) end))))
    for f in (:oc_closure, :oc_untyped)
        @test occursin("(v + 1.5)", code(:($f(v -> v + 1.5, a))))
    end
    @test occursin("return inv__2(v)", code(:(oc_number(2.0, a))))
    @test occursin("inv__2(v)", code(:(oc_untyped(2.0, a))))
    @test occursin("+ 1.5)", code(:(sum(oc_result(q -> q + 1.5, w)))))
    # A variable that holds a function at one time and a number at another. Stan has none.
    for (name, value, body) in ((:oc_branch, 100.0, :(begin if k > 5; inv = v -> v + 1.0; else; inv = 2.0; end; inv(x[1]) end)),
            (:oc_rounds, 103.0, :(begin inv = 2.0; s = 0.0; for i in 1:2; s += inv(x[i]); inv = v -> v + 1.0; end; s end)))
        Core.eval(P, :(@deffun @juliacompat $name(x::vector[k])::real = $body))
        @test Base.invokelatest(getglobal(P, name), [1.0, 2.0]) == value
        @test_throws Exception code(:($name(w)))
    end
    # A name that two packages export is no problem where it is an argument.
    Core.eval(P, :(module LibA; using ..StanBlocks; import ..StanBlocks.stan: @deffun; export square; @deffun square(v::real)::real = begin 5.0 * v end; end))
    Core.eval(P, :(module LibB; using ..StanBlocks; import ..StanBlocks.stan: @deffun; export square; @deffun square(v::real)::real = begin 6.0 * v end; end))
    Core.eval(P, :(using .LibA, .LibB))
    define(:(oc_exported(square, v::real)::real), :(square(v)))
    @test occursin("(v + 1.5)", code(:(oc_exported(v -> v + 1.5, a))))
    @test_throws r"both `Lib[AB]` and `Lib[AB]` export `square`" define(:(oc_ambiguous(v::real)::real), :(square(v)))
end

@testitem "slic: a variable of a model that holds a number doesn't hide one's own function" tags=[:slic, :deffun, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun sd(v::vector[k])::real = begin 9.0 * v[1] end))
    Core.eval(P, :(@slic om_prior() = begin s ~ exponential(1.0); return s end))
    Core.eval(P, :(@slic om_component() = begin scale ~ std_normal(; lower=0.0); m = sd(v) * sd; return scale * m end))
    code(body...) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; x = [1.0, 2.0], beta = 2.0, s = 3.0, obs = 0.2) begin
        $(body...); obs ~ normal(m, 1.0) end))))
    for sd in (:(sd ~ om_prior()), :(sd = beta), :(sd = s))
        @test occursin("m = sd__2(x)", code(sd, :(m = sd(x))))
    end
    # The input depends on a parameter of the sub-model itself.
    @test occursin("sd__2(x)", code(:(sd0 = effect_scale + 1.0), :(effect ~ om_component(; v = x, sd = sd0)), :(m = effect)))
end

@testitem "slic: a call of one's own function beside a number of its name is an ordinary call" tags=[:slic, :deffun, :regression] setup=[OwnStanFunctions] begin
    # The same program with another name for the variable gives the same code.
    P = fresh_module()
    Core.eval(P, :(@deffun begin
        sd(v::vector[k])::real = begin 9.0 * v[1] end
        inv(v::real)::real = begin 100.0 * v end
        sum(f, v::vector[k])::real = begin s = 0.0; for i in 1:k; s += f(v[i]); end; s end
    end))
    Core.eval(P, :(@deffun @inline square(v) = begin if v > 0.0; return 100.0 * v; end; return -v end))
    Core.eval(P, :(@slic oq_prior() = begin s ~ exponential(1.0); return s end))
    renamed(x, name) = x === :VAR ? name : x isa Expr ? Expr(x.head, (renamed(a, name) for a in x.args)...) : x
    code(name, body) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, renamed(:(@slic (; w = [1.0, 2.0], y = [0.1, 0.2], obs = 0.2) begin
        $(body.args...); obs ~ normal(m, 1.0) end), name))))
    same(name, body) = begin
        c = code(name, body)
        @test c == replace(code(:other, body), r"(?<![a-zA-Z0-9])other(?![a-zA-Z0-9])" => string(name))
        c
    end
    # A closure doesn't read the number, so its result is data.
    c = same(:sd, :(begin VAR ~ oq_prior(); ys = jmap(q -> q / sd(w), w); ys ~ normal(0.0, VAR); m = VAR end))
    @test occursin(r"transformed data \{[^}]*ys = "s, c)
    # A plate calls it once.
    c = same(:sd, :(begin VAR ~ oq_prior(); t::vector[2] ~ normal(0.0, 1.0); @plate for i in 1:2; y[i] ~ normal(sd(t) * w[i], VAR); end; m = VAR end))
    @test occursin("_inv1 = sd__2(t)", c)
    for (name, signature, body, call) in (
            (:inv, :(or_return(VAR, v::real)::real), :(return inv(v)), :(or_return(q -> begin if q > 0.0; return q; end; return -q end, a))),
            (:square, :(or_inline(VAR, v::real)::real), :(square(v)), :(or_inline(2.0, a))),
            (:sum, :(or_do(VAR, v::vector[k])::real), :((sum(v) do q; q + 1.5 end) * VAR), :(or_do(2.0, w))))
        name === :inv || foreach(var -> Core.eval(P, renamed(:(@deffun $signature = begin $body end), var)), (name, :other))
        name === :inv && Core.eval(P, :(@deffun or_return(inv, v::real)::real = begin return inv(v) end))
        written = name === :inv ? "return (-v)" : name === :square ? "return (100.0 * v)" : "sum_"
        @test occursin(written, code(name, :(begin a ~ normal(0.0, 1.0); m = $call end)))
    end
end

@testitem "slic: one's own function as a default" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun @juliacompat begin
        square(v::real)::real = begin 3.0 * v end
        od_apply(f, v::real)::real = begin f(v) end
        od_positional(v::vector[k], link = square)::real = begin sum(jmap(link, v)) end
        od_keyword(v::vector[k]; link = square)::real = begin sum(jmap(link, v)) end
        od_passed(v::real; w = od_apply(square, v))::real = begin w end
        od_closure(v::real, link = q -> od_apply(square, q))::real = begin link(v) end
    end))
    check_own(P, (; oe_positional = (9.0, :(od_positional(x))), oe_keyword = (9.0, :(od_keyword(x))),
        oe_passed = (6.0, :(od_passed(x[2]))), oe_closure = (6.0, :(od_closure(x[2])))))
end

@testitem "slic: the Julia method calls an object that can be called" tags=[:slic, :juliacompat, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(struct Shift; by::Float64; end; (f::Shift)(v) = v + f.by))
    Core.eval(P, :(@deffun @juliacompat inv(v::real; b = 0.0)::real = begin 100.0 * v + b end))
    Core.eval(P, :(@deffun @juliacompat ob_call(inv, v::real)::real = begin inv(v) end))
    Core.eval(P, :(@deffun @juliacompat ob_dotted(inv, v::vector[k])::real = begin sum(inv.(v)) end))
    Core.eval(P, :(@deffun @juliacompat ob_keyword(inv, v::real)::real = begin inv(v; b = 2.0) end))
    call(x) = Core.eval(P, x)
    @test call(:(ob_call(Shift(1.5), 2.0))) == 3.5
    @test call(:(ob_call(Float64, 2))) === 2.0
    @test call(:(ob_call(2.0, 2.0))) == call(:(ob_call([1.0], 2.0))) == 200.0
    @test call(:(ob_dotted(Shift(1.5), [1.0, 2.0]))) == 6.0
    @test call(:(ob_dotted(2.0, [1.0, 2.0]))) == 300.0
    @test call(:(ob_keyword(2.0, 2.0))) == 202.0
    @test call(:(ob_keyword((v; b) -> v + b, 2.0))) == 4.0
end

@testitem "slic: an input of a model hides one's own function if it holds a function" tags=[:slic, :bridgestan, :regression] setup=[OwnStanFunctions] begin
    P = fresh_module()
    Core.eval(P, :(@deffun mean(v::vector[k])::real = begin 7.0 * v[1] end))
    for sub in (:(im_named(mean, v)), :(im_free(v)), :(im_closure(mean, v)), :(im_closure_free(v)))
        value = occursin("closure", string(sub)) ? :(sum(jmap(q -> q * mean(v), v))) : :(mean(v))
        Core.eval(P, :(@slic $sub = begin m = $value; return m end))
    end
    code(call) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, :(@slic (; obs = 0.2, x = [1.0, 2.0]) begin
        a ~ normal(0.0, 1.0); s ~ $call; obs ~ normal(s * a, 1.0) end))))
    for call in (:(im_named(w -> sum(w), x)), :(im_free(x; mean = w -> sum(w))), :(im_closure(w -> sum(w), x)), :(im_closure_free(x; mean = w -> sum(w))))
        @test !occursin("mean", code(call))
    end
    # A number is none, and without an input the call means one's own.
    for call in (:(im_named(2.0 * a, x)), :(im_free(x; mean = 2.0 * a)), :(im_free(x)), :(im_closure(2.0 * a, x)))
        @test occursin("mean__2(", code(call))
    end
end

@testitem "slic: names of StanBlocks' own calls and of a model before one's own function" tags=[:slic, :deffun, :regression] setup=[OwnStanFunctions] begin
    code(P, model) = string(Base.invokelatest(StanBlocks.stan.stan_code, Core.eval(P, model)))
    plate(data) = :(@slic (; yv = [0.5, 1.5], $(data...)) begin m ~ normal(0.0, 1.0); @plate for y in yv; y ~ normal(m, 1.0); end end)
    expected = code(fresh_module(), plate(()))
    # A plate asks for the length of `yv`.
    P = fresh_module()
    Core.eval(P, :(module Lib
        using ..StanBlocks
        import ..StanBlocks.stan: @deffun
        export length
        @deffun length(v::vector[k])::int = begin 1 end
    end))
    Core.eval(P, :(using .Lib))
    @test code(P, plate(())) == expected
    P = fresh_module()
    Core.eval(P, :(@deffun length(v::vector[k])::int = begin 1 end))
    @test occursin("yv", code(P, plate((:(length = 2.0),))))
    # The model was there first, so it calls Stan's.
    P = fresh_module()
    model = Core.eval(P, :(@slic (; x = [1.0, 2.0], obs = 0.2) begin sd ~ exponential(1.0); mu = sd(x); obs ~ normal(mu, sd) end))
    @test_logs (:warn, r"`sd` is defined after a model") Core.eval(P, :(@deffun sd(v::vector[k])::real = begin 9.0 * v[1] end))
    @test occursin("mu = sd(x)", string(Base.invokelatest(StanBlocks.stan.stan_code, model)))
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
        oz_declared(v::vector[k])::vector[square(k)] = begin rep_vector(1.0, square(k)) end
    end))
    check_own(P, (; oz_local = (4.0, :(begin w::vector[square(k)]; for i in 1:square(k); w[i] = 1.0; end; sum(w) end)),
        oz_call = (4.0, :(begin w = rep_vector(1.0, square(k)); sum(w) end)), oz_matrix = (8.0, :(begin m = rep_matrix(1.0, square(k), k); sum(m) end)),
        oz_stan = (3.0, :(begin w::vector[max(k, 3)]; for i in 1:max(k, 3); w[i] = 1.0; end; sum(w) end)),
        oz_result = (4.0, :(sum(oz_declared(x)))),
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
    # A name of a newer Stan belongs in the list. An older one has fewer.
    @test sort!(collect(setdiff(listed, StanBlocks._STAN_FUNCTION_NAMES, StanBlocks._STAN_RESERVED_IDENTIFIERS))) == Symbol[]
end

@testitem "slic: one's own function gets another name only where Stan has the name" tags=[:slic, :stanc, :bridgestan, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        # The arguments of StanBlocks' own `truncated_normal_lpdf`, which Stan doesn't have.
        truncated_normal_lpdf(y::real, loc::real, scale::real, lower::real, upper::real)::real = 7.0 * y
        Phi(x::vector[n])::real = 5.0 * sum(x)
        Phi(x::real, y::real)::real = 5.0 * x * y
        log1m(x::real)::real = 11.0 * x
    end
    model = @slic (; y = [1.0, 2.0], o = 0.1) begin
        b ~ normal(0, 1)
        o ~ normal(truncated_normal_lpdf(b, 0.0, 1.0, -9.0, 9.0) + log1m(b) + Phi(b * y) + Phi(b, 2.0), 1)
    end
    code = string(stan_code(model))
    @test occursin("real truncated_normal_lpdf(", code) && !occursin("truncated_normal__2", code)
    @test occursin("real log1m__2(", code) && occursin("real Phi__2(", code)
    # `7 b + 11 b + 15 b + 10 b`
    problem = instantiate(model)
    at(b) = LogDensityProblems.logdensity(problem, [b])
    density(b) = -abs2(b) / 2 - abs2(0.1 - 43b) / 2
    for b in (-0.4, 1.3)
        @test at(b) - at(0.2) ≈ density(b) - density(0.2) rtol = 1e-6
    end
    # Of one number, `Phi` is Stan's: directly, in a dotted call and handed to a function.
    stans = @slic (; y = [1.0, 2.0], o = 0.1) begin
        b ~ normal(0, 1)
        o ~ normal(Phi(b) + sum(Phi.(b * y)) + sum(jmap(Phi, y)), 1)
    end
    @test !occursin("Phi__2", string(stan_code(stans)))
    @test stanc_compiles(stans)
end

@testitem "slic: a variable has the name of one's own function that only StanBlocks has too" tags=[:slic, :stanc, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        density(x::real)::real = 100.0 * x
        beside(density::real, v::real)::real = density(v) + density
        # Julia's own names, which StanBlocks writes as Stan's `square` and `%/%`.
        abs2(v::vector[n])::real = sum(v)
        div(v::vector[n], k::int)::real = sum(v)
    end
    @test stanc_compiles(@slic (; o = 0.1) begin
        b ~ normal(0, 1)
        density = density(b)
        o ~ normal(density, 1)
    end)
    @test stanc_compiles(@slic (; o = 0.1) begin
        density ~ normal(0, 1)
        o ~ normal(density + density(2.0) + beside(density, 2.0), 1)
    end)
    # One's own `abs2` takes no number, so these are Julia's.
    @test stanc_compiles(@slic (; y = [0.1, 0.2], ks = [4, 6], o = 0.1) begin
        b ~ normal(0, 1)
        o ~ normal(b * sum(abs2.(y)) + sum(jmap(abs2, y)) + sum(div.(ks, 2)), 1)
    end)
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
