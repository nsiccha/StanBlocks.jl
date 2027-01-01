"""
A local variable that starts as a value with a bound or a constrained type loses it with the next value.

`s = tau; s = m` in an `@inline` function gave `real<lower=0> s = tau; s = m;`. In a block of the
model Stan checks a bound where the block ends, so it rejected every draw with a negative `m`, without
a message: the posterior had no mass there (todo 06zdlyl). `f(s)` after `s = 2.0 * p` ran the method
for a `simplex`, and a Stan function that copied a `simplex` was no valid Stan code.
"""
@testmodule LocalBounds begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_code, stan_descriptor, stan_model
    import BridgeStan
    # The same functions in plain Julia. `tau` and `b` are positive, `p` is a simplex, `o` is ordered.
    @deffun @juliacompat begin
        @inline lb_again(tau, m) = begin s = tau; s = m; 2.0 * s end
        @inline lb_plus(tau, m) = begin s = tau; s += 3.0 * m; 2.0 * s end
        @inline lb_copies(tau, m) = begin s = tau; r = s; r = m; r + s end
        @inline lb_copy_after(tau, m) = begin s = tau; s = m; r = s; 3.0 * r end
        @inline lb_gives(tau, m) = begin s = tau; s = m; s end
        @inline lb_branch(tau, m) = begin s = tau; if m < 0.0; s = m; end; 2.0 * s end
        @inline lb_fresh_in_branch(tau, m) = begin t = 0.0; if m < 0.0; r = tau; t = r; end; t + m end
        @inline lb_loop(tau, m) = begin s = tau; for i in 1:3; s = s + m; end; 2.0 * s end
        @inline lb_loop_swap(tau, m) = begin s = tau; r = m; for i in 1:2; r = s; s = -s; end; r + 2.0 * s end
        @inline lb_while(tau, m) = begin s = tau; while s > -2.0; s = s - 1.0; end; s + m end
        @inline lb_vector(b, x) = begin s = b; s = x; s[1] + 2.0 * s[2] end
        @inline lb_dot(b, x) = begin s = b; s .= x; s[1] + 3.0 * s[2] end
        @inline lb_simplex(p, x) = begin s = p; s = 2.0 * p; s[1] + x[1] end
        @inline lb_ordered(o, x) = begin s = o; s = x; s[1] + 4.0 * s[2] end
        @inline lb_cholesky(L, x) = begin s = L; s = 2.0 * L; s[2, 1] + x[1] end
        @inline lb_tuple(b, x) = begin s = (b, b[1]); s = (x, x[1]); s[1][2] + s[2] end
        @inline lb_scale(z) = begin v -> v * z end
        @inline lb_held(tau, m) = begin s = tau; h = lb_scale(s); s = m; h(2.0) + s end
        @inline lb_held_loop(tau, m) = begin s = tau; t = 0.0; for i in 1:2; h = lb_scale(s); s = m; t += h(1.0) + s; end; t end
        @inline lb_closure(tau, m) = begin s = tau; g = z -> begin s = z; s end; g(m) + s end
        @inline lb_closure_gives(tau, m) = begin s = tau; g = z -> s; s = m; g(1.0) end
        @inline lb_argument(a, c) = begin a = c; 2.0 * a end
        @inline lb_nested(tau, m) = begin s = tau; r = lb_argument(s, m); r + s end
        @inline lb_once(tau, m) = begin s = tau; 2.0 * s + m end
        # Stan functions whose result gets its type from the values that they return.
        lb_result_branches(tau, m) = begin if m > 0.0; s = tau; else; s = m; end; s end
        lb_result_early(tau, m) = begin if m < 0.0; return m; end; tau end
        lb_result_again(tau, m) = begin s = tau; s = m; s end
        # An integer and a real give a real, wherever the integer stands.
        lb_result_integer(tau, m) = begin s = tau; if m > 1.0; s; elseif m > 0.0; 0; else; m; end end
        lb_result_integer_last(tau, m) = begin if m < 0.0; return m; end; 0 end
        lb_result_pair(tau, m) = begin r = tau; s = 0.0; (s, r) = (m, 2.0 * m); r end
        lb_result_names(tau, m) = begin r = tau; s = 0.0; t = (; s = m, r = 3.0 * m); (; s, r) = t; r end
    end
    const SCALARS = (:again, :plus, :copies, :copy_after, :gives, :branch, :fresh_in_branch, :loop, :loop_swap, :while, :held, :held_loop,
        :closure, :closure_gives, :nested, :once, :result_branches, :result_early, :result_again, :result_integer, :result_integer_last, :result_pair, :result_names)
    const ARRAYS = (vector=:b, dot=:b, simplex=:p, ordered=:o, cholesky=:L, tuple=:b)
    const NAMES = (SCALARS..., keys(ARRAYS)...)
    arguments(name) = name in SCALARS ? (:tau, :m) : (ARRAYS[name], :x)

    # Which method a variable gets follows its present value. Julia has no `simplex`, so what these
    # give is written down: 1 for each call with a vector and 100 for each with a simplex.
    @deffun begin
        @inline lb_kind(v::vector[n]) = begin sum(v) / sum(v) end
        @inline lb_kind(v::simplex[n]) = begin 100.0 * sum(v) end
        @inline lk_after(p, m) = begin s = p; s = 2.0 * p; lb_kind(s) end
        @inline lk_before(p, m) = begin s = p; a = lb_kind(s); s = 2.0 * p; a + lb_kind(s) end
        @inline lk_simplex_again(p, m) = begin s = p; s = p; lb_kind(s) end
        @inline lk_rounds(p, m) = begin s = p; t = 0.0; for i in 1:2; t += lb_kind(s); s = 2.0 * p; end; t end
        @inline lk_same_rounds(p, m) = begin s = p; t = 0.0; for i in 1:2; t += lb_kind(s); end; t end
        @inline lk_inner_rounds(p, m) = begin s = p; t = 0.0; for i in 1:2; for j in 1:2; t += lb_kind(s); end; s = 2.0 * p; end; t end
        @inline lk_while(p, m) = begin s = p; t = 0.0; i = 0; while i < 2; t += lb_kind(s); s = 2.0 * p; i += 1; end; t end
        @inline lk_else(p, m) = begin s = p; t = 0.0; if m > 5.0; s = 2.0 * p; else; t = lb_kind(s); end; t + lb_kind(s) end
        @inline lk_elseif(p, m) = begin s = p; t = 0.0; if m > 5.0; s = 2.0 * p; elseif m > 4.0; s = 3.0 * p; else; t = lb_kind(s); end; t + lb_kind(s) end
        @inline lk_only_else(p, m) = begin s = p; if m > 5.0; t = 1.0; else; s = 2.0 * p; end; lb_kind(s) end
        @inline lk_closure(p, m) = begin s = p; g = z -> lb_kind(s); s = 2.0 * p; g(1.0) end
        @inline lk_tuple(p, m) = begin s = (p, m); s = (2.0 * p, m); lb_kind(s[1]) end
        @inline lk_same_part(p, m) = begin s = (p, m); s = (p, 2.0 * m); lb_kind(s[1]) end
        # A local with a declared type can get another value, also in one entry.
        @inline lk_typed(p, m) = begin s::simplex[2] = p; s = 2.0 * p; lb_kind(s) end
        @inline lk_typed_entry(p, m) = begin s::simplex[2] = p; s[1] = 3.0; lb_kind(s) end
        # An array that is declared and then filled has its declared type until it gets another value.
        @inline lk_filled(p, m) = begin s::simplex[2]; for i in 1:2; s[i] = p[i]; end; lb_kind(s) end
        @inline lk_filled_again(p, m) = begin s::simplex[2]; for i in 1:2; s[i] = p[i]; end; s = 2.0 * s; lb_kind(s) end
        # The body is traced twice, since `z` is held, and starts with a `simplex` both times.
        @inline lk_traced_twice(p, m) = begin s = p; g = z -> begin a = lb_kind(s); s = 2.0 * p; a + lb_kind(z) end; g(s) end
    end
    const KINDS = (after=1.0, before=101.0, simplex_again=100.0, rounds=2.0, same_rounds=200.0, inner_rounds=4.0, var"while"=2.0, var"else"=101.0,
        var"elseif"=101.0, only_else=1.0, closure=1.0, tuple=1.0, same_part=100.0, typed=1.0, typed_entry=1.0, filled=100.0, filled_again=1.0, traced_twice=200.0)

    # Local variables of a Stan function have no constrained types.
    @deffun begin
        lf_once(p::simplex[n])::real = begin s = p; 2.0 * s[1] end
        lf_again(p::simplex[n])::real = begin s = p; s = 3.0 * p; s[1] end
        lf_entry(p::simplex[n])::real = begin s = p; s[1] = 5.0; s[1] end
        lf_add_entry(p::simplex[n])::real = begin s = p; s[1] += 5.0; s[1] end
        lf_loop(p::simplex[n])::real = begin s = p; for i in 1:2; s = 2.0 * s; end; s[1] end
        lf_branches(p::simplex[n])::real = begin if p[1] > 2.0; s = 2.0 * p; else; s = p; end; s[1] end
        lf_same_branches(p::simplex[n])::real = begin if p[1] > 2.0; s = p; else; s = p; end; s[1] end
        lf_sized_branches(p::simplex[n])::real = begin if p[1] > 2.0; s = 2.0 * p[1:n-1]; else; s = p[1:n-1]; end; r = 3.0 * s; r[1] end
        lf_typed(p::simplex[n])::real = begin s::simplex[n] = p; s[1] end
        lf_filled(p::simplex[n])::real = begin s::simplex[n]; for i in 1:n; s[i] = p[i]; end; lb_kind(s) end
        lf_filled_again(p::simplex[n])::real = begin s::simplex[n]; for i in 1:n; s[i] = p[i]; end; s = 2.0 * p; lb_kind(s) end
        lf_second_write(p::simplex[n])::real = begin if p[1] > 2.0; s = p; s = 2.0 * p; else; s = p; end; lb_kind(s) end
        lf_second_in_loop(p::simplex[n])::real = begin if p[1] > 2.0; s = p; for i in 1:2; s = 2.0 * s; end; else; s = p; end; lb_kind(s) end
        lf_read_in_branch(p::simplex[n])::real = begin if p[1] > 2.0; s = 2.0 * p; else; s = p; a = sum(s); end; s[1] end
        lf_matrix_branches(L::cholesky_factor_corr[n], m::real)::real = begin if m > 0.0; s = L; s = 2.0 * L; else; s = L; end; s[1, 1] end
        lf_vector_branches(p::simplex[n], o::ordered[n], m::real)::real = begin if m > 0.0; s = p; else; s = o; end; s[1] end
        lf_pair(p::simplex[n])::real = begin r = p; s = 0.0; (s, r) = (1.0, 2.0 * p); lb_kind(r) end
        lf_pair_keeps(p::simplex[n])::real = begin r = p; s = 0.0; (s, r) = (1.0, p); lb_kind(r) end
        lf_early(p, m) = begin if m < 0.0; return 2.0 * p; end; p end
        lf_same_result(p, m) = begin if m < 0.0; return p; end; p end
        lf_matrix(L::cholesky_factor_corr[n])::real = begin s = L; s[1, 2] = 7.0; s[1, 2] end
    end
    const FUNCTIONS = (once=p -> 2p, again=p -> 3p, entry=p -> 5.0, add_entry=p -> p + 5.0, loop=p -> 4p, branches=identity, same_branches=identity, sized_branches=p -> 3p, typed=identity, read_in_branch=identity,
        filled=p -> 100.0, filled_again=p -> 1.0, second_write=p -> 1.0, second_in_loop=p -> 1.0, pair=p -> 1.0, pair_keeps=p -> 100.0)

    const PRIORS = quote
        tau ~ exponential(1.0); m ~ normal(0.0, 1.0); x::vector[2] ~ normal(0.0, 1.0)
        b::vector[2] ~ exponential(1.0; lower=0.0); p::simplex[2] ~ dirichlet([1.0, 1.0]); o::ordered[2] ~ normal(0.0, 1.0)
        L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(1.0)
    end
    model_of(calls; total=eachindex(calls)) = begin
        values = [:($(Symbol(:v_, i)) = $call) for (i, call) in enumerate(calls)]
        # Without the other parameters, a likelihood wouldn't read them, and they would be no parameters.
        sum_of = foldl((a, i) -> :($a + $(Symbol(:v_, i))), total; init=:(0.0 * (tau + m + x[1] + b[1] + p[1] + o[1] + L[2, 1])))
        Core.eval(@__MODULE__, :(@slic (; y = 0.2) begin $(PRIORS.args...); $(values...); y ~ normal($sum_of, 1.0) end))
    end
    posterior(model) = Base.invokelatest(() -> instantiate(stan_model(model)))
    # Unconstrained: log(tau), m, x, log(b), p, o, L.
    point(m) = [0.3, m, -0.7, 0.4, 0.1, 0.2, 0.3, -0.1, -0.5, 0.4]
    # The values of the variables `names` at that point, as Julia has them.
    draw(p, q) = begin
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        found = BridgeStan.param_constrain(p.model, q; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        name -> found[[n == name || startswith(n, "$name.") for n in names]]
    end
    # The log density without the constants, where the values in the likelihood add up to `total`.
    density(at, total) = -only(at("tau")) - 0.5 * sum(abs2, [at("m"); at("x"); at("o")]) - sum(at("b")) - 0.5 * (0.2 - total)^2
end

@testitem "slic: a local that starts with a bound has none after its next value" tags=[:slic, :deffun, :bridgestan, :regression] setup=[LocalBounds] begin
    import BridgeStan
    B = LocalBounds
    p = B.posterior(B.model_of([Expr(:call, Symbol(:lb_, name), B.arguments(name)...) for name in B.NAMES]))
    # Stan rejected the first point, where the old bounds don't hold.
    @testset "m = $m" for m in (-1.0, 0.5, 1.5)
        q = B.point(m)
        at = B.draw(p, q)
        value(k) = k in (:tau, :m) ? only(at("$k")) : k === :L ? reshape(at("L"), 2, 2) : at("$k")
        want = [getproperty(B, Symbol(:lb_, name))(map(value, B.arguments(name))...) for name in B.NAMES]
        @testset "$name" for (i, name) in enumerate(B.NAMES)
            @test only(at("v_$i")) ≈ want[i]
        end
        @test BridgeStan.log_density(p.model, q; propto=true, jacobian=false) ≈ B.density(at, sum(want))
    end
end

@testitem "slic: a local's present value decides which method it gets" tags=[:slic, :deffun, :bridgestan, :regression] setup=[LocalBounds] begin
    import BridgeStan
    B = LocalBounds
    kinds = [:($(Symbol(:lk_, name))(p, m)) for name in keys(B.KINDS)]
    functions = [:($(Symbol(:lf_, name))(p)) for name in keys(B.FUNCTIONS)]
    others = [:(lf_matrix(L)), :(lf_matrix_branches(L, m)), :(lf_vector_branches(p, o, m))]
    p, q = B.posterior(B.model_of([kinds; functions; others])), B.point(-1.0)
    at = B.draw(p, q)
    @testset "$name" for (i, name) in enumerate(keys(B.KINDS))
        @test only(at("v_$i")) ≈ B.KINDS[name]
    end
    @testset "Stan function $name" for (i, name) in enumerate(keys(B.FUNCTIONS))
        @test only(at("v_$(length(kinds) + i)")) ≈ B.FUNCTIONS[name](first(at("p")))
    end
    last_values = [only(at("v_$(length(kinds) + length(functions) + i)")) for i in eachindex(others)]
    @test last_values ≈ [7.0, 1.0, first(at("o"))]
end

@testitem "slic: a local of a submodel, a plate and generated quantities has no bound" tags=[:slic, :deffun, :plate, :bridgestan, :regression] setup=[LocalBounds] begin
    using StanBlocks
    import BridgeStan
    B = LocalBounds
    model = Core.eval(B, quote
        const LB_INNER = @slic begin tau ~ exponential(1.0); m ~ normal(0.0, 1.0); r = lb_gives(tau, m); s = lb_plus(tau, m); return r + s end
        @slic (; y = 0.2, ys = [0.1, 0.3]) begin
            a ~ LB_INNER()
            u ~ plate(ys) do yi
                t ~ exponential(1.0); z ~ normal(0.0, 1.0)
                r = lb_again(t, z)
                yi ~ normal(r, 1.0)
                r
            end
            y ~ normal(a, 1.0)
            late = lb_gives(a_tau, a_m)
        end
    end)
    p = B.posterior(model)
    names = BridgeStan.param_names(p.model)
    unconstrained(n) = endswith(n, "tau") ? 0.3 : startswith(n, "u_t") ? 0.1 : -1.2
    at = B.draw(p, unconstrained.(names))
    tau, m, z = exp(0.3), -1.2, -1.2
    @test only(at("late")) ≈ m
    @test at("u") ≈ [2z, 2z]
    a = m + 2.0 * (tau + 3.0 * m)
    @test BridgeStan.log_density(p.model, unconstrained.(names); propto=true, jacobian=false) ≈
        -tau - 0.5 * m^2 - 2exp(0.1) - z^2 - 0.5 * (0.2 - a)^2 - 0.5 * sum(abs2, [0.1, 0.3] .- 2z)
end

@testitem "slic: a parameter and a variable of the model keep their bounds" tags=[:slic, :deffun, :stanc, :regression] setup=[LocalBounds, StanBlocksTestSetup] begin
    using StanBlocks
    B = LocalBounds
    model = Core.eval(B, :(@slic (; y = 0.2) begin
        tau ~ exponential(1.0); p::simplex[2] ~ dirichlet([1.0, 1.0]); w = tau; q = p
        v = lb_once(tau, p[1]); e = lf_early(p, tau); f = lf_same_result(p, tau); y ~ normal(v + w + q[1] + e[1] + f[1], 1.0) end))
    code = B.stan_code(model)
    for line in ("real<lower=0.0> tau;", "real<lower=0.0> w = tau;", "simplex[2] q = p;", "vector[2] e = lf_early(p, tau);", "simplex[2] f = lf_same_result(p, tau);")
        @test occursin(line, code)
    end
    @test occursin(r"\n +real s__il_\d+ = tau;", code)
    # The descriptor reports what the Stan code declares.
    outputs = Dict(string(o.name) => o for o in B.stan_descriptor(model).outputs)
    held = only(o for (n, o) in outputs if startswith(n, "s__il_"))
    @test (held.type, held.constraints) == (:real, (;))
    @test keys(outputs["w"].constraints) == (:lower,) && outputs["q"].type === :simplex
    # Stan can't write into an entry of what a model's variable is bound to, with or without a bound.
    for call in (:(begin s = b; s[1] = m; s[1] end), :(begin s = x; s[1] = m; s[1] end))
        name = gensym(:lb_entry)
        Core.eval(B, :(@deffun @inline $name(b, x, m) = $call))
        @test_throws "An `@inline` function writes into a variable of its own" Base.invokelatest(B.stan_code, B.model_of([:($name(b, x, m))]))
    end
end
