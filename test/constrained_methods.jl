"""
Verify `slic: methods that differ only in a constrained type both reach Stan`.

A `simplex` is a `vector` in the signature of a Stan function, and a Cholesky factor a
`matrix`. Two methods that differ only there became one Stan function, the one that was
called first, and the other calls ran it too, without a message (todo `0r3spv6`).
"""
@testmodule ConstrainedMethods begin
    using StanBlocks
    import BridgeStan
    import StanBlocks.stan: @deffun, stan_code, instantiate
    @deffun begin
        cm_of(v::vector[n])::real = 1.0 * v[1]
        cm_of(v::simplex[n])::real = 100.0 * v[1]
        cm_of(v::ordered[n])::real = 1000.0 * v[1]
        cm_of(v::positive_ordered[n])::real = 10000.0 * v[1]
        cm_of(M::matrix[m, n])::real = 1.0 * M[2, 1]
        cm_of(M::cholesky_factor_corr[n])::real = 100.0 * M[2, 1]
        cm_of(M::cov_matrix[n])::real = 1000.0 * M[2, 1]
        cm_keyed(v::vector[n]; k)::real = k * v[1]
        cm_keyed(v::simplex[n]; k)::real = 100.0 * k * v[1]
        # One method for both. The second one calls two methods.
        cm_same(v::vector[n])::real = 3.0 * v[2]
        cm_calls(v)::real = 1.0 + cm_of(v)
        cm_both(p, x)::real = cm_of(p) + cm_of(x)
        cm_part(t)::real = cm_of(t[1]) + t[2]
        cm_named(t::ntup)::real = cm_of(t.a)
        cm_of(M::row_stochastic_matrix[m, n])::real = 10000.0 * M[2, 1]
        cm_of(M::column_stochastic_matrix[m, n])::real = 100000.0 * M[2, 1]
        cm_of(v::vector[m, n])::real = 1.0 * v[2][1]
        cm_of(v::simplex[m, n])::real = 100.0 * v[2][1]
        cm_pick_entry(ps::simplex[m, n], i::int)::real = cm_of(ps[i])
        cm_entries_sum(ps::simplex[m, n])::real = sum([cm_of(q) for q in ps])
        cm_entries_loop(ps::simplex[m, n])::real = begin
            s = 0.0
            for q in ps
                s += cm_of(q)
            end
            s
        end
        cm_of(k::int)::real = 1.0 * k
        cm_of(b::bool)::real = 100.0
        cm_of(a::real)::real = 1.0 * a
        cm_of(a::circular)::real = 100.0 * a
        # One's own method of a function that Stan has for a vector. Later tests see it too, so it is
        # one that no other test calls with a `simplex`.
        Base.prod(v::simplex[n])::real = 7.0 * v[1]
        cm_prod(v)::real = prod(v)
        # Each trace numbers the array of the comprehension anew.
        cm_comprehension(v::vector[n])::real = sum([2.0 * v[i] for i in 1:n])
        cm_apply(f, v)::real = f(v)
        cm_slice(y::real[n], start::int, stop::int, v::vector[k])::real = normal_lpdf(to_vector(y), v[1], 1.0)
        cm_slice(y::real[n], start::int, stop::int, v::simplex[k])::real = normal_lpdf(to_vector(y), 100.0 * v[1], 1.0)
        cm_parallel(y::vector[n], v)::real = reduce_sum(cm_slice, to_array_1d(y), 1, v)
        cm_ode(t::real, u::vector[n], v::vector[n])::vector[n] = 1.0 * v
        cm_ode(t::real, u::vector[n], v::simplex[n])::vector[n] = 100.0 * v
        cm_solved(v)::real = ode_rk45(cm_ode, rep_vector(0.0, 3), 0.0, to_array_1d([1.0]), v)[1][1]
        cm_solve_a(f, u::vector[n])::real = ode_rk45(f, u, 0.0, to_array_1d([1.0]))[1][1]
        cm_solve_b(f, u::vector[n])::real = 2.0 * ode_rk45(f, u, 0.0, to_array_1d([1.0]))[1][2]
        @lhs @lpxf cm_family_lpdf(y::real, v::vector[n])::real = normal_lpdf(y, v[1], 1.0)
        cm_family_lpdf(y::real, v::simplex[n])::real = normal_lpdf(y, 100.0 * v[1], 1.0)
        cm_family_lpdfs(y::real, v)::real = cm_family_lpdf(y, v)
        cm_family_rng(v)::real = normal_rng(v[1], 1.0)
        # A function with the name of the family.
        cm_family(v::simplex[n])::real = 3.0 * v[1]
        # With one more argument, a call of the family has the types of the density of another one.
        @lhs @lpxf cm_longer_lpdf(y::real, v::vector[n])::real = normal_lpdf(y, v[1], 1.0)
        cm_longer_lpdf(y::real, v::simplex[n])::real = normal_lpdf(y, 100.0 * v[1], 1.0)
        cm_longer_lpdf(y::real, s::real, v::vector[n])::real = normal_lpdf(y, v[1], exp(s))
        cm_longer_lpdf(y::real, s::real, v::simplex[n])::real = normal_lpdf(y, 100.0 * v[1], exp(s))
        cm_longer_lpdfs(y::real, v)::real = cm_longer_lpdf(y, v)
        cm_longer_lpdfs(y::real, s::real, v)::real = cm_longer_lpdf(y, s, v)
        cm_longer_rng(v)::real = normal_rng(v[1], 1.0)
        cm_longer_rng(s::real, v)::real = normal_rng(v[1], 1.0)
        # A `vector` beside a `vector` would fit the first two equally well. No program here has that call.
        cm_either(a::vector[n], b)::real = 1.0 * a[1]
        cm_either(a, b::vector[n])::real = 2.0 * b[1]
        cm_either(a::simplex[n], b::vector[n])::real = 3.0 * a[1]
        # Something that Stan code gets from elsewhere, with one's own method beside it.
        cm_foreign(v::vector[n])::real
        cm_foreign(M::matrix[m, n])::real
        cm_foreign(a::real)::real
        cm_foreign(v::simplex[n])::real = 3.0 * v[1]
        cm_foreign(a::circular)::real = 3.0 * a
        # Names of functions that look like those of the compiler's locals.
        cm_low__lc_1(v)::real = 1.0 * v[1]
        cm_low__lc_2(v)::real = 2.0 * v[1]
        cm_picks(v::vector[n])::real = cm_low__lc_1(v)
        cm_picks(v::simplex[n])::real = cm_low__lc_2(v)
        cm_low__lc_3(t::real, u::vector[n])::vector[n] = 1.0 * u
        cm_low__lc_4(t::real, u::vector[n])::vector[n] = 2.0 * u
        cm_hands_on(v::vector[n])::real = ode_rk45(cm_low__lc_3, v, 0.0, to_array_1d([1.0]))[1][1]
        cm_hands_on(v::simplex[n])::real = ode_rk45(cm_low__lc_4, v, 0.0, to_array_1d([1.0]))[1][1]
        cm_mix(u::vector[n], w::vector[n], a::real, b::real, c::real)::vector[n] = a * b * c * u + w
        # Torsten's right-hand side.
        cm_rhs(t::real, u::vector[n], theta::real[k], x_r::real[m], x_i::int[l])::vector[n] = -theta[1] * u
        cm_rhs(t::real, u::simplex[n], theta::real[k], x_r::real[m], x_i::int[l])::vector[n] = -100.0 * theta[1] * u
    end
    # Each has one local that the compiler numbers.
    for i in 1:8
        @eval @deffun $(Symbol(:cm_sum_, i))(v::vector[n])::real = sum([$(1.0 * i) * v[j] for j in 1:n])
    end
    family(type, factor) = StanBlocks.stan.ValueFamily(:cm_value, :lpdf,
        :(cm_value_lpdf(y::real, v::$type[n])::real = normal_lpdf(y, $factor * v[1], 1.0)),
        :(cm_value_lpdfs(y::real, v::$type[n])::real = normal_lpdf(y, $factor * v[1], 1.0)),
        :(cm_value_rng(v::$type[n])::real = normal_rng($factor * v[1], 1.0)), @__MODULE__)
    const on_vector, on_simplex, same_on_simplex = family(:vector, 1.0), family(:simplex, 100.0), family(:simplex, 1.0)
    # Two arguments, and a body that reads the size `n`, calls `cm_scale` of its module, or has a local `cm_low`.
    module Other
        using StanBlocks
        StanBlocks.stan.@deffun cm_scale(v)::real = 100.0 * v[1]
        StanBlocks.stan.@deffun cm_low(v)::real = 100.0 * v[1]
        # With another docstring, and with a name that Stan has a function of for a number.
        StanBlocks.stan.@deffun begin
            "Another text."
            cm_twin(v)::real = 3.0 * v[1]
            square(v::vector[n])::real = 4.0 * v[1]
        end
        StanBlocks.stan.@deffun @inline cm_spliced(v) = 100.0 * v[1]
    end
    @deffun begin
        cm_scale(v)::real = 1.0 * v[1]
        cm_twin(v)::real = 3.0 * v[1]
        square(v::vector[n])::real = 4.0 * v[1]
        # `1` and `1.0` pick different methods.
        cm_picked(k::int)::real = 1.0 * k
        cm_picked(a::real)::real = 100.0 * a
        @inline cm_spliced(v) = 1.0 * v[1]
    end
    Core.eval(Other, :(const cm_apply = $cm_apply))
    sized(formals, body; draw=formals, returns=:(::real), mod=@__MODULE__, more...) = StanBlocks.stan.ValueFamily(:cm_sized, :lpdf,
        Meta.parse("cm_sized_lpdf(y::real, $formals)$returns = $body"), Meta.parse("cm_sized_lpdfs(y::real, $formals)::real = cm_sized_lpdf(y, v, w)"),
        Meta.parse("cm_sized_rng($draw)::real = normal_rng(0.0, 1.0)"), mod; more...)
    lengths(formals="v::vector[n], w::vector[m]"; more...) = sized(formals, "normal_lpdf(y, 1.0 * n, 1.0)"; more...)
    calling(body, mod=@__MODULE__; more...) = sized("v::vector[n], w::vector[m]", body; mod, more...)
    companion(factor) = calling("normal_lpdf(y, cm_sized_lcdf(y, v, w), 1.0)"; lcdf=Meta.parse("cm_sized_lcdf(y::real, v, w)::real = $factor * v[1]"))
    # The same text for vectors, which calls an overload for numbers.
    entries(factor) = StanBlocks.stan.ValueFamily(:cm_entries, :lpdf,
        [Meta.parse("cm_entries_lpdf(y::real, v::real)::real = normal_lpdf(y, $factor * v, 1.0)"),
         Meta.parse("cm_entries_lpdf(y::vector[n], v::vector[n])::real = cm_entries_lpdf(y[1], v[1])")],
        :(cm_entries_lpdfs(y::vector[n], v::vector[n])::real = 0.0), :(cm_entries_rng(vector[n], v::vector[n])::vector[n] = 1.0 * v), @__MODULE__)
    solved = "normal_lpdf(y, ode_rk45((t, u) -> 2.0 * u, v, 0.0, to_array_1d([1.0]))[1][1], 1.0)"
    # A function that calls another one with its own label and types.
    const cm_inner = StanBlocks.stan.ValueUDF(:cm_nested, :(cm_nested(v::vector[n])::real = 1.0 * v[1]), @__MODULE__)
    const cm_outer = StanBlocks.stan.ValueUDF(:cm_nested, :(cm_nested(v::vector[n])::real = 2.0 * cm_inner(v)), @__MODULE__)
    # Two calls that hand on one closure, of which the second one is another function in `Other`.
    handing(mod) = StanBlocks.stan.ValueUDF(:cm_handing, :(cm_handing(f, v::vector[n])::real = cm_apply(f, v) + cm_apply(u -> cm_spliced(u), v)), mod)
    const cm_first, cm_second = handing(@__MODULE__), handing(@__MODULE__)
    Core.eval(Other, :(const cm_first = $cm_first; const cm_second = $(handing(Other))))
    handed = "begin; f = u -> 2.0 * u[1]; normal_lpdf(y, cm_first(f, v) + cm_second(f, v), 1.0); end"
    # Each calls two functions with one label that do the same, of which one has a method more.
    const nested = Any[(:(1.0 * v[1]), :(1.0 * v[1]))]
    for depth in 1:12
        name = Symbol(:cm_depth_, depth)
        def = :($name(v::vector[n])::real = $(nested[end][1]) + $(nested[end][2]))
        one, other = StanBlocks.stan.ValueUDF(name, def, @__MODULE__), StanBlocks.stan.ValueUDF(name, [def, :($name(k::int)::real = 0.0)], @__MODULE__)
        push!(nested, (:($one(v)), :($other(v))))
    end
    const cm_deep, cm_deep_too = (call.args[1] for call in nested[end])
    # One label and two lower bounds.
    from(lower) = StanBlocks.stan.ValueFamily(:cm_from, :lpdf, :(cm_from_lpdf(y::real, v::vector[n])::real = normal_lpdf(y, v[1], 1.0)),
        :(cm_from_lpdfs(y::real, v)::real = cm_from_lpdf(y, v)), :(cm_from_rng(v)::real = normal_rng(v[1], 1.0)), @__MODULE__; support=(; lower),
        lcdf=:(cm_from_lcdf(y::real, v)::real = normal_lcdf(y, v[1], 1.0)), lccdf=:(cm_from_lccdf(y::real, v)::real = normal_lccdf(y, v[1], 1.0)))
    const cm_from_zero, cm_from_half = from(0.0), from(0.5)
    const values = (; of_first=lengths(), of_second=lengths("v::vector[m], w::vector[n]"), same_length=lengths("v::vector[n], w::vector[n]"),
        other_names=lengths("v::vector[n], w::vector[k]"; draw="a::vector[i], b::vector[j]"), inferred=lengths(; returns=""),
        other_size=calling("normal_lpdf(y, v[1], 1.0)"), renamed_size=sized("v::vector[a], w::vector[b]", "normal_lpdf(y, v[1], 1.0)"),
        scaled=calling("normal_lpdf(y, cm_scale(v), 1.0)"), scaled_elsewhere=calling("normal_lpdf(y, cm_scale(v), 1.0)", Other),
        with_local=calling("begin; cm_low = v[1]; normal_lpdf(y, cm_low, 1.0); end"), local_elsewhere=calling("begin; cm_low = v[1]; normal_lpdf(y, cm_low, 1.0); end", Other),
        in_closure=calling("normal_lpdf(y, cm_apply(u -> cm_spliced(u), v), 1.0)"), in_closure_elsewhere=calling("normal_lpdf(y, cm_apply(u -> cm_spliced(u), v), 1.0)", Other),
        helper=calling("normal_lpdf(y, cm_twin(v), 1.0)"), helper_elsewhere=calling("normal_lpdf(y, cm_twin(v), 1.0)", Other),
        squared=calling("normal_lpdf(y, square(v), 1.0)"), squared_elsewhere=calling("normal_lpdf(y, square(v), 1.0)", Other),
        minus_both=calling("normal_lpdf(y, -(v[1] - v[2]), 1.0)"), minus_first=calling("normal_lpdf(y, -v[1] - v[2], 1.0)"),
        last_in_loop=calling("begin; s = 0.0; for i in 1:n; s += v[i]; s *= 2.0; end; normal_lpdf(y, s, 1.0); end"),
        last_after_loop=calling("begin; s = 0.0; for i in 1:n; s += v[i]; end; s *= 2.0; normal_lpdf(y, s, 1.0); end"),
        whole_literal=calling("normal_lpdf(y, cm_picked(1), 1.0)"), real_literal=calling("normal_lpdf(y, cm_picked(1.0), 1.0)"),
        handed=calling(handed), handed_elsewhere=calling(handed, Other),
        solver=calling(solved), solver_elsewhere=calling(solved, Other),
        solver_companion=calling(solved; lcdf=Meta.parse("cm_sized_lcdf(y::real, v, w)::real = 0.0")),
        companion=companion(1.0), other_companion=companion(100.0), entry=entries(1.0), other_entry=entries(100.0), same_entry=entries(1.0))
    for (name, value) in pairs(values)
        @eval const $(Symbol(:cm_, name)) = $value
    end
    const data = (; y=0.2, x=[0.5, 1.5, 2.5], N=[3.0 0.1; 0.2 4.0])
    model(value) = StanBlocks.stan.SlicModel(:(begin
        p::simplex[3] ~ dirichlet([1.0, 1.0, 1.0])
        o::ordered[3] ~ normal(0.0, 1.0)
        q::positive_ordered[3] ~ normal(0.0, 1.0)
        L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(2.0)
        S::cov_matrix[2] ~ inv_wishart(4.0, [[1.0, 0.0]', [0.0, 1.0]'])
        z = $value
        y ~ normal(sum(z), 1.0)
    end), Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    # A model of `p` and of the statements alone.
    program(stmts...; more...) = StanBlocks.stan.SlicModel(Expr(:block, :(p::simplex[3] ~ dirichlet([1.0, 1.0, 1.0])), stmts...),
        Dict{Symbol,Any}(pairs((; data..., more...))), @__MODULE__)
    # The variables of a compiled model at one point, by name.
    values_at(m) = begin
        p = instantiate(m).model
        θ = collect(range(-0.6, 0.7; length=BridgeStan.param_unc_num(p)))
        names = BridgeStan.param_names(p; include_tp=true, include_gq=true)
        vals = BridgeStan.param_constrain(p, θ; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p, 1))
        name -> vals[(names .== string(name)) .| startswith.(names, string(name, "."))]
    end
    # The definitions of one's own functions in the Stan code.
    defined(m, stem) = sort!(unique(String(first(x.captures)) for x in eachmatch(Regex("^\\w+ (\\w*$(stem)\\w*)\\(", "m"), stan_code(m))))
end

@testitem "slic: methods that differ only in a constrained type both reach Stan" tags=[:slic, :descriptor, :regression, :bridgestan] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: data, model, values_at
    import StanBlocks.stan: stan_code
    (; x, N) = data
    # Each entry of `z` in one compiled model, at a point where all values differ.
    calls = [
        :(cm_of(p)) => v -> 100 * v.p[1], :(cm_of(x)) => v -> x[1], :(cm_of(o)) => v -> 1000 * v.o[1],
        :(cm_of(q)) => v -> 10000 * v.q[1], :(cm_of(L)) => v -> 100 * v.L[2, 1], :(cm_of(N)) => v -> N[2, 1],
        :(cm_of(S)) => v -> 1000 * v.S[2, 1], :(cm_of(2.0 * p)) => v -> 2 * v.p[1],
        :(cm_keyed(p; k=2.0)) => v -> 200 * v.p[1], :(cm_keyed(x; k=2.0)) => v -> 2 * x[1],
        :(cm_calls(p)) => v -> 1 + 100 * v.p[1], :(cm_calls(x)) => v -> 1 + x[1],
        :(cm_both(p, x)) => v -> 100 * v.p[1] + x[1], :(cm_both(x, p)) => v -> x[1] + 100 * v.p[1],
        :(cm_part((p, 1.0))) => v -> 100 * v.p[1] + 1, :(cm_part((x, 1.0))) => v -> x[1] + 1,
        :(cm_named((; a=p, b=1.0))) => v -> 100 * v.p[1], :(cm_named((; a=x, b=1.0))) => v -> x[1],
        :(cm_same(p)) => v -> 3 * v.p[2], :(cm_same(x)) => v -> 3 * x[2],
    ]
    for order in (calls, reverse(calls))
        m = model(Expr(:vect, first.(order)...))
        part = values_at(m)
        at = (; p=part(:p), o=part(:o), q=part(:q), L=reshape(part(:L), 2, 2), S=reshape(part(:S), 2, 2))
        for ((call, julia), got) in zip(order, part(:z))
            @testset "$call" begin
                @test got ≈ julia(at) rtol = 1e-6
            end
        end
        @test allunique(d.signature for d in stan_descriptor(m).definitions)
        @test all(d -> occursin(d.source, stan_code(m)), stan_descriptor(m).definitions)
    end
end

@testitem "slic: a whole array entry keeps its constraint for method selection" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: program, values_at
    m = program(
        :(ps::simplex[2, 3] ~ dirichlet([1.0, 1.0, 1.0])),
        :(ss::simplex[2, 2, 3] ~ flat()),
        :(os::ordered[2, 3] ~ flat()), :(pos::positive_ordered[2, 3] ~ flat()),
        :(covs::cov_matrix[2, 3] ~ flat()),
        :(rs ~ plate(idx) do i
            r::row_stochastic_matrix[3, 2] ~ flat()
            r
        end),
        :(qs ~ plate(idx) do i
            ps[i]
        end),
        :(z = [cm_of(ps[1]), cm_of(ps[1][1:2]), cm_of(ps[1, 1:2]), cm_of(ps[idx][1]),
               cm_of(ss[2][1]), cm_of(ss[2, 1]), cm_pick_entry(ps, 2), cm_entries_sum(ps),
               cm_entries_loop(ps), sum(cm_of.(ps)), cm_of(qs[1]), cm_of(os[1]), cm_of(pos[2]),
               cm_of(covs[2]), cm_of(rs[1]), cm_of(p)]),
        :(y ~ normal(sum(z), 1.0)); idx=[2, 1])
    part = values_at(m)
    ps = reshape(part(:ps), 2, 3)
    nested = reshape(part(:ss), 2, 2, 3)[2, 1, 1]
    total = 100 * sum(ps[:, 1])
    # Slicing a simplex can change its sum. Only whole entries still count as simplexes.
    @test part(:z) ≈ [100 * ps[1, 1], ps[1, 1], ps[1, 1], 100 * ps[2, 1],
                      100 * nested, 100 * nested, 100 * ps[2, 1], total, total, total, 100 * ps[2, 1],
                      1000 * part(:os)[1], 10000 * part(:pos)[2],
                      1000 * reshape(part(:covs), 2, 3, 3)[2, 2, 1],
                      10000 * reshape(part(:rs), 2, 3, 2)[1, 2, 1], 100 * part(:p)[1]]
end

@testitem "slic: a method that takes a constrained type and a plain one is one Stan function" tags=[:slic, :regression] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: model, program, defined
    import StanBlocks.stan: stan_code
    # As before, a function gets a second name only if a program needs both methods.
    for (value, stem, want) in (
        (:(cm_same(p) + cm_same(x)), "cm_same", ["cm_same"]), (:(cm_same(x) + cm_same(o) + cm_same(p)), "cm_same", ["cm_same"]),
        (:(cm_of(p)), "cm_of", ["cm_of"]), (:(cm_of(x)), "cm_of", ["cm_of"]),
        (:(cm_calls(p)), "cm_", ["cm_calls", "cm_of"]),
        (:(cm_of(p) + cm_of(x)), "cm_of", ["cm_of", "cm_of__2"]),
        (:(cm_calls(p) + cm_calls(x)), "cm_", ["cm_calls", "cm_calls__2", "cm_of", "cm_of__2"]),
        (:(cm_comprehension(p) + cm_comprehension(x)), "cm_", ["cm_comprehension"]),
        # Stan has its own `prod` of a vector, also where the program doesn't call it.
        (:(prod(p)), "prod", ["prod__2"]), (:(prod(x)), "prod", String[]), (:(prod(o)), "prod", String[]),
        (:(cm_foreign(p) + cm_foreign(x)), "cm_foreign", ["cm_foreign__2"]), (:(cm_foreign(o) + cm_foreign(p)), "cm_foreign", ["cm_foreign__2"]),
        (:(cm_either(p, x)), "cm_either", ["cm_either"]),
        (:(cm_picks(p) + cm_picks(x)), "cm_picks", ["cm_picks", "cm_picks__2"]),
        (:(cm_hands_on(p) + cm_hands_on(x)), "cm_hands_on", ["cm_hands_on", "cm_hands_on__2"]),
        (:(cm_family(p)), "cm_family", ["cm_family"]),
    )
        @test defined(model(value), stem) == want
    end
    # What has no definition is Stan's own, whatever its types are.
    for foreign in ("cm_foreign(L)", "cm_foreign(o)", "cm_foreign(N)", "cm_foreign((y > 0))", "cm_foreign(y)"), own in ("cm_foreign__2(p)", "cm_foreign__2(ph)")
        code = replace(stan_code(program(:(o::ordered[3] ~ normal(0.0, 1.0)), :(L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(2.0)),
            :(ph::circular ~ von_mises(0.0, 1.0)), :(y ~ normal($(Meta.parse(replace(own, "__2" => ""))) + $(Meta.parse(foreign)), 1.0)))), r"\s+" => " ")
        @test occursin("normal(($own + $foreign), 1.0)", code)
    end
    # The numbers of the compiler's locals have one digit or two, so a long line can break in one of
    # two equal definitions only.
    before = [:($(Symbol(:cm_sum_, i))(x)) for i in 1:8]
    for digits in 9:15, sums in 7:8
        long = parse(Float64, "1." * "1"^digits)
        m = program(:(f = (t, u) -> cm_mix(u, to_vector([y for i in 1:3]), $long, 1.111111111111111, 1.111111111111111)),
            :(y ~ normal(sum($(Expr(:vect, before[1:sums]..., :(cm_solve_a(f, p)), :(cm_solve_b(f, p))))), 1.0)))
        @test count(name -> startswith(name, "closure_"), defined(m, "closure")) == 1
    end
end

@testitem "slic: arrays, stochastic matrices, `bool` and `circular` pick their own methods in Stan" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: data, program, values_at
    (; x, N) = data
    calls = [
        :(cm_of(R)) => v -> 10000 * v.R[2, 1], :(cm_of(C)) => v -> 100000 * v.C[2, 1], :(cm_of(N)) => v -> N[2, 1],
        :(cm_of(ps)) => v -> 100 * v.ps[2, 1], :(cm_of(xs)) => v -> v.xs[2, 1],
        :(cm_of(k > 1)) => v -> 100, :(cm_of(k)) => v -> 2, :(cm_of(ph)) => v -> 100 * only(v.ph), :(cm_of(y)) => v -> data.y,
        :(prod(p)) => v -> 7 * v.p[1], :(prod(x)) => v -> prod(x), :(cm_prod(p)) => v -> 7 * v.p[1], :(cm_prod(x)) => v -> prod(x),
        # An `ordered` is a vector for Stan's `prod`, and no `simplex`.
        :(prod(o)) => v -> prod(v.o), :(cm_prod(o)) => v -> prod(v.o),
        :(cm_either(p, x)) => v -> 3 * v.p[1], :(cm_picks(p)) => v -> 2 * v.p[1], :(cm_picks(x)) => v -> x[1],
        :(cm_hands_on(p)) => v -> v.p[1] * exp(2), :(cm_hands_on(x)) => v -> x[1] * exp(1),
        :(cm_comprehension(p)) => v -> 2, :(cm_comprehension(x)) => v -> 2 * sum(x),
        :(cm_apply(cm_of, p)) => v -> 100 * v.p[1], :(cm_apply(cm_of, x)) => v -> x[1],
        :(cm_parallel(x, p) - cm_parallel(x, x)) => v -> -0.5 * sum((x .- 100 * v.p[1]) .^ 2 .- (x .- x[1]) .^ 2),
        :(cm_solved(p)) => v -> 100 * v.p[1], :(cm_solved(x)) => v -> x[1],
        # `f` captures `y` and is handed on by two functions, with a comprehension in it.
        :(cm_solve_a(f, p)) => v -> v.p[1] + data.y, :(cm_solve_b(f, x)) => v -> 2 * (x[2] + data.y), :(cm_solve_a(f, x)) => v -> x[1] + data.y,
    ]
    for order in (calls, reverse(calls))
        part = values_at(program(:(R::row_stochastic_matrix[2, 2] ~ flat()), :(C::column_stochastic_matrix[2, 2] ~ flat()),
            :(ps::simplex[2, 3] ~ dirichlet([1.0, 1.0, 1.0])), :(ph::circular ~ von_mises(0.0, 1.0)), :(xs::vector[2, 3] ~ flat()), :(o::ordered[3] ~ normal(0.0, 1.0)),
            :(f = (t, u) -> to_vector([y for i in 1:3])), :(z = $(Expr(:vect, first.(order)...))), :(y ~ normal(sum(z), 1.0)); k=2))
        at = (; p=part(:p), o=part(:o), ph=part(:ph), R=reshape(part(:R), 2, 2), C=reshape(part(:C), 2, 2), ps=reshape(part(:ps), 2, 3), xs=reshape(part(:xs), 2, 3))
        for ((call, julia), got) in zip(order, part(:z))
            @testset "$call" begin
                @test got ≈ julia(at) rtol = 1e-5
            end
        end
    end
end

@testitem "slic: families pick the method for a constrained type" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: data, program, values_at
    import StanBlocks.stan: stan_code
    lpdf(y, mu) = -0.5 * (y - mu)^2 - 0.5 * log(2pi)
    y, x = data.y, data.x
    for stmts in ((:(y ~ cm_family(p)), :(y2 ~ cm_family(x))), (:(y2 ~ cm_family(x)), :(y ~ cm_family(p))))
        part = values_at(program(stmts...; y2=0.4))
        @test only(part(:y_likelihood)) ≈ lpdf(y, 100 * part(:p)[1])
        @test only(part(:y2_likelihood)) ≈ lpdf(0.4, x[1])
    end
    # The third statement calls the family with the types that the density of the first one has.
    for stmts in ((:(y ~ cm_longer(p)), :(y2 ~ cm_longer(x)), :(y3 ~ cm_longer(s, p))), (:(y3 ~ cm_longer(s, p)), :(y2 ~ cm_longer(x)), :(y ~ cm_longer(p))),
            (:(y2 ~ cm_longer(x)), :(y3 ~ cm_longer(s, p)), :(y ~ cm_longer(p))))
        part = values_at(program(:(s ~ normal(0.0, 1.0)), stmts...; y2=0.4, y3=0.6))
        sd = exp(only(part(:s)))
        @test only(part(:y_likelihood)) ≈ lpdf(y, 100 * part(:p)[1])
        @test only(part(:y2_likelihood)) ≈ lpdf(0.4, x[1])
        @test only(part(:y3_likelihood)) ≈ lpdf(0.6 / sd, 100 * part(:p)[1] / sd) - log(sd)
        code = stan_code(program(:(s ~ normal(0.0, 1.0)), stmts...; y2=0.4, y3=0.6))
        name(rx) = only(match(rx, code).captures)
        @test name(r"y ~ (\w+)\(p\)") != name(r"y2 ~ (\w+)\(x\)")
        @test name(r"y ~ (\w+)\(p\)") == name(r"y3 ~ (\w+)\(s, p\)")
    end
    # Two families with one label can't share a program unless they do the same, whatever types they are written for.
    value(first, second, more...) = stan_code(program(:(y ~ $first(p)), :(y2 ~ $second(p)), more...; y2=0.4, y3=0.6))
    @test_throws "two different bodies share" value(:on_vector, :on_simplex)
    @test_throws "two different bodies share" value(:on_simplex, :on_vector)
    @test occursin("y2 ~ cm_value(p)", value(:on_vector, :same_on_simplex))
    @test_throws "two different bodies share" stan_code(program(:(y ~ weighted(on_vector, 2.0, p)),
        :(y2 ~ weighted(on_simplex, 2.0, p)), :(y3 ~ weighted(on_vector, 2.0, x)); y2=0.4, y3=0.6))
    # One text, but the size `n` belongs to another argument, or it calls something else.
    pair(first, second) = stan_code(program(:(y ~ $(Symbol(:cm_, first))(x, ys)), :(y2 ~ $(Symbol(:cm_, second))(x, ys)); y2=0.4, ys=[0.1, 0.2]))
    entries(first, second) = stan_code(program(:(xs ~ $(Symbol(:cm_, first))(x)), :(x2 ~ $(Symbol(:cm_, second))(x)); xs=x, x2=x))
    for (first, second) in ((:of_first, :of_second), (:of_first, :same_length), (:scaled, :scaled_elsewhere), (:companion, :other_companion), (:in_closure, :in_closure_elsewhere),
            (:minus_both, :minus_first), (:last_in_loop, :last_after_loop), (:whole_literal, :real_literal), (:handed, :handed_elsewhere))
        @test_throws "two different bodies share" pair(first, second)
        @test_throws "two different bodies share" pair(second, first)
    end
    @test_throws "two different bodies share" entries(:entry, :other_entry)
    @test_throws "two different bodies share" stan_code(program(:(y ~ weighted(cm_of_first, 2.0, x, ys)), :(y2 ~ weighted(cm_of_second, 2.0, x, ys)); y2=0.4, ys=[0.1, 0.2]))
    # Families that do the same share their functions, although they were built one by one, in two modules or with other names.
    @test occursin("x2 ~ cm_entries(x)", entries(:entry, :same_entry))
    for (first, second) in ((:of_first, :other_names), (:of_first, :inferred), (:other_size, :renamed_size), (:with_local, :local_elsewhere),
            (:helper, :helper_elsewhere), (:squared, :squared_elsewhere), (:solver, :solver_elsewhere), (:solver, :solver_companion))
        @test occursin("y2 ~ cm_sized(x, ys)", pair(first, second))
        @test occursin("y2 ~ cm_sized(x, ys)", pair(second, first))
    end
    # Each pair of functions is compared once, or this would take 3^12 comparisons.
    @test count("cm_depth_1(", stan_code(program(:(y ~ normal(cm_deep(x) + cm_deep_too(x), 1.0))))) >= 3
    @test_throws "two value families with the label `cm_from`" stan_code(program(:(y ~ cm_from_zero(x; upper=3.0)), :(y2 ~ cm_from_half(x; upper=3.0)); y2=0.4))
    # One that calls another one with its own label and types can't be written, and says so.
    @test occursin("cm_nested(x)", stan_code(program(:(y ~ normal(cm_inner(x), 1.0)))))
    @test_throws "two different bodies share" stan_code(program(:(y ~ normal(cm_outer(x), 1.0))))
end

@testitem "slic: Torsten gets the right-hand side for the types that it calls it with" tags=[:slic, :regression] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: program
    import StanBlocks.stan: stan_code
    zeros4 = [0.0, 0.0, 0.0, 0.0]
    solved(evid) = :(sum(pmx_solve_rk45(cm_rhs, 3, to_array_1d(time), to_array_1d(amt), to_array_1d(none), to_array_1d(none), $evid, cmt, no, no, to_array_1d(x))[1, :]))
    direct = :(sum(cm_rhs(0.0, p, to_array_1d(x), to_array_1d(x), cmt)))
    for evid in (:evid, :(evid .== 1)), (sum_of, name) in ((:($(solved(evid)) + $direct), "cm_rhs"), (:($direct + $(solved(evid))), "cm_rhs__2"))
        code = stan_code(program(:(y ~ normal($sum_of, 1.0)); time=[0.0, 0.5, 1.0, 2.0], amt=[100.0, 0.0, 0.0, 0.0],
            none=zeros4, evid=[1, 0, 0, 0], cmt=[1, 2, 2, 2], no=[0, 0, 0, 0]))
        @test occursin(Regex("pmx_solve_rk45\\(\\s*$name,"), code)
        @test count("cm_rhs(", code) + count("cm_rhs__2(", code) >= 3
    end
end
