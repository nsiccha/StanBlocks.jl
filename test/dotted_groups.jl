"""
A dotted call calls its function once with each group of a ragged value, as in
Julia: `f.(rv)` is `[f(g) for g in rv]`. A ragged value has no dimensions of its
own in Stan and counted as a scalar, so the dot was dropped: `sum.(rv)` became
`sum(rv)`, which adds the groups to each other. With as many groups as entries in
each, that gave a wrong density without a message. `mean.(rv)`, `length.(rv)` and
closures did the same, and most other functions were refused (snag
`dotted-sum-of-a-1ac0b7bd`).
"""
@testmodule DottedGroups begin
    using StanBlocks
    import BridgeStan
    import StanBlocks.stan: @deffun, stan_code, stan_model, stanc_check, instantiate
    const RaggedVector = StanBlocks.RaggedVector
    @deffun begin
        dg_total(v::vector[n])::real = sum(v) + 1.0
        dg_line(v::vector[n], x::real, s::real)::real = s * x * v[1] + v[n]
        dg_shift(v::vector[n], s::real)::vector[n] = v + s
        dg_draw_rng(v::vector[n])::real = normal_rng(sum(v), 1e-6)
        dg_sums(rv::RaggedVector)::vector[length(rv)] = sum.(rv)
        dg_shifted(rv::RaggedVector, s::real) = dg_shift.(rv, s)
        dg_entries(xs::vector[n, k])::vector[n] = sum.(xs)
        dg_pair(v::vector[k])::vector[2, k] = begin
            xs::vector[2, k]
            xs[1] = v
            xs[2] = 2.0 * v
            xs
        end
        dg_shifted_twice(rv::RaggedVector, s::real)::vector[length(rv)] = sum.(dg_shift.(dg_shifted(rv, s), s))
        dg_nested(rv::RaggedVector, s::real)::real = begin
            r = dg_shift.(rv, s)
            sum(sum.(r)) + sum(((g, x) -> sum(g) * x).(rv, sum.(r)))
        end
        @juliacompat dg_size(v::vector[n], k::int)::int = n + k
    end
    @deffun @inline dg_inline(g) = sum(g) + 1.0
    @deffun @inline dg_twice(g) = 2.0 * g

    # Two groups of two, where the dropped dot gave a result of the right size, and groups of
    # different lengths.
    const data = (; sq=[[1.0, 3.0], [2.0, 5.0]], un=[[1.0, 3.0, 4.0], [2.0]], ks=[[1, 2], [3, 5]],
        v=[0.5, 1.5], js=[2, 3], ix=[2, 1], M=[1.0 2.0; 3.0 5.0], w3=[1.0, 2.0, 3.0],
        Ms=[[1.0 2.0; 3.0 4.0], [5.0 6.0; 7.0 9.0]], Ks=[[1 2; 3 4], [5 6; 7 8]],
        nest=[[[1.0, 2.0], [3.0]], [[4.0]]], y=[0.1, 0.2])
    model(body, data=data) = StanBlocks.stan.SlicModel(body, Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    normlp(y, mu) = sum(@. -0.5 * (y - mu)^2 - 0.5 * log(2pi))
    lp(m, θ) = BridgeStan.log_density(instantiate(m).model, θ; propto=false)
    # The values of the spellings at `a`, read from one compiled model.
    values_at(a, spellings) = begin
        outs = [:($(Symbol(:o, i)) = to_vector($s) * one_) for (i, s) in enumerate(spellings)]
        p = instantiate(model(:(begin a ~ std_normal(); one_ = a / $a; $(outs...); y ~ normal(a, 1.0) end))).model
        names = BridgeStan.param_names(p; include_tp=true, include_gq=true)
        vals = BridgeStan.param_constrain(p, [a]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p, 1))
        [vals[startswith.(names, "o$i.")] for i in eachindex(spellings)]
    end
end

@testitem "slic: a dotted call goes through the groups of a ragged value" tags=[:slic, :ragged, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, DottedGroups] begin
    using .StanBlocksTestSetup: stanc_compiles
    using .DottedGroups: data, model, normlp, lp, values_at
    a = 0.7
    (; sq, un, ks, v, js, ix, M, Ms, Ks, nest) = data

    # The reported model: 4 and 7 are the groups' sums, and [3, 8] is `sum(sq)`.
    m = @slic (; t=sq, y=data.y) begin
        a ~ std_normal()
        y ~ normal(sum.(t) * a, 1.0)
    end
    @test lp(m, [a]) ≈ normlp(a, 0.0) + normlp(data.y, [4.0, 7.0] .* a)
    # Like the dotted call over a vector, it is an expression, which adds no output.
    @test occursin("jbroadcasted_sum_RaggedVector(t)", stan_code(m))

    # Each value is Julia's own for the spelling, except where the name is Stan's.
    cases = [
        :(sum.(un)) => sum.(un), :(mean.(sq)) => mean.(sq), :(length.(un)) => length.(un),
        :(maximum.(un)) => maximum.(un), :(prod.(sq)) => prod.(sq), :(sum.(ks)) => sum.(ks),
        :(sum.(EachCol(M))) => sum.(eachcol(M)), :(sum.(EachRow(M))) => sum.(eachrow(M)),
        :(sum.(Ms)) => sum.(Ms), :(sum.(Ks)) => sum.(Ks), :(length.(nest)) => length.(nest),
        :((g -> g[1]).(sq)) => (g -> g[1]).(sq), :(sum.(un[ix])) => sum.(un[ix]),
        :(sum.(a * un)) => sum.(a .* un), :(sum.(sq .* sq)) => sum.([g .* g for g in sq]),
        :(dot_product.(sq, sq)) => [sum(g .* g) for g in sq],
        # an entry of a vector or an array for each group, and a scalar for all of them
        :(dg_line.(un, v, 2.0)) => [2 * x * g[1] + g[end] for (g, x) in zip(un, v)],
        :(((g, k) -> sum(g) * k).(un, js)) => sum.(un) .* js,
        :(((g, x) -> sum(g) * x).(un, exp.(v) .+ a)) => sum.(un) .* (exp.(v) .+ a),
        :(((g, h) -> sum(g) * h[1]).(EachCol(M), EachRow(M))) => sum.(eachcol(M)) .* M[:, 1],
        # one's own functions, `@inline` ones, a density and draws
        :(dg_total.(un)) => sum.(un) .+ 1, :(dg_inline.(un)) => sum.(un) .+ 1,
        :(dg_draw_rng.(un)) => sum.(un),
        :(normal_lpdf.(un, a, 1.0)) => [normlp(g, a) for g in un],
        # a vector for each group is a ragged value
        :(dg_shift.(un, a).mem) => reduce(vcat, un) .+ a, :(length.(dg_shift.(un, a))) => length.(un),
        :(sum.(dg_twice.(un))) => 2 .* sum.(un), :(sum.(cumulative_sum.(un))) => sum.(cumsum.(un)),
        # inside functions, and over what a function returns
        :(dg_sums(un)) => sum.(un), :(sum.(dg_shifted(un, a))) => sum.(un) .+ a .* length.(un),
        :(dg_shifted_twice(un, a)) => sum.(un) .+ 2a .* length.(un),
        # an array of vectors
        :(sum.(dg_pair(a * v))) => a .* [2.0, 4.0], :(dg_entries(dg_pair(a * v))) => a .* [2.0, 4.0],
        :(sum.(dg_twice.(dg_pair(a * v)))) => a .* [4.0, 8.0],
        :(dg_nested(un, a) * v) => sum(sum.(un) .+ a .* length.(un)) .* v .+ sum(sum.(un) .* (sum.(un) .+ a .* length.(un))) .* v,
    ]
    for ((spelling, want), got) in zip(cases, values_at(a, first.(cases)))
        @testset "$(Base.remove_linenums!(deepcopy(spelling)))" begin
            @test got ≈ Float64.(want) atol = 1e-4
        end
    end
end

@testitem "slic: dotted calls over groups of parameters, in plates and in sizes" tags=[:slic, :ragged, :plate, :descriptor, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: data, model, normlp, lp
    un, ms = data.un, [0.7, -0.4]
    # A plate's ragged result, read whole and in the cells of another plate.
    m = model(:(begin
        rv ~ plate(un; outer=(2,)) do u; m ~ normal(0, 1); m * u end
        z = sum.(rv)
        w ~ plate(un; outer=(2,)) do u; sum(u) + sum(sum.(rv)) end
        y ~ normal(z + w, 1.0)
    end), data)
    cells = ms .* un
    @test lp(m, ms) ≈ normlp(ms, zeros(2)) + normlp(data.y, sum.(cells) .+ sum.(un) .+ sum(sum.(cells)))
    p = instantiate(m)
    grad = last(LogDensityProblems.logdensity_and_gradient(p, ms))
    step(k) = [i == k ? 1e-6 : 0.0 for i in 1:2]
    @test grad ≈ [(lp(m, ms + step(k)) - lp(m, ms - step(k))) / 2e-6 for k in 1:2] rtol = 1e-5

    # The descriptor evaluates a size that a dotted call gives, also for new data.
    sized(size) = model(:(begin a ~ std_normal(); b::vector[$size] ~ normal(0, 1); y ~ normal(sum(b) * a, 1.0) end))
    dims(m) = only(o.dims for o in stan_descriptor(m).outputs if o.name === :b)
    @test dims(sized(:(max(length.(un))))) == (3,)
    @test dims(sized(:(max(length.(un))))(; un=[[1.0], collect(1.0:5.0)])) == (5,)
    @test dims(sized(:(sum.(ks)[1]))) == (3,)
    @test dims(sized(:(sum(length.(EachCol(M)))))) == (4,)
    @test dims(sized(:(sum(length.(nest))))) == (3,)
    @test dims(sized(:(sum(dg_size.(un, 2))))) == (8,)
end

@testitem "slic: a dotted reduction of numbers gives them back" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: data, values_at
    # Julia's `sum(2.0)` is 2.0. Stan has no reduction of one number and rejected the program.
    (; v, js) = data
    cases = [:(sum.(v)) => v, :(sum.(v .* v)) => v .* v, :(mean.(js)) => js, :(maximum.(v)) => v,
        :(prod.(js)) => js, :(sum.(js)) => js]
    for ((spelling, want), got) in zip(cases, values_at(0.7, first.(cases)))
        @test got ≈ want
    end
end

@testitem "slic: dotted calls over groups that don't fit" tags=[:slic, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: model, lp
    weighted(x) = model(:(begin a ~ std_normal(); y ~ normal(a, 1.0); z = $x; end))
    scaled(x) = model(:(begin a ~ std_normal(); y ~ normal($x * a, 1.0) end))
    # Julia throws a DimensionMismatch for containers of different lengths.
    @test_throws "the containers have different lengths" lp(scaled(:(((g, x) -> sum(g) * x).(un, w3))), [0.7])
    @test_throws "the containers have different lengths" lp(scaled(:(sum.(((g, x) -> g * x).(un, w3)))), [0.7])
    # A matrix has no entry for each group, and a number has no dot product with one.
    @test_throws "no single entry for each of them" stan_code(weighted(:(((g, x) -> sum(g) * x).(un, M))))
    @test_throws "has no definition" stan_code(weighted(:(dot_product.(un, v))))
    # Stan sizes a model's variables by data, and only a function knows these lengths.
    @test_throws "Make the dotted call in a `@deffun` function" stan_code(weighted(:(sum.(dg_shift.(dg_shifted(un, a), a)))))
end
