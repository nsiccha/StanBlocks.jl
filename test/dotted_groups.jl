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
    using StanBlocks: @usertype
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
        dg_add(x::real, y::real)::real = x + 10.0 * y
        dg_int(x::int, y::int)::int = x + 10 * y
        dg_first(v::vector[n])::real = v[1]
        dg_both(s::real) = (s, 2.0 * s)
        dg_tuple_inside(v::vector[n], s::real)::real = begin
            t = dg_shifted_sum.((v, 2.0 * v), s)
            t[1] + 100.0 * t[2]
        end
        dg_shifted_sum(v::vector[n], s::real)::real = sum(v) + s
        # One compiled model for all of these, since each stops at run time or doesn't.
        dg_lengths(pick::int, v::vector[n], w::vector[m], js::int[n], ks::int[m], M::matrix[r, c], L::matrix[r, c], N::matrix[k, l])::real = begin
            if pick == 1; return sum(dg_add.(v, 2.0 * v)); end
            if pick == 2; return sum(dg_add.(v, w)); end
            if pick == 3; return sum(dg_add.(w, v)); end
            if pick == 4; return sum(dg_int.(js, ks)); end
            if pick == 5; return sum(js .* ks); end
            if pick == 6; return sum(dg_add.(to_row_vector(v), to_row_vector(w))); end
            if pick == 7; return sum(dg_add.(M, L)); end
            if pick == 8; return sum(dg_add.(M, N)); end
            if pick == 9; return sum(dg_add.(M, v)); end
            if pick == 10; return sum(dg_add.(M, w)); end
            if pick == 11; return sum(normal_lpdfs(v, w, 1.0)); end
            0.0
        end
    end
    # A method of one's own for a function of Julia, whose matrix has another shape in each `return`.
    @usertype struct DgPick
        a::matrix
        b::matrix
    end
    @deffun begin
        Base.getindex(x::DgPick, k::int) = begin
            if k == 1; return x.a; end
            x.b
        end
        dg_picked(M::matrix[r, c], N::matrix[k, l], j::int)::real = begin
            p = DgPick(M, N)
            sum(dg_add.(N, p[j]))
        end
    end
    @deffun @inline dg_bump!(w, x) = begin w[1] = w[1] + x; w[1] end
    @deffun begin
        dg_pair_rng(s::real) = (normal_rng(s, 1.0), 5.0)
        dg_pair(s::real) = (exp(s), 2.0 * s)
        dg_scaled(M::matrix[r, c], j::int) = begin
            if j > 1; return M; end
            2.0 * M
        end
        # A call that writes into what the next one reads, or into a variable around it.
        dg_writes(pick::int, w0::vector[n], s0::real)::real = begin
            w = w0
            s = s0
            t = (0.0, 0.0)
            if pick == 1; t = dg_bump!.((w, w), w[1]); end
            if pick == 2; t = dg_bump!.((w, w), (w[1], w[1])); end
            if pick == 3; t = dg_bump!.((w, w), (w[1],)); end
            if pick == 4; t = (x -> (s = s + x; s)).((s, s)); end
            if pick == 5; t = ((x, y) -> (s = s + x; s + y)).((1.0, 2.0), s); end
            if pick == 6; t = ((p, q) -> (w[1] = 5.0; p + q)).((w[1], w[1]), 0.0); end
            t[1] + 100.0 * t[2]
        end
        # `v[k]` is there only if the call is made.
        dg_skipped(v::vector[n], k::int)::real = k > 0 ? dg_add.((1.0, 2.0), v[k] + 1.0)[2] : 0.0
        # The type of `j > 1 ? M : N` has the size of one of the two.
        dg_shapes(pick::int, j::int, M::matrix[r, c], N::matrix[k, l])::real = begin
            if pick == 1; return sum(dg_add.(M, j > 1 ? M : N)); end
            if pick == 2; return sum(dg_add.(N, j > 1 ? M : N)); end
            if pick == 3; return sum(dg_add.(j > 1 ? M : N, N)); end
            sum(dg_add.(M, dg_scaled(M, j)))
        end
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
    # The values of the spellings at `a`, read from one compiled model. With `entries`, each is a
    # tuple of two.
    values_at(a, spellings; entries=false) = begin
        value(i, s) = entries ? [:($(Symbol(:t, i)) = $s), :($(Symbol(:o, i)) = [$(Symbol(:t, i))[1], $(Symbol(:t, i))[2]] * one_)] :
            [:($(Symbol(:o, i)) = to_vector($s) * one_)]
        outs = reduce(vcat, [value(i, s) for (i, s) in enumerate(spellings)])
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

@testitem "slic: a dotted call needs vectors of the same length" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: model, normlp, lp
    # The loop took the length of the first one, and left the other entries of a longer one out.
    v, w, js, ks = [1.0, 2.0], [10.0, 20.0, 30.0], [1, 2], [1, 2, 3]
    # `M` and `N` have six entries each.
    M, L, N = [1.0 2.0 3.0; 4.0 5.0 6.0], [2.0 2.0 3.0; 4.0 5.0 7.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    add(x, y) = x + 10 * y
    body = :(begin a ~ std_normal(); y ~ normal(a + dg_lengths(pick, v, w, js, ks, M, L, N), 1.0) end)
    at(pick) = lp(model(body, (; pick, v, w, js, ks, M, L, N, y=[0.1, 0.2])), [0.7])
    shifted(s) = normlp(0.7, 0.0) + normlp([0.1, 0.2], 0.7 + s)
    @test at(1) ≈ shifted(sum(add.(v, 2 .* v)))
    @test at(7) ≈ shifted(sum(add.(M, L)))
    @test at(9) ≈ shifted(sum(add.(M, v)))
    lengths, shapes = "the containers have different lengths", "the matrices have different shapes"
    for (pick, message, julia) in ((2, lengths, () -> add.(v, w)), (3, lengths, () -> add.(w, v)), (4, lengths, () -> add.(js, ks)),
            (5, lengths, () -> js .* ks), (6, lengths, () -> add.(v', w')), (8, shapes, () -> add.(M, N)), (10, shapes, () -> add.(M, w)))
        @testset "$pick" begin
            @test_throws DimensionMismatch julia()
            @test_throws message at(pick)
        end
    end
    @test_throws "the containers have different lengths" at(11)
    # The Julia method of the loop does the same.
    @test StanBlocks.jcall(Val(:jbroadcasted), StanBlocks, add, v, v) == add.(v, v)
    @test_throws DimensionMismatch StanBlocks.jcall(Val(:jbroadcasted), StanBlocks, add, v, w)

    # The matrices themselves are compared, not the sizes in their types.
    shaped(pick, j) = lp(model(:(begin a ~ std_normal(); y ~ normal(a + dg_shapes(pick, j, M, N), 1.0) end), (; pick, j, M, N, y=[0.1, 0.2])), [0.7])
    @test_throws shapes shaped(1, 1)
    @test_throws shapes shaped(2, 2)
    for (pick, j, want) in ((1, 2, add.(M, M)), (2, 1, add.(N, N)), (3, 1, add.(N, N)), (4, 1, add.(M, 2 .* M)), (4, 2, add.(M, M)))
        @test shaped(pick, j) ≈ shifted(sum(want)) rtol = 1e-10
    end
    # A Cholesky factor's type has one size for its rows and columns.
    chol = StanBlocks.stan.instantiate(model(:(begin
        F::cholesky_factor_corr[3] ~ lkj_corr_cholesky(2.0)
        before = dg_add.(F, 2.0)
        after = dg_add.(rep_matrix(0.5, 3, 3), F)
        y ~ normal(F[2, 1], 1.0)
    end))).model
    names = BridgeStan.param_names(chol; include_tp=true, include_gq=true)
    vals = BridgeStan.param_constrain(chol, [0.3, -0.2, 0.5]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(chol, 1))
    F, before, after = (vals[startswith.(names, string(n, "."))] for n in ("F", "before", "after"))
    @test before ≈ add.(F, 2.0)
    @test after ≈ add.(0.5, F)
end

@testitem "slic: a dotted call goes through the entries of a tuple" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: data, model, values_at
    a = 0.7
    (; v, w3, un) = data
    # The dot was dropped: `f` got the whole tuple.
    cases = [
        :((t -> t[1]).((v, w3))) => (t -> t[1]).((v, w3)), :(sum.((v, w3))) => sum.((v, w3)),
        :(dg_first.((w3, v))) => first.((w3, v)), :(exp.((a, 2.0))) => exp.((a, 2.0)),
        :((g -> sum(g) * a).((v, w3))) => (g -> sum(g) * a).((v, w3)),
        # a number goes to every call, and so does the entry of a tuple with one
        :(dg_shifted_sum.((v, w3), a)) => (sum(v) + a, sum(w3) + a), :(dg_int.((1, 2), 3)) => (31, 32),
        :(dg_add.((a, 2.0), (3.0, 4.0))) => (a + 30, 42.0), :(dg_add.((a, 2.0), (3.0,))) => (a + 30, 32.0),
        # over what a function returns, a tuple of tuples, and a ragged value
        :(exp.(dg_both(a))) => exp.((a, 2a)), :((t -> t[2]).(((1.0, a), (3.0, 4.0)))) => (a, 4.0),
        :(sum.((un[1], un[2]))) => (sum(un[1]), sum(un[2])),
    ]
    for ((spelling, want), got) in zip(cases, values_at(a, first.(cases); entries=true))
        @testset "$(Base.remove_linenums!(deepcopy(spelling)))" begin
            @test got ≈ collect(Float64, want) atol = 1e-6
        end
    end
    @test only(values_at(a, [:(dg_tuple_inside(v, a) * v)])) ≈ (sum(v) + a + 100 * (2 * sum(v) + a)) .* v

    traced(x) = stan_code(model(:(begin a ~ std_normal(); y ~ normal(a, 1.0); z = $x; end)))
    # Julia throws a DimensionMismatch here, and makes a vector of the calls here.
    @test_throws "tuples of different lengths (2 and 3)" traced(:(dg_add.((1.0, 2.0), (1.0, 2.0, 3.0))))
    for f in (:dg_add, :((x, t) -> x * t))
        @test_throws "Write the calls out" traced(:($f.(v, (3.0, 4.0))))
    end
    @test_throws "mixes a `matrix" traced(:(((x, t) -> x * t).(M, to_array_1d(v))))
    # What the message says gives every call the whole tuple.
    @test only(values_at(a, [:((x -> x * (3.0, 4.0)[2]).(v))])) ≈ 4 .* v

    # Julia computes the arguments once, before the first call.
    bump!(w, x) = (w[1] += x; w[1])
    writes = [
        (w, s) -> bump!.((w, w), w[1]), (w, s) -> bump!.((w, w), (w[1], w[1])), (w, s) -> bump!.((w, w), (w[1],)),
        (w, s) -> (x -> (s = s + x; s)).((s, s)), (w, s) -> ((x, y) -> (s = s + x; s + y)).((1.0, 2.0), s),
        (w, s) -> ((p, q) -> (w[1] = 5.0; p + q)).((w[1], w[1]), 0.0),
    ]
    got = values_at(a, [:(dg_writes($i, v, 1.0) * v) for i in eachindex(writes)])
    for (i, julia) in enumerate(writes)
        t = julia(copy(v), 1.0)
        @test got[i] ≈ (t[1] + 100 * t[2]) .* v
    end
    drawn = values_at(a, [:(dg_add.((1.0, 1.0), dg_pair_rng(a)[1])), :(dg_add.((1.0, 1.0), (dg_pair_rng(a)[1],)))]; entries=true)
    @test all(t -> t[1] == t[2], drawn)
    # A simple number is computed only where the call is made.
    @test only(values_at(a, [:(dg_skipped(v, 0) + v)])) ≈ v
    @test only(values_at(a, [:(dg_skipped(v, 1) * v)])) ≈ (2 + 10 * (v[1] + 1)) .* v
end

@testitem "slic: a dotted call holds its arguments in the cell of a plate or a scan" tags=[:slic, :plate, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: data, model, normlp, lp
    (; v, un) = data
    a, th = 0.7, [0.3, -0.4]
    y = data.y
    add(x, y) = x + 10 * y
    # What is computed before the calls was declared in another block than the calls.
    cell(mean) = model(:(begin
        a ~ std_normal()
        @plate for i in 1:2
            th[i] ~ normal($mean, 1.0)
        end
        y ~ normal(th, 1.0)
    end))
    for (mean, julia) in (
        :(dg_add.((v[i], a), dg_pair(a)[1])[1]) => i -> add(v[i], exp(a)),
        :(dg_add.((v[i], a), exp(a * v[i]))[2]) => i -> add(a, exp(a * v[i])),
        :(sum(dg_shift.(un, dg_pair(a * v[i])[1])[1])) => i -> sum(un[1] .+ exp(a * v[i])),
    )
        @test lp(cell(mean), [a; th]) ≈ normlp(a, 0.0) + normlp(th, julia.(1:2)) + normlp(y, th)
    end
    # The value of a cell that the likelihood reads, too.
    m = model(:(begin
        a ~ std_normal()
        @plate for i in 1:2
            t = dg_add.((v[i], a), exp(a * v[i]))
            y[i] ~ normal(t[1] + t[2], 1.0)
        end
    end))
    @test lp(m, [a]) ≈ normlp(a, 0.0) + normlp(y, [add(v[i], exp(a * v[i])) + add(a, exp(a * v[i])) for i in 1:2])

    scanned = model(:(begin
        a ~ std_normal()
        @scan begin
            th[1] ~ normal(0.0, 1.0)
            for i in 2:2
                th[i] ~ normal(dg_add.((v[i], a), exp(th[i-1]))[2], 1.0)
            end
        end
        y ~ normal(th, 1.0)
    end))
    @test lp(scanned, [a; th]) ≈ normlp([a, th[1]], 0.0) + normlp(th[2], add(a, exp(th[1]))) + normlp(y, th)
end

@testitem "slic: a dotted call checks a matrix that one's own method gives" tags=[:slic, :usertype, :regression, :bridgestan] setup=[StanBlocksImports, DottedGroups] begin
    using .DottedGroups: DottedGroups, model, lp
    M, N = [1.0 2.0 3.0; 4.0 5.0 6.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    # `Base.getindex` is Julia's, but this method isn't, and its type is that of one `return`.
    own(k) = model(:(begin a ~ std_normal(); y ~ normal(a + dg_picked(M, N, k), 1.0) end), (; M, N, k, y=[0.1, 0.2]))
    @test_throws "the matrices have different shapes" lp(own(1), [0.7])
    @test isfinite(lp(own(2), [0.7]))
end
