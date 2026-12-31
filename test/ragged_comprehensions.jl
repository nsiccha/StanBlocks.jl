"""
The helpers of the ragged-comprehension items: each comprehension form, and the
forms that refuse. A helper's Stan code is built at the call site's transpile,
so a refusal surfaces there, not at definition.
"""
@testmodule RaggedComprehensionFixtures begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    const RaggedVector = StanBlocks.RaggedVector
    const EachRow = StanBlocks.EachRow

    @deffun ragged_nested_total(x::vector[n], m::int[n])::real = begin
        r = [[x[i] + j for j in 1:m[i]] for i in 1:n]
        sum(r[2]) + length(r)
    end
    @deffun ragged_chain_total(x::vector[n], m::int[n])::real = sum([x[i] * j for i in 1:n for j in 1:m[i]])
    @deffun ragged_chain3_total(x::vector[n], m::int[n])::real =
        sum([x[i] * k for i in 1:n for j in 1:m[i] for k in 1:j])
    @deffun ragged_inner_sums(x::vector[n], m::int[n]) = [sum([x[i] * j for j in 1:m[i]]) for i in 1:n]
    @deffun ragged_doubled(g::RaggedVector) = [2.0 * gi for gi in g]
    @deffun @inline ragged_doubled_inline(g::RaggedVector) = [2.0 * gi for gi in g]
    @deffun ragged_chain(x::vector[n], m::int[n]) = [x[i] * j for i in 1:n for j in 1:m[i]]
    @deffun @inline ragged_chain_inline(x::vector[n], m::int[n]) = [x[i] * j for i in 1:n for j in 1:m[i]]
    @deffun ragged_counts(m::int[n]) = [[j for j in 1:m[i]] for i in 1:n]
    @deffun ragged_rows(X::matrix[n, k]) = [2.0 * r for r in EachRow(X)]
    @deffun ragged_scaled(g::RaggedVector) = [i * gi for (i, gi) in enumerate(g)]
    @deffun ragged_added(g::RaggedVector, h::RaggedVector) = [gi + hi for (gi, hi) in zip(g, h)]
    @deffun ragged_from(m::int[n], lo::int) = [[1.0 * j for j in 1:m[i]] for i in lo:n]
    @deffun @inline ragged_steps(xi::real, k::int) = begin
        kk = k + 1
        [xi * j for j in 1:kk]
    end
    @deffun ragged_steps_all(x::vector[n], m::int[n]) = [ragged_steps(x[i], m[i]) for i in 1:n]

    @deffun ragged_grid(x::vector[n], m::int[n]) = [[x[i] for j in 1:m[i]] for i in 1:n, k in 1:2]
    @deffun ragged_grid_chain(m::int[n]) = [j for i in 1:n, l in 1:2 for j in 1:m[i]]
    @deffun ragged_matrices(n::int) = [rep_matrix(1.0, 2, 2) for i in 1:n]
    @deffun @inline ragged_counted(xi::real, k::int) = begin
        kk = 0
        for j in 1:k
            kk += 1
        end
        [xi * j for j in 1:kk]
    end
    @deffun ragged_counted_all(x::vector[n], m::int[n]) = [ragged_counted(x[i], m[i]) for i in 1:n]
    @deffun @inline ragged_rebound(k::int) = begin
        kk = k
        kk = k + 1
        [j for j in 1:kk]
    end
    @deffun ragged_rebound_all(m::int[n]) = [ragged_rebound(m[i]) for i in 1:n]
end

@testitem "slic: ragged length helpers number captures by first use" tags=[:slic, :shapes] begin
    import StanBlocks: CanonicalExpr, StanExpr, StanType, types, expr, head, _comprehension_lengths_call

    int(x) = StanExpr(x, StanType(types.int))
    function lengths(n, a, b)
        # The upper bound repeats the count, and the length reads a twice.
        len = int(CanonicalExpr(+, int(:j), int(a), int(b), int(a)))
        _comprehension_lengths_call(int(n), int(1), int(n), len, :j)
    end
    dynamic = lengths(:n, :a, :b)
    @test head(dynamic).count_arg == 1
    @test map(expr, dynamic.args) == (:n, :a, :b)
    @test map(expr, expr(head(dynamic).len).args) == (:i, :x2, :x3, :x2)
    @test head(dynamic).key == head(lengths(:m, :c, :d)).key

    literal = lengths(3, :a, :b)
    @test head(literal).count_arg == 0
    @test map(expr, literal.args) == (:a, :b)
    @test map(expr, expr(head(literal).len).args) == (:i, :x1, :x2, :x1)
end

"""
A `@deffun` comprehension whose element is a vector builds a `RaggedVector`, as
Julia's comprehension builds a vector of vectors: nested `[[f(i, j) for j in …]
for i in …]`, value iteration `[v(gi) for gi in g]`, and `enumerate`/`zip`
sources. A chained comprehension `[f(i, j) for i in … for j in …]` is Julia's
flattened vector, that RaggedVector's memory. The group lengths come from a
generated `comprehension_lengths_<key>` Stan function, so a non-inline helper
can return the result: its caller sizes it in its own arguments. Each value is
checked against the log density computed by hand (two parameter points, so the
normalising constants cancel), with finite gradients.
"""
@testitem "slic: ragged comprehensions build RaggedVector results" tags=[:slic, :shapes, :bridgestan, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, RaggedComprehensionFixtures] begin
    using .StanBlocksTestSetup: stanc_compiles
    using .RaggedComprehensionFixtures: ragged_nested_total, ragged_chain_total, ragged_chain3_total,
        ragged_inner_sums, ragged_doubled, ragged_doubled_inline, ragged_chain, ragged_chain_inline,
        ragged_counts, ragged_rows, ragged_scaled, ragged_added, ragged_from, ragged_steps_all

    normlp(x, mu, s) = -0.5 * ((x - mu) / s)^2 - log(s)
    prior(θ) = normlp(θ[1], 0, 1) + normlp(θ[2], 0, 1)
    θa, θb = [0.3, -0.2], [-0.7, 0.4]
    # The model's log density difference between `θa` and `θb` equals the
    # hand-computed `want(θa) - want(θb)`, and its gradient is finite.
    matches(model, want) = begin
        @test stanc_compiles(model)
        prob = instantiate(model)
        lp(θ) = LogDensityProblems.logdensity(prob, θ)
        @test lp(θa) - lp(θb) ≈ want(θa) - want(θb) rtol = 1e-8
        _, g = LogDensityProblems.logdensity_and_gradient(prob, θa)
        @test all(isfinite, g)
    end
    y = 6.0

    @testset "nested and chained comprehensions in a @deffun body" begin
        # r = [[w x_i + j for j in 1:m_i] for i]: sum(r[2]) = 6w + 6, length(r) = 3.
        matches(@slic((; x=[1.0, 2.0, 3.0], m=[2, 3, 1], y), begin
            w ~ std_normal(; n=2)
            y ~ normal(ragged_nested_total(x * w[1], m), 0.5)
        end), θ -> prior(θ) + normlp(y, 6θ[1] + 9, 0.5))
        # An empty group (m_2 = 0) contributes nothing: 3w + 3w.
        model = @slic((; x=[1.0, 2.0, 3.0], m=[2, 0, 1], y), begin
            w ~ std_normal(; n=2)
            y ~ normal(ragged_chain_total(x * w[1], m), 0.5)
        end)
        matches(model, θ -> prior(θ) + normlp(y, 6θ[1], 0.5))
        code = stan_code(model)
        @test occursin(r"array\[\] int comprehension_lengths_\w+\(", code)
        @test occursin(r"comprehension_result__lc_\d+\[\s*\(\(comprehension_ends__lc_\d+\[i\]", code)
        # Three chained generators: x_1 (1 + (1 + 2)) + x_2 (1) = 6, times w.
        matches(@slic((; x=[1.0, 2.0], m=[2, 1], y), begin
            w ~ std_normal(; n=2)
            y ~ normal(ragged_chain3_total(x * w[1], m), 0.5)
        end), θ -> prior(θ) + normlp(y, 6θ[1], 0.5))
        # A scalar element holding an inner comprehension (formerly refused).
        matches(@slic((; x=[1.0, 2.0, 3.0], m=[2, 0, 1], y), begin
            w ~ std_normal(; n=2)
            y ~ normal(sum(ragged_inner_sums(x * w[1], m)), 0.5)
        end), θ -> prior(θ) + normlp(y, 6θ[1], 0.5))
    end

    @testset "a non-inline helper returns the ragged result" begin
        # 2 g, group 2 = [8, 10].
        matches(@slic((; g=[[1.0, 2.0, 3.0], [4.0, 5.0]], y), begin
            w ~ std_normal(; n=2)
            r = ragged_doubled(g)
            y ~ normal(sum(r[2]) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 18 + θ[1], 0.5))
        # The caller sizes the flat result through the generated length function.
        model = @slic((; x=[1.0, 2.0, 3.0], m=[2, 0, 1], y), begin
            w ~ std_normal(; n=2)
            r = ragged_chain(x, m)
            y ~ normal(sum(r) + w[1], 0.5)
        end)
        matches(model, θ -> prior(θ) + normlp(y, 6 + θ[1], 0.5))
        code = stan_code(model)
        @test occursin(r"vector\[sum\(comprehension_lengths_\w+\([^;]*\)\)\] r = ragged_chain\(x, m\);", code)
        # The body and the caller's size share one definition.
        @test length(collect(eachmatch(r"array\[\] int comprehension_lengths_\w+\(", code))) == 1
        # Integer elements keep integer memory.
        matches(@slic((; m=[2, 3, 1], y), begin
            w ~ std_normal(; n=2)
            r = ragged_counts(m)
            y ~ normal(sum(r[2]) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 6 + θ[1], 0.5))
    end

    @testset "an inlined helper at model scope and in a plate cell" begin
        matches(@slic((; g=[[1.0, 2.0, 3.0], [4.0, 5.0]], y), begin
            w ~ std_normal(; n=2)
            r = ragged_doubled_inline(w[1] * g)
            y ~ normal(sum(r[2]), 0.5)
        end), θ -> prior(θ) + normlp(y, 18θ[1], 0.5))
        matches(@slic((; x=[1.0, 2.0], m=[2, 1], y), begin
            w ~ std_normal(; n=2)
            y ~ normal(sum(ragged_chain_inline(x * w[1], m)), 0.5)
        end), θ -> prior(θ) + normlp(y, 5θ[1], 0.5))
        ys = [6.0, 7.0]
        cells(θ) = prior(θ) + normlp(ys[1], 5θ[1], 0.5) + normlp(ys[2], 5θ[2], 0.5)
        matches(@slic((; x=[1.0, 2.0], m=[2, 1], ys), begin
            w ~ std_normal(; n=2)
            @plate for c in 1:2
                ys[c] ~ normal(sum(ragged_chain(x * w[c], m)), 0.5)
            end
        end), cells)
        matches(@slic((; x=[1.0, 2.0], m=[2, 1], ys), begin
            w ~ std_normal(; n=2)
            @plate for c in 1:2
                ys[c] ~ normal(sum(ragged_chain_inline(x * w[c], m)), 0.5)
            end
        end), cells)
    end

    @testset "element sources: rows, enumerate, zip, a lower bound, a bound local" begin
        matches(@slic((; X=[1.0 2.0; 3.0 4.0; 5.0 6.0], y), begin
            w ~ std_normal(; n=2)
            r = ragged_rows(X)
            y ~ normal(sum(r[2]) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 14 + θ[1], 0.5))
        matches(@slic((; g=[[1.0, 2.0, 3.0], [4.0, 5.0]], y), begin
            w ~ std_normal(; n=2)
            r = ragged_scaled(g)
            y ~ normal(sum(r[2]) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 18 + θ[1], 0.5))
        matches(@slic((; g=[[1.0, 2.0, 3.0], [4.0, 5.0]], h=[[1.0, 1.0, 1.0], [2.0, 2.0]], y), begin
            w ~ std_normal(; n=2)
            r = ragged_added(g, h)
            y ~ normal(sum(r[2]) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 13 + θ[1], 0.5))
        # Groups 2..3 of `1:m_i`: [1, 2, 3] and [1], two groups.
        matches(@slic((; m=[2, 3, 1], y), begin
            w ~ std_normal(; n=2)
            r = ragged_from(m, 2)
            y ~ normal(sum(r[1]) + length(r) + w[1], 0.5)
        end), θ -> prior(θ) + normlp(y, 8 + θ[1], 0.5))
        # The inner length `kk = k + 1` is an inlined helper's local, bound once.
        matches(@slic((; x=[1.0, 2.0], m=[1, 0], y), begin
            w ~ std_normal(; n=2)
            r = ragged_steps_all(x * w[1], m)
            y ~ normal(sum(r[1]) + sum(r[2]), 0.5)
        end), θ -> prior(θ) + normlp(y, 5θ[1], 0.5))
    end
end

"""
Forms with no ragged meaning stop at transpile with the supported spelling: a
vector element over more than one generator (a matrix of vectors), a chained
comprehension over a multi-dimensional outer generator, a matrix element, and
an element whose length its own statements compute by reassignment (computing
it before the fill loop would compute the element twice).
"""
"""
`b = f_rng(x)` where `f_rng` gives back a `RaggedVector` is one draw. Every read of `b` called the
function again (todo 1piytwq).
"""
@testitem "slic: a ragged draw is drawn once" tags=[:slic, :shapes, :bridgestan, :regression] setup=[DeffunDraws] begin
    @deffun begin
        ragged_draws_rng(x::vector[n]) = [to_vector(normal_rng(x, 1.0)) for i in 1:2]
        ragged_spread_rng(x::vector[n])::real = begin b = ragged_draws_rng(x); b[1][1] - b[1][1] end
    end
    model = @slic (; x=[1.0, 2.0], y=0.2) begin
        m ~ std_normal()
        y ~ normal(m, 1.0)
        b = ragged_draws_rng(x)
        v_same = b[1][1] - b[1][1]
        v_sum = sum(b[2]) - b[2][1] - b[2][2]
        v_other = b[1][1] - b[2][1]
        v_function = ragged_spread_rng(x)
    end
    draw = DeffunDraws.draw(model, [0.5])
    @test draw["v_same"] == 0.0
    @test abs(draw["v_sum"]) < 1e-12
    @test draw["v_other"] != 0.0
    @test draw["v_function"] == 0.0
end

@testitem "slic: ragged comprehension refusals" tags=[:slic, :shapes] setup=[StanBlocksImports, RaggedComprehensionFixtures] begin
    using .RaggedComprehensionFixtures: ragged_grid, ragged_grid_chain, ragged_matrices,
        ragged_counted_all, ragged_rebound_all
    refusal(f) = try
        stan_code(f())
        nothing
    catch e
        sprint(showerror, e)
    end

    err = refusal(() -> @slic((; x=[1.0, 2.0], m=[1, 2]), begin
        r = ragged_grid(x, m)
        mu ~ normal(r[1][1], 1.0)
    end))
    @test err !== nothing && occursin("a vector-valued element needs exactly one generator", err)

    err = refusal(() -> @slic((; m=[1, 2]), begin
        r = ragged_grid_chain(m)
        mu ~ normal(r[1], 1.0)
    end))
    @test err !== nothing && occursin("flattens a multi-dimensional outer generator", err)

    err = refusal(() -> @slic((; n=2), begin
        r = ragged_matrices(n)
        mu ~ normal(r[1][1, 1], 1.0)
    end))
    @test err !== nothing && occursin("one scalar numeric value, or one vector", err)

    err = refusal(() -> @slic((; x=[1.0, 2.0], m=[1, 2]), begin
        r = ragged_counted_all(x, m)
        mu ~ normal(r[1][1], 1.0)
    end))
    @test err !== nothing && occursin("it reads `kk`, which the element's own statements reassign", err)

    # A second plain assignment also disqualifies a length binding (decision 0mbwuyr).
    err = refusal(() -> @slic((; m=[1, 2]), begin
        r = ragged_rebound_all(m)
        mu ~ normal(r[1][1], 1.0)
    end))
    @test err !== nothing && occursin("it reads `kk`, which the element's own statements reassign", err)
end
