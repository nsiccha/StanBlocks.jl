"""
Verify `slic: a part of a tuple that is data can be read in a size`.

Stan keeps a tuple in one variable, and all of it depends on a parameter as soon
as one part does. So `s = r.p[2]` with `r = (; q, p = a .* t)` was declared with
the group ends `r.2.2`, and stanc rejected the program, although these ends are
the data `t.2` (snag ragged-value-in-23d58c57, from a downstream module). A model
now reads such a part from what the tuple was made from.
"""
@testitem "slic: a part of a tuple that is data can be read in a size" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using StanBlocks: EachCol, as_matrix
    pairs = @slic begin
        q = 2.0 .* t
        p = a .* t
        return (; q, p)
    end
    @deffun @inline both(a, t) = (; q = 2.0 .* t, p = a .* t)
    data = (; t = [[1.0, 3.0], [2.0, 5.0]], y = [0.1, 0.2], idx = [2, 1], K = 2, x = [0.3, 0.1, 0.7],
        X = [[1.0 2.0; 3.0 4.0], [5.0 6.0; 7.0 8.0]], D = [1.0 3.0 2.0; 2.0 5.0 1.0])

    # One group, by a name of its own.
    cell = @slic data begin
        a ~ std_normal()
        r = (; q = 2.0 .* t, p = a .* t)
        s = r.p[2]
        y ~ normal(s, 1.0)
    end
    for block in ("model", "generated quantities")
        @test occursin("vector[(1 + (ragged_end(t.2, 2) - ragged_start(t.2, 2)))] s = r.2.1[ragged_start(t.2, 2):ragged_end(t.2, 2)];",
            stan_block(stan_code(cell), block))
    end
    @test stanc_compiles(cell)

    # Several groups. The index is computed once, in transformed data.
    groups = @slic data begin
        a ~ std_normal()
        r = (; q = 2.0 .* t, p = a .* t)
        s = r.p[idx]
        y ~ normal(s[2], 1.0)
    end
    @test occursin("ragged_select_index(t.2, idx);", stan_block(stan_code(groups), "transformed data"))
    @test stanc_compiles(groups)

    # The tuple of a submodel or of an inlined function, a tuple in a tuple, one under another
    # name, one without field names, and a field under a name.
    @test all(stanc_compiles, (
        @slic(data, begin a ~ std_normal(); r ~ pairs(; a, t); s = r.p[2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = both(a, t); s = r.p[idx]; y ~ normal(s[2], 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, u = (; c = 2.0, p = a .* t)); s = r.u.p[2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = a .* t); r2 = r; s = r2.p[2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (a, a .* t); s = r[2][2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = a .* t); w = r.p; s = w[2]; y ~ normal(s, 1.0) end),
    ))
    # Data as it is, a ragged matrix, the columns of a matrix, arithmetic on a field, the number of
    # groups, and all groups as a matrix.
    @test all(stanc_compiles, (
        @slic(data, begin a ~ std_normal(); r = (; a, t); s = r.t[2]; y ~ normal(a * s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; a, X); M = r.X[2]; y ~ normal(M * rep_vector(a, 2), 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = EachCol(a * D)); s = r.p[2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = a .* t); w = 2.0 .* r.p; s = w[2]; y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = a .* t); s = rep_vector(a, length(r.p)); y ~ normal(s, 1.0) end),
        @slic(data, begin a ~ std_normal(); r = (; b = a, p = a .* t); M = as_matrix(r.p); y ~ normal(M[:, 1], 1.0) end),
    ))

    # An integer in a tuple. One that takes time to compute gets one variable for all its reads.
    int = @slic data begin
        a ~ std_normal()
        r = (; n = K, p = a .* x)
        s = r.p[1:r.n]
        y ~ normal(s, 1.0)
    end
    @test occursin("vector[(1 + (K - 1))] s = r.2[1:K];", stan_code(int))
    @test stanc_compiles(int)
    computed = @slic data begin
        a ~ std_normal()
        r = (; n = sum(idx) - 1, p = a .* x)
        s = r.p[1:r.n]
        w = r.p[r.n:3]
        y ~ normal(s + sum(w), 1.0)
    end
    @test count("sum(idx)", stan_block(stan_code(computed), "transformed data")) == 1
    @test stanc_compiles(computed)

    # What needs no data in a size stays a read of the tuple.
    @test occursin("vector[t_mem_n] s = r.2.1;", stan_code(@slic data begin
        a ~ std_normal()
        r = (; b = a, p = a .* t)
        s = r.p.mem
        x ~ normal(sum(s), 1.0)
    end))
end

"""
Verify `slic: a read through a tuple has the value of the read without it`.

A program that keeps its values in a tuple has the density, the gradient and the
generated quantities of the same program without the tuple. A variable that
changes after the tuple was made doesn't change the tuple (snag
ragged-value-in-23d58c57).
"""
@testitem "slic: a read through a tuple has the value of the read without it" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using StanBlocks: EachCol
    data = (; t = [[1.0, 3.0], [2.0, 5.0, 4.0], [0.5]], y = 0.3, idx = [3, 2], x = [0.3, 0.1, 0.7], K = 2,
        X = [[1.0 2.0; 3.0 4.0], [5.0 6.0; 7.0 8.0; 9.0 1.0]], D = [1.0 3.0 2.0; 2.0 5.0 1.0])
    tupled = @slic data begin
        a ~ std_normal()
        r = (; q = 2.0 .* t, p = a .* t, n = sum(idx) - 3, u = (; X, c = EachCol(a * D)))
        cell = r.p[2]
        fixed = r.q[1]
        picked = r.p[idx]
        block = r.u.X[2]
        column = r.u.c[2]
        head = r.p.mem[1:r.n]
        share = softmax.(r.p)
        y ~ normal(sum(cell) + a * fixed[2] + 3 * picked[2][3] + a * block[3, 1] + column[2] + head[2] + length(r.p) + share[2][1], 1.0)
    end
    plain = @slic data begin
        a ~ std_normal()
        q = 2.0 .* t
        p = a .* t
        n = sum(idx) - 3
        c = EachCol(a * D)
        cell = p[2]
        fixed = q[1]
        picked = p[idx]
        block = X[2]
        column = c[2]
        head = p.mem[1:n]
        share = softmax.(p)
        y ~ normal(sum(cell) + a * fixed[2] + 3 * picked[2][3] + a * block[3, 1] + column[2] + head[2] + length(p) + share[2][1], 1.0)
    end
    # The tuples `r` and `r2` keep the first `n`, also in a loop that changes `n`, and in each branch
    # `r` is another tuple.
    @deffun begin
        pair(a::real, x::vector[m]) = (3, a * x)
        @inline renamed(a, x, k) = begin
            n = 1 * k
            r = (; n, p = a .* x)
            n = n + 1
            r2 = r
            r.n * a + 10 * r2.n * a + 100 * n * a
        end
        # Each round changes `n` after it reads `r.n`.
        @inline rounds(a, x, k) = begin
            n = 1 * k
            r = (; n, p = a .* x)
            v = 0.0
            while n < k + 3
                v = v + r.n * a
                n = n + 1
            end
            for i in 1:3
                v = v + 10 * r.n * a
                n = n + 1
            end
            v + 100 * n * a
        end
        @inline branches(a, x, k) = begin
            v = 0.0
            if a > 0
                r = (k, a * x)
                v = a * r[1]
            else
                r = pair(a, x)
                v = a * r[1]
            end
            v
        end
    end
    changed = @slic data begin
        a ~ std_normal()
        v = renamed(a, x, K)
        w = branches(a, x, K)
        z = rounds(a, x, K)
        y ~ normal(v + w + z, 1.0)
    end
    bs(m) = BridgeStan.StanModel(stan_library(stan_code(m)),
        StanBlocks.stan.bridgestan_data(StanBlocks.stan.stan_data(m)))
    mt, mp, mc = asyncmap(bs, (tupled, plain, changed))
    generated(m, a) = begin
        names = BridgeStan.param_names(m; include_tp=true, include_gq=true)
        values = BridgeStan.param_constrain(m, [a]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(m, 1))
        Dict(zip(names, values))
    end
    std_lpdf(z) = -z^2 / 2 - log(2pi) / 2
    for a in (0.4, -1.3)
        lt, gt = BridgeStan.log_density_gradient(mt, [a]; propto=false)
        lp, gp = BridgeStan.log_density_gradient(mp, [a]; propto=false)
        @test lt ≈ lp
        @test gt ≈ gp
        mu = 11a + 6a + 3 * 4a + 9a + 5a + 3a + 3 + exp(2a) / (exp(2a) + exp(5a) + exp(4a))
        @test lt ≈ std_lpdf(a) + std_lpdf(data.y - mu)
        at, ap = generated(mt, a), generated(mp, a)
        for k in ("cell.1", "cell.2", "cell.3", "column.1", "column.2", "head.1", "head.2", "y_likelihood")
            @test at[k] ≈ ap[k]
        end
        # Without the tuple these two are data, which Stan doesn't put out.
        @test at["fixed.2"] == 6 && at["block.3.1"] == 9
        v = 2a + 10 * 2a + 100 * 3a + (a > 0 ? 2a : 3a) + 3 * 2a + 10 * 3 * 2a + 100 * 8a
        @test BridgeStan.log_density(mc, [a]; propto=false) ≈ std_lpdf(a) + std_lpdf(data.y - v)
    end
end
