"""
A deterministic `@scan` (`=` steps, no `~`) whose seed reads only data and whose
steps read a parameter: `level[1] = x[1]`, then `level[t] = level[t - 1] * (1 -
keep) + x[t]` with `keep` a transformed parameter (snag
`deterministic-sc-bcbb5d7f`, reported by a downstream module). The carried
array is a transformed parameter, declared and filled where `keep` is in scope.
Before, the whole scan went to transformed data, at model scope as well as in a
`@plate for` or `plate(…) do` cell, and stanc refused the program ("Identifier
`keep` not in scope", or the hoisted `loop_t__pl_inv1` holding `1 - keep`). The
forward pass did qualify the array as a parameter across its fills; the backward
pass then rebound it to the lag read `level[t - 1]`, which was traced after the
data seed and before the parameter step and so still read as data.

Every read of a carried array inside its recurrence reads that join now, not the
seed's qualifier, since the array is one Stan variable. Before, a step-local that
read only a lag and data (`room = 0.5 * level[t - 1] + c[t]`) was stored once in
transformed data, where `level` is out of scope. So was an array filled from
another one's lag (`u[t] = v[t - 1]`). Activity analysis also passed over a fill
that a recurrence reads before the statement filling it, so it moved `v` to
generated quantities.

The same report's step `level[t] = a - min(c[t], a)` needed Julia's scalar
`min` of reals, which Stan spells `fmin`: Stan's `min` takes two integers only.
"""
@testitem "slic: a deterministic @scan with a data seed and parameter steps is a transformed parameter" tags=[:slic, :scan, :plate, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    blocks(m) = let code = stan_code(m)
        (; td=stan_block(code, "transformed data"), tp=stan_block(code, "transformed parameters"))
    end
    xs = [[0.9, 0.4, 1.1, 0.5], [1.6, 0.3, 0.7, 0.8]]
    caps = [[0.0, 0.6, 0.9, 0.3], [0.0, 0.2, 1.5, 0.4]]
    ys = [[1.0, 0.8, 1.2, 0.9], [1.7, 1.1, 1.0, 1.3]]

    # At model scope; `1 - keep` is hoisted out of the recurrence.
    top = @slic (; x = xs[1], y = ys[1]) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        @scan begin
            level[1] = x[1]
            for t in 2:4
                level[t] = level[t - 1] * (1 - keep) + x[t]
            end
        end
        y ~ normal(level, 1.0)
    end
    @test stanc_compiles(top)
    let (; td, tp) = blocks(top)
        @test !occursin("level", td)
        @test occursin("vector[4] level;", tp)
        @test occursin("level[1] = x[1];", tp)
    end

    # In a do-form plate cell, through a loop-local scratch binding, with the
    # scalar `min` of two reals.
    cells = @slic (; xs, caps, ys) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(xs, caps, ys) do x, cap, y
            @scan begin
                level[1] = x[1]
                for t in 2:4
                    avail = level[t - 1] * (1 - keep) + x[t]
                    level[t] = avail - min(cap[t], avail)
                end
            end
            y ~ normal(level, 1.0)
            nothing
        end
    end
    @test stanc_compiles(cells)
    let (; td, tp) = blocks(cells)
        @test !occursin("level", td)
        @test occursin(r"matrix\[4, [^\]]+\] level;", tp)
        @test occursin(r"fmin\(caps\.1\[.*\], loop_t_avail\)", tp)
    end

    # Vector steps, and a scalar carried array that reads the current vector.
    vectors = @slic (; ys, start = [0.7, 1.2], w = [0.3, 0.45, 0.25], T = 4) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(ys, start) do y, s
            @scan begin
                state[1] = rep_vector(s, 3)
                total[1] = s * sum(w)
                for t in 2:T
                    state[t] = append_row(1.0, state[t - 1][1:2] .* keep)
                    total[t] = sum(w .* state[t])
                end
            end
            y ~ normal(total, 1.0)
            nothing
        end
    end
    @test stanc_compiles(vectors)
    let (; td, tp) = blocks(vectors)
        @test !occursin("state", td)
        @test occursin(r"array\[[^\]]+, T\] vector\[3\] state;", tp)
        @test occursin(r"matrix\[T, [^\]]+\] total;", tp)
    end

    # Two carried arrays of one `@plate for` scan: the data-only one stays in
    # transformed data, computed once; the one its parameter steps fill moves.
    mixed = @slic (; x0 = [0.7, 1.2], N = 2, T = 4, ys) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        @plate for i in 1:N
            @scan begin
                count[1] = x0[i]
                level[1] = x0[i]
                for t in 2:T
                    count[t] = count[t - 1] + 1.0
                    level[t] = level[t - 1] * keep + count[t]
                end
            end
            ys[i] ~ normal(level, 1.0)
        end
    end
    @test stanc_compiles(mixed)
    let (; td, tp) = blocks(mixed)
        @test occursin("matrix[T, N] count;", td)
        @test occursin("count[t, i] = (count[(t - 1), i] + 1.0);", td)
        @test !occursin("level", td)
        @test occursin("matrix[T, N] level;", tp)
        @test occursin("level[t, i] = ((level[(t - 1), i] * keep) + count[t, i]);", tp)
    end

    # Cells of different lengths. A step-local that reads only a lag and data is
    # loop scratch, as a parameter-dependent one is; an array filled from
    # another's lag is a transformed parameter too.
    xs2 = [[1.7, 0.5, 1.2, 0.4], [0.6, 1.8, 0.3, 0.9, 1.1, 0.5]]
    cs2 = [[0.0, 0.3, 3.5, 0.2], [0.0, 0.4, 0.6, 2.5, 0.3, 0.2]]
    ats = [[1, 2, 4], [2, 3, 6]]
    ys2 = [[1.9, 1.2, 0.8], [1.2, 1.9, 1.5]]
    zs2 = [[1.8, 2.6, 3.9], [2.7, 3.8, 6.0]]
    lagged = @slic (; xs = xs2, cs = cs2, ats, ys = ys2, zs = zs2) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(xs, cs, ats, ys, zs) do x, c, at, y, z
            @scan begin
                level[1] = x[1]
                acc[1] = x[1]
                for t in 2:length(x)
                    room = 0.5 * level[t - 1] + c[t]
                    level[t] = max(level[t - 1] * keep + x[t] - min(room, level[t - 1]), 0.0)
                    acc[t] = acc[t - 1] + level[t - 1]
                end
            end
            y ~ normal(level[at], 1.0)
            z ~ normal(acc[at], 1.0)
            nothing
        end
    end
    @test stanc_compiles(lagged)
    let (; td, tp) = blocks(lagged)
        @test !occursin("room", td)
        @test !occursin("] level;", td) && !occursin("] acc;", td)
        @test occursin("real loop_t_room = (", tp)
        @test occursin("vector[sum(level__pl_len)] level;", tp)
        @test occursin("vector[sum(acc__pl_len)] acc;", tp)
    end

    # A chain of lags: `w` reads the parameter, `v` only `w`'s lag and `u` only
    # `v`'s, each before the statement that fills the array it reads.
    chain = @slic (; x = xs[1], y = ys[1]) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        @scan begin
            u[1] = x[1]
            v[1] = x[1]
            w[1] = x[1]
            for t in 2:4
                u[t] = v[t - 1] + x[t]
                v[t] = 0.5 * w[t - 1]
                w[t] = w[t - 1] * keep
            end
        end
        y ~ normal(u, 1.0)
    end
    @test stanc_compiles(chain)
    let code = stan_code(chain), (; td, tp) = blocks(chain)
        @test !occursin(r"\] [uvw];", td)
        for a in ("u", "v", "w")
            @test occursin("vector[4] $a;", tp)
        end
        @test occursin("v[t] = (0.5 * w[(t - 1)]);", tp)
        @test !occursin("normal_rng(0, 1)", code)
    end

    # Control: a scan over data alone is computed once, in transformed data.
    data_only = @slic (; x = xs[1], y = ys[1]) begin
        sigma ~ exponential(1)
        @scan begin
            level[1] = x[1]
            for t in 2:4
                level[t] = 0.5 * level[t - 1] + x[t]
            end
        end
        y ~ normal(level, sigma)
    end
    @test stanc_compiles(data_only)
    let (; td, tp) = blocks(data_only)
        @test occursin("vector[4] level;", td)
        @test !occursin("level", tp)
    end
end

@testitem "slic: a scalar min or max of a real is Stan's fmin or fmax" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    m = @slic (; d = [0.5, 2.0], k = [1, 3], y = 0.3) begin
        b ~ normal(0, 1)
        a = min(d[1], b) + max(b, d[2]) + max(k[1], 2.5) + min(k[1], k[2])
        y ~ normal(a, 1.0)
    end
    @test stanc_compiles(m)
    tp = stan_block(stan_code(m), "transformed parameters")
    @test occursin("fmin(d[1], b)", tp)
    @test occursin("fmax(b, d[2])", tp)
    @test occursin("fmax(k[1], 2.5)", tp)
    # Two integers keep Stan's integer `min`.
    @test occursin("min(k[1], k[2])", tp)
    @test !occursin(" min(d", tp)
end

@testitem "slic: deterministic @scan densities and gradients match Julia references" tags=[:slic, :scan, :plate, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    normlpdf(x, m, s) = -0.5 * log(2pi) - log(s) - 0.5 * ((x - m) / s)^2
    logistic(b) = 1 / (1 + exp(-b))
    xs = [[0.9, 0.4, 1.1, 0.5], [1.6, 0.3, 0.7, 0.8]]
    caps = [[0.0, 0.6, 0.9, 0.3], [0.0, 0.2, 1.5, 0.4]]
    ys = [[1.0, 0.8, 1.2, 0.9], [1.7, 1.1, 1.0, 1.3]]
    cells = @slic (; xs, caps, ys) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(xs, caps, ys) do x, cap, y
            @scan begin
                level[1] = x[1]
                for t in 2:4
                    avail = level[t - 1] * (1 - keep) + x[t]
                    level[t] = avail - min(cap[t], avail)
                end
            end
            y ~ normal(level, 1.0)
            nothing
        end
    end
    # Plain Julia iteration, no SLIC.
    cells_ref(b) = normlpdf(b, 0, 1) + sum(zip(xs, caps, ys)) do (x, cap, y)
        level = x[1]
        lp = normlpdf(y[1], level, 1)
        for t in 2:4
            avail = level * (1 - logistic(b)) + x[t]
            level = avail - min(cap[t], avail)
            lp += normlpdf(y[t], level, 1)
        end
        lp
    end
    vys = [[1.1, 1.4, 1.9, 2.2], [0.8, 1.3, 1.6, 2.1]]
    start = [0.7, 1.2]; w = [0.3, 0.45, 0.25]
    vectors = @slic (; ys = vys, start, w, T = 4) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(ys, start) do y, s
            @scan begin
                state[1] = rep_vector(s, 3)
                total[1] = s * sum(w)
                for t in 2:T
                    state[t] = append_row(1.0, state[t - 1][1:2] .* keep)
                    total[t] = sum(w .* state[t])
                end
            end
            y ~ normal(total, 1.0)
            nothing
        end
    end
    vectors_ref(b) = normlpdf(b, 0, 1) + sum(zip(vys, start)) do (y, s)
        state = fill(s, 3)
        lp = normlpdf(y[1], sum(w .* state), 1)
        for t in 2:4
            state = [1.0, logistic(b) * state[1], logistic(b) * state[2]]
            lp += normlpdf(y[t], sum(w .* state), 1)
        end
        lp
    end
    xs2 = [[1.7, 0.5, 1.2, 0.4], [0.6, 1.8, 0.3, 0.9, 1.1, 0.5]]
    cs2 = [[0.0, 0.3, 3.5, 0.2], [0.0, 0.4, 0.6, 2.5, 0.3, 0.2]]
    ats = [[1, 2, 4], [2, 3, 6]]
    ys2 = [[1.9, 1.2, 0.8], [1.2, 1.9, 1.5]]
    zs2 = [[1.8, 2.6, 3.9], [2.7, 3.8, 6.0]]
    lagged = @slic (; xs = xs2, cs = cs2, ats, ys = ys2, zs = zs2) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        fit ~ plate(xs, cs, ats, ys, zs) do x, c, at, y, z
            @scan begin
                level[1] = x[1]
                acc[1] = x[1]
                for t in 2:length(x)
                    room = 0.5 * level[t - 1] + c[t]
                    level[t] = max(level[t - 1] * keep + x[t] - min(room, level[t - 1]), 0.0)
                    acc[t] = acc[t - 1] + level[t - 1]
                end
            end
            y ~ normal(level[at], 1.0)
            z ~ normal(acc[at], 1.0)
            nothing
        end
    end
    lagged_ref(b) = normlpdf(b, 0, 1) + sum(zip(xs2, cs2, ats, ys2, zs2)) do (x, c, at, y, z)
        level = [x[1]]; acc = [x[1]]
        for t in 2:length(x)
            room = 0.5 * level[t - 1] + c[t]
            push!(level, max(level[t - 1] * logistic(b) + x[t] - min(room, level[t - 1]), 0.0))
            push!(acc, acc[t - 1] + level[t - 1])
        end
        sum(normlpdf.(y, level[at], 1)) + sum(normlpdf.(z, acc[at], 1))
    end
    chain = @slic (; x = xs[1], y = ys[1]) begin
        b ~ normal(0, 1)
        keep = inv_logit(b)
        @scan begin
            u[1] = x[1]
            v[1] = x[1]
            w[1] = x[1]
            for t in 2:4
                u[t] = v[t - 1] + x[t]
                v[t] = 0.5 * w[t - 1]
                w[t] = w[t - 1] * keep
            end
        end
        y ~ normal(u, 1.0)
    end
    chain_ref(b) = begin
        x, y = xs[1], ys[1]
        u = [x[1]]; v = [x[1]]; w = [x[1]]
        for t in 2:4
            push!(u, v[t - 1] + x[t]); push!(v, 0.5 * w[t - 1]); push!(w, w[t - 1] * logistic(b))
        end
        normlpdf(b, 0, 1) + sum(normlpdf.(y, u, 1))
    end
    for (model, ref) in ((cells, cells_ref), (vectors, vectors_ref), (lagged, lagged_ref), (chain, chain_ref))
        p = instantiate(model)
        @test BridgeStan.param_unc_names(p.model) == ["b"]
        for b in (0.0, 0.35, -0.4)
            lp, grad = BridgeStan.log_density_gradient(p.model, [b]; propto=false, jacobian=false)
            @test lp ≈ ref(b)
            h = 1e-6
            @test grad[1] ≈ (ref(b + h) - ref(b - h)) / 2h rtol = 1e-6
        end
    end
end
