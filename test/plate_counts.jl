"""
A plate count read off a container is spelled as data (snag
`per-cell-scan-le-8b202289`). Without `outer=`, a do-form plate counts its first
positional; `eachindex(x)`, a container clause `@plate for v in x` and an
explicit `outer=length(x)` count `x` too. Every top-level declaration and
transformed-data index table the plate emits is sized by that count, and Stan
admits only data there. For a parameter `lev::vector[n]` the count used to be
`num_elements(lev)` — a non-data size in `parameters`, out of scope in
`transformed data` — so the documented spelling transpiled and stanc rejected it.
It is now `lev`'s declared count `n`: the program is the one `outer=(n,)` emits.
"""
@testitem "slic: a plate counted off a parameter positional sizes its storage with data" tags=[:slic, :plate, :scan, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    ys = [[0.12, 0.31, 0.2], [-0.05, 0.1, 0.42], [0.3, -0.2, 0.05]]
    y3 = [0.1, 0.2, 0.3]
    same(a, b) = stan_code(a) == stan_code(b)

    # The reported shapes: a per-cell-length scan, latent and observed, in a
    # do-form plate whose first positional is a parameter.
    latent = @slic (; ys, n=3) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1); lev ~ normal(0, 1; n=n)
        res ~ plate(lev, ys) do l, y
            @scan begin
                h[1] ~ normal(l, 1)
                for t in 2:length(y)
                    h[t] ~ normal(phi * h[t-1], sigma)
                end
            end
            y ~ normal(h, 1)
            nothing
        end
    end
    latent_n = @slic (; ys, n=3) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1); lev ~ normal(0, 1; n=n)
        res ~ plate(lev, ys; outer=(n,)) do l, y
            @scan begin
                h[1] ~ normal(l, 1)
                for t in 2:length(y)
                    h[t] ~ normal(phi * h[t-1], sigma)
                end
            end
            y ~ normal(h, 1)
            nothing
        end
    end
    @test !occursin("num_elements(lev)", stan_code(latent))
    @test same(latent, latent_n)
    @test stanc_compiles(latent)

    observed = @slic (; ys, n=3) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1); lev ~ normal(0, 1; n=n)
        res ~ plate(lev, ys) do l, y
            @scan begin
                y[1] ~ normal(l, sigma)
                for t in 2:length(y)
                    y[t] ~ normal(l + phi * (y[t-1] - l), sigma)
                end
            end
        end
    end
    observed_n = @slic (; ys, n=3) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1); lev ~ normal(0, 1; n=n)
        res ~ plate(lev, ys; outer=(n,)) do l, y
            @scan begin
                y[1] ~ normal(l, sigma)
                for t in 2:length(y)
                    y[t] ~ normal(l + phi * (y[t-1] - l), sigma)
                end
            end
        end
    end
    @test !occursin("num_elements(lev)", stan_code(observed))
    @test same(observed, observed_n)
    @test stanc_compiles(observed)

    # No scan needed: a fresh cell parameter is declared in `parameters`.
    dense = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev, y3) do l, yi
            t ~ normal(l, 1); yi ~ normal(t, 1); t
        end
    end
    dense_n = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev, y3; outer=n) do l, yi
            t ~ normal(l, 1); yi ~ normal(t, 1); t
        end
    end
    @test same(dense, dense_n)
    @test stanc_compiles(dense)

    # Only parameter positionals, and a transformed parameter: the declared count.
    only_param = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev) do l
            t ~ normal(l, 1); t
        end
        y3 ~ normal(res, 1)
    end
    only_param_n = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev; outer=n) do l
            t ~ normal(l, 1); t
        end
        y3 ~ normal(res, 1)
    end
    @test same(only_param, only_param_n)
    @test stanc_compiles(only_param)
    explicit = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev; outer=length(lev)) do l
            t ~ normal(l, 1); t
        end
        y3 ~ normal(res, 1)
    end
    @test same(explicit, only_param_n)
    transformed = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        mu = 2.0 * lev
        res ~ plate(mu, y3) do m, yi
            t ~ normal(m, 1); yi ~ normal(t, 1); t
        end
    end
    @test !occursin("num_elements(mu)", stan_code(transformed))
    @test stanc_compiles(transformed)

    # The annotated loops: `eachindex(lev)`, a container clause, `2:length(lev)`.
    each = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        @plate for i in eachindex(lev)
            x[i] ~ normal(lev[i], 1)
        end
        y3 ~ normal(x, 1)
    end
    each_n = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        @plate for i in 1:n
            x[i] ~ normal(lev[i], 1)
        end
        y3 ~ normal(x, 1)
    end
    @test same(each, each_n)
    @test stanc_compiles(each)
    container = @slic (; n=3) begin
        lev ~ normal(0, 1; n=n)
        @plate for l in lev
            t ~ normal(l, 1)
        end
    end
    @test !occursin("num_elements(lev)", stan_code(container))
    @test stanc_compiles(container)
    scan = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        @scan begin
            h[1] ~ normal(lev[1], 1)
            for t in 2:length(lev)
                h[t] ~ normal(h[t-1] + lev[t], 1)
            end
        end
        y3 ~ normal(h, 1)
    end
    scan_n = @slic (; y3, n=3) begin
        lev ~ normal(0, 1; n=n)
        @scan begin
            h[1] ~ normal(lev[1], 1)
            for t in 2:n
                h[t] ~ normal(h[t-1] + lev[t], 1)
            end
        end
        y3 ~ normal(h, 1)
    end
    @test same(scan, scan_n)
    @test stanc_compiles(scan)

    # The declared count has a value, so a positional of another length is
    # refused at trace time, as it is under `outer=(n,)`.
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    ys4 = [[0.1, 0.2], [0.3], [0.4, 0.5], [0.6]]
    short = @slic (; ys4, n=3) begin
        lev ~ normal(0, 1; n=n)
        res ~ plate(lev, ys4) do l, y
            y ~ normal(l, 1)
            nothing
        end
    end
    @test occursin("`outer=(n,)` needs 3 cells, but positional `ys4` (param `y`) has 4 groups", errmsg(short))

    # A data positional keeps its own `length` spelling.
    data_first = @slic (; y3) begin
        res ~ plate(y3) do yi
            t ~ normal(0, 1); yi ~ normal(t, 1); t
        end
    end
    @test occursin("num_elements(y3)", stan_code(data_first))
    @test stanc_compiles(data_first)
end

@testitem "slic: ragged draws count a parameter-dependent local by its data shape" tags=[:slic, :plate, :ragged, :descriptor, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block

    @deffun begin
        @lhs @lpxf pair_draw_lpmf(y::int[n], left::vector[n], right::vector[n])::real =
            bernoulli_logit_lpmf(y, left - right)
        pair_draw_rng(left::vector[n], right::vector[n])::int[n] = begin
            out::int[n]
            for j in 1:n
                out[j] = bernoulli_logit_rng(left[j] - right[j])
            end
            out
        end
        pair_draw_rng(int[n], left::vector[n], right::vector[n])::int[n] = pair_draw_rng(left, right)
        selected_count(x::vector[n])::int = sum(x) > 0.0 ? n : 0
    end
    data = (; xs=[[1.5, 2.5], Float64[], [-0.75]], y=0.25)
    output(m, name) = only(o for o in stan_descriptor(m).outputs if o.name === name)

    # Both vectors set the same n for the missing integer response. Only
    # the values of shifted depend on b, so each draw has length(xs[i]).
    model = @slic data begin
        b ~ normal(0.0, 1.0)
        y ~ normal(b, 1.0)
        @plate for i in eachindex(xs)
            shifted = xs[i] .+ b
            baseline = rep_vector(0.0, length(shifted))
            flags[i] ~ pair_draw(shifted, baseline)
        end
    end
    traced = stan_model(model)
    code = stan_code(traced)
    @test stanc_check(code; warn_pedantic=false).ok
    @test occursin("pair_draw_int_rng(", stan_block(code, "generated quantities"))
    flags = output(traced, :flags)
    @test flags.kind === :generated_quantity
    @test flags.type === :int
    @test flags.segments == [2, 2, 3]
    rebound = traced(; xs=[Float64[], [0.2, 0.3, 0.1], [0.2]])
    @test output(rebound, :flags).segments == [0, 3, 4]

    # A direct cell result has no intermediate binding for the sized vector.
    direct = @slic data begin
        b ~ normal(0.0, 1.0)
        y ~ normal(b, 1.0)
        fitted ~ plate(xs) do x
            shifted = x .+ b
            rep_vector(b, num_elements(shifted))
        end
    end
    @test stanc_check(stan_code(direct); warn_pedantic=false).ok
    @test output(direct, :fitted).segments == [2, 2, 3]

    # Transformed data must allocate the ragged storage before b is known.
    dependent = @slic data begin
        b ~ normal(0.0, 1.0)
        y ~ normal(b, 1.0)
        fitted ~ plate(xs) do x
            shifted = x .+ b
            rep_vector(b, length(rep_vector(0.0, selected_count(shifted))))
        end
    end
    @test_throws "parameter-qualified size expression" stan_code(dependent)
end
