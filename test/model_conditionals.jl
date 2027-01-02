# A value conditional — the ternary `cond ? a : b` and the short-circuit
# `a && b` / `a || b` — is an expression in a `@slic` model body, as it already
# was in a `@deffun` body: it lowers to Stan's own operator, legal in every block,
# which evaluates and differentiates only the operand it selects. It stands
# wherever a value does: at model scope, in a plate cell, and in a scan step,
# where it is the step's scalar choice (snag `scan-step-local-f116f0d2`). It
# chooses a value, never whether a statement runs, and a lag read inside either
# branch still counts toward the scan's lag bounds (decision `1ntdzr8`).

@testitem "slic: a value conditional is an expression in model bodies, plate cells and scan steps" tags=[:slic, :plate, :scan, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    normlpdf(y, m, s) = -0.5 * log(2pi) - log(s) - 0.5 * abs2((y - m) / s)
    logistic(z) = inv(1 + exp(-z))
    refusal(m) = try
        stan_code(m); nothing
    catch e
        sprint(showerror, e)
    end

    # Model scope: a data-only choice (`&&` in its condition) is transformed
    # data; a parameter-dependent one (`||`) is computed where `mu` is in scope.
    y, g = [0.3, -0.2, 1.1], [1, 2, 1]
    top = @slic (; y, g) begin
        mu ~ normal(0, 1)
        w = g[1] == 1 && length(y) > 2 ? 0.5 : 1.5
        s = mu > 0 || mu < -1 ? 1.0 : 2.0
        y ~ normal(w * mu, s)
    end
    code = stan_code(top)
    @test occursin(r"w = \(\(\(?g\[1\] == 1\)? && \(?\w+\(y\) > 2\)?\) \? 0.5 : 1.5\)", stan_block(code, "transformed data"))
    @test !occursin("w =", stan_block(code, "model")) && !occursin("w =", stan_block(code, "transformed parameters"))
    @test occursin("? 1.0 : 2.0)", code)
    @test stanc_compiles(top)
    top_oracle(mu) = normlpdf(mu, 0, 1) + sum(normlpdf.(y, 0.5mu, mu > 0 || mu < -1 ? 1.0 : 2.0))

    # The reported shape: a scalar choice in a scan step inside a plate cell.
    # The condition reads the carried array, so steps take different branches.
    inflow = [[2.0, 0.3, 1.4, 0.2], [0.8, 2.0, 0.1, 0.7, 1.3]]
    demand = [[0.0, 0.4, 4.0, 0.1], [0.0, 0.2, 0.5, 3.0, 0.4]]
    total = [[2.1, 2.5, 3.6, 3.0], [1.0, 2.6, 2.4, 2.9, 3.8]]
    x = [-0.8, 0.1, 0.7, -0.3, 0.4]
    cells = @slic (; inflow, demand, total, x) begin
        b ~ normal(0, 1)
        hazard = inv_logit.(b .* x .- 2)
        @plate for i in eachindex(inflow)
            requested = 0.8 .* demand[i]
            @scan begin
                stock[1] = inflow[i][1] * (1 - hazard[1])
                for t in 2:length(inflow[i])
                    kept = stock[t - 1] * (1 - hazard[t])
                    asked = stock[t - 1] > 1.0 ? requested[t] : 0.5 * requested[t]
                    stock[t] = kept + inflow[i][t] - asked * kept / (1 + kept)
                end
            end
            total[i] ~ normal(stock, 1.0)
        end
    end
    @test occursin(" > 1.0) ? ", stan_code(cells))
    @test stanc_compiles(cells)
    branches = Set{Bool}()
    cells_oracle(b) = begin
        hazard = logistic.(b .* x .- 2)
        lp = normlpdf(b, 0, 1)
        for i in eachindex(inflow)
            stock = [inflow[i][1] * (1 - hazard[1])]
            for t in 2:length(inflow[i])
                kept = stock[t-1] * (1 - hazard[t])
                push!(branches, stock[t-1] > 1.0)
                asked = (stock[t-1] > 1.0 ? 0.8 : 0.4) * demand[i][t]
                push!(stock, kept + inflow[i][t] - asked * kept / (1 + kept))
            end
            lp += sum(normlpdf.(total[i], stock, 1.0))
        end
        lp
    end

    mktempdir() do dir
        cd(dir) do
            for (m, oracle, points) in ((top, top_oracle, (0.35, -0.4, -1.3)), (cells, cells_oracle, (0.0, 0.35, -0.4)))
                bm = stan_instantiate(m).model
                @test length(BridgeStan.param_unc_names(bm)) == 1
                for u in points
                    lp, grad = BridgeStan.log_density_gradient(bm, [u]; propto=false)
                    @test lp ≈ oracle(u) atol=1e-10
                    h = 1e-6
                    @test only(grad) ≈ (oracle(u + h) - oracle(u - h)) / 2h atol=1e-6
                end
            end
        end
    end
    @test branches == Set([true, false])   # both branches ran in the scan

    # It chooses a value, never whether a statement runs.
    sampled = @slic (; y) begin
        mu ~ normal(0, 1)
        z = mu > 0 ? (u ~ normal(0, 1)) : 0.0
        y ~ normal(mu + z, 1)
    end
    @test occursin("chooses a value", something(refusal(sampled), ""))
    # A statement `if` stays refused, and its message names the value form.
    branched = @slic (; y) begin
        mu ~ normal(0, 1)
        if mu > 0
            s = 1.0
        else
            s = 2.0
        end
        y ~ normal(mu, s)
    end
    msg = something(refusal(branched), "")
    @test occursin("`if` control flow is not supported", msg) && occursin("cond ? a : b", msg)
    # A branch's lag read still counts toward the scan's lag bounds: the
    # ternary cannot stand in for the scan's setup (decision `1ntdzr8`).
    guarded = @slic (; y, T = 3) begin
        r ~ normal(0, 1)
        @scan begin
            for t in 1:T
                z[t] = t == 1 ? 0.0 : r * z[t - 1]
            end
        end
        y ~ normal(z, 1)
    end
    @test occursin("reads before the setup", something(refusal(guarded), ""))
end

# A plate stores a comparison as a real, so that `X * high` works on its cells, and Stan takes only an
# integer as a condition (snag `stored-compariso-3cbbb1b7`).
@testitem "slic: a comparison that a plate stores is a condition where it is read" tags=[:slic, :plate, :scan, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    @deffun begin
        flag_if(c, u, v)::real = begin
            r = v
            if c
                r = u
            end
            return r
        end
        flag_int(c::int, u::real, v::real)::real = c ? u : v
        @inline flag_inline(c, u, v)::real = begin
            r = v
            if c
                r = u
            end
            r
        end
    end
    flagged = @slic begin
        positive = xi > 0
        return positive ? a : 2 * a
    end
    m = @slic begin
        a ~ std_normal()
        # The two reported forms. In the second, nothing in the conditions changes in the scan, so
        # they are computed once per cell. Stan can't store `x[i] > a` as an integer at all.
        named ~ plate(x) do xi
            large = xi > 0
            above = xi > a
            (large ? a : 2 * a) + (above ? a : 3 * a)
        end
        @plate for i in eachindex(x)
            @scan begin
                h[1] = a
                for t in 2:3
                    h[t] = h[t - 1] + (x[i] > 0 ? a : 2 * a) + (x[i] > a && x[t] > 0 ? 7 * a : a)
                end
            end
            moved[i] = h[3]
        end
        # In the plate that stores it, a flag is read as the Boolean that it is in Julia.
        reads ~ plate(x) do xi
            low = xi > 0
            high = xi > 1
            chosen = xi > -1 ? high : low
            at = low + 1
            s ~ flagged(; xi, a)
            (chosen && high || low ? a : 4 * a) + x[at] * a + flag_if(low, a, 5 * a) + flag_int(high, a, 6 * a) + flag_inline(low, a, 7 * a) + s
        end
        @scan begin
            on[1] = x[1] > 0
            kept[1] = a
            for t in 2:3
                on[t] = x[t] > 0
                step = on[t - 1] + 1
                kept[t] = (on[t - 1] ? kept[t - 1] : 8 * a) * x[step]
            end
        end
        @plate for i in eachindex(x)
            @plate for j in 1:n[i]
                beats[j] = x[j] > x[i]
                part[j] = beats[j] ? a : 2 * a
            end
            groups[i] = sum(part) + (beats[n[i]] ? a : 3 * a)
        end
        # Anywhere else it is a real, also for the products with a matrix, except as a condition.
        high ~ plate(x) do xi
            xi > 0
        end
        again ~ plate(high, x) do flag, xi
            copied = xi > 0.7 ? flag : high[1]
            (flag && xi > 0.7 ? a : 6 * a) + (copied ? a : 9 * a)
        end
        sign ~ plate(high) do flag
            2 * flag - 1
        end
        y ~ normal(named + 10.0 * moved + 100.0 * reads + 1000.0 * kept + groups + again + a * (X * high) + a * (X * sign), 1.0)
    end
    x, y, n, X = [1.0, -2.0, 0.5], [0.3, -0.1, 0.2], [2, 1, 3], [1.0 2.0 0.5; 0.5 -1.5 1.0; 3.0 0.25 2.0]
    instance = stan_instantiate(m(; x, y, n, X)).model
    means(a) = begin
        flags, kept = x .> 0, [a]
        foreach(t -> push!(kept, (flags[t-1] ? kept[t-1] : 8a) * x[flags[t-1]+1]), 2:3)
        map(eachindex(x)) do i
            low, high = x[i] > 0, x[i] > 1
            named = (low ? a : 2a) + (x[i] > a ? a : 3a)
            moved = a + sum((low ? a : 2a) + (x[i] > a && x[t] > 0 ? 7a : a) for t in 2:3)
            reads = ((x[i] > -1 ? high : low) && high || low ? a : 4a) + x[low+1] * a + (low ? a : 5a) + (high ? a : 6a) +
                (low ? a : 7a) + (low ? a : 2a)
            groups = sum(x[j] > x[i] ? a : 2a for j in 1:n[i]) + (x[n[i]] > x[i] ? a : 3a)
            again = (low && x[i] > 0.7 ? a : 6a) + ((x[i] > 0.7 ? low : flags[1]) ? a : 9a)
            named + 10moved + 100reads + 1000kept[i] + groups + again + a * sum(X[i, :] .* flags) + a * sum(X[i, :] .* (2 .* flags .- 1))
        end
    end
    density(a) = -0.5 * (a^2 + sum(abs2, y - means(a)) + 4log(2pi))
    for a in (0.6, -0.4, 1.7)   # `x[i] > a` differs between them
        value, gradient = BridgeStan.log_density_gradient(instance, [a]; propto=false)
        @test value ≈ density(a)
        @test only(gradient) ≈ (density(a + 1e-5) - density(a - 1e-5)) / 2e-5 rtol=1e-5
    end
end

@testitem "slic: a comparison that a nested plate stores is a condition" tags=[:slic, :plate, :submodel, :regression, :bridgestan] setup=[StanBlocksImports] begin
    import BridgeStan
    beats = @slic begin
        cells ~ plate(eta) do e
            e > w
        end
        return cells
    end
    named = @slic begin
        cells ~ plate(eta) do e
            large = e > w
            large ? a : 2 * a
        end
        return cells
    end
    m = @slic begin
        a ~ std_normal()
        entry ~ plate(k) do j
            v ~ beats(; eta=x, w=x[j])
            v[j] ? a : (v[1] ? 2 * a : 3 * a)
        end
        second ~ plate(k) do j
            v ~ beats(; eta=x, w=x[j])
            u = v
            (u[1] ? a : 2 * a) + sum(u) * a
        end
        inside ~ plate(k) do j
            v ~ named(; eta=x, w=x[j], a)
            sum(v) + v[j]
        end
        drawn ~ plate(k) do j
            v ~ beats(; eta=x, w=a)
            v[j] ? a : 5 * a
        end
        direct ~ plate(k) do j
            high ~ plate(x) do e
                e > x[j]
            end
            high[2] || high[3] ? a : 7 * a
        end
        y ~ normal(entry + 10.0 * second + 100.0 * inside + 1000.0 * drawn + 10000.0 * direct, 1.0)
    end
    x, y, k = [1.0, -2.0, 0.5], [0.3, -0.1, 0.2], [2, 1, 3]
    instance = stan_instantiate(m(; x, y, k)).model
    means(a) = map(k) do j
        above = x .> x[j]
        entry = above[j] ? a : above[1] ? 2a : 3a
        second = (above[1] ? a : 2a) + sum(above) * a
        inside = sum(f ? a : 2a for f in above) + (above[j] ? a : 2a)
        drawn = x[j] > a ? a : 5a
        direct = above[2] || above[3] ? a : 7a
        entry + 10second + 100inside + 1000drawn + 10000direct
    end
    density(a) = -0.5 * (a^2 + sum(abs2, y - means(a)) + 4log(2pi))
    for a in (0.6, -0.4, 1.7)   # `x[j] > a` differs between them
        @test BridgeStan.log_density(instance, [a]; propto=false) ≈ density(a)
    end
end
