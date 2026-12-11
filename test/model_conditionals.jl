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
