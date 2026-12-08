"""
A `@scan` nested in another `@scan`'s recurrence: the outer scan promotes the
inner scan's carried arrays and stored locals to per-step storage over the
steps its recurrence runs (`matrix[3, S - 1] h` for `for s in 2:S`), and the
inner indices compose with that accessor into one assignable Stan variable
(`h[t, s - 1]`), as for a `@scan` in a `@plate for`. The inner recurrence may
read the outer array at a lag (`z[s - 1]`). Before, the two scans' discovery
probes both named their throwaway LHS `__loopprobe_1`, so the model failed with
"Sampling statement `__loopprobe_1 ~ ...` has LHS bound to a parameter-qualified
value" (todo `StanBlocks:scan-nested:scan-in-scan` `0n9q3wp`). The same
accessor composition fixes two other two-level shapes that failed: a
`@plate for` in a `@scan`, and a called submodel's `@scan` per step of a
`@scan` (stanc: "Left hand side of an assignment cannot have nested
multi-indexing"). A third level of annotated loops is refused by name.
"""
@testitem "slic: a @scan nests in another @scan's recurrence" tags=[:slic, :scan, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles

    # The inner trajectory feeds no likelihood: re-drawn in generated quantities.
    unread = @slic (; y=randn(3), S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @scan begin
                    h[1] ~ normal(0., 1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1] + z[s], 1.)
                    end
                end
            end
        end
        y ~ normal(z, 1.)
    end
    @test stanc_compiles(unread)
    let code = stan_code(unread)
        @test strip(stan_block(code, "parameters")) == "{\n    vector[S] z;\n}"
        gq = stan_block(code, "generated quantities")
        @test occursin("matrix[3, (S - 1)] h;", gq)
        @test occursin("h[1, (s - 1)] = normal_rng(0.0, 1.0);", gq)
        @test occursin("h[t, (s - 1)] = normal_rng((h[(t - 1), (s - 1)] + z[s]), 1.0);", gq)
    end

    # Coupled both ways: the inner recurrence reads the outer array at a lag, the
    # outer step reads the inner result, and the inner setup bounds only `h[1]`.
    coupled = @slic (; y=randn(3), S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                @scan begin
                    h[1] ~ exponential(1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1] + z[s-1], 1.)
                    end
                end
                z[s] ~ normal(z[s-1] + h[3], 1.)
            end
        end
        y ~ normal(z, 1.)
    end
    @test stanc_compiles(coupled)
    let code = stan_code(coupled)
        @test occursin("matrix<lower=h__lower>[3, (S - 1)] h;", stan_block(code, "parameters"))
        @test occursin("h__lower[1, (s - 1)] = 0.0;", stan_block(code, "transformed data"))
        mb = stan_block(code, "model")
        @test occursin("h[1, (s - 1)] ~ exponential(1.0);", mb)
        @test occursin("h[t, (s - 1)] ~ normal((h[(t - 1), (s - 1)] + z[(s - 1)]), 1.0);", mb)
        @test occursin("z[s] ~ normal((z[(s - 1)] + h[3, (s - 1)]), 1.0);", mb)
    end

    # An outer lag read inside the inner recurrence stays inline when its index
    # is step-invariant (`s - 1`): lifting it used to declare an int local in the
    # transformed-data copy of the loop only (`Identifier ... not in scope`).
    # A call over it is stored per outer step like any other inner local.
    lagged = @slic (; y=randn(4), S=4, T=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @scan begin
                    h[1] ~ normal(z[s-1], 1.)
                    for t in 2:T
                        h[t] ~ normal(h[t-1] * exp(z[s-1]) + z[s-1], 1.)
                    end
                end
            end
        end
        y ~ normal(z, 1.)
    end
    @test stanc_compiles(lagged)
    let gq = stan_block(stan_code(lagged), "generated quantities")
        @test occursin("matrix[T, (S - 1)] h;", gq)
        @test occursin("h[1, (s - 1)] = normal_rng(z[(s - 1)], 1.0);", gq)
        @test occursin("= exp(z[(s - 1)]);", gq)
    end

    # Non-centered inner steps: the stored locals are per outer step too.
    noncentered = @slic (; y=randn(3), S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @scan begin
                    e1 ~ std_normal()
                    h[1] = e1
                    for t in 2:3
                        e ~ std_normal()
                        h[t] = h[t-1] + z[s] + e
                    end
                end
            end
        end
        y ~ normal(z, 1.)
    end
    @test stanc_compiles(noncentered)
    let gq = stan_block(stan_code(noncentered), "generated quantities")
        @test occursin("vector[(S - 1)] e1;", gq)
        @test occursin("loop_t_e[(t - 1), (s - 1)] = std_normal_rng();", gq)
        @test occursin("h[t, (s - 1)] = (h[(t - 1), (s - 1)] + z[s] + loop_t_e[(t - 1), (s - 1)]);", gq)
    end

    # Prior-only: the whole nest is drawn in generated quantities.
    prior = @slic (; S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @scan begin
                    h[1] ~ normal(0., 1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1] + z[s], 1.)
                    end
                end
            end
        end
    end
    @test stanc_compiles(prior)
    let code = stan_code(prior)
        @test strip(stan_block(code, "parameters")) == "{\n}"
        @test occursin("h[t, (s - 1)] = normal_rng((h[(t - 1), (s - 1)] + z[s]), 1.0);",
            stan_block(code, "generated quantities"))
    end

    # The nest inside a called submodel takes the submodel's namespace.
    latent = @slic begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @scan begin
                    h[1] ~ normal(0., 1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1] + z[s], 1.)
                    end
                end
            end
        end
        return z
    end
    called = @slic (; y=randn(3), S=3) begin
        zz ~ latent(; S)
        y ~ normal(zz, 1.)
    end
    @test stanc_compiles(called)
    let gq = stan_block(stan_code(called), "generated quantities")
        @test occursin("matrix[3, (S - 1)] zz_h;", gq)
        @test occursin("zz_h[zz_t, (zz_s - 1)] = normal_rng((zz_h[(zz_t - 1), (zz_s - 1)] + zz_z[zz_s]), 1.0);", gq)
    end
end

@testitem "slic: a @plate for or a called submodel's @scan per step of a @scan" tags=[:slic, :scan, :plate, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles

    # Failed inside the tracer (`tracetype` not defined for `real[int]`).
    plated = @slic (; S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                @plate for k in 1:2
                    w[k] ~ normal(z[s-1], 1.)
                end
            end
        end
    end
    @test stanc_compiles(plated)
    let gq = stan_block(stan_code(plated), "generated quantities")
        @test occursin("matrix[2, (S - 1)] w;", gq)
        @test occursin("w[k, (s - 1)] = normal_rng(z[(s - 1)], 1.0);", gq)
    end

    # Emitted `hh_h[:, (s - 1)][t] = …`, which stanc refuses.
    latent = @slic begin
        @scan begin
            h[1] ~ normal(0., 1.)
            for t in 2:3
                h[t] ~ normal(h[t-1] + m, 1.)
            end
        end
        return h
    end
    stepped = @slic (; S=3) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                z[s] ~ normal(z[s-1], 1.)
                hh ~ latent(; m = z[s])
            end
        end
    end
    @test stanc_compiles(stepped)
    let gq = stan_block(stan_code(stepped), "generated quantities")
        @test occursin("loop_s_hh_h[1, (s - 1)] = normal_rng(0.0, 1.0);", gq)
        @test !occursin("][", gq)
    end
end

@testitem "slic: annotated loops nested three levels deep are refused by name" tags=[:slic, :scan, :plate, :regression] setup=[StanBlocksImports] begin
    refusal(build) = try
        stan_code(build())
        ""
    catch err
        sprint(showerror, err)
    end
    # Was `tracetype not defined for ::matrix[::int]`.
    nest = refusal(() -> @slic (; Y=randn(3, 2), S=3, J=2) begin
        @plate for j in 1:J
            @scan begin
                z[1] ~ normal(0., 1.)
                for s in 2:S
                    z[s] ~ normal(z[s-1], 1.)
                    @scan begin
                        h[1] ~ normal(0., 1.)
                        for t in 2:3
                            h[t] ~ normal(h[t-1] + z[s], 1.)
                        end
                    end
                end
            end
            Y[:, j] ~ normal(z, 1.)
        end
    end)
    @test occursin("annotated loops nest at most two levels deep", nest)
    @test occursin("(`@plate for` holding `@scan` holding `@scan`)", nest)
    @test !occursin("fold into one loop", nest)
    # Was mis-indexed Stan (`c[i][k] = …` for the element `c[i][k, j]`).
    plates = refusal(() -> @slic (; I=2, J=2, K=2) begin
        @plate for i in 1:I
            @plate for j in 1:J
                @plate for k in 1:K
                    c[k] ~ normal(0., 1.)
                end
            end
        end
    end)
    @test occursin("(`@plate for` holding `@plate for` holding `@plate for`)", plates)
    @test occursin("fold into one loop over both axes (`@plate for i in 1:I, j in 1:J`)", plates)
end

@testitem "slic: a @scan nested in a @scan has the reference density" tags=[:slic, :scan, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using LogDensityProblems
    import BridgeStan
    y = [0.3, -0.2, 0.5]
    S = 3
    coupled = @slic (; y, S) begin
        @scan begin
            z[1] ~ normal(0., 1.)
            for s in 2:S
                @scan begin
                    h[1] ~ exponential(1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1] + z[s-1], 1.)
                    end
                end
                z[s] ~ normal(z[s-1] + h[3], 1.)
            end
        end
        y ~ normal(z, 1.)
    end
    lnorm(x, mu) = -(x - mu)^2 / 2
    mktempdir() do dir
        cd(dir) do
            prob = stan_instantiate(coupled)
            @test LogDensityProblems.dimension(prob) == S + 3 * (S - 1)
            unc = BridgeStan.param_unc_names(prob.model)
            names = BridgeStan.param_names(prob.model)
            # Log density (with the Jacobian of `h[1, ·] = exp(·)`) up to a
            # constant, against a hand computation over the constrained values.
            hand(x) = begin
                c = BridgeStan.param_constrain(prob.model, x)
                v(n) = c[findfirst(==(n), names)]
                z = [v("z.$s") for s in 1:S]
                h = [v("h.$t.$s") for t in 1:3, s in 1:S-1]
                lp = lnorm(z[1], 0.)
                for s in 2:S
                    lp += -h[1, s-1] + log(h[1, s-1])
                    for t in 2:3
                        lp += lnorm(h[t, s-1], h[t-1, s-1] + z[s-1])
                    end
                    lp += lnorm(z[s], z[s-1] + h[3, s-1])
                end
                lp + sum(lnorm.(y, z))
            end
            a = [0.1, -0.3, -1.2, 0.4, 0.2, -0.5, 0.7, -0.1, 0.3]
            b = [-0.7, 0.4, 2.0, -0.2, 0.6, 0.1, -0.4, 0.5, -0.8]
            @test LogDensityProblems.logdensity(prob, a) - LogDensityProblems.logdensity(prob, b) ≈ hand(a) - hand(b)
            # `h[1, ·]` is the exp of its unconstrained coordinate, the rest the identity.
            c = BridgeStan.param_constrain(prob.model, a)
            for s in 1:S-1
                @test c[findfirst(==("h.1.$s"), names)] ≈ exp(a[findfirst(==("h.1.$s"), unc)])
                @test c[findfirst(==("h.2.$s"), names)] ≈ a[findfirst(==("h.2.$s"), unc)]
            end
        end
    end
end
