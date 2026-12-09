"""
A loop over the groups of ragged data that observes the same entry of every
group (`y[i][1] ~ …`: an inner vector of three-level data, or an element of
nested-vector data) has a pointwise likelihood with one log density per
observed entry (snag `pointwise-likeli-481f9d83`). Before, the inner-vector
form laid `y_likelihood` out like the data, one slot per inner vector, so every
entry no cell observes read NaN; the element form had no `y_likelihood` at all.
Now `y_likelihood` holds, for each group, one density per entry the model
observes of it, in the data's order. A base observed any other way as well
keeps the layout it had.
"""
@testitem "slic: observing the same entry of every ragged group gives one pointwise density per entry" tags=[:slic, :plate, :ragged, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    y3 = [[[0.5, -0.2], [1.1, 0.3]], [[-0.4, 0.9], [0.2, 0.2], [0.6, -1.0]]]
    shift = [[0.1, 0.3], [-0.2, 0.4]]
    y2 = [[0.3, -0.6], [1.0, 0.2, -0.1]]
    vectors = @slic (; y = y3, shift) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][1] ~ normal(mu .+ shift[i], 1)
        end
    end
    elements = @slic (; y = y2) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][1] ~ normal(mu, 1)
        end
    end
    for (m, n_gen) in ((vectors, "num_elements(y.1)"), (elements, "num_elements(y.1)"))
        gq = stan_block(stan_code(m), "generated quantities")
        @test occursin("vector[$n_gen] y_gen;", gq)
        @test stanc_compiles(m)
    end
    vgq = stan_block(stan_code(vectors), "generated quantities")
    @test occursin("vector[num_elements(y.3)] y_likelihood;", vgq)
    @test occursin(r"y_likelihood\[i\] = normal_lpdf\(y\.1\[", vgq)
    egq = stan_block(stan_code(elements), "generated quantities")
    @test occursin("vector[num_elements(y.2)] y_likelihood;", egq)
    @test occursin(r"y_likelihood\[i\] = normal_lpdf\(y\.1\[", egq)
    for (m, segments, groups) in ((vectors, [2, 4, 6, 8, 10], [2, 5]), (elements, [2, 5], nothing))
        d = stan_descriptor(m)
        @test :pointwise_loglik in Set(o.name for o in d.operations)
        out = Dict(o.name => o for o in d.outputs)
        @test (out[:y_likelihood].generative, out[:y_likelihood].source) == (:pointwise_loglik, :y)
        @test out[:y_likelihood].dims == (2,)
        @test (out[:y_likelihood].segments, out[:y_likelihood].groups) == (segments, groups)
        @test out[:y_gen].generative === :draw
    end

    # The do-form over the groups emits the same twins.
    elements_do = @slic (; y = y2) begin
        mu ~ normal(0, 1)
        y_cell ~ plate(y) do yi
            yi[1] ~ normal(mu, 1)
            nothing
        end
    end
    dgq = stan_block(stan_code(elements_do), "generated quantities")
    @test occursin("vector[num_elements(y.2)] y_likelihood;", dgq)
    vectors_do = @slic (; y = y3, shift) begin
        mu ~ normal(0, 1)
        y_cell ~ plate(y, shift) do yi, si
            yi[1] ~ normal(mu .+ si, 1)
            nothing
        end
    end
    vdgq = stan_block(stan_code(vectors_do), "generated quantities")
    @test occursin("vector[num_elements(y.3)] y_likelihood;", vdgq)
    @test stanc_compiles(vectors_do)

    # Two entries of every group: two densities per group, in the data's order,
    # whichever order the statements and loops observe them in.
    two = @slic (; y = y2) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][2] ~ normal(mu, 2)
        end
        @plate for i in eachindex(y)
            y[i][1] ~ normal(mu, 1)
        end
    end
    tgq = stan_block(stan_code(two), "generated quantities")
    @test occursin("vector[(2 * num_elements(y.2))] y_likelihood;", tgq)
    @test stanc_compiles(two)
    @test Dict(o.name => o for o in stan_descriptor(two).outputs)[:y_likelihood].dims == (4,)

    # The first entry as the seed of an observed scan over the rest keeps the
    # data's layout: one density per inner vector, every one observed.
    swept = @slic (; y = y3, shift) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                y[i][1] ~ normal(mu .+ shift[i], 1)
                for t in 2:length(y[i])
                    y[i][t] ~ normal(mu .+ 0.2 .* y[i][t-1], 1)
                end
            end
        end
    end
    sgq = stan_block(stan_code(swept), "generated quantities")
    @test occursin("vector[num_elements(y.2)] y_likelihood;", sgq)
    @test Dict(o.name => o for o in stan_descriptor(swept).outputs)[:y_likelihood].dims == (5,)
    @test stanc_compiles(swept)

    # Accepting `y[i][1] ~ …` in a `@plate for` does not admit `y[i][1] = …`:
    # SB models never mutate their data.
    @test_throws "writes to the data input `y`" stan_code(@slic (; y = y2) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][1] = mu
        end
    end)
end

"""
The per-entry densities are the observed entries' log densities, a vector
entry's margins summed, against an analytic reference; the model density is
unchanged.
"""
@testitem "slic: per-entry pointwise densities of ragged groups match references" tags=[:slic, :plate, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    normlpdf(x, m, s) = -0.5 * log(2pi) - log(s) - 0.5 * ((x - m) / s)^2
    gq(bm, th) = BridgeStan.param_constrain(bm, th; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(bm, 1))
    idx(bm, prefix) = findall(n -> startswith(n, prefix * "."), BridgeStan.param_names(bm; include_tp=true, include_gq=true))
    y3 = [[[0.5, -0.2], [1.1, 0.3]], [[-0.4, 0.9], [0.2, 0.2], [0.6, -1.0]]]
    shift = [[0.1, 0.3], [-0.2, 0.4]]
    y2 = [[0.3, -0.6], [1.0, 0.2, -0.1]]
    vectors = @slic (; y = y3, shift) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][1] ~ normal(mu .+ shift[i], 1)
        end
    end
    elements = @slic (; y = y2) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][1] ~ normal(mu, 1)
        end
    end
    two = @slic (; y = y2) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(y)
            y[i][2] ~ normal(mu, 2)
            y[i][1] ~ normal(mu, 1)
        end
    end
    mktempdir() do dir
        cd(dir) do
            bv, be, bt = (stan_instantiate(m).model for m in (vectors, elements, two))
            for mu in (0.35, -1.2)
                vl = [sum(normlpdf.(v[1], mu .+ s, 1)) for (v, s) in zip(y3, shift)]
                @test gq(bv, [mu])[idx(bv, "y_likelihood")] ≈ vl atol=1e-9
                @test BridgeStan.log_density(bv, [mu]; propto=false) ≈ normlpdf(mu, 0, 1) + sum(vl) atol=1e-9
                el = [normlpdf(v[1], mu, 1) for v in y2]
                @test gq(be, [mu])[idx(be, "y_likelihood")] ≈ el atol=1e-9
                @test BridgeStan.log_density(be, [mu]; propto=false) ≈ normlpdf(mu, 0, 1) + sum(el) atol=1e-9
                tl = reduce(vcat, [[normlpdf(v[1], mu, 1), normlpdf(v[2], mu, 2)] for v in y2])
                @test gq(bt, [mu])[idx(bt, "y_likelihood")] ≈ tl atol=1e-9
            end
            @test !any(isnan, gq(bv, [0.35])[idx(bv, "y_likelihood")])
        end
    end
end
