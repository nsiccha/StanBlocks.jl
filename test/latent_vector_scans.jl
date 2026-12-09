# A `@scan` whose carried array is not observed, latent or left out of the data
# (the prior-predictive twin of an observed scan), may have vector steps: each
# step is drawn or sampled whole, sized like its law's arguments (snag
# `observed-scan-wi-fdb54a0b`). At model scope and in a dense plate the array is
# `array[T] vector[K]` (one more leading axis per plate); when a plate cell's
# vectors have a per-cell length it is flat memory laid out as three-level data
# is: `segments` the ends of every step's vector, `groups` each cell's ends
# counted in steps.

@testitem "slic: a latent or omitted @scan's steps may be vectors" tags=[:slic, :scan, :plate, :ragged, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    flat(s) = replace(replace(s, r"\s+" => " "), "[ " => "[", " ]" => "]", "( " => "(", " )" => ")")
    outputs(m) = Dict(o.name => o for o in stan_descriptor(m).outputs)
    shift = [[0.2, -0.1], [0.3, 0.6, 0.1]]

    # The response spelled through the plate index and left out of the data.
    omitted = @slic (; shift, T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[i][1] ~ normal(mu .+ shift[i], 1)
                for t in 2:T
                    y[i][t] ~ normal(mu .+ 0.2 .* y[i][t-1], 1)
                end
            end
        end
    end
    # The same series spelled as the cell's own.
    omitted_cell = @slic (; shift, T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[1] ~ normal(mu .+ shift[i], 1)
                for t in 2:T
                    y[t] ~ normal(mu .+ 0.2 .* y[t-1], 1)
                end
            end
        end
    end
    code = stan_code(omitted)
    @test code == stan_code(omitted_cell)
    gq = flat(stan_block(code, "generated quantities"))
    @test occursin(r"y\[ragged_start\(\w+, ragged_start\(\w+, i\)\):ragged_end\(\w+, ragged_start\(\w+, i\)\)\] = normal_vector_rng\(", gq)
    @test occursin("(mu + (0.2 .* y[ragged_start(", gq)   # each step reads the previous step's draw
    @test stanc_compiles(omitted)
    y = outputs(omitted)[:y]
    @test (y.dims, y.segments, y.groups) == ((15,), [2, 4, 6, 9, 12, 15], [3, 6])

    # Latent, observed through its last step: the flat memory is a parameter.
    latent_cells = @slic (; shift, z = [[0.5, 0.1], [0.2, -0.3, 0.4]], T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                h[i][1] ~ normal(mu .+ shift[i], 1)
                for t in 2:T
                    h[i][t] ~ normal(mu .+ 0.2 .* h[i][t-1], 1)
                end
            end
            z[i] ~ normal(h[i][T], 1)
        end
    end
    code = stan_code(latent_cells)
    @test occursin(r"vector\[sum\(\w+\)\] h;", flat(stan_block(code, "parameters")))
    @test stanc_compiles(latent_cells)
    h = outputs(latent_cells)[:h]
    @test (h.generative, h.dims, h.segments, h.groups) == (:posterior, (15,), [2, 4, 6, 9, 12, 15], [3, 6])

    # Equal lengths: one `vector` per step, the plate's axis leading.
    dense = @slic (; shift = [0.2 0.3; -0.1 0.6], T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in 1:2
            @scan begin
                y[i][1] ~ normal(mu .+ shift[:, i], 1)
                for t in 2:T
                    y[i][t] ~ normal(mu .+ 0.2 .* y[i][t-1], 1)
                end
            end
        end
    end
    gq = flat(stan_block(stan_code(dense), "generated quantities"))
    @test occursin(r"array\[2, T\] vector\[\w+\] y;", gq)
    @test occursin(r"y\[i\]\[t\] = normal_vector_rng\(\w+, \(mu \+ \(0\.2 \.\* y\[i\]\[\(t - 1\)\]\)\), 1\);", gq)
    @test stanc_compiles(dense)
    @test outputs(dense)[:y].dims == (2, 3, 2)

    # At model scope, omitted and latent.
    series = @slic (; shift = [0.2, -0.1], T = 3) begin
        mu ~ normal(0, 1)
        @scan begin
            y[1] ~ normal(mu .+ shift, 1)
            for t in 2:T
                y[t] ~ normal(mu .+ 0.2 .* y[t-1], 1)
            end
        end
    end
    gq = flat(stan_block(stan_code(series), "generated quantities"))
    @test occursin(r"array\[T\] vector\[\w+\] y;", gq)
    @test occursin(r"y\[t\] = normal_vector_rng\(\w+, \(mu \+ \(0\.2 \.\* y\[\(t - 1\)\]\)\), 1\);", gq)
    @test stanc_compiles(series)
    @test outputs(series)[:y].dims == (3, 2)
    latent = @slic (; shift = [0.2, -0.1], T = 3, z = [0.5, 0.1]) begin
        mu ~ normal(0, 1)
        @scan begin
            h[1] ~ normal(mu .+ shift, 1)
            for t in 2:T
                h[t] ~ normal(mu .+ 0.2 .* h[t-1], 1)
            end
        end
        z ~ normal(h[T], 1)
    end
    code = stan_code(latent)
    @test occursin(r"array\[T\] vector\[\w+\] h;", flat(stan_block(code, "parameters")))
    @test occursin("z ~ normal(h[T], 1);", flat(stan_block(code, "model")))
    @test stanc_compiles(latent)
    @test (outputs(latent)[:h].generative, outputs(latent)[:h].dims) == (:posterior, (3, 2))

    # Scalar steps spelled through the plate index are the cell's series too.
    scalar = @slic (; a = [0.2, -0.4], T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(a)
            @scan begin
                y[i][1] ~ normal(mu + a[i], 1)
                for t in 2:T
                    y[i][t] ~ normal(mu + 0.2 * y[i][t-1], 1)
                end
            end
        end
    end
    scalar_cell = @slic (; a = [0.2, -0.4], T = 3) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(a)
            @scan begin
                y[1] ~ normal(mu + a[i], 1)
                for t in 2:T
                    y[t] ~ normal(mu + 0.2 * y[t-1], 1)
                end
            end
        end
    end
    @test stan_code(scalar) == stan_code(scalar_cell)
    @test stanc_compiles(scalar)
end

@testitem "slic: a latent or omitted vector-step @scan matches reference densities and draws" tags=[:slic, :scan, :plate, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using Random
    normlpdf(x, m, s) = -0.5 * log(2pi) - log(s) - 0.5 * ((x - m) / s)^2
    gq(bm, th, seed) = BridgeStan.param_constrain(bm, th; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(bm, seed))
    # Each output entry by its Stan name (`y.2.3.1`): the layout is checked by name.
    named(bm, th, seed) = Dict(zip(BridgeStan.param_names(bm; include_tp=true, include_gq=true), gq(bm, th, seed)))
    shift = [[0.2, -0.1], [0.3, 0.6, 0.1]]
    z = [[0.5, 0.1], [0.2, -0.3, 0.4]]
    T = 3
    # The per-cell step means of a trajectory `steps[t]` (vectors).
    law(steps, mu, first) = [t == 1 ? mu .+ first : mu .+ 0.2 .* steps[t-1] for t in eachindex(steps)]
    # Prior-predictive draws with a vanishing noise scale follow the means.
    s = 1e-9
    omitted = @slic (; shift, T, s) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                y[i][1] ~ normal(mu .+ shift[i], s)
                for t in 2:T
                    y[i][t] ~ normal(mu .+ 0.2 .* y[i][t-1], s)
                end
            end
        end
    end
    dense = @slic (; shift = reduce(hcat, [shift[1], shift[2][1:2]]), T, s) begin
        mu ~ normal(0, 1)
        @plate for i in 1:2
            @scan begin
                y[i][1] ~ normal(mu .+ shift[:, i], s)
                for t in 2:T
                    y[i][t] ~ normal(mu .+ 0.2 .* y[i][t-1], s)
                end
            end
        end
    end
    series = @slic (; shift = shift[2], T, s) begin
        mu ~ normal(0, 1)
        @scan begin
            y[1] ~ normal(mu .+ shift, s)
            for t in 2:T
                y[t] ~ normal(mu .+ 0.2 .* y[t-1], s)
            end
        end
    end
    latent_cells = @slic (; shift, z, T) begin
        mu ~ normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                h[i][1] ~ normal(mu .+ shift[i], 1)
                for t in 2:T
                    h[i][t] ~ normal(mu .+ 0.2 .* h[i][t-1], 1)
                end
            end
            z[i] ~ normal(h[i][T], 1)
        end
    end
    latent = @slic (; shift = shift[2], T, z = z[2]) begin
        mu ~ normal(0, 1)
        @scan begin
            h[1] ~ normal(mu .+ shift, 1)
            for t in 2:T
                h[t] ~ normal(mu .+ 0.2 .* h[t-1], 1)
            end
        end
        z ~ normal(h[T], 1)
    end
    # The joint density of trajectories `hs[i][t]` and the observations of their last step.
    lp(mu, hs, firsts, zs) = normlpdf(mu, 0, 1) + sum(eachindex(hs)) do i
        m = law(hs[i], mu, firsts[i])
        sum(t -> sum(normlpdf.(hs[i][t], m[t], 1)), 1:T) + sum(normlpdf.(zs[i], hs[i][T], 1))
    end
    mktempdir() do dir
        cd(dir) do
            # Flat memory: cell by cell, step by step, each step's vector contiguous.
            bm = stan_instantiate(omitted).model
            @test BridgeStan.param_unc_num(bm) == 0
            for seed in (1, 2)
                d = named(bm, Float64[], seed)
                flatv = [d["y.$k"] for k in 1:15]
                ends = [2, 4, 6, 9, 12, 15]
                steps = [[flatv[(k == 1 ? 1 : ends[k-1] + 1):ends[k]] for k in 3(i-1)+1:3i] for i in 1:2]
                for i in 1:2
                    @test steps[i] ≈ law(steps[i], d["mu"], shift[i]) atol=1e-6
                end
            end
            @test named(bm, Float64[], 1)["y.1"] != named(bm, Float64[], 2)["y.1"]

            bm = stan_instantiate(dense).model
            d = named(bm, Float64[], 1)
            for i in 1:2
                steps = [[d["y.$i.$t.$j"] for j in 1:2] for t in 1:T]
                @test steps ≈ law(steps, d["mu"], shift[i][1:2]) atol=1e-6
            end

            bm = stan_instantiate(series).model
            d = named(bm, Float64[], 1)
            steps = [[d["y.$t.$j"] for j in 1:3] for t in 1:T]
            @test steps ≈ law(steps, d["mu"], shift[2]) atol=1e-6

            # Latent: the unconstrained vector is `mu`, then the trajectory.
            bm = stan_instantiate(latent_cells).model
            names = BridgeStan.param_unc_names(bm)
            @test names == ["mu"; ["h.$k" for k in 1:15]]
            rng = Xoshiro(7)
            for _ in 1:2
                th = randn(rng, 16)
                ends = [0, 2, 4, 6, 9, 12, 15]
                hs = [[th[1 .+ (ends[k]+1:ends[k+1])] for k in 3(i-1)+1:3i] for i in 1:2]
                @test BridgeStan.log_density(bm, th; propto=false) ≈ lp(th[1], hs, shift, z) atol=1e-9
            end

            # `array[T] vector[3] h`: the point is placed by its constrained names.
            bm = stan_instantiate(latent).model
            names = BridgeStan.param_names(bm)
            @test sort(names) == sort(["mu"; ["h.$t.$j" for t in 1:T for j in 1:3]])
            for _ in 1:2
                v = Dict(zip(names, randn(rng, 10)))
                th = BridgeStan.param_unconstrain(bm, [v[n] for n in names])
                hs = [[[v["h.$t.$j"] for j in 1:3] for t in 1:T]]
                @test BridgeStan.log_density(bm, th; propto=false) ≈ lp(v["mu"], hs, [shift[2]], [z[2]]) atol=1e-9
            end
        end
    end
end
