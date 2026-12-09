"""
An annotated `@scan` inside a called `@slic` submodel (snag
`scan-inside-call-2ea17cef`). Its carried arrays are declared at the root under
the submodel's namespace (`hh_h`), and the submodel's own spelling (`h`) names
them in the setup, the lag reads and after the loop (`return h`). The three
modes behave as at model scope: fitted, prior-only (the whole block is a
generated-quantities simulation) and cross-validation. Called per `@plate`
cell, the enclosing plate collects each cell's trajectory. Before this, the
setup refused (`Indexed sampling h[…] ~ … needs h to be declared first`).
"""
@testitem "slic: a latent @scan runs inside a called submodel" tags=[:slic, :scan, :plate, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    import StanBlocks.stan: maybecv
    latent = @slic begin
        @scan begin
            h[1] ~ normal(0, sigma)
            for t in 2:n
                h[t] ~ normal(phi * h[t-1], sigma)
            end
        end
        return h
    end
    called(data; observe=true) = observe ? @slic(data, begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        hh ~ latent(; n = 5, phi, sigma)
        y ~ normal(hh, 1.0)
    end) : @slic(data, begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        hh ~ latent(; n = 5, phi, sigma)
    end)
    y = randn(5)
    code = stan_code(called((; y)))
    @test occursin("vector[5] hh_h;", stan_block(code, "parameters"))
    @test !occursin("loopprobe", code)
    @test occursin("vector[5] hh = hh_h;", stan_block(code, "transformed parameters"))
    mb = stan_block(code, "model")
    @test occursin("hh_h[1] ~ normal(0, sigma);", mb)
    @test occursin("hh_h[hh_t] ~ normal((phi * hh_h[(hh_t - 1)]), sigma);", mb)
    @test occursin("y ~ normal(hh, 1.0);", mb)
    @test stanc_compiles(called((; y)))

    prior = called((;); observe=false)
    pcode = stan_code(prior)
    @test strip(stan_block(pcode, "parameters")) == "{\n}"
    @test occursin("hh_h[hh_t] = normal_rng((phi * hh_h[(hh_t - 1)]), sigma);", stan_block(pcode, "generated quantities"))
    @test stanc_compiles(prior)

    held = called((; y = maybecv(:y, y)))
    hcode = stan_code(held)
    @test !occursin("y ~", stan_block(hcode, "model"))
    @test occursin("hh_h[hh_t] ~ normal(", stan_block(hcode, "model"))
    @test stanc_compiles(held)

    # Called per plate cell: the plate collects each cell's trajectory.
    percell(data; observe=true) = observe ? @slic(data, begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            hp ~ latent(; n = 5, phi, sigma)
            Y[:, p] ~ normal(hp, 1.0)
        end
    end) : @slic(data, begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            hp ~ latent(; n = 5, phi, sigma)
        end
    end)
    fitted = percell((; Y = randn(5, 3)))
    code = stan_code(fitted)
    @test occursin("matrix[5, 3] loop_p_hp_h;", stan_block(code, "parameters"))
    @test occursin("loop_p_hp_h[loop_p_hp_t, p] ~ normal((phi * loop_p_hp_h[(loop_p_hp_t - 1), p]), sigma);",
        stan_block(code, "model"))
    @test stanc_compiles(fitted)
    pprior = percell((;); observe=false)
    @test strip(stan_block(stan_code(pprior), "parameters")) == "{\n}"
    @test stanc_compiles(pprior)
    # A per-cell length: the trajectories are the plate's flat memory.
    ragged = @slic (; T = [3, 4, 2], obs = [randn(3), randn(4), randn(2)]) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            hp ~ latent(; n = T[p], phi, sigma)
            obs[p] ~ normal(hp, 0.5)
        end
    end
    code = stan_code(ragged)
    @test occursin("vector[sum(loop_p_hp_h__pl_len)] loop_p_hp_h;", stan_block(code, "parameters"))
    @test occursin("loop_p_hp_h[ragged_start(loop_p_hp_h__pl_end, p)] ~ normal(0, sigma);",
        stan_block(code, "model"))
    @test stanc_compiles(ragged)

    # Non-centered, with per-step locals: at model scope and per cell.
    noncentered = @slic begin
        @scan begin
            e1 ~ std_normal()
            h[1] = e1
            for t in 2:n
                eps ~ std_normal()
                h[t] = phi * h[t-1] + s * eps
            end
        end
        return h
    end
    top = @slic (; y = randn(5)) begin
        phi ~ uniform(-1, 1); s ~ exponential(1)
        hh ~ noncentered(; n = 5, phi, s)
        y ~ normal(hh, 1.0)
    end
    code = stan_code(top)
    @test occursin("vector[(5 - 1)] hh_loop_t_eps;", stan_block(code, "parameters"))
    @test occursin("hh_h[hh_t] = ((phi * hh_h[(hh_t - 1)]) + (s * hh_loop_t_eps[(hh_t - 1)]));",
        stan_block(code, "transformed parameters"))
    @test stanc_compiles(top)
    cells = @slic (; Y = randn(5, 3)) begin
        phi ~ uniform(-1, 1); s ~ exponential(1)
        @plate for p in 1:3
            hp ~ noncentered(; n = 5, phi, s)
            Y[:, p] ~ normal(hp, 1.0)
        end
    end
    code = stan_code(cells)
    @test occursin("matrix[(5 - 1), 3] loop_p_hp_loop_t_eps;", stan_block(code, "parameters"))
    @test occursin("loop_p_hp_loop_t_eps[(loop_p_hp_t - 1), p] ~ std_normal();", stan_block(code, "model"))
    @test stanc_compiles(cells)
    lengths = @slic (; T = [3, 4, 2], obs = [randn(3), randn(4), randn(2)]) begin
        phi ~ uniform(-1, 1); s ~ exponential(1)
        @plate for p in 1:3
            hp ~ noncentered(; n = T[p], phi, s)
            obs[p] ~ normal(hp, 0.5)
        end
    end
    @test stanc_compiles(lengths)
end

"""
An observed `@scan` inside a called submodel observes the CALLER's data: a
keyword bound to a data variable (`obs = y`), a column (`obs = Y[:, p]`) or a
nested-vector group (`obs = ys[p]`) is observed exactly as the same scan written
in the caller (`y[t]`, `Y[t, p]`, `ys[p][t]`): the trajectory is `y_gen` /
`Y_gen` / `ys_gen` and the likelihood `y_likelihood` / … , both twins of the
caller's data. Before this, the observation's metadata went to a new data
variable `<lhs>_obs` instead of `y` (an indexed observation of a keyword then
observed `node_obs[2]`), and the scan failed to trace. Unbound, the keyword is
an ordinary latent array: the prior-predictive trajectory.
"""
@testitem "slic: an observed @scan in a called submodel observes the caller's data" tags=[:slic, :scan, :plate, :ragged, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    import StanBlocks.stan: maybecv
    stream = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                obs[t] ~ normal(mu[t] + phi * (obs[t-1] - mu[t-1]), sigma)
            end
        end
    end
    called(data) = @slic data begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        node ~ stream(; obs = y, mu, n = 5, phi, sigma)
    end
    inline(data) = @slic data begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @scan begin
            y[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for node_t in 2:5
                y[node_t] ~ normal(mu[node_t] + phi * (y[node_t-1] - mu[node_t-1]), sigma)
            end
        end
    end
    y = randn(5); mu = randn(5)
    for data in ((; y, mu), (; y = maybecv(:y, y), mu))
        @test stan_code(called(data)) == stan_code(inline(data))
        @test stanc_compiles(called(data))
    end
    d = stan_descriptor(called((; y, mu)))
    @test Set(o.name for o in d.operations) == Set([:transpile, :instantiate, :fit, :predict, :pointwise_loglik])
    roles = Dict(o.name => (o.generative, o.source, o.dims) for o in d.outputs)
    @test roles[:y_gen] == (:draw, :y, (5,))
    @test roles[:y_likelihood] == (:pointwise_loglik, :y, (5,))
    @test Set(o.name for o in stan_descriptor(called((; y = maybecv(:y, y), mu))).operations) ==
        Set([:transpile, :instantiate, :predict, :pointwise_loglik])

    # Unbound, the keyword is a latent array: the prior-predictive trajectory.
    unbound = @slic (; mu) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        node ~ stream(; mu, n = 5, phi, sigma)
    end
    ucode = stan_code(unbound)
    @test strip(stan_block(ucode, "parameters")) == "{\n}"
    @test occursin("node_obs[node_t] = normal_rng(", stan_block(ucode, "generated quantities"))
    @test stanc_compiles(unbound)

    # A plain indexed observation of a keyword observes the caller's `y`.
    pair = @slic begin
        m ~ normal(0, 1)
        obs[1] ~ normal(m, 1)
        obs[2] ~ normal(m, 2)
    end
    pcode = stan_code(@slic (; y = randn(2)) begin
        node ~ pair(; obs = y)
    end)
    @test !occursin("node_obs", pcode)
    @test occursin("y[2] ~ normal(node_m, 2);", stan_block(pcode, "model"))
    @test occursin("y_gen[2] = normal_rng(node_m, 2);", stan_block(pcode, "generated quantities"))

    # Called per plate cell: a column of a matrix, and a nested-vector group.
    dense = @slic (; Y = randn(5, 3), M = randn(5, 3)) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            node ~ stream(; obs = Y[:, p], mu = M[:, p], n = 5, phi, sigma)
        end
    end
    code = stan_code(dense)
    @test occursin("Y[loop_p_node_t, p] ~ normal(", stan_block(code, "model"))
    gq = stan_block(code, "generated quantities")
    @test occursin("matrix[Y_m, Y_n] Y_gen;", gq)
    @test occursin("matrix[Y_m, Y_n] Y_likelihood;", gq)
    @test occursin("Y_gen[(loop_p_node_t - 1), p]", gq)
    @test stanc_compiles(dense)
    roles = Dict(o.name => (o.generative, o.source, o.dims) for o in stan_descriptor(dense).outputs)
    @test roles[:Y_gen] == (:draw, :Y, (5, 3))
    @test roles[:Y_likelihood] == (:pointwise_loglik, :Y, (5, 3))

    ys = [randn(3), randn(4), randn(2)]; mus = [randn(3), randn(4), randn(2)]
    grouped(data) = @slic data begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            node ~ stream(; obs = ys[p], mu = mus[p], n = length(ys[p]), phi, sigma)
        end
    end
    g = grouped((; ys, mus))
    code = stan_code(g)
    @test occursin(r"ys\.1\[ragged_start\(ys\.2, p\)\] ~ normal\(", stan_block(code, "model"))
    gq = stan_block(code, "generated quantities")
    @test occursin("vector[num_elements(ys.1)] ys_gen;", gq)
    @test occursin("vector[num_elements(ys.1)] ys_likelihood;", gq)
    @test stanc_compiles(g)
    d = stan_descriptor(g)
    @test Set(o.name for o in d.operations) == Set([:transpile, :instantiate, :fit, :predict, :pointwise_loglik])
    out = Dict(o.name => o for o in d.outputs)
    @test (out[:ys_gen].generative, out[:ys_gen].source, out[:ys_gen].segments) == (:draw, :ys, [3, 7, 9])
    @test (out[:ys_likelihood].generative, out[:ys_likelihood].segments) == (:pointwise_loglik, [3, 7, 9])
    held = grouped((; ys = maybecv(:ys, ys), mus))
    @test !occursin("~ normal((", stan_block(stan_code(held), "model"))
    @test Set(o.name for o in stan_descriptor(held).operations) == Set([:transpile, :instantiate, :predict, :pointwise_loglik])
    @test stanc_compiles(held)

    # Irregular time gaps: an integer step local over a per-subject group is
    # data, computed once in transformed data, as in the caller's spelling.
    gapped = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                k = time[t] - time[t-1]
                obs[t] ~ normal(mu[t] + phi^k * (obs[t-1] - mu[t-1]), sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
            end
        end
    end
    days = [[1, 2, 4], [1, 3, 4, 7], [2, 5]]
    g = @slic (; ys, mus, days) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in eachindex(ys)
            node ~ gapped(; obs = ys[p], mu = mus[p], time = days[p], n = length(ys[p]), phi, sigma)
        end
    end
    code = stan_code(g)
    @test occursin("array[sum(loop_p_node_loop_t_k__pl_len)] int loop_p_node_loop_t_k;",
        stan_block(code, "transformed data"))
    @test stanc_compiles(g)
    @test Set(o.name for o in stan_descriptor(g).operations) == Set([:transpile, :instantiate, :fit, :predict, :pointwise_loglik])

    # Anything else has no trajectory to simulate: say what to bind instead.
    err = try
        stan_code(@slic (; Y = randn(3, 5)) begin
            phi ~ uniform(-1, 1); sigma ~ exponential(1)
            node ~ stream(; obs = Y[1, :], mu = rep_vector(0.0, 5), n = 5, phi, sigma)
        end)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing && occursin("`obs` is observed and read back, so it must name data", err)
end

"""
A plate cell receives its group of nested-vector data as a parameter
(`plate(ys) do y`, `@plate for y in ys`). Passed to a called submodel's
observed `@scan` (`obs = y`), it observes `ys` as `obs = ys[p]` does: the twins
are `ys_gen` / `ys_likelihood` with the data's `segments`, and the parameter may
share the data's name. An `EachCol(Y)` cell's column is observed as
`obs = Y[:, p]`. Before snag `submodel-scan-ob-50a09edb` the keyword refused
(`obs` is observed and read back, so it must name data …): the group reaches
the submodel as the flat-memory slice
`ys.mem[ragged_start(ys.ends, i):ragged_end(ys.ends, i)]`, the column as
`col(Y, i)`. A slice of that
memory that is not one group is not observed as a group: before the same snag,
`ys.mem[1:2] ~ …` emitted `ys_likelihood[nothing] = …`, which stanc rejects.
"""
@testitem "slic: a plate cell's nested-vector group is observed through a called submodel" tags=[:slic, :scan, :plate, :ragged, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    import StanBlocks.stan: maybecv
    stream = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                obs[t] ~ normal(mu[t] + phi * (obs[t-1] - mu[t-1]), sigma)
            end
        end
    end
    ys = [randn(3), randn(4), randn(2)]; mus = [randn(3), randn(4), randn(2)]
    sliced(data) = @slic data begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        cells ~ plate(ys, mus) do y, m
            node ~ stream(; obs = y, mu = m, n = length(y), phi, sigma)
        end
    end
    s = sliced((; ys, mus))
    code = stan_code(s)
    mb = stan_block(code, "model")
    @test occursin("ys.1[ragged_start(ys.2, plate_i__pl_1)] ~ normal(", mb)
    @test occursin("ys.1[((ragged_start(ys.2, plate_i__pl_1) + cells_node_t) - 1)] ~ normal(", mb)
    gq = stan_block(code, "generated quantities")
    @test occursin("vector[num_elements(ys.1)] ys_gen;", gq)
    @test occursin("vector[num_elements(ys.1)] ys_likelihood;", gq)
    @test !occursin("cells_node_obs", code)
    @test stanc_compiles(s)
    d = stan_descriptor(s)
    @test Set(o.name for o in d.operations) == Set([:transpile, :instantiate, :fit, :predict, :pointwise_loglik])
    out = Dict(o.name => o for o in d.outputs)
    @test (out[:ys_gen].generative, out[:ys_gen].source, out[:ys_gen].segments) == (:draw, :ys, [3, 7, 9])
    @test (out[:ys_likelihood].generative, out[:ys_likelihood].segments) == (:pointwise_loglik, [3, 7, 9])

    # The parameters may shadow the data they slice.
    shadowed = @slic (; ys, mus) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        cells ~ plate(ys, mus) do ys, mus
            node ~ stream(; obs = ys, mu = mus, n = length(ys), phi, sigma)
        end
    end
    @test stan_code(shadowed) == code

    # Held out, the densities drop and both twins stay.
    held = sliced((; ys = maybecv(:ys, ys), mus))
    @test !occursin("~ normal((", stan_block(stan_code(held), "model"))
    @test Set(o.name for o in stan_descriptor(held).operations) == Set([:transpile, :instantiate, :predict, :pointwise_loglik])
    @test stanc_compiles(held)

    # The `@plate for y in ys` container clause passes the same group.
    contained = @slic (; ys) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for y in ys
            node ~ stream(; obs = y, mu = rep_vector(0.0, length(y)), n = length(y), phi, sigma)
        end
    end
    ccode = stan_code(contained)
    @test occursin("vector[num_elements(ys.1)] ys_gen;", stan_block(ccode, "generated quantities"))
    @test stanc_compiles(contained)
    out = Dict(o.name => o for o in stan_descriptor(contained).outputs)
    @test (out[:ys_gen].generative, out[:ys_gen].source, out[:ys_gen].segments) == (:draw, :ys, [3, 7, 9])

    # An `EachCol(Y)` cell's column (`col(Y, i)`) is observed as `Y[:, i]`.
    columns = @slic (; Y = randn(5, 3), M = randn(5, 3)) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        cells ~ plate(EachCol(Y), EachCol(M)) do y, m
            node ~ stream(; obs = y, mu = m, n = 5, phi, sigma)
        end
    end
    kcode = stan_code(columns)
    @test occursin("Y[cells_node_t, plate_i__pl_1] ~ normal(", stan_block(kcode, "model"))
    @test occursin("matrix[Y_m, Y_n] Y_gen;", stan_block(kcode, "generated quantities"))
    @test stanc_compiles(columns)
    roles = Dict(o.name => (o.generative, o.source, o.dims) for o in stan_descriptor(columns).outputs)
    @test roles[:Y_gen] == (:draw, :Y, (5, 3))
    @test roles[:Y_likelihood] == (:pointwise_loglik, :Y, (5, 3))

    # A slice of the flat memory that is not one group is not a group.
    err = try
        stan_code(@slic (; ys) begin
            phi ~ uniform(-1, 1); sigma ~ exponential(1)
            node ~ stream(; obs = ys.mem[ragged_start(ys.ends, 1):4], mu = rep_vector(0.0, 4), n = 4, phi, sigma)
        end)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err !== nothing && occursin("`obs` is observed and read back, so it must name data", err)
    for flat in (@slic((; ys), begin
                    mu ~ normal(0, 1)
                    ys.mem[1:2] ~ normal(mu, 1)
                 end),
                 @slic((; ys), begin
                    mu ~ normal(0, 1)
                    ys.mem[ragged_start(ys.ends, 1):4] ~ normal(mu, 1)
                 end))
        fcode = stan_code(flat)
        @test !occursin("ys_likelihood", fcode)
        @test occursin("~ normal(mu, 1);", stan_block(fcode, "model"))
        @test stanc_compiles(flat)
    end
end

"""
The called submodel's observed scan evaluates the same density as the scan
written in the caller, at model scope and per plate cell over nested-vector
groups (also when the cell passes its group, or an `EachCol` column, as a
do-block parameter), and its `ys_likelihood` sums to it.
"""
@testitem "slic: an observed @scan in a called submodel matches the inline density" tags=[:slic, :scan, :plate, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using Random
    Random.seed!(11)
    stream = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                obs[t] ~ normal(mu[t] + phi * (obs[t-1] - mu[t-1]), sigma)
            end
        end
    end
    ys = [randn(3), randn(5), randn(2)]; mus = [randn(3), randn(5), randn(2)]
    called = @slic (; ys, mus) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            node ~ stream(; obs = ys[p], mu = mus[p], n = length(ys[p]), phi, sigma)
        end
    end
    inline = @slic (; ys, mus) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        @plate for p in 1:3
            @scan begin
                ys[p][1] ~ normal(mus[p][1], sigma / sqrt(1 - phi^2))
                for t in 2:length(ys[p])
                    ys[p][t] ~ normal(mus[p][t] + phi * (ys[p][t-1] - mus[p][t-1]), sigma)
                end
            end
        end
    end
    # The cell's group as a do-block parameter (snag `submodel-scan-ob-50a09edb`).
    sliced = @slic (; ys, mus) begin
        phi ~ uniform(-1, 1); sigma ~ exponential(1)
        cells ~ plate(ys, mus) do y, m
            node ~ stream(; obs = y, mu = m, n = length(y), phi, sigma)
        end
    end
    gq(bm, th, seed) = BridgeStan.param_constrain(bm, th; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(bm, seed))
    idx(bm, prefix) = findall(n -> startswith(n, prefix * "."), BridgeStan.param_names(bm; include_tp=true, include_gq=true))
    mktempdir() do dir
        cd(dir) do
            a = stan_instantiate(called).model
            b = stan_instantiate(inline).model
            c = stan_instantiate(sliced).model
            @test BridgeStan.param_names(c; include_tp=true, include_gq=true) ==
                BridgeStan.param_names(a; include_tp=true, include_gq=true)
            for (phi, s) in ((0.3, 0.7), (-0.6, 1.4))
                th = BridgeStan.param_unconstrain(a, [phi, s])
                lpa = BridgeStan.log_density(a, th; propto=false, jacobian=false)
                @test lpa ≈ BridgeStan.log_density(b, th; propto=false, jacobian=false)
                @test lpa ≈ BridgeStan.log_density(c, th; propto=false, jacobian=false)
                @test BridgeStan.log_density_gradient(c, th)[2] ≈ BridgeStan.log_density_gradient(a, th)[2]
                @test gq(c, th, 1) ≈ gq(a, th, 1)
                @test sum(gq(a, th, 1)[idx(a, "ys_likelihood")]) ≈ lpa - (log(0.5) - s)
                @test length(idx(a, "ys_gen")) == 10
            end
            # An `EachCol(Y)` cell's column, against `obs = Y[:, p]`.
            Y = randn(4, 3); M = randn(4, 3)
            indexed = stan_instantiate(@slic (; Y, M) begin
                phi ~ uniform(-1, 1); sigma ~ exponential(1)
                @plate for p in 1:3
                    node ~ stream(; obs = Y[:, p], mu = M[:, p], n = 4, phi, sigma)
                end
            end).model
            columns = stan_instantiate(@slic (; Y, M) begin
                phi ~ uniform(-1, 1); sigma ~ exponential(1)
                cells ~ plate(EachCol(Y), EachCol(M)) do y, m
                    node ~ stream(; obs = y, mu = m, n = 4, phi, sigma)
                end
            end).model
            th = BridgeStan.param_unconstrain(indexed, [0.4, 0.9])
            @test BridgeStan.log_density(columns, th) ≈ BridgeStan.log_density(indexed, th)
            @test gq(columns, th, 2) ≈ gq(indexed, th, 2)
        end
    end
end

"""
A `@scan` in a plate cell reads the cell's ragged groups one element per step
(snag `scan-per-step-re-621a8f94`). A cell sees a group of nested-vector data as
the slice `ds.mem[ragged_start(ds.ends, i):ragged_end(ds.ends, i)]`, a
cell-local as the same slice of its flat memory, and `rows[i]` inside an inline
scan as `getindex_RaggedVector(rows, i)`. Before the snag every scalar read of
such a group, its length in a loop bound, and a gather through it
(`mu_all[r][t]`) re-sliced the whole group at every step, so the gradient was
quadratic in the group's length. Now `group[t]` reads the flat memory at
`ragged_start(ends, i) + t - 1`, `length(group)` is `ragged_length(ends, i)`,
and `x[I][t]` reads `x[I[t]]`. A general slice `x[a:b][t]` keeps Stan's bound
check on `t`.
"""
@testitem "slic: a @scan reads a plate cell's ragged groups one element per step" tags=[:slic, :scan, :plate, :ragged, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    ar1 = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                k = time[t] - time[t-1]
                obs[t] ~ normal(mu[t] + phi^k * (obs[t-1] - mu[t-1]), sigma * sqrt((1 - phi^(2 * k)) / (1 - phi^2)))
            end
        end
    end
    data = (; ys = [randn(4), randn(3)], xs = [randn(4), randn(3)], days = [[0, 1, 3, 4], [1, 2, 4]],
        rows = [[5, 1, 7, 2], [3, 6, 4]], xflat = randn(7))
    sliced_reads(code) = occursin(r"ragged_end\([^()]*\)\s*\]\s*\[", code)

    # A cell-local mean and the group's length as the scan's bound.
    local_mu = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        cells ~ plate(ys, xs, days) do y, x, day
            m = a .* x
            node ~ ar1(; obs = y, mu = m, sigma, phi, n = length(day), time = day)
        end
    end
    code = stan_code(local_mu)
    @test !sliced_reads(code)
    @test !occursin("num_elements(days", code)
    @test occursin("for(cells_node_t in 2:ragged_length(days.2, plate_i__pl_1))", stan_block(code, "model"))
    @test occursin("days.1[((ragged_start(days.2, plate_i__pl_1) + cells_node_t) - 1)]", stan_block(code, "transformed data"))
    @test occursin("cells_m[((ragged_start(cells_m__pl_end, plate_i__pl_1) + cells_node_t) - 1)]", stan_block(code, "model"))
    @test stanc_compiles(local_mu)

    # The mean gathered from a model-scope vector by the cell's row indices.
    gathered = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        mu_all = a .* xflat
        cells ~ plate(ys, days, rows) do y, day, r
            node ~ ar1(; obs = y, mu = mu_all[r], sigma, phi, n = length(day), time = day)
        end
    end
    code = stan_code(gathered)
    @test !sliced_reads(code)
    @test occursin("mu_all[rows.1[((ragged_start(rows.2, plate_i__pl_1) + cells_node_t) - 1)]]", stan_block(code, "model"))
    @test stanc_compiles(gathered)

    # The scan written in the cell, reading `rows[i]` and `days[i]`.
    inline = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        mu_all = a .* xflat
        cells ~ plate(ys, days, rows) do y, day, r
            @scan begin
                y[1] ~ normal(mu_all[r][1], sigma / sqrt(1 - phi^2))
                for t in 2:length(day)
                    y[t] ~ normal(mu_all[r][t] + phi * (y[t-1] - mu_all[r][t-1]), sigma)
                end
            end
        end
    end
    code = stan_code(inline)
    mb = stan_block(code, "model")
    @test !sliced_reads(code)
    @test !occursin("getindex_RaggedVector", mb)
    @test occursin("for(t in 2:ragged_length(days.2, plate_i__pl_1))", mb)
    @test occursin("mu_all[rows.1[((ragged_start(rows.2, plate_i__pl_1) + t) - 1)]]", mb)
    @test occursin("mu_all[rows.1[ragged_start(rows.2, plate_i__pl_1)]]", mb)
    @test stanc_compiles(inline)

    # A slice that is not a group keeps its bound check.
    general = @slic (; x = randn(5), y = 0.5) begin
        s ~ exponential(1)
        y ~ normal(x[2:3][2], s)
    end
    @test occursin("x[2:3][2]", stan_block(stan_code(general), "model"))
end

"""
The element reads of a ragged group (`group[t]`, `length(group)`, a gather
`x[I][t]`, snag `scan-per-step-re-621a8f94`) evaluate the AR(1) density with
uneven time gaps, written as a called submodel with a cell-local or a gathered
mean and inline in the cell, equal to the same density computed in Julia.
"""
@testitem "slic: per-element ragged group reads match a reference density" tags=[:slic, :scan, :plate, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using Random
    Random.seed!(17)
    ar1 = @slic begin
        @scan begin
            obs[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
            for t in 2:n
                k = time[t] - time[t-1]
                obs[t] ~ normal(mu[t] + phi^k * (obs[t-1] - mu[t-1]), sigma * sqrt((1 - phi^(2 * k)) / (1 - phi^2)))
            end
        end
    end
    days = [[0, 1, 3, 4], [0, 2, 3, 5, 6, 9], [1, 2, 4]]
    rows = [[5, 1, 9, 2], [13, 3, 7, 11, 4, 6], [10, 8, 12]]
    xflat = randn(13)
    ys = [randn(length(d)) for d in days]
    xs = [xflat[r] for r in rows]
    data = (; ys, xs, days, rows, xflat)
    local_mu = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        cells ~ plate(ys, xs, days) do y, x, day
            m = a .* x
            node ~ ar1(; obs = y, mu = m, sigma, phi, n = length(day), time = day)
        end
    end
    gathered = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        mu_all = a .* xflat
        cells ~ plate(ys, days, rows) do y, day, r
            node ~ ar1(; obs = y, mu = mu_all[r], sigma, phi, n = length(day), time = day)
        end
    end
    inline = @slic data begin
        a ~ normal(0, 1); sigma ~ exponential(1); phi ~ uniform(-1, 1)
        mu_all = a .* xflat
        cells ~ plate(ys, days, rows) do y, day, r
            @scan begin
                y[1] ~ normal(mu_all[r][1], sigma / sqrt(1 - phi^2))
                for t in 2:length(day)
                    k = day[t] - day[t-1]
                    y[t] ~ normal(mu_all[r][t] + phi^k * (y[t-1] - mu_all[r][t-1]), sigma * sqrt((1 - phi^(2 * k)) / (1 - phi^2)))
                end
            end
        end
    end
    lognormal(x, m, s) = -0.5 * ((x - m) / s)^2 - log(s) - 0.5 * log(2pi)
    reference(a, sigma, phi) = begin
        lp = lognormal(a, 0, 1) - sigma - log(2)
        for (y, d, r) in zip(ys, days, rows)
            m = a .* xflat[r]
            lp += lognormal(y[1], m[1], sigma / sqrt(1 - phi^2))
            for t in 2:length(y)
                k = d[t] - d[t-1]
                lp += lognormal(y[t], m[t] + phi^k * (y[t-1] - m[t-1]), sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
            end
        end
        lp
    end
    mktempdir() do dir
        cd(dir) do
            models = map(s -> stan_instantiate(s).model, (local_mu, gathered, inline))
            for theta in ([0.3, 0.7, 0.4], [-1.1, 1.6, -0.7])
                th = BridgeStan.param_unconstrain(models[1], theta)
                lps = map(bm -> BridgeStan.log_density(bm, th; propto=false, jacobian=false), models)
                @test all(lp -> lp ≈ reference(theta...), lps)
                grads = map(bm -> BridgeStan.log_density_gradient(bm, th)[2], models)
                @test grads[2] ≈ grads[1]
                @test grads[3] ≈ grads[1]
            end
        end
    end
end

"""
A `@plate for` whose cell holds a `@scan`, written inside a called submodel,
compiles as it does at model scope (todo
`StanBlocks:scan-nested:submodel-scan/todos/2026-10-20T18-09-04-193-1ten1ui`).
The storage and the per-coordinate bound carriers live at the root under the
submodel's namespace (`hh_h`, `hh_h__lower`), filled over the flattened loop
indices (`hh_j`, `hh_t`) and the caller's sizes and data. Before this, a setup
and recurrence with different support was refused ("Per-coordinate support of
`hh_h` … inside a called @slic submodel is not supported yet"), and a scan
running to a per-cell length `T[j]` failed even with shared support
(`AssertionError: qual(lhs) == :data`).
"""
@testitem "slic: a @plate for with a nested @scan runs inside a called submodel" tags=[:slic, :scan, :plate, :ragged, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    shared = @slic begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ normal(0., 1.)
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    differing = @slic begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    y = randn(6)
    m = @slic (; y, SS=2) begin
        hh ~ shared(; S=SS)
        y ~ normal(to_vector(hh), 1.)
    end
    code = stan_code(m)
    @test occursin("matrix[3, SS] hh_h;", stan_block(code, "parameters"))
    @test occursin("hh_h[hh_t, hh_j] ~ normal(hh_h[(hh_t - 1), hh_j], 1.0);", stan_block(code, "model"))
    @test stanc_compiles(m)

    m = @slic (; y, SS=2) begin
        hh ~ differing(; S=SS)
        y ~ normal(to_vector(hh), 1.)
    end
    code = stan_code(m)
    @test occursin("matrix<lower=hh_h__lower>[3, SS] hh_h;", stan_block(code, "parameters"))
    td = stan_block(code, "transformed data")
    @test occursin("matrix[3, SS] hh_h__lower;", td)
    @test occursin("hh_h__lower[1, hh_j] = 0.0;", td)
    @test occursin("hh_h__lower[hh_t, hh_j] = negative_infinity();", td)
    @test stanc_compiles(m)

    # Bounds read the caller's data through keywords and the loop indices, and
    # every enclosing axis gets its own coordinates.
    axes = @slic begin
        @plate for i in 1:R, j in 1:S
            @scan begin
                h[1] ~ normal(0., 1.; lower=L[j])
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.; upper=U[t])
                end
            end
        end
        return h
    end
    m = @slic (; y=randn(3), SS=2, RR=2, LL=[0., 1.], UU=[2., 3., 4.]) begin
        hh ~ axes(; S=SS, R=RR, L=LL, U=UU)
        y ~ normal(hh[2][:, 1], 1.)
    end
    code = stan_code(m)
    @test occursin("array[SS] matrix<lower=hh_h__lower, upper=hh_h__upper>[3, RR] hh_h;", stan_block(code, "parameters"))
    td = stan_block(code, "transformed data")
    @test occursin("hh_h__lower[hh_j, 1, hh_i] = LL[hh_j];", td)
    @test occursin("hh_h__upper[hh_j, hh_t, hh_i] = UU[hh_t];", td)
    @test stanc_compiles(m)

    # A scan length given as a keyword.
    sized = @slic begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:T
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    m = @slic (; y=randn(8), SS=2, TT=4) begin
        hh ~ sized(; S=SS, T=TT)
        y ~ normal(to_vector(hh), 1.)
    end
    code = stan_code(m)
    @test occursin("matrix<lower=hh_h__lower>[TT, SS] hh_h;", stan_block(code, "parameters"))
    @test occursin("for(hh_t in 2:TT) {", stan_block(code, "transformed data"))
    @test stanc_compiles(m)

    # The do-form, with the scan's array as a side output of the cells.
    doform = @slic begin
        r ~ plate(; outer=S) do j
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
            h[3]
        end
        return h
    end
    m = @slic (; y, SS=2) begin
        hh ~ doform(; S=SS)
        y ~ normal(to_vector(hh), 1.)
    end
    code = stan_code(m)
    @test occursin("matrix<lower=hh_h__lower>[3, SS] hh_h;", stan_block(code, "parameters"))
    @test stanc_compiles(m)

    # A per-cell length: the trajectories are the plate's flat memory, with a
    # per-element bound laid out like it.
    ragged(bounded) = bounded ? @slic(begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:T[j]
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end) : @slic(begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ normal(0., 1.)
                for t in 2:T[j]
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end)
    ys = [randn(3), randn(4), randn(2)]
    # A callee is looked up by its global name, so each submodel gets one.
    ragged_free, ragged_bounded = ragged(false), ragged(true)
    called_free = @slic (; SS=3, TT=[3, 4, 2], ys) begin
        hh ~ ragged_free(; S=SS, T=TT)
        @plate for j in 1:SS
            ys[j] ~ normal(hh[j], 1.)
        end
    end
    called_bounded = @slic (; SS=3, TT=[3, 4, 2], ys) begin
        hh ~ ragged_bounded(; S=SS, T=TT)
        @plate for j in 1:SS
            ys[j] ~ normal(hh[j], 1.)
        end
    end
    for (bounded, m) in ((false, called_free), (true, called_bounded))
        code = stan_code(m)
        @test occursin(bounded ? "vector<lower=hh_h__lower>[sum(hh_h__pl_len)] hh_h;" :
            "vector[sum(hh_h__pl_len)] hh_h;", stan_block(code, "parameters"))
        @test occursin("hh_h[ragged_start(hh_h__pl_end, hh_j)] ~ $(bounded ? "exponential" : "normal")(",
            stan_block(code, "model"))
        bounded && @test occursin("hh_h__lower[ragged_start(hh_h__pl_end, hh_j)] = 0.0;",
            stan_block(code, "transformed data"))
        @test stanc_compiles(m)
    end

    # A bound may read a value the loop binds per cell (v0.2.89): the fill,
    # traced after the loop, reads the cell storage at the root under the
    # call's prefix, with several axes and both bounds too.
    percell = @slic begin
        @plate for i in 1:R, j in 1:S
            c = L[j] * V[i]
            u = U[1] + V[i]
            @scan begin
                h[1] ~ normal(0., 1.; lower=c)
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.; upper=u + U[t])
                end
            end
        end
        return h
    end
    m = @slic (; y=randn(3), SS=2, RR=2, LL=[0., 1.], UU=[2., 3., 4.], VV=[5., 6.]) begin
        hh ~ percell(; S=SS, R=RR, L=LL, U=UU, V=VV)
        y ~ normal(hh[2][:, 1], 1.)
    end
    code = stan_code(m)
    @test occursin("array[SS] matrix<lower=hh_h__lower, upper=hh_h__upper>[3, RR] hh_h;", stan_block(code, "parameters"))
    td = stan_block(code, "transformed data")
    @test occursin("hh_h__lower[hh_j, 1, hh_i] = hh_loop_i_j_c[hh_i, hh_j];", td)
    @test occursin("hh_h__upper[hh_j, hh_t, hh_i] = (hh_loop_i_j_u[hh_i, hh_j] + UU[hh_t]);", td)
    @test findfirst("hh_loop_i_j_c[hh_i, hh_j] = ", td)[1] < findfirst("hh_h__lower[hh_j, 1, hh_i] = hh_loop_i_j_c", td)[1]
    @test stanc_compiles(m)

    # The other per-coordinate supports a submodel's loop cell may hold, a
    # `vcat(…)` prior and slice statements, take the same carrier (they were
    # refused with the same message): a `@plate for` cell local and a do-form
    # result.
    cell = @slic begin
        @plate for j in 1:S
            tau ~ vcat(normal(0.0, 1.0), exponential(1.0))
            z[j] ~ normal(tau[1], tau[2])
        end
        return z
    end
    m = @slic (; SS=3, y=[0.4, -0.2, 1.1]) begin
        zz ~ cell(; S=SS)
        y ~ normal(zz, 1.)
    end
    code = stan_code(m)
    @test occursin("matrix<lower=zz_loop_j_tau__lower>[2, SS] zz_loop_j_tau;", stan_block(code, "parameters"))
    @test occursin("zz_loop_j_tau__lower[2, zz_j] = 0.0;", stan_block(code, "transformed data"))
    @test stanc_compiles(m)
    strata = @slic begin
        tau_s ~ plate(; outer=n) do s
            tau::vector[2]
            tau[1] ~ normal(0.0, 1.0)
            tau[2] ~ exponential(1.0)
            tau
        end
        return tau_s
    end
    m = @slic (; NS=3, y=[0.4, -0.2, 1.1]) begin
        ts ~ strata(; n=NS)
        y ~ normal(to_vector(ts[1, :]), to_vector(ts[2, :]))
    end
    code = stan_code(m)
    @test occursin("matrix<lower=ts_tau_s_tau__lower>[2, NS] ts_tau_s_tau;", stan_block(code, "parameters"))
    @test occursin("matrix<lower=ts_tau_s__lower>[2, NS] ts_tau_s;", stan_block(code, "transformed parameters"))
    @test occursin("ts_tau_s__lower[1, ts_plate_i__pl_1] = negative_infinity();", stan_block(code, "transformed data"))
    @test stanc_compiles(m)
end

"""
The submodel's per-coordinate support constrains as the inline loop does: the
same unconstrained point maps to the same values and the same log density
(Jacobian included), for fixed and per-cell lengths, and for a bound that reads
a value the loop binds per cell.
"""
@testitem "slic: a @plate for with a nested @scan in a called submodel matches the inline density" tags=[:slic, :scan, :plate, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan
    using Random
    Random.seed!(7)
    dense = @slic begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:3
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    ragged = @slic begin
        @plate for j in 1:S
            @scan begin
                h[1] ~ exponential(1.)
                for t in 2:T[j]
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    shifted = @slic begin
        @plate for j in 1:S
            c = L[j] * 2
            @scan begin
                h[1] ~ normal(0., 1.; lower=c)
                for t in 2:T[j]
                    h[t] ~ normal(h[t-1], 1.)
                end
            end
        end
        return h
    end
    y = randn(6)
    ys = [randn(3), randn(4), randn(2)]
    cases = (
        (@slic((; y, SS=2), begin
            hh ~ dense(; S=SS)
            y ~ normal(to_vector(hh), 1.)
        end), @slic((; y, S=2), begin
            @plate for j in 1:S
                @scan begin
                    h[1] ~ exponential(1.)
                    for t in 2:3
                        h[t] ~ normal(h[t-1], 1.)
                    end
                end
            end
            y ~ normal(to_vector(h), 1.)
        end), 6, [1, 4], zeros(2)),
        (@slic((; SS=3, TT=[3, 4, 2], ys), begin
            hh ~ ragged(; S=SS, T=TT)
            @plate for j in 1:SS
                ys[j] ~ normal(hh[j], 1.)
            end
        end), @slic((; S=3, T=[3, 4, 2], ys), begin
            @plate for j in 1:S
                @scan begin
                    h[1] ~ exponential(1.)
                    for t in 2:T[j]
                        h[t] ~ normal(h[t-1], 1.)
                    end
                end
            end
            @plate for j in 1:S
                ys[j] ~ normal(h[j], 1.)
            end
        end), 9, [1, 4, 8], zeros(3)),
        (@slic((; SS=3, TT=[3, 4, 2], LL=[0.5, 1.0, 1.5], ys), begin
            hh ~ shifted(; S=SS, T=TT, L=LL)
            @plate for j in 1:SS
                ys[j] ~ normal(hh[j], 1.)
            end
        end), @slic((; S=3, T=[3, 4, 2], L=[0.5, 1.0, 1.5], ys), begin
            @plate for j in 1:S
                c = L[j] * 2
                @scan begin
                    h[1] ~ normal(0., 1.; lower=c)
                    for t in 2:T[j]
                        h[t] ~ normal(h[t-1], 1.)
                    end
                end
            end
            @plate for j in 1:S
                ys[j] ~ normal(h[j], 1.)
            end
        end), 9, [1, 4, 8], [1.0, 2.0, 3.0]),
    )
    mktempdir() do dir
        cd(dir) do
            for (called, inline, n, firsts, lows) in cases
                a = stan_instantiate(called).model
                b = stan_instantiate(inline).model
                @test BridgeStan.param_unc_num(a) == BridgeStan.param_unc_num(b) == n
                for _ in 1:3
                    x = randn(n)
                    h = BridgeStan.param_constrain(a, x)
                    @test h[1:n] ≈ BridgeStan.param_constrain(b, x)[1:n]
                    # Each cell's first coordinate is above its own bound (log
                    # transform); the recurrence's coordinates are unconstrained.
                    @test h[firsts] ≈ lows .+ exp.(x[firsts])
                    rest = setdiff(1:n, firsts)
                    @test h[rest] ≈ x[rest]
                    @test BridgeStan.log_density(a, x; propto=false, jacobian=true) ≈
                        BridgeStan.log_density(b, x; propto=false, jacobian=true)
                end
            end
        end
    end
end
