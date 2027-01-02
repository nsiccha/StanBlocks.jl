"""
A collecting plate nested in the cell of another one-axis loop — directly, or
inside a called sub-model — stores its cells over the flattened inner index
`k = ragged_start(<ns>__pl_nend, e) + s - 1` (outer cell `e`, inner cell `s`):
one collection of `sum(<ns>__pl_n)` cells, with the per-outer-cell counts and
their cumulative ends in transformed data, declared before the outer loop. Seen
from outer cell `e`, the nested result is its slice of that storage; a ragged
nested result is group `e` of a `NestedRaggedVector`, and an outer cell that
returns it collects a two-level ragged value (snag `emit-stan-code-f-2c7ed92c`,
follow-up F2). Before, a directly nested do-form plate was refused ("collecting
a `plate(...) do` result inside another compiler-owned loop"), a sub-model's
ragged plate called in a cell was refused, and a dense one failed internally.
"""
@testitem "slic: a plate nested in a plate cell stores its cells over the flattened index" tags=[:slic, :plate, :ragged, :submodel, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    import StanBlocks.stan: stan_descriptor

    # Directly nested, a data count that varies by outer cell (one group empty).
    direct = @slic (; ys=[[0.1, 0.2], Float64[], [0.3]]) begin
        mu ~ normal(0, 1)
        out ~ plate(ys) do y
            inner ~ plate(y) do yi
                t ~ normal(mu, 1)
                yi ~ normal(t, 1)
                t
            end
            inner
        end
    end
    code = stan_code(direct)
    td = stan_block(code, "transformed data")
    @test occursin("array[num_elements_RaggedVector(ys)] int out_inner__pl_n;", td)
    @test occursin(r"out_inner__pl_n\[(plate_i__pl_\d+)\] = ragged_length\(ys\.2, \1\);", td)
    @test occursin("array[num_elements_RaggedVector(ys)] int out_inner__pl_nend = cumulative_sum(out_inner__pl_n);", td)
    @test occursin("vector[sum(out_inner__pl_n)] out_inner_t;", stan_block(code, "parameters"))
    @test occursin(r"out_inner_t\[\(\(ragged_start\(out_inner__pl_nend, (plate_i__pl_\d+)\) \+ (plate_i__pl_\d+)\) - 1\)\] ~ normal\(mu, 1\);",
        stan_block(code, "model"))
    # Each observed element's draw lands in a flat twin laid out like the data.
    @test occursin("vector[num_elements(ys.1)] ys_gen;", stan_block(code, "generated quantities"))
    @test stanc_compiles(direct)
    outputs = Dict(o.name => o for o in stan_descriptor(direct).outputs)
    @test outputs[:ys_gen].generative === :draw
    @test outputs[:ys_gen].segments == [2, 2, 3]
    # Storage over the flattened index is grouped by outer cell.
    @test outputs[:out_inner_t].segments == [2, 2, 3]
    @test outputs[:out].segments == [2, 2, 3]

    # A fixed vector cell nested in `@plate for` (the shape v0.2.37 refused).
    annotated = @slic (; J=2, S=3, y=[0.1, 0.2]) begin
        @plate for j in 1:J
            tau_s ~ plate(; outer=S) do s
                tau::vector[2] ~ normal(0.0, 1.0)
                tau
            end
            y[j] ~ normal(sum(tau_s), 1.0)
        end
    end
    code = stan_code(annotated)
    @test occursin(r"matrix\[2, sum\(loop_j_tau_s__pl_n\)\] loop_j_tau_s_tau;", stan_block(code, "parameters"))
    @test stanc_compiles(annotated)

    # Through a called sub-model, dense cells: an index-only plate and a positional one.
    counted = @slic begin
        b ~ normal(0, 1)
        z ~ plate(; outer=n) do s
            w ~ normal(b, 1)
            w
        end
        return z
    end
    @test stanc_compiles(@slic begin
        out ~ plate(; outer=3) do e
            r ~ counted(; n=2)
            r
        end
    end)
    observed = @slic begin
        b ~ normal(0, 1)
        z ~ plate(y) do yi
            w ~ normal(b, 1)
            yi ~ normal(w, 1)
            w
        end
        return z
    end
    @test stanc_compiles(@slic (; ys=[[0.1, 0.2], [0.3]]) begin
        out ~ plate(ys) do y
            r ~ observed(; y=y)
            r
        end
    end)

    # A sub-model's ragged plate called in a cell over three-level data, with
    # keywords named like the caller's data: the nested result is a two-level value.
    component = @slic begin
        shift ~ normal(0, 1)
        loc ~ plate(y, at, signal) do ys, picks, xs
            fitted = shift .+ xs[picks]
            ys ~ normal(fitted, 1)
            fitted
        end
        return loc
    end
    joint = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            fitted ~ component(; y=yg, at=atg, signal=signal)
            fitted
        end
    end
    data = (; grid=[[1.0, 2.0], [3.0, 4.0, 5.0]], y=[[[0.1, 0.2], Float64[]], [[0.3], [0.4, 0.5]]],
        at=[[[1, 2], Int[]], [[2], [1, 3]]])
    model = joint(; data...)
    code = stan_code(model)
    @test occursin("array[sum(locations_fitted_loc__pl_n)] int locations_fitted_loc__pl_end = cumulative_sum(locations_fitted_loc__pl_len);",
        stan_block(code, "transformed data"))
    gq = stan_block(code, "generated quantities")
    @test occursin("vector[sum(locations_fitted_loc__pl_len)] locations;", gq)
    @test occursin(r"locations\[\s*nested_ragged_start\(locations_fitted_loc__pl_end, locations_fitted_loc__pl_nend, plate_i__pl_\d+\)", gq)
    # Each reading vector's predictive draw and log density.
    @test occursin("vector[num_elements(y.1)] y_gen;", gq)
    @test occursin("vector[num_elements(y.2)] y_likelihood;", gq)
    @test stanc_compiles(model)
    outputs = Dict(o.name => o for o in stan_descriptor(model).outputs)
    @test outputs[:y_gen].generative === :draw
    @test outputs[:y_gen].segments == [2, 2, 3, 5]
    @test outputs[:y_likelihood].generative === :pointwise_loglik
    @test outputs[:y_likelihood].dims == (4,)
    # The two-level result reports the ends of every innermost vector.
    @test outputs[:locations].segments == [2, 2, 3, 5]
    @test outputs[:locations].dims == (5,)

    # The two-level result reads like the data it was built from, after the loop.
    downstream = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            fitted ~ component(; y=yg, at=atg, signal=signal)
            fitted
        end
        total ~ normal(sum(locations[2][2]) + length(locations[1]), 1)
    end
    @test stanc_compiles(downstream(; data..., total=0.5))

    # Still refused, by name: a third level.
    three = @slic (; n=2) begin
        a ~ plate(; outer=n) do i
            b ~ plate(; outer=n) do j
                c ~ plate(; outer=n) do k
                    z ~ normal(0, 1)
                    z
                end
                c
            end
            b
        end
    end
    message = try
        stan_code(three)
        ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("nested two levels deep inside other compiler-owned loops is not supported yet", message)
end

@testitem "slic: a nested plate has the density of its flat spelling" tags=[:slic, :plate, :ragged, :submodel, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using LogDensityProblems, Random
    rng = Xoshiro(20261121)
    nested = @slic begin
        mu ~ normal(0, 1)
        out ~ plate(ys) do y
            inner ~ plate(y) do yi
                t ~ normal(mu, 1)
                yi ~ normal(t, 1)
                t
            end
            inner
        end
    end
    flat = @slic begin
        mu ~ normal(0, 1)
        out ~ plate(yf) do yi
            t ~ normal(mu, 1)
            yi ~ normal(t, 1)
            t
        end
    end
    ys = [[0.1, 0.2], [0.3], Float64[], [0.4, -0.5, 0.6]]
    pn = instantiate(stan_model(nested(; ys)))
    pf = instantiate(stan_model(flat(; yf=reduce(vcat, ys))))
    @test LogDensityProblems.dimension(pn) == LogDensityProblems.dimension(pf) == 7
    for _ in 1:2
        x = randn(rng, 7)
        ln, gn = LogDensityProblems.logdensity_and_gradient(pn, x)
        lf, gf = LogDensityProblems.logdensity_and_gradient(pf, x)
        @test ln == lf
        @test gn == gf
    end

    # A component holding a ragged plate, called in each cell of a plate over
    # three-level data, has the density of one call per group at model scope.
    component = @slic begin
        shift ~ normal(0, 1)
        loc ~ plate(y, at, signal) do ys, picks, xs
            fitted = shift .+ xs[picks]
            ys ~ normal(fitted, 1)
            fitted
        end
        return loc
    end
    in_cells = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            fitted ~ component(; y=yg, at=atg, signal=signal)
            fitted
        end
    end
    per_group = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        f1 ~ component(; y=y[1], at=at[1], signal=signal)
        f2 ~ component(; y=y[2], at=at[2], signal=signal)
    end
    data = (; grid=[[1.0, 2.0], [3.0, 4.0, 5.0]], y=[[[0.1, 0.2], Float64[]], [[0.3], [0.4, 0.5]]],
        at=[[[1, 2], Int[]], [[2], [1, 3]]])
    pc = instantiate(stan_model(in_cells(; data...)))
    pg = instantiate(stan_model(per_group(; data...)))
    @test LogDensityProblems.dimension(pc) == LogDensityProblems.dimension(pg) == 3
    for _ in 1:2
        x = randn(rng, 3)
        lc, gc = LogDensityProblems.logdensity_and_gradient(pc, x)
        lg, gg = LogDensityProblems.logdensity_and_gradient(pg, x)
        @test lc == lg
        @test gc == gg
    end
end

"""
A two-level ragged quantity reports both of its levels in the descriptor:
`segments` ends each innermost vector of its flat storage and `groups` ends each
outer group, counted in innermost vectors, as a `NestedRaggedVector` input's
`groups` does. Before, a plate of subject plates reported only the subject
ends, so two designs that differ only in how many subjects each outer group
holds were indistinguishable (snag `read-the-endpoin-b2c91a4c`).
"""
@testitem "slic: a two-level ragged output reports its outer groups" tags=[:slic, :plate, :ragged, :submodel, :regression, :descriptor, :interface] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import StanBlocks.stan: stan_descriptor
    outputs(m) = Dict(o.name => o for o in stan_descriptor(m).outputs)

    # Directly nested: five readings in four subjects, grouped differently.
    nested = @slic begin
        slope ~ normal(0, 1)
        fitted ~ plate(xs) do group
            subject_fit ~ plate(group) do x
                slope .* x
            end
            subject_fit
        end
    end
    for (xs, groups) in (
            ([[[1.0, 2.0], Float64[]], [[3.0], [4.0, 5.0]]], [2, 4]),
            ([[[1.0, 2.0], Float64[], [3.0]], [[4.0, 5.0]]], [3, 4]),
            ([[Float64[]], [[1.0, 2.0], [3.0], [4.0, 5.0]]], [1, 4]),
            ([Vector{Float64}[], [[1.0, 2.0], Float64[], [3.0], [4.0, 5.0]]], [0, 4]))
        o = outputs(nested(; xs))
        @test o[:fitted].segments == o[:fitted_subject_fit].segments == cumsum(length.(reduce(vcat, xs)))
        @test o[:fitted].groups == o[:fitted_subject_fit].groups == groups
        @test o[:fitted].dims == (5,)
    end

    # A one-level ragged result reports no outer groups.
    single = @slic (; ys=[[0.1, 0.2], Float64[], [0.3]]) begin
        mu ~ normal(0, 1)
        out ~ plate(ys) do y
            inner ~ plate(y) do yi
                t ~ normal(mu, 1)
                yi ~ normal(t, 1)
                t
            end
            inner
        end
    end
    o = outputs(single)
    @test o[:out].segments == o[:out_inner_t].segments == [2, 2, 3]
    @test o[:out].groups === o[:out_inner_t].groups === o[:ys_gen].groups === nothing

    # Through a called component: the subject plate's stored result, the outer
    # result and the twins of the three-level observation, on the fit and rebound.
    component = @slic begin
        shift ~ normal(0, 1)
        loc ~ plate(y, at, signal) do ys, picks, xs
            fitted = shift .+ xs[picks]
            ys ~ normal(fitted, 1)
            fitted
        end
        return loc
    end
    joint = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            fitted ~ component(; y=yg, at=atg, signal=signal)
            fitted
        end
    end
    a = (; grid=[[1.0, 2.0], [3.0, 4.0, 5.0]], y=[[[0.1, 0.2], Float64[]], [[0.3], [0.4, 0.5]]],
        at=[[[1, 2], Int[]], [[2], [1, 3]]])
    b = (; y=[[[0.1, 0.2], Float64[], [0.3]], [[0.4, 0.5]]], at=[[[1, 2], Int[], [1]], [[1, 3]]])
    fit = outputs(joint(; a...))
    rebound = outputs(stan_model(joint(; a...))(; b...))
    for (o, groups) in ((fit, [2, 4]), (rebound, [3, 4]))
        # `loc` and its cell binding `fitted` are the component's stored values.
        for name in (:locations, :locations_fitted_loc, :locations_fitted_loc_fitted, :y_gen, :y_likelihood)
            @test o[name].segments == [2, 2, 3, 5]
            @test o[name].groups == groups
        end
        @test o[:signal].groups === nothing
    end
    iface = Dict(e["name"] => e for e in stan_interface(joint(; a...))["outputs"])
    @test iface["locations"]["groups"] == [2, 4]
    @test iface["signal"]["groups"] === nothing
end

"""
A sub-model whose plate is called in each cell of a plate may return several
of that plate's values, a cell binding beside the result (`return (; picked =
loc_picked, fitted = loc)`). The calling cell collects each field with an `=`
binding of its own (`picked = c.picked`), named after it (`locations_picked`)
and laid out two-level like the collected result (snag
`return-two-per-r-eae6be9c`). Before, the sub-model's cell binding still named
the nested loop's last cell after the loop, whose size reads the loop's index,
and the plate failed with "inferred cell size references local
`…plate_i__pl_…`, which cannot be expressed outside this cell".
"""
@testitem "slic: a cell collects every field a nested plate's sub-model returns" tags=[:slic, :plate, :ragged, :submodel, :regression, :descriptor, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    import StanBlocks.stan: stan_descriptor
    using LogDensityProblems, Random
    outputs(m) = Dict(o.name => o for o in stan_descriptor(m).outputs)

    two_fields = @slic begin
        shift ~ normal(0, 1)
        loc ~ plate(y, at, signal) do ys, picks, xs
            picked = xs[picks]
            fitted = shift .+ picked
            ys ~ normal(fitted, 1)
            fitted
        end
        return (; picked=loc_picked, fitted=loc)
    end
    result_only = @slic begin
        shift ~ normal(0, 1)
        loc ~ plate(y, at, signal) do ys, picks, xs
            picked = xs[picks]
            fitted = shift .+ picked
            ys ~ normal(fitted, 1)
            fitted
        end
        return loc
    end
    both = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            c ~ two_fields(; y=yg, at=atg, signal=signal)
            picked = c.picked
            c.fitted
        end
    end
    control = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            fitted ~ result_only(; y=yg, at=atg, signal=signal)
            fitted
        end
    end
    # A cell ending in a `begin … end` block ends in that block's lines.
    spliced = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            c ~ two_fields(; y=yg, at=atg, signal=signal)
            begin
                picked = c.picked
                c.fitted
            end
        end
    end
    # Five readings in four subjects, one of them empty; then a rebinding.
    a = (; grid=[[1.0, 2.0], [3.0, 4.0, 5.0]], y=[[[0.1, 0.2], Float64[]], [[0.3], [0.4, 0.5]]],
        at=[[[1, 2], Int[]], [[2], [1, 3]]])
    b = (; y=[[[0.1, 0.2], Float64[], [0.3]], [[0.4, 0.5]]], at=[[[1, 2], Int[], [1]], [[1, 3]]])

    code = stan_code(both(; a...))
    @test code == stan_code(spliced(; a...))
    gq = stan_block(code, "generated quantities")
    @test occursin("vector[sum(locations_c_loc_picked__pl_len)] locations_picked;", gq)
    # Each field's memory, read from the cell's tuple of the two returned values.
    @test occursin(r"locations_picked\[\s*nested_ragged_start\(locations_c_loc_picked__pl_end, locations_c_loc__pl_nend, plate_i__pl_\d+\)", gq)
    @test occursin("] = locations_c.1.1;", gq)
    @test occursin("] = locations_c.2.1;", gq)
    @test stanc_compiles(both(; a...))
    fit = outputs(both(; a...))
    rebound = outputs(stan_model(both(; a...))(; b...))
    for (o, groups) in ((fit, [2, 4]), (rebound, [3, 4]))
        for name in (:locations, :locations_picked, :locations_c_loc_picked, :locations_c_loc)
            @test o[name].segments == [2, 2, 3, 5]
            @test o[name].groups == groups
            @test o[name].dims == (5,)
        end
    end

    # Read in the cell, and after the loop as a `NestedRaggedVector`.
    downstream = @slic begin
        gain ~ normal(0, 1)
        signal ~ plate(grid) do xs
            gain .* xs
        end
        locations ~ plate(y, at) do yg, atg
            c ~ two_fields(; y=yg, at=atg, signal=signal)
            picked = c.picked
            first_picked = sum(picked[1])
            c.fitted
        end
        total ~ normal(sum(locations_picked[2][2]) + sum(locations[1][1]), 1)
    end
    @test stanc_compiles(downstream(; a..., total=0.5))

    # Natively: the density of the result-only program, and each field's values.
    rng = Xoshiro(20261123)
    pb = instantiate(stan_model(both(; a...)))
    pc = instantiate(stan_model(control(; a...)))
    @test LogDensityProblems.dimension(pb) == LogDensityProblems.dimension(pc) == 3
    names = BridgeStan.param_names(pb.model; include_tp=true, include_gq=true)
    for _ in 1:2
        x = randn(rng, 3)
        lb, gb = LogDensityProblems.logdensity_and_gradient(pb, x)
        lc, gc = LogDensityProblems.logdensity_and_gradient(pc, x)
        @test lb == lc
        @test gb == gc
        draw = Dict(zip(names, BridgeStan.param_constrain(pb.model, x; include_tp=true,
            include_gq=true, rng=BridgeStan.StanRNG(pb.model, 1))))
        gain, shift = x[1], x[2:3]
        picked = gain .* [1.0, 2.0, 2.0, 3.0, 5.0]
        @test [draw["locations_picked.$i"] for i in 1:5] ≈ picked
        @test [draw["locations.$i"] for i in 1:5] ≈ picked .+ shift[[1, 1, 2, 2, 2]]
    end
end

# A submodel in the inner of two `@plate for` loops (todo 0hhxzld): what it binds is stored by the outer one.
@testitem "slic: a nested loop calls a submodel" tags=[:slic, :plate, :submodel, :regression, :bridgestan] setup=[StanBlocksImports] begin
    using LogDensityProblems, Random
    drawn = @slic begin
        z ~ normal(a * w, 1.0)
        return z
    end
    scaled = @slic begin
        s ~ exponential(1.0)
        z ~ normal(a * w, s)
        return z
    end
    limits = @slic begin
        z ~ normal(a * w, 1.0)
        return (; lo=z, hi=z + w)
    end
    observed = @slic begin
        m ~ normal(a, 1.0)
        obs ~ normal(m * w, 1.0)
        return m
    end
    inner = @slic begin
        @plate for j in 1:3
            u ~ drawn(; w=x[j], a)
            r[j] = u
        end
        return r
    end
    data = (; n=2, x=[1.0, 2.0, 4.0], y=[0.1, 0.3], Y=[0.1 0.2 0.3; 0.4 0.5 0.6], ns=[2, 3])
    # The loops written out name their draws as the submodel does (`u_z`), since the order can differ.
    drawn_names(p) = replace.(BridgeStan.param_unc_names(p.model), r"loop_(j_k|[ijt])_" => "")
    same(a, b) = begin
        p, q = map(m -> instantiate(stan_model(m); nan_on_error=false), (a, b))
        names = drawn_names(p)
        @test allunique(names)
        @test sort(names) == sort(drawn_names(q))
        order = indexin(drawn_names(q), names)
        at = randn(Xoshiro(1), length(names))
        lp, gradient = LogDensityProblems.logdensity_and_gradient(p, at)
        lq, flat = LogDensityProblems.logdensity_and_gradient(q, at[order])
        @test isfinite(lp)
        @test lp ≈ lq rtol=1e-12
        @test gradient[order] ≈ flat rtol=1e-12
    end

    # A number, a loop whose length depends on the outer cell, a record, and data of the cell.
    same((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                u ~ drawn(; w=x[j] + i, a)
                r[j] = u
            end
            @plate for j in 1:ns[i]
                v ~ scaled(; w=x[j], a)
                t[j] = v
            end
            @plate for j in 1:3
                c ~ limits(; w=x[j], a)
                q[j] = c.lo * c.hi
            end
            @plate for j in 1:3
                e ~ observed(; w=x[j], a, obs=Y[i, j])
                m[j] = e
            end
            out[i] = sum(r) + sum(t) + sum(q) + sum(m)
        end
        y ~ normal(out, 1.0)
    end), @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                u_z ~ normal(a * (x[j] + i), 1.0)
                r[j] = u_z
            end
            @plate for j in 1:ns[i]
                v_s ~ exponential(1.0)
                v_z ~ normal(a * x[j], v_s)
                t[j] = v_z
            end
            @plate for j in 1:3
                c_z ~ normal(a * x[j], 1.0)
                q[j] = c_z * (c_z + x[j])
            end
            @plate for j in 1:3
                e_m ~ normal(a, 1.0)
                Y[i, j] ~ normal(e_m * x[j], 1.0)
                m[j] = e_m
            end
            out[i] = sum(r) + sum(t) + sum(q) + sum(m)
        end
        y ~ normal(out, 1.0)
    end)

    # An element of an array, two axes, a `@scan`, and the nested loop in a submodel of its own.
    same((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                r[j] ~ drawn(; w=x[j], a)
            end
            @plate for j in 1:3, k in 1:2
                u ~ drawn(; w=x[j] + k, a)
                q[j, k] = u
            end
            @scan begin
                h[1] = a
                for t in 2:3
                    v ~ drawn(; w=x[t], a)
                    h[t] = h[t-1] + v
                end
            end
            g ~ inner(; x, a)
            out[i] = sum(r) + sum(q) + h[3] + sum(g)
        end
        y ~ normal(out, 1.0)
    end), @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                r_z ~ normal(a * x[j], 1.0)
                r[j] = r_z
            end
            @plate for j in 1:3, k in 1:2
                u_z ~ normal(a * (x[j] + k), 1.0)
                q[j, k] = u_z
            end
            @scan begin
                h[1] = a
                for t in 2:3
                    v_z ~ normal(a * x[t], 1.0)
                    h[t] = h[t-1] + v_z
                end
            end
            @plate for j in 1:3
                g_u_z ~ normal(a * x[j], 1.0)
                g[j] = g_u_z
            end
            out[i] = sum(r) + sum(q) + h[3] + sum(g)
        end
        y ~ normal(out, 1.0)
    end)

    # A submodel without `return`, one called by its bare name, and values of the cell whose names
    # start as the submodel's do (`u_scale`, `u_c`).
    unreturned = @slic begin
        m ~ normal(a, 1.0)
        obs ~ normal(m, 1.0)
    end
    plain = @slic begin
        z ~ std_normal()
        return z
    end
    same((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            u_scale[i] ~ exponential(1.0)
            @plate for j in 1:3
                e ~ unreturned(; a, obs=Y[i, j])
            end
            @plate for j in 1:3
                u_c[j] = a * x[j]
            end
            @plate for j in 1:3
                u[j] ~ drawn(; w=u_c[j], a=u_scale[i])
            end
            @plate for j in 1:3
                v ~ plain
                q[j] = v
            end
            out[i] = sum(u) + sum(q)
        end
        y ~ normal(out, 1.0)
    end), @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            u_scale[i] ~ exponential(1.0)
            @plate for j in 1:3
                e_m ~ normal(a, 1.0)
                Y[i, j] ~ normal(e_m, 1.0)
            end
            @plate for j in 1:3
                u_z ~ normal(u_scale[i] * (a * x[j]), 1.0)
                r[j] = u_z
            end
            @plate for j in 1:3
                v_z ~ std_normal()
                q[j] = v_z
            end
            out[i] = sum(r) + sum(q)
        end
        y ~ normal(out, 1.0)
    end)
    # With an observation as long as the loop, the whole column was drawn in each round, without a message.
    whole = stan_code(@slic (; n=2, Y=randn(Xoshiro(1), 3, 6)) begin
        @plate for i in 1:n
            @plate for j in 1:3
                e ~ unreturned(; a=0.0, obs=Y[:, 3 * (i - 1) + j])
            end
        end
    end)
    @test occursin("loop_j_e_m[j, i] ~ normal(0.0, 1.0)", whole)
    @test !occursin("loop_j_e_m[:, i]", whole)
    # Two such loops under one name shared their draws, one for all rounds of a cell.
    more = (; data..., V=[0.7 0.8 0.9; 1.0 1.1 1.2], v=[0.2, 0.4, 0.6])
    same((@slic more begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                e ~ unreturned(; a, obs=Y[i, j])
            end
            @plate for j in 1:3
                e ~ unreturned(; a, obs=V[i, j])
            end
        end
    end), @slic more begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                e_m ~ normal(a, 1.0)
                Y[i, j] ~ normal(e_m, 1.0)
            end
            @plate for j in 1:3
                e_2_m ~ normal(a, 1.0)
                V[i, j] ~ normal(e_2_m, 1.0)
            end
        end
    end)
    # What a submodel binds (`b_raw`) and a later loop's own `b_raw`, and a plain name after a call
    # without `return`: each has its own storage.
    group = @slic begin
        raw ~ normal(0.0, 1.0)
        return a * raw
    end
    same((@slic more begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                b ~ group(; a)
                r[j] = b
            end
            @plate for j in 1:3
                b_raw ~ normal(x[j], 1.0)
                q[j] = b_raw
            end
            @plate for j in 1:3
                e ~ unreturned(; a, obs=Y[i, j])
            end
            @plate for j in 1:3
                e ~ normal(v[j], 1.0)
                g[j] = e
            end
            y[i] ~ normal(sum(r) + sum(q) + sum(g), 1.0)
        end
    end), @slic more begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                b_raw ~ normal(0.0, 1.0)
                r[j] = a * b_raw
            end
            @plate for j in 1:3
                b_raw ~ normal(x[j], 1.0)
                q[j] = b_raw
            end
            @plate for j in 1:3
                e_m ~ normal(a, 1.0)
                Y[i, j] ~ normal(e_m, 1.0)
            end
            @plate for j in 1:3
                e_2 ~ normal(v[j], 1.0)
                g[j] = e_2
            end
            y[i] ~ normal(sum(r) + sum(q) + sum(g), 1.0)
        end
    end)
    # In loops that are not nested, names that don't collide stay as they are.
    other = @slic begin
        k ~ normal(0.0, 1.0)
        obs ~ normal(k, 1.0)
    end
    apart = stan_code(@slic more begin
        @plate for j in 1:3
            e ~ unreturned(; a=0.0, obs=x[j])
        end
        @plate for j in 1:3
            e ~ other(; obs=v[j])
        end
    end)
    @test occursin("loop_j_e_m[j] ~", apart) && occursin("loop_j_e_k[j] ~", apart)
    # Names that do collide stop, and a second name for the value helps.
    @test_throws "is stored as `loop_j_e_m`, and the model has another `loop_j_e_m`" stan_code(@slic more begin
        @plate for j in 1:3
            e ~ unreturned(; a=0.0, obs=x[j])
        end
        @plate for j in 1:3
            e ~ unreturned(; a=0.0, obs=v[j])
        end
    end)
    apart = stan_code(@slic more begin
        @plate for j in 1:3
            e ~ unreturned(; a=0.0, obs=x[j])
        end
        @plate for j in 1:3
            e2 ~ unreturned(; a=0.0, obs=v[j])
        end
    end)
    @test occursin("loop_j_e_m[j] ~", apart) && occursin("loop_j_e2_m[j] ~", apart)

    # Three levels with two of them in one loop, as the message for three says: in a submodel, and in
    # `plate(…) do`.
    folded = @slic begin
        @plate for j in 1:2, k in 1:3
            z ~ normal(a * x[k], 1.0)
            s[j, k] = z
        end
        return sum(s)
    end
    written = @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:2, k in 1:3
                t_z ~ normal(a * x[k], 1.0)
                s[j, k] = t_z
            end
            y[i] ~ normal(sum(s), 1.0)
        end
    end
    same((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            t ~ folded(; x, a)
            y[i] ~ normal(t, 1.0)
        end
    end), written)
    same((@slic data begin
        a ~ std_normal()
        p ~ plate(; outer=n) do i
            @plate for j in 1:2, k in 1:3
                t ~ drawn(; w=x[k], a)
                s[j, k] = t
            end
            y[i] ~ normal(sum(s), 1.0)
        end
    end), written)
end

@testsnippet NestedDraws begin
    # The constrained name of each unconstrained coordinate. `param_unc_names` lists an array of matrices
    # in another order than the coordinates have.
    coordinates(p) = begin
        names, at = BridgeStan.param_names(p.model), zeros(LogDensityProblems.dimension(p))
        here = BridgeStan.param_constrain(p.model, at)
        map(eachindex(at)) do i
            moved = copy(at)
            moved[i] = 1.0
            names[only(findall(BridgeStan.param_constrain(p.model, moved) .!= here))]
        end
    end
    draws(p, u) = Dict(zip(BridgeStan.param_names(p.model; include_tp=true, include_gq=true),
        BridgeStan.param_constrain(p.model, u; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))))
end

# A vector of a nested loop is a column of its storage. It was written and read as a row (todo 1b44ynl).
@testitem "slic: nested loops store vectors in columns" tags=[:slic, :plate, :regression, :bridgestan] setup=[StanBlocksImports, NestedDraws] begin
    using LogDensityProblems, Random
    model = @slic begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                z ~ normal(a * x[j] * m, 1.0)
                O[:, 3 * (i - 1) + j] ~ normal(z, 1.0)
                s[j] = x[j] * sum(z) + z[1]
            end
            @plate for j in 1:3
                r[j] ~ normal(x[j] * m, 1.0)
                q[j] = r[j][2] * x[j]
            end
            @plate for j in 1:3, k in 1:2
                w ~ normal(k * x[j] * m, 1.0)
                p[j, k] = w[1] * k
            end
            @scan begin
                h[1] = a
                for t in 2:3
                    e ~ normal(x[t] * m, 1.0)
                    h[t] = 0.5 * h[t-1] + e[1] - 2.0 * e[2]
                end
            end
            out[i] = sum(s) + sum(q) + sum(p) + h[3] + sum(r[:, 1]) * r[2, 3]
        end
        y ~ normal(out, 1.0)
    end
    # Both use nothing of the compiler but the names of the draws.
    outs(d, (; n, x, m)) = map(1:n) do i
        K = length(m)
        z(k, j) = d["loop_j_z.$i.$k.$j"]
        r(k, j) = d["r.$i.$k.$j"]
        w(k, j, l) = d["loop_j_k_w.$i.$l.$k.$j"]
        h = foldl((h, t) -> 0.5h + d["loop_t_e.$i.1.$(t-1)"] - 2d["loop_t_e.$i.2.$(t-1)"], 2:3; init=d["a"])
        sum(x[j] * sum(z(k, j) for k in 1:K) + z(1, j) for j in 1:3) + sum(r(2, j) * x[j] for j in 1:3) +
            sum(w(1, j, l) * l for j in 1:3, l in 1:2) + h + sum(r(k, 1) for k in 1:K) * r(2, 3)
    end
    reference(d, data) = begin
        (; n, x, m, y, O) = data
        N(v, mu) = -(v - mu)^2 / 2
        lp = N(d["a"], 0.0) + sum(N.(y, outs(d, data)))
        for i in 1:n, k in eachindex(m)
            for j in 1:3
                z = d["loop_j_z.$i.$k.$j"]
                lp += N(z, d["a"] * x[j] * m[k]) + N(O[k, 3(i-1)+j], z) + N(d["r.$i.$k.$j"], x[j] * m[k])
                lp += sum(N(d["loop_j_k_w.$i.$l.$k.$j"], l * x[j] * m[k]) for l in 1:2)
            end
            lp += sum(N(d["loop_t_e.$i.$k.$(t-1)"], x[t] * m[k]) for t in 2:3)
        end
        lp
    end
    # Shorter than the three cells, as long, and longer.
    for K in 2:4
        data = (; n=2, x=[1.0, 2.0, 4.0], y=[0.1, 0.3], m=[0.5, 3.0, 1.25, -0.7][1:K], O=randn(Xoshiro(K), K, 6))
        p = instantiate(stan_model(model(; data...)))
        names = coordinates(p)
        @test length(names) == 1 + 2K * (3 + 3 + 6 + 2)
        f(v) = reference(Dict(zip(names, v)), data)
        u, v = randn(Xoshiro(10K), length(names)), randn(Xoshiro(11K), length(names))
        (lu, gu), (lv, _) = LogDensityProblems.logdensity_and_gradient.(Ref(p), (u, v))
        @test lu - lv ≈ f(u) - f(v)
        @test gu ≈ map(eachindex(u)) do i
            h = zeros(length(u))
            h[i] = 1e-4
            (f(u + h) - f(u - h)) / 2e-4
        end rtol=1e-6
        draw = draws(p, u)
        @test [draw["out.$i"] for i in 1:2] ≈ outs(draw, data)
        @test all(haskey(draw, "O_gen.$k.$c") for k in 1:K, c in 1:6)
    end
end

# A bound that depends on the inner index fills one array over the cells of both loops (todo 1t3u8h7).
@testitem "slic: bounds of a nested loop depend on both loops" tags=[:slic, :plate, :submodel, :ragged, :regression, :bridgestan] setup=[StanBlocksImports, NestedDraws] begin
    using LogDensityProblems, Random
    floored = @slic begin
        z ~ normal(0.0, 1.0; lower=lo)
        return z
    end
    capped = @slic begin
        @plate for j in 1:3
            g ~ normal(0.0, 1.0; upper=up[j] + off)
            t[j] = g
        end
        return t
    end
    nested = @slic begin
        @plate for i in 1:n
            b = G[i]
            @plate for j in 1:3
                lo = L[j]
                z ~ normal(0.0, 1.0; lower=L[j])
                r[j] = z
                both ~ normal(0.0, 1.0; lower=M[i, j], upper=U[j])
                named ~ normal(0.0, 1.0; lower=lo * lo + b)
                outer ~ normal(0.0, 1.0; upper=b)
                u ~ floored(; lo=L[j])
                v ~ floored(; lo=M[i, j])
                vec ~ normal(x[j] * m, 1.0; lower=M[i, j])
                s[j] = 2.0 * both + 3.0 * named + 4.0 * outer + 5.0 * u + 6.0 * v + 7.0 * vec[1] + 8.0 * vec[2]
            end
            @plate for j in 1:c[i]
                some ~ normal(0.0, 1.0; lower=M[i, j])
                few[j] = some
            end
            @plate for j in 1:3, k in 1:2
                two ~ normal(0.0, 1.0; lower=L[j] + M[k, j])
                pair[j, k] = k * two
            end
            # The first round is 2, and its draw is the first one stored.
            @scan begin
                h[1] = 0.0
                for t in 2:3
                    low = 2.0 * L[t]
                    e ~ normal(0.0, 1.0; lower=M[i, t])
                    l ~ normal(0.0, 1.0; lower=low + M[i, t])
                    ee = e
                    h[t] = h[t-1] + t * ee + 4.0 * l
                end
            end
            sub ~ capped(; up=U, off=b)
            y[i] ~ normal(sum(r) + sum(s) + sum(few) + sum(pair) + h[3] + sum(sub), 1.0)
        end
    end
    flat = @slic begin
        z::vector[N] ~ normal(mu, 1.0; lower=low, upper=high)
        y ~ normal(A * z, 1.0)
    end
    data = (; n=2, x=[1.0, 2.0, 4.0], m=[0.5, 3.0], y=[0.1, 0.3], L=[-1.0, 0.0, 0.5],
        M=[-1.0 0.0 0.5; 0.2 -0.3 0.1], U=[1.0, 2.0, 3.0], G=[-0.5, 0.25], c=[3, 2])
    (; x, m, L, M, U, G, c) = data
    cells = Dict{String,Any}()
    cell!(name, i; lower=-Inf, upper=Inf, mu=0.0, weight) = (cells[name] = (; i, lower, upper, mu, weight))
    for i in 1:2
        for j in 1:3
            cell!("loop_j_z.$j.$i", i; lower=L[j], weight=1)
            cell!("loop_j_both.$j.$i", i; lower=M[i, j], upper=U[j], weight=2)
            cell!("loop_j_named.$j.$i", i; lower=L[j]^2 + G[i], weight=3)
            cell!("loop_j_outer.$j.$i", i; upper=G[i], weight=4)
            cell!("loop_j_u_z.$j.$i", i; lower=L[j], weight=5)
            cell!("loop_j_v_z.$j.$i", i; lower=M[i, j], weight=6)
            cell!("loop_i_sub_loop_j_g.$j.$i", i; upper=U[j] + G[i], weight=1)
            for k in 1:2
                cell!("loop_j_vec.$i.$k.$j", i; lower=M[i, j], mu=x[j] * m[k], weight=6 + k)
                cell!("loop_j_k_two.$i.$j.$k", i; lower=L[j] + M[k, j], weight=k)
            end
        end
        for j in 1:c[i]
            cell!("loop_j_some.$(j + (i == 2 ? c[1] : 0))", i; lower=M[i, j], weight=1)
        end
        for t in 2:3
            cell!("loop_t_e.$(t-1).$i", i; lower=M[i, t], weight=t)
            cell!("loop_t_l.$(t-1).$i", i; lower=2.0 * L[t] + M[i, t], weight=4)
        end
    end
    bound = nested(; data...)
    p = instantiate(stan_model(bound))
    names = coordinates(p)
    @test sort(names) == sort(collect(keys(cells)))
    ordered = [cells[name] for name in names]
    f = instantiate(stan_model(flat(; N=length(ordered), mu=[q.mu for q in ordered], low=[q.lower for q in ordered],
        high=[q.upper for q in ordered], A=[(q.i == i) * float(q.weight) for i in 1:2, q in ordered], y=data.y)))
    for seed in 1:2
        u = randn(Xoshiro(seed), length(names))
        (lp, gp), (lf, gf) = LogDensityProblems.logdensity_and_gradient.((p, f), Ref(u))
        @test isfinite(lp) && lp ≈ lf
        @test gp ≈ gf
        draw = draws(p, u)
        @test [draw[name] for name in names] ≈ BridgeStan.param_constrain(f.model, u)
        @test all(draw["r.$j.$i"] == draw["loop_j_z.$j.$i"] for i in 1:2, j in 1:3)
    end
    lowers = Dict(o.name => o.constraint_values for o in StanBlocks.stan.stan_descriptor(bound).outputs)
    @test lowers[:loop_j_z].lower == [L L]
    @test lowers[:loop_j_vec].lower == [M[i, j] for i in 1:2, k in 1:2, j in 1:3]
    @test lowers[:loop_t_l].lower ≈ [2L[t] + M[i, t] for t in 2:3, i in 1:2]
    @test lowers[:loop_j_some].lower == [M[1, :]; M[2, 1:2]]
end

# In a loop that is not nested, the array of bounds had a cell for round 1 as well, and a value of the
# round was read before the loop that computes it.
@testitem "slic: bounds of a loop that starts at 2" tags=[:slic, :plate, :regression, :bridgestan] setup=[StanBlocksImports, NestedDraws] begin
    using LogDensityProblems
    model = @slic begin
        @scan begin
            h[1] = 0.0
            for t in 2:3
                low = 2.0 * L[t]
                e ~ normal(0.0, 1.0; lower=L[t])
                l ~ normal(0.0, 1.0; lower=low + x[t])
                h[t] = h[t-1] + e + l
            end
        end
        y ~ normal(h[3], 1.0)
        @plate for i in 1:2
            @scan begin
                w[1] = 0.0
                for t in 2:3
                    g ~ normal(0.0, 1.0; offset=L[t], multiplier=x[t] * i)
                    k ~ normal(0.0, 1.0; upper=L[t] * i)
                    w[t] = 0.5 * w[t-1] + g * k
                end
            end
            Z[i] ~ normal(w[3], 1.0)
        end
    end
    L, x, y, Z = [-1.0, 0.25, 0.5], [1.0, 2.0, 4.0], 0.3, [0.1, -0.4]
    p = instantiate(stan_model(model(; L, x, y, Z)))
    names = coordinates(p)
    # Each name has the value of its coordinate and the log of its derivative.
    cells = Dict{String,Any}()
    for t in 2:3
        cells["loop_t_e.$(t-1)"] = u -> (L[t] + exp(u), u)
        cells["loop_t_l.$(t-1)"] = u -> (2L[t] + x[t] + exp(u), u)
        for i in 1:2
            cells["loop_t_g.$(t-1).$i"] = u -> (L[t] + x[t] * i * u, 0.0)
            cells["loop_t_k.$(t-1).$i"] = u -> (L[t] * i - exp(u), u)
        end
    end
    @test sort(names) == sort(collect(keys(cells)))
    N(v, mu) = -(v - mu)^2 / 2
    f(u) = begin
        d = Dict(name => cells[name](c)[1] for (name, c) in zip(names, u))
        sum(cells[name](c)[2] + N(d[name], 0.0) for (name, c) in zip(names, u)) +
            N(y, sum(d["loop_t_$v.$t"] for v in (:e, :l), t in 1:2)) +
            sum(N(Z[i], sum(0.5^(2 - t) * d["loop_t_g.$t.$i"] * d["loop_t_k.$t.$i"] for t in 1:2)) for i in 1:2)
    end
    u, v = [sin(1.7i) for i in eachindex(names)], [cos(2.3i) for i in eachindex(names)]
    (lu, gu), (lv, _) = LogDensityProblems.logdensity_and_gradient.(Ref(p), (u, v))
    @test lu - lv ≈ f(u) - f(v)
    @test gu ≈ map(eachindex(u)) do i
        h = zeros(length(u))
        h[i] = 1e-5
        (f(u + h) - f(u - h)) / 2e-5
    end rtol=1e-6
    draw = draws(p, u)
    @test [draw[name] for name in names] ≈ [cells[name](c)[1] for (name, c) in zip(names, u)]
end

@testitem "slic: a loop never stores its draws two loops further out" tags=[:slic, :plate, :submodel, :regression] setup=[StanBlocksImports] begin
    refusal(build) = try
        stan_code(build())
        ""
    catch err
        sprint(showerror, err)
    end
    drawn = @slic begin
        z ~ normal(a * w, 1.0)
        return z
    end
    step = @slic begin
        z ~ normal(prev, 1.0)
        return z
    end
    data = (; n=2, x=[1.0, 2.0, 4.0], y=[0.1, 0.3])
    # Each round of the middle loop drew the same row again, without a message.
    called = refusal(() -> @slic data begin
        a ~ std_normal()
        p ~ plate(; outer=n) do i
            @plate for j in 1:2
                @plate for k in 1:3
                    u ~ drawn(; w=x[k], a)
                    r[k] = u
                end
            end
            y[i] ~ normal(sum(r), 1.0)
        end
    end)
    written = refusal(() -> @slic data begin
        a ~ std_normal()
        p ~ plate(; outer=n) do i
            @plate for j in 1:2
                @plate for k in 1:3
                    z ~ normal(a * x[k], 1.0)
                    r[k] = z
                end
            end
            y[i] ~ normal(sum(r), 1.0)
        end
    end)
    for message in (called, written)
        @test occursin("three loops inside each other", message)
        @test occursin("`@plate for i in 1:I, j in 1:J`", message)
    end
    # Bounds are data, also if they depend on both loops.
    @test occursin("depends on the plate's per-cell position AND on a parameter", refusal(() -> @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                z ~ normal(0.0, 1.0; lower=a * x[j])
                r[j] = z
            end
            y[i] ~ normal(sum(r), 1.0)
        end
    end))
    # The elements of one vector can't have different bounds here.
    mixed = @slic begin
        tau ~ vcat(normal(0.0, s), exponential(1.0))
        return tau
    end
    @test occursin("`t_tau` has a `lower=` that differs", refusal(() -> @slic data begin
        @plate for i in 1:n
            @plate for j in 1:3
                t ~ mixed(; s=1.0)
                r[j] = t[1] * t[2]
            end
            y[i] ~ normal(sum(r), 1.0)
        end
    end))
    # A `plate(…) do` without a result drew all its cells anew in each of its rounds.
    @test occursin("is supported if both loops have one axis and start at 1. Its cells bind `z`", refusal(() -> @slic (; I=2, J=3, Y=randn(3, 12)) begin
        @plate for i in 1:I, h in 1:2
            p ~ plate(; outer=J) do j
                z ~ normal(0.0, 1.0)
                Y[:, 6 * (i - 1) + 3 * (h - 1) + j] ~ normal(z, 1.0)
            end
        end
    end))
    carried = refusal(() -> @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @scan begin
                h[1] = a
                for t in 2:3
                    h[t] ~ step(; prev=h[t-1])
                end
            end
            y[i] ~ normal(h[3], 1.0)
        end
    end)
    @test occursin("Give the value a name first: `v ~ …; h[t] = v`", carried)
    @test occursin("Give the value a name first: `v ~ …; h[1] = v`", refusal(() -> @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @scan begin
                h[1] ~ step(; prev=a)
                for t in 2:3
                    h[t] = h[t-1] + x[t]
                end
            end
            y[i] ~ normal(h[3], 1.0)
        end
    end))
    # What the message says to write.
    @test occursin("loop_t_v_z[(t - 1), i] ~ normal(h[(t - 1), i], 1.0)", stan_code(@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            @scan begin
                h[1] = a
                for t in 2:3
                    v ~ step(; prev=h[t-1])
                    h[t] = v
                end
            end
            y[i] ~ normal(h[3], 1.0)
        end
    end))
end

@testitem "slic: a submodel never takes over a value that the model has" tags=[:slic, :plate, :submodel, :regression, :bridgestan] setup=[StanBlocksImports] begin
    using LogDensityProblems
    refusal(build) = try
        stan_code(build())
        ""
    catch err
        sprint(showerror, err)
    end
    drawn = @slic begin
        z ~ normal(a * w, 1.0)
        return z
    end
    computed = @slic begin
        z = a * w
        return z + 1.0
    end
    group = @slic begin
        raw ~ normal(m, 1.0)
        return sum(raw)
    end
    data = (; n=2, x=[1.0, 2.0, 4.0], y=[0.1, 0.3, 0.2])
    # The `z` of `u ~ drawn(…)` is stored as `u_z`. Both drew one variable, without a message.
    taken(name) = "is stored as `$name`, and the model has another `$name`. Rename one of them."
    for sub in (drawn, computed)
        @test occursin(taken("u_z"), refusal(() -> @slic data begin
            a ~ std_normal()
            u_z ~ normal(0.0, 1.0)
            u ~ $sub(; w=2.0, a)
            y ~ normal(u + u_z, 1.0)
        end))
    end
    @test occursin(taken("u_z"), refusal(() -> @slic (; data..., u_z=0.7) begin
        a ~ std_normal()
        u ~ drawn(; w=2.0, a)
        y ~ normal(u + u_z, 1.0)
    end))
    @test occursin(taken("u_z"), refusal(() -> @slic data begin
        a ~ std_normal()
        @plate for j in 1:3
            u_z[j] ~ normal(0.0, 1.0)
            u[j] ~ drawn(; w=x[j], a)
            y[j] ~ normal(u[j] + u_z[j], 1.0)
        end
    end))
    @test occursin(taken("u_z"), refusal(() -> @slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            u_z[i] ~ normal(0.0, 1.0)
            @plate for j in 1:3
                u[j] ~ drawn(; w=x[j], a)
            end
            y[i] ~ normal(sum(u) + u_z[i], 1.0)
        end
    end))
    @test occursin(taken("loop_j_b_raw"), refusal(() -> @slic data begin
        @plate for i in 1:n
            @plate for j in 1:3
                b_raw ~ normal(x[j], 1.0)
                q[j] = b_raw
            end
            @plate for j in 1:3
                b ~ group(; m=x)
                r[j] = b
            end
            y[i] ~ normal(sum(q) + sum(r), 1.0)
        end
    end))
    # A submodel with a plate of its own in a plate cell. The storage of that plate is no clash, but a
    # plate of the same name in the cell is.
    counted = @slic begin
        z ~ plate(; outer=n) do s
            w ~ normal(0.0, 1.0)
            w
        end
        return z
    end
    code = stan_code(@slic begin
        out ~ plate(; outer=3) do e
            r ~ counted(; n=2)
            r
        end
    end)
    @test occursin("out_r_z_w", code)
    @test occursin("Rename one of them.", refusal(() -> @slic begin
        out ~ plate(; outer=3) do e
            r_z ~ plate(; outer=2) do s
                w ~ normal(5.0, 1.0)
                w
            end
            r ~ counted(; n=2)
            sum(r) + sum(r_z)
        end
    end))
    @test occursin("result `out_r_z` is already bound", refusal(() -> @slic begin
        out ~ plate(; outer=3) do e
            r ~ counted(; n=2)
            r_z ~ plate(; outer=2) do s
                w ~ normal(5.0, 1.0)
                w
            end
            sum(r) + sum(r_z)
        end
    end))
    @test occursin(taken("out_r_z"), refusal(() -> @slic begin
        out ~ plate(; outer=3) do e
            r_z = 3.0 * e
            r ~ counted(; n=2)
            sum(r) + r_z
        end
    end))
    @test occursin("`out_r_z`, which the model has already", refusal(() -> @slic begin
        out ~ plate(; outer=3) do e
            r ~ counted(; n=2)
            r_z = 3.0 * e
            sum(r) + r_z
        end
    end))
    # Two calls under one name, without a `return`.
    watched = @slic begin
        z ~ normal(0.0, 1.0)
        obs ~ normal(z, 1.0)
    end
    @test occursin(taken("u_z"), refusal(() -> @slic data begin
        u ~ watched(; obs=y[1])
        u ~ watched(; obs=y[2])
    end))
    # After the plate, a call `out_r ~ …` is another one than the `r ~ …` in its cells.
    observed = @slic begin
        z ~ plate(; outer=n) do s
            w ~ normal(0.0, 1.0)
            w
        end
        obs ~ normal(sum(z), 1.0)
    end
    late = @slic begin
        z_w ~ normal(5.0, 1.0; n=4)
        return sum(z_w)
    end
    @test occursin(taken("out_r_z_w"), refusal(() -> @slic data begin
        out ~ plate(y) do yi
            r ~ observed(; n=2, obs=yi)
        end
        out_r ~ late()
        0.5 ~ normal(out_r, 1.0)
    end))
    # Two values of one submodel, the other one stored by a loop of a submodel that it calls.
    filled = @slic begin
        @plate for s in 1:n
            z[s] ~ normal(0.0, 1.0)
        end
        return sum(z)
    end
    looped = @slic begin
        r ~ filled(; n=2)
        r_z ~ normal(5.0, 1.0; n=2)
        return r + sum(r_z)
    end
    plated = @slic begin
        r ~ counted(; n=2)
        r_z_w ~ normal(5.0, 1.0; n=2)
        return sum(r) + sum(r_z_w)
    end
    for (sub, name) in ((looped, "a_r_z"), (plated, "a_r_z_w"))
        @test occursin("stores two values as `$name`.", refusal(() -> @slic (; y=0.5) begin
            a ~ $sub()
            y ~ normal(a, 1.0)
        end))
    end
    # A value that the model has is not declared again.
    @test occursin("`z::…` gives a value to `z`, which the model has already", refusal(() -> @slic (; y=0.5) begin
        @plate for s in 1:2
            z[s] ~ normal(0.0, 1.0)
        end
        z::vector[2]
        z[1:2] ~ normal(5.0, 1.0)
        y ~ normal(sum(z), 1.0)
    end))
    # In a cell of a submodel, `r_z = …` was written over the `z` that `r` observes with.
    observing = @slic begin
        z = 2.0 * b
        obs ~ normal(z, 1.0)
        return z
    end
    overwriting = @slic begin
        a ~ std_normal()
        out ~ plate(ys) do yi
            r ~ observing(; b=a, obs=yi)
            r_z = a * yi
            r + r_z
        end
        return sum(out)
    end
    @test occursin("`out_r_z`, which the model has already", refusal(() -> @slic (; y=[1.0, 2.0], x=0.5) begin
        m ~ overwriting(; ys=y)
        x ~ normal(m, 1.0)
    end))
    # A submodel's own data `k` is stored as `r_k`, and `r_k ~ …` observed it.
    scaled = @slic (; k=3.0) begin
        z ~ normal(0.0, k)
        return z
    end
    @test occursin(taken("r_k"), refusal(() -> @slic (; y=0.5) begin
        r ~ scaled()
        r_k ~ normal(5.0, 1.0)
        y ~ normal(r + r_k, 1.0)
    end))
    # In a loop, and for a `z` that a loop computes, the model's own `r_z ~ …` observed what the submodel has from data.
    doubled = @slic begin
        z = 2.0 * w
        return sum(z)
    end
    doubled_cells = @slic begin
        @plate for s in 1:n
            z[s] = 2.0 * w[s]
        end
        return sum(z)
    end
    lists = @slic (; k=[1.0, 2.0]) begin
        b ~ normal(0.0, 1.0)
        return b * sum(k)
    end
    for (call, name) in ((:($doubled(; w=x)), :r_z), (:($lists()), :r_k))
        @test occursin("`$name[…]` writes to a value bound outside the loop", refusal(() -> Core.eval(@__MODULE__, :(@slic (; y=0.5, x=[1.0, 2.0]) begin
            r ~ $call
            @plate for s in 1:2
                $name[s] ~ normal(5.0, 1.0)
            end
            y ~ normal(r + sum($name), 1.0)
        end))))
    end
    doubled_inside = @slic begin
        r ~ doubled(; w)
        @plate for s in 1:2
            r_z[s] ~ normal(5.0, 1.0)
        end
        return r + sum(r_z)
    end
    @test occursin("`r_z[…]` writes to a value bound outside the loop", refusal(() -> @slic (; y=0.5, x=[1.0, 2.0]) begin
        u ~ doubled_inside(; w=x)
        y ~ normal(u, 1.0)
    end))
    for draw in (:(r_z ~ normal(5.0, 1.0)), :(r_z[1:2] ~ normal(5.0, 1.0)), :(r_z::vector[2] ~ normal(5.0, 1.0)))
        @test occursin("gives a value to `r_z`, which the model has already", refusal(() -> Core.eval(@__MODULE__, :(@slic (; y=0.5, x=[1.0, 2.0]) begin
            r ~ $doubled_cells(; n=2, w=x)
            $draw
            y ~ normal(r + sum(r_z), 1.0)
        end))))
    end
    # A submodel dropped the second of two calls under one name, if they give back closures or lists of groups.
    shifts = @slic begin
        z ~ normal(0.0, 1.0)
        return v -> v + z
    end
    scales = @slic begin
        w ~ normal(5.0, 1.0)
        return v -> v * w
    end
    chosen = @slic begin
        r ~ shifts()
        r ~ scales()
        return r(2.0)
    end
    first_groups = @slic begin
        z ~ normal(0.0, 1.0; n=4)
        return RaggedVector(z, ends)
    end
    second_groups = @slic begin
        w ~ normal(5.0, 1.0; n=4)
        return RaggedVector(w, ends)
    end
    grouped = @slic begin
        r ~ first_groups(; ends=[2, 4])
        r ~ second_groups(; ends=[2, 4])
        return sum(r[1])
    end
    for sub in (chosen, grouped)
        @test occursin("`r = …` gives a value to `r`, which the model has already", refusal(() -> @slic (; y=0.5) begin
            u ~ $sub()
            y ~ normal(u, 1.0)
        end))
    end
    # What a submodel was given in Julia comes before a default in its body, in each of its calls.
    watching = @slic begin
        s = 1.0
        obs ~ normal(m, s)
    end
    tight = watching(; s=0.5)
    code = stan_code(@slic (; y=[1.0, 2.0]) begin
        m ~ std_normal()
        u ~ tight(; m, obs=y[1])
        u ~ tight(; m, obs=y[2])
    end)
    @test count("~ normal(m, u_s)", code) == 2
    linked = @slic begin
        link = exp
        b ~ normal(0.0, 1.0)
        return link(b)
    end
    waved = linked(; link=sin)
    @test occursin("sin(r_b)", stan_code(@slic (; y=0.5) begin
        r ~ waved()
        y ~ normal(r, 1.0)
    end))
    # A declaration of data leaves it data.
    for draw in (:(y[1:2] ~ normal(mu, 1.0)), :(y ~ normal(mu, 1.0)))
        code = stan_code(Core.eval(@__MODULE__, :(@slic (; y=[1.0, 2.0]) begin
            mu ~ normal(0.0, 1.0)
            y::vector[2]
            $draw
        end)))
        @test occursin(r"parameters \{\n\s*real mu;\n\}", code) && occursin(r"y(\[1:2\])? ~ normal\(mu, 1.0\)", code)
    end
    @test occursin("`y::matrix[2, 2]` declares the data `y`", refusal(() -> @slic (; y=[1.0, 2.0]) begin
        mu ~ normal(0.0, 1.0)
        y::matrix[2, 2]
        y ~ normal(mu, 1.0)
    end))
    # So does one in a submodel, for what the caller gives it and for data of its own. Without a value it is a parameter.
    slices = @slic begin
        mu ~ normal(0.0, 1.0)
        y::vector[2]
        y[1:2] ~ normal(mu, 1.0)
        return mu
    end
    own = slices(; y=[1.0, 2.0])
    for (call, name) in ((:($slices(; y=ys)), "ys"), (:($slices(; y)), "y"), (:($own()), "r_y"))
        code = stan_code(Core.eval(@__MODULE__, :(@slic (; y=[1.0, 2.0], ys=[3.0, 4.0]) begin
            r ~ $call
        end)))
        @test occursin(r"parameters \{\n\s*real r_mu;\n\}", code) && occursin("$name[1:2] ~ normal(r_mu, 1.0)", code)
    end
    # A caller that gives a parameter keeps it.
    slopes = @slic begin
        beta::vector[2]
        return sum(beta)
    end
    code = stan_code(@slic (; x=0.5) begin
        b ~ normal(0.0, 1.0; n=2)
        r ~ slopes(; beta=b)
        x ~ normal(r, 1.0)
    end)
    @test occursin(r"parameters \{\n\s*vector\[2\] b;\n\}", code) && occursin("sum(b)", code)
    @test occursin(r"parameters \{\n\s*vector\[2\] r_beta;\n\}", stan_code(@slic (; x=0.5) begin
        r ~ slopes()
        x ~ normal(r, 1.0)
    end))
    # So does one that gives what it computes from data, and a declaration with a default changes nothing there.
    defaults = @slic begin
        beta::vector[2] = rep_vector(1.0, 2)
        return sum(beta)
    end
    for (sub, given) in ((slopes, :w), (defaults, :w), (defaults, :xs))
        code = stan_code(Core.eval(@__MODULE__, :(@slic (; xs=[1.0, 2.0], x=0.5) begin
            w = 2.0 * xs
            a ~ normal(0.0, 1.0)
            r ~ $sub(; beta=$given)
            x ~ normal(a + r, 1.0)
        end)))
        # Where the submodel has a default, its value can stand in a variable first.
        @test occursin(r"parameters \{\n\s*real a;\n\}", code) && occursin(Regex("sum\\($given\\)| = $given;"), code) && !occursin("r_beta", code)
    end
    @test occursin("r_beta = rep_vector(1.0, 2)", stan_code(@slic (; x=0.5) begin
        a ~ normal(0.0, 1.0)
        r ~ defaults()
        x ~ normal(a + r, 1.0)
    end))
    @test occursin("`y = …` gives a value to `y`, which the model has already", refusal(() -> @slic (; y=[1.0, 2.0], x=0.5) begin
        a ~ normal(0.0, 1.0)
        y::vector[2] = rep_vector(0.0, 2)
        x ~ normal(a + sum(y), 1.0)
    end))
    # A second declaration of a value that the submodel has stops, as in a model.
    declared_again = @slic begin
        z ~ normal(0.0, 1.0; n=2)
        z::vector[2]
        z[1:2] ~ normal(5.0, 1.0)
        return sum(z)
    end
    @test occursin("`z::…` gives a value to `z`, which the model has already", refusal(() -> @slic (; x=0.5) begin
        r ~ declared_again()
        x ~ normal(r, 1.0)
    end))
    @test occursin("declares the data `y`", refusal(() -> @slic (; ys=1.0) begin
        r ~ slices(; y=ys)
    end))
    # After the call, `u_z ~ …` observed a `z` that was computed from data, and a declaration replaced it.
    constant = @slic begin
        z = 2.0 * w
        return z + 1.0
    end
    three = @slic begin
        z::vector[3] ~ normal(0.0, 1.0)
        return sum(z)
    end
    @test occursin(taken("u_z"), refusal(() -> @slic data begin
        u ~ constant(; w=2.0)
        u_z ~ normal(0.0, 1.0)
        y ~ normal(u + u_z, 1.0)
    end))
    @test occursin(taken("u_z"), refusal(() -> @slic data begin
        u ~ three()
        u_z::vector[3]
        u_z[1:3] ~ normal(5.0, 1.0)
        y ~ normal(u, 1.0)
    end))
    # What a submodel declares on the way is its own, also in a submodel of a submodel.
    walk = @slic begin
        @scan begin
            h[1] ~ normal(0.0, 1.0)
            for t in 2:T
                h[t] ~ normal(h[t-1], 1.0)
            end
        end
        return h
    end
    typed = @slic (; obs=[0.1, 0.3]) begin
        obs::vector[2] ~ normal(m, 1.0)
    end
    around = @slic begin
        m ~ std_normal()
        v ~ walk(; T)
        w ~ typed(; m)
        return v
    end
    code = stan_code(@slic (; T=3, y=[0.1, 0.2, 0.3]) begin
        u ~ around(; T)
        y ~ normal(u, 1.0)
    end)
    @test occursin("u_v_h[1] ~ normal(0.0, 1.0);", code) && occursin("u_w_obs ~ normal(u_m, 1.0);", code)
    # The other way round inside a submodel, each has its own storage.
    both = @slic begin
        @plate for j in 1:3
            b ~ drawn(; w=x[j], a)
            r[j] = b
        end
        @plate for j in 1:3
            b_z ~ normal(x[j], 1.0)
            q[j] = b_z
        end
        return sum(r) + sum(q)
    end
    density(model, at) = begin
        p = instantiate(stan_model(model); nan_on_error=false)
        @test LogDensityProblems.dimension(p) == length(at)
        LogDensityProblems.logdensity(p, at)
    end
    called = density((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n
            g ~ both(; x, a)
            y[i] ~ normal(g, 1.0)
        end
    end), fill(0.25, 13))
    written = density((@slic data begin
        a ~ std_normal()
        @plate for i in 1:n, j in 1:3
            b[i, j] ~ normal(a * x[j], 1.0)
            c[i, j] ~ normal(x[j], 1.0)
        end
        y[1] ~ normal(sum(b[1, :]) + sum(c[1, :]), 1.0)
        y[2] ~ normal(sum(b[2, :]) + sum(c[2, :]), 1.0)
    end), fill(0.25, 13))
    @test isfinite(called) && called ≈ written
    # A plate in a submodel stores its cells beside a value that the submodel has bound before.
    beside = @slic begin
        z_w ~ normal(5.0, 1.0)
        z ~ plate(; outer=n) do s
            w ~ normal(0.0, 1.0)
            w
        end
        return z_w + sum(z)
    end
    @test density((@slic (; y=0.5) begin
        out ~ plate(; outer=3) do e
            r ~ beside(; n=2)
            r
        end
        y ~ normal(sum(out), 1.0)
    end), fill(0.25, 9)) ≈ -0.5 * (3 * 4.75^2 + 6 * 0.25^2 + (0.5 - 9 * 0.25)^2)
    # What the submodel binds can still be read by its name in the model.
    @test occursin("normal((u + u_z), 1.0)", stan_code(@slic data begin
        a ~ std_normal()
        u ~ drawn(; w=2.0, a)
        y ~ normal(u + u_z, 1.0)
    end))
end
