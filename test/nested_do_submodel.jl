"""
A sub-model whose collecting `plate(...) do` runs inside the cell of another
plate binds its outer-cell slice directly rather than emitting a colliding
local declaration over the flattened storage (snag `nested-do-plate-b57aaf96`).
Before, `outer_view` stamped `ragged_storage` on the view; returning it from
the sub-model (or aliasing `v = w`, or peeling an element `m = w[j]` from an
array of matrices) copied that mark onto the caller's binding, `_restore_ragged_storage!`
rewrote the binding to the storage's own symbol, and `backward!` re-declared
that symbol inside the outer loop (`stanc`: `Identifier "q_w_cells" is already in use.`).
"""
@testitem "slic: a sub-model's nested do-plate compiles when the outer cell reads it" tags=[:slic, :plate, :submodel, :regression, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    import StanBlocks.stan: stan_descriptor

    # Scalar cells: sum(w), w[j], alias v = w, and direct return with likelihood.
    inner_scalar = @slic begin
        cells ~ plate(eta) do e
            a * e
        end
        return cells
    end
    data_scalar = (; eta=[1.0, 2.0, 0.5], y=[0.3, -0.1, 0.2], k=[2, 1, 3])

    m_sum = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            sum(w)
        end
        y ~ normal(q, 1)
    end
    code_sum = stan_code(m_sum)
    tp_sum = stan_block(code_sum, "transformed parameters")
    @test occursin("vector[sum(q_w_cells__pl_n)] q_w_cells;", tp_sum)
    @test !occursin(r"\] q_w_cells =", tp_sum)
    @test stanc_compiles(m_sum)
    outs = Dict(o.name => o for o in stan_descriptor(m_sum).outputs)
    @test haskey(outs, :q_w_cells)
    @test outs[:q_w_cells].segments == [3, 6, 9]
    @test haskey(outs, :q)
    @test !haskey(outs, :q_w)

    m_idx = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            w[j]
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_idx)

    m_alias = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            v = w
            sum(v)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_alias)

    # Returning the slice directly from the outer plate, both with a downstream
    # likelihood and prior-only.
    m_ret_lik = @slic (; eta=[1.0, 2.0, 0.5], y=0.4, k=[2, 1, 3]) begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            w
        end
        y ~ normal(sum(q[1]), 1)
    end
    @test stanc_compiles(m_ret_lik)

    m_ret_prior = @slic (; eta=[1.0, 2.0, 0.5], k=[2, 1, 3]) begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            w
        end
    end
    @test stanc_compiles(m_ret_prior)

    # Vector cells (`matrix[2, sum(n)]` storage, `[:, start:end]` view).
    inner_vec = @slic begin
        cells ~ plate(eta) do e
            [a * e, 2.0]
        end
        return cells
    end
    m_vec_col = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_vec(; eta=eta, a=a)
            sum(col(w, j))
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_vec_col)

    m_vec_slice = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_vec(; eta=eta, a=a)
            v = w
            u = v[:, j]
            sum(u) + a * cols(v)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_vec_slice)

    # Matrix cells (`array[sum(n)] matrix[2, 2]` storage): both direct indexing
    # and binding a peeled matrix element `m = w[j]` (which must not inherit the
    # flattened-storage mark).
    inner_mat = @slic begin
        cells ~ plate(eta) do e
            (a * e) * M
        end
        return cells
    end
    data_mat = (; eta=[1.0, 2.0, 0.5], M=[1.0 0.5; -0.5 2.0], y=[0.3, -0.1, 0.2], k=[2, 1, 3])
    m_mat = @slic data_mat begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_mat(; eta=eta, M=M, a=a)
            v = w
            m = v[j]
            sum(m)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_mat)

    # Constrained vector cells (`array[sum(n)] simplex[3]` storage).
    inner_simplex = @slic begin
        cells ~ plate(eta) do e
            p::simplex[3] ~ dirichlet([1.0, 1.0, 1.0])
            p
        end
        return cells
    end
    m_simplex = @slic (; eta=[1.0, 2.0, 0.5], x=[1.0, -0.5, 0.25], y=[0.3, -0.1, 0.2], k=[2, 1, 3]) begin
        q ~ plate(k) do j
            w ~ inner_simplex(; eta=eta)
            dot_product(w[j], x)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_simplex)

    # Cross-block splits: observation inside the outer cell (`model` + `gq`),
    # data-only inner plate read by parameter-dependent outer cell (`td` + `tp`),
    # and sampled inner cells.
    m_obs_cell = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(y) do yi
            w ~ inner_scalar(; eta=eta, a=a)
            yi ~ normal(sum(w), 1)
            sum(w)
        end
    end
    @test stanc_compiles(m_obs_cell)

    inner_data = @slic begin
        cells ~ plate(eta) do e
            2.0 * e
        end
        return cells
    end
    m_data_inner = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_data(; eta=eta)
            a * sum(w)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_data_inner)

    inner_sampled = @slic begin
        cells ~ plate(eta) do e
            t ~ normal(a * e, 1)
            t
        end
        return cells
    end
    m_sampled_obs = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(y) do yi
            w ~ inner_sampled(; eta=eta, a=a)
            yi ~ normal(sum(w), 1)
        end
    end
    @test stanc_compiles(m_sampled_obs)

    # Varying per-outer-cell inner counts, including an empty group.
    m_ragged_counts = @slic (; ys=[[1.0, 2.0], Float64[], [0.5, 1.5, 2.5]], obs=[0.3, -0.1, 0.2]) begin
        a ~ normal(0, 1)
        q ~ plate(ys) do g
            w ~ inner_scalar(; eta=g, a=a)
            sum(w)
        end
        obs ~ normal(q, 1)
    end
    @test stanc_compiles(m_ragged_counts)

    # Outer `@plate for` calling the sub-model (two loops in one model).
    m_outer_for = @slic data_scalar begin
        a ~ normal(0, 1)
        @plate for j in 1:length(k)
            w ~ inner_scalar(; eta=eta, a=a)
            q1[j] = sum(w)
        end
        @plate for j in 1:length(k)
            w ~ inner_scalar(; eta=eta, a=a)
            q2[j] = w[k[j]]
        end
        y ~ normal(q1 + q2, 1)
    end
    @test stanc_compiles(m_outer_for)

    # Sub-model calling sub-model, outer plate inside a sub-model, returning a
    # cell binding, returning a tuple of dense views, and direct nesting alias.
    mid = @slic begin
        w ~ inner_scalar(; eta=eta, a=a)
        return w
    end
    m_mid = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            r ~ mid(; eta=eta, a=a)
            sum(r)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_mid)

    outer_sub = @slic begin
        q ~ plate(k) do j
            w ~ inner_scalar(; eta=eta, a=a)
            sum(w)
        end
        return q
    end
    m_outer_sub = @slic data_scalar begin
        a ~ normal(0, 1)
        out ~ outer_sub(; eta=eta, k=k, a=a)
        y ~ normal(out, 1)
    end
    @test stanc_compiles(m_outer_sub)

    inner_binding = @slic begin
        cells ~ plate(eta) do e
            t = a * e
            t + 1.0
        end
        return cells_t
    end
    m_binding = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_binding(; eta=eta, a=a)
            sum(w)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_binding)

    inner_tup = @slic begin
        cells ~ plate(eta) do e
            t = a * e
            t + 1.0
        end
        return (; c=cells, t=cells_t)
    end
    m_tup = @slic data_scalar begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_tup(; eta=eta, a=a)
            v = w.c
            sum(v) + sum(w.t)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_tup)

    m_direct_alias = @slic data_mat begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            cells ~ plate(eta) do e
                (a * e) * M
            end
            v = cells
            m = v[j]
            sum(m)
        end
        y ~ normal(q, 1)
    end
    @test stanc_compiles(m_direct_alias)
end

@testitem "slic: a sub-model's nested do-plate matches the @plate for density and gradient" tags=[:slic, :plate, :submodel, :regression, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using LogDensityProblems, Random

    inner_do = @slic begin
        cells ~ plate(eta) do e
            a * e
        end
        return cells
    end
    inner_loop = @slic begin
        @plate for i in eachindex(eta)
            cells[i] = a * eta[i]
        end
        return cells
    end
    data = (; eta=[1.0, 2.0, 0.5], y=[0.3, -0.1, 0.2], k=[2, 1, 3])
    rng = Xoshiro(20270101)
    xs = [randn(rng, 1) for _ in 1:3]

    # Scalar sum(w), w[j], and v = w match the @plate for reference.
    p_loop_sum = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_loop(; eta=eta, a=a)
            sum(w)
        end
        y ~ normal(q, 1)
    end))
    p_do_sum = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_do(; eta=eta, a=a)
            sum(w)
        end
        y ~ normal(q, 1)
    end))
    p_do_alias = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_do(; eta=eta, a=a)
            v = w
            sum(v)
        end
        y ~ normal(q, 1)
    end))
    for x in xs
        lr, gr = LogDensityProblems.logdensity_and_gradient(p_loop_sum, x)
        @test LogDensityProblems.logdensity_and_gradient(p_do_sum, x) == (lr, gr)
        @test LogDensityProblems.logdensity_and_gradient(p_do_alias, x) == (lr, gr)
    end

    p_loop_idx = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_loop(; eta=eta, a=a)
            w[j]
        end
        y ~ normal(q, 1)
    end))
    p_do_idx = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_do(; eta=eta, a=a)
            w[j]
        end
        y ~ normal(q, 1)
    end))
    for x in xs
        @test LogDensityProblems.logdensity_and_gradient(p_do_idx, x) ==
              LogDensityProblems.logdensity_and_gradient(p_loop_idx, x)
    end

    # Vector cells: sum(col(w, j)) matches the @plate for reference.
    inner_vec_do = @slic begin
        cells ~ plate(eta) do e
            [a * e, 2.0]
        end
        return cells
    end
    inner_vec_loop = @slic begin
        @plate for i in eachindex(eta)
            cells[:, i] = [a * eta[i], 2.0]
        end
        return cells
    end
    p_vec_do = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_vec_do(; eta=eta, a=a)
            sum(col(w, j))
        end
        y ~ normal(q, 1)
    end))
    p_vec_loop = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_vec_loop(; eta=eta, a=a)
            sum(col(w, j))
        end
        y ~ normal(q, 1)
    end))
    for x in xs
        @test LogDensityProblems.logdensity_and_gradient(p_vec_do, x) ==
              LogDensityProblems.logdensity_and_gradient(p_vec_loop, x)
    end

    # Matrix cells: peeling m = w[j] matches the @plate for reference.
    inner_mat_do = @slic begin
        cells ~ plate(eta) do e
            (a * e) * M
        end
        return cells
    end
    inner_mat_loop = @slic begin
        @plate for i in eachindex(eta)
            cells[i] = (a * eta[i]) * M
        end
        return cells
    end
    data_mat = (; eta=[1.0, 2.0, 0.5], M=[1.0 0.5; -0.5 2.0], y=[0.3, -0.1, 0.2], k=[2, 1, 3])
    p_mat_do = instantiate(stan_model(@slic data_mat begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_mat_do(; eta=eta, M=M, a=a)
            m = w[j]
            sum(m)
        end
        y ~ normal(q, 1)
    end))
    p_mat_loop = instantiate(stan_model(@slic data_mat begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_mat_loop(; eta=eta, M=M, a=a)
            m = w[j]
            sum(m)
        end
        y ~ normal(q, 1)
    end))
    for x in xs
        @test LogDensityProblems.logdensity_and_gradient(p_mat_do, x) ==
              LogDensityProblems.logdensity_and_gradient(p_mat_loop, x)
    end

    # Varying per-outer-cell counts (including an empty group) with an outer-cell
    # observation match the unrolled model.
    ys = [[1.0, 2.0], Float64[], [0.5, 1.5, 2.5]]
    obs = [0.3, -0.1, 0.2]
    p_nested_obs = instantiate(stan_model(@slic (; ys, obs) begin
        a ~ normal(0, 1)
        q ~ plate(ys, obs) do g, yi
            w ~ inner_do(; eta=g, a=a)
            yi ~ normal(sum(w), 1)
        end
    end))
    p_unrolled_obs = instantiate(stan_model(@slic (; g1=ys[1], g3=ys[3], obs) begin
        a ~ normal(0, 1)
        obs[1] ~ normal(sum(a * g1), 1)
        obs[2] ~ normal(0.0, 1)
        obs[3] ~ normal(sum(a * g3), 1)
    end))
    # Use `propto=false` so the constant empty-group observation `obs[2] ~ normal(0.0, 1)`
    # is kept identically to `normal(sum(w), 1)` where `sum(w)` is a zero-valued Stan var.
    for x in xs
        ln, gn = BridgeStan.log_density_gradient(p_nested_obs.model, x; propto=false)
        lu, gu = BridgeStan.log_density_gradient(p_unrolled_obs.model, x; propto=false)
        @test ln ≈ lu atol=1e-12
        @test gn ≈ gu atol=1e-12
    end

    # Passing the view to an `@inline` helper that reassigns its parameter must
    # keep the inline local separate from the flattened storage.
    @deffun @inline shifted_twice(v) = begin
        u = v
        u = u .+ 1.0
        sum(u)
    end
    p_inline = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_do(; eta=eta, a=a)
            shifted_twice(w) + sum(w)
        end
        y ~ normal(q, 1)
    end))
    p_inline_ref = instantiate(stan_model(@slic data begin
        a ~ normal(0, 1)
        q ~ plate(k) do j
            w ~ inner_loop(; eta=eta, a=a)
            sum(w .+ 1.0) + sum(w)
        end
        y ~ normal(q, 1)
    end))
    for x in xs
        li, gi = LogDensityProblems.logdensity_and_gradient(p_inline, x)
        lr, gr = LogDensityProblems.logdensity_and_gradient(p_inline_ref, x)
        @test li ≈ lr atol=1e-12
        @test gi ≈ gr atol=1e-12
    end
end
