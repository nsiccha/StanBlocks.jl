"""
Unary `-` and `+` on matrices (and dotted `.-` / `.+`, which canonicalize to
`-` / `+`) trace to `matrix[m, n]` through the `(matrix[m,n],) => matrix[m,n]`
row of `Union{typeof.((+, -))...}` in `src/slic_stan/builtin.jl` (snag
`unary-minus-of-a-dd8ffd08`). Previously only `real`, `vector` and `row_vector`
had one-argument rows, so `N = -(a * A)` and `-(a .* A)` inside a `@plate for`
cell failed at trace time with `tracetype not defined for (-::matrix)!`.
"""
@testitem "slic: unary + and - on matrices" tags=[:slic, :regression, :shapes, :descriptor, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles

    # The reported model: unary minus of a scaled data matrix.
    A = [0.1 0.2; 0.3 0.4]
    y = 0.3
    reported = @slic (; A, y) begin
        a ~ normal(0, 1)
        N = -(a * A)
        y ~ normal(sum(N), 1)
    end
    tp = stan_block(stan_code(reported), "transformed parameters")
    @test occursin("matrix[A_m, A_n] N = (-(a * A));", tp)
    @test stanc_compiles(reported)

    # Unary `-`, `+`, dotted `.-` / `.+`, double negation, and data-only negation
    # across plain, square-constrained, and stochastic matrices.
    rect = [0.1 0.2 0.3; 0.4 0.5 0.6]
    data = (; m = 2, n = 3, A = rect, y = 0.3)
    model(rhs) = StanBlocks.stan.SlicModel(quote
        a ~ normal(0.0, 1.0)
        M::matrix[m, n] ~ normal(0.0, 1.0)
        S::cov_matrix[m] ~ wishart(4.0, identity_matrix(m))
        R::corr_matrix[m] ~ lkj_corr(2.0)
        Lc::cholesky_factor_cov[m] ~ wishart_cholesky(4.0, identity_matrix(m))
        Lr::cholesky_factor_corr[m] ~ lkj_corr_cholesky(2.0)
        Pr::row_stochastic_matrix[m, n] ~ dirichlet(rep_vector(1.0, n))
        Pc::column_stochastic_matrix[m, n] ~ dirichlet(rep_vector(1.0, m))
        out = $rhs
        y ~ normal(sum(out) + a + sum(M) + sum(S) + sum(R) + sum(Lc) + sum(Lr) + sum(Pr) + sum(Pc), 1.0)
    end, data, @__MODULE__)

    tp_cases = [
        :(-(a * A)) => "matrix[A_m, A_n] out = (-(a * A));",
        :(+(a * A)) => "matrix[A_m, A_n] out = (+(a * A));",
        :(.-(a * A)) => "matrix[A_m, A_n] out = (-(a * A));",
        :(.+(a * A)) => "matrix[A_m, A_n] out = (+(a * A));",
        :(-M) => "matrix[m, n] out = (-M);",
        :(+M) => "matrix[m, n] out = (+M);",
        :(-(-M)) => "matrix[m, n] out = (-(-M));",
        :(-S) => "matrix[m, m] out = (-S);",
        :(+S) => "matrix[m, m] out = (+S);",
        :(-R) => "matrix[m, m] out = (-R);",
        :(-Lc) => "matrix[m, m] out = (-Lc);",
        :(-Lr) => "matrix[m, m] out = (-Lr);",
        :(-Pr) => "matrix[m, n] out = (-Pr);",
        :(-Pc) => "matrix[m, n] out = (-Pc);",
    ]
    for (rhs, expected) in tp_cases
        m = model(rhs)
        @test occursin(expected, stan_block(stan_code(m), "transformed parameters"))
        @test stanc_compiles(m)
    end

    # Data-only unary `-` / `+` land in transformed data and evaluate in stan_descriptor.
    td_model = @slic (; A = rect, y = 0.3) begin
        B = -A
        C = +A
        Z::matrix[2, 3] ~ normal(0.0, 1.0; lower = B)
        y ~ normal(sum(Z) + sum(C), 1.0)
    end
    td = stan_block(stan_code(td_model), "transformed data")
    @test occursin("matrix[A_m, A_n] B = (-A);", td)
    @test occursin("matrix[A_m, A_n] C = (+A);", td)
    @test stanc_compiles(td_model)
    z_out = only(o for o in stan_descriptor(td_model).outputs if o.name === :Z)
    @test z_out.dims == (2, 3)
    @test z_out.constraint_values == (lower = -rect,)

    # Annotated `@plate for` cell with `-(a .* A)` over both ragged and fixed matrices,
    # and `plate(...) do` returning a negated matrix cell.
    plate_ragged = @slic (; As = [A, rect], ys = [0.3, 0.4]) begin
        a ~ normal(0, 1)
        @plate for i in eachindex(ys)
            N = -(a .* As[i])
            ys[i] ~ normal(sum(N), 1)
        end
    end
    @test occursin("(-(a .* getindex_RaggedMatrix(As, i)))", stan_block(stan_code(plate_ragged), "model"))
    @test stanc_compiles(plate_ragged)

    plate_fixed = @slic (; A, xs = [0.5, 1.5], ys = [0.3, 0.4], obs = 0.2) begin
        a ~ normal(0, 1)
        Ns ~ plate(; outer = 2) do i
            N = -((a + xs[i]) .* A)
            ys[i] ~ normal(sum(N), 1)
            N
        end
        obs ~ normal(sum(Ns[2]), 1)
    end
    plate_fixed_tp = stan_block(stan_code(plate_fixed), "transformed parameters")
    @test occursin("array[2] matrix[A_m, A_n] Ns;", plate_fixed_tp)
    @test occursin("(-((a + xs[plate_i__pl_1]) .* A))", plate_fixed_tp)
    @test stanc_compiles(plate_fixed)

    # `@deffun @juliacompat` helpers using unary `-` and `+` on matrices.
    @deffun @juliacompat negate_matrix_helper(M::matrix[m, n])::matrix[m, n] = -M
    @deffun @juliacompat plus_matrix_helper(M::matrix[m, n])::matrix[m, n] = +M
    udf_model = @slic (; A = rect, y = 0.3) begin
        a ~ normal(0, 1)
        N = negate_matrix_helper(a * A)
        P = plus_matrix_helper(a * A)
        y ~ normal(sum(N) + sum(P), 1)
    end
    @test stanc_compiles(udf_model)
    @test negate_matrix_helper(rect) == -rect
    @test plus_matrix_helper(rect) == +rect

    # `return_type_of` reflects the matrix shape.
    @test sprint(show, StanBlocks.return_type_of(-, A)) == "matrix[2, 2]"
    @test sprint(show, StanBlocks.return_type_of(+, A)) == "matrix[2, 2]"
    @test sprint(show, StanBlocks.return_type_of(-, rect)) == "matrix[2, 3]"
    @test sprint(show, StanBlocks.return_type_of(+, rect)) == "matrix[2, 3]"

    # Negative control: unary `*` is NOT added for matrices (Stan has no unary `*`).
    @test_throws "tracetype not defined" stan_code(@slic (; A, y) begin
        a ~ normal(0, 1)
        N = *(a * A)
        y ~ normal(sum(N), 1)
    end)
end

"""
BridgeStan end-to-end check: unary `-`, `+` and dotted `.-` on plain and
constrained matrices compile through C++ and evaluate to Julia's negated /
unchanged values with matching gradients.
"""
@testitem "slic: unary + and - on matrices compile and evaluate through BridgeStan" tags=[:slic, :regression, :shapes, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    import BridgeStan, LogDensityProblems, Random

    A = [0.1 0.2 0.3; 0.4 0.5 0.6]
    y = 0.3
    m = @slic (; A, y) begin
        a ~ normal(0.0, 1.0)
        L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(2.0)
        N = -(a * A)
        P = +(a * A)
        D = .-(a .* A)
        NegL = -L
        NegData = -A
        y ~ normal(sum(N) + 0.5 * sum(P) + 0.25 * sum(D) + sum(NegL) + sum(NegData), 1.0)
    end
    p = StanBlocks.instantiate(m; nan_on_error=false)
    names = BridgeStan.param_names(p.model; include_tp=true)
    theta = randn(Random.Xoshiro(20261214), LogDensityProblems.dimension(p))
    draw = Dict(zip(names, BridgeStan.param_constrain(p.model, theta; include_tp=true)))
    grid(name, r, c) = [draw["$name.$i.$j"] for i in 1:r, j in 1:c]
    a = draw["a"]
    L = grid("L", 2, 2)
    @test grid("N", 2, 3) ≈ -(a * A)
    @test grid("P", 2, 3) ≈ +(a * A)
    @test grid("D", 2, 3) ≈ -(a .* A)
    @test grid("NegL", 2, 2) ≈ -L

    # Check gradient agreement against central finite differences.
    lp, g = LogDensityProblems.logdensity_and_gradient(p, theta)
    @test isfinite(lp)
    h = 1e-6
    for i in eachindex(theta)
        tp_vec = copy(theta); tp_vec[i] += h
        tm_vec = copy(theta); tm_vec[i] -= h
        fd = (LogDensityProblems.logdensity(p, tp_vec) - LogDensityProblems.logdensity(p, tm_vec)) / (2h)
        @test isapprox(g[i], fd; rtol=1e-5, atol=1e-6)
    end
end
