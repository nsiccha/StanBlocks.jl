"""
Verify `slic: integer powers, remainders, scalar fills and range plates compile` and
`slic: a call without a method and an unusable range or fill are refused`.

Each program here traced without complaint, or stopped with an unrelated message,
and only stanc reported the problem, against the generated program (todo `10u4vq1`).
Now it compiles with its Julia meaning, or is refused naming what to write.
"""
@testitem "slic: integer powers, remainders, scalar fills and range plates compile" tags=[:slic, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        @juliacompat late_rem(k::int, m::int)::int = k % m
        late_vector(n::int)::vector[n] = begin
            z::vector[n]
            z .= 1.5
            z
        end
        late_row(n::int)::row_vector[n] = begin
            z::row_vector[n]
            z .= 2
            z
        end
        late_matrix(m::int, n::int)::matrix[m, n] = begin
            z::matrix[m, n]
            z .= 0
            z[1, :] .= 3.0
            z
        end
        late_ints(n::int)::int[n] = begin
            z::int[n]
            z .= 4
            z
        end
        late_vectors(m::int, n::int)::vector[m, n] = begin
            z::vector[m, n]
            z .= 0.5
            z[1] .= 1
            z
        end
        late_matrices(m::int, n::int)::real = begin
            z::matrix[m, n, 2]
            z .= 0.25
            sum(z[m])
        end
        # A scalar local keeps its plain reassignment, and its result size.
        late_scalar(n::int)::real = begin
            s = 1.0
            s .= 2.0
            s
        end
    end

    m = @slic (; k = 3, n = -7, y = 0.3) begin
        s ~ normal(0.0, 1.0)
        h = k^2
        r = n % k
        power = s + k^2 / 2
        remainder = s + r
        called = s + late_rem(n, k)
        filled = s + sum(late_vector(k)) + sum(late_row(k))
        rows = s + sum(late_matrix(2, k))
        ints = s + sum(late_ints(k))
        nested = s + sum(late_vectors(2, k)[1]) + sum(late_vectors(2, k)[2])
        blocks = s + late_matrices(2, k)
        scalar = s + late_scalar(k)
        y ~ normal(s + h, 1.0)
    end
    code = stan_code(m)
    @test occursin("real h = (k ^ 2);", code)
    @test occursin("int r = (n % k);", code)
    @test stanc_compiles(m)
    p = instantiate(stan_model(m))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    values = BridgeStan.param_constrain(p.model, [0.0]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    at_zero(name) = values[findfirst(==(name), names)]
    @test at_zero("power") == 3^2 / 2
    @test at_zero("remainder") == at_zero("called") == -7 % 3 == Base.invokelatest(late_rem, -7, 3)
    @test at_zero("filled") == 3 * 1.5 + 3 * 2
    @test at_zero("rows") == 3 * 3.0
    @test at_zero("ints") == 3 * 4
    @test at_zero("nested") == 3 * 1 + 3 * 0.5
    @test at_zero("blocks") == 3 * 2 * 0.25
    @test at_zero("scalar") == 2.0

    # A plate over `1:k` binds the cell index, like the `for` form.
    y = [0.1, 0.2, 0.3]
    ranged = @slic (; k = 3, y) begin
        x ~ plate(1:k) do i
            z ~ normal(i, 1)
            y[i] ~ normal(z, 1)
            z
        end
    end
    paired = @slic (; k = 3, y) begin
        x ~ plate(1:k, y) do i, yi
            z ~ normal(i, 1)
            yi ~ normal(z, 1)
            z
        end
    end
    indexed = @slic (; y) begin
        x ~ plate(y, eachindex(y)) do yi, i
            z ~ normal(i, 1)
            yi ~ normal(z, 1)
            z
        end
    end
    @test occursin("vector[k] x_z;", stan_code(ranged))
    @test all(stanc_compiles, (ranged, paired, indexed))
    theta = [0.5, -0.5, 1.0]
    expected = -0.5 * sum(abs2, theta .- (1:3)) - 0.5 * sum(abs2, y .- theta)
    lp(model) = BridgeStan.log_density(instantiate(stan_model(model)).model, theta)
    @test lp(ranged) ≈ expected
end

@testitem "slic: a call without a method and an unusable range or fill are refused" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    @deffun begin
        late_int_only(k::int)::real = k * 1.0
        late_unmatched(r::real)::real = late_int_only(r)
        late_unmatched_branch(r::real)::real = begin
            if r > 0
                return late_int_only(r)
            end
            return r
        end
        late_matched(k::int)::real = late_int_only(k)
        # Stan resolves its own functions, with or without a StanBlocks signature.
        late_native(r::real)::real = std_normal_lpdf(r)
        late_square(k::int)::int = k^2
        late_square_local(k::int)::int = begin
            m = k
            m = m^2
            m
        end
        late_real_fill(n::int)::int[n] = begin
            z::int[n]
            z .= 1.5
            z
        end
    end
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    data = (; k = 3, y = [0.1, 0.2, 0.3])

    for m in (@slic(data, begin b ~ normal(0, 1); y ~ normal(late_unmatched(b), 1) end),
              @slic(data, begin b ~ normal(0, 1); y ~ normal(late_unmatched_branch(b), 1) end))
        @test occursin("matches no method of `late_int_only`", errmsg(m))
    end
    @test stanc_compiles(@slic(data, begin b ~ normal(late_matched(k), 1); y ~ normal(late_native(b), 1) end))

    # Stan's `int ^ int` is a real, so it cannot stand where an integer is needed.
    for m in (@slic(data, begin v ~ normal(0, 1; n = k^2); y ~ normal(sum(v), 1) end),
              @slic(data, begin h = k^2; v ~ normal(0, 1; n = h); y ~ normal(sum(v), 1) end),
              @slic(data, begin y ~ normal(late_square(k), 1) end),
              @slic(data, begin y ~ normal(late_square_local(k), 1) end))
        @test occursin("`k * k`", errmsg(m))
    end
    @test stanc_compiles(@slic(data, begin v ~ normal(0, 1; n = k * k); y ~ normal(sum(v), 1) end))

    @test occursin("fills an integer array with the real `1.5`",
        errmsg(@slic(data, begin b ~ normal(0, 1); y ~ normal(b * sum(late_real_fill(k)), 1) end)))
    @test occursin("a plate iterates a full `1:N` range (got `2:k`)",
        errmsg(@slic(data, begin x ~ plate(2:k) do i; z ~ normal(0, 1); z end end)))
    @test occursin("a plate iterates a full `1:N` range (got `1:2:k`)",
        errmsg(@slic(data, begin x ~ plate(1:2:k) do i; z ~ normal(0, 1); z end end)))
    # A range is held to the other iterables' length, on either side.
    for m in (@slic((; k = 2, y = data.y), begin x ~ plate(1:k, y) do i, yi; z ~ normal(i, 1); yi ~ normal(z, 1); z end end),
              @slic((; k = 2, y = data.y), begin x ~ plate(y, 1:k) do yi, i; z ~ normal(i, 1); yi ~ normal(z, 1); z end end))
        @test occursin("every positional is indexed", errmsg(m)) || occursin("so the lengths agree", errmsg(m))
    end
end

"""
Verify `slic: a type with two pairs of brackets is refused`.

`vector[n][m]` was read as `vector[m]`: the last pair replaced the first without an
error, so the program declared another shape than it spelled (todo `071c8e8`). The
supported spelling of `m` vectors of length `n` is `vector[m, n]`.
"""
@testitem "slic: a type with two pairs of brackets is refused" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    cause(e) = e isa LoadError ? cause(e.error) : e
    errmsg(f) = try (f(); "") catch e; sprint(showerror, cause(e)) end
    defined(def) = errmsg(() -> Core.eval(@__MODULE__, def))
    built(m) = errmsg(() -> stan_code(m))
    names_fix(msg, wrong, right) = occursin("`$wrong` has 2 pairs of brackets", msg) &&
        occursin("write `$right`.", msg)

    # Results, arguments, type tokens and locals of a `@deffun`, as it is defined.
    for (def, (wrong, right)) in (
        :(@deffun two_result(m::int, n::int)::vector[n][m] = rep_array(rep_vector(0.5, n), m)) =>
            ("two_result(m::int, n::int)::vector[n][m]", "two_result(m::int, n::int)::vector[m, n]"),
        :(@deffun two_arg(x::vector[n][m])::real = sum(x[1])) => ("x::vector[n][m]", "x::vector[m, n]"),
        :(@deffun two_token(vector[n][m])::real = n * 1.0) => ("vector[n][m]", "vector[m, n]"),
        :(@deffun two_keyword(x::real; w::matrix[k, l][m]=x)::real = x) =>
            ("w::matrix[k, l][m]", "w::matrix[m, k, l]"),
        :(@deffun begin @inline two_inline(x::int[n][m])::int = x[1, 1] end) =>
            ("x::int[n][m]", "x::int[m, n]"),
        :(@deffun two_local(m::int, n::int)::real = begin
            z::vector[n][m]
            z .= 0.5
            sum(z[1])
        end) => ("z::vector[n][m]", "z::vector[m, n]"),
        :(@deffun two_assigned(m::int, n::int)::real = begin
            z::vector[n + 1][m] = rep_array(rep_vector(0.5, n + 1), m)
            sum(z[1])
        end) => ("z::vector[n + 1][m]", "z::vector[m, n + 1]"),
        :(@deffun two_computed(x::vector[k], m::int, n::int)::real = begin
            z::typeof(x)[n][m]
            z[1, 1] = 0.5
            z[1, 1]
        end) => ("z::typeof(x)[n][m]", "z::typeof(x)[m, n]"),
        :(@deffun begin @juliacompat two_julia(m::int, n::int)::real = begin
            z::vector[n][m]
            z .= 0.5
            sum(z[1])
        end end) => ("z::vector[n][m]", "z::vector[m, n]"),
        :(@slic two_submodel(x::vector[n][m]) = begin b ~ normal(0, 1) end) =>
            ("x::vector[n][m]", "x::vector[m, n]"),
    )
        @test names_fix(defined(def), wrong, right)
    end

    family = :(shift(x::vector[n][m])::real = sum(x[1]))
    @test names_fix(errmsg(() -> ValueUDF(:shift, family, @__MODULE__)), "x::vector[n][m]", "x::vector[m, n]")

    # Declarations in a model, when it is built.
    data = (; m = 3, n = 2, y = 0.3)
    for model in (
        @slic(data, begin b ~ normal(0, 1); z::vector[n][m]; z[1] ~ normal(b, 1) end),
        @slic(data, begin b ~ normal(0, 1); z::vector[n][m] ~ normal(b, 1) end),
        @slic(data, begin b ~ normal(0, 1); z::vector[n][m] = rep_array(rep_vector(b, n), m) end),
        @slic(data, begin x ~ plate(1:m) do i; z::vector[n][m] ~ normal(0, 1); sum(z[1]) end end),
        @slic(data, begin @plate for i in 1:m; z::vector[n][m] ~ normal(0, 1) end end),
    )
        @test names_fix(built(model), "z::vector[n][m]", "z::vector[m, n]")
    end

    # One pair works in each of these places.
    @deffun begin
        one_result(m::int, n::int)::vector[m, n] = begin
            z::vector[m, n]
            z .= 0.5
            z
        end
        one_arg(x::vector[m, n])::real = sum(x[m])
        one_computed(x::vector[k], m::int, n::int)::real = begin
            z::typeof(x)[m, n]
            z .= 0.5
            z[1, 1]
        end
    end
    m = @slic data begin
        b ~ normal(0, 1)
        z::vector[m, n] ~ multi_normal(rep_vector(b, n), identity_matrix(n))
        y ~ normal(sum(z[m]) + one_arg(one_result(m, n)) + one_computed(z[1], m, n), 1)
    end
    @test occursin("array[m] vector[n] z;", stan_code(m))
    @test stanc_compiles(m)
end
