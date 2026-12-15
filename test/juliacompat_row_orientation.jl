"""
Stan row vectors keep their orientation in a `@juliacompat` method's own body
and in descriptor evaluation (todo `1xk2in0`). A Julia vector has no
orientation, so before this a row read of a matrix, `to_row_vector`, or a
`row_vector` argument behaved as a column: `append_row` concatenated,
`r * v` failed, `v * r` failed and `cols(r)` was 1. Callers still receive the
plain vectors they always did.
"""
@testsnippet JuliaCompatRowHelpers begin
    using StanBlocks, LinearAlgebra
    import StanBlocks.stan: @deffun, stan_code, stanc_check
    rowhelpers = Module(:JuliaCompatRowHelpers)
    Core.eval(rowhelpers, :(using StanBlocks; import StanBlocks.stan: @deffun))
    Core.eval(rowhelpers, quote
        @deffun @juliacompat begin
            jr_stack_reads(A::matrix[m, n])::matrix[2, n] = append_row(A[1, :], A[2, :])
            jr_stack_rows(x::vector[n], y::vector[n])::matrix[2, n] = append_row(to_row_vector(x), to_row_vector(y))
            jr_stack_cols(x::vector[n], y::vector[n])::vector[2 * n] = append_row(x, y)
            jr_repeat_arg(r::row_vector[n], k::int)::matrix[k, n] = rep_matrix(r, k)
            jr_repeat_read(A::matrix[m, n], k::int)::matrix[k, n] = rep_matrix(A[1, :], k)
            jr_repeat_col(x::vector[n], k::int)::matrix[n, k] = rep_matrix(x, k)
            jr_read_times(A::matrix[m, n], th::vector[n])::real = A[1, :] * th
            jr_arg_times(r::row_vector[n], th::vector[n])::real = r * th
            jr_adjoint_times(x::vector[n], th::vector[n])::real = x' * th
            jr_outer_arg(v::vector[m], r::row_vector[n])::matrix[m, n] = v * r
            jr_outer_read(v::vector[m], A::matrix[k, n])::matrix[m, n] = v * A[1, :]
            jr_outer_adjoint(v::vector[m], x::vector[n])::matrix[m, n] = v * x'
            jr_rdp_vectors(x::vector[n], y::vector[n])::vector[n] = rows_dot_product(x, y)
            jr_rdp_rows(x::row_vector[n], y::row_vector[n])::vector[1] = rows_dot_product(x, y)
            jr_cdp_vectors(x::vector[n], y::vector[n])::row_vector[1] = columns_dot_product(x, y)
            jr_cdp_rows(x::row_vector[n], y::row_vector[n])::row_vector[n] = columns_dot_product(x, y)
            jr_rds_vector(x::vector[n])::vector[n] = rows_dot_self(x)
            jr_rds_row(x::row_vector[n])::vector[1] = rows_dot_self(x)
            jr_cds_vector(x::vector[n])::row_vector[1] = columns_dot_self(x)
            jr_cds_row(x::row_vector[n])::row_vector[n] = columns_dot_self(x)
            jr_rdp_matrices(A::matrix[m, n], B::matrix[m, n])::vector[m] = rows_dot_product(A, B)
            jr_cols(r::row_vector[n])::int = cols(r)
            jr_rows(r::row_vector[n])::int = rows(r)
            jr_add_row(X::matrix[m, n], r::row_vector[n])::matrix[m, n] = X .+ r
            jr_times_rows(A::matrix[m, n], r::row_vector[n])::row_vector[n] = A[1, :] .* r
            jr_transpose_outer(r::row_vector[n], s::row_vector[k])::matrix[n, k] = r' * s
            jr_range_read(A::matrix[m, n], th::vector[2])::real = A[1, 1:2] * th
            jr_row_builtin(A::matrix[m, n], th::vector[n])::real = row(A, 1) * th
            jr_join_rows(r::row_vector[n], s::row_vector[k])::row_vector[n + k] = append_col(r, s)
            jr_local(x::vector[n], th::vector[n])::real = begin
                r::row_vector[n] = to_row_vector(x)
                r * th
            end
            jr_exp(r::row_vector[n], th::vector[n])::real = exp(r) * th
            jr_arith(r::row_vector[n], th::vector[n])::real = (2.0 * r + r) * th
            jr_row_matrix(r::row_vector[n], B::matrix[n, k])::row_vector[k] = r * B
            jr_cumsum(r::row_vector[n], th::vector[n])::real = cumulative_sum(r) * th
            jr_make_row(x::vector[n])::row_vector[n] = to_row_vector(x)
            jr_use_row(x::vector[n], y::vector[n])::real = jr_make_row(x) * y
            jr_stack_made(x::vector[n])::matrix[2, n] = append_row(jr_make_row(x), jr_make_row(x))
            jr_pass_row(r::row_vector[n], th::vector[n])::real = jr_arg_times(r, th)
            jr_identity(r::row_vector[n])::row_vector[n] = r
            jr_fill_local(x::vector[n])::matrix[2, n] = begin
                r::row_vector[n]
                for i in 1:n
                    r[i] = 2.0 * x[i]
                end
                append_row(r, to_row_vector(x))
            end
        end
    end)
    rowcall(f, args...) = Base.invokelatest(getproperty(rowhelpers, f), args...)
end

@testitem "@juliacompat: row vectors keep Stan's orientation in Julia" tags=[:slic, :juliacompat, :regression] setup=[JuliaCompatRowHelpers] begin
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    x, y, th = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.5, -1.0, 2.0]
    v, B = [1.0, 2.0], [1.0 0.0; 0.0 1.0; 2.0 3.0]
    X = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0]
    inputs = deepcopy((A, x, y, th, v, B, X))

    # append_row of rows stacks them; of vectors it concatenates.
    @test rowcall(:jr_stack_reads, A) == A
    @test rowcall(:jr_stack_rows, x, y) == [x'; y']
    @test rowcall(:jr_stack_cols, x, y) == vcat(x, y)
    # rep_matrix of a row repeats rows; of a vector, columns.
    @test rowcall(:jr_repeat_arg, x, 2) == [x'; x']
    @test rowcall(:jr_repeat_read, A, 2) == [A[1:1, :]; A[1:1, :]]
    @test rowcall(:jr_repeat_col, x, 2) == [x x]
    # A row times a column is a real; a column times a row, a matrix.
    @test rowcall(:jr_read_times, A, th) ≈ dot(A[1, :], th)
    @test rowcall(:jr_arg_times, x, th) ≈ dot(x, th)
    @test rowcall(:jr_adjoint_times, x, th) ≈ dot(x, th)
    @test rowcall(:jr_outer_arg, v, x) == v * x'
    @test rowcall(:jr_outer_read, v, A) == v * A[1, :]'
    @test rowcall(:jr_outer_adjoint, v, x) == v * x'
    @test rowcall(:jr_transpose_outer, x, v) == x * v'
    @test rowcall(:jr_range_read, A, [1.0, 1.0]) ≈ 3.0
    @test rowcall(:jr_row_builtin, A, th) ≈ dot(A[1, :], th)
    # rows_ and columns_ products of vectors and of rows.
    @test rowcall(:jr_rdp_vectors, x, y) == x .* y
    @test rowcall(:jr_rdp_rows, x, y) == [dot(x, y)]
    @test rowcall(:jr_cdp_vectors, x, y) == [dot(x, y)]
    @test rowcall(:jr_cdp_rows, x, y) == x .* y
    @test rowcall(:jr_rds_vector, x) == x .^ 2
    @test rowcall(:jr_rds_row, x) == [dot(x, x)]
    @test rowcall(:jr_cds_vector, x) == [dot(x, x)]
    @test rowcall(:jr_cds_row, x) == x .^ 2
    @test rowcall(:jr_rdp_matrices, A, A) == vec(sum(A .* A; dims=2))
    # A row vector has one row and n columns.
    @test rowcall(:jr_cols, x) == 3
    @test rowcall(:jr_rows, x) == 1
    # Broadcasts: a row against a matrix adds to every row; rows stay rows.
    @test rowcall(:jr_add_row, X, th) == X .+ th'
    @test rowcall(:jr_times_rows, A, th) == A[1, :] .* th
    @test rowcall(:jr_join_rows, x, v) == vcat(x, v)
    @test rowcall(:jr_local, x, th) ≈ dot(x, th)
    @test rowcall(:jr_exp, x, th) ≈ dot(exp.(x), th)
    @test rowcall(:jr_arith, x, th) ≈ 3 * dot(x, th)
    @test rowcall(:jr_row_matrix, x, B) == vec(x' * B)
    @test rowcall(:jr_cumsum, x, th) ≈ dot(cumsum(x), th)
    @test rowcall(:jr_fill_local, x) == [2x'; x']
    # Another helper's declared row result is a row in a calling body.
    @test rowcall(:jr_use_row, x, y) ≈ dot(x, y)
    @test rowcall(:jr_stack_made, x) == [x'; x']
    @test rowcall(:jr_pass_row, x, th) ≈ dot(x, th)

    # Callers receive row results as the plain vectors they always did.
    for (f, args) in ((:jr_make_row, (x,)), (:jr_identity, (x,)), (:jr_join_rows, (x, v)),
                      (:jr_times_rows, (A, th)), (:jr_cdp_rows, (x, y)), (:jr_row_matrix, (x, B)))
        @test rowcall(f, args...) isa Vector{Float64}
    end
    # A declared matrix argument holding integers still reads a row as a row.
    @test rowcall(:jr_read_times, [1 2 3; 4 5 6], th) ≈ dot([1.0, 2.0, 3.0], th)
    # The inputs are unchanged.
    @test (A, x, y, th, v, B, X) == inputs
end

@testitem "@juliacompat: row-orientation helpers remain valid Stan" tags=[:slic, :juliacompat, :stanc] setup=[JuliaCompatRowHelpers] begin
    model = Core.eval(rowhelpers, quote
        @slic (; A = [1.0 2.0 3.0; 4.0 5.0 6.0], x = [1.0, 2.0, 3.0], th = [0.5, -1.0, 2.0], v = [1.0, 2.0]) begin
            a = jr_stack_reads(A)
            b = jr_read_times(A, th)
            c = jr_outer_read(v, A)
            d = jr_cdp_rows(to_row_vector(x), to_row_vector(th))
            e = jr_use_row(x, th)
            f = jr_cols(to_row_vector(x))
            g = jr_fill_local(x)
            h = jr_repeat_read(A, 2)
            i = jr_transpose_outer(to_row_vector(x), to_row_vector(v))
            j = jr_rdp_rows(to_row_vector(x), to_row_vector(th))
            k = jr_pass_row(to_row_vector(x), th)
            l = jr_stack_made(x)
            o = jr_cumsum(to_row_vector(x), th) + jr_exp(to_row_vector(x), th)
        end
    end)
    code = stan_code(model)
    @test occursin("jr_stack_reads(A)", code)
    @test stanc_check(code; warn_pedantic=false).ok
end

@testsnippet RowExpressionModel begin
    # A row read, a row product, a row stack, a rows_ product and an outer
    # product, each able to set a bound and the size of a parameter.
    function row_expression_model()
        stan_model(@slic (; X = [1.0 2.0; 3.0 4.0], w = [10.0, 20.0], pick = 1, y = 0.25) begin
            F = X[1, :] * w
            G = cols(X[1, :])
            H = append_row(X[1, :], to_row_vector(w))
            K = rows_dot_product(to_row_vector(w), to_row_vector(w))
            L = w * to_row_vector(w)
            lo = pick == 1 ? F : pick == 2 ? 1.0 * G : pick == 3 ? H[2, 1] : pick == 4 ? K[1] : L[1, 2]
            n = lo > 15.0 ? 3 : 1
            u::vector[n] ~ std_normal()
            s ~ flat(; lower = lo)
            y ~ normal(s + sum(u), 1.0)
        end)
    end
    function each_row_expression(check, m)
        for (X, w) in (([1.0 2.0; 3.0 4.0], [10.0, 20.0]), ([1.0 9.0 3.0; 4.0 5.0 6.0], [1.0, 2.0, 3.0]))
            bounds = (X[1, :]' * w, size(X, 2), w[1], w' * w, w[1] * w[2])
            for (pick, lower) in enumerate(bounds)
                check(m(; X, w, pick), float(lower))
            end
        end
    end
end

@testitem "slic: row expressions determine descriptor bounds and draw sizes" tags=[:slic, :descriptor, :interface, :regression] setup=[StanBlocksImports, RowExpressionModel] begin
    # A regular file cannot hold a compiled artifact: evaluate in Julia.
    withenv("STANBLOCKS_BUILD_DIR" => @__FILE__) do
        each_row_expression(row_expression_model()) do bound, lower
            d = stan_descriptor(bound)
            interface = stan_interface(d)
            n = lower > 15.0 ? 3 : 1
            @test only(o for o in d.outputs if o.name === :s).constraint_values.lower == lower
            @test only(o for o in d.outputs if o.name === :u).dims == (n,)
            @test only(o for o in interface["outputs"] if o["name"] == "u")["dims"] == [n]
            @test stan_unc_names(d) == interface["unconstrained"] == [["u.$i" for i in 1:n]; "s"]
        end
    end
end

@testitem "slic: row-expression descriptor agrees with BridgeStan" tags=[:slic, :descriptor, :interface, :bridgestan] setup=[StanBlocksImports, RowExpressionModel] begin
    m = row_expression_model()
    lib = stan_library(stan_code(m))
    each_row_expression(m) do bound, lower
        native = BridgeStan.StanModel(lib, stan_data_json(bound); warn = false)
        d = stan_descriptor(bound)
        @test stan_unc_names(d) == BridgeStan.param_unc_names(native)
        # Stan maps the final unconstrained zero to lower + exp(0).
        draw = BridgeStan.param_constrain(native, zeros(BridgeStan.param_unc_num(native)))
        @test only(o for o in d.outputs if o.name === :s).constraint_values.lower ≈ last(draw) - 1 ≈ lower
    end
end
