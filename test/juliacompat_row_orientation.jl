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
            jr_update(r::row_vector[n], x::vector[n], th::vector[n])::real = begin
                s = 2.0 * r
                s += x'
                for i in 1:2
                    s -= r
                end
                s * th
            end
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
    # An updated row stays one, so its product is a number.
    @test rowcall(:jr_update, x, y, th) === dot(y, th)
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

# A row vector stays one where it passes through a helper without a declared result, an
# array of row vectors, a closure or an array of matrices (todo `0f44fqx`).
@testsnippet JuliaCompatRowPaths begin
    using StanBlocks, BridgeStan
    import StanBlocks.stan: @deffun, instantiate, stan_model
    rowpaths = Module(:JuliaCompatRowPaths)
    Core.eval(rowpaths, :(using StanBlocks; import StanBlocks.stan: @deffun))
    Core.eval(rowpaths, quote
        @deffun @juliacompat begin
            jp_double(r) = begin 2.0 * r end
            jp_add(r, a) = begin s = r; s += a; s end
            jp_pick(M, i) = begin i > 1 ? M[i] : 3.0 * M[1] end
            jp_nested(M) = begin jp_double(jp_add(M[1], M[2])) end
            jp_square(x::vector[k])::matrix[k, k] = begin
                M::matrix[k, k]
                for i in 1:k, j in 1:k
                    M[i, j] = 2.0 * (i - 1) + j
                end
                M
            end
            jp_rows(x::vector[k])::row_vector[2, k] = begin
                out::row_vector[2, k]
                out[1] = x'
                out[2] = 3.0 * x'
                out
            end
            jp_untyped(x::vector[k])::real = begin M = jp_square(x); sum(jp_double(M[1]) .* M[2]) end
            jp_updated(x::vector[k])::real = begin M = jp_square(x); jp_add(M[1], M[2]) * x end
            jp_branch(x::vector[k])::real = begin M = jp_square(x); jp_pick(M, 2) * x + 100.0 * (jp_pick(M, 1) * x) end
            jp_through(x::vector[k])::real = begin M = jp_square(x); jp_nested(M) * x end
            jp_stacked(x::vector[k])::matrix[2, k] = begin M = jp_square(x); append_row(jp_double(M[1]), M[2]) end
            jp_column(x::vector[k])::real = begin M = jp_square(x); M[1] * jp_double(x) end
            jp_array_entry(x::vector[k])::real = begin out = jp_rows(x); out[2] * x end
            jp_array_local(x::vector[k])::real = begin out = jp_rows(x); r = out[2]; r * x end
            jp_array_loop(x::vector[k])::real = begin s = 0.0; for r in jp_rows(x); s += r * x; end; s end
            jp_array_direct(x::vector[k])::real = begin jp_rows(x)[2] * x end
            jp_closure(x::vector[k])::real = begin M = jp_square(x); g = x -> x[2] * M[1]'; g(M) end
            jp_closure_result(x::vector[k])::real = begin y = 1.0 * x; g = x -> x[2] * y; g(jp_square(x)) end
            jp_matrices(x::vector[k])::real = begin
                A::matrix[2, 2, k, k]
                for i in 1:2, j in 1:2
                    A[i, j] = (i + 10.0 * j) * jp_square(x)
                end
                A[2, 1, 1] * x
            end
            jp_copy(x::vector[k])::real = begin M = jp_square(x); r = M[1, :]; q = r; r += M[2, :]; r * x + 100.0 * (q * x) end
        end
    end)
    # The value for `x = [1, 2]`, where `jp_square(x)` is `[1 2; 3 4]`.
    rowpath_values = (jp_untyped=22.0, jp_updated=16.0, jp_branch=1511.0, jp_through=32.0, jp_column=10.0,
        jp_array_entry=15.0, jp_array_local=15.0, jp_array_loop=20.0, jp_array_direct=15.0, jp_closure=11.0,
        jp_closure_result=11.0, jp_matrices=60.0, jp_copy=516.0)
    # The generated quantity `v_f = f(x)` of each function `f` of `mod`, from compiled Stan.
    function rowpath_stan(mod, fs, x)
        model = Core.eval(mod, Expr(:macrocall, Symbol("@slic"), LineNumberNode(@__LINE__, @__FILE__), :((; K=2, obs=0.2)), Expr(:block,
            :(x::vector[K] ~ normal(0.0, 1.0)), :(obs ~ normal(x[1], 1.0)), [:($(Symbol(:v_, f)) = $f(x)) for f in fs]...)))
        problem = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(problem.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(problem.model, x; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(problem.model, 1))
        Dict(f => only(draw[names .== "v_$f"]) for f in fs)
    end
end

@testitem "@juliacompat: a row vector stays one through helpers, arrays and closures" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[JuliaCompatRowPaths] begin
    x = [1.0, 2.0]
    call(f, args...) = Base.invokelatest(getproperty(rowpaths, f), args...)
    @testset "$f in Julia" for (f, value) in pairs(rowpath_values)
        @test call(f, x) ≈ value
    end
    @test call(:jp_stacked, x) == [2.0 4.0; 3.0 4.0]
    # Whoever calls such a function directly still gets plain vectors.
    M = call(:jp_square, x)
    @test M == [1.0 2.0; 3.0 4.0]
    @test call(:jp_pick, M, 2) isa Vector{Float64}
    @test call(:jp_pick, M, 1) == [3.0, 6.0]
    @test call(:jp_nested, M) == [8.0, 12.0]
    @test call(:jp_nested, M) isa Vector{Float64}
    @test call(:jp_double, x) == [2.0, 4.0]
    @test call(:jp_rows, x) == [[1.0, 2.0], [3.0, 6.0]]
    @test call(:jp_rows, x) isa Vector{Vector{Float64}}
    # Stan gives the same.
    in_stan = rowpath_stan(rowpaths, keys(rowpath_values), x)
    @testset "$f in Stan" for (f, value) in pairs(rowpath_values)
        @test in_stan[f] ≈ value
    end
end

@testitem "@juliacompat: a body calls the method Julia finds, with rows" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[JuliaCompatRowPaths] begin
    using Test: @inferred
    x = [1.0, 2.0]
    Core.eval(rowpaths, quote
        @deffun @juliacompat begin
            # A more specific method whose result is no row, beside one without types.
            jq_over(x) = begin 2.0 * x end
            jq_over(x::matrix[m, n])::real = begin sum(x) end
            jq_method(x::vector[k])::real = begin M = jp_square(x); jq_over(M) + 100.0 * sum(jq_over(x)) end
            # A default value, declared or not, and a tail.
            jq_scaled(r, a = 2.0) = begin a * r end
            jq_scaled_row(r::row_vector[n], a = 2.0)::row_vector[n] = begin a * r end
            jq_default(x::vector[k])::real = begin M = jp_square(x); s = jp_double(M[1]); sum(jq_scaled(s) .* s) end
            jq_default_row(x::vector[k])::real = begin M = jp_square(x); sum(jq_scaled_row(M[1]) .* jp_double(M[2])) end
            # A function that is an argument.
            jq_apply(f, r)::real = begin s = jp_double(r); sum(f(s) .* s) end
            jq_passed(x::vector[k])::real = begin M = jp_square(x); jq_apply(jp_double, M[1]) end
            # A row of an array of numbers, which a function without types takes for one of a matrix.
            jq_array(x::vector[k])::real[k, k] = begin
                a::real[k, k]
                for i in 1:k, j in 1:k
                    a[i, j] = 2.0 * (i - 1) + j
                end
                a
            end
            jq_pick(a) = begin a[1] end
            jq_takes(b::real[n])::real = begin sum(b) end
            jq_entry(x::vector[k])::real = begin a = jq_array(x); jq_takes(jq_pick(a)) end
            jq_appended(x::vector[k])::real = begin
                b = jq_pick(jq_array(x))
                out::real[k] = jq_pick(jq_array(x))
                c = append_array(b, out)
                c[2] + 10.0 * c[3]
            end
            # Its own name as an argument.
            jq_own(x, jq_own) = begin jq_own * x end
            jq_itself(x::vector[k])::real = begin M = jp_square(x); jq_own(M[2], 2.0) * x end
            # A closure's own arguments, with the names of declared rows.
            jq_stacked(r::row_vector[k], s::row_vector[k])::real = begin
                g = (r, s) -> append_row(r, s)
                c = g(r', s')
                c[2] + 10.0 * c[3]
            end
            jq_closure(x::vector[k])::real = begin M = jp_square(x); jq_stacked(M[1], M[2]) end
        end
    end)
    values = (jq_method=610.0, jq_default=40.0, jq_default_row=44.0, jq_passed=40.0, jq_entry=3.0,
        jq_appended=12.0, jq_itself=22.0, jq_closure=32.0)
    call(f, args...) = Base.invokelatest(getproperty(rowpaths, f), args...)
    in_stan = rowpath_stan(rowpaths, keys(values), x)
    @testset "$f" for (f, value) in pairs(values)
        @test call(f, x) ≈ value
        @test in_stan[f] ≈ value
        @test only(Base.invokelatest(Base.return_types, getproperty(rowpaths, f), (Vector{Float64},))) === Float64
    end
    @test call(:jq_own, x, 3.0) == [3.0, 6.0]
    @test call(:jq_scaled, x) == [2.0, 4.0]
    @test call(:jq_pick, [1.0 2.0; 3.0 4.0]) isa Vector{Float64}

    # What only Julia takes: a tail, a function of another module, and closures with
    # defaults, keywords or a body of their own.
    Core.eval(rowpaths, :(module Other
        using StanBlocks
        import StanBlocks.stan: @deffun
        @deffun @juliacompat other_double(r) = begin 2.0 * r end
    end))
    Core.eval(rowpaths, quote
        @deffun @juliacompat begin
            jr_tail(r, rest...) = begin 2.0 * r end
            jr_keyword(r; a = 2.0) = begin a * r end
            jr_keyword_given(r, x; f = jr_keyword) = begin f(r) * x end
            jr_tailed(x::vector[k])::real = begin M = jp_square(x); jr_tail(M[2], 1.0, 2.0) * x end
            jr_keywords(x::vector[k])::real = begin M = jp_square(x); jr_keyword(M[2]; a = 3.0) * x end
            jr_keyword_function(x::vector[k])::real = begin M = jp_square(x); jr_keyword_given(M[2], x) end
            jr_other(x::vector[k])::real = begin M = jp_square(x); Other.other_double(M[2]) * x end
            jr_defaults(x::vector[k])::real = begin M = jp_square(x); y = 1.0 * x; g = (a, x = M) -> a * (x[2] * y); g(2.0) end
            jr_default_row(x::vector[k])::real = begin M = jp_square(x); y = 1.0 * x; g = (a, x = M[2]) -> a * (x * y); g(2.0) end
            jr_options(x::vector[k])::real = begin M = jp_square(x); y = 1.0 * x; g = (a; x = M) -> a * (x[2] * y); g(2.0) end
            jr_size(x::vector[k])::real = begin g = function (k) rep_vector(1.0, k) end; sum(g(5)) + k end
        end
    end)
    @testset "$f" for (f, value) in pairs((jr_tailed=22.0, jr_keywords=33.0, jr_keyword_function=22.0,
            jr_other=22.0, jr_defaults=22.0, jr_default_row=22.0, jr_options=22.0, jr_size=7.0))
        @test call(f, x) ≈ value
        @test only(Base.invokelatest(Base.return_types, getproperty(rowpaths, f), (Vector{Float64},))) === Float64
    end

    # A new definition replaces the old one for the functions that call it too.
    Core.eval(rowpaths, :(@deffun @juliacompat js_new(r) = begin 2.0 * r end))
    Core.eval(rowpaths, :(@deffun @juliacompat js_calls(x::vector[k])::real = begin M = jp_square(x); sum(js_new(M[1])) end))
    @test call(:js_calls, x) == 6.0
    Core.eval(rowpaths, :(@deffun @juliacompat js_new(r) = begin 100.0 + sum(r) end))
    @test call(:js_calls, x) == 103.0
    Core.eval(rowpaths, :(@deffun @juliacompat js_new(r) = begin 3.0 * r end))
    @test call(:js_calls, x) == 9.0
    # So does a more specific one that comes later.
    Core.eval(rowpaths, :(@deffun @juliacompat js_new(r::row_vector[n])::real = begin 7.0 * sum(r) end))
    @test call(:js_calls, x) == 21.0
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
        check(m, 50.0)
        for (X, w) in (([1.0 2.0; 3.0 4.0], [10.0, 20.0]), ([1.0 9.0 3.0; 4.0 5.0 6.0], [1.0, 2.0, 3.0]))
            bounds = (X[1, :]' * w, size(X, 2), w[1], w' * w, w[1] * w[2])
            for (pick, lower) in enumerate(bounds)
                check(m(; X, w, pick), float(lower))
            end
        end
    end
end

@testitem "slic: row expressions determine descriptor bounds and draw sizes" tags=[:slic, :descriptor, :interface, :regression] setup=[StanBlocksImports, RowExpressionModel, RowDescriptorChecks] begin
    check_row_descriptor(each_row_expression, row_expression_model)
end

@testitem "slic: row-expression descriptor agrees with BridgeStan" tags=[:slic, :descriptor, :interface, :bridgestan] setup=[StanBlocksImports, RowExpressionModel, RowDescriptorChecks] begin
    check_native_rows(each_row_expression, row_expression_model, isapprox)
end
