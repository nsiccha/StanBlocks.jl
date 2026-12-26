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
            # The same without a declared result, and one that hands on an array it is given.
            jp_listed(x::vector[k]) = begin
                out::row_vector[2, k]
                out[1] = x'
                out[2] = 3.0 * x'
                out
            end
            jp_same_rows(a) = begin a end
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
            jp_listed_entry(x::vector[k])::real = begin out = jp_listed(x); out[2] * x end
            jp_listed_direct(x::vector[k])::real = begin jp_listed(x)[2] * x end
            jp_listed_sum(x::vector[k])::real = begin r = x'; sum(jp_listed(x)[2] .* r) end
            jp_listed_loop(x::vector[k])::real = begin s = 0.0; for r in jp_listed(x); s += r * x; end; s end
            jp_listed_passed(x::vector[k])::real = begin r = x'; sum(jp_same_rows(jp_listed(x))[2] .* r) end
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
        jp_array_entry=15.0, jp_array_local=15.0, jp_array_loop=20.0, jp_array_direct=15.0,
        jp_listed_entry=15.0, jp_listed_direct=15.0, jp_listed_sum=15.0, jp_listed_loop=20.0, jp_listed_passed=15.0, jp_closure=11.0,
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
    @test call(:jp_listed, x) == [[1.0, 2.0], [3.0, 6.0]]
    @test call(:jp_listed, x) isa Vector{Vector{Float64}}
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

@testitem "@juliacompat: a row goes to the method Stan takes" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[JuliaCompatRowPaths] begin
    x = [1.0, 2.0]
    Core.eval(rowpaths, quote
        @deffun @juliacompat begin
            jt_array(x::vector[k])::real[k, k] = begin
                M::real[k, k]
                for i in 1:k, j in 1:k
                    M[i, j] = 2.0 * (i - 1) + j
                end
                M
            end
            jt_pick(a) = begin a[1] end
            # One argument takes the entries of a row, and another one the row.
            jt_vector_first(b::any_vector[n], r, x)::real = begin sum(b) + r * x end
            jt_array_first(b::real[n], r, s)::real = begin sum(r .* s[1]) + 100.0 * b[1] end
            jt_mixed(x::vector[k])::real = begin M = jp_square(x); jt_vector_first(jp_double(M[1]), M[2], x) end
            jt_mixed_array(x::vector[k])::real = begin M = jp_square(x); a = jt_array(x); jt_array_first(jt_pick(a), M[2], M) end
            jt_mixed_local(x::vector[k])::real = begin M = jp_square(x); g = jt_vector_first; g(jp_double(M[1]), M[2], x) end
            # A size that a function of a row gives.
            jt_count(b::any_vector[n])::int = begin n end
            jt_count_array(b::real[n])::int = begin n end
            jt_size(x::vector[k])::real = begin M = jp_square(x); sum(rep_vector(1.0, jt_count(jp_double(M[1])))) end
            jt_size_local(x::vector[k])::real = begin a = jt_array(x); m = jt_count_array(jt_pick(a)); sum(rep_vector(1.0, m)) end
            jt_size_declared(x::vector[k])::real = begin
                a = jt_array(x)
                v::vector[jt_count_array(jt_pick(a))]
                for i in 1:k
                    v[i] = 1.0 * i
                end
                sum(v)
            end
            # A method that says what it takes comes before one that does not.
            jt_named(x) = begin 7.0 end
            jt_named(x::any_vector[n])::real = begin sum(x) end
            jt_named_method(x::vector[k])::real = begin M = jp_square(x); 1.0 * jt_named(jp_double(M[1])) end
            # A row is not a matrix.
            jt_over(x) = begin 2.0 * x end
            jt_over(x::matrix[m, n])::real = begin sum(x) end
            jt_over_row(x::vector[k])::real = begin M = jp_square(x); jt_over(M[2]) * x + 100.0 * jt_over(M) end
            jt_rows(x::row_vector[n])::real = begin 2.0 * sum(x) end
            jt_rows(x::matrix[m, n])::real = begin sum(x) end
            jt_rows_row(x::vector[k])::real = begin M = jp_square(x); jt_rows(M[2]) + 100.0 * jt_rows(M) end
            jt_entries(x::real[n])::real = begin 2.0 * sum(x) end
            jt_entries(x::matrix[m, n])::real = begin sum(x) end
            jt_entries_array(x::vector[k])::real = begin jt_entries(jt_pick(jt_array(x))) end
            # The methods for a vector and a matrix do not hide the one without a type.
            jt_hidden(r)::real = begin 1.0 end
            jt_hidden(r::vector[n])::real = begin 2.0 end
            jt_hidden(r::matrix[m, n])::real = begin 3.0 end
            jt_hidden_row(x::vector[k])::real = begin M = jp_square(x); jt_hidden(M[2]) + 10.0 * jt_hidden(x) + 100.0 * jt_hidden(M) end
            jt_pair(a::row_vector[n], b)::real = begin 1.0 end
            jt_pair(a::row_vector[n], b::matrix[m, k])::real = begin 2.0 end
            jt_pair(a::row_vector[n], b::vector[k])::real = begin 3.0 end
            jt_pair_rows(x::vector[k])::real = begin M = jp_square(x); jt_pair(M[1], M[2]) + 10.0 * jt_pair(M[1], M) + 100.0 * jt_pair(M[1], x) end
            # A default is read from the arguments as they are, and can lead to another method.
            jt_default(r, y, s = r * y)::real = begin 10.0 * s + sum(r) end
            jt_default_row(x::vector[k])::real = begin M = jp_square(x); jt_default(M[2], x) end
            jt_led(x, s = 1.0)::real = begin s * sum(x) end
            jt_led(x, s::real) = begin s * x end
            jt_led_on(x::vector[k])::real = begin M = jp_square(x); sum(jt_led(x)) + 10.0 * (jt_led(M[1]) * x) end
            jt_led_matrix(r, s = 1.0)::real = begin s end
            jt_led_matrix(r::matrix[m, n], s::real)::real = begin 100.0 * s end
            jt_led_row(x::vector[k])::real = begin M = jp_square(x); jt_led_matrix(M[2]) + 10.0 * jt_led_matrix(M[2], 2.0) end
            # The entries of a row for a keyword too.
            jt_keyword(x::vector[n]; s::any_vector[n])::real = begin sum(x) + sum(s) end
            jt_keyword_array(x::vector[n]; s::real[n])::real = begin sum(x) + sum(s) end
            jt_keyword_row(x::vector[k])::real = begin M = jp_square(x); jt_keyword(x; s = jp_double(M[1])) end
            jt_keyword_entries(x::vector[k])::real = begin jt_keyword_array(x; s = jt_pick(jt_array(x))) end
            # A number that is an integer or a real.
            jt_plus(a::real, b::real)::real = begin a + b end
            jt_added(x::vector[k])::real = begin
                s = 0.0
                for i in 1:k
                    w = x[i] > 1.5 ? 1 : 0.5
                    s += jt_plus(w, x[i])
                end
                s
            end
        end
    end)
    values = (jt_mixed=17.0, jt_mixed_array=111.0, jt_mixed_local=17.0, jt_size=2.0, jt_size_local=2.0, jt_size_declared=3.0,
        jt_named_method=6.0, jt_over_row=1022.0, jt_rows_row=1014.0, jt_entries_array=6.0, jt_hidden_row=321.0,
        jt_pair_rows=321.0, jt_default_row=117.0, jt_led_on=53.0, jt_led_row=21.0, jt_keyword_row=9.0, jt_keyword_entries=6.0,
        jt_added=4.5)
    call(f, args...) = Base.invokelatest(getproperty(rowpaths, f), args...)
    returns(f, types...) = only(Base.invokelatest(Base.return_types, getproperty(rowpaths, f), types))
    in_stan = rowpath_stan(rowpaths, keys(values), x)
    @testset "$f" for (f, value) in pairs(values)
        @test call(f, x) ≈ value
        @test in_stan[f] ≈ value
        @test returns(f, Vector{Float64}) === Float64
    end

    # What only Julia takes, and what a call costs.
    Core.eval(rowpaths, quote
        @deffun @juliacompat begin
            jt_option(b::any_vector[n], r; s)::real = begin sum(b) + sum(r .* s) end
            jt_options(x::vector[k])::real = begin M = jp_square(x); jt_option(jp_double(M[1]), M[2]; s = M[1]) end
            jt_sum(a, b) = begin a + b end
            jt_splat(x::vector[k]) = begin jt_sum(x...) end
            jt_mapped(x::vector[k])::real = begin M = jp_square(x); sum(map(jp_double, [M[1], M[2]])[1] .* M[2]) end
            jt_jmapped(x::vector[k])::real = begin M = jp_square(x); sum(jmap(jp_double, [M[1], M[2]])[1] .* M[2]) end
            jt_dotted(x::vector[k])::real = begin M = jp_square(x); g = jp_double; sum(g.([M[1], M[2]])[1] .* M[2]) end
            jt_bisect(f, a::real, b::real, k::int)::real = begin
                c = 0.5 * (a + b)
                if k == 0
                    return c
                end
                if f(c) > 0.0
                    return jt_bisect(f, a, c, k - 1)
                end
                jt_bisect(f, c, b, k - 1)
            end
            jt_root(x::vector[k], n::int)::real = begin jt_bisect(z -> z * z - x[2], 0.0, 2.0, n) end
            jt_bisect_with(f, a::real, b::real, k::int, args...)::real = begin
                c = 0.5 * (a + b)
                if k == 0
                    return c
                end
                if f(c, args...) > 0.0
                    return jt_bisect_with(f, a, c, k - 1, args...)
                end
                jt_bisect_with(f, c, b, k - 1, args...)
            end
            jt_root_with(x::vector[k], n::int)::real = begin jt_bisect_with((z, q, v) -> z * z - q * v[2], 0.0, 2.0, n, 1.0, x) end
            # Several arguments that are an integer or a real each.
            jt_total(a::real, b::real, c::real)::real = begin a + b + c end
            jt_with(a::real; b::real)::real = begin a + b end
            jt_numbers(x::vector[k])::real = begin
                s = 0.0
                for i in 1:k
                    a = x[i] > 1.5 ? 1 : 0.5
                    b = x[i] > 1.5 ? 2 : 0.25
                    c = x[i] > 1.5 ? 3 : 0.75
                    s += jt_total(a, b, c) + 10.0 * jt_with(x[i]; b = a)
                end
                s
            end
            jt_julia_type(b::AbstractVector)::real = begin sum(b) end
            jt_julia_typed(x::vector[k])::real = begin M = jp_square(x); jt_julia_type(jp_double(M[1])) end
            jt_counted(r, s = jt_count_reads(r)) = begin s * r end
            jt_counts(x::vector[k])::real = begin M = jp_square(x); jt_counted(M[1]) * x end
        end
    end)
    @test call(:jt_options, x) == 17.0
    @test call(:jt_julia_typed, x) == 6.0
    # A default is read once.
    Core.eval(rowpaths, :(const jt_reads = Ref(0)))
    Core.eval(rowpaths, :(jt_count_reads(r) = (jt_reads[] += 1; 2.0)))
    @test call(:jt_counts, x) == 10.0
    @test rowpaths.jt_reads[] == 1
    @testset "$f" for f in (:jt_mapped, :jt_jmapped, :jt_dotted)
        @test call(f, x) == 22.0
        @test returns(f, Vector{Float64}) === Float64
    end
    @test call(:jt_splat, x) == 3.0
    @test returns(:jt_splat, Vector{Float64}) === Float64
    @test call(:jt_root, x, 40) ≈ sqrt(2.0)
    @test returns(:jt_root, Vector{Float64}, Int) === Float64
    @test call(:jt_root_with, x, 40) ≈ sqrt(2.0)
    @test returns(:jt_root_with, Vector{Float64}, Int) === Float64
    @test call(:jt_numbers, x) == 52.5
    @test returns(:jt_numbers, Vector{Float64}) === Float64
    allocated(f, args...) = (f(args...); @allocated f(args...))
    @test Base.invokelatest(allocated, rowpaths.jt_added, x) == Base.invokelatest(allocated, rowpaths.jt_added, repeat(x, 50))
    @testset "$f" for f in (:jt_root, :jt_root_with)
        @test Base.invokelatest(allocated, getproperty(rowpaths, f), x, 40) == Base.invokelatest(allocated, getproperty(rowpaths, f), x, 1)
    end
end

@testitem "@juliacompat: a row passed to `any_vector` or `anything[n]` stays a row" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[JuliaCompatRowPaths] begin
    x = [1.0, 2.0]
    Core.eval(rowpaths, quote
        const ja_rate = 2.0
        ja_own_cdf(z) = sum(z)
        @deffun @juliacompat begin
            ja_any(s::any_vector[n], x::vector[n])::real = begin sum(x .* s) end
            ja_thing(s::anything[n], x::vector[n])::real = begin sum(x .* s) end
            ja_keyword(x::vector[n]; s::any_vector[n])::real = begin sum(x .* s) end
            ja_slice(s::any_vector[n], x::vector[n])::real = begin s[1:n] * x end
            ja_written(s::any_vector[n], x::vector[n])::real = begin t = s; t[1] = 10.0; t * x + 100.0 * (s * x) end
            ja_looped(s::any_vector[n])::real = begin total = 0.0; for v in s; total += n * v; end; total end
            ja_twice(s::any_vector[n]) = begin y = 2.0 * s; y end
            ja_over(s::any_vector[n])::real = begin 2.0 * sum(s) end
            ja_over(s::matrix[m, n])::real = begin sum(s) end
            # A list or an array made of a row is no row.
            ja_plus_one(z::real)::real = begin z + 1.0 end
            ja_times(z::real, y::real)::real = begin z * y end
            ja_list(s::any_vector[n], x::vector[n])::real = begin dot_product([z + 1.0 for z in s], x) end
            ja_numbered(s::any_vector[n], x::vector[n])::real = begin dot_product([i * z for (i, z) in enumerate(s)], x) end
            ja_mapped(s::any_vector[n], x::vector[n])::real = begin dot_product(jmap(ja_plus_one, s), x) end
            ja_broadcast(s::any_vector[n], x::vector[n])::real = begin sum(jbroadcasted(ja_times, s, 2.0)) end
            # Plain vectors go where they went before.
            ja_apart(v::any_vector[n], k::int)::real = begin 1.0 end
            ja_apart(v::real[n], k::real)::real = begin 2.0 end
            ja_default(s::any_vector[n], x, y = s * x)::real = begin y + sum(s) end
            ja_weighted(r::row_vector[n], s::any_vector[n], w = 1.0)::real = begin 10.0 * w end
            ja_weighted(r::row_vector[n], s::vector[n], w::real)::real = begin 100.0 * w end
            # A default is evaluated by the same rules as the body.
            ja_scaled(s::any_vector[n])::real = begin 2.0 * sum(s) end
            ja_scaled(A::matrix[m, n])::real = begin sum(A) end
            ja_sum_default(s::any_vector[n], y = ja_scaled(s))::real = begin y + sum(s) end
            ja_row_default(r::row_vector[n], x, y = jp_double(r))::real = begin y * x end
            ja_read_default(M::matrix[m, n], x, r = M[2])::real = begin r * x end
            ja_row_option(r::row_vector[n], x; y = jp_double(r))::real = begin y * x end
            ja_sum_option(s::any_vector[n]; y = ja_scaled(s))::real = begin y + sum(s) end
            ja_option_read(x::vector[n]; s::any_vector[n], y = ja_scaled(s))::real = begin y + sum(s) end
            ja_read_option(M::matrix[m, n], x; r = M[2])::real = begin r * x end
            ja_list_default(s::any_vector[n], x::vector[n], y = [z + 1.0 for z in s])::real = begin dot_product(y, x) end
            ja_list_option(s::any_vector[n], x::vector[n]; y = [z + 1.0 for z in s])::real = begin dot_product(y, x) end
            # It can bind names of its own, and read a constant that has the name of an argument.
            ja_local_option(x::vector[n]; y = let ja_scaled = ja_plus_one; ja_scaled(x[1]) end)::real = begin y end
            ja_closure_option(x::vector[n]; f = (g, z) -> g(z) + x[1])::real = begin f(ja_plus_one, 2.0) end
            ja_written_option(x::vector[n]; y = begin t = [0.0, 1.0]; t[1] = x[2]; t end)::real = begin sum(y) end
            ja_constant_default(x::vector[n], ja_rate = ja_rate, ja_shift = 2.0 * ja_rate)::real = begin ja_rate * sum(x) + ja_shift end
            ja_later_default(x::vector[n], y = ja_rate, ja_rate = 3.0)::real = begin y + 10.0 * ja_rate end
            # A default that a body refuses is plain Julia.
            ja_plain_option(x::vector[n]; p = ja_own_cdf(x))::real = begin 1.0 * p end
            ja_plain_default(x::vector[n], p = ja_own_cdf(x))::real = begin 1.0 * p end
            ja_function_option(x::vector[n]; y = begin h(z) = z * x[1]; h(2.0) end)::real = begin y end
            ja_do_option(x::vector[n]; y = map(x) do z; z + 1.0; end)::real = begin sum(y) end
            # The body can write into one.
            ja_literal_option(x::vector[n]; y = [x[1], 2.0])::real = begin y[1] = 5.0; sum(y) end
            # So does one for an argument of a Julia type, if its value has that type.
            ja_product_option(r::row_vector[n], v::vector[n]; y::Float64 = r * v)::real = begin y end
            ja_product_default(r, v, y::Float64 = r * v)::real = begin y end
            ja_function_typed(r::row_vector[n], v::vector[n]; g::Function = z -> r * z)::real = begin g(v) end
            ja_entry_option(M::matrix[m, n]; a::Float64 = M[2], v::Vector{Float64} = [M[1, 1], 2.0])::real = begin a + 10.0 * sum(v) end
            ja_index_option(M::matrix[m, n]; a::Float64 = M[3])::real = begin a end
            ja_corner_option(r::row_vector[n], A::matrix[n, n]; e::Float64 = (r * A)[1], k::Int = size(r)[2])::real = begin e + 10.0 * k end
            # In plain Julia it reads a plain vector for a row.
            ja_total(s::any_vector[n])::real = begin sum(s) end
            ja_total(A::matrix[m, n])::real = begin 100.0 + sum(A) end
            ja_typed_option(s::any_vector[n]; y::Float64 = ja_total(s))::real = begin y end
            ja_typed_default(r::row_vector[n], y::Float64 = ja_total(r))::real = begin y end
            ja_refused_option(s; y = ja_total(s) + ja_own_cdf(1.0))::real = begin y end
            ja_defined_option(s::any_vector[n]; y = begin h(z) = ja_total(s) + z; h(1.0) end)::real = begin y end
            ja_unnamed_option(s::any_vector[n]; g = function (z) ja_total(s) + z end)::real = begin g(1.0) end
            # A vector takes the entries of a row.
            ja_entries_option(M::matrix[m, n]; r::vector[n] = M[1, :], s::real[n] = M[2, :])::real = begin sum(r) + 10.0 * sum(s) end
            # Stan prefers the method for a row vector.
            ja_order(s::anything[n])::real = begin 2.0 end
            ja_order(r::row_vector[n])::real = begin 1.0 end
            ja_order(a::row_vector[n], b::any_vector[n], c::real)::real = begin 1.0 end
            ja_order(a::any_vector[n], b::any_vector[n], c)::real = begin 2.0 end
            ja_weigh(a::row_vector[n], b) = begin 1.0 * a end
            ja_weigh(a::any_vector[n], b::real) = begin b * to_row_vector(a) end
            # A row beside one that an argument of a Julia type takes.
            ja_beside(s::any_vector[n], A::AbstractMatrix)::real = begin 10.0 * sum(s) + sum(A) end
            ja_beside(B::matrix[m, n], A::AbstractMatrix)::real = begin -1.0 end
            # Beside a plain vector, which no method for rows takes in Stan, Julia chooses.
            ja_julia(a::row_vector[n], b::row_vector[n])::real = begin 1.0 end
            ja_julia(A::AbstractMatrix, b) = begin 2.0 * A end
            # A row and a column in one call, with defaults of their own and without.
            ja_mixed(a::row_vector[n], b::row_vector[n], c = 1.0)::real = begin 1.0 * c end
            ja_mixed(a::row_vector[n], b::any_vector[n], c::int = 2)::real = begin 10.0 * c end
            ja_mixed_too(a::any_vector[n], b::any_vector[n], c)::real = begin 2.0 * c end
            ja_mixed_too(a::any_vector[n], b::row_vector[n], c::real)::real = begin 1.0 * c end
            # Two methods with defaults of their own, in either order.
            ja_factor(a::row_vector[n], b = 1.0)::real = begin 1.0 * b end
            ja_factor(a::any_vector[n], b::int = 2)::real = begin 10.0 * b end
            ja_factor_too(a::any_vector[n], b::int = 2)::real = begin 10.0 * b end
            ja_factor_too(a::row_vector[n], b = 1.0)::real = begin 1.0 * b end
            ja_row(x::vector[k])::real = begin M = jp_square(x); ja_any(M[1], x) end
            ja_row_made(x::vector[k])::real = begin M = jp_square(x); ja_any(jp_double(M[1]), x) end
            ja_column(x::vector[k])::real = begin ja_any(x, x) end
            ja_thing_row(x::vector[k])::real = begin M = jp_square(x); ja_thing(M[1], x) + 100.0 * ja_thing(x, x) end
            ja_keyword_row(x::vector[k])::real = begin M = jp_square(x); ja_keyword(x; s = M[1]) + 100.0 * ja_keyword(x; s = x) end
            ja_keyword_made(x::vector[k])::real = begin M = jp_square(x); ja_keyword(x; s = jp_double(M[1])) end
            ja_mismatch(x::vector[k])::real = begin M = jp_square(x); ja_any(M[1], append_row(x, 1.0)) end
            ja_sliced(x::vector[k])::real = begin M = jp_square(x); ja_slice(M[1], x) end
            ja_kept(x::vector[k])::real = begin M = jp_square(x); ja_written(M[1], x) end
            ja_loops(x::vector[k])::real = begin M = jp_square(x); ja_looped(M[2]) + 100.0 * ja_looped(x) end
            ja_result(x::vector[k])::real = begin M = jp_square(x); ja_twice(M[1]) * x + 100.0 * sum(ja_twice(x) .* x) end
            ja_methods(x::vector[k])::real = begin M = jp_square(x); ja_over(M[2]) + 100.0 * ja_over(M) end
            ja_listed(x::vector[k])::real = begin M = jp_square(x); r = jp_double(M[1]); ja_list(M[1], x) + 100.0 * dot_product([z + 1.0 for z in r], x) end
            ja_numbers(x::vector[k])::real = begin M = jp_square(x); ja_numbered(M[1], x) end
            ja_maps(x::vector[k])::real = begin M = jp_square(x); ja_mapped(M[1], x) end
            ja_broadcasts(x::vector[k])::real = begin M = jp_square(x); ja_broadcast(M[1], x) end
            ja_unambiguous(x::vector[k])::real = begin ja_apart(x, 2) end
            ja_defaults(x::vector[k])::real = begin M = jp_square(x); ja_sum_default(M[1]) + 100.0 * ja_sum_default(jp_double(M[1])) end
            ja_row_defaults(x::vector[k])::real = begin M = jp_square(x); ja_row_default(M[1], x) + 100.0 * ja_read_default(M, x) end
            ja_options(x::vector[k])::real = begin M = jp_square(x); ja_sum_option(M[1]) + 100.0 * ja_sum_option(jp_double(M[1])) end
            ja_options_read(x::vector[k])::real = begin M = jp_square(x); ja_option_read(x; s=M[1]) + 100.0 * ja_option_read(x; s=jp_double(M[1])) end
            ja_row_options(x::vector[k])::real = begin M = jp_square(x); ja_row_option(M[1], x) + 100.0 * ja_read_option(M, x) end
            ja_orders(x::vector[k])::real = begin M = jp_square(x); ja_order(M[1]) + 10.0 * ja_order(M[1], M[2], 2.0) end
            ja_lists(x::vector[k])::real = begin M = jp_square(x); ja_list_default(M[1], x) + 100.0 * ja_list_default(jp_double(M[1]), x) end
            ja_list_options(x::vector[k])::real = begin M = jp_square(x); ja_list_option(M[1], x) + 100.0 * ja_list_option(jp_double(M[1]), x) end
            ja_later(x::vector[k])::real = begin ja_constant_default(x) + 100.0 * ja_later_default(x) end
            ja_own_names(x::vector[k])::real = begin ja_local_option(x) + 10.0 * ja_closure_option(x) + 100.0 * ja_written_option(x) end
            ja_plain(x::vector[k])::real = begin ja_plain_option(x) + 10.0 * ja_plain_default(x) end
            ja_entries(x::vector[k])::real = begin ja_entries_option(jp_square(x)) end
            ja_factors(x::vector[k])::real = begin M = jp_square(x); ja_factor(M[1]) + 100.0 * ja_factor(x) end
            ja_factors_too(x::vector[k])::real = begin M = jp_square(x); ja_factor_too(M[1]) + 100.0 * ja_factor_too(x) end
            ja_functions(x::vector[k])::real = begin ja_function_option(x) + 10.0 * ja_do_option(x) + 100.0 * ja_literal_option(x) end
            ja_products(x::vector[k])::real = begin
                M = jp_square(x)
                ja_product_option(M[1], x) + 10.0 * ja_product_option(jp_double(M[1]), x) + 100.0 * ja_product_default(M[1], x) +
                    1000.0 * ja_product_default(jp_double(M[1]), x) + 100000.0 * ja_function_typed(jp_double(M[1]), x)
            end
            ja_entry(x::vector[k])::real = begin ja_entry_option(jp_square(x)) end
            ja_index(x::vector[k])::real = begin ja_index_option(jp_square(x)) end
            ja_corners(x::vector[k])::real = begin M = jp_square(x); ja_corner_option(M[1], M) + 100.0 * ja_corner_option(jp_double(M[1]), M) end
            ja_plain_rows(x::vector[k])::real = begin
                r = jp_double(jp_square(x)[1])
                ja_typed_option(r) + 10.0 * ja_typed_default(r) + 100.0 * ja_refused_option(r) +
                    1000.0 * ja_defined_option(r) + 10000.0 * ja_unnamed_option(r)
            end
            ja_mixes(x::vector[k])::real = begin M = jp_square(x); ja_mixed(M[1], x) + 100.0 * ja_mixed(M[1], M[2]) end
            ja_mixes_too(x::vector[k])::real = begin M = jp_square(x); ja_mixed_too(M[1], x, 1.0) + 10.0 * ja_mixed_too(M[1], M[2], 1.0) end
            ja_besides(x::vector[k])::real = begin M = jp_square(x); ja_beside(M[1], M[2]) end
            ja_julias(x::vector[k])::real = begin M = jp_square(x); ja_julia(M[1], x) end
            ja_weighed(x::vector[k])::real = begin ja_weigh(x, 2.0) * x end
            ja_filled(x::vector[k])::real = begin M = jp_square(x); ja_default(M[1], x) end
            ja_default_method(x::vector[k])::real = begin M = jp_square(x); ja_weighted(M[1], M[2]) + 10.0 * ja_weighted(M[1], x, 1.0) end
        end
    end)
    values = (ja_row=9.0, ja_row_made=18.0, ja_column=5.0, ja_thing_row=509.0, ja_keyword_row=509.0, ja_keyword_made=18.0,
        ja_kept=514.0, ja_loops=614.0, ja_result=1010.0, ja_methods=1014.0, ja_filled=8.0, ja_default_method=1010.0,
        ja_listed=1308.0, ja_numbers=9.0, ja_maps=8.0, ja_unambiguous=1.0,
        ja_defaults=1809.0, ja_row_defaults=1110.0, ja_orders=11.0, ja_lists=1308.0, ja_factors=2001.0, ja_factors_too=2001.0,
        ja_mixes=120.0, ja_mixes_too=12.0,
        ja_options=1809.0, ja_options_read=1809.0, ja_row_options=1110.0)
    call(f, args...) = Base.invokelatest(getproperty(rowpaths, f), args...)
    in_stan = rowpath_stan(rowpaths, keys(values), x)
    @testset "$f" for (f, value) in pairs(values)
        @test call(f, x) ≈ value
        @test in_stan[f] ≈ value
        @test only(Base.invokelatest(Base.return_types, getproperty(rowpaths, f), (Vector{Float64},))) === Float64
    end
    # Stan code has no slice of a row vector yet.
    @test call(:ja_sliced, x) == 5.0
    # Stan code of `jbroadcasted` over a row vector takes its first entry alone.
    @test call(:ja_broadcasts, x) == 6.0
    @test call(:ja_list_options, x) == 1308.0
    @test call(:ja_own_names, x) == 342.0
    @test call(:ja_later, x) == 3210.0
    @test call(:ja_plain, x) == 33.0
    @test call(:ja_entries, x) == 73.0
    @test call(:ja_weighed, x) == 10.0
    @test call(:ja_functions, x) == 752.0
    @test call(:ja_besides, x) == 37.0
    @test call(:ja_julias, x) == 1.0
    @test call(:ja_plain_rows, x) == 77766.0
    @test call(:ja_products, x) == 1010605.0
    @test call(:ja_entry, x) == 33.0
    @test call(:ja_index, x) == 2.0
    @test call(:ja_corners, x) == 3427.0
    # In a call from outside too, where a caller can pass a row as one.
    @test Base.invokelatest(getglobal(rowpaths, :ja_product_option), transpose(x), x) == 5.0
    @test Base.invokelatest(getglobal(rowpaths, :ja_product_option), x, x) == 5.0
    # Whoever calls such a function directly gets a plain vector, as from the others.
    @test call(:ja_twice, x) == [2.0, 4.0]
    @test_throws DimensionMismatch call(:ja_mismatch, x)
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
