"""
A loop over an array of vectors goes through its vectors. The emitted Stan ran
to `num_elements(out)`, which counts all the numbers in the array, so the third
round read past the end of an array of two vectors (todo 13u7ojs).
"""
@testmodule ArrayOfVectorLoops begin
    using StanBlocks
    @deffun begin
        @juliacompat al_pair(x::vector[k])::vector[2, k] = begin
            out::vector[2, k]
            out[1] = x
            out[2] = 2.0 * x
            out
        end
        @juliacompat al_rows(x::vector[k])::row_vector[2, k] = begin
            out::row_vector[2, k]
            out[1] = x'
            out[2] = 3.0 * x'
            out
        end
        @juliacompat al_matrices(x::vector[k])::matrix[2, k, k] = begin
            out::matrix[2, k, k]
            out[1] = x * x'
            out[2] = 2.0 * (x * x')
            out
        end
        @juliacompat al_comprehension(x::vector[k])::real = begin
            out = al_pair(x)
            sum([v[1] for v in out])
        end
        @juliacompat al_for(x::vector[k])::real = begin
            out = al_pair(x)
            s = 0.0
            for v in out
                s += v[2]
            end
            s
        end
        @juliacompat al_enumerate(x::vector[k])::real = begin
            out = al_pair(x)
            s = 0.0
            for (i, v) in enumerate(out)
                s += i * v[1]
            end
            s
        end
        @juliacompat al_zip(x::vector[k])::real = begin
            out = al_pair(x)
            s = 0.0
            for (v, w) in zip(out, al_rows(x))
                s += v[1] * w[2]
            end
            s
        end
        # The shorter one ends the loop: `x` has three numbers, `out` two vectors.
        @juliacompat al_zip_numbers(x::vector[k])::real = begin
            out = al_pair(x)
            s = 0.0
            for (v, xi) in zip(out, x)
                s += v[1] * xi
            end
            s
        end
        @juliacompat al_row_vectors(x::vector[k])::real = begin
            out::row_vector[2, k]
            out[1] = x'
            out[2] = 3.0 * x'
            s = 0.0
            for r in out
                s += r * x
            end
            s
        end
        @juliacompat al_over_matrices(x::vector[k])::real = begin
            out = al_matrices(x)
            s = 0.0
            for M in out
                s += M[1, 2]
            end
            s
        end
        # Julia holds these as one array and went through its numbers, without an error.
        @juliacompat al_count_matrices(x::vector[k])::real = begin
            out = al_matrices(x)
            s = 0.0
            for M in out
                s += 1.0
            end
            s
        end
        @juliacompat al_enumerate_matrices(x::vector[k])::real = begin
            out = al_matrices(x)
            s = 0.0
            for (i, M) in enumerate(out)
                s += i * sum(M)
            end
            s + sum([M[1, 1] for M in out])
        end
        @juliacompat al_written_matrices(x::vector[k])::real = begin
            a = al_matrices(x)
            s = 0.0
            for M in a
                a[1, 1, 2] = 9.0
                a[2, 1, 2] = 9.0
                s += M[1, 2]
            end
            s
        end
        # A write into the loop variable stays in its copy.
        @juliacompat al_own_enumerate(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for (i, e) in enumerate(a)
                e[1] = 9.0
                s += e[1]
            end
            s + a[1, 1] + 10.0 * a[2, 1]
        end
        @juliacompat al_own_zip(x::vector[k])::real = begin
            a = al_pair(x)
            b = al_pair(x)
            s = 0.0
            for (e, f) in zip(a, b)
                e .= 9.0
                f[1] = 7.0
                s += e[2] + f[1]
            end
            s + a[1, 1] + 10.0 * a[2, 1] + 100.0 * b[1, 1]
        end
        @juliacompat al_own_nested(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for e in a, i in 1:2
                e[i] = 9.0
                s += e[2]
            end
            s + a[1, 1] + 10.0 * a[2, 1]
        end
        # An array of arrays of vectors has arrays of vectors as its entries.
        @juliacompat al_grid(x::vector[k])::vector[2, 3, k] = begin
            out::vector[2, 3, k]
            for i in 1:2, j in 1:3
                out[i, j] = (i + 10.0 * j) * x
            end
            out
        end
        @juliacompat al_over_grid(x::vector[k])::real = begin
            a = al_grid(x)
            s = 0.0
            for r in a
                a[2, 3, 1] = 0.0
                s += 1.0 + r[3, 1]
            end
            s + sum([r[2, 1] for r in a])
        end
        # `size` written by hand, and the length of a ragged vector, keep their names.
        al_by_size(x::vector[k])::real = begin
            s = 0.0
            for i in 1:size(x)
                s += x[i]
            end
            s
        end
        al_ragged(r)::real = begin
            s = 0.0
            for v in r
                s += sum(v)
            end
            s
        end
        @juliacompat al_repeat(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            for i in 1:n
                out[i] = i * x
            end
            out
        end
        # A Julia method takes no array of vectors, so this one is for Stan alone.
        al_argument(xs::vector[n, k])::vector[n] = [sum(v) for v in xs]
        # What counts all numbers, in Julia as in Stan, stays as it is.
        @juliacompat al_numbers(x::vector[k])::real = begin
            s = 0.0
            for xi in x
                s += xi
            end
            s + 10.0 * length(x) + 100.0 * num_elements(al_pair(x))
        end
        # The loop writes into the array it goes through. Each round has a copy of its
        # vector, taken when the round begins.
        @juliacompat al_written(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for e in a
                a[1, 1] = 9.0
                a[2, 1] = 9.0
                s += e[1]
            end
            s
        end
        @juliacompat al_written_enumerate(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for (i, e) in enumerate(a)
                a[i, 1] = 9.0
                s += i * e[1]
            end
            s
        end
        @juliacompat al_written_zip(x::vector[k])::real = begin
            a = al_pair(x)
            b = al_rows(x)
            s = 0.0
            for (e, r) in zip(a, b)
                a[2, 1] = 9.0
                b[1, 1] = 7.0
                s += e[1] + 10.0 * r[1]
            end
            s
        end
        # One round of `e` has one copy, whatever the inner loop writes.
        @juliacompat al_written_nested(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for e in a, i in 1:2
                a[1, i] = 9.0
                s += e[2]
            end
            s
        end
        # A second name for the array, and a local function that reads the vector.
        @juliacompat al_written_closure(x::vector[k])::real = begin
            a = al_pair(x)
            s = 0.0
            for e in a
                first_of = i -> e[i]
                a[1, 1] = 9.0
                a[2, 1] = 9.0
                s += first_of(1)
            end
            s
        end
    end
end

@testitem "slic: a loop over an array of vectors goes through its vectors" tags=[:slic, :deffun, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, ArrayOfVectorLoops] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using .ArrayOfVectorLoops: al_comprehension, al_for, al_enumerate, al_zip, al_zip_numbers,
        al_row_vectors, al_over_matrices, al_repeat, al_argument, al_numbers, al_written, al_written_enumerate,
        al_written_zip, al_written_nested, al_written_closure, al_count_matrices, al_enumerate_matrices,
        al_written_matrices, al_own_enumerate, al_own_zip, al_own_nested, al_over_grid, al_by_size, al_ragged
    model = @slic (; K=3, N=2, obs=0.2, ragged=[[1.0, 2.0], [3.0], [1.0, 1.0, 2.0]]) begin
        x::vector[K] ~ normal(0.0, 1.0)
        xs = al_repeat(x, N)
        # Sizes a transformed parameter, so its size has to be data.
        sums = al_argument(xs)
        obs ~ normal(sums[1] + x[1], 1.0)
        comprehension = al_comprehension(x)
        in_for = al_for(x)
        in_enumerate = al_enumerate(x)
        in_zip = al_zip(x)
        zip_numbers = al_zip_numbers(x)
        row_vectors = al_row_vectors(x)
        over_matrices = al_over_matrices(x)
        numbers = al_numbers(x)
        written = al_written(x)
        written_enumerate = al_written_enumerate(x)
        written_zip = al_written_zip(x)
        written_nested = al_written_nested(x)
        written_closure = al_written_closure(x)
        count_matrices = al_count_matrices(x)
        enumerate_matrices = al_enumerate_matrices(x)
        written_matrices = al_written_matrices(x)
        own_enumerate = al_own_enumerate(x)
        own_zip = al_own_zip(x)
        own_nested = al_own_nested(x)
        over_grid = al_over_grid(x)
        by_size = al_by_size(x)
        over_ragged = x[1] * al_ragged(ragged)
    end
    @test stanc_compiles(model)
    code = stan_code(model)
    functions = stan_block(code, "functions")
    @test occursin(r"for\(value_index__vi_\d+ in 1:size\(out\)\)", functions)
    @test occursin(r"for\(value_index__vi_\d+ in 1:num_elements\(x\)\)", functions)
    @test occursin("vector[N] sums", stan_block(code, "transformed parameters"))
    p = instantiate(stan_model(model))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    x = [1.0, 2.0, 4.0]
    draw = BridgeStan.param_constrain(p.model, x; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    for (name, f, value) in (("comprehension", al_comprehension, 3.0), ("in_for", al_for, 6.0),
                             ("in_enumerate", al_enumerate, 5.0), ("in_zip", al_zip, 14.0),
                             ("zip_numbers", al_zip_numbers, 5.0), ("row_vectors", al_row_vectors, 84.0),
                             ("over_matrices", al_over_matrices, 6.0), ("numbers", al_numbers, 637.0),
                             ("written", al_written, 10.0), ("written_enumerate", al_written_enumerate, 5.0),
                             ("written_zip", al_written_zip, 50.0), ("written_nested", al_written_nested, 12.0),
                             ("written_closure", al_written_closure, 10.0),
                             ("count_matrices", al_count_matrices, 2.0),
                             ("enumerate_matrices", al_enumerate_matrices, 248.0),
                             ("written_matrices", al_written_matrices, 11.0),
                             ("own_enumerate", al_own_enumerate, 39.0), ("own_zip", al_own_zip, 153.0),
                             ("own_nested", al_own_nested, 45.0), ("over_grid", al_over_grid, 76.0))
        @test f(x) ≈ value
        @test only(draw[names .== name]) ≈ value
    end
    @test only(draw[names .== "by_size"]) ≈ 7.0
    @test only(draw[names .== "over_ragged"]) ≈ 10.0
    @test x == [1.0, 2.0, 4.0]
    @test @inferred(al_written(x)) isa Float64
    @test @inferred(al_enumerate_matrices(x)) isa Float64
    @test [only(draw[names .== "sums.$i"]) for i in 1:2] ≈ [7.0, 14.0]
end

"""
`length` of a list or an array of vectors is the number of its vectors in Stan code, as in Julia. The
Julia method counted the numbers in all vectors, and Stan code did so for a declared array, but not for
a comprehension (todo 0ue6n2j). An array of matrices is one array of numbers in Julia, and keeps its
`length`.
"""
@testmodule ArrayOfVectorLengths begin
    using StanBlocks
    @deffun @juliacompat begin
        av_plain(v::vector[k], s::real) = begin [s * v for i in 1:3] end
        av_untyped(a)::real = begin 1.0 * length(a) end
        @inline av_inline(a) = begin 1.0 * length(a) end
        av_elements(a)::real = begin 1.0 * num_elements(a) end
        @inline av_inline_elements(a) = begin 1.0 * num_elements(a) end
        av_apply(f, a)::real = begin 1.0 * f(a) end
        av_visited(a)::real = begin
            s = 0.0
            for i in 1:length(a)
                s += a[i][1]
            end
            s
        end
        av_counted(a)::real = begin
            s = 0.0
            for v in a
                s += 1.0
            end
            s
        end
        av_row(a::matrix[m, n, k], x) = begin a[1, 2] * x end
        # Here nothing tells that `a` holds numbers.
        av_sum_row(a, x) = begin sum(a[1, 2] .* x) end
        av_table(x::vector[k])::real[2, 3, k] = begin
            a::real[2, 3, k]
            for i in 1:2, j in 1:3, l in 1:k; a[i, j, l] = 2.0; end
            a
        end
        av_sized(a)::vector[length(a)] = begin rep_vector(1.0, length(a)) end
        av_sums(a, i::int, j::int) = begin [sum(v) for v in a[i:j]] end
    end
    # A Julia method takes no array of vectors by its type, so this one is for Stan alone.
    @deffun av_typed(a::vector[n, k])::real = begin 1.0 * length(a) end
    # `x` has two numbers.
    const CASES = (
        comprehension = (3.0, :(begin b = [2.0 * x for i in 1:3]; 1.0 * length(b) end)),
        comprehension_lengths = (2.0, :(begin b = [x[1:i] for i in 1:2]; 1.0 * length(b) end)),
        comprehension_one = (1.0, :(begin b = [x[1:i] for i in 1:2]; 1.0 * length(b[1]) end)),
        given_back = (3.0, :(begin b = av_plain(x, 2.0); 1.0 * length(b) end)),
        declared = (3.0, :(begin a::vector[3, k]; for i in 1:3; a[i] = x; end; 1.0 * length(a) end)),
        declared_entry = (2.0, :(begin a::vector[3, k]; for i in 1:3; a[i] = x; end; 1.0 * length(a[1]) end)),
        declared_rows = (3.0, :(begin a::row_vector[3, k]; for i in 1:3; a[i] = x'; end; 1.0 * length(a) end)),
        declared_matrices = (12.0, :(begin a::matrix[3, k, k]; for i in 1:3; a[i] = x * x'; end; 1.0 * length(a) end)),
        declared_matrix = (4.0, :(begin a::matrix[3, k, k]; for i in 1:3; a[i] = x * x'; end; 1.0 * length(a[1]) end)),
        grid = (12.0, :(begin a::vector[3, 4, k]; for i in 1:3; for j in 1:4; a[i, j] = x; end; end; 1.0 * length(a) end)),
        grid_entry = (4.0, :(begin a::vector[3, 4, k]; for i in 1:3; for j in 1:4; a[i, j] = x; end; end; 1.0 * length(a[1]) end)),
        grid_of_grids = (24.0, :(begin
            a::vector[2, 3, 4, k]
            for i in 1:2; for j in 1:3; for l in 1:4; a[i, j, l] = x; end; end; end
            1.0 * length(a)
        end)),
        repeated = (3.0, :(begin a = rep_array(x, 3); 1.0 * length(a) end)),
        repeated_rows = (3.0, :(begin a = rep_array(x', 3); 1.0 * length(a) end)),
        repeated_matrices = (12.0, :(begin a = rep_array(x * x', 3); 1.0 * length(a) end)),
        repeated_matrices_counted = (3.0, :(begin a = rep_array(x * x', 3); av_counted(a) end)),
        # `a[1, 2]` is a row of the matrix `a[1]`.
        repeated_row = (1.0, :(begin a = rep_array(x * x', 3); 1.0 + a[1, 2] * x - x[2] * sum(x .* x) end)),
        repeated_row_dotted = (1.0, :(begin a = rep_array(x * x', 3); 1.0 + sum(a[1, 2] .* x') - x[2] * sum(x .* x) end)),
        repeated_twice_row = (1.0, :(begin a = rep_array(x * x', 2, 3); 1.0 + a[1, 2][2] * x - x[2] * sum(x .* x) end)),
        repeated_twice_row_dotted = (1.0, :(begin a = rep_array(x * x', 2, 3); 1.0 + sum(a[1, 2, 2] .* x') - x[2] * sum(x .* x) end)),
        repeated_row_handed = (1.0, :(begin a = rep_array(x * x', 3); 1.0 + av_row(a, x) - x[2] * sum(x .* x) end)),
        declared_row_handed = (1.0, :(begin a::matrix[3, k, k]; for i in 1:3; a[i] = x * x'; end; 1.0 + av_row(a, x) - x[2] * sum(x .* x) end)),
        declared_entry_row = (1.0, :(begin
            a::matrix[2, 3, k, k]
            for i in 1:2, j in 1:3; a[i, j] = x * x'; end
            s = 0.0
            for S in a; s += S[1, 2] * x; end
            1.0 + s - 2.0 * x[2] * sum(x .* x)
        end)),
        repeated_numbers = (6.0, :(begin a = rep_array(1.0, 2, 3, 4); sum(append_array(a[1, 2], a[2, 3][1:2])) end)),
        repeated_numbers_handed = (6.0, :(begin a = rep_array(2.0, 2, 3, k); av_sum_row(a, x) end)),
        given_back_numbers = (6.0, :(begin a = av_table(x); sum(a[1, 2] .* x) end)),
        slice = (2.0, :(begin a = rep_array(x, 3); 1.0 * length(a[2:3]) end)),
        untyped = (3.0, :(begin a = rep_array(x, 3); av_untyped(a) end)),
        untyped_list = (3.0, :(begin b = [2.0 * x for i in 1:3]; av_untyped(b) end)),
        inline = (3.0, :(begin a = rep_array(x, 3); av_inline(a) end)),
        inline_list = (3.0, :(begin b = [2.0 * x for i in 1:3]; av_inline(b) end)),
        closure = (3.0, :(begin a = rep_array(x, 3); h = z -> begin z * length(a) end; h(1.0) end)),
        selected = (2.0, :(begin b = [i * x for i in 1:3]; 1.0 * length(b[2:3]) end)),
        scaled = (3.0, :(begin b = [i * x for i in 1:3]; 1.0 * length(2.0 .* b) end)),
        in_tuple = (3.0, :(begin b = [i * x for i in 1:3]; t = (b, x); 1.0 * length(t[1]) end)),
        list_rows = (3.0, :(begin b = [i * x' for i in 1:3]; 1.0 * length(b) end)),
        applied = (3.0, :(begin a = rep_array(x, 3); av_apply(length, a) end)),
        applied_grid = (12.0, :(begin a::vector[3, 4, k]; for i in 1:3; for j in 1:4; a[i, j] = x; end; end; av_apply(length, a) end)),
        applied_matrices = (12.0, :(begin a::matrix[3, k, k]; for i in 1:3; a[i] = x * x'; end; av_apply(length, a) end)),
        visited = (3.0, :(begin a = rep_array(x, 3); av_visited(a) end)),
        visited_list = (6.0, :(begin b = [2.0 * x for i in 1:3]; av_visited(b) end)),
        counted = (3.0, :(begin a = rep_array(x, 3); av_counted(a) end)),
        sized = (3.0, :(begin a = rep_array(x, 3); sum(av_sized(a)) end)),
        # `m` has another value when `av_sized` is called.
        sized_later = (4.0, :(begin
            m = 2
            a::vector[2, m, k]
            for i in 1:2, j in 1:m
                a[i, j] = x
            end
            m = 3
            sum(av_sized(a)) + 0.0 * m
        end)),
        sized_none = (0.0, :(begin a = rep_array(x, 3); i = 3; j = 1; 1.0 * num_elements(av_sums(a, i, j)) end)),
        in_expression = (7.0, :(begin a = rep_array(x, 3); 1.0 * (2 * length(a) + 1) end)),
        # These hold numbers, and `length` counts them, as Julia's does.
        numbers = (2.0, :(begin 1.0 * length(x) end)),
        row = (2.0, :(begin r = x'; 1.0 * length(r) end)),
        matrix = (4.0, :(begin A = x * x'; 1.0 * length(A) end)),
        table = (12.0, :(begin a::real[3, 4]; for i in 1:3; for j in 1:4; a[i, j] = x[1]; end; end; 1.0 * length(a) end)),
        integers = (12.0, :(begin a::int[3, 4]; for i in 1:3; for j in 1:4; a[i, j] = i; end; end; 1.0 * length(a) end)),
        cube = (24.0, :(begin a::real[2, 3, 4]; for i in 1:2; for j in 1:3; for l in 1:4; a[i, j, l] = 1.0; end; end; end; 1.0 * length(a) end)),
        no_columns = (0.0, :(begin A = rep_matrix(0.0, 2, 0); 1.0 * length(A) end)),
        no_entries = (0.0, :(begin r = rep_row_vector(0.0, 0); 1.0 * length(r) end)),
        # `num_elements` is Stan's own function and counts all numbers.
        elements = (6.0, :(begin a::vector[3, k]; for i in 1:3; a[i] = x; end; 1.0 * num_elements(a) end)),
        elements_list = (6.0, :(begin b = [2.0 * x for i in 1:3]; 1.0 * num_elements(b) end)),
        elements_lengths = (3.0, :(begin b = [x[1:i] for i in 1:2]; 1.0 * num_elements(b) end)),
        elements_untyped = (3.0, :(begin b = [x[1:i] for i in 1:2]; av_elements(b) end)),
        elements_inline = (3.0, :(begin b = [x[1:i] for i in 1:2]; av_inline_elements(b) end)),
        elements_matrices = (12.0, :(begin a::matrix[3, k, k]; for i in 1:3; a[i] = x * x'; end; 1.0 * num_elements(a) end)),
    )
    for (name, (_, body)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:av_f_, name))(x::vector[k])::real = $body))
    end
end

@testitem "slic: length of a list or an array of vectors counts the vectors" tags=[:slic, :deffun, :juliacompat, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, ArrayOfVectorLengths, DeffunDraws] begin
    A, x = ArrayOfVectorLengths, [1.0, 2.0]
    names = map(name -> Symbol(:av_f_, name), keys(A.CASES))
    stan = DeffunDraws.named(A, x, names)
    @testset "$f" for (f, (want, _)) in zip(names, A.CASES)
        @test getproperty(A, f)(x) == want
        @test stan[f] == want
    end
    # Data with groups of vectors and a parameter that is an array of vectors, in a model and in a
    # function of one's own. The numbers are `length(g)`, `num_elements(g)` and `length(g[1])`.
    data = (
        same = ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], 3.0, 6.0, 2.0),
        other = ([[1.0, 5.0], [2.0]], 2.0, 3.0, 2.0),
        nested = ([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0], [9.0, 1.0]]], 2.0, 10.0, 2.0),
        matrices = ([[1.0 2.0; 3.0 4.0], [1.0 2.0 3.0; 4.0 5.0 6.0]], 2.0, 10.0, 4.0),
    )
    reads(g) = [Symbol(:here_, g) => :(1.0 * length($g)), Symbol(:called_, g) => :(av_untyped($g)),
        Symbol(:elements_, g) => :(1.0 * num_elements($g)), Symbol(:called_elements_, g) => :(av_elements($g)),
        Symbol(:visited_, g) => g === :matrices ? 0.0 : :(av_visited($(g === :nested ? :($g[1]) : g))),
        Symbol(:first_, g) => :(1.0 * length($g[1])), Symbol(:first_elements_, g) => :(1.0 * num_elements($g[1]))]
    model = Core.eval(A, :(@slic (; K=2, N=3, obs=0.2, $((Expr(:kw, g, first(v)) for (g, v) in pairs(data))...)) begin
        theta::vector[N, K] ~ flat()
        grid::vector[2, N, K] ~ flat()
        obs ~ normal(theta[1][1] + grid[1, 1][1], 1.0)
        n = 1.0 * length(theta)
        typed = av_typed(theta)
        # Stan takes only data as a size here: `N`, and `2 * N` for the grid.
        by_vector = av_sized(theta)
        by_grid = av_sized(grid)
        $((:($name = $call + 0.0 * theta[1][1]) for g in keys(data) for (name, call) in reads(g))...)
    end))
    draw = DeffunDraws.draw(model, collect(1.0:18.0))
    @test draw["n"] == draw["typed"] == 3.0
    @test count(startswith("by_vector."), keys(draw)) == 3 && count(startswith("by_grid."), keys(draw)) == 6
    @testset "$g" for (g, (value, vectors, numbers, one)) in pairs(data)
        @test draw["here_$g"] == draw["called_$g"] == A.av_untyped(value) == length(value) == vectors
        @test draw["elements_$g"] == draw["called_elements_$g"] == A.av_elements(value) == numbers
        # A loop over `1:length(g)` stopped with a `BoundsError` in Julia.
        list = g === :nested ? value[1] : value
        g === :matrices || @test draw["visited_$g"] == A.av_visited(list) == sum(first, list)
        @test draw["first_$g"] == A.av_untyped(value[1]) == one
        @test draw["first_elements_$g"] == A.av_elements(value[1])
    end
end

@testitem "slic: a plate over a parameter that is an array of vectors has a data size" tags=[:slic, :plate, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, DeffunDraws] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    over = @slic (; K=2, N=3, y=[0.1, 0.2, 0.3]) begin
        theta::vector[N, K] ~ flat()
        mu ~ plate(theta) do t
            z ~ normal(t[1], 1.0)
            z + t[2]
        end
        y ~ normal(mu, 1.0)
    end
    counted = @slic (; K=2, N=3, y=[0.1, 0.2, 0.3]) begin
        theta::vector[N, K] ~ flat()
        mu ~ plate(; outer=length(theta)) do i
            z ~ normal(theta[i][1], 1.0)
            z + theta[i][2]
        end
        y ~ normal(mu, 1.0)
    end
    for model in (over, counted)
        @test occursin("vector[N] mu_z;", stan_block(stan_code(model), "parameters"))
        @test stanc_compiles(model)
    end
    # The columns of `theta` are its vectors, and Stan's order goes through `theta[1]` first.
    theta, z = [1.0 2.0 3.0; 10.0 20.0 30.0], [0.5, 0.25, 0.125]
    draw = DeffunDraws.draw(over, [vec(theta); z])
    @test [draw["mu.$i"] for i in 1:3] == z .+ theta[2, :]
end
