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
            s + 10.0 * length(x) + 100.0 * length(al_pair(x))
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
