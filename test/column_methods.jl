"""
A function with a method for `row_vector[n]` and one that takes more.

An ordinary Julia vector is a column. The Julia method took it to the `row_vector` method, since
a row and a column are both vectors in Julia, and Stan took it to the other one (todo 1511rit).

A default that reads an argument used the plain vector that a caller outside passes: `2.0 * r`
was a column where the function has `r::row_vector[n]` (todo 0p55uhn).
"""
@testmodule ColumnMethods begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    using StanBlocks.StaticArrays: SVector, SMatrix
    const X = [1.0, 2.0]
    @deffun @juliacompat begin
        # Rows (1, 2) and (3, 4).
        cm_table(x::vector[k])::matrix[k, k] = begin M::matrix[k, k]; for i in 1:k, j in 1:k; M[i, j] = 2.0 * (i - 1) + j; end; M end
        cm_which(r::row_vector[n])::real = begin 1.0 end
        cm_which(v::anything[n])::real = begin 2.0 end
        cm_second(a::any_vector[n], r::row_vector[n])::real = begin 1.0 end
        cm_second(a::any_vector[n], r::anything[n])::real = begin 2.0 end
        cm_gives(r::row_vector[n]) = begin 1.0 * r end
        cm_gives(v::anything[n]) = begin 2.0 * v end
        cm_untyped(r::row_vector[n])::real = begin 1.0 end
        cm_untyped(r)::real = begin 2.0 end
        cm_default(r::row_vector[n], c = 1.0)::real = begin c end
        cm_default(v::anything[n], c = 2.0)::real = begin 10.0 * c end
        cm_keyword(r::row_vector[n]; c = 1.0)::real = begin c + sum(r) end
        cm_keyword(v::anything[n]; c = 2.0)::real = begin 10.0 * c + sum(v) end
        cm_only_row(r::row_vector[n])::real = begin sum(r) end
        cm_size(r::row_vector[n])::int = begin 3 end
        cm_size(v::anything[n])::int = begin 2 end
        cm_apply(f, v) = begin f(v) end
        # Defaults that read the arguments before them.
        cm_twice(r) = begin 2.0 * r end
        cm_of_row(M::matrix[m, n], r = M[2])::real = begin sum(r) end
        cm_of_result(r::row_vector[n], x, y = cm_twice(r))::real = begin y * x end
        cm_of_size(x::vector[n], k::int = n)::real = begin k * sum(x) end
        cm_of_vector(M::matrix[m, n], r::any_vector[n] = M[2])::real = begin sum(r) + r[1] end
        cm_of_two(x::vector[n], a = sum(x), b = a + 1.0)::real = begin 10.0 * a + b end
        cm_of_nothing(x::vector[n], a = 2.0)::real = begin a * sum(x) end
        cm_of_function(x::vector[n], f = exp, y = f(x[1]))::real = begin y + sum(x) end
        cm_of_keyword(M::matrix[m, n], r = M[2]; c = r[1])::real = begin c + sum(r) end
        cm_of_sizes(M::matrix[m, n], k = m, l = n)::real = begin k + 10.0 * l + sum(M) end
    end
    const CASES = (
        column = (2.0, :(cm_which(x))),
        row = (1.0, :(cm_which(cm_table(x)[1]))),
        beside = (2.0, :(cm_second(cm_table(x)[1], x))),
        beside_row = (1.0, :(cm_second(x, cm_table(x)[1]))),
        beside_two = (2.0, :(cm_second(x, x))),
        value = (10.0, :(sum(cm_gives(x) .* x))),
        row_value = (5.0, :(cm_gives(cm_table(x)[1]) * x)),
        untyped = (12.0, :(cm_untyped(x) + 10.0 * cm_untyped(cm_table(x)[1]))),
        number = (2.0, :(cm_untyped(x[1]))),
        matrix = (2.0, :(cm_untyped(cm_table(x)))),
        default = (120.0, :(cm_default(x) + 100.0 * cm_default(cm_table(x)[1]))),
        given = (430.0, :(cm_default(x, 3.0) + 100.0 * cm_default(cm_table(x)[1], 4.0))),
        keyword = (423.0, :(cm_keyword(x) + 100.0 * cm_keyword(cm_table(x)[1]))),
        only_row = (3.0, :(cm_only_row(cm_table(x)[1]))),
        size_of = (2.0, :(sum(rep_vector(1.0, cm_size(x))))),
        passed = (12.0, :(cm_apply(cm_which, x) + 10.0 * cm_apply(cm_which, cm_table(x)[1]))),
        in_closure = (12.0, :(begin g = v -> cm_which(v); g(x) + 10.0 * g(cm_table(x)[1]) end)),
        of_array = (42.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; cm_which(a[2]) + 10.0 * cm_gives(a[2])[1] end)),
        of_rows = (21.0, :(begin a::row_vector[2, k]; a[1] = x'; a[2] = 2.0 * x'; cm_which(a[2]) + 10.0 * cm_gives(a[2])[1] end)),
        adjoint = (21.0, :(cm_which(x') + 10.0 * cm_which((x')'))),
        slices = (212.0, :(begin M = cm_table(x); cm_which(M[:, 1]) + 10.0 * cm_which(M[1, :]) + 100.0 * cm_which(x[1:2]) end)),
        # A slice of a row is a row (todo 1bpsnns).
        row_slice = (5.0, :(begin r = x'; r[1:k] * x end)),
        row_reversed = (4.0, :(begin r = x'; i::int[2]; i[1] = 2; i[2] = 1; r[i] * x end)),
        row_whole = (5.0, :(begin r = x'; r[:] * x end)),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:cm_call_, name))(x::vector[k])::real = begin $call end))
    end
    # The generated quantities `v_i`, one for each case.
    stan_values() = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, i)) = $(Symbol(:cm_call_, name))(x)) for (i, name) in enumerate(keys(CASES))]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(collect(keys(CASES)))]
    end
end

@testitem "@juliacompat: a column goes to the method that Stan takes" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ColumnMethods] begin
    C = ColumnMethods
    @testset "$name" for (name, (want, _), stan) in zip(keys(C.CASES), C.CASES, C.stan_values())
        f = getproperty(C, Symbol(:cm_call_, name))
        @test f(C.X) ≈ want
        @test f(C.SVector(C.X...)) ≈ want
        @test stan ≈ want
    end
    # Who calls from outside has plain vectors only, so the more special method takes them.
    @test C.cm_which(C.X) == 1.0
    @test C.cm_which(C.X') == 1.0
end

@testitem "@juliacompat: a default reads the arguments as the body does" tags=[:slic, :juliacompat, :regression] setup=[ColumnMethods] begin
    C = ColumnMethods
    M, x = [1.0 2.0; 3.0 4.0], C.X
    cases = ((C.cm_of_row, (M,), 7.0), (C.cm_of_result, (x, x), 10.0), (C.cm_of_size, (x,), 6.0), (C.cm_of_vector, (M,), 10.0),
        (C.cm_of_two, (x,), 34.0), (C.cm_of_two, (x, 5.0), 56.0), (C.cm_of_nothing, (x,), 6.0), (C.cm_of_function, (x,), exp(1.0) + 3.0),
        (C.cm_of_keyword, (M,), 10.0), (C.cm_of_sizes, (M,), 32.0), (C.cm_of_sizes, (M, 1), 31.0))
    static(a) = a isa Matrix ? C.SMatrix{2,2}(a) : a isa Vector ? C.SVector{2}(a) : a
    @testset "$f$(length(args))" for (f, args, want) in cases
        @test f(args...) ≈ want
        @test f(map(static, args)...) ≈ want
        @test Base.return_types(f, map(typeof, args)) == [Float64]
    end
end
