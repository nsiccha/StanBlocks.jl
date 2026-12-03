using TestItemRunner

@testitem "slic: Boolean data serializes as Stan integers across containers" tags=[:slic, :regression] begin
    using StanBlocks

    has_bool(x::Bool) = true
    has_bool(x::AbstractDict) = any(has_bool, values(x))
    has_bool(x::AbstractArray) = any(has_bool, x)
    has_bool(x) = false
    model(x, access) = StanBlocks.SlicModel(
        :(obs ~ normal($access, 1.0)), (; x, obs=[0.25]), @__MODULE__)
    parse_data(m) = StanBlocks.JSON.parse(stan_data_json(m))

    bits = Bool[true, false, false, true, true, false]
    cases = (
        (true, 1, :x),
        (false, 0, :x),
        (bits, Int.(bits), :(x[2])),
        (BitVector(bits), Int.(bits), :(x[2])),
        (view(bits, 2:5), Int.(bits[2:5]), :(x[2])),
        (reshape(bits, 2, 3), reshape(Int.(bits), 2, 3), :(x[1, 2])),
        (transpose(reshape(bits, 2, 3)), transpose(reshape(Int.(bits), 2, 3)), :(x[2, 1])),
        (reshape(bits, 1, 2, 3), reshape(Int.(bits), 1, 2, 3), :(x[1, 2, 3])),
        (reshape(bits, 1, 2, 1, 3), reshape(Int.(bits), 1, 2, 1, 3), :(x[1, 2, 1, 3])),
        (Integer[true, 2, false], [1, 2, 0], :(x[2])),
        (Real[true, 2.5, false], Real[1, 2.5, 0], :(x[2])),
        (Bool[], Int[], :(length(x))),
        ([[true, false], Bool[], [true]], [[1, 0], Int[], [1]], :(x[1][2])),
        ([[[true], [false, true]], [[false]]], [[[1], [0, 1]], [[0]]], :(x[1][2][1])),
        ((; flag=true, values=bits), (; flag=1, values=Int.(bits)), :(x.values[2])),
        ((false, bits), (0, Int.(bits)), :(x[2][2])),
        ([(flag=true, value=0.2), (flag=false, value=0.4)],
         [(flag=1, value=0.2), (flag=0, value=0.4)], :(x.flag[2])),
    )
    for (x, integers, access) in cases
        @testset "$(typeof(x)), access=$access" begin
            original = deepcopy(x)
            actual = stan_model(model(x, access))
            reference = stan_model(model(integers, access))
            @test stan_code(actual) == stan_code(reference)
            @test parse_data(actual) == parse_data(reference)
            @test !has_bool(parse_data(actual))
            @test x == original
        end
    end

    # Rebinding a traced model must use the same representation and new sizes.
    base = stan_model(model([1, 0], :(x[1])))
    rebound = base(; x=BitVector([false, true, false]))
    expected = stan_model(model([0, 1, 0], :(x[1])))
    @test parse_data(rebound) == parse_data(expected)
    @test !has_bool(parse_data(rebound))
    @test parse_data(base)["x"] == [1, 0]

    # Existing real/integer inputs keep their allocation-free vector path and
    # matrix view. The conversion cannot mutate caller-owned inputs.
    for values in ([1, 2, 3], [0.2, 0.4, 0.6])
        @test StanBlocks.prepare_for_stan(values) === values
        matrix = reshape(values, 1, 3)
        @test parent(StanBlocks.prepare_for_stan(matrix)) === matrix
    end
end
