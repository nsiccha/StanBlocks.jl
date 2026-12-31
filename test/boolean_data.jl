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

@testitem "slic: a Boolean data vector selects true positions on every binding" tags=[:slic, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    # All true used to read the first entry repeatedly, just like idx below.
    x = [2.0, -0.5, 1.25]
    keep = [true, true, true]
    idx = [1, 1, 1]
    m = @slic begin
        b ~ std_normal()
        u = b * x
        y ~ normal(b * x[keep], 1.0)
        z ~ normal(u[keep], 1.0)
        w ~ normal(b * keep, 1.0)
        v ~ normal(b * x[idx], 1.0)
    end
    w, v = [0.2, 0.4, -0.3], [0.1, -0.1, 0.3]
    base = stan_model(m(; x, keep, idx, y=w, z=v, w, v))
    code = stan_code(base)
    @test occursin("array[keep_n] int keep;", code)
    @test occursin("x[idx]", code)
    @test !occursin("findall(", split(code, "model {")[2])
    b = 0.6
    for mask in (keep, BitVector([true, false, true]), falses(3), view(keep, :))
        y, z = w[mask], v[mask]
        bound = base(; keep=mask, y, z)
        @test stan_code(bound) == code
        p = stan_instantiate(bound)
        lp, grad = BridgeStan.log_density_gradient(p.model, [b]; propto=false)
        design = [x[mask]; x[mask]; mask; x[idx]]
        residual = [y; z; w; v] - b * design
        @test lp ≈ -0.5 * (b^2 + sum(abs2, residual) + (1 + length(design)) * log(2pi))
        @test only(grad) ≈ sum(residual .* design) - b
    end
    # Julia rejects both, even when every true position is in bounds.
    for mask in ([true, false], [true, false, true, false])
        @test_throws BoundsError x[mask]
        @test_throws "one mask entry" stan_instantiate(base(; keep=mask))
    end

    groups = [[1.0], [3.0, -2.0], [0.25, 1.5]]
    obs = [0.8, -0.4]
    grouped = @slic begin
        b ~ std_normal()
        selected = groups[keep]
        @plate for i in 1:2
            mu[i] = b * (sum(x[keep]) + sum(selected[i]))
        end
        obs ~ normal(mu, 1.0)
    end
    bits = BitVector([false, true, true])
    traced = stan_model(grouped(; x, keep=bits, groups, obs))
    p = stan_instantiate(traced)
    expected = b .* (sum(x[bits]) .+ sum.(groups[bits]))
    @test BridgeStan.log_density(p.model, [b]; propto=false) ≈
        -0.5 * (b^2 + sum(abs2, obs - expected) + 3log(2pi))
    @test_throws "one mask entry" stan_instantiate(traced(; groups=[groups; [[0.0]]]))
end

@testitem "slic: Boolean vector slices and ragged groups retain mask semantics" tags=[:slic, :ragged, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    x = [1.5, 0.75, -0.5]
    y = 0.4
    idx = [3, 1, 2]
    flags = trues(3)
    groups = [falses(1), trues(3)]
    positions = [[1], [1, 1, 1]]
    sliced = @slic begin
        b ~ std_normal()
        y ~ normal(b * (sum(x[flags[idx]]) + sum(x[groups[g]]) + sum(x[positions[g]])), 1.0)
    end
    base = stan_model(sliced(; x, flags, idx, groups, positions, g=2, y))
    b = 0.6
    for mask in (flags, BitVector([false, true, true]), falses(3))
        bound = base(; flags=mask, groups=[falses(1), mask])
        p = stan_instantiate(bound)
        design = sum(x[mask[idx]]) + sum(x[mask]) + sum(x[positions[2]])
        @test BridgeStan.log_density(p.model, [b]; propto=false) ≈
            -0.5 * (b^2 + (y - b * design)^2 + 2log(2pi))
    end
    @test_throws "one mask entry" stan_instantiate(base(; idx=[1, 2]))
    @test_throws "one mask entry" stan_instantiate(base(; g=1))
end

@testitem "slic: Boolean vectors select rows and columns independently" tags=[:slic, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    m = @slic begin
        b ~ std_normal()
        y ~ normal(b * X[r, 1], 1.0)
        z ~ normal(b * X[r .== 1, 2], 1.0)
        w ~ normal(b * X[1, c]', 1.0)
        u ~ normal(b * (X[r, :] * weights), 1.0)
        block = X[r, c]
        v ~ normal(b * sum(block), 1.0)
        t ~ normal(b * X[idx, 1], 1.0)
    end
    X = [2.0 -0.5; 1.5 0.25; -1.0 3.0]
    weights, idx = [0.25, -0.5], [1, 1, 1]
    obs = [0.2, -0.4, 0.6]
    base = stan_model(m(; X, weights, idx, r=trues(3), c=trues(2),
                         y=obs, z=obs, w=obs[1:2], u=obs, v=0.1, t=obs))
    code = stan_code(base)
    @test occursin("X[idx, 1]", code)
    @test !occursin("findall(", split(code, "model {")[2])
    b = 0.6
    for (r, c) in ((trues(3), trues(2)), ([true, false, true], [false, true]),
                   (falses(3), trues(2)), (trues(3), falses(2)), (falses(3), falses(2)))
        y, w = obs[r], obs[1:2][c]
        bound = base(; r, c, y, z=y, w, u=y)
        @test stan_code(bound) == code
        p = stan_instantiate(bound)
        lp, grad = BridgeStan.log_density_gradient(p.model, [b]; propto=false)
        design = [X[r, 1]; X[r, 2]; X[1, c]; X[r, :] * weights; sum(X[r, c]); X[idx, 1]]
        residual = [y; y; w; y; 0.1; obs] - b * design
        @test lp ≈ -0.5 * (b^2 + sum(abs2, residual) + (1 + length(design)) * log(2pi))
        @test only(grad) ≈ sum(residual .* design) - b
    end
    # All selected positions are valid, but Julia requires one Boolean per axis entry.
    for mask in ([true, false], [true, false, true, false])
        @test_throws BoundsError X[mask, :]
        @test_throws "one mask entry" stan_instantiate(base(; r=mask))
    end
    for mask in ([true], [true, false, false])
        @test_throws BoundsError X[:, mask]
        @test_throws "one mask entry" stan_instantiate(base(; c=mask))
    end
    @test_throws "one mask entry" stan_instantiate(base(; X=[X; X]))
end

@testitem "slic: Boolean indices use the original axis after scalar indices" tags=[:slic, :regression, :stanc] begin
    using StanBlocks

    # A matrix in an array has a third axis. A correlation matrix has two
    # axes even though its declaration gives only one size.
    m = @slic (; A=zeros(2, 4, 3), keep=[false, true, true], y=[0.1, 0.2]) begin
        R::corr_matrix[3] ~ lkj_corr(2.0)
        y ~ normal(A[1, 2, keep]' + R[1, keep]', 1.0)
    end
    code = stan_code(m)
    @test occursin("findall(keep, A_d3)", code)
    @test occursin("findall(keep, 3)", code)
    @test StanBlocks.stanc_check(code).ok
end

@testitem "slic: slices of Boolean matrices select true positions on every binding" tags=[:slic, :ragged, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    # Each term reads another shape. The powers of ten keep their sums apart.
    m = @slic begin
        b ~ std_normal()
        column = flags[:, j]
        y ~ normal(b * (sum(x[flags[:, j]]) + 10.0 * sum(x[column]) + 100.0 * sum(x[1:2][flags[3, :]]) +
            1000.0 * sum(x[2:3][flags[2:3, 1]])), 1.0)
        z ~ normal(b * (sum(x[cube[2, :, j]]) + 10.0 * sum(x[mats[j][:, 1]]) + 100.0 * sum(x[reshape(six, 3, 2)[:, j]]) +
            1000.0 * sum(X[flags[:, j], 2]) + 10000.0 * sum(x[flags[:, 1] .* flags[:, 2]]) +
            100000.0 * sum(x[max.(flags[:, 1], flags[:, 2])])), 1.0)
        w ~ normal(b * (sum(x[places[:, j]]) + 10.0 * sum(flags[:, j]) + 100.0 * flags[1, 2]), 1.0)
    end
    x, X = [1.5, 0.75, -0.5], [1.0 2.0; 0.5 -1.5; 3.0 0.25]
    y, z, w, b = 0.4, -0.3, 0.2, 0.6
    places = [1 3; 1 1; 1 2]
    cube(F) = permutedims(cat(.!F, F; dims=3), (3, 1, 2))
    six(F) = vec(F)
    bind(F) = (; flags=F, cube=cube(F), mats=[F, .!F], six=six(F))
    expected(F, j) = begin
        G = Matrix{Bool}(F)
        first_sum = sum(x[G[:, j]]) + 10.0 * sum(x[G[:, j]]) + 100.0 * sum(x[1:2][G[3, :]]) + 1000.0 * sum(x[2:3][G[2:3, 1]])
        second_sum = sum(x[cube(G)[2, :, j]]) + 10.0 * sum(x[bind(G).mats[j][:, 1]]) + 100.0 * sum(x[G[:, j]]) +
            1000.0 * sum(X[G[:, j], 2]) + 10000.0 * sum(x[G[:, 1] .* G[:, 2]]) + 100000.0 * sum(x[max.(G[:, 1], G[:, 2])])
        third_sum = sum(x[places[:, j]]) + 10.0 * sum(G[:, j]) + 100.0 * G[1, 2]
        -0.5 * (b^2 + (y - b * first_sum)^2 + (z - b * second_sum)^2 + (w - b * third_sum)^2 + 4log(2pi))
    end
    mixed = [true false; false true; true true]
    base = stan_model(m(; x, X, y, z, w, places, j=1, bind(trues(3, 2))...))
    code = stan_code(base)
    @test occursin("x[places[:, j]]", code)
    for F in (trues(3, 2), mixed, BitMatrix(mixed), falses(3, 2)), j in 1:2
        bound = base(; j, bind(F)...)
        @test stan_code(bound) == code
        @test BridgeStan.log_density(stan_instantiate(bound).model, [b]; propto=false) ≈ expected(F, j)
    end
    # Two rows are too few for the three entries of `x`, although all positions exist.
    for F in (mixed[1:2, :], [mixed; false false])
        @test_throws BoundsError x[F[:, 1]]
        short = @slic (; x, flags=mixed, y) begin
            b ~ std_normal()
            y ~ normal(b * sum(x[flags[:, 1]]), 1.0)
        end
        @test_throws "one mask entry" stan_instantiate(stan_model(short)(; flags=F))
    end
end

@testmodule BooleanMatrixFunctions begin
    using StanBlocks
    @deffun begin
        @juliacompat picked(x::vector[n], flags::int[n, k], j::int)::real = sum(x[flags[:, j]])
        @juliacompat collected(x::vector[n], flags::int[n, k])::real = begin
            mask = [flags[i, 1] for i in 1:n]
            sum(x[mask])
        end
    end
end

@testitem "slic: functions and plates select by a column of a Boolean matrix" setup=[BooleanMatrixFunctions] tags=[:slic, :plate, :juliacompat, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan
    using .BooleanMatrixFunctions: picked, collected

    m = @slic begin
        b ~ std_normal()
        y ~ normal(b * (picked(x, flags, 2) + 10.0 * collected(x, flags)), 1.0)
        @plate for j in 1:2
            mask = flags[:, j]
            z[j] ~ normal(b * (sum(x[mask]) + 10.0 * sum(mask) + 100.0 * sum(x[flags[:, j]])), 1.0)
        end
        @plate for i in 1:3
            flag = flags[i, 1]
            w[i] ~ normal(b * x[flag + 1], 1.0)
        end
    end
    x, z, w, y, b = [1.5, 0.75, -0.5], [0.4, -0.1], [0.3, 0.2, -0.6], 0.7, 0.6
    base = stan_model(m(; x, y, z, w, flags=trues(3, 2)))
    for F in (trues(3, 2), [true false; false true; true true], falses(3, 2))
        @test picked(x, F, 2) == sum(x[F[:, 2]])
        @test collected(x, F) == sum(x[F[:, 1]])
        means = [picked(x, F, 2) + 10.0 * collected(x, F);
            [101.0 * sum(x[F[:, j]]) + 10.0 * sum(F[:, j]) for j in 1:2]; [x[F[i, 1] + 1] for i in 1:3]]
        p = stan_instantiate(base(; flags=F))
        @test BridgeStan.log_density(p.model, [b]; propto=false) ≈
            -0.5 * (b^2 + sum(abs2, [y; z; w] - b * means) + 7log(2pi))
    end
end

@testitem "slic: the descriptor and the interface describe Boolean arrays" tags=[:slic, :descriptor, :regression] begin
    using StanBlocks

    F = [true false; false true]
    m = stan_model(@slic (; F, groups=[[true], [false, true]], mats=[F, F], y=0.3) begin
        b ~ std_normal()
        y ~ normal(b * F[1, 1] + groups[1][1] + mats[1][1, 1], 1.0)
    end)
    input = only(i for i in stan_descriptor(m).inputs if i.name === :F)
    @test input.type === :bool
    @test input.value == F
    data = Dict(d["name"] => d for d in stan_interface(m)["data"])
    @test data["groups"]["ragged"]["element"] == "int"
    @test [f["type"] for f in data["mats"]["fields"]] == ["bool", "int", "int", "int"]
end
