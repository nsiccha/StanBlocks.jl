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

@testmodule MaskOrPositions begin
    using StanBlocks
    # `q` gets a new value, and an index means what that value means. Both start from the column `f`.
    const SETTLED = (;
        shifted=:(begin q = f; q = q .+ 1; sum(x[q]) end),
        counted=:(begin q = 1 .* f; for j in 2:n; q = q .+ F[:, j]; end; sum(x[q]) end),
        compared=:(begin q = f; for j in 2:n; q = q .+ F[:, j]; end; sum(x[q .== 1]) end),
        summed=:(begin q = f; for j in 2:n; q = q .+ F[:, j]; end; 1.0 * sum(q) end),
        started=:(begin q = f .== 1; q = q .+ F[:, 2]; sum(x[q]) end),
        listed=:(begin q = [F[i, 1] for i in 1:m]; q = q .+ F[:, 2]; sum(x[q]) end),
        product=:(begin q = f .* F[:, 1]; r = q; q = q .+ 1; sum(x[q]) + 10.0 * sum(x[r]) end),
        masked=:(begin q = 1 .+ f; q = f; sum(x[q]) end),
        rounds=:(begin s = 0.0; for j in 1:n; q = F[:, j]; s += sum(x[q]); q = q .+ 1; s += 10.0 * sum(x[q]); end; s end),
        branches=:(begin q = f; if F[1, 1] == 1; q = f .+ 1; else; q = 1 .* q; end; sum(x[q]) end),
        masks=:(begin q = f; if F[1, 1] == 1; q = F[:, 2]; end; sum(x[q]) end),
        number=:(begin b = F[1, 1]; b = b + 1; sum(x[[b for i in 1:k]]) end),
        number_updated=:(begin b = F[1, 1]; b += 1; sum(x[[b for i in 1:k]]) end),
        counted_number=:(begin s = F[1, 1]; for i in 2:m; s = s + F[i, 1]; end; sum(x[[s for i in 1:2]]) end),
        pair=:(begin t = (f, 2.0); t = (f .+ 1, 3.0); t[2] * sum(x[t[1]]) end),
        named_pair=:(begin t = (; q=f, r=2.0); t = (; q=f .+ 1, r=3.0); t.r * sum(x[t.q]) end),
        ternary=:(begin q = F[1, 1] == 1 ? F[:, 2] : f; sum(x[q]) end),
        number_product=:(begin b = F[1, 1]; b *= F[2, 1]; sum(x[[b for i in 1:k]]) end),
        number_scaled=:(begin b = F[1, 1]; b *= 2; sum(x[[b for i in 1:k]]) end),
        forever=:(begin q = f; j = 0; while true; j += 1; q = 1 .+ f; if j == 2; break; end; end; sum(x[q]) end),
        repeated=:(begin q = rep_array(F[1, 1], m); sum(x[q]) end),
        repeated_twice=:(begin q = rep_array(F[1, 1], m, n); sum(x[q[:, 1]]) end),
        appended=:(begin q = append_array(F[1:2, 1], F[3:3, 2]); sum(x[q]) end))
    # Stan code can't have these in the function that calls them.
    const RETURNS = (;
        returned=:(begin q = f; if F[1, 2] == 0; q = q .+ 1; return 1.0 * sum(q); end; sum(x[q]) end),
        returned_else=:(begin q = f; if F[1, 2] == 0; q = 1 .+ q; else; return 1.0 * sum(q); end; sum(x[q]) end),
        left_as_mask=:(begin q = f; for j in 1:n; q = 1 .+ f; q = F[:, 2]; if F[2, j] == 0; break; end; q = 1 .+ f; q = f; end; sum(x[q]) end),
        used_after_exit=:(begin q = f; s = 0.0; for j in 1:n; if F[2, j] == 0; q = 1 .+ f; s += sum(x[q]); break; end; s += 10.0 * sum(x[q]); end; s end),
        skipped=:(begin s = 0.0; for j in 1:n; q = 1 .+ f; if F[2, j] == 0; continue; end; s += sum(x[q]); q = f; s += 10.0 * sum(x[q]); end; s end))
    # Here `q` can hold either one.
    const EITHER = (;
        after_loop=:(begin q = f; for j in 2:n; q = q .+ F[:, j]; end; sum(x[q]) end),
        in_loop=:(begin q = f; s = 0.0; for j in 1:n; s += sum(x[q]); q = q .+ 1; end; s end),
        after_while=:(begin q = f; i = 0; while i < 2; q = q .+ 1; i += 1; end; sum(x[q]) end),
        after_if=:(begin q = f; if F[1, 1] == 1; q = q .+ 1; end; sum(x[q]) end),
        after_else=:(begin q = f; if F[1, 1] == 1; s = 1.0; else; q = q .+ 1; end; sum(x[q]) end),
        to_mask=:(begin q = 1 .+ f; if F[1, 1] == 1; q = f; end; sum(x[q]) end),
        part=:(begin q = f; if F[1, 1] == 1; q = q .+ 1; end; sum(x[q[1:2]]) end),
        rows=:(begin q = f; if F[1, 1] == 1; q = q .+ 1; end; sum(X[q, 1]) end),
        in_pair=:(begin t = (f, 2.0); if F[1, 1] == 1; t = (f .+ 1, 3.0); end; sum(x[t[1]]) end),
        named_part=:(begin q = f; if F[1, 1] == 1; q = q .+ 1; end; r = q[1:2]; sum(x[r]) end),
        in_ternary=:(begin sum(x[F[1, 1] == 1 ? f : 1 .+ f]) end),
        while_left=:(begin q = f; j = 1; while j < 3; q = f .+ F[:, 2]; if x[1] > 5.0; break; end; q = F[:, 2]; j += 1; end; sum(x[q]) end),
        while_skipped=:(begin q = f; j = 0; while j < 2; j += 1; q = f .+ F[:, 2]; if x[1] > 5.0; continue; end; q = F[:, 2]; end; sum(x[q]) end))
    # The loop is left, or its next round starts, with another value than at the end of its body.
    const EITHER_EXIT = (;
        left=:(begin q = f; for j in 1:n; q = f .+ F[:, 2]; if x[1] > 5.0; break; end; q = F[:, j]; end; sum(x[q]) end),
        left_in_branch=:(begin q = f; for j in 1:n; if x[1] > 5.0; q = 1 .+ f; break; end; q = F[:, j]; end; sum(x[q]) end),
        left_in_else=:(begin q = f; for j in 1:n; if x[1] < 5.0; q = F[:, j]; else; q = 1 .+ f; break; end; end; sum(x[q]) end),
        left_nested=:(begin q = f; for j in 1:n; if x[1] > 5.0; q = 1 .+ f; if x[2] > 0.0; break; end; q = f; end; for i in 1:2; if x[2] > 0.0; break; end; end; end; sum(x[q]) end),
        skipped_to_end=:(begin q = f; for j in 1:n; q = f .+ F[:, 2]; if x[1] > 5.0; continue; end; q = F[:, j]; end; sum(x[q]) end),
        skipped_to_next=:(begin q = f; s = 0.0; for j in 1:n; s += sum(x[q]); q = 1 .+ f; if x[1] > 5.0; continue; end; q = f; end; s end))
    call(name) = Symbol(:mp_, name)
    for (name, body) in pairs(merge(SETTLED, RETURNS, EITHER, EITHER_EXIT)), (inline, f) in ((false, call(name)), (true, Symbol(call(name), :_inline)))
        inline && (haskey(RETURNS, name) || haskey(EITHER_EXIT, name)) && continue
        def = :(@juliacompat $f(F::int[m, n], f::int[m], x::vector[k], X::matrix[k, l])::real = $body)
        @eval @deffun $(inline ? :(@inline $def) : def)
    end
    # The mean of `y[i]` is what the `i`-th function gives.
    model(names) = Core.eval(@__MODULE__, :(@slic begin
        b ~ std_normal()
        $((:($(Symbol(:y_, i)) ~ normal(b * $f(F, F[:, 1], x, X), 1.0)) for (i, f) in enumerate(names))...)
    end))
end

@testitem "slic: a local that gets a new value is a mask or holds positions as that value does" setup=[MaskOrPositions] tags=[:slic, :juliacompat, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan
    using .MaskOrPositions: MaskOrPositions, SETTLED, RETURNS, EITHER, EITHER_EXIT, call, model

    x, X, b = [1.5, 0.75, -0.5], [1.0 2.0; 0.5 -1.5; 3.0 0.25], 0.6
    names = [[f for name in keys(SETTLED) for f in (call(name), Symbol(call(name), :_inline))]; [call(name) for name in keys(RETURNS)]]
    ys = (; (Symbol(:y_, i) => 0.1 * i for i in eachindex(names))...)
    # Each row has a `true`, so that all positions exist in `counted`, `started` and `listed`.
    base = stan_model(model(names)(; F=trues(3, 2), x, X, ys...))
    for F in (trues(3, 2), [true false; false true; true true])
        means = [getglobal(MaskOrPositions, f)(F, F[:, 1], x, X) for f in names]
        @test means[1] == sum(x[F[:, 1] .+ 1])
        p = stan_instantiate(base(; F))
        @test BridgeStan.log_density(p.model, [b]; propto=false) ≈
            -0.5 * (b^2 + sum(abs2, collect(values(ys)) - b * means) + (length(ys) + 1) * log(2pi))
    end
    either = [[f for name in keys(EITHER) for f in (call(name), Symbol(call(name), :_inline))]; [call(name) for name in keys(EITHER_EXIT)]]
    @testset "$f" for f in either
        @test_throws "It holds Booleans or integers, depending on a branch" stan_code(model([f])(; F=trues(3, 2), x, X, y_1=0.1))
    end
end

@testitem "slic: a result has the type of every return, and an integer that gets a comparison is stored as one" tags=[:slic, :plate, :juliacompat, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    @deffun @juliacompat begin
        # The branch that nothing follows gives a real.
        br_third(i::int, b::real) = begin
            if i > 100; return i; end
            if i > 50; z = 2; else; return b; end
            return i + z
        end
        br_only(i::int, b::real) = begin
            if i > 100; return i; end
            if i > 50; return b; end
            return i
        end
        # A mask from each `return`.
        br_masks(F::int[m, n]) = begin
            if F[1, 2] == 0; return F[:, 1]; end
            if F[2, 1] == 0; z = 2; else; return F[:, 2]; end
            return F[:, 1]
        end
        # A mask from one `return` and positions from another.
        br_either(F::int[m, n]) = begin
            if F[1, 2] == 0; return F[:, 1]; end
            if F[2, 1] == 0; z = 2; else; return 1 .+ F[:, 2]; end
            return F[:, 1]
        end
        br_either_only(F::int[m, n]) = begin
            if F[1, 2] == 0; return F[:, 1]; end
            if F[2, 1] == 0; return 1 .+ F[:, 2]; end
            return F[:, 1]
        end
        br_flag(w::real) = begin r = 0; r = w > 0.5; return r end
        br_flag_returns(w::real) = begin r = 0; r = w > 0.5; if w > 0.9; return r; end; return w > 0.2 end
        br_flag_later(w::real) = begin r = 0; r = w > 0.5; if w > 0.9; return w > 0.2; end; return r end
        @inline br_flag_inline(w) = begin r = 0; r = w > 0.5; r end
        @inline br_flag_branch(w) = begin r = 0; if w > 0.3; r = w > 0.5; end; r end
        @inline br_flag_pair(w) = begin t = (0, 1.0); t = (w > 0.5, 2.0); t[1] end
        # These start as a comparison, which a plate stores as a real.
        br_real(w::real, i::int) = begin r = w > 0.5; if i == 1; r = false; end; return r end
        br_real_entry(F::int[m, n], w::real, i::int) = begin r = w > 0.5; if i == 1; r = F[i, 1]; end; return r end
        br_real_product(w::real) = begin r = w > 0.5; r = r * (w > 0.2); return r end
        br_real_count(w::real) = begin r = w > 0.5; for j in 1:2; r += 1; end; return r end
        @inline br_real_inline(w, i) = begin r = w > 0.5; if i == 1; r = false; end; r end
        br_pair(F::int[m, n], w::real, i::int) = begin t = (w > 0.5, F[i, 1]); return t end
    end
    flags = (br_flag, br_flag_returns, br_flag_later, br_flag_inline, br_flag_branch, br_flag_pair)
    m = @slic begin
        b ~ std_normal()
        @plate for i in 1:3
            k1[i] = br_flag(w[i])
            k2[i] = br_flag_returns(w[i])
            k3[i] = br_flag_later(w[i])
            k4[i] = br_flag_inline(w[i])
            k5[i] = br_flag_branch(w[i])
            k6[i] = br_flag_pair(w[i])
            r1[i] = br_real(w[i], i)
            r2[i] = br_real_entry(F, w[i], i)
            r3[i] = br_real_product(w[i])
            r4[i] = br_real_count(w[i])
            r5[i] = br_real_inline(w[i], i)
        end
        # Each part of a tuple is stored as it would be on its own.
        @plate for i in 1:3
            t = (w[i] > 0.5, F[i, 1], x[i])
            named = (; high=w[i] > 0.5, keep=F[i, 1])
            pair = br_pair(F, w[i], i)
            t1[i] = t[1]
            t2[i] = named.high
            t3[i] = pair[1]
            e1[i] = t[2]
            e2[i] = named.keep
            e3[i] = pair[2]
            both[i] = (w[i] > 0.5, F[i, 1])
        end
        @plate for i in 1:3
            t4[i] = both[i][1]
            e4[i] = both[i][2]
        end
        v ~ normal(b * (dot_product(t1, x) + 10.0 * dot_product(t2, x) + 100.0 * dot_product(t3, x) + 1000.0 * dot_product(t4, x) +
            x[e1[at] + 1] + 10.0 * x[e2[at] + 1] + 100.0 * x[e3[at] + 1] + 1000.0 * x[e4[at] + 1]), 1.0)
        u ~ normal(b * (dot_product(r1, x) + 10.0 * dot_product(r2, x) + 100.0 * dot_product(r3, x) +
            1000.0 * dot_product(r4, x) + 10000.0 * dot_product(r5, x)), 1.0)
        y ~ normal(b * (br_third(level, 0.25) + 10.0 * br_only(level, 0.25) + 100.0 * sum(x[br_masks(F)])), 1.0)
        z ~ normal(b * (x[k1[at] + 1] + 10.0 * x[k2[at] + 1] + 100.0 * x[k3[at] + 1] + 1000.0 * x[k4[at] + 1] +
            10000.0 * x[k5[at] + 1] + 100000.0 * x[k6[at] + 1]), 1.0)
    end
    x, w, y, z, u, v, b = [1.5, 0.75, -0.5], [0.4, 0.95, 0.6], 0.7, -0.4, 0.2, 0.9, 0.6
    base = stan_model(m(; x, w, y, z, u, v, level=60, at=1, F=trues(3, 2)))
    for (level, F) in ((60, trues(3, 2)), (20, [true false; false true; true true]), (120, [true true; false true; true false])), at in 1:3
        first_mean = br_third(level, 0.25) + 10.0 * br_only(level, 0.25) + 100.0 * sum(x[br_masks(F)])
        second_mean = sum(10.0^(p - 1) * x[f(w[at]) + 1] for (p, f) in enumerate(flags))
        third_mean = sum(x[i] * (br_real(w[i], i) + 10.0 * br_real_entry(F, w[i], i) + 100.0 * br_real_product(w[i]) +
            1000.0 * br_real_count(w[i]) + 10000.0 * br_real_inline(w[i], i)) for i in 1:3)
        fourth_mean = 1111.0 * (sum(x .* (w .> 0.5)) + x[F[at, 1] + 1])
        @test BridgeStan.log_density(stan_instantiate(base(; level, at, F)).model, [b]; propto=false) ≈
            -0.5 * (b^2 + (y - b * first_mean)^2 + (z - b * second_mean)^2 + (u - b * third_mean)^2 +
                (v - b * fourth_mean)^2 + 5log(2pi))
    end
    for either in ((@slic begin b ~ std_normal(); y ~ normal(b * sum(x[br_either(F)]), 1.0) end),
            (@slic begin b ~ std_normal(); y ~ normal(b * sum(x[br_either_only(F)]), 1.0) end))
        @test_throws "It holds Booleans or integers, depending on a branch" stan_code(either(; x, y, F=trues(3, 2)))
    end
end

@testitem "slic: a plate stores a comparison as a real and an entry of Boolean data as a mask" tags=[:slic, :plate, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    m = @slic begin
        b ~ std_normal()
        @plate for i in 1:3
            high[i] = w[i] > 0.5
            keep[i] = flags[i, 1]
            flag = flags[i, 1] * flags[i, 2]
            both[i] = flag
        end
        @plate for i in 1:3, j in 1:2
            copy[i, j] = flags[i, j]
        end
        @plate for i in 1:3
            other[i] = i == 1 ? flags[i, 1] : flags[i, 2]
        end
        @scan begin
            count[1] = flags[1, 1]
            for t in 2:3
                count[t] = 1 + flags[t, 1]
            end
        end
        y ~ normal(b * (X * high), 1.0)
        z ~ normal(b * (sum(x[keep]) + 10.0 * sum(x[both]) + 100.0 * sum(x[copy[:, 2]]) + 1000.0 * sum(x[count]) +
            dot_product(x, high) + 10000.0 * x[other[2] + 1]), 1.0)
    end
    x, X, w = [1.5, 0.75, -0.5], [1.0 2.0 0.5; 0.5 -1.5 1.0; 3.0 0.25 2.0], [0.4, 0.9, 1.0]
    y, z, b = [0.3, 0.2, -0.6], 0.7, 0.6
    base = stan_model(m(; x, X, w, y, z, flags=trues(3, 2)))
    for F in (trues(3, 2), [true false; false true; true true])
        high = w .> 0.5
        means = [X * high; sum(x[F[:, 1]]) + 10.0 * sum(x[F[:, 1] .* F[:, 2]]) + 100.0 * sum(x[F[:, 2]]) +
            1000.0 * sum(x[[1; 1 .+ F[2:3, 1]]]) + sum(x .* high) + 10000.0 * x[F[2, 2] + 1]]
        @test BridgeStan.log_density(stan_instantiate(base(; flags=F)).model, [b]; propto=false) ≈
            -0.5 * (b^2 + sum(abs2, [y; z] - b * means) + 5log(2pi))
    end
end

@testitem "slic: a list of Boolean vectors can be observed" tags=[:slic, :ragged, :regression, :bridgestan] begin
    using StanBlocks
    import BridgeStan

    density(keep) = BridgeStan.log_density(stan_instantiate(stan_model(@slic (; keep) begin
        a ~ std_normal()
        keep ~ bernoulli_logit(a)
    end)).model, [0.6]; propto=false)
    @test density([[true, false], [true]]) ≈ density([[1, 0], [1]]) ≈ -0.5 * (0.6^2 + log(2pi)) - 2log1p(exp(-0.6)) - log1p(exp(0.6))
end
