"""
A variable of an `@inline` function in a model goes to one Stan block with all its writes.

A statement that reads the variable before a later write could belong to another block. Blocks run
one after the other, so `for i in 1:2; t += s; s += d; end; t += z`, with data `d` and a parameter
`z`, added the last `s` twice, without a message. In `e = 2.0 * s; s = s + z`, `e` came before the
block of `s`, which stanc refuses (todo 1x24wm8).

Stan has no integers in `transformed parameters`, so one that depends on a parameter lives in the
model block, together with all that it reads and all that a loop does `n` times.
"""
@testmodule InlineModelBlocks begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    # Called with data `d`, `u` and a parameter `z`.
    @deffun @juliacompat begin
        @inline im_split(d, z) = begin s = 1.0 * d; t = 0.0; for i in 1:2; t += s; s += d; end; t += z; t end
        @inline im_order(d, z) = begin s = 1.0 * d; t = 0.0; for i in 1:2; s += d; t += s; end; t += z; t end
        @inline im_nested(d, z) = begin s = 1.0 * d; t = 0.0; for i in 1:2; for j in 1:2; t += s; end; s += d; end; t += z; t end
        @inline im_inner_call(d, z) = begin t = 0.0; s = 1.0 * d; for i in 1:2; t += im_split(s, d); s += d; end; t += z; t end
        @inline im_through_local(d, z) = begin s = 1.0 * d; t = 0.0; for i in 1:2; e = 2.0 * s; t += e; s += d; end; t += z; t end
        @inline im_updated_local(u, z) = begin t = 0.0; for e in u; v = 2.0 * e; v += 1.0; t += v; end; t += z; t end
        @inline im_closure(d, z) = begin s = 1.0 * d; g = i -> begin s = s + i; s end; t = 0.0; for i in 1:2; t += g(d); end; t += z; t end
        @inline im_copy(d, z) = begin s = 1.0 * d; e = 2.0 * s; s = s + z; e + s end
        @inline im_copies(d, z) = begin s = 1.0 * d; e = 2.0 * s; f = 3.0 * e; s = s + z; f + s end
        @inline im_held(d, z) = begin s = 1.0 * d; g = i -> begin s = s + i; s end; s + g(z) end
        @inline im_branch(d, z) = begin s = 1.0 * d; t = 0.0; if s > 0.1; t = s; end; s = 3.0 * s; t += z; t + s end
        @inline im_branch_writes(d, z) = begin s = 1.0 * d; t = 0.0; if s > 0.1; t = s; s = 2.0 * s; end; t += z; t + s end
        @inline im_while(d, z) = begin s = 1.0 * d; t = 0.0; while s < 2.0; t += s; s += d; end; t += z; t + s end
        @inline im_range(u, z) = begin n = 2; t = 0.0; for i in 1:n; t += u[i]; end; n = 3; t += z * n; t end
        @inline im_typed(d, z) = begin s::real = 1.0 * d; t::real = 0.0; for i in 1:2; t += s; s += d; end; t += z; t end
        @inline im_index(u, z) = begin n = 0; t = 0.0; for i in 1:3; n += 1; t += u[n]; end; t += z; t + n end
        @inline im_block(d, z) = begin s = 1.0 * d; for i in 1:2; begin q = 2.0 * s; s += q; end; end; s + z end
        @inline im_count_reads(d, z) = begin s = 2.0 * d; n = 0; for i in 1:2; if s > 1.5; n += 1; end; if z > 1.5; n += 1; end; if s > 0.25; s += s; end; end; s + 100.0 * n end
        @inline im_count_once(d, z) = begin s = z; n = 0; if s > 0.5; n += 1; end; s = 3.0 * s; s + n + d end
        @inline im_count_chain(d, z) = begin r = z; s = 2.0 * r; n = 0; if s > 0.5; n += 1; end; s += r; r += 1.0; s + n + r + d end
        @inline im_head(d, z) = begin n = 0; if z > 0.5; n += 1; end; k = 0.0; for i in 1:n; k += d; end; k end
        @inline im_head_two(d, z) = begin n = 0; if z > 0.5; n += 1; end; k = 0.0; t = 0.0; for i in 1:n; t += z; k += d; end; t + k end
        @inline im_head_changes(d, z) = begin n = 0; if z > 0.5; n += 1; end; n += 2; t = 0.0; for i in 1:n; t += d; end; n += 1; t + n end
        @inline im_head_nested(d, z) = begin n = 1; if z > 0.5; n += 1; end; k = 0.0; for i in 1:n; for j in 1:i; k += d; end; end; k end
    end
    # The entries of an array have no plain Julia version, since `a` is declared for Stan only.
    @deffun @inline im_entries(u, z) = begin a::vector[2, 3]; a[1] = u; a[2] = 2.0 * u; t = 0.0; for i in 1:2; t += a[1][1]; a[1] = a[2]; end; t += z; t end
    const INNER = @slic begin return im_split(f, q) end
    const D, U, Z = 0.5, [2.0, 2.0, 3.0], 1.0
    const CASES = (;
        split = 2.5, order = 3.5, nested = 4.0, inner_call = 6.5, through_local = 4.0, updated_local = 18.0, closure = 3.5, copy = 2.5,
        copies = 4.5, held = 2.0, branch = 3.0, branch_writes = 2.5, var"while" = 6.0, range = 7.0, typed = 2.5, index = 11.0, block = 5.5,
        count_reads = 104.0, count_once = 4.5, count_chain = 6.5, head = 0.5, head_two = 1.5, head_changes = 5.5, head_nested = 1.5)
    takes_u(name) = name in (:updated_local, :range, :index)
    call(name) = :($(Symbol(:im_, name))($(takes_u(name) ? :u : :d), m))
    model_of(calls) = begin
        values = [:($(Symbol(:v_, i)) = $call) for (i, call) in enumerate(calls)]
        total = foldl((a, i) -> :($a + $(Symbol(:v_, i))), 2:length(calls); init=:v_1)
        Core.eval(@__MODULE__, :(@slic (; d = $D, u = $U, y = 0.2) begin
            m ~ normal(0.0, 1.0); $(values...); y ~ normal($total, 1.0) end))
    end
    # Every value at `m = 1`, and the density there without its constants.
    values_of(calls) = begin
        p = Base.invokelatest(() -> instantiate(stan_model(model_of(calls))))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, [Z]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(calls)], BridgeStan.log_density(p.model, [Z]; propto=true)
    end
end

@testitem "slic: a variable of an @inline function in a model is read before its later writes" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelBlocks] begin
    I = InlineModelBlocks
    calls = Any[I.call(name) for name in keys(I.CASES)]
    found, density = I.values_of([calls; :(im_entries(u, m))])
    @testset "$name" for (name, want, stan) in zip(keys(I.CASES), values(I.CASES), found)
        @test getproperty(I, Symbol(:im_, name))(I.takes_u(name) ? copy(I.U) : I.D, I.Z) ≈ want
        @test stan ≈ want
    end
    @test last(found) ≈ 7.0
    @test density ≈ -0.5 - 0.5 * (0.2 - sum(found))^2
end

@testitem "slic: an @inline function in a submodel reads its variables before their later writes" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelBlocks] begin
    using StanBlocks
    import StanBlocks.stan: instantiate, stan_model
    import BridgeStan
    I = InlineModelBlocks
    model = Core.eval(I, :(@slic (; d = $(I.D), y = 0.2) begin m ~ normal(0.0, 1.0); v ~ INNER(; f = d, q = m); y ~ normal(v, 1.0) end))
    p = Base.invokelatest(() -> instantiate(stan_model(model)))
    @test BridgeStan.log_density(p.model, [I.Z]; propto=true) ≈ -0.5 - 0.5 * (0.2 - 2.5)^2
end

@testitem "slic: a count from data alone stays an integer of transformed data" tags=[:slic, :deffun, :stanc] setup=[StanBlocksTestSetup] begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    using .StanBlocksTestSetup: stanc_compiles
    @deffun @inline im_count(u) = begin n = 0; for e in u; if e > 2.0; n += 1; end; end; n end
    model = @slic (; u = [2.0, 2.0, 3.0], y = 0.2) begin
        n = im_count(u)
        b::vector[n] ~ normal(0.0, 1.0)
        y ~ normal(sum(b), 1.0)
    end
    @test stanc_compiles(model)
    @test occursin("int n = ", split(split(string(stan_code(model)), "transformed data {")[2], "parameters {")[1])
end
