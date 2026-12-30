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
        @inline im_branch_unread(d, z) = begin t = 0.0; if z > 0.1; r = 2.0 * z; q = r; t = d; else; n = 0; end; t + z end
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
    @deffun @inline im_array(w, d, z) = begin w[1] = d; e = w[1] * z; w[1] = w[1] + d; e end
    const INNER = @slic begin return im_split(f, q) end
    const INNER_ARRAY = @slic begin w::vector[1]; e = im_array(w, f, q); return e end
    const D, U, Z = 0.5, [2.0, 2.0, 3.0], 1.0
    const CASES = (;
        split = 2.5, order = 3.5, nested = 4.0, inner_call = 6.5, through_local = 4.0, updated_local = 18.0, closure = 3.5, copy = 2.5,
        copies = 4.5, held = 2.0, branch = 3.0, branch_writes = 2.5, branch_unread = 1.5, var"while" = 6.0, range = 7.0, typed = 2.5, index = 11.0, block = 5.5,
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
    @testset "$inner" for (inner, value) in ((:INNER, 2.5), (:INNER_ARRAY, 0.5))
        model = Core.eval(I, :(@slic (; d = $(I.D), y = 0.2) begin m ~ normal(0.0, 1.0); v ~ $inner(; f = d, q = m); y ~ normal(v, 1.0) end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        @test BridgeStan.log_density(p.model, [I.Z]; propto=true) ≈ -0.5 - 0.5 * (0.2 - value)^2
    end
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

"""
An array of the model gets its block from everything that fills it, also from later statements of
the model. So each block is known only once the whole model is traced, and a statement that an
earlier part of the model read in another block is traced again (todo 02gfp2x).
"""
@testmodule InlineModelArrays begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model, stan_code, maybecv
    import BridgeStan
    # `d` is data and `z` a parameter.
    @deffun begin
        @inline ia_set!(v, x) = begin v[1] = x; v end
        @inline ia_start!(w, d) = begin w[1] = d; w[2] = 2.0 * d; w end
        @inline ia_fill!(v, d) = begin s = 1.0 * d; v[2] = s; s += d; v[1] = s; v end
        @inline ia_loop!(v, d) = begin s = 1.0 * d; for i in 1:2; v[i] = s; s += d; end; v end
        @inline ia_read!(w, d, z) = begin e = w[1] * z; w[1] = w[1] + d; e end
        @inline ia_read_loop!(w, d, z) = begin t = 0.0; for i in 1:2; t += w[1] * z; w[1] = w[1] + d; end; t end
        @inline ia_sum!(w, z) = begin e = sum(w); w[1] = z; e + w[1] end
        @inline ia_branch!(w, z) = begin e = sum(w); if z > 0.5; w[1] = 7.0; end; e + 10.0 * sum(w) end
        @inline ia_two!(w, v, z) = begin s = 1.0 * z; v[1] = s; s = s + z; w[1] = s; w end
        @inline ia_two_loop!(w, v, d, z) = begin s = 1.0 * d; for i in 1:2; v[i] = s; s += z; w[i] = s; end; w end
        # Each round overwrites an entry that has a value.
        @inline ia_refill!(w, d, z) = begin t = 0.0; for i in 1:2; w[i] = 5.0 * d * i; t += sum(w) * z; end; t end
        @inline ia_counter!(w, d, z) = begin t = 0.0; n = 0; for i in 1:2; n += 1; w[n] = 5.0 * d * i; t += w[n] * z; end; t end
        ia_apply(f, x::real)::real = begin f(x) end
        # A count that a loop changes lives in Stan's model block, after the change of `w`.
        @inline ia_counted(w, d) = begin n = 2; for i in 1:2; n = 1; end; 2.0 * d + w[n] end
        @inline ia_caught_count(w, z) = begin n = 2; for i in 1:2; n = 1; end; ia_apply(x -> x * w[n], z) end
        @inline ia_kept!(w, v, d, z) = begin t = 1.5; if z > 0.25; t += sum(v) * z; w[1] = 3.0 * w[2]; end; v[2] = 1.5; s = d + w[1]; s + t end
        @inline ia_caught(d, z) = begin s = 1.0 * d; r = ia_apply(x -> x * s, z); s = s + d; r + s end
        @inline ia_ints!(n, k) = begin n[1] = k; n[2] = k + 1; n end
        @inline ia_next!(n, x) = begin e = n[1] * x; n[1] = n[1] + 1; e end
        @inline ia_late(d, z) = begin w::vector[2]; ia_start!(w, d); ia_read!(w, d, z) end
        @inline ia_size(d, z) = begin w::vector[2]; ia_start!(w, d); t = rep_vector(z, length(w)); w[1] = 0.0; dot_product(t, w) end
        @inline ia_held!(v, h, z) = begin s = 1.0 * z; v[1] = s * h; s = s + z; s end
        # Nothing in these names says that they write: one after the other, one that is defined later,
        # one with a name of Julia's Base, one that writes a range, and one that writes in an `if`.
        @inline ia_put(w, x) = begin w[1] = x; w end
        @inline ia_hand_on(w, x) = ia_put(w, x)
        @inline ia_early(w, x) = ia_later(w, x)
        @inline ia_later(w, x) = begin w[1] = x; w end
        @inline reset(w, x) = begin w[1] = x; w end
        @inline ia_reset(w, x) = reset(w, x)
        @inline ia_put_all(w, x) = begin w[1:2] = rep_vector(x, 2); w end
        @inline ia_put_if(w, x) = begin if x > 0.0; w[1] = x; end; w end
        @inline ia_call(f, x) = f(x)
        @inline ia_put_at(w, i, x) = begin w[i] = x; w end
        @inline ia_count(k, i) = begin k[1] = i; k end
        @inline ia_level(x) = begin n = 1; if x > 0.5; n += 1; end; n end
    end
    @deffun @juliacompat begin
        ia_check(x::real)::void = begin if x > 5.0; reject("too large"); end; end
        ia_check_vector(v::vector[n])::void = begin if v[1] > 5.0; reject("too large"); end; end
        ia_rounds(x::real)::int = begin if x < 0.0; return 0; end; if x > 1.0; return 6; end; return 2 end
        @inline ia_check_range(n, x) = begin for j in 1:ia_rounds(x); ia_check(1.0 * j); end; 2.0 * x end
        @inline ia_check_empty(x) = begin for j in 1:ia_rounds(x); ia_check(9.0); end; x end
        @inline ia_check_partial(n, x) = begin s = 0.0; for j in 1:n; s += x; if j > 1; ia_check(s); end; end; 2.0 * x end
        @inline ia_check_first(n, x) = begin k = 1; if n > 1; ia_check(x * k); end; k = 7; (2.0 * k * x) / 7.0 end
        @inline ia_fill_check!(w, n, x) = begin if n > 1; w[1] = 3.0; ia_check(x); end; w end
        @inline ia_check_old(w, n) = begin if n > 1; ia_check_vector(w); end; w end
        @inline ia_checked_size(n, x) = begin k = 1; if n > 1; ia_check(x); k = 2; end; k end
        @inline ia_checked_sum(n, x) = begin s = 0; for j in 1:n; s += j; if s > 1; ia_check(x + s); end; end; s end
    end
    @deffun begin
        # Such a call in a branch or a loop, also beside a local that nothing else reads.
        @inline ia_check_if(n, x) = begin if n > 1; ia_check(x); end; 2.0 * x end
        @inline ia_check_elseif(n, x) = begin if n > 5; ia_check(1.0); elseif n > 1; ia_check(x); else; ia_check(2.0); end; 2.0 * x end
        @inline ia_check_fresh(n, x) = begin if n > 1; t = 3.0 * x; ia_check(t); end; 2.0 * x end
        @inline ia_check_before(n, x) = begin t = 3.0 * x; if n > 1; t = t + 1.0; ia_check(t); end; 2.0 * x end
        @inline ia_check_written(n, x) = begin s = 1.0; if n > 1; ia_check(x); s = 2.0; end; s * x end
        @inline ia_check_for(n, x) = begin for j in 1:n; ia_check(x * j); end; 2.0 * x end
        @inline ia_check_for_if(n, x) = begin for j in 1:n; if j > 1; ia_check(x * j); end; end; 2.0 * x end
        @inline ia_check_if_for(n, x) = begin if n > 1; for j in 1:n; ia_check(x * j); end; end; 2.0 * x end
        @inline ia_check_while(n, x) = begin j = 1; while j < n; ia_check(x); j += 1; end; 2.0 * x end
        @inline ia_check_sum(n, x) = begin s = 0.0; for j in 1:n; s += x; ia_check(s); end; 2.0 * x end
        # Only the condition reads `x`, or `reject` stands there itself.
        @inline ia_check_condition(n, x) = begin k = 0; if x > 5.0; k = 1; ia_check(9.0); end; 2.0 * x end
        @inline ia_check_else(n, x) = begin if x < 5.0; s = 1.0; else; ia_check(9.0); end; 2.0 * x end
        @inline ia_check_nested(n, x) = begin if n > 1; if x > 5.0; reject("too large"); end; end; 2.0 * x end
        @inline ia_check_reject(n, x) = begin t = 3.0 * x; if t > 5.0; t = t + 1.0; reject("too large: ", t); end; 2.0 * x end
        @inline ia_check_assert(n, x) = begin s = 0.0; j = 1; while j <= n; s += x; @stan_assert s < 5.0 "too large"; j += 1; end; 2.0 * x end
        # The check is in the setup of the elseif condition. Only the check reads x.
        @inline ia_checked_count(n, x) = begin if x > 5.0; reject("too large"); end; n end
        @inline ia_check_setup(n, x) = begin
            t = 0.0
            if n > 5
                t = 1.0
            elseif ia_checked_count(n, x) > 1
                t = 2.0
            end
            2.0 * x
        end
        # The size of a part goes with `n`, and each round overwrites an entry of the round before.
        @inline ia_part_size(d, z) = begin w::vector[2]; ia_start!(w, d); n = 1; e = length(w[1:n]) * z; n = 2; e + n end
        @inline ia_overwrite(d, z) = begin v::vector[3]; t = 0.0; for i in 1:2; v[i] = d; v[i + 1] = 10.0 * d; t += v[i + 1] * z; end; t end
        @inline ia_declared(z) = begin n = 2; v::vector[n]; v[1] = z; v[2] = z; n = 3; length(v) * v[1] + n end
        # A count that changes after its first value.
        @inline ia_more(k, x) = begin n = k; if x < 2.0; n += 1; end; n end
        @inline ia_from_two(x) = begin n = 2; for i in 1:2; if x > 1.0 * i; n -= 1; end; end; n end
        ia_more_fun(k::int, x::real)::int = begin n = k; if x < 2.0; n += 1; end; return n end
        @inline ia_indices(u, k, z) = begin idx::int[k]; for j in 1:k; idx[j] = k + 1 - j; end; z * u[idx] end
        @inline ia_outdated(u, z) = begin n = 2; v = u[1:n]; n += 1; b = 2.0 * v; sum(b) * z + n end
        @inline ia_outdated_loop(u, z) = begin n = 1; v = u[1:n]; t = 0.0; for r in 1:2; b = 2.0 * v; t += sum(b) * z; n += 1; end; t end
        @inline ia_sized(z) = begin n = 1; t = n * z; n = 3; w = rep_vector(t, n); sum(w[1:n]) end
    end
    # The statements about the arrays `v` and `w`, what a likelihood reads, and the values at `d = 0.5` and `m = 1`.
    const CASES = (;
        fill = (:(ia_set!(v, d); ia_fill!(v, d); ia_set!(v, m)), :(sum(v)), (; v=[1.0, 0.5])),
        loop = (:(ia_loop!(v, d); ia_set!(v, m)), :(sum(v)), (; v=[1.0, 1.0])),
        read = (:(ia_start!(w, d); a = ia_read!(w, d, m)), :a, (; a=[0.5], w=[1.0, 1.0])),
        read_loop = (:(ia_start!(w, d); a = ia_read_loop!(w, d, m)), :a, (; a=[1.5], w=[1.5, 1.0])),
        sum = (:(ia_start!(w, d); a = ia_sum!(w, m)), :a, (; a=[2.5], w=[1.0, 1.0])),
        branch = (:(ia_start!(w, d); a = ia_branch!(w, m)), :a, (; a=[81.5], w=[7.0, 1.0])),
        # No likelihood reads `v`.
        two = (:(ia_start!(v, d); ia_start!(w, d); ia_two!(w, v, m)), :(w[1]), (; v=[1.0, 1.0], w=[2.0, 1.0])),
        two_loop = (:(ia_two_loop!(w, v, d, m)), :(sum(w)), (; v=[0.5, 1.5], w=[1.5, 2.5])),
        two_unread = (:(ia_two_loop!(w, v, d, m)), :m, (; v=[0.5, 1.5], w=[1.5, 2.5])),
        refill = (:(ia_start!(w, d); a = ia_refill!(w, d, m)), :a, (; a=[11.0], w=[2.5, 5.0])),
        counter = (:(a = ia_counter!(w, d, m)), :a, (; a=[7.5], w=[2.5, 5.0])),
        counter_again = (:(ia_start!(w, d); a = ia_counter!(w, d, m)), :(a + w[1]), (; a=[7.5], w=[2.5, 5.0])),
        caught = (:(a = ia_caught(d, m)), :a, (; a=[1.5])),
        caught_entry = (:(ia_start!(w, d); a = ia_apply(x -> x * w[1], m); ia_set!(w, 9.0 * d)), :a, (; a=[0.5], w=[4.5, 1.0])),
        counted = (:(ia_start!(w, d); a = ia_counted(w, d); ia_set!(w, 3.0 * m)), :a, (; a=[1.5], w=[3.0, 1.0])),
        caught_count = (:(ia_start!(w, d); a = ia_caught_count(w, m); ia_set!(w, 3.0 * d)), :a, (; a=[0.5], w=[1.5, 1.0])),
        # Only `v` is observed, and `a` needs its values before and after the change.
        kept = (:(ia_start!(v, d); ia_start!(w, d); a = ia_kept!(w, v, d, m)), :(sum(v)), (; a=[6.5], v=[0.5, 1.5], w=[3.0, 1.0])),
        late = (:(a = ia_late(d, m)), :a, (; a=[0.5])),
        size = (:(a = ia_size(d, m)), :a, (; a=[1.0])),
        part_size = (:(a = ia_part_size(d, m)), :a, (; a=[3.0])),
        overwrite = (:(a = ia_overwrite(d, m)), :a, (; a=[10.0])),
    )
    CELL = @slic begin ia_put(w, x); return 1.0 * x end
    WRITER = @slic begin ia_set!(w, x); return sum(w) + v end
    # Each round makes `w[1]` equal to `u[i]`, and most read it after that.
    const LOOPS = (;
        direct = :(@plate for i in 1:3; ia_put(w, u[i]); h[i] = w[1] * m; end),
        handed_on = :(@plate for i in 1:3; ia_hand_on(w, u[i]); h[i] = w[1] * m; end),
        defined_later = :(@plate for i in 1:3; ia_early(w, u[i]); h[i] = w[1] * m; end),
        base_name = :(@plate for i in 1:3; ia_reset(w, u[i]); h[i] = w[1] * m; end),
        range = :(@plate for i in 1:3; ia_put_all(w, u[i]); h[i] = w[1] * m; end),
        branch = :(@plate for i in 1:3; ia_put_if(w, u[i]); h[i] = w[1] * m; end),
        closure = :(g = x -> ia_put(w, x); @plate for i in 1:3; v[i] = g(u[i])[1]; h[i] = w[1] * m; end),
        function_argument = :(@plate for i in 1:3; v[i] = ia_call(r -> ia_put(w, r)[1], u[i]); h[i] = w[1] * m; end),
        submodel = :(@plate for i in 1:3; a ~ CELL(; w = w, x = u[i]); h[i] = w[1] * m; end),
        do_block = :(h ~ plate(u) do e; ia_put(w, e); w[1] * m end),
        # These read `w[1]` before the round changes it, one of them through two values of the cell.
        before = :(@plate for i in 1:3; e = w[1] * m; ia_put(w, u[i]); h[i] = e; end),
        before_twice = :(@plate for i in 1:3; e = w[1] * 1.0; r = 2.0 * e; ia_put(w, u[i]); h[i] = 0.5 * r * m; end),
        # `r` is an integer that a parameter decides, so `h` is computed in Stan's model block.
        model_block = :(@plate for i in 1:3; e = w[1] * m; ia_put(w, u[i]); r = ia_level(m * u[i]); h[i] = e * r; end),
        # With the last `w`, this stops.
        call = :(@plate for i in 1:3; e = w[1] * m; ia_put(w, u[i]); ia_check(e); h[i] = m; end),
        part_size = :(k::int[1]; ia_count(k, 1); @plate for i in 1:3; ia_count(k, i); h[i] = length(u[1:k[1]]) * m; end),
        overwritten = :(v::vector[4]; @plate for i in 1:3; ia_put_at(v, i, u[i]); ia_put_at(v, i + 1, 10.0 * u[i]); h[i] = v[i + 1] * m; end),
        scan = :(@scan begin h[1] = u[1] * m; for t in 2:3; ia_hand_on(w, u[t]); h[t] = 0.0 * h[t-1] + w[1] * m; end end),
    )
    renamed(x, i) = x
    renamed(x::Symbol, i) = x in (:v, :w, :a) ? Symbol(x, :_, i) : x
    renamed(x::Expr, i) = Expr(x.head, (renamed(a, i) for a in x.args)...)
    uses(x, name) = x === name || x isa Expr && any(a -> uses(a, name), x.args)
    statements(i, (steps, _, _)) = [(:($(renamed(n, i))::vector[2]) for n in (:v, :w) if uses(steps, n))...; (Meta.isexpr(steps, :block) ? renamed(steps, i).args : [renamed(steps, i)])]
    # All cases in one model, each with its own observation.
    draws() = begin
        body = Any[]
        for (i, case) in enumerate(values(CASES))
            append!(body, statements(i, case))
            push!(body, :($(Symbol(:y, i)) ~ normal($(renamed(case[2], i)), 1.0)))
        end
        ys = [Expr(:kw, Symbol(:y, i), 0.2) for i in eachindex(values(CASES))]
        p = Base.invokelatest(() -> instantiate(stan_model(Core.eval(@__MODULE__, :(@slic (; d = 0.5, $(ys...)) begin m ~ normal(0.0, 1.0); $(body...) end)))))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, [1.0]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        value(i, n) = draw[[startswith(name, "$(n)_$i.") || name == "$(n)_$i" for name in names]]
        value, BridgeStan.log_density(p.model, [1.0]; propto=true)
    end
    model(data, body...) = Core.eval(@__MODULE__, :(@slic (; $data...) begin m ~ normal(0.0, 1.0); $(body...) end))
    code(data, body...) = string(Base.invokelatest(stan_code, model(data, body...)))
    # At `m = 1`.
    density(data, body...) = Base.invokelatest(() -> BridgeStan.log_density(instantiate(stan_model(model(data, body...))).model, [1.0]; propto=true))
end

@testitem "slic: an array of the model is read before its later writes" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    value, density = A.draws()
    @testset "$name $n" for (i, (name, (_, _, want))) in enumerate(pairs(A.CASES)), (n, values) in pairs(want)
        found = value(i, n)
        # Stan code gives no values of transformed data.
        @test isempty(found) || found ≈ values
    end
    read = (; fill = 1.5, loop = 2.0, read = 0.5, read_loop = 1.5, sum = 2.5, branch = 81.5, two = 2.0, two_loop = 4.0, two_unread = 1.0,
        refill = 11.0, counter = 7.5, counter_again = 10.0, caught = 1.5, caught_entry = 0.5, counted = 1.5, caught_count = 0.5, kept = 2.0, late = 0.5, size = 1.0, part_size = 3.0, overwrite = 10.0)
    @test density ≈ -0.5 - 0.5 * sum(v -> (0.2 - v)^2, values(read))
end

@testitem "slic: a loop and a variable with a declared type read an array before its later writes" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    import StanBlocks.stan: instantiate, stan_model
    import BridgeStan
    A = InlineModelArrays
    # It has a variable `w` of its own, which nothing changes.
    Core.eval(A, :(SAME_NAME = @slic begin w = 1.0 * f; return w[1] * q end))
    model = Core.eval(A, :(@slic (; d = 0.5, u = [2.0, 2.0, 3.0], x = [1.0, 2.0], j = 1, y = [0.1, 0.3, 0.2], yh = [0.1, 0.3, 0.2], ys = [0.2, 0.2]) begin
        m ~ normal(0.0, 1.0)
        w::vector[2] = d * x; a = w[1] * m; ia_set!(w, 9.0 * d)
        s ~ SAME_NAME(; f = u, q = m)
        # The size `k` is read before `n` changes.
        n::int[2]; ia_ints!(n, j); k::int = n[1] * 2; r = ia_next!(n, 2.0)
        b::vector[k] = rep_vector(m, k)
        # Each round changes `v` and `t`, so nothing that reads them moves out of the loop.
        v::vector[2]; ia_start!(v, d); @plate for i in 1:3; ia_set!(v, u[i]); h[i] = v[1] * m; end
        yh ~ normal(h, 1.0)
        t::vector[2]; ia_start!(t, d); @plate for i in 1:3; e[i] = ia_read!(t, d, m); y[i] ~ normal(e[i], 1.0); end
        ys[1] ~ normal(a + w[1] + s, 1.0)
        ys[2] ~ normal(sum(b) + r + n[1], 1.0)
    end))
    p = Base.invokelatest(() -> instantiate(stan_model(model)))
    apart(y, means) = -0.5 * sum(abs2, y .- means)
    y = [0.1, 0.3, 0.2]
    # At `m = 1`: a = 0.5, w[1] = 4.5, s = 2; b = [1, 1], r = 2, n[1] = 2.
    @test BridgeStan.log_density(p.model, [1.0]; propto=true) ≈
        -0.5 + apart(y, [2.0, 2.0, 3.0]) + apart(y, [0.5, 1.0, 1.5]) + apart([0.2, 0.2], [7.0, 6.0])
end

@testitem "slic: a value that a loop changes stays in the loop" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    import StanBlocks.stan: instantiate, stan_model
    import BridgeStan
    A = InlineModelArrays
    named(x, i) = x
    named(x::Symbol, i) = x in (:w, :v, :h, :g, :a, :e, :r, :k) ? Symbol(x, :_, i) : x
    named(x::Expr, i) = x.head === :kw ? Expr(:kw, x.args[1], named(x.args[2], i)) : Expr(x.head, (named(a, i) for a in x.args)...)
    body = Any[:(m ~ normal(0.0, 1.0))]
    for (i, loop) in enumerate(A.LOOPS)
        steps = [:(w::vector[2]); :(ia_start!(w, d)); Meta.isexpr(loop, :block) ? loop.args : [loop]; :($(Symbol(:y, i)) ~ normal(h, 1.0))]
        append!(body, (named(s, i) for s in steps))
    end
    data = [Expr(:kw, Symbol(:y, i), [0.1, 0.3, 0.2]) for i in eachindex(values(A.LOOPS))]
    p = Base.invokelatest(() -> instantiate(stan_model(Core.eval(A, :(@slic (; d = 0.5, u = [2.0, 2.0, 3.0], $(data...)) begin $(body...) end)))))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    draw = BridgeStan.param_constrain(p.model, [2.0]; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
    values_at_2 = (; before = [1.0, 4.0, 4.0], before_twice = [1.0, 4.0, 4.0], model_block = [2.0, 8.0, 8.0], call = [2.0, 2.0, 2.0],
        part_size = [2.0, 4.0, 6.0], overwritten = [40.0, 40.0, 60.0])
    want(name) = get(values_at_2, name, [4.0, 4.0, 6.0])
    @testset "$name" for (i, name) in enumerate(keys(A.LOOPS))
        @test draw[startswith.(names, "h_$i.")] ≈ want(name)
    end
    @test BridgeStan.log_density(p.model, [2.0]; propto=true) ≈ -2.0 - 0.5 * sum(name -> sum(abs2, [0.1, 0.3, 0.2] .- want(name)), keys(A.LOOPS))
    # What no round changes is still computed once, before the loop.
    in_loop = quote
        @plate for i in 1:3; ia_put(w, u[i]); h[i] = w[1] * m + exp(m); end
    end
    code = A.code((; d = 0.5, u = [2.0, 2.0, 3.0], y = [0.1, 0.3, 0.2]), :(w::vector[2]), :(ia_start!(w, d)), in_loop, :(y ~ normal(h, 1.0)))
    before, loop = split(code, "for(i in 1:3)"; limit=2)
    @test occursin("exp(m)", before) && !occursin("exp(m)", loop)
end

@testitem "slic: a value that changes before Stan code can read it is refused" tags=[:slic, :deffun, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    # The likelihood of `y` stays in the model, or the model is refused.
    @test_throws "Stan code can't compute `s` both for a held-out value and for the rest of the model" A.code(
        (; h = A.maybecv(:h, 0.5), y = 0.2), :(v::vector[1]), :(a = ia_held!(v, h, m)), :(y ~ normal(a, 1.0)))
    @test occursin("y ~ normal(", A.code((; h = 0.5, y = 0.2), :(v::vector[1]), :(a = ia_held!(v, h, m)), :(y ~ normal(a, 1.0))))
    # A likelihood comes after all changes of `w`.
    @test_throws "`w` changes after `y ~ …` has read it" A.code(
        (; d = 0.5, y = 0.2), :(w::vector[2]), :(ia_start!(w, d)), :(y ~ normal(sum(w), 1.0)), :(ia_set!(w, m)))
    @test_throws "`w` changes after `y ~ …` has read it" A.code(
        (; d = 0.5, y = 0.2), :(w::vector[2]), :(ia_start!(w, d)), :(y ~ normal(sum(w[1:2]), 1.0)), :(ia_set!(w, m)))
    in_loop = quote
        @plate for i in 1:3; y[i] ~ normal(ia_read!(w, d, m), 1.0); end
    end
    @test_throws "Store what it reads in an array of the model first" A.code((; d = 0.5, y = [0.1, 0.3, 0.2]), :(w::vector[2]), :(ia_start!(w, d)), in_loop)
    through_cell = quote
        @plate for i in 1:3; e = w[1] * m; ia_put(w, u[i]); y[i] ~ normal(e, 1.0); end
    end
    @test_throws "Store what it reads in an array of the model first" A.code(
        (; d = 0.5, u = [2.0, 2.0, 3.0], y = [0.1, 0.3, 0.2]), :(w::vector[2]), :(ia_start!(w, d)), through_cell)
    # Another entry is no change of what it read.
    @test occursin("y ~ normal(", A.code((; d = 0.5, y = 0.2), :(w::vector[2]), :(ia_start!(w, d)), :(y ~ normal(w[2], 1.0)), :(ia_set!(w, m))))
    # The number of observations of a round.
    in_head = quote
        @plate for i in 1:2; @plate for j in 1:ia_level(1.0 * k[1]); y[i, j] ~ normal(m, 1.0); end; ia_count(k, 0); end
    end
    @test_throws "`k` changes after `y[i, j] ~ …` has read it" A.code((; y = [0.1 0.2; 0.3 0.4]), :(k::int[1]), :(ia_count(k, 1)), in_head)
    # Stan code declares an array once, with the size that it has then.
    @test_throws "`n` is in the size of `v` and changes after that" A.code((; y = 0.2), :(a = ia_declared(m)), :(y ~ normal(a, 1.0)))
    @test_throws "`k` is in the size of `v` and changes after that" A.code((; y = 0.2),
        :(k::int[1]), :(ia_count(k, 2)), :(v::vector[k[1]]), :(ia_count(k, 3)), :(ia_put(v, m)), :(y ~ normal(v[1], 1.0)))
    cell_size = quote
        @plate for i in 1:3; ia_count(k, i); q = rep_vector(1.0, k[1]); h[i] = length(q) * m; end
    end
    @test_throws "The loop changes `k`, and the size of" A.code((; y = 0.2), :(k::int[1]), :(ia_count(k, 1)), cell_size, :(y ~ normal(sum(h), 1.0)))
    @test_throws "`n` is in the size of `w`" A.code((; y = 0.2), :(a = ia_sized(m)), :(y ~ normal(a, 1.0)))
    counted = :(@plate for i in 1:k[1]; b[i] ~ normal(0.0, 1.0); end)
    @test_throws "after the head of a loop has read it" A.code((; y = 0.2), :(k::int[1]), :(ia_count(k, 3)), counted, :(ia_count(k, 2)), :(y ~ normal(m, 1.0)))
    # `b` gets its size from `v`, which got it from the count before the change.
    @test_throws "`k` changes after `v` got its size from it, and `b` gets its size from `v`" A.code((; u = [2.0, 2.0, 3.0], y = 0.2),
        :(k::int[1]), :(ia_count(k, 3)), :(v = u[1:k[1]]), :(ia_count(k, 2)), :(b = 2.0 * v), :(y ~ normal(sum(b) * m, 1.0)))
    for f in (:ia_outdated, :ia_outdated_loop)
        @test_throws "`n` changes after `v` got its size from it" A.code((; u = [2.0, 2.0, 3.0], y = 0.2), :(a = $f(u, m)), :(y ~ normal(a, 1.0)))
    end
    # The changed count gives a new size to what is computed from it.
    @test occursin("b = ", A.code((; u = [2.0, 2.0, 3.0], y = 0.2),
        :(k::int[1]), :(ia_count(k, 3)), :(v = u[1:k[1]]), :(ia_count(k, 2)), :(b = u[1:k[1]] * sum(v)), :(y ~ normal(sum(b) * m, 1.0))))
end

@testitem "slic: a plate takes the size of a round's array from the last value of its count" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    data = (; u = [0.5, 1.5, 2.5], ns = [2, 2, 2], cf = [1.0, 3.0, 11.0], y = 0.2)
    in_round(count, inner, value) = :(@plate for i in 1:3; n = $count; $inner; h[i] = $value; end)
    filled = :(@plate for j in 1:n; g[j] = u[j] * m; end)
    drawn = :(@plate for j in 1:n; g[j] ~ normal(0.0, 1.0); end)
    observed = :(y ~ normal(dot_product(h, cf), 1.0))
    # With the first value, each round wrote into the entries of the next one.
    for count in (:(ia_more(ns[i], u[i])), :(ia_from_two(u[i]))), (inner, value) in ((filled, :(sum(g) * m)), (filled, :(length(g) * m)), (drawn, :(sum(g))))
        @test_throws "local `n`, which is reassigned in the body and cannot be expressed outside this cell" A.code(data, in_round(count, inner, value), observed)
    end
    density(h) = -0.5 - 0.5 * (0.2 - sum(h .* data.cf))^2
    # The same count from a function without `@inline`, and one that never changes.
    @test A.density(data, in_round(:(ia_more_fun(ns[i], u[i])), filled, :(sum(g) * m)), observed) ≈ density([4.5, 4.5, 2.0])
    @test A.density(data, in_round(:(ns[i] + 1), filled, :(sum(g) * m)), observed) ≈ density([4.5, 4.5, 4.5])
    # A changing count that is in no size, and indices that a loop fills.
    @test A.density(data, in_round(:(ia_more(ns[i], u[i])), :(q = 1.0), :(n * m)), observed) ≈ density([3.0, 3.0, 2.0])
    @test A.density(data, in_round(:(ns[i]), :(v = ia_indices(u, n, m)), :(sum(v))), observed) ≈ density([2.0, 2.0, 2.0])
    # No array keeps `q` of every round, so it can have the changed size.
    @test A.density(data, in_round(:(ia_more(ns[i], u[i])), :(q = rep_vector(m, n)), :(sum(q) + length(q))), observed) ≈ density([6.0, 6.0, 4.0])
end

@testitem "slic: a call without a value comes with the array that it reads" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    data, observed = (; d = 0.5, y = 0.2), :(y ~ normal(w[1], 1.0))
    in_loop = :(@plate for i in 1:2; ia_check(w[i]); end)
    for check in (:(ia_check(w[1])), :(ia_check(w[2])), in_loop)
        @test A.density(data, :(w::vector[2]), :(ia_start!(w, d)), check, :(ia_set!(w, m)), observed) ≈ -0.5 - 0.5 * (0.2 - 1.0)^2
    end
end

@testitem "slic: a call without a value runs in its branch or loop, before the likelihood" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    forms = (:ia_check_if, :ia_check_elseif, :ia_check_fresh, :ia_check_before, :ia_check_written, :ia_check_for, :ia_check_for_if, :ia_check_if_for, :ia_check_while, :ia_check_sum,
        :ia_check_partial, :ia_check_first, :ia_check_range,
        :ia_check_condition, :ia_check_else, :ia_check_nested, :ia_check_reject, :ia_check_assert, :ia_check_setup)
    F = length(forms)
    # One model with each form at the top, in a cell, and in a cell that hands the value to its observation.
    body = Any[]
    for (f, form) in enumerate(forms)
        a, h, z = Symbol(:a, f), Symbol(:h, f), Symbol(:z, f)
        top = :($a = $form(n, m * s[$f]))
        cell = :(@plate for i in 1:2; $h[i] = $form(n, m * s[$(F + f)] * u[i]); end)
        handed = :(@plate for i in 1:2; $z[i] ~ normal($form(n, m * s[$(2F + f)] * u[i]), 1.0); end)
        push!(body, top, cell, handed)
    end
    observed = (; (Symbol(:z, f) => [0.2, 0.3] for f in 1:F)...)
    density(s) = A.density((; n = 2, y = 0.2, u = [1.0, 0.5], s, observed...), body..., :(y ~ normal(m, 1.0)))
    @test density(ones(3F)) ≈ -0.5 - 0.5 * (0.2 - 1.0)^2 - F * 0.5 * ((0.2 - 2.0)^2 + (0.3 - 1.0)^2)
    # A check that fails stops the density, whichever it is.
    for k in 1:3F
        form = forms[mod1(k, F)]
        # A partial sum of two threes fails, though each term passes.
        s = ones(3F); s[k] = form === :ia_check_partial ? 3.0 : 20.0
        if k <= F && form in (:ia_check_partial, :ia_check_first, :ia_check_range)
            f = getfield(A, form)
            @test f(2, 1.0) == 2.0
            @test f(2, 0.5) == 1.0
            @test_throws "too large" f(2, s[k])
        end
        @test_throws "too large" density(s)
    end
end

@testitem "slic: checks across Stan blocks see the right array at the right time" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    data = (; d=0.5, n=2, y=0.2)
    # The caller's v is the array passed as w. The argument named v is a scalar.
    for scalar in (3.0, :(3.0 * m))
        value = A.density(data, :(v::vector[2]), :(ia_start!(v, d)), :(r ~ WRITER(; w=v, v=$scalar, x=m)), :(y ~ normal(r, 1.0)))
        @test value ≈ -0.5 - 0.5 * (data.y - (1.0 + 2 * data.d + 3.0))^2
    end
    # A branch writes data but also checks a parameter. The next check reads
    # the original vector, before a write that would make it fail.
    checked_fill(s) = A.density((; data..., s), :(w::vector[2]), :(ia_start!(w, d)), :(ia_fill_check!(w, n, s * m)), :(y ~ normal(w[1], 1.0)))
    filled = A.ia_fill_check!([data.d, 2 * data.d], data.n, 1.0)
    @test filled == [3.0, 1.0]
    @test checked_fill(1.0) ≈ -0.5 - 0.5 * (data.y - filled[1])^2
    @test_throws "too large" A.ia_fill_check!([data.d, 2 * data.d], data.n, 7.0)
    @test_throws "too large" checked_fill(7.0)
    before(d) = A.density((; data..., d), :(w::vector[2]), :(ia_start!(w, d)), :(ia_check_old(w, n)), :(ia_set!(w, 7.0 * m)), :(y ~ normal(w[1], 1.0)))
    @test before(0.5) ≈ -0.5 - 0.5 * (data.y - 7.0)^2
    @test_throws "too large" A.ia_check_old([6.0, 12.0], data.n)
    @test_throws "too large" before(6.0)
    # Only the range reads the parameter. No check runs for an empty range.
    empty_loop(s) = A.density((; data..., s), :(a = ia_check_empty(s * m)), :(y ~ normal(a, 1.0)))
    @test empty_loop(-1.0) ≈ -0.5 - 0.5 * (data.y - A.ia_check_empty(-1.0))^2
    @test_throws "too large" A.ia_check_empty(1.0)
    @test_throws "too large" empty_loop(1.0)
    counted = :(@plate for i in 1:3; e[i] ~ std_normal(); k[i] = ia_checked_sum(n, e[i]); end)
    @test A.ia_checked_sum(data.n, 1.0) == 3
    @test A.ia_checked_size(data.n, 1.0) == 2
    @test_throws "separate loop" A.code(data, counted, :(y ~ normal(sum(e), 1.0)))
    @test_throws "Compute the size from data" A.code(data, :(k = ia_checked_size(n, m)), :(b::vector[k] ~ normal(0.0, 1.0)), :(y ~ normal(sum(b), 1.0)))
end

@testitem "slic: a conditional check must not reject a draw on a path Julia skips" tags=[:slic, :deffun, :bridgestan, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    # The first branch wins. The check in the elseif condition must not run.
    @test A.density((; n=6, y=0.2), :(a = ia_check_setup(n, 20.0 * m)), :(y ~ normal(m, 1.0))) ≈ -0.5 - 0.5 * (0.2 - 1.0)^2
    code(x) = A.code((; n=2, y=0.2), :(a = $x), :(y ~ normal(m, 1.0)))
    # A check in the first operand always runs. In a later operand, hoisting it would change the density.
    @test occursin("reject(", code(:(ia_checked_count(n, m) > 1 ? m : 0.0)))
    for x in (:(n > 3 ? ia_checked_count(n, m) : 0), :(n < 3 ? 0 : ia_checked_count(n, m)),
              :(n > 3 && ia_checked_count(n, m) > 1), :(n < 3 || ia_checked_count(n, m) > 1))
        @test_throws "even when Julia skips the call" code(x)
    end
end

@testitem "slic: what changes no value stays in its block" tags=[:slic, :deffun, :regression] setup=[InlineModelArrays] begin
    A = InlineModelArrays
    block(code, name, next) = split(split(code, "\n$name {")[2], "\n$next {")[1]
    # Each entry of a scan gets one value, also where a round reads the one before it.
    scan = A.code((; u = [2.0, 2.0, 3.0], y = [0.1, 0.3, 0.2]), :(@scan begin
        x[1] = u[1]; e[1] = m
        for t in 2:3; e[t] = 0.5 * e[t-1] + x[t-1] * m; x[t] = 0.5 * x[t-1] + u[t]; end
    end), :(y ~ normal(e + x, 1.0)))
    @test occursin("] x;", block(scan, "transformed data", "parameters"))
    # A draw that no likelihood reads is made in generated quantities, with the value that it goes into.
    draw = A.code((; d = 0.5, y = 0.2), :(w::vector[2]), :(ia_start!(w, d)), :(q ~ normal(0.0, 1.0)), :(e = ia_read!(w, d, q)), :(y ~ normal(m, 1.0)))
    @test !occursin("real q", block(draw, "parameters", "model"))
    @test occursin("real q = normal_rng(", last(split(draw, "\ngenerated quantities {")))
end
