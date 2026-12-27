"""
An assignment copies in Stan and in StanBlocks. The Julia method of a `@deffun` function left the
copy out where only a function that it called wrote into the array, so the caller's vector changed
too (todo 1n39cpj).
"""
@testmodule ArgumentCopies begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    using StanBlocks.StaticArrays: SVector
    const X = [1.0, 2.0]
    @deffun @juliacompat begin
        @inline ac_put(v, z) = begin v[1] = z; sum(v) end
        @inline ac_outer(v, z) = begin e = ac_put(v, z); e end
        @inline ac_keep(v) = begin v[1] = 5.0; v end
        @inline ac_two(a, b) = begin a[1] = 5.0; b[1] end
        @inline ac_corner(m, z) = begin m[1, 1] = z; z end
        ac_store!(v, z) = begin v[1] = z; z end
        @inline ac_make(z) = begin v -> begin v[1] = z; z end end
        # The Julia method handed `vs` on as one more tuple.
        @inline ac_tail(h, vs...; e = h(1.0)) = begin e + sum(+(vs...)) end
        @inline ac_calls(h, v) = begin h(1.0) + sum(v) end
    end
    # `x = [1, 2]`. Without the copy, `x[1]` was 5 afterwards.
    const CASES = (
        inline = (51.0, :(begin w = x; e = ac_put(w, 5.0); x[1] + 10.0 * w[1] end)),
        inline_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_put(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        nested = (51.0, :(begin w = x; e = ac_outer(w, 5.0); x[1] + 10.0 * w[1] end)),
        bang = (51.0, :(begin w = x; e = ac_store!(w, 5.0); x[1] + 10.0 * w[1] end)),
        bang_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_store!(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        closure = (51.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; e = p(w, 5.0); x[1] + 10.0 * w[1] end)),
        closure_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; p = (v, z) -> begin v[1] = z; z end; e = p(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        closure_around = (51.0, :(begin w = x; p = z -> begin w[1] = z; z end; e = p(5.0); x[1] + 10.0 * w[1] end)),
        closure_field = (151.0, :(begin q = (; a = x, b = x); p = (v, z) -> begin v[1] = z; z end; e = p(q.a, 5.0); x[1] + 10.0 * q.a[1] + 100.0 * q.b[1] end)),
        closure_second = (51.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; r = p; e = r(w, 5.0); x[1] + 10.0 * w[1] end)),
        made_at_once = (51.0, :(begin w = x; e = ac_make(5.0)(w); x[1] + 10.0 * w[1] end)),
        # Each `v` is the entry itself.
        comprehension = (1415.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = sum([ac_put(v, 5.0) for v in a]); a[1][1] + 10.0 * x[1] + 100.0 * e end)),
        part = (51.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; b = a[1:2]; e = ac_put(b[1], 5.0); a[1][1] + 10.0 * b[1][1] end)),
        in_round = (35.0, :(begin s = 0.0; for i in 1:2; u = x; e = ac_put(u, 5.0 * i); s += u[1] + 10.0 * x[1]; end; s end)),
        old_in_round = (156.0, :(begin w = 1.0 * x; s = 0.0; for i in 1:2; u = w; e = ac_put(w, 5.0 * i); s += u[1] + 10.0 * w[1]; end; s end)),
        closure_in_round = (135.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; s = 0.0; for i in 1:2; u = w; e = p(u, 5.0 * i); s += u[1] + 10.0 * w[1]; end; s + 100.0 * x[1] end)),
        in_branch = (51.0, :(begin w = x; if x[1] > 0.0; e = ac_put(w, 5.0); end; x[1] + 10.0 * w[1] end)),
        from_branch = (51.0, :(begin w = 2.0 * x; if x[1] > 0.0; w = x; end; e = ac_put(w, 5.0); x[1] + 10.0 * w[1] end)),
        in_sum = (16.0, :(begin w = x; w[1] + ac_store!(w, 5.0) + 10.0 * x[1] end)),
        given_back = (9251.0, :(begin w = x; u = ac_keep(w); u[2] = 9.0; x[1] + 10.0 * w[1] + 100.0 * w[2] + 1000.0 * u[2] end)),
        # Both arguments are one array here, as in Julia.
        same_twice = (15.0, :(begin w = x; e = ac_two(w, w); e + 10.0 * x[1] end)),
        beside = (51.0, :(begin w = x; e = ac_two(w, x); e + 10.0 * w[1] end)),
        matrix = (51.0, :(begin M = x * x'; N = M; e = ac_corner(N, 5.0); M[1, 1] + 10.0 * N[1, 1] end)),
        # The Julia method holds such a vector as a static one, which a function can write into too.
        literal = (55.0, :(begin w = [x[1], x[2]]; e = ac_put(w, 5.0); w[1] + 10.0 * (e - 2.0) end)),
        literal_bang = (55.0, :(begin w = [x[1], x[2]]; e = ac_store!(w, 5.0); w[1] + 10.0 * e end)),
        tail = (8.0, :(begin ac_tail(z -> 2.0 * z, x, x) end)),
        tail_given = (11.0, :(begin ac_tail(z -> 2.0 * z, x, x; e = 5.0) end)),
        called = (5.0, :(begin ac_calls(z -> 2.0 * z, x) end)),
        literal_closure = (55.0, :(begin w = [x[1], x[2]]; p = (v, z) -> begin v[1] = z; z end; e = p(w, 5.0); w[1] + 10.0 * e end)),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:ac_call_, name))(x::vector[k])::real = begin $call end))
    end
    # The generated quantities `v_i`, one for each case.
    stan_values() = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, i)) = $(Symbol(:ac_call_, name))(x)) for (i, name) in enumerate(keys(CASES))]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(collect(keys(CASES)))]
    end
end

@testitem "@juliacompat: a function that writes into a copy leaves the caller's array alone" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    @testset "$name" for (name, (want, _), stan) in zip(keys(A.CASES), A.CASES, A.stan_values())
        f, x = getproperty(A, Symbol(:ac_call_, name)), copy(A.X)
        @test f(x) ≈ want
        @test x == A.X
        @test f(A.SVector(A.X...)) ≈ want
        @test stan ≈ want
    end
end
