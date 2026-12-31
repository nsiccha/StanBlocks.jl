@testitem "ReactiveKernels receives dispatched juliacompat source" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX

    @deffun @juliacompat source_loop(x::real, n::int)::real = begin
        total = 0.0
        for i in 1:n
            total = total + x * i
        end
        if x > 0
            total = total * x
        end
        total
    end
    @deffun @juliacompat source_loop(x::vector[n], k::int)::real = sum(x) + k

    ext = Base.get_extension(StanBlocks, :StanBlocksReactiveKernelsExt)
    @test !isnothing(ext)
    scalar = ext.deffun_source(source_loop, Tuple{Float64,Int})
    vector = ext.deffun_source(source_loop, Tuple{Vector{Float64},Int})
    @test scalar isa TraceableSource
    @test vector isa TraceableSource
    @test scalar !== vector
    @test isnothing(ext.deffun_source(sin, Tuple{Float64}))
    @test source_loop(2.0, 3) == 24.0

    @kernel source_kernel(x::Float64) = begin
        result = source_loop(x, 3)
        return result
    end
    src = jax_source(source_kernel; have=(:x,), want=:result)
    @test occursin("lax.fori_loop", string(src))
    @test occursin("lax.cond", string(src))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check JAX values and gradients"
    else
        mktempdir() do dir
            write(joinpath(dir, "source_kernel.py"), src)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import source_kernel as model
            for x, expected, gradient in ((2.0, 24.0, 24.0), (-2.0, -12.0, 6.0)):
                assert abs(float(jax.jit(model.kernel)(x)) - expected) < 1e-10
                assert abs(float(jax.jit(jax.grad(model.kernel))(x)) - gradient) < 1e-10
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end

    @eval source_loop(x::Float64, n::Int) = x - n
    @test isnothing(ext.deffun_source(source_loop, Tuple{Float64,Int}))
    @test ext.deffun_source(source_loop, Tuple{Float32,Int}) isa TraceableSource
    @eval source_loop(x::Real, n::Integer) = x - 2n
    @test isnothing(ext.deffun_source(source_loop, Tuple{Float32,Int}))
end

@testitem "ReactiveKernelsJAX keeps end relative to the enclosing brackets" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX

    @deffun @juliacompat combine_entries(a::real, b::real, c::real)::real = a + 10.0 * b + 100.0 * c
    @kernel nested_indices(w::Vector{Float64}, q::Vector{Int}) = begin
        # A call inside w[...] still uses w's end. Only q[...] changes it to q's end.
        a = w[getindex(q, end - 1)]
        b = w[q[end - 1]]
        c = w[sum(view(q, 1:end-4))]
        result = combine_entries(a, b, c)
        return result
    end
    src = jax_source(nested_indices; have=(:w, :q), want=:result)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check nested indices"
    else
        mktempdir() do dir
            write(joinpath(dir, "nested_indices.py"), src)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            from nested_indices import kernel
            w = jnp.array([2., 4., 8., 16., 32., 64.])
            q = jnp.array([1, 2, 3, 4, 5, 6, 1, 1])
            value, grad = jax.jit(jax.value_and_grad(lambda x: kernel(w=x, q=q)))(w)
            assert value == 32. + 10. * 2. + 100. * 8.
            np.testing.assert_array_equal(grad, [10., 0., 100., 0., 1., 0.])
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels scalar extrema preserve NaN semantics" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_extrema(x::real, y::real, maximum::int)::real = begin
        if maximum == 0
            fmin(x, y)
        else
            fmax(x, y)
        end
    end
    @kernel extrema_kernel(x::Float64, y::Float64, maximum::Int) = begin
        result = source_extrema(x, y, maximum)
        return result
    end
    src = jax_source(extrema_kernel; have=(:x, :y, :maximum), want=:result)
    host = jax_source(extrema_kernel; have=(:x, :y, :maximum), want=:result,
        data=(:x, :y, :maximum))
    for maximum in (0, 1), (x, y) in ((-2.0, 3.0), (3.0, -2.0),
            (NaN, 3.0), (3.0, NaN), (NaN, NaN), (-Inf, Inf))
        expected = isnan(x) ? y : isnan(y) ? x : maximum == 0 ? min(x, y) : max(x, y)
        @test isequal(source_extrema(x, y, maximum), expected)
    end
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check JAX values and gradients"
    else
        mktempdir() do dir
            write(joinpath(dir, "extrema_kernel.py"), src)
            write(joinpath(dir, "extrema_host.py"), host)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import numpy as np
            import extrema_kernel as model
            import extrema_host as host
            run = jax.jit(model.kernel)
            grad = jax.jit(jax.grad(model.kernel, argnums=(0, 1)))
            for maximum in (0, 1):
                for x, y in ((-2.0, 3.0), (3.0, -2.0),
                             (np.nan, 3.0), (3.0, np.nan), (np.nan, np.nan),
                             (-np.inf, np.inf)):
                    expected = np.fmin(x, y) if maximum == 0 else np.fmax(x, y)
                    np.testing.assert_allclose(run(x, y, maximum), expected)
                    prepared = host.prepare_data(x=x, y=y, maximum=maximum)
                    np.testing.assert_allclose(host.kernel(**prepared), expected)
                for x, y in ((-2.0, 3.0), (3.0, -2.0)):
                    first = (x < y) if maximum == 0 else (x > y)
                    np.testing.assert_allclose(grad(x, y, maximum),
                                               (float(first), float(not first)))
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels matrix exponential compatibility" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_matrix_exp(x) = matrix_exp(x)
    @kernel matrix_kernel(x::Matrix{Float64}) = begin
        result = sum(source_matrix_exp(x))
        return result
    end
    src = jax_source(matrix_kernel; have=(:x,), want=:result)
    @test occursin("jax.scipy.linalg.expm", string(src))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check JAX values and gradients"
    else
        mktempdir() do dir
            write(joinpath(dir, "matrix_kernel.py"), src)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            import matrix_kernel as model
            a, b = -1.0, -2.0
            x = jnp.diag(jnp.array([a, b]))
            ea, eb = np.exp(a), np.exp(b)
            divided = (ea - eb) / (a - b)
            assert abs(float(jax.jit(model.kernel)(x)) - ea - eb) < 1e-10
            np.testing.assert_allclose(jax.jit(jax.grad(model.kernel))(x),
                [[ea, divided], [divided, eb]], rtol=1e-9, atol=1e-10)
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels uses generated source in host data preparation" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_host_loop(x::real, n::int)::real = begin
        total = 0.0
        for i in 1:n
            total = total + x * i
        end
        total
    end
    @kernel prepared_kernel(x::Float64, n::Int, scale::Float64) = begin
        offset = source_host_loop(x, n)
        result = scale * offset
        return result
    end
    src = jax_source(prepared_kernel; have=(:x, :n, :scale), want=:result,
        data=(; x=2.0, n=3))
    all_prepared = jax_source(prepared_kernel; have=(:x, :n, :scale), want=:result,
        data=(:x, :n, :scale))
    @test occursin("def prepare_data", string(src))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check host preparation and JAX gradients"
    else
        mktempdir() do dir
            write(joinpath(dir, "prepared_kernel.py"), src)
            write(joinpath(dir, "all_prepared_kernel.py"), all_prepared)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import prepared_kernel as model
            import all_prepared_kernel as all_data
            prepared = model.prepare_data(x=2.0, n=3)
            assert abs(float(jax.jit(model.kernel)(3.0, **prepared)) - 36.0) < 1e-10
            assert abs(float(jax.jit(jax.grad(model.kernel))(3.0, **prepared)) - 12.0) < 1e-10
            for n in (0, 1, 19):
                prepared_all = all_data.prepare_data(x=2.0, n=n, scale=3.0)
                expected = 3.0 * n * (n + 1)
                assert abs(float(all_data.kernel(**prepared_all)) - expected) < 1e-10
                assert abs(float(jax.jit(all_data.kernel)(**prepared_all)) - expected) < 1e-10
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels source preserves shared dimension diagnostics" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_guarded_sum(x::vector[n], y::vector[n])::real = sum(x + y)
    @kernel guarded_kernel(x::Vector{Float64}, y::Vector{Float64}, scale::Float64) = begin
        offset = source_guarded_sum(x, y)
        result = scale * offset
        return result
    end
    @test source_guarded_sum([1.0, 2.0], [3.0, 4.0]) == 10.0
    @test_throws DimensionMismatch source_guarded_sum([1.0], [3.0, 4.0])
    device = jax_source(guarded_kernel; have=(:x, :y, :scale), want=:result)
    host = jax_source(guarded_kernel; have=(:x, :y, :scale), want=:result,
        data=(:x, :y))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check dimension diagnostics"
    else
        mktempdir() do dir
            write(joinpath(dir, "guards.py"), device)
            write(joinpath(dir, "host_guards.py"), host)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            import guards, host_guards
            x, y = jnp.array([1., 2.]), jnp.array([3., 4.])
            assert float(jax.jit(guards.kernel)(x=x, y=y, scale=2.)) == 20.
            np.testing.assert_allclose(jax.grad(lambda xx: guards.kernel(x=xx, y=y, scale=2.))(x), [2., 2.])
            prepared = host_guards.prepare_data(x=np.asarray(x), y=np.asarray(y))
            assert float(host_guards.kernel(scale=2., **prepared)) == 20.
            for call in (lambda: jax.jit(guards.kernel)(x=x[:1], y=y, scale=2.),
                         lambda: host_guards.prepare_data(x=np.asarray(x[:1]), y=np.asarray(y))):
                try:
                    call()
                except Exception as error:
                    message = str(error)
                    assert 'dim mismatch' in message, message
                    assert 'inferred from' in message and 'sizes:' in message, message
                else:
                    raise AssertionError('mismatched dimensions were accepted')
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels source supports typed indexed buffers" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_recurrence(x::vector[n], rate::real)::vector[n] = begin
        y::vector[n]
        y[1] = x[1]
        for i in 2:n
            y[i] = rate * y[i - 1] + x[i]
        end
        y
    end
    @kernel recurrence_kernel(x::Vector{Float64}, rate::Float64, scale::Float64) = begin
        path = source_recurrence(x, rate)
        result = scale * sum(path)
        return result
    end
    @kernel recurrence_f32(x::Vector{Float32}, rate::Float32) = begin
        result = source_recurrence(x, rate)
        return result
    end
    @test source_recurrence([1.0, 2.0, 3.0], 0.5) == [1.0, 2.5, 4.25]
    @test eltype(source_recurrence(Float32[1, 2, 3], 0.5f0)) === Float32
    device = jax_source(recurrence_kernel; have=(:x, :rate, :scale), want=:result)
    host = jax_source(recurrence_kernel; have=(:x, :rate, :scale), want=:result,
        data=(:x, :rate))
    f32 = jax_source(recurrence_f32; have=(:x, :rate), want=:result)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check indexed buffers"
    else
        mktempdir() do dir
            write(joinpath(dir, "recurrence.py"), device)
            write(joinpath(dir, "host_recurrence.py"), host)
            write(joinpath(dir, "recurrence_f32.py"), f32)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            import recurrence, host_recurrence, recurrence_f32
            for n in (3, 6, 40):
                x = np.arange(1., n + 1) / n
                for rate in (-0.3, 0.5, 0.8):
                    path, deriv = x.copy(), np.zeros_like(x)
                    for i in range(1, n):
                        path[i] = rate * path[i-1] + x[i]
                        deriv[i] = path[i-1] + rate * deriv[i-1]
                    before = x.copy()
                    np.testing.assert_allclose(jax.jit(recurrence.kernel)(x=jnp.asarray(x), rate=rate, scale=1.), np.sum(path), rtol=1e-10)
                    np.testing.assert_allclose(jax.grad(lambda r: recurrence.kernel(x=jnp.asarray(x), rate=r, scale=1.))(rate), np.sum(deriv), rtol=1e-10)
                    prepared = host_recurrence.prepare_data(x=x, rate=rate)
                    np.testing.assert_allclose(host_recurrence.kernel(scale=1., **prepared), np.sum(path), rtol=1e-10)
                    np.testing.assert_array_equal(x, before)
            f32 = jax.jit(recurrence_f32.kernel)(x=jnp.array([1., 2., 3.], dtype=jnp.float32), rate=jnp.float32(0.5))
            assert f32.dtype == jnp.float32
            np.testing.assert_allclose(f32, [1., 2.5, 4.25])
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

# Each body with the value Stan's rules give for `x = [1, 2]` and `M = [1 2; 3 4]`: the
# Julia method and its JAX translation must both return it, and with `host=true` also the
# NumPy code that prepares data.
@testsnippet RecordedSourceValues begin
    using ReactiveKernels, ReactiveKernelsJAX
    const x, M = [1.0, 2.0], [1.0 2.0; 3.0 4.0]
    # `host` checks the NumPy code that prepares data too, and `jax=false` that code alone.
    # `before_values` runs once all bodies are defined, before the first is called.
    function check_recorded_values(bodies; host=false, jax=true, before_values=nothing)
        names, targets = Symbol[], String[target for (target, on) in ("JAX" => jax, "NumPy" => host) if on]
        dir = mktempdir()
        for (name, (_, body)) in bodies
            @eval @deffun @juliacompat $name(x::vector[k], M::matrix[k, k])::real = $body
        end
        before_values === nothing || before_values()
        for (name, (value, _)) in bodies
            kernel = Symbol(name, :_kernel)
            @eval @kernel $kernel(x::Vector{Float64}, M::Matrix{Float64}) = begin
                result = $name(x, M)
                return result
            end
            @testset "$name" begin
                @test Base.invokelatest(getglobal(@__MODULE__, name), x, M) === value
                jax && write(joinpath(dir, "$name.py"), string(Base.invokelatest(jax_source,
                    getglobal(@__MODULE__, kernel); have=(:x, :M), want=:result)))
                push!(names, name)
            end
            host || continue
            prepared = Symbol(name, :_prepared)
            @eval @kernel $prepared(x::Vector{Float64}, M::Matrix{Float64}, scale::Float64) = begin
                value = $name(x, M)
                result = scale * value
                return result
            end
            write(joinpath(dir, "$prepared.py"), string(Base.invokelatest(jax_source,
                getglobal(@__MODULE__, prepared); have=(:x, :M, :scale), want=:result, data=(:x, :M))))
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        isempty(python) && return @test_skip "Set RK_JAX_PYTHON to check the translated values"
        write(joinpath(dir, "values.py"), """
        import importlib, jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import numpy as np
        def value(name, target):
            x, M = np.array([1., 2.]), np.array([[1., 2.], [3., 4.]])
            if target == "JAX":
                return importlib.import_module(name).kernel(x=jnp.array(x), M=jnp.array(M))
            prepared = importlib.import_module(name + "_prepared")
            return prepared.kernel(scale=1., **prepared.prepare_data(x=x, M=M))
        for name in $(repr(string.(names))):
            for target in $(repr(targets)):
                try:
                    print(name + "/" + target, float(value(name, target)))
                except Exception as e:
                    print(name + "/" + target, "raised", type(e).__name__, str(e).splitlines()[0])
        """)
        printed = Dict(split(line, ' '; limit=2) for line in eachline(`$python $(joinpath(dir, "values.py"))`))
        for (name, (value, _)) in bodies, target in targets
            @testset "$name in $target" begin
                @test get(printed, "$name/$target", "missing") == string(value)
            end
        end
    end
end

"""
A function without declared types gives back a row where it is given one. The recorded source
calls it for the plain vector of its entries, which made it a column: NumPy code gave 42
instead of 22 for the first of these, and others were refused (todo 0c8qbh6).
"""
@testitem "ReactiveKernels source holds the row that another function gives" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    @deffun @juliacompat begin
        twice(r) = begin 2.0 * r end
        added(r, a) = begin s = r; s += a; s end
        picked(L, i) = begin i > 1 ? L[i] : 3.0 * L[1] end
        through(L) = begin twice(added(L[1], L[2])) end
        grid_of(x::vector[k])::matrix[k, k] = begin
            L::matrix[k, k]
            for i in 1:k, j in 1:k
                L[i, j] = 2.0 * (i - 1) + j
            end
            L
        end
        two_rows(x::vector[k])::row_vector[2, k] = begin
            out::row_vector[2, k]
            out[1] = x'
            out[2] = 3.0 * x'
            out
        end
    end
    check_recorded_values([
        :row_untyped => (22.0, :(begin L = grid_of(x); sum(twice(L[1]) .* L[2]) end)),
        :row_updated => (16.0, :(begin L = grid_of(x); added(L[1], L[2]) * x end)),
        :row_branch => (1511.0, :(begin L = grid_of(x); picked(L, 2) * x + 100.0 * (picked(L, 1) * x) end)),
        :row_through => (32.0, :(begin L = grid_of(x); through(L) * x end)),
        :row_column => (10.0, :(begin L = grid_of(x); L[1] * twice(x) end)),
        :row_closure => (11.0, :(begin L = grid_of(x); g = x -> x[2] * L[1]'; g(L) end)),
        :row_copy => (516.0, :(begin L = grid_of(x); r = L[1, :]; q = r; r += L[2, :]; r * x + 100.0 * (q * x) end)),
        :rows_entry => (15.0, :(begin out = two_rows(x); out[2] * x end)),
        :rows_local => (15.0, :(begin out = two_rows(x); r = out[2]; r * x end)),
        :rows_direct => (15.0, :(begin two_rows(x)[2] * x end)),
    ]; host=true)
end

"""
A row and a column go to the method that Stan takes for them, where Julia's own dispatch would
take another one (todo 1511rit). `n` of `any_vector[n]` is the number of a row's entries there.
"""
@testitem "ReactiveKernels source picks the method for a row or a column as Stan does" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    @deffun @juliacompat begin
        grid_of(x::vector[k])::matrix[k, k] = begin
            L::matrix[k, k]
            for i in 1:k, j in 1:k
                L[i, j] = 2.0 * (i - 1) + j
            end
            L
        end
        way(r::row_vector[n])::real = begin 1.0 end
        way(v::anything[n])::real = begin 2.0 end
        beside(a::any_vector[n], r::row_vector[n])::real = begin 1.0 end
        beside(a::any_vector[n], r::anything[n])::real = begin 2.0 end
        scaled(r::row_vector[n]) = begin 1.0 * r end
        scaled(v::anything[n]) = begin 2.0 * v end
        shape(L::matrix[m, n])::real = begin 1.0 end
        shape(v::anything[n])::real = begin 2.0 end
        counted(a::any_vector[n])::real = begin 1.0 * n + sum(a) end
        counted(a::matrix[m, n])::real = begin 100.0 * m + 10.0 * n end
        counted_row(r::row_vector[n])::real = begin 1.0 * n + sum(r) end
        counted_row(a::anything[n])::real = begin 10.0 * n + sum(a) end
        looped(a::anything[n], b::any_vector[n])::real = begin v = 1.0 * a; s = 0.0; for i in 1:n; s += v[i] * b[i]; end; s end
        looped(a::matrix[n, n], b::any_vector[n])::real = begin 7.0 end
    end
    check_recorded_values([
        :pick_column => (2.0, :(begin way(x) end)),
        :pick_row => (1.0, :(begin L = grid_of(x); way(L[1]) end)),
        :pick_row_beside => (2.0, :(begin L = grid_of(x); beside(L[1], x) end)),
        :pick_column_beside => (1.0, :(begin L = grid_of(x); beside(x, L[1]) end)),
        :pick_value => (10.0, :(begin sum(scaled(x) .* x) end)),
        :pick_row_value => (5.0, :(begin L = grid_of(x); scaled(L[1]) * x end)),
        :pick_matrix => (221.0, :(begin L = grid_of(x); shape(L) + 10.0 * shape(L[1]) + 100.0 * shape(x) end)),
        :pick_size => (505.0, :(begin L = grid_of(x); counted(L[1]) + 100.0 * counted(x) end)),
        :pick_row_size => (2305.0, :(begin L = grid_of(x); counted_row(L[1]) + 100.0 * counted_row(x) end)),
        :pick_loop => (5505.0, :(begin L = grid_of(x); looped(L[1], x) + 100.0 * looped(x, L[1]) + 1000.0 * looped(L[1], L[1]) end)),
    ]; host=true)
end

"""
ReactiveKernels reads a recorded body as Julia, where `M[2]` of a matrix is one number.
The recorded source therefore writes every index as Stan means it: fewer indices than
dimensions select a row or an entry of the array, in reads and in writes.
"""
@testitem "ReactiveKernels source indexes arrays as Stan does" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    check_recorded_values([
        :index_row => (107.0, :(begin L = 2.0 * M; sum(M[2]) + 50.0 * L[1, 1] end)),
        :index_rows => (13.0, :(begin sum(M[1:1]) + sum(M[[2, 1]]) end)),
        :index_last_row => (21.0, :(begin L = 2.0 * M; sum(L[end]) + sum(M[end]) end)),
        :index_loop => (34.0, :(begin
            L = 2.0 * M; s = 0.0
            for i in 1:k
                s += i * sum(L[i])
            end
            s
        end)),
        :index_computed => (18.0, :(begin sum((2.0 * M)[2]) + (2.0 * x)[2] end)),
        :index_closure => (146.0, :(begin L = 2.0 * M; f = i -> sum(L[i]); f(1) + 10.0 * f(2) end)),
        :index_vector => (18.0, :(begin
            w = 2.0 * x; s = 0.0
            for i in 1:k
                s += sum(w[1:i]) + sum(w[i:end])
            end
            s
        end)),
        :index_rebound => (2.0, :(begin M = M[1, :]; M[2] end)),
        :index_vectors => (209.0, :(begin
            out::vector[3, k]
            for i in 1:3
                for j in 1:k
                    out[i, j] = i * x[j]
                end
            end
            sum(out[3]) + 100.0 * out[2][1]
        end)),
        :index_matrices => (10306.0, :(begin
            out::matrix[2, k, k]
            out[1] = M; out[2] = 2.0 * M
            sum(out[2, 1]) + 100.0 * out[1, 2, 1] + 1000.0 * sum(out[1])
        end)),
        :store_vectors => (92.0, :(begin
            out::vector[3, k]
            for i in 1:3
                out[i] = i * x
            end
            out[2, 1] + 10.0 * sum(out[3])
        end)),
        :store_row => (603.0, :(begin L = 2.0 * M; L[1] = x'; sum(L[1]) + 100.0 * L[2, 1] end)),
        :store_filled => (602.0, :(begin L = 2.0 * M; L[1] .= 1.0; sum(L[1]) + 100.0 * L[2, 1] end)),
        :store_added => (609.0, :(begin L = 2.0 * M; L[1] += x'; sum(L[1]) + 100.0 * L[2, 1] end)),
        :store_tuple => (345.0, :(begin
            w = 2.0 * x; (w[1], s) = (5.0, 3.0)
            w[1] + 10.0 * w[2] + 100.0 * s
        end)),
        :store_dotted => (17.0, :(begin w = 2.0 * x; w[1:2] .*= 3.0; w[2:2] .-= 1.0; sum(w) end)),
        :index_end_in_call => (6.0, :(begin L = 2.0 * M; M[1, min(end, 2)] + L[1, min(end, 2)] end)),
        # What `A[i]` holds of an array of numbers has no rows.
        :index_numbers => (121.0, :(begin
            A::real[2, k, 3]
            for i in 1:2
                for j in 1:k
                    for l in 1:3
                        A[i, j, l] = i + 10.0 * j + 100.0 * l
                    end
                end
            end
            sum(append_array(A[1][2], A[1][1])[1:1])
        end)),
        :index_four_dimensions => (12121.0, :(begin
            A::real[2, 3, 2, 2]
            for i in 1:2
                for j in 1:3
                    for l in 1:2
                        for m in 1:2
                            A[i, j, l, m] = i + 10.0 * j + 100.0 * l + 1000.0 * m
                        end
                    end
                end
            end
            B = A
            1000.0 * num_elements(B[1]) + B[1, 2, 1, 1] - 1000.0
        end)),
        :count_elements => (42.0, :(begin 1.0 * num_elements(x) + 10.0 * num_elements(M) end)),
        :count_lengths => (42.0, :(begin 1.0 * length(x) + 10.0 * length(M) end)),
        :count_declared => (812.0, :(begin
            A::real[2, k, 3]
            A[1, 1, 1] = x[1]
            B::matrix[2, k, k]
            B[1] = M
            1.0 * length(A) + 100.0 * length(B)
        end)),
    ])
end

@testitem "ReactiveKernels source keeps all trailing dimensions" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat begin
        first_slice(a)::real = sum(a[1])
        third_slice(a)::real = sum(a[1, 1, 1])
        fourth_slice(a)::real = sum(a[1, 1, 1, 1])
        fifth_slice(a)::real = sum(a[1, 1, 1, 1, 1])
        range_slice(a)::real = sum(a[1:end, 1, 1]) + sum(a[:, 1, 1])
        computed_end(a)::real = sum((2.0 .* a)[end])
        many_axes(a)::real = begin
            b = a
            b[1, 1, 1] .= 7.0
            b[end] = a[1]
            sum(b)
        end
        replace_slice(a)::real = begin
            b = a
            b[1, 1, 1, 1] = a[2, 1, 1, 1]
            b[2, 1, 1, 1, 1] = 100.0
            sum(b)
        end
        declared_slice(a::real[n, n, n, n, n])::real = begin
            b::real[n, n, n, n, n] = a
            b[1, 1, 1, 1] .= 7.0
            b[2, 1, 1, 1, 1] = a[1, 1, 1, 1, 1]
            sum(b) + sum(a[1, 1, 1, 1])
        end
        computed_slice(f, a)::real = sum(f(a)[end, 1, 1, 1])
    end

    # Evaluate the same recorded body at several ranks, without a translator.
    function recorded(f, args...)
        m = which(f, Tuple{typeof.(args)...})
        source = StanBlocks._deffun_julia_source(m.sig)
        @test source[1] === m
        g = Core.eval(source[4], Expr(:->, Expr(:tuple, source[2]...), copy(source[3])))
        Base.invokelatest(g, args...)
    end
    array(d) = Array(reshape(collect(1.:2^d), ntuple(_ -> 2, d)))
    a = array(5)
    cases = ((first_slice, 256.), (third_slice, 52.), (fourth_slice, 18.), (fifth_slice, 1.),
             (replace_slice, 628.), (declared_slice, 541.), (many_axes, 488.),
             (range_slice, 216.), (computed_end, 544.))
    for (f, expected) in cases
        @test f(a) == expected
        @test recorded(f, a) == expected
        @test vec(a) == 1:32
    end
    for d in (4, 6, 8)
        b = array(d)
        @test recorded(fourth_slice, b) == fourth_slice(b) == sum(1:16:2^d)
    end
    @test recorded(third_slice, array(4)) == third_slice(array(4)) == 10.
    calls = Ref(0)
    once(x) = (calls[] += 1; x)
    @test recorded(computed_slice, once, array(6)) == 104.
    @test calls[] == 1
    ext = Base.get_extension(StanBlocks, :StanBlocksReactiveKernelsExt)
    @test_throws "unknown rank" ext.deffun_source(StanBlocks._julia_source_slice,
        Tuple{Val{:ref}, AbstractArray{Float64}, Int})

    @kernel slices(a::Array{Float64,5}, b::Array{Float64,6}, scale::Float64) = begin
        values = [first_slice(a), third_slice(a), fourth_slice(a), fifth_slice(a),
                  replace_slice(a), declared_slice(a), many_axes(a), range_slice(a), computed_end(a),
                  fourth_slice(b)]
        result = scale .* values
        return result
    end
    device = jax_source(slices; have=(:a, :b, :scale), want=:result)
    host = jax_source(slices; have=(:a, :b, :scale), want=:result, data=(:a, :b))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check higher-dimensional slices"
    else
        mktempdir() do dir
            write(joinpath(dir, "device.py"), device)
            write(joinpath(dir, "host.py"), host)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax, numpy as np, device, host
            jax.config.update("jax_enable_x64", True)
            a = np.arange(1., 33.).reshape((2,)*5, order='F')
            b = np.arange(1., 65.).reshape((2,)*6, order='F')
            expected = $(vcat([f(a) for (f, _) in cases], fourth_slice(array(6))))
            np.testing.assert_array_equal(jax.jit(device.kernel)(a=a, b=b, scale=1.), expected)
            np.testing.assert_array_equal(host.kernel(scale=1., **host.prepare_data(a=a, b=b)), expected)
            np.testing.assert_array_equal(a.ravel(order='F'), np.arange(1., 33.))
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

"""
A Stan row vector is a row in the recorded source too, so `append_row` stacks rows and
`row * vector` is a number, whether the row is a slice, an argument, a local or a result.
"""
@testitem "ReactiveKernels source holds row vectors as rows" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    @deffun @juliacompat scaled_row(r::row_vector[k], a::real)::row_vector[k] = begin
        a * r
    end
    @deffun begin
        @juliacompat rows_block(x::vector[k], M::matrix[k, k])::real = begin
            B = append_row(rows_late(M), M[2])
            rows_late(M) * x + 10.0 * cols(B) + 100.0 * rows(B)
        end
        @juliacompat rows_late(M::matrix[k, k])::row_vector[k] = begin
            M[1]
        end
    end
    # A caller passes a row, and `k` is its length.
    @deffun @juliacompat row_total(r::row_vector[k], y::vector[k])::real = begin
        s = 0.0
        for i in 1:k
            s += r[i] * y[i]
        end
        s
    end
    @deffun @juliacompat multiples(x::vector[k])::vector[2, k] = begin
        out::vector[2, k]
        for i in 1:2
            out[i] = i * x
        end
        out
    end
    check_recorded_values([
        :rows_product => (514.0, :(begin L = 2.0 * M; sum(L[2]) + 100.0 * (M[1] * x) end)),
        :rows_picked => (8.0, :(begin L = 2.0 * M; L[1, [2, 1]] * x end)),
        :rows_appended => (8.0, :(begin L = 2.0 * M; append_row(L[1, [2, 1]], L[2, [2, 1]])[2, 1] end)),
        :rows_slices => (23.0, :(begin B = append_row(M[1, :], M[2, :]); B[2, 1] + 10.0 * rows(B) end)),
        :rows_reads => (21.0, :(begin B = append_row(M[2], M[1]); B[2, 1] + 10.0 * cols(B) end)),
        :rows_outer => (22.0, :(begin B = x * M[1]; B[2, 1] + 10.0 * B[1, 2] end)),
        :rows_repeated => (32.0, :(begin B = rep_matrix(M[1, :], 3); B[3, 2] + 10.0 * rows(B) end)),
        :rows_added => (44.0, :(begin B = M .+ M[1]; B[2, 1] + 10.0 * B[1, 2] end)),
        :rows_dotted => (10.0, :(begin r = to_row_vector(x); r * x + sum(r .* M[1]) end)),
        :rows_sizes => (22.0, :(begin 1.0 * cols(M[1]) + 10.0 * num_elements(M[1]) end)),
        :rows_sliced => (15.0, :(begin r = M[2]; append_row(r[1:2], r)[1, 2] + r[1:2] * x end)),
        :rows_local => (50.0, :(begin
            r::row_vector[k]
            for i in 1:k
                r[i] = 2.0 * x[i]
            end
            r * x + 10.0 * append_row(r, M)[1, 2]
        end)),
        :rows_updated => (16.0, :(begin r::row_vector[k] = M[2]; r += x'; r * x end)),
        :rows_stored => (22.0, :(begin L = 2.0 * M; L[2] -= M[1]; L[1, :] = L[2] + x'; L[1] * x end)),
        :rows_array => (17.0, :(begin
            out::row_vector[3, k]
            for i in 1:3
                out[i] = i * M[1]
            end
            out[3] * x + out[2, 1]
        end)),
        # An array of vectors has none.
        :rows_none => (17.0, :(begin
            out::vector[3, k]
            for i in 1:3
                out[i] = i * x
            end
            M[1] * out[3] + out[2][1]
        end)),
        :rows_helper => (22.0, :(begin scaled_row(M[2], 2.0) * x end)),
        :rows_sized_helper => (16.0, :(begin row_total(M[2], x) + row_total(to_row_vector(x), x) end)),
        :rows_written => (22.0, :(begin
            r = M[1, :]; r[1] = 7.0
            q = rep_row_vector(0.0, k)
            for i in 1:k
                q[i] += r[i]
            end
            r * x + q * x
        end)),
        :rows_copied => (1305.0, :(begin r = M[1, :]; q = r; r[1] = 9.0; q * x + 100.0 * (r * x) end)),
        :rows_literal => (7.0, :(begin a = [M[1, :], M[2, :]]; sum(a[2]) end)),
        # Inside a closure or a comprehension, `r` can be another value than the row outside.
        :rows_shadowed => (132.0, :(begin
            r::row_vector[k] = M[1]
            g = (r, q) -> r[1] + 10.0 * rows(r) + 100.0 * rows(q)
            g(x, r) + sum([r * 2.0 for r in x]) + r * x
        end)),
        :rows_in_closure => (4.0, :(begin
            g = y -> begin
                r::row_vector[k]
                for i in 1:k
                    r[i] = y[i]
                end
                1.0 * rows(r)
            end
            g(x) + sum(M[1]')
        end)),
        :rows_in_tuple => (13.0, :(begin
            t = (M[1], M[2]); u = t
            append_row(t[1], t[2])[2, 1] + 10.0 * rows(u[1])
        end)),
        :rows_in_function => (21.0, :(begin sum((v -> v * sum(M[2])).(M[1])) end)),
        :rows_spread => (21.0, :(begin L = 2.0 * M; L[1:2] .= M[1]; L[2, 1] + 10.0 * L[1, 2] end)),
        :rows_reversed => (14.0, :(begin
            append_row(M[1, end:-1:1], M[2, end:-1:1])[2, 1] + 10.0 * rows(M[1, end:-1:1])
        end)),
        :rows_updated_in_place => (22.0, :(begin
            r = M[1, :]; r .+= 1.0
            q = M[2, :]; q .*= 2.0
            r * x + sum(q)
        end)),
        # Nor has an array of vectors under another name, or from a function or a closure.
        :rows_none_renamed => (222.0, :(begin
            out::vector[2, k]
            for i in 1:2
                out[i] = i * x
            end
            B = out; v = multiples(x)
            g = y -> begin
                own::vector[2, k]
                for i in 1:2
                    own[i] = i * y
                end
                1.0 * rows(own[2])
            end
            1.0 * rows(B[1]) + 10.0 * rows(v[1]) + 100.0 * g(x)
        end)),
        :rows_later_helper => (225.0, :(begin rows_block(x, M) end)),
    ])
end

"JAX holds an array of vectors as a matrix, so its type does not tell whether `A[1]` is a row."
@testitem "ReactiveKernels source tells arrays of vectors from matrices" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    using StanBlocks.stan
    @deffun @juliacompat multiples(x::vector[k])::vector[2, k] = begin
        out::vector[2, k]
        for i in 1:2
            out[i] = i * x
        end
        out
    end
    # One function whose methods give a matrix and an array of vectors.
    @deffun @juliacompat twice(x::vector[k])::vector[2, k] = multiples(x)
    @deffun @juliacompat twice(M::matrix[k, k])::matrix[k, k] = 2.0 * M
    # Functions that do not declare their argument, and do not mistake it for a matrix.
    @deffun @juliacompat first_entries(A)::real = begin
        s = 0.0
        for i in 1:2
            s += A[i][1] + sum(A[i] - A[1])
        end
        s
    end
    @deffun @juliacompat first_vector(A)::real = 1.0 * rows(to_vector(A[1]))
    # These take it for one, or hand it to one that does.
    @deffun @juliacompat first_rows(A)::real = 1.0 * rows(A[1])
    @deffun @juliacompat handed_on(A)::real = first_rows(A)
    @deffun @juliacompat count_vectors(A)::real = 1.0 * length(A)
    @deffun @juliacompat apply_to(f, A)::real = 1.0 * f(A)
    @deffun @juliacompat either_rows(A, B, s)::real = begin
        C = s > 0.0 ? A : B
        1.0 * rows(C[1])
    end
    @deffun @juliacompat inner_rows(A)::real = 1.0 * rows(A[1][1])
    @deffun @juliacompat first_two(A) = A[1:2]
    @deffun @juliacompat entry(A, i, j) = A[i, j]
    # An array of numbers is a matrix in Julia as well.
    @deffun @juliacompat corners(A::real[n, k])::real = A[1, 2] + A[2, 1]
    @deffun @juliacompat total(A::matrix[n, k])::real = sum(A)
    @deffun @juliacompat scaled_total(A::real[n, k], C::matrix[n, k])::real = total(A[1, 2] * C)
    @deffun @juliacompat scaled(v::vector[k])::real = dot_self(v)
    @deffun @juliacompat twice_scaled(A)::real = 2.0 * scaled(A)
    @deffun @juliacompat scaled(M::matrix[n, k])::real = sum(M)
    @deffun @juliacompat field_rows(p)::real = 1.0 * rows(p.a[1])
    @deffun @juliacompat part_rows(p)::real = 1.0 * rows(p[1][1])
    @deffun @juliacompat called_rows(f, x)::real = begin
        A = f(x)
        1.0 * rows(A[1])
    end
    @deffun @juliacompat halved(M::matrix[k, k])::matrix[k, k] = 0.5 * M
    @deffun @juliacompat given_row(f, M, x)::real = f(M)[1] * x
    # JAX would call the method for a matrix, which gives another value.
    @deffun @juliacompat first_sum(A)::real = 1.0 * sum(A[1])
    @deffun @juliacompat first_sum(M::matrix[n, k])::real = 100.0
    check_recorded_values([
        # Stan has another `A` and another `r` in each block.
        :arrays_in_separate_blocks => (440.0, :(begin
            s = 0.0
            for i in 1:2
                A::vector[2, k]; r::row_vector[k]
                A[1] = x; A[2] = i * x; r = M[i]
                s += rows(A[2]) + r * x
            end
            for i in 1:2
                A = 2.0 * M; r = 2.0 * x
                s += 10.0 * rows(A[1]) + 100.0 * rows(r)
            end
            s
        end)),
        :functions_as_arguments => (2.5, :(given_row(halved, M, x))),
        # Stan lifts `a` and `r` out of the first `if`, because the code behind it reads them.
        :names_out_of_branches => (13.0, :(begin
            if x[1] > 0.0
                a::real = 2.0; r::vector[k] = x
            else
                a = 3.0; r = 2.0 * x
            end
            if x[1] > 5.0
                a = 4.0
            elseif x[1] > 4.0
                a = 5.0
            end
            for i in 1:2
                r = r + x
            end
            2.0 * a + sum(r)
        end)),
        :arrays_of_numbers => (17.0, :(begin
            A::real[2, k]
            for i in 1:2, j in 1:2
                A[i, j] = i * M[i, j]
            end
            corners(A) + corners(rep_array(2.0, 2, 2)) + entry(A, 2, 1) - 1.0
        end)),
        # An entry of an array is a number, so what it is multiplied with stays a matrix.
        :entries_of_arrays => (29.0, :(begin
            A = rep_array(2.0, 2, 2); v = multiples(x)
            s = v[2][1]
            B = A[1, 2] * x * x'; C = to_vector(A[1]) * x'
            total(A[1, 2] * M) + total(s * M) + scaled_total(A, M) - 33.0 + rows(B[1]) + rows(C[1])
        end)),
        # Work that doubles with each level would not end here.
        :deep_expressions => (1.0, :(begin
            A = multiples(x)
            $(foldl((e, _) -> :(0.5 * ($e + x[1])), 1:24; init=:(A[1][1])))
        end)),
        :indices_as_arguments => (6.0, :(begin
            A = multiples(x)
            entry(A, 1, 2) + entry(A, 2, 2)
        end)),
        # A method that is defined later, and that a vector does not select.
        :methods_defined_later => (10.0, :(twice_scaled(x))),
        :arrays_by_method => (21.0, :(begin
            A = twice(M); B = twice(x)
            1.0 * rows(A[1]) + 10.0 * rows(B[1])
        end)),
        :arrays_in_closures => (222.0, :(begin
            f = A -> 1.0 * rows(A[1]); g = y -> multiples(y); h = () -> multiples(x)
            v = g(x)
            f(multiples(x)) + 10.0 * rows(v[1]) + 100.0 * rows(h()[1])
        end)),
        :arrays_beside_matrices => (121.0, :(begin
            (A, B) = (multiples(x), M)
            f = (D, i) -> D[i] * x
            C = append_array(A, A)
            1.0 * rows(B[1]) + 10.0 * rows(C[3]) + 20.0 * f(M, 1)
        end)),
        :arrays_of_matrices_renamed => (116.0, :(begin
            out::matrix[2, k, k]
            out[1] = M; out[2] = 2.0 * M
            B = out; w = B[:, 1]
            sum(w[2]) + 10.0 * (B[1, 2] * x)
        end)),
        :arrays_declared => (22.0, :(begin
            t = (; a = multiples(x), b = M)
            A::vector[2, k] = t.a
            1.0 * rows(A[1]) + 10.0 * A[2][1]
        end)),
        :arrays_not_mistaken => (24.0, :(begin
            A = multiples(x)
            first_entries(A) + 10.0 * first_vector(A) - 2.0 + first_rows(M) - first_rows(2.0 * M)
        end)),
    ])
    @deffun @juliacompat new_method(M::matrix[k, k])::matrix[k, k] = 2.0 * M
    held = "a tuple that holds an array of vectors is passed to a function that can take the array for a matrix"
    passed, read = "an array of vectors is passed to a function that takes the argument for a matrix",
        "a row is read from a value that can be a matrix or an array of vectors here"
    counted = "`length` is given a value that can be a matrix or an array of vectors here"
    for (name, message, body) in [
        (:refused_undeclared, passed, :(first_rows(multiples(x)))),
        (:refused_handed_on, passed, :(handed_on(multiples(x)))),
        (:refused_either, passed, :(either_rows(multiples(x), multiples(x), x[1]))),
        (:refused_unknown_closure, passed, :(begin f = A -> 1.0 * rows(A[1]); g = f; g(multiples(x)) end)),
        (:refused_part, held, :(part_rows((multiples(x), x)))),
        (:refused_named_part, held, :(part_rows((; a = multiples(x), b = x)))),
        (:refused_field, held, :(field_rows((; a = multiples(x), b = x)))),
        (:refused_three_dimensions, passed, :(begin
            out::vector[2, 2, k]
            for i in 1:2, j in 1:2
                out[i, j] = i * j * x
            end
            inner_rows(out)
        end)),
        (:refused_called, read, :(called_rows(multiples, x))),
        (:refused_tuple, read, :(begin t = (multiples(x), M); 1.0 * rows(t[1][1]) end)),
        (:refused_branch, read, :(begin A = M; if x[1] > 0.0; A = multiples(x); end; 1.0 * rows(A[1]) end)),
        # In Stan the closure's `A` is a variable of its own.
        (:refused_in_closure, read, :(begin
            s = 0.0
            if x[1] > 5.0
                A::matrix[k, k] = M; s += A[1] * x
            end
            g = y -> begin A = multiples(y); 1.0 * rows(A[1]) end
            s + g(x)
        end)),
        (:refused_slice, passed, :(begin B = first_two(multiples(x)); 1.0 * rows(B[1]) end)),
        (:refused_method, "a function that has a method for a matrix as well", :(first_sum(multiples(x)) - 1.0)),
        (:refused_loop, "a loop runs over the entries of an array of vectors", :(sum([v[1] for v in multiples(x)]) - 1.0)),
        # The source holds an array of vectors as a matrix, whose `length` is another one.
        (:refused_length, counted, :(1.0 * length(multiples(x)))),
        (:refused_length_later, counted, :(begin A = multiples(x); 1.0 * length(A) end)),
        (:refused_length_handed_on, counted, :(count_vectors(multiples(x)))),
        (:refused_length_field, counted, :(begin t = (; a = multiples(x), b = M); 1.0 * length(t.a) end)),
        (:refused_length_slice, counted, :(begin A = multiples(x); 1.0 * length(A[1:2]) end)),
        (:refused_length_rows, counted, :(begin
            A::row_vector[2, k]
            A[1] = x'; A[2] = 2.0 * x'
            1.0 * length(A)
        end)),
        (:refused_length_rows_handed_on, counted, :(begin
            A::row_vector[2, k]
            A[1] = x'; A[2] = 2.0 * x'
            count_vectors(A)
        end)),
        (:refused_length_as_function, counted, :(begin
            A::row_vector[2, k]
            A[1] = x'; A[2] = 2.0 * x'
            apply_to(length, A)
        end)),
        (:refused_length_assigned_again, counted, :(begin A::matrix[k, k] = M; A = multiples(x); 1.0 * length(A) end)),
        (:refused_length_renamed, counted, :(begin
            A::row_vector[2, k]
            A[1] = x'; A[2] = 2.0 * x'
            h = length
            1.0 * h(A)
        end)),
        (:refused_new_method, "`new_method`, or a function it calls, has another method since this function was defined",
            :(begin A = new_method(x); 1.0 * rows(A[1]) end)),
        (:refused_later, read, :(begin A = multiples_later(x); 1.0 * rows(A[1]) end)),
    ]
        @eval @deffun @juliacompat $name(x::vector[k], M::matrix[k, k])::real = $body
        kernel = Symbol(name, :_kernel)
        @eval @kernel $kernel(x::Vector{Float64}, M::Matrix{Float64}) = begin
            result = $name(x, M)
            return result
        end
        name === :refused_new_method && @eval @deffun @juliacompat new_method(x::vector[k])::vector[2, k] = multiples(x)
        name === :refused_later && @eval @deffun @juliacompat multiples_later(x::vector[k])::vector[2, k] = multiples(x)
        @testset "$name" begin
            @test Base.invokelatest(getglobal(@__MODULE__, name), x, M) === 2.0
            @test_throws message Base.invokelatest(jax_source, getglobal(@__MODULE__, kernel); have=(:x, :M), want=:result)
        end
    end
end

"""
`for v in out` goes through the vectors of an array of vectors, and each round has its own
copy of one. JAX refuses the loop; the NumPy code that prepares data runs it. An array of
matrices is one array there, whose loop would go through its numbers, so both refuse it.
"""
@testitem "ReactiveKernels source loops over the entries of an array" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    @deffun begin
        @juliacompat multiples(x::vector[k])::vector[2, k] = begin
            out::vector[2, k]
            out[1] = x
            out[2] = 2.0 * x
            out
        end
        @juliacompat doubled(x::vector[k])::vector[k] = 2.0 * x
        @juliacompat products(x::vector[k])::matrix[2, k, k] = begin
            out::matrix[2, k, k]
            out[1] = x * x'
            out[2] = 2.0 * (x * x')
            out
        end
    end
    check_recorded_values([
        :loop_read => (3.0, :(begin a = multiples(x); s = 0.0; for e in a; s += e[1]; end; s end)),
        :loop_written => (10.0, :(begin a = multiples(x); s = 0.0; for e in a; a[1, 1] = 9.0; a[2, 1] = 9.0; s += e[1]; end; s end)),
        :loop_own_write => (25.0, :(begin a = multiples(x); s = 0.0; for e in a, i in 1:2; e[i] = 9.0; s += e[2]; end; s + a[1, 1] end)),
        :loop_written_nested => (12.0, :(begin a = multiples(x); s = 0.0; for e in a, i in 1:2; a[1, i] = 9.0; s += e[2]; end; s end)),
        # The array comes from a function, so only its type tells what the loop goes through.
        :loop_result => (11.0, :(begin v = doubled(x); s = 0.0; for e in v; v[2] = 9.0; s += e; end; s end)),
    ]; host=true, jax=false)
    # JAX refuses that write as long as the array's type is not declared. A loop over anything
    # but the array's own name would miss the write there without a word, and give 6.0.
    @test_throws "writes into an array" jax_source(loop_result_kernel; have=(:x, :M), want=:result)
    check_recorded_values([
        :loop_result_read => (6.0, :(begin v = doubled(x); s = 0.0; for e in v; s += e; end; s end)),
        :loop_result_declared => (11.0, :(begin v::vector[k] = doubled(x); s = 0.0; for e in v; v[2] = 9.0; s += e; end; s end)),
        :loop_numbers => (10.0, :(begin v = 1.0 * x; s = 0.0; for e in v; v[1] = 9.0; v[2] = 9.0; s += e; end; s end)),
    ]; host=true)
    for (name, value, body) in (
            (:loop_counted, 2.0, :(begin a = products(x); s = 0.0; for A in a; s += 1.0; end; s end)),
            (:loop_collected, 6.0, :(begin a = products(x); sum([A[1, 2] for A in a]) end)))
        @eval @deffun @juliacompat $name(x::vector[k])::real = $body
        kernel = Symbol(name, :_kernel)
        @eval @kernel $kernel(x::Vector{Float64}, scale::Float64) = begin
            value = $name(x)
            result = scale * value
            return result
        end
        @testset "$name" begin
            @test Base.invokelatest(getglobal(@__MODULE__, name), x) === value
            for data in ((), (:x,))
                @test_throws "a loop runs over the entries of an array of vectors or matrices" Base.invokelatest(
                    jax_source, getglobal(@__MODULE__, kernel); have=(:x, :scale), want=:result, data)
            end
        end
    end
end

"""
`for m in a[1]` over an entry of an array of vectors goes through the entry itself, so later
rounds see what the body writes into `a`. The recorded source holds `a` as a matrix, whose
row `a[1]` is a new vector: JAX and NumPy missed the write (todo 1q36p6t).
"""
@testitem "ReactiveKernels source reads the entry a loop goes through in each round" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    @deffun @juliacompat multiples(x::vector[k])::vector[2, k] = begin
        out::vector[2, k]
        out[1] = x
        out[2] = 2.0 * x
        out
    end
    on_entries(loop) = :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; s = 0.0; j = 1; $loop; s end)
    check_recorded_values([name => (value, on_entries(loop)) for (name, value, loop) in (
        (:entry_read, 3.0, :(for m in a[1]; s += m; end)),
        (:entry_written, 10.0, :(for m in a[1]; a[1, 2] = 9.0; s += m; end)),
        (:entry_own_write, 20.0, :(for m in a[1]; a[1, 2] = 9.0; m = 2.0 * m; s += m; end)),
        (:entry_by_name, 10.0, :(for m in a[j]; j = 2; a[1, 2] = 9.0; s += m; end)),
        (:entry_inner, 21.0, :(for i in 1:2, m in a[i]; a[i, 2] = 9.0; s += m; end)),
        (:entry_outer, 30.0, :(for m in a[1], i in 1:2; a[1, 2] = 9.0; s += i * m; end)),
        (:entry_break, 10.0, :(for m in a[1]; a[1, 2] = 9.0; s += m; if s > 5.0; break; end; end)),
        # A new vector in its place: the loop goes on through the old one.
        (:entry_stored, 3.0, :(for m in a[1]; a[1] = 3.0 * x; s += m; end)),
        # `a[j]` is another entry than `a[j - 1]`, so the loop does not see its writes.
        (:entry_beside, 3.0, :(begin j = 2; for m in a[j - 1]; a[j] = m * x; a[j, 1] = 2.0; s += m; end; end)),
        (:entry_before, 3.0, :(for i in 2:2, m in a[i - 1]; a[i] = m * x; a[i, 1] = 2.0; s += m; end)))]; host=true)
    # The value of an updated entry reads what the rounds before it wrote.
    check_recorded_values([:entry_updated => (62.0, :(begin w = 1.0 * x; for i in 1:k; w[i] += sum(w[1:i]); end; w[1] + 10.0 * w[2] end))]; host=true)
    check_recorded_values([
        :entry_zipped => (19.0, on_entries(:(for (d, m) in zip(x, a[1]); a[1, 2] = 9.0; s += d * m; end))),
        # A row of a matrix is a copy.
        :entry_of_matrix => (3.0, :(begin L = x * x'; s = 0.0; for m in L[1]; L[1, 2] = 9.0; s += m; end; s end)),
        :entry_of_result => (10.0, :(begin a = multiples(x); s = 0.0; for m in a[1]; a[1, 2] = 9.0; s += m; end; s end)),
        # The numbers of a matrix, column by column, are read when the loop reaches them.
        :matrix_written => (14.0, :(begin M = x * x'; s = 0.0; for m in M; M[2, 2] = 9.0; s += m; end; s end)),
        :matrix_order => (321.0, :(begin M = rep_matrix(1.0, 3, 1); M[2, 1] = 2.0; M[3, 1] = 3.0; s = 0.0; p = 1.0; for m in M; s += p * m; p *= 10.0; end; s end)),
    ]; host=true, jax=false)
    @eval @deffun @juliacompat entry_mixed(x::vector[k])::real = $(on_entries(:(for m in a[1]; a[1, 2] = 9.0; a[1] = 3.0 * x; s += m; end)))
    @kernel entry_mixed_kernel(x::Vector{Float64}) = begin
        result = entry_mixed(x)
        return result
    end
    @test entry_mixed(x) === 10.0
    # The Python function stops with this message, whatever it is given.
    @test occursin(r"\n    raise ValueError\(\"[^\n]*Give the loop a variable of its own", string(jax_source(entry_mixed_kernel; have=(:x,), want=:result)))
end

"""
Stan assigns by value: after `e = v`, a write to `e[1]` leaves `v` as it is. Julia, and
ReactiveKernels with it, gives the array a second name, so the recorded source copies
where one of the two is written later.
"""
@testitem "ReactiveKernels source assigns by value as Stan does" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    using StanBlocks.stan
    @deffun @juliacompat multiples(x::vector[k])::vector[2, k] = begin
        out::vector[2, k]
        for i in 1:2
            out[i] = i * x
        end
        out
    end
    @deffun @juliacompat with_first(v::vector[k], a::real)::vector[k] = begin
        w = v
        w[1] = a
        w
    end
    @deffun @juliacompat same_value(v) = v
    @deffun @juliacompat value_twice(v) = (v, v)
    @deffun @juliacompat any_entries(a::anything[n])::real = begin
        b = a; s = 0.0
        for i in 1:2
            e = b[1]; b[1] = 2.0 * e; s += e[1]
        end
        s
    end
    check_recorded_values([
        :copied_then_written => (51.0, :(begin v = 1.0 * x; e = v; e[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :written_after_copy => (15.0, :(begin v = 1.0 * x; e = v; v[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :copied_twice => (511.0, :(begin v = 1.0 * x; e = v; g = e; g[1] = 5.0; v[1] + 10.0 * e[1] + 100.0 * g[1] end)),
        :updated_entry => (61.0, :(begin v = 1.0 * x; e = v; e[1] += 5.0; v[1] + 10.0 * e[1] end)),
        :copied_matrix => (72.0, :(begin A = 1.0 * M; B = A; B[1, 2] = 7.0; A[1, 2] + 10.0 * B[1, 2] end)),
        :written_column => (23.0, :(begin A = 1.0 * M; B = A; B[:, 1] = x; A[2, 1] + 10.0 * B[2, 1] end)),
        :copied_array => (51.0, :(begin a = multiples(x); b = a; b[1] = 5.0 * x; a[1, 1] + 10.0 * b[1, 1] end)),
        :array_literal => (51.0, :(begin v = 1.0 * x; a = [v, 2.0 * x]; v[1] = 5.0; a[1, 1] + 10.0 * v[1] end)),
        :copied_argument => (51.0, :(begin e = x; e[1] = 5.0; x[1] + 10.0 * e[1] end)),
        :copied_in_function => (91.0, :(begin v = 1.0 * x; w = with_first(v, 9.0); v[1] + 10.0 * w[1] end)),
        :transposed_vector => (5.0, :(begin v = 1.0 * x; r = v'; v[1] = 5.0; r * x end)),
        :transposed_matrix => (35.0, :(begin A = 1.0 * M; B = A'; A[2, 1] = 5.0; A[2, 1] + 10.0 * B[1, 2] end)),
        :chosen_in_branch => (531.0, :(begin v = 1.0 * x; w = 3.0 * x; e = x[1] > 5.0 ? v : w; e[1] = 5.0; v[1] + 10.0 * w[1] + 100.0 * e[1] end)),
        :assigned_in_branch => (51.0, :(begin v = 1.0 * x; e = 2.0 * x; if x[1] > 0.0; e = v; end; e[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :value_of_block => (51.0, :(begin v = 1.0 * x; e = begin; w = 2.0 * v; v; end; e[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :carried_through_loop => (74.0, :(begin
            old = 1.0 * x
            new = 1.0 * x
            for i in 1:3
                old = new
                new[1] = old[1] + old[2]
                new[2] = old[1]
            end
            old[1] + 10.0 * new[1]
        end)),
        :kept_in_loop => (132.0, :(begin A = 1.0 * M; before = A; for i in 1:2; A[i, 1] = before[1, 1] + i; end; A[1, 1] + 10.0 * A[2, 1] + 100.0 * before[1, 1] end)),
        :part_of_tuple => (51.0, :(begin v = 1.0 * x; t = (v, 2.0); v[1] = 5.0; t[1][1] + 10.0 * v[1] end)),
        :nested_tuple => (51.0, :(begin v = 1.0 * x; t = ((v, 1.0), 2.0); v[1] = 5.0; t[1][1][1] + 10.0 * v[1] end)),
        :read_from_tuple => (151.0, :(begin v = 1.0 * x; t = (v, 2.0); e = t[1]; e[1] = 5.0; v[1] + 10.0 * e[1] + 100.0 * t[1][1] end)),
        :read_from_record => (151.0, :(begin v = 1.0 * x; t = (a=v, b=2.0); e = t.a; e[1] = 5.0; v[1] + 10.0 * e[1] + 100.0 * t.a[1] end)),
        :named_after_local => (51.0, :(begin v = 1.0 * x; t = (; v, b=2.0); v[1] = 5.0; t.v[1] + 10.0 * v[1] end)),
        :only_written_part => (251.0, :(begin v = 1.0 * x; w = 2.0 * x; t = (v, w); (a, b) = t; a[1] = 5.0; t[1][1] + 10.0 * a[1] + 100.0 * b[1] end)),
        :taken_apart => (351.0, :(begin v = 1.0 * x; n = 3.0; (a, m) = (v, n); a[1] = 5.0; v[1] + 10.0 * a[1] + 100.0 * m end)),
        :taken_from_tuple => (151.0, :(begin v = 1.0 * x; t = (v, 2.0 * x); (a, b) = t; a[1] = 5.0; v[1] + 10.0 * a[1] + 100.0 * t[1][1] end)),
        :twice_in_tuple => (151.0, :(begin v = 1.0 * x; (a, b) = (v, v); a[1] = 5.0; v[1] + 10.0 * a[1] + 100.0 * b[1] end)),
        # A slice taken from a copy, which is written afterwards.
        :slice_of_copy => (91.0, :(begin y = x; h = y[1:2]; y[1] = 9.0; h[1] + 10.0 * y[1] end)),
        :row_of_copy => (91.0, :(begin B = M; r = B[1]; B[1, 1] = 9.0; r[1] + 10.0 * B[1, 1] end)),
        :column_of_copy => (91.0, :(begin B = M; c = B[:, 1]; B[1, 1] = 9.0; c[1] + 10.0 * B[1, 1] end)),
        :reshaped_copy => (91.0, :(begin y = to_vector(M); A = to_matrix(y, 2, 2); y[1] = 9.0; A[1, 1] + 10.0 * y[1] end)),
        :slice_in_tuple => (91.0, :(begin y = x; (h, g) = (y[1:2], 1.0); y[1] = 9.0; h[1] * g + 10.0 * y[1] end)),
        # An entry of an array of vectors, where that array is written.
        :entry_replaced => (51.0, :(begin a = multiples(x); e = a[1]; a[1] = 5.0 * x; e[1] + 10.0 * a[1, 1] end)),
        :entry_in_loop => (3.0, :(begin a = multiples(x); s = 0.0; for i in 1:2; e = a[i]; a[i] = 0.0 * x; s += e[1]; end; s end)),
        :entries_swapped => (12.0, :(begin a = multiples(x); for i in 1:1; e = a[1]; a[1] = a[2]; a[2] = e; end; a[1, 1] + 10.0 * a[2, 1] end)),
        :entry_as_size => (3.0, :(begin p = [1, 2]; q = p; p[1] = 2; n = q[2]; s = 0.0; for i in 1:n; s += x[i]; end; s end)),
        # A function can hand back the array it was given, or one it reads from outside.
        :handed_back => (3.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; e = same_value(v); v[1] = v[1] + 1.0; s += e[1]; end; s end)),
        :handed_back_twice => (2.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; (a, b) = value_twice(v); a[1] = 5.0; s += b[1]; end; s end)),
        :handed_back_locally => (3.0, :(begin v = 1.0 * x; g = u -> u; s = 0.0; for i in 1:2; e = g(v); v[1] = v[1] + 1.0; s += e[1]; end; s end)),
        :handed_back_renamed => (3.0, :(begin v = 1.0 * x; g = i -> v; h = g; s = 0.0; for i in 1:2; e = h(1); v[1] = v[1] + 1.0; s += e[1]; end; s end)),
        :handed_back_directly => (3.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; e = (j -> v)(1); v[1] = v[1] + 1.0; s += e[1]; end; s end)),
        :reshaped => (3.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; e = reshape(v, 2, 1); v[1] = v[1] + 1.0; s += e[1, 1]; end; s end)),
        # `anything[n]` can be an array of vectors.
        :any_entries => (3.0, :(any_entries([1.0 * x, 2.0 * x]))),
        :read_from_outside => (51.0, :(begin v = 1.0 * x; g = i -> v; e = g(1); e[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :outside_written => (15.0, :(begin v = 1.0 * x; g = i -> v; e = g(1); v[1] = 5.0; v[1] + 10.0 * e[1] end)),
        :converted => (3.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; e = to_vector(v); v[1] = v[1] + 1.0; s += e[1]; end; s end)),
        :typed_row => (11.0, :(begin v = 1.0 * x; s = 0.0; for i in 1:2; r::row_vector[k] = v'; v[1] = v[1] + 1.0; s += r * x; end; s end)),
        # `.*=` and the like write into the array too, and Julia's method agrees.
        :dotted_update => (309.0, :(begin v = 1.0 * x; e = v; v .*= 3.0; sum(v) + 100.0 * sum(e) end)),
        :dotted_row => (310.0, :(begin r = M[1, :]; e = r; r .+= M[2, :]; sum(r) + 100.0 * sum(e) end)),
        :dotted_loop => (8.0, :(begin v = x; s = 0.0; for i in 1:2; e = v; v .+= 1.0; s += sum(e); end; s end)),
        # A name that also holds an array elsewhere can hold a number or a tuple here.
        :holds_number => (18.0, :(begin s = 0.0; for i in 1:2; w = 1.0 * x; w[1] = 5.0; s += w[1]; end; for i in 1:2; w = 2.0; z = w; s += z * z; end; s end)),
        :holds_tuple => (10.0, :(begin s = 0.0; for i in 1:2; w = 1.0 * x; w[1] = 3.0; s += w[1]; end; for i in 1:2; w = (x, 2.0); u = w; s += u[1][1] * u[2]; end; s end)),
        :takes_nested_apart => (325.0, :(begin t = ((1.0 * x, 2.0), 3.0); ((a, m), b) = t; a[1] = 5.0; a[1] + 10.0 * m + 100.0 * b end)),
    ]; host=true)
    # Without such a write the source stays as it is written.
    @deffun @juliacompat never_written(x::vector[k])::real = begin
        v = 1.0 * x
        e = v
        w = 2.0 * x
        w[1] = 3.0
        w[2] += 1.0
        t = (e, 3.0)
        (a, b) = t
        v[1] + e[1] + w[1] + a[1] + b
    end
    recorded(f, T) = string(StanBlocks.stan._deffun_julia_source(which(f, T).sig)[3])
    @test !occursin("copy", recorded(never_written, Tuple{Vector{Float64}}))
    # Nor is a number read from a vector copied.
    @deffun @juliacompat running_sum(x::vector[k])::vector[k] = begin
        out = 1.0 * x
        for i in 2:k
            before = out[i-1]
            out[i] += before
        end
        out
    end
    @test !occursin("copy", recorded(running_sum, Tuple{Vector{Float64}}))
    @test occursin("copy", recorded(with_first, Tuple{Vector{Float64},Float64}))
end

"""
A function with keywords has no recorded source: ReactiveKernels translates its compiled
code, where a call of another `@juliacompat` function, or of a function it is given, asks no
question that has no translation.
"""
@testitem "ReactiveKernels translates functions with keywords" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    using ReactiveKernelsCpp: cpp_source
    @deffun @juliacompat begin
        keyword_sum(r)::real = begin sum(r) end
        keyword_double(r) = begin 2.0 * r end
        keyword_scaled(x::vector[n]; a = 2.0)::real = begin a * sum(x) end
        keyword_calling(x::vector[n]; a = 2.0)::real = begin a * keyword_sum(x) end
        keyword_undeclared(x::vector[n]; a = 2.0)::real = begin a * sum(keyword_double(x)) end
        keyword_dotted(x::vector[n]; a = 2.0)::real = begin a * sum(keyword_double.(x)) end
        keyword_mapped(x::vector[n]; a = 2.0)::real = begin a * sum(jmap(keyword_double, x)) end
        keyword_given(f, x::vector[n]; a = 2.0)::real = begin a * f(x) end
        keyword_function(x::vector[n]; f = keyword_sum)::real = begin 3.0 * f(x) end
        keyword_row(x::vector[n]; a = 2.0)::real = begin a * (keyword_double(rep_row_vector(1.0, n)) * x) end
        keyword_product(x::vector[n]; a = 2.0)::real = begin v = a * x; sum(v * a) end
        keyword_quotient(x::vector[n]; v = x / 2.0)::real = begin sum(v) end
        keyword_negative(x::vector[n]; v = -x)::real = begin sum(v) end
        keyword_matrix(x::vector[n]; a = 2.0)::real = begin M = rep_matrix(a, n, n); sum(M * x) end
        keyword_own(x::vector[n]; v = keyword_double(x))::real = begin sum(v) end
    end
    check_recorded_values([
        :with_keyword => (6.0, :(begin keyword_scaled(x) end)),
        :keyword_calls => (6.0, :(begin keyword_calling(x) end)),
        :keyword_calls_undeclared => (12.0, :(begin keyword_undeclared(x) end)),
        :keyword_calls_dotted => (12.0, :(begin keyword_dotted(x) end)),
        :keyword_calls_mapped => (12.0, :(begin keyword_mapped(x) end)),
        :keyword_calls_given => (6.0, :(begin keyword_given(keyword_sum, x) end)),
        :keyword_is_function => (9.0, :(begin keyword_function(x) end)),
        :keyword_calls_row => (12.0, :(begin keyword_row(x) end)),
        :keyword_multiplies => (12.0, :(begin keyword_product(x) end)),
        :keyword_divides => (1.5, :(begin keyword_quotient(x) end)),
        :keyword_negates => (-3.0, :(begin keyword_negative(x) end)),
        :keyword_multiplies_matrix => (12.0, :(begin keyword_matrix(x) end)),
        :keyword_default_calls => (6.0, :(begin keyword_own(x) end)),
    ])
    @kernel keyword_in_cpp(x::Vector{Float64}) = begin
        result = keyword_calling(x)
        return result
    end
    @test occursin("double kernel(", string(cpp_source(keyword_in_cpp; want=:result)))
    # C++ has no tuple that holds an array, so an operator or one's own function takes its arguments by name.
    for f in (:keyword_product, :keyword_quotient, :keyword_negative, :keyword_matrix, :keyword_undeclared, :keyword_own)
        name = Symbol(f, :_in_cpp)
        @eval @kernel $name(x::Vector{Float64}) = begin
            result = $f(x)
            return result
        end
        source = string(Base.invokelatest(cpp_source, getglobal(@__MODULE__, name); want=:result))
        @test occursin("double kernel(", source)
    end
end

"""
A function that the author defines under a name of Stan's or Base's is the one that a translated
body calls, and Stan's where that one doesn't take the arguments (todo 0rlb15d).
"""
@testitem "ReactiveKernels source calls one's own function under a name of Stan's" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    using ReactiveKernelsCpp: cpp_source
    @deffun @juliacompat begin
        square(v::vector[k])::vector[k] = begin 3.0 * v end
        exp(v::vector[k])::vector[k] = begin 8.0 * v end
        reverse(v::vector[k])::vector[k] = begin 2.0 * v end
        inv(v::real)::real = begin 10.0 * v end
        cumulative_sum(v::vector[k])::vector[k] = begin square(v) + v end
        @inline inv_logit(v::vector[k]) = begin 7.0 * v end
        own_for_cpp(x::vector[k])::real = begin sum(square(x)) + square(x[2]) + sum(exp(x)) + sum(inv.(x)) + sum(cumulative_sum(x)) + sum(inv_logit(x)) end
    end
    bodies = [
        :own_vector => (9.0, :(begin sum(square(x)) end)),
        :own_beside_stan => (13.0, :(begin sum(square(x)) + square(x[2]) end)),
        :own_not_for_row => (5.0, :(begin sum(square(x')) end)),
        :own_of_base => (24.0, :(begin sum(exp(x)) end)),
        :own_reverse => (42.0, :(begin v = reverse(x); v[1] + 10.0 * v[2] end)),
        :own_dotted => (30.0, :(begin sum(inv.(x)) end)),
        :own_not_for_entries => (5.0, :(begin sum(square.(x)) end)),
        :own_in_own => (12.0, :(begin sum(cumulative_sum(x)) end)),
        :own_inline => (21.0, :(begin sum(inv_logit(x)) end)),
        :own_as_value => (9.0, :(begin h = square; sum(h(x)) end)),
    ]
    check_recorded_values(bodies; host=true)
    @kernel own_in_cpp(x::Vector{Float64}) = begin
        result = own_for_cpp(x)
        return result
    end
    @test own_for_cpp(x) == 100.0
    @test occursin("double kernel(", string(cpp_source(own_in_cpp; want=:result)))
end

"""
A body that is defined before one's own `square` and `exp` keeps Stan's, in the Julia method and in
the source that ReactiveKernels gets (todo 0pooczp).
"""
@testitem "ReactiveKernels source keeps Stan's function where one's own comes later" tags=[:reactivekernels] setup=[RecordedSourceValues] begin
    bodies = [
        :late_dotted => (5.0, :(begin sum(square.(x)) end)),
        :late_called => (4.0, :(begin square(x[2]) end)),
        # One's own gives 0. JAX rounds `exp(1.0)` differently.
        :late_dotted_base => (2.0, :(begin sum(exp.(0.0 * x)) end)),
        :late_called_base => (1.0, :(begin exp(0.0 * x[1]) end)),
    ]
    late = :(@deffun @juliacompat begin
        square(v::real)::real = begin 100.0 * v end
        exp(v::real)::real = begin 1000.0 * v end
    end)
    check_recorded_values(bodies; host=true, before_values=() -> Core.eval(@__MODULE__, late))
end

"The C++ target has no transposed vectors, so a row stays a plain vector where that is enough."
@testitem "ReactiveKernels source reads matrix rows for C++" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsCpp
    for (name, body) in [
        :cpp_row_sum => :(sum(A[1, :])),
        :cpp_row_local => :(begin w = A[1, :]; w[1] end),
        :cpp_row_stored => :(begin w = 2.0 * x; w[1:2] = A[1, :]; w[1] end),
        :cpp_row_dotted => :(sum(exp.(A[1, :]))),
        :cpp_row_scaled => :(begin r = 2.0 * A[1, :]; r[1] + sum(r) end),
        :cpp_row_updated => :(begin r = A[1, :]; r .+= 1.0; r += A[2, :]; sum(r) end),
        :cpp_same_block => :(begin w = cpp_later(x); w[1] end),
    ]
        kernel = Symbol(name, :_kernel)
        @eval @deffun begin
            @juliacompat $name(x::vector[k])::real = begin
                A = rep_matrix(1.0, k, k)
                A[1, 1] = x[2]
                $body
            end
            @juliacompat cpp_later(x::vector[k])::vector[k] = begin
                2.0 * x
            end
        end
        @eval @kernel $kernel(x::Vector{Float64}) = begin
            result = $name(x)
            return result
        end
        @testset "$name" begin
            source = string(Base.invokelatest(cpp_source, getglobal(@__MODULE__, kernel); want=:result))
            @test occursin("double kernel(", source)
        end
    end
end

@testitem "ReactiveKernels matrix mapping preserves host inputs and rejects padding" tags=[:reactivekernels] begin
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat source_exponential(x) = matrix_exp(x)
    @kernel matrix_product(A::Matrix{Float64}, v::Vector{Float64}, scale::Float64) = begin
        E = source_exponential(A)
        result = scale * sum(E * v)
        return result
    end
    @kernel padded_matrix(rows::Vector{Vector{Float64}}) = begin
        cells = plate(rows) do x
            E = source_exponential(x * x')
            sum(E)
        end
        result = sum(cells)
        return result
    end
    @test_throws r"unpadded dense matrix" jax_source(padded_matrix;
        have=(:rows,), want=:result)
    device = jax_source(matrix_product; have=(:A, :v, :scale), want=:result)
    host = jax_source(matrix_product; have=(:A, :v, :scale), want=:result,
        data=(:A, :v))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check matrix host preparation"
    else
        mktempdir() do dir
            write(joinpath(dir, "matrix.py"), device)
            write(joinpath(dir, "host_matrix.py"), host)
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            from scipy.linalg import expm
            import matrix, host_matrix
            for n in (2, 3):
                A, v = -np.diag(np.arange(1., n + 1)), np.arange(2., n + 2)
                expected = 2. * np.sum(expm(A) @ v)
                np.testing.assert_allclose(jax.jit(matrix.kernel)(A=jnp.asarray(A), v=jnp.asarray(v), scale=2.), expected, rtol=1e-10)
                gradient = jax.grad(lambda a: matrix.kernel(A=a, v=jnp.asarray(v), scale=2.))(jnp.asarray(A))
                numerical = np.empty_like(A)
                for i in range(n):
                    for j in range(n):
                        delta = np.zeros_like(A)
                        delta[i, j] = 1e-6
                        numerical[i, j] = np.sum((expm(A + delta) - expm(A - delta)) @ v) / 1e-6
                np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-8)
                before_A, before_v = A.copy(), v.copy()
                prepared = host_matrix.prepare_data(A=A, v=v)
                assert all(isinstance(value, (np.ndarray, np.generic, float, int)) for value in prepared.values())
                np.testing.assert_array_equal(A, before_A)
                np.testing.assert_array_equal(v, before_v)
                np.testing.assert_allclose(host_matrix.kernel(scale=2., **prepared), expected, rtol=1e-10)
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels translates Stan's log_sum_exp" tags=[:reactivekernels] begin
    # Snag `jax-source-has-n-a3964196`: the Julia twin's special cases are
    # branches, so `jax_source` refused any helper calling `log_sum_exp`.
    using ReactiveKernels, ReactiveKernelsJAX
    @deffun @juliacompat begin
        source_log_sum_exp(x::real, y::real)::real = log_sum_exp(x, y)
        source_log_sum_exp(v::vector[n])::real = log_sum_exp(v)
        source_log_sum_exp(u::vector[n], v::vector[n])::vector[n] = log_sum_exp(u, v)
        source_soft_maximum(x::real, a::real, s::real)::real = s * log_sum_exp(x / s, a / s)
    end
    @kernel lse_pair(x::Float64, y::Float64) = begin
        result = source_log_sum_exp(x, y)
        return result
    end
    @kernel lse_vector(v::Vector{Float64}) = begin
        result = source_log_sum_exp(v)
        return result
    end
    @kernel lse_elementwise(u::Vector{Float64}, v::Vector{Float64}) = begin
        result = source_log_sum_exp(u, v)
        return result
    end
    @kernel lse_cells(x::Vector{Float64}, a::Vector{Float64}, s::Float64) = begin
        result = sum(source_soft_maximum.(x, a, s))
        return result
    end
    @kernel lse_rows(rows::Vector{Vector{Float64}}) = begin
        cells = plate(rows) do x
            source_log_sum_exp(x)
        end
        result = sum(cells)
        return result
    end
    sources = Dict(name => string(src) for (name, src) in (
        "lse_pair" => jax_source(lse_pair; have=(:x, :y), want=:result),
        "lse_pair_host" => jax_source(lse_pair; have=(:x, :y), want=:result, data=(:x, :y)),
        "lse_vector" => jax_source(lse_vector; have=(:v,), want=:result),
        "lse_elementwise" => jax_source(lse_elementwise; have=(:u, :v), want=:result),
        "lse_cells" => jax_source(lse_cells; have=(:x, :a, :s), want=:result),
        "lse_rows" => jax_source(lse_rows; have=(:rows,), want=:result, data=(:rows,))))
    @test occursin("_rk_logaddexp", sources["lse_pair"])
    @test occursin("_rk_logsumexp", sources["lse_vector"])

    # Expected values are the Julia twin's, Stan Math's special cases included.
    py(x::Real) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : repr(Float64(x))
    py(x::AbstractVector) = "[" * join(py.(x), ", ") * "]"
    py(x::AbstractString) = x
    pairs = [(1.0, 2.0), (2.0, 1.0), (0.5, 0.5), (-Inf, 3.0), (3.0, -Inf), (-Inf, -Inf),
             (Inf, Inf), (Inf, 1.0), (NaN, 1.0), (1.0, NaN), (-800.0, -801.0), (700.0, 710.0)]
    vectors = [[1.0, 2.0, 3.0], Float64[], [-Inf, -Inf], [Inf, 1.0], [-Inf, 0.0],
               [NaN, 1.0], [-1000.0, -1000.5]]
    u, v = [1.0, -Inf, 0.5, 40.0], [2.0, 3.0, 0.5, -Inf]
    x, a, s = [0.1, 0.4, 2.0], [0.0, 1.5, 30.0], 0.2
    rows = [[0.5], [1.0, 2.0, 3.0], [-1.0, 0.25]]
    for (p, q) in pairs
        @test isequal(source_log_sum_exp(p, q), StanBlocks._julia_log_sum_exp(p, q))
    end
    @test source_log_sum_exp(u, v) == StanBlocks._julia_log_sum_exp.(u, v)
    expected = (
        pairs = "[" * join(("($(py(p)), $(py(q)), $(py(source_log_sum_exp(p, q))))"
                            for (p, q) in pairs), ", ") * "]",
        vectors = "[" * join(("($(py(z)), $(py(source_log_sum_exp(z))))" for z in vectors), ", ") * "]",
        elementwise = py(source_log_sum_exp(u, v)),
        cells = py(sum(source_soft_maximum.(x, a, s))),
        rows = py(sum(source_log_sum_exp.(rows))))
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check log_sum_exp values and gradients"
    else
        mktempdir() do dir
            for (name, src) in sources
                write(joinpath(dir, name * ".py"), src)
            end
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            from numpy import inf, nan
            import lse_pair, lse_pair_host, lse_vector, lse_elementwise, lse_cells, lse_rows
            pair = jax.jit(lse_pair.kernel)
            pair_grad = jax.jit(jax.grad(lse_pair.kernel, argnums=(0, 1)))
            for x, y, expected in $(expected.pairs):
                np.testing.assert_allclose(pair(x, y), expected, rtol=1e-14)
                prepared = lse_pair_host.prepare_data(x=x, y=y)
                np.testing.assert_allclose(lse_pair_host.kernel(**prepared), expected, rtol=1e-14)
                if np.isfinite(expected) and not np.isnan(x) and not np.isnan(y):
                    # exp(x - result) and exp(y - result), 1/2 each at a tie,
                    # and no NaN beside a -inf argument.
                    np.testing.assert_allclose(pair_grad(x, y),
                        (np.exp(x - expected), np.exp(y - expected)), rtol=1e-12, atol=1e-300)
            vector = jax.jit(lse_vector.kernel)
            vector_grad = jax.jit(jax.grad(lse_vector.kernel))
            for v, expected in $(expected.vectors):
                v = jnp.asarray(v, dtype=jnp.float64)
                np.testing.assert_allclose(vector(v), expected, rtol=1e-14)
                if np.isfinite(expected):
                    np.testing.assert_allclose(vector_grad(v), np.exp(np.asarray(v) - expected),
                                               rtol=1e-12, atol=1e-300)
            u, v = jnp.array($(py(u))), jnp.array($(py(v)))
            np.testing.assert_allclose(jax.jit(lse_elementwise.kernel)(u, v), $(expected.elementwise), rtol=1e-14)
            x, a = jnp.array($(py(x))), jnp.array($(py(a)))
            np.testing.assert_allclose(jax.jit(lse_cells.kernel)(x, a, $(py(s))), $(expected.cells), rtol=1e-14)
            for gradient in jax.grad(lse_cells.kernel, argnums=(0, 1, 2))(x, a, $(py(s))):
                assert np.all(np.isfinite(gradient))
            # Padding of the shorter rows takes no part in each row's reduction.
            prepared = lse_rows.prepare_data(rows=[np.array(r) for r in $(py(py.(rows)))])
            np.testing.assert_allclose(jax.jit(lse_rows.kernel)(**prepared), $(expected.rows), rtol=1e-14)
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end

@testitem "ReactiveKernels translates Stan's gamma family, lchoose and Bessel I" tags=[:reactivekernels] begin
    # Todo `1q0bqgu` (after snag `jax-source-has-n-a3964196`): the Julia twins
    # of these builtins branch, so `jax_source` refused any helper calling
    # them. Values are the twins', poles and non-finite arguments included,
    # and a domain error of a twin is a runtime check of the module.
    using ReactiveKernels, ReactiveKernelsJAX, SpecialFunctions
    @deffun @juliacompat begin
        source_lgamma(x::real)::real = lgamma(x)
        source_digamma(x::real)::real = digamma(x)
        source_trigamma(x::real)::real = trigamma(x)
        source_lchoose(n::real, k::real)::real = lchoose(n, k)
        source_bessel_i(n::int, x::real)::real = modified_bessel_first_kind(n, x)
        source_bessel_i0(x::real)::real = modified_bessel_first_kind(0, x)
        source_bessel_j(x::real)::real = bessel_first_kind(1, x)
        source_bessel_y(x::real)::real = bessel_second_kind(1, x)
        source_bessel_k(x::real)::real = modified_bessel_second_kind(1, x)
    end
    @kernel gamma_lgamma(x::Float64) = begin
        result = source_lgamma(x)
        return result
    end
    @kernel gamma_digamma(x::Float64) = begin
        result = source_digamma(x)
        return result
    end
    @kernel gamma_trigamma(x::Float64) = begin
        result = source_trigamma(x)
        return result
    end
    @kernel gamma_cells(x::Vector{Float64}) = begin
        result = sum(source_lgamma.(x)) + sum(source_digamma.(x)) + sum(source_trigamma.(x))
        return result
    end
    @kernel choose_pair(n::Float64, k::Float64) = begin
        result = source_lchoose(n, k)
        return result
    end
    @kernel choose_cells(n::Vector{Float64}, k::Vector{Float64}) = begin
        result = sum(source_lchoose.(n, k))
        return result
    end
    @kernel bessel_pair(n::Int, x::Float64) = begin
        result = source_bessel_i(n, x)
        return result
    end
    @kernel bessel_zero(x::Float64) = begin
        result = source_bessel_i0(x)
        return result
    end
    sources = Dict(name => string(src) for (name, src) in (
        "gamma_lgamma" => jax_source(gamma_lgamma; have=(:x,), want=:result),
        "gamma_lgamma_host" => jax_source(gamma_lgamma; have=(:x,), want=:result, data=(:x,)),
        "gamma_digamma" => jax_source(gamma_digamma; have=(:x,), want=:result),
        "gamma_trigamma" => jax_source(gamma_trigamma; have=(:x,), want=:result),
        "gamma_cells" => jax_source(gamma_cells; have=(:x,), want=:result),
        "choose_pair" => jax_source(choose_pair; have=(:n, :k), want=:result),
        "choose_pair_host" => jax_source(choose_pair; have=(:n, :k), want=:result, data=(:n, :k)),
        "choose_cells" => jax_source(choose_cells; have=(:n, :k), want=:result),
        "bessel_pair" => jax_source(bessel_pair; have=(:n, :x), want=:result),
        "bessel_zero" => jax_source(bessel_zero; have=(:x,), want=:result)))
    @test occursin("_stanblocks_pole", sources["gamma_digamma"])
    @test occursin("_rk_trigamma", sources["gamma_trigamma"])
    @test occursin("_rk_logbeta", sources["choose_pair"])
    @test occursin("jsp.i0", sources["bessel_zero"])
    # J, Y and K are an upstream boundary: JAX has none, nor does RK.
    @kernel boundary_j(x::Float64) = begin
        result = source_bessel_j(x)
        return result
    end
    @kernel boundary_y(x::Float64) = begin
        result = source_bessel_y(x)
        return result
    end
    @kernel boundary_k(x::Float64) = begin
        result = source_bessel_k(x)
        return result
    end
    for (name, kernel) in (("bessel_first_kind", boundary_j), ("bessel_second_kind", boundary_y),
                           ("modified_bessel_second_kind", boundary_k))
        message = try
            jax_source(kernel; have=(:x,), want=:result)
            ""
        catch err
            err isa ReactiveKernels.JAXEmissionError ? sprint(showerror, err) : rethrow()
        end
        @test occursin("`$name` has no JAX translation", message)
        @test occursin("upstream boundary", message)
    end

    # Expected values are the Julia twins'; `raise` where a twin throws.
    py(x::Real) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : repr(Float64(x))
    # The Bessel order is `n::Int` in `bessel_pair`, and the emitted kernel
    # checks that an `Int` argument arrives as an integer.
    py(x::Int) = string(x)
    py(x::Tuple) = "(" * join(py.(x), ", ") * ")"
    py(x::AbstractVector) = "[" * join(py.(x), ", ") * "]"
    py(::Nothing) = "None"
    twin(f, args...) = try
        f(args...)
    catch err
        err isa Union{DomainError,SpecialFunctions.AmosException} || rethrow()
        nothing
    end
    table(rows) = "[" * join((py(r) for r in rows), ", ") * "]"
    xs = [-Inf, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 30.0, 1e100, Inf, NaN]
    poles = (-2.0, -1.0, 0.0)
    gamma_rows(f, derivative, xs) = [(x, f(x), x in poles ? 0.0 :
                                      isfinite(x) && isfinite(f(x)) ? derivative(x) : NaN) for x in xs]
    lgamma_rows = [(x, source_lgamma(x), x in poles || !isfinite(x) ? NaN : SpecialFunctions.digamma(x))
                   for x in xs]
    digamma_rows = gamma_rows(source_digamma, SpecialFunctions.trigamma, xs)
    # RK's `trigamma` is 0 at +Inf and 1/x past where `jax.scipy.special`'s
    # polygamma underflows (from RK 0.1.227, RK snag `rk-specialfuncti-72970c82`).
    trigamma_rows = gamma_rows(source_trigamma, x -> SpecialFunctions.polygamma(2, x),
                               vcat(xs, 1e200))
    cells = [0.3, 2.5, 7.0, -1.5]
    cells_value = sum(x -> source_lgamma(x) + source_digamma(x) + source_trigamma(x), cells)
    cells_gradient = [SpecialFunctions.digamma(x) + SpecialFunctions.trigamma(x) +
                      SpecialFunctions.polygamma(2, x) for x in cells]
    choose_args = [(5.0, 2.0), (5.0, 0.0), (5.0, 5.0), (5.0, 6.0), (4.5, 2.25), (20.0, 7.0),
                   (1e6, 3.0), (-1.0, -1.0), (-0.5, 0.3), (3.0, -1.0), (8.0, 9.0), (20.0, 21.0),
                   (20.0, -1.0), (NaN, 1.0), (1.0, NaN), (Inf, 1.0), (5.0, 3.0 + 1e-9),
                   (-2.0, 0.0), (1.0, -2.0), (5.0, 7.0), (30.0, 32.0)]
    # The gradient where it is finite: zero where the twin returns its
    # constant 0, else d/dn and d/dk of log gamma(n + 1) - log gamma(k + 1) -
    # log gamma(n + 1 - k), which every branch computes.
    choose_gradient(n, k) = k == 0 || k == n ? (0.0, 0.0) :
        (SpecialFunctions.digamma(n + 1) - SpecialFunctions.digamma(n + 1 - k),
         SpecialFunctions.digamma(n + 1 - k) - SpecialFunctions.digamma(k + 1))
    choose_rows = [(n, k, twin(source_lchoose, n, k),
                    all(isfinite, (n, k, n + 1 - k, k + 1)) && n > -1 && k > -1 && n + 1 - k > 0 ?
                    choose_gradient(n, k) : nothing) for (n, k) in choose_args]
    for (n, k, value, _) in choose_rows
        @test isequal(value, twin(StanBlocks._julia_lchoose, n, k))
    end
    choose_n, choose_k = [5.0, 4.5, 20.0, 1e6], [2.0, 2.25, 7.0, 3.0]
    bessel_rows = [(n, x, twin(source_bessel_i, n, x),
                    isfinite(x) && x != 800.0 ?
                    (SpecialFunctions.besseli(n - 1, x) + SpecialFunctions.besseli(n + 1, x)) / 2 : nothing)
                   for n in (0, 1, 2) for x in (-Inf, -1.5, 0.0, 0.5, 3.0, 700.0, 800.0, Inf, NaN)]
    @test isnothing(twin(source_bessel_i, 2, Inf)) && isnothing(twin(source_bessel_i, 0, 800.0))
    @test isnan(source_bessel_i(1, -Inf))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check gamma-family, lchoose and Bessel I values and gradients"
    else
        mktempdir() do dir
            for (name, src) in sources
                write(joinpath(dir, name * ".py"), src)
            end
            check = joinpath(dir, "check.py")
            write(check, """
            import jax
            import jax.numpy as jnp
            import numpy as np
            from numpy import inf, nan
            import gamma_lgamma, gamma_lgamma_host, gamma_digamma, gamma_trigamma, gamma_cells
            import choose_pair, choose_pair_host, choose_cells, bessel_pair, bessel_zero

            def close(actual, expected, rtol):
                np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-300, equal_nan=True)

            def raises(f, *args):
                try:
                    jax.block_until_ready(f(*args))
                except Exception:
                    return
                raise AssertionError("no error for %r" % (args,))

            for module, rows in ((gamma_lgamma, $(table(lgamma_rows))),
                                 (gamma_digamma, $(table(digamma_rows))),
                                 (gamma_trigamma, $(table(trigamma_rows)))):
                value, gradient = jax.jit(module.kernel), jax.jit(jax.grad(module.kernel))
                for x, expected, derivative in rows:
                    close(value(x), expected, 1e-13)
                    if not np.isnan(derivative):
                        close(gradient(x), derivative, 1e-12)
            for x, expected, _ in $(table(lgamma_rows)):
                close(gamma_lgamma_host.kernel(**gamma_lgamma_host.prepare_data(x=x)), expected, 1e-13)
            cells = jnp.array($(py(cells)))
            close(jax.jit(gamma_cells.kernel)(cells), $(py(cells_value)), 1e-13)
            close(jax.jit(jax.grad(gamma_cells.kernel))(cells), $(py(cells_gradient)), 1e-12)

            pair, pair_grad = jax.jit(choose_pair.kernel), jax.jit(jax.grad(choose_pair.kernel, argnums=(0, 1)))
            for n, k, expected, gradient in $(table(choose_rows)):
                if expected is None:
                    raises(pair, n, k)
                    raises(lambda n, k: choose_pair_host.prepare_data(n=n, k=k), n, k)
                    continue
                close(pair(n, k), expected, 1e-13)
                close(choose_pair_host.kernel(**choose_pair_host.prepare_data(n=n, k=k)), expected, 1e-13)
                if gradient is not None:
                    close(pair_grad(n, k), gradient, 1e-9)
            n, k = jnp.array($(py(choose_n))), jnp.array($(py(choose_k)))
            close(jax.jit(choose_cells.kernel)(n, k), $(py(sum(source_lchoose.(choose_n, choose_k)))), 1e-13)
            raises(jax.jit(choose_cells.kernel), jnp.array([5.0, 5.0]), jnp.array([2.0, 7.0]))

            pair, pair_grad = jax.jit(bessel_pair.kernel), jax.jit(jax.grad(bessel_pair.kernel, argnums=1))
            zero, zero_grad = jax.jit(bessel_zero.kernel), jax.jit(jax.grad(bessel_zero.kernel))
            for n, x, expected, gradient in $(table(bessel_rows)):
                runs = [(pair, pair_grad, (n, x))] + ([(zero, zero_grad, (x,))] if n == 0 else [])
                for value, derivative, args in runs:
                    if expected is None:
                        raises(value, *args)
                        continue
                    close(value(*args), expected, 1e-12)
                    if gradient is not None:
                        close(derivative(*args), gradient, 1e-10)
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end
