"""
Stan passes function arguments and loop variables read-only, so a `@deffun`
body that rebinds an argument, `mg = mg ./ fmax(nfit, 1.0)`, transpiled to
`mg = (mg ./ fmax(nfit, 1.0));`, which stanc rejects ("Cannot assign to function
argument or loop identifier", todo 1d4vme2). In Julia that rebinds a local
name, so the body now reads a rebound argument through a local copy. A write
into an argument, which in Julia would change the caller's array, and a rebound
loop variable are refused at definition time, naming the fix.
"""
@testitem "slic: a @deffun that rebinds an argument reads a local copy" tags=[:slic, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun rb_norm(mg::vector[k], nfit::vector[k])::vector[k] = begin
        mg = mg ./ fmax(nfit, 1.0)
        mg
    end
    @deffun rb_accumulate(x::real, n::int)::real = begin
        for i in 1:n
            x += i
        end
        x
    end
    m = @slic (; y = [0.3, 0.1], f = [2.0, 0.5]) begin
        s ~ normal(0.0, 1.0)
        z = rb_norm(rep_vector(s, 2), f)
        y ~ normal(z .+ rb_accumulate(s, 3), 1.0)
    end
    code = stan_code(m)
    functions = stan_block(code, "functions")
    @test occursin(r"vector\[.+\] mg__local = mg;", functions)
    @test occursin("mg__local = (mg__local ./ fmax(nfit, 1.0));", functions)
    @test occursin("real x__local = x;", functions)
    @test stanc_compiles(m)

    # refused where the Stan definition is built: todo 1d4vme2.
    @deffun @juliacompat rb_write(v::vector[k])::vector[k] = begin
        v[1] = 0.0
        v
    end
    @deffun rb_bcast(v::vector[k])::vector[k] = begin
        v .= v .* 2.0
        v
    end
    @deffun rb_loopvar(n::int)::int = begin
        acc = 0
        for i in 1:n
            i = i + 1
            acc += i
        end
        acc
    end
    errmsg(m) = try (stan_code(m); "") catch e; sprint(showerror, e) end
    uses(call) = StanBlocks.stan.SlicModel(quote
        s ~ normal(0.0, 1.0)
        y ~ normal(sum($call) + s, 1.0)
    end, Dict{Symbol,Any}(:y => 0.3, :w => [1.0, 2.0], :n => 3), @__MODULE__)
    @test occursin("writes into its argument `v`", errmsg(uses(:(rb_write(w)))))
    @test occursin("writes into its argument `v`", errmsg(uses(:(rb_bcast(w)))))
    @test occursin("assigns its loop variable `i`", errmsg(uses(:(rb_loopvar(n)))))
    # The Julia method keeps Julia's semantics: the write reaches the caller's array.
    w = [1.0, 2.0]
    @test rb_write(w) == [0.0, 2.0] && w == [0.0, 2.0]
end

"""
`.+=` and the other dotted updates write into the array their target has, as `.=` does.
They did not count as a write, so `q = r; r .+= 1.0` changed `q` as well, and
`out = x; out .+= 1.0` the caller's data. Only Julia runs these: Stan has no such update.
"""
@testitem "slic: a dotted update in @juliacompat changes no other local" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun @juliacompat begin
        du_source(x::vector[n])::real = begin r = x; r .+= 1.0; sum(r) + 100.0 * sum(x) end
        du_read(x::vector[n])::real = begin r = 1.0 * x; q = r; r .*= 3.0; sum(r) + 100.0 * sum(q) end
        du_loop(x::vector[n])::real = begin r = x; s = 0.0; for i in 1:2; q = r; r .+= 1.0; s += sum(q); end; s end
        du_entry(x::vector[n])::real = begin
            out::vector[2, n]
            out[1] = x
            out[2] = x
            out[1] .-= 1.0
            sum(out[1]) + 100.0 * sum(out[2])
        end
        du_field(x::vector[n])::real = begin p = (a=x, b=2.0); p.a .+= 1.0; sum(p.a) + 100.0 * sum(x) end
        du_matrix(M::matrix[m, n])::real = begin A = M; A ./= 2.0; sum(A) + 100.0 * sum(M) end
        du_row(M::matrix[m, n])::real = begin r = M[1, :]; q = r; r .+= M[2, :]; sum(r) + 100.0 * sum(q) end
    end
    @testset "$f" for (f, x, expected) in (
            (du_source, [1.0, 2.0], 305.0), (du_read, [1.0, 2.0], 309.0), (du_loop, [1.0, 2.0], 8.0),
            (du_entry, [1.0, 2.0], 301.0), (du_field, [1.0, 2.0], 305.0),
            (du_matrix, [1.0 2.0; 3.0 4.0], 1005.0), (du_row, [1.0 2.0; 3.0 4.0], 310.0))
        before = copy(x)
        @test @inferred(f(x)) == expected
        @test x == before
    end
end

"""
Stan assigns arrays by value. The Julia version of a `@juliacompat` function bound
`out = x` to the same array, so `out[1] = 0.0` changed the caller's data, although
`out = x` is the copy that the refusal of a write into an argument recommends. A
local that shares memory with another value is now a copy if either is written.
"""
@testitem "slic: a @juliacompat local bound to another array is a copy" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using StanBlocks.StaticArrays: SVector
    @deffun begin
        @juliacompat lc_plain(x::vector[n])::vector[n] = begin
            out = x
            out[1] = 0.0
            out
        end
        @juliacompat lc_typed(x::vector[n])::vector[n] = begin
            out::vector[n] = x
            out[1] = 0.0
            out
        end
        @juliacompat lc_called(x::vector[n])::vector[n] = begin
            out = to_vector(x)
            out[1] = 0.0
            out
        end
        @juliacompat lc_dotted(x::vector[n])::vector[n] = begin
            out = x
            out .= out .* 0.0
            out
        end
        @juliacompat lc_branch(x::vector[n])::vector[n] = begin
            out = x[1] > 0 ? x : rep_vector(0.0, n)
            out[1] = 0.0
            out
        end
        @juliacompat lc_nested(x::vector[n])::vector[n] = begin
            out = rep_vector(0.0, n)
            for i in 1:n
                out = x
                out[i] = 0.0
            end
            out
        end
        @juliacompat lc_matrix(x::matrix[m, n])::matrix[m, n] = begin
            out = x
            out[1, 1] = 0.0
            out
        end
        # Two locals: the one that is written is not the one that is returned.
        @juliacompat lc_source(x::vector[n])::vector[n] = begin
            a = x .* 1.0
            b = a
            a[1] = 0.0
            b
        end
        # The previous state of a recursion.
        @juliacompat lc_steps(x::vector[n])::vector[n] = begin
            new = x
            for k in 1:2
                old = new
                for i in 2:n
                    new[i] = old[i-1]
                end
            end
            new
        end
    end
    for (f, expected) in ((lc_plain, [0.0, 2.0, 3.0]), (lc_typed, [0.0, 2.0, 3.0]), (lc_called, [0.0, 2.0, 3.0]),
                          (lc_dotted, zeros(3)), (lc_branch, [0.0, 2.0, 3.0]), (lc_nested, [1.0, 2.0, 0.0]),
                          (lc_source, [1.0, 2.0, 3.0]), (lc_steps, [1.0, 1.0, 1.0]))
        x = [1.0, 2.0, 3.0]
        @test f(x) == expected
        @test x == [1.0, 2.0, 3.0]
        @test @inferred(f(x)) isa Vector{Float64}
        v = view([1.0, 2.0, 3.0, 4.0], 1:3)
        @test f(v) == expected
        @test v == [1.0, 2.0, 3.0]
        @test f(SVector(1.0, 2.0, 3.0)) == expected
    end
    x = [1.0 2.0; 3.0 4.0]
    @test lc_matrix(x) == [0.0 2.0; 3.0 4.0]
    @test x == [1.0 2.0; 3.0 4.0]
end

@testitem "slic: what a @juliacompat local function hands back is a copy" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    # `g` reads `v` from outside, so `e = g(1)` would be a second name of the array `v`.
    @deffun begin
        @juliacompat lf_written(x::vector[n])::real = begin
            v = x .* 1.0
            g = i -> v
            e = g(1)
            e[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        @juliacompat lf_source(x::vector[n])::real = begin
            v = x .* 1.0
            g = i -> v
            e = g(1)
            v[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        @juliacompat lf_argument(x::vector[n])::real = begin
            g = i -> x
            e = g(1)
            e[1] = 5.0
            x[1] + 10.0 * e[1]
        end
        @juliacompat lf_nested(x::vector[n])::real = begin
            v = x .* 1.0
            h = i -> g(i)
            g = i -> v
            e = h(1)
            v[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        @juliacompat lf_part(x::vector[n])::real = begin
            v = x .* 1.0
            t = (v, 2.0)
            g = i -> t[1]
            e = g(1)
            e[1] = 5.0
            t[1][1] + 10.0 * e[1]
        end
        # A local function can have a second name, be passed on, or be called where it is written.
        @juliacompat lf_apply(f, i) = f(i)
        @juliacompat lf_renamed(x::vector[n])::real = begin
            v = x .* 1.0
            g = i -> v
            h = g
            e = h(1)
            e[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        @juliacompat lf_passed(x::vector[n])::real = begin
            v = x .* 1.0
            g = i -> v
            h = g
            e = lf_apply(h, 1)
            e[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        @juliacompat lf_direct(x::vector[n])::real = begin
            v = x .* 1.0
            e = (i -> v)(1)
            e[1] = 5.0
            v[1] + 10.0 * e[1]
        end
        # The parameter `v` of `g` is another variable than the local `v`.
        @juliacompat lf_parameter(x::vector[n])::real = begin
            v = x .* 1.0
            w = x .* 2.0
            g = v -> v
            e = g(w)
            w[1] = 5.0
            v[1] + 10.0 * e[1]
        end
    end
    for (f, expected) in ((lf_written, 51.0), (lf_source, 15.0), (lf_argument, 51.0), (lf_nested, 15.0),
                          (lf_part, 51.0), (lf_renamed, 51.0), (lf_passed, 51.0), (lf_direct, 51.0),
                          (lf_parameter, 21.0))
        x = [1.0, 2.0]
        @test f(x) === expected
        @test x == [1.0, 2.0]
    end
end

@testitem "slic: values stored in a @juliacompat array, tuple or record are copies" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun begin
        @juliacompat sc_steps(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            state = x .* 1.0
            for t in 1:n
                state[1] += 1.0
                out[t] = state
            end
            out
        end
        # An entry written in place: neither the argument nor another entry changes.
        @juliacompat sc_entry(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1][1] = 0.0
            out
        end
        @juliacompat sc_zeros(k::int, n::int)::vector[n, k] = begin
            out = rep_array(rep_vector(0.0, k), n)
            out[1][1] = 1.0
            out
        end
        @juliacompat sc_stored_entry(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(rep_vector(0.0, k), n)
            out[1] = x
            out[1][1] = 0.0
            out
        end
        @juliacompat sc_start(n::int) = begin
            z = rep_vector(0.0, n)
            (z, z)
        end
        @juliacompat sc_pair(n::int)::vector[n] = begin
            (m, s) = sc_start(n)
            m[1] = 1.0
            s
        end
        @juliacompat sc_field(p, n::int)::vector[n] = begin
            q = p.v
            q[1] = 0.0
            q
        end
        @juliacompat sc_record(x::vector[n])::vector[n] = begin
            m = x .* 1.0
            r = (; m = m)
            m[1] = 0.0
            r.m
        end
    end
    x = [1.0, 2.0]
    @test @inferred(sc_steps(x, 3)) == [[2.0, 2.0], [3.0, 2.0], [4.0, 2.0]]
    @test @inferred(sc_entry(x, 2)) == [[0.0, 2.0], [1.0, 2.0]]
    @test @inferred(sc_zeros(2, 2)) == [[1.0, 0.0], [0.0, 0.0]]
    @test @inferred(sc_stored_entry(x, 2)) == [[0.0, 2.0], [0.0, 0.0]]
    @test @inferred(sc_pair(2)) == [0.0, 0.0]
    @test @inferred(sc_field((; v=x), 2)) == [0.0, 2.0]
    @test @inferred(sc_record(x)) == [1.0, 2.0]
    @test x == [1.0, 2.0]
end

"""
Stan indexes through an array into its entries: `out[i, j]` of an array of vectors is
`out[i][j]`. In the Julia version `out[1, 1] = 0.0` stopped with a `MethodError`, and
the read `out[i, 1]` gave the whole entry `out[i]`, because Julia allows trailing ones.
"""
@testsnippet JuliaCompatEntryIndices begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        ei_read(x::vector[k], n::int, j::int)::real = begin
            out = rep_array(x, n)
            out[n, j]
        end
        # The first index is the one that Julia read as a trailing one.
        ei_scale(x::vector[k], n::int)::vector[k] = begin
            out = rep_array(x, n)
            x .* out[n, 1]
        end
        # Stan emission refuses `end` in a function body, so this one is Julia only.
        ei_last(x::vector[k], n::int)::real = begin
            out = rep_array(x, n)
            out[1, end]
        end
        ei_slice(x::vector[k], n::int)::vector[2] = begin
            out = rep_array(x, n)
            out[n, 1:2]
        end
        ei_column(x::vector[k], n::int)::real = begin
            out = rep_array(x, n)
            out[2] = 2.0 * x
            sum(out[1:2, 1])
        end
        ei_write(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1, 1] = 0.0
            out
        end
        ei_update(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1, 2] += 1.0
            out[2, k] *= 3.0
            out
        end
        ei_fill(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(rep_vector(0.0, k), n)
            for i in 1:n
                for j in 1:k
                    out[i, j] = i * x[j]
                end
            end
            out
        end
        # Entries whose size the compiler knows are static vectors.
        ei_static(x::vector[k], n::int)::vector[n, 2] = begin
            out = rep_array(rep_vector(0.0, 2), n)
            out[1, 1] = x[1]
            out[2, 2] += x[2]
            out
        end
        # The number of entries is known, so the array itself is static.
        ei_two(x::vector[k])::vector[2, k] = begin
            out = rep_array(x, 2)
            out[1, 1] = 0.0
            out
        end
        ei_stored(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(rep_vector(0.0, k), n)
            out[1] = x
            out[1, 1] = 0.0
            out
        end
        # Ranges: one number for each of two entries, a part of each, a part of one.
        ei_ranges(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1:2, 1] = rep_array(3.0, 2)
            out[2:3, 1:2] = rep_array(2.0 * x[1:2], 2)
            out[3, 1:2] = x[1:2] + 1.0
            out
        end
        ei_dotted(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1, 1:2] .= 0.0
            out
        end
        ei_matrices(A::matrix[m, k], n::int)::real = begin
            out = rep_array(A, n)
            out[1, 2, 1] = 10.0
            out[1, 2, 1] + out[2, 2, 1] + sum(out[1, 1, 1:2])
        end
        # `.=` and a range of entries store copies too, which share no memory with
        # each other or with the array they come from.
        ei_dotcopy(x::vector[k], n::int)::vector[k] = begin
            w = rep_array(x, n)
            out = rep_array(x, n)
            out .= w
            out[1, 1] = 0.0
            w[1]
        end
        ei_shared(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1:2] = rep_array(2.0 * x, 2)
            out[1, 1] = 0.0
            out
        end
        ei_refilled(x::vector[k], n::int)::vector[n, k] = begin
            y = 2.0 * x
            out = rep_array(y, n)
            y[1] = 0.0
            out
        end
        # An array of numbers read with an array of indices stays an array.
        ei_total(v::real[k])::real = sum(v)
        ei_picked(idx::int[k], n::int)::real = begin
            A = rep_array(0.5, 2, n)
            ei_total(A[1, idx])
        end
        # An update reads the old numbers as its right-hand side reads them.
        ei_row_updates(B::matrix[m, k], idx::int[j])::matrix[m, k] = begin
            M = 2.0 * B
            M[1, idx] += 2.0 * M[2, idx]
            M[2, 1:2] += M[1, 1:2]
            M
        end
        ei_mixed_updates(B::matrix[m, k], idx::int[j])::matrix[m, k] = begin
            M = 2.0 * B
            M[1, 1:2] += 2.0 * M[2, idx]
            M[2, idx] -= 2.0 * B[1, idx]
            M[1, :] *= B
            M
        end
        # A matrix has two indices of its own.
        ei_matrix(A::matrix[m, k])::matrix[m, k] = begin
            out = A
            out[1, 2] += 1.0
            out[2, 1] = out[1, 2]
            out
        end
    end
end

@testitem "slic: several indices reach into an array of vectors in @juliacompat" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup, JuliaCompatEntryIndices] begin
    x, A = [1.0, 2.0], [1.0 2.0; 3.0 4.0]
    @test @inferred(ei_read(x, 3, 1)) == 1.0
    @test @inferred(ei_read(x, 3, 2)) == 2.0
    @test @inferred(ei_scale([3.0, 4.0], 2)) == [9.0, 12.0]
    @test @inferred(ei_last([1.0, 2.0, 3.0], 2)) == 3.0
    @test ei_slice([1.0, 2.0, 3.0], 2) == [1.0, 2.0]
    @test @inferred(ei_column(x, 2)) == 3.0
    @test @inferred(ei_write(x, 2)) == [[0.0, 2.0], [1.0, 2.0]]
    @test @inferred(ei_update(x, 2)) == [[1.0, 3.0], [1.0, 6.0]]
    @test @inferred(ei_fill(x, 2)) == [[1.0, 2.0], [2.0, 4.0]]
    @test @inferred(ei_static(x, 2)) == [[1.0, 0.0], [0.0, 2.0]]
    @test ei_two(x) == [[0.0, 2.0], [1.0, 2.0]]
    @test @inferred(ei_stored(x, 2)) == [[0.0, 2.0], [0.0, 0.0]]
    @test ei_ranges(x, 4) == [[3.0, 2.0], [2.0, 4.0], [2.0, 3.0], [1.0, 2.0]]
    @test_throws DimensionMismatch StanBlocks._deffun_julia_setindex!!([[1.0], [2.0]], [1.0, 2.0, 3.0], 1:2, 1)
    @test ei_dotted(x, 2) == [[0.0, 0.0], [1.0, 2.0]]
    @test @inferred(ei_matrices(A, 2)) == 16.0
    @test @inferred(ei_matrix(A)) == [1.0 3.0; 3.0 4.0]
    @test_throws BoundsError ei_read(x, 3, 3)
    # A local that a closure reads is written in place.
    @deffun @juliacompat ei_captured(x::vector[k], n::int)::vector[k] = begin
        out = rep_array(x, n)
        out[1, 2] += 1.0
        out[2, 1] = 5.0
        jmap(xi -> xi + out[1, 2] + out[2, 1], x)
    end
    @test ei_captured(x, 2) == [9.0, 10.0]
    # Neither the caller's array nor another entry changes, also in the method that
    # reuses a result array, which every spelling of the write reaches.
    @test x == [1.0, 2.0] && A == [1.0 2.0; 3.0 4.0]
    @deffun @juliacompat ei_nested(x::vector[k], n::int)::vector[n, k] = begin
        out = rep_array(x, n)
        out[1][1] = 0.0
        out
    end
    for f in (ei_write, ei_nested)
        old = [[9.0, 9.0], [9.0, 9.0]]
        @test StanBlocks.MutatingFunctions.apply!!(old, f, x, 2) == [[0.0, 2.0], [1.0, 2.0]]
        @test x == [1.0, 2.0]
    end
end

@testitem "slic: writes through several indices reach one entry, and other reads keep their shape" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup, JuliaCompatEntryIndices] begin
    # Each call gets an array of its own, which must stay as it is.
    reuse(f, args...) = StanBlocks.MutatingFunctions.apply!!([[9.0, 9.0], [9.0, 9.0]], f, args...)
    kept(call) = (x = [1.0, 2.0]; result = call(x); (result, x == [1.0, 2.0]))
    @test kept(x -> ei_dotcopy(x, 2)) == ([1.0, 2.0], true)
    @test kept(x -> ei_shared(x, 2)) == ([[0.0, 4.0], [2.0, 4.0]], true)
    @test kept(x -> reuse(ei_shared, x, 2)) == ([[0.0, 4.0], [2.0, 4.0]], true)
    @test kept(x -> ei_refilled(x, 2)) == ([[2.0, 4.0], [2.0, 4.0]], true)
    @test kept(x -> reuse(ei_refilled, x, 2)) == ([[2.0, 4.0], [2.0, 4.0]], true)
    @test ei_picked([1, 3], 3) == 1.0
    @test ei_row_updates([1.0 2.0; 3.0 4.0], [2, 1]) == [14.0 20.0; 20.0 28.0]
    # [2 4; 6 8], then row 1 plus 2 * [8 6], row 2 minus 2 * [1 2], row 1 times B.
    @test ei_mixed_updates([1.0 2.0; 3.0 4.0], [2, 1]) == [66.0 100.0; 4.0 4.0]
    # A declared matrix is updated by whole rows as well, also when a closure reads it.
    @deffun @juliacompat begin
        ei_add_row(B::matrix[m, k])::matrix[m, k] = begin
            M::matrix[m, k] = 2.0 * B
            M[1, :] += M[2, :]
            M
        end
    end
    @test ei_add_row([1.0 2.0; 3.0 4.0]) == [8.0 12.0; 6.0 8.0]
    @deffun @juliacompat begin
        ei_captured_row(B::matrix[m, k], x::vector[k])::vector[k] = begin
            M::matrix[m, k] = 2.0 * B
            M[1, :] += M[2, :]
            jmap(xi -> xi + M[1, 1], x)
        end
        ei_two(x::vector[k]) = (x[1], 2.0 * x)
        # An entry, or a row, takes a part of a tuple.
        ei_tuple_target(B::matrix[m, k], x::vector[k])::matrix[m, k] = begin
            M = 2.0 * B
            (M[1, 2], v) = ei_two(x)
            (s, M[2, 1:2]) = ei_two(v)
            M[1, 1] = s
            M
        end
    end
    @test ei_captured_row([1.0 2.0; 3.0 4.0], [1.0, 2.0]) == [9.0, 10.0]
    @test ei_tuple_target([1.0 2.0; 3.0 4.0], [5.0, 6.0]) == [10.0 5.0; 20.0 24.0]
    # The names a comprehension, a loop or a `let` binds are no such targets, and an
    # assignment has its tuple as value.
    @deffun @juliacompat begin
        ei_pairs(x::vector[n])::vector[n] = [i * xi for (i, xi) in enumerate(x)]
        ei_pairs_if(x::vector[n])::real = sum([i * xi for (i, xi) in enumerate(x) if i > 1])
        ei_pair_loops(x::vector[n], m::int)::real = begin
            s = 0.0
            for (i, xi) in enumerate(x), j in 1:m
                s += i * xi * j
            end
            s
        end
        ei_pair_let(x::vector[n])::real = let (a, b) = ei_two(x), c = 1.0
            a + b[2] + c
        end
        ei_pair_value(x::vector[k]) = begin
            v = 2.0 * x
            (v[1], w) = ei_two(x)
        end
        ei_nested_target(B::matrix[m, n])::matrix[m, n] = begin
            M = 2.0 * B
            ((M[1, 1], b), c) = ((5.0, 2.0), 1.0)
            M[1, 2] = b + c
            M
        end
        ei_inner_size(x::real) = begin
            n = 2
            ((n, s), c) = ((3, 1.0), 2.0)
            rep_vector(s * x, n)
        end
        ei_captured_part(x::vector[k])::vector[k] = begin
            v = 2.0 * x
            (v[1], s) = (5.0, 1.0)
            jmap(xi -> xi + v[1] + s, x)
        end
        # A vector stored through a tuple is a copy, and so are the entries.
        ei_stored_part(x::vector[k]) = begin
            out = rep_array(2.0 * x, 2)
            (out[1], s) = (x, 1.0)
            out[1][1] = 0.0
            out
        end
        ei_moved_part(x::vector[k]) = begin
            out = rep_array(2.0 * x, 2)
            (out[1],) = (out[2],)
            out[1][1] = 0.0
            out
        end
        ei_entry_part(x::vector[k]) = begin
            out = rep_array(2.0 * x, 2)
            (out[1, 1], s) = (0.0, 1.0)
            out
        end
        ei_let_captured(x::vector[n])::vector[n] = let (a, s) = (rep_vector(0.0, 2), 1.0)
            a .= 5.0
            jmap(xi -> xi + a[1] + s, x)
        end
    end
    @test ei_inner_size(2.0) == [2.0, 2.0, 2.0]
    @test @inferred(ei_captured_part([1.0, 2.0])) == [7.0, 8.0]
    @test kept(ei_stored_part) == ([[0.0, 2.0], [2.0, 4.0]], true)
    @test kept(ei_moved_part) == ([[0.0, 4.0], [2.0, 4.0]], true)
    @test kept(ei_entry_part) == ([[0.0, 4.0], [2.0, 4.0]], true)
    @test ei_nested_target([1.0 2.0; 3.0 4.0]) == [5.0 3.0; 6.0 8.0]
    @test ei_let_captured([1.0, 2.0]) == [7.0, 8.0]
    @test ei_pairs([1.0, 2.0, 3.0]) == [1.0, 4.0, 9.0]
    @test ei_pairs_if([1.0, 2.0, 3.0]) == 13.0
    @test ei_pair_loops([1.0, 2.0], 2) == 15.0
    @test ei_pair_let([1.0, 2.0]) == 6.0
    @test ei_pair_value([1.0, 2.0]) == (1.0, [2.0, 4.0])
    # stanc refuses these as well: "The same variable cannot be both assigned to and
    # read from on the left hand side of an assignment", or assigned "multiple times".
    for assignment in (:((v[i], i) = (x[i], i + 1)), :(((v[i], s), (i, w)) = ((0.0, 1.0), (2, 3.0))),
            :((v[1], v) = (0.0, x)), :((s, s, v[1]) = (x[1], 5.0, 0.0)), :((s, s) = (1.0, 2.0)),
            :((v[i], v[2]) = (1.0, 2.0)), :((v[1], v[1]) = (1.0, 2.0)), :((w[1], v[w[1]]) = (2, 0.0)),
            :((w[w[1]], s) = (2, 0.0)), :((A[1:2][2], A[2][1]) = (x, 0.0)))
        @test_throws ["Assign the parts one at a time", string(assignment.args[1])] macroexpand(@__MODULE__, :(
            @deffun @juliacompat ei_ordered(x::vector[k])::vector[k] = begin
                v = 2.0 * x
                i = 1
                $assignment
                v
            end
        ))
    end
    # Here the order cannot matter: other variables, or entries that differ for sure.
    @deffun @juliacompat ei_unordered(x::vector[k], i::int)::vector[k] = begin
        v = 2.0 * x
        w = 3.0 * x
        n = [2, 1]
        (v[i], w[i]) = (w[i], v[i])
        (v[n[1]], s) = (10.0, 1.0)
        v + s * w
    end
    @test ei_unordered([1.0, 2.0], 1) == [5.0, 16.0]
    # The first part of a tuple holds one vector several times.
    @deffun @juliacompat begin
        ei_pair(x::vector[k], n::int) = (rep_array(2.0 * x, n), 1.0)
        ei_unpacked(x::vector[k], n::int)::vector[n, k] = begin
            (out, s) = ei_pair(x, n)
            out[1, 1] = s
            out
        end
    end
    @test kept(x -> ei_unpacked(x, 2)) == ([[1.0, 4.0], [2.0, 4.0]], true)
    # Only a part that shares memory is copied, or one that holds arrays.
    let P = [1.0 2.0; 3.0 4.0], v = [1.0, 2.0], held = fill([1.0, 2.0], 2)
        own = StanBlocks._deffun_julia_own_entries
        parts = own((P, (v, held), 1.0))
        @test parts == (P, (v, held), 1.0)
        @test parts[1] === P && parts[2][1] === v
        @test parts[2][2][1] !== parts[2][2][2]
        @test own((a=P, b=P)).a !== own((a=P, b=P)).b
        @test own((P,), P)[1] !== P
    end
    # A part of a tuple that a closure reads is written like any other local, also
    # when it is static.
    @deffun @juliacompat begin
        ei_captured_dot(x::vector[k])::vector[k] = begin
            (a, s) = (rep_vector(0.0, 2), 1.0)
            a .= 5.0
            jmap(xi -> xi + a[1] + s, x)
        end
        ei_captured_range(x::vector[k])::vector[k] = begin
            (a, s) = (rep_vector(0.0, 2), 1.0)
            a[1:2] .= 5.0
            jmap(xi -> xi + a[2] + s, x)
        end
        ei_captured_matrix(x::vector[k])::vector[k] = begin
            (S, s) = (rep_matrix(0.0, 2, 2), 1.0)
            S[1, 2] = 5.0
            jmap(xi -> xi + S[1, 2] + s, x)
        end
    end
    @test @inferred(ei_captured_dot([1.0])) == [7.0]
    @test @inferred(ei_captured_range([1.0])) == [7.0]
    @test @inferred(ei_captured_matrix([1.0])) == [7.0]
    # A write whose result nothing keeps stops with a message.
    @test_throws "cannot be written in place" StanBlocks._deffun_julia_in_place(
        StanBlocks.StaticArrays.SVector(1.0, 2.0), StanBlocks.StaticArrays.SVector(3.0, 2.0))
    # `end` counts the entries of a row, and the rows of a matrix. Julia only.
    @deffun @juliacompat begin
        ei_row_end(r::row_vector[k], n::int)::real = begin
            out = rep_array(r, n)
            out[1, end] = 5.0
            out[1, end] + 10.0 * out[2, end] + 100.0 * sum(out[2, 2:end])
        end
        ei_matrix_row(A::matrix[m, k], n::int)::real = begin
            out = rep_array(A, n)
            out[2, 1] = out[1, 2]
            sum(out[1, end]) + 10.0 * sum(out[2, 1]) + 100.0 * sum(out[2, 1:2])
        end
    end
    @test ei_row_end([1.0, 2.0, 3.0], 2) == 535.0
    A = [1.0 2.0; 3.0 4.0]
    @test ei_matrix_row(A, 2) == 7.0 + 70.0 + 1400.0
    @test A == [1.0 2.0; 3.0 4.0]
    # Values that are no arrays keep their own `getindex`, and a typed literal is one.
    @eval begin
        struct EntryTable end
        Base.getindex(::EntryTable, name::Symbol, i::Int) = name === :rate ? 2.0i : 0.0
    end
    @deffun @juliacompat begin
        ei_lookup(tab, i::int)::real = tab[:rate, i]
        ei_literal(x::vector[k])::real = begin
            v = Vector{Float64}[x, 2.0 * x]
            v[2, 1]
        end
    end
    @test Base.invokelatest(ei_lookup, Base.invokelatest(EntryTable), 3) == 6.0
    @test ei_literal([1.0, 2.0]) == 2.0
end

@testitem "slic: several indices into an array of vectors match the emitted Stan" tags=[:slic, :deffun, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, JuliaCompatEntryIndices] begin
    using .StanBlocksTestSetup: stanc_compiles
    model = @slic (; w=[1.0, 2.0, 4.0], v=[1.5, 2.5], A=[1.0 2.0; 3.0 4.0], C=[1.0 10.0; 100.0 1000.0],
            idx=[2, 1], obs=0.2) begin
        mu ~ normal(0.0, 1.0)
        obs ~ normal(mu, 1.0)
        first_entry = ei_read(exp(mu) * w, 2, 1)
        scaled = sum(ei_scale(exp(mu) * w, 2))
        sliced = sum(ei_slice(exp(mu) * w, 2))
        column = ei_column(exp(mu) * w, 2)
        written = ei_write(exp(mu) * w, 2)
        updated = ei_update(exp(mu) * w, 2)
        filled = ei_fill(exp(mu) * w, 2)
        fixed = ei_static(exp(mu) * v, 2)
        stored = ei_stored(exp(mu) * w, 2)
        ranges = ei_ranges(exp(mu) * w, 4)
        dotcopy = sum(ei_dotcopy(exp(mu) * w, 2))
        shared = ei_shared(exp(mu) * w, 2)
        refilled = ei_refilled(exp(mu) * w, 2)
        row_updates = sum(ei_row_updates(exp(mu) * A, idx) .* C)
        mixed_updates = sum(ei_mixed_updates(exp(mu) * A, idx) .* C)
        dotted = ei_dotted(exp(mu) * w, 2)
        matrices = ei_matrices(exp(mu) * A, 2)
    end
    @test stanc_compiles(model)
    p = instantiate(stan_model(model))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    mu = -0.3
    draw = BridgeStan.param_constrain(p.model, [mu]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    w, v, A = exp(mu) * [1.0, 2.0, 4.0], exp(mu) * [1.5, 2.5], exp(mu) * [1.0 2.0; 3.0 4.0]
    for (name, value) in (("first_entry", ei_read(w, 2, 1)), ("scaled", sum(ei_scale(w, 2))),
                          ("sliced", sum(ei_slice(w, 2))), ("dotcopy", sum(ei_dotcopy(w, 2))),
                          ("column", ei_column(w, 2)), ("matrices", ei_matrices(A, 2)),
                          ("row_updates", sum(ei_row_updates(A, [2, 1]) .* [1.0 10.0; 100.0 1000.0])),
                          ("mixed_updates", sum(ei_mixed_updates(A, [2, 1]) .* [1.0 10.0; 100.0 1000.0])))
        @test only(draw[names .== name]) ≈ value rtol=1e-13
    end
    for (name, value) in (("written", ei_write(w, 2)), ("updated", ei_update(w, 2)), ("filled", ei_fill(w, 2)),
                          ("fixed", ei_static(v, 2)), ("stored", ei_stored(w, 2)),
                          ("ranges", ei_ranges(w, 4)), ("dotted", ei_dotted(w, 2)),
                          ("shared", ei_shared(w, 2)), ("refilled", ei_refilled(w, 2)))
        for i in eachindex(value), j in eachindex(value[i])
            @test only(draw[names .== "$name.$i.$j"]) ≈ value[i][j] rtol=1e-13
        end
    end
end

"""
Fewer indices than an array has dimensions select what lies behind them in Stan:
`M[2]` is a row, and `out[1]` of `real[n, k]` is an array. Julia reads `M[2]` as one
number. A typed local for an array of vectors holds vectors, and a write
`out[i][j] = v` reaches the entry also where it is a static vector or itself part of
a nested array (todo 0zjt6sg).
"""
@testsnippet JuliaCompatPartialIndices begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    @deffun @juliacompat begin
        pi_typed(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            for i in 1:n
                out[i] = i * x
            end
            out
        end
        pi_typed_fill(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            for i in 1:n
                for j in 1:k
                    out[i, j] = i * x[j]
                end
            end
            out
        end
        pi_typed_read(x::vector[k], n::int)::real = begin
            out::vector[n, k]
            for i in 1:n
                for j in 1:k
                    out[i, j] = i * x[j]
                end
            end
            sum(out[2])
        end
        pi_typed_static(x::vector[k], n::int)::vector[n, 2] = begin
            out::vector[n, 2]
            for i in 1:n
                out[i] = i * x[1:2]
            end
            out[1][2] += 1.0
            out
        end
        pi_typed_value(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k] = rep_array(x, n)
            out[1][1] = 0.0
            out
        end
        pi_typed_rows(x::vector[k], n::int)::real = begin
            out::row_vector[n, k]
            for i in 1:n
                out[i] = i * x'
            end
            out[2] * x
        end
        pi_typed_matrices(M::matrix[m, k], x::vector[k], n::int)::real = begin
            out::matrix[n, m, k]
            for i in 1:n
                out[i] = i * M
            end
            out[1, 2] = x'
            out[2, 1, 2] + sum(out[1]) + 100.0 * (out[2, 1] * x) + 1000.0 * (out[2][2] * x)
        end
        pi_nested(x::vector[k], n::int)::vector[n, 3] = begin
            out = rep_array(rep_vector(0.0, 3), n)
            out[1][1] = x[2]
            out[n][3] -= x[1]
            out
        end
        pi_nested_deep(x::vector[k], n::int)::real = begin
            out = rep_array(x, n, n)
            out[1][2, 1] = 7.0 * x[1]
            out[2][1][2] = 5.0 * x[1]
            out[1, 2, 1] + 10.0 * out[2, 2, 1] + 100.0 * out[1][1][1] + 1000.0 * out[2, 1, 2]
        end
        pi_array_slice(x::vector[k], n::int)::real = begin
            A = rep_array(x[1], 2, n)
            A[2, 1] = x[2]
            b = append_array(A[1, 1:2], A[2, 1:2])
            c = append_array(A[1], A[2])
            b[3] + 10.0 * c[3] + 100.0 * num_elements(b)
        end
        pi_chained(M::matrix[m, k], x::vector[k], n::int)::real = begin
            out = rep_array(M, n, n)
            B = rep_array(x[1], n, 2, k)
            B[2] = rep_array(x[2], 2, k)
            c = append_array(B[1][1, 1:2], B[2][2, 1:2])
            out[1, 2][1, 1:2] * x + 10.0 * (out[2][1][2] * x) + 100.0 * c[3] + 1000.0 * num_elements(c)
        end
        pi_row_indices(M::matrix[m, k], x::vector[k], idx::int[k])::real = begin
            L = 2.0 * M
            B = append_row(L[1, idx], L[2, idx])
            L[1, idx] * x + 100.0 * B[2, 1]
        end
        pi_slice_dot(x::vector[k], w::vector[2], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1][1:2] .= w
            out
        end
        pi_dot_entries(x::vector[k], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out .= 0.0
            out[1] = x
            out
        end
        # Filling an array leaves what was stored in it before as it is.
        pi_dot_stored(x::vector[k], n::int)::real = begin
            out::vector[n, k]
            y = 2.0 * x
            for i in 1:n
                out[i] = y
            end
            out .= 0.0
            kept = rep_array(rep_vector(1.0, k), n)
            kept[1] = x
            kept .= 3.0
            sum(y) + 100.0 * sum(out[1]) + 1000.0 * sum(kept[2])
        end
        pi_dot_column(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            for i in 1:n
                out[i] = i * x
            end
            out[:, 1] .= 0.0
            out
        end
        pi_counts(x::vector[k], n::int)::real = begin
            out::vector[n, k]
            for i in 1:n
                out[i] = x
            end
            z = rep_vector(1.0, num_elements(out))
            num_elements(out) + 10.0 * sum(z) + 100.0 * dims(out)[1] + 1000.0 * dims(out)[2] + 10000.0 * length(out)
        end
        # A transposed vector is a row, and so is what is computed from it.
        pi_transposed(x::vector[k], M::matrix[k, k], a::real)::real = begin
            eta = x' * M + a
            y = exp(x' / 10.0)
            z = fmax(x', eta)
            v = inv_logit(x' * M / 100.0)'
            s = 0.0
            for j in 1:k
                s += eta[j] + 10.0 * y[j] + 100.0 * z[j] + 1000.0 * v[j]
            end
            eta[2] = 0.5
            s + eta[2] + eta * x
        end
        pi_shifted_row(x::vector[k], a::real) = x' + a
        pi_row_total(x::vector[k], w::row_vector[k]) = x' + w
        pi_written_rows(x::vector[k], w::row_vector[k], M::matrix[k, k])::real = begin
            y = x[1:2]' + 1.0
            y[2] = 0.5
            y[1] += 2.0
            z = x[1:2]' - 1.0
            z = w
            u = 2.0 * x[1:2]'
            u .= 3.0
            R = rep_array(x' + 1.0, 2)
            R[1] = M[1, 1:k]
            sum(y) + 10.0 * (z * x) + 100.0 * (R[1] * x) + 1000.0 * (R[2] * x) + 10000.0 * sum(u)
        end
        pi_mixed_rows(x::vector[k], w::row_vector[k], M::matrix[k, k], a::real)::real = begin
            eta = x' * M + w
            d = x' - w
            y = x' + exp(x' / 10.0) - w - a
            c = append_col(x', w + 1.0)
            s = 0.0
            for j in 1:k
                s += eta[j] + 10.0 * d[j] + 100.0 * y[j]
            end
            t = x' * M + w + a + exp(x' / 10.0)
            s += t[1] + pi_row_total(x, w) * M * x
            s + 1000.0 * c[3] + 10000.0 * (pi_shifted_row(x, a) * x)
        end
        pi_table(x::vector[k])::real[2, k] = begin
            A::real[2, k]
            for j in 1:k
                A[1, j] = x[j]
                A[2, j] = 10.0 * x[j]
            end
            A
        end
        pi_outer(x::vector[k])::matrix[k, k] = x * x'
        pi_table_rows(x::vector[k], idx::int[2])::real = begin
            A = pi_table(x)
            B::real[2, k] = pi_table(x)
            C = B
            c = append_array(A[1, idx], A[2, idx])
            d = append_array(C[1, 1:2], C[2, idx])
            M = pi_outer(x)
            c[3] + 10.0 * num_elements(c) + 100.0 * d[3] + 1000.0 * (M[1] * x) + M[2, 1:2] * x
        end
        pi_matrix_rows(M::matrix[m, k], x::vector[k], n::int, idx::int[2])::real = begin
            L = 2.0 * M
            L[1] = x'
            L[1] += x'
            out = rep_array(M, n)
            P = L[idx]
            M[2] * x + 10.0 * (L[1] * x) + 100.0 * (out[1][2] * x) + 1000.0 * (P[1] * x)
        end
        pi_dot_static(w::vector[2], n::int)::vector[n, 2] = begin
            out = rep_array(rep_vector(0.0, 2), n)
            out[1] .= w
            out
        end
    end
end
@testitem "slic: fewer indices than dimensions, and nested ones, mean what they do in Stan" tags=[:slic, :deffun, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup, JuliaCompatPartialIndices] begin
    using .StanBlocksTestSetup: stanc_compiles
    model = @slic (; w=[5.0, 6.0], v=[1.0, 2.0, 4.0], A=[1.0 2.0; 3.0 4.0], idx=[2, 1], obs=0.2) begin
        mu ~ normal(0.0, 1.0)
        obs ~ normal(mu, 1.0)
        typed = pi_typed(exp(mu) * w, 3)
        typed_fill = pi_typed_fill(exp(mu) * w, 3)
        typed_read = pi_typed_read(exp(mu) * w, 3)
        typed_static = pi_typed_static(exp(mu) * v, 3)
        typed_value = pi_typed_value(exp(mu) * w, 3)
        typed_rows = pi_typed_rows(exp(mu) * w, 3)
        typed_matrices = pi_typed_matrices(exp(mu) * A, w, 2)
        nested = pi_nested(exp(mu) * w, 2)
        nested_deep = pi_nested_deep(exp(mu) * w, 2)
        array_slice = pi_array_slice(exp(mu) * w, 2)
        chained = pi_chained(exp(mu) * A, w, 2)
        row_indices = pi_row_indices(exp(mu) * A, w, idx)
        slice_dot = pi_slice_dot(exp(mu) * v, w, 2)
        dot_entries = pi_dot_entries(exp(mu) * w, 2)
        dot_stored = pi_dot_stored(exp(mu) * w, 3)
        dot_column = pi_dot_column(exp(mu) * w, 3)
        counts = pi_counts(exp(mu) * w, 3)
        transposed = pi_transposed(exp(mu) * w, A, mu)
        mixed_rows = pi_mixed_rows(exp(mu) * w, w', A, mu)
        written_rows = pi_written_rows(exp(mu) * w, w', A)
        table_rows = pi_table_rows(exp(mu) * w, idx)
        matrix_rows = pi_matrix_rows(exp(mu) * A, w, 2, idx)
        dot_static = pi_dot_static(exp(mu) * w, 2)
    end
    @test stanc_compiles(model)
    p = instantiate(stan_model(model))
    names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
    mu = -0.3
    draw = BridgeStan.param_constrain(p.model, [mu]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(p.model, 1))
    w, v, A = exp(mu) * [5.0, 6.0], exp(mu) * [1.0, 2.0, 4.0], exp(mu) * [1.0 2.0; 3.0 4.0]
    kept = map(copy, (w, v, A))
    for (name, value) in (("typed_read", () -> pi_typed_read(w, 3)), ("typed_rows", () -> pi_typed_rows(w, 3)),
                          ("typed_matrices", () -> pi_typed_matrices(A, [5.0, 6.0], 2)),
                          ("nested_deep", () -> pi_nested_deep(w, 2)), ("array_slice", () -> pi_array_slice(w, 2)),
                          ("dot_stored", () -> pi_dot_stored(w, 3)), ("counts", () -> pi_counts(w, 3)),
                          ("transposed", () -> pi_transposed(w, [1.0 2.0; 3.0 4.0], mu)),
                          ("mixed_rows", () -> pi_mixed_rows(w, [5.0, 6.0], [1.0 2.0; 3.0 4.0], mu)),
                          ("written_rows", () -> pi_written_rows(w, [5.0, 6.0], [1.0 2.0; 3.0 4.0])),
                          ("table_rows", () -> pi_table_rows(w, [2, 1])),
                          ("matrix_rows", () -> pi_matrix_rows(A, [5.0, 6.0], 2, [2, 1])),
                          ("chained", () -> pi_chained(A, [5.0, 6.0], 2)),
                          ("row_indices", () -> pi_row_indices(A, [5.0, 6.0], [2, 1])))
        @test only(draw[names .== name]) ≈ value() rtol=1e-13
    end
    for (name, value) in (("typed", () -> pi_typed(w, 3)), ("typed_fill", () -> pi_typed_fill(w, 3)),
                          ("typed_static", () -> pi_typed_static(v, 3)), ("typed_value", () -> pi_typed_value(w, 3)),
                          ("nested", () -> pi_nested(w, 2)), ("slice_dot", () -> pi_slice_dot(v, [5.0, 6.0], 2)),
                          ("dot_entries", () -> pi_dot_entries(w, 2)),
                          ("dot_column", () -> pi_dot_column(w, 3)), ("dot_static", () -> pi_dot_static(w, 2)))
        @test [[only(draw[names .== "$name.$i.$j"]) for j in eachindex(entry)] for (i, entry) in enumerate(value())] ≈
            value() rtol=1e-13
    end
    @test (w, v, A) == kept
    # A known size stays known, and the compiler knows the type of each result.
    @test @inferred(pi_typed(w, 3))[2] == 2 * w
    @test @inferred(pi_typed_static(v, 3)) isa Vector{<:StanBlocks.StaticArrays.SVector{2}}
    @test @inferred(pi_nested(w, 2)) isa Vector{<:StanBlocks.StaticArrays.SVector{3}}
    @test @inferred(pi_row_indices(A, w, [2, 1])) isa Float64
    @test @inferred(pi_transposed(w, A, mu)) isa Float64
    @test @inferred(pi_mixed_rows(w, w, A, mu)) isa Float64
    @test @inferred(pi_written_rows(w, w, A)) isa Float64
    @test @inferred(pi_matrix_rows(A, w, 2, [2, 1])) isa Float64
end
@testitem "slic: what a tuple or a record binds in @juliacompat is a local of its own" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    @deffun @juliacompat begin
        tb_last_row(M::matrix[m, k], x::vector[k])::real = begin
            L = 2.0 * M
            L[1] = x'
            L[end] * x + 100.0 * (L[1] * x)
        end
        tb_dot_columns(x::vector[k], w::vector[n], n::int)::vector[n, k] = begin
            out = rep_array(x, n)
            out[1:n, 2] .= w
            out
        end
        tb_wrong_size(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            out[1] = rep_vector(1.0, k + 1)
            out
        end
        tb_wrong_sizes(x::vector[k], n::int)::vector[n, k] = begin
            out::vector[n, k]
            out[1:n] = rep_array(rep_vector(1.0, k + 1), n)
            out
        end
        tb_closure_row(x::vector[k])::real = begin
            y = x[1:2]' + 1.0
            y[2] = 0.5
            f = i -> y[i]
            f(1) + f(2)
        end
        tb_row_made(x::vector[k])::row_vector[k] = x'
        tb_row_mixed(x::vector[k], w::row_vector[k])::row_vector[k] = fmax(x', w)
        tb_row_sum(x::vector[k], w::row_vector[k])::row_vector[k] = x' + w + 1.0
        tb_row_plain(x::vector[k], w::row_vector[k]) = x' + w
        tb_row_calls(x::vector[k], w::row_vector[k])::real =
            tb_row_made(x) * x + tb_row_mixed(x, w) * x + tb_row_sum(x, w) * x + tb_row_plain(x, w) * x
        tb_row_slice(x::vector[k], w::row_vector[k])::real = begin
            z = x[1:2]' - 1.0
            z[1:2] = w
            z * x
        end
        tb_dictionary(d) = begin
            y = d[:a] + 1.0
            y[1] = 0.0
            z = d[:a]
            z[1] = 0.0
            sum(y) + 10.0 * sum(z)
        end
        tb_inner_structs(p, ps) = begin
            a = p.a.a
            a[1] = 0.0
            b = ps[1].a
            b[1] = 0.0
            sum(a) + 10.0 * sum(b)
        end
        tb_parts(x::vector[k])::real = begin
            t = (2.0 * x, 3.0 * x)
            t[1][2] = 0.0
            sum(t[1])
        end
        tb_static_parts(x::real)::real = begin
            t = (rep_vector(x, 2), rep_vector(x, 3))
            t[2][3] = 0.0
            sum(t[1]) + 10.0 * sum(t[2])
        end
        tb_struct_field(p) = begin
            a = p.a
            a[1] = 0.0
            sum(a) + p.b
        end
        tb_local_record(p) = begin
            local (; a, b) = p
            a[1] = 0.0
            sum(a) + b
        end
        tb_own_record(x::vector[k])::real = begin
            p = (; a=x, m=rep_array(x, 2))
            p.a[1] = 0.0
            p.m .= 0.0
            q = (; a=x)
            q.a .= 0.0
            sum(x) + 100.0 * sum(p.a) + sum(p.m[1])
        end
        tb_record(p) = begin
            (; a, b) = p
            a[1] = 0.0
            sum(a) + b
        end
        tb_record_call(x::vector[k])::vector[k] = begin
            (; b, a) = (; a=x, b=2.0)
            a[1] = b
            a
        end
        tb_function(x::vector[k])::vector[k] = begin
            (scale, s) = (y -> 2.0 * y, 1.0)
            scale(x) + s
        end
        tb_loop_function(x::vector[k])::real = begin
            total = 0.0
            for (f, s) in ((sum, 1.0), (y -> y[1], 10.0))
                total += s * f(x)
            end
            total
        end
        tb_field_dot(p, w) = begin
            p.m .= w
            p.m[1][1] = 0.0
            w[1]
        end
    end
    # The module's own function of that name must not be the one that is called.
    scale(x) = error("called the module's `scale`")
    M, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    @test @inferred(tb_last_row(M, x)) == 78.0 + 6100.0
    @test tb_dot_columns(x, [7.0, 8.0, 9.0], 3) == [[5.0, 7.0], [5.0, 8.0], [5.0, 9.0]]
    @test_throws DimensionMismatch tb_wrong_size(x, 2)
    @test_throws DimensionMismatch tb_wrong_sizes(x, 2)
    @test tb_closure_row(x) == 6.5
    @test tb_row_slice(x, [1.0, 2.0]) == 17.0
    # A declared `row_vector` result is a plain vector for Julia, however it was made.
    @test tb_row_made(x) == x && tb_row_made(x) isa Vector
    @test tb_row_mixed(x, [1.0, 9.0]) == [5.0, 9.0] && tb_row_mixed(x, [1.0, 9.0]) isa Vector
    @test tb_row_sum(x, [1.0, 2.0]) == [7.0, 9.0] && tb_row_sum(x, [1.0, 2.0]) isa Vector
    @test tb_row_plain(x, [1.0, 2.0]) == [6.0 8.0]
    @test @inferred(tb_row_calls(x, [1.0, 2.0])) == 61.0 + 61.0 + 89.0 + 78.0
    d = Dict(:a => [1.0, 3.0])
    @test tb_dictionary(d) == 4.0 + 30.0 && d[:a] == [1.0, 3.0]
    @test @inferred(tb_parts(x)) == 10.0
    @test @inferred(tb_static_parts(2.0)) == 4.0 + 40.0
    @eval begin
        struct FieldRecord
            a::Vector{Float64}
            b::Float64
        end
        struct NestedRecord
            a::FieldRecord
        end
    end
    for p in ((; a=[1.0, 2.0], b=3.0), Base.invokelatest(FieldRecord, [1.0, 2.0], 3.0))
        for f in (tb_record, tb_struct_field, tb_local_record)
            @test f(p) == 5.0
            @test p.a == [1.0, 2.0]
        end
    end
    inner = Base.invokelatest(FieldRecord, [1.0, 2.0], 3.0)
    @test tb_inner_structs((; a=inner), [inner]) == 2.0 + 20.0 && inner.a == [1.0, 2.0]
    @test tb_inner_structs(Base.invokelatest(NestedRecord, inner), [inner]) == 2.0 + 20.0 && inner.a == [1.0, 2.0]
    @test tb_own_record(x) == 11.0 + 600.0 && x == [5.0, 6.0]
    @test tb_record_call(x) == [2.0, 6.0] && x == [5.0, 6.0]
    @test tb_function(x) == [11.0, 13.0]
    @test tb_loop_function(x) == 11.0 + 50.0
    @test tb_field_dot((; m=[[1.0], [2.0]]), [[3.0], [4.0]]) == [3.0]
end
