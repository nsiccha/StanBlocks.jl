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
