@testsnippet JuliaCompatResultReuse begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    using StanBlocks.StaticArrays: SVector
    const MF = StanBlocks.MutatingFunctions
    @deffun @juliacompat begin
        # Selected entries of a vector whose length is known only at run time,
        # zero elsewhere.
        rr_select(x::vector[n], keep::int[n])::vector[n] = begin
            out = rep_vector(0., n)
            for i in 1:n
                if keep[i] == 1
                    out[i] = exp(x[i])
                end
            end
            out
        end
        # A typed declaration, returned with `return`.
        rr_cumprod(x::vector[n])::vector[n] = begin
            out::vector[n] = rep_vector(1., n)
            for i in 2:n
                out[i] = out[i - 1] * x[i]
            end
            return out
        end
        # A matrix, and an integer array with updating writes.
        rr_outer(x::vector[m], y::vector[n])::matrix[m, n] = begin
            P = rep_matrix(0., m, n)
            for i in 1:m
                for j in 1:n
                    P[i, j] = x[i] * y[j]
                end
            end
            P
        end
        rr_counts(k::int[n], m::int)::int[m] = begin
            c = rep_array(0, m)
            for i in 1:n
                c[k[i]] += 1
            end
            c
        end
        # A size known when the method compiles: the result is a static vector.
        rr_small(x::vector[3])::vector[3] = begin
            out = rep_vector(0., 3)
            out[2] = x[2]
            out
        end
        # No form: the result is a new value computed from the filled local, an
        # early return can hand back an argument, or the local is rebound.
        rr_shifted(x::vector[n])::vector[n] = begin
            out = rep_vector(0., n)
            for i in 1:n
                out[i] = x[i]
            end
            out + x
        end
        rr_early(x::vector[n], flag::int)::vector[n] = begin
            out = rep_vector(0., n)
            if flag == 1
                return x
            end
            out
        end
        rr_rebound(x::vector[n])::vector[n] = begin
            out = rep_vector(0., n)
            out = x * 2.
            out
        end
    end
    const GENERIC_APPLY = which(MF.apply!!, Tuple{Any,Any,Vararg{Any}})
    registered(f, types...) = which(MF.apply!!, Tuple{types[1],typeof(f),types[2:end]...}) !== GENERIC_APPLY
    # Bytes one call allocates, specialized on the function and its arguments.
    allocated(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); @allocated f(args...))
end

"""
A `@juliacompat` method whose result is a local filled once by `rep_vector`,
`rep_array` or `rep_matrix` and returned as that local also registers a
`MutatingFunctions.apply!!` form, which fills a caller's array instead of
allocating (snag `a-stanblocks-def-e33a9bbc`). A caller holding owned storage,
such as ReactiveKernels' non-allocating preparation, asks that registry. Each
call gives the ordinary method's values, including the fill value for every
entry the body leaves untouched.
"""
@testitem "slic: @juliacompat results filled by rep_* reuse a caller's array" tags=[:slic, :regression] setup=[JuliaCompatResultReuse] begin
    V, I = Vector{Float64}, Vector{Int}
    @test registered(rr_select, V, V, I)
    @test registered(rr_cumprod, V, V)
    @test registered(rr_outer, Matrix{Float64}, V, V)
    @test registered(rr_counts, I, I, Int)
    @test !registered(rr_shifted, V, V)
    @test !registered(rr_early, V, V, Int)
    @test !registered(rr_rebound, V, V)

    n = 40
    xs = [0.1 .* sin.((1:n) .+ k) for k in 1:3]
    keeps = [Int.(isodd.(1:n)), Int.(iseven.(1:n)), Int.((1:n) .% 3 .== 0)]
    cache = fill(NaN, n)
    for t in 1:6
        x, keep = xs[mod1(t, 3)], keeps[mod1(t, 3)]
        r = MF.apply!!(cache, rr_select, x, keep)
        @test r === cache
        @test r == rr_select(x, keep)
        @test all(iszero, r[keep .== 0])
    end
    @test allocated(MF.apply!!, cache, rr_select, xs[1], keeps[1]) == 0
    # `apply_fixed!!` reaches the same form with the cache itself.
    @test MF.apply_fixed!!(cache, rr_select, xs[2], keeps[2]) === cache
    @test cache == rr_select(xs[2], keeps[2])

    c = zeros(n)
    @test MF.apply!!(c, rr_cumprod, xs[1]) === c
    @test c == rr_cumprod(xs[1])
    @test allocated(MF.apply!!, c, rr_cumprod, xs[1]) == 0
    P = zeros(4, 5)
    @test MF.apply!!(P, rr_outer, xs[1][1:4], xs[2][1:5]) === P
    @test P == rr_outer(xs[1][1:4], xs[2][1:5])
    counts = fill(7, 3)
    @test MF.apply!!(counts, rr_counts, [1, 3, 3, 2, 3], 3) === counts
    @test counts == [1, 1, 3]

    # The method itself still returns a new array on every call.
    @test rr_select(xs[1], keeps[1]) !== rr_select(xs[1], keeps[1])
    # A static result stays static; the cache is not used.
    s = MF.apply!!(zeros(3), rr_small, [1.0, 2.0, 3.0])
    @test s isa SVector{3,Float64} && s == [0.0, 2.0, 0.0]
end

"""
The form uses the caller's array only when it is the ordinary result's type and
size and shares no memory with an argument. Otherwise it returns the ordinary
result and leaves the array as it was.
"""
@testitem "slic: a @juliacompat result fills only a matching, unshared array" tags=[:slic, :regression] setup=[JuliaCompatResultReuse] begin
    x, keep = [0.3, -0.2, 0.5], [1, 0, 1]
    for cache in (fill(9.0, 4), fill(9.0f0, 3), fill(9, 3))
        before = copy(cache)
        fresh = MF.apply!!(cache, rr_select, x, keep)
        @test fresh !== cache && fresh == rr_select(x, keep) && cache == before
    end
    # The cache is the argument the body still reads after the fill.
    y = copy(x)
    r = MF.apply!!(y, rr_cumprod, y)
    @test r !== y && y == x && r == rr_cumprod(x)
    @test MF.apply_fixed!!(fill(9.0, 4), rr_select, x, keep) == rr_select(x, keep)
end

"""
Enzyme differentiates the form: the gradient through a filled cache is the
gradient of the ordinary method, and nothing flows to the cache's old contents.
"""
@testitem "slic: a reused @juliacompat result is Enzyme differentiable" tags=[:slic, :ad, :regression] setup=[JuliaCompatResultReuse, EnzymeGradient] begin
    keep = [1, 0, 1, 1, 0]
    x = [0.3, -0.2, 0.5, 0.1, 0.7]
    fresh(x) = sum(abs2, rr_select(x, keep))
    reused(cache, x) = sum(abs2, MF.apply_fixed!!(cache, rr_select, x, keep))
    value, (dx,) = gradient(fresh, x)
    rvalue, (dcache, rdx) = gradient(reused, fill(4.0, 5), x)
    @test rvalue == value
    @test rdx ≈ dx rtol=1e-14
    @test all(iszero, dcache)
    @test dx ≈ [2exp(2x[i]) * keep[i] for i in 1:5] rtol=1e-14
end
