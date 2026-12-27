"""
A size in brackets that is also an argument: `f(s::vector[n], n::int)`. The Julia method stops
where `s` has another size than `n`. Stan code took any `n` without a message (todo 181mxuu).
"""
@testmodule ArgumentSizes begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    const X = [1.0, 2.0]
    @deffun @juliacompat begin
        sz_default(s::vector[n], n::int = 3)::real = begin n * sum(s) end
        sz_typed(s::vector[n], n::int)::real = begin n * sum(s) end
        sz_untyped(s::vector[n], n)::real = begin n * sum(s) end
        sz_before(n::int, s::vector[n])::real = begin n * sum(s) end
        sz_matrix(M::matrix[m, n], n::int, m::int)::real = begin m + 10.0 * n + sum(M) end
        sz_shared(a::vector[n], b::vector[n], n::int)::real = begin n * dot_product(a, b) end
        sz_row(r::row_vector[n], n::int)::real = begin n * sum(r) end
        # The check reads the size that the caller gives.
        sz_assigned(s::vector[n], n::int)::real = begin n = n + 1; n * sum(s) end
        sz_result(s::vector[n], n::int)::vector[n] = begin w::vector[n] = 2.0 * s; w end
        sz_keyword(s::vector[n]; n::int = 2)::real = begin n * sum(s) end
        # An array without entries has no other size in Stan.
        sz_array(a::real[p, n], p::int, n::int)::real = begin
            s = 0.0
            for i in 1:p; for j in 1:n; s += a[i, j]; end; end
            s + 10.0 * n
        end
        sz_empty(x::vector[k])::real = begin a::real[0, k]; sz_array(a, 0, k) end
        sz_entries(x::vector[k], n::int)::real = begin
            a::real[2, k]
            for j in 1:k; a[1, j] = x[j]; a[2, j] = 2.0 * x[j]; end
            sz_array(a, 2, n)
        end
    end
    # A Julia method can't take an array of vectors.
    @deffun begin
        sz_vectors(a::vector[p, n], p::int, n::int)::real = begin
            s = 0.0
            for i in 1:p; s += sum(a[i]); end
            s + 10.0 * n
        end
        sz_no_vectors(x::vector[k])::real = begin a::vector[0, k]; sz_vectors(a, 0, k) end
        sz_two_vectors(x::vector[k], n::int)::real = begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; sz_vectors(a, 2, n) end
    end
    # The value, or the argument that has another size.
    const CASES = (
        default = ("`s` dim 1", :(sz_default(x))),
        default_given = (6.0, :(sz_default(x, 2))),
        typed = (6.0, :(sz_typed(x, 2))),
        typed_other = ("`s` dim 1", :(sz_typed(x, 1))),
        untyped = (6.0, :(sz_untyped(x, 2))),
        untyped_other = ("`s` dim 1", :(sz_untyped(x, 3))),
        before = (6.0, :(sz_before(2, x))),
        before_other = ("`s` dim 1", :(sz_before(1, x))),
        matrix = (31.0, :(sz_matrix(x * x', 2, 2))),
        matrix_rows = ("`M` dim 1", :(sz_matrix(x * x', 2, 3))),
        matrix_columns = ("`M` dim 2", :(sz_matrix(x * x', 1, 2))),
        shared = (10.0, :(sz_shared(x, x, 2))),
        shared_other = ("`a` dim 1", :(sz_shared(x, x, 5))),
        row = (6.0, :(sz_row(x', 2))),
        assigned = (9.0, :(sz_assigned(x, 2))),
        assigned_other = ("`s` dim 1", :(sz_assigned(x, 3))),
        result = (6.0, :(sum(sz_result(x, 2)))),
        result_other = ("`s` dim 1", :(sum(sz_result(x, 1)))),
        keyword = (6.0, :(sz_keyword(x))),
        keyword_other = ("`s` dim 1", :(sz_keyword(x; n = 1))),
        empty = (20.0, :(sz_empty(x))),
        entries = (29.0, :(sz_entries(x, 2))),
        entries_other = ("`a` dim 2", :(sz_entries(x, 1))),
        vectors_empty = (20.0, :(sz_no_vectors(x))),
        vectors = (29.0, :(sz_two_vectors(x, 2))),
        vectors_other = ("`a` dim 2", :(sz_two_vectors(x, 1))),
    )
    in_julia(call) = Core.eval(@__MODULE__, :(let x = X; $call end))
    # The generated quantity `v_i` of case `i` alone: a `reject` ends the whole draw.
    in_stan(i) = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=2, pick=$i, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, j)) = pick == $j ? $call : 0.0) for (j, (_, call)) in enumerate(CASES)]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        only(draw[names .== "v_$i"])
    end
end

@testitem "slic: a size that is also an argument is checked in Stan code" tags=[:slic, :deffun, :juliacompat, :bridgestan] setup=[ArgumentSizes] begin
    A = ArgumentSizes
    @testset "$name" for (i, (name, (want, call))) in enumerate(pairs(A.CASES))
        in_julia = !startswith(string(name), "vectors")
        if want isa Real
            in_julia && @test A.in_julia(call) ≈ want
            @test A.in_stan(i) ≈ want
        else
            in_julia && @test_throws DimensionMismatch A.in_julia(call)
            @test_throws want A.in_stan(i)
        end
    end
end
