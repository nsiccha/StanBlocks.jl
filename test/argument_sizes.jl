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
        if want isa Real
            @test A.in_julia(call) ≈ want
            @test A.in_stan(i) ≈ want
        else
            @test_throws DimensionMismatch A.in_julia(call)
            @test_throws want A.in_stan(i)
        end
    end
end
