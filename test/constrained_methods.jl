"""
Verify `slic: methods that differ only in a constrained type both reach Stan`.

A `simplex` is a `vector` in the signature of a Stan function, and a Cholesky factor a
`matrix`. Two methods that differ only there became one Stan function, the one that was
called first, and the other calls ran it too, without a message (todo `0r3spv6`).
"""
@testmodule ConstrainedMethods begin
    using StanBlocks
    import BridgeStan
    import StanBlocks.stan: @deffun, stan_code, instantiate
    @deffun begin
        cm_of(v::vector[n])::real = 1.0 * v[1]
        cm_of(v::simplex[n])::real = 100.0 * v[1]
        cm_of(v::ordered[n])::real = 1000.0 * v[1]
        cm_of(v::positive_ordered[n])::real = 10000.0 * v[1]
        cm_of(M::matrix[m, n])::real = 1.0 * M[2, 1]
        cm_of(M::cholesky_factor_corr[n])::real = 100.0 * M[2, 1]
        cm_of(M::cov_matrix[n])::real = 1000.0 * M[2, 1]
        cm_keyed(v::vector[n]; k)::real = k * v[1]
        cm_keyed(v::simplex[n]; k)::real = 100.0 * k * v[1]
        # One method for both. The second one calls two methods.
        cm_same(v::vector[n])::real = 3.0 * v[2]
        cm_calls(v)::real = 1.0 + cm_of(v)
        cm_both(p, x)::real = cm_of(p) + cm_of(x)
        cm_part(t)::real = cm_of(t[1]) + t[2]
        cm_named(t::ntup)::real = cm_of(t.a)
    end
    const data = (; y=0.2, x=[0.5, 1.5, 2.5], N=[3.0 0.1; 0.2 4.0])
    model(value) = StanBlocks.stan.SlicModel(:(begin
        p::simplex[3] ~ dirichlet([1.0, 1.0, 1.0])
        o::ordered[3] ~ normal(0.0, 1.0)
        q::positive_ordered[3] ~ normal(0.0, 1.0)
        L::cholesky_factor_corr[2] ~ lkj_corr_cholesky(2.0)
        S::cov_matrix[2] ~ inv_wishart(4.0, [[1.0, 0.0]', [0.0, 1.0]'])
        z = $value
        y ~ normal(sum(z), 1.0)
    end), Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    # The definitions of one's own functions in the Stan code.
    defined(m, stem) = sort!(unique(String(first(x.captures)) for x in eachmatch(Regex("^\\w+ (\\w*$(stem)\\w*)\\(", "m"), stan_code(m))))
end

@testitem "slic: methods that differ only in a constrained type both reach Stan" tags=[:slic, :descriptor, :regression, :bridgestan] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: data, model, defined
    import BridgeStan
    import StanBlocks.stan: instantiate, stan_code
    (; x, N) = data
    # Each entry of `z` in one compiled model, at a point where all values differ.
    calls = [
        :(cm_of(p)) => v -> 100 * v.p[1], :(cm_of(x)) => v -> x[1], :(cm_of(o)) => v -> 1000 * v.o[1],
        :(cm_of(q)) => v -> 10000 * v.q[1], :(cm_of(L)) => v -> 100 * v.L[2, 1], :(cm_of(N)) => v -> N[2, 1],
        :(cm_of(S)) => v -> 1000 * v.S[2, 1], :(cm_of(2.0 * p)) => v -> 2 * v.p[1],
        :(cm_keyed(p; k=2.0)) => v -> 200 * v.p[1], :(cm_keyed(x; k=2.0)) => v -> 2 * x[1],
        :(cm_calls(p)) => v -> 1 + 100 * v.p[1], :(cm_calls(x)) => v -> 1 + x[1],
        :(cm_both(p, x)) => v -> 100 * v.p[1] + x[1], :(cm_both(x, p)) => v -> x[1] + 100 * v.p[1],
        :(cm_part((p, 1.0))) => v -> 100 * v.p[1] + 1, :(cm_part((x, 1.0))) => v -> x[1] + 1,
        :(cm_named((; a=p, b=1.0))) => v -> 100 * v.p[1], :(cm_named((; a=x, b=1.0))) => v -> x[1],
        :(cm_same(p)) => v -> 3 * v.p[2], :(cm_same(x)) => v -> 3 * x[2],
    ]
    for order in (calls, reverse(calls))
        m = model(Expr(:vect, first.(order)...))
        p = instantiate(m).model
        θ = collect(range(-0.6, 0.7; length=BridgeStan.param_unc_num(p)))
        names = BridgeStan.param_names(p; include_tp=true, include_gq=true)
        vals = BridgeStan.param_constrain(p, θ; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p, 1))
        part(n) = vals[startswith.(names, string(n, "."))]
        at = (; p=part(:p), o=part(:o), q=part(:q), L=reshape(part(:L), 2, 2), S=reshape(part(:S), 2, 2))
        for ((call, julia), got) in zip(order, part(:z))
            @testset "$call" begin
                @test got ≈ julia(at) rtol = 1e-6
            end
        end
        @test allunique(d.signature for d in stan_descriptor(m).definitions)
        @test all(d -> occursin(d.source, stan_code(m)), stan_descriptor(m).definitions)
    end
end

@testitem "slic: a method that takes a constrained type and a plain one is one Stan function" tags=[:slic, :regression] setup=[StanBlocksImports, ConstrainedMethods] begin
    using .ConstrainedMethods: model, defined
    # As before, a function gets a second name only if a program needs both methods.
    for (value, stem, want) in (
        (:(cm_same(p) + cm_same(x)), "cm_same", ["cm_same"]), (:(cm_same(x) + cm_same(o) + cm_same(p)), "cm_same", ["cm_same"]),
        (:(cm_of(p)), "cm_of", ["cm_of"]), (:(cm_of(x)), "cm_of", ["cm_of"]),
        (:(cm_calls(p)), "cm_", ["cm_calls", "cm_of"]),
        (:(cm_of(p) + cm_of(x)), "cm_of", ["cm_of", "cm_of__2"]),
        (:(cm_calls(p) + cm_calls(x)), "cm_", ["cm_calls", "cm_calls__2", "cm_of", "cm_of__2"]),
    )
        @test defined(model(value), stem) == want
    end
end
