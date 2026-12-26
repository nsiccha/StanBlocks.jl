"""
A function with two methods of which one has a default. A call that leaves the default out
fits both. Julia takes the more special method, and of two equal ones the later. Stan code
always took the one with the default (todo 1ghkck3).
"""
@testmodule DefaultMethods begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    const X = [1.0, 2.0, 4.0]
    @deffun @juliacompat begin
        # The same arguments: the later method counts.
        dm_later(a::real, b = 2.0)::real = begin 10.0 * b end
        dm_later(a::real)::real = begin 1.0 end
        dm_earlier(a::real)::real = begin 1.0 end
        dm_earlier(a::real, b = 2.0)::real = begin 10.0 * b end
        # A row is an `any_vector` too, and an integer is a real number.
        dm_row(a::row_vector[n])::real = begin 1.0 end
        dm_row(a::any_vector[n], b = 2.0)::real = begin 10.0 * b end
        dm_integer(a::real, b = 2.0)::real = begin 10.0 * b end
        dm_integer(a::int)::real = begin 1.0 end
        dm_any(a, b = 2.0)::real = begin 10.0 * b end
        dm_any(a::vector[n])::real = begin 1.0 end
        # Here the method with the default is the more special one.
        dm_special(a)::real = begin 1.0 end
        dm_special(a::vector[n], b = 2.0)::real = begin 10.0 * b end
        dm_keyword(a::vector[n]; c = 1.0)::real = begin c end
        # Only the second one takes a keyword.
        dm_with_keyword(a::int)::real = begin 1.0 end
        dm_with_keyword(a::real; c = 1.0)::real = begin 10.0 * c end
        dm_keyword(a::vector[n], b = 2.0; c = 1.0)::real = begin 10.0 * b * c end
    end
    const CASES = (
        later = (1.0, :(dm_later(x[1]))),
        later_given = (30.0, :(dm_later(x[1], 3.0))),
        earlier = (20.0, :(dm_earlier(x[1]))),
        row = (1.0, :(dm_row(rep_row_vector(1.0, k)))),
        column = (20.0, :(dm_row(x))),
        integer = (1.0, :(dm_integer(k))),
        real_number = (20.0, :(dm_integer(x[1]))),
        any_special = (1.0, :(dm_any(x))),
        any_other = (20.0, :(dm_any(x[1]))),
        special = (20.0, :(dm_special(x))),
        special_other = (1.0, :(dm_special(x[1]))),
        keyword = (20.0, :(dm_keyword(x))),
        keyword_given = (60.0, :(dm_keyword(x; c = 3.0))),
        with_keyword = (30.0, :(dm_with_keyword(k; c = 3.0))),
        without_keyword = (1.0, :(dm_with_keyword(k))),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:dm_call_, name))(x::vector[k])::real = begin $call end))
    end
    # The generated quantities `v_i`, one for each case.
    stan_values() = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=3, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, i)) = $(Symbol(:dm_call_, name))(x)) for (i, name) in enumerate(keys(CASES))]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(collect(keys(CASES)))]
    end
end

@testitem "slic: a call without a default takes the method that Julia takes" tags=[:slic, :deffun, :bridgestan, :regression] setup=[DefaultMethods] begin
    D = DefaultMethods
    @testset "$name" for (name, (want, _), stan) in zip(keys(D.CASES), D.CASES, D.stan_values())
        @test getproperty(D, Symbol(:dm_call_, name))(D.X) ≈ want
        @test stan ≈ want
    end
end
