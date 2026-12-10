using TestItemRunner

"""
A downstream vector prior supplies its intrinsic support as ordinary Julia
vectors. Normalising those values into Stan vector literals must retain their
data-only status, so reflection can evaluate every coordinate's bounds.
"""
@testitem "slic: descriptor resolves literal vector family constraints" tags=[:slic, :descriptor, :regression, :stanc] begin
    using StanBlocks
    using LinearAlgebra: transpose, adjoint
    const SB = StanBlocks
    bounds = (; lower=[-Inf, -2.0, -0.5], upper=[Inf, 0.5, 1.5])
    density = :(@lpxf literal_support_lpdf(x::vector[n])::real = std_normal_lpdf(x))
    pointwise = :(literal_support_lpdfs(x::vector[n])::vector[n] = std_normal_lpdfs(x))
    rng = :(literal_support_rng(vector[n])::vector[n] = rep_vector(0.0, n))
    spellings = (identity, adjoint, transpose, xs -> Expr(:vect, xs...))
    programs = String[]

    for spelling in spellings
        family = ValueFamily(:literal_support, :lpdf, density, pointwise, rng,
            @__MODULE__; support=map(spelling, bounds))
        inferred = SB.SlicModel(quote
            beta ~ $family(; n=3)
            y ~ normal(sum(beta), 1.)
        end, Dict{Symbol,Any}(:y => 0.25), @__MODULE__)
        typed = SB.SlicModel(quote
            beta::vector[3] ~ $family()
            y ~ normal(sum(beta), 1.)
        end, Dict{Symbol,Any}(:y => 0.25), @__MODULE__)
        for model in (inferred, typed)
            code = stan_code(model)
            push!(programs, code)
            descriptor = stan_descriptor(model)
            beta = only(o for o in descriptor.outputs if o.name === :beta)
            @test beta.kind === :parameter
            @test beta.dims == (3,)
            @test beta.constraint_values == bounds
            @test stan_code(descriptor.model) == code
            @test occursin("vector<lower=[negative_infinity(), -2.0, -0.5]', upper=[positive_infinity(), 0.5, 1.5]'>[3] beta;", code)
        end
    end
    @test all(==(first(programs)), programs)
    @test SB.stanc_check(first(programs); warn_pedantic=false).ok

    # Method-based families use the same path as value families. Affine
    # constraints also pass through this literal-vector normalisation.
    @deffun begin
        @lpxf literal_affine_lpdf(x::vector[n])::real = std_normal_lpdf(x)
        literal_affine_lpdfs(x::vector[n])::vector[n] = std_normal_lpdfs(x)
        literal_affine_rng(vector[n])::vector[n] = rep_vector(0.0, n)
    end
    SB.autokwargs(::SB.CanonicalExpr{typeof(literal_affine)}) =
        (; offset=[-0.5, 1.0], multiplier=[1.5, 2.0])
    affine = @slic (; y=0.25) begin
        beta ~ literal_affine(; n=2)
        y ~ normal(sum(beta), 1.)
    end
    @test only(o.constraint_values for o in stan_descriptor(affine).outputs if o.name === :beta) ==
        (; offset=[-0.5, 1.0], multiplier=[1.5, 2.0])

    # The existing parameter-dependent contract is preserved: reflection
    # cannot give this vector bound a value without a posterior draw.
    dependent = @slic (; y=0.25) begin
        a ~ normal(0., 1.)
        beta::vector[2] ~ normal(0., 1.; lower=[a, a + 1.])
        y ~ normal(a + sum(beta), 1.)
    end
    @test only(o.constraint_values for o in stan_descriptor(dependent).outputs if o.name === :beta) ==
        (; lower=nothing)
end
