using TestItemRunner

"""
Values of several draws. The shape of a result follows the shape of `draws`: a matrix
or a list of draws gives a matrix with one column per draw, also for one draw. One
seed draws everything from one generator; a list of seeds gives each draw its own.
"""
@testitem "slic: predictions and constrained values keep one column or row per draw" tags=[:slic, :descriptor, :regression, :bridgestan] setup=[StanBlocksImports] begin
    m = @slic (; y = [0.1, -0.4, 0.9]) begin
        mu ~ normal(0.0, 1.0)
        sigma ~ exponential(1.0)
        y ~ normal(mu, sigma)
    end
    d = stan_descriptor(m)
    problem = stan_execute(d, :fit)
    sm = problem.model
    Q = [0.3 -0.2 1.1; 0.1 0.4 -0.6]
    predict(draws, seed) = stan_execute(d, :predict; problem, draws, seed).y_gen
    pointwise(draws, seed) = stan_execute(d, :pointwise_loglik; problem, draws, seed).y_likelihood

    # One vector is one draw, and its result a vector.
    one = predict(Q[:, 1], 7)
    @test one isa Vector{Float64} && length(one) == 3
    for draws in (Q[:, 1:1], [Q[:, 1]])
        @test predict(draws, 7) isa Matrix{Float64}
        @test predict(draws, 7) == reshape(one, 3, 1)
        @test pointwise(draws, 7) == reshape(pointwise(Q[:, 1], 7), 3, 1)
    end
    @test size(predict(zeros(2, 0), 7)) == (3, 0)

    # The values BridgeStan gives with one generator for all draws, in their order.
    names = BridgeStan.param_names(sm; include_tp=true, include_gq=true)
    rng = BridgeStan.StanRNG(sm, 7)
    direct = [BridgeStan.param_constrain(sm, Q[:, j]; include_tp=true, include_gq=true, rng) for j in 1:3]
    rows = findall(startswith("y_gen"), names)
    @test predict(Q, 7) == [direct[j][i] for i in rows, j in 1:3]
    @test predict([Q[:, j] for j in 1:3], 7) == predict(Q, 7)

    # A seed per draw: each column is the draw's own call.
    seeds = [7, 8, 7]
    @test predict(Q, seeds) == [predict(Q[:, j], seeds[j])[i] for i in 1:3, j in 1:3]
    @test_throws "2 seeds for 3 draws" predict(Q, [1, 2])

    # All values by name, one row per draw.
    all_values = stan_constrain_draws(problem, Q; seed=7)
    @test all_values.names == names
    @test all_values.values isa Matrix{Float64}
    @test all_values.values == [direct[j][i] for j in 1:3, i in eachindex(names)]
    @test all_values.values[:, only(findall(==("sigma"), names))] ≈ exp.(Q[2, :])
    @test stan_constrain_draws(sm, Q; seed=7) == all_values
    @test stan_constrain_draws(problem, Q[:, 1]; seed=7).values == all_values.values[1:1, :]
    @test stan_constrain_draws(problem, Q; seed=seeds).values[3, :] ==
        stan_constrain_draws(problem, Q[:, 3]; seed=7).values[1, :]
    @test size(stan_constrain_draws(problem, zeros(2, 0); seed=7).values) == (0, length(names))
end
