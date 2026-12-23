@testitem "ReactiveKernels translates log-exp Julia builtins" tags=[:reactivekernels] setup=[LogExpJuliaFixtures] begin
    using ReactiveKernels, ReactiveKernelsJAX

    @kernel log_exp_kernel(x::Float64) = begin
        soft = softplus_value(x)
        log_sigmoid = log_logistic_value(x)
        log_complement = log_complement_value(-exp(x))
        return soft, log_sigmoid, log_complement
    end
    @kernel log_exp_vector_kernel(x::Vector{Float64}) = begin
        soft = softplus_value(x)
        log_sigmoid = log_logistic_value(x)
        return soft, log_sigmoid
    end
    scalar = jax_source(log_exp_kernel; have=(:x,))
    vector = jax_source(log_exp_vector_kernel; have=(:x,))
    @test !isempty(string(scalar))
    @test !isempty(string(vector))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to check JAX values and gradients"
    else
        mktempdir() do dir
            write(joinpath(dir, "scalar_model.py"), scalar)
            write(joinpath(dir, "vector_model.py"), vector)
            check = joinpath(dir, "check.py")
            write(check, """
            import math
            import jax
            import jax.numpy as jnp
            import numpy as np
            import scalar_model
            import vector_model
            xs = np.array([-30., -1., 0., 1., 5.])
            for x in xs:
                e = math.exp(x)
                values = [math.log1p(e), -math.log1p(math.exp(-x)), math.log(-math.expm1(-e))]
                gradients = [1 / (1 + math.exp(-x)), 1 / (1 + e), e / math.expm1(e)]
                np.testing.assert_allclose(jax.jit(scalar_model.kernel)(x), values, rtol=2e-13, atol=1e-14)
                for i, expected in enumerate(gradients):
                    actual = jax.jit(jax.grad(lambda y: scalar_model.kernel(y)[i]))(x)
                    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)
            x = jnp.asarray(xs)
            values = jax.jit(vector_model.kernel)(x)
            np.testing.assert_allclose(values[0], np.logaddexp(0., xs), rtol=2e-13)
            np.testing.assert_allclose(values[1], -np.logaddexp(0., -xs), rtol=2e-13)
            for i, expected in enumerate((1 / (1 + np.exp(-xs)), 1 / (1 + np.exp(xs)))):
                actual = jax.jit(jax.grad(lambda y: jnp.sum(vector_model.kernel(y)[i])))(x)
                np.testing.assert_allclose(actual, expected, rtol=2e-13)
            print("log-exp JAX scalar and vector values/gradients passed")
            """)
            @test success(pipeline(`$python $check`; stdout=stdout, stderr=stderr))
        end
    end
end
