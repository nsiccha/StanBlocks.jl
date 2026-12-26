"Evaluate a batch of helper calls as generated quantities of one compiled model."
@testmodule DeffunDraws begin
    using StanBlocks

    # Resolve each call in the module that defines the helpers, including fresh modules.
    vector_model(mod, k, statements) = Core.eval(mod, :(@slic (; K=$k, obs=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        obs ~ normal(x[1], 1.0)
        $(statements...)
    end))

    function draw(model, x)
        (; names, values) = stan_constrain_draws(stan_instantiate(model), x; seed=1)
        result = Dict(zip(names, only(eachrow(values))))
        length(result) == length(names) || error("Expected one value per Stan output, got $names")
        result
    end

    function ordered(mod, x, calls, labels=eachindex(calls))
        outputs = [Symbol(:v_, label) for label in labels]
        statements = [:($name = $call) for (name, call) in zip(outputs, calls)]
        result = draw(vector_model(mod, length(x), statements), x)
        [result[string(name)] for name in outputs]
    end

    function named(mod, x, fs)
        calls = [:($f(x)) for f in fs]
        Dict(zip(fs, ordered(mod, x, calls, fs)))
    end
end
