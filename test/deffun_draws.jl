"Evaluate a batch of helper calls as generated quantities of one compiled model."
@testmodule DeffunDraws begin
    using StanBlocks

    # Resolve each call in the module that defines the helpers, including fresh modules.
    vector_model(mod, k, statements) = Core.eval(mod, :(@slic (; K=$k, obs=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        obs ~ normal(x[1], 1.0)
        $(statements...)
    end))

    # Reuse a target when the test also checks its density or draws at several points.
    outputs(model, x) = outputs(stan_instantiate(model), x)
    function outputs(target::StanBlocks.StanTarget, x)
        (; names, values) = stan_constrain_draws(target, x; seed=1)
        allunique(names) || error("Expected one value per Stan output, got $names")
        zip(names, only(eachrow(values)))
    end

    draw(model, x) = Dict(outputs(model, x))

    # Collect entries in BridgeStan order, before a dictionary can reorder them.
    function parts(model, x)
        groups = Dict{Symbol,Vector{Float64}}()
        for (name, value) in outputs(model, x)
            push!(get!(Vector{Float64}, groups, StanBlocks._bridgestan_stem(name)), value)
        end
        part(name) = groups[Symbol(name)]
        part(name, default) = get(groups, Symbol(name), default)
        part
    end

    function ordered(model, x, labels)
        result = draw(model, x)
        [result["v_$label"] for label in labels]
    end

    function ordered(mod::Module, x, calls, labels=eachindex(calls))
        statements = [:($(Symbol(:v_, label)) = $call) for (label, call) in zip(labels, calls)]
        ordered(vector_model(mod, length(x), statements), x, labels)
    end

    function named(mod, x, fs)
        calls = [:($f(x)) for f in fs]
        Dict(zip(fs, ordered(mod, x, calls, fs)))
    end
end
