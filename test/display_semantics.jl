"""
Display and executable descriptors project the same traced declaration. Keep
their operation lists and semantic fields aligned, including a likelihood
inside an embedded-Laplace term, which has no ordinary model-block `~`.
Only reflection runs here: no native build, fit or generated draw is needed.
"""
@testitem "slic: display and descriptor share model semantics" tags=[:slic, :display, :descriptor, :regression] begin
    using StanBlocks

    observed = @slic (; y=[0.1, -0.2]) begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu, 1.0)
    end
    held = observed(; y=StanBlocks.maybecv(:y, [0.1, -0.2]))
    partial_held = @slic (; y=[0.1, -0.2], z=StanBlocks.maybecv(:z, [0.3, 0.4])) begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu, 1.0)
        z ~ normal(mu, 1.0)
    end
    prior = @slic begin
        mu ~ normal(0.0, 1.0)
    end
    fixed = @slic (; y=[0.1, -0.2]) begin
        y ~ normal(0.0, 1.0)
    end
    laplace = @slic (; y=[0.1, -0.2], k=2) begin
        s ~ exponential(1.0)
        z::vector[k] ~ laplace_marginal(std_normal()) do z
            y ~ normal(z, s)
        end
    end
    ragged = @slic (; ys=[[0.1, -0.2], [0.3]]) begin
        mu ~ normal(0.0, 1.0)
        draws ~ plate(ys) do y
            y ~ normal(mu, 1.0)
        end
    end
    partial = observed(; y=[0.1, missing])

    input_fields = (:name, :type, :size, :constraints, :value, :inlined,
        :derived, :observed, :held_out, :fields)
    output_fields = (:name, :kind, :type, :size, :constraints, :generative,
        :source, :segments, :groups)
    project(row, fields) = NamedTuple{fields}(Tuple(getproperty(row, f) for f in fields))

    for (model, has_fit) in ((observed, true), (held, false), (partial_held, false),
            (prior, false), (fixed, false), (laplace, true), (ragged, true), (partial, true))
        traced = stan_model(model)
        descriptor = stan_descriptor(traced)
        parts = StanBlocks._display_traced_parts(traced)
        operations = [op.name for op in descriptor.operations]
        @test (:fit in operations) == has_fit
        @test parts.operations == operations
        @test isequal([project(i, input_fields) for i in parts.inputs],
            [project(i, input_fields) for i in descriptor.inputs])
        @test isequal([project(o, output_fields) for o in parts.outputs],
            [project(o, output_fields) for o in descriptor.outputs])

        plain = sprint(show, MIME"text/plain"(), traced)
        markdown = sprint(show, MIME"text/markdown"(), traced)
        html = sprint(show, MIME"text/html"(), traced)
        @test occursin("operations: " * join(operations, ", "), plain)
        @test all(op -> occursin("`$op`", markdown), operations)
        @test [Symbol(m.captures[1]) for m in eachmatch(
            r"data-stanblocks-operation=\"([^\"]+)\"", html)] == operations
    end
end

"""
Sharing semantic reflection must not make display resolve dimensions or
constraints. Julia metadata would throw here; Stan-only metadata would need
a native artifact, whose directory is deliberately unusable.
"""
@testitem "slic: shared display semantics do not evaluate metadata" tags=[:slic, :display, :regression] begin
    using StanBlocks

    @deffun @juliacompat display_bound(x::real)::real = sqrt(x)
    @deffun display_size(n::int)::int = n + 1
    model = stan_model(@slic (; k=-1.0, n=2, y=0.1) begin
        mu ~ normal(0.0, 1.0; lower=display_bound(k))
        z::vector[display_size(n)] ~ normal(0.0, 1.0)
        y ~ normal(mu + sum(z), 1.0)
    end)
    mktemp() do path, io
        withenv("STANBLOCKS_BUILD_DIR" => path) do
            for mime in (MIME"text/plain"(), MIME"text/markdown"(), MIME"text/html"())
                shown = sprint(show, mime, model)
                @test occursin("display_bound", shown)
                @test occursin("display_size", shown)
                @test occursin("fit", shown)
                @test !occursin("parameters {", shown)
            end
        end
    end
end
