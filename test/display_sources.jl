"""
Showing a `SlicModel` prints its source without line numbers. The display used
to `deepcopy` the source before stripping them, and `deepcopy` throws "deepcopy
of Modules not supported" for an expression that holds a module, as a generated
model that names a callable by its module does (snag
`slicmodel-text-p-819e963e`). It now copies the expression tree only, and the
model's own source is left as it was.
"""
@testmodule DisplaySourceLib begin
    using StanBlocks
    @deffun twice(x::real)::real = 2 * x
end

@testitem "slic: model display renders a source that holds a module" tags=[:slic, :display, :regression] setup=[StanBlocksImports, DisplaySourceLib] begin
    lib = DisplaySourceLib
    by_module = Core.eval(@__MODULE__, :(@slic((; y = [0.1, 0.2]), begin
        b ~ normal(0, 1)
        y ~ normal($lib.twice(b), 1)
    end)))
    by_globalref = Core.eval(@__MODULE__, :(@slic((; y = [0.1, 0.2]), begin
        b ~ normal(0, 1)
        y ~ normal($(GlobalRef(lib, :twice))(b), 1)
    end)))
    for model in (by_module, by_globalref)
        for mime in (MIME"text/plain"(), MIME"text/markdown"(), MIME"text/html"())
            shown = sprint(show, mime, model)
            @test occursin("twice(b)", shown)
            @test !occursin("#= ", shown)
        end
        # The display strips line numbers from a copy, not from the model.
        source = StanBlocks.model(model)
        @test source isa Expr && any(arg -> arg isa LineNumberNode, source.args)
    end
    @test stan_unc_names(by_globalref) == ["b"]
end
