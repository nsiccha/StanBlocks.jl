"""
A sub-model called through a `GlobalRef` head, `mu ~ GlobalRef(Mod, :sub)(; X =
Xdat)`, embeds like the bare name and like the spliced value: its keywords bind
the sub-model's data inputs. This is how a producer names a sub-model that lives
in a module the model's own module cannot see (a package extension, say), and
the body still prints the qualified name rather than `SlicModel(untraced; …)`.
The head used to forward through `forward!(::GlobalRef)`, which traced the
sub-model's body before any keyword reached it, so its first data reference died
with `Could not find X in model, builtin, … or Main!`. The same held for the
`GlobalRef(mod, :sub)` that macro hygiene writes for a name the module binds.
Snag `globalref-submod-4e508e79`, reported by a downstream module.
"""
@testitem "slic: a GlobalRef head to a sub-model embeds like its name" tags=[:slic, :submodel, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    library = Module(gensym(:SubmodelLibrary))
    Core.eval(library, :(using StanBlocks))
    include_string(library, """
    const effects = @slic begin
        n_covariates = dims(X)[2]
        beta_pop ~ std_normal(; n=n_covariates)
        return X * beta_pop
    end
    @slic shifted(s::real) = begin
        z ~ normal(0.0, s)
        return z
    end
    """)
    # `blind` binds neither the library nor its sub-models; `sighted` binds
    # `effects` by name, as the bare-name control needs.
    blind = Module(gensym(:Blind))
    Core.eval(blind, :(using StanBlocks))
    sighted = Module(gensym(:Sighted))
    Core.eval(sighted, :(using StanBlocks))
    Core.eval(sighted, :(const effects = $(library.effects)))

    X_val = reshape(collect(1.0:6.0), 3, 2)
    y_val = [0.1, 0.2, 0.3]
    outer(callee, mod) = StanBlocks.SlicModel(
        Expr(:block, :(mu ~ $callee(; X = Xdat)), :(y ~ normal(mu, 1.0))),
        Dict{Symbol,Any}(:Xdat => X_val, :y => y_val),
        mod,
    )
    control = stan_code(outer(:effects, sighted))
    @test stan_code(outer(library.effects, blind)) == control
    # The reported shape: the model's module cannot name the sub-model.
    via_ref = outer(GlobalRef(library, :effects), blind)
    @test stan_code(via_ref) == control
    # The shape macro hygiene writes: a GlobalRef into the module that binds it.
    @test stan_code(outer(GlobalRef(sighted, :effects), sighted)) == control
    # The keyword really bound the sub-model's data input (`X` -> `Xdat`).
    @test occursin("mu = (Xdat * mu_beta_pop)", control)
    # The body keeps the qualified name.
    printed = sprint(print, StanBlocks.model(via_ref))
    @test occursin("$(library).effects(; X = Xdat)", printed)
    @test !occursin("SlicModel(untraced", printed)

    # A named sub-model FUNCTION takes the same head path.
    fn_model(callee) = StanBlocks.SlicModel(
        Expr(:block, :(w ~ $callee(2.0)), :(yy ~ normal(w, 1.0))),
        Dict{Symbol,Any}(:yy => 0.5),
        blind,
    )
    @test stan_code(fn_model(GlobalRef(library, :shifted))) == stan_code(fn_model(library.shifted))

    # A GlobalRef head naming a builtin forwards as before.
    builtin_ref = StanBlocks.SlicModel(
        Expr(:block,
            :(mu ~ $(GlobalRef(library, :effects))(; X = Xdat)),
            :(y ~ $(GlobalRef(blind, :normal))(mu, 1.0))),
        Dict{Symbol,Any}(:Xdat => X_val, :y => y_val),
        blind,
    )
    @test stan_code(builtin_ref) == control
end

"""
A module can hold a sampling family as a value (`ValueFamily`). Naming it through
its module, as `M.family` or a `GlobalRef`, is the same family as its bare name; it
used to reach the lookup for native functions, which has no method for a value.
"""
@testitem "slic: a value family is found through its module" tags=[:slic, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    library = Module(gensym(:FamilyLibrary))
    Core.eval(library, :(using StanBlocks))
    Core.eval(library, :(const located = $(ValueFamily(:located, :lpdf,
        :(located_lpdf(y::real, mu::real)::real = normal_lpdf(y, mu, 1.0)),
        :(located_lpdfs(y::real, mu::real)::real = normal_lpdf(y, mu, 1.0)),
        :(located_rng(mu::real)::real = normal_rng(mu, 1.0)), @__MODULE__))))
    model_module = Module(gensym(:FamilyModel))
    Core.eval(model_module, :(using StanBlocks))
    Core.eval(model_module, :(const Library = $library))
    Core.eval(model_module, :(const located = $(library.located)))
    code(family) = stan_code(StanBlocks.SlicModel(
        Expr(:block, :(mu ~ std_normal()), :(y ~ $family(mu))),
        Dict{Symbol,Any}(:y => 0.5), model_module,
    ))
    bare = code(:located)
    @test occursin("located", bare)
    @test code(GlobalRef(library, :located)) == bare
    @test code(:(Library.located)) == bare
end
