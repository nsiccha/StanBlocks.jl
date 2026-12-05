# Composition

Reuse a probabilistic component inside another model and change one assumption
without maintaining another complete program.

## Submodels

An anonymous `@slic` block receives inputs by keyword and can return a value.
At a call site, `~` includes the component's parameter and density statements;
the returned value becomes the caller's left-hand side.

```@example composition
using StanBlocks
const standardized_effect = @slic begin
    z ~ normal(0, 1)
    return location + scale * z
end
const regression = @slic begin
    slope ~ standardized_effect(; location=0.0, scale=1.0)
    y ~ normal(slope * x, 1)
end
model = regression(; x=[-1.0, 0.0, 1.0], y=[-0.8, 0.1, 1.2])
show(stdout, MIME"text/plain"(), [(name=o.name, block=o.kind) for o in stan_descriptor(model).outputs]); println()
```

The returned slope is a deterministic transformation of the component's
standard-normal parameter. Its internal parameter receives a namespace from
the receiving name, so using the component twice introduces two sets of latent
quantities. Shared inputs are passed explicitly at both call sites.

A named submodel can instead declare positional inputs. Its body still defines
a probabilistic component, rather than a deterministic Stan function.

```@example composition
@slic offset_effect(location::real) = begin
    deviation ~ normal(0, 1)
    return location + deviation
end
positional = @slic (; y=[0.2, -0.1]) begin
    mu ~ offset_effect(0.5)
    y ~ normal(mu, 1)
end
println(stan_code(positional))
```

Use a module-level `const` binding for a reusable component that should retain
its identity. Definitions in another module retain their defining scope; import
the component into the caller and supply its inputs through the call.

A component may also bind its own observed data with `@slic (; obs=values)`.
From v0.2.37, calling it as `s ~ component()` observes those values under the
scoped name `s_obs`, with the usual predictive and likelihood outputs. This
also covers partly-missing vectors and observations indexed by an annotated
loop inside the component. An outer plate cannot repeat that whole observation
in every cell: observe it outside that plate or index the data by cell.

## Reading a component's parameters early

A parameter introduced by a later `~` statement can be read early, including
by its flattened name inside a component. This also lets a calculation feed
back into that component:

```@example composition
const scaled_component = @slic begin
    scale ~ std_normal(; lower=0.0)
    return scale * supplied
end
feedback = @slic (; y=0.4) begin
    supplied = effect_scale + 1.0
    effect ~ scaled_component(; supplied)
    y ~ normal(effect, 1.0)
end
println(stan_code(feedback))
```

`effect_scale` is declared and sampled once. SLIC resolves the parameter's
dependencies before tracing the calculation that reads it, and waits until
the call's position to evaluate the component's remaining body. With `y`
omitted, the same dependency order places the prior draw before its uses in
generated quantities. Existing fitted parameters remain available during
population replay; parameters whose declarations depend on held-out inputs
are redrawn as usual.

This visibility applies to parameters, including nested names such as
`outer_inner_scale`. Computed values and a component's returned result still
require declaration before use. A declaration or prior that depends on its
own parameter through another calculation is rejected as a dependency cycle.
Named submodels select their overload using positional argument types, so
those arguments must be resolvable before the body is chosen; keyword inputs
can carry the feedback shown above.
This applies at model and submodel scope; plate and scan loops retain their
existing declaration rules. A later plate's collected result can be read early,
but the names inside its cells cannot. A function keeps its name: if `effect_shift`
is a function, it never stands for a parameter `shift` of a later `effect`.

## Replacement

`Base.merge` with a quoted statement replaces the declaration with the same
left-hand-side name. Here the observation family changes while the slope's
component and prior remain shared.

```@example composition
robust_regression = Base.merge(regression, quote
    y ~ student_t(4, slope * x, 1)
end)
robust = robust_regression(; x=[-1.0, 0.0, 1.0], y=[-0.8, 0.1, 1.2])
println(stan_code(robust))
```

This is a structural change to the model. It differs from binding observations,
which retains the probability statement and uses the supplied value in its
density. Replacing a latent declaration with a fixed value instead removes
that declaration from the model.

```@example composition
fixed = Base.merge(regression, (; slope=0.8))(; x=[-1.0, 0.0, 1.0], y=[-0.8, 0.1, 1.2])
show(stdout, MIME"text/plain"(), [o.name for o in stan_descriptor(fixed).outputs if o.kind == :parameter]); println()
```

The empty parameter list is the intended result: the fixed slope no longer
introduces its component's standard-normal parameter. A fixed value remains
an input to the observation density.

Composition does not choose a parameterization or establish identifiability.
Compare the statistical assumptions and their predictive consequences, rather
than treating two generated programs as evidence of equivalent inference.
[Partial pooling](../examples/pooling.md) uses one school component across
independent cells and verifies the resulting joint density.
