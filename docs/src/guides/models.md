# Models

Define a model, bind observations and inspect the roles of its inputs and outputs.

## Definition and binding

A model declaration records probability statements and deterministic relations.
Calling it with keyword arguments supplies data. The following declaration
becomes a likelihood for the supplied observations, while `mu` remains unknown.

```@example models
using StanBlocks
const measurement = @slic begin
    mu ~ normal(0, 1)
    y ~ normal(mu, 1)
end
posterior = measurement(; y=[0.2, -0.1, 0.4])
descriptor = stan_descriptor(posterior)
show(stdout, MIME"text/plain"(), [(name=i.name, observed=i.observed) for i in descriptor.inputs if !i.derived && !i.inlined]); println()
```

Data binding is by name. Rebinding produces another model value; it does not
edit the original declaration. Supply covariates and constants through these
arguments as well. Ordinary numeric variables in the surrounding Julia module
are not implicit model inputs.

SLIC bindings may use Stan reserved names such as `offset`, `lower` and `upper`.
StanBlocks escapes those names in emitted Stan, including a reserved name formed
by flattening a submodel. The escape namespace is escaped too, so another
binding cannot collide with the replacement. Keep using the original names
when binding data or calling descriptor operations. Descriptor input and output
rows expose both `name` (the SLIC name) and `stan_name` (the emitted name).
`stan_data_json` and `stan_unc_names` use the emitted names; `stan_interface`
reports them as `name` with the original binding in `slic_name`.

## Probability statements

The left side of `~` is an observation when it has bound data and a latent
quantity otherwise. A deterministic assignment introduces a named value, not
another sampling step. The descriptor reports the resulting output roles.

```@example models
derived = Base.merge(measurement, quote
    centered = mu - 0.5
end)(; y=[0.2, -0.1, 0.4])
show(stdout, MIME"text/plain"(), [(name=o.name, block=o.kind, meaning=o.generative) for o in stan_descriptor(derived).outputs]); println()
```

A prior whose variable cannot affect any observation is generated from its
random-number generator rather than retained as an inference parameter.
[Prediction](prediction.md) explains this behavior when observations are
omitted or marked for replay.

The top-level body accepts probability statements, whole-value assignments,
submodel calls and a return value. Independent and sequential loops use
[`@plate` and `@scan`](arrays.md). Put other conditionals, loops and local
mutation inside a [Stan function](functions.md).

## Constraints

Distribution support and explicit bounds determine parameter constraints.
A bound on a probability statement also truncates that probability density;
it is not merely an instruction to a numerical optimizer. Here the scale has
a half-normal prior, and the evaluated lower bound is visible in the descriptor.

```@example models
scaled = @slic (; y=[0.2, -0.1, 0.4]) begin
    mu ~ normal(0, 1)
    sigma ~ normal(0, 1; lower=0)
    y ~ normal(mu, sigma)
end
sigma_output = only(o for o in stan_descriptor(scaled).outputs if o.name == :sigma)
show(stdout, MIME"text/plain"(), (name=sigma_output.name, type=sigma_output.type, bounds=sigma_output.constraint_values)); println()
```

Use `restricted` only when the intended model needs a bounded kernel without
its truncation normalizer. That distinction matters when a bound or the mass
inside it depends on another unknown quantity. A parameter with `flat()` or a
bare typed declaration has no proper prior; it needs an identifiable likelihood
and an explicit modeling justification.

A simplex whose Dirichlet concentration depends on parameters, as in
`theta::simplex[K] ~ dirichlet(alpha * beta)`, is sampled in a log-space
stick-breaking frame rather than as Stan's own `simplex`. Stan holds a simplex
in linear space, so at small concentrations its weights round to zero and the
Dirichlet density becomes infinite, and a sampled concentration rescales the
coordinates it governs. The emitted program instead declares `theta_free`,
computes `theta_log` and `theta` in transformed parameters, and adds the
density of `theta_free` in the model block. The model and its outputs are
unchanged. That density includes the frame's Jacobian, so an evaluation
without the Jacobian includes it too; for a concentration below 1 the density
of `theta` alone is unbounded near zero weights. Write
`dirichlet(a; frame=:native)` to keep Stan's simplex, for example for a large
concentration that the data determine tightly, where the non-centred stick
frame can couple to it; write `frame=:stick` to use the stick frame for a data
concentration. Hand-written Stan programs can use
the same functions through `StanBlocks.stick_simplex_include()`.

Annotations such as `beta::vector[k]` or `L::cholesky_factor_corr[k]` specify a
Stan carrier when inference from the probability statement is insufficient.
They belong to the model language; they do not require Julia types with those
names to exist. [Arrays and loops](arrays.md) shows executable container forms.

## Circular parameters

An angle can cross the end of its displayed interval without crossing a
sampling boundary. Declare it with `circular` (StanBlocks 0.2.74):

```@example models
direction = @slic (; y=0.3, mu=2.9, kappa=2.0) begin
    theta::circular ~ von_mises(mu, kappa)
    y ~ normal(cos(theta), 1.0)
end
println(stan_code(direction))
```

`theta` is a real transformed parameter in `[-π, π]`; the two endpoints
represent the same direction. `theta::circular[n]` declares an array of
angles, and `uniform(-pi, pi)` supplies a uniform angular prior. Write
periodic likelihoods such as functions of `sin(theta)` and `cos(theta)` if
the endpoints are meant to be identical. A nonperiodic expression in the
displayed angle can introduce a discontinuity of its own.

The compiler samples `theta_circular`, a two-vector for each angle, and
computes `theta = atan2(v[2], v[1])`. It adds `normal_lpdf(norm2(v) | 1, 0.1)`
to keep the auxiliary length near one. Integrating out that length leaves
the written angular density up to a constant. This avoids the broad radial
variation of a standard-normal two-vector, which can create a narrow wedge
near zero when the direction is well determined. It does not guarantee a
divergence-free fit.

A built-in real-line family other than von Mises is truncated to `[-π, π]`,
as a `lower=`/`upper=` bound truncates it: when the family's arguments are
parameters, the model block carries the normaliser, so
`theta::circular ~ normal(mu, 1)` leaves `mu` its written prior. A truncated
density generally differs at its two ends, so prefer a periodic prior such
as `von_mises` when the angle can reach the seam. A prior-only angle under
von Mises or a built-in family is drawn directly on the same interval. A
custom family or a distribution combinator keeps its own density on the
principal interval and stays sampled in a prior-only program; when its angle
is re-drawn under cross-validation, the family's own draw is wrapped to the
interval.

Circular declarations accept no bound or affine keyword arguments. They
currently support scalars and one-dimensional arrays at model or submodel
scope; plate and scan cells are not supported. Binding a circular variable
conditions on its angle without adding auxiliary parameters.
`stan_unc_names` reports the emitted auxiliary coordinates. An unannotated
`theta ~ von_mises(...)` or `theta ~ uniform(-pi, pi)` retains its existing
bounded-real representation.

## Inspection

`stan_code` returns the complete program the compiler emits. Inspect it before
choosing an inference method. `stanc_check` checks Stan's types and syntax;
it does not prove that a distribution has the intended support or that a fit
is informative.

```@example models
code = stan_code(scaled)
check = stanc_check(code)
@assert check.ok check.output
println(code)
```

The [golf example](../examples/golf.md) checks a bounded scale parameter's
Stan density against an independently evaluated likelihood before interpreting
its posterior.
