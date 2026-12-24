# Execution

Compile a bound model, evaluate its density and execute descriptor operations
through BridgeStan.

## Compilation

`stan_instantiate` returns a problem implementing `LogDensityProblems`. Its
coordinate vector is unconstrained; bounded or structured parameters are
transformed by Stan. Use the reported dimension and do not substitute a
vector of constrained parameters.

```@example execution
using StanBlocks, LogDensityProblems
model = @slic (; y=[0.2, -0.1, 0.4]) begin
    mu ~ normal(0, 1)
    y ~ normal(mu, 1)
end
problem = stan_instantiate(model; nan_on_error=false)
theta = zeros(LogDensityProblems.dimension(problem))
value, gradient = LogDensityProblems.logdensity_and_gradient(problem, theta)
@assert isfinite(value) && all(isfinite, gradient)
show(stdout, MIME"text/plain"(), (dimension=length(theta), log_density=value, gradient=gradient)); println()
```

This call evaluates one parameter point. It does not sample a posterior.
Connect the problem to an inference method that accepts this interface, then
check that method's diagnostics before using its draws.

Native compilation needs a C++ toolchain and BridgeStan. The first compilation
can take longer than subsequent calls because generated libraries are cached
by their source and build inputs. Build errors propagate.

Where Stan's own samplers reject a proposal, the problem answers `-Inf` with a
`NaN`-filled gradient: an evaluation that raises a `std::domain_error`, from a
failed argument check or from `reject()`. For example, a positive parameter's
`exp` of a very large unconstrained value overflows to `Inf`, and the first
distribution that checks it raises. A sampler treats `-Inf` as a point outside
the support. Any other evaluation failure, such as an index out of range,
answers `NaN` by default and is thrown with `nan_on_error=false`; use that
when diagnosing invalid density evaluations. Telling a rejection apart needs
BridgeStan.jl from BridgeStan's dogfood line (below); with another BridgeStan.jl
every failure is treated as a non-rejection. The first rejection a problem
meets is logged at info level with Stan's message, later ones at debug level
(`JULIA_DEBUG=StanBlocks`), and BridgeStan raises it when called directly on
`problem.model`.

A gradient is recorded in the evaluating thread's autodiff memory. Stan keeps
that memory, about twice the largest gradient the thread has evaluated, for as
long as the thread lives, separately for every compiled library; destroying the
problem or running Julia's garbage collector does not return it. BridgeStan.jl
from BridgeStan's dogfood line (`nsiccha/bridgestan`, branch `dogfood`, package
in `julia/`) provides `BridgeStan.release_memory(problem.model)`, which hands it
back on every Julia thread and leaves later gradients unchanged. StanBlocks
compiles with the BridgeStan.jl of the environment, so libraries support that
call when the environment takes BridgeStan.jl from that line.

## Operations

The descriptor is generated from the traced program. Its operation entries
identify the required inputs and outputs; an operation named `fit` constructs
the density problem and does not run a sampler.

```@example execution
d = stan_descriptor(model; name=:measurement)
show(stdout, MIME"text/plain"(), [(name=op.name, inputs=op.inputs, outputs=op.outputs) for op in d.operations]); println()
```

At the parameter point above, a predictive draw is a conditional simulation.
The pointwise log-likelihood entries score each supplied observation at that
same point.

```@example execution
prediction = stan_execute(d, :predict; problem, draws=theta, seed=23)
likelihood = stan_execute(d, :pointwise_loglik; problem, draws=theta, seed=23)
show(stdout, MIME"text/plain"(), (prediction=prediction, log_likelihood=likelihood)); println()
```

`draws` can also be a matrix with one column per posterior draw. Each result then has
one column per draw, and `seed` is one number for all of them or a list with one per
draw. `stan_constrain_draws` returns every parameter, transformed parameter and
generated quantity by name instead, with one row per draw.

```@example execution
constrained = stan_constrain_draws(problem, theta; seed=23)
show(stdout, MIME"text/plain"(), constrained.names); println()
show(stdout, MIME"text/plain"(), constrained.values); println()
```

A posterior predictive calculation repeats this operation across a posterior
representation. The [golf example](../examples/golf.md) instead integrates a
one-dimensional posterior deterministically and stores its checked summary.
No fit runs during the documentation build.

## Data and interfaces

`stan_data_json` writes the data the emitted program reads, including derived
sizes: `y_n` for the length of a vector `y`, or `y_n_1` when the model uses the
name `y_n` itself. `stan_interface` describes the encoding and output layout for a consumer
outside Julia. Generate both alongside the Stan source so their identities
remain consistent. `stan_unc_names` lists the program's unconstrained
coordinate names exactly as BridgeStan's `param_unc_names` does, without
building the program; the interface carries the same list as `"unconstrained"`.
To label the entries of an unconstrained draw, use
`stan_unc_names(model; order=:values)`: for an array with several indices, or one of
vectors or matrices, BridgeStan lists the names in another order than the values.

```@example execution
println(stan_data_json(model))
```

A Python application can consume the program and its data through BridgeStan.
BridgeStan is the supported runtime; CmdStan's standalone generated-quantities
workflow does not provide the same transformed-parameter replay contract.

For ragged outputs, use descriptor `segments`, and `groups` for the outer
level of a two-level one; for container shapes, use
`dims`; for evaluated bounds, use `constraint_values`. These fields describe
the bound model and can change when inputs are rebound. A source hash alone
does not identify the data or a posterior fit.

The interface file is a snapshot of the data bound when it was written: its
`"dims"` are that binding's shapes. A service that runs the program on the data
of each request reads the current shapes from the model instance BridgeStan
built for that request, through BridgeStan's output metadata
(`StanModel.output_metadata()` in Python, `bs_output_metadata` in C; BridgeStan
2.9.1 of the `nsiccha/bridgestan` dogfood line; `BridgeStan.output_metadata(sm)`
in Julia, from BridgeStan.jl 2.9.2). The interface names that
requirement under `"runtime_metadata"`. That metadata keeps every axis, so a
`matrix[N, 0]` output still has `N` empty rows, and sizes computed in
transformed data follow the request. The interface's output `"fields"` label
the components of a tuple output, nested as deep as the tuple; the metadata
gives their shapes by position. `"source_sha256"` identifies the program file
the interface belongs to.

## Diagnostics

`StanBlocksError` records the phase of a failure. `diagnostic` extracts a
structured location and classification when available. A successful
`stanc_check` establishes acceptance of generated Stan syntax and types; a
finite density check additionally establishes evaluation at the checked point.
Neither result replaces inference diagnostics or predictive assessment.

The [golf example](../examples/golf.md) records both numerical agreement and
grid refinement, and shows the predictive comparison those checks support.
