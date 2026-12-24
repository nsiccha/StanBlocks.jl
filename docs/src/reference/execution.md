# Execution APIs

The [execution guide](../guides/execution.md) connects source generation,
BridgeStan compilation and descriptor operations. The
[prediction guide](../guides/prediction.md) explains the generative roles of
observed and unobserved quantities.

## Source and compilation

```@docs
stan_model
stan_code
stanc_check
stan_instantiate
stan_library
StanBlocks.stick_simplex_stan
StanBlocks.stick_simplex_include
```

## Inspection and operations

```@docs
stan_descriptor
stan_definition
stan_definition_closure
stan_operation
stan_execute
stan_constrain_draws
stan_interface
stan_data_json
stan_unc_names
```

## Descriptor types

```@docs
ModelDescriptor
ModelInput
ModelOutput
ModelDefinition
ModelOperation
```

## Diagnostics

```@docs
StanBlocksError
StanBlocksDiagnostic
diagnostic
```
