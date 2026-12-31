# --- The descriptor: one reflectable, executable model declaration -----------
#
# A `@slic` model is already the single authoritative declaration of a Stan
# program — the tracer knows every data input, every parameter, every generated
# quantity, and (since the `_gen`/`_likelihood` expansion) which generated
# quantity is the predictive twin of which observation. Until now none of that
# was reachable from outside: a consumer wanting to render a model as a UI, or
# to offer "fit"/"predict" buttons, had to maintain its own parallel list of
# operations and its own idea of what each output meant.
#
# `stan_descriptor(model)` exposes that knowledge as data:
#
#   * a stable, content-derived `id` (the same hash `instantiate` caches by, so
#     the descriptor id and the compiled artifact agree by construction),
#   * `inputs`  — the data block, with declared type, size, constraints, whether
#     a value is bound, whether it is observed, and whether it is cv-held-out,
#   * `outputs` — parameters / transformed parameters / generated quantities,
#     each tagged with its GENERATIVE ROLE (`:posterior`, `:draw`,
#     `:pointwise_loglik`, `:derived`) and, for a twin, the observation it
#     derives from,
#   * `definitions` — the ordered Stan `functions` inventory, projected from
#     the same traced graph the emitter uses, with source and dependency links,
#   * `operations` — DERIVED from the two above, never hand-listed. A model with
#     no likelihood term or carrying a `maybecv` mark offers no `:fit`; a model
#     with no `_gen` twin offers no `:predict`. Each operation carries its own executor.
#
# Reflection never mutates the traced model. Data-only metadata without Julia
# implementations is evaluated by the native projection in descriptor_native.jl.

"""
    ModelInput

One entry of a descriptor's data block — see [`stan_descriptor`](@ref
StanBlocks.stan_descriptor).

# Fields
- `name::Symbol` — the logical SLIC data name, used for rebinding.
- `stan_name::Symbol` — its emitted Stan name and JSON data key. Reserved
  identifiers are escaped; `name` remains available to SLIC callers.
- `type::Symbol` — the declared Stan center type (`:real`, `:int`, `:vector`,
  `:matrix`, `:simplex`, …). Boolean arrays are `:bool`; Stan has them as `int`.
- `size::Tuple` — the declared size expressions, outermost first. Entries are
  expressions over logical SLIC names: a literal, a `Symbol` naming another
  input, or a larger expression. Resolve a symbolic entry against the other
  inputs' `value`; `stan_interface` renders them with emitted Stan names.
- `constraints::NamedTuple` — the `lower`/`upper`/`offset`/`multiplier` subset
  actually spelled on the declaration, each as spelled: a literal, or an emitted
  expression. Read `constraint_values` for the values. Empty does **not** mean
  unconstrained: a natively constrained center (`simplex`,
  `cholesky_factor_corr`, …) carries its support in `type`.
- `value` — the bound Julia value. Always present: a symbol with no value never
  reaches the data block (an unresolvable one fails at *tracing* time, not here).
- `inlined::Bool` — `true` for a value the emitter folds into the generated
  source rather than passing as data (functions, closures, 0-dim type tokens).
- `derived::Bool` — `true` when this input is another input's declared size
  (`y_n` for `vector[y_n] y`), including the size of a tuple input's component
  (`y_mem_n`/`y_ends_n` of a ragged `y`, a table's shared `df_nrow`; see
  `fields`). Re-binding the container re-derives it, so a consumer must never
  ask for it separately.
  Neither an `inlined` nor a `derived` input is part of
  `required_inputs`, and neither belongs in a
  generated form.
- `observed::Bool` — this variable appears on the left of a `~` (it is data the
  model conditions on), as opposed to a covariate or a size.
- `held_out::Bool` — the cross-validation flag: this variable's likelihood
  contribution is dropped and it re-draws in generated quantities. **Contagion-
  aware, not a record of what you marked** — cv propagates through every
  expression it reaches, so marking one input via `StanBlocks.stan.maybecv` can
  make several inputs report `held_out`.
- `constraint_values::NamedTuple` — `constraints` evaluated against the bound
  data, with the same keys; see [`ModelOutput`](@ref StanBlocks.ModelOutput).
  A data declaration's bounds read only data, so every entry has a value.
- `fields::NamedTuple` — the components of a Stan **tuple** input, `(;)` for
  any other input. Tuple inputs are a ragged vector (`type = :RaggedVector`,
  components `mem` and `ends`), a table (one component per column, all sized by
  the shared row count), and `NamedTuple` or `Tuple` data. There is one entry
  per component, in Stan tuple order, keyed by the Julia field name; a
  positional `Tuple`'s components are keyed `Symbol("1")`, `Symbol("2")`, ….
  Position `i` is the key `"i"` of the input's object in the CmdStan JSON data.
  Stan has no tuple of one component: an input with one is declared as that
  component, and its JSON is the component's own, with no object around it.
  Each entry is a `NamedTuple` `(; type, size, value, fields)`: the component's
  center type, size expressions and bound value as for the input itself, and its
  own components (a ragged field of `NamedTuple` data nests one level). The input's own
  `type` and `size` describe only the tuple (`size` is its array dims, `()` for
  a single tuple). A ragged vector exposes its flattened values in `mem`
  and cumulative segment ends in `ends`; a nested ragged vector
  (`type = :NestedRaggedVector`) adds `groups`, the last inner vector of each
  outer group.

  An integer ragged vector reports `mem.type == :int`.
"""
struct ModelInput
    name::Symbol
    type::Symbol
    size::Tuple
    constraints::NamedTuple
    value::Any
    inlined::Bool
    derived::Bool
    observed::Bool
    held_out::Bool
    constraint_values::NamedTuple
    fields::NamedTuple
    stan_name::Symbol
end

"""
    ModelOutput

One quantity the model produces — see [`stan_descriptor`](@ref
StanBlocks.stan_descriptor).

# Fields
- `name::Symbol` — the logical SLIC name, used by descriptor operations.
- `stan_name::Symbol` — the emitted name (matches BridgeStan's `param_names`
  prefix; a container appears there as `stan_name.1`, `stan_name.2`, …).
- `kind::Symbol` — which Stan block declares it: `:parameter`,
  `:transformed_parameter`, or `:generated_quantity`.
- `type::Symbol`, `size::Tuple`, `constraints::NamedTuple` — as for
  [`ModelInput`](@ref StanBlocks.ModelInput), except that an output's size
  entry may also name a transformed-data value (`J` for `J = maximum(subject)`),
  which is not an input. Read `dims` for the resolved sizes and
  `constraint_values` for the evaluated bounds.
- `generative::Symbol` — what the quantity MEANS:
  - `:posterior` — a sampled parameter or a deterministic function of one.
  - `:draw` — a predictive draw of an observation (the compiler-owned
    `<obs>_gen` twin). `source` names the observation.
  - `:pointwise_loglik` — the per-element log-likelihood of an observation
    (the compiler-owned `<obs>_likelihood` companion). `source` names it.
  - `:completed` — the completed series of an observation with `missing`
    entries that an observed `@scan` reads back: its observed values where
    given, the imputed or drawn values where missing, laid out like the
    observation and named after it. `source` names the observation.
  - `:derived` — any other generated quantity: a prior-only sample, a
    cv-flipped re-draw of a latent, a model `return` value.
- `source::Union{Symbol,Nothing}` — the observation a `:draw` /
  `:pointwise_loglik` / `:completed` output derives from; `nothing` otherwise.
- `segments::Union{Nothing,Vector{Int}}` — group boundaries when this quantity
  is either the twin of a **ragged** observation or the emitted flat-memory
  carrier of a ragged plate result/member; `nothing` for every dense quantity.
  The entries are the carrier's own **inclusive 1-based end indices**, so group
  `g` of a flat carrier or `:draw` occupies
  `segments[g-1]+1 : segments[g]` (with `segments[0] ≡ 0`), while group `g` of a
  `:pointwise_loglik` is element `g`. Each ragged plate member reports its own
  layout; members may have different axes, so consumers must not copy segments
  from a sibling or an input. Publishing the layout here lets consumers restore
  groups without reaching into compiler-owned names or carrier tuples.
- `groups::Union{Nothing,Vector{Int}}` — the outer level of a **two-level**
  ragged quantity, `nothing` for every other one. A two-level quantity is the
  twin of a `NestedRaggedVector` observation, or the flat carrier of a plate
  nested in a plate cell (the nested plate's stored results and bindings, and an
  outer plate result that collects them). Its `segments` end each innermost
  vector; `groups` ends each outer group, counted in those vectors, exactly as
  a `NestedRaggedVector` input's `fields.groups` does: outer group `e` holds
  vectors `groups[e-1]+1 : groups[e]` (with `groups[0] ≡ 0`), so its flat span
  ends at `segments[groups[e]]`, or is empty when it holds no vector.
- `dims::Tuple{Vararg{Int}}` — the shape of the output's value, resolved against
  the model's current data: one nonnegative `Int` per axis (`()` for a scalar).
  It is `size` evaluated entry by entry, except that a constrained square matrix
  declared by one size fills both of its matrix axes with it:
  `cholesky_factor_corr[K]` (likewise `cholesky_factor_cov[K]`, `cov_matrix[K]`,
  `corr_matrix[K]`) reports `(K, K)`, and an array of them,
  `cholesky_factor_corr[G, K]`, reports `(G, K, K)`. A `vector[n_levels - 1]`
  with `n_levels == 1` reports `(0,)`. For an output that is not a tuple,
  `prod(dims)` is the number of entries BridgeStan's `param_names` lists for it,
  so an empty output (no `name.i` entry at all) is distinguishable from a
  missing one. Those entries run first index fastest, so `reshape(values, dims)`
  rebuilds the value from them. A tuple-typed output reports its own container
  size here; its components' shapes are in `fields`. A rebound model reports
  rebound values, as for `segments`.
- `constraint_values::NamedTuple` — `constraints` evaluated against the model's
  current data, with the same keys, so a consumer that reproduces Stan's
  constraining transform never evaluates an emitted expression itself.
  `real<lower=fmax(0.0, (2 * floor_))>` with `floor_ = 0.3` reports
  `(lower = 0.6,)`. Evaluation follows the emitted Stan: `lower=(k / 2)` with the integer
  `k = 7` is `3.5`, as in Julia (integer division is `k ÷ 2`). A per-coordinate bound is an array with one entry per
  coordinate, `-Inf` or `Inf` where a coordinate is unbounded, including the
  bound arrays the compiler fills in `transformed data`; a bound that names a
  data input is that input's value. A bound that reads a parameter or a
  generated quantity (`real<lower=a>`) has no value without a draw and holds
  `nothing`. A rebound model reports rebound values, as for `dims`.
- `fields::NamedTuple` — the components of a Stan **tuple** output (a record a
  `@deffun` returns, such as `(; loc = a, count = n)`), `(;)` for any other
  output. Keys and order are as for [`ModelInput`](@ref StanBlocks.ModelInput)'s
  `fields`. Each entry is a `NamedTuple` `(; type, size, dims, fields)`: the
  component's center type, size expressions, resolved shape (as `dims` is for
  the output itself) and own components.
"""
struct ModelOutput
    name::Symbol
    kind::Symbol
    type::Symbol
    size::Tuple
    constraints::NamedTuple
    generative::Symbol
    source::Union{Symbol,Nothing}
    segments::Union{Nothing,Vector{Int}}
    groups::Union{Nothing,Vector{Int}}
    dims::Tuple{Vararg{Int}}
    constraint_values::NamedTuple
    fields::NamedTuple
    stan_name::Symbol
end

"""
    ModelDefinition

One included definition in a model's emitted Stan `functions` block — see
[`stan_descriptor`](@ref StanBlocks.stan_descriptor),
[`stan_definition`](@ref StanBlocks.stan_definition), and
[`stan_definition_closure`](@ref StanBlocks.stan_definition_closure).

The descriptor is projected from the traced functions dictionary that the
emitter itself prints. It is not reconstructed by parsing generated Stan.

# Fields
- `name::Symbol` — the exact emitted Stan callable name. This is the stable
  public lookup key. A Julia binding that starts with `_` is emitted with a
  leading `u` because Stan identifiers cannot start with an underscore.
- `binding::Union{Symbol,Nothing}` — the author-side Julia binding when there
  is one. It can differ from `name` when StanBlocks specialises or renames a
  helper; compiler-lifted closures have no author binding and report `nothing`.
- `kind::Symbol` — `:function` or `:closure`.
- `signature::String` — the exact emitted return/name/argument signature,
  normalized onto one line. It distinguishes valid Stan overloads that share
  one `name`.
- `source::String` — the complete emitted definition, without the surrounding
  `functions {}` block.
- `span::UnitRange{Int}` — the string-index range of `source` in
  `stan_code(descriptor.model)`, so
  `SubString(code, first(span), last(span)) == source`.
- `dependencies::Tuple{Vararg{Symbol}}` — direct included-definition names in
  first-use order.
- `dependency_signatures::Tuple{Vararg{String}}` — exact dependency links,
  aligned with `dependencies`; these remain unambiguous when Stan overloads
  share a name.
"""
struct ModelDefinition
    name::Symbol
    binding::Union{Symbol,Nothing}
    kind::Symbol
    signature::String
    source::String
    span::UnitRange{Int}
    dependencies::Tuple{Vararg{Symbol}}
    dependency_signatures::Tuple{Vararg{String}}
end

"""
    ModelOperation

One executable operation DERIVED from a model declaration — never a
consumer-maintained entry. See [`stan_descriptor`](@ref
StanBlocks.stan_descriptor) for the derivation rules and
[`stan_execute`](@ref StanBlocks.stan_execute) to run one.

# Fields
- `name::Symbol` — `:transpile`, `:instantiate`, `:fit`, `:predict`, or
  `:pointwise_loglik`.
- `title::String` — a human label a UI can render without a lookup table.
- `inputs::Tuple{Vararg{Symbol}}` — descriptor input names this operation
  consumes (empty for `:transpile`, which needs no data).
- `outputs::Tuple{Vararg{Symbol}}` — descriptor output names it produces.
- `run` — the executor, called as `run(descriptor; kwargs...)`.
"""
struct ModelOperation
    name::Symbol
    title::String
    inputs::Tuple{Vararg{Symbol}}
    outputs::Tuple{Vararg{Symbol}}
    run::Any
end

"""
    ModelDescriptor

The reflectable, executable declaration of one Stan model — the value returned
by [`stan_descriptor`](@ref StanBlocks.stan_descriptor).

# Fields
- `id::String` — stable identity, derived from the generated Stan source (the
  same key `instantiate` caches the compiled
  artifact under). Two models with byte-identical Stan share an `id`; changing
  the model changes it. Independent of the process, of tracing order, and of
  the gensym'd `name`.
- `name::Symbol` — the model's name. Informational only — `@slic begin … end`
  produces a gensym; pass `name=` to [`stan_descriptor`](@ref
  StanBlocks.stan_descriptor) to set it.
- `docstring::String` — the model's leading docstring, if any.
- `model::StanModel` — the traced model the descriptor reflects.
- `inputs::Tuple{Vararg{ModelInput}}`
- `outputs::Tuple{Vararg{ModelOutput}}`
- `definitions::Tuple{Vararg{ModelDefinition}}` — included Stan definitions in
  the exact order used by the `functions` block emitter.
- `operations::Tuple{Vararg{ModelOperation}}`
"""
struct ModelDescriptor
    id::String
    name::Symbol
    docstring::String
    model::StanModel
    inputs::Tuple{Vararg{ModelInput}}
    outputs::Tuple{Vararg{ModelOutput}}
    definitions::Tuple{Vararg{ModelDefinition}}
    operations::Tuple{Vararg{ModelOperation}}
end

# --- reflection helpers ------------------------------------------------------

# Emitted code spells a type by its name (`_stan_type_name`, functions.jl); the
# descriptor reports that same Symbol so `type` round-trips against the emitted Stan.
_descriptor_type(x::Union{StanExpr,StanType}) = _descriptor_type(center_type(x))
_descriptor_type(T::Type) = T.name.name
_descriptor_type(::Type{types.circular}) = :real
_descriptor_type(::Any) = :anything

# Size entries are EMITTED expressions, not values: a literal, a `Symbol` naming
# another declaration, or a larger expression. Unwrap the StanExpr wrapper so a
# consumer sees the expression itself.
_descriptor_size(x::Union{StanExpr,StanType}) = map(expr, stan_size(x))

# The components of a tuple-typed entry (`fields`), one row per Stan tuple
# component in tuple order, keyed by its Julia name; a positional `Tuple`'s
# component `i` is keyed `Symbol(i)`. Position `i` is also the key `"i"` that
# `prepare_for_stan` writes into the CmdStan JSON, unless there is only one. The outer `type` (a
# `RaggedVector`, a `ntup`) names no component layout, and its `size` lists only
# array dims, so without these rows a consumer can encode a tuple only by
# reproducing the names `stan_type` gives its component sizes. Every other entry
# has no components: `(;)`.
_component_rows(f, ::StanType) = (;)
_component_rows(f, st::StanType{<:types.tup}) = _component_rows(f, _tuple_component_types(st))
_component_rows(f, ats::NamedTuple) =
    NamedTuple{keys(ats)}(map(f, ntuple(identity, length(ats)), keys(ats), values(ats)))
_component_rows(f, ats::Tuple) = NamedTuple{ntuple(Symbol, length(ats))}(
    map(f, ntuple(identity, length(ats)), ntuple(Symbol, length(ats)), ats))

# A component's value is read from the input's own value by position, as
# `prepare_for_stan` writes it into the JSON — not from the component's traced
# type, whose value a re-bind (`model(; y = …)`) does not refresh.
_input_fields(name::Symbol, ::StanType, value) = (;)
_input_fields(name::Symbol, st::StanType{<:types.tup}, value) = begin
    ats = _tuple_component_types(st)
    length(value) == length(ats) || error(
        "stan_descriptor: tuple input `", name, "` declares ", length(ats),
        " components but its value has ", length(value), ".",
    )
    _component_rows(ats) do i, key, at
        v = values(value)[i]
        (; type=_descriptor_type(at), size=_descriptor_size(at), value=v,
            fields=_input_fields(Symbol(name, ".", key), at, v))
    end
end
# An output's component shapes resolve against the model's data like the output's
# own `dims`; `path` names the component in errors (`rec.loc`).
_output_fields(scope, path::Symbol, st::StanType) = _component_rows(st) do _, key, at
    component = Symbol(path, ".", key)
    (; type=_descriptor_type(at), size=_descriptor_size(at),
        dims=_declared_dims(scope, "output", component, StanExpr(component, at)),
        fields=_output_fields(scope, component, at))
end

# Every bare name a size expression mentions — `y_n` in `vector[y_n]`, both of
# `m` and `n` in `matrix[m, n]`, and `n` in a composite `n - 1`.
_size_symbols(x, acc) = acc
_size_symbols(x::Symbol, acc) = (push!(acc, x); acc)
_size_symbols(x::StanExpr, acc) = _size_symbols(expr(x), acc)
_size_symbols(x::CanonicalExpr, acc) = (foreach(a -> _size_symbols(a, acc), x.args); acc)

_descriptor_constraints(x::StanExpr) = _descriptor_constraints(info(type(x)))
_descriptor_constraints(i) = (; [
    key => i[key] for key in CONSTRAINT_KEYS if haskey(i, key)
]...)

# --- observations ------------------------------------------------------------
#
# Which data variables the model CONDITIONS on takes TWO passes, because neither
# alone is complete:
#
#  (1) the model block's `~` statements. Authoritative for every live likelihood
#      and still required for observation shapes with no generated twin.
#      Resolving a ragged plate slice needs `_obs_projection_base`, not the
#      dense getindex-only retarget; see the note there.
#  (2) the compiler-owned `<stem>_gen` / `<stem>_likelihood` twins in
#      generated quantities (`_generative_role`). Needed because a cv-held-out
#      observation routes to generated quantities ONLY — and by then it is an
#      ASSIGNMENT (`y_gen = normal_vector_rng(…)`), not a `~`, so pass (1)
#      cannot see it.
#
# Pass (2) is not a guess. A twin that `_push_obs_gen_decl!` or a sibling
# declares ahead of its per-cell or per-slice fills carries the compiler's stamp
# naming its observation (`_obs_twin_source`, passes.jl). Any other twin of a
# bound observation is anchored by its stem being a data input: SLIC mints
# those names from nowhere except a data-qualified sampling LHS, and each comes
# with a `_likelihood` that reads the stem, which keeps the stem in the data
# block even when it is held out. A user variable that happens to collide is
# caught by `_assert_distinct_names`, not silently mislabelled.
_observed_bases(x, acc) = acc
_observed_bases(x::AbstractVector, acc) = (foreach(s -> _observed_bases(s, acc), x); acc)
_observed_bases(x::AbstractDict, acc) = (foreach(s -> _observed_bases(s, acc), values(x)); acc)
_observed_bases(x::StanBlock, acc) = _observed_bases(content(x), acc)
_observed_bases(x::BlockExpr, acc) = _observed_bases(x.args, acc)
_observed_bases(x::DocumentExpr, acc) = _observed_bases(x.args[2], acc)
_observed_bases(x::StanExpr{<:ForExpr}, acc) = _observed_bases(expr(x).args[2], acc)
_observed_bases(x::StanExpr{<:CanonicalExpr}, acc) = _observed_bases(expr(x), acc)
# The guarded observations of a partly missing series (missing_scans.jl).
_observed_bases(x::IfExpr, acc) = (foreach(b -> _observed_bases(b, acc), x.args[2:end]); acc)
# A sampling LHS may be an arbitrary data-qualified expression
# (`(sum(a) + n) ~ normal(…)` is legal), so only a STRUCTURAL PROJECTION of a
# named data variable counts as conditioning on it. Two node kinds project:
#
#   * `getindex` — `y[i]`, `y[a:b]`: the per-cell observation of a plate;
#   * `Base.getfield` — a positional field of a carrier tuple.
#
# A RAGGED observation reaches its cell through BOTH. `_plate_input_accessor`
# (forward.jl) slices a ragged plate input as
# `dv.mem[ragged_start(dv.ends, i):ragged_end(dv.ends, i)]`, which traces as
# `getindex(getfield(dv, 1), …)` and emits as `dv.1[…]`. A getindex-only walk
# stops dead at that `getfield` and reports the column as UNOBSERVED.
#
# Deliberately WIDER than `_getindex_chain_base` (passes.jl), which must stay
# getindex-only because it retargets a natively declarable dense base. Ragged
# prediction uses a DIFFERENT strict matcher, `_indexed_ragged_obs_slice`, which
# validates the complete compiler-owned `mem[start(ends,g):end(ends,g)]` shape
# before declaring flat storage. This generic observation walk must not be used
# as a predictive certificate: doing so would accept arbitrary tuple projections.
_obs_projection_base(x::StanExpr) = _obs_projection_base(expr(x))
_obs_projection_base(x::Symbol) = x
_obs_projection_base(x::CanonicalExpr) =
    (head(x) === getindex || head(x) === Base.getfield) ?
        _obs_projection_base(x.args[1]) : nothing
_obs_projection_base(::Any) = nothing
_observed_bases(x::SamplingExpr, acc) = begin
    lhs = x.args[1]
    qual(lhs) == :data || return acc
    k = _obs_projection_base(lhs)
    k isa Symbol && push!(acc, k)
    acc
end

# --- outputs -----------------------------------------------------------------

# `parameters` is declarative (an OrderedDict keyed by name); the transformed
# and generated blocks are imperative statement lists, so a declaration there is
# whatever an assignment binds.
_output_symbols(x, acc) = acc
_output_symbols(x::AbstractVector, acc) = (foreach(s -> _output_symbols(s, acc), x); acc)
_output_symbols(x::AbstractDict, acc) = (foreach(s -> _output_symbols(s, acc), values(x)); acc)
_output_symbols(x::StanBlock, acc) = _output_symbols(content(x), acc)
_output_symbols(x::BlockExpr, acc) = _output_symbols(x.args, acc)
_output_symbols(x::DocumentExpr, acc) = _output_symbols(x.args[2], acc)
# A compiler-owned loop declares nothing at block scope: the base it fills is
# declared separately (`_push_obs_gen_decl!`), so descending would double-count
# the loop index instead.
_output_symbols(::StanExpr{<:ForExpr}, acc) = acc
_output_symbols(x::StanExpr{Symbol}, acc) = (get!(acc, expr(x), x); acc)
# A bare `name::T[…]` declaration IS the declaration — do not skip it. This is
# how a plate's `<obs>_gen` twin enters generated quantities: `_push_obs_gen_decl!`
# pushes the DeclExpr once at block scope and the per-cell fills happen inside the
# loop above, which we deliberately do not descend into. Skipping both dropped the
# twin entirely, so a plate model silently advertised no `:predict` even though the
# emitted Stan had `vector[y_n] y_gen;` — the exact silently-wrong answer the
# descriptor exists to prevent. Same shape covers a fresh-result `out::T` in
# transformed parameters.
_output_symbols(x::StanExpr{<:DeclExpr}, acc) = begin
    inner = expr(x).args[1]
    expr(inner) isa Symbol && get!(acc, expr(inner), _declared(inner))
    acc
end
_output_symbols(x::AssignmentExpr, acc) = begin
    b = _assigned_binding(x.args[1])
    b === nothing || get!(acc, expr(b), _declared(b))
    acc
end
# A local of an inlined body is declared without a bound.
_declared(x) = StanExpr(expr(x), _block_decl_type(expr(x), type(x)))
# A TYPED assignment (`r::vector[3] = exp(z)`) is traced whole by the generic
# `forward!(::AssignmentExpr)` (forward.jl), so the statement is a `StanExpr`
# around the assignment and its LHS is the traced declaration. Skipping it left
# a typed transformed parameter or generated quantity out of `d.outputs` while
# the emitted Stan declared it (snag `stan-descriptor-19ef14e6`).
_output_symbols(x::StanExpr{<:CanonicalExprV{:(=)}}, acc) = _output_symbols(expr(x), acc)

# The binding an assignment LHS declares: a bare name, or the typed name inside
# a typed assignment's declaration. An indexed fill (`out[i] = …`) declares
# nothing; its base is declared by its own statement.
_assigned_binding(lhs::StanExpr{Symbol}) = lhs
_assigned_binding(lhs::StanExpr{<:DeclExpr}) = _assigned_binding(expr(lhs).args[1])
_assigned_binding(::StanExpr) = nothing
_output_symbols(x::SamplingExpr, acc) = begin
    lhs = x.args[1]
    expr(lhs) isa Symbol && get!(acc, expr(lhs), lhs)
    acc
end

# Generative role of a generated quantity `name` declared by `decl`: the
# compiler-owned twin of `stem` when the name is `<stem>_gen` /
# `<stem>_likelihood` AND either `decl` carries the per-cell twin stamp naming
# `stem`, or `stem` is a data input of this model (pass (2) above) — or, for
# `_gen` only, a producer-declared observation stem (`SlicModel(…,
# observations)`; snag `unbound-observat-d32ac924`), whose twin aliases the
# forward-simulated draw. The stamp is what classifies a held-out per-cell
# observation's `_gen`: its stem is no longer in the data block (see
# `_push_obs_gen_decl!`). `_likelihood` stays bound-only: pointwise needs
# observed values, and the compiler never emits it for an unbound stem.
# `:derived` otherwise — in particular a user variable that merely ends in
# `_gen` still needs its stem in one of those sets, so the suffix alone never
# classifies.
_generative_role(name::Symbol, decl, datanames, observations=()) = begin
    s = string(name)
    source = _obs_twin_source(decl)
    for (suffix, role) in (("_likelihood", :pointwise_loglik), ("_gen", :draw))
        endswith(s, suffix) || continue
        stem = Symbol(s[1:end-length(suffix)])
        (stem === source || stem in datanames) && return (role, stem)
        role === :draw && stem in observations && return (role, stem)
    end
    (:derived, nothing)
end

# Group boundaries of a RAGGED observation's twins (`ModelOutput.segments`). The
# `ends` live on the observation's own carrier — a `RaggedVector` is a nominal
# ntup with `(mem, ends)` (builtin.jl), and its data value is the materialised
# pairing — so this reads the DATA, not the emitted Stan. Dense observations
# have no segmentation and report `nothing`.
_ragged_segments(x) = begin
    center_type(x) <: RaggedVector || center_type(x) <: RaggedMatrix ||
        center_type(x) <: NestedRaggedVector || return nothing
    v = getvalue(x)
    v isa NamedTuple && haskey(v, :ends) || return nothing
    collect(Int, v.ends)
end
_output_segments(source, data) =
    source === nothing || !haskey(data, source) ? nothing : _ragged_segments(data[source])
# The outer level of a two-level observation's twins (`ModelOutput.groups`): a
# `NestedRaggedVector` carries `(mem, ends, groups)`, `groups` ending each outer
# group in innermost vectors. Every other observation reports `nothing`.
_ragged_groups(x) = begin
    center_type(x) <: NestedRaggedVector || return nothing
    v = getvalue(x)
    v isa NamedTuple && haskey(v, :groups) || return nothing
    collect(Int, v.groups)
end
_output_groups(source, data) =
    source === nothing || !haskey(data, source) ? nothing : _ragged_groups(data[source])

# A ragged plate's transformed-data `ends = cumulative_sum(lens)` has no Julia
# value on the traced StanExpr.  Lowering therefore retains the equivalent
# data-computable recipe on each emitted memory carrier.  Evaluate only that
# bounded expression graph here, resolving symbols through the descriptor's
# CURRENT data block so a rebound `StanModel` reports rebound boundaries.
_plate_layout_value(x, env, mod) = x
_plate_layout_value(x::QuoteNode, env, mod) = x.value
_plate_layout_value(x::Symbol, env, mod) = begin
    haskey(env, x) || return x
    bound = env[x]
    bound isa StanExpr && hasvalue(bound) && return getvalue(bound)
    bound isa StanExpr ? _plate_layout_value(bound, env, mod) : bound
end
# A traced row vector evaluates to a plain Julia vector (`to_row_vector(w)`,
# `X[i, :]`, a data row), which every later operation would read as a column.
# Hold it as a row (`_julia_row`, functions.jl) so `rep_matrix`, `append_row`,
# `r * v`, `cols` and the rows_/columns_ products see Stan's orientation (todo
# `1xk2in0`; 0.2.103 did this for `rep_matrix` alone). `_scope_value` hands the
# result back as a plain vector.
_plate_layout_value(x::StanExpr, env, mod) =
    _native_container_kind(x) === :row_vector ? _plate_layout_row(_plate_layout_value_of(x, env, mod)) :
        _plate_layout_value_of(x, env, mod)
_plate_layout_row(x::Union{AbstractVector,LinearAlgebra.AdjOrTransAbsVec}) = _julia_row(x)
_plate_layout_row(x) = x
_plate_layout_value_of(x::StanExpr, env, mod) = begin
    e = expr(x)
    if e isa Symbol && haskey(env, e)
        bound = env[e]
        bound isa StanExpr && hasvalue(bound) && return getvalue(bound)
        bound isa StanExpr || return bound
    end
    # A composite data expression may retain the value inferred while the model
    # was first traced. Re-evaluate its graph so `StanModel(; data=...)` cannot
    # leak those stale values into the rebound descriptor.
    e isa CanonicalExpr && return _plate_layout_value(e, env, mod)
    hasvalue(x) ? getvalue(x) : _plate_layout_value(e, env, mod)
end
_plate_layout_ragged_value(x) =
    x isa NamedTuple && haskey(x, :mem) && haskey(x, :ends)

# Canonical global calls normally enter Julia through `jcall(Val(name), mod,
# ...)`, which supplies Stan-compatible collection semantics such as
# `max(vector) -> maximum(vector)`.  Layout recipes retain resolved function
# heads, so recover that route when the function is still its module's binding;
# closures and callable values keep the ordinary direct-call fallback.
_plate_layout_jcall(f, args...; kwargs...) = jcall(f, args...; kwargs...)
_plate_layout_jcall(f::Function, args...; kwargs...) = begin
    name = nameof(f)
    owner = parentmodule(f)
    if isdefined(owner, name) && getproperty(owner, name) === f
        return jcall(Val(name), owner, args...; kwargs...)
    end
    jcall(f, args...; kwargs...)
end

# A two-level ragged value (`NestedRaggedVector` data, `groups` ending each
# outer group in inner vectors) counts and indexes its outer groups.
_plate_layout_count(x) = haskey(x, :groups) ? length(x.groups) : length(x.ends)
_plate_layout_nested_group(x, e) = begin
    lo = e == 1 ? 1 : x.groups[e - 1] + 1
    before = lo == 1 ? 0 : x.ends[lo - 1]
    ends = x.ends[lo:x.groups[e]] .- before
    mem = x.mem === nothing ? nothing : x.mem[before + 1:before + (isempty(ends) ? 0 : ends[end])]
    (; mem, ends)
end
_plate_layout_call(f, mod, args...; kwargs...) = begin
    if (f === length || f === lastindex) && length(args) == 1 &&
            _plate_layout_ragged_value(args[1])
        return _plate_layout_count(args[1])
    elseif f === getindex && length(args) == 2 && _plate_layout_ragged_value(args[1]) &&
            args[2] isa Integer && haskey(args[1], :groups)
        return _plate_layout_nested_group(args...)
    elseif f === getindex && length(args) == 2 && _plate_layout_ragged_value(args[1]) && args[2] isa Integer
        # `ys[i]`, group `i` (a scan nested in `@plate for y in ys` runs to
        # `length(ys[i])`); a value with group structure alone stands in by length.
        rv, i = args
        lo = i == 1 ? 1 : rv.ends[i - 1] + 1
        rv.mem === nothing && return Base.OneTo(rv.ends[i] - lo + 1)
        group = rv.mem[lo:rv.ends[i]]
        # A matrix of a list of matrices.
        return haskey(rv, :rows) ? reshape(group, rv.rows[i], rv.cols[i]) : group
    end
    _plate_layout_jcall(f, args...; kwargs...)
end
# Dispatch makes these descriptor-local implementations visible to the native
# capability planner as well as the evaluator.
_plate_layout_ends(x) = _plate_layout_ragged_value(x) ? x.ends : x
_plate_layout_call(::typeof(ragged_start), mod, x, i; kwargs...) =
    i == 1 ? 1 : _plate_layout_ends(x)[i - 1] + 1
_plate_layout_call(::typeof(ragged_end), mod, x, i; kwargs...) = _plate_layout_ends(x)[i]
_plate_layout_call(::typeof(ragged_length), mod, x, i; kwargs...) =
    _plate_layout_ends(x)[i] - (i == 1 ? 0 : _plate_layout_ends(x)[i - 1])
_plate_layout_call(f::Symbol, mod, args...; kwargs...) = begin
    if f in (:length, :lastindex) && length(args) == 1 &&
            _plate_layout_ragged_value(args[1])
        return _plate_layout_count(args[1])
    elseif f in (:ragged_start, :ragged_end, :ragged_length)
        callable = f === :ragged_start ? ragged_start :
            (f === :ragged_end ? ragged_end : ragged_length)
        return _plate_layout_call(callable, mod, args...; kwargs...)
    end
    owner = isdefined(Base, f) ? Base :
        (isdefined(mod, f) ? mod : (isdefined(builtin, f) ? builtin : nothing))
    owner === nothing && error(
        "stan_descriptor: cannot evaluate ragged plate layout function `$f`."
    )
    jcall(Val(f), owner, args...; kwargs...)
end
_plate_layout_value(x::CanonicalExpr, env, mod) = begin
    args = map(a -> _plate_layout_value(a, env, mod), x.args)
    kwargs = (; (k => _plate_layout_value(v, env, mod) for (k, v) in pairs(x.kwargs))...)
    head(x) === getindex && !_plate_layout_ragged_value(args[1]) &&
        return _julia_index(_plate_layout_index_kind(x.args[1]), args...)
    _plate_layout_call(head(x), mod, args...; kwargs...)
end
# A dotted call over groups runs in Julia over the vector of them: vectors, matrices, or the
# vectors of vectors of a two-level value. A ragged value is one named tuple, a scalar in Julia.
_plate_layout_value(x::CanonicalExpr{typeof(jbroadcasted)}, env, mod) =
    _plate_layout_call(head(x), mod, map(a -> _plate_layout_groups(a, env, mod), x.args)...)
_plate_layout_groups(x, env, mod) = _plate_layout_value(x, env, mod)
_plate_layout_groups(x::StanExpr2{<:_RaggedContainer}, env, mod) =
    _plate_layout_group_list(_plate_layout_value(x, env, mod), mod)
_plate_layout_groups(x::StanExpr2{<:EachCol}, env, mod) = collect.(eachcol(_plate_layout_value(_view_matrix(x), env, mod)))
_plate_layout_groups(x::StanExpr2{<:EachRow}, env, mod) = collect.(eachrow(_plate_layout_value(_view_matrix(x), env, mod)))
_plate_layout_group_list(x, mod) = x
_plate_layout_group_list(x::NamedTuple, mod) =
    [_plate_layout_group_list(_plate_layout_call(getindex, mod, x, i), mod) for i in 1:_plate_layout_count(x)]
# Stan's `X[i]` of a matrix is its row `i`, where Julia's is one number. The traced type
# says whether a Julia matrix is a matrix here or an array.
_plate_layout_index_kind(x) = _native_container_kind(x) in (:matrix, :row_vector) ? Val(:matrix) : Val(:array)
# Only a Stan array counts its outer entries. A matrix and a two-dimensional
# array of reals can both reach jcall as a Julia matrix, so check the traced
# type here. For a scalar, vector or matrix Julia's length gives Stan's size.
_plate_layout_value(x::CanonicalExpr{typeof(size),<:Tuple{<:StanExpr}}, env, mod) = begin
    arg = only(x.args)
    value = _plate_layout_value(arg, env, mod)
    l_ndim(type(arg)) > 0 ? _array_entries(value) : length(value)
end
# A value conditional (`cond ? a : b`, `a && b`, `a || b`) is Stan's own lazy
# operator, not a function: evaluate only the operands Stan evaluates, so an
# unselected branch that would fail on this data (`ks[1]` of an empty `ks`) is
# never run. A condition is true when nonzero, as Stan's `int` comparisons
# give, and `&&` / `||` give an `int` (snag `stan-descriptor-031aa848`: a
# `@deffun` result sized `vector[D > 0 ? D : A + B - 1]` had no dims).
_plate_layout_truthy(x, env, mod) = _plate_layout_value(x, env, mod) != 0
_plate_layout_value(x::TernaryExpr, env, mod) =
    _plate_layout_value(_plate_layout_truthy(x.args[1], env, mod) ? x.args[2] : x.args[3], env, mod)
_plate_layout_value(x::LogicalAndExpr, env, mod) =
    Int(_plate_layout_truthy(x.args[1], env, mod) && _plate_layout_truthy(x.args[2], env, mod))
_plate_layout_value(x::LogicalOrExpr, env, mod) =
    Int(_plate_layout_truthy(x.args[1], env, mod) || _plate_layout_truthy(x.args[2], env, mod))

# A recipe may read ANOTHER ragged plate carrier rather than data: a plate that
# iterates an earlier plate's ragged result `loc` records `outer = length(loc)`
# and cell sizes over `loc`'s transformed-data ends. Neither name has a data
# value, so bind each to that carrier's own segments, evaluated recursively from
# its recipe against the same data (snag `stan-descriptor-1dcd538a`): the
# logical result as a ragged value whose group structure alone is known, the
# ends as the inclusive boundary vector.
_plate_layout_names!(acc, x) = acc
_plate_layout_names!(acc, x::Symbol) = push!(acc, x)
_plate_layout_names!(acc, x::StanExpr) = _plate_layout_names!(acc, expr(x))
_plate_layout_names!(acc, x::CanonicalExpr) = begin
    foreach(a -> _plate_layout_names!(acc, a), x.args)
    foreach(v -> _plate_layout_names!(acc, v), values(x.kwargs))
    acc
end
_ragged_plate_layouts(m::StanModel) = begin
    acc = Dict{Symbol,Any}()
    for x in values(vars(m))
        layout = get(info(type(x)), :ragged_plate_layout, nothing)
        layout === nothing && continue
        acc[layout.logical] = layout
        acc[layout.ends] = layout
        acc[layout.lens] = layout
    end
    acc
end
# What a name a layout owns stands for, given that carrier's inclusive `ends`:
# the ends array itself, the per-group length array the flat memory is sized
# by, or the logical result as a ragged value whose group structure alone is
# known.
_plate_layout_binding(ref::Symbol, layout, ends) =
    ref === layout.ends ? ends :
    ref === layout.lens ? diff([0; ends]) :
    (; mem=nothing, ends)

# --- evaluating sizes, bounds and layouts against the data --------------------
#
# `segments`, `dims` and `constraint_values` all evaluate data-only expressions
# with the layout evaluator above, against the CURRENT data block. Such an
# expression may also read a transformed-data value (`J` for
# `J = maximum(subject)`, a plate's `outer = n_g`), an array a ragged plate fills
# in a loop (its `lens` and `ends`), or a per-coordinate bound array the
# compiler fills in a loop (`tau__lower`). One scope per descriptor binds each of
# those on demand: a plate-owned array from that carrier's own layout, any other
# transformed-data name by running the statements that define it. Every binding
# is memoised in `env`.

# The top-level transformed-data statements, in program order, each with every
# name it declares or writes: `J = maximum(subject)` alone, or a bare
# declaration (`vector[n] tau__lower;`) followed by the loops that fill it
# elementwise (`for (i in 1:2) tau__lower[i] = rate[i];`). The compiler builds
# every per-coordinate bound the second way (`_slice_bound_carrier!`,
# `_plate_slice_bound_carrier!`, `_plate_ragged_bound_carrier!`,
# `_plate_hoist_cell_constraints!`). One loop may fill several arrays: a ragged
# plate sizes every cell it stores in one loop, a matrix cell's `f__pl_rows`,
# `f__pl_cols` and `f__pl_len` among them (`_plate_ragged_sizing`).
_td_statements!(x, acc) = acc
_td_statements!(x::AbstractVector, acc) = (foreach(s -> _td_statements!(s, acc), x); acc)
_td_statements!(x::StanBlock, acc) = _td_statements!(content(x), acc)
_td_statements!(x::BlockExpr, acc) = _td_statements!(x.args, acc)
_td_statements!(x::DocumentExpr, acc) = _td_statements!(x.args[2], acc)
_td_statements!(x::Union{StanExpr,CanonicalExpr}, acc) = begin
    writes = _td_writes!(Set{Symbol}(), x)
    isempty(writes) || push!(acc, (; statement=x, writes))
    acc
end
# The statements, by index, that declare or write each name.
_td_writers(statements) = begin
    acc = Dict{Symbol,Vector{Int}}()
    for (i, s) in enumerate(statements), name in s.writes
        push!(get!(Vector{Int}, acc, name), i)
    end
    acc
end

# Every name a statement declares or assigns, also inside its loops and
# branches. An indexed fill (`x[i] = …`) writes its base.
_td_writes!(acc, x) = acc
_td_writes!(acc, x::StanExpr) = _td_writes!(acc, expr(x))
_td_writes!(acc, x::Union{BlockExpr,DocumentExpr,IfExpr,ElseIfExpr,WhileExpr}) =
    (foreach(a -> _td_writes!(acc, a), x.args); acc)
_td_writes!(acc, x::AbstractVector) = (foreach(a -> _td_writes!(acc, a), x); acc)
# The iteration spec `i = lo:hi` binds the loop index, which is not a write.
_td_writes!(acc, x::ForExpr) = _td_writes!(acc, x.args[2])
_td_writes!(acc, x::Union{DeclExpr,CanonicalExprV{:(=)},UpdatingExpr}) = _td_written_base!(acc, x.args[1])
_td_written_base!(acc, x) = acc
_td_written_base!(acc, x::StanExpr) = _td_written_base!(acc, expr(x))
_td_written_base!(acc, x::Symbol) = push!(acc, x)
_td_written_base!(acc, x::DeclExpr) = _td_written_base!(acc, x.args[1])
_td_written_base!(acc, x::CanonicalExpr{typeof(getindex)}) = _td_written_base!(acc, x.args[1])

_descriptor_scope(m::StanModel, data) = begin
    statements = _td_statements!(block(m, :transformed_data), NamedTuple[])
    env = Dict{Symbol,Any}(pairs(data))
    # A partly missing series is bound to its position codes (missing_scans.jl),
    # so a plate over it, or its twins, read their groups there.
    for (name, codes) in _missing_series_codes(m)
        haskey(data, codes) && !haskey(env, name) && (env[name] = data[codes])
    end
    (;
        m, data,
        env,
        statements, writers=_td_writers(statements),
        layouts=_ragged_plate_layouts(m),
        mod=get(meta(m), :mod, @__MODULE__),
        active=Symbol[],
        native=Dict{Any,Any}(),
    )
end
_scope_bind!(scope, name::Symbol) = begin
    haskey(scope.env, name) && return nothing
    layout = get(scope.layouts, name, nothing)
    if layout !== nothing
        ends = _ragged_plate_segments(scope, layout.logical, layout)
        scope.env[name] = _plate_layout_binding(name, layout, ends)
        return nothing
    end
    haskey(scope.writers, name) || error(
        "`", name, "` is neither a data input nor a transformed-data value.",
    )
    name in scope.active && error(
        "transformed-data `", name, "` depends on itself through ",
        join(("`$a`" for a in scope.active), " -> "), ".",
    )
    targets, indices = _td_unit(scope, name)
    append!(scope.active, targets)
    values = try
        _td_replay(scope, name, targets, indices)
    finally
        resize!(scope.active, length(scope.active) - length(targets))
    end
    # A co-written name another route already bound (a plate's `lens` from its
    # layout) keeps that binding: both evaluate the same recipe.
    for (target, value) in values
        haskey(scope.env, target) || (scope.env[target] = value)
    end
    nothing
end
# The names that must be evaluated together with `name`, and the statements, in
# program order, that write them: every statement that writes one of them, and
# every name such a statement writes. A size loop that fills `p__pl_rows`,
# `p__pl_cols` and `p__pl_len` runs once, with their three declarations, and
# binds all three (snag `stan-descriptor-00d25ad7`). A name that one of these
# statements reads and a later statement writes runs with them too: the read takes
# the value of that moment (`early = acc; acc += 1`), not the final one.
_td_unit(scope, name::Symbol) = begin
    targets, indices, queue = Symbol[name], Set{Int}(), Symbol[name]
    include!(w) = w in targets || (push!(targets, w); push!(queue, w))
    while !isempty(queue)
        for i in get(scope.writers, pop!(queue), ())
            i in indices && continue
            push!(indices, i)
            foreach(include!, scope.statements[i].writes)
            for r in _plate_layout_names!(Set{Symbol}(), scope.statements[i].statement)
                any(>(i), get(scope.writers, r, ())) && include!(r)
            end
        end
    end
    targets, sort!(collect(indices))
end
_scope_value(scope, x) = begin
    haskey(scope.native, x) && return scope.native[x]
    foreach(name -> _scope_bind!(scope, name), _plate_layout_names!(Set{Symbol}(), x))
    _julia_external(_plate_layout_value(x, scope.env, scope.mod))
end

# Run the statements that define transformed-data `name` and the names written
# with it (`targets`, from `_td_unit`), as Stan runs them, and return each
# target's value. `env` holds the loop indices and the targets while they run;
# every other name they read binds through the scope. A statement this replay
# has no rule for fails by name rather than leave part of a value unset.
_td_replay(scope, name::Symbol, targets, indices) = begin
    env = Dict{Symbol,Any}()
    job = (; name, targets)
    for i in indices
        _td_run!(scope, env, job, scope.statements[i].statement)
    end
    map(targets) do target
        haskey(env, target) || error(
            "transformed-data `", target, "` is declared but never assigned.",
        )
        target => env[target]
    end
end
_td_value(scope, env, x) = begin
    for n in _plate_layout_names!(Set{Symbol}(), x)
        haskey(env, n) && continue
        _scope_bind!(scope, n)
        env[n] = scope.env[n]
    end
    _plate_layout_value(x, env, scope.mod)
end
_td_run!(scope, env, job, x::StanExpr) = _td_run!(scope, env, job, expr(x))
_td_run!(scope, env, job, x::DocumentExpr) = _td_run!(scope, env, job, x.args[2])
_td_run!(scope, env, job, x::BlockExpr) = foreach(s -> _td_run!(scope, env, job, s), x.args)
_td_run!(scope, env, job, x::ForExpr) = begin
    spec, body = x.args
    index = _td_loop_index(spec.args[1])
    for i in _td_value(scope, env, spec.args[2])
        env[index] = i
        _td_run!(scope, env, job, body)
    end
    delete!(env, index)
    nothing
end
_td_loop_index(x::Symbol) = x
_td_loop_index(x::StanExpr{Symbol}) = expr(x)
# A bare declaration allocates the value as Stan does: reals start as NaN.
_td_run!(scope, env, job, x::DeclExpr) = begin
    target = x.args[1]
    name = _td_target(job, expr(target))
    dims = _declared_dims(scope, "transformed-data array", name, target)
    env[name] = center_type(target) <: types.int ? fill(typemin(Int), dims) : fill(NaN, dims)
    nothing
end
_td_run!(scope, env, job, x::Union{CanonicalExprV{:(=)},CanonicalExprV{:(.=)}}) =
    _td_assign!(scope, env, job, x.args[1], _td_value(scope, env, x.args[2]))
# `x += v` is `x = x + v`, evaluated as the descriptor evaluates that call. An
# inlined helper's locals are updated at the top of transformed data.
for (f, op) in ((:+=, +), (:-=, -), (:*=, *), (:/=, /))
    @eval _td_run!(scope, env, job, x::CanonicalExprV{$(QuoteNode(f))}) =
        _td_assign!(scope, env, job, x.args[1], _td_value(scope, env, CanonicalExpr($op, x.args...)))
end
_td_run!(scope, env, job, x) = error(
    "stan_descriptor: cannot evaluate transformed-data `", job.name, "`: it is written by a `",
    x isa CanonicalExpr ? head(x) : typeof(x), "` statement, which the descriptor cannot run.",
)
_td_assign!(scope, env, job, lhs::StanExpr, value) = _td_assign!(scope, env, job, expr(lhs), value)
_td_assign!(scope, env, job, lhs::DeclExpr, value) = _td_assign!(scope, env, job, lhs.args[1], value)
# Stan assigns by value. Copy an array, so a later indexed fill never writes
# into the data value (or other binding) it was assigned from. A row is stored
# as the plain vector a declaration allocates; a read holds it as a row again.
_td_assign!(scope, env, job, lhs::Symbol, value) =
    (env[_td_target(job, lhs)] = _td_owned(_julia_external(value)); nothing)
_td_owned(x) = x
_td_owned(x::AbstractArray) = copy(x)
_td_assign!(scope, env, job, lhs::CanonicalExpr{typeof(getindex)}, value) = begin
    name = _td_target(job, expr(lhs.args[1]))
    haskey(env, name) || error("transformed-data `", name, "` is filled before it is declared.")
    setindex!(env[name], _julia_external(value), (_td_value(scope, env, i) for i in lhs.args[2:end])...)
    nothing
end
# `_td_unit` collects every name its statements write, so a write outside the
# targets means the replay and `_td_writes!` disagree on what a statement writes.
_td_target(job, base) = base in job.targets ? base : error(
    "stan_descriptor: cannot evaluate transformed-data `", job.name, "`: a statement that ",
    "writes it also writes `", base, "`, which is not recorded as one of its writes.",
)

_ragged_plate_segments(scope, name::Symbol, layout) = begin
    haskey(scope.env, layout.ends) && return scope.env[layout.ends]
    layout.logical in scope.active && error(
        "stan_descriptor: ragged plate carrier `$name` reads its own layout through ",
        join(("`$a`" for a in scope.active), " -> "), "."
    )
    push!(scope.active, layout.logical)
    env = try
        reads = _plate_layout_names!(_plate_layout_names!(Set{Symbol}(), layout.outer), layout.cell_size)
        delete!(reads, layout.index)
        foreach(ref -> _scope_bind!(scope, ref), reads)
        # The cell index is bound per group below; keep it out of the shared scope.
        copy(scope.env)
    finally
        pop!(scope.active)
    end
    n = _plate_layout_value(layout.outer, env, scope.mod)
    n isa Integer || error(
        "stan_descriptor: ragged plate carrier `$name` has a non-integer outer size `$n`."
    )
    n >= 0 || error(
        "stan_descriptor: ragged plate carrier `$name` has a negative outer size `$n`."
    )
    lengths = Int[]
    sizehint!(lengths, n)
    for i in 1:n
        env[layout.index] = i
        len = _plate_layout_value(layout.cell_size, env, scope.mod)
        len isa Integer || error(
            "stan_descriptor: ragged plate carrier `$name` has non-integer cell size `$len` at group $i."
        )
        len >= 0 || error(
            "stan_descriptor: ragged plate carrier `$name` has negative cell size `$len` at group $i."
        )
        push!(lengths, Int(len))
    end
    scope.env[layout.ends] = cumsum(lengths)
end

_output_segments(scope, name::Symbol, source) = begin
    observed = _output_segments(get(_missing_series_codes(scope.m), source, source), scope.data)
    observed === nothing || return observed
    haskey(vars(scope.m), name) || return nothing
    t = info(type(vars(scope.m)[name]))
    layout = get(t, :ragged_plate_layout, nothing)
    layout === nothing || return _ragged_plate_segments(scope, name, layout)
    ends = get(t, :ragged_observation_ends, nothing)
    ends === nothing && return nothing
    value = _scope_value(scope, ends)
    value isa AbstractVector{<:Integer} || error(
        "stan_descriptor: ragged observation `", source, "` has non-integer group boundaries.")
    collect(Int, value)
end
# The outer table of a two-level flat carrier: a nested plate's storage over
# the flattened inner index, or an outer result collecting it, records its
# per-outer-cell ends (`<ns>__pl_nend`) next to its innermost `ends`.
_output_groups(scope, name::Symbol, source) = begin
    observed = _output_groups(source, scope.data)
    observed === nothing || return observed
    haskey(vars(scope.m), name) || return nothing
    groups = get(info(type(vars(scope.m)[name])), :ragged_observation_groups, nothing)
    groups === nothing && return nothing
    value = _scope_value(scope, groups)
    value isa AbstractVector{<:Integer} || error(
        "stan_descriptor: two-level ragged output `", name, "` has non-integer outer group boundaries.")
    collect(Int, value)
end

# --- resolved output dimensions (`ModelOutput.dims`) --------------------------
#
# `size` reports the EMITTED size expressions. Stan requires every top-level
# parameter, transformed-parameter and generated-quantity size to be data-only,
# so each has a value under the bound data, but an entry may be a composite
# (`n_levels - 1`) or name a transformed-data value, and neither resolves
# against the inputs alone (snag `stan-descriptor-aa56f7f3`). The scope above
# evaluates it; only a size computed through a function with no Julia method
# cannot be, and that fails closed. `dims` is the VALUE's shape, so it walks
# `index_shape`: a constrained square matrix declared by one size (`r_ndim == 1`)
# has two axes of that size, as its K×K entries in `param_names` do (snag
# `modeloutput-dims-5ab23309`).

# Evaluate a data-only expression a declaration carries; `what` names it for the
# error. Native-only expressions have already been evaluated as a batch;
# numerical errors on the Julia path retain their original cause.
_descriptor_value(scope, x, what...) = try
    _scope_value(scope, x)
catch e
    error(
        "stan_descriptor: cannot evaluate ", what..., ". It is a data-only expression, ",
        "evaluated through Julia or a deterministic native Stan projection. Cause: ", sprint(showerror, e),
    )
end
_declared_dim(scope, owner, name::Symbol, i, s) = begin
    value = _descriptor_value(scope, s,
        "dimension ", i, " of ", owner, " `", name, "` (declared size `", expr(s), "`)")
    value isa Integer && value >= 0 || error(
        "stan_descriptor: dimension ", i, " of ", owner, " `", name, "` (declared size `",
        expr(s), "`) evaluates to `", value, "`, not a nonnegative integer.",
    )
    Int(value)
end
_declared_dims(scope, owner, name::Symbol, x::StanExpr) =
    Tuple(_declared_dim(scope, owner, name, i, s) for (i, s) in enumerate(index_shape(x)))

# --- resolved constraint values (`constraint_values`) -------------------------
#
# `constraints` reports each bound as spelled: a literal, an expression over
# data (`fmax(0.0, 2 * floor_)`), a transformed-data value, or a per-coordinate
# array the compiler fills in transformed data (`tau__lower`). A consumer that
# reproduces Stan's constraining transform needs the number (snag
# `read-the-numeric-9a6adfef`). A bound that reads only data has one under the
# bound data, and the scope evaluates it as it does a size; a data-only bound
# Julia cannot evaluate fails closed the same way. A bound that reads a
# parameter (`real<lower=a>`) or a generated quantity has no value until a draw
# exists. Its traced qualifier says so, and it reports `nothing`.
_constraint_spelling(x) = x
_constraint_spelling(x::StanExpr) = expr(x)
_constraint_resolved(scope, owner, name::Symbol, key::Symbol, x) =
    _constraint_resolved(Val(qual(x)), scope, owner, name, key, x)
_constraint_resolved(::Val{:data}, scope, owner, name, key, x) = _descriptor_value(scope, x,
    "the `", key, "` constraint of ", owner, " `", name, "` (declared `", key, "=",
    _constraint_spelling(x), "`)")
_constraint_resolved(::Union{Val{:parameter},Val{:quantities}}, scope, owner, name, key, x) = nothing
_constraint_resolved(::Val{q}, scope, owner, name, key, x) where {q} = error(
    "stan_descriptor: the `", key, "` constraint of ", owner, " `", name, "` (declared `",
    key, "=", _constraint_spelling(x), "`) has qualifier `", q, "`, so whether it ",
    "reads only data is unknown.",
)
_constraint_values(scope, owner, name::Symbol, constraints::NamedTuple) =
    NamedTuple{keys(constraints)}(Tuple(
        _constraint_resolved(scope, owner, name, key, x) for (key, x) in pairs(constraints)
    ))

# One row per output a block declares, with every `ModelOutput` field except
# `dims` and `constraint_values`; `decl` is the declaration they come from. The
# semantic display renders these rows and never evaluates either, so a size or
# bound Julia cannot evaluate does not make printing a model throw.
_block_output_rows(scope, blockname::Symbol, kind::Symbol) = begin
    acc = OrderedDict{Symbol,Any}()
    _output_symbols(block(scope.m, blockname), acc)
    series = _missing_series_codes(scope.m)
    datanames = union(keys(scope.data), keys(series))
    observations = _model_observations(scope.m)
    rows = NamedTuple[]
    for (name, x) in pairs(acc)
        always_inline(x) && continue
        generative, source = kind !== :generated_quantity ? (:posterior, nothing) :
            haskey(series, name) && _missing_completed_of(x) === name ? (:completed, name) :
            _generative_role(name, x, datanames, observations)
        push!(rows, (;
            name, kind, type=_descriptor_type(x), size=_descriptor_size(x),
            constraints=_descriptor_constraints(x), generative, source,
            segments=_output_segments(scope, name, source),
            groups=_output_groups(scope, name, source), decl=x,
        ))
    end
    rows
end
_descriptor_output(scope, row) =
    ModelOutput(
        row.name, row.kind, row.type, row.size, row.constraints, row.generative,
        row.source, row.segments, row.groups, _declared_dims(scope, "output", row.name, row.decl),
        _constraint_values(scope, "output", row.name, row.constraints),
        _output_fields(scope, row.name, type(row.decl)),
        _stan_identifier(row.name),
    )

# One row per data input, with every `ModelInput` field except
# `constraint_values`; the semantic display renders these rows.
#
# A data variable that is another data variable's declared SIZE (`y_n` for
# `vector[y_n] y`) is not something a consumer supplies: re-binding the
# container re-derives it (`_record_size_kwargs!`). Asking for it in a
# generated form is both noise and an opportunity to contradict the data.
#
# That includes the sizes of a tuple's components (a ragged carrier's
# `<x>_mem_n`/`<x>_ends_n`, a table's `<x>_nrow`): re-binding the tuple
# re-derives them too, through the same walk.
_input_rows(data, observed) = begin
    sizes = Set{Symbol}()
    for (_, x) in pairs(data)
        _foreach_declared_size(s -> _size_symbols(s, sizes), x)
    end
    [
        (;
            name, type=_descriptor_type(x), size=_descriptor_size(x),
            constraints=_descriptor_constraints(x), value=getvalue(x),
            inlined=always_inline(x), derived=name in sizes, observed=name in observed,
            held_out=cv(x), fields=_input_fields(name, type(x), getvalue(x)),
        )
        for (name, x) in pairs(data)
    ]
end

# Shared semantic projection for descriptors and display. Resolving dimensions
# and bounds belongs to descriptor construction, never to this read-only walk.
_model_rows(scope) = begin
    outputs = vcat(
        _block_output_rows(scope, :parameters, :parameter),
        _block_output_rows(scope, :transformed_parameters, :transformed_parameter),
        _block_output_rows(scope, :generated_quantities, :generated_quantity),
    )
    # Observations come from both live likelihoods and classified twins.
    # See the two-pass note above `_observed_bases`.
    observed = _observed_bases(block(scope.m, :model), Set{Symbol}())
    for output in outputs
        output.source === nothing || push!(observed, output.source)
    end
    (; inputs=_input_rows(scope.data, observed), outputs)
end

# --- included Stan definitions ----------------------------------------------
#
# `fetch_functions!` (functions.jl) builds the functions block as an
# `OrderedDict`: exact traced call signature => `StanFunction3` (or `nothing`
# for a native Stan function that needs no emitted definition). `Base.show` on
# that block iterates the same dictionary. Reflect it directly so descriptor
# order, source, names and transitive inclusion cannot drift from execution.

_definition_name(f::StanFunction3, names) = Symbol(_named_func_name(f.parent, f.args, names))
_definition_binding(f::StanFunction3) = f.parent isa Function ? nameof(f.parent) : nothing
_definition_kind(f::StanFunction3) =
    f.parent isa StanExpr2{<:types.closure} ? :closure : :function
_definition_signature(f::StanFunction3, names) = string(
    sigtype(f.rv_type), " ", _named_func_name(f.parent, f.args, names), "(", func_args(f.args), ")",
)
_definition_source(f::StanFunction3, names; maybreak=true) = begin
    io = IOBuffer()
    show(StanIO(io; callable_names=names, maybreak), f)
    String(take!(io))
end

# Mirror `fetch_subfunctions!`'s traversal, but collect only exact keys that
# resolve to an included (non-`nothing`) definition. A Vector + Set preserves
# first-use order without introducing a second ordered-container dependency.
Base.@nospecializeinfer _definition_dependency_keys!(@nospecialize(x), functions, acc, seen) = nothing
Base.@nospecializeinfer _definition_dependency_keys!(@nospecialize(xs::Union{Tuple,NamedTuple,AbstractVector}), functions, acc, seen) =
    (for x in xs; _definition_dependency_keys!(x, functions, acc, seen); end; nothing)
Base.@nospecializeinfer _definition_dependency_keys!(@nospecialize(x::StanExpr), functions, acc, seen) =
    _definition_dependency_keys!((expr(x), type(x)), functions, acc, seen)
_definition_dependency_keys!(x::StanType, functions, acc, seen) =
    _definition_dependency_keys!((stan_size(x), info(x)), functions, acc, seen)
Base.@nospecializeinfer _definition_dependency_keys!(@nospecialize(x::CanonicalExpr), functions, acc, seen) = begin
    key = sig_expr(x)
    if haskey(functions, key) && !isnothing(functions[key]) && key ∉ seen
        push!(seen, key)
        push!(acc, key)
    end
    _definition_dependency_keys!((x.args, x.kwargs), functions, acc, seen)
    nothing
end

_definition_dependencies(f::StanFunction3, functions, names) = begin
    keys = Any[]
    _definition_dependency_keys!(f.body, functions, keys, Set{Any}())
    defs = unique(dep -> _definition_signature(dep, names), map(key -> functions[key], keys))
    (
        Tuple(_definition_name(dep, names) for dep in defs),
        Tuple(_definition_signature(dep, names) for dep in defs),
    )
end

_model_definitions(m::StanModel, code::AbstractString) = begin
    functions = content(block(m, :functions))
    names = _emission_names(functions)
    rv = ModelDefinition[]
    cursor = firstindex(code)
    for f in _emitted_definitions(functions, names)
        source = _definition_source(f, names)
        span = findnext(source, code, cursor)
        isnothing(span) && error(
            "Model descriptor: an included definition did not occur in the emitted Stan source. ",
            "The functions inventory and emitter have diverged for `", _definition_name(f, names), "`.",
        )
        dependencies, dependency_signatures = _definition_dependencies(f, functions, names)
        push!(rv, ModelDefinition(
            _definition_name(f, names), _definition_binding(f), _definition_kind(f),
            _definition_signature(f, names), source, span, dependencies,
            dependency_signatures,
        ))
        cursor = nextind(code, last(span))
    end
    Tuple(rv)
end

# --- the descriptor ----------------------------------------------------------

"""
    stan_descriptor(model; name=nothing) -> ModelDescriptor

Reflect `model` (a `SlicModel` or an
already-traced `StanModel`) as one
descriptor-bearing, executable declaration: stable identity, inputs, outputs
with their generative semantics, included Stan definitions, and the operations
DERIVED from them.

A `SlicModel` is traced first (via [`stan_model`](@ref
StanBlocks.stan_model)); prefer passing a `StanModel` when reflecting the same
model repeatedly, since tracing is the expensive step.

`name` overrides the model's own (gensym'd, for an anonymous `@slic begin … end`)
name. It is informational — `id` is derived from the generated Stan source, not
from the name.

# Derived operations

Nothing here is a hand-maintained list; each operation appears exactly when the
traced model supports it.

| operation | offered when |
| --- | --- |
| `:transpile` | always |
| `:instantiate` | always (fails loudly at run time if a required input is unbound) |
| `:fit` | the model has ≥1 parameter, ≥1 likelihood term in the `model` block, **and** no `maybecv` mark. A pure prior-predictive model, or any `maybecv`-marked prediction program, offers no `:fit` |
| `:predict` | ≥1 output with `generative == :draw` (it returns the `:draw` and `:completed` outputs) |
| `:pointwise_loglik` | ≥1 output with `generative == :pointwise_loglik` |

Ask for one with [`stan_operation`](@ref StanBlocks.stan_operation) and run it
with [`stan_execute`](@ref StanBlocks.stan_execute); both fail closed on an
operation the model does not offer.

# Resolved dimensions

Each output's `dims` is the shape of its value: its `size` evaluated against the
bound data, together with the transformed-data values and ragged-plate layouts
that size reads. A constrained square matrix declared by one size fills both of
its matrix axes, so `cholesky_factor_corr[K]` reports `(K, K)`; for every
non-tuple output `prod(dims)` is its number of BridgeStan `param_names` entries.
Every top-level Stan size is a data-only expression. Available Julia
implementations evaluate directly; unsupported deterministic expressions use a
parameter-free native Stan projection of their required data dependencies.
This may compile a BridgeStan artifact, cached in the normal immutable artifact
store. Each evaluation binds the current data. Numerical errors propagate on
the selected path; they never trigger a retry with another implementation.

# Evaluated constraints

Each input's and output's `constraint_values` holds its `constraints` evaluated
the same way, with Stan's semantics: `real<lower=fmax(0.0, (2 * floor_))>` with
`floor_ = 0.3` reports `(lower = 0.6,)`, and a per-coordinate bound reports one
value per coordinate (`-Inf`/`Inf` where unbounded). A bound that reads a
parameter reports `nothing`. A data-only bound computed through a Stan-only
`@deffun`, including an algebraic root, uses the native projection as a size
does. No model likelihood or predictive draws are evaluated for metadata.

See also [`stan_operation`](@ref StanBlocks.stan_operation),
[`stan_execute`](@ref StanBlocks.stan_execute),
[`stan_definition`](@ref StanBlocks.stan_definition),
[`stan_definition_closure`](@ref StanBlocks.stan_definition_closure),
`required_inputs`.
"""
stan_descriptor(x::SlicModel; kwargs...) = stan_descriptor(stan_model(x); kwargs...)
stan_descriptor(m::StanModel; name=nothing) = _with_slic_read() do
    # Keep metadata evaluation in the same published method world as planning:
    # data-only dimensions and constraints may call runtime-defined helpers.
    code = stan_code(m)
    data = content(block(m, :data))

    scope = _descriptor_scope(m, data)
    _descriptor_native!(scope)
    rows = _model_rows(scope)
    outputs = Tuple(_descriptor_output(scope, row) for row in rows.outputs)

    inputs = Tuple(
        ModelInput(
            row.name, row.type, row.size, row.constraints, row.value, row.inlined,
            row.derived, row.observed, row.held_out,
            _constraint_values(scope, "input", row.name, row.constraints), row.fields,
            _stan_identifier(row.name),
        )
        for row in rows.inputs
    )

    d = ModelDescriptor(
        string(hash(code); base=16),
        something(name, meta(m).name),
        get(meta(m), :docstring, ""),
        m, inputs, outputs, _model_definitions(m, code),
        _derive_operations(m, inputs, outputs),
    )
    _assert_distinct_names(d)
    d
end

"""
    stan_definition(d::ModelDescriptor, name; signature=nothing) -> ModelDefinition

Look up one included Stan definition by its exact emitted `name` (a `Symbol` or
string). The lookup fails closed when the name is absent. If valid Stan
overloads make the emitted name ambiguous, it also fails closed and lists the
available signatures; pass one back via `signature=` to select exactly.
"""
stan_definition(d::ModelDescriptor, name::AbstractString; kwargs...) =
    stan_definition(d, Symbol(name); kwargs...)
stan_definition(d::ModelDescriptor, name::Symbol; signature=nothing) = begin
    matches = [f for f in d.definitions if f.name === name]
    if signature !== nothing
        matches = [f for f in matches if f.signature == signature]
    end
    if isempty(matches)
        available = unique(f.name for f in d.definitions)
        suffix = isempty(available) ? "the model includes no Stan definitions" :
            "available names are " * join(("`$n`" for n in available), ", ")
        error(
            "Model descriptor `", d.name, "` has no included definition `", name,
            signature === nothing ? "` — " : "` with signature `$(signature)` — ",
            suffix, ".",
        )
    end
    if length(matches) > 1
        error(
            "Model descriptor `", d.name, "`: included definition name `", name,
            "` is ambiguous across Stan overloads: ",
            join(("`$(f.signature)`" for f in matches), ", "),
            ". Pass the exact signature via `signature=`.",
        )
    end
    only(matches)
end

_descriptor_definition(d::ModelDescriptor, name::Union{Symbol,AbstractString}) =
    stan_definition(d, name)
_descriptor_definition(d::ModelDescriptor, f::ModelDefinition) = begin
    matches = [candidate for candidate in d.definitions if candidate.signature == f.signature]
    length(matches) == 1 || error(
        "Model descriptor `", d.name, "` does not include selected definition signature `",
        f.signature, "` exactly once.",
    )
    only(matches)
end

"""
    stan_definition_closure(d::ModelDescriptor, selected...) -> Tuple{Vararg{ModelDefinition}}

Select one or more emitted definition names (or `ModelDefinition` values) and
return them with their complete transitive included-definition dependencies.
The result preserves `d.definitions`' authoritative functions-block order.
Name selection uses [`stan_definition`](@ref StanBlocks.stan_definition), so an
absent or overloaded-ambiguous name fails closed rather than returning a
non-executable fragment.
"""
stan_definition_closure(d::ModelDescriptor, selected...) = begin
    isempty(selected) && error("stan_definition_closure requires at least one definition")
    by_signature = Dict(f.signature => f for f in d.definitions)
    wanted = Set{String}()
    pending = [_descriptor_definition(d, f).signature for f in selected]
    while !isempty(pending)
        signature = pop!(pending)
        signature in wanted && continue
        definition = get(by_signature, signature, nothing)
        isnothing(definition) && error(
            "Model descriptor `", d.name, "`: dependency signature `", signature,
            "` is absent from its included definition inventory.",
        )
        push!(wanted, signature)
        append!(pending, definition.dependency_signatures)
    end
    Tuple(f for f in d.definitions if f.signature in wanted)
end
stan_definition_closure(d::ModelDescriptor, selected::Union{Tuple,AbstractVector}) =
    stan_definition_closure(d, selected...)

# Fail closed on a name that is both an input and an output, or that appears
# twice on one side. Reachable in practice: a data variable literally named
# `y_gen` alongside an observed `y` collides with the compiler-owned twin, and
# every downstream consumer (a form, a result target, a BridgeStan
# `param_names` lookup) keys on the name. Better a loud descriptor error than a
# UI that silently binds the wrong quantity.
_assert_distinct_names(d::ModelDescriptor) = begin
    _assert_no_repeat(x -> x.name, d.inputs, "input")
    _assert_no_repeat(x -> x.name, d.outputs, "output")
    ins = Set(i.name for i in d.inputs)
    clash = [o.name for o in d.outputs if o.name in ins]
    isempty(clash) || error(
        "Model descriptor `", d.name, "`: name(s) ", join(clash, ", "),
        " are declared as BOTH a data input and a model output. Downstream ",
        "consumers key operations, generated forms and BridgeStan draws by name, ",
        "so this cannot be resolved automatically — rename the data variable ",
        "(a compiler-owned `<obs>_gen` / `<obs>_likelihood` twin of an observed ",
        "variable is the usual source of the collision)."
    )
    d
end
_assert_no_repeat(f, xs, what) = begin
    seen = Set{Symbol}()
    for x in xs
        k = f(x)
        k in seen && error(
            "Model descriptor: duplicate ", what, " name `", k, "`. Each ", what,
            " must be uniquely addressable by name."
        )
        push!(seen, k)
    end
end

"""
    required_inputs(d::ModelDescriptor) -> Tuple{Vararg{Symbol}}

The input names a consumer must actually supply — every input that is neither
`inlined` (folded into the generated source; it never reaches the data JSON) nor
`derived` (another input's declared size, or the size of a tuple input's
component, re-derived when that container is re-bound). This is the set a
generated form should collect, and it is what each operation's `inputs` field
reports. A ragged `y` is one required input; its `y_mem_n` and `y_ends_n` are
derived.

The data block itself is wider than this: `d.inputs` also carries the derived
sizes, so a consumer that wants the full JSON payload can still see them.
"""
required_inputs(d::ModelDescriptor) = _required_inputs(d.inputs)
_required_inputs(inputs) = Tuple(i.name for i in inputs if !i.inlined && !i.derived)

_outputs_with(d::ModelDescriptor, role::Symbol) = _outputs_with(d.outputs, role)
_outputs_with(outputs, role::Symbol) = Tuple(o.name for o in outputs if o.generative === role)

# A model has a likelihood iff some observation actually reaches the `model`
# block. An embedded-Laplace term (`laplace.jl`) carries its observations'
# densities into the model block without a `~` of its own.
_has_likelihood(m::StanModel) =
    !isempty(_observed_bases(block(m, :model), Set{Symbol}())) ||
    _has_laplace_term(block(m, :model))

# Any `maybecv` mark (valued or values-free, top-level or inside a submodel)
# builds a program for prediction or scoring given an earlier fit, never for
# fitting — even when another unmarked observation still reaches the `model`
# block. `cv_marked` on trace meta also catches plate-cell observations whose
# raw data leave the `data` block.
_has_cv_mark(m::StanModel) =
    get(meta(m), :cv_marked, false) ||
    !isempty(_cv_observations(m)) ||
    any(cv, values(content(block(m, :data))))

# --- operations --------------------------------------------------------------

# Accept semantic rows as well as resolved descriptor fields, so display uses
# exactly the same operation rules without evaluating any data-only metadata.
_derive_operations(m::StanModel, inputs, outputs) = begin
    req = _required_inputs(inputs)
    params = Tuple(o.name for o in outputs if o.kind === :parameter)
    ops = ModelOperation[
        ModelOperation(:transpile, "Show Stan code", (), (), _run_transpile),
        ModelOperation(:instantiate, "Compile", req, (), _run_instantiate),
    ]
    !isempty(params) && _has_likelihood(m) && !_has_cv_mark(m) && push!(ops,
        ModelOperation(:fit, "Fit", req, params, _run_instantiate))
    draws = _outputs_with(outputs, :draw)
    isempty(draws) || push!(ops,
        ModelOperation(:predict, "Predict", req, (draws..., _outputs_with(outputs, :completed)...),
            _run_generated(:draw)))
    lls = _outputs_with(outputs, :pointwise_loglik)
    isempty(lls) || push!(ops,
        ModelOperation(:pointwise_loglik, "Pointwise log-likelihood", req, lls,
            _run_generated(:pointwise_loglik)))
    _assert_no_repeat(op -> op.name, ops, "operation")
    Tuple(ops)
end

"""
    stan_operation(d::ModelDescriptor, name::Symbol) -> ModelOperation

The operation `name` of descriptor `d`, or a loud error naming the operations
`d` actually offers.

Fails closed by design: which operations exist is DERIVED from the model (see
[`stan_descriptor`](@ref StanBlocks.stan_descriptor)), so asking for one the
model does not support is a statement about the model — a prior-predictive or
`maybecv`-marked model has no `:fit`, a model with no `_gen` twin has no
`:predict` — and silently returning `nothing` would push that discovery into
the consumer.
"""
stan_operation(d::ModelDescriptor, name::Symbol) = begin
    for op in d.operations
        op.name === name && return op
    end
    hint = name === :fit && _has_cv_mark(d.model) ?
        " `maybecv` marks a program for prediction or scoring given an earlier fit, never for fitting — omit a response to fit without conditioning on it." :
        ""
    error(
        "Model `", d.name, "` (", d.id, ") has no `", name, "` operation. It offers: ",
        join(("`" * string(op.name) * "`" for op in d.operations), ", "),
        ". Operations are DERIVED from the declaration — see `stan_descriptor` for ",
        "the rule that gates each one.", hint
    )
end

"""
    stan_execute(d::ModelDescriptor, name::Symbol; kwargs...)

Run operation `name` of descriptor `d`. Errors loudly if `d` does not offer it
(see [`stan_operation`](@ref StanBlocks.stan_operation)).

# Per-operation contract

- `:transpile` → `String`. Takes no keyword arguments.
- `:instantiate`, `:fit` → the `StanBlocks.StanTarget` that
  [`stan_instantiate`](@ref StanBlocks.stan_instantiate) returns, implementing
  the `LogDensityProblems` interface. Data keyword arguments re-bind inputs
  before compiling (`stan_execute(d, :fit; y=newy)`); reserved
  `instantiate` keywords (`path`,
  `nan_on_error`, `make_args`, `warn`) are forwarded to it. Refuses, naming
  them, if any required input is still unbound.
- `:predict`, `:pointwise_loglik` → a `NamedTuple` mapping each of the
  operation's `outputs` to its drawn values. Required keyword arguments:
  - `draws` — one unconstrained parameter vector (`Vector{Float64}`), or a
    `Matrix` whose COLUMNS are such vectors, or a vector of them.
  - `seed` — an `Int` seeds the one BridgeStan generator that draws the generated
    quantities of all draws in turn; a vector of them, one per draw, gives each draw a
    generator of its own, so that its values do not depend on the other draws.
  Optional: `problem` — the target from a previous `:fit` / `:instantiate`,
  to skip recompilation. Any other keyword argument is forwarded to the
  compilation step exactly as for `:fit`.
  For one parameter vector each entry is a `Vector{Float64}` (length 1 for a scalar
  output); for a matrix or a vector of vectors, a `Matrix` with one column per draw,
  also when there is only one. [`stan_constrain_draws`](@ref
  StanBlocks.stan_constrain_draws) returns every value of the program instead.
"""
stan_execute(d::ModelDescriptor, name::Symbol; kwargs...) =
    stan_operation(d, name).run(d; kwargs...)

_run_transpile(d::ModelDescriptor; kwargs...) = begin
    isempty(kwargs) || error(
        "`stan_execute(d, :transpile)` takes no keyword arguments (got ",
        join(keys(kwargs), ", "), "). Re-bind data on the model, or use ",
        "`:instantiate` / `:fit`, which accept data keywords."
    )
    stan_code(d.model)
end

# `instantiate`'s own keywords vs. data re-binding: everything not reserved is a
# data keyword, matching `(::StanModel)(; kwargs...)`.
_is_instantiate_kwarg(k::Symbol) = k in (:path, :nan_on_error, :make_args, :warn)

_run_instantiate(d::ModelDescriptor; kwargs...) = begin
    data = (; [k => v for (k, v) in pairs(kwargs) if !_is_instantiate_kwarg(k)]...)
    opts = (; [k => v for (k, v) in pairs(kwargs) if _is_instantiate_kwarg(k)]...)
    instantiate(isempty(data) ? d.model : d.model(; data...); opts...)
end

# `:predict` and `:pointwise_loglik` differ only in WHICH generated quantities
# they select, so they share one executor parameterised by the generative role.
_run_generated(role::Symbol) = (d::ModelDescriptor; draws=nothing, seed=nothing,
        problem=nothing, kwargs...) -> begin
    draws === nothing && error(
        "`stan_execute(d, :", role === :draw ? "predict" : "pointwise_loglik",
        "; draws=…, seed=…)` requires `draws`: one unconstrained parameter vector, ",
        "a matrix whose COLUMNS are such vectors, or a vector of them. Get them from ",
        "a sampler run against the target that `:fit` returns."
    )
    seed === nothing && error(
        "`stan_execute(d, :", role === :draw ? "predict" : "pointwise_loglik",
        "; draws=…, seed=…)` requires `seed`, an `Int` or one per draw — generated quantities are RNG ",
        "draws, and an unseeded draw would not be reproducible."
    )
    prob = problem === nothing ? _run_instantiate(d; kwargs...) : problem
    wanted = role === :draw ? (_outputs_with(d, :draw)..., _outputs_with(d, :completed)...) :
        _outputs_with(d, role)
    drawn = _draw_generated(prob, wanted, _draw_columns(draws), seed)
    draws isa AbstractVector{<:Real} ? map(Base.vec, drawn) : drawn
end

_draw_columns(x::AbstractVector{<:Real}) = [collect(Float64, x)]
_draw_columns(x::AbstractMatrix{<:Real}) = [collect(Float64, view(x, :, j)) for j in axes(x, 2)]
_draw_columns(x::AbstractVector{<:AbstractVector{<:Real}}) = [collect(Float64, v) for v in x]
_draw_columns(x) = error(
    "`draws` must be a Vector{<:Real} (one unconstrained draw), a Matrix whose ",
    "columns are draws, or a vector of such vectors — got ", typeof(x), "."
)

# BridgeStan flattens a container into `name.1`, `name.2`, …; group by the stem
# so the descriptor's names address whole quantities.
_bridgestan_stem(s::AbstractString) = Symbol(first(split(s, '.')))

# `f(j, values)` for each draw: all its constrained values, transformed parameters and
# generated quantities included, in a buffer the next draw overwrites.
_each_constrained(f, sm, columns, seed) = begin
    generator = _draw_generator(sm, seed, length(columns))
    values = Vector{Float64}(undef, BridgeStan.param_num(sm; include_tp=true, include_gq=true))
    for (j, θ) in enumerate(columns)
        f(j, BridgeStan.param_constrain!(sm, θ, values; include_tp=true, include_gq=true, rng=generator(j)))
    end
end
_draw_generator(sm, seed::Integer, n) = (rng = BridgeStan.StanRNG(sm, seed); _ -> rng)
_draw_generator(sm, seeds::AbstractVector{<:Integer}, n) = begin
    length(seeds) == n || throw(DimensionMismatch(
        "`seed` holds $(length(seeds)) seeds for $n draws; pass one seed, or one per draw."))
    j -> BridgeStan.StanRNG(sm, seeds[Base.firstindex(seeds) + j - 1])
end

"""
    stan_constrain_draws(target, draws; seed) -> (; names, values)

Every value of the program at the given unconstrained draws: parameters, transformed
parameters and generated quantities. `names` are BridgeStan's `param_names`, and
`values` is a `Matrix{Float64}` with one row per draw and one column per name.

`target` is what [`stan_instantiate`](@ref StanBlocks.stan_instantiate) or the `:fit`
operation returns, or its `BridgeStan.StanModel`. `draws` and `seed` are as for the
`:predict` operation of [`stan_execute`](@ref StanBlocks.stan_execute): a matrix with one
column per draw, one vector, or a vector of them, and one seed for all draws or one for
each. For several chains with a seed each, call it once per chain.
"""
function stan_constrain_draws end
stan_constrain_draws(target::StanTarget, draws; seed) = stan_constrain_draws(target.model, draws; seed)
stan_constrain_draws(sm::BridgeStan.StanModel, draws; seed) = begin
    columns = _draw_columns(draws)
    names = BridgeStan.param_names(sm; include_tp=true, include_gq=true)
    values = Matrix{Float64}(undef, length(columns), length(names))
    _each_constrained((j, drawn) -> values[j, :] = drawn, sm, columns, seed)
    (; names, values)
end

_draw_generated(prob, wanted, columns, seed) = begin
    sm = prob.model
    names = BridgeStan.param_names(sm; include_tp=true, include_gq=true)
    idx = OrderedDict{Symbol,Vector{Int}}()
    for (i, nm) in enumerate(names)
        push!(get!(() -> Int[], idx, _bridgestan_stem(nm)), i)
    end
    for w in wanted
        haskey(idx, _stan_identifier(w)) || error(
            "Generated quantity `", w, "` is declared by the model descriptor but ",
            "absent from the compiled model's `param_names` (which has: ",
            join(sort!(collect(string.(keys(idx)))), ", "),
            "). The descriptor and the compiled artifact are out of sync — ",
            "re-reflect the model that was actually compiled."
        )
    end
    rows = [idx[_stan_identifier(w)] for w in wanted]
    values = [Matrix{Float64}(undef, length(r), length(columns)) for r in rows]
    _each_constrained(sm, columns, seed) do j, drawn
        for (value, r) in zip(values, rows)
            value[:, j] = view(drawn, r)
        end
    end
    (; zip(wanted, values)...)
end

# --- display -----------------------------------------------------------------

Base.show(io::IO, d::ModelDescriptor) =
    print(io, "ModelDescriptor(", d.name, ", ", d.id, ")")
Base.show(io::IO, ::MIME"text/plain", d::ModelDescriptor) = begin
    print(io, "ModelDescriptor `", d.name, "` (", d.id, ")")
    isempty(d.docstring) || print(io, "\n  ", d.docstring)
    print(io, "\n  inputs:")
    for i in d.inputs
        print(io, "\n    ", i.name, "::", i.type)
        isempty(i.size) || print(io, "[", join(i.size, ", "), "]")
        i.observed && print(io, "  observed")
        i.held_out && print(io, "  held-out")
        i.derived && print(io, "  derived")
        i.inlined && print(io, "  inlined")
    end
    print(io, "\n  outputs:")
    for o in d.outputs
        print(io, "\n    ", o.name, "::", o.type)
        isempty(o.size) || print(io, "[", join(o.size, ", "), "]")
        print(io, "  ", o.kind, "/", o.generative)
        o.source === nothing || print(io, " of ", o.source)
        o.segments === nothing || print(io, "  ", length(o.segments), " ragged group(s)")
        o.groups === nothing || print(io, " in ", length(o.groups), " outer group(s)")
    end
    print(io, "\n  operations: ", join((op.name for op in d.operations), ", "))
end
Base.show(io::IO, op::ModelOperation) = print(io, "ModelOperation(", op.name, ")")
