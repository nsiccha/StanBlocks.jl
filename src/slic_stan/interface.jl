# --- The interface: a traced program described for consumers outside Julia ---
#
# BridgeStan runs the emitted `.stan` file without Julia (its Python package,
# or nutpie on top of it); it is the runtime StanBlocks supports, CmdStan is not
# (user, decision `0i2b1wr`). Such a consumer needs the data as a Stan JSON data
# file and reads draws under the emitted names, so it otherwise re-implements
# StanBlocks' naming: the derived sizes of a container (`y_n`, a ragged input's
# `y_mem_n`/`y_ends_n`, a table's `df_nrow`), the tuple encoding of a ragged
# input, and the group layout of a ragged output. `stan_interface` publishes
# those facts as plain JSON data, projected from the descriptor (todo `0gr4e02`,
# user decision `0soyu1b`, prong `interface`); `stan_data_json` writes the exact
# data file a program receives. Nothing here traces or emits.
#
# Version 2 (todo `079r6ex`, design decision `13a06mp`) adds what a consumer
# serving other data than the exported binding needs: the runtime capability it
# reads current output shapes from (BridgeStan's output metadata of the model
# instance bound to that data), a portable identity of the program file, and
# output `fields` nested as deep as the descriptor's. Integer `dims` stay what
# they were: the shapes for the data bound at export.

const _INTERFACE_FORMAT = "stanblocks-interface/2"
# The capability every version-2 interface requires, as BridgeStan's dogfood
# line (`nsiccha/bridgestan`, 2.9.1) names it in `docs/output-metadata.rst`.
_interface_runtime_metadata() = OrderedDict{String,Any}(
    "provider" => "bridgestan",
    "format" => "bridgestan-output-metadata/1",
    "c_symbols" => ["bs_output_metadata", "bs_free_output_metadata"],
    "python_method" => "output_metadata",
    "since" => "2.9.1",
)
const _INTERFACE_BLOCKS = Dict(
    :parameter => "parameters",
    :transformed_parameter => "transformed_parameters",
    :generated_quantity => "generated_quantities",
)

"""
    stan_interface(model) -> OrderedDict{String,Any}

Describe a traced program for a consumer that runs its Stan code outside Julia,
through BridgeStan (from Python, for example, with nutpie for sampling). `model`
is a `SlicModel`, a `StanModel` or a [`ModelDescriptor`](@ref StanBlocks.ModelDescriptor).
The result holds only strings, numbers, booleans, `nothing`, vectors and
dictionaries, so `JSON.json(stan_interface(m))` is the interface file; it is
regenerated with the program and pinned to it by `program_id`. CmdStan is not a
supported runtime; see "Running a program outside Julia" in the authoring guide.

Top level:

- `"format"` — `"stanblocks-interface/2"`.
- `"program_id"` — the descriptor `id`, a hash of the emitted Stan source. It
  identifies the program, not the data bound to it, and is computed by Julia's
  `hash`, so compare it only with another descriptor's `id`.
- `"source_sha256"` — the SHA-256 of the program file, `stan_code(model)` as
  UTF-8 bytes, in lowercase hex. A consumer outside Julia compares it with the
  file it compiles before it trusts this interface for that program.
- `"runtime_metadata"` — the capability a consumer reads each output's current
  shape from (below).
- `"name"` — the model name.
- `"data"` — one entry per data-block variable, in data-block order (below).
- `"parameters"` — the parameter variables in the order BridgeStan's
  `param_unc_names` / `param_names` list their coordinates.
- `"unconstrained"` — the program's unconstrained coordinate names for the
  data bound at export, as BridgeStan's `param_unc_names` lists them:
  [`stan_unc_names`](@ref StanBlocks.stan_unc_names).
- `"outputs"` — one entry per parameter, transformed parameter and generated
  quantity (below).

Everything resolved against data (`"dims"`, `"segments"`, `"groups"`,
`"unconstrained"`, `"constraints"` values) describes the data bound when the
interface was made: a snapshot, not the shape of a later request. A consumer
that runs the program on other data reads current output shapes from
`"runtime_metadata"`:

- `"provider"` — `"bridgestan"`: the model instance BridgeStan built for that
  data, queried once per instance.
- `"format"` — `"bridgestan-output-metadata/1"`, the envelope that query returns.
- `"c_symbols"` — `["bs_output_metadata", "bs_free_output_metadata"]`, the C
  functions that query and release it; `"python_method"` — `"output_metadata"`,
  the method of BridgeStan's Python `StanModel`. In Julia,
  `BridgeStan.output_metadata(sm)` (BridgeStan.jl 2.9.2) reads it.
- `"since"` — `"2.9.1"`, the BridgeStan release (its dogfood line,
  `nsiccha/bridgestan`) that added it. A library built from older sources lacks
  both symbols; a consumer checks the symbols (or method) and the envelope's
  format, not the version, and refuses when either is missing: it never falls
  back to `"dims"`.

The metadata lists the same outputs as `"outputs"`, in the same order, with the
same `"name"` and `"block"`. An output's metadata type has `length(dims)` axes
before a tuple or scalar: each `array` node contributes its `length`, a
`vector` its `length`, a `matrix` its `rows` and `cols` (a constrained square
matrix included). Those integers are the output's current `dims`. Where that
walk reaches a `tuple`, its `element_types` are the entries of `"fields"` in
order (`"key"` is the 1-based position), each matched the same way, so
`"fields"` names what the metadata only numbers. Stan has no tuple of one
component: an output with one entry in `"fields"` is declared as that component,
so after the output's own `dims` its metadata type continues with the
component's.

A `"data"` entry:

- `"slic_name"` — the original SLIC binding; `"name"` is its emitted Stan
  spelling. Use `slic_name` to collect caller data and `name` as the JSON key.
- `"name"`, `"type"` (the descriptor's center type: `"real"`, `"int"`,
  `"vector"`, `"matrix"`, `"RaggedVector"`, `"ntup"`, …; `"bool"` is an array of
  Booleans, which the JSON has as 0 and 1) and `"size"` (each declared size as Stan
  source text).
- `"supplied"` — `true` for a value the caller provides, `false` for one
  computed from another; `"computed"` then names the rule
  `{"rule": "size", "of": <input>, "component": [<field names>], "axis": <k>}`:
  the size along axis `k` (1-based) of that input, or of its named component.
- `"encoding"` — how the caller's value becomes JSON:
  - `"value"` — as is; a matrix is a list of rows.
  - `"ragged"` — a list of groups. The JSON is a Stan tuple: key `"1"` the
    groups' values concatenated in order, key `"2"` their inclusive 1-based
    ends. `"ragged"` names the element type (`"real"` or `"int"`) and the
    component keys.
  - `"tuple"` — a record. The JSON is an object keyed by component position,
    `"1"`, `"2"`, …; `"fields"` lists the components in that order.
  - `"field"` — a record with one component. Stan has no tuple of one, so the
    JSON is that component's own, encoded as the one entry of `"fields"` says.
- `"fields"` — the components of a tuple-typed input (`[]` otherwise), each
  with `"key"`, `"name"`, `"type"`, `"size"`, `"encoding"` and its own
  `"fields"`.
- `"observed"`, `"held_out"` and `"constraints"` (each declared bound's value).

An `"outputs"` entry: `"name"` (the Stan name; a container's coordinates are
`name.i.j…`, first index fastest), `"block"`, `"type"`, `"size"` (Stan text,
descriptive: never evaluate it), `"dims"` (resolved for the data bound at
export), `"generative"` and `"source"` as for
[`ModelOutput`](@ref StanBlocks.ModelOutput), `"segments"` (a ragged output's
inclusive group ends for the bound data, else `nothing`), and
`"segments_rule"` — where those ends come from, so a consumer can rebuild them
for other data:

- `{"rule": "groups_of", "of": <input>}` — the ends of a ragged data input.
- `{"rule": "lengths", "of": <input>}` — group `g` has `<input>[g]` values, so
  the ends are their cumulative sums.
- `{"rule": "expression", "cell_size": <Stan text>, "index": <name>}` — group
  `index` has `cell_size` values.
- `nothing` for a dense output.

A two-level ragged output (`ModelOutput.groups`) also has `"groups"`: the
inclusive end of each outer group, counted in the groups `"segments"` ends,
for the bound data (`nothing` for every other output). No rule for rebuilding
`"segments"` or `"groups"` from other data is published for a two-level output
yet; both read `nothing` in `"segments_rule"` there.

A tuple-typed output, or an array of tuples, lists the tuple's components in
`"fields"` (`[]` for any other output), in tuple order, each with `"key"` (its
position), `"name"` (its label: a record's field name, or the position of a
positional tuple), `"type"`, `"size"`, `"dims"` and its own `"fields"`, nested
as deep as the tuple. Each output's `"slic_name"` is its logical descriptor
name. `"name"`, `"source"` and names in computed rules use emitted Stan
spellings.

The JSON a program receives is [`stan_data_json`](@ref
StanBlocks.stan_data_json); a consumer that encodes its own values from this
interface produces the same file.
"""
function stan_interface end
stan_interface(x::Union{SlicModel,StanModel}; kwargs...) = stan_interface(stan_descriptor(x; kwargs...))
stan_interface(d::ModelDescriptor) = begin
    inputs = [i for i in d.inputs if !i.inlined]
    rules = _interface_size_rules(inputs)
    ragged = Set{Symbol}(i.name for i in inputs if i.type === :RaggedVector)
    ints = Set{Symbol}(i.name for i in inputs if i.type === :int && length(i.size) == 1)
    OrderedDict{String,Any}(
        "format" => _INTERFACE_FORMAT,
        "program_id" => d.id,
        "source_sha256" => bytes2hex(SHA.sha256(stan_code(d.model))),
        "runtime_metadata" => _interface_runtime_metadata(),
        "name" => string(d.name),
        "data" => Any[_interface_input(i, rules) for i in inputs],
        "parameters" => String[string(o.stan_name) for o in d.outputs if o.kind === :parameter],
        "unconstrained" => stan_unc_names(d),
        "outputs" => Any[_interface_output(d, o, ragged, ints) for o in d.outputs],
    )
end

"""
    stan_unc_names(model; order=:bridgestan) -> Vector{String}

The names of the program's unconstrained coordinates for the bound data, in the
spelling of BridgeStan's `param_unc_names`, without compiling the program. With
`order=:bridgestan` they come in the order BridgeStan lists them; with
`order=:values` the `i`-th name labels the `i`-th entry of an unconstrained
vector. `model` is a `SlicModel`, a `StanModel` or a
[`ModelDescriptor`](@ref StanBlocks.ModelDescriptor). An RK or other Julia-side
consumer of a fit's unconstrained draws can name them before, or without, a
BridgeStan build of the same program.

Each parameter, in declaration order, contributes the coordinates of its
unconstrained representation: a plain or bounded container (any `lower`,
`upper`, `offset` or `multiplier`) its own shape, `ordered[K]` and
`positive_ordered[K]` `K`, `simplex[K]` `K - 1`, `cholesky_factor_corr[K]` and
`corr_matrix[K]` `K(K - 1)/2`, `cholesky_factor_cov[K]` and `cov_matrix[K]`
`K(K + 1)/2`, `row_stochastic_matrix[N, M]` an `N × (M - 1)` matrix and
`column_stochastic_matrix[N, M]` an `(N - 1) × M` one; an array of any of them
(`x::simplex[J, K]`, Stan `array[J] simplex[K] x`) puts its array axes first.
A scalar is named `name`; a container coordinate `name.i.j…` over those axes,
first index fastest, as for the constrained names (`ModelOutput.dims`). So
`array[2] simplex[3] s` lists `s.1.1, s.2.1, s.1.2, s.2.2`, and
`cholesky_factor_corr[3] L` lists `L.1, L.2, L.3`.

Those are BridgeStan's names, not a layout. Stan's unconstrained vector stores
a parameter with an array axis and at least one more axis (`array[N, K] real`,
`array[N] vector[K]`, `array[N] simplex[K]`) one array element after another,
last array index fastest, each element's own coordinates together, while its
names run first index fastest. There the `i`-th name does not label the `i`-th
entry: use `order=:values` to label draws or gradients, which lists that `s` as
`s.1.1, s.1.2, s.2.1, s.2.2`. A scalar, a vector, a matrix (stored first
index fastest) and a one-axis array of scalars agree. A program without
parameters has no names (BridgeStan lists `[""]`).

The sizes are `ModelOutput.dims`, so a rebound model reports its rebound
names, and nothing is compiled unless a size needs the descriptor's native
projection (a size computed by a Stan-only definition; see
[`stan_descriptor`](@ref StanBlocks.stan_descriptor)). A parameter whose
declared type has no unconstrained rule here throws, naming it.
"""
function stan_unc_names end
stan_unc_names(x::Union{SlicModel,StanModel}; order::Symbol=:bridgestan, kwargs...) =
    stan_unc_names(stan_descriptor(x; kwargs...); order)
stan_unc_names(d::ModelDescriptor; order::Symbol=:bridgestan) = begin
    order in (:bridgestan, :values) || throw(ArgumentError(
        "stan_unc_names: `order` is `:bridgestan` or `:values`, got `$(repr(order))`."))
    names = String[]
    for o in d.outputs
        o.kind === :parameter || continue
        array, element = _unc_shape(Val(o.type), o)
        _unc_names!(names, string(o.stan_name), array, element, Val(order))
    end
    names
end

# A parameter's array axes and the shape of each element's unconstrained
# representation, from its center type and value shape `dims` (a square
# constrained matrix fills two axes with its one size; `ModelOutput.dims`).
# Stan's own sizes are stanc's `unconstrained` sized types.
_unc_shape(::Val{:real}, o) = (o.dims, ())
_unc_shape(::Union{Val{:vector},Val{:row_vector},Val{:ordered},Val{:positive_ordered}}, o) =
    _unc_split(o, 1, K -> (K,))
_unc_shape(::Val{:simplex}, o) = _unc_split(o, 1, K -> (K - 1,))
_unc_shape(::Val{:matrix}, o) = _unc_split(o, 2, (N, M) -> (N, M))
_unc_shape(::Val{:row_stochastic_matrix}, o) = _unc_split(o, 2, (N, M) -> (N, M - 1))
_unc_shape(::Val{:column_stochastic_matrix}, o) = _unc_split(o, 2, (N, M) -> (N - 1, M))
_unc_shape(::Union{Val{:cholesky_factor_corr},Val{:corr_matrix}}, o) =
    _unc_split(o, 2, (K, _) -> (K * (K - 1) ÷ 2,))
_unc_shape(::Union{Val{:cholesky_factor_cov},Val{:cov_matrix}}, o) =
    _unc_split(o, 2, (K, _) -> (K * (K + 1) ÷ 2,))
_unc_shape(::Val{T}, o) where {T} = error(
    "stan_unc_names: parameter `", o.name, "` has type `", T,
    "`, which has no unconstrained-coordinate rule.")
_unc_split(o, n, f) = begin
    length(o.dims) >= n || error(
        "stan_unc_names: parameter `", o.name, "` of type `", o.type, "` has ",
        length(o.dims), " axes, fewer than its element's ", n, ".")
    o.dims[1:end-n], max.(0, f(o.dims[end-n+1:end]...))
end

# Stan's spelling: a scalar is its name, a coordinate `name.i.j…`. BridgeStan
# lists them first index fastest (Julia's `CartesianIndices` order); the values
# hold one array element after another, last array index fastest.
_unc_names!(names, name, array, element, ::Val{:bridgestan}) =
    append!(names, (join((name, Tuple(I)...), '.') for I in CartesianIndices((array..., element...))))
_unc_names!(names, name, array, element, ::Val{:values}) =
    append!(names, (join((name, Base.reverse(Tuple(I))..., Tuple(J)...), '.')
        for I in CartesianIndices(Base.reverse(array)) for J in CartesianIndices(element)))

"""
    stan_data_json(model) -> String
    stan_data_json(data::AbstractDict; prepared::Bool) -> String

The data `model` binds, as the Stan JSON data file its program reads — the same
bytes `instantiate` hands BridgeStan. Matrices
are written as lists of rows and Stan tuples (a ragged input, a table) as
objects keyed by component position. `model` is a
`SlicModel`, a `StanModel` or a [`ModelDescriptor`](@ref StanBlocks.ModelDescriptor);
write it with `write(path, stan_data_json(model))` and pass the path to
BridgeStan's `StanModel`. A non-finite real is written as the bare token
`Infinity`, `-Infinity` or `NaN`, which Stan's JSON reader takes (and Python's
`json` writes); strict JSON has no such numbers, so read the file back in Julia
with `JSON.parse(text; allownan=true)`.
[`stan_interface`](@ref StanBlocks.stan_interface) describes how each entry is
encoded.

The second form writes data a caller holds as a dictionary, under the names of the
Stan program. `prepared=false` is for values as Julia holds them, as
`StanBlocks.stan_data(model)` returns them, possibly with some replaced.
`prepared=true` is for the result of `StanBlocks.prepare_for_stan`, which has its
matrices turned to Stan's order already. The keyword has no default: preparing data
twice turns every matrix back, and nothing reports it for a square one.
"""
function stan_data_json end
stan_data_json(x::Union{SlicModel,StanModel}) = bridgestan_data(stan_data(x))
stan_data_json(d::ModelDescriptor) = stan_data_json(d.model)
stan_data_json(data::AbstractDict; prepared::Bool) = prepared ? _stan_json(data) : bridgestan_data(data)

# A size or bound as the Stan source the program spells it with. A name or a
# literal is its own spelling (the Stan printer shows a bare `Symbol` quoted).
_interface_text(x) = sprint(io -> show(StanIO(io), x))
_interface_text(x::Symbol) = string(_stan_reference(x))
_interface_text(x::Integer) = string(x)

# Every derived input is a declared size of a supplied one (`ModelInput.derived`):
# record, for each such size, which input and component declares it and along
# which axis. The first declaration wins when several share one (a table's
# columns all read `df_nrow`).
_interface_size_rules(inputs) = begin
    rules = Dict{Symbol,Any}()
    for i in inputs
        i.derived || _interface_size_rules!(rules, i.name, String[], i.size, i.fields)
    end
    for i in inputs
        i.derived && !haskey(rules, i.name) && error(
            "stan_interface: `", i.name, "` is a derived input, but no supplied input ",
            "declares it as a size.")
    end
    rules
end
_interface_size_rules!(rules, of::Symbol, path, size, fields) = begin
    for (axis, s) in enumerate(size)
        (s isa Symbol && !haskey(rules, s)) || continue
        rules[s] = OrderedDict{String,Any}(
            "rule" => "size", "of" => string(_stan_identifier(of)), "component" => copy(path), "axis" => axis)
    end
    for (key, f) in pairs(fields)
        _interface_size_rules!(rules, of, [path; string(key)], f.size, f.fields)
    end
end

_interface_encoding(type::Symbol, fields) =
    type === :RaggedVector ? "ragged" : isempty(fields) ? "value" :
    length(fields) == 1 ? "field" : "tuple"

# The components of a tuple-typed entry, in Stan tuple order. A ragged component
# (a `NamedTuple` field holding groups) carries `"ragged"` like a ragged input.
_interface_fields(fields) = Any[
    _with_ragged!(OrderedDict{String,Any}(
        "key" => string(k), "name" => string(name), "type" => string(f.type),
        "size" => String[_interface_text(s) for s in f.size],
        "encoding" => _interface_encoding(f.type, f.fields),
        "fields" => _interface_fields(f.fields),
    ), f.type, f.fields)
    for (k, (name, f)) in enumerate(pairs(fields))
]
_with_ragged!(entry, type::Symbol, fields) =
    (type === :RaggedVector && (entry["ragged"] = _interface_ragged(fields)); entry)

# A ragged input's element type and component keys: its `mem` row is `vector`
# for real values, `int` for integers (`ModelInput.fields`).
_interface_ragged(fields) = OrderedDict{String,Any}(
    "element" => fields.mem.type in (:int, :bool) ? "int" : "real",
    "values" => string(findfirst(==(:mem), keys(fields))),
    "ends" => string(findfirst(==(:ends), keys(fields))),
)

_interface_input(i::ModelInput, rules) = _with_ragged!(OrderedDict{String,Any}(
        "name" => string(i.stan_name),
        "slic_name" => string(i.name),
        "type" => string(i.type),
        "size" => String[_interface_text(s) for s in i.size],
        "encoding" => _interface_encoding(i.type, i.fields),
        "supplied" => !i.derived,
        "computed" => i.derived ? rules[i.name] : nothing,
        "observed" => i.observed,
        "held_out" => i.held_out,
        "constraints" => OrderedDict{String,Any}(string(k) => v for (k, v) in pairs(i.constraint_values)),
        "fields" => _interface_fields(i.fields),
    ), i.type, i.fields)

_interface_output(d::ModelDescriptor, o::ModelOutput, ragged, ints) = OrderedDict{String,Any}(
    "name" => string(o.stan_name),
    "slic_name" => string(o.name),
    "block" => _INTERFACE_BLOCKS[o.kind],
    "type" => string(o.type),
    "size" => String[_interface_text(s) for s in o.size],
    "dims" => collect(Int, o.dims),
    "generative" => string(o.generative),
    "source" => o.source === nothing ? nothing : string(_stan_identifier(o.source)),
    "segments" => o.segments,
    "segments_rule" => _interface_segments_rule(d, o, ragged, ints),
    "groups" => o.groups,
    "fields" => _interface_output_fields(o.fields),
)

# A tuple output's components, as deep as `ModelOutput.fields` nests them.
_interface_output_fields(fields) = Any[
    OrderedDict{String,Any}(
        "key" => string(k), "name" => string(name), "type" => string(f.type),
        "size" => String[_interface_text(s) for s in f.size], "dims" => collect(Int, f.dims),
        "fields" => _interface_output_fields(f.fields),
    )
    for (k, (name, f)) in enumerate(pairs(fields))
]

# Where a ragged output's group ends come from. An observation's twin has the
# observed input's groups. A ragged plate value records, on its flat-memory
# declaration, the length of each cell as a data expression over the plate
# index (`ragged_plate_layout`); two shapes of it name an input directly.
_interface_segments_rule(d, o, ragged, ints) = begin
    o.segments === nothing && return nothing
    o.source !== nothing && o.source in ragged && return _groups_of(o.source)
    x = get(vars(d.model), o.name, nothing)
    layout = x === nothing ? nothing : get(info(type(x)), :ragged_plate_layout, nothing)
    layout === nothing && return nothing
    rule = _cell_size_rule(layout.cell_size, layout.index, ragged, ints)
    rule !== nothing && return rule
    OrderedDict{String,Any}(
        "rule" => "expression", "cell_size" => _interface_text(layout.cell_size),
        "index" => string(_stan_identifier(layout.index)))
end
_groups_of(name) = OrderedDict{String,Any}("rule" => "groups_of", "of" => string(_stan_identifier(name)))
_lengths_of(name) = OrderedDict{String,Any}("rule" => "lengths", "of" => string(_stan_identifier(name)))

# `1 + (ragged_end(y, i) - ragged_start(y, i))`, the length of group `i` of the
# ragged input `y` (spelled `y.2` when a do-form positional slices it), and
# `K[i]` for an integer array input `K`. Any other cell size has no rule here.
_cell_size_rule(x, index, ragged, ints) = nothing
_cell_size_rule(x::StanExpr, index, ragged, ints) = _cell_size_rule(expr(x), index, ragged, ints)
_cell_size_rule(x::CanonicalExpr{typeof(+)}, index, ragged, ints) = begin
    (length(x.args) == 2 && _literal_one(x.args[1])) || return nothing
    diff = expr(x.args[2])
    (diff isa CanonicalExpr{typeof(-)} && length(diff.args) == 2) || return nothing
    stop, start = expr(diff.args[1]), expr(diff.args[2])
    (stop isa CanonicalExpr{typeof(builtin.ragged_end)} &&
        start isa CanonicalExpr{typeof(builtin.ragged_start)}) || return nothing
    a, b = _ragged_group_ref(stop, index), _ragged_group_ref(start, index)
    (a !== nothing && a === b && a in ragged) ? _groups_of(a) : nothing
end
_cell_size_rule(x::CanonicalExpr{typeof(getindex)}, index, ragged, ints) = begin
    length(x.args) == 2 || return nothing
    base, at = expr(x.args[1]), expr(x.args[2])
    (base isa Symbol && base in ints && at === index) ? _lengths_of(base) : nothing
end
_literal_one(x) = expr(x) == 1

# The ragged input a `ragged_end(…, index)` / `ragged_start(…, index)` call reads.
_ragged_group_ref(call, index) = begin
    (length(call.args) == 2 && expr(call.args[2]) === index) || return nothing
    _ragged_input_name(expr(call.args[1]))
end
_ragged_input_name(x) = nothing
_ragged_input_name(x::Symbol) = x
_ragged_input_name(x::CanonicalExpr{typeof(getfield)}) =
    (length(x.args) == 2 && expr(x.args[2]) == 2) ? _ragged_input_name(expr(x.args[1])) : nothing
