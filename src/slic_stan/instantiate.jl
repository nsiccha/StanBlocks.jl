"""
    stan_code(model) -> String

Return the generated Stan source for `model` (a `SlicModel` or `StanModel`) as a
plain `String`. This is the intentional source-inspection API: ordinary
terminal, Markdown, and HTML display shows a semantic model summary and never
calls this function automatically.

For a `SlicModel`, tracing runs first via [`stan_model`](@ref
StanBlocks.stan_model); for an already-traced `StanModel`, only the
rendering pass runs. Output covers the full Stan program — `data`,
`transformed_data`, `parameters`, `transformed_parameters`, `model`, and
`generated_quantities` blocks — with automatic block placement applied.

Pair with `transpiles` for boolean smoke
tests and [`stan_instantiate`](@ref StanBlocks.stan_instantiate) to
compile the generated code via BridgeStan.
"""
function stan_code end

stan_code(x::StanModel) = _with_slic_read() do
    _stan_code(x)
end
_stan_code(x::StanModel) = begin
    try
        buf = IOBuffer()
        show(StanIO(buf), x)
        String(take!(buf))
    catch e
        _is_stanblocks_error(e) && rethrow()
        bt = catch_backtrace()
        lnn = get(meta(x), :_source_lnn, nothing)
        structured = _diagnostic_from_error(:slic_lowering_error, e, lnn)
        throw(StanBlocksError(:transpile, "model", (e, bt, Any[], structured)))
    end
end
stan_code(x::SlicModel) = stan_code(stan_model(x))
prepare_for_stan(x::AbstractDict) = Dict(key => prepare_for_stan(value) for (key, value) in x)
prepare_for_stan(x::Number) = x
prepare_for_stan(x::Bool) = Int(x)
# Bool data has Stan's integer type, but Stan's JSON reader rejects Boolean
# tokens. Normalize every numeric array whose element type can contain Bool,
# including abstract Real/Integer arrays; concrete non-Bool arrays stay shared.
_stan_numeric_data(x::AbstractArray{T}) where {T<:Number} =
    Bool <: T ? map(prepare_for_stan, x) : x
prepare_for_stan(x::AbstractVector{<:Number}) = _stan_numeric_data(x)
prepare_for_stan(x::AbstractVector{T}) where {T >: Missing} = error(
    "prepare_for_stan: data vector has eltype $(eltype(x)) (contains Missing). " *
    "Partly-missing vectors are split by the SLIC tracer at tracing time; by the " *
    "time prepare_for_stan runs, the data block should contain only the observed " *
    "sub-vector (*_obs). If you see this error, the vector was not auto-detected — " *
    "check that it was passed as a keyword argument to the SlicModel."
)
prepare_for_stan(x::AbstractMatrix{<:Number}) = _stan_numeric_data(x)'
# Stan's JSON nests an array by its first index (`A[i][j][k]`), while JSON.jl
# writes a Julia array's LAST dimension outermost; reversing the dimensions puts
# `A[i, j, k]` at `A[i][j][k]`. The matrix transpose above is the rank-2 case.
prepare_for_stan(x::AbstractArray{<:Number}) = permutedims(_stan_numeric_data(x), ndims(x):-1:1)
prepare_for_stan(x::NamedTuple) = prepare_for_stan(values(x))
prepare_for_stan(x::Tuple) = prepare_for_stan(Dict(enumerate(x)))
# One component is declared as itself, not as a tuple (`_tuple_storage_type`).
prepare_for_stan(x::Tuple{Any}) = prepare_for_stan(only(x))
# A real datum may be non-finite: an observation-shaped censoring bound holds
# `-Inf`/`Inf` for a row with no bound on that side, and Stan reads `NaN` data.
# Strict JSON has no such numbers, so JSON.jl refuses them unless `allownan`;
# Stan's reader (RapidJSON with `kParseNanAndInfFlag`, `stan/io/json`) takes
# the bare tokens `Infinity`, `-Infinity` and `NaN`, as Python's `json` writes
# them. Naming the tokens keeps the file fixed if JSON.jl's defaults change
# (snag `stan-json-infini-725445b0`).
bridgestan_data(x::AbstractDict) = _stan_json(prepare_for_stan(x))
_stan_json(prepared) = JSON.json(prepared; allownan=true, inf="Infinity", ninf="-Infinity", nan="NaN")

# Stan's samplers reject a proposal exactly when evaluating its density raises a
# `std::domain_error` (`stan/mcmc/hmc/hamiltonians/base_hamiltonian.hpp`): a
# failed argument check, such as a positive parameter's `exp(u)` overflowing to
# `Inf` before `gamma_lpdf` or a likelihood's location check sees it, or
# `reject()`. Every other exception ends the run. BridgeStan.jl from BridgeStan's
# dogfood line raises that class as its own exception type (snag
# `bridgestan-repor-a8186a3d`); a BridgeStan.jl without it reports every failure
# alike, and then no failure counts as a rejection.
const _STAN_REJECTION = isdefined(BridgeStan, :StanDomainError) ?
    getfield(BridgeStan, :StanDomainError) : Union{}

"""
    StanBlocks.StanTarget(model::BridgeStan.StanModel; nan_on_error=true)

The log-density target `instantiate` returns: a compiled Stan program with its
data, implementing the `LogDensityProblems` interface on the unconstrained
scale (`propto=true`, `jacobian=true`). `target.model` is the
`BridgeStan.StanModel`. For Stan text compiled with `stan_library`, construct
it as `StanBlocks.StanTarget(BridgeStan.StanModel(library, stan_json))`.

An evaluation that Stan rejects, as its own samplers do, answers `-Inf` with a
`NaN`-filled gradient (and Hessian): a `std::domain_error`, raised by a failed
argument check or by `reject()`. Any other failure answers `NaN` when the target
was built with `nan_on_error=true` and is thrown otherwise. Telling a rejection
apart needs BridgeStan.jl from BridgeStan's dogfood line; with another
BridgeStan.jl every failure is treated as a non-rejection. The first rejection a
target meets is logged at info level with Stan's message, later ones at debug
level (`JULIA_DEBUG=StanBlocks`); calling BridgeStan on `target.model` raises it.
"""
struct StanTarget{nan_on_error,M<:BridgeStan.StanModel,P<:StanLogDensityProblems.StanProblem}
    model::M
    problem::P
    rejection_reported::Threads.Atomic{Bool}
    function StanTarget(model::M; nan_on_error::Bool=true) where {M<:BridgeStan.StanModel}
        problem = StanLogDensityProblems.StanProblem(model; nan_on_error=false)
        new{nan_on_error,M,typeof(problem)}(model, problem, Threads.Atomic{Bool}(false))
    end
end

Base.show(io::IO, ::MIME"text/plain", target::StanTarget) =
    print(io, "StanTarget: ", BridgeStan.name(target.model))
LogDensityProblems.capabilities(::Type{<:StanTarget}) = LogDensityProblems.LogDensityOrder{2}()
LogDensityProblems.dimension(target::StanTarget) = LogDensityProblems.dimension(target.problem)

_stan_rejected(err) = err isa _STAN_REJECTION
# One info line per target keeps a long run's log bounded and still names the
# reason, which is all that is visible when a defect rejects every point.
_rejected_answer(target::StanTarget, err, answer) = begin
    if Threads.atomic_xchg!(target.rejection_reported, true)
        @debug "Stan rejected an evaluation point; the target answers -Inf" reason = sprint(showerror, err)
    else
        @info string("Stan rejected an evaluation point of ", BridgeStan.name(target.model),
            ", so the target answers -Inf there, as Stan's samplers do. Later rejections ",
            "are logged at debug level.") reason = sprint(showerror, err)
    end
    answer
end

function LogDensityProblems.logdensity(target::StanTarget{nan_on_error}, x) where {nan_on_error}
    try
        LogDensityProblems.logdensity(target.problem, x)
    catch err
        _stan_rejected(err) && return _rejected_answer(target, err, -Inf)
        nan_on_error || rethrow()
        NaN
    end
end

function LogDensityProblems.logdensity_and_gradient(target::StanTarget{nan_on_error}, x) where {nan_on_error}
    try
        LogDensityProblems.logdensity_and_gradient(target.problem, x)
    catch err
        n = LogDensityProblems.dimension(target)
        _stan_rejected(err) && return _rejected_answer(target, err, (-Inf, fill(NaN, n)))
        nan_on_error || rethrow()
        (NaN, fill(NaN, n))
    end
end

function LogDensityProblems.logdensity_gradient_and_hessian(target::StanTarget{nan_on_error}, x) where {nan_on_error}
    try
        LogDensityProblems.logdensity_gradient_and_hessian(target.problem, x)
    catch err
        n = LogDensityProblems.dimension(target)
        _stan_rejected(err) && return _rejected_answer(target, err, (-Inf, fill(NaN, n), fill(NaN, n, n)))
        nan_on_error || rethrow()
        (NaN, fill(NaN, n), fill(NaN, n, n))
    end
end

"""
    instantiate(model; nan_on_error=true, make_args=["STAN_THREADS=true"], warn=false, path=…) -> StanTarget
    stan_instantiate(model; ...) -> StanTarget

Compile `model` (a `SlicModel` or `StanModel`) via BridgeStan and return its
log-density target, a `StanBlocks.StanTarget`. It implements the
`LogDensityProblems` interface — call `LogDensityProblems.dimension`,
`logdensity`, `logdensity_and_gradient` and
`logdensity_gradient_and_hessian` on it — and `target.model` is the
`BridgeStan.StanModel`.

Where Stan's own samplers reject a proposal, the target answers `-Inf` with a
`NaN`-filled gradient: an evaluation that raises a `std::domain_error`, from a
failed argument check or from `reject()`. One example is a positive parameter
whose unconstrained value is so large that `exp` overflows to `Inf`. Any other
failure (an index out of range, a size mismatch) follows `nan_on_error` below.
Telling a rejection apart needs BridgeStan.jl from BridgeStan's dogfood line
(`nsiccha/bridgestan`, branch `dogfood`); with another BridgeStan.jl every
failure follows `nan_on_error`. The first rejection a target meets is logged
at info level with Stan's message, later ones at debug level. Values and
gradients at points Stan evaluates are BridgeStan's own.

`stan_instantiate` is an exported alias for `instantiate`.

# Keyword arguments

- `path::AbstractString` — optional source alias. Relative paths resolve against
  the cwd. The file is updated atomically; identical bytes preserve its mtime,
  and changed bytes produce a warning. The native library always comes from an
  immutable artifact under `STANBLOCKS_BUILD_DIR`, or `tempdir()/stanblocks`
  when unset. It is keyed by source, ordered `make_args`, source basename,
  build root, BridgeStan version/location, CPU/compiler identities, build
  configuration, and the state of every toolchain path the build names. `PATH`
  counts in order, including repeated entries. An absolute entry that is missing,
  is an empty directory or is a file is skipped. Even a directory containing
  only `rg` counts, since `make/local` can run it to set a compiler flag.
  The number of parallel jobs (`-j`) does not count. Of the programs
  found through `PATH`, only the C++ compilers count by content.
  Every call resolves this identity, including identical-source calls after an
  earlier program was loaded. Published libraries are never overwritten.
- `nan_on_error::Bool = true` — answer `NaN` (with a `NaN`-filled gradient)
  instead of throwing when an evaluation fails for a reason other than a Stan
  rejection. A rejection answers `-Inf` either way.
- `make_args::Vector{String} = ["STAN_THREADS=true"]` — extra arguments
  forwarded to Stan's `make`. An argument whose value names an existing file
  or directory (`STAN=`, `MATH=`, `STANC=`, `USER_HEADER=`, …; relative to the
  BridgeStan home, where `make` runs) is identified by its resolved path and a
  stamp of every entry beneath it, so a link moved to another tree, or a tree
  rebuilt in place, selects a fresh library. Build environment variables that
  name paths count the same way, except the `PATH` and `LD_LIBRARY_PATH`
  search lists, `BRIDGESTAN`, which selects the home itself, and variables that
  are only read, such as `CPATH`, `EIGEN` or `BS_ROOT`, which count as text. The
  files a
  `USER_HEADER` reaches through quoted `#include` lines count too, as for
  [`stan_library`](@ref StanBlocks.stan_library).
- `warn::Bool = false` — forwarded to BridgeStan.

Concurrent calls own separate model instances. Calls for identical content, in
one process or in several processes on one host, share one published library:
the first compiles it, the others wait for it or load it, and none rewrites it,
so a process that loaded it keeps evaluating the same bytes. Artifact,
source-alias, and BridgeStan setup/build locks coordinate Julia tasks and
cooperating processes; independent tracing stays parallel. Only building the
toolchain's shared files (`stanc`, BridgeStan's bridge object, Stan Math's
libraries) takes the toolchain lock; distinct models then compile concurrently
under their own artifact locks. A BridgeStan tree this process may not write (a
read-only mount or store path, another user's install) is used as it stands:
models compile once make reports its shared files current, and otherwise the
call raises naming them (`StanBlocks.with_toolchain_lock`). Only the build
directory must be writable. Native constructor calls are serialized within the
process. Compilation publishes only a completed library from a private staging
directory. Failures propagate and release the locks; partial build outputs are
discarded.
An abruptly killed process can leave a pidfile: confirm that its owner has
exited before removing the lock. A slow live compiler's lock never expires.

Keep inputs, environment, and the installed toolchain read-only during calls.
The identity covers the documented `make/local` override, compiler binaries,
and toolchain paths named by `make_args` or the build environment. The default
BridgeStan home's own trees are identified by its version and location; for
source edits there, or external compiler inputs not represented in that
configuration, use a new `STANBLOCKS_BUILD_DIR`. Direct external BridgeStan
builds must not mutate the same toolchain concurrently.

With the default threaded build, any number of threads may evaluate at once,
on one returned problem or on several problems that share a library:
BridgeStan gives every thread its own autodiff tape. A `BridgeStan.StanRNG` is
not thread-safe; give each task its own. A library built without threading
shares one tape across threads and must be evaluated from one thread at a
time; evaluating it from several crashes the process. Keep BridgeStan's
threading/ABI configuration consistent across libraries loaded in one process.
Stan enables threading for any nonempty `STAN_THREADS` value, including
`false`; an empty value disables it.

Each thread keeps its autodiff memory for as long as it lives, separately for
every library: about twice the largest gradient it has evaluated there.
`BridgeStan.release_memory(problem.model)` hands it back on every Julia thread,
for example once a fit is over. That call comes from BridgeStan's dogfood line
(`nsiccha/bridgestan`, branch `dogfood`), and libraries support it when the
environment's BridgeStan.jl is from that line.
"""
instantiate(x::SlicModel; kwargs...) = instantiate(stan_model(x); kwargs...)
function instantiate(x::StanModel; nan_on_error=true, make_args=["STAN_THREADS=true"], warn=false, path=nothing)
    sc = stan_code(x)
    _guard_ragged_stan_version(sc)
    data = bridgestan_data(stan_data(x))
    StanTarget(_instantiate_artifact(sc, data; path, make_args, warn); nan_on_error)
end

"""
    stan_library(source; make_args=["STAN_THREADS=true"], stanc_args=String[], dependencies=String[]) -> String

Compile the complete Stan program text `source` into StanBlocks' immutable
artifact store and return the path of the published BridgeStan shared library.
Use it for Stan text that does not come from a SLIC model: an archived emitted
program, a hand-written `.stan` file's contents, or a program that calls
caller-owned C++ functions. Construct the model from the returned path, for
example `StanLogDensityProblems.StanProblem(library, stan_json)` or
`BridgeStan.StanModel(library, stan_json)`. [`stan_instantiate`](@ref
StanBlocks.stan_instantiate) uses the same store for SLIC models.

The library is `<build-dir>/<key>/model_<key>_model.so`, beside its source
`model_<key>.stan`, where `<build-dir>` is `\$STANBLOCKS_BUILD_DIR`, else
`tempdir()/stanblocks`. The key covers everything `stan_instantiate`'s does
(source text, ordered `make_args`, build root, BridgeStan version and
location, CPU and compiler identities, build environment, `make/local`, and
the state of every toolchain path the build names), plus the `stanc_args` and
the state of every dependency below. A change to any of them selects a new
library; a published library is never rebuilt or overwritten, so one already
loaded by a process stays valid. Identical calls return the same path without
compiling.

# Keyword arguments

- `make_args` — arguments forwarded to BridgeStan's `make`, in order. The words
  of a `STANCFLAGS=` entry are passed to `stanc` ahead of `stanc_args`.
- `stanc_args` — arguments for `stanc`, such as `"--allow-undefined"` for a
  program whose declared functions a C++ header implements. All of them reach
  `stanc`: StanBlocks hands BridgeStan one combined `STANCFLAGS` assignment,
  where `BridgeStan.compile_model` given several would keep only the last.
- `dependencies` — further files the build reads, such as a C++ header found
  through an `-I` path or a Stan file reached through `--include-paths`.
  Relative paths resolve against the current directory; each must exist.

The C++ header BridgeStan includes, named by `USER_HEADER=` in `make_args` or
in the environment, is a toolchain path like any other. make runs in the
BridgeStan home, so a relative `USER_HEADER` names a file there; pass an
absolute path. That header and every listed dependency are scanned for quoted
`#include "…"` lines, and each included file that exists relative to the
including file is a dependency too, transitively. Angle-bracket includes are
treated as part of the toolchain.

Keep the source, the dependencies, the environment, and the toolchain read-only
during the call. Compilation runs in a private staging directory under the
artifact's own build lock, so concurrent calls in this and other processes
publish each library once while distinct programs compile at the same time.
Only bringing the toolchain's shared files (`stanc`, BridgeStan's bridge
object, Stan Math's libraries) up to date takes the toolchain build lock
(`StanBlocks.with_toolchain_lock`); a toolchain this process may not write
compiles programs once those files are current, and otherwise the call raises
naming them. Unlike `stan_instantiate`,
this function constructs no native model: serializing construction and
evaluation is the caller's responsibility.
"""
function stan_library(source::AbstractString; make_args=["STAN_THREADS=true"],
                      stanc_args=String[], dependencies=String[])
    sc = String(source)
    _guard_ragged_stan_version(sc)
    files = String[abspath(path) for path in dependencies]
    for path in files
        isfile(path) || throw(ArgumentError("stan_library: dependency $(repr(path)) is not a file"))
    end
    _artifact_library(sc; make_args=String[arg for arg in make_args],
        stanc_args=String[arg for arg in stanc_args], dependencies=files)
end
"""
    stick_simplex_stan() -> String

Return the Stan definitions of the log-space stick-breaking simplex, the frame
SLIC samples `p::simplex[K] ~ dirichlet(a)` in when `a` depends on parameters
(`stanblocks-use` §4), for a hand-written Stan program. They go inside the
program's `functions` block, pasted or through `#include` of the file
[`stick_simplex_include`](@ref StanBlocks.stick_simplex_include) writes, and
are used exactly as SLIC emits them:

```stan
parameters { vector[K - 1] p_free; }
transformed parameters {
  vector[K] p_log = dirichlet_stick_log_simplex(p_free, a);
  vector[K] p = exp(p_log);
}
model { target += dirichlet_stick_lpdf(p_free | a); }
```

`dirichlet_stick_log_simplex(s, a)` (also for `array[] vector s`) returns
`log p`, which stays finite where `p` underflows to 0.
`dirichlet_stick_lpdf(s | a)` is the log density of the free coordinates `s`,
the frame's Jacobian included, computed per stick without forming the weights.
Both use the fully non-centred frame, stick scales `A = a` and `B = b` (the
sum of the later concentrations). `stick_log_simplex(s, A, B)` and
`stick_dirichlet_lpdf(s | a, A, B)` take the per-stick scales directly, for
another frame (`A = B = 1` is the plain stick-breaking logit).
"""
stick_simplex_stan() = _with_slic_read() do
    # Trace the public signatures directly. The ordinary functions block
    # collects shared dependencies once, including helpers added later.
    context = TraceContext()
    functions = OrderedDict()
    s = StanExpr(:s, make_stan_type(:(vector[n])))
    a = StanExpr(:a, make_stan_type(:(vector[m])))
    xs = StanExpr(:xs, make_stan_type(:(vector[N, n])))
    for call in (CanonicalExpr(builtin.stick_log_simplex, s, s, s),
                 CanonicalExpr(builtin.stick_dirichlet_lpdf, s, a, s, s),
                 CanonicalExpr(builtin.dirichlet_stick_log_simplex, s, a),
                 CanonicalExpr(builtin.dirichlet_stick_lpdf, s, a),
                 CanonicalExpr(builtin.dirichlet_stick_log_simplex, xs, a),
                 CanonicalExpr(builtin.dirichlet_stick_lpdf, xs, a))
        fetch_functions!(call; info=functions, context)
        isnothing(functions[sig_expr(call)]) &&
            error("stick_simplex_stan: no definition for ", call)
    end
    names = _emission_names(functions)
    sprint() do io
        for f in _emitted_definitions(functions, names)
            println(io, _definition_source(f, names))
        end
    end
end
"""
    stick_simplex_include(dir=joinpath(<build-dir>, "include")) -> String

Write [`stick_simplex_stan`](@ref StanBlocks.stick_simplex_stan)'s definitions
to `dir/stick_simplex.stan` and return its path. Include it inside a
hand-written program's `functions` block,

```stan
functions {
  #include stick_simplex.stan
}
```

and compile with the directory on the include path, for example
`stan_library(source; stanc_args=["--include-paths=" * dirname(path)],
dependencies=[path])`. `<build-dir>` is `\$STANBLOCKS_BUILD_DIR`, else
`tempdir()/stanblocks`. The file is replaced atomically, and only when its
text changes.
"""
stick_simplex_include(dir=joinpath(_default_build_dir(), "include")) = begin
    text = string("// Log-space stick-breaking simplex for x ~ dirichlet(a), written by ",
        "StanBlocks.stick_simplex_include()\n", stick_simplex_stan())
    path = joinpath(dir, "stick_simplex.stan")
    isfile(path) && read(path, String) == text || _atomic_build_write(path, text)
    path
end
"""
    _guard_ragged_stan_version(sc)

Loudly reject compiling `sc` when it uses a `*_jacobian` constraint transform
(as the ragged-constrained-parameter path does — `simplex_jacobian`,
`ordered_jacobian`, …) alongside a `functions` block, on Stan < 2.39
(BridgeStan < 2.9). On Stan 2.37 that combination *silently drops* the
jacobian adjustment: the compiled log-density is finite but omits the
constraint's change-of-variables term, yielding a WRONG posterior with no
error. Stan 2.39 fixes it. Native scalar constrained parameters declare via
the `simplex[N]` type (no `_jacobian` call), so this guard is targeted at the
ragged path and leaves non-ragged models untouched (decision 1kz3lmg).
"""
_guard_ragged_stan_version(sc) = begin
    (occursin("_jacobian(", sc) && occursin(r"functions\s*\{", sc)) || return sc
    v = pkgversion(BridgeStan)
    (v isa VersionNumber && v >= v"2.9") && return sc
    error(
        "This model uses a `*_jacobian` constraint transform (e.g. a ragged ",
        "constrained parameter like `p::simplex[Ks]`) together with a `functions` ",
        "block, which SILENTLY DROPS the jacobian adjustment on Stan < 2.39 ",
        "(BridgeStan < 2.9) — producing a finite but WRONG log-density (missing the ",
        "constraint's change-of-variables term) and hence an incorrect posterior. ",
        "Detected BridgeStan $(v isa VersionNumber ? v : "unknown"). ",
        "Upgrade BridgeStan to >= 2.9 (Stan 2.39): ",
        "`import Pkg; Pkg.add(Pkg.PackageSpec(name=\"BridgeStan\", version=\"2.9\"))`."
    )
end
debug_instantiate(x; kwargs...) = instantiate(x; nan_on_error=false, kwargs...)
stan_data(x::SlicModel) = stan_data(stan_model(x))
stan_data(x::StanModel) = Dict([
    _stan_identifier(key)=>getvalue(value) for (key, value) in pairs(content(block(x, :data)))
    if !always_inline(value)
])

# Re-bind (`new_model = model(; x=new_x)`) MUST ingest a value the same way init
# does, or a value init normalizes — a table → its columns; a ragged
# vector-of-vectors → flat `mem`/`ends` — reaches `prepare_for_stan` un-normalized
# on re-bind and dies (and its derived sizes go stale). So re-bind routes every
# rebound DATA var back through the SAME `stan_type` chokepoint used at init and
# reads off the normalized value plus every derived size (`<x>_n`, a matrix's
# `<x>_m`/`<x>_n`, a table's shared `<x>_nrow`, a ragged carrier's
# `<x>_mem_n`/`<x>_ends_n`) from the resulting type — one path for every carrier,
# present and future. Partly missing scan inputs have their own split below.
# `names` holds the names the trace gave sizes whose default name was taken
# (tracing.jl `_name_sizes!`).
_collect_derived_sizes!(d, st::StanType, names) = _foreach_declared_size(st) do s
    _is_named_size(s) && (d[get(names, expr(s), expr(s))] = getvalue(s))
end

# Every size a data type declares: its own entries, then each Stan tuple
# component's, recursively — a ragged carrier's `mem`/`ends`, a table's columns,
# a `NamedTuple`/`Tuple` value's fields. A tuple's own size is only its array
# dims, so a walk that stops at the top level misses every component size. Both
# re-bind (above) and the descriptor's `derived` flag read this one walk.
_foreach_declared_size(f, x::StanExpr) = _foreach_declared_size(f, type(x))
_foreach_declared_size(f, st::StanType) = begin
    foreach(f, stan_size(st))
    foreach(at -> _foreach_declared_size(f, at), values(_tuple_component_types(st)))
    nothing
end
# `st` with each of those sizes replaced by `f(size)`.
_map_declared_sizes(f, st::StanType) = begin
    components = _tuple_component_types(st)
    st = remake(st, map(f, stan_size(st))...)
    isempty(components) ? st : remake(st; arg_types=map(at -> _map_declared_sizes(f, at), components))
end
# A Stan tuple's component types, in tuple order: a `NamedTuple` keyed by field
# name, or a `Tuple` for a positional one.
_tuple_component_types(::StanType) = ()
_tuple_component_types(st::StanType{<:types.tup}) = info(st).arg_types
# A fresh trace also consumes metadata, values-free observations and
# split vectors. Only a partly missing scan can be split again on rebind.
_check_rebind_keys(x::StanModel, names; retraced=false) = begin
    isempty(names) && return nothing
    data = block(x, :data).content
    context = _trace_context(x)
    unread = Symbol[]
    for k in names
        haskey(data, k) && continue
        if context isa TraceContext
            haskey(context.missing_series, k) && continue
            retraced && (k === :docstring || k in context.cv_observed) && continue
            if k in context.split_observations
                retraced && continue
                error("The trace split partly missing vector `", k, "` into observed and ",
                    "missing parts. To replace it, trace the model again with the new values.")
            end
        end
        push!(unread, k)
    end
    isempty(unread) && return nothing
    error("`model(; …)` binds `", join(unread, "`, `"), "`, which the traced program never reads. ",
        "Check the model's data names. For precomputed columns, use the producer's ",
        "reprocessing step or bind the recomputed columns under their own names.")
end
_rebind_data_entries!(d, key, value, names) = begin
    st = stan_type(key, value)
    d[key] = getvalue(st)
    _collect_derived_sizes!(d, st, names)
    nothing
end

"""
StanModels can update the associated data (via `new_model = model(;x=new_x)`).

Every keyword must name a data variable of the traced program, or a partly
missing series it reads back; any other name would change nothing, so it is an
error. A keyword that replaces data another bound value was computed from
(`SlicModel(…; derived)`) must come with that value too.
"""
(x::StanModel)(;kwargs...) = begin
    _check_derived_rebind(get(meta(x), :derived, (;)), keys(kwargs))
    xkwargs = Dict{Symbol,Any}(pairs(kwargs))
    datakeys = keys(block(x, :data).content)
    _check_rebind_keys(x, keys(kwargs))
    # A partly missing series is bound as its observed values and position
    # codes (missing_scans.jl).
    size_names = _trace_field(x, :size_names, Dict{Symbol,Dict{Symbol,Symbol}}())
    for (key, value) in Iterators.flatten((pairs(kwargs), pairs(_missing_series_rebinds(x, kwargs))))
        key in datakeys &&
            _rebind_data_entries!(xkwargs, key, value, get(size_names, key, Dict{Symbol,Symbol}()))
    end
    StanModel(x.meta, x.vars, merge(x.blocks, (;data=StanBlock(:data,OrderedDict([
        key=>StanExpr(expr(x), remake(type(x); value=get(xkwargs, key, getvalue(x))))
        for (key, x) in pairs(block(x, :data).content)
    ])))))
end
