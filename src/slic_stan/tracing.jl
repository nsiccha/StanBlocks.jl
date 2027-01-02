"""
    stan_call(f, args...)

The typed SLIC expression for the Stan call `f(args...)`, built outside a traced
body: for example a bound that a custom family's `autokwargs` method computes
from the family's arguments. Each argument is a `StanExpr` (such as `x.args[1]`
of the call `autokwargs(x)` receives) or a Julia number. A number is a literal
and converts exactly as one written in a traced body does: it is data, and an
`Irrational` (`pi`) is its `Float64` value. The result's qualifier is the
largest of its arguments' (`data < parameter < quantities`), so
`stan_call(-, x.args[1], pi)` reads a parameter exactly when `x.args[1]` does.
"""
stan_call(f, args...) = stan_expr(CanonicalExpr(f, map(_call_arg, args)...))
# A raw argument of a compiler- or extension-built call. A Julia number is a
# literal, and `forward!` converts a literal in a traced body through
# `_literal_expr` too. A bare `stan_expr(1.0)` carries no qualifier, and
# `:undefined` is the largest symbol in `_stan_expr`'s `maximum(qual, args)`, so
# one float literal made the whole call's qualifier unknown and
# `stan_descriptor` refused the bound (snag `autokwargs-suppo-412811f6`).
_call_arg(x::Number) = _literal_expr(x)
_call_arg(x) = stan_expr(x)
# Built-in mathematical constants (π, ℯ, γ, φ, catalan — all `Irrational`s)
# resolve to their `Float64` value. Per user decision `3bbtrv` (comment: "only
# pi and e or other built in constants"): the built-in constants resolve;
# arbitrary module-level numbers do not (no `::Number` resolution method).
_literal_expr(x::Irrational) = _literal_expr(Float64(x))
_literal_expr(x::Number) = maybedata(x, x)
"""
"""
function stan_expr end
stan_expr(x::StanExpr; kwargs...) = weak_remake(x; kwargs...)
stan_expr(x; kwargs...) = stan_expr(x, x; kwargs...)
stan_expr(expr, value; kwargs...) = StanExpr(expr, stan_type(expr, value; kwargs...))
stan_expr(x, value::StanExpr; kwargs...) = weak_remake(value; kwargs...)
maybedata(expr, value; kwargs...) = stan_expr(expr, value; qual=:data, kwargs...)
maybedata(expr, value::Function; kwargs...) = stan_expr(value, value; qual=:data, kwargs...)
"""
    maybecv(name, value)

Bind `value` as cross-validation data for prediction or scoring given an
earlier fit's draws (population / leave-group-out prediction), never for
fitting: the quantities its cv taint reaches are re-drawn in generated
quantities, its likelihood terms leave the model block, and the descriptor
offers no `:fit` operation. `maybecv` marks quantities; it never holds out
some observations, so it takes no `held_out` mask. To fit without a response
or on some rows only, omit the response or fit the model on the kept rows.
"""
maybecv(expr, value; kwargs...) = begin
    _check_maybecv_kwargs(expr, kwargs)
    stan_expr(expr, value; cv=true)
end
"""
    maybecv(name)

Bind the observation `name` with NO values as a quantity to predict given an
earlier fit (a forecast): `m(; y = maybecv(:y))` on the fit program's own body.
Everything the observation reads stays a parameter, so the fit's draws feed it,
and `name` is drawn in generated quantities with the shape its distribution's
other arguments give, aliased as `<name>_gen`. There is no `name` data input and
no `<name>_likelihood`, so the program offers `:predict` but not `:fit`.

Bind it in place of the data of an observation written `name ~ …` at model
scope, or of a `plate` positional whose do-block parameter the cell observes
(`plate(y, R; outer = n) do y, R … y ~ … end`; the plate then needs `outer` or
another positional for its count). A series an observed `@scan` observes
(`y[1] ~ …`, `y[t] ~ …` reading `y[t-1]`), at model scope, over a cell's
do-block parameter, or in a called submodel the series is passed to as a
keyword (`node ~ f(; obs = y)`), is drawn as its whole trajectory. Omitting
`name` instead gives the prior-predictive program.
"""
maybecv(expr; kwargs...) = begin
    _check_maybecv_kwargs(expr, kwargs)
    expr isa Symbol || error(
        "`maybecv(name)` marks an observation by its bare name, e.g. `maybecv(:y)`; got `", expr, "`.")
    CVMark(expr)
end
_check_maybecv_kwargs(expr, kwargs) = begin
    # The element hold-out mask was removed (user decision 1bwqnxs).
    haskey(kwargs, :held_out) && error(
        "`maybecv(:", expr, ", …; held_out = …)`: `maybecv` marks quantities for population ",
        "prediction and never holds out observations, so it takes no hold-out mask. To condition ",
        "on some rows only, fit the model on the kept rows.")
    isempty(kwargs) || error(
        "`maybecv` takes no keyword arguments; got `", join(keys(kwargs), "`, `"), "`.")
    nothing
end
# The names a model binds to a values-free `maybecv(name)` (snag
# `held-out-observa-58a2eb13`). They never reach the data block: each is a
# declared observation (`_model_observations`) whose draw is cv-tainted, so its
# arguments stay likelihood-reachable (`backward!`) while it is re-drawn in
# generated quantities.
_cv_marks(x::SlicModel) = begin
    marks = Symbol[]
    for (key, value) in pairs(data(x))
        value isa CVMark || continue
        value.name === key || error(
            "`", key, " = maybecv(:", value.name, ")`: a values-free `maybecv` mark names the ",
            "observation it is bound to; write `", key, " = maybecv(:", key, ")`.")
        push!(marks, key)
    end
    Tuple(marks)
end
_cv_observations(x::StanModel) = get(meta(x), :cv_observations, ())
_cv_observations(x::SubModel) = _cv_observations(parent(x))
_cv_observations(_) = ()
# A plate cell observing a marked positional carries a hygienic name
# (`mu_y`); the trace context maps it to the marked data name (`y`).
_cv_cell(f::Symbol; info) = begin
    context = _trace_context(info)
    context === nothing && return nothing
    cell = get(context.cv_cells, f, nothing)
    # Inside a called submodel a keyword's array is read by its local spelling
    # (`obs`) and stored by its flattened name (`node_obs`).
    cell === nothing && info isa SubModel && (cell = get(context.cv_cells, _plate_global_name(info, f), nothing))
    cell
end
_cv_public_name(f::Symbol; info) = (cell = _cv_cell(f; info); cell === nothing ? f : cell.marked)
# A read of a values-free observation that `forward!` reaches before its `~`
# bound the draw (snag `values-free-mayb-dfa6bab5`). A plate cell's read names
# the author's do-block parameter, not its hygienic name.
_cv_values_read_error(f::Symbol; info) = begin
    cell = _cv_cell(f; info)
    subject, obs, where = cell === nothing ?
        ("`$(f)` is bound to `maybecv(:$(f))`, which", f,
            " (at model scope or as a `plate` positional's do-block parameter)") :
        cell.via === :keyword ?
        ("`$(cell.plate) ~ …`: keyword `$(cell.param)` is bound to the values-free " *
            "`maybecv(:$(cell.marked))`, which", cell.param, " in the submodel") :
        ("plate `$(cell.plate)`: do-block parameter `$(cell.param)` is the cell's slice of " *
            "`$(cell.marked)`, bound to `maybecv(:$(cell.marked))`, which", cell.param, " in the cell")
    string(subject, " has no values to read. A values-free observation is only drawn, ",
        "at its `", obs, " ~ …` statement", where, ": read it after that statement, where it ",
        "is the draw. A distribution that reads its own observation, directly or through a ",
        "value computed from it, has nothing to draw from. Take sizes and plate counts from ",
        "another input (a plate needs `outer` or another positional).")
end
_is_cv_observation(f::Symbol; info) = _cv_public_name(f; info) in _cv_observations(info)
_is_cv_observation(f; info) = false
_note_cv_observed!(f::Symbol; info) = begin
    context = _trace_context(info)
    context === nothing || push!(context.cv_observed, _cv_public_name(f; info))
    nothing
end
_note_cv_marked!(info) = begin
    context = _trace_context(info)
    context === nothing || (context.cv_marked = true)
    nothing
end

"""
    stan_model(slic::SlicModel) -> StanModel

Trace `slic` end-to-end (forward / backward / distribute passes), returning the
inferred `StanModel` — a fully resolved
representation of the Stan blocks plus the data dictionary.

Tracing is the expensive step. A `StanModel` is **cheap to re-data**: call
`model(; new_kwargs...)` to swap the data dict without re-tracing. Use
this in preference to repeatedly calling [`stan_instantiate`](@ref
StanBlocks.stan_instantiate) on the original `SlicModel`.

Errors during tracing are wrapped in a [`StanBlocksError`](@ref
StanBlocks.StanBlocksError) tagged with `phase = :transpile`.

Independent calls trace concurrently and observe completed SLIC definitions in
the newest method world. Keep model ASTs, data, and published models read-only.
The optional internal `info` builder must be fresh and exclusively owned by this
call; sharing it also shares mutable blocks and variables. Extension hooks must
be pure. Use [`slic_eval`](@ref) for runtime families with ordinary Julia hooks.
"""
function stan_model end
# Internal alias for the sibling error type (StanBlocks.jl defines it before this
# include). Reference it DIRECTLY — not via `parentmodule(@__MODULE__)`. That
# indirection was correct only while SLIC lived in the nested `module stan`
# (parent = StanBlocks); after the hoist (1a3a4ae) `@__MODULE__` IS StanBlocks, so
# under `include`-into-Main-from-source `parentmodule` resolves to `Main` and
# `Main.StanBlocksError` is undefined (a normal `using` load is masked because a
# top-level package module is its own parent).
const _StanBlocksError = StanBlocksError
_is_stanblocks_error(e::_StanBlocksError) = true
_is_stanblocks_error(_) = false

function _with_slic_diagnostic(f::Function, code, label, context, fallback)
    try
        f()
    catch e
        bt = catch_backtrace()
        _is_stanblocks_error(e) && rethrow()
        expr_stack = context isa TraceContext ? copy(context.expr_stack) : Any[]
        current = context isa TraceContext ? _deref_lnn(context.current_lnn) : nothing
        lnn = _diagnostic_lnn_for_source(expr_stack, current, fallback)
        structured = _diagnostic_from_error(code, e, lnn)
        throw(_StanBlocksError(:transpile, label, (e, bt, expr_stack, structured)))
    end
end

# --- Per-trace monotonic id counters (explicit + deterministic) --------------
# `_next_inline_id`/`_next_closure_id` hand out the ids used for
# inlined-UDF local renames (`name__il_<id>`, forward.jl), lifted-closure Stan
# fn names + comments (`// lifted closure (id <id>)`, closures.jl). These ids must be
# unique WITHIN a single transpilation but must NOT carry across transpilations:
# a module-global counter would (a) data-race under concurrent tracing and (b)
# make the emitted Stan depend on how many prior inlines/closures ran this
# session — non-deterministic generation that also defeats the `hash(stan_code)`
# cache. The counters therefore live on the root model's explicit TraceContext.
_next_inline_id(info) = _next_trace_id!(info, :inline_counter)
_next_closure_id(info) = _next_trace_id!(info, :closure_counter)
# A copy that nothing reads is dropped (forward.jl `_drop_unread`), and then no other name may change.
_next_copy_id(info) = _next_trace_id!(info, :copy_counter)
_next_anon_id(context::TraceContext) = _next_trace_id!(context, :anon_counter)
# `<stem><id>` for the next id whose name nothing in the trace binds.
_fresh_inline_name(stem, info, next_id=_next_inline_id) = while true
    name = Symbol(stem, next_id(info))
    name in keys(info) || return name
end

stan_model(x::SlicModel; info=StanModel()) = _with_slic_read() do
    _stan_model(x; info)
end

_stan_model(x::SlicModel; info, raised=Dict{Symbol,Tuple{Symbol,Bool}}(), pinned=Set{Symbol}(), in_loop=Set{Any}()) = begin
    context = TraceContext()
    merge!(context.raised, raised)
    union!(context.in_loop, in_loop)
    # The producer's observation declaration rides in trace meta so both the
    # GQ twin emission (`distribute!`) and the descriptor (`meta(m)`) see it.
    # `remake` merges, so `forward!`'s local `mod` remake preserves it.
    # A values-free `maybecv(name)` declares `name` an observation as well.
    marks = _cv_marks(x)
    # A binding can influence the trace without appearing in the emitted
    # data block, e.g. dims(x)[1] can fold to the size input x_n.
    pending = isempty(x.rebound) ? nothing : Set(x.rebound)
    info = remake(info; _trace_context=context, _pending_rebinds=pending,
        observations=Tuple(union(x.observations, marks)), cv_observations=marks,
        derived=x.derived)
    source_lnn = _first_source_lnn(model(x))
    stage = :trace
    traced_model = try
        traced = forward!(x; info)
        _finish_missing_series!(traced; info)
        _restore_ragged_storage!(info)
        traced = _finalize_slice_supports!(traced; info)
        unobserved = setdiff(marks, context.cv_observed)
        isempty(unobserved) || error(
            "`", first(unobserved), " = maybecv(:", first(unobserved), ")` marks an observation ",
            "with no values, but no `", first(unobserved), " ~ …` statement observes it. ",
            "Write the observation at model scope, or pass `", first(unobserved),
            "` as a `plate` positional whose do-block parameter the cell observes.")
        stage = :lowering
        foreach(n -> n in keys(info) && backward!(info[n]; info), pinned)
        lowered = backward!(traced; info)
        # A value that a loop changes was moved before the loop: once more, with that known.
        changing = _changed_in_loop(lowered; info)
        isempty(changing) || return _stan_model(x; info=StanModel(meta(info).name), raised, pinned, in_loop=union(in_loop, changing))
        # A variable that has to go to another block than its values ask for: the same.
        split = _split_model(lowered; info)
        if !(isempty(split.raised) && isempty(split.pinned))
            known = split.pinned ⊆ pinned && all(((n, to),) -> get(raised, n, nothing) == to, split.raised)
            known && error("Stan code can't compute ", join(("`" * _plain_local(n) * "`" for n in sort!(collect(union(keys(split.raised), split.pinned)))), ", "),
                " in one block of the model with everything that reads a value before it changes. Give the changed value another name.")
            # With what stays before the likelihood, another variable may have to stay there as well.
            split.pinned ⊆ pinned || foreach(d -> filter!(((_, (to, _)),) -> to !== :quantities, d), (raised, split.raised))
            return _stan_model(x; info=StanModel(meta(info).name), raised=merge(raised, split.raised), pinned=union(pinned, split.pinned), in_loop)
        end
        info = remake(info; _model_local_transforms=_model_local_transforms(lowered; info))
        info = remake(info; _indexed_observation_layouts(lowered; info)...)
        distribute!(lowered; info)
        emission_lnn = _diagnostic_lnn(
            context.expr_stack,
            _deref_lnn(context.current_lnn),
            source_lnn,
        )
        remake(info; _pending_rebinds=nothing, docstring=get(x.data, :docstring, ""), _source_lnn=emission_lnn,
            cv_marked=context.cv_marked || !isempty(marks))
    catch e
        _is_stanblocks_error(e) && rethrow()
        bt = catch_backtrace()
        code = stage === :trace ? :slic_trace_error : :slic_lowering_error
        lnn = _diagnostic_lnn(
            context.expr_stack,
            _deref_lnn(context.current_lnn),
            source_lnn,
        )
        structured = _diagnostic_from_error(code, e, lnn)
        # Keep the raw (exception, backtrace, expr_stack) tuple so the
        # display layer can show the Julia traceback alongside the
        # SLIC-level expression trace. The fourth element is a supported,
        # machine-readable diagnostic; the first three retain compatibility.
        throw(_StanBlocksError(
            :transpile, "model",
            (e, bt, copy(context.expr_stack), structured),
        ))
    end
    # Outside the trace's error wrapping: the trace succeeded, and the
    # rebind, not a statement, is what is wrong.
    pending === nothing || _check_rebind_keys(traced_model, pending; retraced=true)
    traced_model
end
# --- Names of generated sizes ------------------------------------------------
#
# A data array declares each of its sizes as a data variable too: `y_n` for a
# vector `y`, `x_m` and `x_n` for a matrix `x`, `df_nrow` for a table
# (`stan_type`). That name may already mean something else: a column of trials
# `y_n` beside the successes `y`, or a parameter the body calls `y_n` (snag
# `data-column-name-16e1c927`). The author's names win. A size whose default
# name is taken is `y_n_1`, `y_n_2`, … instead, also when the author's `y_n`
# happens to equal the length: sharing one variable would make the program
# depend on the data's values, and rebinding `y` would overwrite the author's
# `y_n`.
_take_names!(info, data, body) = begin
    context = _trace_context(info)
    context === nothing && return nothing
    for name in _syntax_names!(Set{Symbol}(keys(data)), body)
        push!(context.taken_names, _plate_global_name(info, name))
    end
    nothing
end
# `bound` with its sizes under the names this trace gives them. A plate traces
# its cell twice, so the choice is recorded per data variable and default name.
_name_sizes!(info, bound::StanExpr) = begin
    context = _trace_context(info)
    data = expr(bound)
    (context === nothing || !(data isa Symbol)) && return bound
    renamed = false
    _foreach_declared_size(bound) do s
        _is_named_size(s) || return
        renamed |= _size_name!(context, data, expr(s)) !== expr(s)
    end
    renamed || return bound
    StanExpr(data, _map_declared_sizes(type(bound)) do s
        _is_named_size(s) ? StanExpr(_size_name!(context, data, expr(s)), type(s)) : s
    end)
end
_is_named_size(s) = s isa StanExpr && expr(s) isa Symbol && hasvalue(s)
_size_name!(context::TraceContext, data::Symbol, default::Symbol) =
    get!(() -> _fresh_name!(default, context.taken_names),
        get!(Dict{Symbol,Symbol}, context.size_names, data), default)
_keep_size_name!(info, data, default) = begin
    context = _trace_context(info)
    context === nothing && return nothing
    size = _plate_global_name(info, default)
    names = get!(Dict{Symbol,Symbol}, context.size_names, _plate_global_name(info, data))
    names[size] = size
    push!(context.taken_names, size)
    nothing
end
# The data variable whose generated size is named `name`, or `nothing`.
_sized_data(info, name) = begin
    for (data, names) in _trace_field(info, :size_names, ())
        name in values(names) && return data
    end
    nothing
end

maybedata!(x::StanModel, key, value) = begin
    bound = _name_sizes!(x, maybedata(key, value))
    cv(bound) && _note_cv_marked!(x)
    x[key] = bound
end
maybedata!(x::StanModel, key, value::AbstractString) = nothing
# A submodel's own bound data belongs to that instance, like its parameters: a
# value fixed with `Base.merge(sub, (; k = v))`, bound with `sub(; k = v)` before
# the call, or given to `@slic (; k = v)` is declared under the receiving LHS
# (`hx_k` for `hx ~ sub(…)`). Declared as `k`, two instances binding different
# values shared one data variable and the second value was dropped (snag
# `submodel-instanc-09f67aba`). A caller expression passed as a keyword
# (`sub(; k = caller_k)`) is already a `StanExpr` and keeps the caller's name.
maybedata!(x::SubModel, key, value) = begin
    own = !(value isa StanExpr) || _own_cv_binding(x, value)
    # A submodel's own `maybecv(:k, v)` is its own data `v`, marked: declared
    # under the receiving LHS like any other value it binds itself.
    value = own && value isa StanExpr ? _own_cv_data(x, key, value) : value
    bound = maybedata(_plate_global_name(x, key), value)
    own && (bound = _name_sizes!(x, bound))
    cv(bound) && _note_cv_marked!(x)
    if own && expr(bound) isa Symbol
        root = _plate_root_info(x)
        name = expr(bound)
        existing = get(vars(root), name, nothing)
        existing === nothing || qual(existing) == :data || error(
            "Sub-model data `", name, "` conflicts with an existing ", qual(existing),
            "-qualified binding. Rename one of them.")
        _check_data_binding(existing, bound; info=x)
        # Backward analysis and observation twins resolve flattened names
        # at the root. A bound input is shared across plate cells, so its
        # discovery probe must not promote it into per-cell storage. The mark also
        # tells that it comes before a default in the submodel's body.
        bound = remake(bound; submodel_data=true)
        if existing === nothing
            _check_submodel_name(x, key)
            root[name] = bound
            _note_stored!(name, x)
        end
    end
    locals(x)[key] = bound
    # What the caller passed (`_note_input!`, forward.jl). A function that the submodel was given in Julia is
    # no variable of it either.
    own && expr(bound) isa Symbol || _note_input!(x, key)
    bound
end
# A caller's keyword is an expression traced in the caller's scope, so a name
# it reads is the binding the root holds under that name. A `maybecv(:k, v)` the
# submodel binds itself (`@slic (; k = maybecv(:k, v))`, `sub(; k = maybecv(…))`
# before the call) is a `StanExpr` too, but a marked VALUE that is no binding:
# kept under the caller's spelling it was never declared, and `backward!` died
# with `KeyError: key :k not found` (todo 05jxwk8).
_own_cv_binding(x::SubModel, value::StanExpr) = begin
    name = expr(value)
    (name isa Symbol && get(info(type(value)), :cv, false) === true && hasvalue(value)) ||
        return false
    get(vars(_plate_root_info(x)), name, nothing) !== value
end
_own_cv_binding(::SubModel, value) = false
_own_cv_data(x::SubModel, key, value::StanExpr) = maybecv(_plate_global_name(x, key), getvalue(value))
# A keyword bound to a values-free name (`_forward_call_kwargs`) binds nothing:
# the callee's own array of that name is drawn, as the marked observation.
maybedata!(x::SubModel, key, value::_ValuesFreeKeyword) = begin
    context = _trace_context(x)
    context === nothing && error(
        "`", key, " = …` passes a values-free `maybecv(:", value.marked, ")` observation to a ",
        "called submodel outside a model trace.")
    context.cv_cells[_plate_global_name(x, key)] =
        (; marked=value.marked, param=key, plate=name(x), via=:keyword)
    nothing
end

# --- Partly-missing-vector imputation helpers --------------------------------

# True when a data value is a vector with at least one `missing` entry.
_is_partly_missing_vec(v) = false
_is_partly_missing_vec(v::AbstractVector{T}) where {T>:Missing} = any(ismissing, v)

# The observed and the missing entries of a partly missing outcome each get the
# family's density of their own, which is the model only if the family treats the
# entries as independent given its arguments. A built-in family does if its
# pointwise companion applies the density of one entry (`_elementwise_pointwise`),
# and so do the ones named here, which have no such companion; a user's family does
# if it defines that density (`_check_split_outcome`).
_independent_entries(family) =
    family in (builtin.truncated_normal, builtin.truncated_student_t, builtin.beta_proportion,
        builtin.wiener, builtin.flat, builtin.dummy) ||
    _elementwise_pointwise(likelihood_expr(family))
_joint_outcome_error(name, family) = error(
    "Partly-missing vector `$(name) ~ $(family)(...)`: inherently-joint distributions " *
    "cannot be element-wise imputed, because the observed and the missing entries depend " *
    "on each other. Use a conditional-normal formula or an explicit obs/mis split instead."
)
# The split outcome `y_obs` carries `split_outcome`, the author's name and family.
# By the time it is sampled its arguments have types, so a user's family can be asked
# for the density of one entry. A combinator is as independent as its base family.
_split_base_call(rhs::CanonicalExpr) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) ? rhs : _split_base_call(CanonicalExpr(
        _family_function(rhs.args[spec.family_arg]), rhs.args[_hof_trailing_arg(spec):end]...))
end
_check_split_outcome(lhs, rhs::CanonicalExpr; info) = begin
    outcome = get(type(lhs).info, :split_outcome, nothing)
    outcome === nothing && return
    call = _split_base_call(rhs)
    family = head(call)
    if _builtin_family(family)
        _independent_entries(family) || _joint_outcome_error(outcome.name, outcome.family)
        return
    end
    entry(a) = stan_ndim(a) == 0 ? a : forward!(CanonicalExpr(:getindex, a, 1); info)
    density = lpxf_expr(family)
    _defines(density, map(entry, (lhs, call.args...)), false; info) && return
    label = density isa Function ? nameof(density) : "its density"
    error(
        "Partly-missing vector `$(outcome.name) ~ $(outcome.family)(...)`: the observed and the " *
        "missing entries would each get this density of their own, which is this model only if " *
        "the entries are independent given the arguments, and the family has no density of one " *
        "entry. If they are independent, define `$(label)(y::real, …)`. If they depend on each " *
        "other, write a series as an observed `@scan`, or split the outcome explicitly."
    )
end

# Scan `data` for partly-missing vectors.  For each one found:
#   - validate continuous element type
#   - check for split-name collision
#   - register y_obs / y_ii_obs / y_ii_mis in `info` (split vars as data)
#   - register y_ii_mis_n explicitly so it can be used as a size symbol
#   - return a Dict mapping original name → split metadata
_scan_and_register_missing_vars!(data, info; only=nothing) = begin
    result = OrderedDict{Symbol,NamedTuple}()
    for (key, value) in pairs(data)
        _is_partly_missing_vec(value) || continue
        only === nothing || key in only || continue
        eltype(value) <: Union{Missing,<:AbstractFloat} || error(
            "Partly-missing vector `$(key)`: auto-imputation only supports continuous " *
            "(floating-point) outcome vectors — Stan has no discrete parameters. " *
            "Got element type $(eltype(value)). For discrete missing data, split the " *
            "model manually or marginalise out the missing entries."
        )
        info isa StanModel && push!(_trace_context(info).split_observations, key)
        obs_vals = Float64[v for v in value if !ismissing(v)]
        ii_obs   = Int[i for (i, v) in enumerate(value) if !ismissing(v)]
        ii_mis   = Int[i for (i, v) in enumerate(value) if ismissing(v)]
        n_obs = length(ii_obs); n_mis = length(ii_mis)
        # Guard against accidental collision with user-defined data keys.
        for (suffix, kind) in (
            (:_obs, "y_obs (observed values)"),
            (:_ii_obs, "y_ii_obs (observed indices)"),
            (:_ii_mis, "y_ii_mis (missing indices)"),
            (:_ii_mis_n, "y_ii_mis_n (number of missing entries)"),
        )
            sk = Symbol(key, suffix)
            sk in keys(data) && error(
                "Partly-missing vector `$(key)`: auto-generated split name `$(sk)` " *
                "($(kind)) already exists in the data dict. Rename the conflicting key."
            )
        end
        # Register the three split data arrays; their _n sizes are auto-named
        # by stan_type (e.g. y_obs → y_obs_n, y_ii_mis → y_ii_mis_n). The body
        # may read `y_ii_mis_n`, bound below, so that size keeps its name.
        _keep_size_name!(info, Symbol(key, :_ii_mis), Symbol(key, :_ii_mis_n))
        maybedata!(info, Symbol(key, :_obs),    obs_vals)
        maybedata!(info, Symbol(key, :_ii_obs), ii_obs)
        maybedata!(info, Symbol(key, :_ii_mis), ii_mis)
        # Make the missing-entry count explicitly resolvable as a size symbol
        # (y_ii_mis_n == n_mis); used in the typed-LHS `~` for y_mis.
        info[Symbol(key, :_ii_mis_n)] = maybedata(Symbol(key, :_ii_mis_n), n_mis)
        result[key] = (;obs_vals, ii_obs, ii_mis, n_obs, n_mis)
    end
    result
end

# Walk the raw body block (before canonical/forward!), replacing each
# `y ~ dist(args...)` where `y` is in `missing_vars` with a 3-statement
# expansion: typed-LHS parameter ~, data ~ for obs likelihood, assembly.
# Hoists compound dist args into temporaries to avoid double-eval.
_expand_missing_stmts(body::Expr, missing_vars; info) = begin
    @assert body.head == :block
    new_args = Any[]
    seen = Set{Symbol}()
    for arg in body.args
        replacement = _try_expand_missing_stmt(arg, missing_vars, seen; info)
        if replacement !== nothing
            append!(new_args, replacement)
        else
            push!(new_args, arg)
        end
    end
    unseen = setdiff(keys(missing_vars), seen)
    isempty(unseen) || error(
        "Partly-missing vector(s) " *
        join([string("`", k, "`") for k in sort!(collect(unseen))], ", ") *
        " never appear as the LHS of a `~` statement. Auto-imputation only supports " *
        "missing OUTCOMES (left-hand side of `~`). Missing predictors/covariates on " *
        "the right-hand side are out of scope — split the model manually."
    )
    Expr(:block, new_args...)
end

_try_expand_missing_stmt(arg, missing_vars, seen; info) = begin
    # Match: Expr(:call, :~, name::Symbol, Expr(:call, dist_fn, dist_args...))
    _is_tilde_stmt(arg) || return nothing
    name = arg.args[2]
    name isa Symbol && name in keys(missing_vars) || return nothing
    dist_call = arg.args[3]
    Meta.isexpr(dist_call, :call) || return nothing
    dist_fn = dist_call.args[1]
    # A built-in joint family is refused here, before its arguments are split.
    family = _syntax_name(dist_fn)
    if family isa Symbol && _is_builtin_name(family)
        f = getproperty(builtin, family)
        _sampling_family(f) && !_independent_entries(f) && _joint_outcome_error(name, dist_fn)
    end
    name in seen && error(
        "Partly-missing vector `$(name)` appears as the LHS of more than one `~` " *
        "statement. Auto-imputation requires exactly one sampling statement per " *
        "missing-data vector."
    )
    push!(seen, name)
    raw_dist_args = dist_call.args[2:end]
    obs_sym   = Symbol(name, :_obs)
    mis_sym   = Symbol(name, :_mis)
    ii_obs    = Symbol(name, :_ii_obs)
    ii_mis    = Symbol(name, :_ii_mis)
    mis_n     = Symbol(name, :_ii_mis_n)
    info[obs_sym] = remake(info[obs_sym]; split_outcome=(; name, family=string(dist_fn)))
    # Hoist compound args (non-Symbol) so each is evaluated once, not twice.
    hoisted_stmts = Any[]
    final_args    = Any[]
    for (i, darg) in enumerate(raw_dist_args)
        if darg isa Symbol
            push!(final_args, darg)
        else
            tmp = Symbol(name, :_arg_, i)
            push!(hoisted_stmts, :($tmp = $darg))
            push!(final_args, tmp)
        end
    end
    mis_dist = Expr(:call, dist_fn, [:(maybe_index($a, $ii_mis)) for a in final_args]...)
    obs_dist = Expr(:call, dist_fn, [:(maybe_index($a, $ii_obs)) for a in final_args]...)
    # Typed-LHS ~ introduces y_mis as a parameter sized by y_ii_mis_n.
    typed_lhs = :($mis_sym::vector[$mis_n])
    stmts = Any[
        hoisted_stmts...,
        Expr(:call, :~, typed_lhs, mis_dist),
        Expr(:call, :~, obs_sym,   obs_dist),
        :($name = merge_missing($obs_sym, $mis_sym, $ii_obs, $ii_mis)),
    ]
    stmts
end
_control_flow_kind(::ForExpr) = "for"
_control_flow_kind(::WhileExpr) = "while"
_control_flow_kind(::IfExpr) = "if"
_control_flow_kind(::TernaryExpr) = "ternary"
_control_flow_kind(::LogicalAndExpr) = "&&"
_control_flow_kind(::LogicalOrExpr) = "||"
_control_flow_kind(::ElseIfExpr) = "elseif"
_control_flow_kind(::BreakExpr) = "break"
_control_flow_kind(::ContinueExpr) = "continue"
_control_flow_kind(::ComprehensionExpr) = "comprehension"
_reject_model_control_flow(x) = x
_reject_model_control_flow(x::CanonicalExpr) = (foreach(_reject_model_control_flow, x.args); x)
_reject_model_control_flow(x::Union{ForExpr,WhileExpr,IfExpr,ElseIfExpr,BreakExpr,ContinueExpr,ComprehensionExpr}) = error(
    "`$(_control_flow_kind(x))` control flow is not supported in @slic model bodies — ",
    "move the logic into an @deffun function body, or use a vectorised form. ",
    x isa Union{IfExpr,ElseIfExpr} ? "To choose a value, write the expression `x = cond ? a : b`. " : "",
    "A top-level loop that introduces parameters is written `@plate for i in 1:N … end` ",
    "(independent cells) or `@scan begin <setup>; for i in lo:hi … end end` (a recurrence)."
)
# A value conditional — the ternary `cond ? a : b` and the short-circuit `a && b`
# / `a || b` — is an EXPRESSION, as in an @deffun body: it lowers to Stan's own
# operator, legal in every block, which evaluates and differentiates only the
# operand it selects. So it stands wherever a value does: at model scope, in a
# plate cell and in a scan step (snag `scan-step-local-f116f0d2`). It chooses a
# value, never whether a statement runs, so an operand that samples, assigns or
# returns is refused. A scan step's lag read inside either branch still counts
# toward the scan's lag bounds (`check_reads!` walks every operand; `1ntdzr8`).
_conditional_statement(x) = false
_conditional_statement(::Union{SamplingExpr,AssignmentExpr,UpdatingExpr,ReturnExpr}) = true
_reject_model_control_flow(x::Union{TernaryExpr,LogicalAndExpr,LogicalOrExpr}) = begin
    for a in x.args
        _conditional_statement(a) && error(
            "`", _control_flow_kind(x), "` in a @slic model body chooses a value, but its operand `", a,
            "` is a statement: a model body cannot run a statement conditionally. Choose the value ",
            "(`z = cond ? a : b`) and write the statement unconditionally, or move the branching ",
            "into an @deffun function body."
        )
        _reject_model_control_flow(a)
    end
    x
end
# The annotated loops are compiler-owned: the annotation licenses the loop and
# the inliner (`_forward_annotated_loop!`) re-checks the BODY statements itself.
_reject_model_control_flow(x::CanonicalExprV{:plate_loop}) = x
_reject_model_control_flow(x::CanonicalExprV{:scan_block}) = x
_reject_model_control_flow(x::CanonicalExprV{:scan_setup_plate}) = x
# Slice/element assignment (`v[a:b] = …`, `v[i] = …`) is declare-then-fill: the
# indexed LHS forwards to a non-Symbol expr that is never registered in `info`,
# so the backward pass would otherwise die with a raw `KeyError` from the
# OrderedDict. Reject it loudly here (BEFORE `forward!`, model-bodies only — so
# it fires even when the RHS wouldn't resolve, and never touches @deffun bodies,
# which ARE traced forward-only and DO support indexed assignment). §R3.
_reject_model_control_flow(x::AssignmentExpr{<:CanonicalExprV{:getindex}}) = error(
    "Indexed/slice assignment `", x.args[1].args[1], "[…] = …` is not supported in a @slic model ",
    "body — only whole-variable assignment `name = …` is. Declare-then-fill (`v[a:b] = expr`) is ",
    "available only inside an @deffun function body; move it there and call it (e.g. `v = fill_v(…)`)."
)
# An observation samples a data input (or an indexed slice of one), never a name
# the same body defines with `=`. That is what keeps one model source a prior
# simulator: omit the data and `y ~ dist` becomes a draw of `y`, while
# `a = y; a ~ dist` has nothing to draw — `a` is already defined by `y`.
# Checked on the RAW statements so the error names the author's own spelling.
# A plate cell refuses every such name. Model scope (`allow_computed=true`)
# refuses a pure alias (`a = y`, `a = y[i]`) but still accepts observing
# transformed data (`log_y = log(y); log_y ~ …`), the Stan idiom the
# posteriordb ports rely on. Snag plate-observatio-2b5c02f8.
_raw_is_projection(x::Symbol) = true
_raw_is_projection(x::Expr) = x.head === :ref && _raw_is_projection(x.args[1]) &&
    all(i -> i isa Symbol || (i isa Integer && !(i isa Bool)), x.args[2:end])
_raw_is_projection(::Any) = false
_reject_observed_definitions(stmts, where; allow_computed::Bool=false) = begin
    stmts = Any[_undocumented(s) for s in stmts if !(s isa LineNumberNode)]
    defined = Dict{Symbol,Any}()
    for s in stmts
        s isa Expr && s.head === :(=) || continue
        name = _untyped_lhs(s.args[1])
        name isa Symbol && (defined[name] = s.args[2])
    end
    isempty(defined) && return nothing
    for s in stmts
        _is_tilde_stmt(s) || continue
        name = _lhs_root(s.args[2])
        (name isa Symbol && haskey(defined, name)) || continue
        rhs = defined[name]
        projection = _raw_is_projection(rhs)
        projection || !allow_computed || continue
        fix = projection ? "write `$(rhs) ~ …` instead." :
            "observe the data `$name` is computed from instead."
        error(
            "`", s.args[2], " ~ …` observes `", name, "`, which this ", where, " defines as `",
            name, " = ", rhs, "`. An observation must sample the data itself, so that omitting ",
            "the data turns it into a prior draw; a value defined by `=` has nothing to draw — ", fix
        )
    end
    nothing
end
"""
Descends forwards through the expression tree. Basically _always_ returns a StanExpr.
"""
function forward! end
forward!(x::SlicModel; info=StanModel()) = begin
    info, body = _prepare_model_body(x, info)
    _forward_model_body(body; info)
end
_prepare_model_body(x::SlicModel, info) = begin
    info = remake(info; mod=x.mod)
    raw_body = _named_targets(model(x), keys(data(x)); once=true)
    _take_names!(info, data(x), raw_body)
    # A partly missing vector observed whole (`y ~ dist(…)`) takes §14's
    # elementwise rewrite. Every other partly missing value is a series an
    # observed `@scan` reads back (missing_scans.jl); one no scan observes is
    # refused after tracing.
    elementwise = _elementwise_missing_lhs(raw_body)
    missing_vars = _scan_and_register_missing_vars!(data(x), info; only=elementwise)
    series = _register_missing_series!(data(x), info; exclude=keys(missing_vars))
    for (key, value) in pairs(data(x))
        key in keys(missing_vars) && continue   # split vars already registered above
        key in keys(series) && continue
        # A values-free `maybecv(:key)` is no data: `_stan_model` declared it.
        value isa CVMark && info isa StanModel && key in _cv_observations(info) && continue
        maybedata!(info, key, _narrow_complete(value))
    end
    raw_body = _call_inputs(raw_body, info, x.mod)
    _reject_observed_definitions(_block_statements(raw_body), "model";
        allow_computed=true)
    _check_declared_brackets(raw_body)
    raw_body = isempty(missing_vars) ? raw_body : _expand_missing_stmts(raw_body, missing_vars; info)
    raw_body = isempty(series) ? raw_body : _missing_series_prelude(raw_body, series; info)
    mentioned = _syntax_names(_without_closures(raw_body))
    raw_body = _outer_targets(raw_body, Set{Symbol}(n for n in keys(data(x)) if n in mentioned))
    body = canonical(raw_body)
    _reject_model_control_flow(body)
    info, body
end

isexpr(h) = Base.Fix2(isexpr, h)
isexpr(x, h) = false
isexpr(x::CanonicalExpr, h) = head(x) == h
# These are exactly the calls for which the Stan printer supplies a separator.
_uses_probability_bar(name) = endswith(string(name), r"_lu?p[md]f|_l?c?cdf")

# Julia parses y | mu + b*x as (y | mu) + b*x. Rebuild the right side for
# the suggestion only. Leave unrelated calls such as g(a | b) intact.
function _probability_bar_parts(x)
    Meta.isexpr(x, :call) && length(x.args) >= 3 || return nothing
    op = x.args[1]
    op === :| && length(x.args) == 3 && return (x.args[2], x.args[3])
    op isa Symbol && op in (:+, :-, :.+, :.-) || return nothing
    parts = _probability_bar_parts(x.args[2])
    isnothing(parts) && return nothing
    (parts[1], Expr(:call, op, parts[2], x.args[3:end]...))
end

# Catch f(|(y, mu), s) while we still have the original expressions.
function _check_probability_bar(call::Expr)
    args = call.args
    length(args) >= 2 || return
    i = Meta.isexpr(args[2], :parameters) ? 3 : 2
    i <= length(args) || return
    parts = _probability_bar_parts(args[i])
    isnothing(parts) && return
    name = _syntax_name(args[1])
    name isa Symbol && _uses_probability_bar(name) || return
    fixed = Expr(:call, args[1:i-1]..., parts..., args[i+1:end]...)
    error("Use commas in StanBlocks probability calls. Write `", fixed,
          "`. StanBlocks inserts `|` when generating Stan.")
end

Base.@nospecializeinfer canonical(@nospecialize(x)) = x
canonical(x::Expr) = if x.head === :->
    # Lambdas (`(x) -> body`): keep `lhs` and `body` as raw, un-canonicalised
    # AST. `forward!(::CanonicalExprV{:->, ...})` snapshots the raw body for
    # later substitution — `_subst_syms` walks Expr/Symbol, not
    # CanonicalExpr.
    CanonicalExpr(x.head, x.args...)
elseif _annotated_loop(x) !== nothing
    # An annotated loop's argument stays raw too: the inliner's pre-pass
    # classifies its statements syntactically.
    kind = _annotated_loop(x)
    args = Any[a for a in x.args[3:end] if !(a isa LineNumberNode)]
    length(args) == 1 || error(
        "`@", kind, "` takes exactly one argument (",
        kind === :plate ? "`@plate for i in 1:N … end`" : "`@scan begin <setup>; for i in lo:hi … end end`",
        "), got ", length(args), "."
    )
    CanonicalExpr(kind === :plate ? :plate_loop : :scan_block, args[1])
elseif x.head === :scan_setup_plate
    # A scan's setup `@plate for` (forward.jl `_scan_setup_plate`): the RAW loop
    # for the inliner, and the scan's arrays it fills.
    CanonicalExpr(:scan_setup_plate, x.args...)
elseif x.head === :do
    # `f(args) do x; body end` parses to `Expr(:do, Expr(:call, f, args...),
    # Expr(:->, Expr(:tuple, x), body))`. Desugar to the equivalent
    # `f((x) -> body, args...)` by injecting the lambda as the call's first
    # positional arg, then re-canonicalise.
    @assert length(x.args) == 2 "canonical(:do): expected 2 args (call, lambda), got $(length(x.args))."
    call_expr, lambda = x.args
    @assert Meta.isexpr(call_expr, :call) "canonical(:do): first arg must be a `:call` Expr, got `$call_expr`."
    @assert Meta.isexpr(lambda, :->) "canonical(:do): second arg must be a `:->` lambda Expr, got `$lambda`."
    canonical(Expr(:call, call_expr.args[1], lambda, call_expr.args[2:end]...))
elseif x.head === :if && length(x.args) == 3 &&
        !Meta.isexpr(x.args[2], :block) && !Meta.isexpr(x.args[3], :block)
    # Ternary conditional EXPRESSION `cond ? a : b`. Julia parses this to the
    # same `Expr(:if, …)` as an `if`-STATEMENT, but a ternary's branches are
    # bare VALUES whereas a statement's are `:block`s. Route the value form to
    # its own `:ternary` head so it lowers to Stan's `cond ? a : b` operator
    # (`show`/`tracetype`/`forward!` for `TernaryExpr`), instead of being
    # (mis)handled as block-bodied control flow — which crashed in `show`
    # while formatting the "tracetype not defined" rejection.
    CanonicalExpr(:ternary, canonical.(x.args)...)
else
    x.head === :call && _check_probability_bar(x)
    x.head === :call && Meta.isexpr(x.args[1], :block) &&
        error("A block of several statements is called here. Give the function in it a name first, and call that.")
    CanonicalExpr(x.head, canonical.(x.args)...)
end
# `m = if c; a; else b end` binds the value of the branch that runs. Stan has no
# `if` expression, so the assignment moves into the tail of every branch,
# `if c; m = a; else m = b end`, the way `ensure_xreturn` (functions.jl) moves a
# `return`. A `@deffun` body then declares `m` once before the `if`, because
# later code reads it (`_forward_if!`, forward.jl). Before 0.2.115 the `if`
# itself reached the assignment and failed with "tracetype not defined for
# m = if(...)" (todo `0cqahac`). The ternary `cond ? a : b` has its own head and
# stays an expression.
canonical(x::AssignmentExpr{<:Any,<:IfExpr}) =
    _is_assign_target(x.args[1]) ? _assign_branches(x.args[1], x.args[2]) : x
# A variable, typed variable, element or tuple of them; never a method
# definition's `f(x) = if …`.
_is_assign_target(::Symbol) = true
_is_assign_target(x::DeclExpr) = x.args[1] isa Symbol
_is_assign_target(::Union{CanonicalExprV{:getindex},TupleExpr}) = true
_is_assign_target(_) = false
_assign_branches(lhs, x::Union{IfExpr,ElseIfExpr}) = begin
    length(x.args) == 3 || error(
        "`", lhs, " = if … end` has no `else` branch, so it has no value when the condition is ",
        "false (Julia gives `nothing`). Add an `else` branch with the value to assign.")
    remake(x, x.args[1], _assign_branch(lhs, x.args[2]), _assign_branch(lhs, x.args[3]))
end
_assign_branch(lhs, x::Union{IfExpr,ElseIfExpr}) = _assign_branches(lhs, x)
_assign_branch(lhs, x::BlockExpr) = begin
    i = findlast(a -> !(a isa LineNumberNode), x.args)
    i === nothing && error(
        "`", lhs, " = if … end` has an empty branch, which has no value (Julia gives `nothing`). ",
        "End every branch with the value to assign.")
    CanonicalExpr(:block, x.args[1:i-1]..., _assign_tail(lhs, x.args[i])..., x.args[i+1:end]...)
end
_assign_branch(lhs, x) = CanonicalExpr(:block, _assign_tail(lhs, x)...)
# The statements a branch ends with, given its value `v`, in place of `v`.
_assign_tail(lhs, v) = Any[CanonicalExpr(:(=), lhs, v)]
_assign_tail(lhs, v::BlockExpr) = Any[_assign_branch(lhs, v)]
# A nested `if` assigns in its own branches (`_assign_branches` via `canonical`).
_assign_tail(lhs, v::Union{IfExpr,ElseIfExpr}) = Any[_assign_branches(lhs, v)]
# A branch that leaves, or stops the program, has no value to assign.
_assign_tail(lhs, v::Union{ReturnExpr,BreakExpr,ContinueExpr,CanonicalExprV{:reject},CanonicalExprV{:fatal_error}}) = Any[v]
# An assignment's value is the value it assigns: `m = if c; t = f(x) … end`
# binds `t`, then `m` from it.
_assign_tail(lhs, v::Union{AssignmentExpr,UpdatingExpr}) = Any[v, CanonicalExpr(:(=), lhs, _assigned_ref(v.args[1]))]
_assigned_ref(x::DeclExpr) = x.args[1]
_assigned_ref(x) = x
_assign_tail(lhs, v::Union{ForExpr,WhileExpr}) = error(
    "`", lhs, " = if … end`: a branch ends with a `", _control_flow_kind(v), "` loop, whose value is ",
    "`nothing` in Julia. End every branch with the value to assign.")
ensure_kw(x::CanonicalExprV{:kw}) = x
ensure_kw(x::Symbol) = CanonicalExpr(:kw, x, x)
ensure_kw(x::CanonicalExprV{:.}) = CanonicalExpr(:kw, kw_name(x), x)
kw_name(x::CanonicalExprV{:.}) = kw_name(x.args[2])
kw_name(x::QuoteNode) = x.value
canonical(x::CanonicalExprV{:parameters}) = if all(isexpr(:kw), x.args)
    x
else
    CanonicalExpr(x.head, ensure_kw.(x.args)...)
end
Base.@nospecializeinfer canonical(@nospecialize(x::CanonicalExprV{:call})) = begin
    f = broadcast_callee(x.args[1])
    args = []
    kwargs = []
    for i in 2:length(x.args)
        arg = x.args[i]
        if isexpr(arg, :parameters)
            @assert all(isexpr(:kw), arg.args) "canonical(:call): `:parameters` block must contain only `:kw` entries, got `$(arg.args)`."
            for argi in arg.args
                push!(kwargs, argi.args[1]=>argi.args[2])
            end
        elseif isexpr(arg, :kw) 
            push!(kwargs, arg.args[1]=>arg.args[2])
        else
            push!(args, arg)
        end
    end
    CanonicalExpr(f, args...; kwargs...)
end
canonical(x::CanonicalExprV{:tuple}) = begin
    @assert length(x.args) > 0 "canonical(:tuple): empty tuple expression `$x`."
    if any(Base.Fix2(isexpr, :parameters), x.args)
        @assert length(x.args) == 1 "canonical(:tuple): a `:parameters`-bearing tuple must have exactly one arg (the parameters block), got $(length(x.args)) in `$x`."
        @assert all(isexpr(:kw), x.args[1].args) "canonical(:tuple): named-tuple parameters block must contain only `:kw` entries, got `$(x.args[1].args)`."
        CanonicalExpr(:nt, x.args[1].args...)
    else
        x
    end
end
canonical(x::CanonicalExprV{:macrocall}) = begin
    @assert _syntax_name(x.args[1]) === Symbol("@doc") "canonical(:macrocall): only `@doc` macrocalls are supported in SLIC bodies, got `$(x.args[1])`."
    CanonicalExpr(:document, x.args[3:4]...)
end
canonical(x::CanonicalExprV{Symbol("'")}) = CanonicalExpr(:adjoint, x.args...)
canonical(x::CanonicalExprV{:ref}) = CanonicalExpr(:getindex, x.args...)
# Broadcasting operators in `@slic` / `@deffun` bodies. Julia's dotted operators
# all denote element-wise ops; `broadcast_callee` rewrites the call's callee
# symbol so each transpiles to valid Stan, and raises a descriptive error for
# any dotted operator that is not (yet) handled:
#   `.+` / `.-`        -> plain `+` / `-`  — Stan's `+`/`-` already broadcast
#                         scalars over vectors/matrices; there is no dotted form.
#   `.*` / `./` / `.^` / `.÷` -> `Base.BroadcastFunction` — Stan's arithmetic is
#                         matrix-oriented, so element-wise variants need this form.
# Resolved once, at the `:call` canonicalization site, so adding a broadcast
# operator is one more entry below.
broadcast_callee(f) = f
broadcast_callee(f::Symbol) = broadcast_callee(f, Val(f))
broadcast_callee(::Symbol, ::Val{Symbol(".+")}) = +
broadcast_callee(::Symbol, ::Val{Symbol(".-")}) = -
# Element-wise comparisons on scalar arrays produce a 0/1 `array[] int` mask (via
# the generalised `jbroadcasted` loop, whose container inference sees the
# `(anything,anything)=>int` comparison tracetype and stays int). Stan has no
# native element-wise comparison operator on arrays, so — like `.÷` — these route
# through `Base.BroadcastFunction`; the mask feeds `findall(...)` to derive a
# transformed-data integer index array (`y[findall(cmt .== 1)]`).
for op in (:*, :/, :^, :÷, :(==), :(!=), :<, :<=, :>, :>=)
    @eval broadcast_callee(::Symbol, ::Val{$(QuoteNode(Symbol(:., op)))}) = Base.BroadcastFunction($op)
end
broadcast_callee(f::Symbol, ::Val) = begin
    s = string(f)
    if startswith(s, '.') && length(s) > 1 && s != ".."
        error(
            "SLIC: broadcast operator `$f` is not supported in `@slic`/`@deffun` bodies. " *
            "Supported broadcast operators: `.+` `.-` `.*` `./` `.^` `.÷`. " *
            "Stan's plain `+`, `-`, `*` already broadcast scalars over vectors/matrices, " *
            "so a non-dotted operator is often what you want. To add support for `$f`, " *
            "define a matching `broadcast_callee(::Symbol, ::Val{Symbol(\"$s\")})` method in tracing.jl."
        )
    end
    f
end
pretty_type_expr(T::Symbol) = string(T)
pretty_type_expr(ref::CanonicalExprV{:getindex}) = string(ref.args[1], "[", join(ref.args[2:end], ", "), "]")

_get_lnn(info) = _deref_lnn(_current_lnn(info))
_deref_lnn(r::Ref) = r[]
_deref_lnn(_) = nothing
_push_expr!(info, x) = (s = _expr_stack(info); isnothing(s) || push!(s, (x, _get_lnn(info))); nothing)
_pop_expr!(info) = (s = _expr_stack(info); isnothing(s) || pop!(s); nothing)

forwards!(x; info) = Any[forward!(x; info)]
forwards!(x::SplatExpr; info) = Any[forward!(x.args[1]; info)...]
forward!(x; info) = error("forward! not defined for value `$x` of type `$(typeof(x))` — no method matches a more specific signature.")
forward!(;info) = x->forward!(x; info)
# Argument tuples differ in concrete type per call shape: fold them through one
# `Any` buffer, not `mapreduce(vcat)`, which compiled per tuple and element type
# (snag `stanblocks-trans-f759fe4f`).
Base.@nospecializeinfer forward!(@nospecialize(x::Tuple); info) = begin
    out = Any[]
    for xi in x
        append!(out, forwards!(xi; info))
    end
    (out...,)
end
forward!(x::Union{Tuple,NamedTuple,Vector,Base.Pairs}; info) = map(forward!(;info), x)
forward!(::Nothing; info) = nothing
# Wrap string literals as StanExprs so they can be passed as args to
# Stan functions like `reject` / `print` and survive `tracetype`'s
# `center_type(type(arg))` walk. Renders quoted at emission time.
forward!(x::AbstractString; info) = stan_expr(x, x; qual=:data)
forward!(x::LineNumberNode; info) = (_set_lnn!(_current_lnn(info), x); x)
_set_lnn!(r::Ref, x) = (r[] = x; nothing)
_set_lnn!(_, _) = nothing
forward!(x::QuoteNode; info) = x.value
# A numeric literal is data; a built-in `Irrational` is its `Float64` value
# (`_literal_expr`, shared with `stan_call`).
forward!(x::Number; info) = _literal_expr(x)
get_module(info::StanModel) = get(info.meta, :mod, Main)
get_module(info::AbstractDict) = get(info, :__mod__, Main)
get_module(info::NamedTuple) = get(info, :__mod__, Main)
get_module(info::SubModel) = get_module(parent(info))
# Plate emission installs an explicit promotion context while re-tracing its
# compiler-owned loop.  The forward layer adds the StanModel/SubModel method;
# this floor keeps ordinary symbol resolution independent of that feature.
_plate_promoted_reference(x, info) = nothing
# A module-level binding whose type SLIC deliberately does not resolve in a
# model / `@deffun` body. Only `Function` / `SlicModel` / `SubmodelFn` /
# built-in `Irrational` (π, ℯ, …) bindings resolve to a value; a plain numeric
# `const` does NOT — user decision `3bbtrv` ("only pi and e or other built in
# constants"), so there is intentionally no `::Number` resolution. Keep that
# rejection loud AND actionable (cf. `eccfc8a` for `pi()`): name the type, the
# rule, and — for a number — the supported named-constant idiom.
_unresolved_module_binding_error(x, mod, Mx) = begin
    base = "Found `$x` in $(mod) of type $(typeof(Mx)); an @slic/@deffun body " *
           "resolves only Function / SlicModel / ValueFamily / ValueUDF / " *
           "built-in Irrational (π, ℯ, …) " *
           "module bindings — a $(typeof(Mx)) does not (deliberate; StanBlocks " *
           "decision `3bbtrv`)."
    Mx isa Number || return base
    tystr = Mx isa Integer ? "int" : "real"
    base * " To reuse a named numeric constant, inline the literal, use a Julia " *
           "`Irrational`, or define a zero-arg Stan function and call it: " *
           "`@deffun $(x)()::$(tystr) = $(Mx)` then `$(x)()`."
end
forward!(x::Symbol; info) = _forward_symbol(x, info, false)
# A name in CALLEE position (a call head, or the family slot of a distribution
# HOF such as `restricted(beta, 2, 2)`) names something to call, so only a
# binding that can be called answers it. Stan has no function-valued variables,
# and stanc keeps a variable apart from the function of the same name
# (`real beta; … beta ~ beta(2, 2); phi ~ beta(2, 2);` compiles). So in callee
# position a data input, local or parameter does not shadow the builtin, module
# function or sub-model of its name, and a later `~` statement is never demanded:
# its sampled value is not callable either. Without that, `beta ~ beta(2, 2)`
# found its own, still-tracing parameter in its call head and failed as a
# dependency cycle (snag `parameter-named-c73ee917`).
_forward_callee(x::Symbol, info) = _forward_symbol(x, info, true)
# The family slot of a distribution HOF looks up a callee the same way, but a
# name with no callable of its own reads as a value there, demanded like any
# other read, so the HOF's own check still rejects it: `censored(mu; lower=lo)`
# reports that it expected a base distribution function token.
_forward_family_slot(x::Symbol, info) = _forward_symbol(x, info, true; value_fallback=true)
_forward_family_slot(x, info) = _forward_head(x, info)
# Function tokens, closures and type tokens can be called; an `anything`-typed
# binding is not known to be a value. Every other Stan type is a value.
_uncallable_value(v::StanExpr{<:Any,<:StanType}) = begin
    T = center_type(v)
    !(T === types.anything || T <: types.func || T <: types.closure || T <: types.tokenof)
end
_uncallable_value(_) = false
_uncallable_callee_error(x, v, mod) = string(
    "`", x, "` is a ", type(v), " value here and cannot be called. A call head names a ",
    "function, a distribution family or a sub-model, and no function `", x, "` exists ",
    "(builtin, ", mod, " or Main).")
# The same for a value that is computed where it is called, such as `(a + b)(v)`. Its Stan code would
# be `(v)`, without the value.
_check_computed_callee(x, callee) = nothing
_check_computed_callee(::Union{Symbol,GlobalRef}, callee::StanExpr) = nothing
_check_computed_callee(x, callee::StanExpr) = begin
    T = center_type(callee)
    chosen = T <: types.func && !hasproperty(type(callee).info, :value)
    chosen || T === types.anything || _uncallable_value(callee) || return nothing
    error("`", expr(callee), "` is called here, but it is ", chosen ? "one of several functions, and Stan has no variables that hold one. Call each of them, as in `c ? f(v) : g(v)`." :
        string(T === types.anything ? "not known to be a function" : string("a ", type(callee), " value"), ". Call a function by its name, or a closure `v -> …`."))
end
_forward_symbol(x::Symbol, info, callee::Bool; value_fallback::Bool=false) = begin
    # A value binding skipped in callee position, named if nothing callable is found.
    uncallable = nothing
    # A ragged plate logical cell has no dense top-level declaration: the emit
    # context maps it straight to a certified flat-memory slice. Consult that
    # context before ordinary scope lookup so such logical names can resolve
    # while the compiler-owned loop is being traced.
    promoted = _plate_promoted_reference(x, info)
    if promoted !== nothing
        callee && _uncallable_value(promoted) ? (uncallable = promoted) : return promoted
    end
    _resolve_submodel_input!(info, x)
    if x in keys(info)
        value = info[x]
        if callee && _uncallable_value(value)
            uncallable = value
        else
            # Only a successful lookup in the root scope counts. A child
            # can read a different binding under the same local name.
            if info isa StanModel
                pending = get(meta(info), :_pending_rebinds, nothing)
                pending === nothing || delete!(pending, x)
            end
            return _check_refused(_with_later_values(value; info))
        end
    end
    if !callee
        parameter = _forward_parameter_reference(x, info)
        parameter === nothing || return parameter
    end
    mod = get_module(info)
    # A call asks for one's own function once its arguments are known (`forward!`).
    own = callee ? nothing : _own_deffun(x, mod)
    own === nothing || return forward!(own; info)
    # So a callee that is still a plain name means Stan's, also under a name of Base's (`length`).
    (_is_builtin_name(x) || callee && _own_deffun(x, mod; reject=false) !== nothing) && return forward!(getproperty(builtin, x); info)
    if isdefined(mod, x)
        Mx = getproperty(mod, x)
        rv = _forward_module_value(Mx, info)
        rv === nothing && error(_unresolved_module_binding_error(x, mod, Mx))
        return rv
    end
    if mod !== Main && isdefined(Main, x)
        Mx = getproperty(Main, x)
        rv = _forward_module_value(Mx, info)
        rv === nothing && error(_unresolved_module_binding_error(x, Main, Mx))
        return rv
    end
    callee && value_fallback && return _forward_symbol(x, info, false)
    uncallable === nothing || error(_uncallable_callee_error(x, uncallable, mod))
    _is_resultless_plate(info, x) && error(
        "`$(x)` names a plate whose cell collects no result: its do-block ends in a ",
        "`~`/`=` statement or `nothing`, so `$(x)` is not bound. End the cell with the ",
        "value to collect (for example its cell parameter).")
    _is_cv_observation(x; info) && error(_cv_values_read_error(x; info))
    returnless = _returnless_call(info, x)
    returnless === nothing || error(_returnless_read_error(returnless))
    error("Could not find $(x) in model, builtin, $(mod) or Main!", _branch_local_hint(x; info))
end
