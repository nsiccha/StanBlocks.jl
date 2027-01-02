# The SLIC value a module-level binding `v` stands for, or `nothing` when a model
# cannot name it. Functions, sub-models and Julia's built-in constants (π, ℯ, …,
# all `Irrational`s) are values. An arbitrary module-level number is not (user
# decision `3bbtrv`): a bare `const X = 2.5` read in a model errors loudly at
# `forward!(::Symbol)`. Types and value families add their own methods, after the
# files that define them (closures.jl, valuefamily.jl): a `@usertype` type lives in
# the user's module as an abstract type `<: types.anything` and reads as a type
# token (`vector`, `real`), so its constructor call dispatches on the usertype.
_resolve_module_value(v::Union{Function,SlicModel,SubmodelFn,Irrational}) = v
_resolve_module_value(_) = nothing
# That value as a reference forwards to. A sub-model stays an untraced callee,
# which `stan_expr(::CanonicalExpr{<:Union{SlicModel,SubmodelFn}})` embeds.
_forward_module_value(v, info) = begin
    value = _resolve_module_value(v)
    value === nothing || value isa Union{SlicModel,SubmodelFn} ? value : forward!(value; info)
end
# A call head can be a Julia FUNCTION VALUE instead of a name: a producer that
# splices the evaluated callable into the body (BRM's model scope builds
# `Expr(:call, f, args...)`), or an interpolated `$(f)`. Where StanBlocks
# provides that function as one of its own builtins, `_slic_callable` names the
# builtin, so the value traces exactly like the name (`Statistics.mean` ↦
# `builtin.mean`). The mapping methods live beside the builtins (builtin.jl);
# any other function is its own SLIC callable.
_slic_callable(f::Function) = f
forward!(x::Function; info) = stan_expr(_slic_callable(x))
# `macroexpand` (used by `slic_macroexpand`) hygienically resolves all free
# names — including model-scope SLIC variables and SLIC builtins like
# `mean`/`length` — to `GlobalRef(mod, :name)`. Always try SLIC's own
# resolution chain (model → builtin → mod → Main) first so that e.g.
# `mean` resolves to `stan.builtin.mean` (with a registered tracetype),
# not `Statistics.mean` (which `_slic_callable` maps to it). Fall back to the
# GlobalRef's native module only when nothing else matches.
# `_globalref_value` is that lookup, returning the value before it is forwarded,
# so a call head can dispatch on it (`_forward_head(::GlobalRef)` below).
_globalref_value(x::GlobalRef; info, callee::Bool=false) = begin
    rv = _try_symbol_lookup(x.name; info, callee)
    rv === nothing || return rv
    isdefined(x.mod, x.name) || error(
        "Could not resolve $x — not in SLIC scope (model/builtin/mod/Main) and not defined in $(x.mod)."
    )
    getproperty(x.mod, x.name)
end
forward!(x::GlobalRef; info) = (own = _called_own(x); forward!(own === nothing ? _globalref_value(x; info) : own; info))
# `callee=true` is the call-head lookup of `_forward_callee` (tracing.jl): a
# value binding does not shadow a callable, and no later `~` is demanded.
_try_symbol_lookup(x::Symbol; info, callee::Bool=false) = begin
    _resolve_submodel_input!(info, x)
    x in keys(info) && !(callee && _uncallable_value(info[x])) && return info[x]
    if !callee
        parameter = _forward_parameter_reference(x, info)
        parameter === nothing || return parameter
    end
    _is_builtin_name(x) && return getproperty(builtin, x)
    for mod in (get_module(info), Main)
        isdefined(mod, x) || continue
        rv = _resolve_module_value(getproperty(mod, x))
        # Two modules can hold different value families under one name, so a
        # reference to one is read from its own module (`_globalref_value`).
        rv === nothing || rv isa _ValueCallable || return rv
    end
    nothing
end
forward!(x::Union{Colon,StanExpr}; info) = x
_forward_call_kwargs(x::CanonicalExpr, resolved_head, before=Any[]; info, called=resolved_head) = _forward_keywords(x.kwargs, before; info, called)
# A called submodel's keyword bound to a values-free `maybecv` name (a model's
# `y = maybecv(:y)`, or a plate cell's do-block parameter bound to one) has no
# value to pass. It passes the mark instead, so the callee's array of that name
# is unbound there and becomes the draw: an observed `@scan` over `obs` then
# simulates its whole trajectory, as the same scan does at model scope (snag
# `values-free-fore-ae8fef99`).
_forward_call_kwargs(x::CanonicalExpr, resolved_head::SlicModel, before=Any[]; info, called=nothing) =
    _forward_keywords(v -> _forward_submodel_keyword(v; info), x.kwargs, before; info)
_forward_submodel_keyword(v; info) = forward!(v; info)
_forward_submodel_keyword(v::Symbol; info) =
    !(v in keys(info)) && _is_cv_observation(v; info) ?
        _ValuesFreeKeyword(_cv_public_name(v; info)) : forward!(v; info)
# The positional twin of `_forward_call_kwargs`: a head that reads an argument
# before it is traced (a distribution HOF's family slot, lpxf_builtin.jl).
_forward_call_args(x::CanonicalExpr, resolved_head; info, called=resolved_head) = _forward_in_order(x; info, called)
# Julia evaluates arguments from left to right. The statements of an inlined call stand before
# the whole expression, so an argument that reads what a later one changes (`s + g(1.0)` where
# `g` assigns `s`) is held in a variable before them. `called` is the function that gets the arguments (`_given_row`).
_forward_in_order(x::CanonicalExpr; info, called=nothing) = _forward_in_order(x.args; info, called) do i, value, changes
    i == 1 && x isa CanonicalExprV{Symbol(".=")} && return _held_target(value, changes; info)
    held = _held_before(value, changes; info)
    i == 1 && x isa UpdatingExpr && held !== value ?
        _UpdatedTarget(held, _updated_target(x.args[1], value, changes; info)) : held
end
_forward_in_order(args::Tuple; info) = _forward_in_order((_, value, changes) -> _held_before(value, changes; info), args; info)
_forward_in_order(hold, args::Tuple; info, called=nothing) = begin
    traced, counted = Any[], true
    for a in args
        counted &= !(a isa Union{SplatExpr,CanonicalExpr{typeof(_after_spread)}})
        for v in _trace_after!(() -> forwards!(a; info), hold, traced; info)
            push!(traced, _given_row(called, counted ? length(traced) + 1 : 0, v; info))
        end
    end
    Tuple(traced)
end
# Only the first operand always runs. An inlined check in another operand can reject a draw
# even if the call writes nothing, since inlined statements precede the whole expression.
_forward_in_order(x::Union{LogicalAndExpr,LogicalOrExpr,TernaryExpr}; info, called=nothing) = begin
    traced = Any[forwards!(first(x.args); info)...]
    pending, noted = _get_inline_pending(info), _trace_field(info, :changes)
    start = pending === nothing ? 0 : length(pending)
    seen = noted === nothing ? 0 : length(noted)
    for a in Base.tail(x.args)
        append!(traced, forwards!(a; info))
        pending === nothing && continue
        noted !== nothing && length(noted) > seen && error(
            "A call in `&&`, `||` or `a ? b : c` changes `$(noted[seen+1].name)`. Julia runs it only where the ",
            "condition before it asks for it, and Stan code would always run it. Write an `if` statement instead.")
        any(s -> !isempty(_void_calls!(Any[], s)), view(pending, start+1:length(pending))) && error(
            "An inlined call in `&&`, `||` or `a ? b : c` contains a check or print that Stan would run ",
            "even when Julia skips the call. Use an `if` statement or remove `@inline` from the helper.")
        start = length(pending)
    end
    Tuple(traced)
end
_forward_keywords(kwargs::NamedTuple, before; info, called=nothing) = _forward_keywords(v -> forward!(v; info), kwargs, before; info, called)
_forward_keywords(trace, kwargs::NamedTuple, before; info, called=nothing) = begin
    traced = Any[before...]
    n = length(traced)
    hold(_, value, changes) = _held_before(value, changes; info)
    for (name, v) in pairs(kwargs)
        push!(traced, _given_row(called, name, _trace_after!(() -> trace(v), hold, traced; info); info))
    end
    before .= view(traced, 1:n)
    NamedTuple{keys(kwargs)}(Tuple(traced[n+1:end]))
end
# Traces what Julia evaluates after `before`. Where an inlined call in it makes `changes`,
# `hold(i, before[i], changes)` takes the place of `before[i]`, and stands before that call.
_trace_after!(trace, hold, before; info) = begin
    pending, noted = _get_inline_pending(info), _trace_field(info, :changes)
    (pending === nothing || noted === nothing || isempty(before)) && return trace()
    seen, place = length(noted), length(pending)
    traced = trace()
    length(noted) == seen && return traced
    changes = noted[seen+1:end]
    after = splice!(pending, place+1:length(pending))
    _note_row_reads!(before, changes)
    for i in eachindex(before)
        before[i] = hold(i, before[i], changes)
    end
    append!(pending, after)
    traced
end
# Traces `trace(values)`, which reads the values at any time, and once more where a statement in
# it changed what they read. Julia evaluated them before, so they are held then. Only the first
# trace tells what the statements and the calls in them change. `own` holds the names it binds.
# `until(k)` tells how much was noted when `values[k]` is read last, and `seen` what counts of it.
_trace_held(trace, values; info, own=(), until=nothing, seen=(_, changes) -> changes, changed=_reads_changed, hold=(_, v, changes) -> _held_before(v, changes; info)) = begin
    pending, noted = _get_inline_pending(info), _trace_field(info, :changes)
    # What a function gives back is a copy for a loop, so any write counts there (`_called_source`).
    called = map(_is_called_source, values)
    values = map(v -> _is_called_source(v) ? _without_mark(v, :called_source) : v, values)
    (pending === nothing || noted === nothing || isempty(values)) && return trace(values)
    start = length(noted)
    undo! = _undo_trace(info, own)
    traced = trace(values)
    length(noted) == start && return traced
    changes = [seen(k, noted[start+1:(until === nothing ? end : until(k))]) for k in eachindex(values)]
    foreach(_note_row_reads!, values, changes)
    copied(k) = called[k] && any(c -> _reads_value(values[k], c, changes[k]), changes[k])
    any(k -> copied(k) || changed(values[k], changes[k]), eachindex(values)) || return traced
    undo!()
    trace(Any[copied(k) ? _hold_value(expr(values[k]), values[k]; info) : hold(k, values[k], changes[k]) for k in eachindex(values)])
end
# `value`, or a variable that holds it from before the changes. An array that is only written
# into is the same array for who read its name before, and so is the entry `a[1]` of an array of
# vectors, until that gets a new vector (`a[1] = v`). An array of matrices is one array in Julia,
# where `a[1]` is a copy.
_held_before(value, changes; info) = value
_held_before(value::StanExpr, changes; info) = begin
    _reads_changed(value, changes) || return value
    _is_given_row(value) && return _held_row(value, changes; info)
    entry = _array_entry(value)
    entry === nothing && return _hold_value(expr(value), value; info)
    # Only an index of the entry changes, so `a[i]` stays the array's own.
    _replaces(value, entry, changes) || return _held_place(value, changes; info)
    _check_one_array(value, entry, changes)
    _hold_array(value, entry, changes; info)
end
# A function that writes into the row `A[i]` of a matrix gets the row itself in Julia, and any other
# one a copy (functions.jl `_deffun_julia_place`). What it hands the row on to has the same one then.
# So the type of such a row has a mark. With `true`, the row is a place like the entry `a[i]` of an array
# of vectors: it has what is written into the matrix later. With `false`, it is the value from before the
# call. Where another function decides, as one that the call is given, a `_GivenRow` sees while the call
# is traced whether anything writes into the row. Then it is a place, in Julia too. If nothing does, but
# the row is read after another write into the matrix, Julia can have either, so the call stops.
# `called` gets `v` as its argument `at`, or as one after `x...`, where Julia doesn't know the place (`at` is 0).
_given_row(called, at, v; info) = v
_given_row(called::_Called, at, v; info) = begin
    v = _row_in_field(v)
    _holds_row(v) || return v
    mark = _row_mark(called, called.f, at)
    mark === nothing ? v : _map_rows(v, mark; info)
end
# The row that `(; r = A[1], k = 2.0).r` is, as for a function that gives back such a record.
_row_in_field(v) = v
_row_in_field(v::StanExpr) = begin
    _is_field(expr(v)) || return v
    record = _row_in_field(expr(v).args[1])
    expr(record) isa Union{TupleExpr,NamedTupleExpr} || return v
    part = _written_in(record, expr(v).args[2])
    _holds_row(part) ? part : v
end
# `nothing` where the call has no body that is traced with the row.
_row_mark(called, f, at) = nothing
_row_mark(called, f::Function, at) = begin
    _has_inline_body(f) || return nothing
    # A function with a Stan definition has such a body only to fill in defaults, and can't write into an argument.
    noted = something(_noted_places(f), udf_backed(f) ? Set{Any}() : Set{Any}(((0, nothing, :unknown),)))
    any(((place, by, _),) -> (at === 0 ? place !== 0 : place === at) && by === nothing, noted) && return true
    # In Julia, `fs.g(A[1])` asks every function of `fs`.
    called.named && !any(((place, _...),) -> at === 0 || place === at || place === 0, noted) &&
        !Base.invokelatest(_julia_writes_through, f, Val(at)) ? false : _undecided_row!(called, "`$(nameof(f))`")
end
_undecided_row!(called, name) = (push!(called.rows, _GivenRow(name, true, false, nothing)); last(called.rows))
# Ends the call, which knows by now what it writes into.
_close_rows!(called) = foreach(called.rows) do row
    row.open = false
    row.written || row.read === nothing || error(row.read)
end
_row_message(row, v) = string(row.called, " gets the row `", _stan_snippet(v), "` of a matrix and can read it after something else has written into the matrix. ",
    "In Julia, a function gets the row itself if it writes into the row, and else a copy from before the call. Here another function decides that, ",
    "and nothing writes into the row. Give it `1.0 * ", _stan_snippet(v), "` for the row from before the call, or the matrix for the new values.")
_row_mark(v::StanExpr) = get(type(v).info, :given_row, nothing)
_is_given_row(v) = false
_is_given_row(v::StanExpr) = !(_row_mark(v) in (nothing, false)) && _is_row_place(v)
_is_copied_row(v) = v isa StanExpr && _row_mark(v) === false && _is_row_place(v)
# Whether the changes write into the matrix of a row for which nobody has written into the row itself.
_misses_write(v, changes) = begin
    _is_given_row(v) && (row = _row_mark(v)) isa _GivenRow && !row.written || return false
    matrix, seen = _row_matrix(v), _seen_changes(changes)
    entry = _array_entry(matrix)
    any(c -> c.name === _written_variable(matrix) && c.index !== nothing && (!c.replaced || length(c.index) > length(entry)) && _reads_value(v, c, seen), seen)
end
_note_row_reads!(v, changes) = nothing
_note_row_reads!(vs::Union{Tuple,AbstractVector}, changes) = foreach(v -> _note_row_reads!(v, changes), vs)
_note_row_reads!(v::StanExpr, changes) = isempty(changes) || _any_given(v) do p
    _misses_write(p, changes) || return false
    row = _row_mark(p)
    row.open || error(_row_message(row, p))
    row.read = _row_message(row, p)
    false
end
# Notes a write into the target `x` for the rows in it.
_note_row_write!(x) = nothing
_note_row_write!(x::StanExpr) = begin
    _is_copied_row(x) && error("A function writes into its argument `", _stan_snippet(x), "`, a part of an array of numbers that is a copy in Julia here. ",
        "Stan code would change the array. Give the function `1.0 * …` for a value of its own, or the array itself.")
    _is_given_row(x) && _row_mark(x) isa _GivenRow && (_row_mark(x).written = true)
    _note_row_write!(expr(x))
end
_note_row_write!(x::CanonicalExpr) = isempty(x.args) ? nothing :
    isexpr(x, :tuple) || isexpr(x, :nt) || isexpr(x, :parameters) ? foreach(_note_row_write!, x.args) : _note_row_write!(x isa KwExpr ? x.args[2] : x.args[1])
_is_written_out(v) = v isa StanExpr && (expr(v) isa Union{TupleExpr,NamedTupleExpr,KwExpr} || _is_construction(v, types.usertype))
_holds_row(v) = false
# The part `a[1]` of an array of arrays of vectors is an array of its own in Julia, with the vectors of `a` (`_partial_vectors`).
_holds_row(v::StanExpr) = _is_written_out(v) ? any(a -> _holds_row(_part(a)), expr(v).args) :
    _is_row_place(v) && _row_mark(v) === nothing && !_partial_vectors(v)
_map_rows(v, mark; info) = !_holds_row(v) ? v : _is_written_out(v) ? _map_parts(a -> _map_rows(a, mark; info), v; info) : _as_given_row(v, mark)
_as_given_row(v, mark) = StanExpr(expr(v), remake(type(v); given_row=mark))
# What a call gives back is given anew, so `_given_row` asks again.
_without_copied_rows(v; info) = _is_copied_row(v) ? _without_mark(v, :given_row) :
    _is_written_out(v) && any(a -> _has_copied_row(_part(a)), expr(v).args) ? _map_parts(a -> _without_copied_rows(a; info), v; info) : v
_has_copied_row(v) = _is_copied_row(v) || _is_written_out(v) && any(a -> _has_copied_row(_part(a)), expr(v).args)
# The matrix of a row, as a variable or as the entry or field of one, and the indices from there on.
_row_matrix(v) = _array_entry(v) === nothing ? _row_matrix(expr(v).args[1]) : v
_row_index(v) = _array_entry(v) === nothing ? (_row_index(expr(v).args[1])..., expr(v).args[2:end]...) : ()
_held_row(v, changes; info) = begin
    held(x) = _array_entry(x) !== nothing ? _held_before(x, changes; info) :
        _trace_stan_expr(remake(expr(x), held(expr(x).args[1]), map(i -> _held_before(i, changes; info), expr(x).args[2:end])...), info)
    _as_given_row(held(v), _row_mark(v))
end
_check_one_array(value, entry, changes) = (why = _one_array_error(value, entry, changes); why === nothing || error(why))
_one_array_error(value, changes) = (v = _is_given_row(value) ? _row_matrix(value) : value; _one_array_error(v, _array_entry(v), changes))
_one_array_error(value, ::Nothing, changes) = _either_error(value, changes)
_one_array_error(value, entry, changes) = _replaces(value, entry, changes) && _writes_into(value, entry, _seen_changes(changes)) ? string(
    uppercasefirst(_shown_name(_written_variable(value))), " is read before a call or in a loop that can both write into the array and put a ",
    "new one in its place. Julia keeps the old array with what was written into it, and Stan has only one. ",
    "Give the new one another name.") : nothing
# A variable that holds an array while its name gets another one. A write into the variable is
# right then, and noted for who read the name before. Where the name may still have the array, the
# write would be lost.
_hold_array(value, entry, changes; info) = begin
    held, arrays = _hold_source(value; info), _trace_field(info, :held_arrays)
    name = _written_variable(value)
    gone = any(c -> c.name === name && c.replaced && c.certain && !c.old && (c.index === nothing ||
        length(c.index) <= length(entry) && _same_entry(c.index, entry, changes)), changes)
    arrays !== nothing && expr(held) isa Symbol && (arrays[expr(held)] = (name, entry, gone))
    # In a model, only an array that was declared can be written into, and so can the one that holds it.
    now = expr(value) isa Symbol && expr(held) isa Symbol ? _current_variable(value; info) : value
    _is_fill_target(now) && expr(held) in keys(info) || return held
    info[expr(held)] = remake(info[expr(held)]; fresh_decl=true, decl_role=:fill)
end
_check_held_array(name, gone) = gone || error(
    "A function or closure changes an argument that stands for ", _shown_name(name), ", and a call or statement before that ",
    "can put a new one in ", _is_comprehension_name(name) ? "its place" : "the place of $(_shown_name(name))", ". Julia goes on with the old one then, and Stan has only ",
    "the new one. Give the new one another name.")
# How a message calls a variable. The memory of a list of vectors has no name that the user knows.
_shown_name(name) = _is_comprehension_name(name) ? "a vector of a comprehension" : string("`", _plain_local(name), "`")
_held_before(values::Union{Tuple,AbstractVector}, changes; info) = map(v -> _held_before(v, changes; info), values)
_hold_value(x, value; info) = _hold_source(value; info)
# A range is no variable, but its ends are. A field of a named tuple is held under its name.
_hold_value(x::CanonicalExpr{Colon}, value; info) =
    _trace_stan_expr(remake(x, map(a -> a isa StanExpr && !(expr(a) isa Integer) ? _hold_source(a; info) : a, x.args)...), info)
_hold_value(x::KwExpr, value; info) = _trace_stan_expr(remake(x, x.args[1], _hold_source(x.args[2]; info)), info)
# Where `a[i][j] += v` stores: in the entry `a[i]` and at the index that Julia found before `v`,
# but a variable `j` is read again after it. `written` is the target as written, and `x` the traced one.
_updated_target(written, x, changes; info) = something(_variable_key(written; info), written)
_updated_target(written::CanonicalExpr, x::StanExpr{<:CanonicalExpr{typeof(getindex)}}, changes; info) = begin
    args = expr(x).args
    length(written.args) == length(args) || return written
    # Julia reads a plain name `w` in `w[j] += v` again as well, and finds `a[i]` only once.
    expr(args[1]) isa Symbol || _held_target(args[1], changes; info)
    again(w, a) = begin
        _is_plain_name(w) && expr(a) isa Symbol && return w
        # `b[i][j]` of a list `b` is at another place in the memory.
        _is_plain_name(w) && any(c -> c.name === _stan_name(something(_written_variable(w), w); info), changes) &&
            error("The right side of an assignment such as `b[i][j] += f(…)` changes the index `",
            _plain_local(something(_written_variable(w), w)), "`. Assign the result of the call to a variable first.")
        _held_before(a, changes; info)
    end
    remake(written, _held_place(args[1], changes; info), map(again, written.args[2:end], args[2:end])...)
end
# The same for `a[i] .= v`. Where the changes put a new array there, Julia writes into the old one.
_held_target(x, changes; info, why=name -> "An assignment writes into `$name`, and a call on its right side",
        instead="Assign the result of the call to a variable first.") = begin
    name = _written_variable(x)
    entry = _array_entry(x)
    replaced = entry === nothing ? any(c -> c.name === name && c.index === nothing, changes) : _replaces(x, entry, changes)
    replaced && error(
        why(name), " can put a new one in its place. Julia goes on with the old one then, and Stan has only ",
        "the new one. ", instead)
    _held_place(x, changes; info)
end
# The entry `a[i]` that Julia found before the changes, which is no copy of it.
_held_place(x, changes; info, guard=identity) = x
_held_place(x::StanExpr{<:CanonicalExpr{typeof(getindex)}}, changes; info, guard=identity) = begin
    base, index = expr(x).args[1], expr(x).args[2:end]
    hold(i) = guard === identity || !_reads_changed(i, changes) || expr(i) isa Symbol ? _held_before(i, changes; info) : _hold_source(guard(i); info)
    # Vector `i` of a list stays the list's own, so `i` is held and not where it starts and ends.
    i = _is_comprehension_name(expr(base)) ? _group_index(only(index)) : nothing
    i === nothing || return (ends = expr(first(expr(only(index)).args)).args[1];
        now = hold(i); forward!(canonical(:($base[ragged_start($ends, $now):ragged_end($ends, $now)])); info))
    held = _trace_stan_expr(remake(expr(x), _held_place(base, changes; info, guard), map(hold, index)...), info)
    _is_given_row(x) ? _as_given_row(held, _row_mark(x)) : held
end
_reads_changed(value, changes) = false
_reads_changed(values::Union{Tuple,AbstractVector}, changes) = any(v -> _reads_changed(v, changes), values)
_reads_changed(value::StanExpr, changes) = begin
    _is_given_row(value) && return _reads_changed((_row_matrix(value), _row_index(value)...), changes)
    entry = _array_entry(value)
    entry === nothing && return any(c -> _reads_value(value, c, changes), changes)
    _replaces(value, entry, changes) || _reads_changed(entry, changes)
end
# Whether the changes put another array in the place of an entry, or of the array itself, and
# whether they write into it. A write into the array before (`old`) leaves the present one as it is.
_replaces(value, entry, changes) = any(changes) do c
    c.name === _written_variable(value) && c.replaced && !c.old &&
        (c.index === nothing || length(c.index) <= length(entry) && !_other_entry(entry, c.index, changes))
end
_writes_into(value, entry, changes) = any(changes) do c
    c.name === _written_variable(value) && c.index !== nothing &&
        (!c.replaced || length(c.index) > length(entry)) && !_other_entry(entry, c.index, changes)
end
_reads_changed(value::StanExpr{<:KwExpr}, changes) = _reads_changed(expr(value).args[2], changes)
# `(; a = w, b = 2.0)` holds the array `w` itself, so each part counts for itself.
_part(a) = a
_part(a::StanExpr{<:KwExpr}) = expr(a).args[2]
_reads_changed(value::StanExpr{<:Union{TupleExpr,NamedTupleExpr}}, changes) = any(a -> _reads_changed(_part(a), changes), expr(value).args)
_held_before(value::StanExpr{<:Union{TupleExpr,NamedTupleExpr}}, changes; info) = _reads_changed(value, changes) ?
    _trace_stan_expr(remake(expr(value), (_held_part(a, _part(a), changes; info) for a in expr(value).args)...), info) : value
_held_part(a, part, changes; info) = _held_before(part, changes; info)
_held_part(a::StanExpr{<:KwExpr}, part, changes; info) =
    _trace_stan_expr(remake(expr(a), expr(a).args[1], _held_before(part, changes; info)), info)
# Whether a traced expression reads the value of a variable. The size of one stays the same.
_reads_value(x, name) = false
_reads_value(x::Symbol, name) = x === name
_reads_value(x::Expr, name) = _reads_value(x.args, name)
_reads_value(xs::Union{Tuple,AbstractVector}, name) = any(a -> _reads_value(a, name), xs)
_reads_value(x::StanExpr, name) = _reads_value(expr(x), name)
_reads_value(x::CanonicalExpr, name) = !_is_size_call(x) &&
    (_reads_value(x.args, name) || _reads_value(Tuple(values(x.kwargs)), name))
# The same for what a change reaches: a write into `w[2]` leaves `w[1]` as it is.
_reads_value(x, c::_Change, changes) = false
_reads_value(x::Union{Symbol,Expr}, c::_Change, changes) = _reads_value(x, c.name)
_reads_value(xs::Union{Tuple,AbstractVector}, c::_Change, changes) = any(a -> _reads_value(a, c, changes), xs)
_reads_value(x::StanExpr, c::_Change, changes) = _reads_value(expr(x), c, changes)
_reads_value(x::CanonicalExpr, c::_Change, changes) = !_is_size_call(x) &&
    (_reads_value(x.args, c, changes) || _reads_value(Tuple(values(x.kwargs)), c, changes) || head(x) isa Function && _reads_captured(x.args, c, changes))
# A call can read what a closure captured that it was given.
_reads_captured(args, c, changes) = any(args) do f
    any(g -> any(v -> _reads_value(v, c, changes), values(_captures(g))), _closures_in(f))
end
_reads_value(x::CanonicalExpr{typeof(getindex)}, c::_Change, changes) = begin
    base, index, all_indices = x, (), ()
    while base isa CanonicalExpr{typeof(getindex)}
        own = base.args[2:end]
        # `w[2:3][1]` is no entry `[2:3, 1]` of `w`.
        base, index, all_indices = expr(base.args[1]), (own..., (any(_is_slice, own) ? () : index)...), (own..., all_indices...)
    end
    base === c.name && _is_comprehension_name(base) && (index = something(_list_steps(base, base, index), ()))
    base === c.name && c.index !== nothing && _other_entry(index, c.index, changes) || return _reads_value(x.args, c, changes)
    _reads_value(all_indices, c, changes)
end
# A write into a vector of a list leaves its group ends as they are.
_reads_value(x::CanonicalExpr{typeof(getfield)}, c::_Change, changes) =
    !(expr(x.args[1]) === c.name && c.index !== nothing && !isempty(c.index) && !(first(c.index) isa QuoteNode) &&
        center_type(type(x.args[1])) <: RaggedVector && !_is_memory(x)) && invoke(_reads_value, Tuple{CanonicalExpr,_Change,Any}, x, c, changes)
_is_slice(i) = !(i isa Integer)
_is_slice(i::StanExpr) = !(center_type(type(i)) <: types.int && stan_ndim(type(i)) == 0)
_is_size_call(x) = head(x) isa Function && nameof(head(x)) in _SIZE_CALLS
const _SIZE_CALLS = (:length, :size, :num_elements, :rows, :cols, :dims, :eachindex, :axes, :_array_entries)
# The index of the entry `a[i]` that is the array's own, `()` for an array itself, and `nothing`
# for a value. The field `p.a` of a named tuple is such an entry too, and so is `p[1]`. In
# `a[1][2]` of an array of arrays, `a[1]` is only the way to an entry (not `whole`).
_array_entry(x, whole=true) = nothing
_array_entry(x::StanExpr, whole=true) = expr(x) isa Symbol ? () : _array_entry(expr(x), whole)
_array_entry(x::CanonicalExpr{typeof(getfield)}, whole=true) = _field_entry(x)
_field_entry(x) = (around = _array_entry(x.args[1]); around === nothing ? nothing : _is_memory(x) ? around : (around..., _field_step(x)))
# The memory of a list of vectors has its vectors, so it is no entry of its own beside `b[1]`.
_is_memory(x) = center_type(type(x.args[1])) <: RaggedVector && expr(x.args[2]) == 1
_field_step(x) = (T = type(x.args[1]); k = expr(x.args[2]); center_type(T) <: types.ntup ? QuoteNode(keys(T.info.arg_types)[k]) : k)
_is_field(x) = false
_is_field(x::CanonicalExpr{typeof(getfield)}) = true
_is_field(x::CanonicalExpr{typeof(getindex)}) = (T = type(x.args[1]); length(x.args) == 2 && stan_ndim(T) == 0 &&
    center_type(T) <: types.tup && !(center_type(T) <: types.usertype) && expr(x.args[2]) isa Integer)
# Whether a read gives a field of a tuple or a whole entry of an array, not a slice or a number.
_is_part(x, whole=true) = begin
    _is_field(x) && return true
    head(x) === getindex || return false
    left = l_ndim(type(x.args[1])) - (length(x.args) - 1)
    (whole ? left == 0 : left >= 0) && center_type(type(x.args[1])) <: types.any_vector &&
        all(i -> center_type(type(i)) <: types.int && stan_ndim(type(i)) == 0, x.args[2:end])
end
_array_entry(x::CanonicalExpr{typeof(getindex)}, whole=true) = begin
    _is_field(x) && return _field_entry(x)
    vector = _list_vector(x)
    if vector !== nothing
        around = _array_entry(x.args[1], false)
        return around === nothing ? nothing : (around..., vector)
    end
    _is_part(x, whole) || return nothing
    around = _array_entry(x.args[1], false)
    around === nothing ? nothing : (around..., x.args[2:end]...)
end
# The `i` of vector `i` in a list of vectors, which is the list's own like `a[i]` of an array. Stan
# code has it as a slice of the memory that a comprehension filled, or reads it by a function.
_list_vector(x) = begin
    length(x.args) == 2 || return nothing
    list, i = x.args
    _is_comprehension_name(expr(list)) && return _group_index(i)
    center_type(type(list)) <: RaggedVector && !_is_slice(i) ? i : nothing
end
_group_index(i) = nothing
_group_index(i::StanExpr) = _is_group_span(i) ? expr(first(expr(i).args)).args[2] : nothing
_group_index(i::Expr) = i.head === :call && length(i.args) == 3 && i.args[1] in (:Colon, :(:)) && Meta.isexpr(i.args[2], :call, 3) &&
    i.args[2].args[1] === :ragged_start ? i.args[2].args[3] : nothing
# Where a write into a list goes: `b[1][2] = z` has the steps `1` and `2`, and `w[2] = z` too if `w`
# is vector 1 of the memory. Nobody can tell the vector from a place in the memory itself.
_list_steps(name, memory, index) = begin
    (index === nothing || isempty(index) || name !== memory || !_is_comprehension_name(memory)) && return index
    i = _group_index(first(index))
    i === nothing ? nothing : (i, Base.tail(index)...)
end
# Two entries are others for certain where their indices tell: `1` and `2`, `3` and `1:2`, or `i`
# and `i - 1` where nothing changes `i`.
_other_entry(I, J, changes) = any(zip(I, J)) do (i, j)
    (a, m), (b, n) = _entry_span(i), _entry_span(j)
    a === b && isdisjoint(m, n) && _keeps_index(a, changes)
end
_entry_span(x) = ((a, m) = _entry_offset(x); (a, (m,)))
_entry_span(x::StanExpr) = _entry_span(expr(x))
_entry_span(x::CanonicalExpr{Colon}) = begin
    (a, m), (b, n) = map(_entry_offset, x.args)
    a === b ? (a, m:n) : (x, (0,))
end
_keeps_index(a, changes) = false
_keeps_index(::Union{Nothing,Val}, changes) = true
_keeps_index(a::Symbol, changes) = !any(c -> c.name === a, changes)
# An index as a variable and a number, `(:i, -1)` for `i - 1` and `(nothing, 2)` for `2`.
_entry_offset(x) = (x, 0)
_entry_offset(x::Integer) = (nothing, Int(x))
_entry_offset(x::QuoteNode) = (Val(:field), x.value)
_entry_offset(x::StanExpr) = _entry_offset(expr(x))
_entry_offset(x::Expr) = x.head === :call ? _entry_offset(x, x.args[1], x.args[2:end]) : (x, 0)
_entry_offset(x::CanonicalExpr) = _entry_offset(x, head(x), x.args)
_entry_offset(x, f, args) = begin
    (f in (+, :+) || f in (-, :-)) && length(args) == 2 || return (x, 0)
    (a, m), (b, n) = map(_entry_offset, args)
    b === nothing ? (a, f in (+, :+) ? m + n : m - n) : (x, 0)
end
# Whether two entries, or an entry and one around it, are the same for certain.
_same_entry(I, J, changes) = all(zip(I, J)) do (i, j)
    (a, m), (b, n) = _entry_offset(i), _entry_offset(j)
    a === b && m == n && _keeps_index(a, changes)
end
# The changes without the writes that only reach what a statement above them put there: after
# `w = 2.0 * w`, `w[1] = z` writes into the new array, and so does `a[1][2] = z` after `a[1] = v`.
_seen_changes(changes) = [c for (k, c) in enumerate(changes) if c.index === nothing || c.old || !any(1:k-1) do i
    b = changes[i]
    b.name === c.name && b.replaced && b.certain && !b.old && (b.index === nothing ||
        length(b.index) <= length(c.index) && _same_entry(b.index, c.index, view(changes, i+1:k-1)))
end]
# Notes what a statement changes, once it is traced. A call in it has noted its own changes then.
_note_statement!(x; info) = nothing
_refuse_given_back_write(name) = error(
    "A function or closure writes into the result of a function, which can be `", name, "` itself. ",
    "Julia would change `", name, "` too, and Stan code has a copy. Give it `1.0 * …` for a value of its own, or `", name, "` itself.")
_note_statement!(x::CanonicalExpr; info) = begin
    noted, f = _trace_field(info, :changes), head(x)
    noted !== nothing && f isa Symbol && _udf_assign_head(f) && !isempty(x.args) || return
    acc = _changed_names!(_no_changes(), Expr(f, _statement_syntax(x.args[1]), nothing))
    _note_row_write!(x.args[1])
    arrays, given_back = _trace_field(info, :held_arrays), _trace_field(info, :given_back)
    note(n, steps, replaced) = begin
        name = steps === nothing ? _stan_name(n; info) : _written_name(n; info)
        index = _list_steps(n, name, steps)
        # A place in the memory of a list can be in any of its vectors.
        steps !== nothing && index === nothing && ((index, replaced) = ((), false))
        # Julia writes into copies where a comprehension has made the array.
        index === nothing || _is_comprehension_name(name) || isempty(get(given_back, name, ())) || _refuse_given_back_write(_plain_local(first(first(given_back[name]))))
        if haskey(arrays, name)
            origin, entry, gone = arrays[name]
            _check_held_array(origin, gone)
            index === nothing || push!(noted, _Change(origin, (entry..., index...), replaced, true, false, true))
        end
        handed = replaced && any(_trace_field(info, :assigned_arguments)) do (argument, entry)
            at = something(index, ())
            name === argument && length(at) == length(entry) && _same_entry(at, entry, ())
        end
        push!(noted, _Change(name, index, replaced, true, handed, false))
        _is_model_decl_scope(info) && (index !== nothing || name in _trace_field(info, :reassigned)) && _new_version!(name; info)
    end
    foreach(n -> note(n, nothing, true), acc.assigned)
    foreach(((n, index, replaced),) -> note(n, Tuple(index), replaced), acc.stores)
    nothing
end
_new_version!(name; info) = (_trace_field(info, :versions)[name] = _version(name; info) + 1; nothing)
# `h = mk(s)` binds a closure that holds the `s` that `mk` got (closures.jl `_given_captures`). Before
# a statement changes `s`, the value goes into a variable, and `h` reads that from then on. Whether
# `h` is called afterwards only shows later, so each such value is held, and those that nothing
# reads are dropped again (`_drop_unread`). For the same reason a closure whose value Stan code
# can't hold stops where it is called (`_Refused`).
#
# The names of these closures in the scope of `info`, and what each of them reads.
struct _GivenClosures
    names::Vector{Symbol}
    inputs::Set{Symbol}
    reads::Dict{Symbol,Tuple{Any,Set{Symbol}}}
end
# Where the names of `info` are kept, which is the same object in all of a function.
_bindings(info) = info
_bindings(info::StanModel) = vars(info)
_bindings(info::SubModel) = locals(info)
_given_closures(info) = begin
    context = _trace_context(info)
    context === nothing ? nothing : get(context.given_closures, _bindings(info), nothing)
end
_note_closure!(name; info, input=false) = begin
    context = _trace_context(info)
    context === nothing && return
    closures = get!(() -> _GivenClosures(Symbol[], Set{Symbol}(), Dict{Symbol,Tuple{Any,Set{Symbol}}}()), context.given_closures, _bindings(info))
    name in closures.names || push!(closures.names, name)
    input && push!(closures.inputs, name)
    nothing
end
# A submodel reads what it was given as the caller wrote it, `f` as a closure that holds `w[1]` and
# `v` as `w[1]` itself. Julia has computed that before the submodel's first statement, so it is held
# like what a closure was given.
_note_input!(info::SubModel, name) = info[name] isa StanExpr && _note_closure!(name; info, input=true)
_is_input(name; info) = _is_input(name, info)
_is_input(name, info) = false
_is_input(name, info::SubModel) = (closures = _given_closures(info); closures !== nothing && name in closures.inputs)
# Binds the name `n` of a closure or an input to its value as it is now. An input is no variable of
# the submodel. Even if the caller has an `r_f`, the input `f` of `r` has no name of its own there.
_set_given!(info, n, value) = (info[n] = value)
_set_given!(info::SubModel, n, value) = _is_input(n, info) ? (locals(info)[n] = value) : (info[n] = value)
_held_parts(v) = _is_whole(v) ? (v,) : _given_parts(v)
_closure_count(info) = (closures = _given_closures(info); closures === nothing ? 0 : length(closures.names))
# Forgets those that came after the first `count`.
_forget_closures!(count; info) = begin
    _closure_count(info) > count || return
    closures = _given_closures(info)
    setdiff!(closures.inputs, view(closures.names, count+1:length(closures.names)))
    resize!(closures.names, count)
    nothing
end
# Those closures as they are now.
_given_now(info) = (closures = _given_closures(info); closures === nothing ? Pair{Symbol,Any}[] :
    Pair{Symbol,Any}[n => info[n] for n in closures.names if n in keys(info)])
# Those of them that hold something which the changes reach.
_closures_changed(changes; info, count=nothing) = begin
    closures = isempty(changes) ? nothing : _given_closures(info)
    closures === nothing && return Symbol[]
    arrays, given_back = _trace_field(info, :held_arrays), _trace_field(info, :given_back)
    names = closures.names
    filter(count === nothing ? names : view(names, 1:min(count, length(names)))) do n
        n in keys(info) || return false
        value = info[n]
        known = get(closures.reads, n, nothing)
        if known === nothing || known[1] !== value
            read = _names_in!(Set{Symbol}(), _held_parts(value))
            behind = Symbol[first(a) for r in read for a in get(given_back, r, ())]
            known = closures.reads[n] = (value, union!(read, (arrays[r][1] for r in read if haskey(arrays, r) && !arrays[r][3]), behind))
        end
        any(c -> c.name in known[2], changes) && (_given_changed(value, changes) ||
            _any_given(v -> _maybe_written(v, changes; info) || _array_changed(v, changes; info) || _misses_write(v, changes), value))
    end
end
# Whether the changes write into an array that `v` holds a copy of, because another one can have
# taken its place (`_hold_array`). Where that didn't happen, Julia writes into what `v` holds.
_maybe_written(v, changes; info) = begin
    origin, entry, gone = get(_trace_field(info, :held_arrays), _written_variable(v), (nothing, (), true))
    !gone && any(c -> c.name === origin && c.index !== nothing && !c.old && !_other_entry(entry, c.index, changes), changes)
end
# The arrays that `v` stands for, if it is a variable that holds the result of a function, an entry
# of one, or a call that got one (`_note_given_back`), and whether the changes reach them.
_shared_arrays(v; info) = begin
    given_back = _trace_field(info, :given_back)
    isempty(given_back) && return _Arrays()
    _array_entry(v) === nothing && _call_result(v) !== :either && return _Arrays()
    # What a call was given directly is no news (`_either_error`).
    setdiff(_arrays_behind(v, given_back), _arrays_behind(v, _no_arrays()))
end
_array_changed(v, changes; info) = any(((name, entry),) -> _writes_into(name, entry, changes) || _replaces(name, entry, changes), _shared_arrays(v; info))
# Stops where they write into it. Where it gets replaced for certain, `v` keeps the old one, which
# nothing can change any more.
_keep_array(v, changes; info) = begin
    arrays = _shared_arrays(v; info)
    written = findfirst(((name, entry),) -> _writes_into(name, entry, _seen_changes(changes)), arrays)
    if written !== nothing
        name = first(arrays[written])
        return _refused(v, _given_back_message(v, "a function", name))
    end
    left = _not_replaced(arrays, changes)
    length(left) == length(arrays) && return v
    held = _hold_source(v; info)
    isempty(left) || (_trace_field(info, :given_back)[expr(held)] = left)
    held
end
# Holds what the changes reach, after the first `place` statements that wait to be written.
_hold_closures!(changes; info, place=nothing, count=nothing) = begin
    names, pending = _closures_changed(changes; info, count), _get_inline_pending(info)
    (isempty(names) || pending === nothing) && return
    after, arrays = place === nothing ? Any[] : splice!(pending, place+1:length(pending)), _trace_field(info, :held_arrays)
    start, held, noted = length(pending), Dict{String,Any}(), _trace_field(info, :held_names)
    for n in names
        value = _map_given(info[n]; info) do v
            _misses_write(v, changes) && !_row_mark(v).open && return _refused(v, _row_message(_row_mark(v), v))
            _note_row_reads!(v, changes)
            _array_changed(v, changes; info) && (v = _keep_array(v, changes; info))
            (_is_refused(v) || !_maybe_written(v, changes; info)) && return v
            _refused(v, string("`", arrays[_written_variable(v)][1], "` can get a new array and is written into afterwards. A closure that was given ",
                "the array sees that only if it is still the same one, and Stan can't tell. Give the new one another name."))
        end
        _set_given!(info, n, _held_captures(value, changes, held; info))
    end
    for s in view(pending, start+1:length(pending))
        name = _assigned_variable(s)
        name === nothing || push!(noted, name)
    end
    append!(pending, after)
    nothing
end
# Traces the statement `x` with `trace` and notes what it changes. `called` gets how much was noted
# before the statement's own assignment. The statements of a call in it have held their own.
_forward_noting!(trace, x; info, called=Ref(0)) = begin
    traced, noted = trace(), _trace_field(info, :changes)
    noted === nothing && return traced
    called[] = length(noted)
    _note_statement!(x; info)
    _hold_closures!(view(noted, called[]+1:length(noted)); info)
    traced
end
# Traces the body of a branch or a loop. After it, a closure holds what it held before: that is
# where another branch or round starts, and Stan has no variable of the body after it.
_in_braces(trace; info) = begin
    before, held = _given_now(info), _trace_field(info, :held_names, ())
    start = length(held)
    traced = trace()
    foreach(((n, value),) -> _set_given!(info, n, value), before)
    length(held) == start && return traced
    ended = Set{Symbol}(view(held, start+1:length(held)))
    for (n, value) in _given_now(info)
        any(b -> first(b) === n, before) && continue
        _set_given!(info, n, _map_given(value; info) do v
            isdisjoint(ended, _names_in!(Set{Symbol}(), v)) ? v : _refused(v, string(
                "`", _plain_local(n), "` is called after the branch or the loop that makes it, and a variable that it was given ",
                "changes in there. Stan has no variable of a branch or a loop after it. Give the changed value another name."))
        end)
    end
    traced
end
# Traces the branches of the `if` in `x` with `trace`. What one of them changes is held before the
# `if`, and that goes for an `elseif` too, which is one of the branches (`_in_braces`).
_in_branches(trace, x::ElseIfExpr; info) = trace()
_in_branches(trace, x; info) = _holding_before(trace; info)
# Holds before what `trace` traces the values that it changes. The body of a submodel holds only its
# own closures and inputs, so its call is traced with this too.
_holding_before(trace; info) = begin
    noted, pending = _trace_field(info, :changes), _get_inline_pending(info)
    (noted === nothing || pending === nothing) && return trace()
    # A closure returned by the call can hold a value computed *after* a write in its body.
    # Only the bindings already present at entry need their values held before this call.
    start, place, count = length(noted), length(pending), _closure_count(info)
    traced = trace()
    _hold_closures!(noted[start+1:end]; info, place, count)
    traced
end
# Traces a loop over the syntax `x` with `trace`. A round reads what the one before it left, so what
# the loop changes is held before it. What it assigns by its name is known at once. Where a call
# in it changes more, it is traced once more.
_in_rounds(trace, x; info) = begin
    tight, exits = _tight_types(info), Any[]
    rounds() = _with_trace_state(() -> _in_held_rounds(trace, x; info), info, :loop_exits, empty!(exits))
    (isempty(tight) || _trace_field(info, :changes) === nothing || _get_inline_pending(info) === nothing) && return rounds()
    # The first round can start with a `simplex` that a later one doesn't. Each needs the same code.
    while true
        undo! = _undo_statement(info)
        traced = rounds()
        loosened = Dict{Symbol,StanType}(n => _has_reading(T) ? _common_type(tight[n], T) : T for (n, T) in _loosened_since(tight; info))
        # The next round can start after a `continue` too, and what follows the loop after a `break`.
        _join_exits!(loosened, tight, exits, ContinueExpr)
        settled = all(((n, T),) -> _tightness(T) == _tightness(tight[n]), loosened)
        settled ? _join_exits!(loosened, tight, exits, BreakExpr) : undo!()
        settled && x isa WhileExpr && x.args[1] === true && _only_breaks!(loosened, tight, exits)
        foreach(((n, T),) -> _set_shape!(n, T; info), loosened)
        settled && return traced
        merge!(tight, loosened)
    end
end
_join_exits!(types, tight, exits, kind) = for (x, left) in exits, (n, T) in left
    x isa kind && haskey(tight, n) || continue
    now = get(types, n, tight[n])
    _tightness(T) == _tightness(now) || (types[n] = _common_type(now, T))
end
# Only a `break` ends a `while true`.
_only_breaks!(types, tight, exits) = begin
    breaks = [left for (x, left) in exits if x isa BreakExpr]
    isempty(breaks) || for n in keys(tight)
        all(left -> haskey(left, n) && _has_reading(left[n]), breaks) && (types[n] = mapreduce(left -> left[n], _common_type, breaks))
    end
end
_note_exit!(x; info) = (exits = _trace_field(info, :loop_exits); exits === nothing || push!(exits, (x, _tight_types(info))); nothing)
_in_held_rounds(trace, x; info) = begin
    round() = _with_trace_state(trace, info, :inlined, min(2, 2 * _trace_field(info, :inlined, 0)))
    noted, given = _trace_field(info, :changes), _given_now(info)
    (noted === nothing || isempty(given) || _get_inline_pending(info) === nothing) && return round()
    start, undo! = length(noted), _undo_statement(info)
    known = _assigned_inside(x; info)
    _hold_closures!(known; info)
    traced = round()
    changes = noted[start+1:end]
    refused(v) = _one_array_error(v, changes) !== nothing && _one_array_error(v, known) === nothing
    isempty(_closures_changed(changes; info)) && !any(((_, f),) -> _any_given(refused, f), given) && return traced
    undo!()
    _hold_closures!(changes; info)
    round()
end
_assigned_inside(x; info) = begin
    found = _changed_names!(_no_changes(), _statement_syntax(x))
    _Change[[_Change(_stan_name(n; info), nothing, true, false, false, false) for n in found.assigned];
        [_Change(_written_name(n; info), (), false, false, false, false) for n in found.written]]
end
# The variables that `x` reads, also in the sizes of a type and in what a closure captured.
_names_in!(names, x) = names
_names_in!(names, x::Symbol) = push!(names, x)
_names_in!(names, x::Expr) = _names_in!(names, x.args)
_names_in!(names, xs::Union{Tuple,NamedTuple,AbstractVector}) = (foreach(a -> _names_in!(names, a), values(xs)); names)
_names_in!(names, xs::AbstractArray{<:Number}) = names
_names_in!(names, xs::AbstractDict) = (foreach(a -> _names_in!(names, a), values(xs)); names)
_names_in!(names, x::CanonicalExpr) = _names_in!(_names_in!(_names_in!(names, head(x)), x.args), values(x.kwargs))
_names_in!(names, x::StanExpr) = _names_in!(_names_in!(names, expr(x)), type(x))
_names_in!(names, x::StanType) = _names_in!(_names_in!(names, stan_size(x)), x.info)
# `stmts` without the variables that hold a value for a closure (`_hold_closures!`) and that neither
# they nor `value` read. Before the end of the function, a closure can still be called (`callable`).
# At the end of a body, where `copies` is true, the same goes for the memory of a list of vectors that
# has a name but no reader (`_with_own_memory`). In a model it would be written to every draw.
_drop_unread(stmts, value=nothing; info, callable=_given_now(info), copies=false) = begin
    held = Set{Symbol}(_trace_field(info, :held_names, ()))
    copies && union!(held, Iterators.filter(_is_copied_memory, _trace_field(info, :shared_memory, ())))
    isempty(held) && return stmts
    read, through = Set{Symbol}(), Dict{Symbol,Set{Symbol}}()
    foreach(s -> _held_reads!(read, through, held, s), stmts)
    _names_in!(read, value)
    foreach(((_, f),) -> _names_in!(read, _held_parts(f)), callable)
    queue = collect(intersect(read, keys(through)))
    while !isempty(queue)
        for n in intersect(through[pop!(queue)], keys(through))
            n in read || (push!(read, n); push!(queue, n))
        end
    end
    unread = setdiff(keys(through), read)
    isempty(unread) && return stmts
    foreach(unread) do n
        key = _variable_key(info, n)
        key === nothing || pop!(info, key)
    end
    _without_held(stmts, unread)
end
_assigned_variable(s) = nothing
_assigned_variable(s::StanExpr) = _assigned_variable(expr(s))
_assigned_variable(s::AssignmentExpr) = (name = s.args[1] isa StanExpr ? expr(s.args[1]) : s.args[1]; name isa Symbol ? name : nothing)
_held_reads!(read, through, held, s) = _names_in!(read, s)
_held_reads!(read, through, held, s::StanExpr) = _is_statement(s) ? _held_reads!(read, through, held, expr(s)) : _names_in!(read, s)
_held_reads!(read, through, held, s::Union{BlockExpr,IfExpr,ElseIfExpr,ForExpr,WhileExpr}) =
    (foreach(a -> _held_reads!(read, through, held, a), s.args); read)
_held_reads!(read, through, held, s::AssignmentExpr) = begin
    name = _assigned_variable(s)
    name in held || return _names_in!(read, s)
    _names_in!(get!(Set{Symbol}, through, name), (s.args[2], s.args[1] isa StanExpr ? type(s.args[1]) : nothing))
end
_without_held(stmts, unread) = Any[_without_held_inside(s, unread) for s in stmts if !(_assigned_variable(s) in unread)]
_without_held_inside(s, unread) = s
_without_held_inside(s::StanExpr, unread) = _is_statement(s) ? StanExpr(_without_held_inside(expr(s), unread), type(s)) : s
_without_held_inside(s::BlockExpr, unread) = remake(s, _without_held(s.args, unread)...)
_without_held_inside(s::Union{IfExpr,ElseIfExpr,ForExpr,WhileExpr}, unread) = remake(s, map(a -> _without_held_inside(a, unread), s.args)...)
# As `_undo_trace`, for one statement, which can also have given a variable of the inlined body around
# it another Stan block (`_mark_reassigned!`).
_undo_statement(info) = begin
    context, own = _trace_context(info), Symbol[]
    around = Dict{Symbol,Any}(n => info[n] for n in keys(info))
    undo! = _undo_trace(info, own)
    kept = map(f -> copy(getfield(context, f)), (; reassigned=:reassigned, branch_locals=:branch_locals, held_arrays=:held_arrays, given_back=:given_back, shared_memory=:shared_memory))
    function ()
        append!(own, (n for n in keys(info) if !haskey(around, n)))
        undo!()
        for (n, value) in around
            _is_inline_local_name(n) && info[n] !== value && (info[n] = value)
        end
        foreach(f -> setfield!(context, f, copy(kept[f])), keys(kept))
    end
end
# A variable's name in Stan code, which starts with that of the submodel in one.
_stan_name(n; info) = _is_second_list_name(n; info) ? n : _name_behind(n; info)
_name_behind(n; info) = n in keys(info) && info[n] isa StanExpr && expr(info[n]) isa Symbol ? expr(info[n]) : n
# `c = b` makes `c` another name of the list `b` (`_same_lists`). It is no change of `b`, but a write into `c[1]` is.
_is_second_list_name(n; info) = _is_inline_local_name(n) && n in keys(info) && info[n] isa StanExpr2{<:RaggedVector} &&
    (shared = _trace_field(info, :shared_memory); shared !== nothing && n in shared)
# The variable that a write into `n` reaches: for a list of vectors the memory that it stands for.
_written_name(n; info) = begin
    startswith(String(n), _LIST_OF) && return Symbol(chopprefix(String(n), _LIST_OF))
    something(_list_memory(n in keys(info) ? info[n] : nothing), _name_behind(n; info))
end
# After a branch or a loop's body, nobody knows whether it ran.
_close_changes!(seen; info) = begin
    noted = _trace_field(info, :changes)
    (noted === nothing || length(noted) == seen) && return
    ended = _seen_changes(splice!(noted, seen+1:length(noted)))
    append!(noted, (_Change(c.name, c.index, c.replaced, false, c.handed, c.old) for c in ended))
    nothing
end
# What `trace()` changes, without its own variables `names`. Nobody outside can tell which entry
# an index means that reads one of those.
# A function that undoes what is traced after this: the notes, the statements and the bindings.
_undo_trace(info, own) = begin
    pending, noted = _get_inline_pending(info), _trace_field(info, :changes)
    start, place = length(noted), length(pending)
    # In a model every binding is a variable of it.
    names = _is_model_decl_scope(info) ? Set{Symbol}(keys(info)) : nothing
    given, closures_before, held = _given_now(info), _closure_count(info), _trace_field(info, :held_names)
    held_before = held === nothing ? 0 : length(held)
    claimed = _claimed_names(info)
    saved, tight = map(copy, claimed), _tight_types(info)
    function ()
        foreach(n -> _set_shape!(n, tight[n]; info), keys(_loosened_since(tight; info)))
        resize!(noted, start)
        resize!(pending, place)
        foreach((s, before) -> union!(empty!(s), before), claimed, saved)
        for n in (names === nothing ? own : setdiff(keys(info), names))
            n in keys(info) && pop!(info, n)
        end
        foreach(((n, value),) -> _set_given!(info, n, value), given)
        held === nothing || resize!(held, held_before)
        _forget_closures!(closures_before; info)
    end
end
# In a model, a variable of an inlined body goes to one Stan block with all its writes, the block
# of its last value. A statement that reads it before a later write can belong to another block,
# and blocks run one after the other: in `for i in 1:n; t += s; s += d; end; t += z` with a
# parameter `z`, `t += s` read the last `s`. Such a variable gets the later of the two blocks from
# its first value on, and the body is traced once more with that.
_trace_unsplit(trace, own; info) = begin
    pending, raised = _get_inline_pending(info), _trace_field(info, :raised)
    (pending === nothing || raised === nothing || isempty(own) || !_is_model_decl_scope(info)) && return trace()
    context, place, undo! = _trace_context(info), length(pending), _undo_trace(info, own)
    # The same names again, also for the variables of the bodies inlined in this one.
    counters = (context.inline_counter, context.copy_counter)
    kept = map(f -> copy(getfield(context, f)), (; reassigned=:reassigned, branch_locals=:branch_locals, held_arrays=:held_arrays, given_back=:given_back, shared_memory=:shared_memory))
    # A variable of the function around a closure is bound there, and gets its block there.
    around = Set{Symbol}(keys(info))
    held_out(x) = x isa StanExpr && cv(x)
    open_values, first_value = nothing, nothing
    while true
        traced = trace()
        # What stays split here can depend on arrays of the model (`_split_model`).
        later = filter!(((n, to),) -> !(n in around) && get(raised, n, nothing) != to, _split_locals(view(pending, place+1:length(pending)); info))
        if open_values === nothing
            open_values, first_value = Set{Symbol}(n for n in around if !held_out(info[n])), traced
        end
        if isempty(later)
            # The later block of a held-out value is no place for one that a likelihood reads.
            (held_out(traced) && !held_out(first_value) || any(n -> held_out(info[n]), open_values)) && error(
                "Stan code can't compute ", join(("`" * _plain_local(n) * "`" for (n, (_, held)) in raised if held && n in keys(info)), ", "),
                " both for a held-out value and for the rest of the model, since it changes after the held-out value read it. ",
                "Give the changed value another name.")
            return traced
        end
        merge!(raised, later)
        undo!()
        context.inline_counter, context.copy_counter = counters
        for (f, before) in pairs(kept)
            setfield!(context, f, copy(before))
        end
    end
end
_plain_local(n) = replace(String(n), r"__il_\d+$" => "")
# A value that is stored in the variable `name` of Stan code, in the block that `name` was given.
_raised(name, value; info) = value
# A submodel's body binds `w`, which Stan code calls `a_w`.
_bound_name(name; info) = info isa Union{StanModel,SubModel} ? _plate_global_name(info, name) : name
_raised(name::Symbol, value::StanExpr; info) = begin
    raised = _trace_field(info, :raised, (;))
    # The whole model raises a variable by its name in Stan code (`_split_model`).
    isempty(raised) && return value
    q, held_out = get(raised, name, (:undefined, false))
    q === :undefined ? value : remake(value; qual=_promote_qual(qual(value), q), cv=cv(value) || held_out)
end
_without_changes(trace, names; info) = begin
    noted = _trace_field(info, :changes)
    noted === nothing && return trace()
    seen = length(noted)
    traced = trace()
    (isempty(names) || length(noted) == seen) && return traced
    own = Set{Symbol}(f(n; info) for n in names for f in (_is_second_list_name(n; info) ? (_stan_name,) : (_stan_name, _written_name)))
    ended = _seen_changes(splice!(noted, seen+1:length(noted)))
    unknown(i) = any(n -> _reads_value(i, n), own) ? missing : i
    append!(noted, (_Change(c.name, c.index === nothing ? nothing : map(unknown, c.index), c.replaced, c.certain, c.handed, c.old)
        for c in ended if !(c.name in own)))
    traced
end
_statement_syntax(x) = x
# A part of a tuple that is written out stands for what is given there: `(w, 2.0).1[1] = z` writes into `w`.
_statement_syntax(x::StanExpr) = begin
    part, memory = _selected_part(x), _list_memory(x)
    part === x || return _statement_syntax(part)
    memory === nothing ? _statement_syntax(expr(x)) : Symbol(_LIST_OF, memory)
end
# In a body with the argument `b`, a list stands in the place of `b`. `b[1] = z` writes into its vectors.
const _LIST_OF = "#list#"
_list_memory(v) = v isa StanExpr2{<:RaggedVector} && _is_construction(v) && _is_comprehension_name(expr(_ragged_mem(v))) ? expr(_ragged_mem(v)) : nothing
_statement_syntax(x::CanonicalExpr) = begin
    # `(; w, b) = …` assigns the names, which `canonical` writes as `w = w`.
    isexpr(x, :nt) && return Expr(:tuple, (_statement_syntax(a isa KwExpr ? a.args[2] : a) for a in x.args)...)
    _is_traced_field(x) && return (k = _field_step(x); a = _statement_syntax(x.args[1]); k isa QuoteNode ? Expr(:., a, k) : Expr(:ref, a, k))
    part = _untraced_part(x)
    part === x || return _statement_syntax(part)
    f, args = head(x), Any[_statement_syntax(a) for a in x.args]
    f in (getindex, :getindex) ? Expr(:ref, args...) : f isa Symbol && (f in _STATEMENT_HEADS || _udf_assign_head(f)) ? Expr(f, args...) :
        Expr(:call, f isa Function ? nameof(f) : f, args...)
end
# The part that `p.a` or `p[1]` reads before it is traced, where a tuple that is written out stands for `p`.
_untraced_part(x) = x
_untraced_part(x::StanExpr) = _selected_part(x)
_untraced_part(x::CanonicalExprV) = begin
    head(x) in (:., :getindex) && length(x.args) == 2 || return x
    source, k = _untraced_part(x.args[1]), x.args[2]
    source isa StanExpr && _list_memory(source) === nothing || return x
    # `b[1]` of a `@usertype` is what its own method gives.
    expr(source) isa Union{TupleExpr,NamedTupleExpr} || head(x) === :. && _is_construction(source, types.usertype) || return x
    names = type(source).info.arg_types
    at = k isa QuoteNode && names isa NamedTuple ? findfirst(==(k.value), keys(names)) : k isa StanExpr ? expr(k) : k
    at isa Integer && 1 <= at <= length(expr(source).args) ? _untraced_part(_part(expr(source).args[at])) : x
end
_is_traced_field(x) = !isempty(x.args) && x.args[1] isa StanExpr && x.args[end] isa StanExpr && _is_field(x)
const _STATEMENT_HEADS = (:block, :for, :while, :if, :elseif, :(::), :tuple, :->, :quote, :inert, :outer, :.)
# What the target of an update held before, and where it stores (`_forward_updating_assignment!`).
struct _UpdatedTarget
    before::Any
    target::Any
end
# Resolving a CALL's HEAD is not the same as forwarding a value. A sub-model in
# head position is a callee to be EMBEDDED: its kwargs bind its data inputs, and
# `stan_expr(::CanonicalExpr{<:Union{SlicModel,SubmodelFn}})` (passes.jl) applies
# them by CALLING the head — so the head must still be the un-traced sub-model
# when it gets there. `forward!(::SlicModel)` instead traces the body IMMEDIATELY
# (tracing.jl), against a scope no kwarg has reached yet, so every data reference
# in the sub-model dies with "Could not find <name> in model, builtin, …".
#
# The SYMBOL path already gets this right — `forward!(::Symbol)` routes a
# module-level binding through `_forward_module_value`, which returns a sub-model
# untraced. A head that is ALREADY such a
# value (an `Expr`-spliced sub-model, the only way to reference one that has no
# name — e.g. the result of `Base.merge` inside a generated body) skipped that
# hook entirely and hit the eager tracer. Give it the same value semantics, so
# `mu ~ $submodel(; X=Xdat)` behaves exactly like `mu ~ named_submodel(; X=Xdat)`.
# Snag `slicmodel-value-8e7afcdb`, reported by BayesianRegressionModels.
_forward_head(v, info) = forward!(v; info)
# A bare name in head position resolves to a callee (`_forward_callee`,
# tracing.jl): a same-named value or parameter does not capture it.
_forward_head(v::Symbol, info) = _forward_callee(v, info)
_forward_head(v::SlicModel, info) = v
_forward_head(v::SubmodelFn, info) = v
# A `GlobalRef` head (a producer's `GlobalRef(Mod, :name)`, printed `Mod.name`,
# naming a sub-model the model's own module cannot see, or the one macro hygiene
# writes for a name the module binds) resolves by the same lookup as
# `forward!(::GlobalRef)`, then takes the head semantics of the value it names:
# a `SlicModel`/`SubmodelFn` stays an untraced callee, everything else forwards
# as before. A dotted `Mod.name(…)` written in a body is not a `GlobalRef`: it
# reads the Module binding `Mod`, which a body does not resolve (decision `3bbtrv`).
# Snag `globalref-submod-4e508e79`, reported by BayesianRegressionModels.
# One's own function is asked first (`_called_own`), so the head is Stan's, also under a name of
# Base's such as `exp`, where the lookup would find one's own.
_forward_head(v::GlobalRef, info) = _forward_head(_called_own(v) === nothing ? _globalref_value(v; info, callee=true) :
    getproperty(builtin, v.name), info)
# Julia's built-in constants (`pi`, `ℯ`, …) are `Irrational`s that RESOLVE to a
# scalar real literal (decision `3bbtrv`, `_resolve_module_value`),
# so the bare constant already works: `pi` emits `3.141592653589793`. Written
# `pi()` — Stan's spelling of the constant as a nullary function — the head
# resolves to that same scalar literal but the call carries an EMPTY arg list;
# the tracer would otherwise build `CanonicalExpr(<π::real>)` with no args, lower
# it to `()::anything`, and fail with the OPAQUE `tracetype not defined for
# (…::anything * ::real)` (naming neither `pi` nor the real problem). StanBlocks
# keeps `@slic`/`@deffun` bodies Julia-idiomatic (user decision `0wlv7e2`: reject,
# don't trace — bare `pi` is the way): a nullary call on a scalar constant is
# refused with an actionable message pointing at the bare form. Snag
# `stan-pi-builtin`.
_nullary_constant_call(x::CanonicalExpr, resolved_head) =
    isempty(x.args) && isempty(x.kwargs) &&
    resolved_head isa StanExpr && expr(resolved_head) isa Number
_reject_nullary_constant_call(x::CanonicalExpr, resolved_head) = error(
    "`", head(x), "()` is not supported in an `@slic`/`@deffun` body: `", head(x),
    "` is a scalar constant (a Julia `Irrational`, resolving to ",
    expr(resolved_head), "), not a callable function. Write the bare constant `",
    head(x), "` instead — it already emits its real value. (Stan spells such ",
    "constants as nullary functions like `pi()`; StanBlocks uses Julia's ",
    "constant, so drop the parentheses.)"
)
# A user module's own `@deffun` must win over a same-named builtin when the
# builtin has no matching signature — otherwise the call is emitted with no
# definition behind it and only stanc objects (snag `module-deffun-sh-c54067c8`:
# a downstream module's 4-arg `truncated_normal_lpdf` was shadowed by the 5-arg
# builtin into an undeclared-identifier stanc rejection). `forward!(::Symbol)` resolves
# info → builtin → mod → Main, so the builtin claims the head before the
# module is consulted; the mismatch only shows afterward as an `anything`-typed
# call with no `fundef`. When THAT shape meets a udf-only builtin name (one
# Stan has never heard of — the `_check_lpxf_resolves` criterion, so native
# calls like `normal_lpdf` and dual-marked ones like `lkj_corr_cholesky_lpdf`
# keep their emit-and-let-stanc-decide behavior) AND the trace module defines a
# DIFFERENT function under the same name, re-trace the call against the
# module's binding. If the module's overloads match, the module's definition is
# emitted (Julia scoping, applied late); if they match nothing either, fail
# HERE naming both definitions instead of emitting an undefined call. Names
# Stan knows and non-colliding calls pass through untouched, so
# previously-working traces cannot change behavior.
_retry_shadowed_builtin_call(sym, resolved, rv; info) = begin
    bv = head(resolved)
    mv = _own_function(sym, bv; info)
    mv === nothing && return rv
    rv isa StanExpr || return rv
    center_type(rv) === types.anything || return rv
    _fundef(resolved, _trace_context(info)) === nothing || return rv
    (udf_backed(bv) && !native_backed(bv)) || return rv
    retried = CanonicalExpr(forward!(mv; info), resolved.args...; resolved.kwargs...)
    s = _expr_stack(info)
    isnothing(s) || (s[end] = (retried, s[end][2]))
    rv2 = expand_inline_or_trace(retried; info)
    _retried_call_resolves(retried, rv2; info) || _neither_fits_error(sym, bv, retried; info)
    rv2
end
# The function the author's module defines under the name of the builtin `bv`, if any.
_own_function(f::Function, bv; info) = _own_function(nameof(f), bv; info)
_own_function(f::GlobalRef, bv; info) = _own_function(f.name, bv; info)
_own_function(sym, bv; info) = begin
    sym isa Symbol && bv isa Function && _is_builtin_name(sym) || return nothing
    bv === getproperty(builtin, sym) || return nothing
    mod = get_module(info)
    isdefined(mod, sym) || return nothing
    mv = getproperty(mod, sym)
    mv isa Function && mv !== bv ? mv : nothing
end
# The same, for a call that means it wherever it takes the arguments, as in Julia (decision
# `0osud4e`): one that `@deffun` defines. A function of another package under that name, such
# as `Statistics.mean`, is none.
# Julia refuses a call of a name that two packages export, and so do we (`reject`), but not a call
# that StanBlocks itself writes.
_own_deffun(sym::Symbol, mod::Module; reject=true) = begin
    Base.moduleroot(mod) !== Base.moduleroot(@__MODULE__) && _is_known_name(sym) || return nothing
    own(f) = f isa Function && f !== getproperty(builtin, sym) && (udf_backed(f) || _has_inline_body(f)) ? f : nothing
    _uses_name(mod, sym) && return own(getglobal(mod, sym))
    used = filter(m -> Base.isexported(m, sym) && isdefined(m, sym), ccall(:jl_module_usings, Any, (Any,), mod))
    exported = unique(getglobal(m, sym) for m in used)
    at = findfirst(f -> own(f) !== nothing, exported)
    at === nothing && return nothing
    reject && length(exported) > 1 && error("slic: both `", join(nameof.(used), "` and `"), "` export `", sym,
        "`. Write `using ", nameof(first(used)), ": ", sym, "` for the one that you mean.")
    exported[at]
end
# Whether a module has a meaning for a name. Before Julia 1.12, to read `Base.reverse` there gives it
# that meaning for good, and the module couldn't define a `reverse` of its own any more.
# `_imports_name`: whether a definition of the name adds a method to another module's function.
@static if VERSION < v"1.12-"
    _uses_name(mod::Module, name::Symbol) = Base.isbindingresolved(mod, name) && isdefined(mod, name)
    _imports_name(mod::Module, name::Symbol) = _uses_name(mod, name)
else
    _uses_name(mod::Module, name::Symbol) = isdefined(mod, name)
    # `names` also has an exported name that nothing defines yet, or that `using` makes visible.
    _imports_name(mod::Module, name::Symbol) = name in names(mod; all=true, imported=true) &&
        Base.is_some_explicit_imported(Base.binding_kind(mod, name))
end
# The author's calls name it with its module (`_own_callees`).
_called_own(f) = nothing
_called_own(f::GlobalRef) = _own_deffun(f.name, f.mod)
# What a call `_held_or_own(sd, Main.sd, x)` calls: the variable if it holds a function, else one's own.
_decided_callee(held, own; info) = begin
    # An inlined body has the argument itself there.
    held isa Symbol || return (value = forward!(held; info); _is_callable(value) ? value : own)
    _resolve_submodel_input!(info, held)
    held in keys(info) && _is_callable(info[held]) ? held : own
end
_is_callable(x) = x isa Union{Function,SlicModel,SubmodelFn} || x isa StanExpr && !_uncallable_value(x)
forward!(x::CanonicalExpr{typeof(_held_or_own)}; info) = begin
    held, own, args... = x.args
    call = CanonicalExpr(_decided_callee(held, own; info), args...; x.kwargs...)
    _forward_as(x, call; info)
end
# `call` in the place of `x`. What the caller returns can be this call (`:returned_call`).
_forward_as(x, call; info) = begin
    returned = _trace_field(info, :returned_call)
    _with_trace_state(() -> forward!(call; info), info, :returned_call, returned === x ? call : returned)
end
_neither_fits_error(sym::GlobalRef, bv, call; info) = _neither_fits_error(sym.name, bv, call; info)
_neither_fits_error(sym, bv, call; info) = begin
    mod = get_module(info)
    error(
        "slic: no registered signature matches `", short_expr(call), "`.\n",
        "The call resolved to `", parentmodule(typeof(bv)), ".", sym, "`, but every ",
        "builtin overload declares a different argument shape, and `", mod, "` — which ",
        "also defines `", sym, "` — has no matching overload either, so the call would be ",
        "emitted with no function definition behind it and stanc would reject it as an ",
        "undeclared identifier.\n",
        "Fix: match a registered signature in one of the two modules — or add a `@deffun` ",
        "overload for this shape.",
    )
end
# In Julia, an array of numbers and a vector are the same, and so are a two-dimensional array and a
# matrix, and a vector of any kind. So the Julia method can call a `@juliacompat` function of the
# author's where Stan code, for which it isn't defined, would call Stan's.
_reject_julia_match(own, call; info) = begin
    _julia_declares(own) && isempty(call.kwargs) || return
    given = map(a -> a isa StanExpr ? _julia_type(type(a)) : nothing, call.args)
    any(isnothing, given) && return
    Base.invokelatest(_julia_takes_types, own, given) || return
    name = nameof(own)
    error("slic: `", short_expr(call), "` is Stan's `", name, "` in Stan code, since your function `", name,
        "` doesn't take these types. Julia can't tell them from the ones it takes and would call yours. Define `", name,
        "` for them too, or convert the argument, for example with `to_vector` or `to_array_1d`.")
end
# The type that a Julia method gets for a value of type `t`, or `nothing` if that isn't clear. A row
# has a scope of its own there (`_JuliaRowScope`).
_julia_type(t::StanType) = begin
    T, n = center_type(t), l_ndim(t)
    entry = T <: types.int ? Int : T <: types.real ? Float64 : T <: types.row_vector ? nothing : T <: types.any_vector ? Vector{Float64} :
        T <: Union{types.matrix,types.square_matrix,types.stochastic_matrix} ? Matrix{Float64} : nothing
    entry === nothing || n == 0 ? entry : entry <: Number ? (n <= 2 ? Array{entry,n} : nothing) : n == 1 ? Vector{entry} : nothing
end
_retried_call_resolves(retried, rv2; info) = begin
    rv2 isa StanExpr || return true
    center_type(rv2) === types.anything || return true
    _fundef(retried, _trace_context(info)) === nothing ? false : true
end
_is_plain_name(x) = x isa Symbol || x isa StanExpr && expr(x) isa Symbol
# The function of a call and what `trace` gives for its arguments. Julia finds the function first,
# so in `mk(s)(g(5.0))` the closure holds the `s` from before `g` changes it.
_forward_called(trace, f; info) = f, trace()
forward!(x::CanonicalExpr; info) = begin
    _push_expr!(info, x)
    sym = head(x)
    builtin_head = _forward_head(sym, info)
    _check_computed_callee(sym, builtin_head)
    own = _own_combinator(x, builtin_head; info)
    resolved_head = own === nothing ? builtin_head : forward!(own; info)
    _nullary_constant_call(x, resolved_head) &&
        _reject_nullary_constant_call(x, resolved_head)
    first_own = own === nothing && _hof_spec_of(builtin_head) === nothing ? _called_own(sym) : nothing
    # In a closure and in a call that leaves out a default, the function stands in the place of its name.
    named = sym isa Union{GlobalRef,Function} || sym isa Symbol && !(sym in keys(info) && _is_callable(info[sym]))
    called = _Called(something(first_own, Some(resolved_head)), named, _GivenRow[])
    resolved_head, (args, kwargs) = _forward_called(resolved_head; info) do
        args = collect(Any, _forward_call_args(x, resolved_head; info, called))
        # Julia reads a plain name among the arguments after the keywords, and the rest before them.
        # In an inlined body a variable stands as its value.
        read_before = [k for k in eachindex(args) if length(args) != length(x.args) || !_is_plain_name(x.args[k])]
        args, _forward_call_kwargs(x, resolved_head, view(args, read_before); info, called)
    end
    resolved = _own_callees(x, CanonicalExpr(resolved_head, args...; kwargs...); info)
    head(resolved) === getindex && _check_settled_index(resolved)
    s = _expr_stack(info)
    if first_own !== nothing
        call = CanonicalExpr(forward!(first_own; info), resolved.args...; resolved.kwargs...)
        isnothing(s) || (s[end] = (call, s[end][2]))
        returned = _trace_field(info, :returned_call)
        rv = _with_trace_state(() -> expand_inline_or_trace(call; info), info, :returned_call, returned === x ? call : returned)
        if _retried_call_resolves(call, rv; info)
            _close_rows!(called)
            _pop_expr!(info)
            return rv
        end
        _reject_julia_match(first_own, call; info)
    end
    isnothing(s) || (s[end] = (resolved, s[end][2]))
    returned = _trace_field(info, :returned_call)
    rv = _with_trace_state(info, :returned_call, returned === x ? resolved : returned) do
        expand_inline_or_trace(resolved; info)
    end
    own === nothing || _retried_call_resolves(resolved, rv; info) ||
        _neither_fits_error(sym, _family_function(builtin_head), resolved; info)
    rv = _retry_shadowed_builtin_call(sym, resolved, rv; info)
    _close_rows!(called)
    _pop_expr!(info)
    rv
end
# `inline_body` is the dispatch hook populated by `@deffun @inline f(...)`
# and `@deffun f!(...)`. A non-`nothing` return signals the call site should
# substitute its args into the stored body AST and re-trace in the caller's
# scope rather than emitting a Stan-function call. Rules for a call node are
# written on `inline_body_by_head`, keyed on the call's head first (see
# "Head-first dispatch tables" in functions.jl).
inline_body(::Any) = nothing
function inline_body_by_head end
inline_body(x::CanonicalExpr) = begin
    meta = inline_body_by_head(getfield(x, :head), x)
    isnothing(meta) || _ordinary_method_wins(x) ? nothing : meta
end
inline_body_by_head(_, x::CanonicalExpr) = nothing
# An `@inline` function has no Stan definition to mark it (`udf_backed`), only its body.
_has_inline_body(f) = any(methods(inline_body_by_head, Tuple{typeof(f),CanonicalExpr})) do m
    Base.unwrap_unionall(m.sig).parameters[2] !== Any
end
# A call that leaves out a default is a method of its own in Julia, `f(a)` beside
# `f(a, b = 2.0)`, and it is kept in the table above. An ordinary method `f(a)` is kept in
# another one, so Julia's choice between the two is made here: the more special signature
# wins, and of two equal ones the later definition (todo 1ghkck3). Only a method with
# keywords takes a call that gives one.
_ordinary_method_wins(x::CanonicalExpr) = begin
    isempty(x.kwargs) || return false
    h = getfield(x, :head)
    signature(m) = (s = Base.unwrap_unionall(m.sig); Base.rewrap_unionall(Tuple{s.parameters[2],s.parameters[3]}, m.sig))
    table(f, rest...) = hasmethod(f, Tuple{typeof(h),typeof(x),rest...}) ? which(f, Tuple{typeof(h),typeof(x),rest...}) : nothing
    ordinary, inlined = table(_tracetype_by_head, Nothing), table(inline_body_by_head)
    (isnothing(ordinary) || isnothing(inlined)) && return false
    Base.unwrap_unionall(ordinary.sig).parameters[2] === Any && return false
    a, b = signature(ordinary), signature(inlined)
    a == b ? ordinary.primary_world > inlined.primary_world : Base.morespecific(a, b)
end
expand_inline_or_trace(x::CanonicalExpr; info) = begin
    meta = inline_body(x)
    isnothing(meta) || return expand_inline!(x, meta; info)
    rv = fold_shape_query(_stan_expr(x, _trace_context(info)))
    _check_result_sizes(x, rv)
    something(_ragged_companion_call(x, rv; info), rv)
end
# A range `lo:hi` (a loop's, a comprehension's or an index) runs over integers.
expand_inline_or_trace(x::CanonicalExpr{Colon}; info) = begin
    isempty(x.args) || _check_integer(first(x.args), "The start of a range", "a range bound")
    isempty(x.args) || _check_integer(last(x.args), "The end of a range", "a range bound")
    invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
end
# A family companion (`foo_lpdf`, `foo_lpdfs`, `foo_rng`, …) called on a whole
# `RaggedVector` with no Stan definition for that shape applies the family per
# group (decision `11dxlp0`). `builtin.jl` supplies the method once the usertype
# exists; it returns `nothing` for every other call, which keeps its trace.
_ragged_companion_call(x, rv; info) = nothing
# ── Elementwise arithmetic on scalar arrays → lower to the `jbroadcasted` loop ──
# Stan has no elementwise arithmetic on `array[] int`/`array[] real` (nor a
# dotted `.+`/`.-` — `broadcast_callee` collapses those to plain `+`/`-`), so a
# binary `+`/`-` or a broadcast `.* ./ .^` with a scalar-array operand is lowered
# to the generalised `jbroadcasted` element loop (builtin.jl) instead of emitting
# invalid Stan. `jbroadcasted` handles ANY arg position (array-first,
# scalar-first, arbitrary arity) and INFERS the output container from `f`'s
# per-element return type, so the operator + operands pass straight through — no
# commuting/negating dance (the old array-first-only form needed one, and its
# `s .- arr == -(arr .- s)` identity has since become wrong: `jbroadcasted`'s
# int-array result has no valid Stan unary minus). Both plain and dotted `+`/`-`
# lower (Julia-consistent: `+` on arrays is elementwise). Plain `*` also lowers
# when exactly one operand is a numeric scalar: Julia defines `scalar * array`
# and `array * scalar` as scalar scaling, and the element return type determines
# the output container (`real * array[] int` -> `vector`). Array-array `*`, and
# plain `/`/`^`, stay rejected via the `_reject_scalar_array_elementwise` floor.
# Only binary (2-arg) operators lower; a rare >2-arg form falls through to that
# reject rather than miscompiling.
_broadcast_op(f) = f
_broadcast_op(f::Base.BroadcastFunction) = f.f
_lower_scalar_array_broadcast(x::CanonicalExpr; info) = begin
    length(x.args) == 2 || return nothing
    l, r = x.args
    (_is_scalar_array(type(l)) || _is_scalar_array(type(r))) || return nothing
    # Beside a row vector or a matrix, Julia broadcasts a scalar array (a
    # column) to a matrix, which the element loop cannot express: pairing the
    # entries one by one would be a different result. The arithmetic operators
    # expand it first (`_lower_container_broadcast`); any other operator is
    # rejected at trace time.
    any(a -> _native_container_kind(a) in (:row_vector, :matrix), x.args) && return nothing
    forward!(CanonicalExpr(builtin.jbroadcasted, _broadcast_op(head(x)), l, r); info)
end
_is_numeric_scalar(t::StanType) = center_type(t) <: types.complex && stan_ndim(t) == 0
_lower_scalar_array_scale(x::CanonicalExpr; info) = begin
    length(x.args) == 2 || return nothing
    l, r = x.args
    ((_is_scalar_array(type(l)) && _is_numeric_scalar(type(r))) ||
     (_is_numeric_scalar(type(l)) && _is_scalar_array(type(r)))) || return nothing
    forward!(CanonicalExpr(builtin.jbroadcasted, *, l, r); info)
end
# ── Shape-expanding broadcasts between native containers ──
# Julia broadcasts a `vector[m]` (an m×1 column), a `row_vector[n]` (a 1×n row)
# and a `matrix[m, n]` against one another by repeating each operand along its
# singleton axis: `X .* v` scales every column of `X` by `v`, `X ./ rv` divides
# every row by `rv`, and `v .* rv` is the m×n outer product. Stan's elementwise
# operators and vectorised builtins take operands of ONE container kind (or a
# scalar), so operands that mix kinds are written out with `rep_matrix` to the
# common `matrix[m, n]`: `m` is the length of the column operands, `n` that of
# the row operands (snag `slic-outer-produ-79489225`, todo `18g5sfz`). The sizes
# come from the operand types; a disagreement between them is Stan's runtime
# size check, as it is between two operands of one kind. Linear in the element
# count of the result. `.+` / `.-` trace as plain `+` / `-` (`broadcast_callee`),
# which in SLIC already broadcast (a scalar over a container, scalar arrays
# elementwise), so they expand the same way.
_native_container_kind(t::StanType) = begin
    l_ndim(t) == 0 || return nothing
    ct = center_type(t)
    ct <: types.matrix && return :matrix
    ct <: types.row_vector && return :row_vector
    ct <: types.vector && return :vector
    nothing
end
_native_container_kind(x::StanExpr) = _native_container_kind(type(x))
_native_container_kind(_) = nothing
_broadcast_scalar_operand(x::StanExpr) = _is_numeric_scalar(type(x))
_broadcast_scalar_operand(x) = x isa Number
# A 1-D scalar array is a column, as a Julia `Vector` is. The arithmetic
# operators let it join an expansion as a `vector` (`to_vector`): the result is
# real either way, because the row or matrix beside it is. A dotted call keeps
# refusing it there (`_broadcast_call_container`), since its element type, an
# `int`, reaches the callee.
_is_column_array(x::StanExpr) = stan_ndim(type(x)) == 1 && _is_scalar_array(type(x))
_is_column_array(_) = false
# The common `(m, n)` of operands that mix native container kinds (scalars join
# any of them; with `arrays`, a 1-D scalar array counts as a column), or
# `nothing` when they share one kind, or when any operand is something else (a
# RaggedVector, an array of containers), which keeps its own lowering or
# rejection.
_container_broadcast_shape(args; arrays::Bool=false) = begin
    kinds = Symbol[]
    sizes = Dict{Symbol,Any}()
    for a in args
        _broadcast_scalar_operand(a) && continue
        k = arrays && _is_column_array(a) ? :vector : _native_container_kind(a)
        isnothing(k) && return nothing
        push!(kinds, k)
        # The square matrix families declare one size for both axes.
        haskey(sizes, k) || (sizes[k] = k === :matrix && length(stan_size(type(a))) == 1 ?
            (only(stan_size(type(a))), only(stan_size(type(a)))) : Tuple(stan_size(type(a))))
    end
    length(unique(kinds)) > 1 || return nothing
    haskey(sizes, :matrix) && return sizes[:matrix]
    (only(sizes[:vector]), only(sizes[:row_vector]))
end
_expand_broadcast_operand(a, (m, n); info) = begin
    k = _native_container_kind(a)
    k === :vector && return _trace_stan_call(builtin.rep_matrix, a, n; info)
    k === :row_vector && return _trace_stan_call(builtin.rep_matrix, a, m; info)
    a
end
# The elementwise operators Stan has for two matrices; a dotted comparison or
# `.÷` has none, and keeps its trace-time rejection unexpanded.
_expands_broadcast(f) = _broadcast_op(f) in (+, -, *, /, ^)
_lower_container_broadcast(x::CanonicalExpr; info) = begin
    (length(x.args) == 2 && _expands_broadcast(head(x))) || return nothing
    shape = _container_broadcast_shape(x.args; arrays=true)
    isnothing(shape) && return nothing
    l, r = (_is_column_array(a) ? _trace_stan_call(builtin.to_vector, a; info) : a for a in x.args)
    kinds = (_native_container_kind(l), _native_container_kind(r))
    # `v .* rv`, in either order, is Stan's own outer product `v * rv`.
    if _broadcast_op(head(x)) === (*) && kinds in ((:vector, :row_vector), (:row_vector, :vector))
        v, rv = kinds[1] === :vector ? (l, r) : (r, l)
        return forward!(CanonicalExpr(*, v, rv); info)
    end
    forward!(CanonicalExpr(head(x), _expand_broadcast_operand(l, shape; info),
        _expand_broadcast_operand(r, shape; info)); info)
end
_lower_elementwise_broadcast(x::CanonicalExpr; info) = begin
    rv = _lower_container_broadcast(x; info)
    isnothing(rv) && (rv = _lower_scalar_array_broadcast(x; info))
    # Between two numbers the dot changes nothing, so `n ./ k` divides as `n / k`
    # does (snag `dotted-integer-q-41eefc8a`).
    isnothing(rv) ? _quotient_lowering(_broadcast_op(head(x)))(x; info) : rv
end
# Julia's `vec` flattens a matrix column-major and makes a column of a row,
# which is what Stan's `to_vector` does (snag `slic-outer-produ-79489225`). It
# lowers to that builtin rather than being spelled `to_vector` itself: a second
# Julia function emitted under one Stan name would make `_emission_names` give
# the builtin a `to_vector__2` alias. Any other argument keeps the untyped-call
# rejection.
expand_inline_or_trace(x::CanonicalExpr{typeof(vec)}; info) =
    length(x.args) == 1 && !isnothing(_native_container_kind(only(x.args))) ?
        forward!(CanonicalExpr(builtin.to_vector, only(x.args)); info) :
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
# Elementwise arithmetic with a `RaggedVector` operand lowers to a new
# RaggedVector over the same group `ends` (snag raggedvector-ari-19d214fa).
# `builtin.jl` supplies the expansion once the usertype exists, like
# `_ragged_group_arg`; it returns `nothing` for non-ragged operands and for
# forms with no elementwise meaning, which keep the actionable rejection.
function _lower_ragged_arithmetic end
_no_arithmetic_lowering(x; info) = nothing
_lower_arithmetic(x::CanonicalExpr, lower; info) = begin
    rv = _lower_ragged_arithmetic(x; info)
    isnothing(rv) && (rv = lower(x; info))
    isnothing(rv) ? fold_shape_query(_trace_stan_expr(x, info)) : rv
end
expand_inline_or_trace(x::CanonicalExpr{<:Union{typeof(+),typeof(-)}}; info) =
    _lower_arithmetic(x, _lower_elementwise_broadcast; info)
expand_inline_or_trace(x::CanonicalExpr{typeof(*)}; info) =
    _lower_arithmetic(x, _lower_scalar_array_scale; info)
expand_inline_or_trace(x::CanonicalExpr{<:Base.BroadcastFunction}; info) =
    _lower_arithmetic(x, _lower_elementwise_broadcast; info)
# `/` and `^` had no method of their own: an `@inline` overload still takes the
# generic route first.
expand_inline_or_trace(x::CanonicalExpr{<:Union{typeof(/),typeof(^)}}; info) =
    isnothing(inline_body(x)) ? _lower_arithmetic(x, _quotient_lowering(head(x)); info) :
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
# Julia's `/` on two integers is real division (`3 / 2 == 1.5`); Stan's rounds
# toward zero. A SLIC body reads as Julia, and a `@juliacompat` method runs it as
# Julia, so the quotient is real: the numerator is promoted, `(k * 1.0) / 2`.
# Integer division is `÷` (`%/%`). A place that needs an integer from `/` (a size,
# a range bound, an index, an `int` local or result, `m /= 2`) fails loudly there
# instead of rounding (decision `12ehvh9`, todo 14vbs5d; `_check_integer`,
# functions.jl).
_quotient_lowering(::typeof(/)) = _lower_integer_quotient
_quotient_lowering(_) = _no_arithmetic_lowering
_lower_integer_quotient(x::CanonicalExpr; info) = begin
    length(x.args) == 2 || return nothing
    all(a -> center_type(a) <: types.int && stan_ndim(a) == 0, x.args) || return nothing
    forward!(CanonicalExpr(/, CanonicalExpr(*, x.args[1], 1.0), x.args[2]); info)
end
# `isdefined(builtin, x)` returns true even for names inherited from Base
# (e.g. `accumulate!`), which would mask user-defined SLIC UDFs that share
# Base's name. Restrict to bindings actually owned by the `builtin` module.
_is_builtin_name(x::Symbol) = isdefined(builtin, x) && Base.which(builtin, x) === builtin
# Those and the functions of Base that Stan code can call by the same name (`exp`, `sum`): the
# lowering to Julia has rules for some of them too, which are not for one's own function.
_is_known_name(x::Symbol) = _is_builtin_name(x) || isdefined(builtin, x) && !endswith(string(x), "!")
# Guardrail against the silent `@deffun`/`@builtin_module` drift. A bare-symbol
# `@deffun name(...)` registered inside StanBlocks's own builtin context emits
# its dispatch stub (`function name end`) into the *StanBlocks* module — which
# symbol resolution never consults (`forward!(::Symbol)` checks info → builtin →
# user-model-module → Main). Such a name is therefore reachable from a user
# `@slic` body ONLY if it is ALSO bound in the `builtin` submodule via the
# `@builtin_module` manifest. The two registrations are separate by design
# (centralising the module declaration keeps Revise happy — see the GLM note in
# builtin.jl), so a name added to `@deffun` but not the manifest fails silently
# at the user's call site ("Could not find <name> in model, builtin, … or
# Main!"). This turns that drift into a loud LOAD-TIME error naming the missing
# manifest entry. Scoped to `def_mod === @__MODULE__` (StanBlocks): a user-side
# `@deffun` emits its stub into the *user's* module, which IS `get_module(info)`
# at resolution, so user UDFs resolve without a manifest entry and are not flagged.
_assert_builtin_registered(name::Symbol, def_mod::Module) = begin
    def_mod === (@__MODULE__) || return nothing
    _is_builtin_name(name) && return nothing
    error(
        "@deffun registered `", name, "` as a StanBlocks builtin, but it is not in ",
        "the `@builtin_module` manifest (src/slic_stan/builtin.jl): `_is_builtin_name(:",
        name, ")` is false, so a user `@slic` body cannot resolve it. Add `", name,
        "` to the `@builtin_module [ … ]` list."
    )
end
expand_inline!(x::CanonicalExpr, meta; info) = begin
    pending, rewritten = _get_inline_pending(info), _trace_field(info, :rewritten)
    place = pending === nothing ? 0 : length(pending)
    rv = _with_inline_module(info, get(meta, :mod, nothing)) do scoped_info
        _expand_inline!(x, meta; info=scoped_info)
    end
    rv = _without_copied_rows(rv; info)
    (pending === nothing || rewritten === nothing) && return rv
    stmts = pending[place+1:end]
    # The last statement of a body that gives back nothing is `rv` itself.
    union!(rewritten, (w.name for s in Any[stmts; Any[rv]] for w in _written_entries(s)))
    _release_memory!(rv, stmts; info)
    _note_given_back(rv, stmts; info)
end
# Notes which arrays a variable of an inlined body stands for that the body gives back, as `u` in
# `f(v) = begin u = v; u end`. Stan has a copy there. In Julia it is the caller's array, so who was
# given it sees what is written into that one, and the other way round.
_note_given_back(rv, stmts; info) = begin
    known, names, changed = _trace_field(info, :given_back), Set{Symbol}(), Set{Symbol}()
    _given_locals!(names, changed, rv)
    isempty(names) && return rv
    now = _follow(stmts; now=copy(known), changed).now
    filter!(n -> any(a -> first(a) !== n, get(now, n, ())), names)
    foreach(n -> known[n] = filter(a -> first(a) !== n, now[n]), names)
    _with_ended(rv, names; info)
end
# The variables of an inlined body that its result stands for, and those that a closure in it writes into.
_given_locals!(names, changed, v) = begin
    _any_given(v) do p
        p isa StanExpr && !_is_number(p) || return false
        name = _array_entry(p) === nothing ? nothing : _written_variable(p)
        (_is_inline_local_name(name) || _is_comprehension_name(name)) && push!(names, name)
        name === nothing && _call_result(p) === :either && foreach(a -> _given_locals!(names, changed, a), _call_parts(p))
        false
    end
    for f in _closures_in(v)
        cl = type(f).info.value
        foreach(a -> _given_locals!(names, changed, a), values(cl.captures))
        written = _written_outside(cl.body, cl.arg_names)
        union!(changed, (_written_variable(a) for (k, a) in cl.captures if k in written && _written_variable(a) !== nothing))
    end
end
# What a call computes for an argument (`1.0 * w`) is an array of its own in Julia, so a function can
# write into it, and so can a function that it hands the argument to, or a part of it. Stan can't write
# into an expression. So where the first trace had to copy such an argument further down, it gets a
# variable here, and the body is traced again.
_expand_inline!(x::CanonicalExpr, meta; info) = begin
    # A call that the compiler makes, as for each round of a comprehension, has its rows marked here.
    called = _Called(head(x), false, _GivenRow[])
    args = Tuple(_given_row(called, i, v; info) for (i, v) in enumerate(x.args))
    kwargs = NamedTuple{keys(x.kwargs)}(Tuple(_given_row(called, k, v; info) for (k, v) in pairs(x.kwargs)))
    rv = _expand_apart!(x, args, kwargs, meta; info)
    _close_rows!(called)
    rv
end
_expand_apart!(x, args, kwargs, meta; info) = begin
    apart, given = _trace_field(info, :apart), (args..., values(kwargs)...)
    (apart === nothing || _get_inline_pending(info) === nothing || !any(v -> _any_computed(_ -> true, v; parts=true), given)) &&
        return _expand_inline!(x, args, kwargs, meta; info)
    start, undo! = length(apart), _undo_trace(info, ())
    traced = _expand_inline!(x, args, kwargs, meta; info)
    copied = apart[start+1:end]
    copies(v) = any(c -> _taken_from(c, v), copied)
    any(v -> _any_computed(copies, v; parts=true), given) || return traced
    undo!()
    resize!(apart, start)
    own(v) = _any_computed(copies, v; parts=true) ? _map_computed(a -> copies(a) ? _bind_apart(:given, a; info) : a, v; info, parts=true) : v
    _expand_inline!(x, map(own, args), map(own, kwargs), meta; info)
end
_expand_inline!(x::CanonicalExpr, args, kwargs, meta; info) = begin
    arg_names = collect(meta.arg_names)
    n_pos = length(arg_names)
    @assert length(args) >= n_pos "@inline: call to $(head(x)) has $(length(args)) args, expected ≥ $n_pos."
    subst = Dict{Symbol,Any}()
    for (i, name) in enumerate(arg_names)
        subst[name] = args[i]
    end
    if meta.vararg_name !== nothing
        subst[meta.vararg_name] = collect(args[n_pos+1:end])
    elseif length(args) > n_pos
        error("@inline: call to $(head(x)) has $(length(args)) args but the UDF takes exactly $n_pos.")
    end
    foreach(value -> _check_has_value(value, x), (args..., values(kwargs)...))
    # What reads an argument: the body and each default that this call leaves out.
    defaults = get(meta, :defaults, ())
    readers = Any[meta.body, last.(defaults)...,
        (d for (n, d) in get(meta, :kwargs, ()) if d !== missing && !haskey(kwargs, n))...]
    once(name, value) = _drawn_once(name, value, readers, x; info)
    for name in (arg_names..., (meta.vararg_name === nothing ? () : (meta.vararg_name,))...)
        subst[name] = once(name, subst[name])
    end
    for name in arg_names
        subst[name] = _written_apart(name, subst[name], meta; info)
    end
    # An omitted positional argument with a default, evaluated as Julia does: from left to
    # right, before the keywords.
    given = Dict{Symbol,Any}(pairs(kwargs))
    for (name, default) in defaults
        subst[name] = once(name, _trace_default(name, default, subst, given, x, meta; info))
    end
    # Kwargs (kwarg-shim case): bind each declared kwarg name to either the
    # call-site value or the registered default. A kwarg declared without a
    # default (sentinel `missing`) is required — omitting it at the call site
    # errors. Unknown call-site kwargs are an error too — there's no schema to
    # dispatch them to.
    kwarg_meta = get(meta, :kwargs, ())
    if !isempty(kwarg_meta)
        declared = Set{Symbol}(s[1] for s in kwarg_meta)
        for (kn, _) in pairs(kwargs)
            kn in declared || error(
                "@inline kwcall shim for `$(head(x))`: unknown kwarg `$kn`. ",
                "Declared kwargs: $(join(string.(collect(declared)), ", "))."
            )
        end
        for (kn, default_expr) in kwarg_meta
            subst[kn] = once(kn, if haskey(given, kn)
                given[kn]
            elseif default_expr === missing
                # Required kwarg (declared without a default) omitted at the
                # call site — the SLIC analogue of Julia's `UndefKeywordError`.
                error(
                    "@inline kwcall shim for `$(head(x))`: required keyword argument `$kn` ",
                    "was not provided (it has no default). Pass `$kn=…` at the call site."
                )
            else
                _trace_default(kn, default_expr, subst, given, x, meta; info)
            end)
        end
    elseif !isempty(kwargs)
        error("@inline call to `$(head(x))` got unexpected kwargs: $(collect(keys(kwargs))).")
    end
    later = get(meta, :later, ())
    body = _own_later_names(meta.body, later)
    for n in later
        _reads_first(body, n) && _outer_refusal(n, "It has no value yet where the closure reads it")
    end
    stmts = inline_unwrap_block(body, head(x))
    returned = _trace_field(info, :returned_call) === x
    returned || _check_no_return(stmts, head(x))
    isempty(stmts) && error("@inline UDF $(head(x)): empty body.")
    # What a call leaves out is filled by a body that calls the function itself. An argument may
    # have the name of the function, so that body doesn't use the name.
    haskey(meta, :itself) && (subst[_ITSELF] = meta.itself)
    _trace_inlined(stmts, subst, meta, "the body of `$(head(x))`"; info, returned)
end
const _ITSELF = Symbol("#itself#")
# A default reads the arguments before it, which `subst` holds, and what its module defines.
# It used to read the variables of the caller, so `f(s; y = sum(s))` took the caller's `s`.
# Julia evaluates what the call gives, in `subst` and `given`, before any default.
_trace_default(name, default, subst, given, x, meta; info) = begin
    stmts = inline_unwrap_block(default, head(x))
    _check_no_return(stmts, head(x))
    isempty(stmts) && error("@deffun: the default of `$name` in `$(head(x))` is an empty block.")
    places = [(values, n) for values in (subst, given) for n in sort!(collect(keys(values)))]
    before = Any[values[n] for (values, n) in places]
    body = _body_changes(meta.body)
    hold(i, value, changes) = _held_argument(last(places[i]), value, changes, body; info)
    traced = _trace_after!(hold, before; info) do
        _trace_inlined(stmts, subst, meta, "the default of `$name` in `$(head(x))`"; info, default=true)
    end
    foreach(((values, n), value) -> values[n] = value, places, before)
    traced
end
# Julia's a[i] takes a shallow copy when it leaves one or more array dimensions.
# A store of a vector belongs to that copy. A store inside a vector reaches a itself.
_partial_vectors(v) = v isa StanExpr{<:CanonicalExpr{typeof(getindex)}} &&
    !_is_field(expr(v)) && l_ndim(type(v)) > 0 && center_type(type(v)) <: types.any_vector &&
    _array_entry(v, false) !== nothing
_held_vectors(v, changes; info) = begin
    stored, written = _vector_changes(v, changes)
    stored && written && error("A call on part of `", _written_variable(v), "` can both replace a vector and write into one. ",
        "Pass the individual vector to the writer and use a separate local array for replacements.")
    stored ? _hold_source(v; info) : _held_place(v, changes; info)
end
# Whether the changes put another vector into the part `v`, and whether they write into one.
_vector_changes(v, changes) = begin
    entry, name = _array_entry(v, false), _written_variable(v)
    depth = length(entry) + l_ndim(type(v))
    stored = written = false
    for c in changes
        c.name === name && !c.old || continue
        c.index !== nothing && _other_entry(entry, c.index, changes) && continue
        if c.index === nothing || length(c.index) < depth || length(c.index) == depth && c.replaced
            stored = true
        else
            written = true
        end
    end
    stored, written
end
# The argument `name` as it was before the changes. A body that writes into it or assigns it
# (`made`) means the variable itself, which has to be the same then.
_held_argument(name, value, changes, made; info) = begin
    assigned = name in made.assigned
    !assigned && _partial_vectors(value) && return _held_vectors(value, changes; info)
    # A constructor given at the call site holds its fields just like a tuple.
    # Preserve the vector itself while still saving computed fields before a write.
    written = name in made.written && !_is_copied_row(value)
    target(v) = _held_target(v, changes; info, instead="Give the new one another name.",
        why=_ -> "A function or closure $(assigned ? "assigns" : "writes into") its argument `$name`, and what it does or calls")
    !assigned && value isa StanExpr && (expr(value) isa Union{TupleExpr,NamedTupleExpr} || _is_construction(value, types.usertype)) &&
        return _held_parts(value, changes, v -> written && _is_row_place(v) && !_is_copied_row(v) ? target(v) : _held_before(v, changes; info); info)
    assigned || written && !_is_number(value) || return _held_before(value, changes; info)
    target(value)
end
# The parts of a tuple or record that is written out, each held by `hold`.
_held_parts(value, changes, hold; info) = begin
    expr(value) isa KwExpr && return _trace_stan_expr(remake(expr(value), expr(value).args[1], _held_parts(expr(value).args[2], changes, hold; info)), info)
    expr(value) isa Union{TupleExpr,NamedTupleExpr} || _is_construction(value, types.usertype) || return hold(value)
    _reads_changed(value, changes) ? _map_parts(a -> _held_parts(a, changes, hold; info), value; info) : value
end
# The row `A[i]` of a matrix: a place that is no array of its own in Julia.
_is_row_place(v) = !_is_number(v) && _is_place(v) && _array_entry(v) === nothing
_trace_inlined(stmts, subst, meta, reader; info, default=false, returned=false) = begin
    # Collect names introduced inside the body so each call site gets fresh
    # locals that can't collide with the caller's vars or with sibling
    # expansions of the same UDF.
    locals = Set{Symbol}()
    for s in stmts; _collect_locals!(s, locals); end
    subst = copy(subst)
    foreach(value -> _share_memory!(value; info), values(subst))
    arg_set = Set{Symbol}(keys(subst))
    rename = Dict{Symbol,Symbol}()
    if !isempty(locals)
        id = _next_inline_id(info)
        for name in locals
            name in arg_set && continue
            rename[name] = _inline_local_name(name, id)
        end
        _note_settled!(rename, stmts; info)
    end
    # Captures (closure case): each pre-resolved definition-site StanExpr
    # gets substituted into the body just like a positional arg. Skip names
    # the body locally shadows — those land in `rename` and the literal
    # `name = ...` LHS keeps its meaning.
    values_given = Symbol[]
    for (k, v) in get(meta, :captures, ())
        k in locals && continue
        # A statement of the body can change what a closure that has a name holds (`_hold_closures!`).
        named = _same_closure(v, k in keys(info) ? info[k] : nothing)
        subst[k] = named ? k : _current_variable(v; info)
        !named && (k in get(meta, :given, ()) || v isa StanExpr2{<:types.closure}) && push!(values_given, k)
    end
    names = merge!(Dict{Symbol,Any}(rename), subst)
    # A closure in the body of a closure reads the same variable, so it gets its name.
    for (k, v) in get(meta, :captures, ())
        (k in locals || k in get(meta, :given, ()) || !any(s -> _in_closure(k, s), stmts)) && continue
        key = _variable_key(v; info)
        key === nothing || key !== k && any(s -> key in _syntax_names(s), stmts) || (names[k] = key)
    end
    if !haskey(meta, :captures)
        stmts = _with_stan_calls(stmts, Set{Symbol}(keys(names)); info)
        _definition_names!(names, stmts, reader, default; info)
    end
    owned = Any[]
    stmts = Any[_without_owned!(owned, s) for s in stmts]
    haskey(meta, :captures) || (stmts = Any[_shared_in_closures(s, n -> !haskey(rename, n) && _can_hold_vectors(get(names, n, nothing)), nothing) for s in stmts])
    # `same` has these very statements, so nothing may copy them between here and `_with_same_lists`.
    same = _same_lists(stmts, rename, names, owned; info)
    kept, made, assigned = _kept_arguments!(names, stmts, rename, arg_set; info)
    append!(kept, (k for k in values_given if any(s -> _read_count(k, s) > 0, stmts)))
    # How much was noted before the assignment of each statement.
    noted = Int[]
    is_view(n) = haskey(rename, n) && rename[n] in keys(info) && _is_view(info[rename[n]])
    # Include the store itself if the last use is a replacement such as c[2] = v.
    until(k) = kept[k] in made.written && _partial_vectors(names[kept[k]]) ?
        length(_trace_field(info, :changes)) : noted[_last_use(kept[k], stmts, is_view)]
    changing(k) = kept[k] in made.written || kept[k] in made.assigned
    seen(k, changes) = changing(k) ? filter(c -> !c.handed, changes) : changes
    hold(k, value, changes) = _held_argument(kept[k], value, changes, made; info)
    values_before = Any[names[n] isa Symbol && n in made.assigned ? info[names[n]] : names[n] for n in kept]
    # Nobody outside sees what happens to the body's own variables.
    _without_changes(values(rename); info) do
        _trace_held(values_before; info, own=values(rename), until, seen, hold) do held
            foreach((n, v) -> n in made.assigned || (names[n] = v), kept, held)
            rewritten = [_outer_assignments(_subst_syms(isempty(same) ? s : _with_same_lists(s, same), names, meta.vararg_name); info) for s in stmts]
            _with_trace_state(info, :assigned_arguments, assigned) do
                _with_trace_state(info, :inlined, max(1, _trace_field(info, :inlined, 0))) do
                    _trace_unsplit(values(rename); info) do
                        _do_retrace_inline_body(rewritten; info, noted=empty!(noted), returned)
                    end
                end
            end
        end
    end
end
# The bindings `c = b` of a body that make `c` another name of the list `b`. Julia copies the list where
# the body writes into one of the two, itself, by a function that it calls or through another argument, so
# what the Julia method knows of these writes decides here too (`_deffun_julia_writes`).
_same_lists(stmts, rename, names, owned; info) = begin
    found = Any[]
    given_list(n) = _can_hold_vectors(get(names, n, nothing))
    _any_binding(stmts) do x
        n, v = x.args
        haskey(rename, n) || return
        root = _syntax_root(v)
        # `f(b)` can be `b` itself.
        root isa Symbol ? (!(get(names, root, nothing) isa StanExpr) || given_list(root)) && push!(found, (x, [root])) :
            Meta.isexpr(v, :call) && (roots = filter(given_list, collect(Symbol, _syntax_names(v))); isempty(roots) || push!(found, (x, roots)))
    end
    isempty(found) && return found
    body = Expr(:block, stmts...)
    given = Any[n for n in keys(names) if !haskey(rename, n)]
    facts = _deffun_julia_writes(given, body, _writes_scope(get_module(info)), Dict{Symbol,Int}())
    # In a closure, the function that decides can stand there itself by now.
    decides(by, at) = by === nothing || (!(by isa Union{Symbol,Expr,GlobalRef}) ? _writes_at(by, at; info) :
        haskey(names, by) ? _writes_at(names[by], at; info) :
        (f = _module_path(by, get_module(info)); f !== nothing && Base.invokelatest(_julia_writes, something(f), Val(at))))
    writes(n) = n in facts.written || (d = get(facts.handed, n, false); d isa Bool ? d : any(k -> decides(k...), d))
    # The list can be another argument too, which the body writes into (`_deffun_julia_beside_arguments`).
    # So can one of its vectors, as `u` in `f(b, b[1])`, and a function that it gets can write into the list.
    # A capture that a closure in the body reads too stands here as the name of its variable.
    given_value(n) = (v = get(names, n, nothing); v isa Symbol && v in keys(info) ? info[v] : v)
    list(n) = _list_variable(given_value(n))
    # If the body writes into what such a function gives back, that can be any variable that the function holds.
    around = all(n -> list(n) === nothing, given) ? () : Any[v for m in given for f in _closures_in(given_value(m)) for v in
        _written_around(f; info, whole=writes(m))]
    beside(n) = !haskey(rename, n) && list(n) !== nothing &&
        (any(m -> m !== n && list(n) in _given_variables(given_value(m)) && writes(m), given) || list(n) in around)
    # A new vector in the place of `d[1]` isn't in `b[1:2]`, even if `d` is `b`.
    stores = _changed_names!(_no_changes(), body).stores
    replaces(root) = (b = _list_variable(get(names, root, nothing)); b !== nothing &&
        any(((d, index, _),) -> length(index) == 1 && _list_variable(get(names, d, nothing)) === b, stores))
    # After `t = …`, `t[1]` is another list. A list itself gets no new value.
    anew(v, root) = Meta.isexpr(v, (:ref, :.)) && !_is_slice_of(v) && get(facts.counts, root, 0) > haskey(rename, root)
    # In a closure, the function around it decides too (`_owned_in_closures`, `_shared_in_closures`). Where it found
    # no write into the list and there is one here, another argument is the same list, with one name here.
    copied(x, roots) = (k = findfirst(((y, _),) -> y === x, owned); any(beside, roots) || any(writes, roots) || (k === nothing ? writes(x.args[1]) :
        (d = owned[k][2]; isempty(d) || any(k -> k !== false && decides(k.args[1], _place(k.args[2])), d))))
    Any[x for (x, roots) in found if !(copied(x, roots) || any(root -> anew(x.args[2], root) || _is_slice_of(x.args[2]) && replaces(root), roots))]
end
# The place of a keyword argument is its name.
_place(at) = at
_place(at::QuoteNode) = at.value
_can_hold_vectors(v) = v isa StanExpr && center_type(type(v)) <: Union{RaggedVector,types.tup}
# A function `f(b, d)` can get the same list twice. Its closures then read one variable, in which a write
# into `d` looks like one into `b`. So `c = b` in a closure is settled here, where the names still differ:
# without a mark of `_owned_in_closures`, the function writes into neither.
_shared_in_closures(x, is_list, own) = x
_shared_in_closures(x::Expr, is_list, own) = begin
    x.head in (:quote, :inert) && return x
    if x.head === :-> && length(x.args) == 2
        inner = union(something(own, Set{Symbol}()), _lambda_names(x.args[1]))
        _collect_locals!(x.args[2], inner)
        return Expr(:->, x.args[1], _shared_in_closures(x.args[2], is_list, inner))
    end
    x.head === :for && return Expr(:for, x.args[1], _shared_in_closures(x.args[2], is_list, own))
    x.head === :generator && return Expr(:generator, _shared_in_closures(x.args[1], is_list, own), x.args[2:end]...)
    args = Any[_shared_in_closures(a, is_list, own) for a in x.args]
    binds = own !== nothing && x.head === :(=) && length(args) == 2 && args[1] isa Symbol
    binds && !(Meta.isexpr(args[2], :call) && args[2].args[1] === _owned_list) || return Expr(x.head, args...)
    root = _syntax_root(args[2])
    roots = root isa Symbol ? (root,) : Meta.isexpr(args[2], :call) ? _syntax_names(args[2]) : ()
    any(n -> !(n in own) && is_list(n), roots) ? Expr(:(=), args[1], Expr(:call, _owned_list, args[2], false)) : Expr(:(=), args...)
end
# The variables that have the memory of what is given, also of each part of a tuple.
_given_variables(v) = (n = _list_variable(v); n === nothing ? (_written_variable(v),) : (n,))
_given_variables(v::StanExpr{<:Union{TupleExpr,NamedTupleExpr}}) = mapreduce(a -> _given_variables(_part(a)), (a, b) -> (a..., b...), expr(v).args; init=())
_given_variables(v::AbstractVector) = mapreduce(_given_variables, (a, b) -> (a..., b...), v; init=())
# The variable that has the vectors of a list.
_list_variable(v) = v isa StanExpr2{<:RaggedVector} ? _written_variable(_is_construction(v) ? _ragged_mem(v) : v) : nothing
# Whether a function that a body gets as an argument writes into its own argument `at` (closures.jl).
_writes_at(f, at; info) = f isa Function && Base.invokelatest(_julia_writes, f, Val(at))
# Takes the marks of `_owned_in_closures` (functions.jl) off again, and notes the bindings that had one.
_without_owned!(owned, x) = x
_without_owned!(owned, x::Expr) = begin
    x.head in (:->, :quote, :inert) && return x
    y = Expr(x.head, Any[_without_owned!(owned, a) for a in x.args]...)
    Meta.isexpr(y, :(=), 2) && Meta.isexpr(y.args[2], :call) && y.args[2].args[1] === _owned_list || return y
    y.args[2], decides = y.args[2].args[2], y.args[2].args[3:end]
    push!(owned, (y, decides))
    y
end
_owned_list(x, decides...) = x
forward!(x::CanonicalExpr{typeof(_owned_list)}; info) = forward!(first(x.args); info)
# Marks such a binding for the assignment of the list (builtin.jl).
_same_list(x) = x
forward!(x::CanonicalExpr{typeof(_same_list)}; info) = begin
    source = forward!(only(x.args); info)
    source isa StanExpr2{<:RaggedVector} ? StanExpr(expr(source), remake(type(source); same_list=true)) : source
end
_with_same_lists(x, same) = x
_with_same_lists(x::Expr, same) = any(s -> s === x, same) ? Expr(:(=), x.args[1], Expr(:call, _same_list, x.args[2])) :
    Expr(x.head, map(a -> _with_same_lists(a, same), x.args)...)
_without_mark(x, mark) = StanExpr(expr(x), (T = type(x); StanType(center_type(T), stan_size(T), Base.structdiff(T.info, NamedTuple{(mark,)}))))
_any_binding(note, x) = nothing
_any_binding(note, xs::AbstractVector) = foreach(x -> _any_binding(note, x), xs)
_any_binding(note, x::Expr) = begin
    x.head in (:->, :quote, :inert) && return
    # `v = b` in `for v in b` is no binding of the list.
    x.head === :for && return _any_binding(note, x.args[2])
    x.head === :generator && return _any_binding(note, x.args[1])
    x.head === :(=) && length(x.args) == 2 && x.args[1] isa Symbol && note(x)
    _any_binding(note, x.args)
end
_syntax_root(x) = x
_syntax_root(x::Expr) = x.head in (:ref, :.) ? _syntax_root(x.args[1]) : nothing
_is_slice_of(v) = Meta.isexpr(v, :ref) && !all(i -> i isa Integer, v.args[2:end])
# The last statement that reads `name`, itself or through a closure or a view of it
# (`RaggedVector(v, ends)`) that the statements bind to a name of their own.
_last_use(name, stmts, is_view) = begin
    readers, last = Symbol[name], 0
    for (i, s) in enumerate(stmts)
        any(n -> _read_count(n, s) > 0, readers) || continue
        last = i
        inside = any(n -> _in_closure(n, s), readers)
        append!(readers, Iterators.filter(n -> inside || is_view(n), _changed_names!(_no_changes(), s).assigned))
    end
    last
end
_in_closure(name, x) = false
_in_closure(name, x::Expr) = x.head === :-> ? _read_count(name, x) > 0 : any(a -> _in_closure(name, a), x.args)
_is_number(x) = x isa StanExpr && stan_ndim(type(x)) == 0 && center_type(type(x)) <: types.complex
# Whether a name stands for an expression that is read anew wherever the name is used.
_is_view(x) = x isa StanExpr && !(expr(x) isa Symbol) && _needs_capture(x)
# The arguments that keep the value from before the call where the body changes a variable that
# they read (`_trace_held`), what the body does with its arguments (`_body_changes`), and which
# variables or entries those are that it assigns.
_kept_arguments!(names, stmts, rename, arguments; info) = begin
    acc, assigned = _body_changes(stmts), Any[]
    for n in union(acc.assigned, Iterators.map(first, acc.stores))
        value = haskey(rename, n) ? nothing : get(names, n, n)
        root = _written_variable(value)
        root !== nothing && _is_captured(value) && _outer_refusal(root, _ONLY_WHERE_DEFINED)
    end
    # After the assignment the variable can have another qualifier, so its name is looked up anew.
    for n in acc.assigned
        haskey(rename, n) && continue
        value = get(names, n, nothing)
        entry = n in arguments ? _array_entry(value) : nothing
        entry === nothing || push!(assigned, (_written_variable(value), entry))
        key = _variable_key(value; info)
        key === nothing || (names[n] = key)
    end
    Symbol[n for n in arguments if any(s -> _read_count(n, s) > 0, stmts)], acc, assigned
end
# What the statements change, and what the closures in them write into.
_body_changes(stmts::AbstractVector) = begin
    acc = _no_changes()
    foreach(s -> _changed_names!(acc, s), stmts)
    foreach(s -> _closure_writes!(acc.written, s), stmts)
    acc
end
_body_changes(body) = _body_changes(Any[body])
# The names that the closures in `x` write into, without their parameters.
_closure_writes!(names, x) = names
_closure_writes!(names, x::Expr) = begin
    x.head === :-> || return (foreach(a -> _closure_writes!(names, a), x.args); names)
    params, body = x.args
    inside = _closure_writes!(_changed_names!(_no_changes(), body).written, body)
    params = Meta.isexpr(params, :tuple) ? params.args : Any[params]
    union!(names, setdiff(inside, mapreduce(_deffun_julia_parameter_names, vcat, params; init=Symbol[])))
end
# A captured variable as it is where the closure is called. It can have got another qualifier.
_current_variable(v; info) = (key = _variable_key(v; info); key === nothing ? v : info[key])
_variable_key(v; info) = nothing
_variable_key(v::StanExpr; info) = expr(v) isa Symbol ? _variable_key(info, expr(v)) : nothing
_variable_key(info, name::Symbol) = name in keys(info) && info[name] isa StanExpr && expr(info[name]) === name ? name : nothing
# A submodel knows its variables by another name than Stan. An input that holds one is no variable.
_variable_key(info::SubModel, name::Symbol) = begin
    names = [k for (k, v) in locals(info) if v isa StanExpr && expr(v) === name]
    i = findfirst(k -> _plate_global_name(info, k) === name, names)
    isempty(names) ? nothing : names[something(i, 1)]
end
_written_variable(x) = nothing
_written_variable(x::Symbol) = x
_written_variable(x::StanExpr) = _written_variable(expr(x))
_written_variable(x::CanonicalExpr{<:Union{typeof(getindex),typeof(getfield)}}) = _written_variable(x.args[1])
# An argument stands as its expression wherever it is read, so a random draw that is read more
# than once would be another one each time. Julia draws once. Such an argument gets a variable.
_drawn_once(name, value, readers, x; info) = begin
    _draws_random(value) && sum(r -> _read_count(name, r), readers; init=0) > 1 || return value
    value isa AbstractVector && return map(enumerate(value)) do (i, v)
        _draws_random(v) ? _bind_draw(Symbol(name, :_, i), v, x; info) : v
    end
    _bind_draw(name, value, x; info)
end
# A computed argument that the body itself writes into (`_expand_inline!`).
# In a tuple that is written out, each part is one of its own.
_written_apart(name, value, meta; info) = begin
    _chosen_vectors(value) && name in _body_changes(meta.body).written && error(
        "A function writes into its argument `", name, "`, which is given a part of a list of vectors, as in `f(b[1:2])`. ",
        "Such a part has the vectors of the list itself. Give the function the whole list, or vectors of its own, as in `f([1.0 * b[i] for i in 1:2])`.")
    value isa StanExpr{<:Union{TupleExpr,NamedTupleExpr}} || _is_computed_array(value) || return value
    _any_computed(_ -> true, value) || return value
    _get_inline_pending(info) !== nothing && name in _body_changes(meta.body).written || return value
    _map_computed(a -> _bind_apart(name, a; info), value; info)
end
# `b[1:2]` of a list `b` of vectors: a list whose memory is a choice from that of `b`.
_chosen_vectors(v) = v isa StanExpr && center_type(type(v)) <: RaggedVector && expr(v) isa CanonicalExpr &&
    (mem = first(expr(v).args); mem isa StanExpr && _is_list_part(expr(mem)))
# The same, or `a[1:2]` of an array `a` of vectors.
_is_vectors_part(v) = _chosen_vectors(v) || v isa StanExpr && expr(v) isa CanonicalExpr{typeof(getindex)} &&
    _written_variable(v) !== nothing && _is_second_name(v, expr(v))
# The calls around this one see in `apart` what was copied.
_bind_apart(name, value; info) = begin
    apart, own = _trace_field(info, :apart), _inline_local_name(name, _next_inline_id(info))
    apart === nothing || push!(apart, value)
    _emit_local!(_get_inline_pending(info), :($own = $value); info)
    forward!(own; info)
end
# Whether `test` holds for a computed array in what is given, and that with `g(v)` for each. `(2.0 * w)'`
# is one as a whole, and `(; a = 2.0 * w).a` stands for its part. With `parts`, `b[1:2]` counts too.
_any_computed(test, v; parts=false) = _is_own_array(v) || parts && _is_vectors_part(v) ? test(v) :
    !_is_whole(v) && any(a -> _any_computed(test, a; parts), _given_parts(v))
_map_computed(g, v; info, parts=false) = _is_own_array(v) || parts && _is_vectors_part(v) ? g(v) :
    _is_whole(v) ? v : _map_parts(a -> _map_computed(g, a; info, parts), v; info)
_is_own_array(v) = _is_computed_array(v) && _selected_part(v) === v
_is_computed_array(v) = false
_is_computed_array(v::StanExpr) = !_is_number(v) && expr(v) isa CanonicalExpr && !(expr(v) isa KwExpr) && _array_entry(v) === nothing && !_is_place(v) &&
    center_type(type(v)) <: Union{types.complex,types.any_vector,types.matrix} && isempty(_arrays_behind(v, _no_arrays()))
# A variable, or a place in one that a statement can write into, as the row `A[i]` or the field `t.a`.
_is_place(x) = x isa Symbol
_is_place(x::StanExpr) = _is_place(expr(x))
_is_place(x::CanonicalExpr{typeof(getfield)}) = _is_place(x.args[1])
_is_place(x::CanonicalExpr{typeof(getindex)}) = _is_place(x.args[1]) && !any(_is_slice, x.args[2:end])
# Whether `copy` is `value` or a part of it. A value like `(2.0 * w)'` is made anew where it is read.
_taken_from(copy, value) = begin
    copy = _selected_part(copy)
    expr(copy) === expr(value) || _stan_snippet(copy) == _stan_snippet(value) || expr(copy) isa CanonicalExpr{<:Union{typeof(getindex),typeof(getfield)}} && _taken_from(expr(copy).args[1], value)
end
_bind_draw(name, value, x; info) = begin
    pending = _get_inline_pending(info)
    pending === nothing && error(
        "`$(head(x))` reads its argument `$name` more than once, and that is a random draw here. ",
        "Assign the draw to a variable and pass that, so that it is drawn once.")
    own = _inline_local_name(name, _next_inline_id(info))
    _emit_local!(pending, :($own = $value); info)
    forward!(own; info)
end
# What a loop or a comprehension goes through is read in every round, so a draw there would be
# another one each time. Julia draws once, before the first round. A computed matrix (`x * x'`)
# is held as well: Stan can't read an entry of every such expression, and would compute it anew.
_one_draw(source; info) = _draws_random(source) || _is_computed_table(source) ? _hold_source(source; info) : source
_is_computed_table(source) = false
_is_computed_table(source::StanExpr) = _is_number_table(type(source)) && expr(source) isa CanonicalExpr && head(expr(source)) !== getindex
_one_draw(range::StanExpr{<:CanonicalExpr{Colon}}; info) = _draws_random(range) ?
    _trace_stan_expr(remake(expr(range), map(a -> _one_draw(a; info), expr(range).args)...), info) : range
_hold_source(source; info) = begin
    pending = _get_inline_pending(info)
    pending === nothing && return source
    own = _inline_local_name(:source, _next_inline_id(info))
    settled = _trace_field(info, :settled)
    settled === nothing || push!(settled, own)
    _emit_local!(pending, :($own = $source); info)
    forward!(own; info)
end
# What a loop goes through, where the statements of its body change a variable that `x` reads
# (functions.jl `_held_sources`). It is a value, and so is what a function gives back (`result`),
# unless it is a variable or the entry `a[i]` of an array of vectors, which is the array's own.
# `_trace_held` holds those where they are replaced.
_loop_source(x, result) = x
forward!(x::CanonicalExpr{typeof(_after_spread)}; info) = forward!(x.args[1]; info)
forward!(x::CanonicalExpr{typeof(_loop_source)}; info) = begin
    source = _selected_part(forward!(x.args[1]; info))
    x.args[2] || _array_entry(source) === nothing && !_is_given_row(source) ? _hold_value(expr(source), source; info) : source
end
# The same for a call `f(b)` where only a function that the body calls can change `b`. Its trace tells.
_called_source(x) = x
forward!(x::CanonicalExpr{typeof(_called_source)}; info) = begin
    source = forward!(only(x.args); info)
    source isa StanExpr && !_is_number(source) ? StanExpr(expr(source), remake(type(source); called_source=true)) : source
end
_is_called_source(x) = false
_is_called_source(x::StanExpr) = haskey(type(x).info, :called_source)
# Whether an expression draws, not whether it reads a variable that was drawn (`_reads_draw`).
_draws_random(x) = false
_draws_random(x::StanExpr) = _draws_random(expr(x))
_draws_random(xs::Union{Tuple,NamedTuple,AbstractVector}) = any(_draws_random, xs)
_draws_random(x::CanonicalExpr) = _is_draw(x) || any(_draws_random, x.args)

# A name that an inlined body or default doesn't bind belongs to the module that defines the
# function. The lookup would find a variable of the caller first, and in a closure one of the
# function that receives it, so such a name is resolved here. A value doesn't hide a function
# that is called (`_forward_callee`), so outside closures a call needs that only where the
# caller's name can be called. A default reads nothing else. An `@inline` body may still read a
# variable of the caller that its module doesn't know.
# A call by the plain name means Stan's function for good, and `map(square, v)` one's own that was
# defined later. So where a body has both, its calls get Stan's.
_with_stan_calls(stmts, bound; info) = begin
    reads, calls = Set{Symbol}(), Set{Symbol}()
    foreach(s -> _free_names!(reads, calls, s, bound), stmts)
    both = filter!(k -> k in calls && !Base.isoperator(k) && _is_known_name(k) && _own_deffun(k, get_module(info)) !== nothing, reads)
    isempty(both) ? stmts : map(s -> _name_calls(s, Dict{Symbol,Any}(k => getproperty(builtin, k) for k in both)), stmts)
end
_name_calls(x, to) = x
_name_calls(x::Expr, to) = begin
    if x.head === :-> && length(x.args) == 2
        own = _lambda_names(x.args[1])
        return Expr(:->, x.args[1], _name_calls(x.args[2], filter(((k, _),) -> !(k in own), to)))
    end
    called = x.head === :call || Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple)
    Expr(x.head, (i == 1 && called && haskey(to, a) ? to[a] : _name_calls(a, to) for (i, a) in enumerate(x.args))...)
end
_definition_names!(names, stmts, reader, default; info) = begin
    reads, calls, held = Set{Symbol}(), Set{Symbol}(), Set{Symbol}()
    bound = Set{Symbol}(keys(names))
    foreach(s -> _free_names!(reads, calls, s, bound, held), stmts)
    for k in union(reads, calls)
        (Base.isoperator(k) || k in (:end, :begin) || k in _SYNTAX_CALLEES && !(k in reads)) && continue
        seen = k in reads ? _caller_binds(k, info) : k in keys(info) && !_uncallable_value(info[k])
        seen || k in held || default && k in reads || continue
        # A call by the plain name means Stan's function, also if one's own was defined later.
        value = _definition_value(k, default || !seen, !(k in calls); info)
        value === nothing && !default && seen && continue
        value === nothing && error(
            reader, " reads `", k, "`, which is neither an argument", default ? " before it" : "",
            " nor defined in ", get_module(info), ".",
            seen ? " A default cannot read a variable of the caller. Pass the value as an argument." : "")
        names[k] = value
    end
    names
end
# Calls that the lowering knows by their name.
const _SYNTAX_CALLEES = (:enumerate, :zip, :reject, :fatal_error, :print, :getindex, :laplace_marginal)
_caller_binds(name, info) = begin
    name in keys(info) && return true
    _plate_promoted_reference(name, info) === nothing || return true
    scope = _parameter_scope(info)
    scope !== nothing && haskey(scope.definitions, name)
end
_definition_value(name, main, own=true; info) = begin
    mod = get_module(info)
    mine = own ? _own_deffun(name, mod) : nothing
    mine === nothing || return mine
    # A name like `exp` is Julia's in Stan code too. The module can have its own by now.
    (_is_builtin_name(name) || !own && _is_known_name(name) && _own_deffun(name, mod; reject=false) !== nothing) &&
        return getproperty(builtin, name)
    for m in (main ? (mod, Main) : (mod,))
        isdefined(m, name) || continue
        value = getproperty(m, name)
        _resolve_module_value(value) === nothing && error(_unresolved_module_binding_error(name, m, value))
        return value
    end
    nothing
end

# Inline bodies and omitted keyword defaults belong to the defining module.
# Arguments are already forwarded in the caller before expansion. Keep the
# caller's storage and trace context, but scope module lookup to the definition;
# sibling statements and nested expansions must recover their original module.
_with_inline_module(body, info, ::Nothing) = body(info)
_with_inline_module(body, info::Union{StanModel,SubModel}, mod::Module) =
    body(remake(info; mod))
_with_inline_module(body, info::NamedTuple, mod::Module) =
    body(merge(info, (; __mod__=mod)))
_with_inline_module(body, info::AbstractDict, mod::Module) = begin
    had = haskey(info, :__mod__)
    old = had ? info[:__mod__] : nothing
    info[:__mod__] = mod
    try
        body(info)
    finally
        had ? (info[:__mod__] = old) : delete!(info, :__mod__)
    end
end
_do_retrace_inline_body(rewritten; info, noted=Int[], returned=false) = begin
    pending, called = _get_inline_pending(info), Ref(0)
    held, place = _trace_field(info, :held_names, ()), pending === nothing ? 0 : length(pending)
    held_before, closures_before = length(held), _closure_count(info)
    stmts = map(canonical, rewritten)
    result = _with_stmt_frame(info, stmts) do frame
        for i in firstindex(stmts):lastindex(stmts)-1
            _at_stmt!(frame, i)
            result = _forward_noting!(() -> _forward_statement!(stmts[i]; info), stmts[i]; info, called)
            push!(noted, called[])
            # A name for a function (`h = z -> z + 1`) is no statement, and neither is a value.
            pending === nothing || _is_inert_block_stmt(result) || push!(pending, _trace_scratch_wrap(result; info))
        end
        _at_stmt!(frame, lastindex(stmts))
        result = _forward_noting!(stmts[end]; info, called) do
            # What the caller returns is the value of the last statement, so that can be such a call too.
            final = _decide_calls(stmts[end]; info)
            last_call = returned ? final : _trace_field(info, :returned_call)
            _with_trace_state(() -> _forward_statement!(final; info), info, :returned_call, last_call)
        end
        push!(noted, called[])
        result
    end
    # Unless the body gives back a function, nothing calls its closures any more.
    _holds_function(result) && return result
    _forget_closures!(closures_before; info)
    if length(held) > held_before
        kept = _drop_unread(splice!(pending, place+1:length(pending)), result; info)
        append!(pending, kept)
    end
    result
end
_holds_function(v) = false
_holds_function(v::StanExpr) = _holds_function(type(v))
_holds_function(T::StanType) = center_type(T) <: Union{types.func,types.closure} || any(_holds_function, values(get(T.info, :arg_types, ())))

# Per-callsite counter for locals (uniqueness within a trace is the only
# requirement). The root model's TraceContext owns it.

# Trace the raw statement `s` and queue it on `pending`, if there is a buffer.
_emit!(pending, s; info) = begin
    emitted = forward!(canonical(s); info)
    pending === nothing || push!(pending, emitted)
    emitted
end
# The same for a compiler local. In a plate's cell it belongs to each block that reads it.
_emit_local!(pending, s; info) = begin
    traced = forward!(canonical(s); info)
    # The assignment of a list of vectors has written its statements already.
    traced === nothing || push!(pending, _trace_scratch_wrap(traced; info))
end
_get_inline_pending(info) = _trace_field(info, :inline_pending)

# Ragged informative priors are emitted as compiler-owned indexed sampling
# statements over the constrained view. Keep the certificate trace-local: an
# ordinary user-authored `derived[i] ~ dist(...)` remains rejected by the
# generic already-bound-LHS rule, while the lowering below may deliberately add
# density to the transformed ragged value.
# Each certificate is `name => family`, the constrained center (`:ordered`, …).
_ragged_density_targets(info) = _trace_field(info, :ragged_density_targets, ())
_is_ragged_density_target(name::Symbol; info) =
    any(t -> first(t) === name, _ragged_density_targets(info))
_ragged_density_family(name::Symbol; info) = begin
    targets = _ragged_density_targets(info)
    i = findlast(t -> first(t) === name, targets)
    i === nothing ? nothing : last(targets[i])
end
# A ragged `ordered` / `positive_ordered` is filled by `ordered_jacobian` /
# `positive_ordered_jacobian` and carries no further bound. A prior whose family
# has a bounded support (`exponential`: lower=0) would then propose values
# outside it, each rejected at run time, so the prior is silently truncated by
# rejection (todo 04zbyc9). Refuse it at trace time and name the spelling that
# carries the bound. `positive_ordered` already satisfies `lower=0`.
_check_ragged_implied_support(name, family, rhs) = nothing
_check_ragged_implied_support(name, family::Symbol, rhs::StanExpr) = begin
    family in (:ordered, :positive_ordered) || return nothing
    call = expr(rhs)
    call isa CanonicalExpr || return nothing
    implied = autokwargs(call)
    isempty(implied) && return nothing
    lower_zero = keys(implied) == (:lower,) && implied.lower isa Number && iszero(implied.lower)
    family === :positive_ordered && lower_zero && return nothing
    bounds = join((v isa Number ? "$k=$v" : "$k" for (k, v) in pairs(implied)), ", ")
    fix = lower_zero ?
        "Declare `$name::positive_ordered[…]`, whose elements are positive and ordered." :
        "Use a family with unbounded support, or a fixed-size `$name::$family[K]`, which carries the bound."
    error(
        "Ragged `$name::$family[…] ~ $(head(call))(…)`: the family's support is bounded ($bounds), ",
        "but a ragged `$family` carries no bound, so the sampler would propose values outside ",
        "the support and reject them at run time. ", fix,
    )
end

# Trace-time marker used only while rewriting distribution arguments for one
# ragged group.  `builtin.jl` supplies the type-aware expansion after the
# RaggedVector/RaggedMatrix usertypes exist: ragged args become `arg[g]`, while
# shared scalars/dense values pass through unchanged.
function _ragged_group_arg end
# KWARGS are sliced exactly like positional args. A distribution HOF carries its
# control values there (`censored(normal, …; lower=lloq)`, `truncated(…; upper=…)`),
# and a PER-GROUP censoring bound is ragged like any other per-group quantity. Left
# unsliced, the whole `RaggedVector` reached the per-group call and emitted Stan that
# compared a real to a `tuple(vector, array[] int)`. `_ragged_group_arg` passes
# shared scalars and dense values through untouched, so this is a strict widening.
_ragged_group_args(args, g) = map(a -> CanonicalExpr(_ragged_group_arg, a, g), args)
_ragged_group_kwargs(kwargs, g) =
    (; (k => CanonicalExpr(_ragged_group_arg, v, g) for (k, v) in pairs(kwargs))...)
_ragged_group_rhs(rhs::CanonicalExpr, g) = CanonicalExpr(
    head(rhs), _ragged_group_args(rhs.args, g)...; _ragged_group_kwargs(rhs.kwargs, g)...,
)
_ragged_rhs_is_flat(rhs) = _is_canonical_expr(rhs) && head(rhs) === :flat &&
    isempty(rhs.args) && isempty(rhs.kwargs)

# Is the ragged density argument cv-tainted (cross-validation held-out)? A ragged
# plate result sampled from a cv-marked group count moves its flat backing (the
# Stan variable of the same name) to `generated quantities`; a per-group
# MODEL-block density loop over it then references a GQ-only symbol and stanc rejects it as
# out of scope (snag ragged-obs-not-c-5b1180c7). Detect the taint the same way
# `stan_expr(::CanonicalExpr)` contagion would compute it from the FORWARDED args
# — any referenced value is cv — but do it SYNTACTICALLY over the RAW rhs: a
# `forward!` of the whole-vector distribution aborts on the ragged args (the very
# reason this broadcast exists, snag ragged-dist-arg-dcffbc1b), so walk the
# argument symbols and consult their info entries instead. Fails closed: an
# unrecognised leaf shape misses the taint (the stanc error resurfaces) rather
# than dropping a live likelihood.
_ragged_obs_rhs_cv(rhs_raw; info) =
    any(_syntax_names(rhs_raw)) do s
        s in keys(info) && cv(info[s])
    end

# Trace-time markers for the generated-quantities half of a ragged observation
# (snag ragged-observati-6a26481b). A ragged `~` lowers to a compiler-owned
# per-group loop, so its predictive draw and pointwise log-likelihood must be
# synthesized per group too — but the family companion selection (`rng_expr` /
# `lpxf_expr`, including the distribution-HOF specs) only exists at the StanExpr
# level, which the injected SOURCE body cannot spell. These markers carry the
# group prototype + the base-family token + the per-group arguments through the
# retrace; `builtin.jl` supplies the expansion once the family registry is in
# scope, exactly like `_ragged_group_arg` above.
function _ragged_group_draw end
function _ragged_group_density end

# Pin a compiler-owned generated-quantities declaration BEFORE its first fill.
# A fresh declaration's first certified fill RESETS its qualifier to that RHS's
# (user decision `1dd0eww`, `forward!(::AssignmentExpr)`), so a `<obs>_gen` filled
# from a parameter-dependent draw would land in `transformed parameters` — where
# Stan forbids `_rng`. Declaring the role `:fill` at `:quantities` up front sends
# every later fill down the PROMOTE branch instead, and `:quantities` is the top
# of that lattice, so the declaration and all of its fills land together in
# `generated quantities`. Its own `forward!` method keeps the argument a raw
# Symbol (the generic method would forward it into a StanExpr first).
function _ragged_gq_pin end
forward!(x::CanonicalExpr{typeof(_ragged_gq_pin)}; info) = begin
    name = x.args[1]::Symbol
    name in keys(info) || error(
        "internal: `", name, "` must be declared before its generated-quantities pin."
    )
    info[name] = remake(info[name]; decl_role=:fill, qual=:quantities)
    nothing
end
_ragged_group_marker(f, name, rhs::CanonicalExpr, g) = CanonicalExpr(
    f,
    CanonicalExpr(:getindex, name, g),                         # group prototype
    head(rhs),                                                 # base-family token
    _ragged_group_args(rhs.args, g)...;                        # per-group arguments
    _ragged_group_kwargs(rhs.kwargs, g)...,                    # per-group HOF controls
)

# A plate's second trace runs inside the real model scope, but every discovered
# cell-local binding is represented there by an outer array.  Keep the mapping
# trace-local so normal tracing stays untouched and submodels can participate:
# their local `z` is mapped to the flattened outer key (`t_z`) before indexing.
_plate_context(info) = _trace_field(info, :plate_context)
_plate_root_info(info::StanModel) = info
_plate_root_info(info::SubModel) = _plate_root_info(parent(info))
_plate_global_name(::StanModel, name::Symbol) = name
_plate_global_name(info::SubModel, name::Symbol) =
    _plate_global_name(parent(info), supname(info, name))
_plate_context_entry(name::Symbol; info) = begin
    # Return-type inference for a registered UDF re-traces its body with a
    # function-local OrderedDict.  Stop at that scope boundary before even
    # reading the caller task's plate context: those locals are emitted inside
    # the Stan function and must never depend on or be promoted through ambient
    # caller state.  Plate promotion is model/submodel-scoped.
    info isa Union{StanModel,SubModel} || return nothing
    ctx = _plate_context(info)
    global_name = _plate_global_name(info, name)
    # Innermost context first, then the enclosing ones (`parent`): an annotated
    # loop nested in a plate cell / another annotated loop resolves a name the
    # OUTER loop promoted to that loop's accessor, and its own indices compose
    # with it in `forward!(::CanonicalExprV{:getindex})`.
    while ctx !== nothing
        if haskey(ctx.cell_types, global_name)
            accessor = get(ctx.cell_accessors, global_name, nothing)
            fill = get(ctx.cell_fills, global_name, nothing)
            return (global_name=global_name, cell_type=ctx.cell_types[global_name],
                    idxs=ctx.idxs, accessor, fill, owner=ctx)
        end
        ctx = get(ctx, :parent, nothing)
    end
    nothing
end
# The submodel calls of a nested loop (`u ~ sub(…)`), in the enclosing loop's emit trace: `roots` are
# the names they bind. That loop has storage for these and for what the submodels bind (`u_z`), which
# the nested loop marked in the discovery probe (`_plate_mark_submodel_cells!`).
_plate_nested_cells(roots; info) = begin
    nested, ctx = Set{Symbol}(), _plate_context(info)
    while ctx !== nothing && !isempty(roots)
        for (g, T) in ctx.cell_types
            (g in roots || T isa StanType && !isdisjoint(get(T.info, :submodel_roots, ()), roots)) && push!(nested, g)
        end
        ctx = get(ctx, :parent, nothing)
    end
    nested
end
# In a discovery probe: marks what the submodel calls of a nested loop bind among its `cells`, `own`
# being the names that the loop itself writes. The enclosing loop takes the marks over with the types.
_plate_mark_submodel_cells!(root, cells, roots, own) = foreach(cells) do f
    f in keys(root) && (f in roots || !(f in own)) && (root[f] = remake(root[f]; submodel_roots=Tuple(roots)))
end
# A loop composes its cells with the storage of the loop directly around it. One that finds them in a
# loop further out would leave out the axis between: `loop_k_u[i, k]`, written for each `j`.
_reject_storage_two_loops_out(label, name, spelling; info) = begin
    entry = _plate_context_entry(name; info)
    entry === nothing || entry.owner === _plate_context(info) || error(
        label, ": `", spelling, "` is bound in the third of three loops inside each other, and StanBlocks can ",
        "store two levels. Two `@plate for` loops directly inside each other can be one loop over both axes ",
        "(`@plate for i in 1:I, j in 1:J`).")
end
# The contexts without these names, for the nested loop's own discovery.
_plate_hide_cells(::Nothing, names) = nothing
_plate_hide_cells(ctx, names) = merge(ctx, (;
    cell_types=filter(((g, _),) -> !(g in names), ctx.cell_types),
    parent=_plate_hide_cells(get(ctx, :parent, nothing), names)))
# The cell of a nested loop's binding `f` in the enclosing loop's storage, where `cell` is its place in
# storage of the nested loop alone: with `f[:, i]` for the enclosing cell, `f[j]` is `f[j, i]`. An
# enclosing cell that is read as a whole element, `f[i]`, has the nested loop's indices after its own.
_plate_nested_accessor(f, cell; info) = begin
    entry = _plate_context_entry(f; info=_plate_root_info(info))
    at = cell.args[2:end]
    if _ragged_cell_element(entry, 1) !== nothing
        return length(at) == 1 ? _ragged_cell_element(entry, only(at)) : nothing
    end
    outer = entry.accessor === nothing ? _plate_cell_index(f, entry.cell_type, entry.idxs) : entry.accessor
    _is_storage_ref(outer, f) && !any(_is_range_syntax, outer.args[2:end]) || return nothing
    _plate_within_cell(outer, at)
end
# The part `at` of the cell that `outer` reads.
_plate_within_cell(outer, at) = begin
    slots = findall(==(Symbol(":")), outer.args)
    isempty(slots) && return Expr(:ref, outer.args..., at...)
    length(slots) == length(at) || return nothing
    composed = copy(outer.args)
    composed[slots] = at
    Expr(:ref, composed...)
end
# The index of a nested loop's cell of `name` in the nested loop's own storage, which the enclosing loop
# has as a cell. A vector is a column there, as in a loop that is not nested: a `matrix[K, N]` has one
# dimension more than the loop has axes. Any other cell is a whole element, also a vector that a `@scan`
# carries (`array[T] vector[K]`) or one of a constrained type (`array[N] simplex[K]`).
_plate_nested_index(name, idxs; info) =
    _plate_stores_columns(name, length(idxs); info) ? _plate_column_index(idxs) : idxs
_plate_stores_columns(name, axes; info) = begin
    T = _plate_context_entry(name; info).cell_type
    T isa StanType && center_type(T) === types.matrix && stan_ndim(T) == axes + 1
end
# Whether `u ~ rhs` calls a submodel, also as the bare name `u ~ sub`.
_calls_submodel(rhs; info) = _parameter_callee(canonical(rhs), info) !== nothing
# A name the compiler makes up for a plate — a cell binding's carrier
# `<ns>_<f>`, a hoisted invariant — must not take a name already bound: `base`,
# else `base_2`, `base_3`, … (todo `1nws1vv`: two array-less `@plate for i`
# loops both namespace `loop_i`; a data input `theta_t` takes plate `theta`'s
# carrier for `t`). `taken` holds the names this loop has already chosen or
# fills as arrays, which are not bound yet.
#
# A nested loop is traced twice: in its enclosing loop's discovery probe, and
# in that loop's emit trace, where every name the probe chose is bound as the
# enclosing loop's promoted storage. A bound name an enclosing context owns is
# this loop's own unless an earlier loop of the same emit trace took it
# (`claimed`), so the emit trace makes the probe's choices again, in order.
# A nested plate's flattened storage (`_forward_flat_nested!`) is bound before
# its emit trace, by the enclosing loop, and marked with the nested plate's
# `owner` key: that plate takes such a name as its own, in both traces.
#
# A nested loop's submodel call without `return` binds `<name>_m` and not its name, which then doesn't look
# taken. The trace keeps the names of these calls (`loop_calls`).
_plate_fresh_name!(base::Symbol, taken; info, owner=nothing) = begin
    calls, root = _trace_field(info, :loop_calls, ()), _plate_root_info(info)
    for k in Iterators.countfrom(1)
        name = k == 1 ? base : Symbol(base, :_, k)
        stored = _plate_global_name(info, name)
        (name in taken || stored in calls) && continue
        # In a submodel, a loop's own names are also those that a submodel called there has bound.
        name in keys(info) || stored in keys(root) || return name
        owner !== nothing && _plate_flat_owner(name in keys(info) ? info[name] : root[stored]) === owner && return name
        entry = _plate_context_entry(name; info)
        (entry === nothing || entry.global_name in entry.owner.claimed) && continue
        push!(entry.owner.claimed, entry.global_name)
        return name
    end
end
# The nested plate that owns a flattened carrier or view (`_forward_flat_nested!`),
# or `nothing`.
_plate_flat_owner(x::StanExpr) = _plate_flat_owner(type(x))
# Its key. The `z` of a submodel called as `r` is `r_.z`, and a plate `r_z` beside the call is `.r_z`.
_flat_owner_key(info, ns) = Symbol(chopsuffix(string(_plate_global_name(info, ns)), string(ns)), ".", ns)
_plate_flat_owner(T::StanType) = get(T.info, :nested_flat_owner, nothing)
_plate_flat_owner(_) = nothing
_is_nested_flat_view(x::StanExpr) = _plate_flat_owner(x) !== nothing && !(expr(x) isa Symbol)
_without_flat_marks(T::StanType) =
    StanType(center_type(T), stan_size(T), _strip_flat_marks(T.info))
# The one-axis loop this plate is traced inside — `(; idx, dim, recipes, flat_owner)`
# — or `nothing` at model scope.
_plate_enclosing(info) = _trace_field(info, :plate_enclosing)
# A discovery probe's names are discarded with its bindings: restore the claims
# of every enclosing context, the result-less plate names and the names of loops' submodel calls after it.
_plate_discard_probe_names(f, info) = begin
    sets = _claimed_names(info)
    saved = map(copy, sets)
    try
        f()
    finally
        foreach((s, before) -> union!(empty!(s), before), sets, saved)
    end
end
_claimed_names(info) = begin
    sets = Set{Symbol}[]
    ctx = _plate_context(info)
    while ctx !== nothing
        push!(sets, ctx.claimed)
        ctx = get(ctx, :parent, nothing)
    end
    context = _trace_context(info)
    context === nothing || push!(sets, context.resultless_plates, context.loop_calls)
    sets
end
_plate_promoted_lhs(name::Symbol; info) = begin
    entry = _plate_context_entry(name; info)
    entry === nothing && return nothing
    canonical(entry.accessor === nothing ?
        _plate_cell_index(entry.global_name, entry.cell_type, entry.idxs) : entry.accessor)
end
# Where an `=` stores a promoted cell binding: its accessor, except for a
# ragged matrix cell, whose reader `to_matrix(span, …)` is not assignable and
# which is stored through its flat span (`_forward_plate_assignment!`).
_plate_promoted_target(name::Symbol; info) = begin
    entry = _plate_context_entry(name; info)
    entry === nothing || entry.fill === nothing ? _plate_promoted_lhs(name; info) :
        canonical(entry.fill)
end
_plate_promoted_reference(name::Symbol, info::Union{StanModel,SubModel}) = begin
    lhs = _plate_promoted_lhs(name; info)
    lhs === nothing && return nothing
    # Resolve the indexed expression against the top-level outer declaration.
    # Disable the context for this one lookup so resolving its base Symbol does
    # not recursively promote itself.
    read = _with_trace_state(info, :plate_context, nothing) do
        forward!(lhs; info=_plate_root_info(info))
    end
    _read_cell(read, _plate_context_entry(name; info); info)
end
_plate_bind_local!(::StanModel, _name, _value) = nothing
_plate_bind_local!(info::SubModel, name, value) = (locals(info)[name] = value)

_plate_restore_locals!(::StanModel, _cell_types) = nothing
_plate_restore_locals!(info::SubModel, cell_types) = begin
    root = _plate_root_info(info)
    for f in keys(locals(info))
        f isa Symbol || continue
        g = _plate_global_name(info, f)
        haskey(cell_types, g) || continue
        g in keys(root) && _plate_bind_local!(info, f, root[g])
    end
    nothing
end

_forward_plate_assignment!(x, name, lhs, rhs_raw; info) = begin
    rhs = forward!(rhs_raw; info)
    _check_assignment_rhs(name, rhs)
    center_type(rhs) === types.void && error(
        "`$name = <void-call>(...)`: cannot bind the return value of a void UDF. ",
        "Drop the `$name = ` and call as a statement."
    )
    # A ragged matrix cell is stored column-major in its flat span; a two-level
    # cell binding (a nested plate's group) stores its group's memory there.
    _plate_context_entry(name; info).fill === nothing ||
        (rhs = center_type(rhs) <: RaggedVector ? forward!(CanonicalExpr(Base.getfield, rhs, 1); info) :
            _trace_stan_call(builtin.to_vector, rhs; info))
    # `lhs` is already the promoted outer accessor. Suppress promotion while
    # forwarding it, otherwise its base Symbol becomes indexed a second time.
    fwd = _with_trace_state(info, :plate_context, nothing) do
        forward!(remake(x, lhs, rhs); info=_plate_root_info(info))
    end
    _plate_bind_local!(info, name, expr(fwd).args[1])
    _claim_cell!(name; info)
    fwd
end
# What a cell has bound, also in a submodel, is taken for the loops after it, as it was in the probe
# (`_plate_fresh_name!`).
_claim_cell!(name; info) = begin
    entry = _plate_context_entry(name; info)
    push!(entry.owner.claimed, entry.global_name)
end

_forward_plate_sampling!(x, name, lhs, rhs::StanExpr; info, frame=(;)) = begin
    fwd = _with_trace_state(info, :plate_context, nothing) do
        forward!(remake(x, lhs, rhs); info=_plate_root_info(info))
    end
    _mark_stick_cells!(name, fwd, frame; info)
    _plate_bind_local!(info, name, fwd.args[1])
    _claim_cell!(name; info)
    fwd
end
# A simplex cell `t::simplex[K] ~ dirichlet(a)` takes the stick-breaking frame by
# the same rule as a whole declaration (passes.jl `_stick_simplex_prior`). The
# cell's outer declaration is emitted before the loop that samples it, so the
# choice is recorded on it here (`stick_cells`, read by `_declare_stick_cells!`
# and `_stick_cell_sample`, passes.jl).
_mark_stick_cells!(name, fwd, frame; info) = begin
    lhs, rhs = fwd.args
    root = _plate_root_info(info)
    base = lhs isa StanExpr ? _getindex_chain_base(lhs) : nothing
    # The cell reads as a `vector` (an element of the outer array); its outer
    # declaration says whether it is a simplex.
    simplex = base !== nothing && base in keys(root) && center_type(root[base]) === types.simplex &&
        rhs isa StanExpr && _sampling_head(rhs) === builtin.dirichlet
    simplex || (isempty(frame) ? (return nothing) : _misplaced_dirichlet_frame(name))
    choice = get(frame, :dirichlet_frame, :auto)
    choice === :native && return nothing
    choice === :stick || any(a -> qual(a) == :parameter, expr(rhs).args) || return nothing
    root[base] = remake(root[base]; stick_cells=true)
    nothing
end

# Unwrap an inline-UDF body into a vector of effective statements. A `:return`
# in the final position is unwrapped to its value; an empty/all-LNN body
# signals the caller to error.
inline_unwrap_block(body, fname) = Any[body]
inline_unwrap_block(body::Expr, fname) = begin
    body.head === :return && return inline_unwrap_block(body.args[1], fname)
    body.head === :block || return Any[body]
    stmts = _unfolded_block(body)
    isempty(stmts) ? stmts : append!(stmts, inline_unwrap_block(pop!(stmts), fname))
end
# The statements of the body go into the caller, so a `return` there leaves the caller. That is
# right only where the call is all that the caller returns, as in `f(x) = g(x)`.
_check_no_return(stmts, fname) = any(_returns, stmts) && error(
    "`return` stands before the end of ", applicable(nameof, fname) ? "the @inline function `$(nameof(fname))`" : "a closure",
    ". Stan code has the statements of such a function in the function that calls it, so it can't leave them early. ",
    "Give a variable its value in the `if` statement, and write that variable as the last line.")
_returns(x) = false
_returns(x::Expr) = x.head === :return || !(x.head in (:->, :function, :quote)) && any(_returns, x.args)
# A block inside a block, as in `z -> begin begin … end end`, has no scope of its own.
_unfolded_block(x) = Any[x]
_unfolded_block(x::Expr) =
    x.head === :block ? Any[s for a in x.args if !(a isa LineNumberNode) for s in _unfolded_block(a)] :
    x.head in (:for, :while, :if, :elseif) ? Any[Expr(x.head, x.args[1], map(_unfolded_body, x.args[2:end])...)] : Any[x]
_unfolded_body(x) = Meta.isexpr(x, :block) ? Expr(:block, _unfolded_block(x)...) : only(_unfolded_block(x))

# Walk the un-canonicalised body collecting names introduced as new bindings
# (LHS of `=`, `for` indices, `::`-decls, tuple destructuring). Indexed LHSes
# (`a[i] = ...`) and field LHSes don't introduce new names — skip those.
_collect_locals!(x, locals) = nothing
_collect_locals!(x::Expr, locals) = begin
    if x.head === :(=)
        _collect_lhs!(x.args[1], locals)
        _collect_locals!(x.args[2], locals)
    elseif x.head === :for && length(x.args) >= 1 && Meta.isexpr(x.args[1], :(=))
        _collect_lhs!(x.args[1].args[1], locals)
        for a in x.args[2:end]; _collect_locals!(a, locals); end
    elseif x.head === :(::)
        _collect_lhs!(x.args[1], locals)
    else
        for a in x.args; _collect_locals!(a, locals); end
    end
end
_collect_lhs!(x, locals) = nothing
_collect_lhs!(x::Symbol, locals) = push!(locals, x)
_collect_lhs!(x::Expr, locals) = if x.head === :tuple
    for a in x.args; _collect_lhs!(a, locals); end
elseif x.head === :(::)
    _collect_lhs!(x.args[1], locals)
end

fold_shape_query(x) = x
fold_shape_query(x::StanExpr) = x
# `forward!(::BlockExpr)` pushes a fresh pending-statements buffer for its
# scope, drains it between args, then pops on exit. This is what lets inline
# UDFs hoist multi-statement bodies into the enclosing block without leaking
# into sibling sub-blocks (for / while / if branches, nested blocks). It also
# records its statement list, so an `if` can see what follows it ("Branch
# scope" below).
forward!(x::BlockExpr; info) = begin
    seen = length(_trace_field(info, :changes, ()))
    traced = _in_braces(() -> _forward_block!(x; info); info)
    _close_changes!(seen; info)
    traced
end
# A statement `begin … end` runs where it stands, unlike the block of a branch or a loop.
_forward_statement!(x; info) = forward!(_decide_calls(x; info); info)
_forward_statement!(x::BlockExpr; info) = _forward_block!(x; info)
_forward_block!(x; info) = _with_trace_state(info, :inline_pending, Any[]) do
    new_args = Any[]
    pending = _get_inline_pending(info)
    root_body = (context = _trace_context(info); context !== nothing && context.root_body === x)
    whole = root_body || !_is_model_decl_scope(info) && !any(f -> f.info === info, something(_stmt_frames(info), ()))
    _with_stmt_frame(info, x.args) do frame
        for (i, arg) in enumerate(x.args)
            _at_stmt!(frame, i)
            scope = _parameter_scope(info)
            resolved = _forward_noting!(arg; info) do
                scope !== nothing && scope.body === x ? _forward_indexed_statement(scope, i) : _forward_statement!(arg; info)
            end
            # A partly missing series a scan of this statement consumed is,
            # from the next model-body statement on, its completed series.
            root_body && _bind_completed_series!(info)
            if !isempty(pending)
                append!(new_args, pending)
                empty!(pending)
            end
            # Bare-symbol/number/string StanExprs at statement position have no
            # Stan-side meaning — they arise e.g. when an inline UDF whose final
            # expression is just one of its args (`f!(buf) = (mutate; buf)`) is
            # called at statement position. Skip them so we don't emit `name;`.
            if _plate_context(info) !== nothing && resolved isa BlockExpr
                # A submodel embedded inside a plate is an inline expansion. The
                # loop router consumes a flat statement list, so splice the traced
                # submodel block here rather than leaving a nested BlockExpr.
                append!(new_args, resolved.args)
            elseif !_is_inert_block_stmt(resolved)
                push!(new_args, resolved)
            end
        end
    end
    whole && (new_args = _drop_unread(new_args; info, callable=_returned(info), copies=true))
    root_body && _check_model_copies(new_args; info)
    remake(x, new_args...)
end
# A model binding emits a Stan copy. A user who writes b = w, changes w in an
# inline call, then reads b can easily intend the Julia alias instead. Require
# an explicit choice there. Locals of functions already copy in both languages.
_check_model_copies(stmts; info) = begin
    isempty(_trace_field(info, :versions, ())) && return
    copies = Dict{Symbol,Vector{Tuple{Symbol,Tuple}}}()
    changed = Dict{Symbol,Vector{Tuple{Symbol,Tuple}}}()
    for s in stmts
        if !isempty(changed)
            for name in _read_names(s), (source, path) in get(changed, name, ())
                _reads_copy(s, name, path) || continue
                error("`", name, "` holds a copy of `", source, "` from before a later write. ",
                    "Move the binding of `", name, "` after the write to use the new value, ",
                    "or write `1.0 * ", source, "` in that binding to keep the old value.")
            end
        end
        if !isempty(copies)
            for w in _written_entries(s), (name, path) in pop!(copies, w.name, ())
                push!(get!(Vector{Tuple{Symbol,Tuple}}, changed, name), (w.name, path))
            end
        end
        name = _assigned_variable(s)
        (name === nothing || _is_trace_scratch_name(name)) && continue
        _model_copies!(copies, name, (), (s isa StanExpr ? expr(s) : s).args[2])
    end
end
_model_copies!(copies, name, path, v) = nothing
_model_copies!(copies, name, path, v::StanExpr) = begin
    e = expr(v)
    if e isa Symbol && _is_fill_target(v) && center_type(v) <: types.any_vector && l_ndim(type(v)) == 0
        push!(get!(Vector{Tuple{Symbol,Tuple}}, copies, e), (name, path))
    elseif e isa Union{TupleExpr,NamedTupleExpr} || _is_construction(v, types.usertype)
        for (i, a) in enumerate(e.args)
            _model_copies!(copies, name, (path..., i), _part(a))
        end
    end
end
_reads_copy(x, name, path) = false
_reads_copy(x::StanExpr, name, path) = _reads_copy(expr(x), name, path)
_reads_copy(x::Symbol, name, path) = x === name
_reads_copy(x::CanonicalExpr, name, path) = begin
    _is_size_call(x) && return false
    if _is_traced_field(x)
        from, fields = x, ()
        while from isa CanonicalExpr && _is_traced_field(from)
            fields = (expr(from.args[2]), fields...)
            from = expr(from.args[1])
        end
        from === name && return all(i == j for (i, j) in zip(fields, path))
    end
    any(a -> _reads_copy(a, name, path), x.args) || any(a -> _reads_copy(a, name, path), values(x.kwargs))
end
# What a submodel gives back. A closure there is called after the body.
_returned(info) = ()
_returned(info::SubModel) = name(info) in keys(parent(info)) ? (name(info) => parent(info)[name(info)],) : ()
# A call that ends with an assignment, a loop or an `if` statement has no value in Stan code. A
# function that doesn't read this argument would leave the statement out.
_check_has_value(value, x) = _is_statement(value) && error(
    applicable(nameof, head(x)) ? "`$(nameof(head(x)))`" : "A closure",
    " is called with an argument that has no value in Stan code: a call whose last statement ",
    "is an assignment, a loop or an `if` statement. Write the value as the last line of that function or closure.")
_is_statement(x) = false
_is_statement(x::StanExpr) = _is_statement(expr(x))
_is_statement(x::Union{AssignmentExpr,UpdatingExpr,IfExpr,ElseIfExpr,ForExpr,WhileExpr,BlockExpr,CanonicalExprV{:(.=)}}) = true
_is_inert_block_stmt(x) = false
_is_inert_block_stmt(x::StanExpr) = _is_inert_expr(expr(x))
_is_inert_expr(::Symbol) = true
_is_inert_expr(::Number) = true
_is_inert_expr(::AbstractString) = true
_is_inert_expr(_) = false
_is_model_decl_scope(::Union{StanModel,SubModel}) = true
_is_model_decl_scope(_) = false
_is_submodel_info(::SubModel) = true
_is_submodel_info(_) = false
_is_getindex_expr(::CanonicalExprV{:getindex}) = true
_is_getindex_expr(_) = false
_is_canonical_expr(::CanonicalExpr) = true
_is_canonical_expr(_) = false
# `_is_ntup_stan_expr(::StanExpr2{<:types.ntup})` is defined after
# `include("functions.jl")`, which defines `module types`.
_is_ntup_stan_expr(_) = false
_is_assign_canonical(::CanonicalExprV{:(=)}) = true
_is_assign_canonical(_) = false
_is_block_canonical(::CanonicalExprV{:block}) = true
_is_block_canonical(_) = false

# A bounded one-dimensional comprehension in an `@deffun` body is syntax sugar
# for the local declaration + indexed-fill loop authors otherwise write by hand:
#
#     [f(i) for i in lo:hi]
#
# becomes (using a per-trace fresh result name):
#
#     result::typeof(f(lo))[hi - lo + 1]
#     for i in lo:hi
#         result[i - lo + 1] = f(i)
#     end
#     result
#
# Keep the accepted surface intentionally narrow.  A fixed `lo:hi` range gives
# both Stan's loop bounds and the output size without inventing collection
# iteration semantics; scalar elements keep the output one-dimensional, and a
# vector element makes it a RaggedVector (`_forward_ragged_comprehension!`).  The
# dedicated errors below prevent Julia's richer generator/filter ASTs from
# falling into the generic `forward!` error or, worse, being partly lowered.

# Parse one comprehension's generator into its value expression, the list of
# `(binding, source)` iteration specs, and whether the comprehension flattens. A
# single symbol-bound `lo:hi` generator is the base case; multi-generator
# (`for i in …, j in …`) forms yield several specs (N-D result), and a tuple
# binding (`(i, xi)`) marks an enumerate/zip source.
#
# A chained comprehension `[expr for i in … for j in …]` parses as
# `flatten(generator(generator(expr, j), i))`: Julia's flattened vector, the
# concatenation of the inner comprehensions. It is read here as the outer
# generator over the inner comprehension `[expr for j in …]` with `flatten`
# set, so it lowers as the ragged comprehension `[[expr for j in …] for i in …]`
# whose flat memory is the result (`_forward_ragged_comprehension!`). A deeper
# chain nests the same way: its inner value is again a flatten.
function _comprehension_generator_specs(x::ComprehensionExpr)
    length(x.args) == 1 || error(
        "@deffun array comprehension: malformed comprehension `", x, "`."
    )
    flatten = x.args[1] isa CanonicalExprV{:flatten}
    generator = flatten ? only(x.args[1].args) : x.args[1]
    generator isa GeneratorExpr || error(
        "@deffun array comprehension: expected exactly one generator, got `", generator, "`. ",
        "Only `[expr for i in lo:hi]` (and its enumerate/zip/N-D, nested and chained forms) is supported."
    )
    length(generator.args) >= 2 || error(
        "@deffun array comprehension: malformed generator `", generator, "`."
    )
    value = generator.args[1]
    flatten && (value = remake(x, value))
    specs = Tuple{Any,Any}[]
    for iteration in generator.args[2:end]
        iteration isa FilterExpr && error(
            "@deffun array comprehension: filtered generators are not supported. ",
            "Write an explicit loop when the output length depends on a condition."
        )
        iteration isa AssignmentExpr || error(
            "@deffun array comprehension: expected a generator binding `i = lo:hi`, got `", iteration, "`."
        )
        idx, range = iteration.args
        (idx isa Symbol || idx isa TupleExpr) || error(
            "@deffun array comprehension: the generator must bind one Symbol or a `(a, b, …)` tuple, got `", idx, "`."
        )
        push!(specs, (idx, range))
    end
    flatten && length(specs) > 1 && error(
        "@deffun array comprehension: a chained comprehension `[expr for i in …, j in … for k in …]` ",
        "flattens a multi-dimensional outer generator. Chain single generators ",
        "(`for i in … for j in … for k in …`) instead."
    )
    value, specs, flatten
end

_is_literal_one(x) = x == 1
_is_literal_one(x::StanExpr) = _is_literal_one(expr(x))

# ── Value-iteration (`for xi in <container>` / `[expr for xi in <container>]`) ──
# A `lo:hi` iteration source forwards to a 2-arg `CanonicalExpr{Colon}` and takes
# the index-iteration path. Any OTHER indexable container (vector/array, or a
# RaggedVector/RaggedMatrix/EachCol/EachRow view usertype) desugars to
# index-iteration binding the user's loop variable to the element:
#     for xi in c          →  for _vi in 1:length(c); xi = c[_vi]; <body>
#     [f(xi) for xi in c]  →  [f(c[_vi]) for _vi in 1:length(c)]
# `length(c)` and `c[_vi]` already dispatch per container type, so no per-type
# loop logic lives here — the same desugar covers every supported container.
_is_bounded_colon(x) =
    x isa StanExpr && expr(x) isa CanonicalExpr{Colon} && length(expr(x).args) == 2
# A Colon-headed range is NEVER value-iterable: a 2-arg `lo:hi` takes the index
# path, and any other arity is a stepped range (`lo:step:hi`) — unsupported, and
# must reject rather than be mistaken for a container (it has ndim ≥ 1).
_is_value_iterable(x::StanExpr) =
    !(expr(x) isa CanonicalExpr{Colon}) &&
    (stan_ndim(type(x)) >= 1 || center_type(type(x)) <: types.usertype)
_is_value_iterable(::Any) = false

_fresh_value_index(info) = _fresh_inline_name(:value_index__vi_, info)

# Loop bound: `1:length(container)`. `length` dispatches per container type —
# `num_elements(x)` for vectors/arrays, `cols(X)` / `num_elements(ends)` for the
# view usertypes. For an array of vectors, row vectors or matrices, the loop goes
# through its entries, Stan's `size(x)` (todo 13u7ojs). `length` counts what it does in
# Julia, where an array of matrices is one array of numbers (`_is_vector_array`).
#
# Inside a UDF the result is sized `num_elements(x)` for an argument `x`; at a
# call site that size is the argument's declared shape (`vector[K] theta` gives
# `K`, passes.jl `_deanon_element_count`), so a parameter argument still sizes
# its result by data.
_value_iter_count(container) = CanonicalExpr(Colon(), 1, _entry_count(container))
_entry_count(container) =
    CanonicalExpr(_is_array_of_containers(type(container)) ? _array_entries : length, container)
# An array of numbers with two dimensions is a matrix in Julia, whose loop goes
# through the numbers, so it keeps its `length`.
_is_array_of_containers(t) =
    center_type(t) <: Union{types.any_vector,types.matrix} && l_ndim(t) >= 1 ||
    _is_scalar_array(t) && l_ndim(t) >= 3
# An array of vectors or row vectors, in Julia an array whose entries are the vectors.
_is_vector_array(t) = center_type(t) <: types.any_vector && l_ndim(t) >= 1
# Prints as Stan's `size`. `size` itself is not used, since Julia's gives a tuple.
_array_entries(x::AbstractVector) = length(x)
_array_entries(x::AbstractArray) = size(x, 1)
_value_iter_elem(container, vi) = _is_number_table(type(container)) ?
    _number_table_elem(container, vi) : CanonicalExpr(getindex, container, vi)
# A loop over a matrix, or over an array of numbers with two dimensions, goes through its
# numbers column by column, as in Julia. One index would read a row (todo 11x9ic6).
_is_number_table(t) = center_type(t) <: types.matrix && l_ndim(t) == 0 ||
    _is_scalar_array(t) && l_ndim(t) == 2
_number_table_elem(container, vi) = begin
    before = CanonicalExpr(-, vi, 1)
    n = _number_table_size(container, 1)
    column = CanonicalExpr(÷, before, n)
    CanonicalExpr(getindex, container,
        CanonicalExpr(+, CanonicalExpr(-, before, CanonicalExpr(*, column, n)), 1), CanonicalExpr(+, column, 1))
end
_number_table_size(container, d) = canonical(center_type(type(container)) <: types.matrix ?
    (d == 1 ? :(rows($container)) : :(cols($container))) : :(dims($container)[$d]))

# ── Save/restore a set of names around a scoped loop body ─────────────────────
# Loop indices and element bindings must not leak into the enclosing block. Values
# in `info` are always StanExprs, so `nothing` is a safe "was-unbound" sentinel.
_save_scope(info, names) = Dict{Symbol,Any}(n => (n in keys(info) ? info[n] : nothing) for n in names)
_restore_scope!(info, saved) = for (n, old) in saved
    old === nothing ? (n in keys(info) && pop!(info, n)) : (info[n] = old)
end

# ── Loop-body scope in @deffun bodies ─────────────────────────────────────────
# A `for`/`while` body is a local scope in Julia AND in the Stan block it emits:
# a plain `=` to a fresh name inside it declares that name inside the loop's
# `{ … }`, so the binding must not outlive the body. Kept, a later plain `=` to
# the same name — in a sibling loop, or after the loop — traced as a
# reassignment of a binding Stan no longer has in scope and emitted a bare
# `name = rhs;` that stanc rejects (snag `deffun-sibling-l-01df6260`). Names
# bound before the body keep their (possibly reassigned) binding, and the
# function-level `return` channel `RV_NAME` is not a local. Model / submodel
# scope traces only compiler-owned loops, where re-binding a name is refused
# rather than reassigned, so it keeps its bindings.
_with_loop_scope(body::Function, info) = body()
# Count the loops a model-scope trace is inside (`TraceContext.loop_depth`).
_with_compiler_loop(body::Function, info) = begin
    context = _trace_context(info)
    context === nothing && return body()
    context.loop_depth += 1
    try
        body()
    finally
        context.loop_depth -= 1
    end
end
_in_compiler_loop(info) = (context = _trace_context(info); context !== nothing && context.loop_depth > 0)
_with_loop_scope(body::Function, info::AbstractDict) = begin
    outer = Set(keys(info))
    try
        _with_stmt_frame(_ -> body(), info, Any[]; boundary=true)
    finally
        for name in collect(keys(info))
            name in outer || name === RV_NAME || pop!(info, name)
        end
    end
end

# ── Branch scope in @deffun bodies ────────────────────────────────────────────
# Julia's `if` introduces no scope: a name first bound inside a branch is a
# local of the enclosing function or loop body, so it may be bound in several
# branches and read after the `if`. Each branch of the emitted Stan `if` is a
# block of its own, so a declaration inside one branch is out of scope in the
# next branch and after the `if` (todo `03y3dhn`, found with snag
# `deffun-sibling-l-01df6260`).
#
# So every branch traces in its own binding scope, like a loop body, and a
# fresh name that the code after the `if` reads is HOISTED: declared once in
# the enclosing block, just before the `if`, with each in-branch binding
# emitted as a plain reassignment. The names to hoist are decided before the
# branches are traced, from the statements that follow the `if`
# (`_live_after`); the declared type joins the branches' bindings
# (`_join_branch_types`). A fresh name nothing reads after the `if` keeps its
# in-branch declaration, so branch-local temporaries emit as before.

# The statement lists being traced, innermost last, so that an `if` can see
# what follows it. A loop body pushes a boundary: its bindings end with it.
struct _StmtFrame
    info::Any
    stmts::Any
    pos::Base.RefValue{Int}
    boundary::Bool
end
_stmt_frames(info) = _trace_field(info, :stmt_frames)
_branch_scopes(info) = _trace_field(info, :branch_scopes)
_with_stmt_frame(body::Function, info, stmts; boundary=false) = body(nothing)
_with_stmt_frame(body::Function, info::AbstractDict, stmts; boundary=false) = begin
    frames = _stmt_frames(info)
    frames === nothing && return body(nothing)
    frame = _StmtFrame(info, stmts, Ref(0), boundary)
    push!(frames, frame)
    try
        body(frame)
    finally
        pop!(frames) === frame || error("internal: unbalanced @deffun statement frames.")
    end
end
_at_stmt!(::Nothing, i) = nothing
_at_stmt!(frame::_StmtFrame, i) = (frame.pos[] = i; nothing)

# Does `x` refer to `name`? A loop, comprehension or closure variable of the
# same name shadows it. `targets=false` skips the bound name of a plain or
# typed `name = rhs` binding, so only reads count.
_mentions(x, name; targets=true) = false
_mentions(x::Symbol, name; targets=true) = x === name
_mentions(x::Expr, name; targets=true) = any(a -> _mentions(a, name; targets), x.args)
_mentions(x::StanExpr, name; targets=true) = _mentions(expr(x), name; targets)
_mentions(x::CanonicalExpr{Val{H}}, name; targets=true) where {H} =
    H === name || _mentions_args(x, name; targets)
_mentions(x::CanonicalExpr, name; targets=true) = _mentions_args(x, name; targets)
_mentions_args(x::CanonicalExpr, name; targets) =
    any(a -> _mentions(a, name; targets), x.args) ||
    any(v -> _mentions(v, name; targets), values(x.kwargs))
_mentions(x::AssignmentExpr, name; targets=true) = begin
    lhs, rhs = x.args
    if !targets && _binding_name(lhs) === name
        _mentions(rhs, name; targets) || _mentions(_decl_annotation(lhs), name; targets)
    else
        _mentions_args(x, name; targets)
    end
end
_mentions(x::ForExpr, name; targets=true) = _loop_reads(x, name, body -> _mentions(body, name; targets))
_mentions(x::GeneratorExpr, name; targets=true) = begin
    value, clauses... = x.args
    for clause in clauses
        _is_assign_canonical(clause) || return _mentions_args(x, name; targets)
        _mentions(clause.args[2], name; targets) && return true
        _bound_by(clause.args[1], name) && return false
    end
    _mentions(value, name; targets)
end
_mentions(x::CanonicalExprV{:->}, name; targets=true) =
    !_mentions(x.args[1], name) && _mentions(x.args[2], name; targets)

_binding_name(x::Symbol) = x
_binding_name(x::DeclExpr) = x.args[1] isa Symbol ? x.args[1] : nothing
_binding_name(_) = nothing
_decl_annotation(x::DeclExpr) = x.args[2]
_decl_annotation(_) = nothing
_bound_by(x::Symbol, name) = x === name
_bound_by(x::TupleExpr, name) = any(a -> _bound_by(a, name), x.args)
_bound_by(_, name) = false
# A `for` head is one `var = range` clause, or a `:block` of them (one-line
# nested loops); a clause's ranges see the variables of the clauses before it.
_loop_clauses(head::BlockExpr) = filter(c -> !(c isa LineNumberNode), head.args)
_loop_clauses(head) = (head,)
_loop_reads(x::ForExpr, name, body_reads) = begin
    head, body = x.args
    for clause in _loop_clauses(head)
        _is_assign_canonical(clause) || return _mentions(clause, name)
        _mentions(clause.args[2], name) && return true
        _bound_by(clause.args[1], name) && return false
    end
    body_reads(body)
end

# How a statement uses `name`: `:read` when some path through it reads `name`
# before rebinding it, `:kill` when every path rebinds `name` (or leaves the
# block) first, `:none` when neither, so the statements after it decide.
_liveness(x, name) = _mentions(x, name) ? :read : :none
_liveness(::LineNumberNode, name) = :none
_liveness(x::BlockExpr, name) = _seq_liveness(x.args, name)
_liveness(x::AssignmentExpr, name) =
    _binding_name(x.args[1]) === name ? (_mentions(x, name; targets=false) ? :read : :kill) :
    (_mentions(x, name) ? :read : :none)
_liveness(x::Union{IfExpr,ElseIfExpr}, name) = begin
    _mentions(x.args[1], name) && return :read
    arms = (_liveness(x.args[2], name), length(x.args) == 3 ? _liveness(x.args[3], name) : :none)
    :read in arms ? :read : all(==(:kill), arms) ? :kill : :none
end
_liveness(x::ReturnExpr, name) = _mentions(x, name) ? :read : :kill
_liveness(::Union{BreakExpr,ContinueExpr}, name) = :kill
# A loop body may run zero times, so a rebinding inside it never kills.
_liveness(x::ForExpr, name) = _loop_reads(x, name, body -> _liveness(body, name) === :read) ? :read : :none
_liveness(x::WhileExpr, name) =
    (_mentions(x.args[1], name) || _liveness(x.args[2], name) === :read) ? :read : :none
_seq_liveness(stmts, name) = begin
    for stmt in stmts
        r = _liveness(stmt, name)
        r === :none || return r
    end
    :none
end
# Is `name` read after the statement being traced, before being rebound? The
# walk covers the rest of each enclosing statement list of this binding table,
# up to the nearest loop body.
_live_after(name; info) = begin
    frames = _stmt_frames(info)
    frames === nothing && return false
    for k in reverse(eachindex(frames))
        frame = frames[k]
        (frame.info === info && !frame.boundary) || break
        r = _seq_liveness(view(frame.stmts, frame.pos[]+1:lastindex(frame.stmts)), name)
        r === :none || return r === :read
    end
    false
end

# Names a branch may bind fresh: a plain or typed `name = rhs` anywhere in it,
# except inside a nested loop, comprehension or closure (their own scopes).
_branch_bound_names!(acc, x) = acc
_branch_bound_names!(acc, x::CanonicalExpr) = (foreach(a -> _branch_bound_names!(acc, a), x.args); acc)
_branch_bound_names!(acc, x::AssignmentExpr) = begin
    name = _binding_name(x.args[1])
    name === nothing || name in acc || push!(acc, name)
    _branch_bound_names!(acc, x.args[2])
end
_branch_bound_names!(acc, ::Union{ForExpr,WhileExpr,ComprehensionExpr,GeneratorExpr,CanonicalExprV{:->}}) = acc
# An `if`/`elseif`/`else` chain, including an `if` placed directly in an else
# slot (rendered `else if`), is ONE statement whose branches share one scope.
_foreach_branch(f, x::Union{IfExpr,ElseIfExpr}) = begin
    f(x.args[2])
    length(x.args) == 3 && _foreach_else_branch(f, x.args[3])
    nothing
end
_foreach_else_branch(f, x::Union{IfExpr,ElseIfExpr}) = _foreach_branch(f, x)
_foreach_else_branch(f, x) = f(x)

mutable struct _BranchScope
    info::Any
    # Fresh names this `if` declares before itself.
    hoist::Vector{Symbol}
    branch::Int
    branches::Vector{Any}
    # Per branch, the fresh bindings it made (popped when it ends).
    introduced::Vector{OrderedDict{Symbol,Any}}
    # Per hoisted name bound in this `if`: (branch, Stan type) of each binding.
    records::Dict{Symbol,Vector{Tuple{Int,StanType}}}
end
_BranchScope(info, hoist) = _BranchScope(info, hoist, 0, Any[], OrderedDict{Symbol,Any}[], Dict{Symbol,Vector{Tuple{Int,StanType}}}())

_hoist_owner(name; info) = begin
    scopes = _branch_scopes(info)
    scopes === nothing ? nothing : findlast(s -> s.info === info && name in s.hoist, scopes)
end
_is_hoisted(name; info) = _is_hoisted(name, info)
_is_hoisted(name, info) = false
_is_hoisted(name, info::AbstractDict) = _hoist_owner(name; info) !== nothing

# A fresh binding of a hoisted name. Its declaration is emitted before the
# `if` (`_close_branch_name!`), so the binding is a plain reassignment.
_bind_hoisted!(name, t::StanType, rhs; info) = begin
    @assert center_type(t) != types.anything "tracetype not defined for $name = $(short_expr(rhs))!"
    scopes = _branch_scopes(info)
    for scope in view(scopes, _hoist_owner(name; info):lastindex(scopes))
        scope.info === info || continue
        push!(get!(() -> Tuple{Int,StanType}[], scope.records, name), (scope.branch, t))
    end
    # Bound on more than one path, a hoisted name has no single defining
    # expression — like a reassigned local (functions.jl `forward_return!`).
    let defs = _return_size_defs(info)
        defs === nothing || (defs[name] = nothing)
    end
    info[name] = _hoisted_value(name, t; info)
    _trace_stan_expr(CanonicalExpr(Symbol(".="), info[name], rhs), info)
end
_hoisted_value(name, t; info) = StanExpr(name, remake(t, [
    maybe_lazy_size(name, i, sizei, t; info) for (i, sizei) in enumerate(stan_size(t))
]...; value=missing, decl_role=:derived))

# An inlined helper's body runs at the call site, so at model scope its `if` is a
# model-scope statement (todo 0lwjxrc). Like a helper `while` loop it is one
# unit: its conditions decide which branch runs, so every local a branch
# updates depends on them and takes their qualifier, and the whole statement
# lands in the block of those locals (passes.jl). A branch is a block of its
# own in the emitted Stan, so a name it binds afresh is declared inside it and
# ends with it. A `@deffun` body hoists such a name when later code reads it
# ("Branch scope" above); at model scope that is not built, and the later read
# is refused with the remedy (`_branch_local_hint`).
_forward_if!(x, info) = begin
    _is_model_decl_scope(info) || return _trace_stan_expr(
        remake(x, _forward_condition!(x.args[1]; info), forward!(x.args[2:end]; info)...), info)
    conds = Any[]
    traced = _forward_model_if!(x, conds; info)
    _settle_writes!(traced, append!(conds, _check_reads(traced)); info)
    traced
end
_forward_model_if!(x::Union{IfExpr,ElseIfExpr}, conds; info) = begin
    cond = _forward_condition!(x.args[1]; info)
    _branch_conditions!(conds, cond)
    branches = _in_branches(x; info) do
        tight = _tight_types(info)
        then = _forward_model_branch!(x.args[2]; info)
        length(x.args) == 3 ? (then, _in_else(() -> _forward_model_else!(x.args[3], conds; info), tight, x.args[2:3]; info)) : (_or_as_before!(tight, x.args[2]; info); (then,))
    end
    _trace_stan_expr(remake(x, cond, branches...), info)
end
_forward_model_else!(x::Union{IfExpr,ElseIfExpr}, conds; info) = _in_braces(() -> _forward_model_if!(x, conds; info); info)
_forward_model_else!(x, conds; info) = _forward_model_branch!(x; info)
_forward_model_branch!(branch; info) = begin
    fresh = filter!(name -> !(name in keys(info)), _branch_bound_names!(Symbol[], branch))
    traced = forward!(branch; info)
    context = _trace_context(info)
    for name in fresh
        name in keys(info) || continue
        context === nothing || push!(context.branch_locals, name)
        pop!(info, name)
    end
    traced
end
# An `elseif` condition is a block holding the condition (Julia's parse). It is
# one expression, not a statement list: `forward!(::BlockExpr)` drops a bare
# name or literal as an inert statement, which left `elseif flag` with no
# condition (snag `deffun-elseif-co-7d5c37fa`). Keep every expression. The
# statements an `@inline` helper called in the condition needs first stay in the
# block, ahead of the condition, so they run only where Julia evaluates it
# (show.jl `_elseif_branch`); an `if` condition's go before the `if`.
_forward_condition!(x; info) = _as_condition(forward!(x; info); info)
_forward_condition!(x::BlockExpr; info) = _with_trace_state(info, :inline_pending, Any[]) do
    pending, seen = _get_inline_pending(info), length(_trace_field(info, :changes, ()))
    args = Any[]
    for arg in x.args
        resolved = forward!(arg; info)
        pending === nothing || (append!(args, pending); empty!(pending))
        push!(args, resolved)
    end
    isempty(args) || (args[end] = _as_condition(args[end]; info))
    _close_changes!(seen; info)
    remake(x, args...)
end
_branch_conditions!(acc, x::StanExpr) = push!(acc, x)
# The statements before the condition only compute what it reads.
_branch_conditions!(acc, x::BlockExpr) = begin
    i = findlast(a -> !(a isa LineNumberNode), x.args)
    i === nothing ? acc : _branch_conditions!(acc, x.args[i])
end
_branch_conditions!(acc, x) = acc
# The calls without a value that a control statement holds, as `check(a)`. The statement can't run
# in a block before the one that has what they read.
_void_calls!(acc, x) = acc
_void_calls!(acc, x::DocumentExpr) = _void_calls!(acc, x.args[2])
_void_calls!(acc, x::BlockExpr) = (foreach(s -> _void_calls!(acc, s), x.args); acc)
_void_calls!(acc, x::StanExpr) = expr(x) isa Union{ForExpr,WhileExpr,IfExpr,ElseIfExpr,BlockExpr} ? _void_calls!(acc, expr(x)) :
    _is_void_call(x) ? push!(acc, x) : acc
_void_calls!(acc, x::Union{ForExpr,WhileExpr}) = _void_calls!(acc, x.args[2])
# An elseif condition can contain statements from an inlined call before its final test.
_void_calls!(acc, x::Union{IfExpr,ElseIfExpr}) = (foreach(s -> _void_calls!(acc, s), x.args); acc)
# With what says whether and how often they run, as `a` in `if a > 1; reject("…"); end`.
_check_reads(x) = (calls = _void_calls!(Any[], x); isempty(calls) ? calls : append!(calls, _decisions(x, :whole)))
_branch_local_hint(name; info) = begin
    context = _trace_context(info)
    (context !== nothing && name in context.branch_locals) || return ""
    local_name = replace(String(name), r"__il_\d+$" => "")
    string(" `", local_name, "` is a local of an inlined helper, first bound inside an `if` ",
        "branch: in the emitted Stan it ends with that branch. Bind `", local_name,
        "` before the `if`, or drop `@inline`.")
end
_forward_if!(x, info::AbstractDict) = begin
    hoist = Symbol[]
    _foreach_branch(branch -> _branch_bound_names!(hoist, branch), x)
    filter!(name -> !(name in keys(info)) && _hoist_owner(name; info) === nothing && _live_after(name; info), hoist)
    scope = _BranchScope(info, hoist)
    scopes = _branch_scopes(info)
    scopes === nothing || push!(scopes, scope)
    traced = try
        _forward_if_chain!(x, scope; info)
    finally
        scopes === nothing || pop!(scopes) === scope || error("internal: unbalanced @deffun branch scopes.")
    end
    for name in unique!(collect(Iterators.flatten(keys.(scope.introduced))))
        _close_branch_name!(scope, name; info)
    end
    traced
end
_forward_if_chain!(x::Union{IfExpr,ElseIfExpr}, scope; info) = begin
    cond = _forward_condition!(x.args[1]; info)
    branches = _in_branches(x; info) do
        tight = _tight_types(info)
        then = _forward_branch!(x.args[2], scope; info)
        length(x.args) == 3 ? (then, _in_else(() -> _forward_else!(x.args[3], scope; info), tight, x.args[2:3]; info)) : (_or_as_before!(tight, x.args[2]; info); (then,))
    end
    _trace_stan_expr(remake(x, cond, branches...), info)
end
_forward_else!(x::Union{IfExpr,ElseIfExpr}, scope; info) = _in_braces(() -> _forward_if_chain!(x, scope; info); info)
_forward_else!(x, scope; info) = _forward_branch!(x, scope; info)
_forward_branch!(x, scope; info) = begin
    scope.branch += 1
    push!(scope.branches, x)
    outer = Set(keys(info))
    try
        forward!(x; info)
    finally
        introduced = OrderedDict{Symbol,Any}()
        for name in collect(keys(info))
            name in outer || name === RV_NAME || (introduced[name] = pop!(info, name))
        end
        push!(scope.introduced, introduced)
        # A later write in the branch can have taken a bound off what the first one bound.
        for (name, value) in introduced
            records = get(scope.records, name, ())
            for (i, (branch, T)) in enumerate(records)
                branch == scope.branch && (records[i] = (branch, _with_reading(_common_type(T, type(value)), type(value), T)))
            end
        end
    end
end

# After the branches: declare a hoisted name before the `if` (or, when an
# enclosing `if` hoists it, rebind it for the rest of the enclosing branch);
# leave a branch-local name out of scope.
_close_branch_name!(scope, name; info) = begin
    bound = [b for (b, introduced) in enumerate(scope.introduced) if haskey(introduced, name)]
    records = get(scope.records, name, nothing)
    if records !== nothing
        aliased = setdiff(bound, first.(records))
        isempty(aliased) || error(
            "@deffun `if`: `", name, "` is read after the `if`, so it is declared before it, but branch ",
            first(aliased), " binds it to a value that emits no Stan variable (a closure, ragged or ",
            "column view, …) while another branch binds a Stan value. Bind it the same way in every branch."
        )
        t = _join_branch_types(scope, name, records; info)
        if name in scope.hoist
            for size in stan_size(t), sym in _size_symbols!(Symbol[], size)
                sym in keys(info) || error(
                    "@deffun `if`: `", name, "` is bound inside an `if` branch and read after the `if`, so ",
                    "it is declared before the `if` — but its size `", expr(size), "` refers to `", sym,
                    "`, which is bound inside the branch. Bind `", sym, "` before the `if`."
                )
            end
            pending = _get_inline_pending(info)
            pending === nothing && error("internal: no enclosing statement list to declare `", name, "` in.")
            info[name] = StanExpr(name, t)
            push!(pending, _trace_stan_expr(CanonicalExpr(:(::), StanExpr(name, _local_decl_type(t))), info))
        end
        info[name] = _hoisted_value(name, t; info)
        info[name] = _with_present_sizes(info[name]; info)
    elseif name in scope.hoist || _hoist_owner(name; info) !== nothing || _live_after(name; info)
        # A value that emits no Stan variable (a closure, ragged or column
        # view) has nothing to hoist; it outlives its branch as before. Which
        # one a later read sees cannot depend on the runtime condition, so
        # only one branch may bind it.
        length(bound) == 1 || error(
            "@deffun `if`: `", name, "` is bound in several branches of an `if` and read after it, ",
            "but not to a Stan value that can be declared before the `if` (a closure, ragged or ",
            "column view, …). Bind it once before the `if`."
        )
        info[name] = scope.introduced[only(bound)][name]
    end
    nothing
end
_size_symbols!(acc, x::StanExpr) = _size_symbols!(acc, expr(x))
_size_symbols!(acc, x::Symbol) = push!(acc, x)
_size_symbols!(acc, x::CanonicalExpr) = (foreach(a -> _size_symbols!(acc, a), x.args); acc)
_size_symbols!(acc, _) = acc

# The type a hoisted name is declared with: the bindings' common type, with
# `int` widened to `real` (Stan converts on assignment). Sizes must agree.
_join_branch_types(scope, name, records; info) = begin
    types_ = last.(records)
    # A `simplex` and an `ordered` vector are both vectors.
    reduce(typejoin, center_type.(types_)) in center_type.(types_) || (types_ = map(_local_decl_type, types_))
    centers = center_type.(types_)
    joined = reduce(typejoin, centers)
    k = findfirst(==(joined), centers)
    k === nothing && error(
        "@deffun `if`: `", name, "` is read after the `if`, so it is declared once before it, but its ",
        "branches bind it to incompatible Stan types (", join(unique(string.(types_)), ", "),
        "). Bind values of one type in every branch."
    )
    t = types_[k]
    # A `cholesky_factor_corr[K]` is a `matrix[K, K]`.
    size_t = stan_size(_local_decl_type(t))
    aliases = _typed_assignment_aliases(info)
    for (branch, tb) in records
        size_b = stan_size(_local_decl_type(tb))
        same_size = length(size_b) == length(size_t) &&
            all(i -> _typed_assignment_dim_matches(size_t[i], size_b[i], aliases), eachindex(size_t))
        (same_size && (!(joined <: types.tup) || string(_local_decl_type(tb)) == string(_local_decl_type(t)))) || error(
            "@deffun `if`: `", name, "` is read after the `if`, so it is declared once before it, but its ",
            "branches bind it to `", t, "` and `", tb, "`. Bind values of one shape in every branch."
        )
        # A widened branch must not read its binding back: the tracer would
        # type that read as `int` where Stan has the declared `real`.
        center_type(_local_decl_type(tb)) === center_type(_local_decl_type(t)) || !_mentions(scope.branches[branch], name; targets=false) || error(
            "@deffun `if`: `", name, "` is read after the `if`, so it is declared once before it as `",
            t, "`, but branch ", branch, " binds it to `", tb, "` and reads it back. Bind a `", t,
            "` there (e.g. `", name, " = 1.0`), or bind the name before the `if`."
        )
    end
    remake(foldl(_common_type, types_; init=t); value=missing, decl_role=:derived)
end

# ── Destructuring iteration: `enumerate(c)` / `zip(a, b, …)` ──────────────────
# `for (i, xi) in enumerate(c)` / `for (ai, bi) in zip(a, b)` (and their
# comprehension forms) bind a TUPLE of names per step. `enumerate`/`zip` survive
# canonicalisation as symbol-headed `CanonicalExprV{:enumerate}`/`{:zip}` calls
# (they are never forwarded on their own). Both desugar to ordinary index
# iteration binding the element name(s) to `container[idx]`; `length`/`getindex`
# dispatch per container, so every supported container works with no per-type
# logic. Returns `(idx::Symbol, range, preludes)` where `range` is a raw `lo:hi`
# canonical expr (re-forwarded by each consumer) and `preludes` is a
# `Vector{Pair{Symbol,<raw element expr>}}` of `name => container[idx]` bindings.
_checked_iterable(c, ctx, what) = begin
    _is_value_iterable(c) || error(
        "@deffun `", ctx, "`: ", what, " must be an indexable container, got Stan type `",
        sigtype(type(c)), "`."
    )
    c
end
# `1:min(count(c1), count(c2), …)` — zip stops at the shortest container.
_zip_count(containers) = CanonicalExpr(Colon(), 1, foldl(
    (acc, c) -> CanonicalExpr(min, acc, _entry_count(c)),
    containers[2:end]; init=_entry_count(containers[1])
))
# `sources` are the traced containers (`_iteration_sources`).
function _destructure_iteration(lhs::TupleExpr, source_raw, sources; info)
    names = lhs.args
    if source_raw isa CanonicalExprV{:enumerate}
        iname, ename = names
        container = only(sources)
        # `enumerate`'s first slot IS the 1-based position, so it doubles as the
        # loop index; the element name binds to `container[i]`.
        return iname, _value_iter_count(container), Pair{Symbol,Any}[ename => _value_iter_elem(container, iname)]
    end
    vi = _fresh_value_index(info)
    vi, _zip_count(sources), Pair{Symbol,Any}[names[k] => _value_iter_elem(sources[k], vi) for k in eachindex(names)]
end
# What a loop or a generator goes through, traced: the containers of `enumerate` and `zip`, or
# the one source.
# `p.c` of a record that is written out stands for the array itself.
_iteration_source(x; info) = _one_draw(_selected_part(forward!(x; info)); info)
_iteration_sources(lhs, source_raw; info) = Any[_iteration_source(source_raw; info)]
_iteration_sources(lhs::TupleExpr, source_raw; info) = begin
    names = lhs.args
    all(n -> n isa Symbol, names) || error(
        "@deffun destructuring iteration: the tuple binding must contain only names, got `", lhs, "`."
    )
    traced(a, ctx, what) = _checked_iterable(_iteration_source(a; info), ctx, what)
    if source_raw isa CanonicalExprV{:enumerate}
        length(source_raw.args) == 1 || error(
            "@deffun `enumerate(c)`: expected exactly one container argument, got ", length(source_raw.args), "."
        )
        length(names) == 2 || error(
            "@deffun `enumerate(c)`: bind exactly two names `(i, xi)` (index and element), got `", lhs, "`."
        )
        Any[traced(source_raw.args[1], "enumerate(c)", "the container `c`")]
    elseif source_raw isa CanonicalExprV{:zip}
        length(source_raw.args) >= 1 || error("@deffun `zip(…)`: expected at least one container argument.")
        length(names) == length(source_raw.args) || error(
            "@deffun `zip(a, b, …)`: the binding has ", length(names), " names but zip has ",
            length(source_raw.args), " containers — they must match."
        )
        Any[traced(a, "zip(…)", string("container ", k)) for (k, a) in enumerate(source_raw.args)]
    else
        error(
            "@deffun destructuring `for (…) in <source>`: a tuple binding requires `enumerate(…)` ",
            "or `zip(…)` as the iteration source, got `", source_raw, "`."
        )
    end
end

# Normalize one comprehension generator binding into an index-iteration plan:
# `(idx::Symbol, range, preludes)`. A tuple binding routes through the shared
# enumerate/zip destructuring; a plain `i in lo:hi` keeps the user's index and has
# no preludes; a container value-iterates with a fresh index and one element
# prelude. `range` is raw for the container/tuple cases (re-forwarded by the
# caller) and an already-forwarded StanExpr for the plain-range case.
function _comprehension_iter(lhs, source_raw, sources; info)
    lhs isa TupleExpr && return _destructure_iteration(lhs, source_raw, sources; info)
    lhs isa Symbol || error(
        "@deffun array comprehension: the generator must bind a Symbol or `(a, b, …)` tuple, got `", lhs, "`."
    )
    source = only(sources)
    _is_bounded_colon(source) && return lhs, source, Pair{Symbol,Any}[]
    _is_value_iterable(source) || error(
        "@deffun array comprehension: the generator must use one bounded `lo:hi` range ",
        "or an indexable container. Got an iteration source of Stan type `",
        sigtype(type(source)), "` (stepped-range and filtered generators are unsupported)."
    )
    vi = _fresh_value_index(info)
    vi, _value_iter_count(source), Pair{Symbol,Any}[lhs => _value_iter_elem(source, vi)]
end

# The plans of a comprehension. One over a matrix has the matrix's shape in Julia, so it goes
# through the rows and the columns.
function _comprehension_plans(specs, flatten, sources; info)
    plans = Any[_comprehension_iter(lhs, src, s; info) for ((lhs, src), s) in zip(specs, sources)]
    any(p -> any(_reads_number_table, last.(p[3])), plans) || return plans
    length(plans) == 1 && length(plans[1][3]) == 1 && !flatten || error(
        "@deffun array comprehension: a matrix `M` can only be gone through by the one generator of a ",
        "comprehension, as `for m in M` or `for (i, m) in enumerate(M)`. Go through its rows and ",
        "columns instead: `for i in 1:rows(M), j in 1:cols(M)`, with `M[i, j]`.")
    position, _, preludes = only(plans)
    name, element = only(preludes)
    table = element.args[1]
    row, column = _fresh_value_index(info), _fresh_inline_name(:value_column__vi_, info)
    n, m = _number_table_size(table, 1), _number_table_size(table, 2)
    [(row, CanonicalExpr(Colon(), 1, n), Pair{Symbol,Any}[]),
        (column, CanonicalExpr(Colon(), 1, m), Pair{Symbol,Any}[
            position => CanonicalExpr(+, CanonicalExpr(*, CanonicalExpr(-, column, 1), n), row),
            name => CanonicalExpr(getindex, table, row, column)])]
end
_reads_number_table(x::CanonicalExpr{typeof(getindex)}) = _is_number_table(type(x.args[1]))

# Fresh, non-underscore-leading comprehension local names (`_is_trace_scratch_name`):
# the result, and a ragged result's group lengths and ends.
_fresh_comprehension_result(info, role=:result) =
    _fresh_inline_name(Symbol(:comprehension_, role, :__lc_), info)
_is_comprehension_name(name) = name isa Symbol && occursin(r"(^|_)comprehension_result__lc_\d+$", String(name))
# The memory of another name for such a result, or of a list made from one (builtin.jl `_with_own_memory`).
_fresh_copied_memory(info) = _fresh_inline_name(:copied_comprehension_result__lc_, info, _next_copy_id)
_is_copied_memory(name) = _is_comprehension_name(name) && occursin(r"(^|_)copied_comprehension_result__lc_\d+$", String(name))
# Output index for one dimension: the loop index for a `1:hi` range, else the
# dense offset `(i - lo) + 1`.
_result_index(emitted_idx, lo; info) = _is_literal_one(lo) ? emitted_idx :
    forward!(CanonicalExpr(+, CanonicalExpr(-, emitted_idx, lo), 1); info)

# One comprehension lowers to a typed result local + a (possibly nested) fill loop:
#
#     [f(i, j) for i in 1:n, j in 1:m]
#   →
#     result::<matrix|array[n,m]>[n, m]
#     for i in 1:n; for j in 1:m; result[i, j] = f(i, j); end; end
#     result
#
# `_comprehension_generator_specs` yields one `(binding, source)` per generator;
# `_comprehension_iter` normalises each to `(idx, range, preludes)` (handling
# `lo:hi`, value-iterated containers, and enumerate/zip). All indices + element
# bindings are in scope when the element expression is forwarded, so a
# multi-generator comprehension is exactly N nested single-index loops. SLIC scalar
# containers are at most 2-D, so a 3-D+ comprehension rejects loudly.
function forward!(x::ComprehensionExpr; info)
    value_raw, specs, flatten = _comprehension_generator_specs(x)
    pending = _get_inline_pending(info)
    pending === nothing && error(
        "@deffun array comprehension lowering requires a statement context; ",
        "bind or return the comprehension from an @deffun body."
    )
    length(specs) <= 2 || error(
        "@deffun array comprehension: ", length(specs), "-dimensional comprehensions are unsupported ",
        "(SLIC scalar containers are at most 2-D). Write explicit nested loops filling a typed result."
    )
    # If a function around it was given `b[1:2]`, that copy is for the whole function (`_expand_inline!`).
    hold(_, v, changes) = begin
        held, apart = map(s -> _held_before(s, changes; info), v), _trace_field(info, :apart)
        apart === nothing || append!(apart, s for (s, h) in zip(v, held) if h !== s && _is_vectors_part(s))
        held
    end
    _trace_held([_iteration_sources(lhs, src; info) for (lhs, src) in specs]; info, hold) do sources
        _with_trace_state(info, :loop_sources, (_trace_field(info, :loop_sources, ())..., Iterators.flatten(sources)...)) do
            _forward_comprehension(value_raw, specs, flatten, sources, pending; info)
        end
    end
end
function _forward_comprehension(value_raw, specs, flatten, sources, pending; info)
    plans = _comprehension_plans(specs, flatten, sources; info)
    ndim = length(plans)
    ranges = [forward!(p[2]; info) for p in plans]
    result_sizes = Tuple(stan_size(r, 1) for r in ranges)

    scope_names = Symbol[]
    for p in plans
        push!(scope_names, p[1])
        append!(scope_names, Symbol[pp.first for pp in p[3]])
    end
    saved = _save_scope(info, scope_names)
    emitted_idxs = Vector{Any}(undef, ndim)
    try
        # Inline calls (and the element bindings) may contribute pre-statements.
        # Isolate them so they stay INSIDE the innermost loop instead of leaking
        # into the enclosing block.
        seen = length(_trace_field(info, :changes, ()))
        value, loop_stmts = _in_rounds(value_raw; info) do; _in_braces(; info) do; _with_trace_state(info, :inline_pending, Any[]) do
            for (k, p) in enumerate(plans)
                idx_k = p[1]
                info[idx_k] = StanExpr(idx_k, StanType(types.int; qual=:data))
                emitted_idxs[k] = info[idx_k]
                for (v, elem) in p[3]
                    info[v] = _map_rows(forward!(elem; info), false; info)
                end
            end
            # In Julia, the matrix `M` of `f(M) for M in T` is a copy from the start of the round, and the
            # vector `v` of `f(v) for v in a` is the one from there, also if the element gives `a[1]` a new one.
            copied = Symbol[v for p in plans for (v, _) in p[3] if _is_copied_row(info[v]) || _array_entry(info[v], false) !== nothing]
            value = isempty(copied) ? forward!(value_raw; info) : _trace_held(Any[info[v] for v in copied]; info,
                changed=(v, changes) -> _partial_vectors(v) && first(_vector_changes(v, changes)) || _reads_changed(v, changes),
                hold=(_, v, changes) -> _partial_vectors(v) ? _held_vectors(v, changes; info) : _held_before(v, changes; info)) do held
                foreach((v, h) -> info[v] = h, copied, held)
                forward!(value_raw; info)
            end
            value isa StanExpr || error(
                "@deffun array comprehension: element expression forwarded to `",
                typeof(value), "`, expected a scalar Stan expression."
            )
            _close_changes!(seen; info)
            value, copy(_get_inline_pending(info))
        end; end; end
        value_type = type(value)
        if _ragged_element_kind(value_type) !== nothing
            ndim == 1 || error(
                "@deffun array comprehension: a vector-valued element needs exactly one generator ",
                "(`[v(i) for i in …]` builds a RaggedVector); got ", ndim, " generators. ",
                "Use one generator, or a scalar element for a rectangular N-D result."
            )
            return _forward_ragged_comprehension!(
                value, loop_stmts, emitted_idxs[1], ranges[1], flatten, pending; info)
        end
        (center_type(value_type) <: types.complex && stan_ndim(value_type) == 0) || error(
            "@deffun array comprehension: the element expression must yield one scalar numeric value, ",
            "or one vector (a RaggedVector result); got Stan type `", sigtype(value_type), "`."
        )

        result_name = _fresh_comprehension_result(info)
        result_type = autotype(StanType(center_type(value_type), result_sizes))
        _is_model_decl_scope(info) && (result_type = remake(
            result_type; fresh_decl=true, decl_role=:unfilled, qual=:parameter
        ))
        info[result_name] = StanExpr(result_name, result_type)
        result = info[result_name]
        declaration = _trace_stan_expr(CanonicalExpr(:(::), result), info)

        result_idxs = [_result_index(emitted_idxs[k], expr(ranges[k]).args[1]; info) for k in 1:ndim]
        fill = forward!(CanonicalExpr(:(=), CanonicalExpr(getindex, result, result_idxs...), value); info)

        # The first generator's loop is the inner one, as in Julia: an element can change a
        # variable that later ones read.
        body = CanonicalExpr(:block, loop_stmts..., fill)
        for k in 1:ndim
            body = _trace_stan_expr(CanonicalExpr(:for,
                CanonicalExpr(:(=), emitted_idxs[k], ranges[k]),
                _is_block_canonical(body) ? body : CanonicalExpr(:block, body)), info)
        end

        # Inside a plate's emit trace the result is loop scratch (`_trace_scratch_wrap`).
        push!(pending, _trace_scratch_wrap(declaration; info), _trace_scratch_wrap(body; info))
        info[result_name]
    finally
        _restore_scope!(info, saved)
    end
end

# ── Ragged comprehensions: vector-valued elements ─────────────────────────────
# A one-generator comprehension whose element is a vector, as in Julia, is a
# vector of vectors, and a vector of vectors is a `RaggedVector` (§12 of
# stanblocks-use): the element lengths may differ per index.
#
#     [v(i) for i in lo:hi]
#   →
#     lens = comprehension_lengths_<key>(…)   # length(v(i)) for each i, below
#     ends = cumulative_sum(lens)
#     mem::vector[sum(lens)]
#     for i in lo:hi
#         <element statements>
#         mem[(ends[k] - lens[k] + 1):ends[k]] = v(i)           # k = i - lo + 1
#     end
#     RaggedVector(mem, ends)        # a chained comprehension returns `mem`
#
# The element is traced once, in the fill loop. Its length is carried in its
# type as an expression of the loop index (`ragged_length(g.ends, i)` for
# `g[i]`, `m[i]` for `1:m[i]`), so no element value is computed twice. A local
# of the element's own statements that the length reads is replaced by its
# right-hand side when it is bound once with a plain `=` (a nested chain's
# `lens`), and refused otherwise rather than computed twice.
#
# The lengths come from a generated Stan function, not a loop in the body: a
# non-inline `@deffun` returning the RaggedVector must give its caller the
# memory size `sum(lens)` in terms of its arguments (`forward_return!`), and a
# loop-filled local has no such expression. `ComprehensionLengths` is that
# function's head: the length expression with every index-free subexpression
# lifted into a positional argument (`x1`, `x2`, …) and the index renamed `i`.
# The lifted template is the same whichever trace builds it, the return-type
# inference trace (placeholder arguments) or the emit trace, so both name and
# define the same function, and the caller's size is the plain call
# `sum(comprehension_lengths_<key>(…))` on its own arguments.
#
# Integer elements keep integer memory, as a RaggedVector of integer data does.
# A real array or row vector element is stored through `to_vector`.
_ragged_element_kind(t) = begin
    stan_ndim(t) == 1 || return nothing
    ct = center_type(t)
    ct <: types.int && return :int
    ct <: Union{types.any_vector, types.real} && return :vector
    nothing
end
# The names a traced expression reads.
_expr_symbols!(acc, _) = acc
_expr_symbols!(acc, x::Symbol) = (push!(acc, x); acc)
_expr_symbols!(acc, x::StanExpr) = _expr_symbols!(acc, expr(x))
_expr_symbols!(acc, x::CanonicalExpr) = begin
    foreach(a -> _expr_symbols!(acc, a), x.args)
    foreach(a -> _expr_symbols!(acc, a), values(x.kwargs))
    acc
end
_expr_symbols!(acc, x::Union{Tuple,AbstractVector}) = (foreach(a -> _expr_symbols!(acc, a), x); acc)
# The head of a generated `comprehension_lengths_<key>(x1, …)` Stan function:
# `rv[i - lo + 1] = len` for `i in lo:hi`, with `rv` sized `count`. Every field
# is a template over the positional arguments `x<j>` and the index `i`
# (`_comprehension_lengths_call`). `key` renders the template and is the
# function's identity: equal keys are one Stan function, whichever trace built
# them. Its methods (type, definition, name) live beside `jbroadcasted` in
# builtin.jl, which loads after `types`.
struct ComprehensionLengths <: Function
    key::String
    count::Any
    count_arg::Int   # the argument that is `count`, or 0 for a literal count
    lo::Any
    hi::Any
    len::Any
end
# A template's identity: its expression tree without types. A traced value
# renders with its type (`x1::array[n] int`), whose sizes differ between the
# inference trace (placeholders) and the emit trace, so `show` cannot key it.
_template_key(x) = repr(x)
_template_key(x::StanExpr) = _template_key(expr(x))
_template_key(x::CanonicalExpr) = string(
    repr(getfield(x, :head)), "(", join(map(_template_key, x.args), ", "),
    isempty(x.kwargs) ? "" : string("; ", join((string(k, "=", _template_key(v)) for (k, v) in pairs(x.kwargs)), ", ")),
    ")")
_template_key(x::Tuple) = string("(", join(map(_template_key, x), ", "), ")")
# Lift every maximal subexpression of `x` that does not read the index `idx` into
# an argument (`captures`, deduplicated by expression), and rename the index `i`.
# Literals and inline-only values (function tokens, closures) stay in place.
_lift_index_free!(captures, x, idx) = x
_lift_index_free!(captures, x::CanonicalExpr, idx) = remake(x,
    map(a -> _lift_index_free!(captures, a, idx), x.args)...;
    map(a -> _lift_index_free!(captures, a, idx), x.kwargs)...)
_lift_index_free!(captures, x::StanExpr, idx) = begin
    e = expr(x)
    e === idx && return StanExpr(:i, type(x))
    if !(idx in _expr_symbols!(Set{Symbol}(), e))
        (e isa Number || always_inline(x)) && return x
        j = get!(captures.positions, _template_key(x)) do
            push!(captures.args, x)
            length(captures.args)
        end
        return StanExpr(Symbol(:x, j), type(x))
    end
    e isa CanonicalExpr || return x
    StanExpr(_lift_index_free!(captures, e, idx), type(x))
end
# The call `comprehension_lengths_<key>(captures...)` whose value is the length
# `len` of each element of a comprehension over `lo:hi` (`count` of them).
_comprehension_lengths_call(count, lo, hi, len, idx) = begin
    # First use fixes both the argument position and the value passed there.
    captures = (positions=Dict{String,Int}(), args=StanExpr[])
    # The count is lifted first, so when it is not a literal it is argument 1.
    tcount = _lift_index_free!(captures, count, idx)
    count_arg = length(captures.args)
    tlo, thi, tlen = map(x -> _lift_index_free!(captures, x, idx), (lo, hi, len))
    key = _template_key((tcount, tlo, thi, tlen))
    CanonicalExpr(ComprehensionLengths(key, tcount, count_arg, tlo, thi, tlen), captures.args...)
end
# A statement's plain `name = rhs` binding, or `nothing`.
_plain_binding(_) = nothing
_plain_binding(x::DocumentExpr) = _plain_binding(x.args[2])
_plain_binding(x::StanExpr) = _plain_binding(expr(x))
_plain_binding(x::AssignmentExpr) = begin
    lhs = x.args[1]
    name = lhs isa Symbol ? lhs : lhs isa StanExpr && expr(lhs) isa Symbol ? expr(lhs) : nothing
    name === nothing ? nothing : name => x.args[2]
end
# Replace each read of an element-local plain binding by its right-hand side,
# itself resolved the same way. Any other element local stays and is refused.
_substitute_bindings(x, defs) = x
_substitute_bindings(x::StanExpr, defs) = begin
    e = expr(x)
    e isa Symbol && haskey(defs, e) && return _substitute_bindings(defs[e], defs)
    e isa CanonicalExpr || return x
    StanExpr(_substitute_bindings(e, defs), type(x))
end
_substitute_bindings(x::CanonicalExpr, defs) = remake(x,
    map(a -> _substitute_bindings(a, defs), x.args)...;
    map(a -> _substitute_bindings(a, defs), x.kwargs)...)
function _forward_ragged_comprehension!(value, loop_stmts, idx, range, flatten, pending; info)
    kind = _ragged_element_kind(type(value))
    # The element's own statements compute in the fill loop. Its length is needed
    # before that loop, so a local it reads must be a plain binding, whose value
    # is its right-hand side (the length of a nested chained comprehension is
    # `sum(lens)` of the inner `lens = comprehension_lengths_…(…)`).
    write_counts = Dict{Symbol,Int}()
    defs = Dict{Symbol,Any}()
    for s in loop_stmts
        for name in something(_scratch_writes(s), ())
            write_counts[name] = get(write_counts, name, 0) + 1
        end
        b = _plain_binding(s)
        b === nothing || (defs[first(b)] = last(b))
    end
    filter!(d -> get(write_counts, first(d), 0) == 1, defs)
    element_length = _substitute_bindings(only(stan_size(type(value))), defs)
    read_locals = intersect(_expr_symbols!(Set{Symbol}(), element_length), keys(write_counts))
    isempty(read_locals) || error(
        "@deffun array comprehension: the length of a vector-valued element must be computable ",
        "before the element itself, but it reads `", replace(String(first(read_locals)), r"__il_\d+$" => ""),
        "`, which the element's own statements reassign or fill. Bind it once with a plain `=`, or spell ",
        "the length through the loop index and the enclosing bindings (`1:m[i]`), or fill the ",
        "RaggedVector with explicit loops."
    )
    element = kind === :int || center_type(value) <: types.vector ? value :
        forward!(canonical(:(to_vector($value))); info)
    k = _result_index(idx, expr(range).args[1]; info)
    n = stan_size(range, 1)
    bind!(role, rhs) = begin
        name = _fresh_comprehension_result(info, role)
        push!(pending, _trace_scratch_wrap(forward!(CanonicalExpr(:(=), name, rhs); info); info))
        info[name]
    end
    lens = bind!(:lens, _comprehension_lengths_call(n, expr(range).args..., element_length, expr(idx)))
    ends = bind!(:ends, CanonicalExpr(cumulative_sum, lens))

    total = forward!(CanonicalExpr(sum, lens); info)
    mem_type = autotype(StanType(kind === :int ? types.int : types.vector, (total,)))
    # At model scope (an inlined helper) a fresh declaration starts as a flat-prior
    # parameter whose first certified fill resets its role and qualifier from
    # the fill (decision `1dd0eww`, `forward!(::DeclExpr)`).
    _is_model_decl_scope(info) &&
        (mem_type = remake(mem_type; fresh_decl=true, decl_role=:unfilled, qual=:parameter))
    mem_name = _fresh_comprehension_result(info)
    mem = info[mem_name] = StanExpr(mem_name, mem_type)
    push!(pending, _trace_scratch_wrap(_trace_stan_expr(CanonicalExpr(:(::), mem), info); info))
    end_k = CanonicalExpr(getindex, ends, k)
    span = CanonicalExpr(Colon(), CanonicalExpr(+, CanonicalExpr(-, end_k, CanonicalExpr(getindex, lens, k)), 1), end_k)
    fill = forward!(CanonicalExpr(:(=), CanonicalExpr(getindex, mem, span), element); info)
    push!(pending, _trace_scratch_wrap(_trace_stan_expr(CanonicalExpr(:for,
        CanonicalExpr(:(=), idx, range), CanonicalExpr(:block, loop_stmts..., fill)), info); info))

    # Read the memory back by name: the fill reclassified its declaration, and
    # a value captured before it would carry the unfilled role on.
    flatten && return info[mem_name]
    # Its vectors are `w` or `a[i]` themselves in Julia, which who gets it can see (`_shared_arrays`).
    known = _trace_field(info, :given_back)
    kept = _any_entry(_held_inside(_arrays_behind(value, known)), expr(idx))
    isempty(kept) || (known[expr(info[mem_name])] = kept)
    forward!(canonical(:(RaggedVector($mem_name, $(expr(ends))))); info)
end

_bound_already(name, sign=" = ") = error("`", name, sign, "…` gives a value to `", name, "`, which the model has already. A name in a model stands for one ",
    "value. It can also come from a submodel: the `z` of `r ~ sub(…)` is stored as `r_z`. Use another name.")
# What the caller gave a submodel, or its own data, comes before what its body says. An inlined
# helper's local is no such binding: its helper body rebinds it.
_keeps_given(name; info) = begin
    name in keys(info) && _is_submodel_info(info) && !_is_inline_local_name(name) || return false
    _is_input(name; info) || _is_submodel_data(info[name]) || _bound_already(name)
    true
end
_is_submodel_data(x) = x isa StanExpr && isdefined(getfield(type(x), :info), :submodel_data)
_check_assignment_rhs(name, ::SlicModel) = error(
    "`$name = <submodel>(...)` is not supported — sub-models can only be embedded via `~`. ",
    "Use `$name ~ <submodel>(...)` instead.")
_check_assignment_rhs(_name, ::StanExpr) = nothing
_check_assignment_rhs(name, resolved) = error(
    "`$name = <rhs>`: rhs forwarded to a value of type `$(typeof(resolved))`, expected `StanExpr`.")

forward!(x::AssignmentExpr{Symbol}; info) = begin
    name, rhs = x.args
    promoted = _plate_promoted_target(name; info)
    promoted === nothing || return _forward_plate_assignment!(x, name, promoted, rhs; info)
    _keeps_given(name; info) && return nothing
    resolved = forward!(rhs; info)
    _check_assignment_rhs(name, resolved)
    center_type(resolved) === types.void && error(
        "`$name = <void-call>(...)`: cannot bind the return value of a void UDF. ",
        "Drop the `$name = ` and call as a statement."
    )
    forward!(remake(x, name, resolved); info)
end
# Stan refuses a write into `b` whose index reads `b`, as in `k[k[1]] = 2`. The memory and the group
# ends of a `RaggedVector` that a function gave back are both parts of one variable.
_with_index_apart(target; info) = target
_with_index_apart(target::StanExpr; info) = begin
    target = _written_place(target; info)
    x = expr(target)
    if x isa CanonicalExpr{typeof(getindex)} && center_type(type(x.args[1])) <: RaggedVector && expr(x.args[1]) isa Symbol
        # `b[i]` reads by a function, and a vector is written into the memory.
        b, i = x.args
        target = forward!(canonical(:($b.mem[ragged_start($b.ends, $i):ragged_end($b.ends, $i)])); info)
        x = expr(target)
    end
    name = _written_variable(target)
    x isa CanonicalExpr{typeof(getindex)} && name isa Symbol && any(i -> _reads_value(i, name), x.args[2:end]) || return target
    apart(i) = !_reads_value(i, name) ? i : i isa StanExpr{<:CanonicalExpr{Colon}} ?
        _trace_stan_expr(remake(expr(i), map(apart, expr(i).args)...), info) : _hold_source(i; info)
    _trace_stan_expr(remake(x, x.args[1], map(apart, x.args[2:end])...), info)
end
# The variable itself, where the target is a part of a tuple that is written out. Stan can't write into `(w, 2.0).1`.
_written_place(target; info) = target
_written_place(target::StanExpr{<:CanonicalExpr{<:Union{typeof(getindex),typeof(getfield)}}}; info) = begin
    part = _selected_part(target)
    part === target || return _written_place(part; info)
    x = expr(target)
    around = _written_place(x.args[1]; info)
    _check_written_place(around; info)
    around === x.args[1] ? target :
        # `t.a[1]` with a vector `t.a = b[2]` of a list is at another place in its memory.
        _is_group(expr(around)) ? forward!(canonical(Expr(:ref, around, x.args[2:end]...)); info) :
        _trace_stan_expr(remake(x, around, x.args[2:end]...), info)
end
# What a function gives back can be the memory of a variable in Julia, as `w'` is, and `b[1:2]` has the
# vectors of the list `b`. So neither is an array of its own (`_is_computed_array`), nor is `c ? w : 2.0 * w`.
# A comprehension over `b[1:2]` goes through a copy of it where its element writes (`_trace_held`).
_check_written_place(x; info) = nothing
_check_written_place(x::StanExpr; info) = _is_second_name(x, expr(x)) && !_is_copied_source(x; info) && error(
    "A function writes into its argument `", _stan_snippet(x), "`, which can be the memory of a variable. ",
    "In Julia the write can reach that variable, and Stan code can't do that. Give the function the variable itself, or ",
    _holds_vectors(x) ? "`[1.0 * v for v in …]`" : "`1.0 * …`", " for a value of its own.")
_is_copied_source(x; info) = expr(x) isa CanonicalExpr{typeof(getindex)} && _written_variable(x) !== nothing &&
    any(v -> v isa StanExpr && expr(v) === expr(x), _trace_field(info, :loop_sources, ()))
_is_second_name(v, x) = false
_is_second_name(v, x::CanonicalExpr{<:Function}) = head(x) !== getfield
_is_second_name(v, x::CanonicalExpr{typeof(getindex)}) = _holds_vectors(v) && any(_is_slice, x.args[2:end])
_is_second_name(v, x::TernaryExpr) = true
# Stan assigns the parts of a tuple one after another, and computes each only then. So a tuple
# made from what `target` holds, as in `p = (; a = p.b, b = p.a)`, is a variable first.
_whole_tuple(value, target; info) = value
_whole_tuple(value::StanExpr{<:Union{TupleExpr,NamedTupleExpr}}, target; info) =
    any(n -> _reads_value(value, n), _target_names(target)) ? _hold_source(value; info) : value
_target_names(x) = (n = _written_variable(x); n === nothing ? () : (n,))
_target_names(x::StanExpr) = _target_names(expr(x))
_target_names(x::Union{TupleExpr,NamedTupleExpr,KwExpr}) = Iterators.flatmap(_target_names, x.args)
maybe_lazy_size(key::Symbol, i, sizei, t; info) = sizei
is_simple_size(x::StanExpr) = is_simple_size(expr(x))
is_simple_size(x::CanonicalExpr{<:Union{typeof.((+,-,*,÷))...}}) = all(is_simple_size, x.args)
is_simple_size(x::CanonicalExpr) = false
is_simple_size(x::Symbol) = true
is_simple_size(x::Number) = true
is_simple_size(x) = false#error(typeof(x))
maybe_lazy_size(key::Symbol, i, sizei::StanExpr{<:CanonicalExpr}, t; info) = begin
    # Keep a known count before a lazy dims(key) loses the source of the size.
    sizei = _data_count(sizei)
    (is_simple_size(sizei) || qual(sizei) == :data) && return sizei
    axis = stan_dim_index(center_type(t), stan_ndim(t), i)
    forward!(canonical(:(dims($key)[$axis])); info)
end
# A reassigned local has no single defining expression, so a result size routed
# through it cannot be expressed in the UDF's arguments: tombstone any
# inference-trace def (functions.jl `forward_return!` refuses loudly on it).
# Only fresh-trace locals tombstone; an argument rebinding keeps its pre-trace
# (caller-valid) resolution. An indexed LHS writes one element, which leaves the
# binding's definition in place, as an indexed `=` does.
_tombstone_reassigned!(name::Symbol; info) = let defs = _return_size_defs(info)
    defs === nothing || (haskey(defs, name) && (defs[name] = nothing))
    nothing
end
_tombstone_reassigned!(::Any; info) = nothing
# An updating assignment (`+=`, `-=`, `*=`, `/=`, and the broadcast `.=`) of an
# already-bound local lowers to itself. To a bare name it is a reassignment, like
# a plain `=` to a bound name below. Before snag `compile-a-deffun-0cacca7d` it
# did not tombstone, so `m = n; m += 1; rep_vector(0.0, m)` declared the
# caller's result `vector[n]` for an `n + 1`-element value.
_update_operator(::CanonicalExprV{H}) where {H} = Symbol(chop(string(H)))
_forward_updating_assignment!(x::CanonicalExpr; info) = begin
    args = _forward_in_order(x; info)
    if args[1] isa _UpdatedTarget
        # `s += g(1.0)` where `g` changes `s`: `s = held + g(1.0)`.
        (; before, target) = args[1]
        return forward!(CanonicalExpr(:(=), target, CanonicalExpr(_update_operator(x), before, args[2])); info)
    end
    args = (_with_index_apart(first(args); info), Base.tail(Tuple(args))...)
    args = _fill_args(x, args; info)
    _check_integer_quotient_update(x, args)
    # An array of the model gets its block from the values that fill it (`forward!(::AssignmentExpr)`).
    _is_model_entry(args[1]; info) && return forward!(CanonicalExpr(:(=), args[1], x isa CanonicalExprV{:(.=)} ?
        args[2] : CanonicalExpr(_update_operator(x), args...)); info)
    rv = _trace_stan_expr(remake(x, args...), info)
    _tombstone_reassigned!(x.args[1]; info)
    _maybe_mark_reassigned!(x.args[1], rv; info)
    _loosen!(_base_lhs_symbol(x.args[1]), args[1], x isa CanonicalExprV{:(.=)} && args[2] isa StanExpr ? _as_stored(args[1], type(args[2])) :
        _updated_type(x, args...); info)
    rv
end
_is_model_entry(x; info) = _is_model_decl_scope(info) && _entry_index(x) !== nothing && !_is_inline_local_name(_base_lhs_symbol(x))
# `z .= s` with a scalar `s` fills the container `z`, as in Julia. Stan assigns
# only a value of the container's own type, so the fill is spelled out.
_fill_args(x, args; info) = args
_fill_args(x::CanonicalExprV{:(.=)}, args; info) = begin
    lhs, rhs = args
    lhs isa StanExpr && stan_ndim(lhs) > 0 || return args
    rhs isa StanExpr && stan_ndim(rhs) == 0 && center_type(rhs) <: types.real || return args
    ct = center_type(lhs)
    ct <: types.int && !(center_type(rhs) <: types.int) && error(
        "`", _stan_snippet(lhs), " .= …` fills an integer array with the real `", _stan_snippet(rhs),
        "`. Fill it with an integer, or declare a real array.")
    lhs, _filled(ct, rhs, stan_size(lhs); info)
end
# An inlined helper's body runs at the call site's scope, so at model scope its
# locals are model-scope bindings (`acc__il_1`). Where the helper's own body
# rebinds one (`acc += x[i] * b`, `acc = acc + …` in a loop), the binding is no
# single assignment: its qualifier is the maximum over all its writes, as a
# compiler fill's is (`forward!(::AssignmentExpr)` below). The binding, each
# update and the loops around them then route by that final qualifier to one
# block (passes.jl `distribution_blocks`). Before todo 1w10ifc an update failed
# with "distribution_blocks not defined for non-void StanExpr" (`+=`) or
# `name ∉ keys(info)` (`=`). User-written model-scope names stay single-assignment.
# The mark lives on the trace, not on the binding's type: a plain `mu = acc`
# copies `acc`'s type metadata onto `mu`.
_mark_reassigned!(name::Symbol, rhs; info) = begin
    base = info[name]
    info[name] = remake(base; qual=_promote_qual(qual(base), qual(rhs)), cv=cv(base) || cv(rhs))
    context = _trace_context(info)
    context === nothing || push!(context.reassigned, expr(info[name]))
    nothing
end
_maybe_mark_reassigned!(name::Symbol, rhs; info) =
    (_is_model_decl_scope(info) && _is_inline_local_name(name) && name in keys(info)) ?
        _mark_reassigned!(name, rhs; info) : nothing
_maybe_mark_reassigned!(::Any, rhs; info) = nothing
# `s = p` gives `s` the type of `p`, as `simplex` or with a bound. A later value needn't keep to that:
# after `s = 2.0 * p`, `f(s)` is no call with a `simplex`, and `r = s` has no bound. The variable keeps
# what the new value has too. `target` is `s`, an entry of it or `(s, r)`, `name` its name in `info`,
# and `U` the type of the value, or `nothing` for an update like `s += z`.
_loosen!(name::Symbol, target, U; info) = begin
    name in keys(info) && _can_loosen(info[name]) || return
    T = type(info[name])
    whole = expr(target) isa Symbol
    if _has_reading(T) && whole && U !== nothing
        _set_shape!(name, _with_reading(_common_type(T, U), U, T); info)
        return
    end
    _is_constrained(T) || return
    # An array that is declared and then filled has the type of its declaration.
    whole || _decl_role(T) in (:derived, :none) || get(T.info, :from_value, false) || return
    # An entry `s[1]` of an array of vectors can get another `simplex`.
    fits = U !== nothing && !(center_type(T) <: types.tup) && center_type(target) === center_type(T) && center_type(U) <: center_type(T)
    _set_shape!(name, U !== nothing && whole ? _common_type(T, U) : fits ? _without_bounds(T) : _local_decl_type(T); info)
end
_loosen!(names::Union{TupleExpr,NamedTupleExpr}, target, U; info) = begin
    parts = names isa TupleExpr && U !== nothing && center_type(U) <: types.tup ? values(U.info.arg_types) : ()
    for (i, name) in enumerate(names.args)
        name isa KwExpr && (name = name.args[2])
        part = expr(target).args[i]
        part isa StanExpr && expr(part) isa KwExpr && (part = expr(part).args[2])
        _loosen!(name isa Union{TupleExpr,NamedTupleExpr} ? name : _base_lhs_symbol(name), part, get(parts, i, nothing); info)
    end
end
# `T` as far as a value of type `U` has it too: without a bound that `U` hasn't, and without a
# constrained type that it isn't. An `int` and a `real` give a `real`, as in Stan.
_common_type(T, U) = begin
    if _is_integral(T) && _is_integral(U)
        reading, whole = _reading(T) === _reading(U) ? _reading(T) : :either, _stored_whole(T) || _stored_whole(U)
        reading === _reading(T) && whole === _stored_whole(T) || return _integral_type(T, reading, whole)
    end
    own, other = _local_center(center_type(T)), _local_center(center_type(U))
    own !== other && own <: other <: types.complex && return StanType(other, stan_size(T), _unconstrained_info(T))
    center_type(U) <: center_type(T) || return _local_decl_type(T)
    if center_type(T) <: types.tup
        own, other = T.info.arg_types, U.info.arg_types
        length(own) == length(other) || return _local_decl_type(T)
        parts = map(_common_type, Tuple(values(own)), Tuple(values(other)))
        return remake(T; arg_types=own isa NamedTuple ? NamedTuple{keys(own)}(parts) : parts)
    end
    string(constraints(T)) == string(constraints(U)) ? T : _without_bounds(T)
end
_without_bounds(T) = StanType(center_type(T), stan_size(T), _unconstrained_info(T))
_can_loosen(x) = false
_can_loosen(x::StanExpr) = _decl_role(x) !== :sampled && !hasvalue(x) && (_is_constrained(type(x)) || _has_reading(type(x)))
# An array of Booleans and one of integers are the same in Stan code, `array[n] int`. As an index the
# first is a mask in Julia and the second holds positions. So a variable that gets a new value is read
# as that value is, and so is a number, of which an array can be made. After a branch or a loop it can
# be either, and then it is no index.
_is_integral(T) = center_type(T) <: types.int
Base.@nospecializeinfer _has_reading(@nospecialize(T)) = _is_integral(T) ||
    center_type(T) <: types.tup && any(_has_reading, values(getfield(T, :info).arg_types))
_reading(T) = isdefined(getfield(T, :info), :mask_or_positions) ? :either : center_type(T) <: types.bool ? :mask : :positions
# How a plate stores a whole number (`_plate_outer_decl`): a comparison as a real, for `X * cell`, and
# anything else as an integer. The first value of a variable decides that. `entry` marks a Boolean that
# is stored as an integer, and `real_cell` a number that is stored as a real although it is no Boolean now.
const _READING_MARKS = (:mask_or_positions, :entry, :real_cell)
_stored_whole(T) = stan_ndim(T) > 0 || (_reading(T) === :mask ? isdefined(getfield(T, :info), :entry) : !isdefined(getfield(T, :info), :real_cell))
_reading_marks(T, reading, whole) = begin
    either = reading === :either ? (; mask_or_positions=true) : (;)
    stan_ndim(T) > 0 || whole === (reading !== :mask) ? either : whole ? (; entry=true) : (; either..., real_cell=true)
end
# `flags` marks the reals that hold comparisons: where a plate stores them, and what is read from there.
# Stan takes no real as a condition, so one of them is `flag != 0` there (`_as_condition`). In the loop
# that stores it, the discovery of the cells saw a Boolean, and each read gives one again (`_read_cell`).
# Elsewhere it stays a real, as in `k = 2 * high[i] - 1`, so that `X * k` works too.
_holds_flags(T) = isdefined(getfield(T, :info), :flags)
_is_real_flag(T) = stan_ndim(T) == 0 && _is_integral(T) && _reading(T) === :mask && !_stored_whole(T)
_is_flag(x) = x isa StanExpr && (_holds_flags(type(x)) || _is_integral(type(x)) && _reading(type(x)) === :mask)
Base.@nospecializeinfer _flag_marks(@nospecialize(x::CanonicalExpr)) =
    head(x) === getindex && x.args[1] isa StanExpr && _holds_flags(type(x.args[1])) ||
        x isa TernaryExpr && all(_is_flag, x.args[2:3]) ? (; flags=true) : (;)
_as_condition(x; info) = x
_as_condition(x::StanExpr; info) = stan_ndim(type(x)) == 0 && _holds_flags(type(x)) ? forward!(CanonicalExpr(!=, x, 0); info) : x
_read_cell(x, entry; info) = entry !== nothing && _is_real_flag(entry.cell_type) ? _as_condition(x; info) : x
_integral_type(T, reading, whole) = StanType(reading === :mask ? types.bool : types.int, stan_size(T),
    merge(Base.structdiff(_unconstrained_info(T), NamedTuple{_READING_MARKS}), _reading_marks(T, reading, whole)))
# `T` with the reading of `U`, stored as `first` is.
_with_reading(T, U, first=T) = if _is_integral(T) && _is_integral(U)
    reading, whole = _reading(U), _stored_whole(first)
    reading === _reading(T) && whole === _stored_whole(T) ? T : _integral_type(T, reading, whole)
elseif center_type(T) <: types.tup && center_type(U) <: types.tup && length(T.info.arg_types) == length(U.info.arg_types)
    own = T.info.arg_types
    parts = map(_with_reading, Tuple(values(own)), Tuple(values(U.info.arg_types)), Tuple(values(first.info.arg_types)))
    remake(T; arg_types=own isa NamedTuple ? NamedTuple{keys(own)}(parts) : parts)
else
    T
end
# `q .= p` stores into the array that `q` is, and `q += p` makes a new one. The product of two
# Booleans is one.
_as_stored(target, U) = _is_integral(type(target)) && _is_integral(U) ? _with_reading(U, type(target)) : U
_updated_type(x, target, value) = begin
    target isa StanExpr && _is_integral(type(target)) && expr(target) isa Symbol && !startswith(String(head(x)), ".") || return nothing
    readings = map(a -> a isa StanExpr && _is_integral(type(a)) ? _reading(type(a)) : :positions, (target, value))
    x isa CanonicalExprV{Symbol("*=")} && !(:positions in readings) || return StanType(types.int, stan_size(target))
    :either in readings ? StanType(types.int, stan_size(target), (; mask_or_positions=true)) : StanType(types.bool, stan_size(target))
end
# What is known of a result that holds whole numbers, besides its type. An entry of Boolean data, or what
# `*`, `min`, `max` and `abs` make of Booleans, is stored by a plate as an integer, and a comparison as a
# real. A part of an array that can be a mask or hold positions can be either too. What is read out of a
# tuple has the marks of that part.
Base.@nospecializeinfer _whole_marks(@nospecialize(x::CanonicalExpr), @nospecialize(T)) = begin
    _is_integral(T) || return _flag_marks(x)
    f, args = head(x), x isa TernaryExpr ? x.args[2:3] : x.args
    reading(a) = a isa StanExpr && _is_integral(type(a)) ? _reading(type(a)) : :positions
    either = f === getindex || f === builtin.reshape ? reading(args[1]) === :either :
        x isa TernaryExpr ? reading(args[1]) !== reading(args[2]) || reading(args[1]) === :either :
        f in (*, Base.BroadcastFunction(*), min, max, abs) && any(a -> reading(a) === :either, args) && !any(a -> reading(a) === :positions, args)
    entry = f === getindex && args[1] isa StanExpr && _is_integral(type(args[1]))
    whole = !(x isa TernaryExpr) ? _reading(T) !== :mask || entry || f in (*, min, max, abs) :
        any(a -> a isa StanExpr && _is_integral(type(a)) ? _stored_whole(type(a)) : _reading(T) !== :mask, args)
    _reading_marks(T, either ? :either : _reading(T), whole)
end
_check_settled_index(x) = foreach(i -> _check_settled(i, x.args[1]), Base.tail(Tuple(x.args)))
_check_settled(i, value) = nothing
_check_settled(i::StanExpr, value) = _is_integral(type(i)) && stan_ndim(type(i)) > 0 && _reading(type(i)) === :either && error(
    "`", _stan_snippet(i), "` is an index of `", _stan_snippet(value), "`. It holds Booleans or integers, depending on a branch or on how ",
    "often a loop runs. Julia selects the entries at `true` in the first case, and takes the integers as positions in the ",
    "second. Stan code can only do one of them. For positions, start with integers, as in `q = 1 .* mask`. For a mask, compare, as in `q .== 1`.")
# Asked of every variable at each call, branch and loop. Most variables have a type of their own in
# Julia, for which `haskey(T.info, k)` would be compiled each time.
Base.@nospecializeinfer _is_constrained(@nospecialize(T)) = begin
    known = getfield(T, :info)
    _local_center(center_type(T)) !== center_type(T) || any(k -> isdefined(known, k), CONSTRAINT_KEYS) ||
        isdefined(known, :arg_types) && any(_is_constrained, values(getfield(known, :arg_types)))
end
_tightness(T) = (center_type(T), isdefined(getfield(T, :info), :mask_or_positions), keys(constraints(T)), map(_tightness, get(info(T), :arg_types, ())))
# Gives the variable the type `T` with what is known about its Stan block.
_set_shape!(name, T; info) = begin
    known = Base.structdiff(_unconstrained_info(type(info[name])), NamedTuple{_READING_MARKS})
    foreach(k -> isdefined(getfield(T, :info), k) && (known = merge(known, NamedTuple{(k,)}((true,)))), _READING_MARKS)
    haskey(T.info, :arg_types) && (known = merge(known, (; T.info.arg_types)))
    info[name] = StanExpr(expr(info[name]), StanType(center_type(T), stan_size(T), (; known..., constraints(T)...)))
    nothing
end
# The variables that a write could loosen, with their types, and those that have been since.
# The result is none: it has the type that holds for every `return`, also for one in a branch that no
# later statement follows (`_forward_return!`).
_tight_types(info) = Dict{Symbol,StanType}(n => type(info[n]) for n in keys(info) if n !== RV_NAME && _can_loosen(info[n]))
_loosened_since(tight; info) = Dict{Symbol,StanType}(n => type(info[n]) for (n, T) in tight if
    n in keys(info) && _tightness(type(info[n])) != _tightness(T))
# Traces an `else` with `trace`. It starts with the types from before the `if`, and after it a variable
# has the type that holds for each of the `branches`.
_in_else(trace, tight, branches; info) = begin
    then = _loosened_since(tight; info)
    foreach(n -> _set_shape!(n, tight[n]; info), keys(then))
    traced = trace()
    left, right = map(_always_leaves, branches)
    for n in union(keys(then), keys(_loosened_since(tight; info)))
        T, U = get(then, n, tight[n]), type(info[n])
        if _has_reading(T) && left !== right
            _set_shape!(n, left ? U : T; info)
        elseif haskey(then, n) || _has_reading(T)
            _set_shape!(n, _common_type(T, U); info)
        end
    end
    traced
end
# If the only branch didn't run, or if it returned, a variable has the value from before the `if`.
_or_as_before!(tight, branch; info) = foreach(_loosened_since(tight; info)) do (n, T)
    _has_reading(T) && _set_shape!(n, _always_leaves(branch) ? tight[n] : _common_type(tight[n], T); info)
end
# Whether nothing after `x` runs once `x` has run.
_always_leaves(x) = false
_always_leaves(::Union{ReturnExpr,BreakExpr,ContinueExpr,CanonicalExprV{:reject},CanonicalExprV{:fatal_error}}) = true
_always_leaves(x::BlockExpr) = any(_always_leaves, x.args)
_always_leaves(x::Union{IfExpr,ElseIfExpr}) = length(x.args) == 3 && all(_always_leaves, x.args[2:3])
# A helper loop carries values between iterations: in `for i …; t += s; s += b;
# end`, `t += s` was traced while `s` still read as data. So once a loop that
# updates a rebound local is traced, every inline local it writes takes the
# largest qualifier among them and is routed by it (`_mark_reassigned!`), before
# anything after the loop reads those locals: the loop's updates land in one
# block. A local the loop body binds afresh (an element `v = x[i]`, a `tmp = …`)
# is loop scratch, as in a plate cell: each block's copy of the loop that reads it
# recomputes it (passes.jl `_loop_select`). Returns the body to emit.
#
# A `while` loop passes its traced condition as `cond`: how often the body runs
# depends on it, so every local the body writes depends on it too. In `acc = 0.0;
# while acc < b; acc += 1.0; end` no update reads the parameter `b`, yet `acc`
# is parameter-dependent after the loop. The locals take the condition's
# qualifier as well. A `for` loop passes its range, for a count that depends on a parameter. A
# `while` loop goes to one block, so it also passes what its `checks` read.
_settle_loop_rebinds!(body, cond=nothing, checks=(); info) = begin
    conds = Any[checks...]
    cond isa StanExpr && push!(conds, cond)
    # A guarded `break` or `continue` decides how the loop runs, as its condition does.
    _exit_guards!(conds, body)
    # So is one in a loop that fills an array: `l = 3 - i; out[i] = m * x[l]` needs `l` in the block of `m`.
    _settle_writes!(body, conds; info) || _is_model_decl_scope(info) && any(_fills_entry, body.args) || return body
    remake(body, Any[_is_inline_binding(s) ? CanonicalExpr(_loop_scratch, s) : s for s in body.args]...)
end
# Does a traced loop body leave its own loop early? Nested loops keep theirs.
_has_loop_exit(x) = false
_has_loop_exit(x::Union{Tuple,Vector}) = any(_has_loop_exit, x)
_has_loop_exit(x::StanExpr) = _has_loop_exit(expr(x))
_has_loop_exit(x::CanonicalExpr) = _has_loop_exit(x.args)
_has_loop_exit(::Union{BreakExpr,ContinueExpr}) = true
_has_loop_exit(::Union{ForExpr,WhileExpr}) = false
# The conditions of every `if` that guards such an exit.
_exit_guards!(acc, x) = acc
_exit_guards!(acc, x::Union{Tuple,Vector}) = (foreach(a -> _exit_guards!(acc, a), x); acc)
_exit_guards!(acc, x::StanExpr) = _exit_guards!(acc, expr(x))
_exit_guards!(acc, x::CanonicalExpr) = _exit_guards!(acc, x.args)
_exit_guards!(acc, ::Union{ForExpr,WhileExpr}) = acc
_exit_guards!(acc, x::Union{IfExpr,ElseIfExpr}) = begin
    _has_loop_exit(x) && _branch_conditions!(acc, x.args[1])
    _exit_guards!(acc, x.args[2:end])
end
# The inline locals `x` writes take one qualifier: the largest among them and
# the conditions `conds` that decide whether or how often `x` runs. Returns
# whether `x` updates a rebound local at all.
_settle_writes!(x, conds; info) = begin
    _is_model_decl_scope(info) || return false
    root = _plate_root_info(info)
    context = _trace_context(root)
    (context === nothing || isempty(context.reassigned)) && return false
    isempty(_reassigned_updates(x; info=root)) && return false
    written = filter!(k -> k in keys(root), _inline_loop_writes(x))
    q = foldl((q, k) -> _promote_qual(q, qual(root[k])), written;
        init=foldl((q, c) -> _promote_qual(q, qual(c)), conds; init=:undefined))
    c = any(k -> cv(root[k]), written) || any(cv, conds)
    for k in written
        push!(context.reassigned, k)
        (qual(root[k]) === q && cv(root[k]) == c) && continue
        T = type(remake(root[k]; qual=q, cv=c))
        info isa SubModel ? _set_aliased!(info, k, T) : (root[k] = StanExpr(k, T))
    end
    true
end
_is_inline_binding(x) = (n = _loop_scratch_name(x); n isa Symbol && _is_trace_scratch_name(n))
_fills_entry(x) = false
_fills_entry(xs::Union{Tuple,AbstractVector}) = any(_fills_entry, xs)
_fills_entry(x::StanExpr) = _fills_entry(expr(x))
_fills_entry(x::CanonicalExpr) = _fills_entry(x.args)
_fills_entry(x::Union{AssignmentExpr,UpdatingExpr}) = !(x.args[1] isa Symbol || x.args[1] isa StanExpr && expr(x.args[1]) isa Symbol)
# The inline locals a traced loop body binds, updates or fills, at any depth.
_inline_loop_writes(x) = filter!(_is_inline_local_name, _loop_writes(x))
_loop_writes(x) = _loop_writes!(OrderedSet{Symbol}(), x)
_loop_writes!(acc, x) = acc
_loop_writes!(acc, x::Union{Tuple,Vector}) = (foreach(a -> _loop_writes!(acc, a), x); acc)
_loop_writes!(acc, x::StanExpr) = _loop_writes!(acc, expr(x))
_loop_writes!(acc, x::CanonicalExpr) = _loop_writes!(acc, x.args)
# What an `elseif` condition computes first (an inlined helper's locals) is
# declared and read where the condition is evaluated (show.jl `_elseif_branch`):
# no write of the `if`, so it takes none of the `if`'s qualifier.
_loop_writes!(acc, x::ElseIfExpr) = _loop_writes!(acc, x.args[2:end])
_loop_writes!(acc, x::Union{AssignmentExpr,UpdatingExpr}) = begin
    k = _base_lhs_symbol(x.args[1])
    k isa Symbol && push!(acc, k)
    acc
end
# `m /= 2` is `m = m / 2`, a real in Julia (`_lower_integer_quotient`), which an
# integer `m` cannot hold; Stan would round toward zero instead.
_check_integer_quotient_update(x, args) = nothing
_check_integer_quotient_update(x::CanonicalExprV{Symbol("/=")}, args) = begin
    center_type(args[1]) <: types.int || return
    m = args[1] isa StanExpr ? expr(args[1]) : args[1]
    error(
        "`", m, " /= …` divides the integer `", m, "`: `/` gives a real (as in Julia), ",
        "which an integer cannot hold. Write `", m, " = ", m, " ÷ …` for integer ",
        "division, or bind a real.",
    )
end
forward!(x::AssignmentExpr{Symbol,<:StanExpr}; info) = begin
    name, rhs = x.args
    promoted = _plate_promoted_target(name; info)
    promoted === nothing || return _forward_plate_assignment!(x, name, promoted, rhs; info)
    if name in keys(info) && (!_is_model_decl_scope(info) || _is_inline_local_name(name))
        # `name` is already bound and we are inside a `@deffun` body (or an
        # inlined helper's body, whose renamed locals it rebinds) → this is a
        # REASSIGNMENT, not a fresh declaration. A bare-symbol `=` LHS otherwise renders
        # as a Stan DECLARATION (`T name = rhs;`, show.jl `AssignmentExpr{<:StanExpr{Symbol}}`),
        # which double-declares an existing local and stanc rejects it. Stan permits
        # reassigning a local, so route through the SAME emission the broadcast-assign
        # `.=` form uses — a `.=`-headed node renders bare (`name = rhs;`, show.jl
        # `CanonicalExprV{:(.=)}`), keeping the original declaration in place. The
        # binding's declared type is unchanged, matching both `.=` and Stan (a
        # reassignment may not change a local's type). Loop-carried accumulation
        # (`acc = acc + xi`) and scalar loop state (`t = t + dt` inside a `while`) both
        # take this path. `@slic` model/submodel scope keeps single-assignment
        # discipline via the assert below.
        # A reassignment keeps the local's type, so an integer local cannot take a
        # real value (`m = m / 2` is real, as in Julia); stanc would refuse it.
        center_type(info[name]) <: types.int && center_type(rhs) <: types.real &&
            !(center_type(rhs) <: types.int) && error(
            "`", name, " = …` stores a real into the integer `", name, "` (`/` gives a ",
            "real, as in Julia, and so does `^`). Write `÷` for integer division, `k * k` for an ",
            "integer square, or bind a real local.")
        _tombstone_reassigned!(name; info)
        _maybe_mark_reassigned!(name, rhs; info)
        _loosen!(name, info[name], type(rhs); info)
        return _trace_stan_expr(CanonicalExpr(Symbol(".="), info[name], _whole_tuple(rhs, info[name]; info)), info)
    end
    _is_hoisted(name; info) && return _bind_hoisted!(name, _without_flat_marks(type(rhs)), rhs; info)
    name in keys(info) && _bound_already(name)
    # A nested plate's outer-cell view (`_forward_flat_nested!`) is already
    # backed by the flattened storage declared at the root. Returning it from a
    # sub-model (`return cells`) or aliasing it in the enclosing cell (`v = w`)
    # binds the view directly instead of declaring a Stan local: it matches
    # direct nesting and ragged sub-model returns, avoids a local that splits
    # across Stan blocks, and cannot inherit the storage's `ragged_storage`
    # restoration mark.
    if _is_model_decl_scope(info) && !_is_inline_local_name(name) && _is_nested_flat_view(rhs)
        view = _without_mark(rhs, :ragged_storage)
        info isa SubModel ? _plate_bind_local!(info, name, view) : (info[name] = view)
        return nothing
    end
    rhs = _raised(_bound_name(name; info), rhs; info)
    # A model-scope `name = rhs` is emitted in transformed data / transformed
    # parameters / generated quantities, never in the parameters block. Keep
    # that declaration provenance on the binding itself: its qualifier alone
    # cannot distinguish a sampled parameter from a parameter-dependent
    # transformed value, and parameter constraints need exactly that scope
    # distinction.
    rhs_type = _without_flat_marks(type(rhs))
    info[name] = StanExpr(name, remake(rhs_type; value=missing, decl_role=:derived))
    @assert center_type(rhs) != types.anything "tracetype not defined for $name = $(short_expr(rhs))!"
    # During a UDF return-type inference trace, record the single defining
    # expression so a result size routed through this local can be
    # substituted back to the arguments before it escapes to the caller
    # (functions.jl `forward_return!`; snag `deffun-result-si-9d9eaab2`).
    let defs = _return_size_defs(info)
        defs === nothing || (defs[name] = rhs)
    end
    rv = remake(x, info[name], rhs)
    info[name] = StanExpr(name, remake(rhs_type, [
        maybe_lazy_size(name, i, sizei, rhs_type; info)
        for (i, sizei) in enumerate(stan_size(rhs_type))
    ]...; value=missing, decl_role=:derived))
    _note_tuple!(info[name], rhs; info)
    rv
end
# Fallback: a compiler-injected slice/element fill `out[i] = rhs` (getindex LHS —
# Symbol LHS is fully handled by the two methods above; a user-written non-Symbol
# LHS is rejected pre-`forward!`). Forward the args, then PROMOTE the base
# variable's qual by the rhs qual. This is what lets `distribute!` route the whole
# coarse-grained variable — its bare declaration + every fill — to ONE block.
# The first certified fill resets a fresh declaration's provisional `:parameter`
# qualifier to the RHS qualifier; subsequent fills promote across RHS qualifiers.
# For those later fills, `:undefined` is bottom and the real order is
# `data < parameter < quantities` (lexicographically AND semantically).
_promote_qual(cur::Symbol, new::Symbol) =
    cur === :undefined ? new : (new === :undefined ? cur : max(cur, new))

# Typed assignment is an assertion about the RHS, not a request to coerce it.
# Center types follow the SLIC lattice (`int <: real`, constrained vectors
# `<: vector`, …); dimensions must describe the same Stan shape.  A dimension
# can be equal either symbolically or through a known data value (`3` versus a
# data vector's `x_n`, whose trace-time value is also 3).
_typed_assignment_shape_key(x::StanExpr, aliases) = _typed_assignment_shape_key(expr(x), aliases)
_typed_assignment_shape_key(x::CanonicalExpr, aliases) = (
    head(x),
    map(arg -> _typed_assignment_shape_key(arg, aliases), x.args),
    Tuple((k, _typed_assignment_shape_key(v, aliases)) for (k, v) in pairs(x.kwargs)),
)
_typed_assignment_shape_key(x::Expr, aliases) =
    (x.head, map(arg -> _typed_assignment_shape_key(arg, aliases), x.args))
_typed_assignment_shape_key(x::Tuple, aliases) =
    map(arg -> _typed_assignment_shape_key(arg, aliases), x)
# Signature-dimension aliases (`__size_alias_names__`, functions.jl) map an
# emitted Stan access expression back to the signature dimension it is
# GUARANTEED to equal — `dims(loc)[1]` and `dims(scale)[1]` both canonicalize to
# `n` for `f(loc::vector[n], scale::vector[n])`, an equality the emitted UDF
# either establishes (the defining `int n = dims(loc)[1];`) or enforces (the
# `reject` guard on every later occurrence).
#
# Normalization is deliberately ONE-WAY, towards the dimension NAME: a declared
# `n` is already canonical, while an argument-derived RHS type carries the raw
# `dims(...)[i]` fragment. Mapping names FORWARD to accesses as well would
# ping-pong, and could not express the many-to-one relation anyway.
_typed_assignment_shape_key(x::Symbol, aliases) = x
_typed_assignment_shape_key(x::AbstractString, aliases) = get(aliases, Symbol(x), x)
_typed_assignment_shape_key(x, aliases) = x

_typed_assignment_dim_matches(declared::StanExpr, inferred::StanExpr, aliases) =
    isequal(_typed_assignment_shape_key(declared, aliases), _typed_assignment_shape_key(inferred, aliases)) ||
    (hasvalue(declared) && hasvalue(inferred) && isequal(getvalue(declared), getvalue(inferred))) ||
    _is_captured(declared) || _is_captured(inferred)

_typed_assignment_aliases(info::Union{AbstractDict,NamedTuple}) =
    get(info, :__size_alias_names__, NamedTuple())
_typed_assignment_aliases(info) = NamedTuple()

_check_typed_assignment(name, declared::StanType, inferred::StanType; info) = begin
    declared_ct = center_type(declared)
    inferred_ct = center_type(inferred)
    inferred_ct <: declared_ct || error(
        "Typed assignment `", name, "::", declared, " = ...` is incompatible with inferred RHS type `",
        inferred, "`: RHS center `", _stan_type_name(inferred_ct), "` is not assignable to declared center `",
        _stan_type_name(declared_ct), "`."
    )

    declared_size = stan_size(declared)
    inferred_size = stan_size(inferred)
    length(declared_size) == length(inferred_size) || error(
        "Typed assignment `", name, "::", declared, " = ...` is incompatible with inferred RHS type `",
        inferred, "`: declared rank is ", length(declared_size), " but RHS rank is ", length(inferred_size), "."
    )
    aliases = _typed_assignment_aliases(info)
    for i in eachindex(declared_size, inferred_size)
        _typed_assignment_dim_matches(declared_size[i], inferred_size[i], aliases) || error(
            "Typed assignment `", name, "::", declared, " = ...` is incompatible with inferred RHS type `",
            inferred, "`: dimension ", i, " is declared as `", declared_size[i], "` but inferred as `",
            inferred_size[i], "`."
        )
    end
    nothing
end

forward!(x::AssignmentExpr; info) = begin
    lhs_raw = x.args[1]
    if lhs_raw isa DeclExpr && lhs_raw.args[1] isa Symbol
        name = lhs_raw.args[1]
        promoted = _plate_promoted_target(name; info)
        promoted === nothing || return _forward_plate_assignment!(x, name, promoted, x.args[2]; info)
        # As without the type (`forward!(::AssignmentExpr{Symbol})`).
        _keeps_given(name; info) && return nothing
        info isa StanModel && name in keys(info) && info[name] isa StanExpr && _bound_already(name)
    end
    # Keep the local/raw key before forwarding: inside a `SubModel`, forwarding
    # rewrites the emitted base to its flattened parent name while `keys(info)`
    # intentionally remains the local-name view.
    local_key = _base_lhs_symbol(x.args[1])
    local_key isa Symbol && local_key in keys(info) && info[local_key] isa Union{Tuple,AbstractVector} && _base_lhs_symbol(info[local_key])
    # A typed binding of a fresh name that an `if` hoists out of its branch.
    hoisted = lhs_raw isa DeclExpr && lhs_raw.args[1] isa Symbol &&
        !(local_key in keys(info)) && _is_hoisted(local_key; info)
    # Julia evaluates `v` in `a[i][j] = v` before `a`, `i` and `j`. A declaration comes first.
    fwd = if lhs_raw isa DeclExpr
        _trace_stan_expr(remake(x, forward!(lhs_raw; info), _raised(_bound_name(local_key; info), forward!(x.args[2]; info); info)), info)
    else
        value, target = _forward_in_order((x.args[2], lhs_raw); info)
        target = _with_index_apart(target; info)
        value = _raised(_base_lhs_symbol(target), value; info)
        _trace_stan_expr(remake(x, target, _whole_tuple(value, target; info)), info)
    end
    lhs, rhs = expr(fwd).args
    lhs_raw isa DeclExpr && _check_typed_assignment(local_key, type(lhs), type(rhs); info)
    hoisted && return _bind_hoisted!(local_key, type(lhs), rhs; info)
    k = local_key in keys(info) ? local_key : _base_lhs_symbol(lhs)
    # An inlined setter can already carry the caller's Stan name. In
    # `sub(; w=v, v=3.0)`, a write through w then names v, but the local
    # named v holds a scalar. Update the binding of the array actually written.
    if info isa SubModel && k in keys(info) && !(lhs_raw isa DeclExpr)
        target = _base_lhs_symbol(lhs)
        if target isa Symbol && target !== _written_variable(info[k])
            k = something(_variable_key(info, target), k)
        end
    end
    # A compiler fill in a called submodel may target a root declaration the
    # submodel does not bind (an enclosing loop's flat per-cell memory):
    # classify it there.
    scope = (!(k in keys(info)) && info isa SubModel && k isa Symbol &&
        k in keys(_plate_root_info(info))) ? _plate_root_info(info) : info
    if k in keys(scope)
        base = scope[k]
        # A fill CARRIES cv, exactly like the ordinary expression path
        # (`passes.jl` `cv=any(cv, x.args) || cv(tt)`): cv propagates through
        # every expression it reaches. Without this the plate's collected result
        # inherits its fill's QUALIFIER but not its TAINT, so a cv-tainted cell
        # parameter lands in `generated quantities` while the collection reads as
        # untainted — the downstream likelihood is then kept, referencing a name
        # that is no longer in scope for the model block (stanc reject). The flag
        # is monotone: once tainted, a later untainted fill cannot clear it.
        tainted = cv(base) || cv(rhs)
        if _is_fresh_decl(base)
            role = _decl_role(base)
            role == :sampled && error(
                "Cannot fill `", k, "[…]` after it has been classified as a plate parameter by indexed sampling."
            )
            if role == :unfilled
                # User decision `1dd0eww`: a bare declaration starts life as a
                # flat-prior parameter, then its FIRST certified indexed fill
                # reclassifies it as a transformed fill target.  Reset (rather
                # than promote) the qualifier to that first RHS.
                scope[k] = remake(base; decl_role=:fill, qual=qual(rhs), cv=tainted)
            else
                role == :fill || error("Fresh declaration `", k, "` has unknown declaration role `", role, "`.")
                scope[k] = remake(base; qual=_promote_qual(qual(base), qual(rhs)), cv=tainted)
            end
        else
            scope[k] = remake(base; qual=_promote_qual(qual(base), qual(rhs)), cv=tainted)
        end
        # Reached by its flattened root name from inside a called submodel, the
        # declaration may also have local views (this submodel's, any between it
        # and the root). Refresh them: a later read of a stale view carries the
        # pre-fill role back to the root, and the backward pass then refuses the
        # fill (snag inline-comprehen-20e73a74: a comprehension in a submodel).
        scope === info || _set_aliased!(info, k, type(scope[k]))
        if lhs_raw isa DeclExpr
            scope[k] = remake(scope[k]; from_value=true)
        elseif scope === info
            _loosen!(lhs_raw isa Union{TupleExpr,NamedTupleExpr} ? lhs_raw : k, lhs, type(rhs); info)
        end
    end
    fwd
end
# `dirichlet(a; frame = :stick | :native)` chooses how a simplex PARAMETER is
# sampled: `:stick` in the log-space stick-breaking frame, `:native` as Stan's
# own `simplex`; without it, the stick frame is taken when `a` depends on
# parameters (passes.jl `_stick_simplex_prior`, decision `18ro7g0`). The keyword
# belongs to the declaration, not the density, so it is taken off the call
# before the call is traced and recorded on the declared type.
_take_dirichlet_frame(rhs; info) = (rhs, (;))
_take_dirichlet_frame(rhs::CanonicalExpr; info) = begin
    haskey(rhs.kwargs, :frame) || return (rhs, (;))
    h = _forward_head(head(rhs), info)
    h isa StanExpr2{<:types.func} && _family_function(h) === builtin.dirichlet ||
        return (rhs, (;))
    v = rhs.kwargs.frame
    v = v isa QuoteNode ? v.value : v
    v in (:stick, :native) || error(
        "`dirichlet(…; frame = …)` takes `:stick` (the log-space stick-breaking frame) ",
        "or `:native` (Stan's own simplex), got `", repr(v), "`.")
    kwargs = Base.structdiff(rhs.kwargs, NamedTuple{(:frame,)})
    (CanonicalExpr(head(rhs), rhs.args...; kwargs...), (; dirichlet_frame=v))
end
_misplaced_dirichlet_frame(name) = error(
    "`", name, " ~ dirichlet(…; frame = …)`: `frame` chooses how a simplex parameter is ",
    "sampled, but `", name, "` is not a fresh `simplex` parameter here (it is observed ",
    "data or another type). Drop `frame`.")
_forward_framed_sampling!(x, name, rhs, frame; info) = begin
    name in keys(info) && _misplaced_dirichlet_frame(name)
    promoted = _plate_promoted_lhs(name; info)
    promoted === nothing ||
        return _forward_plate_sampling!(x, name, promoted, forward!(rhs; info)::StanExpr; info, frame)
    rv = forward!(remake(x, name, rhs); info)
    decl = info[name]
    center_type(decl) === types.simplex && stan_ndim(type(decl)) == 1 ||
        _misplaced_dirichlet_frame(name)
    info[name] = StanExpr(name, remake(type(decl); frame...))
    remake(rv, info[name], rv.args[2])
end
_unsupported_dirichlet_frame(name, where) = error(
    "`", name, " ~ dirichlet(…; frame = …)`: the stick-breaking frame is not available ",
    "for ", where, " yet; drop `frame` to keep Stan's own simplex.")
forward!(x::SamplingExpr{Symbol}; info) = begin
    name, rhs = x.args
    _is_from_submodel(name, info) && _bound_already(name, " ~ ")
    _resolve_submodel_input!(info, name)
    embedded = _forward_prepared_submodel(name, info)
    embedded === nothing || return embedded
    rhs, frame = _take_dirichlet_frame(rhs; info)
    isempty(frame) || return _forward_framed_sampling!(x, name, rhs, frame; info)
    # A whole ragged-vector OBSERVATION fed to a top-level distribution is
    # BROADCAST ACROSS its groups — never flattened. `ys ~ dist(mu, args…)` with a
    # data `RaggedVector` LHS lowers to a compiler-owned per-group loop
    #   for g in 1:length(ys)   ys[g] ~ dist(mu[g], args[g]…)
    # (ragged distribution args sliced per group via `_ragged_group_arg`; shared
    # scalar/dense args pass through). This preserves the ragged structure that
    # VECTOR-valued families need — `ys[g] ~ multi_normal(mu[g], Sigma)` is ONE
    # obs per group — while univariate families (`normal`) reduce to the same
    # per-group density Stan already vectorises. It reuses the ragged-prior density
    # loop (`_ragged_group_rhs` + `_trace_ragged_stmts`). Uses the RAW rhs so the
    # `_ragged_group_arg` markers resolve during the injected trace. See snag
    # ragged-dist-arg-dcffbc1b.
    #
    # The SAME group loop is also cloned into generated quantities (snag
    # ragged-observati-6a26481b): a compiler-owned flat backing vector `<obs>_gen`
    # is filled slice-by-slice from the family's sized RNG, and `<obs>_likelihood`
    # gets ONE scalar per group from the family's aggregate density. The density
    # statement itself is never flattened — see `_forward_ragged_obs_broadcast!`.
    if name in keys(info) && stan.qual(info[name]) == :data &&
            center_type(info[name]) <: RaggedVector && _is_canonical_expr(rhs)
        return _forward_ragged_obs_broadcast!(name, rhs; info)
    end
    raw = rhs
    rhs = forward!(rhs; info)::Union{StanExpr,SlicModel}
    # An input that reads a parameter of this sub-model, as in `m ~ sub(; k = m_z)`, has traced a
    # statement of it already.
    embedded = _forward_prepared_submodel(name, info, _is_started)
    embedded === nothing || return embedded
    rhs isa SlicModel && _note_returnless_call!(info, name, raw, rhs)
    forward!(remake(x, name, rhs); info)
end
# A ragged observation gets the model-block density loop AND a generated-quantities
# twin loop. The twin deliberately keeps the group structure:
#
#   vector[num_elements(ys.mem)] ys_gen;          // flat backing, observed `ends`
#   vector[length(ys)]           ys_likelihood;   // ONE scalar per GROUP
#   for (g in 1:length(ys)) {
#     ys_gen[ragged_start(ys.ends,g):ragged_end(ys.ends,g)] = <family>_rng(<sized token>, args_g…);
#     ys_likelihood[g] = <family>_lpdf(ys[g], args_g…);
#   }
#
# `ys_likelihood` is groupwise-JOINT, not a concatenation of `_lpdfs`: `normal_lpdfs`
# is elementwise but `multi_normal_lpdfs` is one joint scalar, so concatenating would
# silently change what a vector-valued family means. One scalar per group is the only
# shape that is correct for BOTH.
#
# The draw preserves the OBSERVED `ends` exactly — Stan's generated-quantities block
# is statically sized, so a variable-length predictive group has nowhere to live.
#
# The group loop slices only the rhs's TOP-LEVEL args and kwargs, so a family
# CALL in a distribution HOF's family slot is spliced to its token form first:
# `censored(normal(mu, s); lower=lo)` becomes `censored(normal, mu, s; lower=lo)`
# and `weighted(censored(normal(mu, s); lower=lo), w)` becomes
# `weighted(censored, w, normal, mu, s; lower=lo)`. Otherwise the call's own
# ragged arguments reach every group unsliced. A base-family call carrying
# kwargs stays as written, for the traced splice to refuse.
_ragged_token_rhs(rhs; info) = rhs
_ragged_token_rhs(rhs::CanonicalExpr; info) = begin
    spec = _hof_spec_of(_forward_head(head(rhs), info))
    isnothing(spec) && return rhs
    i = spec.family_arg
    length(rhs.args) >= i && _is_canonical_expr(rhs.args[i]) || return rhs
    family = _ragged_token_rhs(rhs.args[i]; info)
    nested = _hof_spec_of(_forward_head(head(family), info)) !== nothing
    nested || isempty(family.kwargs) || return rhs
    CanonicalExpr(
        head(rhs),
        rhs.args[1:i-1]...,
        head(family),
        rhs.args[i+1:end]...,
        family.args...;
        _disjoint_kwargs(spec, rhs.kwargs, family.kwargs)...,
    )
end
# A ragged law argument that resolves to a RaggedVector CONSTRUCTION whose memory
# is a computed expression — an `@inline` UDF result such as
# `RaggedVector(exp(x.mem), x.ends)` — is sliced in place by the per-group
# `getindex` on a construction (`builtin.jl`), so the whole memory was re-evaluated
# once per group: O(N·G) per log-density evaluation instead of O(N); the same
# holds for such a construction as an operand of an elementwise-arithmetic result
# (`exp_rv(x) + z .^ 2`), whose group slice slices each operand. A TOP-LEVEL law
# argument cannot depend on the group index, so such an argument is forwarded
# once ahead of the loops (an inline UDF body is traced once), each computed
# memory in it is bound once, and both loops slice the bindings. The rebuilt
# constructions keep their own `ends`, so the per-group bounds emit as before.
# Arguments with nothing to bind stay raw (byte-identical emission): plain ragged
# variables, plate results (Symbol memory), and elementwise-arithmetic results
# over such operands.
# Where the hoisted memory lives (user decision `1evjvh0`, option A): data-only
# memory is an ordinary `transformed data` value; parameter-dependent memory is
# a SCRATCH local — declared in the model block, and re-declared inside a local
# `{ … }` scope around each generated-quantities statement that reads it — so it
# is never written to the output. `_ragged_scratch_assign` wraps the memory
# assignment until distribution; `_ragged_scope` is that generated-quantities
# scope (passes.jl `distribute!`, `_ragged_scoped`; show.jl `block_print`).
function _ragged_scratch_assign end
function _ragged_scope end
forward!(x::CanonicalExpr{typeof(_ragged_scratch_assign)}; info) =
    CanonicalExpr(_ragged_scratch_assign, forward!(only(x.args); info))
_ragged_trivial_mem(m::StanExpr) = _ragged_trivial_mem(expr(m))
_ragged_trivial_mem(::Symbol) = true
_ragged_trivial_mem(m::CanonicalExpr) =
    head(m) === Base.getfield && !isempty(m.args) && _ragged_trivial_mem(m.args[1])
_ragged_trivial_mem(_) = false
# A construction whose group slice would re-evaluate a computed memory — itself,
# or an operand of an elementwise-arithmetic result, whose group slice slices
# each operand (`exp_rv(x) + z .^ 2`).
_ragged_recomputes_memory(_) = false
_ragged_recomputes_memory(v::StanExpr) = begin
    center_type(v) <: RaggedVector && _is_construction(v) || return false
    record = _ragged_elementwise_record(v)
    record === nothing ? !_ragged_trivial_mem(_ragged_mem(v)) :
        any(_ragged_recomputes_memory, record.operands)
end
# Probe one argument in an isolated copy of `info` (the `_plate_probe_hoistable`
# isolation), so an argument with nothing to hoist stays raw and traces exactly
# as before. One that does not resolve standalone is not hoisted either; any real
# error then surfaces where it always did, in the group loop.
_ragged_probe_law_memory(a; info) = begin
    (a isa Symbol ? a in keys(info) : _is_canonical_expr(a)) || return false
    _with_trace_state(info, :inline_pending, Any[]) do
        v = try
            forward!(a; info=_plate_probe(info))
        catch
            return false
        end
        _ragged_recomputes_memory(v)
    end
end
# Rebuild `v` over bound memories: a computed-memory construction becomes one over
# a fresh binding (emitted into `pending`, ahead of the loops); an elementwise
# result is re-lowered over its rebuilt operands.
_ragged_bind_law_memory(v, name, id, n, pending; info) = begin
    _ragged_recomputes_memory(v) || return v
    record = _ragged_elementwise_record(v)
    if record !== nothing
        ops = map(a -> _ragged_bind_law_memory(a, name, id, n, pending; info), record.operands)
        return forward!(CanonicalExpr(record.f, ops...); info)
    end
    n[] += 1
    mem = Symbol(name, :__law_mem_, id, :_, n[])
    push!(pending, forward!(CanonicalExpr(_ragged_scratch_assign,
        CanonicalExpr(:(=), mem, _ragged_mem(v))); info))
    forward!(CanonicalExpr(RaggedVector, info[mem], _ragged_ends(v)); info)
end
_ragged_law_memory_hoist(rhs::CanonicalExpr, name, id; info) = begin
    pending = _get_inline_pending(info)
    n = Ref(0)
    hoist(a) = begin
        _ragged_probe_law_memory(a; info) || return a
        pending === nothing && error(
            "internal: ragged observation `", name, " ~ …` has no statement buffer to ",
            "bind its law memory into."
        )
        _ragged_bind_law_memory(forward!(a; info), name, id, n, pending; info)
    end
    args = Any[hoist(a) for a in rhs.args]
    kwargs = (; (k => hoist(v) for (k, v) in pairs(rhs.kwargs))...)
    CanonicalExpr(head(rhs), args...; kwargs...)
end
_forward_ragged_obs_broadcast!(name, rhs_raw; info) = begin
    rhs_raw = _ragged_token_rhs(rhs_raw; info)
    id = _next_inline_id(info)
    g   = Symbol(:g, "__ro_", id)
    gg  = Symbol(:g, "__rq_", id)
    gen, lik = _gen_twin_name(name), _likelihood_twin_name(name)
    for k in (gen, lik)
        k in keys(info) && error(
            "Ragged observation `", name, " ~ …` needs the compiler-owned name `", k,
            "`, which is already bound in this model. Rename that variable."
        )
    end
    # cv taint propagation, mirroring the scalar (`SamplingExpr{Symbol,<:StanExpr}`
    # ~line 1168) and indexed (`_forward_indexed_sampling!` ~line 1450) paths: when
    # the ragged density argument is cv-tainted — a plate result whose flat backing
    # moved to `generated quantities` under cross-validation — mark the ragged
    # response cv too. `distribution_blocks` then leaves the held-out per-group
    # density loop OUT of the model block (where it would reference the GQ-only
    # backing and stanc-reject as out of scope) while the GQ twins below carry the
    # held-out prediction (snag ragged-obs-not-c-5b1180c7). Flip BEFORE tracing so
    # the loop's `name[g]` LHS picks the taint up, and KEEP the density statement in
    # the trace: `backward!` reads it to hold every population/hyper parameter it
    # touches (e.g. the noise scale) in the sampled set, exactly as the in-cell
    # obs control does — dropping the statement outright would demote them to GQ.
    _ragged_obs_rhs_cv(rhs_raw; info) && (info[name] = remake(info[name]; cv=true))
    # `<obs>_gen` carries the per-group predictive DRAW, so its element type must
    # match the observation's carrier: an integer ragged observation
    # (`mem::array[] int`) draws into `array[] int` (`int[…]`), a real one into
    # `vector` (snag ragged-int-obser-771dd259). `_likelihood` stays real — it
    # holds per-group density scalars.
    _mem_at = get(type(info[name]).info, :arg_types, nothing)
    gen_elt = (_mem_at !== nothing && center_type(_mem_at.mem) <: types.int) ? :int : :vector
    rhs_raw = _ragged_law_memory_hoist(rhs_raw, name, id; info)
    stmts = Any[
        :(for $g in 1:length($name)
              $name[$g] ~ $(_ragged_group_rhs(rhs_raw, g))
          end),
        :($gen :: $gen_elt[num_elements($name.mem)]),
        :($lik :: vector[length($name)]),
        CanonicalExpr(_ragged_gq_pin, gen),
        CanonicalExpr(_ragged_gq_pin, lik),
        :(for $gg in 1:length($name)
              $(_ragged_span(gen, :($name.ends), gg)) =
                  $(_ragged_group_marker(_ragged_group_draw, name, rhs_raw, gg))
              $lik[$gg] = $(_ragged_group_marker(_ragged_group_density, name, rhs_raw, gg))
          end),
    ]
    _trace_ragged_stmts(stmts, name; info, certify_density=false)
end
# Distribution higher-order functions can register call-site invariants without
# teaching the generic sampling forward pass about any particular combinator.
# The no-op floor keeps ordinary distributions byte-identical; registrations
# live beside their lpxf/likelihood/RNG companion selection.
validate_sampling_rhs(lhs, rhs; info) = nothing
# An untyped fresh `~` LHS is typed by `autotype(rhs)`, which reads the
# distribution CALL's tracetype return — the SCALAR log-density — so an
# ELEMENTWISE family broadcast over vector/matrix arguments
# (`yj ~ normal(hvec, 1.0)` with `hvec::vector[T]`) mis-typed the sampled LHS as
# a SCALAR. That scalar binding then silently produced stanc-INVALID Stan
# wherever it was consumed: a `plate`'s collection declaration
# (`vector[S] yy_yj` fed an `array[] real` draw), a `sum`, a `return`, or a
# downstream likelihood — inside a plate AND at top level (snag
# plate-untyped-ve-819ecfff). Joint families (`multi_normal`/`dirichlet`)
# already carry the event shape via `@lhs`, so their autotype is non-scalar and
# is left untouched here; a scalar-sample family (`categorical`) genuinely
# samples a scalar. The tell that separates "elementwise family broadcasting to
# a vector" from those is the family's own PREDICTIVE DRAW: the same scalar-token
# `rng_expr` the generated-quantities redraw builds (passes.jl) returns
# `array[T] real` for `normal(vector, real)` but a scalar `int` for
# `categorical`. So: ONLY when the autotype is scalar AND the family's draw is
# non-scalar, adopt the draw's SIZE as the natural container (real→vector /
# matrix, matching `autotype`'s own container rule at functions.jl and the typed
# spelling `yj::vector[T]`), preserving `at`'s folded constraints via its info.
# A family whose scalar-token draw does not resolve may still have a sized one
# (`_sized_predictive_type`); with neither, the scalar autotype is kept and the
# author must annotate, exactly as before.
_broadcast_fresh_sample_type(at, rhs) = begin
    stan_ndim(at) == 0 || return at
    hinted = _distribution_sample_shape(at, rhs)
    stan_ndim(hinted) == 0 || return hinted
    draw = try
        rng_expr(_type_token(center_type(at)), rhs)
    catch
        nothing
    end
    resolved = !isnothing(draw) &&
        !(center_type(type(draw)) === types.anything && stan_ndim(type(draw)) == 0)
    resolved || return something(_sized_predictive_type(at, rhs), at)
    sz = stan_size(type(draw))
    (1 <= length(sz) <= 2) || return at
    dct = center_type(type(draw))
    newct = dct in (types.anything, types.real) ?
        (types.real, types.vector, types.matrix)[1 + length(sz)] : dct
    StanType(newct, sz, info(at))
end
# A custom family whose draw is a whole vector or matrix ships only the
# sized-token companion `foo_rng(vector[n], mu::vector[n], …)::vector[n]`
# (stanblocks-use §8), so the scalar-token probe above finds no draw, and without
# `@lhs` on its density the fresh LHS used to stay a scalar. Every program that
# draws that LHS then failed: a forecast's values-free observation, the omitted
# response of a prior program, a latent parameter (snag `forecast-replay-b98962bf`).
# The companion's signature already says what it draws. Probe it with a token
# whose sizes are unknown, the placeholder the `@lhs` base tracetype seeds an
# unsized observation with (functions.jl), and adopt the draw's type when the
# family's other arguments bind every size. A size that only the token carries
# stays unknown, and the probe is refused, so the scalar autotype is kept.
_sized_predictive_type(at, rhs) = begin
    for (ct, nd) in ((types.vector, 1), (types.matrix, 2))
        unknown = ntuple(_ -> StanExpr(missing, StanType(types.int)), nd)
        token = _type_token(ct, unknown)
        draw = try
            rng_expr(token, rhs)
        catch
            continue
        end
        t = type(draw)
        sz = stan_size(t)
        center_type(t) === ct && length(sz) == nd && !any(_unknown_size, sz) || continue
        return StanType(ct, sz, info(at))
    end
    nothing
end
_unknown_size(x::StanExpr) = ismissing(expr(x)) || _unknown_size(expr(x))
_unknown_size(x::CanonicalExpr) = any(_unknown_size, x.args)
_unknown_size(x) = false
# Distribution combinators may carry the observation axis in their controls
# (for example a vector censoring threshold with scalar location and scale).
_distribution_sample_shape(at, rhs) = at
forward!(x::SamplingExpr{Symbol,<:StanExpr}; info) = begin
    name, rhs = x.args
    promoted = _plate_promoted_lhs(name; info)
    promoted === nothing || return _forward_plate_sampling!(x, name, promoted, rhs; info)
    if !(name in keys(info)) && name in _model_observations(info)
        ragged = _unbound_ragged_arguments(rhs)
        isempty(ragged) || return _forward_unbound_ragged!(name, rhs, ragged; info)
    end
    if name in keys(info)
        q = stan.qual(info[name])
        q == :quantities && !stan.cv(info[name]) && error(
            "Sampling statement `$name ~ ...` observes `$name`, which holds a random draw (an ",
            "`_rng` call or a value computed from one) and is therefore a generated quantity — ",
            "a likelihood cannot condition on it. To fit simulated data, simulate it with the ",
            "response omitted (the prior-predictive program) and bind the draw as data."
        )
        q == :data || error("Sampling statement `$name ~ ...` has LHS bound to a $q-qualified value — only data-qualified LHS is supported here (submodel kwargs typically refer to caller-provided data).")
        stan.cv(rhs) && (info[name] = remake(info[name]; cv=true))
    else
        autotype = _broadcast_fresh_sample_type(stan.autotype(rhs), rhs)
        # A values-free `maybecv(:name)` observation is a cv-tainted draw.
        marked = _is_cv_observation(name; info)
        marked && _note_cv_observed!(name; info)
        cv = marked || stan.cv(autotype) || stan.cv(rhs)
        # A prior (or declared size) that reads a random draw (`_rng_qual`,
        # passes.jl) cannot be a model-block density: the parameter is itself a
        # generated quantity, re-drawn from that prior exactly like a cv-tainted one.
        qual = cv || _reads_draw(rhs) || _reads_draw(autotype) ? :quantities : :parameter
        flat = _is_flat_rhs(rhs) ? (; flat_decl=true) : (;)
        info[name] = StanExpr(name, remake(autotype; qual, cv, decl_role=:sampled, flat...))
    end
    validate_sampling_rhs(info[name], rhs; info)
    remake(x, info[name], rhs)
end
# Missing ragged observations have no data LHS to carry their layout. Retained
# ragged arguments supply that layout; the ordinary certified indexed-sampling
# path still owns likelihood reachability and prior-only RNG lowering.
_unbound_ragged_arguments(rhs) = ()
_unbound_ragged_arguments(rhs::StanExpr{<:CanonicalExpr}) =
    filter(a -> center_type(a) <: RaggedVector, expr(rhs).args)
function _unbound_observation_storage end
function _unbound_ragged_twin end
forward!(x::CanonicalExpr{typeof(_unbound_observation_storage)}; info) = begin
    mem, name, prototype, rhs = x.args
    cons = (; (k => (v isa StanExpr && center_type(v) <: RaggedVector ?
        forward!(CanonicalExpr(Base.getfield, v, 1); info) : v)
        for (k, v) in pairs(constraints(autotype(rhs))))...)
    # A values-free `maybecv(:name)` taints the storage before its group loop
    # samples it, which makes that loop a generated-quantities draw
    # (`_forward_indexed_sampling!`).
    marked = _is_cv_observation(name; info) ? (; cv=true) : (;)
    info[mem] = remake(info[mem]; cons..., unbound_observation=name, marked...)
    prototype === nothing && return nothing
    original = forward!(CanonicalExpr(Base.getfield, prototype, 1); info)
    ends = forward!(CanonicalExpr(Base.getfield, prototype, 2); info)
    key = _base_lhs_symbol(original)
    layout = key in keys(info) ? get(type(info[key]).info, :ragged_plate_layout, nothing) : nothing
    info[mem] = remake(info[mem];
        ragged_observation_ends=ends, ragged_plate_layout=layout)
    nothing
end
forward!(x::CanonicalExpr{typeof(_unbound_ragged_twin)}; info) =
    CanonicalExpr(_unbound_ragged_twin, x.args[1], forward!(x.args[2]; info))
_forward_unbound_ragged!(name, rhs, ragged; info) = begin
    _is_cv_observation(name; info) && _note_cv_observed!(name; info)
    prototype = first(ragged)
    backing = forward!(CanonicalExpr(Base.getfield, prototype, 1); info)
    ends = forward!(CanonicalExpr(Base.getfield, prototype, 2); info)
    qual(ends) == :data || error("Declared ragged observation `", name,
        "` needs data-computable group boundaries.")
    id = _next_inline_id(info)
    mem = Symbol(name, :__obs_mem_, id)
    g = Symbol(:g, :__obs_, id)
    group_rhs = forward!(_ragged_group_rhs(expr(rhs), 1); info)
    group_type = _broadcast_fresh_sample_type(autotype(group_rhs), group_rhs)
    scalar_group = stan_ndim(group_type) == 0
    ct = _probability_kind(_ragged_base_family(expr(rhs))) === :lpmf ? :int : :vector
    outer = only(stan_size(ends))
    n = scalar_group ? outer : only(stan_size(backing))
    grouped = _ragged_group_rhs(expr(rhs), g)
    index = scalar_group ? g : _ragged_range(ends, g)
    result = scalar_group ? mem : :(RaggedVector($mem, $ends))
    stmts = Any[
        :($mem::$ct[$n]),
        CanonicalExpr(_unbound_observation_storage, mem, name,
            scalar_group ? nothing : prototype, rhs),
        :(for $g in 1:$outer
            $mem[$index] ~ $grouped
        end),
        :($name = $result),
        CanonicalExpr(_unbound_ragged_twin, name, mem),
    ]
    # Return the complete expansion: a SlicModel can contain one statement
    # without an enclosing block/pending-statements buffer.
    forward!(canonical(Expr(:block, stmts...)); info)
end
forward!(x::SamplingExpr{Symbol,<:SlicModel}; info) = begin
    name, rhs = x.args
    # `<data> ~ submodel(...)` — the OBSERVATION-submodel form. When the outer LHS
    # is a DATA variable, the submodel acts as a parameterised family: its own `~`
    # priors still contribute, and the internal sampling statement its `return`
    # names becomes the data-likelihood over the outer LHS (with the usual auto
    # `<obs>_gen`/`<obs>_likelihood` twins). A non-DATA LHS keeps the ordinary
    # latent-generating semantics below (`return` binds the LHS to a value), so
    # this branch is purely additive — a data LHS previously hit the model-scope
    # single-assignment assert inside `_forward_return!` and errored.
    if name in keys(info) && stan.qual(info[name]) == :data
        return _forward_observation_submodel!(name, rhs; info)
    end
    _note_returnless_call!(info, name, nothing, rhs)
    _holding_before(() -> forward!(rhs; info=SubModel(info, name, Dict())); info)
end
# Embed an observation submodel: bind the outer DATA to the submodel's
# return-connected sampling LHS (so that `~` becomes the data-likelihood) and
# drop the `return` (its value IS the observation, not a value to bind). Every
# other statement — the submodel's own parameter priors and any transformed
# quantities — traces exactly as in the ordinary embed.
_forward_observation_submodel!(name, rhs; info) = begin
    slot = _submodel_observation_slot(rhs)
    stripped = _strip_submodel_returns(rhs)
    _holding_before(() -> forward!(stripped; info=SubModel(info, name, Dict{Any,Any}(slot => info[name]))); info)
end
# Identify the OBSERVATION SLOT of a submodel embedded on a data LHS: the bare
# name its `return` names, which must be the LHS of exactly one `~` statement.
# Anything else is an actionable error — a data-LHS embed has no other reading.
_submodel_observation_slot(rhs::SlicModel) = begin
    stmts = _block_statements(model(rhs))
    returns = [s for s in stmts if Meta.isexpr(s, :return)]
    isempty(returns) && error(
        "`<data> ~ submodel(...)`: to observe data through a submodel, the submodel must ",
        "`return <name>` — the LHS of exactly one of its `~` statements — and that statement ",
        "becomes the likelihood for the observed data. This submodel has no `return`. ",
        "(A submodel whose value you bind instead uses a NON-data LHS: `latent ~ submodel(...)`.)")
    length(returns) == 1 || error(
        "`<data> ~ submodel(...)`: the submodel has ", length(returns), " `return` statements; ",
        "exactly one is required, naming the observation slot.")
    ret = only(returns).args[1]
    ret isa Symbol || error(
        "`<data> ~ submodel(...)`: the submodel's `return` must be a bare name that is a `~` LHS ",
        "(got `return ", ret, "`). The returned name selects which internal sampling statement ",
        "the outer data observes; a computed return has no unique slot.")
    slots = [s for s in stmts if _is_tilde_stmt(s) && s.args[2] === ret]
    length(slots) == 1 || error(
        "`<data> ~ submodel(...)`: the returned name `", ret, "` must be the LHS of exactly one ",
        "`~` statement in the submodel (found ", length(slots), "). That statement becomes the ",
        "data-likelihood over the observed data.")
    ret
end
_strip_submodel_returns(rhs::SlicModel) = begin
    b = model(rhs)
    (b isa Expr && b.head === :block) || return rhs
    kept = Any[s for s in b.args if !Meta.isexpr(s, :return)]
    SlicModel(rhs; body=Expr(:block, kept...))
end
# A native constrained center type carries an implicit Stan constraint
# transform (simplex/ordered/positive_ordered — proper subtypes of `vector` —
# cov_matrix/corr_matrix/cholesky_factor_* — subtypes of `square_matrix` — and
# row_/column_stochastic_matrix). Plain `vector`/`row_vector`/`matrix`/`int`/…
# are NOT native-constrained.
_is_native_constrained_ct(T) = T isa Type && (
    (T <: types.vector && T !== types.vector) || T <: types.square_matrix ||
    T <: types.stochastic_matrix
)
# Decision `0909w6i` ("the lhs is always right"): the DECLARED LHS type must be
# PRODUCIBLE by the RHS distribution's support. Two mismatches are unconditional
# — no broadcast / outer-array vectorisation path reconciles them — and today
# they either crash inside RNG emission (`n::vector ~ poisson`,
# `y::vector ~ categorical_logit`) or silently override the annotation
# (`z::int ~ normal`, `p::real ~ dirichlet`):
#   1. ELEMENT KIND — a DISCRETE distribution (int support) cannot fill a
#      CONTINUOUS LHS, nor a continuous distribution an integer LHS;
#   2. a CONTAINER-valued support (`dirichlet`→`vector`, …) cannot fill a
#      SCALAR LHS.
# Everything else stays valid — the LHS drives the RHS path: a scalar-support
# distribution BROADCASTS over a container LHS (`x::vector[n] ~ std_normal()`),
# and a container support VECTORISES over an outer array dimension
# (`array[N] vector[K] ~ multi_normal(…)`), so we deliberately do NOT require
# equal ranks or matching center families beyond these two hard cases.
# The element-kind (discrete-vs-continuous) signal comes from the distribution
# HEAD's lpxf family (`_lpmf`→discrete, `_lpdf`→continuous), resolved HERE at
# forward time; the natural tracetype (`type(rhs_forwarded)`) is `anything` for
# scalar-support distributions at this stage, so it cannot supply it. Returns
# `missing` when the family is unclassifiable (an unregistered head, or a HOF
# like `truncated`/`censored` whose head has no direct lpxf) — the discrete
# check is then skipped, which is safe (those wrap a matching underlying kind).
_rhs_is_discrete(rhs_canonical) =
    try _probability_kind(head(rhs_canonical)) === :lpmf catch; missing end
# `support` is the distribution's natural tracetype (`type(rhs_forwarded)`),
# read BEFORE it is re-typed to the LHS annotation at the `rhs_stan` line — it is
# resolved (a `vector`/`simplex`/…) for container-valued distributions and
# `anything`/rank-0 for scalar ones, which is exactly what the scalar-vs-
# container rule below needs.
_check_lhs_rhs_support(lhs_type, support, rhs_discrete, name, type_expr) = begin
    lhs_discrete = center_type(lhs_type) <: types.int
    if rhs_discrete !== missing && lhs_discrete != rhs_discrete
        error(
            "Typed-LHS sampling `", name, "::", pretty_type_expr(type_expr), "` is ",
            lhs_discrete ? "integer" : "continuous", "-valued, but its distribution ",
            "produces ", rhs_discrete ? "integer (discrete)" : "continuous", " draws. ",
            "LHS type and distribution support must agree on discrete-vs-continuous: ",
            "declare `", name, "` with a ",
            rhs_discrete ? "discrete (`int`) center" : "continuous (`real`/`vector`/…) center",
            ", or change the distribution."
        )
    end
    (stan_ndim(support) > 0 && stan_ndim(lhs_type) == 0) && error(
        "Typed-LHS sampling `", name, "::", pretty_type_expr(type_expr), "` declares ",
        "a SCALAR, but its distribution's support is `", sigtype(support), "` (a ",
        stan_ndim(support) == 1 ? "vector" : string(stan_ndim(support), "-D"),
        " value) — a scalar LHS cannot hold it. Declare `", name,
        "` with the matching container shape."
    )
    nothing
end
# A stochastic matrix's typed declaration: its sizes (`_check_stochastic_sizes`)
# and the family it samples from (`_stochastic_family`), the written one except
# for `dirichlet`. Both are defined for that center in builtin.jl, beside the
# families it selects; the `types` module does not exist yet here.
_check_stochastic_sizes(ct, sizes; name, type_expr) = nothing
_stochastic_family(ct, rhs; info) = rhs
# A joint vector family (`multi_normal`, `dirichlet`, …) draws a vector, and Stan
# takes it on a vector or an array of vectors, never a `matrix`, whose columns or
# rows would be a guess: `z::matrix[D, K] ~ multi_normal(…)` transpiled to a
# statement stanc rejects (todo 0yeqj57). An elementwise family keeps its matrix
# variate (`_check_matrix_variate_args`, lpxf_builtin.jl).
_check_matrix_lhs_vector_family(lhs_type, support, rhs, name, type_expr, sizes) = begin
    center_type(lhs_type) === types.matrix && center_type(support) <: types.any_vector || return
    _matrix_variate_family(head(rhs)) && return
    rows, cols = length(sizes) == 2 ? string.(sizes) : ("D", "K")
    error(
        "Typed-LHS sampling `", name, "::", pretty_type_expr(type_expr), "` declares a ",
        "`matrix`, but its distribution draws a `", sigtype(support), "`: Stan takes a ",
        "joint vector family on a vector or an array of vectors, never on a matrix. ",
        "Declare `", name, "::vector[", cols, ", ", rows, "]` (an array of ", cols,
        " vectors of length ", rows, ", one draw each), or draw each column in a ",
        "`plate(; outer = ", cols, ") do k … end` cell.",
    )
end
# Stan declares no bound or affine transform on a `simplex` or on a covariance,
# correlation or Cholesky-factor matrix: the type's own transform is its whole
# constraint, so `simplex<lower=0, upper=1>[3] p;` is a stanc syntax error (todo
# 09b3kz5). A bound every element already satisfies, `[0, 1]` for a simplex and
# `[-1, 1]` for a correlation (what `beta` or `lkj_*` imply), restates the type and
# leaves the declaration, and the call when written there, since it truncates
# nothing. Any other constraint is refused, naming the fix. `ordered` and
# `positive_ordered` take theirs through a lowered transform instead
# (`_declare_lowered_ordered!`, passes.jl). The ranges are `_element_range`
# (functions.jl, beside the `types` it dispatches on).
_transform_only_center(ct) = _is_native_constrained_ct(ct) &&
    !(ct <: Union{types.ordered,types.positive_ordered})
_transform_only_constraints(ct, cons; label, implied=()) = begin
    _transform_only_center(ct) || return cons
    lo, hi = _element_range(ct)
    restates(k) = k in BOUND_KEYS && begin
        v = _bound_value(cons[k])
        v isa Real && (k === :lower ? v <= lo : v >= hi)
    end
    extra = Tuple(k for k in keys(cons) if !restates(k))
    isempty(extra) || error(
        label, " has ", _constraint_sources(extra, implied), ", but Stan declares no ",
        "bound or affine transform on a `", nameof(ct), "`: its own transform is the whole ",
        "constraint", isfinite(lo) ? ", and each element already lies in [$lo, $hi]" : "",
        ". Drop the constraint, use a family whose support the type admits, or declare a ",
        "plain `", ct <: types.vector ? "vector" : "matrix", "` if the constraint should ",
        "replace the `", nameof(ct), "` one.",
    )
    (;)
end
# The constraints of a typed constrained LHS. Stan declares none on `ordered` /
# `positive_ordered` either; the emitter instead applies one elementwise,
# increasing Stan constraint transform to an `ordered` free vector
# (`_declare_lowered_ordered!`, passes.jl), so every constraint must be a
# scalar. Other centers keep their constraints as folded. (A runtime check:
# the `types` submodule is defined later, in functions.jl.)
_center_constraints(ct, cons, rhs; name, type_expr, implied) = begin
    ct === types.circular && return _circular_constraints(cons, rhs; name)
    if _transform_only_center(ct)
        cons = _transform_only_constraints(ct, cons;
            label="`$name::$(pretty_type_expr(type_expr))`", implied)
        written = Tuple(k for k in BOUND_KEYS if k in keys(rhs.kwargs))
        isempty(written) ||
            (rhs = remake(rhs, rhs.args...; Base.structdiff(rhs.kwargs, NamedTuple{written})...))
        return (cons, rhs)
    end
    ct in (types.ordered, types.positive_ordered) || return (cons, rhs)
    _check_scalar_ordered_constraints(cons; name, type_expr, implied)
    ct === types.positive_ordered || return (cons, rhs)
    _positive_ordered_constraints(cons, rhs; name, type_expr, implied)
end
# `positive_ordered` IS the support (0, ∞). A lower bound at or below 0 restates
# it, so it leaves the declaration (`positive_ordered<lower=0.0>[3]` is a stanc
# syntax error), and an author's negative one is raised to 0 so that a
# generated-quantities re-draw (`_ordered_redraw`) stays positive. A lower bound
# above 0 stays; an upper bound alone is lowered with `lower=0`.
_positive_ordered_constraints(cons, rhs; name, type_expr, implied) = begin
    affine = filter(in(AFFINE_KEYS), keys(cons))
    isempty(affine) || error(
        "`", name, "::", pretty_type_expr(type_expr), "` has ", _constraint_sources(affine, implied),
        ", but `positive_ordered` is bounded below at 0 and an affine transform does not ",
        "keep it there. Declare `", name, "::ordered[…]` with the `offset=`/`multiplier=`, ",
        "or drop them.")
    :lower in keys(cons) || return (cons, rhs)
    lower = _bound_value(cons.lower)
    lower isa Real || error(
        "`", name, "::", pretty_type_expr(type_expr), "` has ", _constraint_sources((:lower,), implied),
        " that is not a number, but `positive_ordered` is already bounded below at 0, and ",
        "which of the two bounds binds is only known at run time. Declare `", name,
        "::ordered[…]` with `lower = fmax(0, …)` instead.")
    lower > 0 && return (cons, rhs)
    lower < 0 && :lower in keys(rhs.kwargs) &&
        (rhs = remake(rhs, rhs.args...; rhs.kwargs..., lower=stan_expr(0.0)))
    (Base.structdiff(cons, NamedTuple{(:lower,)}), rhs)
end
_check_scalar_ordered_constraints(cons; name, type_expr, implied) = begin
    vector_keys = filter(k -> !_scalar_constraint(cons[k]), keys(cons))
    isempty(vector_keys) && return cons
    error(
        "`", name, "::", pretty_type_expr(type_expr), "` has ", _constraint_sources(vector_keys, implied),
        " that is not a scalar. An ordered vector takes one constraint for all of its ",
        "elements: per-element bounds or affine transforms would not keep the elements in ",
        "order. Use a scalar, or declare `", name, "::vector[…]` if the elements need not ",
        "be ordered.")
end
_scalar_constraint(v::Real) = true
_scalar_constraint(v::StanExpr) = stan_ndim(v) == 0
_scalar_constraint(v) = false
_constraint_sources(keys, implied) = join(
    [k in implied ? "`$k=` (implied by the distribution)" : "`$k=`" for k in keys], " and ")
forward!(x::SamplingExpr{<:DeclExpr}; info) = begin
    decl, rhs_raw = x.args
    name = decl.args[1]
    name isa Symbol || error(
        "Typed-LHS sampling currently requires a Symbol LHS, got `$name`. ",
        "For more complex LHS shapes, use a bare assignment + sampling pair."
    )
    _is_from_submodel(name, info) && _bound_already(name, " ~ ")
    type_expr = decl.args[2]
    ct, sizes... = if _is_getindex_expr(type_expr)
        type_expr.args
    else
        (type_expr,)
    end
    rhs_raw, frame = _take_dirichlet_frame(rhs_raw; info)
    isempty(frame) || ct === :simplex || (ct in (:row_stochastic_matrix, :column_stochastic_matrix) ?
        _unsupported_dirichlet_frame(name, "a stochastic matrix") : _misplaced_dirichlet_frame(name))
    ct isa Symbol && (rhs_raw = _stochastic_family(gettype(ct), rhs_raw; info))
    promoted = _plate_promoted_lhs(name; info)
    if promoted !== nothing
        rhs = forward!(rhs_raw; info)::StanExpr
        return _forward_plate_sampling!(x, name, promoted, rhs; info, frame)
    end
    ct isa Symbol || error("Typed-LHS sampling: type center must be a Symbol, got `$ct`")
    ct_resolved = gettype(ct)
    _check_stochastic_sizes(ct_resolved, sizes; name, type_expr)
    sizes_forwarded = isempty(sizes) ? () : Tuple(forward!(collect(sizes); info))
    foreach(s -> _check_integer_size(s, "The size of `$name`"), sizes_forwarded)
    ct_resolved === types.circular && _check_circular_shape(sizes_forwarded; name, info)
    name in keys(info) && !isempty(frame) && _misplaced_dirichlet_frame(name)
    name in keys(info) &&
        return _forward_typed_bound!(x, name, ct_resolved, sizes_forwarded, type_expr, rhs_raw; info)
    ct_resolved isa Type || error(
        "Typed-LHS sampling `", name, "::", pretty_type_expr(type_expr), "`: `", ct,
        "` is not a Stan type SLIC can declare. Declare `", name, "` with one of ",
        join(("`$t`" for t in DECLARATION_TYPES), ", "), ".",
    )
    # Stan requires every native constrained-type size (`simplex[N]`, `ordered[N]`,
    # …) to be a SCALAR int. A NON-scalar size — e.g. `p::simplex[Ks]` with a data
    # int-vector `Ks` — is a RAGGED / varying-per-group constrained parameter. Stan
    # cannot declare `simplex[Ks]` natively, so we desugar: a flat improper-uniform
    # free param + a compiler-injected per-group `<family>_jacobian` loop
    # + a compile-time ragged carrier, reusing the loop-fill routing landed on
    # `slic-model-slice-b3a85769` @ 29c3b59. See brief 2026-07-15T18-26-44-152-1b6sc6m.
    if _is_native_constrained_ct(ct_resolved) && any(sz -> stan_ndim(type(sz)) > 0, sizes_forwarded)
        isempty(frame) || _unsupported_dirichlet_frame(name, "a ragged `simplex[Ks]`")
        return _forward_ragged_constrained!(name, ct, collect(sizes), rhs_raw; info)
    end
    _elementwise_constrained_array(ct_resolved, sizes, rhs_raw; info) &&
        return _forward_constrained_array_plate!(name, ct, collect(sizes), rhs_raw; info)
    _is_canonical_expr(rhs_raw) || error(
        "Typed-LHS sampling `$name::$(pretty_type_expr(type_expr)) ~ rhs` requires rhs to be a distribution call"
    )
    # Route typed-LHS distributions through the same call normalisation as the
    # bare-LHS path. In particular, registered distribution HOFs consume their
    # compile-time kwargs and rewrite to an internal side-specific call head
    # here; manually resolving only head/args/kwargs would bypass that hook and
    # later probability/RNG passes would lose the selected bound mode.
    rhs_forwarded = forward!(rhs_raw; info)::StanExpr
    rhs_canonical = expr(rhs_forwarded)
    kwargs_resolved = rhs_canonical.kwargs
    # Fold the RHS distribution's constraints into the DECLARED type: the
    # explicit `lower=`/`upper=`/`offset=`/`multiplier=` kwargs AND the
    # distribution-implied ones (`exponential`→lower=0, `beta`→[0,1], …). The
    # bare-LHS path does exactly this via `autotype(rhs)` (functions.jl §219);
    # the typed-LHS path historically built the decl type from center+sizes
    # ONLY, silently dropping the constraint — so a positive scale
    # `tau::vector[K] ~ normal(0,1; lower=0)` emitted an UNCONSTRAINED
    # `vector[K] tau`. An `ordered` / `positive_ordered` center keeps its
    # constraints too (`_center_constraints` below); Stan cannot declare them,
    # so the emitter lowers them (`_declare_lowered_ordered!`, passes.jl).
    implied_kw = autokwargs(rhs_canonical)
    cons_kw = merge(implied_kw, (; kwargs_resolved...))
    cons = _fold_constraints(name, cons_kw; implied=keys(implied_kw))
    cons, rhs_canonical = _center_constraints(ct_resolved, cons, rhs_canonical;
        name, type_expr, implied=keys(implied_kw))
    base_lhs_type = StanType(ct_resolved, sizes_forwarded; cons...)
    # Reject a typed LHS whose support disagrees with the RHS distribution's
    # element kind (container-into-scalar, discrete-into-continuous, …) at trace
    # time, before the constraint fold and cv routing below act on it.
    _check_lhs_rhs_support(base_lhs_type, type(rhs_forwarded),
        _rhs_is_discrete(rhs_canonical), name, type_expr)
    _check_matrix_lhs_vector_family(base_lhs_type, type(rhs_forwarded), rhs_canonical,
        name, type_expr, sizes)
    # A parameter whose DECLARED SIZE is cv-tainted must relocate to generated
    # quantities exactly like the bare-LHS path — a held-out size (`J =
    # maximum(subject)` under CV) means nothing informs the parameter, so it is a
    # prior draw, not a fit. The bare-LHS path (`SamplingExpr{Symbol,<:StanExpr}`
    # above) catches this via `stan.cv(autotype)`, whose `stan_size` carries the
    # size taint. The typed-LHS path historically read cv only off the
    # DISTRIBUTION ARGS (`mu, tau` here — never the size), so
    # `alpha::vector[J] ~ normal(mu, tau)` stayed a `parameter` while the
    # documented-equivalent `alpha ~ normal(mu, tau; n=J)` correctly moved to
    # generated quantities (snag typed-lhs-size). `stan.cv(base_lhs_type)` folds
    # in the same `any(cv, stan_size)` the autotype path uses. The call's own taint
    # (`stan.cv(rhs_forwarded)`, as the bare-LHS path reads it) covers its
    # arguments and a keyword bound such as `lower = a + s` (todo 1k3hvkc).
    cv_args = stan.cv(rhs_forwarded) || stan.cv(base_lhs_type)
    # A prior or declared size reading a random draw makes the parameter a
    # generated quantity too (the bare-LHS path above; `_reads_draw`, passes.jl).
    qual = cv_args || _reads_draw(rhs_forwarded) || _reads_draw(base_lhs_type) ? :quantities : :parameter
    # A `flat(…)` declaration may be followed by slice statements
    # (`_record_slice_support!`); mark it so they recognise their target.
    flat = _is_flat_rhs(rhs_canonical) ? (; flat_decl=true) : (;)
    info[name] = StanExpr(name, remake(base_lhs_type; qual, cv=cv_args, decl_role=:sampled, flat..., frame...))
    rhs_stan = StanExpr(rhs_canonical, info[name].type)
    validate_sampling_rhs(info[name], rhs_stan; info)
    remake(x, info[name], rhs_stan)
end
# An array of `ordered` / `positive_ordered` / `simplex` vectors under an
# elementwise family, `c::ordered[2, 3] ~ normal(0, 1)`, is one prior per vector.
# Stan's elementwise families take no `array[] vector`, so the whole-array `c ~
# normal(0, 1);` was a stanc error, and a prior-only program had no re-draw for
# the array (todo 15dof8q). It is the plate of those vectors, whose cells collect
# as the same `array[2] ordered[3]` and which already samples each cell, re-draws
# it sorted, and follows cv: `c ~ plate(; outer = (2,)) do i; c::ordered[3] ~
# normal(0, 1); c end`. A multivariate family (`dirichlet`) takes the array as is.
_elementwise_constrained_array(ct, sizes, rhs; info) = begin
    ct isa Type && ct <: types.vector && _is_native_constrained_ct(ct) && length(sizes) > 1 ||
        return false
    _is_canonical_expr(rhs) || return false
    h = _forward_head(head(rhs), info)
    h isa StanExpr2{<:types.func} && _matrix_variate_family(_family_function(h))
end
_forward_constrained_array_plate!(name, ct, sizes, rhs_raw; info) = begin
    outer, inner = sizes[1:end-1], sizes[end]
    idxs = [Symbol(:__, name, :_axis, k) for k in eachindex(outer)]
    cell = Expr(:block,
        Expr(:call, :~, Expr(:(::), name, Expr(:ref, ct, inner)), rhs_raw), name)
    plate = Expr(:do,
        Expr(:call, :plate, Expr(:parameters, Expr(:kw, :outer, Expr(:tuple, outer...)))),
        Expr(:->, Expr(:tuple, idxs...), cell))
    forward!(canonical(Expr(:call, :~, name, plate)); info)
end
# A typed `name::T ~ dist` on a name the model already binds observes it, as
# `name ~ dist` does: binding a sampled name conditions on it (stanblocks-use
# §11). The typed path used to overwrite a data binding with a fresh parameter,
# which prior-only lowering turned into a draw, so the data was dropped silently
# (todo 1h0fnry). The data is declared with the type `T` names: its center and
# sizes, plus the bounds the distribution implies or the call states wherever
# they read data alone. Stan then checks the data against `T` as it loads it.
# A name bound to anything but data takes the untyped path, which refuses it.
_forward_typed_bound!(x, name, ct, sizes, type_expr, rhs_raw; info) = begin
    bound = info[name]
    stan.qual(bound) == :data || return forward!(remake(x, name, rhs_raw); info)
    rhs = forward!(rhs_raw; info)::StanExpr
    call = expr(rhs)
    implied = autokwargs(call)
    cons = _fold_constraints(name, merge(implied, call.kwargs); implied=keys(implied))
    if ct === types.circular
        cons, call = _circular_constraints(cons, call; name)
        rhs = StanExpr(call, type(rhs))
    end
    bounds = (; (k => v for (k, v) in pairs(cons) if k in BOUND_KEYS && _reads_data_only(v))...)
    _declare_data!(name, ct, sizes, type_expr, " ~ …` observes the data `"; info, bounds)
    forward!(remake(x, name, rhs); info)
end
# Gives the data `name` the type that the model declares for it.
_declare_data!(name, ct, sizes, type_expr, what; info, bounds=(;)) = begin
    bound = info[name]
    declared = StanType(ct, sizes, type(bound).info; bounds..., declared_data=true)
    _holds_data(declared, type(bound)) || error(
        "`", name, "::", pretty_type_expr(type_expr), what, name,
        "`, a `", sigtype(type(bound)), "`, which a `", sigtype(declared), "` cannot hold. ",
        "Declare the data's own type, or drop the annotation: `", name, " ~ …` observes ",
        "the data as it is.",
    )
    info[name] = StanExpr(expr(bound), declared)
    nothing
end
_reads_data_only(v::Real) = true
_reads_data_only(v::StanExpr) = stan.qual(v) == :data
_reads_data_only(v) = false
# The declared type takes the data's container and element kind; an integer
# datum may be declared real, as Stan reads an int where a real is declared.
_holds_data(declared::StanType, data::StanType) = begin
    d, b = sigtype(declared), sigtype(data)
    d == b || d == replace(b, "int" => "real")
end
# Desugar a RAGGED constrained parameter (`p::simplex[Ks] ~ …`, `Ks` a data
# int-vector of per-group dims) into constructs SB can emit. Vector families use
# a RaggedVector; square cholesky families flatten K×K results and bind a
# RaggedMatrix that reconstructs each matrix on indexed access.
#   • bare improper-uniform free param sized by the flattened free dimensions
#   • per-group offsets in transformed data via `cumulative_sum` (data-qualified)
#   • a FRESH result vector filled by a compiler-injected per-group constrain loop
#     calling the built-in `<ct>_jacobian` (the jacobian accumulates directly in
#     `transformed parameters`; routing landed on slic-model-slice @ 29c3b59)
#   • a compile-time ragged pairing bound to `name`
# All statements are injected via the trace's pending buffer (they never enter the raw
# body, so they bypass `_reject_model_control_flow`) and routed to their blocks by
# `distribute!`. Informative RHS distributions add a second compiler-owned loop
# after the view binding: `name[g] ~ dist(group_arg(args, g)...)`. The same
# fine-grained ForExpr router used by plate sends that loop to `model`; ragged
# distribution arguments are indexed per group while shared arguments remain
# unchanged.
_forward_ragged_constrained!(name, ct, sizes, rhs_raw; info) = begin
    _is_canonical_expr(rhs_raw) || error(
        "Ragged constrained `$name::$ct[…] ~ rhs` requires rhs to be a distribution call."
    )
    isempty(rhs_raw.kwargs) || error(
        "Ragged constrained `$name::$ct[…]` does not accept distribution constraint kwargs. ",
        "Put the constraint in the declared center type and pass prior parameters positionally."
    )
    if ct in (:simplex, :ordered, :positive_ordered)
        _forward_ragged_vector_constrained!(name, ct, sizes, rhs_raw; info)
    elseif ct in (:cholesky_factor_corr, :cholesky_factor_cov)
        _forward_ragged_matrix_constrained!(name, ct, sizes, rhs_raw; info)
    else
        error(
            "Ragged constrained `$name::$ct[…]` is not supported yet. Supported ",
            "families are `simplex`, `ordered`, `positive_ordered`, ",
            "`cholesky_factor_corr`, and square `cholesky_factor_cov`."
        )
    end
end

_ragged_density_stmt(name, Ks, rhs_raw, g) = _ragged_rhs_is_flat(rhs_raw) ?
    nothing : :(for $g in 1:length($Ks)
                    $name[$g] ~ $(_ragged_group_rhs(rhs_raw, g))
                end)
_trace_ragged_stmts(stmts, name; info, certify_density::Bool=false, family=nothing) = begin
    targets = (_ragged_density_targets(info)..., name => family)
    traced = _with_trace_state(info, :ragged_density_targets, targets) do
        _do_retrace_inline_body(stmts; info)
    end
    # The trace-local certificate above is sufficient during `forward!`, but the
    # backward likelihood-reachability pass runs after tracing has left that
    # dynamic scope.  Stamp the underlying constrained-memory declaration so an
    # indexed `mem[lo:hi] ~ prior(...)` remains recognisable as a compiler-owned
    # ragged density (and not as forbidden user sampling of a derived value).
    if certify_density
        ragged = info[name]
        mem = expr(ragged).args[1]
        mem_key = _base_lhs_symbol(mem)
        root = _plate_root_info(info)
        root[mem_key] = remake(root[mem_key]; ragged_density=true)
    end
    traced
end

_forward_ragged_vector_constrained!(name, ct, sizes, rhs_raw; info) = begin
    length(sizes) == 1 || error(
        "Ragged constrained `$name::$ct[…]`: expected a single vector size (the ",
        "per-group dims), got $(length(sizes)). Rectangular `$ct[a,b]` and ragged ",
        "`$ct[Ks]` are distinct shapes; a mixed form is unsupported."
    )
    Ks  = sizes[1]
    free_drop = ct === :simplex ? 1 : 0
    jac = Symbol(ct, :_jacobian)
    free_sizes = free_drop == 0 ? Ks : :($Ks .- $free_drop)
    # Stan-valid unique names (gensym's `#` is an illegal Stan identifier char);
    # `_next_inline_id` is the per-trace counter SB uses for inlined-local renames.
    id = _next_inline_id(info)
    pfree = Symbol(:p_free, "__rc_", id); pmem = Symbol(:p_mem, "__rc_", id)
    cend  = Symbol(:c_end, "__rc_", id);  fend = Symbol(:f_end, "__rc_", id)
    g     = Symbol(:g, "__rc_", id)
    free_size_g = free_drop == 0 ? :($Ks[$g]) : :($Ks[$g] - $free_drop)
    free_start = :($fend[$g] - $free_size_g + 1)
    stmts = Any[
        :($pfree :: vector[sum($free_sizes)]),           # bare improper-uniform free coords → parameters
        :($cend = cumulative_sum($Ks)),                  # constrained group ends (data → TD)
        :($fend = cumulative_sum($free_sizes)),           # free group ends (data → TD)
        :($pmem :: vector[sum($Ks)]),                    # fresh result → auto fresh_decl cert
        :(for $g in 1:length($Ks)                        # injected ForExpr — 29c3b59 routes it
              $pmem[$cend[$g] - $Ks[$g] + 1 : $cend[$g]] =
                  $jac($pfree[$free_start : $fend[$g]])
          end),
        :($name = RaggedVector($pmem, $cend)),           # ragged view (representation bae1167)
    ]
    density = _ragged_density_stmt(name, Ks, rhs_raw, g)
    density === nothing || push!(stmts, density)
    _trace_ragged_stmts(stmts, name; info, certify_density=density !== nothing, family=ct)
end

_forward_ragged_matrix_constrained!(name, ct, sizes, rhs_raw; info) = begin
    length(sizes) == 1 || error(
        "Ragged constrained `$name::$ct[…]`: this increment supports one vector ",
        "of square group sizes. Rectangular ragged cholesky factors need separate ",
        "row and column size vectors and are not implemented yet."
    )
    Ks = sizes[1]
    corr_family = ct === :cholesky_factor_corr
    jac = Symbol(ct, :_jacobian)
    # cholesky_factor_corr[K] has K(K-1)/2 free coordinates; a square
    # cholesky_factor_cov[K] has K(K+1)/2. Both materialise K² matrix cells.
    free_sizes = corr_family ? :(($Ks .* ($Ks .- 1)) .÷ 2) : :(($Ks .* ($Ks .+ 1)) .÷ 2)
    mem_sizes = :($Ks .* $Ks)

    id = _next_inline_id(info)
    pfree = Symbol(:p_free, "__rcm_", id); pmem = Symbol(:p_mem, "__rcm_", id)
    cend  = Symbol(:c_end, "__rcm_", id);  fend = Symbol(:f_end, "__rcm_", id)
    g     = Symbol(:g, "__rcm_", id)
    free_size_g = corr_family ?
        :(($Ks[$g] * ($Ks[$g] - 1)) ÷ 2) :
        :(($Ks[$g] * ($Ks[$g] + 1)) ÷ 2)
    mem_size_g = :($Ks[$g] * $Ks[$g])
    free_start = :($fend[$g] - $free_size_g + 1)
    mem_start = :($cend[$g] - $mem_size_g + 1)
    free_slice = :($pfree[$free_start : $fend[$g]])
    constrained = corr_family ?
        :($jac($free_slice, $Ks[$g])) :
        :($jac($free_slice, $Ks[$g], $Ks[$g]))

    stmts = Any[
        :($pfree :: vector[sum($free_sizes)]),
        :($cend = cumulative_sum($mem_sizes)),
        :($fend = cumulative_sum($free_sizes)),
        :($pmem :: vector[sum($mem_sizes)]),
        :(for $g in 1:length($Ks)
              $pmem[$mem_start : $cend[$g]] = to_vector($constrained)
          end),
        :($name = RaggedMatrix($pmem, $cend, $Ks, $Ks)),
    ]
    density = _ragged_density_stmt(name, Ks, rhs_raw, g)
    density === nothing || push!(stmts, density)
    _trace_ragged_stmts(stmts, name; info, certify_density=density !== nothing)
end
# Indexed sampling is the plate producer's declaration certificate.  The
# producer first emits an outer-sized fresh declaration, then rewrites a
# cell-local `x ~ dist` to `x[i] ~ dist` inside its compiler-owned loop.  The
# first such use classifies the declaration as a parameter; indexed data LHSs
# remain ordinary observations.  An indexed parameter that did NOT come from a
# fresh declaration stays out of this internal path.
#
# `user_slice` marks an indexed `~` the AUTHOR wrote (its RHS arrives raw): a
# slice statement `tau[1:2] ~ exponential(rate)` on a bare `tau::vector[n]` or a
# `tau::vector[n] ~ flat(; …)` declaration. Such a statement brings its own
# coordinate support, recorded on the declaration (`_record_slice_support!`
# below). A plate's own promoted cells arrive with a forwarded RHS and keep the
# plate's constraint promotion; a `@scan` carried array opts in through its
# `scan_loop` marker instead.
# A producer may splice an already-traced value into the LHS (`$obs[i] ~ …`).
# Inside a called submodel its expression carries the binding's flattened root
# name (`routed_obs` for the local `obs`, including the submodel's own data,
# `maybedata!`); map it back to the local key that binds it.
_local_binding_key(info, k) = k
_local_binding_key(info::SubModel, k::Symbol) = begin
    k in keys(info) && return k
    for (key, v) in locals(info)
        key isa Symbol && v isa StanExpr{Symbol} && expr(v) === k &&
            k === _plate_global_name(info, key) && return key
    end
    k
end
_forward_indexed_sampling!(x; info, user_slice::Bool=false) = begin
    lhs_raw, rhs_raw = x.args
    k = _local_binding_key(info, _base_lhs_symbol(lhs_raw))
    # An element of an enclosing loop's varying-length cell (a nested `@scan`
    # carried array running to `T[j]`) is an element of that loop's flat memory;
    # the rewritten LHS samples it there (see `forward!(::CanonicalExprV{:getindex})`).
    if !(k in keys(info)) && k isa Symbol && info isa Union{StanModel,SubModel} &&
            lhs_raw isa CanonicalExprV{:getindex} && length(lhs_raw.args) == 2
        entry = _plate_context_entry(k; info)
        ix = _ragged_cell_element(entry, 1) === nothing ? nothing : forward!(lhs_raw.args[2]; info)
        if ix !== nothing && _ragged_cell_index(entry, ix)
            flat = _ragged_cell_reference(entry, ix)
            # In a called submodel the flat memory, its ends and the cell index
            # are root names: sample at the root, the right-hand side traced
            # first in the submodel's own scope.
            info isa SubModel && return _forward_indexed_sampling!(
                remake(x, flat, forward!(rhs_raw; info)); info=_plate_root_info(info), user_slice)
            return _forward_indexed_sampling!(remake(x, flat, rhs_raw); info, user_slice)
        end
    end
    # A slice statement in a called submodel's plate cell (`tau[1] ~ …`, or the
    # lowering of `tau ~ vcat(…)`) names the cell by its local spelling; the loop
    # declared the promoted storage at the root, so sample that declaration.
    if !(k in keys(info)) && k isa Symbol && info isa SubModel
        entry = _plate_context_entry(k; info)
        entry === nothing || _plate_bind_local!(info, k, _plate_root_info(info)[entry.global_name])
    end
    k in keys(info) || error(
        user_slice ?
            "Indexed sampling `$k[…] ~ …` needs `$k` to be declared first, e.g. `$k::vector[n]`." :
            "Plate-generated indexed sampling of `$k[…]` requires the plate emitter to register its outer declaration first."
    )
    lhs = forward!(lhs_raw; info)
    rhs = forward!(rhs_raw; info)::StanExpr
    base = info[k]
    if _is_ragged_density_target(k; info)
        (center_type(base) <: RaggedVector || center_type(base) <: RaggedMatrix) || error(
            "Compiler-certified ragged density target `", k,
            "` is not backed by a RaggedVector/RaggedMatrix."
        )
        validate_sampling_rhs(lhs, rhs; info)
        _check_ragged_implied_support(k, _ragged_density_family(k; info), rhs)
        return remake(x, lhs, rhs)
    end
    retainted = false
    if _is_fresh_decl(base)
        role = _decl_role(base)
        role == :fill && error(
            "Cannot sample `", k, "[…]` after the fresh declaration was classified as a transformed fill target."
        )
        role in (:unfilled, :sampled) || error(
            "Fresh declaration `", k, "` has unknown declaration role `", role, "`."
        )
        # cv contagion, exactly as the bare-Symbol path does it (see
        # `forward!(::SamplingExpr{Symbol,<:StanExpr})`): a fresh parameter whose
        # DECLARED type is cv-tainted — a plate whose `outer=` size came from
        # held-out data — or whose prior RHS is cv, is predictive-only and must
        # be a generated quantity, never a parameter. Deciding it HERE, in the
        # forward pass, rather than from likelihood reachability in `backward!`,
        # is what keeps the emitted program stanc-clean: the `:quantities`
        # qualifier then propagates through the plate's collected result and
        # everything downstream via the ordinary `_promote_qual` fill path, so
        # the whole chain lands in `generated quantities` TOGETHER. A `backward!`
        # -side fix moves the cell parameter alone and leaves its collection
        # behind in `transformed parameters`, referencing a name declared later.
        if role == :unfilled
            tainted = cv(base) || cv(rhs)
            # A cell prior that reads a random draw makes the cell value a
            # generated quantity as well, without the cv flag (`_rng_qual`, passes.jl).
            drawn = tainted || _reads_draw(rhs) || _reads_draw(base)
            info[k] = drawn ?
                remake(base; decl_role=:sampled, qual=:quantities, cv=tainted) :
                remake(base; decl_role=:sampled, qual=:parameter)
            retainted = drawn
        elseif user_slice
            # A later slice statement of the same declaration taints it the same
            # way: one Stan variable cannot be split between `parameters` and
            # `generated quantities`.
            retainted = _taint_slice_declaration!(k, rhs; info)
        end
    elseif user_slice && _is_flat_decl(base)
        # Slices after `tau::vector[n] ~ flat(; lower=…)`: the declaration states
        # the support (Stan's own style) and the slices supply the densities.
        retainted = _taint_slice_declaration!(k, rhs; info)
    else
        q = qual(base)
        q == :data || error(_indexed_sampling_base_error(k, lhs_raw, base, user_slice))
        if cv(rhs)
            info[k] = remake(base; cv=true)
            retainted = true
        end
    end
    # The trajectory of observed data (`_observed_scan_shadow`) is a predictive
    # draw from the observations' own families; it records no slice support.
    if qual(info[k]) != :data && _obs_shadow_of(info[k]) === nothing &&
            (user_slice || _scan_loop(info[k]) !== nothing)
        rhs = _record_slice_support!(k, lhs, rhs; info, loop=user_slice ? nothing : _scan_loop(info[k]))
    elseif user_slice
        _record_slice_observation!(k, lhs, rhs; info)
    end
    # Re-derive the LHS against the base we may have just tainted.  `lhs` was
    # snapshotted at the top of this function, BEFORE the cv decision, and
    # `distribution_blocks` routes a sampling statement by reading `cv` off the
    # EMITTED LHS expression rather than off `info` — so a stale LHS leaves a
    # held-out per-cell observation `y[i] ~ normal(t[i], s)` sitting in the model
    # block while `t` has already moved to `generated quantities`, which stanc
    # rejects as out of scope.  The bare-Symbol path never hits this because it
    # ends with `remake(x, info[name], rhs)`, re-reading `info` after the taint;
    # an indexed LHS is a compound expression and has to be re-forwarded to pick
    # the base up again.  Guarded on an actual taint so every untainted emission
    # is byte-identical to before.
    retainted && (lhs = forward!(lhs_raw; info))
    # A base that is a called submodel's keyword bound to a caller's group (a
    # plate inside the submodel over `ys = rows`) is a RaggedVector
    # construction, and its element read is rebuilt from the construction's
    # parts, which do not carry the taint just put on the construction. The
    # statement is held out all the same (snag `transpile-a-nest-9789d814`).
    retainted && !cv(lhs) && (lhs = remake(lhs; cv=true))
    validate_sampling_rhs(lhs, rhs; info)
    remake(x, lhs, rhs)
end
forward!(x::SamplingExpr{<:CanonicalExprV{:getindex}}; info) = begin
    user_slice = !_in_compiler_loop(info)
    name = user_slice ? _base_lhs_symbol(x.args[1]) : nothing
    _is_from_submodel(name, info) && _bound_already(name, "[…] ~ ")
    _forward_indexed_sampling!(x; info, user_slice)
end
# Resolve the intentional intersection with the generic
# `SamplingExpr{<:Any,<:StanExpr}` floor. Plate promotion forwards the RHS first,
# then hands the indexed LHS to this same classifier.
forward!(x::SamplingExpr{<:CanonicalExprV{:getindex},<:StanExpr}; info) =
    _forward_indexed_sampling!(x; info)

# ── Slice statements: per-coordinate prior families on one vector ────────────
# Decision `2026-10-16T14-13-42-706-0c3ako4` (snag `heterogeneous-pe-7668c283`):
#
#     tau::vector[3]                      # or: tau::vector[3] ~ flat(; lower=0.)
#     tau[1:2] ~ exponential(rate)
#     tau[3] ~ normal(0., 1.; lower=0.)
#
# emits ONE declaration that carries every coordinate's support, plus one native
# statement per slice:
#
#     vector<lower=0.0>[3] tau;
#     tau[1:2] ~ exponential(rate);  tau[3] ~ normal(0.0, 1.0);
#
# Each author-written slice brings its own support — the family's implied
# bounds (`autokwargs`) plus any explicit `lower=`/`upper=` — intersected with
# what a `flat(; …)` declaration states. The slice is RECORDED on the
# declaration (`slice_supports`); once the whole body is traced,
# `_finalize_slice_supports!` folds the records into the declaration: a scalar
# bound when every coordinate agrees, else a per-coordinate bound vector with
# ±infinity for unbounded coordinates (Stan's identity transform). Before this
# the indexed path never read the support: `tau[1] ~ exponential(1.5)` emitted
# an UNBOUNDED `vector[2] tau` whose sampler explored negative values, while the
# prior-only program of the same body drew from the bounded family. The
# typed-LHS path had the same bug once (its fold in `forward!(::SamplingExpr{
# <:DeclExpr})` above); `vcat(…)` and `@scan` lower to these same records.
_is_flat_decl(x::StanExpr) = get(type(x).info, :flat_decl, false)
_scan_loop(x::StanExpr) = get(type(x).info, :scan_loop, nothing)
_slice_records(x::StanExpr) = get(type(x).info, :slice_supports, ())
_slice_observations(x::StanExpr) = get(type(x).info, :slice_observations, ())
_is_flat_rhs(rhs::StanExpr) = _is_flat_rhs(expr(rhs))
_is_flat_rhs(rhs::CanonicalExpr) = head(rhs) === builtin.flat
_is_flat_rhs(_) = false

_indexed_sampling_base_error(k, lhs_raw, base, user_slice) = begin
    q = qual(base)
    user_slice || return string(
        "Indexed sampling of `", k, "[…]` has a ", q,
        "-qualified base that is not a compiler-generated fresh plate declaration.")
    _decl_role(base) === :sampled && q in (:parameter, :quantities) ? string(
        "`", k, "` already has a whole-vector prior, so a slice statement `", k,
        "[…] ~ …` would give its coordinates a second one. To give coordinates ",
        "different priors, declare `", k, "` without one (`", k, "::vector[n]`, or ",
        "`", k, "::vector[n] ~ flat(; lower=…)` to state its support) and write a ",
        "slice statement per block, or use `", k, " ~ vcat(prior₁, prior₂, …)`.") : string(
        "Slice statement `", k, "[…] ~ …` needs `", k, "` to be data or a declared ",
        "parameter (`", k, "::vector[n]`), but `", k, "` is a ", q,
        "-qualified value computed in the model; a computed value cannot be sampled.")
end

# A later slice can make the whole declaration predictive-only (a cv-tainted or
# draw-reading prior), exactly as the first one does in `_forward_indexed_sampling!`.
_taint_slice_declaration!(k, rhs; info) = begin
    base = info[k]
    tainted = cv(rhs)
    (tainted || _reads_draw(rhs)) || return false
    qual(base) === :quantities && (cv(base) || !tainted) && return false
    info[k] = remake(base; qual=:quantities, cv=cv(base) || tainted)
    true
end

_slice_bounds(cons) = (; lower=get(cons, :lower, nothing), upper=get(cons, :upper, nothing))
# A bound that is a literal real number, else `nothing`. `Bool` is not a bound.
_bound_number(x::Real) = x isa Bool ? nothing : x
_bound_number(x::StanExpr) = _bound_number(expr(x))
_bound_number(_) = nothing
# `nothing` is "unbounded"; an infinite numeric bound means the same to Stan.
_unbounded_as_nothing(key, x) = (n = _bound_number(x);
    n !== nothing && isinf(n) && (key === :lower ? n < 0 : n > 0) ? nothing : x)
_same_bound(a, b) = begin
    (a === nothing || b === nothing) && return a === b
    n, m = _bound_number(a), _bound_number(b)
    n !== nothing && m !== nothing && return n == m
    isequal(_bound_value(a), _bound_value(b))
end
_bound_ndim(x::StanExpr) = stan_ndim(x)
_bound_ndim(_) = 0
# The support of a coordinate both a `flat(; …)` declaration and a slice
# statement constrain is the intersection of the two.
_intersect_bound(key, a, b; info) = begin
    a === nothing && return b
    b === nothing && return a
    _same_bound(a, b) && return a
    n, m = _bound_number(a), _bound_number(b)
    n !== nothing && m !== nothing && return key === :lower ? max(n, m) : min(n, m)
    (_bound_ndim(a) == 0 && _bound_ndim(b) == 0) || error(
        "The `", key, "=` bound a slice statement brings cannot be intersected with ",
        "the declaration's `", key, "=`, because one of them is vector-valued. ",
        "State the support in one place: on the declaration (`flat(; ", key,
        "=…)`) or on the slice statements.")
    forward!(canonical(Expr(:call, key === :lower ? :fmax : :fmin, a, b)); info)
end

# Concrete integer value of an index expression. `values=false` accepts only
# literals (safe to bake into emitted Stan); `values=true` also reads bound data
# values (enough for a trace-time check, but stale after re-binding data).
_slice_int(x::Integer; values) = x isa Bool ? nothing : Int(x)
_slice_int(x::StanExpr; values) = begin
    e = expr(x)
    e isa Integer && return _slice_int(e; values)
    if e isa CanonicalExpr && length(e.args) == 2
        op = head(e)
        op in (+, -, *, ÷) || return nothing
        a = _slice_int(e.args[1]; values)
        b = _slice_int(e.args[2]; values)
        return a === nothing || b === nothing ? nothing : op(a, b)
    end
    (values && e isa Symbol && hasvalue(x)) || return nothing
    v = getvalue(x)
    v isa Integer && !(v isa Bool) ? Int(v) : nothing
end
_slice_int(::Any; values) = nothing
_is_range_index(x::StanExpr) = (e = expr(x); e isa CanonicalExpr && head(e) isa Colon && length(e.args) == 2)
_is_range_index(_) = false
# The coordinates one slice index selects, or `nothing` when they are not known.
_slice_coords(idx; values) = begin
    if _is_range_index(idx)
        lo = _slice_int(expr(idx).args[1]; values)
        hi = _slice_int(expr(idx).args[2]; values)
        return lo === nothing || hi === nothing ? nothing : collect(lo:hi)
    end
    n = _slice_int(idx; values)
    n === nothing || return [n]
    (values && idx isa StanExpr && hasvalue(idx)) || return nothing
    v = getvalue(idx)
    v isa AbstractVector{<:Integer} ? Int.(collect(v)) : nothing
end
_loop_coords(loop; values) = begin
    lo = _slice_int(loop.lo; values)
    hi = _slice_int(loop.hi; values)
    lo === nothing || hi === nothing ? nothing : collect(lo:hi)
end

# Record a slice statement's support on its declaration and return the RHS the
# statement keeps. `loop` is a `@scan` recurrence's coverage (`(; idx, lo, hi)`):
# its one statement samples the coordinates `lo:hi`.
_record_slice_support!(k, lhs, rhs; info, loop=nothing) = begin
    base = info[k]
    T = type(base)
    rhs_c = expr(rhs)
    rhs_c isa CanonicalExpr || return rhs
    spelling = _stan_snippet(lhs)
    idxs = expr(lhs).args[2:end]
    implied = autokwargs(rhs_c)
    own = _fold_constraints(k, merge(implied, rhs_c.kwargs); implied=keys(implied))
    affine = filter(in(AFFINE_KEYS), keys(own))
    isempty(affine) || error(
        "Slice statement `", spelling, " ~ …` passes `", join(affine, "=`, `"), "=`. ",
        "An affine transform belongs to the whole declaration of `", k, "`, not to a ",
        "slice; declare it there.")
    default = get(T.info, :slice_default, nothing)
    default === nothing && (default = _slice_bounds(constraints(T)))
    eff = (;
        lower=_unbounded_as_nothing(:lower,
            _intersect_bound(:lower, default.lower, get(own, :lower, nothing); info)),
        upper=_unbounded_as_nothing(:upper,
            _intersect_bound(:upper, default.upper, get(own, :upper, nothing); info)),
    )
    if !(center_type(T) === types.vector && stan_ndim(T) == 1 && length(idxs) == 1)
        # Per-coordinate support is declared on a vector. Elsewhere a slice is
        # fine as long as it keeps the declaration's support.
        for key in BOUND_KEYS
            _same_bound(getproperty(eff, key), getproperty(default, key)) || error(
                "Slice statement `", spelling, " ~ …` gives coordinates of `", k,
                "` their own `", key, "=` support, which Stan can only declare per ",
                "coordinate on a vector indexed by one integer, range or integer array; `",
                k, "` is a `", sigtype(T), "`. State the support on the declaration ",
                "(`", k, "::", sigtype(T), "[…] ~ flat(; ", key, "=…)`) so every slice shares it.")
        end
        return rhs
    end
    idx = only(idxs)
    if loop === nothing
        qual(idx) == :data || error(
            "Slice statement `", spelling, " ~ …`: the index must be data (a literal, ",
            "a range or a data integer array), so that every coordinate's support is ",
            "known when `", k, "` is declared.")
    end
    coords = loop === nothing ? _slice_coords(idx; values=true) : _loop_coords(loop; values=true)
    literal = loop === nothing ? _slice_coords(idx; values=false) : _loop_coords(loop; values=false)
    records = _slice_records(base)
    if coords !== nothing
        for r in records
            r.coords === nothing && continue
            shared = intersect(coords, r.coords)
            isempty(shared) && continue
            error(
                "Coordinate", length(shared) == 1 ? " " : "s ", join(map(i -> "`$k[$i]`", shared), ", "),
                length(shared) == 1 ? " is" : " are", " sampled twice: by `", r.spelling,
                " ~ …` and by `", spelling, " ~ …`. Give each coordinate exactly one prior.")
        end
    end
    record = (; idx, loop, lower=eff.lower, upper=eff.upper, coords, literal, spelling)
    info[k] = remake(base; slice_default=default, slice_supports=(records..., record))
    # The model block never prints a sampling call's kwargs, but a generated-
    # quantities re-draw honours them (`redraw_rng_expr`). Where the declaration
    # narrows the statement's own support, carry the narrowed bound onto the
    # statement so a prior-only or held-out re-draw stays inside it.
    extra = Pair{Symbol,Any}[]
    for key in BOUND_KEYS
        b = getproperty(eff, key)
        (b === nothing || _same_bound(b, get(own, key, nothing))) && continue
        push!(extra, key => b)
    end
    isempty(extra) && return rhs
    StanExpr(remake(rhs_c, rhs_c.args...; merge(rhs_c.kwargs, (; extra...))...), type(rhs))
end

# An observation written as slices of a data vector (`y[1:2] ~ …`, or the
# lowering of `y ~ vcat(…)`): remember each slice, so generated quantities can
# give `y` a per-coordinate `y_likelihood` when the slices cover every
# coordinate (`_slice_obs_pointwise`, passes.jl).
_record_slice_observation!(k, lhs, rhs; info) = begin
    base = info[k]
    (center_type(base) <: types.any_vector && stan_ndim(base) == 1) || return nothing
    idxs = expr(lhs).args[2:end]
    length(idxs) == 1 || return nothing
    record = (; coords=_slice_coords(only(idxs); values=true), lhs, rhs)
    info[k] = remake(base; slice_observations=(_slice_observations(base)..., record))
    nothing
end

# After the whole body is traced: fold every declaration's slice records into its
# Stan bounds. Returns the traced body, extended by any `transformed data`
# statements that build a per-coordinate bound vector.
_finalize_slice_supports!(traced; info) = begin
    extra = Any[]
    for k in collect(keys(info))
        v = info[k]
        v isa StanExpr || continue
        records = _slice_records(v)
        isempty(records) && continue
        cons = Pair{Symbol,Any}[]
        for key in BOUND_KEYS
            b = _slice_declared_bound(k, v, records, key, extra; info)
            (b === :unchanged || b === nothing) || push!(cons, key => b)
        end
        isempty(cons) || (info[k] = remake(info[k]; cons...))
    end
    isempty(extra) && return traced
    traced isa BlockExpr ? remake(traced, traced.args..., extra...) :
        CanonicalExpr(:block, traced, extra...)
end

_slice_declared_bound(k, v, records, key, extra; info) = begin
    T = type(v)
    default = getproperty(T.info.slice_default, key)
    bounds = Any[getproperty(r, key) for r in records]
    all(b -> _same_bound(b, default), bounds) && return :unchanged
    (center_type(T) === types.vector && stan_ndim(T) == 1) || error(
        "The slice statements of `", k, "` give its coordinates different `", key,
        "=` support, which Stan can only declare per coordinate on a `vector`; `", k,
        "` is a `", sigtype(T), "`. Declare the support on the declaration ",
        "(`", k, "::", sigtype(T), "[…] ~ flat(; ", key, "=…)`) so every slice shares it.")
    N = _slice_int(stan_size(T)[1]; values=false)
    covered = get(T.info, :slice_tiled, false)
    coords = if all(r -> r.literal !== nothing, records)
        literals = Any[]
        for record in records
            append!(literals, record.literal)
        end
        sort!(unique!(literals))
    else
        nothing
    end
    if !covered && N !== nothing && coords !== nothing
        covered = coords == collect(1:N)
    end
    # Tiles of literal length (`tau::vector[n] ~ vcat(…)` with scalar blocks)
    # fix the length even when the declaration spells it as data, so the bound
    # is still a literal vector (snag `vcat-per-coordin-201e2b14`).
    if covered && N === nothing && coords !== nothing && coords == collect(1:length(coords))
        N = length(coords)
    end
    covered && all(b -> _same_bound(b, bounds[1]), bounds) && _bound_ndim(bounds[1]) == 0 &&
        all(r -> _slice_bound_uniform(r, key), records) && return bounds[1]
    literal = _slice_literal_bound(key, N, default, records)
    literal === missing || return _slice_bound_vector(key, literal; info)
    _slice_bound_carrier!(k, key, T, default, records, extra; info, covered)
end

# A bound that holds for every coordinate its slice covers. A `@scan`
# recurrence's bound that reads the loop index (`x[t] ~ normal(…; lower=L[t])`)
# varies along it, so it is per coordinate even when it is the only record.
_slice_bound_uniform(r, key) =
    r.loop === nothing || !_plate_depends_on(getproperty(r, key), (r.loop.idx,))

# Per-coordinate bounds as a Julia vector (`nothing` = unbounded) when the length,
# every index and every bound are literals; `missing` otherwise.
_slice_bound_entries(key, b, n) = begin
    b === nothing && return fill(nothing, n)
    x = _bound_number(b)
    x !== nothing && return fill(_unbounded_as_nothing(key, x), n)
    e = b isa StanExpr ? expr(b) : b
    (e isa VectExpr && length(e.args) == n) || return missing
    xs = Any[_bound_number(a) for a in e.args]
    any(isnothing, xs) && return missing
    Any[_unbounded_as_nothing(key, a) for a in xs]
end
_slice_literal_bound(key, N, default, records) = begin
    N === nothing && return missing
    d = default === nothing ? nothing : _bound_number(default)
    default !== nothing && d === nothing && return missing
    c = Any[_unbounded_as_nothing(key, d) for _ in 1:N]
    for r in records
        r.literal === nothing && return missing
        vals = _slice_bound_entries(key, getproperty(r, key), length(r.literal))
        vals === missing && return missing
        for (j, x) in zip(r.literal, vals)
            1 <= j <= N || return missing
            c[j] = x
        end
    end
    c
end
_infinity_expr(key) = key === :lower ? :(negative_infinity()) : :(positive_infinity())
_slice_bound_vector(key, c; info) = begin
    all(x -> isequal(x, c[1]), c) && return c[1]
    forward!(canonical(Expr(:vect, Any[x === nothing ? _infinity_expr(key) : x for x in c]...)); info)
end

# The general case: build the per-coordinate bound in `transformed data`, from
# the declaration's default and one fill per slice, and bound the declaration by
# that carrier (the same shape plate constraint hoisting uses).
_slice_bound_carrier!(k, key, T, default, records, extra; info, covered=false) = begin
    _check_slice_bounds_data(k, key, default, records)
    carrier = _slice_carrier_name(k, key; info)
    stmts = Any[:($carrier :: vector[$(stan_size(T)[1])])]
    append!(stmts, _slice_bound_fills(key, stan_size(T)[1], default, records,
        Symbol(carrier, :_i), i -> :($carrier[$i]); covered))
    for s in stmts
        push!(extra, forward!(canonical(s); info))
    end
    info[carrier]
end
_check_slice_bounds_data(k, key, default, records) = begin
    data_ok(b) = b === nothing || _bound_number(b) !== nothing || qual(b) == :data
    for b in (default, (getproperty(r, key) for r in records)...)
        data_ok(b) || error(
            "The slice statements of `", k, "` give its coordinates different `", key,
            "=` support, and one of those bounds depends on a parameter. A ",
            "per-coordinate bound must be data (Stan builds it before the parameters).")
    end
end
_slice_carrier_name(k, key; info) = begin
    carrier = Symbol(k, :__, key)
    while carrier in keys(info)
        carrier = Symbol(carrier, :_)
    end
    carrier
end
# The statements filling a per-coordinate bound of length `N`: the declaration's
# `default` where no slice covers a coordinate, then one fill per slice. `at(i)`
# is the carrier element holding coordinate `i` (`carrier[i]` at model scope),
# `j` a fresh loop variable.
_slice_bound_fills(key, N, default, records, j, at; covered) = begin
    value(b) = b === nothing ? _infinity_expr(key) : b
    stmts = Any[]
    # Coordinates no slice covers keep the declaration's own support.
    covered || push!(stmts, :(for $j in 1:$N
        $(at(j)) = $(_bound_ndim(default) == 1 ? :($default[$j]) : value(default))
    end))
    for r in records
        b = value(getproperty(r, key))
        vector_bound = _bound_ndim(b) == 1
        if r.loop !== nothing
            t = r.loop.idx
            push!(stmts, Expr(:for, Expr(:(=), t, Expr(:call, :(:), r.loop.lo, r.loop.hi)),
                Expr(:block, :($(at(t)) = $b))))
        elseif _is_range_index(r.idx)
            lo, hi = expr(r.idx).args
            push!(stmts, :(for $j in $lo:$hi
                $(at(j)) = $(vector_bound ? :($b[$j - $lo + 1]) : b)
            end))
        elseif stan_ndim(r.idx) == 0
            push!(stmts, :($(at(r.idx)) = $b))
        else
            push!(stmts, :(for $j in 1:dims($(r.idx))[1]
                $(at(:($(r.idx)[$j]))) = $(vector_bound ? :($b[$j]) : b)
            end))
        end
    end
    stmts
end

# `tau ~ vcat(prior₁, prior₂, …)` — one vector, one prior family per block of
# coordinates, laid end to end. A block's length comes from its own shape: a
# scalar family covers one coordinate, a vector argument or `n=` a longer block
# (`exponential(rate)` covers `length(rate)`). It lowers to the slice
# statements above — a bare declaration of the summed length (or the typed
# LHS's own) plus `tau[lo:hi] ~ prior_k` per block — so the support fold, the
# double-sampling check and the re-draws are the slices' own. A draw is the
# `vcat` of the block draws, hence the name. On a data LHS the blocks are slice
# observations of it. One statement names the whole vector, so
# `Base.merge(base, :(tau ~ vcat(…)))` replaces a prior in one step.
forward!(x::SamplingExpr{Symbol,<:CanonicalExprV{:vcat}}; info) =
    _forward_vcat!(x.args[1], nothing, x.args[2]; info)
forward!(x::SamplingExpr{<:DeclExpr,<:CanonicalExprV{:vcat}}; info) = begin
    decl = x.args[1]
    decl.args[1] isa Symbol || error("`… ~ vcat(…)`: a typed LHS must name a Symbol, got `$(decl.args[1])`.")
    _forward_vcat!(decl.args[1], decl.args[2], x.args[2]; info)
end
# An indexed left-hand side — an element or slice (`tau[:, 1] ~ vcat(…)`), or a
# plate positional's cell, which the emit trace spells as its accessor
# (`Y[:, i] ~ vcat(…)` for `yi ~ vcat(…)` in `plate(EachCol(Y)) do yi`).
forward!(x::SamplingExpr{<:CanonicalExprV{:getindex},<:CanonicalExprV{:vcat}}; info) = error(
    "`", _stan_snippet(forward!(x.args[1]; info)), " ~ vcat(…)`: `vcat(…)` gives the ",
    "coordinates of a whole vector their prior families, so its left-hand side must ",
    "be a name: a new parameter (`tau ~ vcat(…)`, also in a plate or loop cell) or a ",
    "data vector (`y ~ vcat(…)`). Observing an element or a slice with it, or a ",
    "plate positional's cell (`yi ~ vcat(…)`), is not supported yet; write a slice ",
    "statement per block (`yi[1] ~ …`).")
_vcat_add(a::Integer, b::Integer) = a + b
_vcat_add(a, b) = :($a + $b)
_vcat_add(a, b::Integer) = b == 0 ? a : b < 0 ? :($a - $(-b)) : :($a + $b)
_forward_vcat!(name::Symbol, type_expr, rhs; info) = begin
    # In a plate or annotated-loop cell, discovery traces this lowering on a
    # fresh cell declaration, whose slice records the loop core folds onto the
    # storage it declares for every cell (`_plate_fold_inner_slices`). The emit
    # trace then finds `name` promoted to that storage: only the block
    # statements remain, sampling the cell's coordinates of it.
    promoted = _plate_promoted_lhs(name; info) !== nothing
    isempty(rhs.kwargs) || error(
        "`", name, " ~ vcat(…)` takes no keyword arguments; put each block's bounds on ",
        "the block itself (`vcat(normal(0., 1.; lower=0.), …)`).")
    blocks = collect(rhs.args)
    isempty(blocks) && error("`", name, " ~ vcat()` needs at least one block.")
    observed = !promoted && name in keys(info) && qual(info[name]) == :data
    !promoted && name in keys(info) && !observed && error(
        "`", name, " ~ vcat(…)`: `", name, "` is already bound to a ", qual(info[name]),
        "-qualified value; `vcat(…)` declares a new parameter or observes data.")
    lens = Any[]
    vector_block = Bool[]
    for (i, b) in enumerate(blocks)
        _is_canonical_expr(b) || error(
            "Block ", i, " of `", name, " ~ vcat(…)` must be a distribution call, got `", b, "`.")
        head(b) isa Val{:vcat} && error(
            "Block ", i, " of `", name, " ~ vcat(…)` is itself a `vcat(…)`; list its blocks directly.")
        fwd = forward!(b; info)::StanExpr
        bt = _broadcast_fresh_sample_type(autotype(fwd), fwd)
        sz = stan_size(bt)
        length(sz) <= 1 || error(
            "Block ", i, " of `", name, " ~ vcat(…)` has a ", length(sz), "-dimensional ",
            "support; a block must be scalar- or vector-valued.")
        push!(lens, isempty(sz) ? 1 : _vcat_size(sz[1]))
        push!(vector_block, !isempty(sz))
    end
    total = foldl(_vcat_add, lens)
    size_expr = total
    if type_expr !== nothing
        ct, sizes... = _is_getindex_expr(type_expr) ? type_expr.args : (type_expr,)
        (ct === :vector && length(sizes) == 1) || error(
            "`", name, "::", pretty_type_expr(type_expr), " ~ vcat(…)`: `vcat(…)` builds a ",
            "`vector[n]`; declare `", name, "::vector[n]`.")
        size_expr = only(sizes)
        declared = _slice_int(forward!(canonical(size_expr); info); values=true)
        summed = _slice_int(forward!(canonical(total); info); values=true)
        (declared === nothing || summed === nothing || declared == summed) || error(
            "`", name, "::vector[", declared, "] ~ vcat(…)`: the blocks cover ", summed,
            " coordinates, not ", declared, ".")
    elseif observed
        n = stan_ndim(info[name]) == 1 ? _slice_int(stan_size(info[name])[1]; values=true) : nothing
        summed = _slice_int(forward!(canonical(total); info); values=true)
        (n === nothing || summed === nothing || n == summed) || error(
            "`", name, " ~ vcat(…)`: the blocks cover ", summed, " coordinates, but `", name,
            "` has ", n, ".")
    end
    stmts = Any[]
    lo = 1
    for (i, b) in enumerate(blocks)
        hi = foldl(_vcat_add, lens[1:i])
        idx = vector_block[i] ? Expr(:call, :(:), lo, hi) : lo
        push!(stmts, Expr(:call, :~, Expr(:ref, name, idx), b))
        lo = _vcat_add(hi, 1)
    end
    observed || promoted || pushfirst!(stmts, :($name :: vector[$size_expr]))
    traced = forward!(canonical(Expr(:block, stmts...)); info)
    if !observed && !promoted
        _is_fresh_decl(info[name]) || error(
            "`", name, " ~ vcat(…)` must be written in a model or sub-model body.")
        # The blocks tile `1:n` by construction, so a support they share is
        # every coordinate's (`_slice_declared_bound`).
        info[name] = remake(info[name]; slice_tiled=true)
    end
    traced
end
_vcat_size(x::StanExpr) = (n = _slice_int(x; values=false); n === nothing ? x : n)
_vcat_size(x) = x

# Whether a cell statement observes a values-free do-block parameter `a`: whole
# (`a ~ …`), element by element in an observed `@scan` (`a[1] ~ …`, `a[t] ~ …`),
# or by passing it to a called submodel's keyword (`node ~ f(; obs = a)`), whose
# own scan or `~` observes it there.
_observes_cv_param(s, a::Symbol) = begin
    _is_scan_macrocall(s) && return _scan_observes_elements(s, a)
    _is_tilde_stmt(s) || return false
    lhs = _untyped_lhs(s.args[2])
    lhs === a && return true
    rhs = s.args[3]
    Meta.isexpr(rhs, :call) || return false
    any(rhs.args[2:end]) do arg
        Meta.isexpr(arg, :kw, 2) && return arg.args[2] === a
        Meta.isexpr(arg, :parameters) || return false
        any(p -> p === a || (Meta.isexpr(p, :kw, 2) && p.args[2] === a), arg.args)
    end
end
_scan_observes_elements(x, a::Symbol) = x isa Expr && (
    (_is_tilde_stmt(x) && (lhs = _untyped_lhs(x.args[2]);
        Meta.isexpr(lhs, :ref) && lhs.args[1] === a)) ||
    any(e -> _scan_observes_elements(e, a), x.args))
# A positional bound to a values-free `maybecv(:y)` (snag
# `held-out-observa-58a2eb13`) has nothing to slice. Its do-block parameter is
# the cell's observation of `y`: drop the pair from the slices, so the cell's
# `y ~ …` traces as a fresh cell sample, a declared observation whose storage
# the loop core taints cv and whose draw it aliases as `y_gen`. An observed
# `@scan` over the parameter then simulates it as the cell's carried array, and
# a called submodel's keyword bound to it simulates the callee's own array
# (`_forward_call_kwargs`; snag `values-free-fore-ae8fef99`). Returns the
# remaining params/iterables, the body, and each param's `_CVCell`.
_plate_cv_positionals(rv, params, iterables, body_raw, outer; info) = begin
    cv_params = Dict{Symbol,_CVCell}()
    (isempty(iterables) || length(params) != length(iterables)) && return params, iterables, body_raw, cv_params
    keep = Int[]
    for (k, (a, it)) in enumerate(zip(params, iterables))
        if it isa Symbol && !(it in keys(info)) && it in _cv_observations(info)
            observed = any(s -> _observes_cv_param(s, a), body_raw.args)
            observed || error(
                "plate: positional `", it, "` is bound to `maybecv(:", it, ")`, which has no ",
                "values, so the cell must observe its do-block parameter `", a, "`: whole ",
                "(`", a, " ~ …`), element by element in an observed `@scan` (`", a, "[1] ~ …`, `",
                a, "[t] ~ …`), or through a called submodel's keyword (`node ~ f(; obs = ", a, ")`).")
            cv_params[a] = (; marked=it, param=a, plate=rv, via=:plate)
        else
            push!(keep, k)
        end
    end
    isempty(cv_params) && return params, iterables, body_raw, cv_params
    # A parameter shadowing a model-scope name would sample that name; rename
    # it first, as the shadowing do-parameters below are.
    rename = Dict{Symbol,Symbol}()
    for a in collect(keys(cv_params))
        a in keys(info) || continue
        fresh = Symbol(a, "__cell")
        k = 1
        while fresh in keys(info) || fresh in params
            k += 1; fresh = Symbol(a, "__cell_", k)
        end
        rename[a] = fresh
        cv_params[fresh] = pop!(cv_params, a)
    end
    isempty(rename) || (body_raw = _subst_syms(body_raw, rename))
    params, iterables = params[keep], iterables[keep]
    if isempty(iterables)
        outer === nothing && error(
            "plate: `", rv, "` has no positional left to count its cells once its values-free ",
            "`maybecv` positionals are dropped; pass `outer=N`.")
        # The do-form without positionals binds one cell index per outer axis.
        naxes = outer isa CanonicalExprV{:tuple} ? length(outer.args) : 1
        params = Symbol[Symbol(:cv_plate_i, k, "__unused") for k in 1:naxes]
    end
    params, iterables, body_raw, cv_params
end
# --- Public `plate` do-block emitter (Feature 2, surface decision n35u3c) -----
# Lowers `rv ~ plate(iter1, …; outer=(dims...)) do a1, …; body…; cell_output; end`
# into the plate PRODUCER CONTRACT that the `~`-aware routing (landed on
# slic-model-slice-b3a85769) consumes: outer `DeclExpr`s + a compiler-injected
# certified `ForExpr` with indexed fresh samples, indexed observations, and an
# indexed return fill — injected via the trace's pending buffer (so they bypass
# `_reject_model_control_flow`, same as `_forward_ragged_constrained!`).
#
# Semantics (n35u3c): positional iterables are PER-CELL slices bound to the
# do-block params (`a_k` ⇒ `iter_k[i1,…]`); lexical captures stay SHARED; each
# fresh `~`/`=` LHS in the body is promoted to an outer collection indexed by
# every loop axis; the trailing expression is each cell's output, filled into
# `rv`. An integer `outer=N` is the 1-D shorthand; tuples emit nested loops.
# Current cell-shape scope: scalar, fixed `vector[K]`, or heterogeneous
# one-dimensional `vector[K[i]]` values; no vararg params; a body ending in a
# `~`/`=` statement or `nothing` collects no result.
# The right-hand side of a pure alias: a name, or plain indexing of a name by
# names and integer literals (`c`, `cs[i]`). It computes nothing.
_plate_alias_rhs(x::Symbol) = true
_plate_alias_rhs(x) = x isa Expr && x.head === :ref && x.args[1] isa Symbol &&
    all(a -> a isa Symbol || a isa Integer, x.args[2:end])
# The (name, type annotation) a `~`/`=` statement binds when its LHS is a bare or
# typed Symbol, else `nothing`. Fresh binding discovery itself is trace-based
# (`_plate_discover` below).
_plate_fresh_info(s) = begin
    lhs = _plate_is_bare_decl(s) ? s : _stmt_lhs(s)
    lhs isa Symbol && return (lhs, nothing)
    (lhs isa Expr && lhs.head === :(::) && lhs.args[1] isa Symbol) && return (lhs.args[1], lhs.args[2])
    nothing
end
# A cell's bare declaration `tau::vector[K]` — an unfilled cell parameter, or the
# declaration slice statements `tau[1] ~ …` sample (`tau ~ vcat(…)` lowers to
# both). Discovery types it; the loop core then declares its promoted storage,
# so the emit trace drops the statement rather than re-declaring the name.
_plate_is_bare_decl(s) = s isa Expr && s.head === :(::) && length(s.args) == 2 && s.args[1] isa Symbol
# `local x ~ …`, `local x::T = …`, `local x::T`: a plate-cell or annotated-loop
# binding that shadows an outer `x` for the whole body, as `local` does in a
# Julia closure (snag `reflect-a-fixed-d777e837`, user decision `02bhgp2`).
# Without it, a body binding of a name bound outside is refused (a model never
# rebinds a name): an unmarked `y ~ …` is far more often a forgotten `y[i]`.
# Returns the statements with the wrapper removed and the names declared `local`.
_unwrap_cell_locals(stmts, label) = begin
    names = Symbol[]
    out = Any[]
    for s in stmts
        doc = _is_doc_macrocall(s) && Meta.isexpr(s.args[end], :local)
        l = doc ? s.args[end] : s
        if !Meta.isexpr(l, :local)
            push!(out, s); continue
        end
        fi = length(l.args) == 1 ? _plate_fresh_info(l.args[1]) : nothing
        fi === nothing && error(
            label, ": `local` declares one binding of a name (`local x ~ …`, `local x = …`, ",
            "`local x::T ~ …`, `local x::T = …` or `local x::T`), got `", l, "`.")
        fi[1] in names && error(label, ": `", fi[1], "` is declared `local` twice.")
        push!(names, fi[1])
        push!(out, doc ? Expr(:macrocall, s.args[1:end-1]..., l.args[1]) : l.args[1])
    end
    out, names
end
# Does a raw statement read `f`? (A keyword argument's name is not a read.)
_raw_reads(x, f) = false
_raw_reads(x::Symbol, f) = x === f
_raw_reads(x::Expr, f) = x.head === :kw ? _raw_reads(x.args[2], f) : any(a -> _raw_reads(a, f), x.args)
# What a binding statement reads besides the name it binds: its RHS and its type.
_raw_binding_reads(s::Expr, f) = begin
    lhs, rest = s.head === :(::) ? (nothing, s.args[2]) : (_stmt_lhs(s), _stmt_rhs(s))
    (lhs isa Expr && lhs.head === :(::) && _raw_reads(lhs.args[2], f)) || _raw_reads(rest, f)
end
_raw_binding_reads(_, f) = false
# A `local` binding shadows the outer name for the WHOLE body, so a read of it
# before (or inside) its own binding statement cannot see the outer value.
_reject_reads_before_local(stmts, shadow, label, outer) = for f in shadow
    i = findfirst(s -> (fi = _plate_fresh_info(s); fi !== nothing && fi[1] === f), stmts)
    i === nothing && continue
    early = any(s -> _raw_reads(s, f), stmts[1:i-1]) || _raw_binding_reads(stmts[i], f)
    early && error(
        label, ": `", f, "` is read before (or by) the `local ", f, "` statement that binds it. ",
        "That binding shadows the ", outer, " `", f, "` in the whole ", label in ("@scan", "@plate") ? "loop body" : "cell",
        ", so the read cannot see the outer value. Bind the outer value to another name outside, ",
        "or move the read after the `local` statement.")
end
# What a name bound outside a cell is, for messages.
_outer_binding_kind(f; info) = begin
    v = info[f]
    q = v isa StanExpr ? qual(v) : nothing
    q === :data ? (info isa SubModel ? "data input or caller keyword" : "data input") :
    q === :parameter ? "model-scope parameter" : "model-scope value"
end
# A cell / loop-body binding of a name bound outside that is not declared `local`.
_reject_unmarked_shadow(label, f, s; info) = error(
    label, ": the ", label in ("@scan", "@plate") ? "loop body" : "cell", " binds `", f,
    "`, which is already bound outside it (a ", _outer_binding_kind(f; info), "), and a model never ",
    "rebinds a name. To observe the outer `", f, "` per cell, index it (`", f, "[…] ~ …`) or pass it ",
    "as a positional; for a separate per-cell `", f, "` that shadows the outer one, declare it ",
    "`local` (`local ", s, "`); or give the binding another name.")
# `local` anywhere else (model scope, a `@deffun` body) has no enclosing scope to shadow.
forward!(x::CanonicalExprV{:local}; info) = error(
    "`local` declares a binding local to a `plate(…) do` cell or an annotated `@plate for` / ",
    "`@scan` loop body, shadowing an outer name there; it is not valid at model scope or in a ",
    "function body. Drop the `local`.")
# A raw `lhs ~ vcat(…)` statement.
_is_raw_vcat_prior(s) = _is_tilde_stmt(s) &&
    Meta.isexpr(s.args[3], :call) && !isempty(s.args[3].args) && s.args[3].args[1] === :vcat
# A `~` or `=` statement, whatever its LHS, or an annotated loop: a plate cell
# ending in one has no value to collect.
_plate_is_statement(s) = _stmt_lhs(s) !== nothing || _annotated_loop(s) !== nothing
# Result-less plate names (global, so a sub-model called twice records two), so
# reading one fails with the reason instead of a bare "Could not find"
# (`forward!(::Symbol)`, tracing.jl), and a second plate under one is refused.
_note_resultless_plate!(info, rv::Symbol) = begin
    context = _trace_context(info)
    context === nothing || push!(context.resultless_plates, _plate_global_name(info, rv))
    nothing
end
_is_resultless_plate(info::Union{StanModel,SubModel}, x::Symbol) = begin
    context = _trace_context(info)
    context !== nothing && _plate_global_name(info, x) in context.resultless_plates
end
_is_resultless_plate(_, ::Symbol) = false
# A submodel with no `return` never binds its call's left-hand side (stanblocks-use
# §3, Form B), so reading `hh` after `hh ~ sub()` found nothing and said only
# "Could not find hh in model, builtin, …", which reads like a scoping or tracing
# failure (todo 12ehr96). Record each such call by its global LHS name, so the
# read names the call, the submodel and the missing `return`.
_has_return(m::SlicModel) = any(s -> Meta.isexpr(s, :return), _block_statements(model(m)))
_submodel_callee_text(rhs::Symbol) = string(rhs)
_submodel_callee_text(rhs::GlobalRef) = string(rhs.name)
_submodel_callee_text(rhs::CanonicalExpr) = _submodel_callee_text(head(rhs))
_submodel_callee_text(_) = nothing
_note_returnless_call!(info::Union{StanModel,SubModel}, lhs::Symbol, rhs, callee::SlicModel) = begin
    _has_return(callee) && return nothing
    context = _trace_context(info)
    context === nothing && return nothing
    stmts = filter(s -> !(s isa LineNumberNode), _block_statements(model(callee)))
    last_stmt = isempty(stmts) ? nothing : last(stmts)
    get!(context.returnless_calls, _plate_global_name(info, lhs)) do
        (; lhs, name=_submodel_callee_text(rhs), called=rhs isa CanonicalExpr,
           bare_last=last_stmt isa Symbol ? last_stmt : nothing)
    end
    nothing
end
_note_returnless_call!(info, lhs, rhs, callee) = nothing
_returnless_call(info::Union{StanModel,SubModel}, x::Symbol) = begin
    context = _trace_context(info)
    context === nothing ? nothing : get(context.returnless_calls, _plate_global_name(info, x), nothing)
end
_returnless_call(_, ::Symbol) = nothing
_returnless_read_error(call) = begin
    sub = call.name === nothing ? "the submodel" : string("`", call.name, "`")
    rhs = call.name === nothing ? "<submodel>" : call.called ? string(call.name, "(…)") : call.name
    bare = call.bare_last === nothing ? "" :
        string(" (its final `", call.bare_last, "` is a bare value, not a return)")
    string(
        "`", call.lhs, "` is the left-hand side of `", call.lhs, " ~ ", rhs, "`, but ", sub,
        " has no `return`", bare, ", so `", call.lhs, "` binds nothing. End ", sub,
        " with `return <value>` to bind `", call.lhs, "`, or read one of its quantities by ",
        "its flattened name (`", call.lhs, "_<name>`).")
end
# Resolve a typed plate-result annotation to a StanType. Bare result LHSs use
# discovery's `ret_type` directly.
_plate_annotation_type(type_expr; info) = begin
    ct, sizes... = _is_getindex_expr(type_expr) ? type_expr.args : (type_expr,)
    ct isa Symbol || error("plate: result type center must be a Symbol, got `$ct`.")
    StanType(gettype(ct), forward!.(sizes; info))
end

# Decision `0909w6i`, option 1 — "the lhs is always right" (FULL CUTOVER): a
# plate result annotation MUST name the COLLECTED type it binds
# (`logits::matrix[K,N]`), so the `~` LHS agrees with the RHS (the plate produces
# the collected result). The per-cell type is DERIVED from it by stripping the
# plate's `outer` axes. The pre-existing per-cell spelling (`logits::vector[K]`,
# where the annotation named one CELL while the bound value is the collected
# `matrix[K,N]`) is now a HARD ERROR — that LHS/RHS disagreement is exactly what
# this rule removes. Drop the annotation (`logits ~ plate(...)`) to have the
# collected type inferred, or spell out the collected type.
#
# Returns the PER-CELL StanType to use for emission (the rest of `_forward_plate!`
# is cell-type-driven). `C` is the cell type discovered from the do-block body.
_plate_resolve_cell_type(type_expr, C, outer_dims, rv; info) = begin
    A = _plate_annotation_type(type_expr; info)
    length(outer_dims) == 1 || error(
        "plate: `", rv, "` has a multi-axis `outer` (", length(outer_dims), " axes), for ",
        "which a typed result annotation has no collected spelling. Drop the annotation ",
        "and let the collected type be inferred (`", rv, " ~ plate(...)`)."
    )
    cn = stan_ndim(C)
    an = stan_ndim(A)
    collected_rank = cn + 1                         # dense 1-D outer adds exactly one axis
    an == collected_rank && return _plate_cell_from_collected(A, C, rv)
    error(
        "plate: `", rv, "` declared `", sigtype(A), "` (rank ", an, "), but a plate result LHS ",
        "must name the COLLECTED type it binds — the do-block cell shape with the `outer` axis ",
        "prepended (rank ", collected_rank, "). ",
        an == cn ?
            string("`", sigtype(A), "` is the PER-CELL type the do-block returns; write ",
                _plate_collected_hint(type_expr, outer_dims), " instead") :
            "the ranks do not match",
        ", or drop the annotation and let the collected type be inferred (`", rv, " ~ plate(...)`)."
    )
end
# Best-effort collected-type spelling for a per-cell → collected migration error,
# built from the RAW annotation the user wrote (`type_expr`) so the suggested
# names are clean and copy-pasteable: a scalar cell over `outer=(N,)` collects to
# `vector[N]`, a `vector[K]` cell to `matrix[K,N]`. Defensive — the hint must
# never itself throw inside the error.
_plate_collected_hint(type_expr, outer_dims) =
    try
        n = string(outer_dims[1])
        ct, sizes... = _is_getindex_expr(type_expr) ? type_expr.args : (type_expr,)
        if (ct === :real || ct === :int) && isempty(sizes)
            string("`vector[", n, "]`")
        elseif ct === :vector && length(sizes) == 1
            string("`matrix[", sizes[1], ", ", n, "]`")
        else
            string("the collected shape with `", n, "` prepended to the cell")
        end
    catch
        "the collected shape with the `outer` axis prepended"
    end
# Derive the per-cell StanType from a declared COLLECTED type over a dense 1-D
# `outer`: `matrix[K,N]` → `vector[K]`, `vector[N]` → scalar. Sizes are the
# annotation's (the lhs is right).
_plate_cell_from_collected(A, C, rv) = begin
    ac = center_type(A)
    cell = if ac === types.matrix && stan_ndim(A) == 2
        StanType(types.vector, (stan_size(A)[1],))
    elseif ac === types.vector && stan_ndim(A) == 1
        StanType(types.real, ())
    else
        error(
            "plate: `", rv, "` declared collected type `", sigtype(A), "`; the collected form ",
            "for a 1-D `outer` must be `vector[N]` (scalar cells) or `matrix[K,N]` (vector ",
            "cells). For other cell shapes, drop the annotation and let it be inferred."
        )
    end
    _plate_check_collected_agreement(cell, C, A, rv)
    cell
end
# The collected annotation implies a per-cell shape; the do-block body must
# actually produce a cell of that shape. Sizes are the annotation's (the lhs is
# right), so the check is on the center-type family and rank only.
_plate_check_collected_agreement(cell, C, A, rv) = begin
    (stan_ndim(cell) == stan_ndim(C) &&
        (center_type(cell) === center_type(C) || stan_ndim(cell) == 0)) || error(
        "plate: `", rv, "` declared collected type `", sigtype(A), "`, which implies a `",
        sigtype(cell), "` per-cell result, but the do-block body produces a `", sigtype(C),
        "` cell. Declare the collected type that matches the cell the body returns, or drop ",
        "the annotation and let it be inferred."
    )
    nothing
end

_plate_cell_shape(T, name) = begin
    # A tuple cell (a called submodel's `return (; lo = …, hi = …)`, a positional
    # tuple, or a nested loop's `array[…] tuple(…)` collection) is collected as
    # `array[outer…, A…] tuple(…)` and read back as a whole element, so
    # `cell.lo` lowers to `cell[i].1`. A `@usertype` record is a tuple too, but
    # its Stan storage is its own; it keeps its previous classification.
    _plate_is_tuple_cell(T) && return :tuple
    stan_ndim(T) == 0 && return :scalar
    # A 1-D int cell — a sampled per-cell integer response, or a data-only index
    # array such as `sort_indices_asc(x)` (stored in transformed data) — collects
    # to a Stan `array[outer…, K] int`, indexed by its plate axes as a whole
    # element. A parameter-dependent one never reaches here: the loop core drops
    # it from promotion (snags plate-cell-int, use-a-native-sli-0c201703).
    center_type(T) <: types.int && stan_ndim(T) == 1 && return :int_array
    # A NATIVE-constrained matrix family (cholesky_factor_corr/cholesky_factor_cov/
    # corr_matrix/cov_matrix) carries ONE size parameter for its K×K value, so its
    # type shape is 1-D and the collected form declares exactly like a constrained
    # vector: `array[outer…] <ct>[K]`. The two-size `cholesky_factor_corr[m, n]`
    # matrix-of-matrices extension stays rejected — there is no Stan
    # array-of-constrained declaration for it (snag stanblocks-plate-248f67d3:
    # BRM's stratified correlated floors).
    stan_ndim(T) == 1 && _is_native_constrained_ct(center_type(T)) &&
        !(center_type(T) <: types.vector) && return :constrained_matrix
    # A deterministic `array[T] vector[K]` cell (the native result of Stan's ODE
    # solvers) is collected as `array[outer..., T] vector[K]`. Indexing the
    # leading plate axes then recovers the original per-cell trajectory, so it
    # can be bound once and consumed by later statements in the same cell.
    center_type(T) === types.vector && stan_ndim(T) == 2 && return :array_vector
    # A plain matrix cell (a per-cell covariance, a Torsten `pmx_solve_*`
    # result) is collected as `array[outer...] matrix[R, C]` — and an
    # `array[A...] matrix[R, C]` cell as `array[outer..., A...] matrix[R, C]` —
    # indexed by its plate axes as a whole element. Its varying-size form is
    # flat memory (`_plate_ragged_plan`). Snag binding-a-per-ce-e16efa8d.
    center_type(T) === types.matrix && stan_ndim(T) >= 2 && return :matrix
    # A row- or column-stochastic matrix keeps both sizes and its own center, so
    # it collects like a plain matrix cell, as `array[outer...] <ct>[R, C]`, and
    # Stan applies its constraint transform to each cell.
    center_type(T) <: types.stochastic_matrix && stan_ndim(T) >= 2 && return :matrix
    if center_type(T) <: types.vector && stan_ndim(T) == 1
        # A native-constrained vector cell (simplex/ordered/positive_ordered) is
        # stored as a Stan `array[N…] <ct>[K]` so Stan applies the constraint
        # transform + jacobian per cell; a plain `vector[K]` cell is packed into a
        # dense `matrix[K, N]` column instead (no per-cell constraint).
        return _is_native_constrained_ct(center_type(T)) ? :constrained_vector : :vector
    end
    error(
        "plate: unsupported per-cell type `", sigtype(T), "` for `", name,
        "` — scalar, vector[K], int[K], array[T] vector[K], matrix[R, C] or a tuple only (MVP)."
    )
end
_plate_is_tuple_cell(T) = T isa StanType && center_type(T) <: types.tup &&
    !(center_type(T) <: types.usertype)
# The component types a collected tuple cell declares: each component's center
# type and size, recursively for a nested tuple. The cell's own trace-time facts
# (its qualifier, value, declaration role) describe one cell, not the collection.
_plate_tuple_components(ats) = map(_plate_tuple_component, ats)
_plate_tuple_component(t::StanType) = center_type(t) <: types.tup ?
    StanType(center_type(t), stan_size(t); arg_types=_plate_tuple_components(t.info.arg_types)) :
    StanType(center_type(t), stan_size(t); (k => true for k in (_READING_MARKS..., :flags) if isdefined(getfield(t, :info), k))...)
# A Stan tuple component has one size for every array element, so a component
# whose size depends on the cell (`vector[K[i]]`) cannot be collected.
_plate_tuple_size_free(T, idxs) = all(_plate_tuple_components_list(T)) do t
    !any(s -> _plate_depends_on(s, idxs), stan_size(t))
end
_plate_tuple_components_list(T) = begin
    out = StanType[]
    for t in values(T.info.arg_types)
        push!(out, t)
        center_type(t) <: types.tup && append!(out, _plate_tuple_components_list(t))
    end
    out
end

# A vector cell is ragged when its inferred length depends on the plate's own
# loop index. Discovery already traces size expressions (including through a
# called submodel), so this is an expression-level dependency test rather than
# an AST guess at the do-block source.
_plate_depends_on(x, idxs) = false
_plate_depends_on(x::Symbol, idxs) = x in idxs
_plate_depends_on(x::StanExpr, idxs) = _plate_depends_on(expr(x), idxs)
_plate_depends_on(x::CanonicalExpr, idxs) = any(a -> _plate_depends_on(a, idxs), x.args)
_plate_depends_on(x::Union{Tuple,NamedTuple,AbstractVector}, idxs) =
    any(a -> _plate_depends_on(a, idxs), x)
_plate_is_ragged_cell(T::StanType, idxs) =
    (stan_ndim(T) == 1 && _plate_depends_on(stan_size(T)[1], idxs) &&
        (center_type(T) <: types.vector || center_type(T) <: types.int)) ||
    # A matrix cell whose row or column count depends on the cell.
    (center_type(T) === types.matrix && stan_ndim(T) == 2 &&
        any(s -> _plate_depends_on(s, idxs), stan_size(T))) ||
    # An `array[T] vector[K]` cell (a nested `@scan`'s steps, each a vector)
    # whose step count or step length depends on the cell (`_plate_ragged_plan`).
    (_plate_is_entries_cell(T) && any(s -> _plate_depends_on(s, idxs), stan_size(T)))
_plate_is_entries_cell(T::StanType) = center_type(T) === types.vector && stan_ndim(T) == 2

# Flat position of element `i` of a group starting at `start`: `start + i - 1`,
# folded for a literal `i`.
_ragged_offset(start, i) = begin
    # A setup slice has to remain a single assignable span of flat memory.
    # Shift its two endpoints, never the range itself.
    if _is_range_index(i)
        lo, hi = expr(i).args
        return Expr(:call, :(:), _ragged_offset(start, lo), _ragged_offset(start, hi))
    elseif _is_range_syntax(i)
        return Expr(:call, :(:), _ragged_offset(start, i.args[2]), _ragged_offset(start, i.args[3]))
    end
    n = i isa Integer ? i : i isa StanExpr && expr(i) isa Integer ? expr(i) : nothing
    n === nothing ? :($start + $i - 1) : n == 1 ? start : :($start + $(n - 1))
end
# Group `i` of flat memory `mem` cut at `ends`, as syntax, and element (or setup
# slice) `ix` of that group.
_ragged_range(ends, i) = :(ragged_start($ends, $i):ragged_end($ends, $i))
_ragged_span(mem, ends, i) = Expr(:ref, mem, _ragged_range(ends, i))
_ragged_entry_index(ends, i, ix) = _ragged_offset(:(ragged_start($ends, $i)), ix)
_ragged_entry(mem, ends, i, ix) = Expr(:ref, mem, _ragged_entry_index(ends, i, ix))
# The parts of a ragged cell accessor `mem[ragged_start(ends, i):ragged_end(ends, i)]`
# (`_plate_ragged_plan`), or `nothing` for any other accessor.
_ragged_accessor_parts(a) = begin
    (a isa Expr && a.head === :ref && length(a.args) == 2 && a.args[1] isa Symbol) || return nothing
    r = a.args[2]
    (r isa Expr && r.head === :call && length(r.args) == 3 && r.args[1] === :(:)) || return nothing
    lo, hi = r.args[2], r.args[3]
    (lo isa Expr && lo.head === :call && lo.args[1] === :ragged_start && length(lo.args) == 3) || return nothing
    (hi isa Expr && hi.head === :call && hi.args[1] === :ragged_end && hi.args[2:3] == lo.args[2:3]) || return nothing
    (; mem=a.args[1], ends=lo.args[2], idx=lo.args[3])
end
# The parts of a ragged steps cell accessor `NestedRaggedVector(mem, ends, groups)[i]`
# (`_plate_ragged_plan` on an `array[T] vector[K]` cell), or `nothing`.
_ragged_steps_accessor_parts(a) = begin
    (a isa Expr && a.head === :ref && length(a.args) == 2) || return nothing
    v = a.args[1]
    (v isa Expr && v.head === :call && length(v.args) == 4 && v.args[1] === :NestedRaggedVector) ||
        return nothing
    (; mem=v.args[2], ends=v.args[3], groups=v.args[4], idx=a.args[2])
end
# A nested scan's range fill must also be assignable when the entire scan is
# drawn in generated quantities. An array of vector steps has a second level
# of boundaries and only supports individual steps here.
_ragged_cell_index(entry, ix) = (stan_ndim(ix) == 0 && center_type(ix) <: types.int) ||
    (_is_range_index(ix) && !_plate_is_entries_cell(entry.cell_type) &&
        get(entry.cell_type.info, :scan_loop, nothing) !== nothing)
# Element or setup slice `ix` of the varying-size cell of an enclosing loop's `entry`,
# as one reference into that loop's flat memory, readable and assignable: the
# scalar `mem[ragged_start(ends, j) + ix - 1]` of a `vector[T[j]]` cell, or the
# span `mem[ragged_start(ends, k):ragged_end(ends, k)]` of step `ix` of an
# `array[T] vector[K[j]]` cell, with `k = ragged_start(groups, j) + ix - 1`. Any
# other entry: `nothing`.
_ragged_cell_element(entry, ix) = begin
    entry === nothing && return nothing
    parts = _ragged_accessor_parts(entry.accessor)
    parts === nothing || return _ragged_entry(parts.mem, parts.ends, parts.idx, ix)
    _plate_is_entries_cell(entry.cell_type) || return nothing
    steps = _ragged_steps_accessor_parts(entry.accessor)
    steps === nothing && return nothing
    _ragged_span(steps.mem, steps.ends, _ragged_entry_index(steps.groups, steps.idx, ix))
end
# `_ragged_cell_element`, canonicalised. The `::Expr` is load-bearing: on Julia
# 1.10 a `canonical` call whose argument infers as `Union{Nothing, Expr}` was
# observed to return `nothing` for an `Expr` (fine on 1.12).
_ragged_cell_reference(entry, ix) = canonical(_ragged_cell_element(entry, ix)::Expr)
# Once the model is traced, each ragged plate binding's name goes back to its
# flat-memory declaration: the lowering passes and `stan_descriptor` look a
# variable up by its Stan name, and no statement refers to the view.
_restore_ragged_storage!(info::StanModel) = begin
    for (name, x) in collect(pairs(vars(info)))
        mem = get(type(x).info, :ragged_storage, nothing)
        mem !== nothing && expr(mem) === name && (info[name] = mem)
    end
    info
end

# A ragged cell's flat memory takes the binding's own Stan name `f` (a `@plate
# for` array `wash`, a do-form result `rv`, a cell local's carrier `rv_t`), so
# the names in a program do not depend on how many inline expansions precede
# the loop. Its per-group lengths and inclusive ends are transformed data,
# `f__pl_len` / `f__pl_end` (`_plate_fresh_name!` numbers a taken one); after
# the loop `f` names the `RaggedVector` view over memory and ends.
#
# A matrix cell flattens column-major into the same memory, with its row and
# column counts in transformed data `f__pl_rows` / `f__pl_cols`: the cell reads
# `to_matrix(<its span>, rows[i], cols[i])` and is written as
# `<its span> = to_vector(…)` (`fill`), and after the loop `f` names the
# `RaggedMatrix` view. For a vector cell the span is both.
#
# Inside a called sub-model the carriers live at the model root under the
# binding's flattened name (`mem`), and the accessor reads the flattened loop
# index (`idx`): the emit trace forwards every cell accessor at the root.
_plate_ragged_plan(f, T::StanType, outer, idxs, taken; info, mem=f, idx=nothing) = begin
    length(outer) == 1 || error(
        "plate: ragged vector/int/matrix cells currently require a one-dimensional ",
        "`outer`; got $(length(outer)) axes for `$f`."
    )
    matrix = center_type(T) === types.matrix
    steps = _plate_is_entries_cell(T)
    steps && get(T.info, :scan_loop, nothing) === nothing && error(
        "plate: `$f::$(sigtype(T))` is an array of vectors whose size varies from cell to ",
        "cell, which a plate stores only as a nested `@scan`'s carried array (one vector per ",
        "step). Give every cell the same size, or collect a `vector` per cell."
    )
    (center_type(T) === types.vector || center_type(T) <: types.int || matrix) || error(
        "plate: ragged constrained cell `$f::$(sigtype(T))` needs the constrained-",
        "parameter transform path and is not represented as unconstrained flat memory. ",
        "Use a plain `vector[K[i]]` cell here, or declare the ragged constrained ",
        "parameter at model scope."
    )
    for s in stan_size(T)
        qual(s) == :data || error(
            "plate: ragged cell size for `$f` must be data-computable, got a ",
            "$(qual(s))-qualified size expression. Stan parameter ",
            "dimensions cannot depend on parameters or generated quantities."
        )
    end
    lens = _plate_fresh_name!(Symbol(mem, :__pl_len), taken; info)
    push!(taken, lens)
    ends = _plate_fresh_name!(Symbol(mem, :__pl_end), taken; info)
    push!(taken, ends)
    idx = something(idx, only(idxs))
    span = _ragged_span(mem, ends, idx)
    matrix || steps || return (; logical=f, cell_type=T, mem, lens, ends,
        size_expr=expr(stan_size(T)[1]), accessor=span, fill=span, shape=nothing)
    rows = _plate_fresh_name!(Symbol(mem, :__pl_rows), taken; info)
    push!(taken, rows)
    cols = _plate_fresh_name!(Symbol(mem, :__pl_cols), taken; info)
    push!(taken, cols)
    nr, nc = expr.(stan_size(T))
    if steps
        # `rows` steps of `cols` elements per cell, laid out like three-level
        # data (cell, step, element) and read as a `NestedRaggedVector`: the
        # inclusive end of every step's vector (`vends`, one per step of every
        # cell) and of every cell counted in steps (`groups`). A step `y[t]` of
        # cell `j` is its span of the memory (`_ragged_cell_element`).
        vends = _plate_fresh_name!(Symbol(mem, :__pl_vend), taken; info)
        push!(taken, vends)
        groups = _plate_fresh_name!(Symbol(mem, :__pl_grp), taken; info)
        push!(taken, groups)
        return (; logical=f, cell_type=T, mem, lens, ends, size_expr=canonical(:($nr * $nc)),
            accessor=:(NestedRaggedVector($mem, $vends, $groups)[$idx]), fill=nothing,
            shape=(; rows, cols, size_exprs=(nr, nc), steps=(; ends=vends, groups)))
    end
    # Canonical, so `stan_descriptor` can evaluate it as the layout's cell size.
    (; logical=f, cell_type=T, mem, lens, ends, size_expr=canonical(:($nr * $nc)),
       accessor=:(to_matrix($span, $rows[$idx], $cols[$idx])), fill=span,
       shape=(; rows, cols, size_exprs=(nr, nc)))
end
# The transformed-data size tables of a ragged plan, and the statements that
# fill them for cell `idx`.
_plate_ragged_size_carriers(plan) = _plate_ragged_size_carriers(plan, plan.shape)
_plate_ragged_size_carriers(plan, ::Nothing) = (plan.lens,)
_plate_ragged_size_carriers(plan, shape::NamedTuple) = (shape.rows, shape.cols, plan.lens)
_plate_ragged_sizing(plan, idx) = _plate_ragged_sizing(plan, plan.shape, idx)
_plate_ragged_sizing(plan, ::Nothing, idx) = (:($(plan.lens)[$idx] = $(plan.size_expr)),)
_plate_ragged_sizing(plan, shape::NamedTuple, idx) = (
    :($(shape.rows)[$idx] = $(shape.size_exprs[1])),
    :($(shape.cols)[$idx] = $(shape.size_exprs[2])),
    :($(plan.lens)[$idx] = $(shape.rows)[$idx] * $(shape.cols)[$idx]),
)
# Whether a ragged plan stores a nested `@scan`'s vector steps
# (`_plate_ragged_plan` on an `array[T] vector[K[i]]` cell).
_plate_is_steps_plan(plan) = plan.shape !== nothing && haskey(plan.shape, :steps)
# The value a ragged binding names after its loop: a view over the flat memory.
_plate_ragged_view(plan) = _plate_ragged_view(plan, plan.shape)
_plate_ragged_view(plan, ::Nothing) = :(RaggedVector($(plan.mem), $(plan.ends)))
_plate_ragged_view(plan, shape::NamedTuple) = _plate_is_steps_plan(plan) ?
    :(NestedRaggedVector($(plan.mem), $(shape.steps.ends), $(shape.steps.groups))) :
    :(RaggedMatrix($(plan.mem), $(plan.ends), $(shape.rows), $(shape.cols)))
# A steps cell's per-step ends and per-cell groups (transformed data, after its
# `ends`): `groups = cumulative_sum(rows)`, and step `s` of cell `idx` ends at
# `ragged_start(ends, idx) - 1 + s * cols[idx]`.
_plate_ragged_steps_tables(plan, idx, outer) = begin
    _plate_is_steps_plan(plan) || return Any[]
    shape = plan.shape
    (; ends, groups) = shape.steps
    s = Symbol(plan.mem, :__pl_s)
    Any[
        :($groups = cumulative_sum($(shape.rows))),
        Expr(:(::), ends, Expr(:ref, :int, :(sum($(shape.rows))))),
        Expr(:for, Expr(:(=), idx, :(1:$outer)), Expr(:block,
            Expr(:for, Expr(:(=), s, :(1:$(shape.rows)[$idx])), Expr(:block,
                :($ends[ragged_start($groups, $idx) + $s - 1] =
                    ragged_start($(plan.ends), $idx) - 1 + $s * $(shape.cols)[$idx]))))),
    ]
end

# Outer collection decl + per-cell accessor from DISCOVERED StanTypes. The
# shipped 1-D shapes stay dense (`vector[N]`, `matrix[K,N]`). Additional outer
# axes become Stan array dimensions around the natural vector/matrix core while
# preserving the logical cell-first shape.
_plate_type_expr(ct::Symbol, sizes) = Expr(:ref, ct, sizes...)
_plate_outer_decl(f, T::StanType, outer) = begin
    isempty(outer) && error("plate: `outer` must contain at least one dimension.")
    shape = _plate_cell_shape(T, f)
    if shape === :tuple
        # `array[outer…, A…] tuple(…)`: the plate axes lead, then the cell's own
        # array axes (a nested loop's tuple collection). The tuple type itself is
        # the declared center; `forward!(::DeclExpr)` accepts it in place of a
        # center-type name.
        token = StanType(center_type(T); arg_types=_plate_tuple_components(T.info.arg_types))
        return Expr(:(::), f, Expr(:ref, token, outer..., stan_size(T)...))
    end
    if shape === :scalar
        # An integer cell (`k = 2p + 1`, or a step-invariant index a nested scan
        # lifts out of its recurrence) stays an integer, usable as an index:
        # `array[outer…] int`, laid out like the real cells' axes.
        # An entry of Boolean data does too, and stays Boolean. A comparison is
        # stored as a real, for `X * cell`.
        int = !(_is_integral(T) && _stored_whole(T)) ? nothing : _reading(T) === :mask ? :bool : :int
        length(outer) == 1 && return Expr(:(::), f, _plate_type_expr(something(int, :vector), outer))
        sizes = Any[outer[3:end]...; outer[1]; outer[2]]
        return Expr(:(::), f, _plate_type_expr(something(int, :matrix), sizes))
    end
    if shape in (:array_vector, :matrix, :int_array)
        # SLIC `vector[outer..., T, K]` renders as the Stan declaration
        # `array[outer..., T] vector[K]`, and `matrix[outer..., R, C]` as
        # `array[outer...] matrix[R, C]`: every dimension except the center's
        # own trailing ones is an array axis. Keep the center of a mask as
        # `bool` so reading the cell selects true positions. Stan prints `int`.
        return Expr(
            :(::), f,
            _plate_type_expr(center_type(T).name.name, Any[outer...; stan_size(T)...]),
        )
    end
    # Keep `K` as the traced StanExpr (not its bare `expr`). A submodel arg-derived
    # size resolves to a CALLER-scope name (`n_terms` ⇒ the caller's `P`); as a bare
    # symbol that re-traces cleanly at the root but NOT under `info` (where the `rv`
    # decl emits), so keep the resolved StanExpr and let `forward!(::StanExpr)` pass
    # it through idempotently in either scope. A top-level plate is unaffected (the
    # size renders identically either way).
    K = stan_size(T)[1]
    if shape in (:constrained_vector, :constrained_matrix)
        # `array[outer…] <ct>[K]`: outer dims lead (Stan array), the constrained
        # core size K trails. `<ct>` (simplex/ordered/positive_ordered) declared
        # in `parameters` gets Stan's native constraint transform + jacobian; in
        # `transformed parameters` (the plate result copy) it is validate-only.
        ct = center_type(T).name.name
        return Expr(:(::), f, _plate_type_expr(ct, Any[outer...; K]))
    end
    length(outer) == 1 && return Expr(:(::), f, _plate_type_expr(:matrix, Any[K, outer[1]]))
    sizes = Any[outer[2:end]...; K; outer[1]]
    Expr(:(::), f, _plate_type_expr(:matrix, sizes))
end
# A `@scan`'s carried array whose steps are vectors (`y[1] ~ normal(m, 1)` with
# `m::vector[K]`; snag `observed-scan-wi-fdb54a0b`) is stored one entry per step,
# `array[T] vector[K]`, so the step `y[t]`, a lag `y[t - 1]` and a setup fill
# `y[1]` each read or write a whole vector, as in Julia, where the array is a
# vector of vectors. (A `@plate for` vector cell is packed into the columns of a
# `matrix[K, N]` instead, read as `v[:, i]`.) An enclosing loop collects it as an
# `array[…, T] vector[K]` cell (`:array_vector`).
_scan_vector_steps_decl(f, T::StanType, outer) =
    Expr(:(::), f, _plate_type_expr(:vector, Any[outer...; stan_size(T)[1]]))

# `lower`/`upper`/`offset`/`multiplier` live in a cell StanType's `info`, not in
# its center type — so unlike the native-constrained centers (simplex/ordered/…)
# they do NOT survive `_plate_outer_decl`'s shape/size/center-type rebuild. Left
# alone they simply vanish on promotion, and the model compiles clean: `stanc`
# accepts the unconstrained declaration and samples a DIFFERENT posterior with no
# diagnostic anywhere. Carry them onto the promoted declaration instead.
#
# A constraint referencing the plate's own per-cell position cannot be promoted
# verbatim: the promoted declaration is emitted OUTSIDE the loop, so a cell
# `multiplier=exp(l)` would render with `l` unbound. Split the constraints by how
# they can survive promotion, returning `(kept, hoist)`:
#
#   • index-INDEPENDENT → carried verbatim in `kept`; renders fine outside the loop.
#   • index-DEPENDENT, DATA-qualified → HOISTABLE (`hoist`): the whole per-cell
#     constraint is materialised over the outer axis in `transformed data`, and the
#     promoted declaration references that carrier by name. The emit site does this
#     (`_plate_hoist_cell_constraints!`), since it has `info`/`pending`; here we only
#     classify (D2b).
#   • index-DEPENDENT, PARAMETER-qualified → REFUSED: Stan requires a promoted
#     constraint over the outer axis to be data-computable, and a per-cell
#     parameter-dependent bound/scale is not. A wrong model that compiles is the
#     failure mode being removed. (D3's rule, applied on the plate path — plate cells
#     return early before the ordinary sampling scope check.)
# A `@scan` nested in an enclosing loop leaves its carried arrays to that loop,
# which promotes them from the discovery probe's types. Those types hold the
# scan's slice records (`_record_slice_support!`) rather than a folded bound, so
# fold them here: a scalar support every record shares in every cell becomes the
# cell's constraint. Returns the folded type and the bound keys that vary by
# coordinate or by cell; those get a carrier over the promoted declaration
# (`_plate_slice_bound_carrier!`).
_plate_fold_inner_slices(f, T::StanType, index_aliases) = begin
    records = get(T.info, :slice_supports, ())
    isempty(records) && return (T, Symbol[])
    cons = Pair{Symbol,Any}[]
    per_coordinate = Symbol[]
    for key in BOUND_KEYS
        b = getproperty(first(records), key)
        if all(r -> _same_bound(getproperty(r, key), b) && _slice_bound_uniform(r, key), records) &&
                _bound_ndim(b) == 0 && !_plate_depends_on(b, index_aliases)
            b === nothing || push!(cons, key => b)
        else
            push!(per_coordinate, key)
        end
    end
    (remake(T; cons...), per_coordinate)
end
# The per-coordinate `key=` bound of a nested `@scan`'s carried array `f`: a
# carrier of the promoted declaration's shape (`outer` axes around the cell),
# filled in `transformed data` by the same per-slice fills as a model-scope
# vector (`_slice_bound_fills`) inside the enclosing loop's axes:
#
#     for (j in 1:S) { h__lower[1, j] = 0.0;
#                      for (t in 2:3) h__lower[t, j] = negative_infinity(); }
#
# `axes` are the enclosing loop's `(index, lo, hi)`, `positions` the cell's
# storage position per axis (the index, or `index - (lo - 1)` for a recurrence
# starting past 1). A bound reads data, the loop indices and values the loop
# binds per cell (`_plate_bound_fill!`).
_plate_slice_bound_carrier!(f, key, T::StanType, outer, axes, positions, cell_names; info, pending, deferred) = begin
    _plate_cell_shape(T, f) === :vector || error(
        "The slice statements of `", f, "` give its coordinates different `", key,
        "=` support, which a loop cell can only declare on a vector of reals; `", f,
        "` is a `", sigtype(T), "`.")
    records = T.info.slice_supports
    default = getproperty(T.info.slice_default, key)
    _check_slice_bounds_data(f, key, default, records)
    carrier = _slice_carrier_name(f, key; info)
    fills = _slice_bound_fills(key, stan_size(T)[1], default, records, Symbol(carrier, :_i),
        i -> _plate_cell_coordinate(carrier, T, positions, i);
        covered=get(T.info, :slice_tiled, false))
    nest = Expr(:block, fills...)
    for (idx, lo, hi) in reverse(axes)
        nest = Expr(:block, Expr(:for, Expr(:(=), idx, :($lo:$hi)), nest))
    end
    _emit!(pending, _plate_outer_decl(carrier, T, outer); info)
    _plate_bound_fill!(carrier, only(nest.args), map(r -> getproperty(r, key), records), cell_names; info, pending, deferred)
    info[carrier]
end
# The fill of a nested `@scan`'s bound carrier, declared before the loop so the
# promoted declaration can name it. A bound may read a value the loop binds per
# cell (`c = L[j] * 2; … lower=c`, todo `0tpsbmh`). The records were traced in
# the discovery probe, which spells that value by its bare name, while the loop
# stores it per cell (`loop_j_c[j]`) and fills it in its own data clone. Such a
# fill is traced after the loop (`deferred`), reading that storage
# (`_plate_deferred_bound_fills`). The promoted declaration names the carrier
# before that fill, so the carrier is a data fill target from its declaration
# on (`_check_slice_bounds_data`), as `_ragged_gq_pin` pins its own: a bare
# declaration otherwise reads as a parameter until its first fill.
_plate_bound_fill!(carrier, fill, reads, cell_names; info, pending, deferred) = begin
    if _plate_depends_on(reads, cell_names)
        info[carrier] = remake(info[carrier]; decl_role=:fill, qual=:data)
        push!(deferred, (; fill, info))
    else
        _emit!(pending, fill; info)
    end
    nothing
end
# Each deferred fill with every read of a cell binding replaced by the loop's
# promoted storage of it, as the loop's emit trace spells it (`_plate_promoted_lhs`
# under the loop's context `ctx`), traced after the loop.
_plate_deferred_bound_fills(deferred, cell_names, ctx; info) = begin
    isempty(deferred) && return Any[]
    # The cell names, and the loop's context, spell a called submodel's names
    # flattened already (`hh_c`, `hh_loop_j_c[hh_j]`): look them up at the
    # root, which does not prefix them again (todo `1ten1ui`).
    root = _plate_root_info(info)
    reads = _with_trace_state(root, :plate_context, ctx) do
        Dict{Symbol,Any}(g => _plate_promoted_lhs(g; info=root) for g in cell_names)
    end
    Any[forward!(canonical(_plate_cell_reads(d.fill, reads)); info=d.info) for d in deferred]
end
# A bound read through a cell binding's name rewritten to `reads[name]`. A traced
# expression around such a read is unwrapped to its canonical form, so tracing
# the fill resolves it afresh.
_plate_cell_reads(x, reads) = x
_plate_cell_reads(x::Expr, reads) = Expr(x.head, Any[_plate_cell_reads(a, reads) for a in x.args]...)
_plate_cell_reads(x::StanExpr, reads) = begin
    e = expr(x)
    e isa Symbol && return get(reads, e, x)
    e isa CanonicalExpr && _plate_depends_on(e, keys(reads)) || return x
    _plate_cell_reads(e, reads)
end
_plate_cell_reads(x::CanonicalExpr, reads) = remake(x,
    map(a -> _plate_cell_reads(a, reads), x.args)...;
    map(a -> _plate_cell_reads(a, reads), x.kwargs)...)
# ── Bounds of a loop nested in another one ──────────────────────────────────
# A nested loop is traced in the enclosing loop's discovery probe, whose statements are thrown away, and
# again in its emit trace, where the enclosing loop has declared the storage already. So the nested loop
# can't fill an array of bounds. It leaves the bounds `values` that differ between its rounds on the
# type, with its `axes` (`(index, lo, hi)`, outermost first) and the place `at` of a round in its own
# storage. The enclosing loop declares one array of the shape of its own storage and fills it over the
# axes of both, before the declaration that names it:
#
#     for (i in 1:n) for (j in 1:3) loop_j_z__lower[j, i] = L[j];
#
# This also serves the bounds that only the enclosing loop's index or values make differ.
_plate_round_bounds(T::StanType) = get(T.info, :round_bounds, nothing)
# Whether Stan can take `value` for the whole storage of `T`: one number for all cells, or the storage of
# another binding of the same cells (`lo = L[j]; z ~ normal(0, 1; lower=lo)`).
_plate_bound_fits(value, T::StanType, cells) = begin
    _plate_depends_on(value, keys(cells)) || return _bound_ndim(value) == 0
    e = value isa StanExpr ? expr(value) : value
    e isa Symbol && stan_ndim(cells[e]) == stan_ndim(T)
end
# What the nested loop leaves for its cell `f`: the constraints that hold for all its rounds, and the
# rest. A read of a value that the round binds becomes one of its place in the nested loop's storage.
_plate_leave_bounds(f, T::StanType, kept, hoist, cells, axes, positions) = begin
    read(g) = begin
        place = canonical(_plate_cell_index(g, cells[g], positions))
        remake(place, StanExpr(g, cells[g]), place.args[2:end]...)
    end
    here = Pair{Symbol,Any}[p for p in pairs(kept) if !_plate_depends_on(p.second, keys(cells)) || _plate_bound_fits(p.second, T, cells)]
    values = map([Pair{Symbol,Any}[p for p in pairs(kept) if !haskey((; here...), p.first)]; hoist]) do (key, value)
        reads = Dict{Symbol,Any}(g => read(g) for g in _return_size_harvest!(Set{Symbol}(), value) if haskey(cells, g))
        key => isempty(reads) ? value : StanExpr(_plate_cell_reads(value, reads), type(value))
    end
    (; here...), (; axes, at=_plate_cell_index(f, T, positions).args[2:end], values=(; values...))
end
# What the enclosing loop stores for a nested loop's cell of type `T`: the constraints that its
# declaration can name as they are, and the ones that need an array.
_plate_take_bounds(T::StanType, kept, hoist, cells) = begin
    rounds = _plate_round_bounds(T)
    rounds === nothing && return kept, hoist, Pair{Symbol,Any}[]
    here = Pair{Symbol,Any}[p for p in pairs(kept) if _plate_bound_fits(p.second, T, cells)]
    stored = Pair{Symbol,Any}[p for p in Iterators.flatten((pairs(kept), hoist, pairs(rounds.values)))
        if !haskey((; here...), p.first)]
    (; here...), Pair{Symbol,Any}[], stored
end
# Declares as `decl(carrier)` and fills the array of the bounds `value`, at `place(carrier)` in the
# enclosing loop's storage for each round. `axes` are the enclosing loop's.
_plate_round_bound_carrier!(f, key, value, T::StanType, axes, cells, decl, place; info, pending, deferred) = begin
    (_bound_number(value) !== nothing || qual(value) === :data) || error(
        "plate: the `", key, "=` of `", f, "` differs between the rounds of a nested loop and depends on a ",
        "parameter. Stan needs such bounds as data, before the parameters.")
    rounds = _plate_round_bounds(T)
    column = Symbol(":") in rounds.at
    _bound_ndim(value) == 0 || column && _bound_ndim(value) == 1 && !(center_type(value) <: types.int) || error(
        "plate: the `", key, "=` of `", f, "` is a `", sigtype(value), "`. Give it one number for each cell",
        column ? " or a `vector` with one for each element." : ".")
    carrier = _slice_carrier_name(f, key; info)
    fill = column && _bound_ndim(value) == 0 ? :(rep_vector($value, $(stan_size(T)[end-1]))) : value
    nest = Expr(:(=), place(carrier), fill)
    for (idx, lo, hi) in reverse([axes; rounds.axes])
        nest = Expr(:for, Expr(:(=), idx, :($lo:$hi)), Expr(:block, nest))
    end
    _emit!(pending, decl(carrier); info)
    _plate_bound_fill!(carrier, nest, (value, rounds.axes), keys(cells); info, pending, deferred)
    info[carrier]
end
# The per-element `key=` bound of a varying-length cell's flat memory, when a
# nested `@scan`'s setup and recurrence give its coordinates different support:
# a `transformed data` vector laid out like the memory, filled per cell
# (`_slice_bound_fills`) at `ragged_start(ends, i) + t - 1`.
_plate_ragged_bound_carrier!(plan, key, T::StanType, outer, idx, cell_names; info, pending, deferred) = begin
    f = plan.logical
    records = T.info.slice_supports
    default = getproperty(T.info.slice_default, key)
    _check_slice_bounds_data(f, key, default, records)
    carrier = _slice_carrier_name(plan.mem, key; info)
    start = :(ragged_start($(plan.ends), $idx))
    fills = _slice_bound_fills(key, plan.size_expr, default, records, Symbol(carrier, :_i),
        i -> Expr(:ref, carrier, _ragged_offset(start, i)); covered=get(T.info, :slice_tiled, false))
    loop = Expr(:for, Expr(:(=), idx, :(1:$outer)), Expr(:block, fills...))
    _emit!(pending, Expr(:(::), carrier, :(vector[sum($(plan.lens))])); info)
    _plate_bound_fill!(carrier, loop, map(r -> getproperty(r, key), records), cell_names; info, pending, deferred)
    info[carrier]
end
# The `key=` bound of a varying-length cell's flat memory when it depends on the
# cell (`zz::vector[K[g]] ~ normal(0, 1; lower=L[g])`): a `transformed data`
# vector laid out like the memory, filled per cell at
# `ragged_start(ends, g):ragged_end(ends, g)`. A scalar bound is repeated over the
# cell; a bound with one value per element is assigned as it is. Without it a
# sampled cell explored outside its support (todo 144j6sn). Re-tracing the bound
# inside the fill loop rebinds the plate index, as `_plate_hoist_cell_constraints!`
# does for a scalar cell.
_plate_ragged_cell_bound_carrier!(plan, key, value, outer, idx; info, pending) = begin
    center_type(value) <: types.int && stan_ndim(type(value)) > 0 && error(
        "plate: the `", key, "=` bound of `", plan.logical, "` depends on the cell and is ",
        "an integer array; write it as a real vector.")
    carrier = _slice_carrier_name(plan.mem, key; info)
    fill = stan_ndim(type(value)) == 0 ?
        :(rep_vector($(expr(value)), $(plan.size_expr))) : expr(value)
    loop = Expr(:for, Expr(:(=), idx, :(1:$outer)),
        Expr(:block, :($(_ragged_span(carrier, plan.ends, idx)) = $fill)))
    for s in (Expr(:(::), carrier, :(vector[sum($(plan.lens))])), loop)
        _emit!(pending, s; info)
    end
    info[carrier]
end
_plate_promoted_constraints(f, T::StanType, index_aliases) = begin
    cons = constraints(T)
    isempty(cons) && return (cons, Pair{Symbol,Any}[])
    kept = Pair{Symbol,Any}[]
    hoist = Pair{Symbol,Any}[]
    for (key, value) in pairs(cons)
        if !_plate_depends_on(value, index_aliases)
            push!(kept, key => value)
        elseif qual(value) === :data
            push!(hoist, key => value)
        else
            error(
                "plate: cell `", f, "`'s `", key, "=` constraint depends on the plate's ",
                "per-cell position AND on a parameter, so it cannot be materialised over ",
                "the outer axis as `transformed data` (Stan requires a promoted ",
                "constraint to be data-computable). Make the `", key, "` data-only, or ",
                "declare `", f, "` at model scope."
            )
        end
    end
    ((; kept...), hoist)
end

# D2b: materialise each index-dependent, DATA-qualified cell constraint over the
# plate's outer axis into a `transformed data` vector, then reference that carrier
# by name on the promoted declaration. Mirrors the ragged flat-memory emission — a
# bare carrier decl plus a data `for` loop that fills it — so `distribute!` routes
# the carrier to `transformed data` ahead of the `parameters` block that names it.
# Re-tracing the constraint's raw expression inside the fill loop rebinds the plate
# index (`idxs[1]`) the loop introduces, exactly as the ragged sizing loop rebinds
# it for `plan.size_expr`. Scope (MVP): one outer axis and a scalar cell (promoted
# to `vector[outer]`, so a `vector[outer]` carrier aligns elementwise) — the
# submodel and non-scalar cases stay a loud error at the call site. Returns the
# merged constraint NamedTuple (kept + carrier references).
# A loop that starts past 1 stores its first cell at 1 (`position`), in storage of `size` cells. A bound
# that reads a value of the cell is filled after the loop that computes it (`_plate_bound_fill!`).
_plate_hoist_cell_constraints!(f, T::StanType, kept, hoist, idxs, outer_dims, id; lo, size, position, cell_names,
        info, pending, deferred) = begin
    length(outer_dims) == 1 || error(
        "plate: hoisting an index-dependent constraint on `", f, "` currently requires ",
        "a one-dimensional `outer`; got ", length(outer_dims), " axes."
    )
    _plate_cell_shape(T, f) === :scalar || error(
        "plate: index-dependent constraint on non-scalar cell `", f, "` is not supported ",
        "yet — use a scalar cell, or declare `", f, "` at model scope."
    )
    outer = outer_dims[1]
    idx = idxs[1]
    out = Pair{Symbol,Any}[k => v for (k, v) in pairs(kept)]
    for (key, value) in hoist
        center_type(value) <: types.int && error(
            "plate: index-dependent `", key, "=` constraint on `", f, "` resolves to an ",
            "integer expression; only real-valued constraint hoisting is supported."
        )
        carrier = Symbol(f, :__pl_, key, :_, id)
        _emit!(pending, :($carrier :: vector[$size]); info)
        fill_loop = Expr(
            :for,
            Expr(:(=), idx, :($lo:$outer)),
            Expr(:block, :($carrier[$position] = $(expr(value)))),
        )
        _plate_bound_fill!(carrier, fill_loop, (value,), cell_names; info, pending, deferred)
        push!(out, key => info[carrier])
    end
    (; out...)
end

# Merge promoted constraints into an already-emitted declaration, mirroring the
# tail of `forward!(::DeclExpr)`: re-key on the RAW name `f` so a SubModel's
# `setindex!` flattens it exactly once, then put the stored value back into the
# declaration AST so later passes look the binding up under the same name.
_plate_constrain_decl(f, x, cons; info) = begin
    isempty(cons) && return x
    d = expr(x)
    info[f] = StanExpr(f, remake(type(d.args[1]); cons...))
    _trace_stan_expr(remake(d, info[f]), info)
end

_plate_cell_index(f, T::StanType, idxs) = begin
    isempty(idxs) && error("plate: internal error — missing outer indices for `$f`.")
    shape = _plate_cell_shape(T, f)
    if shape === :scalar
        length(idxs) == 1 && return Expr(:ref, f, idxs[1])
        indices = Any[idxs[3:end]...; idxs[1]; idxs[2]]
        return Expr(:ref, f, indices...)
    end
    # A native-constrained `array[N…] <ct>[K]` cell is indexed by its plate axes
    # as a whole element (`cell[g]`); the plain-vector matrix packing takes a
    # column (`cell[:, g]`) instead. A fixed `array[N…] int[K]` cell and an
    # `array[N…] matrix[R, C]` cell likewise read back as a whole element.
    shape in (:constrained_vector, :constrained_matrix, :array_vector, :int_array, :matrix, :tuple) &&
        return Expr(:ref, f, idxs...)
    Expr(:ref, f, _plate_column_index(idxs)...)
end
_plate_column_index(idxs) = Any[idxs[2:end]...; Symbol(":"); idxs[1]]
# Coordinate `i` of a vector cell: its accessor with the free `:` slot set to `i`
# (`f[:, j]` ⇒ `f[i, j]`).
_plate_cell_coordinate(f, T::StanType, idxs, i) = begin
    ref = _plate_cell_index(f, T, idxs)
    Expr(:ref, f, Any[a === Symbol(":") ? i : a for a in ref.args[2:end]]...)
end

# An isolated copy of the tracing `info`, MIRRORING its structure so bindings
# land in throwaway storage: a StanModel copies its `vars`; a SubModel copies its
# `locals` AND recursively probes its parent, so a fresh binding created inside a
# submodel-scoped plate flattens into the probe-ROOT the same way it will at emit
# time (`t_z`), without polluting the real parent's vars. `blocks` stay SHARED —
# `forward!` only binds vars + returns canonical; block routing is a later pass.
_plate_probe(info::StanModel) =
    StanModel((; meta(info)..., plate_probe=true), copy(vars(info)), blocks(info))
# Whether `info` is traced inside a compiler-owned loop around it: an enclosing
# loop's emit trace (its promotion context) or its discovery probe (a probe model).
_plate_in_enclosing_loop(info) = _plate_context(info) !== nothing || _in_plate_probe(info)
_in_plate_probe(info::Union{StanModel,SubModel}) = get(meta(_plate_root_info(info)), :plate_probe, false)
_in_plate_probe(_) = false
_plate_probe(info::SubModel) = SubModel(_plate_probe(parent(info)), name(info), copy(locals(info)), info.taken)
_plate_hide_flat!(probe::StanModel, owner) =
    foreach(k -> delete!(vars(probe), k), [k for (k, v) in pairs(vars(probe)) if _plate_flat_owner(v) === owner])
_plate_hide_flat!(probe::SubModel, owner) = begin
    foreach(k -> delete!(locals(probe), k), [k for (k, v) in pairs(locals(probe)) if _plate_flat_owner(v) === owner])
    _plate_hide_flat!(parent(probe), owner)
end

# Per-cell input accessor for a positional plate iterable. A DENSE iterable slices
# with ordinary `it[idxs...]` (scalar element or dense sub-slice). A CERTIFIED
# RAGGED carrier — nested-vector data, which `stan_type` now mints as a nominal
# `RaggedVector` (a subtype of `ntup`) with `(mem, ends)` fields (the same
# certification `_ragged_group_arg` slices on) — is instead sliced INLINE here into
# its per-group `vector` view, mirroring the ragged OUTPUT accessor
# `mem[ragged_start(ends,i):ragged_end(ends,i)]`. That lets a ragged observed slice
# feed a typed `vector[k]` called cell. Since 197f5be the data ALSO carries the
# nominal tag, so a bare `it[idx]` would route through `getindex_RaggedVector` and
# yield the same group vector — the inline form is kept to avoid a per-cell UDF call
# and to match emit-time `input_subst`. Ragged input is only recognised for a 1-D
# `outer` (single index), matching the ragged-cell scope.
_plate_iterable_type(it::Symbol, info) = it in keys(info) ? type(info[it]) : nothing
_plate_iterable_type(it, info) = nothing
_plate_is_ragged_iterable(::Nothing) = false
_plate_is_ragged_iterable(T::StanType) =
    center_type(T) <: types.ntup && keys(T.info.arg_types) == (:mem, :ends)
_plate_input_accessor(it, idxs, info) = begin
    if _plate_range_end(it) !== nothing
        length(idxs) == 1 || error("plate: the range `", _plate_spelling(it), "` has one axis, but `outer` has ", length(idxs), ".")
        return only(idxs)
    end
    T = _plate_iterable_type(it, info)
    (length(idxs) == 1 && _plate_is_ragged_iterable(T)) || return Expr(:ref, it, idxs...)
    # Group `e` of a NestedRaggedVector (`y = x[e]`): `y[i]` reads `x`'s own tables
    # (builtin.jl), the same `mem[ragged_start(ends, k):ragged_end(ends, k)]` slice.
    haskey(T.info, :nested_ragged_group) && return Expr(:ref, it, idxs...)
    idx = only(idxs)
    _ragged_span(:($it.mem), :($it.ends), idx)
end

# Trace-time positional-length validation (snag slic-plate-with-94c68761). Every
# positional iterable is indexed by the SAME loop indices (`a_k ⇒ iter_k[i…]`),
# so a positional whose length provably differs from its outer axis — or from a
# sibling positional — is ill-typed: today cell `g` silently reads element `g`
# of the longer vector (BRM's `gr()` plate read ROW strata instead of GROUP
# strata, posterior off by 0.0033 with no warning), while a shorter one emits a
# Stan runtime out-of-bounds. Each side resolves to a concrete Integer from
# traced type `value`s (data sizes carry them); the check errors on PROVEN
# mismatch only — an unresolvable side (a `length(X)`/`cols(X)` outer, a
# parameter iterable, a scalar, a tuple, an unrecognized view) keeps today's
# behavior instead of risking a false positive.
_plate_length_value(x::Integer) = x isa Bool ? nothing : Int(x)
_plate_length_value(x::StanExpr) = _plate_length_value(type(x))
_plate_length_value(T::StanType) = begin
    haskey(info(T), :value) || return nothing
    _plate_length_value(info(T).value)
end
_plate_length_value(x) = nothing
_plate_as_canonical(it::CanonicalExpr) = it
_plate_as_canonical(it) = canonical(it)
_plate_probe_forward(d, probe) = begin
    fwd = try
        forward!(_plate_as_canonical(d); info=probe)
    catch
        return nothing
    end
    fwd isa StanExpr ? fwd : nothing
end
_plate_probe_length(d, probe) = begin
    fwd = _plate_probe_forward(d, probe)
    fwd === nothing ? nothing : _plate_length_value(fwd)
end
_plate_probe_iterable_type(it, probe) = begin
    fwd = _plate_probe_forward(it, probe)
    fwd !== nothing && type(fwd) isa StanType ? type(fwd) : nothing
end
_plate_arg_type(T::StanType, key) = begin
    haskey(info(T), :arg_types) || return nothing
    at = info(T).arg_types
    at isa NamedTuple || return nothing
    haskey(at, key) || return nothing
    at[key]
end
# Per-axis declared sizes of a whole-forwarded positional, in outer-axis order,
# as `(size, unit)` with `size === nothing` when unresolvable. Dense containers
# read `stan_size`; a certified ragged carrier counts its `ends` (one entry per
# group, 1-D only, matching `_plate_input_accessor`'s ragged scope), and so does
# a `RaggedMatrix` (one matrix per group, read through its getindex); a
# `NestedRaggedVector` counts its outer `groups` (one RaggedVector per cell);
# EachCol/EachRow count the wrapped matrix's columns/rows. Anything else
# (scalars — already loud downstream — tuples, closures, unrecognized views)
# yields no sizes and stays unchecked. `_plate_iterable_lengths` resolves them to
# values.
_plate_iterable_sizes(T::StanType) = begin
    if _plate_is_ragged_iterable(T) || center_type(T) <: RaggedMatrix
        ends = _plate_arg_type(T, :ends)
        n = ends isa StanType && !isempty(stan_size(ends)) ? stan_size(ends)[1] : nothing
        return Any[(n, "groups")]
    end
    if center_type(T) <: NestedRaggedVector
        groups = _plate_arg_type(T, :groups)
        n = groups isa StanType && !isempty(stan_size(groups)) ? stan_size(groups)[1] : nothing
        return Any[(n, "groups")]
    end
    if center_type(T) <: builtin.EachCol
        X = _plate_arg_type(T, :X)
        n = X isa StanType && length(stan_size(X)) >= 2 ? stan_size(X)[2] : nothing
        return Any[(n, "columns")]
    end
    if center_type(T) <: builtin.EachRow
        X = _plate_arg_type(T, :X)
        n = X isa StanType && !isempty(stan_size(X)) ? stan_size(X)[1] : nothing
        return Any[(n, "rows")]
    end
    Any[(s, "length") for s in stan_size(T)]
end
_plate_iterable_lengths(T::StanType) =
    Any[(_plate_length_value(s), unit) for (s, unit) in _plate_iterable_sizes(T)]
# The end of a plate iterable `1:n` or `eachindex(x)`, and `nothing` for a
# container. Its elements are the plate's own indices: Stan has no range value to
# take them from. It must start at 1, as in the `for` form.
_plate_range_end(it) = begin
    c = _plate_as_canonical(it)
    isexpr(c, :eachindex) && length(c.args) == 1 && return :(length($(only(c.args))))
    isexpr(c, :(:)) || return nothing
    length(c.args) == 2 && first(c.args) == 1 || error(
        "plate: a plate iterates a full `1:N` range (got `", join(_plate_spelling.(c.args), ":"),
        "`). Write `1:N` and compute the element from the cell index.")
    last(c.args)
end
_plate_iterable_count(it; info) = begin
    n = _plate_range_end(it)
    _plate_data_count(n === nothing ? :(length($it)) : n; info)
end
# A plate count read off a container — `length(x)`: the do-form's count without
# `outer`, `eachindex(x)`, a container clause `@plate for v in x` — sizes every
# top-level declaration and transformed-data index table the plate emits, and
# Stan admits only data there. For a parameter `lev::vector[n]`, `length(lev)`
# emits `num_elements(lev)`: a non-data size in `parameters`, out of scope in
# `transformed data` (snag `per-cell-scan-le-8b202289`). Its declared count `n`
# is data and equal, so the count is spelled by it, and so is the first one of an
# array of vectors `vector[n, k]`. A data `length(x)`, and any other `x` without
# exactly one declared axis, keep the spelling as written.
_plate_data_count(d; info) = begin
    c = _plate_as_canonical(d)
    (isexpr(c, :length) && length(c.args) == 1) || return d
    _with_trace_state(info, :inline_pending, Any[]) do
        probe = _plate_probe(info)
        n = _plate_probe_forward(c, probe)
        (n === nothing || qual(n) === :data) && return d
        T = _plate_probe_iterable_type(only(c.args), probe)
        T === nothing && return d
        sizes = _plate_iterable_sizes(T)
        length(sizes) == 1 || _is_vector_array(T) && l_ndim(T) == 1 || return d
        s = first(first(sizes))
        s !== nothing && qual(s) === :data ? s : d
    end
end
# Error-message spelling for iterable/outer expressions: `string` on a canonical
# call renders its mangled Stan name (`length_K(K)`), so unwrap the two shapes
# that reach here — indexing and calls — back to readable Julia.
_plate_spelling(it::Symbol) = string(it)
_plate_spelling(it::Number) = string(it)
_plate_spelling(it::StanExpr) = _plate_spelling(expr(it))     # a declared count (`_plate_data_count`)
_plate_spelling(it::CanonicalExprV{:getindex}) = string(
    _plate_spelling(it.args[1]), "[", join(_plate_spelling.(it.args[2:end]), ", "), "]",
)
_plate_spelling(it::CanonicalExpr) =
    string(head(it), "(", join(_plate_spelling.(it.args), ", "), ")")
_plate_spelling(it::Expr) =
    it.head === :ref && !isempty(it.args) ? string(
        string(it.args[1]), "[", join(string.(it.args[2:end]), ", "), "]",
    ) : string(it)
_plate_spelling(it) = string(it)
_plate_probe_lengths(it, probe) = begin
    n = _plate_range_end(it)
    n === nothing || return Any[(_plate_probe_length(n, probe), "length")]
    T = _plate_probe_iterable_type(it, probe)
    T === nothing ? Any[] : _plate_iterable_lengths(T)
end
_plate_outer_spelling(outer_dims) = string(
    "outer=(",
    join(_plate_spelling.(outer_dims), ", "),
    length(outer_dims) == 1 ? ",)" : ")",
)
_plate_length_mismatch(rv, outer_dims, j, first, second) = begin
    who = rv === nothing ? "plate" : "plate `$rv`"
    ax = length(outer_dims) == 1 ? "" : " (axis $j)"
    tail = (first.outer || second.outer) ?
        "cell `i` reads element `i`, so the positional cannot supply these cells. Fix the iterable or `outer` so the lengths agree." :
        "every positional is indexed by the same cell index. Pass same-length iterables or an explicit `outer`."
    string(who, ": ", first.desc, ", but ", second.desc, ax, " — ", tail)
end
# Compare every positional's per-axis lengths against its outer axis and
# against its siblings, in an isolated probe (the `_plate_discover` pattern:
# copy the vars, isolate the pending buffer, discard the probe). The first
# resolved side per axis is the reference; a later resolved side that disagrees
# is a proven mismatch. A side that fails to forward (an already-broken
# iterable/outer) is skipped — the real trace reports that genuine error.
_plate_check_iterable_lengths(rv, params, iterables, outer_dims; info) = begin
    isempty(iterables) && return nothing
    _with_trace_state(info, :inline_pending, Any[]) do
        probe = _plate_probe(info)
        outer = _plate_outer_spelling(outer_dims)
        refs = Dict{Int,Any}()
        for (j, d) in enumerate(outer_dims)
            m = _plate_probe_length(d, probe)
            m === nothing && continue
            refs[j] = (; len=m, outer=true, desc=string("`", outer, "` needs ", m, " cells"))
        end
        for (a, it) in zip(params, iterables)
            for (j, (n, unit)) in enumerate(_plate_probe_lengths(it, probe))
                j > length(outer_dims) && break
                n === nothing && continue
                side = (; len=n, outer=false, desc=string(
                    "positional `", _plate_spelling(it), "` (param `", a, "`) has ",
                    unit == "length" ? "length $n" : "$n $unit",
                ))
                if haskey(refs, j)
                    first = refs[j]
                    first.len == n && continue
                    error(_plate_length_mismatch(rv, outer_dims, j, first, side))
                end
                refs[j] = side
            end
        end
    end
    nothing
end

# ── Loop-invariant code motion (LICM) over the plate cell body ───────────────
# The cell body is emitted INSIDE the compiler-owned `for` loop, so every
# subexpression that does not depend on the cell — `diag_pre_multiply(tau, L)`,
# `rep_vector(0.0, K)` — is recomputed and AD-taped `prod(outer)` times per
# gradient evaluation. Measured on a BRM correlated-random-effect block
# (`n_groups=1000`, `K=5`, identical posterior, dlp=0): 743 us/grad with the
# scale written inline in the cell body vs 408 us/grad with the SAME scale bound
# to a local before the plate — 1.82x, purely from where the emitter put it
# (snag benchmarked-brm-20aa0361). The emitter already emits the right thing for
# the hand-hoisted spelling, so this pass performs that binding automatically
# and every plate author stops having to know the trick.
#
#   PASS A lifts a whole cell-body ASSIGNMENT whose RHS is cell-invariant out of
#          the loop entirely, so its LHS becomes one shared value instead of a
#          promoted per-cell collection plus a fill loop.
#   PASS B replaces each MAXIMAL cell-invariant CALL subexpression that survives
#          Pass A with a compiler-owned local bound before the loop. Identical
#          expressions share one local.
#
# Two independent gates decide hoistability and BOTH must pass, so the error is
# always "declined to hoist" (emit exactly as before), never "hoisted something
# that was per-cell":
#   1. SYNTACTIC INVARIANCE — the expression mentions no loop index, no do-block
#      parameter and no name the cell body itself binds. Symbol collection
#      deliberately over-approximates (callee names and keyword labels count), so
#      it can only ever be too strict.
#   2. A PROBE TRACE in a throwaway copy of `info` (`_plate_probe` — the same
#      isolation `_plate_discover` uses) that must resolve WITHOUT creating any
#      binding, WITHOUT queueing any pending statement, and must yield a plain
#      declarable Stan value. That single gate is what keeps a `~`-bearing @slic
#      submodel call — whose per-cell parameters must NOT collapse to shared ones
#      — and an inline UDF that hoists its own statements out of this pass,
#      without it having to recognise either shape syntactically.
# `~` statements are never lifted by LICM: only the ARGUMENTS of the distribution
# call are eligible. A later, separate plate pass may vectorise one whole direct
# multivariate sample after discovery has proved its cell type.
_plate_is_invariant(x, varying) =
    isdisjoint(_syntax_names(x, true), varying) && !_plate_mentions_rng(x)
# A random draw is never cell-invariant, whatever its arguments read: lifting
# `normal_rng(mu0, 1.0)` out of the loop would turn one independent draw per cell
# into a single shared draw (snag `rng-draw-read-by-9ad81a23`). Deterministic
# arguments of the draw remain eligible on their own. So is a dotted draw
# `normal_rng.(mu, s)`, and a draw passed to an element loop (`jbroadcasted(normal_rng, …)`).
_plate_mentions_rng(_) = false
_plate_mentions_rng(x::Expr) =
    ((x.head === :call || _is_dotted_call(x)) && any(_is_rng_callee, x.args)) || any(_plate_mentions_rng, x.args)

# Only a CALL with at least one binding-mentioning argument is worth lifting: a
# bare symbol or literal costs nothing per cell, an index into a shared value
# would become an AD-tracked copy, and a pure constant fold saves nothing.
# `:`/`~`/`&&`/`||` are syntax or statements, not Stan values.
_plate_mentions_binding(::Symbol) = true
_plate_mentions_binding(::GlobalRef) = true
_plate_mentions_binding(x::Expr) = any(_plate_mentions_binding, x.args)
_plate_mentions_binding(_) = false
_plate_hoist_callee_ok(f::Symbol) = !(f in (:~, :(:), :(=), :&&, :||))
_plate_hoist_callee_ok(f::GlobalRef) = _plate_hoist_callee_ok(f.name)
_plate_hoist_callee_ok(_) = false
_plate_is_hoist_candidate(x) =
    x isa Expr && x.head === :call && length(x.args) >= 2 &&
    _plate_hoist_callee_ok(x.args[1]) &&
    any(_plate_mentions_binding, @view x.args[2:end])

# A hoisted local is DECLARED at model scope, so its value must have a plain
# declarable center. Constrained centers are excluded deliberately: emitting
# `simplex[K] tmp = <expr>;` in `transformed parameters` adds a Stan VALIDATION
# the inline expression never paid, which could reject a draw the model used to
# accept — a hoist must not change what the posterior admits.
_plate_hoistable_center(T) = T === types.int || T === types.bool || T === types.real ||
    T === types.vector || T === types.row_vector || T === types.matrix
_plate_probe_hoistable(e; info) = _with_trace_state(info, :inline_pending, Any[]) do
    probe = _plate_probe(info)
    root = _plate_root_info(probe)
    before = Set(keys(root))
    # A candidate that does not resolve standalone (it reached a cell-local the
    # syntactic gate could not see, or it is not a value at all) is simply NOT
    # hoisted. That is the expected, survivable outcome of a probe — the
    # expression is then emitted verbatim, exactly as before this pass existed —
    # not a swallowed bug.
    v = try
        forward!(canonical(e); info=probe)
    catch
        return false
    end
    isempty(_get_inline_pending(info)) || return false
    Set(keys(root)) == before || return false
    v isa StanExpr || return false
    _plate_hoistable_center(center_type(v))
end

# A nested loop is traced twice, in its enclosing loop's discovery probe and in that
# loop's emit trace, and both must lift the same values: the enclosing loop stores
# one value per cell of its own for a binding that the probe lifted, and one per round
# of the nested loop for any other. In the emit trace such a binding is bound already,
# as the enclosing loop's cell, and the trace's `hoisted` table says that it was lifted.
_plate_lifted_by_probe(name; info) = begin
    entry = _plate_context_entry(name; info)
    entry !== nothing && haskey(_trace_field(info, :hoisted), entry.global_name)
end

# Emits each lifted binding into `info` + `pending` (so it lands before the loop
# in the enclosing block) and returns the rewritten `(body_stmts, ret_expr)`.
# Runs BEFORE `_plate_discover`, so a lifted name is already in `info` when
# discovery snapshots `before` and is therefore never promoted to a cell.
_plate_hoist_invariants(body_stmts, ret_expr, rv, params, idxs; info, keep=Set{Symbol}()) = begin
    pending = _get_inline_pending(info)
    varying = Set{Symbol}(idxs)
    union!(varying, params)
    for s in body_stmts
        r = _lhs_root(_stmt_lhs(s))
        r === nothing || push!(varying, r)
    end
    # What a round changes shows only in the traced loop (`_changed_in_loop`). A value that reads it
    # stays in the loop when the model is traced again.
    hoisted, in_loop = _trace_field(info, :hoisted), _trace_field(info, :in_loop, ())
    stays(e) = (rv, e) in in_loop
    emit_hoist!(s) = begin
        name = _assigned_name(_emit!(pending, s; info))
        hoisted === nothing || (hoisted[name] = (rv, s.args[2]))
    end

    # PASS A — lift whole cell-invariant assignments. Restricted to an UNTYPED
    # Symbol LHS: a typed `S::matrix[K,K] = …` would have to re-trace through the
    # ordinary model-scope declaration path the probe never exercised, and
    # declining costs only the optimisation.
    kept = Any[]
    for s in body_stmts
        name = (s isa Expr && s.head === :(=) && s.args[1] isa Symbol) ? s.args[1] : nothing
        # `keep`: the sugar's model-scope arrays (`y[i] = f(shared)` desugars to a
        # bare `y = …`) — the user declared an array, so never lift them to a scalar.
        if name !== nothing && (!(name in keys(info)) || _plate_lifted_by_probe(name; info)) &&
            !(name in keep) && !stays(s.args[2]) &&
            _plate_is_invariant(s.args[2], varying) && _plate_probe_hoistable(s.args[2]; info)
            emit_hoist!(s)
            delete!(varying, name)
        else
            push!(kept, s)
        end
    end
    body_stmts = kept

    # PASS B — maximal invariant call subexpressions.
    cache = Dict{Any,Symbol}()
    n = Ref(0)
    hoist!(e) = begin
        haskey(cache, e) && return cache[e]
        (_plate_is_hoist_candidate(e) && !stays(e) && _plate_is_invariant(e, varying) &&
            _plate_probe_hoistable(e; info)) || return nothing
        n[] += 1
        # Named after the loop's namespace, never a trace id: a nested loop is
        # traced twice and must choose the same names both times. Two loops
        # sharing a namespace get numbered names (`_plate_fresh_name!`).
        name = _plate_fresh_name!(Symbol(rv, :__pl_inv, n[]), (); info)
        emit_hoist!(Expr(:(=), name, e))
        cache[e] = name
    end
    # A lag read of an enclosing `@scan`'s carried array (`z[s - 1]` in a loop
    # nested in that scan) is the bare `z` in the scan's discovery probe
    # (`probe_transform`), so nothing inside it is lifted there. Lifting its
    # index here, in the emit trace, would bind a name the enclosing loop never
    # discovered, so never stores: a local of one block's copy of the loop.
    enclosing_lag(e) = e isa Expr && e.head === :ref && e.args[1] isa Symbol &&
        info isa Union{StanModel,SubModel} &&
        _scan_carried_in_context(_plate_global_name(info, e.args[1]); info)
    walk(e) = begin
        h = hoist!(e)
        h === nothing || return h
        e isa Expr || return e
        enclosing_lag(e) && return e
        Expr(e.head, Any[walk(a) for a in e.args]...)
    end
    # A distribution call and a void call at statement position ARE the effect —
    # descend into their arguments only, never lift the call itself.
    walk_call_args(e) = (e isa Expr && e.head === :call && length(e.args) >= 2) ?
        Expr(:call, e.args[1], Any[walk(a) for a in @view e.args[2:end]]...) : e
    rewrite(s) =
        if _is_tilde_stmt(s)
            Expr(:call, :~, s.args[2], walk_call_args(s.args[3]))
        elseif s isa Expr && s.head === :(=)
            Expr(:(=), s.args[1], walk(s.args[2]))
        elseif s isa Expr && s.head === :call
            walk_call_args(s)
        else
            s
        end

    (Any[rewrite(s) for s in body_stmts], walk(ret_expr))
end

# Stan's multivariate vector families accept an `array[] vector` outcome and
# evaluate the whole batch in one lpdf call. That matters beyond ordinary loop
# overhead: `multi_normal_cholesky` factors/log-determinants its shared scale once
# for the vectorised call, but once PER CELL when emitted inside the plate loop.
# Keep this allow-list semantic and dispatch-based: a family joins only after its
# Stan signature is known to accept an array of vectors.
_plate_array_vectorizable(::Val) = false
_plate_array_vectorizable(::Val{:multi_normal}) = true
_plate_array_vectorizable(::Val{:multi_normal_prec}) = true
_plate_array_vectorizable(::Val{:multi_normal_cholesky}) = true
_plate_array_vectorizable(::Val{:multi_student_t}) = true
_plate_array_vectorizable(::Val{:multi_student_t_cholesky}) = true
_plate_array_vectorizable(f::Symbol) = _plate_array_vectorizable(Val(f))
_plate_array_vectorizable(f::GlobalRef) = _plate_array_vectorizable(f.name)
_plate_array_vectorizable(_) = false

# Recognise the deliberately narrow, semantics-preserving case:
#
#     cell::vector[K] ~ multi_*(shared_args...)
#     cell
#
# The sample must be the whole effective body, its value must be returned
# unchanged, its arguments must not mention a cell index/input, and discovery
# must have classified it as a fixed plain-vector PARAMETER. Generated-quantity
# sampling stays looped because Stan's multivariate RNGs return one vector, not a
# vectorised array. One outer axis is the only representation covered here.
_plate_vectorized_sample(body_stmts, ret_expr, params, idxs, outer, cell_types; info) = begin
    length(body_stmts) == 1 || return nothing
    length(outer) == 1 || return nothing
    stmt = only(body_stmts)
    _is_tilde_stmt(stmt) || return nothing
    fresh_info = _plate_fresh_info(stmt)
    fresh_info === nothing && return nothing
    local_name = fresh_info[1]
    ret_expr === local_name || return nothing
    rhs = stmt.args[3]
    (rhs isa Expr && rhs.head === :call && !isempty(rhs.args) &&
        _plate_array_vectorizable(rhs.args[1])) || return nothing

    varying = Set{Symbol}(idxs)
    union!(varying, params)
    push!(varying, local_name)
    _plate_is_invariant(rhs, varying) || return nothing

    global_name = _plate_global_name(info, local_name)
    T = get(cell_types, global_name, nothing)
    T isa StanType || return nothing
    center_type(T) === types.vector || return nothing
    stan_ndim(T) == 1 || return nothing
    qual(T) === :parameter || return nothing
    cv(T) && return nothing
    (; local_name, global_name, rhs, cell_type=T)
end

# `vector[N,K]` in SLIC's type notation renders as `array[N] vector[K]` (the
# vector center owns the final/right dimension; preceding dimensions are Stan
# array dimensions). Only the fresh sampled carrier uses this layout. The public
# plate result remains `matrix[K,N]`, and the ordinary result-fill loop preserves
# the existing API and downstream indexing.
_plate_vectorized_outer_decl(f, T::StanType, outer) = begin
    K = only(stan_size(T))
    Expr(:(::), f, _plate_type_expr(:vector, Any[outer...; K]))
end

_plate_emit_vectorized_sample!(candidate, outer, index_aliases; info) = begin
    root = _plate_root_info(info)
    rhs = _with_trace_state(info, :plate_context, nothing) do
        forward!(canonical(candidate.rhs); info)
    end
    rhs isa StanExpr || error(
        "plate: internal error — vectorised distribution did not resolve to a Stan value."
    )
    cv(rhs) && error(
        "plate: internal error — generated-quantity sampling reached the vectorised-prior path."
    )

    # Forwarding the declaration installs the exact outer array type in root
    # scope. The sampling expression itself later contributes that LHS to the
    # parameters block, so the standalone declaration node is intentionally not
    # queued as a second statement.
    emitted_decl = forward!(
        canonical(_plate_vectorized_outer_decl(
            candidate.global_name, candidate.cell_type, outer,
        ));
        info=root,
    )
    cons, hoist = _plate_promoted_constraints(
        candidate.global_name, candidate.cell_type, index_aliases,
    )
    isempty(hoist) || error(
        "plate: an index-dependent `", first(first(hoist)), "=` constraint on the ",
        "vectorised multivariate cell `", candidate.global_name, "` is not supported — ",
        "its promoted declaration is a whole-array sample; declare `",
        candidate.global_name, "` at model scope."
    )
    _plate_constrain_decl(candidate.global_name, emitted_decl, cons; info=root)
    root[candidate.global_name] = remake(
        root[candidate.global_name]; decl_role=:sampled, qual=:parameter, cv=false,
    )
    CanonicalExpr(:(~), root[candidate.global_name], rhs)
end

# TRACE-THEN-PROMOTE discovery (rework, decision 1vujeta): trace the do-block
# body ONCE in an ISOLATED probe scope to discover the fresh params/vars the body
# creates AND their per-cell types — INCLUDING submodel-internal ones (a submodel
# embeds via `SubModel`, flattening `t_z`/`t` into the probe's vars). Fresh names
# are collected in the probe ROOT (global) namespace so a plate nested inside a
# called `@slic` submodel discovers each cell under the SAME flattened name the
# emit-time promotion context (`_plate_global_name`) will look it up by. For a
# top-level plate the probe root IS the probe, so the global names equal the local
# ones. `pending` is isolated in its own trace-context slot; nothing is emitted and the
# probe is discarded. Returns (fresh::Vector{Pair{Symbol,StanType}} in body order
# keyed by global name, ret_type).
_plate_size_defs!(defs, x) = nothing
_plate_size_defs!(defs, x::BlockExpr) = foreach(a -> _plate_size_defs!(defs, a), x.args)
_plate_size_defs!(defs, x::AssignmentExpr) = begin
    lhs, rhs = x.args
    lhs isa StanExpr && expr(lhs) isa Symbol && (defs[expr(lhs)] = rhs)
    nothing
end

# The first name without a single definition (`nothing` in `table`) that a size goes with.
_changing_count(x, table, seen=()) = nothing
_changing_count(x::StanType, table, seen=()) = _changing_count((stan_size(x), get(info(x), :arg_types, ())), table, seen)
_changing_count(x::StanExpr, table, seen=()) = _changing_count(expr(x), table, seen)
_changing_count(x::CanonicalExpr, table, seen=()) = _changing_count(x.args, table, seen)
_changing_count(xs::Union{Tuple,NamedTuple,AbstractVector}, table, seen=()) = begin
    for x in xs
        n = _changing_count(x, table, seen)
        n === nothing || return n
    end
end
_changing_count(x::Symbol, table, seen=()) = begin
    (x in seen || !haskey(table, x)) && return nothing
    table[x] === nothing ? x : _changing_count(expr(table[x]), table, (seen..., x))
end

_plate_discover(body_stmts, ret_expr, params, iterables, idxs; info::Union{StanModel,SubModel}, hide_owner=nothing, nested=Set{Symbol}()) =
    _plate_discard_probe_names(info) do; _with_trace_state(info, :inline_pending, Any[]) do; _with_trace_state(
            info, :plate_context, isempty(nested) ? _plate_context(info) : _plate_hide_cells(_plate_context(info), nested)) do
        probe = _plate_probe(info)
        root = _plate_root_info(probe)
        # A nested plate's own flattened storage is already bound in its emit
        # trace; its cells are fresh to its own discovery all the same.
        hide_owner === nothing || _plate_hide_flat!(probe, hide_owner)
        # Nor are the cells of a submodel that a nested loop calls (`_plate_nested_cells`).
        foreach(g -> delete!(vars(root), g), nested)
        before = Set(keys(root))
        for idx in idxs
            probe[idx] = StanExpr(idx, StanType(types.int; qual=:data))
        end
        if isempty(iterables)
            for (param, idx) in zip(params, idxs)
                # The do-block parameter is an alias for this plate axis, not a
                # distinct Stan variable. Preserve that alias in discovered size
                # expressions (`K[g]` becomes `K[plate_i]`) so ragged dependency
                # analysis sees the same index that emit-time substitution uses.
                # A submodel binds the parameter to the index's flattened name
                # rather than flattening the parameter into a name of its own.
                probe isa SubModel ? _plate_bind_local!(probe, param, probe[idx]) :
                    (probe[param] = StanExpr(idx, StanType(types.int; qual=:data)))
            end
        else
            for (a, it) in zip(params, iterables)
                # Bind the do-block param to its per-cell accessor EXPR (not a bare
                # symbol), mirroring the iterable-free `probe[param] = StanExpr(idx, …)`
                # aliasing above. A fresh cell whose size indexes THROUGH this param —
                # e.g. `z::vector[K[g]]` with `g` an index into positional `groups` —
                # then carries the loop-index dependence into discovered size
                # expressions (`K[g]` ⇒ `K[groups[plate_i]]`), so
                # `_plate_is_ragged_cell` classifies it ragged instead of emitting a
                # dense `matrix[K[g], N]` decl that references the out-of-scope `g`.
                # The expr matches emit-time `input_subst`, keeping the two traces
                # consistent (same invariant the iterable-free branch relies on).
                probe[a] = forward!(canonical(_plate_input_accessor(it, idxs, info)); info=probe)
            end
        end
        # A UDF's symbolic return size can name a plate-local argument alias.
        # Keep each pre-trace binding as a terminal, then resolve fresh `=`
        # definitions in the traced body before their sizes escape the cell.
        # The emitted body still uses the author's aliases; only inferred sizes
        # are expressed through the sliced inputs and plate index.
        size_table = OrderedDict{Symbol,Any}()
        caller_syms = Set{Symbol}()
        for k in keys(probe)
            v = probe[k]
            v isa StanExpr && (size_table[k] = v)
            _return_size_harvest!(caller_syms, v)
        end
        # A binding whose value reads the caller name it shadows (a submodel
        # keyword `at = at[e]`): the trace substitutes the value wherever the
        # local is read, so that name in a size is the caller's, already in
        # emission form.
        for (k, v) in collect(size_table)
            expr(v) === k && continue
            k in _return_size_harvest!(Set{Symbol}(), v) && (size_table[k] = StanExpr(k, StanType(types.int)))
        end
        for s in caller_syms
            haskey(size_table, s) || (size_table[s] = StanExpr(s, StanType(types.int)))
        end
        # Trace as a BLOCK (not per-statement) so submodel embedding binds its
        # flattened result the same way the real model-body trace does.
        traced = isempty(body_stmts) ? nothing :
            forward!(canonical(Expr(:block, body_stmts...)); info=probe)
        defs = OrderedDict{Symbol,Any}()
        if traced !== nothing
            _plate_size_defs!(defs, traced)
            # A count that changes, as in `if x < 2; n += 1; end`, has no single definition.
            for w in _written_entries(traced)
                haskey(defs, w.name) && center_type(type(root[w.name])) <: types.int && (defs[w.name] = nothing)
            end
        end
        merge!(size_table, defs)
        # A nested plate's flattened tables are declared at the root before this
        # loop (`_forward_flat_nested!`): a size may name them as they are.
        for k in keys(root)
            k isa Symbol && expr(root[k]) === k && _plate_flat_owner(root[k]) !== nothing &&
                (size_table[k] = StanExpr(k, StanType(types.int)))
        end
        # The annotated-loop sugar has no collected result (`ret_expr === nothing`).
        ret = ret_expr === nothing ? nothing : forward!(canonical(ret_expr); info=probe)
        # idx/param helper bindings flatten to their global names in the root; skip
        # those (and everything present before the trace) so only body-introduced
        # cell bindings remain.
        helpers = Set(_plate_global_name(info, s) for s in Iterators.flatten((idxs, params)))
        fresh = Pair{Symbol,Any}[]
        for k in keys(root)
            (k in before || k in helpers) && continue
            get(type(root[k]).info, :submodel_data, false) && continue
            # An inlined helper's local or a comprehension's result is loop
            # scratch, never a cell binding (`_is_trace_scratch_name`); its size
            # may name another such local, which no cell size can.
            _is_trace_scratch_name(k) && continue
            # A local variable of the round can have such a size, but no array that keeps every round.
            changing = _changing_count(type(root[k]), size_table)
            push!(fresh, k => changing === nothing ? _resolve_return_size_type(type(root[k]), size_table, "plate cell") :
                remake(type(root[k]); changing_count=changing))
        end
        (fresh=fresh, ret_type=ret === nothing ? nothing :
            _resolve_return_size_type(type(ret), size_table, "plate cell"))
    end end end

_unsupported_nested_submodel(label, names) = error(
    label, ": this nested loop, which calls a submodel, binds `", names, "`, whose cells the loop around it can't ",
    "store yet. Call the submodel in one loop over the cells of both, as in `@plate for c in 1:N`, outside any other loop.")

# ── Plate emitter entry: the public `rv ~ plate(iters…; outer=…) do … end`. ──
# Trace-then-promote (decision 1vujeta): `_plate_discover` probes the body once to
# find every fresh cell-local binding + the cell result type, then the loop is
# re-traced under the explicit plate context that maps each cell name to
# its outer array slot. VERIFIED contract boundary (BRM Complete-PLATE snag,
# 2026-07-16) — consumers must not assume more than this is owned:
#   • Cell VALUES: scalar, 1-D `vector[K]`, a SAMPLED 1-D `int[K]`,
#     `array[T] vector[K]`, or a plain `matrix[R, C]` (`_plate_cell_shape`;
#     snag binding-a-per-ce-e16efa8d); other `ndim≥2` cells error, as does an
#     int-array plate RESULT (sampled int SIDE cells promote; snag omitted-integer).
#     A NATIVE-constrained 1-D vector center
#     (simplex/ordered/positive_ordered, fixed `K`) IS carried now: it emits a
#     Stan `array[N…] <ct>[K]` parameter (`:constrained_vector`) so Stan applies
#     the per-cell constraint transform + jacobian; a plain `vector[K]` keeps the
#     dense `matrix[K,N]` packing (snag plate-constraine-90607054), except that a
#     single direct array-vectorizable multivariate sample uses an internal
#     `array[N] vector[K]` carrier so Stan evaluates one vectorised lpdf. Still dropped:
#     `~`-bound scalar constraints (lower/upper on a plain center). Constrained
#     MATRIX families with the family's single size (`cholesky_factor_corr[K]`,
#     `cholesky_factor_cov[K]`, `corr_matrix[K]`, `cov_matrix[K]`) ARE carried
#     now (`:constrained_matrix`, snag stanblocks-plate-248f67d3 — BRM's
#     stratified correlated floors): same `array[N…] <ct>[K]` promotion as
#     constrained vectors. The two-size `cholesky_factor_corr[m, n]`
#     matrix-of-matrices form still rejects — declare those at model scope.
#   • RAGGED cells: 1-D plain-vector or sampled-`int` with a DATA-computable
#     per-cell length, or a deterministic plain matrix with DATA-computable
#     per-cell sizes (`_plate_is_ragged_cell` / `_plate_ragged_plan`).
#     N-D/arbitrary raggedness and ragged CONSTRAINED cells (varying-`K`
#     simplex/…) are rejected — Stan cannot declare `array[N] simplex[K[g]]`.
#   • Per-cell LIKELIHOOD: the pointwise DENSITY (lpdf/lpmf) loop is compiler-owned
#     — an indexed data-LHS `obs[i] ~ dist(...)` routes to the model block — and a
#     cv-flipped per-cell PARAMETER redraws in GQ (`_indexed_rng_assignment`).
#     Per-cell OBSERVATION posterior-predictive RNG IS now synthesized too (snag
#     build-a-declarat-ab2d2471, superseding the 2026-07-16 boundary note): the gq
#     clone of the loop writes each draw into a compiler-owned `<obs>_gen` twin
#     declared with the observation's own type (`_indexed_obs_gen_base` /
#     `_push_obs_gen_decl!`, passes.jl). NOT covered: the pointwise
#     `<obs>_likelihood` vector for a DENSE base (the whole-LHS expansion's other
#     half — the scalar/fixed cell shape does not fix its logical grouping).
#     A RaggedVector base is the exception because its `ends` DO fix that grouping:
#     its exact compiler-owned memory slice gets a flat `<obs>_gen` plus one
#     aggregate `<obs>_likelihood` scalar per group.
#   • cv/GQ taint DOES flow through a cv-tainted outer size (or cell prior RHS):
#     the fresh cell parameter re-draws in generated quantities together with its
#     whole downstream chain (`9e8b84b`, test "cv-tainted plate outer size
#     re-draws the cell parameter in gq"); vararg do-block params (l.1193) and
#     reduce_sum lowering are unimplemented.
# The StanBlocks primer's plate sections hold the acceptance-ladder roadmap.
forward!(x::SamplingExpr{Symbol,<:CanonicalExprV{:plate}}; info) =
    _forward_plate!(x.args[1], nothing, x.args[2]; info)
# Typed-LHS plate result: the DeclExpr LHS names the COLLECTED type the plate
# binds (`b::matrix[K,N] ~ plate(…)` for a `vector[K]` cell collected over
# `outer=(N,)`), so the `~` LHS agrees with the RHS (decision `0909w6i`). The
# per-cell spelling (`b::vector[K]`) is rejected by `_plate_resolve_cell_type`,
# which derives the emission cell type back out of the collected annotation.
forward!(x::SamplingExpr{<:DeclExpr,<:CanonicalExprV{:plate}}; info) = begin
    decl = x.args[1]
    (decl.args[1] isa Symbol) || error("plate: typed-LHS result must name a Symbol, got `$(decl.args[1])`.")
    _forward_plate!(decl.args[1], decl.args[2], x.args[2]; info)
end

_forward_plate!(rv::Symbol, rv_ct, plate; info) = begin
    lambda = plate.args[1]
    lambda isa CanonicalExprV{:->} || error(
        "plate: `$rv ~ plate(…)` requires a `do … end` block, got `$(typeof(lambda))`."
    )
    lhs_raw, body_raw = lambda.args
    (body_raw isa Expr && body_raw.head === :block) || error(
        "plate: the do-block body must be a `:block` Expr, got `$(typeof(body_raw))`."
    )
    # One name, one plate (decision `0oim59p`): the name labels the carriers of
    # its cell bindings (`theta_t`), so a second plate under it is refused like
    # any rebinding. A collecting plate's name is bound (refused below); a
    # result-less one is only recorded.
    _is_resultless_plate(info, rv) && error(
        "plate: `", rv, "` already names an earlier plate (one whose cell collects no ",
        "result). Give each plate its own name.")
    params, vararg = _parse_lambda_lhs(lhs_raw)
    vararg === nothing || error("plate: vararg do-block params (`args...`) are not supported yet.")
    label = string("plate `", rv, "`")
    cell_stmts, shadow = _unwrap_cell_locals(body_raw.args, label)
    body_raw = Expr(:block, cell_stmts...)
    for f in shadow
        f in params && error(
            label, ": `", f, "` is this cell's do-block parameter; `local` cannot declare it again.")
    end
    iterables = collect(plate.args[2:end])
    params, iterables, body_raw, cv_params =
        _plate_cv_positionals(rv, params, iterables, body_raw, get(plate.kwargs, :outer, nothing); info)
    # A do-block parameter may reuse an outer name (`plate(y) do y`): in the
    # cell it shadows that name, as in Julia. The compiler also writes outer
    # references into the cell (the iterable's accessor `y[plate_i]`, a nested
    # scan's `ys[i][t]`, inferred sizes), and the cell binding would capture
    # them. So the parameter is renamed to a fresh name first, and the cell
    # traces exactly like the distinct-name spelling (snag
    # `observed-scan-in-63843c19`). Only messages keep the author's name.
    spellings = Dict{Symbol,Symbol}()
    for a in params
        a in keys(info) || continue
        fresh = Symbol(a, "__cell")
        k = 1
        while fresh in keys(info) || fresh in params || haskey(spellings, fresh)
            k += 1; fresh = Symbol(a, "__cell_", k)
        end
        spellings[fresh] = a
    end
    if !isempty(spellings)
        rename = Dict{Symbol,Symbol}(a => fresh for (fresh, a) in spellings)
        params = Symbol[get(rename, a, a) for a in params]
        body_raw = _subst_syms(body_raw, rename)
    end

    # Explicit `outer` accepts an int or a non-empty tuple. Without it, infer the
    # shipped 1-D shape from the first positional iterable. Either way a count
    # read off a container is spelled as data (`_plate_data_count`).
    outer = get(plate.kwargs, :outer, nothing)
    outer_dims = if outer !== nothing
        dims = outer isa CanonicalExprV{:tuple} ? collect(outer.args) : Any[outer]
        isempty(dims) && error("plate: `outer=()` is invalid; pass an int or a non-empty tuple.")
        Any[_plate_data_count(d; info) for d in dims]
    elseif !isempty(iterables)
        Any[_plate_iterable_count(iterables[1]; info)]
    else
        error("plate: cannot size the plate — pass `outer=N`, `outer=(dims...)`, or at least one iterable.")
    end

    if isempty(iterables)
        length(params) == length(outer_dims) || error(
            "plate: without positional iterables, bind one do-block index per outer axis ",
            "($(length(params)) params for $(length(outer_dims)) axes)."
        )
    else
        length(params) == length(iterables) || error(
            "plate: $(length(params)) do-block params vs $(length(iterables)) positional iterables — ",
            "positional args are per-cell slices and must match 1:1."
        )
    end

    id = _next_inline_id(info)
    idxs = if length(outer_dims) == 1
        Symbol[Symbol(:plate_i, "__pl_", id)]
    else
        Symbol[Symbol(:plate_i, axis, "__pl_", id) for axis in eachindex(outer_dims)]
    end
    input_subst = Dict{Symbol,Any}()
    if isempty(iterables)
        for (param, idx) in zip(params, idxs)
            input_subst[param] = idx                    # `do i,j` ⇒ the cell indices
        end
    else
        for (a, it) in zip(params, iterables)
            input_subst[a] = _plate_input_accessor(it, idxs, info)   # per-cell scalar/slice; ragged → group vector view
        end
    end

    # A `begin … end` statement opens no scope and its value is its last line,
    # so its lines are the cell's own: a cell may end in one (a spliced `$(block)`).
    stmts = _nested_scan_containers(_plate_cell_lines(body_raw.args), params, iterables, idxs; info)
    isempty(stmts) && error("plate: empty do-block body.")
    # The cell collects its last line when that line is a value. A cell ending in
    # a `~`/`=` statement, or in `nothing`, has no value to collect (snag
    # result-less-do-f-3076f098): `rv` then names only the namespace of the cell's
    # fresh bindings (`rv_t`) and is not bound, like the LHS of
    # `lhs ~ submodel(...)` for a submodel with no `return`. The loop is the
    # annotated-loop sugar's result-less core.
    last_stmt = stmts[end]
    ends_in_nothing = last_stmt === :nothing || last_stmt === nothing
    resultless = ends_in_nothing || _plate_is_statement(last_stmt)
    body_stmts = ends_in_nothing ? stmts[1:end-1] : resultless ? stmts : stmts[1:end-1]
    ret_expr = resultless ? nothing : last_stmt
    if resultless
        rv_ct === nothing || error(
            "plate: the typed result `", rv, "::… ~ plate(…)` annotates a collected type, but ",
            "the do-block ends in a `~`/`=` statement or `nothing` and so collects no result. ",
            "Drop the annotation, or end the cell with the value to collect."
        )
        isempty(body_stmts) && error("plate: the do-block of `", rv, "` contains only `nothing`.")
        rv in keys(info) && error("plate: `", rv, "` is already bound in model scope.")
        _note_resultless_plate!(info, rv)
    end

    _forward_loop_core!(;
        kind=:plate, rv=resultless ? nothing : rv, rv_ct, id, idxs, outer_dims,
        outer_lo=Any[1 for _ in outer_dims], params, iterables, input_subst, body_stmts,
        ret_expr,
        setup_stmts=Any[], public=Set{Symbol}(), probe_transform=nothing,
        probe_exclude=Set{Symbol}(), scan_arrays=Set{Symbol}(), info, ns=rv, spellings,
        cv_params, shadow=Set{Symbol}(shadow), label, flatten_nested=true,
    )
end

# A loop-local scratch binding of the annotated-loop sugar (`tmp = …` in a
# `@plate for` / `@scan` body, user decision `1rgglep`): a Stan local declared
# and assigned inside the loop body. The marker wraps the traced assignment;
# distribution copies it into each block's loop that reads it (passes.jl
# `_loop_select`), where it renders as a local declaration (show.jl).
function _loop_scratch end
# A ragged comprehension reads an element-local binding through its scratch wrap
# (`_plain_binding`, defined with the comprehension lowering above).
_plain_binding(x::CanonicalExpr{typeof(_loop_scratch)}) = _plain_binding(only(x.args))
_assigned_variable(x::CanonicalExpr{typeof(_loop_scratch)}) = _assigned_variable(only(x.args))
_held_reads!(read, through, held, x::CanonicalExpr{typeof(_loop_scratch)}) = _held_reads!(read, through, held, only(x.args))
_without_held_inside(x::CanonicalExpr{typeof(_loop_scratch)}, unread) = remake(x, _without_held_inside(only(x.args), unread))
_loop_scratch_binding(x::StanExpr{Symbol}) = x
_loop_scratch_binding(x::StanExpr{<:DeclExpr}) = _loop_scratch_binding(expr(x).args[1])
_loop_scratch_binding(_) = nothing
# The name a loop-body statement binds as a plain or typed `name = rhs`.
_loop_scratch_name(_) = nothing
_loop_scratch_name(x::DocumentExpr) = _loop_scratch_name(x.args[2])
# A typed `name::T = rhs` is traced whole, as a `StanExpr` (`forward!(::AssignmentExpr)`).
_loop_scratch_name(x::StanExpr{<:CanonicalExprV{:(=)}}) = _loop_scratch_name(expr(x))
_loop_scratch_name(x::AssignmentExpr) = (b = _loop_scratch_binding(x.args[1]); b === nothing ? nothing : expr(b))
_loop_scratch_wrap(x, names) = _loop_scratch_name(x) in names ? CanonicalExpr(_loop_scratch, x) : x
# Which variables of inlined bodies are read in another block than theirs before a later write, each
# with the later of the two blocks. In a loop every write but the binding comes later as well.
_split_locals(stmts; info) = begin
    names = Dict{Symbol,Symbol}()
    for stan in _updated_locals(stmts)
        n = _variable_key(info, stan)
        n === nothing || (names[stan] = n)
    end
    later = Dict{Symbol,Tuple{Symbol,Bool}}()
    isempty(names) && return later
    place(x) = (qual(x), cv(x))
    joined(a, b) = (_promote_qual(a[1], b[1]), a[2] || b[2])
    again = _written_again(stmts)
    of(stan, default) = (k = _variable_key(info, stan); k === nothing ? default : place(info[k]))
    raise!(n, to) = (later[n] = joined(to, get(later, n, to)))
    visit(x, targets, after, kind) = begin
        own_place = x isa StanExpr ? place(x) : (:undefined, false)
        # A declaration goes with the variable, and the values that it gets later say where that is.
        _declared_name(x) === nothing || return
        to = isempty(targets) ? own_place : mapreduce(t -> of(t, own_place), joined, targets)
        first(to) === :undefined && return
        read = _read_entries(x)
        decided = mapreduce(place, joined, _decisions(x, kind); init=(:undefined, false))
        for (stan, n) in names
            here = place(info[n])
            stan in targets && first(decided) === :parameter && here != joined(here, decided) && raise!(n, joined(here, decided))
            split = stan in targets ? kind === :whole || _binds_elsewhere(x, stan, here; info) : _changes_later(stan, read, after, again) > 0
            split && here != to && raise!(n, joined(here, to))
        end
    end
    _visit_split!(visit, stmts, _Write[])
    later
end
_variable_block(x) = (qual(x), cv(x))
# The same for the whole model, once the block of every statement is known. A later statement of the
# model can have moved an array that an inlined body fills, and what no likelihood reads goes to
# generated quantities. `raised`: variables that get a later block, by their name in Stan code.
# `pinned`: those that stay in the block of the likelihood.
_split_model(x; info) = begin
    raised, pinned = Dict{Symbol,Tuple{Symbol,Bool}}(), Set{Symbol}()
    # Each entry of a scan, a plate or another loop of the model gets one value. What an inlined body
    # writes into, or an update like `w[1] += d`, can have had one before.
    rewritten = _trace_field(info, :rewritten, ())
    changed = Set{Symbol}(w.name for w in _written_entries(x) if w.update || w.name in rewritten)
    again = _written_again(x)
    # Each block's copy of a loop computes such a variable again.
    setdiff!(changed, _scratch_bound!(Set{Symbol}(), x))
    rounds = _loop_variables!(Set{Symbol}(), x)
    known(n) = !(n in rounds) && _variable_key(info, n) !== nothing
    filter!(known, changed)
    isempty(changed) && return (; raised, pinned)
    # A value that no likelihood reads goes to generated quantities by its binding alone.
    homes = _binding_homes!(Dict{Symbol,Symbol}(), x; info)
    home(n) = get(() -> qual(info[n]), homes, n)
    visit(s, targets, after, kind) = begin
        # The memory of a ragged law is computed beside the likelihood that reads it.
        beside = _in_model_block(s; info)
        written, d = beside ? Symbol[] : filter(known, targets), _declared_name(s)
        if isempty(written) && d !== nothing
            for n in changed
                known(d) && home(n) === :data && home(d) !== :data && _changes_later(n, _read_entries(s), after, again) >= 2 && error(
                    "`", _plain_local(n), "` is in the size of `", _plain_local(d), "` and changes after that. Stan code makes all changes of `",
                    _plain_local(n), "` before it declares `", _plain_local(d), "`. Give the changed value another name.")
            end
            return
        end
        # A likelihood comes after all variables, and so does what is drawn or computed at the end.
        # In a loop that is `kind`, where `s` computes what it reads.
        final = kind isa Symbol ? s : kind
        blocks = beside ? (:model,) : isempty(written) ? distribution_blocks(final; info) : ()
        # A branch that only checks a value can run before the next write.
        # It follows its inputs like a direct call, even when it reads an
        # accumulator that is updated again on the next loop iteration.
        checked = kind === :whole && !isempty(_check_reads(s))
        to = !isempty(written) ? maximum(home, written) : isempty(blocks) ? :data :
            checked && !beside ? _check_qual(s, info) :
            _is_void_call(final) && !(:model in blocks) ? min(qual(final), :quantities) : :likelihood
        read = _read_entries(s)
        decided = any(c -> qual(c) === :parameter, _decisions(s, kind)) || (checked && _checks_parameter(s; info))
        for n in changed
            here = home(n)
            decided && n in written && here === :data && (raised[n] = (:parameter, false))
            here === to && continue
            # A statement before a change was traced when the variable had an earlier block than it
            # has now, and the last pass sees the changes after a statement before the statement.
            if !(n in written) && any(r -> first(r) === n, read) && (to === :likelihood ? here === :quantities && :model in blocks : to < here)
                # A call without a value, as in `check(w[1])`, goes where the array it reads is from its first value on.
                here === :quantities ? push!(pinned, n) : foreach(t -> raised[t] = (here, false), isempty(written) && _is_void_call(final) ? (n,) : written)
            end
            (to === :data || here === :quantities) && continue
            split = n in written ? kind === :whole : _changes_later(n, read, after, again) >= 2
            split || continue
            to === :likelihood && error(
                "`", _plain_local(n), "` changes after ", kind === :head ? "the head of a loop" : _statement_name(final), " has read it. Stan code makes all changes of a variable ",
                "before that, so the statement would read the last value. ", final === s ? "Give the changed value another name." :
                "Store what it reads in an array of the model first, as in `e[i] = …`.")
            late = Symbol[t for t in written if home(t) === :quantities]
            # What no likelihood reads goes to generated quantities with the reader. What one reads
            # stays where it is, and the reader comes there.
            if to === :quantities && lqual(info[n]) === :affects_likelihood
                union!(pinned, late)
            else
                raised[n] = (_promote_qual(to, first(get(raised, n, (to, false)))), false)
            end
        end
    end
    _visit_split!(visit, Any[x], _Write[])
    _check_outdated_sizes(x)
    _check_changed_sizes(x, changed; info)
    _check_cell_sizes(x, changed; info)
    (; raised, pinned)
end
# `b = 2.0 * v` takes its size from `v`, and Stan code declares it with the count that gave `v` its
# size. That is another number if the count has changed since.
_check_outdated_sizes(x) = begin
    counts = Set{Symbol}(w.name for w in _written_entries(x))
    # How often each count has changed so far, and how often it had when a variable was declared.
    isempty(counts) || _check_outdated_sizes!(Dict{Symbol,Int}(), Dict{Symbol,Dict{Symbol,Int}}(), x, counts)
    nothing
end
_check_outdated_sizes!(times, declared, x, counts) = nothing
_check_outdated_sizes!(times, declared, x::StanExpr, counts) = _check_outdated_sizes!(times, declared, expr(x), counts)
_check_outdated_sizes!(times, declared, x::CanonicalExpr, counts) = foreach(a -> _check_outdated_sizes!(times, declared, a, counts), x.args)
# The second round finds the changes that the first one makes.
_check_outdated_sizes!(times, declared, x::Union{ForExpr,WhileExpr}, counts) =
    foreach(_ -> _check_outdated_sizes!(times, declared, x.args[2], counts), 1:2)
_check_outdated_sizes!(times, declared, x::DeclExpr, counts) = _note_size!(times, declared, x.args[1], counts)
_check_outdated_sizes!(times, declared, x::Union{AssignmentExpr,UpdatingExpr,SamplingExpr}, counts) = begin
    target = x.args[1]
    name, sized = _base_lhs_symbol(target), _size_counts(_declared_like(x), counts)
    binds = x isa AssignmentExpr && expr(target) isa Union{Symbol,DeclExpr}
    binds && _note_size!(times, declared, target, counts, sized)
    if !isempty(sized)
        own = get(declared, name, times)
        for v in _size_sources!(Set{Symbol}(), x.args[2], sized, counts), n in sized
            seen = get(declared, v, nothing)
            seen === nothing || get(seen, n, 0) == get(own, n, 0) || error(
                "`", _plain_local(n), "` changes after `", _plain_local(v), "` got its size from it, and `", _plain_local(name), "` gets its size from `",
                _plain_local(v), "`. Stan code would declare `", _plain_local(name), "` with the changed `", _plain_local(n), "`. Give the changed value another name.")
        end
    end
    binds || name in counts && (times[name] = get(times, name, 0) + 1)
    nothing
end
_note_size!(times, declared, target, counts, sized=_size_counts(target, counts)) =
    isempty(sized) || (declared[_base_lhs_symbol(target)] = copy(times))
# What gives a declared variable its size in Stan code. A name bound to a value is declared like the
# value, also where its own type only says that it is as long as itself.
_declared_like(x) = x.args[1]
_declared_like(x::AssignmentExpr{<:StanExpr{Symbol}}) = x.args[2]
_size_counts(x, counts) = x isa StanExpr ? intersect!(_read_names(stan_size(type(x))), counts) : Set{Symbol}()
# The variables that an expression gets its size from.
_size_sources!(acc, x, sized, counts) = acc
_size_sources!(acc, x::StanExpr, sized, counts) = isdisjoint(_size_counts(x, counts), sized) ? acc :
    expr(x) isa Symbol ? push!(acc, expr(x)) : _size_sources!(acc, expr(x), sized, counts)
_size_sources!(acc, x::CanonicalExpr, sized, counts) = (foreach(a -> _size_sources!(acc, a, sized, counts), x.args); acc)
# Stan code declares the array that a plate or a scan fills once, before the loop.
_check_cell_sizes(x, changed; info) = _visit_nodes!(x) do s
    s isa ForExpr || return
    written = _loop_writes(s.args[2])
    sizes = intersect(changed, written)
    isempty(sizes) && return
    for cell in setdiff(written, changed, _scratch_bound!(Set{Symbol}(), s.args[2]))
        k = _variable_key(info, cell)
        k === nothing && continue
        for (n, _) in _read_entries(stan_size(type(info[k])))
            n in sizes && error("The loop changes `", _plain_local(n), "`, and the size of `", _plain_local(cell), "` goes with it. Stan code declares `",
                _plain_local(cell), "` once, before the loop. Take the size of each round from data, as in `ns[i]`.")
        end
    end
end
# The values that were moved before a loop (`_plate_hoist_invariants`) although a round of the loop
# writes into what they read, through whatever function, closure or submodel.
_changed_in_loop(x; info) = begin
    hoisted, reads, found = _trace_field(info, :hoisted), Dict{Symbol,Set{Symbol}}(), Set{Any}()
    isempty(hoisted) && return found
    names(x) = _sized_names!(_read_names(x), x, hoisted)
    # A moved value can read another one, or its size.
    all_reads(n, seen=Set{Symbol}()) = begin
        for r in get(reads, n, ())
            r in seen || (push!(seen, r); all_reads(r, seen))
        end
        seen
    end
    moved(s) = s isa AssignmentExpr && haskey(hoisted, _assigned_name(s))
    _visit_nodes!(x) do s
        if s isa ForExpr
            body = s.args[2]
            before = filter(n -> haskey(hoisted, n), names(body))
            # One that is computed in this loop belongs to a loop inside it.
            _visit_nodes!(t -> moved(t) && delete!(before, _assigned_name(t)), body)
            isempty(before) && return
            written = _loop_writes(body)
            for n in before
                isdisjoint(all_reads(n), written) || push!(found, hoisted[n])
            end
        elseif moved(s)
            union!(get!(Set{Symbol}, reads, _assigned_name(s)), names(s.args[2]))
        end
    end
    found
end
# The moved values whose size `x` reads.
_sized_names!(acc, x, hoisted, inside=false) = acc
_sized_names!(acc, x::Symbol, hoisted, inside=false) = inside && haskey(hoisted, x) ? push!(acc, x) : acc
_sized_names!(acc, xs::Union{Tuple,AbstractVector}, hoisted, inside=false) = (foreach(a -> _sized_names!(acc, a, hoisted, inside), xs); acc)
_sized_names!(acc, x::StanExpr, hoisted, inside=false) = _sized_names!(acc, expr(x), hoisted, inside)
_sized_names!(acc, x::CanonicalExpr, hoisted, inside=false) = _sized_names!(acc, x.args, hoisted, inside || _is_size_call(x))
_visit_nodes!(visit, x) = nothing
_visit_nodes!(visit, xs::Union{Tuple,AbstractVector}) = foreach(a -> _visit_nodes!(visit, a), xs)
_visit_nodes!(visit, x::StanExpr) = _visit_nodes!(visit, expr(x))
_visit_nodes!(visit, x::CanonicalExpr) = (visit(x); _visit_nodes!(visit, x.args))
_assigned_name(x) = nothing
_assigned_name(x::StanExpr) = _assigned_name(expr(x))
_assigned_name(x::DocumentExpr) = _assigned_name(x.args[2])
_assigned_name(x::AssignmentExpr) = _base_lhs_symbol(x.args[1])
# Stan's blocks take only data in the size of a variable. In the size of one in the model block or in
# a loop, it takes any integer.
_check_changed_sizes(x, changed; info) = nothing
_check_changed_sizes(x::StanExpr, changed; info) = _check_changed_sizes(expr(x), changed; info)
_check_changed_sizes(x::DocumentExpr, changed; info) = _check_changed_sizes(x.args[2], changed; info)
_check_changed_sizes(x::BlockExpr, changed; info) = foreach(s -> _check_changed_sizes(s, changed; info), x.args)
_check_changed_sizes(x::Union{AssignmentExpr,DeclExpr,SamplingExpr}, changed; info) = begin
    target = x.args[1]
    target isa StanExpr && expr(target) isa Union{Symbol,DeclExpr} || return
    for (n, _) in _read_entries(stan_size(_declared_like(x)))
        n in changed && qual(info[n]) !== :data && error(
            "`", _plain_local(n), "` is in the size of `", _plain_local(_base_lhs_symbol(target)), "`, but Stan code computes `", _plain_local(n),
            "` together with parameters. Stan takes only data in a size. If no parameter decides `", _plain_local(n), "`, give the value that it changes to another name.")
    end
end
_loop_variables!(acc, x) = acc
_loop_variables!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _loop_variables!(acc, a), xs); acc)
_loop_variables!(acc, x::StanExpr) = _loop_variables!(acc, expr(x))
_loop_variables!(acc, x::CanonicalExpr) = _loop_variables!(acc, x.args)
_loop_variables!(acc, x::ForExpr) = _loop_variables!(union!(acc, _round_names(x.args[1])), x.args[2])
# What says whether and how often a branch or a loop runs, also in those inside it.
_decisions(x, kind) = kind === :head ? _loop_range!(Any[], x) : kind === :whole ? _decisions!(Any[], x) : Any[]
_decisions!(acc, x) = acc
_decisions!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _decisions!(acc, a), xs); acc)
_decisions!(acc, x::StanExpr) = _decisions!(acc, expr(x))
_decisions!(acc, x::CanonicalExpr) = _decisions!(acc, x.args)
_decisions!(acc, x::Union{IfExpr,ElseIfExpr,WhileExpr}) = begin
    cond = x.args[1]
    cond isa BlockExpr && _decisions!(acc, cond)
    _decisions!(_branch_conditions!(acc, cond), x.args[2:end])
end
_decisions!(acc, x::ForExpr) = _decisions!(_loop_range!(acc, x.args[1]), x.args[2])
_loop_range!(acc, x) = acc
_loop_range!(acc, x::StanExpr) = _loop_range!(acc, expr(x))
_loop_range!(acc, x::CanonicalExpr) = (r = x.args[end]; r isa StanExpr && push!(acc, r); acc)
_binding_homes!(acc, x; info) = acc
_binding_homes!(acc, xs::Union{Tuple,AbstractVector}; info) = (foreach(a -> _binding_homes!(acc, a; info), xs); acc)
_binding_homes!(acc, x::StanExpr; info) = _binding_homes!(acc, expr(x); info)
_binding_homes!(acc, x::CanonicalExpr; info) = _binding_homes!(acc, x.args; info)
# `w::vector[n] = v` goes where its variable does (`distribution_blocks`).
_binding_homes!(acc, x::StanExpr{<:CanonicalExprV{:(=)}}; info) = acc
_binding_homes!(acc, x::AssignmentExpr; info) = begin
    target = x.args[1]
    target isa StanExpr && expr(target) isa Union{Symbol,DeclExpr} && (acc[_base_lhs_symbol(target)] = _assignment_qual(x; info))
    acc
end
# The variable that a statement only declares.
_declared_name(x) = nothing
_declared_name(x::StanExpr) = _declared_name(expr(x))
_declared_name(x::DeclExpr) = _base_lhs_symbol(x.args[1])
_statement_name(x) = "a statement"
_statement_name(x::StanExpr) = _statement_name(expr(x))
_statement_name(x::DocumentExpr) = _statement_name(x.args[2])
_statement_name(x::SamplingExpr) = string("`", _observation_text(_stan_snippet(x.args[1])), " ~ …`")
# The compiler writes the loop over the groups of a ragged `y ~ …`, and the memory of a missing `y`.
_observation_text(text) = begin
    group = match(r"^getindex_RaggedVector\((\w+), g__ro_\d+\)$|^(\w+?)__obs_mem_\d+\b", text)
    group === nothing ? text : something(group.captures...)
end
_statement_name(x::CanonicalExpr{typeof(_unbound_ragged_twin)}) = string("`", x.args[1], " ~ …`")
# The law memory of `y ~ …` (`_ragged_bind_law_memory`).
_statement_name(x::CanonicalExpr{typeof(_ragged_scratch_assign)}) =
    string("`", replace(String(_base_lhs_symbol(only(x.args).args[1])), r"__law_mem_\d+_\d+$" => ""), " ~ …`")
# One write to a variable after its binding: the index, `nothing` for the whole variable, and the
# variables of the loops around it that bring the read before it into a later round. `update`: the
# entry had a value before.
# `bounds`: the loops inside the statement, each with its first and last round where they are numbers
# and an object of its own.
struct _Write
    name::Symbol
    index::Union{Nothing,Tuple}
    update::Bool
    loops::Tuple
    bounds::Tuple
end
_written_entries(x) = _written_entries!(_Write[], x)
_written_entries!(acc, x) = acc
_written_entries!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _written_entries!(acc, a), xs); acc)
_written_entries!(acc, x::StanExpr) = _written_entries!(acc, expr(x))
_written_entries!(acc, x::CanonicalExpr) = _written_entries!(acc, x.args)
_written_entries!(acc, x::Union{AssignmentExpr,UpdatingExpr}) = begin
    target = x.args[1]
    fresh = x isa AssignmentExpr && (target isa Symbol || target isa StanExpr && expr(target) isa Union{Symbol,DeclExpr})
    k = _base_lhs_symbol(target)
    (fresh || !(k isa Symbol)) && return acc
    index = _entry_index(target)
    push!(acc, _Write(k, index, x isa UpdatingExpr || (k, index) in _read_entries(x.args[2]), (), ()))
    acc
end
_written_entries!(acc, x::ForExpr) = begin
    from, bounds = length(acc), _loop_bounds(x.args[1])
    _written_entries!(acc, x.args[2])
    for i in from+1:length(acc)
        w = acc[i]
        acc[i] = _Write(w.name, w.index, w.update, w.loops, (w.bounds..., bounds...))
    end
    acc
end
_loop_bounds(x) = ()
_loop_bounds(x::StanExpr) = _loop_bounds(expr(x))
_loop_bounds(x::CanonicalExpr) = begin
    range = x.args[end] isa StanExpr ? expr(x.args[end]) : x.args[end]
    known = range isa CanonicalExpr && length(range.args) == 2 && head(range) in (:(:), Colon())
    Tuple((n, known ? map(_index_value, Tuple(range.args)) : (nothing, nothing), Ref(n)) for n in _round_names(x))
end
# An index that is computed: its text, the variable in `i + 1`, `i - 1` or `4 - i`, and what the
# first two add to it.
struct _Index
    text::String
    of::Union{Nothing,Symbol}
    by::Union{Nothing,Int}
end
_outside(r, i, bounds) = r isa Integer && any(((n, (from, to)),) -> n === i && (from isa Integer && r < from || to isa Integer && r > to), bounds)
_outside(r, i::_Index, bounds) = r isa Integer && i.by !== nothing && _outside(r - i.by, i.of, bounds)
# The index of `a[i][j]` as `(i, j)`.
_entry_index(x) = nothing
_entry_index(x::StanExpr) = _entry_index(expr(x))
_entry_index(x::CanonicalExpr) = nothing
_entry_index(x::CanonicalExpr{typeof(getindex)}) = (something(_entry_index(x.args[1]), ())..., map(_index_value, Tuple(x.args[2:end]))...)
_index_value(x) = x
_index_value(x::StanExpr) = _index_value(expr(x))
_index_value(x::CanonicalExpr) = begin
    args = map(_index_value, Tuple(x.args))
    shifted = head(x) in (+, -, :+, :-) && length(args) == 2 && count(a -> a isa Integer, args) == 1 && count(a -> a isa Symbol, args) == 1
    shifted || return _Index(string(x), nothing, nothing)
    by = only(a for a in args if a isa Integer)
    _Index(string(x), only(a for a in args if a isa Symbol), head(x) in (+, :+) ? by : args[2] isa Integer ? -by : nothing)
end
# Whether each value of the variable `v` gives another index.
_tells_apart(i, v) = i === v || i isa _Index && i.of === v
# What an expression reads, each as the name and the index. The size of a variable stays the same,
# but the one of `u[1:n]` or of a computed value goes with what gives it.
_read_entries(x) = _read_entries!(Set{Tuple{Symbol,Union{Nothing,Tuple}}}(), x)
_read_entries!(acc, x) = acc
_read_entries!(acc, x::Symbol) = push!(acc, (x, nothing))
_read_entries!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _read_entries!(acc, a), xs); acc)
_read_entries!(acc, x::StanExpr) = (_read_entries!(acc, expr(x)); _read_entries!(acc, type(x)))
_read_entries!(acc, x::StanType) = (_read_entries!(acc, stan_size(x)); _read_entries!(acc, Tuple(values(constraints(x))));
    _read_entries!(acc, Tuple(values(get(info(x), :arg_types, ())))))
_read_entries!(acc, x::CanonicalExpr) = _is_size_call(x) ? _read_size!(acc, x.args) : (_read_entries!(acc, x.args); _read_entries!(acc, Tuple(values(x.kwargs))))
_read_entries!(acc, x::CanonicalExpr{typeof(getindex)}) = begin
    base = _indexed_name(x)
    base === nothing && return _read_entries!(acc, x.args)
    push!(acc, (base, _entry_index(x)))
    _read_indices!(acc, x)
end
_read_size!(acc, x) = _read_entries!(acc, x)
_read_size!(acc, x::Symbol) = acc
_read_size!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _read_size!(acc, a), xs); acc)
_read_size!(acc, x::StanExpr) = _read_size!(acc, expr(x))
_read_size!(acc, x::CanonicalExpr{typeof(getfield)}) = _read_size!(acc, x.args[1])
_read_size!(acc, x::CanonicalExpr{typeof(getindex)}) = (_read_size!(acc, x.args[1]); _read_entries!(acc, x.args[2:end]))
_indexed_name(x) = nothing
_indexed_name(x::Symbol) = x
_indexed_name(x::StanExpr) = _indexed_name(expr(x))
_indexed_name(x::CanonicalExpr{typeof(getindex)}) = _indexed_name(x.args[1])
_read_indices!(acc, x) = acc
_read_indices!(acc, x::StanExpr) = _read_indices!(acc, expr(x))
_read_indices!(acc, x::CanonicalExpr{typeof(getindex)}) = (_read_indices!(acc, x.args[1]); _read_entries!(acc, x.args[2:end]))
# Whether a later write gives one of the reads of `name` another value: 3, perhaps: 2, or only if a
# loop that fills an array round by round reads an entry before it has a value: 1. 0: none does.
# `again`: the writes to entries that can have had a value (`_written_again`).
_changes_later(name, read, after, again) =
    maximum((_reached_by(w, index, again) for (n, index) in read if n === name for w in after if w.name === name); init=0)
_reached_by(w, index, again) = begin
    index === nothing && w.index === nothing && return 3
    # An entry that a loop fills round by round has its value before a round reads it.
    fills = !w.update && w.index !== nothing && !((w.name, w.index) in again) && any(v -> any(i -> _tells_apart(i, v), w.index), w.loops)
    (index === nothing || w.index === nothing) && return fills ? 1 : 3
    same = true
    for (r, i) in zip(index, w.index)
        (r isa Integer && i isa Integer && r != i || _outside(r, i, w.bounds)) && return 0
        r == i && any(v -> _tells_apart(i, v), w.loops) && return 0
        same &= r == i
    end
    fills ? 1 : same ? 3 : 2
end
# The writes, each as the name and the index, to an entry that can have a value by then. An array
# that is only declared has none, and a loop gives each entry one if its index tells the rounds apart
# and no other statement writes the entry in an earlier round, as `w[i + 1] = …` does for `w[i] = …`.
_written_again(x) = begin
    empty, seen, again = _only_declared!(Set{Symbol}(), x), _Write[], Set{Tuple{Symbol,Any}}()
    writes = _written_entries(x)
    in_one_loop(e, w) = any(b -> any(c -> last(b) === last(c), w.bounds), e.bounds)
    for (k, w) in pairs(writes)
        first_value = w.name in empty && w.index !== nothing &&
            all(((v, _),) -> any(i -> _tells_apart(i, v), w.index), w.bounds) && !any(e -> _may_meet(e, w), seen) &&
            !any(e -> e.index != w.index && in_one_loop(e, w) && _may_meet(e, w), @view writes[k+1:end])
        first_value || push!(again, (w.name, w.index))
        push!(seen, w)
    end
    again
end
_may_meet(e, w) = e.name === w.name && (e.index === nothing || !any(zip(e.index, w.index)) do (a, b)
    a isa Integer && b isa Integer && a != b || _outside(a, b, w.bounds) || _outside(b, a, e.bounds)
end)
_only_declared!(acc, x) = acc
_only_declared!(acc, xs::Union{Tuple,AbstractVector}) = (foreach(a -> _only_declared!(acc, a), xs); acc)
_only_declared!(acc, x::StanExpr) = _only_declared!(acc, expr(x))
_only_declared!(acc, x::CanonicalExpr) = _only_declared!(acc, x.args)
_only_declared!(acc, x::AssignmentExpr) = acc
_only_declared!(acc, x::DeclExpr) = push!(acc, _base_lhs_symbol(x.args[1]))
# A binding that stays in the block of its first value although a fill (`w[1] = z`) has a later one.
_binds_elsewhere(x, stan, here; info) = false
_binds_elsewhere(x::StanExpr, stan, here; info) = _binds_elsewhere(expr(x), stan, here; info)
_binds_elsewhere(x::AssignmentExpr{<:StanExpr{Symbol}}, stan, here; info) =
    !_is_reassigned(stan; info) && _variable_block(x.args[1]) != here
_visit_split!(visit, stmts, after, readers=nothing) = begin
    after = copy(after)
    for s in Iterators.reverse(stmts)
        _visit_split_one!(visit, s, after, readers)
        _written_entries!(after, s)
    end
end
# The writes of a loop's body come after each read in it, in the next round.
_next_round(after, body, loop=()) = [after; [_Write(w.name, w.index, w.update, (w.loops..., loop...), w.bounds) for w in _written_entries(body)]]
_round_names(x) = ()
_round_names(x::StanExpr) = _round_names(expr(x))
_round_names(x::Symbol) = (x,)
_round_names(x::CanonicalExpr) = isempty(x.args) ? () : _round_names(x.args[1])
_visit_split_one!(visit, x, after, readers) = _visit_split_one!(visit, x isa StanExpr ? expr(x) : x, x, after, readers)
_visit_split_one!(visit, _, x, after, readers) = begin
    targets = _loop_writes(x)
    readers === nothing || _note_readers!(readers, x, _reading_targets(x, targets))
    visit(x, targets, after, :statement)
end
_visit_split_one!(visit, ::Union{Nothing,LineNumberNode}, x, after, readers) = nothing
_visit_split_one!(visit, s::BlockExpr, x, after, readers) = _visit_split!(visit, s.args, after, readers)
_visit_split_one!(visit, s::DocumentExpr, x, after, readers) = _visit_split_one!(visit, s.args[2], after, readers)
# An `if` and a `while` go to one block as a whole.
_visit_split_one!(visit, s::Union{IfExpr,WhileExpr}, x, after, readers) = begin
    targets = _loop_writes(x)
    readers === nothing || _note_readers!(readers, x, targets)
    visit(x, targets, s isa WhileExpr ? _next_round(after, x) : after, :whole)
end
# A `for` loop is copied into each block that it has statements for, also with the bindings that
# those statements read.
_visit_split_one!(visit, s::ForExpr, x, after, readers) = begin
    head, body = s.args
    inside = _next_round(after, body, _round_names(head))
    targets = _loop_writes(body)
    readers === nothing || _note_readers!(readers, x, _reading_targets(body, targets))
    _has_loop_exit(body) && return visit(x, targets, inside, :whole)
    visit(head, targets, inside, :head)
    _visit_split!(visit, body.args, inside, something(readers, Dict{Symbol,Any}()))
end
_visit_split_one!(visit, s::CanonicalExpr{typeof(_loop_scratch)}, x, after, readers) = begin
    names = _loop_scratch_names(s)
    found = readers === nothing ? Any[] : _add_new!(Any[], (t for n in names for t in get(readers, n, ())))
    readers === nothing || _note_readers!(readers, x, found)
    for t in found
        t isa Symbol ? visit(only(s.args), (t,), after, :statement) : visit(only(s.args), (), after, t)
    end
end
# What a statement or the body of a loop writes, and each `y[i] ~ …` and each call without a value in it.
_reading_targets(x, targets) = _is_sampling(x) ? Any[x] : _add_untargeted!(Any[targets...], x)
_add_untargeted!(acc, x) = _add_untargeted!(acc, x isa StanExpr ? expr(x) : x, x)
_add_untargeted!(acc, s, x) = _is_sampling(x) || _is_void_call(x) ? push!(acc, x) : acc
_add_untargeted!(acc, s::BlockExpr, x) = (foreach(a -> _add_untargeted!(acc, a), s.args); acc)
_add_untargeted!(acc, s::DocumentExpr, x) = _is_sampling(x) ? push!(acc, x) : _add_untargeted!(acc, s.args[2])
_add_untargeted!(acc, s::ForExpr, x) = _add_untargeted!(acc, s.args[2])
_add_untargeted!(acc, s::CanonicalExpr{typeof(_loop_scratch)}, x) = acc
# The variables, and the statements `y[i] ~ …`, that a value of the round goes into.
_note_readers!(readers, x, targets) = for n in _read_names(x)
    _add_new!(get!(() -> Any[], readers, n), targets)
end
_add_new!(acc, xs) = (foreach(x -> any(y -> y === x, acc) || push!(acc, x), xs); acc)
_is_void_call(x) = x isa StanExpr{<:CanonicalExpr} && _has_no_value(x) && isempty(_loop_writes(x))
_has_no_value(x::StanExpr) = center_type(x) === types.void || expr(x) isa CanonicalExpr && any(f -> f === head(expr(x)), (builtin.reject, print))
_is_sampling(x) = false
_is_sampling(x::StanExpr) = _is_sampling(expr(x))
_is_sampling(x::DocumentExpr) = _is_sampling(x.args[2])
_is_sampling(x::SamplingExpr) = true
_read_names(x) = Set{Symbol}(n for (n, _) in _read_entries(x))
# The variables of inlined bodies that `x` writes to after their binding, at any depth.
_updated_locals(x) = Set{Symbol}(w.name for w in _written_entries(x) if _is_inline_local_name(w.name))
_void_calls!(acc, x::CanonicalExpr{typeof(_loop_scratch)}) = _void_calls!(acc, only(x.args))
# The names one scratch statement writes, which `_loop_select` keeps it for.
_loop_scratch_names(x::CanonicalExpr{typeof(_loop_scratch)}) = let s = only(x.args), n = _loop_scratch_name(s)
    n === nothing ? something(_scratch_writes(s), ()) : (n,)
end

# ── Compiler locals of a plate cell are loop scratch (snag inline-comprehen-20e73a74) ──
# Two producers name their locals with a per-trace id: an inlined helper's locals
# (`<name>__il_<id>`, `_expand_inline!`) and a comprehension's result
# (`comprehension_result__lc_<id>`, `forward!(::ComprehensionExpr)`; a ragged
# result's `comprehension_lens__lc_<id>` and `comprehension_ends__lc_<id>` too). A plate traces
# its cell twice, the discovery probe and then the emit trace, and the two traces
# give such a local different names. Promoted under the probe's name, it was
# storage the emit trace never filled: a parameter nothing reads, or an `int`
# parameter Stan refuses. A local the emit trace bound in one block's loop copy
# was out of scope in the others that read it. So discovery never promotes these
# names (`_plate_discover`), and in the emit trace every statement that writes
# only such names (its binding, declaration, fill or fill loop) is loop scratch:
# each block copy whose statements read it recomputes it, as the annotated-loop
# sugar's `tmp = …` (user decision `1rgglep`). Outside a plate they are unchanged.
# LOCKSTEP: `_inline_local_name`, `_fresh_comprehension_result`.
_inline_local_name(name, id) = Symbol(name, "__il_", id)
_is_inline_local_name(s::Symbol) = occursin(r"__il_\d+$", String(s))
_is_inline_local_name(_) = false
_is_trace_scratch_name(s::Symbol) =
    _is_inline_local_name(s) || occursin(r"comprehension_(result|lens|ends)__lc_\d+$", String(s))
_is_trace_scratch_name(_) = false
# The names a statement writes: a plain or typed binding's name, a declaration's,
# a fill's base, and the bases a fill loop (`for` or `while`) writes; `nothing`
# for any statement that does something else (samples, branches, calls), which
# is never scratch.
_scratch_writes(x) = nothing
_scratch_writes(x::DocumentExpr) = _scratch_writes(x.args[2])
_scratch_writes(x::StanExpr) = _scratch_writes(expr(x))
_scratch_writes(x::DeclExpr) = (_decl_lhs_symbol(x),)
_scratch_writes(x::Union{AssignmentExpr,UpdatingExpr}) = let b = _base_lhs_symbol(x.args[1])
    b isa Symbol ? (b,) : nothing
end
# A loop or an `if` writes what the statements inside it write. Statements that
# write nothing do not make it something else: a guarded `break` or `continue`,
# a call made for its effect. Before, a `while` loop holding an `if` was no
# scratch in a plate cell: it ran once, in transformed parameters, and the model
# block's copy of the cell read the accumulator as it was first bound (0.2.75,
# found with todo 0lwjxrc).
_scratch_writes(x::Union{ForExpr,WhileExpr,IfExpr,ElseIfExpr}) = begin
    names = _nested_writes(x)
    (names === nothing || isempty(names)) ? nothing : names
end
# The names a statement inside a loop or branch writes: `()` for one that
# writes nothing, `nothing` for one that does something else.
_nested_writes(x) = _scratch_writes(x)
_nested_writes(x::CanonicalExpr{typeof(_loop_scratch)}) = _loop_scratch_names(x)
_nested_writes(x::DocumentExpr) = _nested_writes(x.args[2])
_nested_writes(x::StanExpr) = _has_no_value(x) ? () : _nested_writes(expr(x))
_nested_writes(::Union{BreakExpr,ContinueExpr}) = ()
_nested_writes(x::Union{ForExpr,WhileExpr}) = _block_writes(x.args[2])
_nested_writes(x::Union{IfExpr,ElseIfExpr}) = begin
    names = Symbol[]
    for branch in x.args[2:end]
        w = branch isa BlockExpr ? _block_writes(branch) : _nested_writes(branch)
        w === nothing && return nothing
        append!(names, w)
    end
    Tuple(unique(names))
end
_block_writes(block) = begin
    names = Symbol[]
    for s in block.args
        s isa LineNumberNode && continue
        w = _nested_writes(s)
        w === nothing && return nothing
        append!(names, w)
    end
    Tuple(unique(names))
end
# Whether the statement that is pushed now stands in a cell. The range of a plate's loop, and what is
# held before its first round, are traced in the context of the plate but stand before its loop.
_in_cell(info, ctx=_plate_context(info)) = ctx !== nothing &&
    (ctx.around === nothing || ctx.around !== _get_inline_pending(info) || _in_cell(info, ctx.parent))
_trace_scratch_wrap(x; info) = begin
    _in_cell(info) || return x
    w = _scratch_writes(x)
    w !== nothing && all(_is_trace_scratch_name, w) && return CanonicalExpr(_loop_scratch, x)
    # A loop or `if` that writes a compiler local of the cell, yet is no scratch
    # as a whole, would run in one block while the other blocks' copies of the
    # cell read that local as it was first bound. Refuse it rather than emit that.
    _is_control_statement(x) && (stray = _bare_scratch_writes!(Symbol[], x); !isempty(stray)) && error(
        "A loop or `if` of an inlined helper in a plate cell writes `",
        replace(String(first(stray)), r"__il_\d+$" => ""), "` beside a statement the compiler ",
        "cannot copy with it into each block of the cell. Drop `@inline` for that helper.")
    x
end
_is_control_statement(x) = false
_is_control_statement(x::DocumentExpr) = _is_control_statement(x.args[2])
_is_control_statement(::StanExpr{<:Union{ForExpr,WhileExpr,IfExpr}}) = true
# The compiler locals a statement writes outside the scratch statements it holds.
_bare_scratch_writes!(acc, x) = acc
_bare_scratch_writes!(acc, x::Union{Tuple,Vector}) = (foreach(a -> _bare_scratch_writes!(acc, a), x); acc)
_bare_scratch_writes!(acc, x::StanExpr) = _bare_scratch_writes!(acc, expr(x))
_bare_scratch_writes!(acc, x::CanonicalExpr) = _bare_scratch_writes!(acc, x.args)
_bare_scratch_writes!(acc, ::CanonicalExpr{typeof(_loop_scratch)}) = acc
# The loop's variable in its head is a local of each copy.
_bare_scratch_writes!(acc, x::ForExpr) = _bare_scratch_writes!(acc, x.args[2])
_bare_scratch_writes!(acc, x::Union{AssignmentExpr,UpdatingExpr}) = begin
    k = _base_lhs_symbol(x.args[1])
    k isa Symbol && _is_trace_scratch_name(k) && !(k in acc) && push!(acc, k)
    acc
end
_loop_scratch_wrap(x::BlockExpr, names) = remake(x, Any[_loop_scratch_wrap(s, names) for s in x.args]...)
_loop_scratch_wrap(x::StanExpr{<:ForExpr}, names) = begin
    head, body = expr(x).args
    StanExpr(remake(expr(x), head, _loop_scratch_wrap(body, names)), type(x))
end

# The shared compiler-owned-loop core behind BOTH the `plate(...) do` primitive
# and the annotated `@plate for … end` / `@scan begin … end` sugar (decisions
# `10mrh0f`, `1375uo5`): neither form is a HOF at lowering time — the loop body
# is traced once in isolation to discover its fresh bindings, every discovered
# binding is promoted to an outer collection, and the loop is emitted directly
# into the Stan blocks. Parameters beyond the do-form's:
#
#   • `rv`/`rv_ct`/`ret_expr` — `nothing` for the sugar and for a do-form cell
#     ending in a `~`/`=` statement or `nothing`, which collect no result. The sugar's model-scope
#     arrays are the indexed-by-loop-var LHS names in `public` (registered under
#     their own names, never hygiene-renamed); the result-less do-form passes
#     its LHS as `ns`.
#   • `outer_lo` — per-axis loop lower bound (`1` for a plate; a scan's
#     recurrence runs `lo:hi` while its arrays are sized by `hi`).
#   • `setup_stmts` — a scan's initial-state statements (`x[1] ~ …`), traced at
#     model scope AFTER the outer declarations and BEFORE the loop.
#   • `probe_transform(setup_stmts, body_stmts)` — rewrites both into the shape
#     the discovery probe can type (lag reads → bare element names, repeated
#     fills of one array → throwaway names); `nothing` keeps the do-form probe.
#   • `probe_exclude` — names the probe binds that are NOT per-cell bindings: an
#     ordinary setup statement (`eps1 ~ std_normal()`) is model-scope code traced
#     before the loop, so it must not receive an outer collection declaration.
#   • `scan_arrays` — global names whose lag reads `x[i-k]` the emit trace
#     resolves against the OUTER declaration (`forward!(::CanonicalExprV{:getindex})`).
#   • `hygiene` — carrier names the sugar already chose for its locals
#     (`_plate_fresh_name!` claims a name, so it is chosen once per trace).
#   • `spellings` — the author's name of each renamed do-block parameter (one
#     that shadowed an outer name), for messages.
#   • `scratch` — the sugar's bare `tmp = …` locals and the `=` bindings of a
#     `laplace_marginal` do block in its body (author names): loop-local
#     scratch, never per-cell storage (`_loop_scratch`).
#   • `shadow` — the body's `local` names (author spellings, `_unwrap_cell_locals`):
#     the only bindings allowed to reuse a name bound outside, which they shadow.
#   • `label` — how messages name this loop (`plate `rv``, `@plate`, `@scan`).
_forward_loop_core!(;
    kind, rv, rv_ct, id, idxs, outer_dims, outer_lo, params, iterables, input_subst,
    body_stmts, ret_expr, setup_stmts, public, probe_transform, probe_exclude,
    scan_arrays, info, ns=nothing, hygiene=Dict{Symbol,Symbol}(),
    spellings=Dict{Symbol,Symbol}(), cv_params=Dict{Symbol,_CVCell}(),
    scratch=Set{Symbol}(), shadow=Set{Symbol}(), label=string(kind), flatten_nested=false,
    column_cells=Set{Symbol}(), scan_floors=Dict{Symbol,@NamedTuple{qual::Symbol, cv::Bool}}(),
    nested=Set{Symbol}(), submodel_roots=Set{Symbol}(),
) = begin
    # Proven length mismatches between positionals and their outer axes (or
    # between siblings) are ill-typed — refuse before any renaming/hoisting.
    # No-ops for iterable-free loops (scan, index-only plates).
    _plate_check_iterable_lengths(rv, Symbol[get(spellings, a, a) for a in params], iterables, outer_dims; info)
    _reject_observed_definitions(body_stmts, kind === :scan ? "scan step" : "plate cell")

    # Namespace for hygiene renames and hoisted invariants: the do-form's result
    # name; the sugar passes its own STABLE prefix (a nested loop is traced twice —
    # in the enclosing loop's discovery probe and in its emit — and the names the
    # enclosing loop promotes from the first pass must match the second).
    ns = ns !== nothing ? ns : rv !== nothing ? rv :
        isempty(public) ? Symbol(:loop, id) : first(sort!(collect(public)))
    # A one-axis do-form plate traced inside an enclosing one-axis loop lays its
    # storage out over the flattened inner index (`_forward_flat_nested!`). Its
    # carriers are keyed by `flat_owner` so both of its traces pick the same names.
    # Only the do-form opts in (`flatten_nested`): a nested annotated loop keeps
    # the composed-index nesting of its own arrays.
    enclosing = flatten_nested && length(idxs) == 1 ? _plate_enclosing(info) : nothing
    enclosing === nothing || enclosing.flat_owner === nothing || error(
        label, ": a collecting plate nested two levels deep inside other compiler-owned ",
        "loops is not supported yet; nest at most one plate inside another.")
    flat_owner = enclosing === nothing ? nothing : _flat_owner_key(info, ns)

    # HYGIENE (multiple-plate snag): a fresh cell-local (`z ~ std_normal()`) emits
    # a model-scope Stan parameter named exactly `z` and binds `info[:z]`. Two
    # independent plates that reuse the same cell-local name then collide — the
    # second plate's discovery probe copies `info` (now holding `z`) and rejects
    # its own `z ~ …` as "LHS bound to a parameter-qualified value", and even
    # discovery aside, two `vector[N] z;` declarations are invalid Stan. Give every
    # plate its own NAMESPACE by prefixing each fresh cell-local with the plate's
    # result name `rv` (`z` → `b_subject_z`), so the emitted Stan reads as "the
    # `z` of `b_subject`". A namespaced name that is already bound — the sugar's
    # `loop_i` is shared by every array-less loop over `i`, a data input can be
    # spelled `b_subject_z` — takes a numbered suffix instead
    # (`_plate_fresh_name!`), so distinct plates get distinct carriers. The rename runs
    # BEFORE discovery, so a submodel-internal flattened name (`cell_z`, derived
    # from the direct binding `cell`) inherits the prefix (`rv_cell_z`) for free —
    # matching how submodel flattening already namespaces. Only genuinely fresh
    # names are renamed: a captured/model-scope reference (already in `info`) is
    # left alone, and a do-block PARAMETER used as an observation LHS
    # (`yi ~ normal(t, sigma)`) is a sliced INPUT, not a cell-local, so it is
    # excluded too (it lowers via `input_subst` to `y[plate_i]`).
    # The `=` bindings inside a `laplace_marginal` do block (laplace.jl) are cell
    # locals too: they replay in the cell after the latent's draw.
    # A binding of a name bound OUTSIDE (a data input, a model-scope value, a
    # sub-model caller's keyword) must be declared `local` (`shadow`), which makes
    # it a fresh cell binding like any other; unmarked it is refused. Before snag
    # `reflect-a-fixed-d777e837` it was skipped as a "capture": at model scope the
    # un-promoted binding then crashed the emitter, and inside a sub-model a
    # caller's keyword silently replaced the cell's binding.
    _reject_reads_before_local(body_stmts, shadow, label, "outer")
    fresh_rename = Dict{Symbol,Symbol}()
    for s in body_stmts
        fi = _plate_fresh_info(s)
        names = fi === nothing ? Symbol[] : Symbol[fi[1]]
        append!(names, _laplace_block_locals(s))
        for f in names
            (f in params || f in public || haskey(fresh_rename, f)) && continue
            f in keys(info) && !(f in shadow) && _reject_unmarked_shadow(label, f, s; info)
            fresh_rename[f] = get(hygiene, f) do
                _plate_fresh_name!(Symbol(ns, :_, f), Iterators.flatten((values(hygiene), values(fresh_rename), public)); info, owner=flat_owner)
            end
        end
    end
    if !isempty(fresh_rename)
        body_stmts = Any[_subst_syms(s, fresh_rename) for s in body_stmts]
        ret_expr = _subst_syms(ret_expr, fresh_rename)
    end
    # A dropped `maybecv(:y)` positional's parameter is now a fresh cell sample
    # under its hygienic name; record which marked name it observes.
    if !isempty(cv_params)
        context = _trace_context(info)
        for (a, cell) in cv_params
            context.cv_cells[_plate_global_name(info, get(fresh_rename, a, a))] = cell
        end
    end

    # Lift every cell-INVARIANT binding and subexpression out of the loop before
    # anything else looks at the body, so discovery never sees a lifted name and
    # never promotes it to a per-cell collection. Emits into `info` + `pending`.
    body_stmts, ret_expr =
        _plate_hoist_invariants(body_stmts, ret_expr, ns, params, idxs; info, keep=public)

    # Trace once in isolation to discover EVERY fresh binding — including
    # submodel-internal flattened names — and the cell result type. The emit
    # trace below uses these StanTypes rather than re-parsing LHS syntax.
    #
    # A `@scan`'s carried array is one Stan variable, qualified by the join over
    # all its fills, but the probe reads a lag `x[t - 1]` at its setup binding's
    # qualifier: in `x[1] = d[1]` then `x[t] = x[t - 1] * p`, every lag reads data,
    # so a scratch `tmp = f(x[t - 1], d[t])` was stored once in transformed data,
    # reading the parameter `x` (snag deterministic-sc-bcbb5d7f). `floors` holds
    # each carried array's join (`_scan_raise_floors!`): the probe and the emit
    # trace read its lags at it, and the probe runs again until no join rises.
    # Each rerun raises some floor, so it ends; a chain `u[t] = v[t - 1]`,
    # `v[t] = v[t - 1] * p` takes one rerun per link, and a scan whose seeds
    # already carry the join (any stochastic one) is probed once, as before.
    # An array an enclosing loop owns comes with its floor (`scan_floors`).
    floors = Dict{Symbol,@NamedTuple{qual::Symbol, cv::Bool}}(scan_floors)
    # A plate nested in this loop's cell learns this loop's index and count here,
    # and leaves the declarations of its flattened storage as `recipes`: they are
    # traced at the root before this loop's own, so this loop's sizes may read them.
    # The count is resolved at the root only when a nested plate asks for it, so
    # a loop with none traces exactly as before.
    child_enclosing = length(idxs) != 1 || outer_lo[1] != 1 ? nothing : (;
        idx=_plate_global_name(info, only(idxs)),
        dim=Ref{Any}(() -> _with_trace_state(() -> _with_trace_state(info, :plate_context, nothing) do
            forward!(canonical(outer_dims[1]); info)
        end, info, :inline_pending, Any[])),
        recipes=Any[], flat_owner,
    )
    discovered = _plate_discover_scan(body_stmts, ret_expr, setup_stmts, params, iterables, idxs,
        probe_transform, scan_arrays, floors, child_enclosing; info, hide_owner=flat_owner, nested)
    if child_enclosing !== nothing && !isempty(child_enclosing.recipes)
        recipe_pending = _get_inline_pending(info)
        recipe_root = _plate_root_info(info)
        for recipe in child_enclosing.recipes
            emitted = _plate_trace_recipe(recipe; info=recipe_root)
            recipe_pending === nothing || push!(recipe_pending, emitted)
        end
        empty!(child_enclosing.recipes)
    end
    # Discovery keys its bindings by GLOBAL name, so a submodel's probe junk and
    # setup names carry its prefix (`hh___loopprobe_1`, `hh_eps1`).
    excluded = Set{Symbol}(_plate_global_name(info, s) for s in probe_exclude)
    fresh = probe_transform === nothing ? discovered.fresh :
        Pair{Symbol,Any}[p for p in discovered.fresh
                         if !_is_probe_junk_name(p.first; info) && !(p.first in excluded)]
    # A do-form cell binding that holds this cell's group of a nested plate's
    # ragged value under a name of its own (`picked = member.picked`, a field of
    # a sub-model's `return (; picked = rv_t, rv)`) collects as a two-level value,
    # as such a result does (`two_level` below): one flat vector under its own
    # name, filled over the nested plate's layout. Its value carries that plate's
    # owner mark, which the filter below reads as the plate's own storage (snag
    # `return-two-per-r-eae6be9c`). Only the cell's own `=` bindings collect:
    # the nested plate's names are that layout already, and `member ~ sub(…)`
    # names the sub-model's result, which a cell returning it collects.
    two_level_cells = OrderedDict{Symbol,Any}()
    if kind === :plate
        assigned = Set{Symbol}()
        for s in body_stmts
            fi = _plate_fresh_info(s)
            fi !== nothing && Meta.isexpr(s, :(=)) && push!(assigned, _plate_global_name(info, fi[1]))
        end
        for (f, T) in fresh
            f in assigned || continue
            record = _plate_two_level_record(T, idxs; info)
            record === nothing || expr(record.mem) === f || (two_level_cells[f] = (; record, T))
        end
        isempty(two_level_cells) ||
            (fresh = Pair{Symbol,Any}[p for p in fresh if !haskey(two_level_cells, p.first)])
    end
    # A nested plate's flattened storage and its per-cell views are laid out
    # across this loop's cells already: never this loop's cell bindings.
    fresh = Pair{Symbol,Any}[p for p in fresh if _plate_flat_owner(p.second) === nothing]
    # The trajectory of data a nested `@scan` observes (`_observed_scan_shadow`)
    # is laid out like the data, not per cell: declare it once, before this loop,
    # unless an enclosing loop already did.
    shadows = Pair{Symbol,Symbol}[p.first => _obs_shadow_of(p.second) for p in fresh
                                  if _obs_shadow_of(p.second) !== nothing]
    isempty(shadows) || (fresh = Pair{Symbol,Any}[p for p in fresh if _obs_shadow_of(p.second) === nothing])
    # Loop-local scratch (user decision `1rgglep`): the sugar's bare `tmp = …`
    # is a Stan local inside the loop body of each block that reads it, not
    # per-cell storage, so it is never written to the draws. A data-only one
    # keeps its transformed-data storage: computed once, and transformed data is
    # not an output either. A nested annotated loop's scratch is that loop's own
    # local, so this loop does not promote it.
    #
    # A tuple cell with a component whose size depends on the cell (a called
    # submodel's `return (; curve = gain * x, scale)` over a per-cell `x`) is
    # scratch in both forms: a Stan `array[…] tuple(…)` has one size per
    # component, so it has no collected form, and the submodel's parameters it
    # is built from are stored already. Each block's loop copy that reads it
    # declares it with that cell's sizes, `tuple(vector[n], real) cell = (…)`,
    # and `cell.curve` reads `cell.1` (decision `1u3kvwv`, snag
    # a-plate-cell-bin-0b519903). A plate RESULT such a tuple is refused below.
    cell_positions = Set{Symbol}(Iterators.flatten((idxs, params,
        (_plate_global_name(info, s) for s in Iterators.flatten((idxs, params))))))
    candidates = Set{Symbol}(_plate_global_name(info, get(fresh_rename, s, s)) for s in scratch)
    scratch_globals = Set{Symbol}(f for (f, T) in fresh
        if (f in candidates && _decl_role(T) !== :sampled && qual(T) !== :data) ||
            (_plate_is_tuple_cell(T) && !_plate_tuple_size_free(T, cell_positions)))
    fresh = Pair{Symbol,Any}[p for p in fresh
        if !(p.first in scratch_globals) && !get(p.second.info, :loop_scratch, false)]
    # Discovery sees a declared missing observation under its hygienic cell
    # name. Emission samples the promoted storage instead, so retain the names
    # here for both the storage declaration and its public predictive alias.
    unbound_cells = Symbol[f for (f, T) in fresh
        if (f in _model_observations(info) || _is_cv_observation(f; info)) && _decl_role(T) === :sampled]
    for f in unbound_cells
        _is_cv_observation(f; info) && _note_cv_observed!(f; info)
    end
    rv_type = rv === nothing ? nothing :
        rv_ct === nothing ? discovered.ret_type :
        _plate_resolve_cell_type(rv_ct, discovered.ret_type, outer_dims, rv; info)

    # A cell that returns a nested plate's ragged result (`fitted ~ component(…)`,
    # whose plate collects `vector[K[s]]` cells) collects as a two-level ragged
    # value: one flat vector named after the result, filled per cell over the
    # nested plate's flattened layout, and read as a `NestedRaggedVector` after
    # the loop (`_forward_flat_nested!`).
    two_level = rv === nothing ? nothing : _plate_two_level_record(rv_type, idxs; info)
    if rv !== nothing && two_level === nothing && rv_type isa StanType && center_type(rv_type) <: RaggedVector
        error(label, ": the cell returns a RaggedVector, which a plate collects only when it ",
            "is the result of a plate nested in the cell (a two-level ragged value). Return ",
            "a vector, or collect the plate nested in the cell.")
    end

    # An int-array plate RESULT stays unsupported (MVP): sampled int SIDE cells
    # promote, but collecting the loop's own return as an int array has no
    # outer representation yet. Refuse loudly rather than emitting it.
    if rv !== nothing && rv_type isa StanType &&
            center_type(rv_type) <: types.int && stan_ndim(rv_type) >= 1
        error("plate: unsupported per-cell type `", sigtype(rv_type), "` for `", rv,
            "` — a plate cannot collect an int-array result (MVP); collect a ",
            "scalar or vector cell, or declare the array at model scope.")
    end

    # A DETERMINISTIC (`=`-defined, `decl_role != :sampled`) `array[] int`
    # cell-local is an EPHEMERAL per-cell INDEX array — a `findall`/boolean-mask
    # result such as an explicit `idx = findall(c .== 1)`, or the index
    # `y[c .== 1]` lowers to. It is NEVER collected across cells (its length is
    # `sum(mask)`, inherently ragged), so it must NOT become an outer collection.
    # It also cannot survive as a loop-local: `distribute!` duplicates the plate
    # loop into a transformed-data copy (where the data-derived index is computed)
    # and a model copy (where the obs uses it), and a loop-local does not cross
    # between those scopes (stanc "Identifier not in scope"). So drop it from the
    # promoted set and INLINE its defining `name = rhs` into every use,
    # recomputing the index in whichever block routes the use. The boolean-mask
    # SUGAR (`y[c .== 1]`) has no binding to drop: its `findall` stays inline in
    # both traces of a plate (`_hoist_index`, builtin.jl) for the same reason.
    # (Snag plate-cell-int: a per-cell index array feeding cmt-keyed do-block obs.)
    #
    # A SAMPLED (`~`-defined) `int[K]` cell is NOT an index array — it is a
    # per-cell integer RESPONSE (an omitted response column in a kernel plate).
    # It stays in the promoted set and collects to an outer `array[N…] int[K]`
    # (fixed width) or a ragged flat-memory carrier (varying width), exactly like
    # a continuous response cell. (Snag omitted-integer-f59f449a.)
    #
    # Nor is an int array a NESTED loop collected over its own iterations — a
    # `@scan` step local (`k = d[t] - d[t-1]`, `int[T-1]` per cell) or a carried
    # int array. Its defining statement lives inside that loop, so there is
    # nothing here to inline. It promotes like its real-valued twin: an outer
    # `array[N…] int[K]`, or flat memory for a per-cell length. Dropping it left
    # an in-cell declaration that the transformed-data/model split puts out of
    # scope. (Snag deterministic-st-a7afc47c.)
    #
    # A DATA-ONLY one (`perm = sort_indices_asc(x)`, `idx = findall(c .== 1)` on
    # cell data) is instead STORED like every other data-only cell binding: a
    # transformed-data `array[outer…, K] int`, or flat `array[sum(len)] int`
    # memory with `__pl_len`/`__pl_end` for a per-cell length, computed once and
    # read back per cell in every block. Inlining could not reach it when the
    # binding sits inside a called submodel (no source statement here to
    # substitute), and recomputed it on every evaluation when it could. Only a
    # shape the stored path cannot declare keeps the inline fallback: a 2-D int
    # array, or a per-cell length under a multi-axis outer or inside a
    # submodel-scoped plate (`_plate_ragged_plan`'s limits). A parameter-dependent
    # int array cannot be stored (Stan has no int parameters): a cell-level one is
    # inlined, and one inside a called submodel stays a loop local, which
    # `distribute!` routes with the parameter-dependent statements that read it.
    # A cell-level pure ALIAS (`r = c`, `r = cs[i]`) computes nothing, so it
    # keeps the inline path: storing it would only copy data, and the aliased
    # program stays identical to the direct one (snag plate-cell-local-6cbd9608).
    # (Snag use-a-native-sli-0c201703.)
    alias_names = Set{Symbol}()
    for s in body_stmts
        fi = _plate_fresh_info(s)
        fi !== nothing && s isa Expr && s.head === :(=) && _plate_alias_rhs(s.args[2]) &&
            push!(alias_names, _plate_global_name(info, fi[1]))
    end
    stores_data_int(f, T) = qual(T) === :data && stan_ndim(T) == 1 && !(f in alias_names) && (
        !_plate_is_ragged_cell(T, cell_positions) ||
            (length(outer_dims) == 1 && !(info isa SubModel)))
    inline_int_names = Set{Symbol}(
        f for (f, T) in fresh if center_type(T) <: types.int && stan_ndim(T) >= 1 &&
            !(center_type(T) === types.int && _decl_role(T) === :sampled) &&
            !_is_loop_collection(T) && !stores_data_int(f, T)
    )
    if !isempty(inline_int_names)
        fresh = Pair{Symbol,Any}[p for p in fresh if !(p.first in inline_int_names)]
        inline_map = Dict{Symbol,Any}()
        kept = Any[]
        for s in body_stmts
            fi = _plate_fresh_info(s)
            if fi !== nothing && s isa Expr && s.head === :(=) &&
                _plate_global_name(info, fi[1]) in inline_int_names
                inline_map[fi[1]] = _subst_syms(s.args[2], inline_map)
            else
                push!(kept, s)
            end
        end
        body_stmts = Any[_subst_syms(s, inline_map) for s in kept]
        ret_expr = _subst_syms(ret_expr, inline_map)
    end
    for (_, T) in fresh
        n = get(T.info, :changing_count, nothing)
        n === nothing || _throw_return_size_local(n, "plate cell", :reassigned)
    end

    # `cell_types`/`fresh` are keyed by the GLOBAL (root-namespace) name of each
    # discovered cell binding; `rv` stays the do-block's LOCAL result name. For a
    # top-level plate these coincide, so the collision check compares rv's global
    # name against the fresh set.
    cell_types = Dict{Symbol,Any}(fresh)
    all_cell_types = copy(cell_types)
    # What the enclosing loop has no storage for can't be kept for each of its cells.
    if !isempty(nested)
        missed = sort!(String[string(f) for f in keys(cell_types) if !(f in nested)])
        isempty(missed) || _unsupported_nested_submodel(label, join(missed, "`, `"))
    end
    if rv !== nothing
        global_rv = _plate_global_name(info, rv)
        haskey(cell_types, global_rv) && error("plate: result `$rv` collides with a fresh binding in the do-block.")
        rv in keys(info) && _plate_context_entry(rv; info) !== nothing && error(
            "plate: collecting a `plate(...) do` result inside another compiler-owned loop ",
            "is not supported. For independent axes, use one `@plate for j in 1:J, s in 1:S` ",
            "and index the cell arrays explicitly.")
        rv in keys(info) && (flat_owner === nothing || _plate_flat_owner(info[rv]) !== flat_owner) &&
            error("plate: result `$rv` is already bound in model scope.")
        flat_owner === nothing || _check_submodel_name(info, rv)
        two_level === nothing && (all_cell_types[rv] = rv_type)
    end

    # How the author spells a name of this loop, for messages.
    own_name(f) = chopprefix(string(get(spellings, f, f)), string(_plate_global_name(info, ns), :_))
    # The loop around an annotated loop would take stored bounds for a value of its cell, which nothing
    # fills (todo `1t3u8h7`). It stores those that a nested loop leaves it (`_plate_leave_bounds`).
    nested_loop = startswith(label, "@") && _plate_in_enclosing_loop(info)
    reject_stored_bounds(f, bounds) = nested_loop && !isempty(bounds) && error(
        label, ": `", own_name(f), "` has a `", join(unique(bounds), "=` and a `"), "=` that differs between its ",
        "elements or between the rounds of this nested loop, which StanBlocks can't store for it yet. Draw it in ",
        "one loop over the cells of both, as in `@plate for c in 1:N`, outside any other loop.")
    # One that is not flattened would draw all its cells anew in each of its rounds.
    flatten_nested && flat_owner === nothing && rv === nothing && !isempty(cell_types) && _plate_in_enclosing_loop(info) && error(
        "plate: a `plate(…) do` inside another loop is supported if both loops have one axis and start at 1. Its cells ",
        "bind `", join(sort!(String[own_name(f) for f in keys(cell_types)]), "`, `"), "`. Write it as `@plate for`, ",
        "or as one loop over all the axes.")
    flat_owner === nothing || return _forward_flat_nested!(;
        enclosing, flat_owner, rv, rv_type, idxs, outer_dims, params, input_subst,
        body_stmts, ret_expr, cell_types, all_cell_types, unbound_cells, label, info,
    )

    # Collapse exactly one direct fixed-vector multivariate prior into a whole-
    # array sample. Discovery has already proved the cell type; recognition now
    # decides representation and removes only that `~` from the loop. The return
    # fill stays, preserving the public `matrix[K,N]` plate result.
    vectorized_sample = ret_expr === nothing ? nothing : _plate_vectorized_sample(
        body_stmts, ret_expr, params, idxs, outer_dims, cell_types; info,
    )
    vectorized_sample === nothing || (body_stmts = Any[])

    # A cell is ragged when its length depends on the per-cell position. That
    # position is aliased by the loop index AND the do-block param, each of which a
    # SubModel flattens (`g` ⇒ `sub_g`, `plate_i` ⇒ `sub_plate_i`) — so raggedness
    # must be tested against ALL of those names, not just the raw indices, or a
    # submodel-scoped ragged size (`K[sub_g]`) escapes detection and emits invalid
    # Stan (`matrix[K[sub_g], …]`).
    index_aliases = Set{Symbol}()
    for s in Iterators.flatten((idxs, params))
        push!(index_aliases, s)
        push!(index_aliases, _plate_global_name(info, s))
    end
    ragged_plans = Dict{Symbol,Any}()
    # Every cell binding is declared under its own name, so none of them may
    # name a carrier's lengths or ends.
    plan_taken = Set{Symbol}(keys(all_cell_types))
    for (f, T) in all_cell_types
        # A constrained cell's single size parameter becomes a DIMENSION of the
        # promoted Stan declaration (`array[N…] <ct>[K]`). Stan cannot declare a
        # data-varying constrained dimension, so an index-dependent `K` must be
        # refused loudly instead of emitting `array[n_g] cholesky_factor_corr[K[g]]`
        # for stanc to reject (the same rule the ragged constrained plan states).
        if _is_native_constrained_ct(center_type(T)) &&
           (stan_ndim(T) == 1 || center_type(T) <: types.stochastic_matrix) &&
           any(s -> _plate_depends_on(s, idxs), stan_size(T))
            stochastic = center_type(T) <: types.stochastic_matrix
            error(
                "plate: varying-size constrained cell `$f::$(stochastic ? nameof(center_type(T)) : sigtype(T))` ",
                "is not supported — Stan cannot declare `array[...] <ct>[K[plate_i]]`. ",
                stochastic ? "Give every cell the same size." :
                    "Declare the ragged constrained parameter at model scope and index it."
            )
        end
        # Only a plate RESULT reaches here: a cell binding of such a tuple is
        # loop-local scratch (above).
        _plate_is_tuple_cell(T) && !_plate_tuple_size_free(T, index_aliases) && error(
            "plate: `", get(spellings, f, f), "::", sigtype(T), "` collects a tuple across cells, ",
            "but a component's size varies by cell, which a Stan `array[…] tuple(…)` cannot ",
            "declare. Collect the fields instead: bind each varying field in the cell ",
            "(`curve = c.curve`) and end the cell with a fixed-size value (`c.scale`). A tuple ",
            "read only inside its cell needs no change."
        )
        _plate_is_ragged_cell(T, index_aliases) || continue
        f in nested && _unsupported_nested_submodel(label, f)
        ragged_plans[f] = info isa SubModel && length(idxs) == 1 ?
            _plate_ragged_plan(f, T, outer_dims, idxs, plan_taken; info=_plate_root_info(info),
                mem=f === rv ? _plate_global_name(info, rv) : f,
                idx=_plate_global_name(info, only(idxs))) :
            _plate_ragged_plan(f, T, outer_dims, idxs, plan_taken; info)
        # Sampling a varying-size matrix cell would target its `to_matrix`
        # reader, which neither a `~` nor a generated-quantities re-draw can
        # assign to yet.
        (ragged_plans[f].shape !== nothing && !_plate_is_steps_plan(ragged_plans[f]) &&
            f !== rv && _decl_role(T) === :sampled) && error(
            "plate: sampled matrix cell `", f, "::", sigtype(T), "` has a size that varies ",
            "by cell, which is not supported yet. Sample a `vector` cell of length rows * cols ",
            "and reshape it (`Z = to_matrix(z, rows, cols)`), or give the matrix a fixed size."
        )
    end
    # A ragged VECTOR cell's flat-memory carriers (lens/ends/mem) of a plate
    # inside a called submodel are declared at the root under flattened names and
    # indexed by the flattened loop index (`_plate_ragged_plan`). Integer and
    # matrix ragged cells there are not wired yet, nor is that submodel called
    # inside another compiler-owned loop, whose carriers would need promotion
    # through the enclosing loop.
    if info isa SubModel && !isempty(ragged_plans)
        # Name the actual ragged centers so the refusal stays precise for both
        # the vector shape the contract pins and the newer int shape.
        kinds = sort!(unique!([center_type(plan.cell_type) <: types.int ? "int" :
                               plan.shape === nothing ? "vector" :
                               _plate_is_steps_plan(plan) ? "array-of-vector" : "matrix"
                               for plan in values(ragged_plans)]))
        # Inside a one-axis loop's cell the plate is flattened instead
        # (`_forward_flat_nested!`); a multi-axis loop or a `@scan` keeps this.
        _plate_in_enclosing_loop(info) && error(
            "plate: ragged ", join(kinds, "/"), " cells inside a called @slic submodel that is ",
            "itself called inside a multi-axis plate or a @scan are not supported yet — call it ",
            "inside a one-axis plate or `@plate for`, use a fixed `vector[K]` cell here, or call ",
            "the submodel at model scope."
        )
        kinds == ["vector"] || error(
            "plate: ragged ", join(filter(!=("vector"), kinds), "/"), " cells inside a called ",
            "@slic submodel are not supported yet — use a fixed-size cell here, or lift the ",
            "ragged plate to model scope."
        )
    end
    cell_accessors = Dict{Symbol,Any}(
        f => plan.accessor for (f, plan) in ragged_plans if haskey(cell_types, f)
    )
    # A ragged matrix cell is written through its flat span, not its reader.
    cell_fills = Dict{Symbol,Any}(
        f => plan.fill for (f, plan) in ragged_plans
        if haskey(cell_types, f) && plan.fill !== nothing && plan.shape !== nothing
    )
    # A two-level cell binding reads as group `e` of its `NestedRaggedVector` and
    # is written through that group's flat span (its memory, `_forward_plate_assignment!`).
    for (f, (; record, T)) in two_level_cells
        e = _plate_global_name(info, only(idxs))
        cell_types[f] = T
        cell_accessors[f] = :(NestedRaggedVector($f, $(record.ends), $(record.groups))[$e])
        cell_fills[f] = :($f[nested_ragged_start($(record.ends), $(record.groups), $e):nested_ragged_end($(record.ends), $(record.groups), $e)])
    end

    # Positional do-block params still lower syntactically to per-cell input
    # accessors. Fresh names stay untouched: the trace-local promotion context
    # rewrites them while tracing, including names hidden inside submodels.
    loop_body = Any[_subst_syms(s, input_subst) for s in body_stmts
                    if !(_plate_is_bare_decl(s) && haskey(cell_types, _plate_global_name(info, s.args[1])))]
    if rv !== nothing
        ret_cell = _subst_syms(ret_expr, input_subst)
        if two_level !== nothing
            span = :(nested_ragged_start($(two_level.ends), $(two_level.groups), $(idxs[1])):nested_ragged_end($(two_level.ends), $(two_level.groups), $(idxs[1])))
            push!(loop_body, :($rv[$span] = ($ret_cell).mem))
        elseif haskey(ragged_plans, rv)
            plan = ragged_plans[rv]
            # Traced in this scope, so it reads the loop index by its own name.
            fill = _ragged_span(plan.mem, plan.ends, idxs[1])
            push!(loop_body, plan.shape === nothing ? :($fill = $ret_cell) :
                :($fill = to_vector($ret_cell)))
        else
            push!(loop_body, :($(_plate_cell_index(rv, rv_type, idxs)) = $ret_cell))
        end
    end

    # NB: build each iteration spec as `Expr(:(=), idx, lo:N)` — a hand-built
    # `Expr(:for, :(idx in 1:N), …)` yields an `:in` CALL spec, not the `:(=)`
    # form `forward!(::ForExpr)` asserts (a quoted `for` auto-normalizes it).
    loop = nothing
    for (idx, lo, dim) in reverse(collect(zip(idxs, outer_lo, outer_dims)))
        body = loop === nothing ? Expr(:block, loop_body...) : Expr(:block, loop)
        loop = Expr(:for, Expr(:(=), idx, :($lo:$dim)), body)
    end

    # Hoist declarations into the enclosing block exactly like an inline UDF,
    # then trace ONLY the loop under promotion. `forward!(::ForExpr)` binds the
    # loop index before its body, so promoted references can resolve `f[idx]`.
    pending = _get_inline_pending(info)
    # Bound-carrier fills that read a cell binding, traced after the loop
    # (`_plate_bound_fill!`).
    deferred = Any[]
    for (g, y) in shadows
        g in keys(_plate_root_info(info)) ||
            _declare_obs_shadow!(g, y; info=_plate_root_info(info), pending)
    end
    # Ragged vector cells get a data-sized flat-memory carrier. First materialise
    # each cell length in transformed data (this accepts arbitrary data-only size
    # expressions, not merely `K[i]`), then cumulative ends and flat storage.
    # The logical RaggedVector binding is installed after the emit trace so it
    # captures the memory declaration's final promoted qualifier.
    # Inside a called submodel they are declared at the root under flattened
    # names (`_plate_ragged_plan`), sized by the outer count resolved in the
    # submodel's scope, and filled over the flattened loop index; the submodel
    # binds each carrier's name to it, so its own statements (the result fill,
    # the view after the loop) resolve them.
    sub_ragged = info isa SubModel && !isempty(ragged_plans)
    rinfo = sub_ragged ? _plate_root_info(info) : info
    ragged_outer = !sub_ragged ? outer_dims[1] :
        _with_trace_state(info, :plate_context, nothing) do
            forward!(canonical(outer_dims[1]); info)
        end
    ragged_idx = sub_ragged ? _plate_global_name(info, idxs[1]) : idxs[1]
    bind_carrier!(name) = sub_ragged && _plate_bind_local!(info, name, rinfo[name])
    for plan in values(ragged_plans), carrier in _plate_ragged_size_carriers(plan)
        _emit!(pending, :($carrier :: int[$ragged_outer]); info=rinfo)
    end
    if !isempty(ragged_plans)
        sizing_body = Any[
            s for plan in values(ragged_plans) for s in _plate_ragged_sizing(plan, ragged_idx)
        ]
        sizing_loop = Expr(
            :for,
            Expr(:(=), ragged_idx, :(1:$ragged_outer)),
            Expr(:block, sizing_body...),
        )
        _emit!(pending, sizing_loop; info=rinfo)
        for plan in values(ragged_plans)
            _emit!(pending, :($(plan.ends) = cumulative_sum($(plan.lens))); info=rinfo)
            for s in _plate_ragged_steps_tables(plan, ragged_idx, ragged_outer)
                _emit!(pending, s; info=rinfo)
            end
            # Keep integer positions and Boolean masks distinct in flat
            # storage too. Both render as `array[total] int`.
            ct = center_type(plan.cell_type)
            mem_ct = ct <: types.int ? nameof(ct) : :vector
            mem_decl = Expr(:(::), plan.mem, Expr(:ref, mem_ct, :(sum($(plan.lens)))))
            emitted = forward!(canonical(mem_decl); info=rinfo)
            # The cell's support reaches its flat memory: a bound every coordinate
            # of every cell shares is a scalar bound, a nested scan's setup and
            # recurrence with different supports take a per-element bound vector,
            # and a data bound that depends on the cell (`lower=L[g]`) takes a
            # bound vector filled per cell (`_plate_ragged_cell_bound_carrier!`).
            T, per_coordinate = _plate_fold_inner_slices(plan.logical, plan.cell_type, index_aliases)
            cons, hoist, stored = _plate_take_bounds(T,
                _plate_promoted_constraints(plan.logical, T, index_aliases)..., all_cell_types)
            reject_stored_bounds(plan.logical, Symbol[first.(hoist); per_coordinate; first.(stored)])
            isempty(stored) || stan_ndim(T) == 1 || error(
                label, ": `", own_name(plan.logical), "::", sigtype(T), "` varies in size from cell to cell and has a `",
                first(first(stored)), "=` that differs between its entries, which is supported for a `vector` only.")
            sub_ragged && !isempty(hoist) && error(
                "plate: `", get(spellings, plan.logical, plan.logical), "` has a support that ",
                "depends on the cell, which a ragged cell inside a called @slic submodel does ",
                "not support yet — write the plate at model scope.")
            # The flat memory's per-element bound sits beside it (at the root in a
            # called submodel), filled over the same flattened index as its sizes.
            for key in per_coordinate
                cons = merge(cons, (; key => _plate_ragged_bound_carrier!(
                    plan, key, T, ragged_outer, ragged_idx, keys(all_cell_types); info=rinfo, pending, deferred)))
            end
            for (key, value) in hoist
                cons = merge(cons, (; key => _plate_ragged_cell_bound_carrier!(
                    plan, key, value, outer_dims[1], idxs[1]; info, pending)))
            end
            for (key, value) in stored
                start = :(ragged_start($(plan.ends), $ragged_idx))
                cons = merge(cons, (; key => _plate_round_bound_carrier!(
                    plan.mem, key, value, T, [(ragged_idx, 1, ragged_outer)], all_cell_types,
                    carrier -> Expr(:(::), carrier, :(vector[sum($(plan.lens))])),
                    carrier -> Expr(:ref, carrier, _ragged_offset(start, only(_plate_round_bounds(T).at)));
                    info=rinfo, pending, deferred)))
            end
            emitted = _plate_constrain_decl(plan.mem, emitted, cons; info=rinfo)
            _holds_flags(plan.cell_type) && (rinfo[plan.mem] = remake(rinfo[plan.mem]; flags=true))
            pending !== nothing && push!(pending, emitted)
            if plan.logical in unbound_cells
                # A values-free `maybecv` cell: tainting the storage before the
                # loop samples it makes the loop's draw a generated quantity.
                marked = _is_cv_observation(plan.logical; info) ? (; cv=true) : (;)
                rinfo[plan.mem] = remake(rinfo[plan.mem]; unbound_observation=plan.logical, marked...)
            end
            # Retain the carrier's OWN data-computable layout recipe for public
            # descriptor reflection.  The logical RaggedVector binding below
            # already preserves `(mem, ends)`, but `ends` is a transformed-data
            # value and therefore has no trace-time Julia value.  Keeping the
            # outer axis + per-cell size expression on the emitted memory
            # carrier lets `stan_descriptor` materialise inclusive ends against
            # the model's CURRENT data (including after `model(; data=...)`),
            # without parsing compiler-owned `__pl_*` names or borrowing a
            # sibling plate member's potentially different axis.  The recipe is
            # a canonical graph: an outer inferred from the first positional is
            # the raw Julia `:(length(it))`, which the descriptor's evaluator
            # cannot walk, so normalise it to the same form as an explicit
            # `outer=length(it)` (snag `stan-descriptor-18cffc24`). `lens` names
            # the per-group length array the flat memory is sized by
            # (`sum(lens)`), so the descriptor can resolve that size too (snag
            # `stan-descriptor-aa56f7f3`).
            rinfo[plan.mem] = if _plate_is_steps_plan(plan)
                # A nested `@scan`'s vector steps: laid out as three-level data
                # is, `segments` the ends of every step's vector and `groups`
                # each cell's ends counted in steps (the observed twin's layout).
                remake(rinfo[plan.mem]; ragged_observation_ends=plan.shape.steps.ends,
                    ragged_observation_groups=plan.shape.steps.groups)
            else
                remake(rinfo[plan.mem]; ragged_plate_layout=(;
                    logical=plan.logical,
                    ends=plan.ends,
                    lens=plan.lens,
                    outer=_plate_as_canonical(ragged_outer),
                    index=ragged_idx,
                    cell_size=plan.size_expr,
                ))
            end
            foreach(bind_carrier!, (plan.mem, plan.ends, plan.lens))
            plan.shape === nothing || foreach(bind_carrier!, (plan.shape.rows, plan.shape.cols))
            _plate_is_steps_plan(plan) &&
                foreach(bind_carrier!, (plan.shape.steps.ends, plan.shape.steps.groups))
        end
    end
    # Outer collection declarations. FRESH cell collections carry GLOBAL names, so
    # emit them at the ROOT to bind each once without re-flattening. The `rv` result
    # collection keeps its LOCAL name and emits under `info`, so a SubModel flattens
    # it to the parent AND binds the local alias the submodel's `return rv` needs.
    # For a top-level plate `root === info`, so this reduces to the original loop.
    root = _plate_root_info(info)
    # A submodel-scoped plate emits its FRESH cell collections at the ROOT (under
    # already-global names) but the `rv` result under `info`. The `outer=` dims are
    # submodel-LOCAL names: a data arg like `n_groups` ALIASES the caller's binding
    # (e.g. the caller's `G`) rather than gaining a `<sub>_` prefix, so the raw
    # symbol resolves under `info` but NOT at the root. Resolve each dim under `info`
    # ONCE, up front, to the StanExpr it names — matching how the cell core size `K`
    # (`stan_size(T)[1]`, kept as a StanExpr by `_plate_outer_decl`) already comes
    # resolved from the traced cell type. Because `forward!(::StanExpr)` is
    # idempotent, these resolved dims re-trace cleanly whether the decl is emitted at
    # the root (fresh cells) or under `info` (the `rv`), so both targets name the
    # caller's binding rather than a raw local that need not exist there. A top-level
    # plate keeps the raw dims (identity), leaving its emitted Stan byte-for-byte
    # unchanged.
    plate_outer = info isa SubModel ?
        _with_trace_state(info, :plate_context, nothing) do
            Any[forward!(canonical(d); info) for d in outer_dims]
        end : outer_dims
    # A scan whose recurrence runs `lo:hi` with `lo > 1` sizes its per-iteration
    # LOCALS by the iteration count and indexes them by `idx - (lo - 1)`: a local
    # exists only for the iterations that run, so `vector[hi]` storage would leave
    # `1:lo-1` as never-sampled improper-flat coordinates. The loop's own
    # model-scope arrays keep `hi` — the setup fills their `1:lo-1`.
    public_local = Dict{Symbol,Symbol}(_plate_global_name(info, p) => p for p in public)
    public_global = Set{Symbol}(keys(public_local))
    offset_axes = Bool[lo != 1 for lo in outer_lo]
    lo_offset(lo) = lo isa Integer ? lo - 1 : :($lo - 1)      # fold a literal `lo`
    local_outer = any(offset_axes) ?
        Any[lo == 1 ? d : :($d - $(lo_offset(lo))) for (d, lo) in zip(plate_outer, outer_lo)] :
        plate_outer
    # A `@scan`'s carried array (`x[1] ~ …` setup, `x[t] ~ …` recurrence) gets
    # its support coordinate by coordinate from those statements
    # (`_record_slice_support!`), not from the cell type: discovery types the
    # array from its FIRST statement, so the setup's support used to bound the
    # whole array — `x[1] ~ exponential(1.)` silently truncated an unbounded
    # recurrence to `vector<lower=0.0>[T] x`.
    scan_carried(f) = kind === :scan && f in public_global && length(idxs) == 1
    # The emit trace forwards each promoted cell accessor at the root, where the
    # loop index is bound under its flattened name; key the context idxs to match.
    global_idxs = Symbol[_plate_global_name(info, idx) for idx in idxs]
    # A per-coordinate bound carrier is declared at the root beside the storage
    # it bounds, so its fill loops run over the flattened indices, between
    # bounds resolved in this scope as `plate_outer` is: inside a called
    # submodel a loop's `lo` or size may name the submodel's keywords, which
    # the root does not bind. At model scope these are the loop's own spellings.
    root_lo = info isa SubModel ?
        _with_trace_state(info, :plate_context, nothing) do
            Any[lo isa Integer ? lo : forward!(canonical(lo); info) for lo in outer_lo]
        end : outer_lo
    # Storage position of a cell per axis, for a carrier laid out like the cell.
    local_positions = Any[lo == 1 ? idx : :($idx - $(lo_offset(rlo)))
                          for (idx, lo, rlo) in zip(global_idxs, outer_lo, root_lo)]
    # This loop's axes for the loop around it, which traces them outside this loop's scope.
    resolved_axes() = Any[(idx, traced_count(lo), traced_count(hi)) for (idx, lo, hi) in zip(global_idxs, root_lo, plate_outer)]
    traced_count(n) = n isa Integer || n isa StanExpr ? n : forward!(canonical(n); info)
    for (f, T) in all_cell_types
        haskey(ragged_plans, f) && continue
        (vectorized_sample !== nothing && f === vectorized_sample.global_name) && continue
        tgt = f === rv ? info : root
        own_axes = f === rv || f in public_global
        if f in nested
            # The enclosing loop has declared it already.
            accessor = _plate_nested_accessor(f, _plate_cell_index(f, T, own_axes ? global_idxs : local_positions); info)
            accessor === nothing && _unsupported_nested_submodel(label, f)
            cell_accessors[f] = accessor
            own_axes && _plate_bind_local!(info, public_local[f], root[f])
            continue
        end
        outer_for_f = own_axes ? plate_outer : local_outer
        T, per_coordinate = _plate_fold_inner_slices(f, T, index_aliases)
        cons, hoist, stored = scan_carried(f) ? ((;), Pair{Symbol,Any}[], Pair{Symbol,Any}[]) :
            _plate_take_bounds(T, _plate_promoted_constraints(f, T, index_aliases)..., all_cell_types)
        positions = own_axes ? global_idxs : local_positions
        axes = collect(Any, zip(global_idxs, root_lo, plate_outer))
        rounds = nothing
        if nested_loop && !scan_carried(f)
            reject_stored_bounds(f, Symbol[per_coordinate; first.(stored)])
            if _in_plate_probe(info) && !(isempty(cons) && isempty(hoist))
                cons, rounds = _plate_leave_bounds(f, T, cons, hoist, all_cell_types, resolved_axes(), positions)
                hoist = Pair{Symbol,Any}[]
            end
            reject_stored_bounds(f, first.(hoist))
        end
        if !isempty(hoist)
            info isa SubModel && error(
                "plate: hoisting an index-dependent constraint on `", f, "` inside a ",
                "called @slic submodel is not supported yet — declare `", f,
                "` at model scope."
            )
            cons = _plate_hoist_cell_constraints!(
                f, T, cons, hoist, idxs, outer_dims, id; lo=outer_lo[1], size=outer_for_f[1],
                position=positions[1], cell_names=keys(all_cell_types), info=tgt, pending, deferred,
            )
        end
        if !isempty(per_coordinate) && !scan_carried(f)
            # Traced at the root under the storage's flattened name (a cell's
            # name is flattened already; a do-form result's is the submodel's
            # local spelling), todo `1ten1ui`.
            cons = merge(cons, (; (key => _plate_slice_bound_carrier!(
                f === rv ? _plate_global_name(info, f) : f, key, T, outer_for_f, axes, positions,
                keys(all_cell_types); info=root, pending, deferred,
            ) for key in per_coordinate)...))
        end
        for (key, value) in stored
            g = f === rv ? _plate_global_name(info, f) : f
            cons = merge(cons, (; key => _plate_round_bound_carrier!(
                g, key, value, T, axes, all_cell_types, carrier -> _plate_outer_decl(carrier, T, outer_for_f),
                carrier -> _plate_within_cell(_plate_cell_index(carrier, T, positions), _plate_round_bounds(T).at);
                info=root, pending, deferred)))
        end
        decl = if scan_carried(f) && !(public_local[f] in column_cells) && _plate_cell_shape(T, f) === :vector
            # A carried array whose steps are vectors keeps one entry per step,
            # read and written whole (`_scan_vector_steps_decl`); one written
            # as a column (`x[:, t] ~ …`) keeps its matrix.
            cell_accessors[f] = Expr(:ref, f, global_idxs...)
            _scan_vector_steps_decl(f, T, outer_for_f)
        else
            # The steps of a recurrence that starts with a Boolean are integers.
            _plate_outer_decl(f, scan_carried(f) && stan_ndim(T) == 0 && center_type(T) <: types.int && isdefined(T.info, :entry) ?
                StanType(types.int; Base.structdiff(T.info, NamedTuple{(:entry,)})...) : T, outer_for_f)
        end
        emitted = forward!(canonical(decl); info=tgt)
        emitted = _plate_constrain_decl(f, emitted, cons; info=tgt)
        rounds === nothing || (tgt[f] = remake(tgt[f]; round_bounds=rounds))
        tgt === root && _note_stored!(f, info)
        f in unbound_cells && _is_cv_observation(f; info) &&
            (tgt[f] = remake(tgt[f]; unbound_observation=f, cv=true))
        if scan_carried(f)
            coverage = (; idx=_plate_global_name(info, idxs[1]),
                lo=forward!(canonical(outer_lo[1]); info),
                hi=forward!(canonical(plate_outer[1]); info))
            tgt[f] = remake(tgt[f]; scan_loop=coverage, slice_tiled=true)
        end
        # An int collection over this loop's iterations is promoted, not inlined,
        # by an ENCLOSING loop (`_is_loop_collection`).
        f !== rv && center_type(T) <: types.int && (tgt[f] = remake(tgt[f]; loop_collection=true))
        (_is_real_flag(T) || _holds_flags(T)) && (tgt[f] = remake(tgt[f]; flags=true))
        # Inside a called submodel an annotated loop's own array is declared at
        # the root under its flattened name; bind the submodel's local spelling
        # to it, as a do-form result is bound, so the scan's setup statements and
        # code after the loop (`return h`) resolve it.
        f in public_global && _plate_bind_local!(info, public_local[f], tgt[f])
        pending !== nothing && push!(pending, emitted)
    end
    if two_level !== nothing
        _emit!(pending, :($rv :: vector[$(stan_size(type(two_level.mem))[1])]); info)
        # `segments`: the ends of every innermost vector, as for the nested result;
        # `groups`: the ends of each outer cell, counted in those vectors.
        info[rv] = remake(info[rv]; ragged_observation_ends=expr(two_level.ends),
            ragged_observation_groups=expr(two_level.groups))
    end
    # A two-level cell binding: the same layout under its global name, at the root.
    for (f, (; record)) in two_level_cells
        _emit!(pending, :($f :: vector[$(stan_size(type(record.mem))[1])]); info=root)
        root[f] = remake(root[f]; ragged_observation_ends=expr(record.ends),
            ragged_observation_groups=expr(record.groups))
    end
    if vectorized_sample !== nothing
        emitted = _plate_emit_vectorized_sample!(
            vectorized_sample, plate_outer, index_aliases; info,
        )
        pending !== nothing && push!(pending, emitted)
    end
    # A scan's initial state (`x[1] ~ …`) is ordinary model-scope code on the
    # outer declarations just emitted: indexed sampling / fill on a fresh
    # declaration, traced here with no promotion context, in source order.
    for s in setup_stmts
        _emit!(pending, s; info)
    end
    if vectorized_sample !== nothing
        cell_accessors[vectorized_sample.global_name] =
            Expr(:ref, vectorized_sample.global_name, global_idxs...)
    end
    if any(offset_axes)
        shifted = Any[lo == 1 ? gi : :($gi - $(lo_offset(lo))) for (gi, lo) in zip(global_idxs, outer_lo)]
        for (f, T) in cell_types
            (f in public_global || haskey(cell_accessors, f)) && continue
            cell_accessors[f] = _plate_cell_index(f, T, shifted)
        end
    end
    ctx = (
        idxs=global_idxs, cell_types=cell_types, cell_accessors=cell_accessors,
        cell_fills=cell_fills, kind=kind, scan_arrays=Set{Symbol}(_plate_global_name(info, a) for a in scan_arrays),
        # The qualifier a carried array's lag reads take (`floors` above).
        scan_floors=Dict(_plate_global_name(info, a) => f for (a, f) in floors),
        parent=_plate_context(info),      # an enclosing loop's context, for nested loops
        around=_get_inline_pending(info), # where the statements before this loop wait (`_in_cell`)
        # Names a nested loop may not choose (`_plate_fresh_name!`): this loop's
        # own carriers and arrays from the start, then each nested loop's choice.
        claimed=union(Set{Symbol}(_plate_global_name(info, g) for g in values(fresh_rename)), public_global),
    )
    emitted_loop = _with_trace_state(info, :plate_enclosing, child_enclosing) do
        _with_trace_state(info, :plate_context, ctx) do
            forward!(canonical(loop); info)
        end
    end
    # The emit trace bound each scratch local as a plain `name = rhs` inside the
    # loop body. Mark the statement for distribution, and the binding for an
    # enclosing loop's discovery.
    if !isempty(scratch_globals)
        for g in scratch_globals
            g in keys(root) && (root[g] = remake(root[g]; loop_scratch=true))
        end
        emitted_loop = _loop_scratch_wrap(emitted_loop, scratch_globals)
    end
    # After the loop a two-level cell binding reads as its `NestedRaggedVector`.
    for f in keys(two_level_cells)
        storage = root[f]
        view = forward!(canonical(:(NestedRaggedVector($f, $(type(storage).info.ragged_observation_ends),
            $(type(storage).info.ragged_observation_groups)))); info=root)
        root[f] = remake(view; ragged_storage=storage)
    end
    # The emit trace binds submodel locals to current cells (`hh_h[hh_t]`).
    # After the loop every promoted local names its whole collection again,
    # including do-form side outputs, not only annotated loops' public arrays.
    _plate_restore_locals!(info, cell_types)
    bound_fills = _plate_deferred_bound_fills(deferred, keys(cell_types), ctx; info)
    # After the loop a ragged binding's name reads as the `RaggedVector` view over
    # its flat memory, which has the same Stan name, for the rest of the trace.
    # The view keeps the memory's layout and observation marks, which lookups by
    # that name read (a missing observation's twins), and the declaration itself,
    # which the lowering passes key by Stan name (`_restore_ragged_storage!`).
    storage = Dict{Symbol,Any}()
    for plan in values(ragged_plans)
        # Inside a called submodel the memory is a root declaration the emit
        # trace has re-typed since the submodel bound its name (a nested
        # `@scan` samples it there): read it, and rebind the name, at the root.
        # A stale binding restored a declaration that was never sampled
        # (todo `1ten1ui`).
        foreach(bind_carrier!, (plan.mem, plan.ends, plan.lens))
        mem = storage[plan.logical] = rinfo[plan.mem]
        view = forward!(canonical(_plate_ragged_view(plan)); info)
        marks = (; (k => v for (k, v) in pairs(type(mem).info)
                    if k in (:ragged_plate_layout, :unbound_observation))...)
        # A fresh cell binding of a submodel's plate has its flattened name
        # already: replace it at the root and rebind the submodel's spelling.
        target = info isa SubModel && plan.logical !== rv ? root : info
        target[plan.logical] = remake(view; marks..., ragged_storage=mem)
    end
    isempty(ragged_plans) || _plate_restore_locals!(info, cell_types)
    if two_level !== nothing
        storage_rv = info[rv]
        view = forward!(canonical(:(NestedRaggedVector($rv, $(two_level.ends), $(two_level.groups)))); info)
        info[rv] = remake(view; ragged_storage=storage_rv)
    end
    isempty(submodel_roots) || !_in_plate_probe(info) || _plate_mark_submodel_cells!(root, keys(cell_types), submodel_roots,
        union(Set{Symbol}(_plate_global_name(info, g) for g in values(fresh_rename)), public_global))
    # A missing observation's indexed samples draw once into their promoted
    # storage. Alias that completed storage after the loop, just as a top-level
    # declared missing response does; the alias inherits a ragged layout when
    # the storage is a flat plate carrier.
    twins = Any[]
    for f in unbound_cells
        # A `maybecv(:y)` cell's draw is `y_gen`, as the fit program's twin is.
        push!(twins, CanonicalExpr(_unbound_ragged_twin, _cv_public_name(f; info), get(storage, f, root[f])))
    end
    after = Any[bound_fills..., twins...]
    isempty(after) ? emitted_loop : CanonicalExpr(:block, emitted_loop, after...)
end
# ── A collecting plate nested in another loop's cell: flattened storage ─────
# Todo `0j4f77k` (F2 of snag `emit-stan-code-f-2c7ed92c`). A one-axis do-form
# plate traced inside the cell of an enclosing one-axis loop (a plate, a
# `@plate for`, or a called submodel inside one) stores every cell over the
# FLATTENED inner index: outer cell `e`, inner cell `s` is
#
#     k = ragged_start(<ns>__pl_nend, e) + s - 1
#
# where `<ns>__pl_n[e]` is the inner count of outer cell `e` (data) and
# `<ns>__pl_nend` its cumulative sum, so the inner plate's storage is one
# collection of `sum(<ns>__pl_n)` cells, the layout a `NestedRaggedVector` has.
# Promoting each inner collection per outer cell instead would resolve the inner
# cell's own names to the whole outer cell in its second trace, and an outer
# sizing table could not read inner tables filled inside the outer loop.
#
# The storage is declared once, at the root, before the enclosing loop: the
# first trace (inside the enclosing loop's discovery) binds it and leaves its
# declarations as `recipes`, which the enclosing loop traces at the real root
# before its own declarations; the second trace finds it bound and marked with
# this plate's owner key. The enclosing loop never promotes a marked binding.
# Seen from the enclosing cell, the plate result is its slice of the storage.
# The record of a cell value that is outer cell `idx`'s group of a nested
# plate's flattened ragged result (`NestedRaggedVector(mem, ends, nend)[idx]`).
_plate_two_level_record(T, idxs; info) = begin
    (T isa StanType && length(idxs) == 1 && center_type(T) <: RaggedVector) || return nothing
    record = get(T.info, :nested_ragged_group, nothing)
    record === nothing && return nothing
    group = record.group isa StanExpr ? expr(record.group) : record.group
    group === _plate_global_name(info, only(idxs)) ? record : nothing
end
_plate_cell_lines(args) = Any[s for a in args for s in
    (Meta.isexpr(a, :block) ? _plate_cell_lines(a.args) : (a,)) if !(s isa LineNumberNode)]
_plate_recipe_name(x::Expr) =
    x.head === :(::) && x.args[1] isa Symbol ? x.args[1] :
    x.head === :(=) && x.args[1] isa Symbol ? x.args[1] : nothing
_plate_recipe_name(_) = nothing
_plate_trace_recipe(recipe; info) = begin
    # A sizing loop runs over the enclosing loop's index name, which that loop's
    # discovery has bound: a traced `for` unbinds its index, so restore it.
    stmt = recipe.stmt
    idx = stmt isa Expr && stmt.head === :for ? stmt.args[1].args[1] : nothing
    saved = idx !== nothing && idx in keys(info) ? info[idx] : nothing
    emitted = _with_trace_state(info, :plate_context, nothing) do
        forward!(canonical(stmt); info)
    end
    saved === nothing || (info[idx] = saved)
    name = _plate_recipe_name(recipe.stmt)
    name === nothing && return emitted
    isempty(recipe.cons) || (emitted = _plate_constrain_decl(name, emitted, recipe.cons; info))
    info[name] = remake(info[name]; nested_flat_owner=recipe.owner, get(recipe, :marks, (;))...)
    emitted
end
_forward_flat_nested!(; enclosing, flat_owner, rv, rv_type, idxs, outer_dims, params,
        input_subst, body_stmts, ret_expr, cell_types, all_cell_types, unbound_cells, label, info) = begin
    isempty(unbound_cells) || error(
        label, ": a declared missing observation in a plate nested in another loop's ",
        "cell is not supported yet.")
    root = _plate_root_info(info)
    e = enclosing.idx
    enclosing.dim[] isa Function && (enclosing.dim[] = enclosing.dim[]())
    E = enclosing.dim[]
    s = _plate_global_name(info, only(idxs))
    index_aliases = Set{Symbol}()
    for a in Iterators.flatten((idxs, params))
        push!(index_aliases, a)
        push!(index_aliases, _plate_global_name(info, a))
    end
    # The inner count of the current outer cell, spelled at the root.
    n_e = _with_trace_state(info, :plate_context, nothing) do
        forward!(canonical(outer_dims[1]); info)
    end
    qual(n_e) === :data || error(
        label, ": the count of a plate nested in another loop's cell must be data; `",
        _plate_spelling(outer_dims[1]), "` is ", qual(n_e), "-qualified.")
    taken = Set{Symbol}(keys(all_cell_types))
    stored = replace(string(flat_owner), "." => "")
    counts = _plate_fresh_name!(Symbol(stored, :__pl_n), taken; info=root, owner=flat_owner)
    push!(taken, counts)
    nend = _plate_fresh_name!(Symbol(stored, :__pl_nend), taken; info=root, owner=flat_owner)
    total = :(sum($counts))
    k = :(ragged_start($nend, $e) + $s - 1)
    rv_g = rv === nothing ? nothing : _plate_global_name(info, rv)
    recipes = Any[
        (; stmt=:($counts :: int[$E]), owner=flat_owner, cons=(;)),
        (; stmt=Expr(:for, Expr(:(=), e, :(1:$E)), Expr(:block, :($counts[$e] = $n_e))), owner=flat_owner, cons=(;)),
        (; stmt=:($nend = cumulative_sum($counts)), owner=flat_owner, cons=(;)),
    ]
    cells = Pair{Symbol,Any}[]
    accessors = Dict{Symbol,Any}()
    # A cell whose length varies by inner cell is flat memory over `k`, with its
    # lengths and inclusive ends over `k` in transformed data.
    ragged = Dict{Symbol,Any}()
    for (f, T) in all_cell_types
        g = f === rv ? rv_g : f
        push!(cells, g => T)
        cons, hoist = _plate_promoted_constraints(g, T, index_aliases)
        isempty(hoist) && isempty(last(_plate_take_bounds(T, cons, hoist, all_cell_types))) || error(
            label, ": `", f, "` has a support that depends on the cell, which a plate nested ",
            "in another loop's cell does not support yet.")
        # Stored comparisons are conditions for who reads them (`_as_condition`).
        flags = _is_real_flag(T) || _holds_flags(T) ? (; flags=true) : (;)
        if !_plate_is_ragged_cell(T, index_aliases)
            # A scalar cell's storage is grouped by outer cell (`stan_descriptor`'s `segments`).
            marks = _plate_cell_shape(T, f) === :scalar ? (; ragged_observation_ends=nend, flags...) : flags
            push!(recipes, (; stmt=_plate_outer_decl(g, T, Any[total]), owner=flat_owner, cons, marks))
            accessors[g] = _plate_cell_index(g, T, Any[k])
            continue
        end
        (center_type(T) === types.vector && stan_ndim(T) == 1) || error(
            label, ": `", f, "::", sigtype(T), "` varies in size from cell to cell; a plate ",
            "nested in another loop's cell supports that for `vector` cells only.")
        size = stan_size(T)[1]
        qual(size) === :data || error(
            label, ": the length of `", f, "` must be data-computable, got a ", qual(size),
            "-qualified size.")
        lens = _plate_fresh_name!(Symbol(g, :__pl_len), taken; info=root, owner=flat_owner)
        push!(taken, lens)
        ends = _plate_fresh_name!(Symbol(g, :__pl_end), taken; info=root, owner=flat_owner)
        push!(taken, ends)
        sizing = Expr(:for, Expr(:(=), e, :(1:$E)), Expr(:block,
            Expr(:for, Expr(:(=), s, :(1:$counts[$e])), Expr(:block, :($lens[$k] = $(expr(size)))))))
        append!(recipes, Any[
            (; stmt=:($lens :: int[$total]), owner=flat_owner, cons=(;)),
            (; stmt=sizing, owner=flat_owner, cons=(;)),
            (; stmt=:($ends = cumulative_sum($lens)), owner=flat_owner, cons=(;)),
            # `stan_descriptor`'s `segments` end each inner cell, its `groups`
            # each outer cell (counted in inner cells): a two-level layout.
            (; stmt=:($g :: vector[sum($lens)]), owner=flat_owner, cons,
               marks=(; ragged_observation_ends=ends, ragged_observation_groups=nend, flags...)),
        ])
        accessors[g] = _ragged_span(g, ends, k)
        ragged[g] = (; lens, ends)
    end
    # First trace: bind the storage, and hand its declarations to the enclosing loop.
    if !(counts in keys(root))
        for recipe in recipes
            _plate_trace_recipe(recipe; info=root)
            push!(enclosing.recipes, recipe)
        end
    end
    foreach(((g, _),) -> _note_stored!(g, info), cells)
    loop_body = Any[_subst_syms(st, input_subst) for st in body_stmts]
    rv === nothing || push!(loop_body, :($rv = $(_subst_syms(ret_expr, input_subst))))
    loop = Expr(:for, Expr(:(=), only(idxs), :(1:$(outer_dims[1]))), Expr(:block, loop_body...))
    ctx = (
        idxs=Symbol[s], cell_types=Dict{Symbol,Any}(cells), cell_accessors=accessors,
        cell_fills=Dict{Symbol,Any}(), kind=:plate, scan_arrays=Set{Symbol}(),
        parent=_plate_context(info), around=_get_inline_pending(info), claimed=Set{Symbol}(first.(cells)),
    )
    # A plate nested in this one's cell would be a third level.
    deeper = (; idx=s, dim=Ref{Any}(n_e), recipes=Any[], flat_owner)
    emitted = _with_trace_state(info, :plate_enclosing, deeper) do
        _with_trace_state(info, :plate_context, ctx) do
            forward!(canonical(loop); info)
        end
    end
    # Seen from outer cell `e`, a value this plate stores is that cell's slice of
    # the storage: group `e` of a `NestedRaggedVector` for a ragged cell. Inside
    # a called sub-model that holds for its cell bindings (`rv_t`) as for its
    # result: without the rebind, a binding read after the loop (`return (; t =
    # rv_t, rv)`) still named the emit trace's last inner cell, whose size reads
    # the inner loop index (snag `return-two-per-r-eae6be9c`). At model scope the
    # root keeps naming a cell binding's whole storage, read after the outer loop.
    span = _ragged_range(nend, e)
    outer_view(g, T, f) = begin
        view_expr = haskey(ragged, g) ? :(NestedRaggedVector($g, $(ragged[g].ends), $nend)[$e]) :
            _plate_cell_shape(T, f) === :vector ? :($g[:, $span]) : :($g[$span])
        view = _with_trace_state(info, :plate_context, nothing) do
            forward!(canonical(view_expr); info=root)
        end
        remake(view; nested_flat_owner=flat_owner)
    end
    if info isa SubModel
        for (g, T) in cells
            g === rv_g && continue
            view = outer_view(g, T, g)
            for f in collect(keys(locals(info)))
                f isa Symbol && _plate_global_name(info, f) === g && _plate_bind_local!(info, f, view)
            end
        end
    end
    if rv !== nothing
        view = outer_view(rv_g, rv_type, rv)
        info isa SubModel ? _plate_bind_local!(info, rv, view) :
            (root[rv_g] = remake(view; ragged_storage=root[rv_g]))
    end
    emitted
end
# ── Annotated top-level loops: `@plate for … end` / `@scan begin … end` ──────
# Sugar over the shared inliner above (decisions `10mrh0f`, `1ntdzr8`,
# `1rgglep`, `1375uo5`). `canonical` keeps the annotated body RAW (like a
# do-block) so this pre-pass can classify statements syntactically:
#
#   x[i] ~ …  /  y[i] = …   indexed by the loop var → a MODEL-SCOPE array,
#                           registered under its own name (`public`), visible
#                           after the loop; every element assigned exactly once
#   t ~ …  /  tmp = …       bare fresh            → a per-iteration LOCAL,
#                           hoisted like a do-block cell binding (hygienic name)
#   y[i] ~ …  with `y` DATA                        → an observation
#   any write to an OUTER name                     → rejected (models never mutate)
#   x[i-k]  (`@scan` only)                         → a lag read of a carried array,
#                           resolved against the outer declaration (below)
#
# Current-index accesses `x[i]` of the loop's own arrays are desugared to the
# bare name, so the existing promotion context yields `x[i]` back at emit time;
# lag reads stay indexed. A `@scan` block's setup statements (`x[1] ~ …`) keep
# their literal indices and are traced at model scope before the loop.
_is_probe_junk_name(f::Symbol; info) = startswith(String(f), String(_plate_global_name(info, :__loopprobe_)))

_is_range_syntax(ix) = ix isa Expr && ix.head === :call && length(ix.args) == 3 && ix.args[1] === :(:)

# ── A scan's setup `@plate for` (`1ntdzr8`) ───────────────────────────────────
# `@scan begin @plate for i in 1:p; x[i] ~ …; end; for t in p+1:T … end end`:
# independent cells that fill the scan's own arrays at the cell index, ahead of
# the recurrence. The scan checks the block (`_scan_setup_plate`) and traces it
# at model scope before its loop as `Expr(:scan_setup_plate, <raw for>, fills)`,
# which `forward!` hands to the `@plate` inliner with `fills` as storage the
# scan has declared (`prefilled`): written at the cell index, never re-declared.
_is_setup_plate(s) = _annotated_loop(s) === :plate
_is_scan_setup_plate(s) = s isa Expr && s.head === :scan_setup_plate
_setup_plate_index(s) = s.args[1].args[1].args[1]
_setup_plate_body(s) = Any[a for a in s.args[1].args[2].args if !(a isa LineNumberNode)]
_scan_setup_bound(b, label, what; info) = begin
    v = b isa Integer ? _slice_int(b; values=true) :
        _slice_int(forward!(canonical(b); info); values=true)
    (v === nothing || v < 1) && error(
        label, ": ", what, " needs bounds that are integer literals or data ints ≥ 1; got `", b, "`.")
    v
end
_scan_setup_range(ix, label, what; info) = begin
    lo, hi = (_scan_setup_bound(b, label, what; info) for b in ix.args[2:3])
    lo <= hi || error(label, ": ", what, " is empty.")
    lo:hi
end
_scan_setup_plate_parts(s, label; info) = begin
    args = Any[a for a in s.args[3:end] if !(a isa LineNumberNode)]
    forx = length(args) == 1 ? args[1] : nothing
    (forx isa Expr && forx.head === :for && forx.args[2] isa Expr && forx.args[2].head === :block) ||
        error(label, ": a setup `@plate` is a loop `@plate for i in 1:p … end`; got `", s, "`.")
    head = forx.args[1]
    (head isa Expr && head.head === :(=) && head.args[1] isa Symbol && _is_range_syntax(head.args[2])) ||
        error(label, ": a setup `@plate for` iterates one range `i in 1:p`; got `", head, "`.")
    v = head.args[1]
    steps = _scan_setup_range(head.args[2], label, "the setup `@plate for $head`"; info)
    first(steps) == 1 || error(
        label, ": a setup `@plate for` fills the scan's first elements, `", v, " in 1:p`; got `", head,
        "`. Fill earlier elements in the plate too, or later ones in the recurrence.")
    (; forx, head, idx=v, steps, members=_setup_plate_body(Expr(:scan_setup_plate, forx)))
end
_scan_setup_plate(s, label, carried; observes, cover!, info) = begin
    (; forx, idx, steps, members) = _scan_setup_plate_parts(s, label; info)
    v = idx
    fills = Symbol[]
    for bs in members
        lhs = _stmt_lhs(bs)
        tl = _untyped_lhs(lhs)
        base = _ref_base(tl)
        (base === nothing || observes(tl, base)) && continue
        base in carried || error(
            label, ": the setup `@plate for ", v, "` fills only the scan's own arrays (",
            join(sort!(collect(carried)), ", "), "); declare `", base, "` outside the `@scan`.")
        tl.args[2:end] == Any[v] || error(
            label, ": the setup `@plate for ", v, "` fills `", base, "[", v,
            "]`, the scan's array at the cell index; got `", tl, "`.")
        base in fills && error(label, ": the setup `@plate for` assigns `", base, "[", v, "]` twice.")
        push!(fills, base)
    end
    isempty(fills) && error(
        label, ": a setup `@plate for ", v, "` fills one of the scan's arrays (",
        join(sort!(collect(carried)), ", "), ") at its index (`x[", v, "] ~ …`); this one fills none.")
    for f in fills
        cover!(f, steps)
    end
    Expr(:scan_setup_plate, forx, fills)
end
# `i - k` with `k` a literal Int ≥ 1 (bounds-checked) or a Symbol (a data int,
# resolved at trace time). Returns `k`, or `nothing` when `ix` is not a lag.
_annotated_lag(ix, idx::Symbol) = begin
    (ix isa Expr && ix.head === :call && length(ix.args) == 3 && ix.args[1] === :- &&
        ix.args[2] === idx) || return nothing
    k = ix.args[3]
    (k isa Integer && k >= 1) && return k
    k isa Symbol && return k
    nothing
end

# ── Observed carried arrays (`@scan` over bound data) ────────────────────────
# A scan whose recurrence observes DATA and reads it back at a lag
#
#     y[1] ~ normal(mu[1], sigma / sqrt(1 - phi^2))
#     for t in 2:T; y[t] ~ normal(mu[t] + phi * (y[t-1] - mu[t-1]), sigma); end
#
# is the conditional likelihood of `y`: each observation reads the observed past.
# Its predictive twin is NOT that statement with `_rng` in place of `~` — a
# one-step-ahead draw from the observed past is not a draw of `y` — but the
# whole trajectory: exactly the scan the same body runs when `y` is omitted. So
# every observation of a carried data array gets a SHADOW statement on `y_gen`,
# a compiler-owned declaration laid out like `y` itself, at the observation's
# own indices and with every read of the observed arrays redirected to their
# shadows. `y_gen` is an ordinary latent declaration that no likelihood reaches,
# so activity analysis re-draws it in generated quantities in step order — the
# prior-predictive machinery, unchanged. A deterministic statement that reads an
# observed array and feeds one of its observations (a carried residual,
# `err[t] = y[t] - nu`) is replayed on the shadows too (`err_gen`). Sampled
# statements are never replayed: like every other predictive twin, `y_gen` is
# drawn given the posterior latents.
#
# An observed array is written `y[i, c...]` — `y` dense data, `i` the scan step,
# `c...` the cell of an enclosing loop (none at top level) — or `ys[c][i]` for
# a group of nested-vector data, which reads its flat memory
# `ys.mem[ragged_start(ys.ends, c) + i - 1]` and is shadowed in the flat
# `ys_gen`. A step may itself be a vector (snag `observed-scan-wi-31b56d0f`):
# `y[i]` of nested-vector data `y`, or `ys[c][i]` of three-level data
# (`NestedRaggedVector`), each a span of the data's flat memory, shadowed at the
# same span of `y_gen` / `ys_gen`. The observations themselves stay (the model-block likelihood); their
# default per-cell twin is replaced by a per-element `y_likelihood`
# (`scan_observed`, passes.jl).
_scan_stmt_lhs_name(s) = begin
    lhs = _stmt_lhs(s)
    lhs === nothing && return nothing
    tl = _untyped_lhs(lhs)
    b = _ref_base(tl)
    b !== nothing ? b : tl isa Symbol ? tl : nothing
end
# Every name an expression reads as a value: call heads and keyword names are
# not reads (`normal(…; lower=lo)` reads `lo`, not `normal` or `lower`).
_value_syms!(acc, x) = acc
_value_syms!(acc, x::Symbol) = (push!(acc, x); acc)
_value_syms!(acc, x::Expr) = begin
    if x.head === :call
        foreach(a -> _value_syms!(acc, a), x.args[2:end])
    elseif x.head === :kw
        _value_syms!(acc, x.args[2])
    elseif x.head === :.
        _value_syms!(acc, _is_dotted_call(x) ? x.args[2] : x.args[1])
    else
        foreach(a -> _value_syms!(acc, a), x.args)
    end
    acc
end
# The flat-memory element of observed group `c` of nested-vector data `ys`.
_ragged_element(ys, c, i, mem=:($ys.mem)) = _ragged_entry(mem, :($ys.ends), c, i)
# The flat form of observed element `o` (`_observed_scan_shadow`'s `obs_ref`) at
# `step`, in `mem` (the data's own memory, or its shadow's): a scalar of group `c`
# of nested-vector data; or a vector step, the data's vector `step` at top level
# or, of three-level data (a `NestedRaggedVector`), group `c`'s innermost vector
# `ragged_start(ys.groups, c) + step - 1`.
_observed_flat_ref(o, step, mem) =
    !o.vstep ? _ragged_element(o.name, only(o.cell), step, mem) :
    _ragged_span(mem, :($(o.name).ends), isempty(o.cell) ? step :
        _ragged_entry_index(:($(o.name).groups), only(o.cell), step))
# `ys.mem[k]`, the flat form an observed group element is rewritten to: `ys`.
_ragged_mem_base(tl) =
    (tl isa Expr && tl.head === :ref && length(tl.args) == 2 && tl.args[1] isa Expr &&
        tl.args[1].head === :. && tl.args[1].args[1] isa Symbol && tl.args[1].args[2] == QuoteNode(:mem)) ?
        tl.args[1].args[1] : nothing
# `y[i][1]`, an entry of a group of nested data (snag `pointwise-likeli-481f9d83`):
# `y`, the base of a chain of at least two indexings, else `nothing`.
_ref_chain_base(tl) =
    (tl isa Expr && tl.head === :ref && tl.args[1] isa Expr && tl.args[1].head === :ref) ?
        (tl.args[1].args[1] isa Symbol ? tl.args[1].args[1] : _ref_chain_base(tl.args[1])) : nothing

_observed_scan_shadow(label, setup, body, t::Symbol, is_data; info) = begin
    ragged_data(x) = center_type(info[x]) <: RaggedVector
    nested_data(x) = center_type(info[x]) <: NestedRaggedVector
    # `(; name, step, cell, ragged, vstep)` for a reference to an element of
    # observed data, else `nothing`. `ragged`: read from the data's flat memory
    # (`_observed_flat_ref`); `vstep`: the step is a vector (`y[i]` with
    # `y::Vector{Vector}`, `ys[c][i]` with `ys::Vector{Vector{Vector}}`).
    obs_ref(e) = begin
        (e isa Expr && e.head === :ref) || return nothing
        b = e.args[1]
        if b isa Symbol
            (is_data(b) && !nested_data(b) && length(e.args) >= 2) || return nothing
            ragged_data(b) && return length(e.args) == 2 ?
                (; name=b, step=e.args[2], cell=Any[], ragged=true, vstep=true) : nothing
            return (; name=b, step=e.args[2], cell=e.args[3:end], ragged=false, vstep=false)
        end
        (b isa Expr && b.head === :ref && length(b.args) == 2 && b.args[1] isa Symbol &&
            length(e.args) == 2 && is_data(b.args[1])) || return nothing
        vstep = nested_data(b.args[1])
        (vstep || ragged_data(b.args[1])) || return nothing
        (; name=b.args[1], step=e.args[2], cell=Any[b.args[2]], ragged=true, vstep)
    end
    obs_lhs(s) = _is_tilde_stmt(s) ? obs_ref(_untyped_lhs(s.args[2])) : nothing
    # A setup plate observes an entire prefix, but runs its law once per
    # coordinate. Keep its binder on each statement until replay is ordered.
    original = setup
    plates = IdDict{Expr,NamedTuple}()
    setup = Any[]
    for s in original
        if _is_setup_plate(s)
            (; head, idx, members, steps) = _scan_setup_plate_parts(s, label; info)
            isempty(members) && error(label, ": a setup plate needs a nonempty body.")
            fills = filter(a -> obs_lhs(a) === nothing, members)
            plate = (; idx, steps, head, fills, prefix=s.args[1:end-1])
            for a in members
                a isa Expr || error(label, ": expected a setup statement in the plate.")
                plates[a] = plate
                push!(setup, a)
            end
        else
            push!(setup, s)
        end
    end
    observed = Set{Symbol}(o.name for o in (obs_lhs(s) for s in Iterators.flatten((setup, body))) if o !== nothing)
    none = (original, body, Dict{Symbol,Symbol}(), Dict{Symbol,Set{Int}}(), Dict{Symbol,Int}(), Dict{Symbol,Any}())
    isempty(observed) && return none
    # Every element reference of an observed array inside `e`.
    refs!(acc, e) = begin
        e isa Expr || return acc
        o = obs_ref(e)
        o !== nothing && o.name in observed && push!(acc, o)
        foreach(a -> refs!(acc, a), o === nothing ? e.args : vcat(o.cell, Any[o.step]))
        acc
    end
    # Carried: the scan reads the observed array back — anywhere in the setup,
    # or at another step than the current one in the recurrence. An array
    # observed per step and never read back (a state-space observation
    # `y[t] ~ normal(h[t], s)`) keeps its ordinary per-cell twin.
    carried = Set{Symbol}()
    for s in setup, o in refs!(Any[], _stmt_rhs(s)); push!(carried, o.name); end
    for s in body, o in refs!(Any[], _stmt_rhs(s))
        o.step === t || push!(carried, o.name)
    end
    isempty(carried) && return none
    # Deterministic statements on the path from an observed array back into one of
    # its observations: forward-reachable from the observed arrays and
    # backward-reachable from the observations' right-hand sides.
    stmts = collect(Iterators.flatten((setup, body)))
    det = [s for s in stmts if s isa Expr && s.head === :(=) && _scan_stmt_lhs_name(s) isa Symbol]
    is_carried_obs(s) = (o = obs_lhs(s); o !== nothing && o.name in carried)
    reaches = copy(carried)
    changed = true
    while changed
        changed = false
        for s in det
            n = _scan_stmt_lhs_name(s)
            n in reaches && continue
            isempty(intersect(_value_syms!(Set{Symbol}(), _stmt_rhs(s)), reaches)) && continue
            push!(reaches, n); changed = true
        end
    end
    needed = Set{Symbol}()
    for s in stmts
        is_carried_obs(s) && _value_syms!(needed, s.args[3])
    end
    changed = true
    while changed
        changed = false
        for s in det
            n = _scan_stmt_lhs_name(s)
            (n in needed && n in reaches) || continue
            before = length(needed)
            _value_syms!(needed, _stmt_rhs(s))
            changed |= length(needed) != before
        end
    end
    replayed = Set{Symbol}(n for n in (_scan_stmt_lhs_name(s) for s in det)
        if n in reaches && n in needed && !(n in carried) && !(n in observed))
    twins = Dict{Symbol,Symbol}(n => _gen_twin_name(n) for n in union(carried, replayed))
    bound_here = Set{Symbol}(n for n in (_scan_stmt_lhs_name(s) for s in stmts) if n !== nothing)
    root = _plate_root_info(info)
    for (n, g) in twins
        # A carried array's trajectory is the twin of its data at the root
        # (`_declare_obs_shadow!`); a replayed statement's is local.
        y_root = n in carried ? _observed_root_name(n; info) : nothing
        name = y_root === nothing ? g : _gen_twin_name(y_root)
        own(v) = y_root !== nothing && _obs_shadow_of(v) === y_root
        taken = g in bound_here || (g in keys(info) && !own(info[g])) ||
            (y_root !== nothing && name in keys(root) && !own(root[name]))
        taken && error(
            label, ": `", n, "` ", n in carried ? "is observed and read back by the scan" :
            "feeds an observation the scan reads back", ", so its simulated trajectory is named `", name,
            "` — but the model already binds `", name, "`. Rename that variable ",
            "(`<name>_gen` names are reserved for predictive twins).")
    end
    # Check the observations and the reads of the statements that are replayed:
    # one cell per observed array, its observations at a setup index/range or the
    # current step, and its reads at the current step or a lag.
    cells = Dict{Symbol,Any}()
    cover = Dict{Symbol,Set{Int}}(y => Set{Int}() for y in carried)
    recurring = Set{Symbol}()
    lags = Dict{Symbol,Int}()
    setup_steps(ix) = begin
        ix isa UnitRange && return ix
        _is_range_syntax(ix) && return _scan_setup_range(ix, label, "the setup slice `$ix`"; info)
        n = _scan_setup_bound(ix, label, "the setup index"; info)
        n:n
    end
    check_cell!(o, what) = begin
        c = get!(cells, o.name, o.cell)
        c == o.cell || error(
            label, ": `", o.name, "` is observed in cell `[", join(c, ", "), "]` but ", what,
            " reads cell `[", join(o.cell, ", "), "]` — a scan reads back only its own cell.")
    end
    for (in_setup, list) in ((true, setup), (false, body)), s in list
        o = obs_lhs(s)
        if o !== nothing && o.name in carried
            check_cell!(o, "an observation")
            if in_setup
                if haskey(plates, s)
                    idx = plates[s].idx
                    idx in keys(info) && error(label, ": a setup plate needs a fresh loop index.")
                    o.step === idx || error(label, ": an observed setup plate fills ",
                        "its observations at the plate index `", idx, "`.")
                end
                if o.step isa Expr && (o.vstep || _missing_series(info[o.name]) !== nothing)
                    error(label, ": a setup slice requires a fully observed series of scalar steps (`", o.name, "`).")
                end
                for step in setup_steps(haskey(plates, s) ? plates[s].steps : o.step)
                    step in cover[o.name] && error(label, ": the setup observes `", o.name, "[", step, "]` twice.")
                    push!(cover[o.name], step)
                end
            else
                o.step === t || error(
                    label, ": `", _untyped_lhs(s.args[2]), "`: an observed array the scan reads back ",
                    "is observed at the loop index `", t, "` in the recurrence — every element exactly once.")
                o.name in recurring && error(label, ": the recurrence observes `", o.name, "[", t, "]` twice.")
                push!(recurring, o.name)
            end
        end
        (is_carried_obs(s) || (s isa Expr && s.head === :(=) && _scan_stmt_lhs_name(s) in replayed)) || continue
        for r in refs!(Any[], _stmt_rhs(s))
            r.name in carried || continue
            check_cell!(r, "a replayed statement")
            haskey(plates, s) && r.step !== plates[s].idx && error(
                label, ": setup plate cells are independent, but `", r.name, "[", r.step, "]` reads another cell.")
            in_setup && continue
            r.step === t && continue
            k = _annotated_lag(r.step, t)
            k isa Symbol && (k = _slice_int(forward!(k; info); values=true))
            k isa Integer && k < 1 && (k = nothing)
            k === nothing && error(
                label, ": `", r.name, "` is read at step `", r.step, "`: a scan reads an observed array ",
                "back at the loop index or at a lag `", t, " - k` with `k ≥ 1`.")
            k isa Integer && (lags[r.name] = max(get(lags, r.name, 0), k))
        end
    end
    for y in carried
        y in recurring || error(
            label, ": `", y, "` is observed only in the setup but read back in the loop — ",
            "observe it in the loop too (`", y, "[", t, "] ~ …`).")
    end
    # The shadow of an observed element, and the flat form of a ragged one.
    gen_ref(o) = o.ragged ? _observed_flat_ref(o, o.step, twins[o.name]) :
        Expr(:ref, twins[o.name], o.step, o.cell...)
    flat(e) = begin
        e isa Expr || return e
        o = obs_ref(e)
        # A vector step is flattened only where it is observed: any other
        # `x[i]` of nested-vector data (a covariate, a group selection
        # `x[1:2]`) keeps its ordinary lowering.
        o !== nothing && o.ragged && (!o.vstep || o.name in observed) &&
            return _observed_flat_ref(o, flat(o.step), :($(o.name).mem))
        Expr(e.head, Any[flat(a) for a in e.args]...)
    end
    replay(e) = begin
        e isa Symbol && return e in replayed ? twins[e] : e
        e isa Expr || return e
        o = obs_ref(e)
        o !== nothing && o.name in carried && return gen_ref((; o..., step=replay(o.step)))
        e.head === :call && return Expr(:call, e.args[1], Any[replay(a) for a in e.args[2:end]]...)
        e.head === :kw && return Expr(:kw, e.args[1], replay(e.args[2]))
        _is_dotted_call(e) && return Expr(:., e.args[1], replay(e.args[2]))
        e.head === :. && return Expr(:., replay(e.args[1]), e.args[2:end]...)
        Expr(e.head, Any[replay(a) for a in e.args]...)
    end
    shadow(s) = begin
        lhs = s.head === :(=) ? s.args[1] : s.args[2]
        untyped = _untyped_lhs(lhs)
        renamed = replay(untyped)
        lhs isa Expr && lhs.head === :(::) && (renamed = Expr(:(::), renamed, lhs.args[2]))
        rhs = replay(_stmt_rhs(s))
        s.head === :(=) ? Expr(:(=), renamed, rhs) : Expr(:call, :~, renamed, rhs)
    end
    # Ordering keys, in terms of the original names: a statement fills
    # `(name, step)` (`step === nothing` for a local) and reads the elements its
    # right-hand side names.
    fill_key(s) = begin
        o = obs_lhs(s)
        o !== nothing && return (o.name, haskey(plates, s) ? plates[s].steps : o.step)
        lhs = _untyped_lhs(s.args[1])
        lhs isa Symbol ? (lhs, nothing) : (lhs.args[1], lhs.args[2])
    end
    read_keys!(acc, e) = begin
        if e isa Symbol
            e in replayed && push!(acc, (e, nothing))
        elseif e isa Expr
            o = obs_ref(e)
            if o !== nothing
                o.name in carried && push!(acc, (o.name, o.step))
                foreach(a -> read_keys!(acc, a), vcat(o.cell, Any[o.step]))
            elseif e.head === :ref && e.args[1] isa Symbol && e.args[1] in replayed
                push!(acc, (e.args[1], length(e.args) == 2 ? e.args[2] : nothing))
                foreach(a -> read_keys!(acc, a), e.args[2:end])
            else
                foreach(a -> read_keys!(acc, a), e.head === :call ? e.args[2:end] : e.args)
            end
        end
        acc
    end
    # A carried array with `missing` entries (missing_scans.jl): its
    # observations are rewritten per role, and its completed series is drawn
    # beside each shadow.
    partly = Dict{Symbol,Any}()
    vsteps = Set{Symbol}(o.name for o in (obs_lhs(s) for s in stmts) if o !== nothing && o.vstep)
    for y in carried
        ms = _missing_series(info[y])
        ms === nothing && continue
        y in vsteps && error(
            label, ": `", y, "` holds `missing` entries and each of its steps is a vector — ",
            "an observed scan completes missing entries only in a series of scalars, not yet ",
            "one of vectors. Pass complete data, or observe each margin as its own scalar series.")
        partly[y] = ms
    end
    mrw = isempty(partly) ? nothing :
        _missing_scan_rewrite(label, partly, replayed, obs_ref, obs_lhs, refs!, flat; info)
    # The shadows follow the originals of their part (setup, or one step), in an
    # order where each reads only shadows already filled. Source order does not
    # give one: the original `err[t] = y[t] - nu` may precede `y[t] ~ …` because
    # the observed `y[t]` is data, but its shadow reads the DRAW `y_gen[t]`. Lag
    # reads were filled at an earlier step.
    expand(list, in_setup) = begin
        out = Any[]; pending = Any[]
        emit(s, stmts) = if haskey(plates, s)
            plate = plates[s]
            loop = Expr(:for, plate.head, Expr(:block, stmts...))
            push!(out, obs_lhs(s) === nothing ? Expr(:macrocall, plate.prefix..., loop) : loop)
        else
            append!(out, stmts)
        end
        model(s) = mrw === nothing ? (flat(s),) : mrw.model(s)
        for s in list
            # Keep all state fills in their original setup plate, including
            # deterministic fills. Only the replay is ordered individually.
            if haskey(plates, s) && obs_lhs(s) === nothing
                fills = plates[s].fills
                s === first(fills) && emit(s, Iterators.flatten(model.(fills)))
            else
                emit(s, model(s))
            end
            if is_carried_obs(s) || (s isa Expr && s.head === :(=) && _scan_stmt_lhs_name(s) in replayed)
                push!(pending, s)
            end
        end
        # A joint draw defines every coordinate at once. A replay reading
        # any one of them must wait for that draw, even in a later statement.
        coordinates(key, s) = begin
            n, step = key
            in_setup && step !== nothing && (n in carried || n in replayed) || return (key,)
            haskey(plates, s) && step === plates[s].idx && (step = plates[s].steps)
            ((n, i) for i in setup_steps(step))
        end
        producer = Dict{Any,Int}()
        for (i, s) in enumerate(pending), k in coordinates(fill_key(s), s)
            producer[k] = i
        end
        # Visit each right-hand side once. Reads of several coordinates of
        # one draw give just one edge, since we build the edges reader by reader.
        readers = [Int[] for _ in pending]
        remaining = zeros(Int, length(pending))
        ready = BinaryMinHeap{Int}()
        for (i, s) in enumerate(pending)
            for key in read_keys!(Set{Any}(), _stmt_rhs(s)), k in coordinates(key, s)
                j = get(producer, k, 0)
                if j == 0
                    in_setup && first(k) in carried && error(
                        label, ": `", first(k), "[", last(k), "]` is read before it is filled by the scan.")
                    continue  # e.g. a lag filled on an earlier iteration
                end
                !isempty(readers[j]) && last(readers[j]) == i && continue
                push!(readers[j], i)
                remaining[i] += 1
            end
            iszero(remaining[i]) && push!(ready, i)
        end
        # Keep the first ready statement in source order, even when an
        # earlier statement just became ready. This preserves seeded draws.
        for _ in eachindex(pending)
            isempty(ready) && error(
                label, ": the observation of `", join(sort!(String.(collect(carried))), "`, `"),
                "` reads its own current value (through `", pending[findfirst(>(0), remaining)],
                "`) — a scan observes each element given earlier ones only.")
            i = pop!(ready)
            s = pending[i]
            emit(s, mrw === nothing ? (shadow(s),) : (shadow(s), mrw.completed(s)...))
            for j in readers[i]
                remaining[j] -= 1
                iszero(remaining[j]) && push!(ready, j)
            end
        end
        out
    end
    obs = Dict{Symbol,Symbol}(y => twins[y] for y in carried)
    expand(setup, true), expand(body, false), obs, cover, lags, cells
end
_obs_shadow_of(x::StanExpr) = _obs_shadow_of(type(x))
_obs_shadow_of(x::StanType) = get(x.info, :obs_shadow_of, nothing)
_obs_shadow_of(::Any) = nothing
# An int collection a loop declared over its own iterations (`_forward_loop_core!`).
_is_loop_collection(x::StanType) = get(x.info, :loop_collection, false)
# The name observed data `y` has at the root: the caller's data a submodel's
# keyword alias stands for (`obs = y` ⇒ `y`), or `y` itself at model scope.
_observed_root_name(y::Symbol; info) = begin
    # A partly missing series is bound to its position codes; its trajectory
    # is named after the series itself (missing_scans.jl).
    ms = _missing_series(info[y])
    ms === nothing || return ms.name
    b = expr(info[y])
    b isa Symbol && return b
    error("@scan: `", y, "` is observed and read back, so it must name data whose trajectory the ",
        "scan can simulate: a data variable (`", y, " = y`), a column (`", y, " = Y[:, j]`) or a ",
        "nested-vector group (`", y, " = ys[j]`, or the `y` of a `plate(ys) do y` cell). It is ",
        "bound to `", b, "`.")
end
# Declare the shadow of observed data `y` (the trajectory the scan simulates),
# laid out like `y` (a nested-vector `y` by its flat memory), once, and queue the
# declaration in `pending`. The shadow is `y`'s `<y>_gen` twin, so it is named
# after the data at the root and declared there: a scan in a called submodel
# observing a keyword alias `obs = y` simulates `y_gen`, as the same scan at
# model scope does. The scan's local spelling `g` is bound to it.
_declare_obs_shadow!(g::Symbol, y::Symbol; info, pending) = begin
    base = info[y]
    root = _plate_root_info(info)
    y_root = _observed_root_name(y; info)
    g_root = _gen_twin_name(y_root)
    ms = _missing_series(base)
    if !(g_root in keys(root))
        decl = if ms !== nothing
            # Laid out like the series' position codes, as reals.
            ms.ragged ? Expr(:(::), g_root, :(vector[num_elements($(ms.codes).mem)])) :
                Expr(:(::), g_root, Expr(:ref, :vector, stan_size(base)...))
        elseif center_type(base) <: Union{RaggedVector,NestedRaggedVector}
            mem_ct = center_type(type(base).info.arg_types.mem)
            Expr(:(::), g_root, Expr(:ref, mem_ct <: types.int ? :int : :vector, :(num_elements($y_root.mem))))
        else
            Expr(:(::), g_root, Expr(:ref, nameof(center_type(base)), stan_size(base)...))
        end
        emitted = forward!(canonical(decl); info=root)
        root[g_root] = remake(root[g_root]; obs_shadow_of=y_root)
        pending !== nothing && push!(pending, emitted)
    end
    _plate_bind_local!(info, g, root[g_root])
    nothing
end

# Inside a nested `@scan`, a cell's group of nested-vector data is spelled
# through the data (`y` ⇒ `ys[i]`), in both traces of the enclosing loop. An
# observed scan over it then reads `ys[i][t]` in each (`_observed_scan_shadow`),
# where the per-cell slice substituted only into the emit trace would hide it.
# A group of three-level data (`ys::Vector{Vector{Vector}}`, a vector per step)
# is spelled the same way.
_is_scan_macrocall(s) = _annotated_loop(s) === :scan
_nested_scan_container(T) = _plate_is_ragged_iterable(T) ||
    (T isa StanType && center_type(T) <: NestedRaggedVector)
_nested_scan_containers(stmts, params, iterables, idxs; info) = begin
    length(idxs) == 1 || return stmts
    subst = Dict{Symbol,Any}(a => Expr(:ref, it, only(idxs)) for (a, it) in zip(params, iterables)
        if _nested_scan_container(_plate_iterable_type(it, info)))
    isempty(subst) && return stmts
    Any[_is_scan_macrocall(s) ? _subst_syms(s, subst) : s for s in stmts]
end
# Inside a nested `@scan`, a fresh series spelled through the plate's index
# (`y[i][t] ~ …`, `y` bound nowhere) is the cell's own series, as `y[t] ~ …`
# is: the prior-predictive twin of an observed `ys[i][t]` scan whose data was
# left out (snag `observed-scan-wi-fdb54a0b`). Every `y[i]` of the plate body
# then names the cell `y`. A name bound outside the loop keeps its spelling.
_nested_scan_cell_series(stmts, idxs; info) = begin
    bound(b) = b in keys(info) &&
        !(_plate_context(info) !== nothing && _plate_context_entry(b; info) !== nothing)
    cell_ref(e) = e isa Expr && e.head === :ref && e.args[1] isa Symbol && e.args[2:end] == idxs
    names = Set{Symbol}()
    collect!(e) = begin
        e isa Expr || return
        lhs = _untyped_lhs(_stmt_lhs(e))
        (lhs isa Expr && lhs.head === :ref && cell_ref(lhs.args[1]) && !bound(lhs.args[1].args[1])) &&
            push!(names, lhs.args[1].args[1])
        foreach(collect!, e.args)
    end
    foreach(s -> _is_scan_macrocall(s) && collect!(s), stmts)
    isempty(names) && return stmts
    rewrite(e) = !(e isa Expr) ? e :
        (cell_ref(e) && e.args[1] in names) ? e.args[1] : Expr(e.head, Any[rewrite(a) for a in e.args]...)
    Any[rewrite(s) for s in stmts]
end
# A called submodel's keyword bound to a VIEW of the caller's data, a column
# `obs = Y[:, j]` or a nested-vector group `obs = ys[j]` (also the column or
# group a `plate(EachCol(Y)) do y` / `plate(ys) do y` / `@plate for y in ys`
# cell passes as `obs = y`), is observed
# by its `@scan` as that data, exactly as the same scan written in the caller
# observes `Y[t, j]` / `ys[j][t]`: its trajectory is `Y_gen` / `ys_gen`, its
# likelihood `Y_likelihood` / `ys_likelihood`. Each element reference `obs[s]`
# of an observed view is rewritten to that spelling, over fresh locals bound to
# the traced data and cell index. A group of three-level data, whose steps are
# vectors, is rewritten only when the scan reads it back: observed per step and
# never read back, it stays the group's ordinary per-cell observation.
_scan_reads_back(b::Symbol, setup, body, t) = begin
    found = Ref(false)
    walk(e, in_setup) = begin
        e isa Expr || return
        (e.head === :ref && length(e.args) == 2 && e.args[1] === b && (in_setup || e.args[2] !== t)) &&
            (found[] = true)
        foreach(a -> walk(a, in_setup), e.args)
    end
    foreach(s -> walk(_stmt_rhs(s), true), setup)
    foreach(s -> walk(_stmt_rhs(s), false), body)
    found[]
end
_scan_data_views(setup, body, t; info) = begin
    info isa SubModel || return setup, body
    observed = Set{Symbol}()
    for s in Iterators.flatten((setup, body))
        _is_tilde_stmt(s) || continue
        lhs = _untyped_lhs(s.args[2])
        (lhs isa Expr && lhs.head === :ref && length(lhs.args) == 2 && lhs.args[1] isa Symbol) &&
            push!(observed, lhs.args[1])
    end
    spell = Dict{Symbol,Any}()
    for b in observed
        b in keys(info) || continue
        view = _data_view(info[b])
        view === nothing && continue
        get(view, :vstep, false) && !_scan_reads_back(b, setup, body, t) && continue
        vb = Symbol(b, "__view")
        _plate_bind_local!(info, vb, view.base)
        cells = Symbol[]
        for (k, c) in enumerate(view.cell)
            push!(cells, Symbol(b, "__cell", k))
            _plate_bind_local!(info, cells[end], c)
        end
        spell[b] = view.ragged ? (s -> Expr(:ref, Expr(:ref, vb, only(cells)), s)) :
            (s -> Expr(:ref, vb, s, cells...))
    end
    isempty(spell) && return setup, body
    rw(e) = begin
        e isa Expr || return e
        (e.head === :ref && length(e.args) == 2 && e.args[1] isa Symbol && haskey(spell, e.args[1])) &&
            return spell[e.args[1]](rw(e.args[2]))
        Expr(e.head, Any[rw(a) for a in e.args]...)
    end
    Any[rw(s) for s in setup], Any[rw(s) for s in body]
end
# `(; base, cell, ragged)` when a traced value is a column `Y[:, j…]` or a group
# `ys[j]` of data, else `nothing`. A plate cell receives its group of
# nested-vector data as the inline projection
# `ys.mem[ragged_start(ys.ends, j):ragged_end(ys.ends, j)]`
# (`_plate_input_accessor`), which is the same group, and its column of an
# `EachCol(Y)` iterable as `col(Y, j)`, which is `Y[:, j]`.
_data_view(v) = nothing
_data_view(v::StanExpr) = begin
    qual(v) == :data || return nothing
    index(c) = c isa StanExpr && stan_ndim(c) == 0 && center_type(c) <: types.int
    named_data(b) = b isa StanExpr && expr(b) isa Symbol && qual(b) == :data
    # Group `j` of three-level data `ys` (builtin.jl `_read_group`): a
    # RaggedVector construction that records `ys` and `j`.
    nr = _nested_ragged_record(v)
    if nr !== nothing
        m = expr(nr.mem)
        x = m isa CanonicalExpr && head(m) === Base.getfield ? m.args[1] : nothing
        (named_data(x) && center_type(x) <: NestedRaggedVector && index(nr.group)) || return nothing
        return (; base=x, cell=Any[nr.group], ragged=true, vstep=true)
    end
    g = _ragged_group_projection(v)
    if g !== nothing
        (qual(g.base) == :data && center_type(g.base) <: RaggedVector && index(g.group)) || return nothing
        return (; base=g.base, cell=Any[g.group], ragged=true)
    end
    e = expr(v)
    e isa CanonicalExpr || return nothing
    if head(e) === builtin.col
        (length(e.args) == 2 && named_data(e.args[1]) && index(e.args[2])) || return nothing
        return (; base=e.args[1], cell=Any[e.args[2]], ragged=false)
    end
    head(e) === getindex || return nothing
    base = e.args[1]
    named_data(base) || return nothing
    if center_type(base) <: RaggedVector
        (length(e.args) == 2 && index(e.args[2])) || return nothing
        return (; base, cell=Any[e.args[2]], ragged=true)
    end
    (length(e.args) >= 3 && e.args[2] isa Colon && all(index, e.args[3:end])) || return nothing
    (; base, cell=Any[e.args[3:end]...], ragged=false)
end
# The annotated loops (`@plate for`, `@scan begin`) written inside `e`, as the
# kinds of the deepest chain of them, outermost first (`[:scan, :scan]`).
_annotated_nesting(e) = begin
    e isa Expr || return Symbol[]
    deepest = Symbol[]
    # A setup plate fills the scan's existing storage before the recurrence.
    # It adds no axis to the promoted declaration. Keep the ordinary depth
    # check for every annotated loop in the recurrence or inside a setup fill.
    scan = _is_scan_macrocall(e) && e.args[end] isa Expr && e.args[end].head === :block
    for a in (scan ? e.args[end].args : e.args)
        chain = _annotated_nesting(a)
        scan && chain == [:plate] && _is_setup_plate(a) && continue
        length(chain) > length(deepest) && (deepest = chain)
    end
    kind = _annotated_loop(e)
    kind === nothing ? deepest : pushfirst!(deepest, kind)
end
# `h[t] ~ sub(…)` in a `@scan` inside another loop.
_reject_carried_call(label, lhs) = error(
    label, ": `", lhs, " ~ …` calls a submodel for an array that the recurrence carries, which is not ",
    "supported inside another loop yet. Give the value a name first: `v ~ …; ", lhs, " = v`.")
# Annotated loops nest two levels deep: an enclosing loop promotes the nested
# loop's arrays and locals to its own storage and composes their indices with
# its accessor (`h[t, j]`), one level at a time. A third level would need that
# composition through two enclosing loops, which is not built: it failed inside
# the tracer or emitted mis-indexed Stan (`c[i][k] = …` for the element
# `c[i][k, j]`), so it is refused here, naming the chain.
_reject_third_annotated_level(kind::Symbol, raw) = begin
    inner = _annotated_nesting(raw)
    length(inner) >= 2 || return nothing
    kinds = Symbol[kind; inner[1:2]]
    spell(k) = k === :plate ? "`@plate for`" : "`@scan`"
    fold = any(i -> kinds[i] === kinds[i+1] === :plate, 1:2) ?
        " Two adjacent `@plate for` levels fold into one loop over both axes " *
        "(`@plate for i in 1:I, j in 1:J`), leaving two levels." : ""
    error("@", kind, ": annotated loops nest at most two levels deep; this one nests three (",
        join(spell.(kinds), " holding "), "), which is not supported yet.", fold)
end
# `prefilled`: arrays an enclosing scan declared that this loop, its setup
# `@plate for` (`_scan_setup_plate`), fills at the cell index.
_forward_annotated_loop!(kind::Symbol, raw; info, prefilled=Set{Symbol}()) = begin
    label = kind === :plate ? "@plate" : "@scan"
    _reject_third_annotated_level(kind, raw)
    # ── 1. Split the annotated form into setup statements + the loop ─────────
    if kind === :plate
        (raw isa Expr && raw.head === :for) || error(
            label, ": expected `@plate for i in 1:N … end`, got `", raw, "`.")
        setup_raw = Any[]
        forx = raw
    else
        (raw isa Expr && raw.head === :block) || error(
            label, ": expected `@scan begin <setup…>; for i in lo:hi … end end`, got `", raw, "`.")
        stmts = Any[s for s in raw.args if !(s isa LineNumberNode)]
        isempty(stmts) && error(label, ": empty block.")
        (stmts[end] isa Expr && stmts[end].head === :for) || error(
            label, ": the block must END with the recurrence `for` loop; setup statements go before it.")
        any(s -> s isa Expr && s.head === :for, stmts[1:end-1]) && error(
            label, ": exactly one `for` loop, and it must be the LAST statement of the block.")
        setup_raw = stmts[1:end-1]
        forx = stmts[end]
    end
    head_raw, body = forx.args
    (body isa Expr && body.head === :block) || error(label, ": the loop body must be a block.")
    # `local x …` loop-body bindings may shadow a name bound outside the loop.
    body_args, shadow_list = _unwrap_cell_locals(body.args, label)
    body = Expr(:block, body_args...)
    shadow = Set{Symbol}(shadow_list)
    binds = (head_raw isa Expr && head_raw.head === :block) ? head_raw.args : Any[head_raw]
    binds = Any[b for b in binds if !(b isa LineNumberNode)]
    # ── 2. Iteration head: ranges (`1:N`, `lo:hi`) or ONE container clause ──
    id = _next_inline_id(info)
    idxs = Symbol[]; outer_lo = Any[]; outer_dims = Any[]
    params = Symbol[]; iterables = Any[]
    for b in binds
        (b isa Expr && b.head === :(=) && b.args[1] isa Symbol) || error(
            label, ": each loop clause must bind `var in <range or container>`, got `", b, "`.")
        var, src = b.args
        var in keys(info) && error(label, ": loop variable `", var, "` is already bound in model scope.")
        # `eachindex(x)` is the index range `1:length(x)`, not a container of
        # elements: the loop variable must be the loop index, or `out[i] = …`
        # reads as a write away from it.
        if src isa Expr && src.head === :call && length(src.args) == 2 && src.args[1] === :eachindex
            src = Expr(:call, :(:), 1, Expr(:call, :length, src.args[2]))
        end
        if src isa Expr && src.head === :call && length(src.args) == 3 && src.args[1] === :(:)
            lo, hi = src.args[2], src.args[3]
            kind === :plate && lo != 1 && error(
                label, ": a plate iterates a full `1:N` range (got `", src,
                "`); use `@scan` for a recurrence over `lo:hi`.")
            push!(idxs, var); push!(outer_lo, lo); push!(outer_dims, _plate_data_count(hi; info))
        else
            kind === :scan && error(label, ": iterate over a range `lo:hi`, not a container (`", src, "`).")
            push!(params, var); push!(iterables, src)
        end
    end
    if !isempty(params)
        (isempty(idxs) && length(params) == 1) || error(
            label, ": mixing range axes with a container clause is not supported — ",
            "iterate ONE container (`for di in doses`) or ranges.")
        push!(idxs, Symbol(:plate_i, "__pl_", id))
        push!(outer_lo, 1); push!(outer_dims, _plate_data_count(:(length($(iterables[1]))); info))
    end
    (kind === :plate || length(idxs) == 1) || error(label, ": a scan has exactly one axis.")
    input_subst = Dict{Symbol,Any}()
    for (a, it) in zip(params, iterables)
        input_subst[a] = _plate_input_accessor(it, idxs, info)
    end
    body_raw = _nested_scan_containers(Any[s for s in body.args if !(s isa LineNumberNode)],
        params, iterables, idxs; info)
    kind === :plate && (body_raw = _nested_scan_cell_series(body_raw, idxs; info))
    isempty(body_raw) && error(label, ": empty loop body.")
    is_data(name) = name in keys(info) && qual(info[name]) == :data && !_is_from_submodel(name, info)
    obs_twins = Dict{Symbol,Symbol}(); obs_cover = Dict{Symbol,Set{Int}}(); obs_lags = Dict{Symbol,Int}()
    obs_cells = Dict{Symbol,Any}()
    if kind === :scan
        setup_raw, body_raw = _scan_data_views(setup_raw, body_raw, idxs[1]; info)
        setup_raw, body_raw, obs_twins, obs_cover, obs_lags, obs_cells =
            _observed_scan_shadow(label, setup_raw, body_raw, idxs[1], is_data; info)
        # The shadow is declared once, before the outermost loop: here at model
        # scope, or by the enclosing loop that discovers it in its probe
        # (`_forward_loop_core!`), in whose emit trace it is already bound.
        for (y, g) in obs_twins
            _declare_obs_shadow!(g, y; info, pending=_get_inline_pending(info))
        end
    end
    obs_gens = Set{Symbol}(values(obs_twins))
    # A statement this loop does not own: an observation of data (`y[i] ~ …`, or
    # the flat `ys.mem[k] ~ …` an observed group element is rewritten to), or the
    # shadow of an observed array, which the trajectory declaration owns.
    is_obs_or_shadow(tl, base) = base !== nothing ? (is_data(base) || base in obs_gens) :
        ((b = _ragged_mem_base(tl)) !== nothing && is_data(b)) ||
        ((b = _ref_chain_base(tl)) !== nothing && is_data(b))
    # Only a `~` observes data; an `=` fill of a data name would rebind it.
    reject_data_fill(s, base) = begin
        base === nothing && (base = _ref_chain_base(_untyped_lhs(_stmt_lhs(s))))
        (s.head === :(=) && base !== nothing && is_data(base)) && error(
            label, ": `", base, "[…] = …` writes to the data input `", base, "` — SB models never ",
            "mutate; give the loop's array another name.")
    end
    # NESTED loops: this loop is traced twice by an enclosing plate / annotated
    # loop — first in its discovery probe (no enclosing context: we declare our
    # arrays and locals as usual, the enclosing loop discovers and promotes them
    # to per-cell storage), then in its emit trace, where every such name is
    # already OWNED by the enclosing context. Owned names are neither rejected as
    # outer writes nor re-declared; their accesses stay indexed and compose with
    # the enclosing accessor (`forward!(::CanonicalExprV{:getindex})`).
    owned(name) = _plate_context(info) !== nothing && _plate_context_entry(name; info) !== nothing
    idx_list = join(idxs, ", ")
    # The index of a fill this loop owns: the loop index itself (a scalar cell), or
    # — for one axis — the plate's own vector-cell accessor `[:, j]` (a `vector`
    # per cell, collected as a matrix with cells in columns; the desugared bare
    # binding is the cell, exactly as the do-form's fresh `z::vector[K]`).
    is_cell_index(ix) = ix == idxs || (length(idxs) == 1 && ix == Any[Symbol(":"), idxs[1]])
    # ── 3. Classify LHS forms of the loop body ───────────────────────────────
    public = Set{Symbol}()            # model-scope arrays this loop declares
    owned_arrays = Set{Symbol}()      # arrays an enclosing loop already promoted
    submodel_roots = Set{Symbol}()    # what submodel calls bind here, if a loop is around this one
    calls_submodel(s) = _plate_in_enclosing_loop(info) && _is_tilde_stmt(s) && _calls_submodel(_stmt_rhs(s); info)
    filled_in_body = Set{Symbol}()
    column_cells = Set{Symbol}()      # filled as a column, `x[:, i]`
    locals = Symbol[]
    scratch_locals = Set{Symbol}()    # the `=` ones: loop-local scratch (`1rgglep`)
    for s in body_raw
        lhs = _stmt_lhs(s)
        lhs === nothing && continue
        tl = _untyped_lhs(lhs)
        base = _ref_base(tl)
        reject_data_fill(s, base)
        is_obs_or_shadow(tl, base) && continue          # `y[i] ~ …`: an observation
        if base !== nothing && base in prefilled
            # The enclosing scan's array, written in place at the cell index.
            tl.args[2:end] == idxs || error(
                label, ": `", tl, "`: a setup `@plate for` fills the scan's array at the loop index (`",
                base, "[", idx_list, "]`) — every element exactly once.")
            base in filled_in_body && error(
                label, ": `", base, "[…]` is assigned twice in the loop body — every element exactly once.")
            push!(filled_in_body, base)
        elseif base !== nothing
            owned(base) || base in keys(info) && error(
                label, ": `", base, "[…]` writes to a value bound outside the loop — ",
                "SB models never mutate; give the loop its own array.")
            is_cell_index(tl.args[2:end]) || error(
                label, ": `", tl, "`: an array this loop fills is written only at the loop index ",
                "(`", base, "[", idx_list, "]`, or a whole vector cell `", base, "[:, ", idx_list,
                "]`) — every element exactly once.")
            base in filled_in_body && error(
                label, ": `", base, "[…]` is assigned twice in the loop body — every element exactly once.")
            # `u[j] ~ sub(…)` in a nested loop: a submodel binds a name, not an element.
            submodel = calls_submodel(s)
            submodel && kind === :scan && _reject_carried_call(label, tl)
            submodel && push!(submodel_roots, base)
            push!(owned(base) && !submodel ? owned_arrays : public, base); push!(filled_in_body, base)
            tl.args[2:end] == idxs || push!(column_cells, base)
        elseif tl isa Symbol
            if tl in params
                tl in shadow && error(
                    label, ": `", tl, "` is the loop's container element; `local` cannot declare it again.")
                # `d ~ dist(…)` on the container clause's element is an observation
                # on the per-cell slice (the do-form's `yi ~ …`); assigning it is not.
                (s isa Expr && s.head === :call) || error(
                    label, ": cannot assign the container element `", tl, "`.")
                continue
            end
            tl in keys(info) && !(tl in shadow) && error(
                label, ": `", tl, "` is bound outside the loop — SB models never mutate; ",
                "index it (`", tl, "[", idx_list, "]`) for a per-cell array, declare a loop-local ",
                "that shadows it (`local ", s, "`), or move it outside.")
            tl in idxs && error(label, ": cannot assign the loop variable `", tl, "`.")
            push!(locals, tl)   # a bare fresh name: a per-iteration local (`1rgglep`)
            s.head === :(=) && push!(scratch_locals, tl)
        else
            error(label, ": unsupported statement LHS `", lhs, "`.")
        end
    end
    # ── 4. Setup statements (scan): fills of the loop's arrays before the
    #    recurrence (`1ntdzr8`) — at a literal index (`x[1] ~ …`), over a slice
    #    (`x[1:p] ~ multi_normal(…)`), or by a nested `@plate for i in 1:p`
    #    block (`x[i] ~ …`). A bound is a literal or a data int, so coverage is
    #    decided at trace time; the emitted Stan keeps the bound as written. ─
    setup_cover = Dict{Symbol,Set{Int}}()
    setup_stmts = Any[]
    setup_plain = Set{Symbol}()       # ordinary setup statements' LHS (model-scope, not per-cell)
    cover!(base, r) = begin
        cov = get!(setup_cover, base, Set{Int}())
        for k in r
            k in cov && error(label, ": setup assigns `", base, "[", k, "]` twice.")
            push!(cov, k)
        end
        push!(owned(base) ? owned_arrays : public, base)
    end
    for s in setup_raw
        if _is_setup_plate(s)
            push!(setup_stmts, _scan_setup_plate(s, label, filled_in_body;
                observes=is_obs_or_shadow, cover!, info))
            continue
        end
        lhs = _stmt_lhs(s)
        tl = _untyped_lhs(lhs)
        base = _ref_base(tl)
        tl === nothing || reject_data_fill(s, base)
        if tl !== nothing && is_obs_or_shadow(tl, base)
            push!(setup_stmts, s)                       # an observation, traced at model scope
            continue
        end
        if base !== nothing
            calls_submodel(s) && _reject_carried_call(label, tl)
            owned(base) || base in keys(info) && error(
                label, ": setup `", tl, "` writes to a value bound outside the block — SB models never mutate.")
            ix = tl.args[2:end]
            if length(ix) == 1 && ix[1] isa Integer && ix[1] >= 1
                cover!(base, ix[1]:ix[1])
            elseif length(ix) == 1 && _is_range_syntax(ix[1])
                cover!(base, _scan_setup_range(ix[1], label, "the setup slice `$tl`"; info))
            else
                error(label, ": a setup fill of `", base, "` uses a literal index (`", base,
                    "[1] ~ …`), a slice (`", base, "[1:p] ~ …`) or a nested `@plate for i in 1:p` ",
                    "filling `", base, "[i]`; got `", tl, "`.")
            end
        elseif tl isa Symbol
            owned(tl) || (tl in keys(info) && error(
                label, ": setup `", tl, "` writes to a value bound outside the block — SB models never mutate."))
            owned(tl) || push!(setup_plain, tl)
        end
        push!(setup_stmts, s)   # traced at model scope, in order, before the loop
    end
    # In an enclosing loop's emit trace inside a called submodel, an array that
    # loop promoted lives at the root under its flattened name: bind the
    # submodel's spelling to it, as `_forward_loop_core!` does for the arrays
    # this loop declares itself. (A per-cell-length array is the enclosing
    # loop's flat memory, which its accessor reaches without a binding.)
    if info isa SubModel
        root = _plate_root_info(info)
        for f in owned_arrays
            g = _plate_global_name(info, f)
            g in keys(root) && _plate_bind_local!(info, f, root[g])
        end
    end
    arrays = union(public, owned_arrays)   # every array this loop fills
    for f in arrays
        f in filled_in_body || error(
            label, ": `", f, "` is filled only in the setup — fill it in the loop too, ",
            "or declare it outside the block.")
    end
    # ── 5. Reads: bare array names error; lag reads only under `@scan` ───────
    lags = Dict{Symbol,Int}()   # max literal lag per array
    # A setup `@plate for` reads the scan's arrays it fills by the plate rules.
    read_arrays = union(arrays, prefilled)
    # `cell`: a setup `@plate for`'s index, at which its cells read the arrays
    # it fills (`cell_fills`); other arrays at a literal index or that index.
    check_reads!(e, in_ref_base::Bool, setup::Bool; cell=nothing, cell_fills=()) = begin
        if e isa Symbol
            (e in read_arrays && !in_ref_base) && error(
                label, ": `", e, "` is an array this loop fills — read it indexed (`", e, "[", idx_list, "]`",
                kind === :scan ? " or at a lag `$(e)[$(idxs[1]) - k]`" : "", ").")
        elseif e isa Expr
            if e.head === :ref && e.args[1] isa Symbol && e.args[1] in read_arrays
                ix = e.args[2:end]
                e.args[1] in cell_fills && ix != Any[cell] && error(
                    label, ": `", e, "` reads another cell of `", e.args[1], "`, which the setup `@plate for ",
                    cell, "` fills — plate cells are independent; read `", e.args[1], "[", cell, "]`.")
                if !is_cell_index(ix) && !(setup && length(ix) == 1 &&
                        (ix[1] isa Integer || (cell !== nothing && ix[1] === cell)))
                    kind === :scan || error(
                        label, ": `", e, "` reads another cell of an array this loop fills — ",
                        "plate cells are independent; use `@scan` for a recurrence.")
                    k = length(ix) == 1 ? _annotated_lag(ix[1], idxs[1]) : nothing
                    k === nothing && error(
                        label, ": `", e, "`: a scan reads its arrays at the loop index or at a lag `",
                        e.args[1], "[", idxs[1], " - k]` with `k ≥ 1`; forward and non-index reads are not a scan.")
                    k isa Integer && (lags[e.args[1]] = max(get(lags, e.args[1], 0), k))
                end
                for a in ix; check_reads!(a, false, setup; cell, cell_fills); end
            else
                for (n, a) in enumerate(e.args)
                    check_reads!(a, e.head === :ref && n == 1, setup; cell, cell_fills)
                end
            end
        end
        nothing
    end
    for s in body_raw;     check_reads!(_stmt_rhs(s), false, false); end
    for s in setup_stmts
        if _is_scan_setup_plate(s)
            cell = _setup_plate_index(s)
            for bs in _setup_plate_body(s)
                check_reads!(_stmt_rhs(bs), false, true; cell, cell_fills=s.args[2])
            end
        elseif s isa Expr && s.head === :for
            # Only _observed_scan_shadow emits plain loops in the setup.
            # The observation and its shadow read the state at their plate index.
            check_reads!(s.args[2], false, true; cell=s.args[1].args[1], cell_fills=arrays)
        else
            check_reads!(_stmt_rhs(s), false, true)
        end
    end
    # ── 6. Coverage / lag bounds (decidable literal cases; `1ntdzr8`) ────────
    if kind === :scan
        # The loop's start: a literal, or a data-int expression (`p + 1` after a
        # setup `x[1:p] ~ …`) read at its trace-time value, as the setup's bounds are.
        lo = outer_lo[1] isa Integer ? outer_lo[1] :
            something(_slice_int(forward!(canonical(outer_lo[1]); info); values=true), outer_lo[1])
        lo_spelled = outer_lo[1] isa Integer ? string(lo) : string("`", outer_lo[1], "` = ", lo)
        # An observed array the scan reads back is simulated as a whole trajectory
        # (`_observed_scan_shadow`), so it obeys a carried array's coverage: every
        # element observed exactly once, in order.
        for (y, cov) in obs_cover
            m = length(cov)
            cov == Set(1:m) || error(
                label, ": the setup must observe `", y, "[1:m]` contiguously, got steps ",
                sort!(collect(cov)), ".")
            (lo isa Integer && lo != m + 1) && error(
                label, ": the loop starts at ", lo_spelled, " but the setup observes ",
                m == 0 ? "no element of `$y`" : "`$y[1:$m]`",
                " — a scan that reads `", y, "` back observes every element exactly once, ",
                "so the setup observes `", y, "[1:", lo - 1, "]` and the loop the rest.")
            k = get(obs_lags, y, 0)
            k > m && error(
                label, ": `", y, "[", idxs[1], " - ", k, "]` reads before the setup — the setup ",
                "observes `", y, "[1:", m, "]`, so only lags up to ", m, " are covered.")
            # A provably shorter or longer scan would leave elements of a 1-D `y`
            # (or vectors of nested-vector `y`, each a step) unobserved or read past
            # its end. A group of a plate cell runs to its own length, unchecked.
            yv = info[y]
            hi = _slice_int(forward!(canonical(outer_dims[1]); info); values=true)
            n, unit = !hasvalue(yv) || !isempty(get(obs_cells, y, Any[])) ? (nothing, "") :
                center_type(yv) <: RaggedVector ? (length(getvalue(yv).ends), "vectors") :
                center_type(yv) <: NestedRaggedVector || stan_ndim(yv) != 1 ? (nothing, "") :
                (length(getvalue(yv)), "elements")
            if hi !== nothing && n !== nothing && hi != n
                error(label, ": the scan runs to `", outer_dims[1], "` = ", hi, " but `", y,
                    "` has ", n, " ", unit, " — a scan that reads `", y,
                    "` back observes every ", unit == "vectors" ? "vector" : "element", " of it.")
            end
        end
        for f in arrays
            cov = get(setup_cover, f, Set{Int}())
            m = length(cov)
            cov == Set(1:m) || error(
                label, ": the setup for `", f, "` must fill `1:m` contiguously, got indices ",
                sort!(collect(cov)), ".")
            (lo isa Integer && lo != m + 1) && error(
                label, ": the loop starts at ", lo_spelled, " but the setup fills `", f, "[1:", m,
                "]` — every element exactly once means the loop must start at ", m + 1, ".")
            k = get(lags, f, 0)
            k > m && error(
                label, ": `", f, "[", idxs[1], " - ", k, "]` reads before the setup — the setup fills `",
                f, "[1:", m, "]`, so only lags up to ", m, " are covered.")
        end
    end
    # ── 7. Desugar current-index accesses of the loop's own arrays ───────────
    cell_access(e) = e isa Expr && e.head === :ref && e.args[1] isa Symbol &&
        e.args[1] in public && is_cell_index(e.args[2:end])
    # An enclosing loop's array stays indexed. If its cells here are vectors, `r[j]` is the column `r[:, j]`.
    owned_column(e) = e.head === :ref && e.args[1] in owned_arrays && e.args[2:end] == idxs &&
        _plate_stores_columns(e.args[1], length(idxs); info)
    desugar(e; target=false) = begin
        e isa Expr || return e
        cell_access(e) && return e.args[1]
        owned_column(e) && return Expr(:ref, e.args[1], _plate_column_index(idxs)...)
        # A read that indexes into the current cell (`p[g][:, 1]`, a column of a
        # matrix cell) becomes the call `getindex(p, :, 1)`, which canonicalizes
        # exactly as `p[:, 1]` does. As a ref it reached the probe's `lagfree`
        # (step 8), which takes every ref on a loop array for a lag or literal
        # read of that array and strips it, so the new cell was typed as `p`'s
        # whole matrix (todo 1epfgwv). An assignment target keeps its ref.
        (!target && e.head === :ref && cell_access(e.args[1])) && return Expr(
            :call, :getindex, e.args[1].args[1], Any[desugar(a) for a in e.args[2:end]]...)
        e.head === :(=) && return Expr(:(=), desugar(e.args[1]; target=true),
            Any[desugar(a; target) for a in e.args[2:end]]...)
        _is_tilde_stmt(e) && return Expr(
            :call, :~, desugar(e.args[2]; target=true), desugar(e.args[3]; target))
        Expr(e.head, Any[desugar(a; target) for a in e.args]...)
    end
    body_stmts = Any[desugar(s) for s in body_raw]
    # A RAGGED data observation indexed by the plate variable (`yr[i] ~ …`, `yr`
    # nested-vector data) observes group `i` through the same compiler-owned slice
    # the container clause (`for yi in yr`) and the do-form use
    # (`_plate_input_accessor`). Through `getindex_RaggedVector` the twin pass did
    # not recognise the LHS, so the cell got its density but no `yr_gen` /
    # `yr_likelihood`. Only the observation LHS is rewritten, and only for a
    # one-axis plate indexed by the loop variable itself — the shape the ragged
    # twins support. An observation inside a `laplace_marginal` do block of the
    # body (`_laplace_map_body`, laplace.jl) is one of the cell's observations too.
    if kind === :plate && length(idxs) == 1
        ragged_obs(lhs) = lhs isa Expr && lhs.head === :ref && length(lhs.args) == 2 &&
            lhs.args[1] isa Symbol && lhs.args[2] === idxs[1] && is_data(lhs.args[1]) &&
            _plate_is_ragged_iterable(_plate_iterable_type(lhs.args[1], info))
        ragged_rw(s) =
            (_is_tilde_stmt(s) && ragged_obs(s.args[2])) ?
                Expr(:call, :~, _plate_input_accessor(s.args[2].args[1], idxs, info), s.args[3]) :
                _laplace_map_body(ragged_rw, s)
        body_stmts = Any[ragged_rw(s) for s in body_stmts]
    end
    # A STABLE namespace for the loop's hoisted locals / invariants, named after
    # the loop variables (`loop_i`, `loop_d` for `for d in doses`): the same in
    # the enclosing loop's probe pass and in its emit pass, and unchanged when a
    # statement of the body is added, removed or reordered.
    ns = Symbol(:loop_, join(isempty(params) ? idxs : params, "_"))
    # Each local's hygienic carrier: `ns_f`, or a numbered one when that is bound
    # (`_plate_fresh_name!`). Nested emit pass: a local the enclosing loop
    # already promoted (from our probe-pass declaration) is not re-declared; its
    # bare references become explicit inner-indexed accesses of that name, which
    # compose with the enclosing accessor.
    hygiene = Dict{Symbol,Symbol}()
    owned_locals = Dict{Symbol,Any}()
    if !isempty(locals)
        lo_off(lo) = lo isa Integer ? lo - 1 : :($lo - 1)
        inner_ix = Any[lo == 1 ? idx : :($idx - $(lo_off(lo))) for (idx, lo) in zip(idxs, outer_lo)]
        for f in unique(locals)
            call = any(s -> _stmt_lhs(s) === f && calls_submodel(s), body_raw)
            hygienic = hygiene[f] =
                _plate_fresh_name!(Symbol(ns, :_, f), Iterators.flatten((values(hygiene), arrays)); info)
            call && push!(_trace_field(info, :loop_calls, Set{Symbol}()), _plate_global_name(info, hygienic))
            # One that the probe lifted out of this loop has no inner axis: it is lifted again.
            _plate_lifted_by_probe(hygienic; info) && continue
            # A submodel binds names of its own beside `f`, or only those if it has no `return`. The loop
            # keeps `f ~ sub(…)` as it is written and finds the cells of all these in the enclosing
            # loop's storage.
            if call
                push!(submodel_roots, hygienic)
                continue
            end
            owned(hygienic) || continue
            any(s -> (l = _stmt_lhs(s); l isa Expr && l.head === :(::) && l.args[1] === f), body_raw) &&
                error(label, ": a typed local (`", f, "::…`) inside a nested annotated loop is not supported yet.")
            # `f ~ vcat(…)` declares `f::vector[n]` (`_forward_vcat!`), a typed local too.
            any(s -> _stmt_lhs(s) === f && _is_raw_vcat_prior(s), body_raw) &&
                error(label, ": `", f, " ~ vcat(…)` inside a nested annotated loop is not supported ",
                    "yet; like a typed local, it declares `", f, "::vector[n]`.")
            owned_locals[f] = Expr(:ref, hygienic, _plate_nested_index(hygienic, inner_ix; info)...)
            # Inside a called submodel, bind its spelling of the promoted storage
            # (as for owned arrays, below).
            if info isa SubModel
                g = _plate_global_name(info, hygienic)
                root = _plate_root_info(info)
                g in keys(root) && _plate_bind_local!(info, hygienic, root[g])
            end
        end
        isempty(owned_locals) || (body_stmts = Any[_subst_syms(s, owned_locals) for s in body_stmts])
    end
    # Nested control flow inside the body is still model-body control flow (§R3).
    # Check each statement's RHS (and a bare statement whole): the loop licenses
    # its own indexed LHS forms, which the model-body pass would reject.
    for s in body_stmts
        _reject_model_control_flow(canonical(_stmt_rhs(s)))
    end
    # ── 8. Probe transform: what the discovery trace can type ────────────────
    # Lag / literal-index reads of a loop array → the bare element name; a
    # repeated fill of one array (setup `x[1] ~ …` then the loop's `x ~ …`) →
    # a throwaway LHS, so the probe never re-samples a bound name. A `@scan`
    # nested in another `@scan` is traced inside the outer one's discovery
    # probe, where the outer's throwaway names are bound already: skip them.
    # A read of a carried array whose fills join to a higher qualifier than its
    # setup binding's reads at that join (`floors`, `_forward_loop_core!`); one
    # an enclosing loop owns keeps its indexed read, which composes with that
    # loop's accessor. Each throwaway name of a repeated `=` fill is recorded in
    # `aliases` against its array.
    probe_transform = (setup, body, floors, aliases) -> begin
        bound = Set{Symbol}()
        # A setup `@plate for`'s fills of the scan's declared arrays (`prefilled`)
        # take throwaway names, which its later reads of the cell then read.
        seeds = Dict{Symbol,Symbol}()
        n = Ref(0)
        junk() = begin
            name = Symbol(:__loopprobe_, n[] += 1)
            name in keys(info) ? junk() : name
        end
        lagfree(e) = begin
            e isa Expr || return e
            (e.head === :ref && e.args[1] isa Symbol && haskey(seeds, e.args[1])) && return seeds[e.args[1]]
            if e.head === :ref && e.args[1] isa Symbol && e.args[1] in public
                a = e.args[1]
                return haskey(floors, a) ? Expr(:scan_lag_read, a, floors[a]) : a
            end
            read = Expr(e.head, Any[lagfree(a) for a in e.args]...)
            (e.head === :ref && e.args[1] isa Symbol && haskey(floors, e.args[1])) ?
                Expr(:scan_lag_read, read, floors[e.args[1]]) : read
        end
        # A setup `@plate for i in a:b` types its fills as its first cell does:
        # its body with `i` read as `a`, its own locals under throwaway names.
        expand(s) = _is_scan_setup_plate(s) ? begin
            cell = _setup_plate_body(s)
            subst = Dict{Symbol,Any}(_setup_plate_index(s) => s.args[1].args[1].args[2].args[2])
            for bs in cell
                l = _untyped_lhs(_stmt_lhs(bs))
                l isa Symbol && (subst[l] = junk())
            end
            Any[_subst_syms(bs, subst) for bs in cell]
        end : Any[s]
        out = Any[]
        for s in Iterators.flatten((Iterators.flatten(expand.(setup)), body))
            lhs = _stmt_lhs(s)
            if lhs === nothing
                push!(out, lagfree(s)); continue
            end
            tl = _untyped_lhs(lhs)
            base = _ref_base(tl)
            name = base === nothing ? tl : base
            is_tilde = s.head === :call
            rhs = lagfree(_stmt_rhs(s))
            newlhs = lhs
            if base !== nothing && base in prefilled
                seeds[base] = junk()
                push!(out, is_tilde ? Expr(:call, :~, seeds[base], rhs) : Expr(:(=), seeds[base], rhs))
                continue
            end
            # A setup slice (`x[a:b] ~ multi_normal(…)`) that binds the array
            # first: the throwaway takes the slice's draw, the array a step of it
            # (`_scan_slice_step`).
            if name isa Symbol && name in public && !(name in bound) && base !== nothing &&
                    length(tl.args) == 2 && _is_range_syntax(tl.args[2])
                slice = junk()
                push!(out, is_tilde ? Expr(:call, :~, slice, rhs) : Expr(:(=), slice, rhs))
                push!(out, Expr(:(=), name, Expr(:scan_slice_step, slice, tl.args[2].args[2], tl.args[2].args[3])))
                push!(bound, name)
                continue
            end
            if name isa Symbol && name in public
                newlhs = name in bound ? junk() : name
                # Only a deterministic fill joins into the array's qualifier: the
                # probe samples a repeated `x ~ …` (an observed series' step) as
                # a parameter under its throwaway name.
                name in bound && !is_tilde && (aliases[newlhs] = name)
                push!(bound, name)
                (lhs isa Expr && lhs.head === :(::)) && (newlhs = Expr(:(::), newlhs, lhs.args[2]))
            end
            push!(out, is_tilde ? Expr(:call, :~, newlhs, rhs) : Expr(:(=), newlhs, rhs))
        end
        out
    end
    # In an enclosing loop's emit trace this scan's arrays are that loop's cells
    # (`owned`), already qualified by the join over their fills that its
    # discovery traced: their reads take it (`floors`, `_forward_loop_core!`).
    owned_floors = Dict{Symbol,@NamedTuple{qual::Symbol, cv::Bool}}()
    if kind === :scan
        for f in owned_arrays
            T = _plate_context_entry(f; info).cell_type
            owned_floors[f] = (qual=qual(T), cv=cv(T))
        end
    end
    roots = Set{Symbol}(_plate_global_name(info, f) for f in submodel_roots)
    nested = _plate_nested_cells(roots; info)
    foreach(f -> _reject_storage_two_loops_out(label, f, f; info), owned_arrays)
    foreach(f -> _reject_storage_two_loops_out(label, hygiene[f], f; info), keys(owned_locals))
    foreach(nested) do f
        _reject_storage_two_loops_out(label, f, f; info=_plate_root_info(info))
        # It is this loop's own, as its locals are: a later loop's local may not take it.
        entry = _plate_context_entry(f; info=_plate_root_info(info))
        push!(entry.owner.claimed, entry.global_name)
    end
    emitted = _forward_loop_core!(;
        kind, rv=nothing, rv_ct=nothing, id, idxs, outer_dims, outer_lo,
        params, iterables, input_subst, body_stmts, ret_expr=nothing,
        setup_stmts, public, probe_transform, probe_exclude=setup_plain, nested, submodel_roots=roots,
        scan_arrays=(kind === :scan ? public : Set{Symbol}()), scan_floors=owned_floors, info,
        ns, hygiene, shadow, label, column_cells,
        # A local an enclosing loop promoted is that loop's storage, not scratch.
        # A `laplace_marginal` do block's `=` bindings replay in the cell as
        # locals of it too, so the integrated latent keeps the sampled
        # spelling's outputs.
        scratch=union(Set{Symbol}(f for f in scratch_locals if !haskey(owned_locals, f)),
            (_laplace_block_locals(s) for s in body_raw)...),
    )
    # The observations of a carried data array get a per-element `_likelihood`
    # instead of the per-cell one-step-ahead draw (`_indexed_obs_twin_target`).
    for (y, g) in obs_twins
        # A partly missing series' observations are of its `<y>_obs` values,
        # marked when the scan was rewritten (`_missing_scan_rewrite`).
        _missing_series(info[y]) === nothing || continue
        # Steps that are vectors (`_observed_scan_shadow`): three-level data, or
        # nested-vector data observed whole per step (no cell).
        yv = info[y]
        vsteps = center_type(yv) <: NestedRaggedVector ||
            (center_type(yv) <: RaggedVector && isempty(get(obs_cells, y, Any[])))
        info[y] = vsteps ?
            remake(yv; scan_observed=_gen_twin_name(_observed_root_name(y; info)), scan_vector_steps=true) :
            remake(yv; scan_observed=_gen_twin_name(_observed_root_name(y; info)))
    end
    emitted
end

forward!(x::CanonicalExprV{:plate_loop}; info) = _forward_annotated_loop!(:plate, x.args[1]; info)
forward!(x::CanonicalExprV{:scan_block}; info) = _forward_annotated_loop!(:scan, x.args[1]; info)
# A scan's setup `@plate for` writes the scan's declared arrays at its cell
# index. A carried array records each statement's support coordinate by
# coordinate (`_record_slice_support!`), the recurrence's as the scan's loop
# (`scan_loop`); while the setup plate is traced, its fills are its own loop's.
forward!(x::CanonicalExprV{:scan_setup_plate}; info) = begin
    forx, fills = x.args
    head = forx.args[1]
    loop = (; idx=_plate_global_name(info, head.args[1]),
        lo=forward!(canonical(head.args[2].args[2]); info),
        hi=forward!(canonical(head.args[2].args[3]); info))
    scan_loops = Dict{Symbol,Any}(f => _scan_loop(info[f]) for f in fills)
    for f in fills
        scan_loops[f] === nothing || (info[f] = remake(info[f]; scan_loop=loop))
    end
    try
        _forward_annotated_loop!(:plate, forx; info, prefilled=Set{Symbol}(fills))
    finally
        for f in fills
            scan_loops[f] === nothing || (info[f] = remake(info[f]; scan_loop=scan_loops[f]))
        end
    end
end
# The discovery probe's step of a scan's setup slice `x[a:b] ~ d` (bound as
# `slice ~ d`): a draw whose leading axis has the slice's length is the slice
# itself, one step per entry (`x[1:p] ~ multi_normal(mu, Sigma)` for scalar
# steps); any other draw is one step, vectorized over the slice
# (`x[1:p] ~ normal(0, 1)`, or `multi_normal(mu, Sigma)` with `vector[K]` steps).
forward!(x::CanonicalExprV{:scan_slice_step}; info) = begin
    draw = forward!(x.args[1]; info)
    len(e) = _slice_int(e isa Integer ? e : forward!(canonical(e); info); values=true)
    lo, hi = len(x.args[2]), len(x.args[3])
    n = lo === nothing || hi === nothing ? nothing : hi - lo + 1
    lead = stan_ndim(draw) == 0 ? nothing : _slice_int(stan_size(type(draw))[1]; values=true)
    (n !== nothing && lead == n) || return draw
    forward!(canonical(Expr(:ref, x.args[1], 1)); info)
end

# An accessor that indexes the cell's own storage directly (`f[:, s - 1]`).
_is_storage_ref(a, name::Symbol) = a isa Expr && a.head === :ref && a.args[1] === name
# Whether `gname` is the carried array of a `@scan` whose context encloses this
# trace: the innermost loop's own, or, in a `@scan` nested in another `@scan`,
# an enclosing one's (`z[s-1]` read in the inner recurrence). The innermost
# context that knows the name decides: a cell an enclosing loop promoted
# composes with its accessor instead.
_scan_carried_in_context(gname::Symbol; info) = begin
    ctx = _plate_context(info)
    while ctx !== nothing
        haskey(ctx, :scan_arrays) && gname in ctx.scan_arrays && return true
        haskey(ctx.cell_types, gname) && return false
        ctx = get(ctx, :parent, nothing)
    end
    false
end

# A lag read `x[i-k]` inside a `@scan` body. `_plate_promoted_reference` fires
# on the BARE symbol only, so without this hook `x` would resolve to the current
# cell `x[i]` and the lag would index THAT. Resolve the base against the outer
# declaration at the root (context disabled, exactly as the promoted accessor
# does) and index it with the forwarded lag; everything else takes the generic
# call path unchanged. The syntactic lag/window contract was already checked by
# the pre-pass; current-index accesses never arrive here (desugared to bare).
forward!(x::CanonicalExprV{:getindex}; info) =
    _read_cell(_scan_floor_read(x.args[1], _forward_getindex(x; info); info), _carried_entry(x.args[1]; info); info)
_carried_entry(base; info) = base isa Symbol && info isa Union{StanModel,SubModel} &&
    _scan_carried_in_context(_plate_global_name(info, base); info) ? _plate_context_entry(base; info) : nothing

# The qualifier (and cv taint) a carried array's fills join to, or `nothing`:
# the innermost context that knows `gname` decides, as `_scan_carried_in_context`
# (a scan's floors name its own arrays and those an enclosing loop owns).
_scan_carried_floor(gname::Symbol; info) = begin
    ctx = _plate_context(info)
    while ctx !== nothing
        floors = get(ctx, :scan_floors, nothing)
        floors === nothing || haskey(floors, gname) && return floors[gname]
        haskey(ctx, :scan_arrays) && gname in ctx.scan_arrays && return nothing
        haskey(ctx.cell_types, gname) && return nothing
        ctx = get(ctx, :parent, nothing)
    end
    nothing
end
# A read of a carried array inside its recurrence: the declaration's qualifier
# so far is that of the fills traced before it (the seed's, at a lag read), but
# the array is declared, and filled, at the join over all of them.
_scan_floor_read(base, e; info) = begin
    (base isa Symbol && e isa StanExpr && info isa Union{StanModel,SubModel} &&
        _plate_context(info) !== nothing) || return e
    floor = _scan_carried_floor(_plate_global_name(info, base); info)
    floor === nothing ? e : _raise_to_floor(e, floor)
end
_raise_to_floor(e::StanExpr, floor) =
    remake(e; qual=_promote_qual(qual(e), floor.qual), cv=cv(e) || floor.cv)
# The discovery probe's spelling of such a read (`probe_transform`).
forward!(x::CanonicalExprV{:scan_lag_read}; info) = _raise_to_floor(forward!(x.args[1]; info), x.args[2])

# `_plate_discover` on the probe's spelling of the body (`probe_transform`),
# again while a `@scan`'s floors rise (`_scan_raise_floors!`).
_plate_discover_scan(body_stmts, ret_expr, setup_stmts, params, iterables, idxs,
        probe_transform, carried, floors, child_enclosing; info, hide_owner, nested) = begin
    aliases = Dict{Symbol,Symbol}()
    discover() = _with_trace_state(info, :plate_enclosing, child_enclosing) do
        probe_body = probe_transform === nothing ? body_stmts :
            probe_transform(setup_stmts, body_stmts, floors, empty!(aliases))
        _plate_discover(probe_body, ret_expr, params, iterables, idxs; info, hide_owner, nested)
    end
    discovered = discover()
    while _scan_raise_floors!(floors, discovered, aliases, carried; info)
        # Keep the declarations of the last probe's nested plates only.
        child_enclosing === nothing || empty!(child_enclosing.recipes)
        discovered = discover()
    end
    discovered
end
# Raise `floors[a]` for each carried array `a` whose fills, the setup binding and
# each throwaway repeated fill (`aliases`), join above what its reads saw.
# Whether any rose: the probe then runs again.
_scan_raise_floors!(floors, discovered, aliases, carried; info) = begin
    fresh = Dict{Symbol,Any}(discovered.fresh)
    raised = false
    for a in carried
        setup = get(fresh, _plate_global_name(info, a), nothing)
        setup === nothing && continue
        fills = Any[setup]
        for (j, b) in aliases
            b === a && haskey(fresh, _plate_global_name(info, j)) && push!(fills, fresh[_plate_global_name(info, j)])
        end
        floor = get(floors, a, (qual=:undefined, cv=false))
        seen = (qual=_promote_qual(qual(setup), floor.qual), cv=cv(setup) || floor.cv)
        joined = (qual=foldl((q, T) -> _promote_qual(q, qual(T)), fills; init=seen.qual),
            cv=seen.cv || any(cv, fills))
        joined == seen && continue
        floors[a] = joined
        raised = true
    end
    raised
end

# A pack `args...` is no variable in Stan code but one for each argument, `args1`, `args2`, …, so the
# index has to tell which one. An `@inline` body has the arguments themselves in its place.
_argument_pack(base; info) = nothing
_argument_pack(base::Union{Tuple,AbstractVector}; info) = base
_argument_pack(base::Symbol; info) = base in keys(info) && info[base] isa Union{Tuple,AbstractVector} ? info[base] : nothing
_pack_entry(base, pack, index; info) = begin
    name, n = base isa Symbol ? string("`", base, "...`") : "`args...`", length(pack)
    i = length(index) == 1 ? _written_index(only(index), n) : nothing
    i === nothing && error("An index into the arguments ", name, " has to be a number that is written out, such as `",
        base isa Symbol ? base : "args", "[1]`: Stan code has a variable for each argument and none for all of them. Give the arguments names of their own, or pass an array.")
    1 <= i <= n || error("The arguments ", name, " have no entry ", i, ": the call gives ", n, " of them.")
    forward!(pack[i]; info)
end
# The number that an index into `n` entries is, as far as it is written out: `2`, `end` or `end - 1`.
_written_index(i, n) = i === :end ? n : i === :begin ? 1 : nothing
_written_index(i::Integer, n) = i
_written_index(i::StanExpr, n) = _written_index(expr(i), n)
_written_index(i::CanonicalExpr, n) = begin
    f = findfirst(f -> head(i) === f || head(i) === nameof(f), (+, -))
    args = map(a -> _written_index(a, n), i.args)
    f === nothing || isempty(args) || any(isnothing, args) ? nothing : (+, -)[f](args...)
end
_forward_getindex(x::CanonicalExprV{:getindex}; info) = begin
    base = x.args[1]
    pack = _argument_pack(base; info)
    pack === nothing || return _pack_entry(base, pack, x.args[2:end]; info)
    # Only a model/submodel scope carries a promotion context; a registered UDF's
    # return-type inference traces with a function-local `OrderedDict` and must
    # never consult ambient plate state (cf. `_plate_context_entry`).
    if base isa Symbol && info isa Union{StanModel,SubModel} && _plate_context(info) !== nothing
        gname = _plate_global_name(info, base)
        if length(x.args) == 2 && _scan_carried_in_context(gname; info)
            # The declaration lives at the root under its flattened name (a
            # submodel's `h` is `<lhs>_h` there).
            base_decl = _with_trace_state(info, :plate_context, nothing) do
                forward!(gname; info=_plate_root_info(info))
            end
            lag = forward!(x.args[2]; info)
            return invoke(forward!, Tuple{CanonicalExpr}, CanonicalExpr(:getindex, base_decl, lag); info)
        end
        # Nested loops: an index on an array the ENCLOSING loop promoted composes
        # with that loop's accessor — the outer `h[:, j]` (a `vector[T]` cell of a
        # subject plate) indexed by the inner `t` is `h[t, j]`, one Stan variable
        # with both indices (a slice-then-index `h[:, j][t]` would not be
        # assignable). The composed reference is forwarded at the root with the
        # contexts disabled, exactly like a promoted accessor.
        entry = _plate_context_entry(base; info)
        # A cell of varying length (`h::vector[T[j]]` from a scan running to
        # `T[j]`) is stored as the enclosing loop's flat memory; element `ix` of
        # cell `j` is `mem[ragged_start(ends, j) + ix - 1]`, again one assignable
        # Stan variable.
        # A scan setup slice shifts both endpoints into this same memory. A
        # step of an `array[T] vector[K[j]]` cell (a nested `@scan`'s vector
        # steps) is likewise the span of its vector in the flat memory.
        if length(x.args) == 2 && _ragged_cell_element(entry, 1) !== nothing
            inner = forward!(x.args[2]; info)
            if _ragged_cell_index(entry, inner)
                return _with_trace_state(info, :plate_context, nothing) do
                    forward!(_ragged_cell_reference(entry, inner); info=_plate_root_info(info))
                end
            end
        end
        # The accessor of a cell an enclosing `@scan` promoted as a per-step local
        # is the shifted cell index (`h[:, s - 1]` for a recurrence from `2`),
        # which composes the same way (`h[t, s - 1]`).
        raw = entry === nothing ? nothing :
            entry.accessor === nothing ? _plate_cell_index(entry.global_name, entry.cell_type, entry.idxs) :
            _is_storage_ref(entry.accessor, entry.global_name) ? entry.accessor : nothing
        if raw !== nothing
            slots = findall(a -> a === Symbol(":"), raw.args[2:end])
            if !isempty(slots)
                length(slots) == length(x.args) - 1 || error(
                    "`", base, "[…]`: indexes a `", sigtype(entry.cell_type), "` cell of an enclosing ",
                    "loop with ", length(x.args) - 1, " index(es), but the cell has ", length(slots),
                    " free axis(es).")
                inner = forward!(x.args[2:end]; info)
                composed = Any[a isa Expr ? canonical(a) : a for a in raw.args[2:end]]
                for (s, ix) in zip(slots, inner); composed[s] = ix; end
                return _with_trace_state(info, :plate_context, nothing) do
                    invoke(forward!, Tuple{CanonicalExpr},
                        CanonicalExpr(:getindex, entry.global_name, composed...); info=_plate_root_info(info))
                end
            end
        end
    end
    invoke(forward!, Tuple{CanonicalExpr}, x; info)
end

forward!(x::SamplingExpr; info) = begin
    lhs, rhs = forward!(x.args; info)
    forward!(remake(x, lhs, rhs::StanExpr); info)
end
forward!(x::SamplingExpr{<:Any,<:StanExpr}; info) = begin
    lhs, rhs = x.args 
    @assert stan.qual(lhs) == :data
    validate_sampling_rhs(lhs, rhs; info)
    remake(x, lhs, rhs)
end
forward!(x::ReturnExpr; info) = _forward_return!(x, info)
_forward_return!(x::ReturnExpr, info::SubModel) =
    forward!(CanonicalExpr(:(=), name(info), forward!(x.args[1]; info)); info=parent(info))
_forward_return!(x::ReturnExpr, info::StanModel) =
    forward!(CanonicalExpr(:(=), :MODEL_RV, forward!(x.args[1]; info)); info)
_forward_return!(x::ReturnExpr, info) = let rv = _with_trace_state(() -> forward!(x.args[1]; info), info, :returned_call, x.args[1])
    _check_call_resolves(rv)
    fname = get(info, :__integer_result__, nothing)
    fname === nothing || _check_integer(rv, "The result of `$fname`", "an `::int` result")
    # The result has only what an earlier `return` gives as well.
    info[RV_NAME] = RV_NAME in keys(info) ? StanExpr(expr(rv), _common_type(type(rv), type(info[RV_NAME]))) : rv
    remake(x, rv)
end
forward!(x::DocumentExpr; info) = remake(x, forward!(x.args; info)...)
# A node that traces to itself over its traced arguments.
forward!(x::Union{TupleExpr,NamedTupleExpr,BracesExpr,VectExpr}; info) =
    _trace_stan_expr(remake(x, _forward_in_order(x; info)...), info)
# Both operands of `&&` and `||` are conditions, and the first one of `a ? b : c`.
forward!(x::Union{TernaryExpr,LogicalAndExpr,LogicalOrExpr}; info) = begin
    args = _forward_in_order(x; info)
    conditions = x isa TernaryExpr ? 1 : length(args)
    _trace_stan_expr(remake(x, (i <= conditions ? _as_condition(a; info) : a for (i, a) in enumerate(args))...), info)
end
forward!(x::Union{BreakExpr,ContinueExpr}; info) = (_note_exit!(x; info); _trace_stan_expr(x, info))
forward!(x::KwExpr; info) = _trace_stan_expr(remake(x, x.args[1], forward!(x.args[2]; info)), info)
# Dotted CALLS (`f.(args...)`) share the `:.,` head with property access
# (`obj.field`): `Expr(:., f, Expr(:tuple, args...))` vs `Expr(:., obj,
# QuoteNode(field))`. A tuple-headed second arg is the broadcast-call shape —
# lower it elementwise instead of hitting the property-access assertion below
# (snag `dotted-function-1e6f1764`).
_is_broadcast_call(x::GetPropertyExpr) = x.args[2] isa TupleExpr
_broadcast_call_iterated(a) = a isa StanExpr && (stan_ndim(type(a)) >= 1 || _holds_groups(a))
_forward_broadcast_call!(x::GetPropertyExpr; info) = begin
    f, call_args = x.args[1], x.args[2].args
    if f === _held_or_own
        held, own, args... = call_args
        return forward!(CanonicalExpr(:., _decided_callee(held, own; info), CanonicalExpr(:tuple, args...)); info)
    end
    # Forward each arg once (splat-expanding, exactly like `:call` arg
    # handling) and reuse the forwarded values below — re-tracing the raw
    # args in the rebuilt call would double-trace side-effecting args.
    f, fwd = _forward_called(() -> collect(Any, _forward_in_order(x.args[2]; info)), _dotted_callee(f; info); info)
    any(_is_plain_tuple, fwd) && return _forward_tuple_broadcast!(f, fwd; info)
    # All-scalar broadcast is exactly the undotted call — re-trace as one, so
    # inline UDFs, module shadowing, and every other call-lane rule applies.
    any(_broadcast_call_iterated, fwd) ||
        return forward!(CanonicalExpr(f, fwd...); info)
    groups = any(_holds_groups, fwd)
    groups || _reject_broadcast_call_density(f)
    # One's own function is called with the entries, and Stan's where it doesn't take one.
    own = _called_own(f)
    own === nothing || _takes_entries(own, fwd; info) || (own = nothing; f = f.name)
    groups && return _forward_group_broadcast!(f, fwd; info)
    # Arguments of different native container kinds expand to their common
    # matrix shape first, as Julia broadcasts them (`fmax.(M, v)`).
    shape = _container_broadcast_shape(fwd)
    isnothing(shape) || (fwd = Any[_expand_broadcast_operand(a, shape; info) for a in fwd])
    kind = _broadcast_call_container(f, fwd)
    # A Stan builtin that applies elementwise over this container (`exp`,
    # `log1p`, `inv_logit`, `fmax`, … — builtin.jl `_ELEMENTWISE_*`) IS the
    # undotted Stan call: emit Stan's own vectorized function, which keeps the
    # container's shape. In Julia the undotted `exp(M)` is the matrix
    # exponential, so the dotted spelling is the only one both backends read as
    # elementwise (snag `dotted-call-over-fc81a4d9`).
    own === nothing && _broadcast_call_is_native(f, fwd; info) &&
        return forward!(CanonicalExpr(f, fwd...); info)
    # Any other `f` (a user `@deffun`, a closure, a builtin without a container
    # overload): the generalised `jbroadcasted` element loop — the same
    # construct scalar-array operator lowering uses — applies `f` per element
    # and infers the output container from its return type.
    _lower_broadcast_call(Val(kind), f, fwd; info)
end
# --- Dotted calls over a container of containers ---
# A ragged value, `EachCol(X)`, `EachRow(X)` or an array of vectors or matrices holds groups, and
# Julia calls `f` once with each: `f.(rv)` is `[f(g) for g in rv]`, and `f.(rv, x, s)` takes group
# `i`, entry `i` of `x` and `s` whole. A tagged container has no dimensions of its own in Stan
# (`stan_ndim` 0), and it counted as a scalar here: `sum.(rv)` became `sum(rv)`, which adds the
# groups to each other (snag `dotted-sum-of-a-1ac0b7bd`).
_holds_groups(a) = false
_holds_groups(a::StanExpr) = _holds_groups(type(a))
_holds_groups(t::StanType) =
    center_type(t) <: _PairedContainer && stan_ndim(t) == 0 || l_ndim(t) == 1 && _is_array_of_containers(t)
# How many calls the argument `a` of a dotted call makes, read from its type: that is data, also
# where `a` is computed from parameters.
_broadcast_count(a) = _broadcast_count(type(a))
_broadcast_count(t::StanType) = center_type(t) <: _PairedContainer ? first(only(_plate_iterable_sizes(t))) : stan_size(t, 1)
_forward_group_broadcast!(f, fwd; info) = begin
    f = forward!(f; info)
    for a in fwd
        _broadcast_call_iterated(a) && !_holds_groups(a) && _broadcast_call_kind(type(a)) !== :flat && error(
            "SLIC: a dotted call goes through the ", _groups_label(fwd), ", and its argument `", sigtype(type(a)),
            "` has no single entry for each of them. Give it a `vector`, ",
            "a one-dimensional array, `EachCol(M)` or `EachRow(M)`.")
    end
    result = _group_call_type(f, fwd, _trace_context(info))
    # One number for each group: the element loop. A density can't be called in a loop's function.
    stan_ndim(result) == 0 && center_type(result) <: types.complex && !_is_density_callee(f) &&
        return forward!(CanonicalExpr(builtin.jbroadcasted, f, fwd...); info)
    center_type(result) === types.anything && error(
        "SLIC: a dotted call goes through the ", _groups_label(fwd), ", and `", short_expr(CanonicalExpr(f, (_broadcast_call_iterated(a) ? _jb_elem(a, _trace_context(info)) : a for a in fwd)...)),
        "` has no definition.")
    # The group lengths of a value in a tuple are the data that the tuple was made from.
    fwd = Any[a isa StanExpr2{<:_PairedContainer} ? _open_container(a; info) : a for a in fwd]
    # Stan needs data for the size of what the calls return, and the lengths of such a value aren't.
    _is_model_decl_scope(info) && any(a -> _is_ragged_result(a) && qual(a) !== :data, fwd) && error(
        "SLIC: a dotted call returns a vector for each of the ", _groups_label(fwd), ", which a function computes ",
        "from a parameter or a draw, so Stan can't size the result in a model. Make the dotted call in a ",
        "`@deffun` function that returns what the model needs of it.")
    _get_inline_pending(info) === nothing || (fwd = Any[_is_computed_argument(a) ? _hold_source(a; info) : a for a in fwd])
    n = _common_count(Any[_broadcast_count(a) for a in fwd if _broadcast_call_iterated(a)]; info)
    i = _fresh_value_index(info)
    call = CanonicalExpr(f, (_broadcast_call_iterated(a) ? CanonicalExpr(getindex, a, i) : a for a in fwd)...)
    forward!(CanonicalExpr(:comprehension, CanonicalExpr(:generator, call,
        CanonicalExpr(:(=), i, CanonicalExpr(Colon(), 1, n)))); info)
end
# The one count that all of them are, which Stan checks where their types don't tell.
_common_count(counts; info) = foldl(counts) do n, m
    _template_key(n) == _template_key(m) ? n : _trace_stan_call(builtin.dotted_call_count, n, m; info)
end
_is_ragged_result(a) = false
_is_ragged_result(a::StanExpr) = center_type(a) <: _RaggedContainer && expr(a) isa CanonicalExpr && !_is_construction(a)
_groups_label(fwd) = begin
    t = type(fwd[findfirst(_holds_groups, fwd)])
    string("groups of `", center_type(t) <: _PairedContainer ? nameof(center_type(t)) : sigtype(t), "`")
end
# The type of the call for one group. The trace of an `@inline` function or a closure can make
# statements, which stay in a scope of its own.
_group_call_type(f, fwd, context) = begin
    scope = _attach_trace_context!(OrderedDict{Symbol,Any}(), context)
    _with_trace_state(scope, :inline_pending, Any[]) do
        type(forward!(CanonicalExpr(f, (_broadcast_call_iterated(a) ? _jb_elem(a, context) : a for a in fwd)...); info=scope))
    end
end
# Julia computes an argument once, before the calls. The loop would compute it for every group.
_is_computed_argument(a) = false
_is_computed_argument(a::StanExpr) = expr(a) isa CanonicalExpr && !always_inline(a) &&
    !_is_plain_entry(a) && !is_simple_size(a) && !(center_type(a) <: _PairedContainer)
# An entry of a variable is read where it stands. One of a call's result (`draw_rng(s)[1]`) is not.
_is_plain_entry(a) = head(expr(a)) === getindex && !_draws_random(a) && _is_variable_read(expr(a).args[1])
_is_variable_read(a) = false
_is_variable_read(a::StanExpr) = _is_variable_read(expr(a))
_is_variable_read(::Symbol) = true
_is_variable_read(x::CanonicalExpr) = head(x) in (getindex, getfield) && _is_variable_read(x.args[1])
# --- Dotted calls over a tuple ---
# Julia goes through the entries of a tuple too: `f.((a, b), s)` is `(f(a, s), f(b, s))`. A tuple
# has no dimensions in Stan and counted as a scalar, so the dot was dropped and `f` got all of it.
# How many entries there are is known here, so the calls are written out.
_is_plain_tuple(a) = false
_is_plain_tuple(a::StanExpr) = _is_plain_tuple(type(a))
_is_plain_tuple(t::StanType) = center_type(t) <: types.tup && !(center_type(t) <: types.ntup) && stan_ndim(t) == 0
_forward_tuple_broadcast!(f, fwd; info) = begin
    beside = findfirst(a -> _broadcast_call_iterated(a) && !_is_plain_tuple(a), fwd)
    beside === nothing || error(
        "SLIC: the dotted call `", _dotted_label(f), "` goes through the entries of a tuple, as in Julia, and has a `",
        sigtype(type(fwd[beside])), "` beside it. Write the calls out, as in `[f(t[1], x[1]), f(t[2], x[2])]`. ",
        "To give every call the whole tuple, call `f` in a closure: `(x_i -> f(x_i, t)).(x)`.")
    counts = [length(type(a).info.arg_types) for a in fwd if _is_plain_tuple(a)]
    n = maximum(counts)
    # Julia repeats the entry of a tuple that has only one.
    all(in((1, n)), counts) || error(
        "SLIC: the dotted call `", _dotted_label(f), "` has tuples of different lengths (", join(counts, ", ", " and "),
        "). `f.(a, b)` calls `f` once with each pair of entries, so they must have the same number of them.")
    f = _tuple_callee(f; info)
    # What every call gets is computed once. Where that costs nothing it stays where it is read, so
    # `k > 0 ? f.((a, b), v[k] + 1.0)[1] : 0.0` reads `v[k]` only if there is one.
    once(a) = _is_computed_argument(a) && !_is_cheap_number(a) ? _hold_source(a; info) : a
    spread = [_is_plain_tuple(a) && length(type(a).info.arg_types) == n for a in fwd]
    args = Any[each ? (expr(a) isa TupleExpr ? a : once(a)) : once(_is_plain_tuple(a) ? _tuple_entry(a, 1; info) : a)
        for (a, each) in zip(fwd, spread)]
    # Julia computes the arguments before the first call, and a call can change what they read.
    _trace_held(args; info) do args
        calls = [CanonicalExpr(f, (each ? _tuple_entry(a, k; info) : a for (a, each) in zip(args, spread))...) for k in 1:n]
        forward!(CanonicalExpr(:tuple, calls...); info)
    end
end
_tuple_entry(a, k; info) = expr(a) isa TupleExpr ? expr(a).args[k] : forward!(CanonicalExpr(getindex, a, k); info)
_is_cheap_number(x) = true
_is_cheap_number(x::StanExpr) = !(expr(x) isa CanonicalExpr) || stan_ndim(type(x)) == 0 && _is_cheap_number(expr(x))
_is_cheap_number(x::CanonicalExpr) = _is_size_call(x) ||
    (x isa TernaryExpr || head(x) in (+, -, *, /, ^, getindex, getfield)) && all(_is_cheap_number, x.args)
# A closure that is written in the call is one closure for all the calls.
_tuple_callee(f; info) = f
_tuple_callee(f::CanonicalExprV{:->}; info) = forward!(f; info)
# Julia computes the function of a dotted call, as in `mk(s).(x)`, once and before the arguments.
_dotted_callee(f; info) = f
_dotted_callee(f::Symbol; info) = f in keys(info) && _holds_given(info[f]) ? _forward_head(f, info) : f
_dotted_callee(f::CanonicalExpr; info) = forward!(f; info)
_dotted_callee(f::CanonicalExprV{:->}; info) = f
_takes_entries(f, fwd; info) = begin
    # A matrix goes through the loop as a vector of its entries (`_lower_broadcast_call`).
    entries(a) = _broadcast_call_iterated(a) && _broadcast_call_kind(type(a)) === :matrix ? forward!(CanonicalExpr(builtin.to_vector, a); info) : a
    call = CanonicalExpr(builtin.jbroadcasted, forward!(f; info), map(entries, fwd)...)
    passed = _passed_callees(call)
    _defines(call.args[1], passed.args(call), passed.inline; info)
end
# The container a dotted call broadcasts over: `:flat` (a `vector` or a 1-D
# scalar array, which the element loop indexes alike), `:row_vector`, or
# `:matrix`. Julia broadcasts same-shape arguments elementwise. Native
# containers of different kinds have already been expanded to their common
# matrix shape (`_container_broadcast_shape`); a scalar array beside a
# `row_vector` or `matrix` is still refused: its element type (an `int` array
# stays int) would not survive the conversion to a `vector` the expansion needs.
_broadcast_call_kind(t::StanType) = begin
    ct = center_type(t)
    l_ndim(t) == 0 && ct <: types.matrix && return :matrix
    l_ndim(t) == 0 && ct <: types.row_vector && return :row_vector
    stan_ndim(t) == 1 ? :flat : nothing
end
_dotted_label(f) = string(short_expr(f), ".(...)")
_dotted_label(::CanonicalExprV{:->}) = "(... -> ...).(...)"
_broadcast_call_container(f, fwd) = begin
    iterated = filter(_broadcast_call_iterated, fwd)
    for a in iterated
        t = type(a)
        isnothing(_broadcast_call_kind(t)) && error(
            "SLIC: dotted call `", _dotted_label(f), "` over `", sigtype(t),
            "` is not supported — elementwise lowering handles `vector`, `row_vector`, ",
            "`matrix` and 1-D scalar-array arguments; each element of `", sigtype(t),
            "` is itself a container. Index down to one of those first.",
        )
    end
    kind = _broadcast_call_kind(type(first(iterated)))
    for a in iterated
        _broadcast_call_kind(type(a)) === kind && continue
        error(
            "SLIC: dotted call `", _dotted_label(f), "` mixes a `",
            sigtype(type(first(iterated))), "` and a `", sigtype(type(a)), "` argument — ",
            "Julia broadcasting would expand them to a common shape, which SLIC lowers ",
            "for `vector`, `row_vector` and `matrix` arguments but not for a scalar ",
            "array. Convert the array first, e.g. `to_vector(a)`.",
        )
    end
    kind
end
# Whether the dotted call is a Stan builtin that vectorizes elementwise over these
# native containers, with a registered overload for exactly these arguments. A
# scalar ARRAY stays on the element loop: Stan's array overload returns an array,
# where the loop (and so far every dotted call) returns a `vector`. Only a named
# callee is resolved here — resolving a closure literal would trace it twice.
_broadcast_call_is_native(f, fwd; info) = begin
    (f isa Symbol || f isa GlobalRef) || return false
    all(a -> !_broadcast_call_iterated(a) || l_ndim(type(a)) == 0, fwd) || return false
    callee = _broadcast_callee(_forward_head(f, info))
    _is_native_elementwise(callee) || return false
    t = _tracetype(CanonicalExpr(callee, fwd...), _trace_context(info))
    center_type(t) !== types.anything
end
# The resolved callee's function value; the `StanExpr2{<:types.func}` method is
# in builtin.jl (`types` is defined after this file).
_broadcast_callee(h) = h
_lower_broadcast_call(::Val{:flat}, f, fwd; info) =
    forward!(CanonicalExpr(builtin.jbroadcasted, f, fwd...); info)
# A `row_vector` indexes like a vector, so it runs the same loop; the loop
# returns a `vector`, converted back to keep the row shape. An int element stays
# the loop's `array[] int`: Stan has no integer row vector.
_lower_broadcast_call(::Val{:row_vector}, f, fwd; info) = begin
    rv = forward!(CanonicalExpr(builtin.jbroadcasted, f, fwd...); info)
    center_type(type(rv)) <: types.int && return rv
    forward!(CanonicalExpr(builtin.to_row_vector, rv); info)
end
# A `matrix` is flattened column-major (`to_vector`, every matrix argument
# alike), run through the 1-D loop, and folded back to the first matrix's shape:
# `to_matrix` for a real element, `reshape` (an `array[m, n] int`) for an int
# one, as Julia's `f.(M)` keeps the element type. Linear in the element count.
_lower_broadcast_call(::Val{:matrix}, f, fwd; info) = begin
    matrices = filter(_broadcast_call_iterated, fwd)
    first_sized = matrices[something(findfirst(_has_sure_shape, matrices), 1)]
    m, n = _rows_and_columns(type(first_sized))
    # The loop only compares the numbers of entries, and a 2×3 matrix has as many as a 3×2 one.
    same_shape(a) = _has_sure_shape(a) && all(((s, k),) -> _template_key(s) == _template_key(k), zip(_rows_and_columns(type(a)), (m, n)))
    flat = Any[
        !_broadcast_call_iterated(a) ? a :
            same_shape(a) ? forward!(CanonicalExpr(builtin.to_vector, a); info) :
            _trace_stan_call(builtin.dotted_entries, a, m, n; info)
        for a in fwd
    ]
    rv = forward!(CanonicalExpr(builtin.jbroadcasted, f, flat...); info)
    fold = center_type(type(rv)) <: types.int ? builtin.reshape : builtin.to_matrix
    _trace_stan_call(fold, rv, m, n; info)
end
# The square matrix families declare one size for both axes.
_rows_and_columns(t::StanType) = (s = stan_size(t); length(s) == 1 ? (only(s), only(s)) : (s[1], s[2]))
# Whether a matrix has the shape that its type says. `c ? M : N` and what one's own function
# returns have the type of one side or one `return`, and another shape where the other one counts.
_has_sure_shape(x) = true
_has_sure_shape(x::StanExpr) = _has_sure_shape(expr(x))
_has_sure_shape(x::CanonicalExpr) = !(x isa TernaryExpr) && _is_library_call(x) && all(_has_sure_shape, x.args)
# Whether the method is StanBlocks' own. One's own can also belong to a function of Julia, as `Base.getindex`.
_is_library_call(x) = Base.moduleroot(which(tracetype_by_head, Tuple{typeof(head(x)),typeof(x)}).module) === Base.moduleroot(@__MODULE__)
# Stan requires a user-defined function whose name ends `_lpdf`/`_lpmf` (and the
# `_lupdf`/`_lupmf`/`_lcdf`/`_lccdf`/`_cdf`/`_ccdf` siblings) to return `real` —
# but the `jbroadcasted` loop over such an `f` would return a `vector`, which
# stanc rejects. (The same gap affects a direct `jbroadcasted(normal_lpdf, ...)`
# call — verified stanc-rejected; the dotted surface fails closed instead of
# inheriting it.) The undotted call vectorizes natively, so it is the redirect.
const _DENSITY_CALLEE = r"_(lu?p[dm]f|l?c?cdf)$"
_reject_broadcast_call_density(f::Symbol) = begin
    occursin(_DENSITY_CALLEE, string(f)) ||
        return nothing
    error(
        "SLIC: dotted call `", f, ".(...)` is not supported — the element loop would return ",
        "a `vector` from a `", f, "`-named function, which stanc rejects (`", f, "` must ",
        "return `real`). Write the undotted call `", f, "(...)`: Stan vectorizes log-density ",
        "functions natively over vectors.",
    )
end
_reject_broadcast_call_density(f) = nothing
forward!(x::GetPropertyExpr; info) = begin
    @assert length(x.args) == 2
    _is_broadcast_call(x) && return _forward_broadcast_call!(x; info)
    obj, name = forward!(x.args; info)
    @assert _is_ntup_stan_expr(obj) "Trying to access property `$name` of object of type without named properties ($(type(obj)))!"
    stan_ndim(type(obj)) == 0 || error(
        "Field `", name, "` of `", short_expr(x.args[1]), "`: it is an array of tuples (`",
        sigtype(type(obj)), "`), one per cell; index one element first, e.g. `",
        short_expr(x.args[1]), "[i].", name, "`.")
    names = keys(obj.type.info.arg_types)
    name in names || error(_is_unnamed_record(x.args[1]) ? "The right side of `(; …, $name, …) = …`" : "`$(short_expr(x.args[1]))`",
        " has no field `", name, "`. Its fields are ", join(("`$n`" for n in names), ", ", " and "), ".")
    # Field access lowers to `Base.getfield(obj, position)` so it stays
    # *distinct* from user-defined `Base.getindex(::usertype, ::int)`.
    # Both end up routing to "obj.N" Stan-side via specialised rules
    # below — but the tracetype and method-dispatch lanes don't conflict.
    return forward!(CanonicalExpr(:getfield, x.args[1], findfirst(==(name), names)); info)
end
forward!(x::DeclExpr; info) = begin
    @assert length(x.args) == 2
    lhs, type_ann = x.args
    ct, s... = if _is_getindex_expr(type_ann)
        type_ann.args
    else
        (type_ann, )
    end
    # A plate's tuple-cell collection (`_plate_outer_decl`) names its center as
    # the tuple type itself: there is no surface spelling for `array[N] tuple(…)`.
    typed_center = ct isa StanType{<:types.tup}
    t = if ct isa Symbol
        StanType(gettype(ct), forward!.(s; info))
    elseif typed_center
        StanType(center_type(ct), forward!.(s; info); arg_types=ct.info.arg_types)
    else
        # Computed type annotation (`typeof(...)` / `return_type_of(...)`, optionally
        # `[dims]`-sized). Forward the base to a `tokenof{CT}` token, take its
        # center type CT, and pick the NATURAL container for the given dims via
        # `autotype` (real→vector, int→array[] int — matching jbroadcasted's
        # inference). Explicit `[dims]` override the token's own size; otherwise
        # the token carries the size (e.g. `typeof(some_vector)`).
        tok = forward!(ct; info)
        _decl_computed_type(tok, s; info)
    end
    # Fresh-declaration cert marker (Feature-1/plate): a SYMBOL-typed model
    # declaration is provisionally a flat-prior parameter; its first certified
    # indexed use dynamically selects the final role (`:fill` resets the qual
    # from its RHS; `:sampled` stays a parameter) — decision `1dd0eww`, which
    # lets one compiler-injected decl serve both inline fills and plate params.
    # A COMPUTED-type decl (`::typeof(...)`/`return_type`, merged from devibe)
    # keeps its natural qual from `_decl_computed_type` — no fresh-decl override.
    foreach(s -> _check_integer_size(s, "The size of `$lhs`"), stan_size(t))
    center_type(t) === types.circular && _check_circular_shape(stan_size(t); name=lhs, info)
    t = (ct isa Symbol || typed_center) && _is_model_decl_scope(info) ?
        remake(t; fresh_decl=true, decl_role=:unfilled, qual=:parameter) : remake(t; decl_role=:declared)
    rv = StanExpr(lhs, t)
    lhs isa Symbol || return StanExpr(expr(forward!(lhs; info)), t)
    if (info isa StanModel || _is_submodel_info(info) && !_is_inline_local_name(lhs)) && lhs in keys(info) && info[lhs] isa StanExpr
        # A declaration of data says its type. What else the caller gave a submodel stays as it is, and
        # any other value would lose what the model has given it.
        computed = qual(info[lhs]) != :data || _decl_role(info[lhs]) === :derived || _is_from_submodel(lhs, info)
        !computed && ct isa Symbol && _decl_role(info[lhs]) === :none &&
            return _declare_data!(lhs, center_type(t), stan_size(t), type_ann, "` declares the data `"; info)
        _is_input(lhs; info) && return nothing
        computed && _bound_already(lhs, "::")
    end
    info[lhs] = rv
    # `SubModel.setindex!` flattens the symbol into the parent. Put that stored
    # value into the declaration AST too, so later backward/distribution lookup
    # uses the same name as the parent model's `info` key.
    _trace_stan_expr(remake(x, info[lhs]), info)
end
# `types` is defined in functions.jl (included AFTER this file), so the token
# check lives in the body (resolved at trace time), not the signature.
_decl_computed_size_alias(size, info) = begin
    aliases = _typed_assignment_aliases(info)
    size_key = _typed_assignment_shape_key(size, NamedTuple())
    # Only a raw `dims(arg)[i]` / `tok.i` access fragment can name a signature
    # dimension; anything else (a symbol, a compound size expression) is left
    # alone. `name in keys(info)` keeps this honest for a dimension whose
    # `int n = …;` binding was pruned as unused (§R5 addendum) — there is no
    # `n` in scope to render.
    size_key isa AbstractString || return size
    name = get(aliases, Symbol(size_key), nothing)
    (name === nothing || !(name in keys(info))) && return size
    info[name]
end

_decl_computed_type(tok, s; info) = begin
    tt = type(tok)
    center_type(tt) <: types.tokenof || error(
        "type-annotation expression must evaluate to a type token (e.g. `typeof(...)` ",
        "/ `return_type_of(...)`), got a value of Stan type `$(sigtype(tt))`."
    )
    cct = tt.info.value
    raw_size = isempty(s) ? stan_size(tt) : Tuple(forward!.(s; info))
    # Anonymous UDF args carry dimensions as raw `dims(arg)[i]` expressions.
    # Reuse the signature's emitted size binding (`int n = dims(arg)[i]`) so a
    # computed declaration emits `vector[n]`, not a quoted string dimension.
    sz = Tuple(_decl_computed_size_alias(size, info) for size in raw_size)
    autotype(StanType(cct, sz))
end
forward!(x::ForExpr; info) = begin
    @assert length(x.args) == 2
    head, body = x.args
    @assert _is_block_canonical(body)
    # One-line nested loops `for i in r1, j in r2, … ; body end` parse with a
    # `:block` head holding the successive `i = r1`, `j = r2` bindings; desugar to
    # genuinely nested single loops.
    _is_block_canonical(head) && return _forward_nested_for!(head, body; info)
    @assert _is_assign_canonical(head)
    idx = head.args[1]
    # Tuple binding ⇒ destructuring iteration (`for (i, xi) in enumerate(c)` /
    # `for (ai, bi) in zip(a, b)`); the enumerate/zip source is intercepted raw,
    # never forwarded on its own.
    idx isa TupleExpr && return _forward_destructured_for!(x, idx, head.args[2], body; info)
    @assert idx isa Symbol
    # Forward the iteration source first. A bounded `lo:hi` range takes the
    # index-iteration path below; any other indexable container value-iterates
    # (`for xi in c` → `for _vi in 1:length(c); xi = c[_vi]; <body>`). The range
    # never references `idx`, so forwarding it before binding `idx` is safe.
    idx_range = _iteration_source(head.args[2]; info)
    if !_is_bounded_colon(idx_range)
        _is_value_iterable(idx_range) || error(
            "@deffun `for $idx in <iterable>`: iteration source is neither a bounded ",
            "`lo:hi` range nor an indexable container (Stan type `",
            sigtype(type(idx_range)), "`)."
        )
        return _forward_value_for!(x, idx, idx_range, body; info)
    end
    # `:data`-qualify the loop index: it's a deterministic integer. Without an
    # explicit qual it defaults to `:undefined`, which is lexicographically the
    # LARGEST qual symbol and so poisons `stan_expr`'s `maximum(qual, args)` for any
    # body expression referencing the index (`x[i]` → `max(:parameter, :undefined)`
    # → `:undefined`), breaking qual-promotion of a model-body loop's fill target.
    # Irrelevant to forward-only UDF bodies (no qual routing), so no regression there.
    _trace_held((idx_range,); info) do (idx_range,)
        _forward_index_for!(x, idx, idx_range, body; info)
    end
end
_forward_index_for!(x, idx, idx_range, body; info) = begin
    info[idx] = StanExpr(idx, StanType(types.int; qual=:data))
    # A SubModel stores the index under a flattened parent name. The loop head
    # must declare that SAME emitted symbol used by forwarded body references;
    # keeping the raw local `idx` would produce `for(i ...) body[prefix_i]`.
    emitted_idx = expr(info[idx])
    body = _in_rounds(body; info) do
        info[idx] = StanExpr(idx, StanType(types.int; qual=:data))
        _with_compiler_loop(() -> _with_loop_scope(() -> forward!(body; info), info), info)
    end
    body = _settle_loop_rebinds!(body, idx_range; info)
    # A helper `for` loop at model scope is copied into each block that needs
    # some of its statements (passes.jl `_loop_select`); an early exit would
    # have to run in every copy. A `while` loop is emitted whole.
    _is_model_decl_scope(info) && _has_loop_exit(body) && error(
        "An inlined helper's `for` loop leaves early (`break` or `continue`), which is not ",
        "supported where the helper is inlined at model scope. Write that loop with `while`, ",
        "or drop `@inline`.")
    pop!(info, idx)
    _trace_stan_expr(remake(x, remake(x.args[1], emitted_idx, idx_range), body), info)
end

# Re-forward `x` (a ForExpr) as an ordinary index loop `for idx in range_raw` whose
# body is prefixed with `prelude_stmts` (the element bindings), scoping `idx` and
# the prelude names to the loop. Re-forwarding takes the bounded-range path above.
# Shared by value-iteration (`for xi in c`) and enumerate/zip destructuring.
function _reforward_index_loop!(x, idx, range_raw, prelude_stmts, scope_names, body; info)
    head, _ = x.args
    saved = _save_scope(info, scope_names)
    try
        _without_changes(scope_names; info) do
            forward!(remake(x, remake(head, idx, range_raw),
                remake(body, prelude_stmts..., body.args...)); info)
        end
    finally
        _restore_scope!(info, saved)
    end
end

# `for xi in <container>`: desugar to `for _vi in 1:length(c); xi = c[_vi]; <body>`.
_forward_value_for!(x, var, container, body; info) = _trace_held((container,); info) do (container,)
    vi = _fresh_value_index(info)
    _reforward_index_loop!(x, vi, _value_iter_count(container),
        Any[CanonicalExpr(:(=), var, _value_iter_elem(container, vi))], Symbol[var], body; info)
end

# `for (…) in enumerate(c)/zip(a, b)`: destructure the tuple binding into a loop
# index + element bindings (see `_destructure_iteration`), then re-forward.
_forward_destructured_for!(x, lhs, source_raw, body; info) = _trace_held(_iteration_sources(lhs, source_raw; info); info) do sources
    idx, range_raw, preludes = _destructure_iteration(lhs, source_raw, sources; info)
    _reforward_index_loop!(x, idx, range_raw,
        Any[CanonicalExpr(:(=), v, e) for (v, e) in preludes],
        Symbol[idx; Symbol[p.first for p in preludes]], body; info)
end

# `for i in r1, j in r2, … ; body end`: the `:block` head lists successive
# `var in range` bindings; desugar to genuinely nested single loops and re-forward.
# Each binding may be any supported iteration source (range, container, enumerate,
# zip), so nested loops compose with the destructuring/value-iteration forms.
_as_block(b::BlockExpr) = b
_as_block(b) = CanonicalExpr(:block, b)
function _forward_nested_for!(head, body; info)
    binds = head.args
    isempty(binds) && error("@deffun `for`: empty iteration head `", head, "`.")
    all(_is_assign_canonical, binds) || error(
        "@deffun one-line nested `for`: each `,`-separated clause must bind `var in range`, got `", head, "`."
    )
    nested = body
    for bind in reverse(binds)
        nested = CanonicalExpr(:for, bind, _as_block(nested))
    end
    forward!(nested; info)
end

forward!(x::WhileExpr; info) = begin
    @assert length(x.args) == 2
    cond, body = x.args
    @assert _is_block_canonical(body)
    traced = _in_rounds(x; info) do
        traced, first = _in_braces(; info) do
            _with_trace_state(info, :inline_pending, Any[]) do
                _forward_condition!(cond; info), something(_get_inline_pending(info), ())
            end
        end
        isempty(first) ? (traced, _with_loop_scope(() -> forward!(body; info), info)) : nothing
    end
    # Statements that the condition needs first have to run before each round, not once before
    # the loop: `while true; if !cond break end; … end`.
    traced === nothing && return forward!(remake(x, true, remake(body,
        CanonicalExpr(:if, CanonicalExpr(:!, cond), CanonicalExpr(:block, CanonicalExpr(:break))),
        body.args...)); info)
    cond, body = traced
    # An inlined helper's `while` at model scope: the locals it writes settle on
    # one qualifier, the condition's included (todo 13n9w1n).
    body = _settle_loop_rebinds!(body, cond, _check_reads(body); info)
    _trace_stan_expr(remake(x, cond, body), info)
end
forward!(x::Union{IfExpr,ElseIfExpr}; info) = _forward_if!(x, info)
forward!(x::QuoteExpr; info) = x.args[1]
forward!(x::StringExpr; info) = join(map(stan_code, forward!(x.args; info)))
