# Methods that reference `types.anything` (defined inside `functions.jl`'s
# `module types` block) live here, AFTER the include — module-load-time
# resolution of the type parameter requires `types` to already exist.
_resolve_module_value(v::Type{<:types.anything}) = v
_is_ntup_stan_expr(::StanExpr2{<:types.ntup}) = true

# --- Closures (`(x) -> body`) ---
# Defined here, after `functions.jl`, because the dispatch and constructor
# both reference `types.closure` in method signatures / type-parameter
# positions, which the load-order in StanBlocks.jl resolves only once
# `functions.jl` has registered the `types` module.

# Per-`:->` counter so each `(x) -> body` site gets an id used both for
# `func_name` mangling (so HOF receivers specialise per closure) and for
# debugging closure flow through the tracer. The root model's TraceContext owns
# the counter, so the id is fresh per transpilation rather than session-global.

# Parse the LHS of `(args) -> body` into (arg_names, vararg_name).
# Phase 1 handles bare `Symbol`, `Expr(:tuple, syms...)`, and a trailing
# `args...`. Typed params and kwargs are out of scope.
_parse_lambda_lhs(lhs::Symbol) = ([lhs], nothing)
_parse_lambda_lhs(lhs::Expr) = if lhs.head === :tuple
    arg_names = Symbol[]
    vararg = nothing
    for (i, a) in enumerate(lhs.args)
        if Meta.isexpr(a, :...) && length(a.args) == 1 && a.args[1] isa Symbol
            i == length(lhs.args) || error(
                "closure: vararg `$(a.args[1])...` must be the last parameter, got $lhs."
            )
            vararg = a.args[1]
        elseif a isa Symbol
            push!(arg_names, a)
        else
            error("closure: only bare-Symbol params (and a trailing `args...`) are supported in phase 1, got `$a` in `$lhs`.")
        end
    end
    (arg_names, vararg)
elseif lhs.head === :(...)  && length(lhs.args) == 1 && lhs.args[1] isa Symbol
    (Symbol[], lhs.args[1])
else
    error("closure: unsupported lambda LHS `$lhs` (head `$(lhs.head)`). Phase 1 supports `x -> ...`, `(x, y) -> ...`, and `(args...) -> ...`.")
end

# The captures of a closure body: every free name of `body` (all its names
# minus `bound` and its own locals) that is already in scope. Names that aren't
# in `info` (e.g. builtin function refs like `sin`) stay as Symbols so they
# re-resolve at the closure's call site through the regular SLIC path.
# Iterate `info` (an OrderedDict) so capture ordering is deterministic —
# matters for phase 2 where captures become positional Stan args.
_closure_scope_captures(body, bound; info) = begin
    bound = copy(bound)
    _collect_locals!(body, bound)
    free = setdiff!(_syntax_names(body), bound)
    reads = Set{Symbol}()
    _free_names!(reads, Set{Symbol}(), body, bound)
    captures = OrderedDict{Symbol,Any}()
    for k in keys(info)
        k in free || continue
        # A value doesn't hide the function that the closure calls (`_forward_callee`).
        k in reads || !_uncallable_value(info[k]) || continue
        # Read `k` as any other reference to it would: inside a plate cell a
        # cell-local name is its element of the promoted carrier, not the whole
        # carrier its binding holds (`_plate_promoted_reference`).
        captures[k] = something(_plate_promoted_reference(k, info), info[k])
    end
    captures
end

# The names that a closure assigns outside itself (`outer(w) = v`, functions.jl `_outer_targets`).
# A closure in it can also assign the names of this one.
_outer_names(body, arguments=()) = begin
    own = Set{Symbol}(arguments)
    _collect_locals!(body, own)
    filter!(n -> !(n in own), _outer_names!(Set{Any}(), body))
end
# The names that a closure's body assigns or writes into and doesn't bind itself.
_changes_outside(body, arguments) = begin
    own = Set{Symbol}(arguments)
    _collect_locals!(body, own)
    acc = _changed_names!(_no_changes(), body)
    setdiff!(union!(acc.assigned, acc.written), own)
end
# Those of them that it writes into.
_written_outside(body, arguments) = begin
    own = Set{Symbol}(arguments)
    _collect_locals!(body, own)
    setdiff!(_changed_names!(_no_changes(), body).written, own)
end
_outer_names!(names, x) = names
_outer_names!(names, x::Expr) = begin
    x.head === :outer && return push!(names, only(x.args))
    foreach(a -> _outer_names!(names, a), x.args)
    names
end
# Where the closure is called, `outer(w)` stands as the variable that the closure captured. A
# Stan function that receives the closure has only the value of it, as a parameter.
_outer_assignments(x; info) = x
_outer_assignments(x::Expr; info) = begin
    x.head === :-> && return x
    if x.head === :(::) && Meta.isexpr(x.args[1], :outer)
        # A declaration without a value, `w::vector[k]`, gives `w` a new array.
        own = _inline_local_name(:new, _next_inline_id(info))
        return Expr(:block, Expr(:(::), own, x.args[2]), Expr(:(=), _outer_assignments(x.args[1]; info), own))
    end
    x.head === :outer || return Expr(x.head, map(a -> _outer_assignments(a; info), x.args)...)
    v = only(x.args)
    name = v isa StanExpr ? expr(v) : v
    v isa StanExpr || (v = v in keys(info) ? info[v] : missing)
    v isa StanExpr && name isa Symbol && !_is_captured(v) || _outer_refusal(name, _ONLY_WHERE_DEFINED)
    _is_model_decl_scope(info) && !_is_inline_local_name(name) &&
        _outer_refusal(name, "A variable of a model gets its value only once")
    something(_variable_key(v; info), name)
end
const _ONLY_WHERE_DEFINED = "Stan can only do that where the closure is called in the function that defines it"
_outer_refusal(name, why) = error(
    "A closure assigns `$name`, which is a variable of the function or model around it. $why. Use another name in the ",
    "closure if it is meant to be a variable of its own, or give the new value back as the closure's result.")

# In the body of an inlined function an argument stands as its value (`_subst_syms`). A closure
# there takes that value as a capture, as it takes a variable of that name, so a function that
# receives the closure gets it. Literals, functions and type tokens need no parameter.
_capture_spliced!(captures, body, bound) = begin
    taken = union!(_syntax_names(body), bound, keys(captures))
    names = Dict{Any,Symbol}()
    splice(x) = x
    splice(x::Expr) = Expr(x.head, map(splice, x.args)...)
    splice(x::StanExpr) = _needs_capture(x) ? get!(names, _template_key(x)) do
        name = _fresh_name!(expr(x) isa Symbol ? expr(x) : :arg, taken)
        captures[name] = x
        name
    end : x
    splice(body)
end
_needs_capture(x::StanExpr) = !always_inline(x) && !(expr(x) isa Number)
_needs_capture(x::StanExpr2{<:types.closure}) = true

# Trace-time entry point for `(x) -> body`. Snapshots free vars in `body`
# that resolve in the current `info` scope and packages them with the raw
# body Expr as a `types.closure` StanExpr. The receiver UDF (or
# `inline_body` dispatch on the closure StanExpr at head) substitutes
# captures + call-site args and re-traces.
forward!(x::CanonicalExprV{:->,A}; info) where {A} = begin
    length(x.args) == 2 || error(
        "closure: malformed lambda — expected 2 args (lhs, body), got $(length(x.args)): $x."
    )
    lhs, body = x.args
    body isa Expr || error(
        "closure: lambda body must be an Expr (a `:block`), got `$(typeof(body))`. Make sure `canonical(::Expr)` is preserving `:->` args raw."
    )
    arg_names, vararg_name = _parse_lambda_lhs(lhs)
    body = _copy_assigned_args(body, arg_names)

    bound = Set{Symbol}(arg_names)
    vararg_name !== nothing && push!(bound, vararg_name)
    body = _owned_lists_only(body, union(bound, _collected_locals(body)); info)
    # A variable that the function assigns only after the closure (`_with_later_values`).
    later = Symbol[n for n in _outer_names(body, bound) if n isa Symbol && !(n in keys(info))]
    captures = _closure_scope_captures(body, bound; info)
    # What a submodel was given is a value, not a variable of it.
    variables = Set{Symbol}(n for n in keys(captures) if !_is_input(n; info))
    body = _capture_spliced!(captures, body, bound)

    id = _next_closure_id(info)
    source = something(_get_lnn(info), LineNumberNode(0, :none))
    record = (
        arg_names  = Tuple(arg_names),
        vararg_name = vararg_name,
        body       = body,
        captures   = captures,
        kwargs     = (),
        source     = source,
        id         = id,
        later      = later,
        # The captures that are values, not variables (`_given_captures`).
        given      = Symbol[n for n in keys(captures) if !(n in variables)],
        # Snapshot the model's module so the lifted-closure `fundef` path
        # (phase 2-deeper, used when a closure flows directly to a Stan
        # builtin like `ode_rk45`) can resolve user-module names while
        # tracing the closure body in a fresh `info` scope.
        mod        = get_module(info),
    )
    _closure_stan_expr(record)
end
# `mk(z) = v -> v * z` gives a closure that holds the value which `mk` got. In Stan code it stands
# for what the caller wrote, `s` or `x[1]`, which another statement can change before the closure is
# called (`_forward_noting!`). A closure written in place, `v -> v * s`, reads the variable itself.
# A captured closure can hold such a value as well.
_given_captures(f::StanExpr2{<:types.closure}) = begin
    cl = type(f).info.value
    given = get(cl, :given, ())
    [(n, v) for (n, v) in pairs(cl.captures) if n in given || v isa StanExpr2{<:types.closure}]
end
_reads_changed(f::StanExpr2{<:types.closure}, changes) = _given_changed(f, changes)
# In Julia, `w'`, `c ? w : v` and `to_vector(w)` of a vector stand for the array `w` itself, so a
# closure that was given one of them sees what is written into `w` afterwards, and `(w, 1.0)` holds
# `w`, as `RaggedVector(w, ends)`, `reshape(w, 1, 2)` and a user's type do. Each such part counts for
# itself, and anything else is a value (`_is_whole`).
# `asked`: the methods whose results are being looked at (`_call_result`).
_given_parts(v; asked=()) = ()
_given_parts(v::StanExpr; asked=()) = _given_parts(v, expr(v); asked)
_given_parts(v, x; asked=()) = v isa StanExpr2{<:types.closure} ? map(last, _given_captures(v)) : ()
_given_parts(v, x::CanonicalExpr; asked=()) = _is_whole(v; asked) ? () : x isa KwExpr ? x.args[2:2] : x.args
_is_whole(v; asked=()) = true
_is_whole(v::StanExpr; asked=()) = _is_whole(v, expr(v); asked)
_is_whole(v, x; asked=()) = !(v isa StanExpr2{<:types.closure})
_is_whole(v, x::Union{TupleExpr,NamedTupleExpr,KwExpr}; asked=()) = false
# A field of a construction passes only the selected part. Even in `c ? (w, w[1])[1] : w`,
# the read of the second field must not turn the first one into a copy of the array.
const _FieldRead = CanonicalExpr{<:Union{typeof(getfield),typeof(getindex)}}
_selected_part(v) = v
_selected_part(v::StanExpr{<:_FieldRead}) = begin
    x = expr(v)
    _is_field(x) || return v
    source = _selected_part(x.args[1])
    expr(source) isa Union{TupleExpr,NamedTupleExpr} || _is_construction(source, types.usertype) || return v
    _selected_part(_part(expr(source).args[expr(x.args[2])]))
end
_is_whole(v, x::_FieldRead; asked=()) = _selected_part(v) === v
_given_parts(v, x::_FieldRead; asked=()) = _is_whole(v, x) ? () : (_selected_part(v),)
_map_parts(g, v, x::_FieldRead; info) = g(_selected_part(v))
_is_whole(v, x::TernaryExpr; asked=()) = _is_number(v) || all(a -> _is_value(a; asked), x.args[2:3]) && _same_sizes(map(type, x.args[2:3])...)
_same_sizes(a, b) = map(_template_key, stan_size(a)) == map(_template_key, stan_size(b))
_is_whole(v, x::CanonicalExpr; asked=()) = !(head(x) in (adjoint, transpose, builtin.reshape)) && !(head(x) isa StanExpr2{<:types.tokenof}) &&
    !(head(x) in (builtin.to_vector, builtin.to_row_vector) && !_is_scalar_array(type(x.args[1]))) && _call_result(v, x; asked) !== :itself
# What a call of a function that Stan code has as a function gives. `nid(v) = v` gives back the array
# that it was given, so the call stands for it (`:itself`). A function that does so in one case only,
# or after other statements, may have (`:either`), and anything else is a new value (`:value`).
_call_result(v; asked=()) = v isa StanExpr ? _call_result(v, expr(v); asked) : :value
_call_result(v, x; asked=()) = :value
# `pair(w)[1]` gives a part of what the call gives, and so does `nid(a)[1]` for an array of vectors.
# `a[1:2]` is a new array there, but has the same vectors.
_call_result(v, x::_FieldRead; asked=()) = !_is_number(v) && (_is_part(x) || _holds_vectors(v) || _is_group(x) || _is_list_part(x)) && _array_entry(v) === nothing && _selected_part(v) === v &&
    !isempty(_arrays_behind(x.args[1], _no_arrays(); asked)) ? :either : :value
# Vector `i` of a `RaggedVector` is a slice of its memory in Stan, and the vector itself in Julia.
_is_group(x) = false
_is_group(x::CanonicalExpr{typeof(getindex)}) = length(x.args) == 2 && (_is_group_span(x.args[2]) || center_type(type(x.args[1])) <: RaggedVector)
_is_group_span(i) = false
_is_group_span(i::StanExpr) = _is_group_span(expr(i))
_is_group_span(i::CanonicalExpr{Colon}) = (start = first(i.args); start isa StanExpr && expr(start) isa CanonicalExpr && head(expr(start)) === builtin.ragged_start)
# Whether a function that an inlined body gets writes into its argument `at` (forward.jl `_same_lists`).
_writes_at(f::StanExpr2{<:types.func}, at; info) = Base.invokelatest(_julia_writes, type(f).info.value, Val(at))
_writes_at(f::StanExpr2{<:types.closure}, at; info) = begin
    cl = type(f).info.value
    at isa Int && at in eachindex(cl.arg_names) && _writes_name(cl; info)(cl.arg_names[at])
end
# What is known of a function that gets the row of a matrix (forward.jl `_given_row`).
_row_mark(called, f::StanExpr2{<:types.func}, at) = _row_mark(called, type(f).info.value, at)
_row_mark(called, f::StanExpr2{<:types.closure}, at) = _undecided_row!(called, "A closure")
# Whether the body of a closure writes into the variable of a name.
_writes_name(cl; info) = begin
    facts = _deffun_julia_writes(collect(Any, cl.arg_names), cl.body, _writes_scope(get_module(info)), Dict{Symbol,Int}())
    n -> n in facts.written || (d = get(facts.handed, n, false); d isa Bool ? d : any(d) do (by, k)
        # `k` in `z -> k(b, z)` can be a closure that this one holds.
        by isa Symbol && haskey(cl.captures, by) && return _writes_at(cl.captures[by], k; info)
        f = by === nothing ? nothing : _module_path(by, get_module(info))
        f !== nothing && Base.invokelatest(_julia_writes, something(f), Val(k))
    end)
end
# The variables around a closure that it writes into, itself or through another closure that it holds,
# also in a record, or all that it holds (`whole`). A closure that calls itself holds itself.
_written_around(f::StanExpr2{<:types.closure}; info, whole=false, seen=Any[]) = begin
    cl = type(f).info.value
    any(c -> c === cl, seen) && return Any[]
    push!(seen, cl)
    writes, out = _writes_name(cl; info), Any[]
    for (n, v) in pairs(cl.captures)
        foreach(g -> append!(out, _written_around(g; info, whole, seen)), _closures_in(v))
        v isa StanExpr2{<:types.closure} || (whole || writes(n)) && append!(out, _given_variables(v))
    end
    out
end
# A closure captures what its marks read (`_owned_in_closures`), so only those stay that tell something
# about a list, or about a name of the closure, which can be one.
_owned_lists_only(x, own; info) = x
_owned_lists_only(x::Expr, own; info) = begin
    x.head in (:quote, :inert) && return x
    if x.head === :-> && length(x.args) == 2
        return Expr(:->, x.args[1], _owned_lists_only(x.args[2], union(own, _lambda_names(x.args[1]), _collected_locals(x.args[2])); info))
    end
    args = Any[_owned_lists_only(a, own; info) for a in x.args]
    x.head === :call && args[1] === _owned_list || return Expr(x.head, args...)
    # The function can assign `v` after the closure (`_with_later_values`), and a closure can give back a list.
    known(v) = v in own || v in keys(info)
    tells(v) = v isa Symbol ? v in own || !known(v) || _can_hold_vectors(info[v]) : v isa StanExpr ? _can_hold_vectors(v) :
        Meta.isexpr(v, :call) ? !(v.args[1] isa Symbol) || known(v.args[1]) || any(tells, v.args[2:end]) : v isa Expr && any(tells, v.args)
    tells(args[2]) ? Expr(:call, args...) : args[2]
end
_collected_locals(x) = (own = Set{Symbol}(); _collect_locals!(x, own); own)
# `b[1:2]` of a list has the same vectors too. Stan code copies their numbers from the memory.
_is_list_part(x) = false
_is_list_part(x::CanonicalExpr{typeof(getindex)}) = length(x.args) == 2 && x.args[2] isa StanExpr && _selects_vectors(expr(x.args[2]))
_selects_vectors(i) = i isa Symbol ? startswith(String(i), "ragged_select_index_") : i isa CanonicalExpr && head(i) === builtin.ragged_select_index
_holds_vectors(v) = v isa StanExpr && center_type(type(v)) <: types.any_vector && l_ndim(type(v)) > 0
_call_result(v, x::CanonicalExpr; asked=()) = begin
    head(x) isa Function && !_is_number(v) || return :value
    result, _ = _function_result(v, x; asked)
    # `rep_array(w, 2)` and `append_array(a, b)` have the same vectors as well.
    result === :builtin && return _keeps_vectors(head(x)) && _holds_vectors(v) && !isempty(_arrays_behind_call(v, _no_arrays(); asked)) ? :either : :value
    # What a closure captured is no argument that could stand for the array.
    result === :itself && any(f -> !isempty(_captures(f)), Iterators.flatten(map(_closures_in, x.args))) ? :either : result
end
# The functions of Stan that put the vectors they get into their result. The others make new ones, like an ODE solver.
_keeps_vectors(f) = f in (builtin.rep_array, builtin.append_array, builtin.reverse, builtin.head, builtin.tail, builtin.segment)
# What a call gives, and the positions of the arguments whose arrays that can be.
_function_result(v, x; asked=()) = begin
    # The types pick the method. What a call gives that gets a function depends on that one as well.
    plain = all(_is_plain_argument, x.args)
    method = (head(x), map(a -> _is_plain_argument(a) ? typeof(type(a)) : _template_key(a), x.args))
    # A function that calls itself asks for the same method again. Its other returns decide then.
    method in asked && return :value, Int[]
    length(asked) < 32 || return :either, collect(eachindex(x.args))
    known = _CALL_RESULTS
    # What is found while another method is looked at can have left that one out.
    keep = isempty(asked) && plain && ccall(:jl_generating_output, Cint, ()) == 0
    world = Base.get_world_counter()
    result = keep ? lock(() -> known.world == world ? get(known.results, method, nothing) : nothing, known.lock) : nothing
    result === nothing || return result
    result = _definition_result(_fundef(x, nothing), x, (asked..., method))
    keep && lock(known.lock) do
        known.world == world || (empty!(known.results); known.world = world)
        known.results[method] = result
    end
    result
end
_is_plain_argument(a) = a isa StanExpr && center_type(type(a)) <: Union{types.complex,types.any_vector,types.matrix}
# These results by method, until a definition changes.
mutable struct _CallResults
    lock::ReentrantLock
    world::UInt
    results::Dict{Any,Tuple{Symbol,Vector{Int}}}
end
const _CALL_RESULTS = _CallResults(ReentrantLock(), 0, Dict{Any,Tuple{Symbol,Vector{Int}}}())
_definition_result(::Nothing, x, asked) = :builtin, collect(eachindex(x.args))
_definition_result(def, x, asked) = begin
    given = _given_names!(Set{Symbol}(), def.args)
    returned = _follow(def.body; asked).returned
    behind = Set{Symbol}(first(a) for (_, arrays) in returned for a in arrays)
    isdisjoint(behind, given) && return :value, Int[]
    from = [i for (i, a) in enumerate(_arguments_by_position(def.args, length(x.args))) if !isdisjoint(_given_names!(Set{Symbol}(), a), behind)]
    _only_returns(def.body) && _stands_only(first(only(returned)), given; asked) ? :itself : :either, from
end
# What a definition calls each argument of the call. The last one can be a pack `args...`. Where
# they don't line up, each can be any of them.
_arguments_by_position(args, n) = begin
    args = collect(Any, values(args))
    length(args) == n && return args
    !isempty(args) && last(args) isa Tuple && length(args) - 1 + length(last(args)) == n && return Any[args[1:end-1]..., last(args)...]
    fill(args, n)
end
# The arguments that are arrays or hold one. What a closure captured is an argument as well.
_given_names!(names, x) = names
_given_names!(names, xs::Union{Tuple,NamedTuple,AbstractVector}) = (foreach(a -> _given_names!(names, a), xs); names)
_given_names!(names, a::StanExpr) = (expr(a) isa Symbol && !_is_number(a) && push!(names, expr(a)); names)
_given_names!(names, f::StanExpr2{<:types.closure}) = _given_names!(names, collect(values(_captures(f))))
_only_returns(s) = s isa Union{Nothing,LineNumberNode,AbstractString,CanonicalExpr{Val{:return}}}
_only_returns(s::Union{AbstractVector,CanonicalExpr{Val{:block}}}) = all(_only_returns, s isa AbstractVector ? s : s.args)
# Whether nothing in it but the arrays themselves depends on what a write changes.
_stands_only(v, given; asked) = !(v isa StanExpr{<:TernaryExpr}) && (_is_whole(v; asked) ?
    v isa StanExpr && expr(v) isa Symbol || isdisjoint(_read_names(v), given) : all(a -> _stands_only(a, given; asked), _given_parts(v; asked)))
# The arrays that a value can stand for, each as the variable, the index of the entry, and whether
# the value only holds the array, as a tuple does. `now` has them for the variables that a body has
# bound so far.
const _Arrays = Vector{Tuple{Symbol,Tuple,Bool}}
_no_arrays() = Dict{Symbol,_Arrays}()
_held_inside(arrays) = _Arrays([(name, entry, true) for (name, entry, _) in arrays])
_arrays_behind(v, now; asked=()) = begin
    arrays = _Arrays()
    _any_given(v; asked) do p
        entry = p isa StanExpr && !_is_number(p) ? _array_entry(p) : return false
        inside = p !== v && !(center_type(type(v)) <: Union{types.any_vector,types.matrix})
        name = _written_variable(p)
        if entry === nothing
            _call_result(p; asked) === :either && append!(arrays, _held_inside(_arrays_behind_call(p, now; asked)))
        else
            # An index into a tuple doesn't tell which entry of the array that is.
            append!(arrays, haskey(now, name) ? [(origin, within ? around : (around..., entry...), within || inside) for (origin, around, within) in now[name]] :
                [(name, entry, inside)])
        end
        false
    end
    unique!(arrays)
end
# The arrays that a call or a read can take its value from. A slice has the vectors at its index,
# and a builtin function takes vectors out of an array, so a new vector there leaves the result alone.
_arrays_behind_call(p, now; asked=()) = begin
    x = expr(p)
    inner(arrays, index) = _Arrays([(name, within ? entry : (entry..., index...), within) for (name, entry, within) in arrays])
    x isa _FieldRead && return inner(_arrays_behind(x.args[1], now; asked), _is_part(x) ? () : Tuple(x.args[2:end]))
    vectors = first(_function_result(p, x; asked)) === :builtin
    mapreduce(a -> inner(_arrays_behind(a, now; asked), vectors && _holds_vectors(a) ? (Colon(),) : ()), append!, _call_parts(p; asked); init=_Arrays())
end
# The arguments whose arrays a call can give back. It also has what a closure captured.
_call_parts(p; asked=()) = begin
    x = expr(p)
    given = x isa _FieldRead ? x.args[1:1] : x.args[last(_function_result(p, x; asked))]
    Any[v for a in given for v in Iterators.flatten(((a,), (c for f in _closures_in(a) for c in values(_captures(f)))))]
end
# Follows the statements of a body: what each variable can stand for after them (`now`), and what
# each `return` gives, with the arrays behind it.
_follow(x; now=_no_arrays(), asked=(), changed=()) = begin
    to = (; returned=Tuple{Any,_Arrays}[], asked,
        # `u = v` copies where `u` is written into, before or after (functions.jl
        # `_deffun_julia_source_copies`). `changed`: those that a closure writes into. It also copies where
        # `v` is, but an inlined body doesn't tell `v` from another argument that is the same array.
        written=union!(Set{Symbol}(w.name for w in _written_entries(x) if w.index !== nothing), changed))
    _follow!(now, x, to)
    (; to.returned, now)
end
_follow!(now, x, to) = now
_follow!(now, x::StanExpr, to) = _follow!(now, expr(x), to)
_follow!(now, x::Union{Tuple,AbstractVector}, to) = (foreach(s -> _follow!(now, s, to), x); now)
_follow!(now, x::CanonicalExpr, to) = _follow!(now, x.args, to)
_follow!(now, x::CanonicalExpr{Val{:return}}, to) = (push!(to.returned, (only(x.args), _arrays_behind(only(x.args), now; to.asked))); now)
_follow!(now, x::AssignmentExpr, to) = begin
    target, value = x.args
    name = _base_lhs_symbol(target)
    name isa Symbol || return now
    if _entry_index(target) === nothing
        now[name] = name in to.written ? _Arrays() : _arrays_behind(value, now; to.asked)
    elseif target isa StanExpr && !_is_number(target) && (_array_entry(target) !== nothing || _is_comprehension_name(name))
        # An array of vectors keeps the vector `v` itself after `a[1] = v`, and so does `[v for i in 1:n]`.
        kept = _held_inside(_arrays_behind(value, now; to.asked))
        isempty(kept) || (now[name] = union(get(now, name, _Arrays()), kept))
    end
    now
end
# A new value for a variable is an update (`.=`), as `u .= v` is. Other updates give a value.
_follow!(now, x::UpdatingExpr, to) = begin
    name = expr(x.args[1])
    name isa Symbol || return now
    now[name] = head(x) === Symbol(".=") && !(name in to.written) ?
        _arrays_behind(x.args[2], now; to.asked) : _Arrays()
    now
end
# After a branch or a loop, a variable can also be what it was before.
_follow!(now, x::Union{IfExpr,ElseIfExpr}, to) = begin
    before = length(x.args) == 2 ? Any[now] : Any[]
    ends = Any[before; Any[_follow!(copy(now), branch, to) for branch in x.args[2:end]]]
    _join_ends!(now, ends)
end
_follow!(now, x::Union{ForExpr,WhileExpr}, to) = begin
    # Each round can pass an array on to one more variable (`c = b; b = v`).
    while true
        before = copy(now)
        _join_ends!(now, Any[before, _any_round!(_follow!(copy(now), x.args[2], to), x)])
        now == before && return now
    end
end
# After a loop over `i`, what was `a[i]` in a round can be any entry.
_any_round!(now, x) = now
_any_round!(now, x::ForExpr) = begin
    i = _base_lhs_symbol(x.args[1].args[1])
    foreach(name -> now[name] = _any_entry(now[name], i), collect(keys(now)))
    now
end
_any_entry(arrays, i) = _Arrays([(name, map(k -> i in _read_names(k) ? Colon() : k, entry), within) for (name, entry, within) in arrays])
_join_ends!(now, ends) = begin
    for name in union(map(keys, ends)...)
        # A variable without a new value is still itself.
        now[name] = union((get(() -> _Arrays([(name, (), false)]), e, name) for e in ends)...)
    end
    now
end
_either_error(value, changes) = begin
    _call_result(value) === :either || return nothing
    arrays = _arrays_behind(value, _no_arrays())
    i = findfirst(((name, entry),) -> _writes_into(name, entry, _seen_changes(changes)), arrays)
    i === nothing ? nothing : _given_back_message(value, string("`", short_expr(expr(value)), "`"), first(arrays[i]))
end
# What is held of such a call can still be the array, if that has not got a new one (`_note_given_back`).
_note_held_call(value, held, changes; info) = begin
    expr(held) isa Symbol || return held
    given_back, arrays = _trace_field(info, :given_back), _Arrays()
    _any_given(value) do p
        _call_result(p) === :either && append!(arrays, _arrays_behind(p, given_back))
        false
    end
    arrays = _not_replaced(arrays, changes)
    # Both sides of a `?:` can be held in one variable.
    isempty(arrays) || (given_back[expr(held)] = union(get(given_back, expr(held), _Arrays()), arrays))
    held
end
# A new vector in the place of `a[1]` leaves the others of `a[1:2]`.
_not_replaced(arrays, changes) = filter(arrays) do (name, entry)
    several = any(_is_slice, entry)
    !_replaces(name, entry, filter(c -> c.certain && (!several || c.index === nothing), changes))
end
_given_back_message(value, call, name) = begin
    x, plain = expr(value), _plain_local(name)
    given = "A closure or submodel was given "
    _is_comprehension_name(name) && return string(given, "vectors of a comprehension, and one of them is written into before it reads them. ",
        "Julia would read with the write, and Stan code has a copy. Write `1.0 * …` for the vector where it is given, for its value from before the write.")
    _is_comprehension_name(_written_variable(value)) && return string(given, "vectors of a comprehension, and `", plain, "` is written into before it reads them. ",
        "The comprehension has `", plain, "` itself, which Julia would then read with the write. Stan code has a copy. ",
        "Write `1.0 * …` for the vector, in the comprehension or where it is given, for its value from before the write.")
    (_is_group(x) || _is_list_part(x)) && return string(given, "vectors of `", plain, "`, and one of them is written into before it reads them. ",
        "Julia would read with the write, and Stan code has a copy. Give it `1.0 * …` for the values from before the write.")
    string(given, "the result of ", call, ", and `", plain, "` is written into before it reads that. ",
        "The function can give back `", plain, "` itself, which Julia would then read with the write, or a value of its own. ",
        "Stan code can't tell which. Give it `", _holds_vectors(value) ? "[1.0 * …[i] for i in …]" :
            x isa CanonicalExpr && head(x) isa Function && !(x isa _FieldRead) ? string("1.0 * ", nameof(head(x)), "(…)") : "1.0 * …",
        "` for the value from before the write, or `", plain, "` itself.")
end
_is_value(v; asked=()) = _is_whole(v; asked) && _array_entry(v) === nothing && !_is_refused(v) && _call_result(v; asked) === :value
# The closures in a value, and the value once the inlined body that made it has ended. A closure
# reads the variables of the body, and from then on they hold what they got (`_note_given_back`).
_closures_in(v) = ()
_closures_in(v::StanExpr) = expr(v) isa Union{TupleExpr,NamedTupleExpr,KwExpr} ? Iterators.flatten(map(_closures_in, expr(v).args)) : ()
_closures_in(f::StanExpr2{<:types.closure}) = (f,)
_with_ended(v, names; info) = v
_with_ended(v::StanExpr, names; info) = isempty(_closures_in(v)) ? v :
    _trace_stan_expr(remake(expr(v), map(a -> _with_ended(a, names; info), expr(v).args)...), info)
_with_ended(f::StanExpr2{<:types.closure}, names; info) = begin
    cl = type(f).info.value
    captures = copy(cl.captures)
    foreach(k -> captures[k] = _with_ended(captures[k], names; info), collect(keys(captures)))
    ended = Symbol[k for (k, v) in captures if v isa StanExpr && !isdisjoint(_read_names(v), names)]
    _closure_stan_expr(merge(cl, (; captures, given=union(cl.given, ended))))
end
# Whether `test` holds for a part, and `v` with `g(part)` for each.
_any_given(test, v; asked=()) = _is_whole(v; asked) ? test(v) : any(a -> _any_given(test, a; asked), _given_parts(v; asked))
_map_given(g, v; info) = _is_whole(v) ? g(v) : _map_parts(a -> _map_given(g, a; info), v; info)
_map_parts(g, v; info) = _map_parts(g, v, expr(v); info)
_map_parts(g, v, x::CanonicalExpr; info) =
    _trace_stan_expr(remake(x, (x isa KwExpr ? (x.args[1], g(x.args[2])) : map(g, x.args))...), info)
_map_parts(g, f, x; info) = begin
    cl = type(f).info.value
    captures = copy(cl.captures)
    for (n, v) in _given_captures(f)
        captures[n] = g(v)
    end
    _closure_stan_expr(merge(cl, (; captures)))
end
_given_changed(v, changes) = _any_given(a -> _reads_changed(a, changes), v)
_held_before(f::StanExpr2{<:types.closure}, changes; info) = _check_refused(_held_captures(f, changes, Dict{String,Any}(); info))
# Closures that hold the same array still do so afterwards (`held`). In `i > 0 ? a[i] : w`, only the
# case itself can tell whether a side exists, so nothing of a side is read outside the `?:`: what
# has to be copied is held as the whole of it (`around`), and an index with a 1 for the other case.
# So what is held for a side is right only under the conditions that lead to it (`path`).
# A closure with a part that can't be held is never called, so nothing is held for it.
_held_captures(v, changes, held; info, around=nothing, guard=identity, path="") = begin
    _given_changed(v, changes) && !_any_given(_is_refused, v) || return v
    _is_whole(v) && return get!(held, string(expr(v) isa Symbol ? "" : path, _template_key(v))) do
        why = _one_array_error(v, changes)
        why === nothing || return _refused(v, why)
        _note_held_call(v, around === nothing || expr(v) isa Symbol ? _held_before(_with_declared_sizes(v; info), changes; info) :
            _held_place(v, changes; info, guard), changes; info)
    end
    v isa StanExpr{<:TernaryExpr} || return _map_parts(a -> _held_captures(a, changes, held; info, around, guard, path), v; info)
    x, whole = expr(v), something(around, v)
    cond = x.args[1]
    side(k) = begin
        a, there = x.args[k], string(path, k == 2 ? "if " : "unless ", _template_key(cond), ": ")
        # What is read only where this side is chosen, and `other` elsewhere.
        here(i, other=_literal_expr(1)) = begin
            only_here = _trace_stan_expr(k == 2 ? remake(x, cond, i, other) : remake(x, cond, other, i), info)
            guard === identity ? only_here : guard(only_here, other)
        end
        _is_copied(a, changes) && _with_side_sizes(a; info) !== nothing ||
            return _held_captures(a, changes, held; info, around=whole, guard=here, path=there)
        whys = Any[]
        _any_given(b -> (why = _one_array_error(b, changes); why === nothing || push!(whys, why); false), a)
        isempty(whys) || return _refused(a, first(whys))
        sized = _with_side_sizes(whole; info)
        filler = sized === nothing ? _side_filler(a; info) : nothing
        hold(value) = _hold_source(_with_declared_sizes(value; info); info)
        _note_held_call(a, filler === nothing ? get!(() -> hold(something(sized, whole)), held, _template_key(whole)) :
            get!(() -> hold(here(a, filler)), held, string(there, "filled ", _template_key(a))), changes; info)
    end
    sides = side(2), side(3)
    _trace_stan_expr(remake(x, _reads_changed(cond, changes) ? _hold_source(guard(cond); info) : cond, sides...), info)
end
# `w[i:j]` is empty where `j` is below `i`, and a variable can't be declared with a size below 0.
_with_declared_sizes(v; info) = v
_with_declared_sizes(v::StanExpr{<:CanonicalExpr}; info) = begin
    T = type(v)
    StanExpr(expr(v), StanType(center_type(T), map(n -> _declared_size(n; info), stan_size(T)), T.info))
end
_declared_size(n; info) = n
_declared_size(n::StanExpr; info) = _declared_size(n, expr(n); info)
_declared_size(n, x; info) = n
_declared_size(n, x::TernaryExpr; info) = _trace_stan_expr(remake(x, x.args[1], map(m -> _declared_size(m; info), x.args[2:3])...), info)
_declared_size(n, x::CanonicalExpr; info) = _size_of_parameter(n, x; info)
_declared_size(n, x::CanonicalExpr{<:Union{typeof(+),typeof(-)}}; info) =
    something(_literal_size(n), -1) >= 0 ? n : _none_below_zero(_size_of_parameter(n, x; info); info)
# Stan's `max(0, n)` doesn't compile where `n` comes from the length of an array.
_none_below_zero(n; info) = _trace_stan_expr(CanonicalExpr(:ternary, _trace_stan_call(>, n, _literal_expr(0); info), n, _literal_expr(0)), info)
# In a model, a size can't even read the length of a parameter, so that is written as it was declared,
# unless a variable in there can have changed since. A loop may read the length.
_size_of_parameter(n; info) = n
_size_of_parameter(n::StanExpr; info) = _size_of_parameter(n, expr(n); info)
_size_of_parameter(n, x; info) = n
_size_of_parameter(n, x::CanonicalExpr{<:Union{typeof(+),typeof(-)}}; info) =
    _trace_stan_expr(remake(x, map(m -> _size_of_parameter(m; info), x.args)...), info)
_size_of_parameter(n, x::CanonicalExpr; info) = begin
    _is_size_call(x) && nameof(head(x)) in (:length, :num_elements) && _is_model_decl_scope(info) &&
        qual(x.args[1]) != :data && stan_ndim(type(x.args[1])) == 1 || return n
    declared = only(stan_size(type(x.args[1])))
    all(n -> !_is_inline_local_name(n) || !_in_compiler_loop(info) && !_is_reassigned(n; info), _read_names(declared)) ? declared : n
end
_literal_size(n) = nothing
_literal_size(n::Integer) = n
_literal_size(n::StanExpr) = _literal_size(expr(n))
_literal_size(x::CanonicalExpr{<:Union{typeof(+),typeof(-)}}) = (a = map(_literal_size, x.args); any(isnothing, a) ? nothing : head(x)(a...))
# `c ? w[1:2] : u` has the size of the side that is chosen, and its type has that of the first one.
# `nothing` where that can't be declared: in a model, a size can't depend on a parameter.
_with_side_sizes(v; info) = v
_with_side_sizes(v::StanExpr{<:TernaryExpr}; info) = begin
    x = expr(v)
    sides = map(s -> _with_side_sizes(s; info), x.args[2:3])
    any(isnothing, sides) && return nothing
    a, b = map(s -> stan_size(type(s)), sides)
    length(a) == length(b) || return v
    _same_sizes(map(type, sides)...) && return v
    _is_model_decl_scope(info) && qual(x.args[1]) != :data && return nothing
    size = map((m, n) -> _template_key(m) == _template_key(n) ? m : _trace_stan_expr(remake(x, x.args[1], m, n), info), a, b)
    StanExpr(x, StanType(center_type(type(v)), size, type(v).info))
end
# Then each side is held for itself, with zeros of its size where the other one is chosen. Without
# them (`nothing`), both get the size of the first side, as in `z = c ? w[1:2] : u`, and Stan stops
# where the other one has another size.
_side_filler(a; info) = begin
    T = type(a)
    f = center_type(T) === types.vector ? rep_vector : center_type(T) === types.row_vector ? rep_row_vector :
        center_type(T) === types.matrix ? rep_matrix : nothing
    f === nothing || l_ndim(T) != 0 ? nothing : _trace_stan_call(f, _literal_expr(0.0), map(n -> _declared_size(n; info), stan_size(T))...; info)
end
# Whether something in a side is copied that only exists where that side is chosen.
_is_copied(a, changes) = _is_whole(a) ? _reads_changed(a, changes) && !(expr(a) isa Symbol) &&
        (entry = _array_entry(a); entry === nothing || _replaces(a, entry, changes)) :
    any(b -> _is_copied(b, changes), a isa StanExpr{<:TernaryExpr} ? expr(a).args[2:3] : _given_parts(a))
# What a closure or submodel was given and Stan code can't hold. Report it only on a read.
struct _Refused
    why::String
end
_refused(v, why) = StanExpr(_Refused(why), type(v))
_check_refused(v) = v
_check_refused(v::StanExpr) = (_any_given(_check_part, v); v)
_is_refused(v) = v isa StanExpr && expr(v) isa _Refused
_check_part(v) = _is_refused(v) && error(expr(v).why)
_forward_called(trace, f::StanExpr2{<:types.closure}; info) = begin
    called = Any[_check_refused(f)]
    traced = _trace_after!(trace, (_, value, changes) -> _held_before(value, changes; info), called; info)
    only(called), traced
end
_same_closure(f, g) = false
_same_closure(f::StanExpr2{<:types.closure}, g::StanExpr2{<:types.closure}) = type(f).info.value.id == type(g).info.value.id
_holds_given(f) = false
_holds_given(f::StanExpr2{<:types.closure}) = !isempty(get(type(f).info.value, :given, ())) || any(((_, v),) -> _holds_given(v), _given_captures(f))
# The closure's qual must reflect its captures' quals — at any HOF
# call site, `stan_expr(::CanonicalExpr)` computes its qual via
# `maximum(qual, x.args)`, which decides which Stan block the call
# lands in. A closure that captures a parameter (e.g. `shift`) must
# therefore *itself* be parameter-qual so the surrounding call routes
# to `transformed parameters` / `model` / `generated quantities`,
# not `transformed data`.
_closure_stan_expr(record) = StanExpr(record, StanType(
    types.closure; value=record, qual=maximum(qual, values(record.captures); init=:data)
))
# A closure reads the variables that it captures (`_split_model`).
_read_entries!(acc, x::StanExpr2{<:types.closure}) = _read_entries!(acc, Tuple(values(type(x).info.value.captures)))
_uses_model_local(x::StanExpr2{<:types.closure}, names) = _uses_model_local(Tuple(values(type(x).info.value.captures)), names)

# A call whose head is a closure StanExpr: pull the record off the head's
# StanType and feed `expand_inline!` directly. Same machinery as
# `@deffun @inline` UDFs — the closure record just lives in the StanExpr
# rather than in an `inline_body_by_head(::typeof(f), ::CanonicalExpr{<:typeof(f)})`
# method.
inline_body_by_head(::StanExpr2{<:types.closure}, x::CanonicalExpr{<:StanExpr2{<:types.closure}}) = type(head(x)).info.value

# --- Captures as parameters of a Stan function ---
# A Stan function reads nothing but its parameters, so a definition that receives
# a closure takes the closure's captures as parameters (`func_args`), and a call
# passes their values (`expand_call_args`). Inside the definition a capture is
# that parameter. Its name and its sizes where the closure was written mean
# nothing there: the callee may use the same names for its own arguments, sizes
# and locals (snag `closure-capture-cc03b368`), and a submodel's `s` is `q_s` in
# the model. `_capture_parameters` rebinds the closures a definition receives
# accordingly, and a closure the definition hands on carries its parameters.

# The captures of `f` in parameter order, by identity. A captured closure stands
# for its own captures, and a value Stan never sees (a function, a type token)
# takes no parameter. One variable is one parameter however many closures capture
# it. It is identified by its name and the value it stands for, because two
# scopes may each have an `s`.
_capture_id(name, v) = (name, _template_key(v))
_collect_captures!(acc, f::StanExpr2{<:types.closure}) = begin
    for (name, v) in pairs(type(f).info.value.captures)
        _collect_capture!(acc, name, v)
    end
    acc
end
_collect_capture!(acc, name, v) =
    (_check_part(v); always_inline(v) || get!(acc, _capture_id(name, v), v); nothing)
_collect_capture!(acc, name, f::StanExpr2{<:types.closure}) = (_collect_captures!(acc, f); nothing)
_captures(f) = _collect_captures!(OrderedDict{Tuple{Symbol,String},Any}(), f)
# `f` with `g(id, value)` in place of each of those captures.
_map_captures(g, f::StanExpr2{<:types.closure}) = begin
    cl = type(f).info.value
    captures = OrderedDict{Symbol,Any}(
        name => _map_capture(g, name, v) for (name, v) in pairs(cl.captures))
    _closure_stan_expr(merge(cl, (; captures)))
end
_map_capture(g, name, v) = always_inline(v) ? anon_expr(name, v) : g(_capture_id(name, v), v)
_map_capture(g, name, f::StanExpr2{<:types.closure}) = _map_captures(g, f)

# `g = v -> begin out = 2.0 * v; out end; out = g(x)`: in Julia `g` assigns the function's `out`,
# which has no value yet where `g` is written. Until it gets one, only `g` can read what it
# assigns, so a call before that has a variable of its own (`_own_later_names`). Where the
# function's code reads `g` afterwards, `g` captures `out` as any other variable. A function
# that receives `g` has no such variable.
_with_later_values(f; info) = f
_with_later_values(f::StanExpr2{<:types.closure}; info) = begin
    cl = type(f).info.value
    later = get(cl, :later, Symbol[])
    found = filter(in(keys(info)), later)
    captured = [name => _with_later_values(v; info) for (name, v) in pairs(cl.captures)]
    isempty(found) && all(((name, v),) -> v === cl.captures[name], captured) && return f
    captures = OrderedDict{Symbol,Any}(captured)
    foreach(n -> captures[n] = info[n], found)
    _closure_stan_expr(merge(cl, (; captures, later=setdiff(later, found))))
end
# Whether a body can read `name` before it assigns or declares it.
_reads_first(body, name) = begin
    for s in _block_statements(body)
        s isa LineNumberNode && continue
        Meta.isexpr(s, :(::), 2) && s.args[1] === name && return false
        any(b -> _reads_first(b, name), _closure_bodies!([], s, name)) && return true
        use = _liveness(canonical(_without_closures(s)), name)
        use === :none || return use === :read
    end
    false
end
# The closures in a statement that can read `name`, each with `outer(name)` as the plain name.
_closure_bodies!(found, x, name) = found
_closure_bodies!(found, x::Expr, name) = begin
    x.head in (:quote, :inert) && return found
    if x.head === :->
        name in _syntax_names(x.args[1]) || push!(found, _own_later_names(x.args[2], (name,)))
    else
        foreach(a -> _closure_bodies!(found, a, name), x.args)
    end
    found
end
_without_closures(x) = x
_without_closures(x::Expr) = x.head === :-> ? 0 : Expr(x.head, map(_without_closures, x.args)...)
_own_later_names(x, later) = x
_own_later_names(x::Expr, later) = isempty(later) || x.head === :-> ? x :
    x.head === :outer && only(x.args) in later ? only(x.args) : Expr(x.head, map(a -> _own_later_names(a, later), x.args)...)

# The closures among a definition's arguments, in order, a vararg pack's included.
_closure_arguments!(acc, x) = acc
_closure_arguments!(acc, f::StanExpr2{<:types.closure}) = push!(acc, f)
_closure_arguments!(acc, xs::Union{Tuple,NamedTuple}) =
    (for x in xs; _closure_arguments!(acc, x); end; acc)

# `base`, or `base_1`, `base_2`, … when that name is taken. Takes the result.
_fresh_name!(base, taken) = begin
    name = base
    i = 1
    while name in taken
        name = Symbol(base, :_, i)
        i += 1
    end
    push!(taken, name)
    name
end

# The arguments of a definition with each closure's captures replaced by the
# parameters they become there. `body` is the source of the definition: a name it
# mentions is an argument, a size, a local or a function it calls, and no
# parameter may take it. Any other capture keeps its name.
_capture_parameters(args::NamedTuple, body) = begin
    closures = _closure_arguments!([], args)
    isempty(closures) && return args
    captures = OrderedDict{Tuple{Symbol,String},Any}()
    foreach(f -> _collect_captures!(captures, f), closures)
    isempty(captures) && return args
    taken = Set{Symbol}()
    for (name, v) in pairs(args)
        push!(taken, name)
        # A vararg pack `args...` is emitted as `args1`, `args2`, ….
        v isa Tuple && union!(taken, (Symbol(name, i) for i in eachindex(v)))
    end
    _syntax_names!(taken, body)
    params = Dict(id => _fresh_name!(first(id), taken) for id in keys(captures))
    # A size that is itself captured (`v -> rep_vector(v, n) + w` with
    # `w::vector[n]`) is read from its parameter.
    sizes = Dict{String,Any}(last(id) => _captured(params[id], type(v)) for (id, v) in captures)
    rebind(id, v) = _captured(params[id], _parameter_type(type(v), params[id], sizes, taken))
    map(x -> _rebind_closures(rebind, x), args)
end
_rebind_closures(g, x) = x
_rebind_closures(g, f::StanExpr2{<:types.closure}) = _map_captures(g, f)
_rebind_closures(g, xs::Tuple) = map(x -> _rebind_closures(g, x), xs)

# The type of a capture as a parameter `ref`. Its sizes are expressions of the
# scope it was captured in. Each becomes one the definition can read, the same
# for equal sizes: a named one keeps its name if that is free, and
# `_capture_dim_binds` (functions.jl) binds it. A literal stays.
_parameter_type(T::StanType, ref, sizes, taken; named=true) = begin
    ct, nd = center_type(T), stan_ndim(T)
    new = Any[_parameter_size(s, sizes) do e
        named && e isa Symbol ? _fresh_name!(e, taken) :
            string("dims(", _stan_reference(ref), ")[", stan_dim_index(ct, nd, i), "]")
    end for (i, s) in enumerate(stan_size(T))]
    fields = get(info(T), :arg_types, nothing)
    fields === nothing && return remake(T, new...)
    field(i) = _parameter_type(
        fields[i], _tuple_component_access(ref, T, i), sizes, taken; named=false)
    arg_types = map(field, Tuple(1:length(fields)))
    remake(T, new...; arg_types = fields isa NamedTuple ? NamedTuple{keys(fields)}(arg_types) : arg_types)
end
_parameter_size(f, s, sizes) = begin
    e = s isa StanExpr ? expr(s) : s
    e isa Integer ? s : get!(() -> _captured(f(e), StanType(types.int)), sizes, _template_key(s))
end
# How a size computed from captures relates to the definition's own sizes is not
# known there, so a typed assignment leaves that comparison to Stan, which makes
# it at run time (`_typed_assignment_dim_matches`, forward.jl).
_captured(e, T) = StanExpr(e, remake(T; captured=true))
_is_captured(x) = false
_is_captured(x::StanExpr) = get(info(type(x)), :captured, false) || _is_captured(expr(x))
_is_captured(x::CanonicalExpr) = any(_is_captured, x.args)

# --- Custom types via `@usertype` (tagged ntups) ---

# `Foo(field_values...)`: dispatch on `tokenof{<:usertype}` head. Build a
# tagged ntup-shaped StanType whose `arg_types` named tuple matches the
# Julia struct's `fieldnames` paired with the call args' types.
tracetype_by_head(::StanExpr2{<:types.tokenof{<:types.usertype}}, x::CanonicalExpr{<:StanExpr2{<:types.tokenof{<:types.usertype}}}) = begin
    T = type(head(x)).info.value
    fields = fieldnames(T)
    length(fields) == length(x.args) || error(
        "$T constructor expects $(length(fields)) field(s) " *
        "($(join(fields, ", "))), got $(length(x.args))."
    )
    StanType(T; arg_types=(;[fields[i] => type(x.args[i]) for i in eachindex(fields)]...))
end

# Stan-side render of a usertype constructor call: emit a positional Stan
# tuple literal, mirroring how `(;a, b)` named-tuple literals render. The
# usertype's nominal tag is *Julia-side only* — Stan sees a plain
# `tuple(T1, T2, ...)` value. With one field these parentheses already emit
# the field itself, matching the storage type (`_tuple_storage_type`).
Base.show(io::IO, x::CanonicalExpr{<:StanExpr2{<:types.tokenof{<:types.usertype}}}) =
    autoprint(io, "(", Join(x.args, ", "), ")")

"""
    @usertype struct RaggedVector
        mem  :: vector
        ends :: int[]
    end

Declare a custom Stan-renderable record type. Lowers to a real Julia
`struct` whose abstract supertype is
`StanBlocks.stan.types.usertype` (added automatically); field type
annotations are SLIC types and are kept only for documentation —
fields are stored as `Any` so plain Julia construction works for
data plumbing. Method dispatch on the type tag (`Base.length(r::RaggedVector)`)
works via standard Julia. Stan-side, records with multiple fields render as
positional tuples; a one-field record uses its field's representation.
Field access (`r.mem`) reuses the existing `ntup` tracing machinery.
"""
macro usertype(struct_def)
    Meta.isexpr(struct_def, :struct) || error(
        "@usertype: expected `struct ... end`, got `\$struct_def`."
    )
    is_mutable, sig, body = struct_def.args
    is_mutable && error("@usertype: mutable structs not supported.")

    typename, supertype = _usertype_sig(sig)

    # SLIC field type annotations are not real Julia types — strip them so
    # the lowered struct accepts any Julia value at those slots (we only
    # construct via SLIC tracing, which never hits the real constructor).
    new_body_args = Any[_usertype_field(stmt, typename) for stmt in body.args]
    new_body = Expr(:block, new_body_args...)
    new_sig  = :($typename <: $supertype)
    _slic_definition_expr(__module__, Expr(:block, Expr(:struct, false, new_sig, new_body), typename))
end

# `@usertype` type signature → (typename, supertype). Default supertype is the
# generic SLIC `usertype` tag.
_usertype_sig(sig::Symbol) = (sig, :($StanBlocks.stan.types.usertype))
function _usertype_sig(sig::Expr)
    Meta.isexpr(sig, :<:) && sig.args[1] isa Symbol ||
        error("@usertype: type signature must be `Foo` or `Foo <: SomeType`, got `$sig`.")
    (sig.args[1], sig.args[2])
end
_usertype_sig(sig) =
    error("@usertype: type signature must be `Foo` or `Foo <: SomeType`, got `$sig`.")

# `@usertype` field statement → bare field name (or LineNumberNode passed through).
_usertype_field(stmt::LineNumberNode, _) = stmt
_usertype_field(stmt::Symbol, _) = stmt
function _usertype_field(stmt::Expr, typename)
    Meta.isexpr(stmt, :(::)) && stmt.args[1] isa Symbol ||
        error("@usertype $typename: each field must be `name :: type` or `name`, got `$stmt`.")
    stmt.args[1]
end
_usertype_field(stmt, typename) =
    error("@usertype $typename: each field must be `name :: type` or `name`, got `$stmt`.")

# Phase 2-deeper: closure passed directly to a Stan builtin (no SLIC UDF
# to inline into) gets lifted to a top-level Stan function. The builtin's
# `fetch_functions!` specialisation builds a `CanonicalExpr(closure, params...,
# captures...)` shape that this `fundef` consumes — matching what a
# `@deffun` UDF would consume but with the closure StanExpr at head and
# the captures (`_closure_captures`) appended as trailing positional args.
fundef_by_head(::StanExpr2{<:types.closure}, x::CanonicalExpr{<:StanExpr2{<:types.closure}}) = _fundef(x, nothing)
_fundef_by_head(::StanExpr2{<:types.closure}, x::CanonicalExpr{<:StanExpr2{<:types.closure}}, context) = begin
    cl = type(head(x)).info.value
    arg_names = collect(cl.arg_names)
    captures = _captures(head(x))
    n_total = length(arg_names) + length(captures)
    @assert length(x.args) >= n_total "fundef(closure): expected ≥ $n_total args (params + captures), got $(length(x.args))."

    # Anonymise the call args (mirrors the `anon_deconstruct` path used
    # by `@deffun`-registered fundefs) so the body emits Stan code with
    # the function's parameter names rather than caller-side expressions.
    # The body reads a capture by its own name, so only the captures of a
    # captured closure can need another one.
    taken = setdiff!(union!(_syntax_names(cl.body), arg_names), keys(cl.captures))
    params = Dict(id => _fresh_name!(first(id), taken) for id in keys(captures))
    body_captures = type(_map_captures((id, v) -> anon_expr(params[id], v), head(x))).info.value.captures
    args_nt = anon_info((;
        (name => x.args[i] for (i, name) in enumerate(arg_names))...,
        (params[id] => v for (id, v) in captures)...))
    info = OrderedDict{Symbol,Any}(name => args_nt[name] for name in arg_names)
    merge!(info, body_captures)
    _attach_trace_context!(info, context)
    info[:__mod__] = cl.mod

    body = _own_later_names(_without_owned!(Any[], cl.body), get(cl, :later, ()))
    foreach(n -> _outer_refusal(n, "Stan can't do that in a closure that a function such as a solver calls"),
        _changes_outside(body, cl.arg_names))
    body_with_return = ensure_xreturn(body)
    body_block = forward!(canonical(body_with_return); info)
    rv_type = type(info[RV_NAME])

    StanFunction3(
        "// lifted closure (id $(cl.id))\n",
        rv_type,
        head(x),
        args_nt,
        [body_block],
    )
end

# `f = (x) -> body` and `h = square` bind the *function StanExpr verbatim* into
# `info`: the regular `AssignmentExpr{Symbol,<:StanExpr}` path replaces `expr`
# with the bound name and wipes `info.value=missing`, which would destroy the
# closure record or the function a token calls, and would declare a Stan
# variable Stan cannot hold. A function value lives entirely in trace state, so
# `h` then reads exactly as the function or lambda it names; emit no Stan-side
# statement (returning `nothing` makes `forward!(::BlockExpr)` skip it via
# `_is_inert_block_stmt`). Before 0.2.115 an alias of a named function took the
# regular path and failed to transpile, called directly or captured by a closure
# (todo `14g69y5`).
forward!(x::AssignmentExpr{Symbol,<:StanExpr2{<:Union{types.func,types.closure}}}; info) = begin
    name, rhs = x.args
    _keeps_given(name; info) && return nothing
    name in keys(info) && error(
        "`$name = …`: rebinding `$name` to a function is not supported — a function or closure ",
        "bound to a name is a SLIC-side compile-time alias, not a Stan variable. Bind it to a new name."
    )
    info[name] = rhs
    _holds_given(rhs) && _note_closure!(name; info)
    nothing
end
_is_inert_block_stmt(::Nothing) = true

# `slic_macroexpand` and the user-facing macros must exist before
# `include("builtin.jl")`, which uses `@deffun` extensively at load time.
const _SLIC_RESERVED_MACROS = (
    Symbol("@doc"), Symbol("@lpxf"), Symbol("@lhs"), Symbol("@inline"),
    Symbol("@juliacompat"), Symbol("@stanonly"),
    # Annotated top-level model loops; `canonical` (tracing.jl) turns them into
    # `:plate_loop` / `:scan_block` nodes with a RAW body for the inliner.
    Symbol("@plate"), Symbol("@scan"),
)

# A call `f(x)` becomes an expression with `f` as its head, which is where a body's syntax
# has its own names. A function of one of these names was taken for syntax: `vect(x)` came
# out as `[x]'`. Such a callee is written with its module here, where that is known. A
# name the body binds itself stays as it is.
const _SYNTAX_HEADS = (
    :kw, :vect, :braces, :call, :ref, :block, :parameters, :comprehension, :macrocall, :nt, :ternary,
    :plate_loop, :scan_block, :scan_setup_plate, :scan_slice_step, :scan_lag_read,
)
# So is a function that `@deffun` defines under a name of Stan's: the author's calls mean it
# (decision `0osud4e`), and those that the lowering writes by that name mean Stan's.
_own_callees(mod::Module, x, definitions, arguments=()) = begin
    Base.moduleroot(mod) === Base.moduleroot(@__MODULE__) && return x
    own = definitions ? _own_names(x, mod) : ()
    definitions ? _warn_late_own(mod, x, own) : _note_model_calls!(mod, x, arguments)
    owned(f; reject=false) = f in own || _own_deffun(f, mod; reject) !== nothing
    # An `@inline` function can give a function back. The others give a value.
    value(f) = f in own ? false : (g = _own_deffun(f, mod; reject=false)) !== nothing ? !_has_inline_body(g) : _is_known_name(f) ||
        _module_binds(mod, f) && (g = _module_global(mod, f)) isa Function && udf_backed(g) && !_has_inline_body(g)
    outside(f) = definitions && owned(f) ? :function : :unknown
    _change_callees(x; value, outside, inside=!definitions && !_is_definition(x)) do f, kind
        owned(f; reject=kind === :value) || return f in _SYNTAX_HEADS && kind === :value ? GlobalRef(mod, f) : f
        GlobalRef(mod, f)
    end
end
# A function that is defined before one's own `square` has Stan's in its body for good, where
# plain Julia would call one's own. For each module, Stan's functions that its definitions call.
const _STAN_CALLS = IdDict{Module,Dict{Any,Set{Symbol}}}()
_warn_late_own(mod, x, own) = begin
    calls = get!(Dict{Any,Set{Symbol}}, _STAN_CALLS, mod)
    _note_stan_calls!(calls, mod, x, own)
    for f in own
        before = [signature for (signature, called) in calls if f in called]
        isempty(before) && continue
        foreach(signature -> delete!(calls[signature], f), before)
        callers = join(sort!(unique(signature === :model ? "a model" : string("`", only(_signature_name!(Set{Symbol}(), signature)), "`") for signature in before)), ", ")
        @warn string("`", f, "` is defined after ", callers, ", where a call of `", f, "` means Stan's function. Define `", f,
            "` first if yours is meant there.") _module = mod _file = nothing _line = nothing
    end
end
_note_stan_calls!(calls, mod, x, own) = nothing
_note_stan_calls!(calls, mod, x::Expr, own) = begin
    x.head in (:block, :macrocall) && return foreach(a -> _note_stan_calls!(calls, mod, a, own), x.args)
    _is_definition(x) && !isempty(_signature_name!(Set{Symbol}(), x.args[1])) || return
    called = calls[x.args[1]] = Set{Symbol}()
    _add_stan_calls!(called, mod, x, own)
end
_note_model_calls!(mod, x, arguments) =
    _add_stan_calls!(get!(Set{Symbol}, get!(Dict{Any,Set{Symbol}}, _STAN_CALLS, mod), :model), mod, x, (), arguments)
_add_stan_calls!(called, mod, x, own, arguments=()) = _change_callees(x; arguments) do f, kind
    kind === :value && _is_known_name(f) && !(f in own) && _own_deffun(f, mod) === nothing && push!(called, f)
    f
end
# The functions among the definitions in `x` that are the module's own under a name of
# StanBlocks': not those that add a method to an imported one.
_own_names(x, mod) = Set{Symbol}()
_own_names(x::Expr, mod::Module) = begin
    names = Set{Symbol}()
    Base.moduleroot(mod) === Base.moduleroot(@__MODULE__) || _defined_names!(names, x)
    filter!(f -> _is_known_name(f) && !(_imports_name(mod, f) && getproperty(mod, f) === getproperty(builtin, f)), names)
end
_defined_names!(names, x) = names
_defined_names!(names, x::Expr) = begin
    x.head in (:block, :macrocall) && foreach(a -> _defined_names!(names, a), x.args)
    _is_definition(x) && _signature_name!(names, x.args[1])
    names
end
_signature_name!(names, x) = names
_signature_name!(names, x::Expr) = x.head === :call ? (x.args[1] isa Symbol ? push!(names, x.args[1]) : names) : _signature_name!(names, x.args[1])
# `change(f, kind)` for each callee `f` in `x`, unless it is a variable that holds a function.
# `held` tells what the names that are bound where `x` stands hold: a `:function`, a `:value`, which
# is none, so that a call of the name means the function outside, or something `:unknown`. As in
# Julia, what a statement assigns holds for those after it, and what a loop's body assigns to a new
# name for that round alone. A closure reads what the function around it assigns later, too (`later`).
#
# `value(f)`: whether a call of `f` gives a value. `outside(name)`: what a name holds that is bound
# outside. `inside`: whether `x` is a body, so that a definition in it is a local function.
# `signature`: whether it is one. There, a call of an argument means what is given for it.
_change_callees(change, x; value=_ -> true, outside=_ -> :unknown, inside=true, arguments=()) = begin
    to = (; change, value, outside, inside, signature=false, later=Dict{Symbol,Symbol}())
    held = Dict{Symbol,Symbol}()
    foreach(a -> _hold_argument!(held, a), arguments)
    inside ? _change_body(to, x, held) : _change_callees(to, x, held)
end
# What is known of the names that `x` mentions. Nothing else is looked up in `x`, and a copy of all
# names for each closure, loop or assignment of a body would cost the square of its length.
_held_in(x, held) = Dict{Symbol,Symbol}(n => held[n] for n in _syntax_names(x) if haskey(held, n))
_change_body(to, x, held) = _change_callees((; to..., inside=true, signature=false, later=_assigned_names!(copy(held), x, to)), x, held)
_change_callees(to, x, held) = x
_change_callees(to, x::Expr, held) = begin
    recur(a, held=held) = _change_callees(to, a, held)
    # `break` and an empty block have no parts.
    (x.head in (:quote, :inert) || isempty(x.args)) && return x
    if _is_function(x)
        _is_definition(x) && to.inside && _hold_definition!(held, x)
        inner = mergewith(_either_kind, _held_in(x, to.later), _held_in(x, held))
        # The function that is defined here keeps its name.
        signature = _is_definition(x) ? _change_signature(to, x.args[1], inner) : _change_arguments(to, x.args[1], inner)
        return Expr(x.head, signature, _change_body(to, x.args[2], inner))
    elseif x.head in (:for, :while, :let) && length(x.args) == 2
        return _change_loop(to, x, held)
    elseif x.head === :generator
        # Julia works out each source outside. The condition and the entry are inside.
        inner = _held_in(x, held)
        source(s) = Meta.isexpr(s, :(=), 2) ? (rhs = recur(s.args[2]); _hold_entry!(inner, s, held, to); Expr(:(=), s.args[1], rhs)) :
            Meta.isexpr(s, :filter) ? (sources = map(source, s.args[2:end]); Expr(:filter, recur(s.args[1], inner), sources...)) : recur(s)
        sources = map(source, x.args[2:end])
        return Expr(:generator, recur(x.args[1], inner), sources...)
    elseif x.head in (:if, :elseif)
        condition = recur(x.args[1])
        before = _held_in(x, held)
        branches = [copy(before) for _ in x.args[2:end]]
        args = map(recur, x.args[2:end], branches)
        length(branches) == 1 && push!(branches, before)
        merge!(held, mergewith(_either_kind, branches...))
        return Expr(x.head, condition, args...)
    elseif x.head === :(=) && length(x.args) == 2
        rhs, target = recur(x.args[2]), recur(x.args[1])
        _hold!(held, x.args[1], x.args[2], to)
        return Expr(:(=), target, rhs)
    elseif x.head === :tuple
        return Expr(:tuple, (Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], recur(a.args[2])) : recur(a) for a in x.args)...)
    elseif x.head === :call && x.args[1] === :~ && length(x.args) == 3
        target, family = recur(x.args[2]), _change_family(to, x.args[3], held)
        _hold!(held, x.args[2], x.args[3], to)
        return Expr(:call, :~, target, family)
    elseif x.head === :do && Meta.isexpr(x.args[1], :call) && get(held, x.args[1].args[1], :value) === :unknown
        # `sd(x) do v … end` is `sd(v -> …, x)`.
        f, args... = x.args[1].args
        n = count(a -> Meta.isexpr(a, :parameters), args)
        return recur(Expr(:call, f, args[1:n]..., x.args[2], args[n+1:end]...))
    end
    called = (x.head === :call || _is_dotted_call(x)) && x.args[1] isa Symbol
    kind = called ? get(held, x.args[1], :value) : :function
    slot = kind === :function ? 0 : _family_place(x)
    callee = !called ? recur(x.args[1]) : kind === :function || kind === :unknown && to.signature ? x.args[1] : to.change(x.args[1], kind)
    args = Any[i == slot ? _change_family(to, a, held) : recur(a) for (i, a) in Iterators.drop(enumerate(x.args), 1)]
    # `sd::real` declares a value.
    x.head === :(::) && length(x.args) == 2 && x.args[1] isa Symbol && _type_kind(x.args[2]) === :value && (held[x.args[1]] = :value)
    kind === :unknown && callee isa GlobalRef ? _held_or_own_call(x.head, x.args[1], callee, args) : Expr(x.head, callee, args...)
end
# The names from outside that the body assigns hold the new value in the next round and afterwards.
_change_loop(to, x, held) = begin
    recur(a, held) = _change_callees(to, a, held)
    inner, own = _held_in(x, held), Set{Symbol}()
    header = x.args[1]
    if x.head !== :while
        entry(s) = Meta.isexpr(s, :(=), 2) ? begin
            rhs = recur(s.args[2], inner)
            x.head === :for ? _hold_entry!(inner, s, copy(inner), to) : _hold!(inner, s.args[1], s.args[2], to)
            _binding_names!(own, s.args[1])
            Expr(:(=), s.args[1], rhs)
        end : recur(s, inner)
        header = Meta.isexpr(header, :block) ? Expr(:block, map(entry, header.args)...) : entry(header)
    end
    later = _assigned_names!(copy(inner), x.args[2], to)
    x.head === :let || foreach(name -> name in own || (inner[name] = later[name]), collect(keys(inner)))
    x.head === :while && (header = recur(header, inner))
    body = _change_callees((; to..., later=mergewith(_either_kind, _held_in(x, to.later), later)), x.args[2], inner)
    foreach(((name, kind),) -> name in own || !haskey(held, name) || (held[name] = kind), x.head === :let ? inner : later)
    Expr(x.head, header, body)
end
_either_kind(a, b) = a === b ? a : :unknown
# What `f[1]` or `f.a` holds.
_entry_kind(kind) = kind === :value ? :value : :unknown
_type_kind(x) = begin
    root = Meta.isexpr(x, :ref) ? x.args[1] : x
    root in (:func, :closure) ? :function : root isa Symbol && root !== :anything && isdefined(types, root) ? :value : :unknown
end
# What a name holds once `x` is assigned to it.
_held_kind(x, held, to) = :value
_held_kind(x::Symbol, held, to) = get(() -> to.outside(x), held, x)
_held_kind(x::Expr, held, to) = begin
    isempty(x.args) && return :value
    recur(a) = _held_kind(a, held, to)
    f = x.args[1]
    if x.head in (:->, :function)
        :function
    elseif x.head in (:if, :elseif) && length(x.args) == 3
        _either_kind(recur(x.args[2]), recur(x.args[3]))
    elseif x.head in (:block, :let)
        inner = _held_in(x, held)
        foreach(a -> _assigned_names!(inner, a, to), x.args)
        _held_kind(x.args[end], inner, to)
    elseif x.head in (:(=), :kw)
        recur(x.args[end])
    elseif x.head === :(::)
        (kind = _type_kind(x.args[end])) === :unknown ? recur(f) : kind
    elseif x.head in (:tuple, :parameters, :vect, :...)
        all(a -> recur(a) === :value, x.args) ? :value : :unknown
    elseif x.head in (:ref, :.) && !_is_dotted_call(x)
        _entry_kind(recur(f))
    elseif x.head === :call
        f === :∘ ? :function : f isa Symbol && get(held, f, :value) === :value && (Base.isoperator(f) || to.value(f)) ? :value : :unknown
    else
        x.head === :macrocall ? :unknown : :value
    end
end
_hold!(held, target, x, to) = held
_hold!(held, target::Symbol, x, to) = (held[target] = _held_kind(x, held, to); held)
_hold!(held, target::Expr, x, to) = begin
    if target.head === :(::) && target.args[1] isa Symbol
        kind = _type_kind(target.args[end])
        held[target.args[1]] = kind === :unknown ? _held_kind(x, held, to) : kind
    elseif target.head === :tuple
        if Meta.isexpr(x, :tuple, length(target.args)) && !any(a -> Meta.isexpr(a, (:parameters, :...)), (target.args..., x.args...))
            new = [_newly_held(t, a, held, to) for (t, a) in zip(target.args, x.args)]
            foreach(names -> merge!(held, names), new)
        else
            kind = _entry_kind(_held_kind(x, held, to))
            foreach(name -> (held[name] = kind), _binding_names!(Set{Symbol}(), target))
        end
    end
    held
end
# What the names of `target` hold once `x` is assigned to it.
_newly_held(target, x, held, to) = begin
    names = _binding_names!(Set{Symbol}(), target)
    filter!(((name, _),) -> name in names, _hold!(_held_in(Expr(:(=), target, x), held), target, x, to))
end
# A variable of the loop or comprehension over `s`.
_hold_entry!(inner, s, held, to) = begin
    kind = _entry_kind(_held_kind(s.args[2], held, to))
    foreach(name -> (inner[name] = kind), _binding_names!(Set{Symbol}(), s.args[1]))
end
_hold_definition!(held, x) = foreach(name -> (held[name] = :function), _signature_name!(Set{Symbol}(), x.args[1]))
# A default is worked out with the arguments before it, and the sizes of a result with all.
_change_signature(to, x, held) = begin
    to = (; to..., signature=true)
    if Meta.isexpr(x, (:(::), :where))
        signature = _change_signature(to, x.args[1], held)
        Expr(x.head, signature, (_change_callees(to, a, held) for a in x.args[2:end])...)
    else
        Meta.isexpr(x, :call) ? Expr(:call, x.args[1], _change_arguments(to, Expr(:tuple, x.args[2:end]...), held).args...) : _change_callees(to, x, held)
    end
end
_change_arguments(to, x, held) = (_hold_argument!(held, x); x)
_change_arguments(to, x::Expr, held) = begin
    to = (; to..., signature=true)
    if x.head in (:tuple, :parameters)
        args = Vector{Any}(undef, length(x.args))
        # The keywords after a `;` are the first argument, and are worked out last.
        foreach(i -> args[i] = _change_arguments(to, x.args[i], held), sort(eachindex(args); by=i -> Meta.isexpr(x.args[i], :parameters)))
        return Expr(x.head, args...)
    end
    changed = Meta.isexpr(x, (:kw, :(=)), 2) ? Expr(x.head, x.args[1], _change_callees(to, x.args[2], held)) : x
    _hold_argument!(held, x)
    changed === x ? _change_callees(to, x, held) : changed
end
# What an argument holds is only known if its type tells.
_hold_argument!(held, x) = begin
    if Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol
        held[x.args[1]] = _type_kind(x.args[2])
    elseif Meta.isexpr(x, (:kw, :(=)), 2)
        _hold_argument!(held, x.args[1])
    else
        foreach(name -> (held[name] = :unknown), _binding_names!(Set{Symbol}(), x))
    end
    held
end
# In `y ~ gamma(a, b)`, `gamma` names a distribution. One's own function of that name is none.
# So it is in the slot for one of `truncated(gamma(a, b); lower)`.
_change_family(to, x, held) = x
_change_family(to, x::Expr, held) = begin
    f = x.head === :call || _is_dotted_call(x) ? x.args[1] : nothing
    f isa Symbol && get(held, f, :value) !== :function || return _change_callees(to, x, held)
    slot = _family_place(x)
    slot > 0 || _names_distribution(f) || return _change_callees(to, x, held)
    Expr(x.head, (i == 1 ? a : i == slot ? _change_family(to, a, held) : _change_callees(to, a, held) for (i, a) in enumerate(x.args))...)
end
_names_distribution(f::Symbol) = _is_builtin_name(f) && _sampling_family(getproperty(builtin, f))
# Where the call `truncated(f, …; lower)` has its distribution, 0 in other calls. The keywords after
# a `;` are the call's first argument.
_family_place(x) = begin
    spec = x.head === :call && _is_builtin_name(x.args[1]) ? _distribution_hof(getproperty(builtin, x.args[1])) : nothing
    spec === nothing ? 0 : 1 + spec.family_arg + (length(x.args) > 1 && Meta.isexpr(x.args[2], :parameters))
end
_is_definition(x) = x.head in (:(=), :function) && length(x.args) == 2 && _is_signature(x.args[1])
_is_signature(x) = Meta.isexpr(x, :call) || Meta.isexpr(x, (:(::), :where)) && _is_signature(x.args[1])
_is_function(x) = _is_definition(x) || length(x.args) == 2 && (x.head === :-> || x.head === :function && Meta.isexpr(x.args[1], :tuple))
# What the names hold at some point that `x` assigns, but not in a function in it. A loop assigns to
# the names from outside only.
_assigned_names!(held, x, to) = held
_assigned_names!(held, x::Expr, to) = begin
    if _is_function(x)
        _is_definition(x) && _hold_definition!(held, x)
    elseif x.head in (:for, :while, :let) && length(x.args) == 2
        own = Set{Symbol}()
        x.head === :while || foreach(s -> Meta.isexpr(s, :(=), 2) && _binding_names!(own, s.args[1]), _block_statements(x.args[1]))
        inner = _assigned_names!(_held_in(x, held), x.args[2], to)
        foreach(((name, kind),) -> name in own || !haskey(held, name) || (held[name] = kind), inner)
    elseif x.head === :(=) && length(x.args) == 2
        _assigned_names!(held, x.args[2], to)
        mergewith!(_either_kind, held, _newly_held(x.args[1], x.args[2], held, to))
    elseif !(x.head in (:quote, :inert, :generator, :tuple))
        foreach(a -> _assigned_names!(held, a, to), x.args)
    end
    held
end
_binding_names!(names, x) = names
_binding_names!(names, x::Symbol) = push!(names, x)
_binding_names!(names, x::Expr) = begin
    x.head === :call ? foreach(a -> _binding_names!(names, a), x.args[2:end]) :
    x.head in (:(::), :where, :kw, :(=)) ? length(x.args) == 1 || _binding_names!(names, x.args[1]) :
    x.head in (:tuple, :parameters, :..., :block) && foreach(a -> _binding_names!(names, a), x.args)
    names
end
# The Julia method of a function calls it by its name again, or by the spelling for one's own
# function under a name of Stan's.
_plain_callees(x, mod, own) = x
_plain_callees(x::GlobalRef, mod, own) = x.mod !== mod ? x : x.name in _SYNTAX_HEADS ? x.name :
    x.name in own || _own_deffun(x.name, mod) !== nothing ? _own_spelling(x.name) : x
_plain_callees(x::Expr, mod, own) = begin
    x = Expr(x.head, (_plain_callees(a, mod, own) for a in x.args)...)
    _is_held_or_own(x) || return x
    held, mine, call = _held_or_own_parts(x)
    call(Expr(:__deffun_julia_either__, held, mine isa Symbol ? _julia_own_function(mine, mod) : mine))
end

# The calls `_held_or_own(…)` of a statement are decided before anything else reads it. A closure
# would capture the number whose name it calls, and a plate lifts only the call of a function. The
# names that the statement binds itself are left to the statements in it.
_decide_calls(x; info) = _has_held_or_own(x) ? _decide_calls(x, _bound_within(x), info) : x
_has_held_or_own(x) = x === _held_or_own
_has_held_or_own(x::Expr) = any(_has_held_or_own, x.args)
_has_held_or_own(x::CanonicalExpr) = head(x) === _held_or_own || any(_has_held_or_own, x.args) || any(_has_held_or_own, values(x.kwargs))
_decide_calls(x, bound, info) = x
_decide_calls(x::Expr, bound, info) = begin
    x = Expr(x.head, (_decide_calls(a, bound, info) for a in x.args)...)
    _is_held_or_own(x) || return x
    held, own, call = _held_or_own_parts(x)
    held in bound || !_is_decided(held, info) ? x : call(_decided_callee(held, own; info))
end
_decide_calls(x::CanonicalExpr, bound, info) = begin
    _has_held_or_own(x) || return x
    args = Any[_decide_calls(a, bound, info) for a in x.args]
    kwargs = map(a -> _decide_calls(a, bound, info), x.kwargs)
    called, dotted = head(x) === _held_or_own, head(x) === :. && args[1] === _held_or_own
    called || dotted || return CanonicalExpr(head(x), args...; kwargs...)
    held, own, rest... = called ? args : args[2].args
    (held in bound || !_is_decided(held, info)) && return CanonicalExpr(head(x), args...; kwargs...)
    f = _decided_callee(held, own; info)
    called ? CanonicalExpr(f, rest...; kwargs...) : CanonicalExpr(:., f, CanonicalExpr(:tuple, rest...))
end
# In an inlined body the argument itself stands there.
_is_decided(held, info) = held isa Union{Function,StanExpr,SlicModel,SubmodelFn}
_is_decided(held::Symbol, info) = held in keys(info)
_bound_within(x) = begin
    names = Set{Symbol}()
    # What the statement assigns to is bound once its right side is worked out.
    _is_binding(x) ? foreach(a -> _bound_within!(names, a), x.args) : _bound_within!(names, x)
    names
end
_is_binding(x) = Meta.isexpr(x, (:(=), :~)) || Meta.isexpr(x, :call, 3) && x.args[1] === :~ || x isa Union{AssignmentExpr,SamplingExpr}
_bound_within!(names, x) = names
_bound_within!(names, x::Union{Expr,CanonicalExpr}) = begin
    kind = x isa Expr ? x.head : head(x)
    _is_binding(x) && _syntax_names!(names, kind === :call ? x.args[2] : x.args[1])
    kind in (:->, :function) && _syntax_names!(names, x.args[1])
    foreach(a -> _bound_within!(names, a), x.args)
    x isa Expr || foreach(a -> _bound_within!(names, a), values(x.kwargs))
    names
end

# An input of a model can hold a function, as in `sub(x; mean = v -> sum(v))`. A call of that name in
# the model's body means it then, and not one's own function.
_call_inputs(x, info, mod) = x
_call_inputs(x::Expr, info, mod) = begin
    args = Any[_call_inputs(a, info, mod) for a in x.args]
    f = x.head === :call || _is_dotted_call(x) ? x.args[1] : nothing
    f isa GlobalRef && f.mod === mod && f.name in keys(info) && (info[f.name] isa _SubmodelInput || _is_callable(info[f.name])) ?
        _held_or_own_call(x.head, f.name, f, args[2:end]) : Expr(x.head, args...)
end

# `(f ∘ g)(v)` as `f(g(v))`, and any other `f ∘ g` as the closure `v -> f(g(v))`. It is done before
# anything else reads the code, so that Stan code, the Julia method and the look for one's own
# functions see the same calls (todo 1wk7s57). A callee `begin f end` is `f`.
_without_compositions(mod::Module, x) = _calls_plainly(x) ? x : begin
    # One's own `∘` stays, and with a method for values so does `a ∘ b`, unless it is called.
    own = isdefined(mod, :∘) && getproperty(mod, :∘) !== Base.:∘
    _without_compositions(x, (; names=_syntax_names(x), own, closures=!own && !udf_backed(Base.:∘), _composition_facts(x)..., within=false))
end
_calls_plainly(x) = !_is_composition(x)
_calls_plainly(x::Expr) = !_is_composition(x) && !(x.head === :call && Meta.isexpr(x.args[1], :block)) && all(_calls_plainly, x.args)
_is_composition(x) = Meta.isexpr(x, :call) && length(x.args) >= 3 && _syntax_name(x.args[1]) === :∘ &&
    !any(a -> Meta.isexpr(a, (:..., :kw, :parameters, :(::))), x.args)
_without_compositions(x, to) = x
_without_compositions(x::Expr, to) = begin
    recur(a) = _without_compositions(a, to)
    x.head in (:quote, :inert) && return x
    # Each function of a block has names of its own.
    !to.within && _is_definition(x) && return _without_compositions(x, (; to..., _composition_facts(x)..., within=true))
    if x.head === :call && _is_composition(x.args[1]) && !to.own
        return recur(_composed_call(_composed(x.args[1]), x.args[2:end]))
    elseif to.closures && _is_composition(x)
        return recur(_composed_closure(x, to, 1))
    elseif to.closures && x.head in (:(=), :kw) && x.args[1] isa Symbol && _is_composition(x.args[2])
        # A name can take as many arguments as its calls have. `-1` stands for any number.
        counts = get(to.counts, x.args[1], (1,))
        return Expr(x.head, x.args[1], recur(_composed_closure(x.args[2], to, length(counts) == 1 ? only(counts) : -1)))
    elseif to.closures && _is_dotted_call(x) && _is_composition(x.args[1])
        return Expr(:., recur(_composed_closure(x.args[1], to, _argument_count(x.args[2].args))), recur(x.args[2]))
    elseif x.head === :call && Meta.isexpr(x.args[1], :block)
        statements = filter(a -> !(a isa LineNumberNode), x.args[1].args)
        length(statements) == 1 && return recur(Expr(:call, only(statements), x.args[2:end]...))
    end
    Expr(x.head, map(recur, x.args)...)
end
_composed_closure(x, to, count) = begin
    named(first) = begin
        n, i = first, 1
        while n in to.names
            n = Symbol(first, :_, i += 1)
        end
        push!(to.names, n)
        n
    end
    args = Any[named(:composed_arg) for _ in 1:abs(count)]
    count < 0 && (args = Any[Expr(:..., only(args))])
    closure(functions) = Expr(:->, count == 1 ? only(args) : Expr(:tuple, args...), _composed_call(functions, args))
    # Julia computes the functions once, before the first call: `mk(z)`, or `h` in `h = h ∘ exp`.
    functions = _composed(x)
    computed = [!(f isa GlobalRef || f isa Symbol && get(to.assigned, f, 0) < 2 || Meta.isexpr(f, (:->, :.))) for f in functions]
    any(computed) || return closure(functions)
    names = [c ? named(:composed) : f for (f, c) in zip(functions, computed)]
    Expr(:call, Expr(:->, Expr(:tuple, names[computed]...), closure(names)), functions[computed]...)
end
# How many arguments each name is called with, and how often each is assigned. A function that is
# handed on is taken to get one.
_composition_facts(x) = (; counts=_argument_counts!(Dict{Symbol,Set{Int}}(), x), assigned=_times_assigned!(Dict{Symbol,Int}(), x))
_argument_count(args) = any(a -> Meta.isexpr(a, :...), args) ? -1 : count(a -> !Meta.isexpr(a, (:kw, :parameters)), args)
_argument_counts!(counts, x) = counts
_argument_counts!(counts, x::Expr) = begin
    note(f, n) = f isa Symbol && push!(get!(Set{Int}, counts, f), n)
    if x.head === :call
        note(x.args[1], _argument_count(x.args[2:end]))
        foreach(a -> note(a, 1), x.args[2:end])
    elseif _is_dotted_call(x)
        note(x.args[1], _argument_count(x.args[2].args))
    end
    foreach(a -> _argument_counts!(counts, a), x.args)
    counts
end
_times_assigned!(times, x) = times
_times_assigned!(times, x::Expr) = begin
    x.head === :(=) && x.args[1] isa Symbol && (times[x.args[1]] = get(times, x.args[1], 0) + 1)
    foreach(a -> _times_assigned!(times, a), x.args)
    times
end
# The functions `f`, `g` and `h` of `f ∘ g ∘ h`, and their call.
_composed(x) = _is_composition(x) ? mapreduce(_composed, vcat, x.args[2:end]) : Any[x]
_composed_call(functions, args) =
    foldr((f, inner) -> Expr(:call, f, inner), functions[1:end-1]; init=Expr(:call, functions[end], args...))

# `definitions`: `x` defines functions of the module, which its bodies can call.
# `arguments`: those of a sub-model whose body `x` is.
slic_macroexpand(mod::Module, x; definitions=false, arguments=()) =
    _own_callees(mod, _without_compositions(mod, _slic_macroexpand(mod, x)), definitions, arguments)
_slic_macroexpand(mod::Module, x) = x
_slic_macroexpand(mod::Module, x::Expr) = if x.head === :macrocall
    head = x.args[1]
    if _syntax_name(head) in _SLIC_RESERVED_MACROS
        Expr(:macrocall, head, x.args[2], (_slic_macroexpand(mod, a) for a in x.args[3:end])...)
    else
        _slic_macroexpand(mod, macroexpand(mod, x; recursive=false))
    end
else
    Expr(x.head, (_slic_macroexpand(mod, a) for a in x.args)...)
end

# `reject` and `print` are the natural home for Julia-style string
# interpolation (`"x = $x"`). Stan's variadic argument list is the
# right Stan-side surface, so we lower a single interpolated-string arg
# into multiple positional args at AST level: `reject("x = $x")` →
# `reject("x = ", x)`.
lower_string_interp(x) = x
lower_string_interp(x::Expr) = if x.head === :call && length(x.args) >= 2 && _syntax_name(x.args[1]) in (:reject, :print)
    new_args = Any[x.args[1]]
    for a in x.args[2:end]
        if Meta.isexpr(a, :string)
            append!(new_args, [lower_string_interp(p) for p in a.args])
        else
            push!(new_args, lower_string_interp(a))
        end
    end
    Expr(:call, new_args...)
else
    Expr(x.head, [lower_string_interp(a) for a in x.args]...)
end

# A leading string literal inside the `@slic begin ... end` block is the
# model docstring. We split it out here and stash it in the data dict
# under `:docstring` — the existing `stan_model` / `Base.show(::StanIO,
# ::StanModel)` path already renders it as a leading `// ...` comment in
# the generated Stan source. (For Julia-side `?m` lookup, users still
# write the standard `\"\"\"docstring\"\"\" m = @slic …` form, which
# `Core.@doc` attaches to the binding independently.)
extract_leading_docstring(model) = ("", model)
extract_leading_docstring(model::Expr) = if model.head === :block
    real_idx = findfirst(a -> !(a isa LineNumberNode), model.args)
    real_idx === nothing && return ("", model)
    real = model.args[real_idx]
    if real isa AbstractString
        # Bare leading string literal in the block.
        new_args = copy(model.args)
        deleteat!(new_args, real_idx)
        return (real, Expr(:block, new_args...))
    elseif _is_doc_macrocall(real) && length(real.args) >= 4 && real.args[3] isa AbstractString
        # Julia auto-wraps `"""..."""` followed by an expr as
        # `Core.@doc(lnn, "...", expr)`. Peel the docstring, restore the
        # bare expr in its slot.
        doc = real.args[3]
        next_stmt = real.args[4]
        new_args = copy(model.args)
        new_args[real_idx] = next_stmt
        return (doc, Expr(:block, new_args...))
    end
    return ("", model)
else
    ("", model)
end
