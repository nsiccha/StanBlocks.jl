module types
    abstract type anything end
    abstract type matrix <: anything end
    abstract type square_matrix <: matrix end
    abstract type cov_matrix <: square_matrix end
    abstract type corr_matrix <: square_matrix end
    abstract type cholesky_factor_cov <: square_matrix end
    abstract type cholesky_factor_corr <: square_matrix end
    # Stan ≥ 2.36 matrices whose rows (`row_stochastic_matrix[N, M]`) or columns
    # (`column_stochastic_matrix[N, M]`) are each a simplex. Unlike the square
    # families they keep both declared sizes (`r_ndim == 2`), and like them they
    # are a plain `matrix` at a Stan function signature (`sigtype`).
    abstract type stochastic_matrix <: matrix end
    abstract type row_stochastic_matrix <: stochastic_matrix end
    abstract type column_stochastic_matrix <: stochastic_matrix end
    abstract type any_vector <: anything end
    abstract type vector <: any_vector end
    abstract type row_vector <: any_vector end
    abstract type simplex <: vector end
    abstract type ordered <: vector end
    abstract type positive_ordered <: vector end
    abstract type complex <: anything end
    abstract type real <: complex end
    # A model angle, lowered to two auxiliary coordinates when sampled.
    # Its value and function signatures are ordinary Stan reals.
    abstract type circular <: real end
    abstract type int <: real end
    # A boolean is an `int` (Stan has no bool array — it emits as `array[] int`),
    # so `bool[n]` behaves like `int[n]` under EVERY dispatch (arithmetic, `sum`,
    # comparison tracetypes) — the ONLY specialisation is `getindex`, where a
    # `bool[n]` index means boolean-MASK selection (lowered to `v[findall(mask)]`)
    # rather than integer indexing. Both Boolean data vectors and element-wise
    # comparisons (`cmt .== 1`) produce masks. Renders as `int` (see `_stan_type_name` below).
    abstract type bool <: int end
    abstract type func{T} <: anything end
    # Anonymous lambdas (`(x) -> body`) flow through tracing as values of
    # type `types.closure`. They are *sibling* to `types.func` (not a subtype)
    # because `canonical(::CanonicalExpr{<:StanExpr2{<:types.func}})` rewrites
    # the call head to `info.value` (the bare Function), and we instead want
    # closure dispatch to keep the StanExpr-at-head shape so `inline_body`
    # can pull the closure record off `type(head(x)).info.value`.
    abstract type closure <: anything end
    # `tokenof{T}` wraps a Stan type as a SLIC value, so `real` / `real[n]` /
    # `typeof(x)` can flow through tracing as StanExprs (mirroring how
    # `func{T}` lets functions flow). Stan doesn't support types as
    # parameters — these tokens participate purely in Julia-side dispatch and
    # in Stan-function-name mangling.
    abstract type tokenof{T} <: anything end
    abstract type tup <: anything end
    abstract type ntup <: tup end
    # Marker for `@usertype`-declared bundles. A user type is a named
    # `ntup` with a Julia abstract type tag (defined in the user's module
    # by `@usertype`), enabling normal Julia method dispatch on
    # `<:StanExpr2{<:RaggedVector}` etc. Field bundling, Stan rendering,
    # and `r.mem` access all reuse the existing `ntup` machinery.
    abstract type usertype <: ntup end
    # Side-effect-only return type for `@deffun foo(...)::void = …`.
    # Calls are statements; binding their result is rejected at trace time.
    abstract type void <: anything end
end
function stan_code end
# The Stan type names a model writes as a declaration center (`x::simplex[K]`,
# `G::row_stochastic_matrix[K, L]`); each is also a `builtin` constant
# (builtin.jl), so a sized type token traces as a value.
const DECLARATION_TYPES = (
    :real, :int, :vector, :row_vector, :matrix, :ordered, :simplex, :positive_ordered,
    :cov_matrix, :corr_matrix, :cholesky_factor_cov, :cholesky_factor_corr,
    :row_stochastic_matrix, :column_stochastic_matrix, :circular,
)
# Types flow through SLIC like functions: wrap once on entry, then dispatch
# via the resulting StanExpr's `tokenof{T}` center type. Sized forms and
# `typeof(x)` hit their own tracetype rules (see below).
forward!(x::Type{<:types.anything}; info) = stan_expr(x)
stan_type(expr, value::Type{T}; kwargs...) where {T<:types.anything} = StanType(
    types.tokenof{T}; value=T, qual=:data, kwargs...
)
# The token for a container of center type `ct`: what a sized `*_rng` companion
# dispatches on, `foo_rng(vector[n], args…)`. `_shape_token(x)` asks for a value
# shaped like `x`.
_token_type(ct::Type, size::Tuple=()) = StanType(types.tokenof{ct}, size; value=ct, qual=:data)
_type_token(ct::Type, size::Tuple=()) = StanExpr(ct, _token_type(ct, size))
_shape_token(x) = _type_token(center_type(x), stan_size(x))
# How emitted Stan code and messages spell a type. Print a type through this name,
# never through a `Base.show(io, ::Type{<:types.anything})`: a `show` method on a
# `Type` matches every call, in any package, that prints a type not known at
# compile time. Defining one made Julia discard and recompile all such code when
# StanBlocks loaded (snag `loading-stanbloc-ad0a6d69`, test/load_invalidations.jl).
_stan_type_name(::Type{T}) where {T<:types.anything} = string(nameof(T))
# A `bool` has no Stan spelling — it IS an `int` on the Stan side.
_stan_type_name(::Type{<:types.bool}) = "int"
_stan_type_name(::Type{types.circular}) = "real"
_stan_type_name(::Type{<:types.func}) = "func"
_stan_type_name(::Type{<:types.closure}) = "closure"
_stan_type_name(::Type{<:types.tup}) = "tuple(...)"
# What to print for an item of emitted code or of a message.
_printable(x) = x
_printable(x::Type{<:types.anything}) = _stan_type_name(x)
r_ndim(::Type{types.anything}) = 0
r_ndim(::Type{types.matrix}) = 2
r_ndim(::Type{<:types.square_matrix}) = 1
r_ndim(::Type{<:types.stochastic_matrix}) = 2
r_ndim(::Type{<:types.any_vector}) = 1
r_ndim(::Type{<:types.complex}) = 0
r_ndim(::Type{<:types.func}) = 0
r_ndim(::Type{<:types.closure}) = 0
r_ndim(::Type{<:types.tokenof}) = 0
r_ndim(::Type{<:types.tup}) = 0
# `usertype <: ntup`, so `r_ndim` already resolves to 0 via the `tup`
# rule. Field access (`r.mem`) routes through `forward!(::GetPropertyExpr)`
# unchanged because the dispatch is on `<:types.ntup`.
r_ndim(::Type{types.void}) = 0
r_ndim(::StanType{T}) where {T} = r_ndim(T)
# A container of type `ct` and sizes `dims` holding `value` everywhere
# (`z .= s`, forward.jl `_fill_args`).
_filled(ct, value, dims; info) = begin
    outer, inner = dims[1:end-r_ndim(ct)], dims[end-r_ndim(ct)+1:end]
    cell = _filled_cell(ct, value, inner; info)
    isempty(outer) ? cell : _trace_stan_call(builtin.rep_array, cell, outer...; info)
end
_filled_cell(::Type, value, inner; info) = value
_filled_cell(::Type{<:types.any_vector}, value, inner; info) = _trace_stan_call(builtin.rep_vector, value, inner...; info)
_filled_cell(::Type{<:types.row_vector}, value, inner; info) = _trace_stan_call(builtin.rep_row_vector, value, inner...; info)
# A square matrix has one declared size.
_filled_cell(::Type{<:types.matrix}, value, inner; info) =
    _trace_stan_call(builtin.rep_matrix, value, first(inner), last(inner); info)
l_ndim(x::StanType) = stan_ndim(x) - r_ndim(x)
lr_size(x::StanType) = stan_size(x, 1:l_ndim(x)), stan_size(x, 1+l_ndim(x):stan_ndim(x))
canonical(x::CanonicalExpr{<:StanExpr2{<:types.func}}) = CanonicalExpr(type(x.head).info.value, x.args...; x.kwargs...)
backward!(x::StanExpr2{<:types.func}; info) = x
# Closures: unlike `types.func`, the call head is NOT rewritten via `canonical`:
# `expand_inline!` pulls the closure record off `type(head(x)).info.value` and
# substitutes captures + args into the stored body Expr.
#
# `backward!` only descends into a closure when the enclosing call is itself
# reachable from the likelihood (the `AssignmentExpr`/`SamplingExpr` methods
# recurse into an RHS only once its LHS is `:affects_likelihood`). A LIFTED
# closure flowing to a builtin (`ode_rk45`/`reduce_sum`/`jbroadcasted`) has its
# body emitted as a SEPARATE Stan function with its captures threaded as trailing
# call args (`show(::CanonicalExpr{<:ODESolver})`, `_closure_captures`), so a
# capture that appears ONLY inside such a body is never seen as a plain symbol
# occurrence — without this, a capture-only parameter (e.g. an ODE-RHS `lambda`)
# is optimised into `generated quantities` yet still emitted in `transformed
# parameters`, producing out-of-scope Stan. Reaching here means the closure's
# output IS a downstream-likelihood use, so mark each captured binding
# `:affects_likelihood` (INLINED closures never reach here — `expand_inline!`
# removes them in `forward!`, so their captures keep flowing through their
# spliced bindings).
backward!(x::StanExpr2{<:types.closure}; info) = begin
    foreach(backward!(; info), _closure_captures(x))
    x
end
# A closure StanExpr's `expr` field carries the closure record (a NamedTuple);
# the generic `fetch_data!` NamedTuple fallback would iterate the record and trip
# on its `body::Expr` field, so a specialisation is required. It must NOT be a
# no-op, though: for a LIFTED closure (flowing to a builtin like `ode_rk45`) the
# body becomes a SEPARATE Stan function and the emitter threads the captures as
# trailing call args (`show(::CanonicalExpr{<:ODESolver})`, `_closure_captures`).
# A DATA value captured ONLY inside such a body is therefore never walked as a
# plain symbol occurrence, so dead-data elimination (`fetch_data!(::StanExpr{Symbol})`
# only declares `hasvalue` symbols it visits) drops its `data` declaration while
# the emitter still references it → out-of-scope Stan. Descend into the CAPTURES
# only (not the whole record, which keeps the `body::Expr` trap avoided): a
# captured data symbol gets declared, captured params/derived values are `hasvalue`
# no-ops. This mirrors `backward!(closure)` above. Inlined closures never reach
# here (`expand_inline!` removes them in `forward!`).
fetch_data!(x::StanExpr2{<:types.closure}; info) = foreach(fetch_data!(; info), _closure_captures(x))
# tokenof StanExprs carry a raw Stan type as `expr`; skip recursing into the
# bare `Type{...}` which would hit the generic backward! fallback.
backward!(x::StanExpr2{<:types.tokenof}; info) = x

short_expr(x::Symbol) = x
short_expr(x::StanExpr2{types.anything}) = StanExpr(short_expr(expr(x)), type(x))
short_expr(x::StanExpr) = StanExpr("", StringStanType(sigtype(x)))
short_expr(x::CanonicalExpr) = CanonicalExpr(head(x), short_expr.(x.args)...)
# Raw call arguments (a function token, a `Colon`) render as themselves.
short_expr(x) = x
# A call with no `tracetype` row, no matching `@defsig` signature and no matching
# `@deffun` overload traces to an `anything`-typed value. It may stand alone as a
# statement, but it must not be used in another expression. Otherwise it is
# emitted unchecked, or, for an unmatched `@deffun`, with no definition behind it,
# and only stanc reports the problem. `_stan_expr` (passes.jl) checks every
# traced node's arguments before ANY `tracetype` method runs. The generic fallback
# below would catch an untyped argument, but a signature with an untyped formal
# (`Base.sum(x)::real`, `normal_lpdf(args...)`) matches it and returns a concrete
# type. So `sum(tcrossprod(S))` transpiled while `R = tcrossprod(S)` failed.
# A string literal is `anything`-typed only because SLIC has no string type
# (`stan_type(::AbstractString)`), so it is a typed constant, not an untyped value.
_untyped_value(arg) = false
_untyped_value(arg::StanExpr) =
    center_type(arg) === types.anything && !(getvalue(arg) isa AbstractString)
Base.@nospecializeinfer _reject_untyped_args(@nospecialize(x::CanonicalExpr)) = for arg in x.args
    _untyped_value(arg) && error("""
        `tracetype` not defined for $(short_expr(arg))!
        This is only allowed if this return value does not get used in another expression,
        but it is used in $(short_expr(x)) (nargs = $(length(x.args))).
        """)
end
# Statement nodes carry `anything` by construction (an `elseif` branch is an
# `anything`-typed argument of its `if`), and their bodies are statements.
_reject_untyped_args(::Union{ForExpr,WhileExpr,IfExpr,ElseIfExpr,BlockExpr}) = nothing
# A call becomes a typed Stan call here, and a Stan function takes no keyword
# arguments: the emitter prints the positional ones only, so `exp(x; foo=1)`
# emitted `exp(x)` and `sum(v; dims=1)` emitted `sum(v)` (todo 18nseyb). A keyword
# rides on the typed node only where a later pass reads it: a distribution call's
# bounds and shape (`autotype`, the `~` lowering), whose key set its family or
# combinator checks as it is forwarded (`_check_call_keywords`, lpxf_builtin.jl).
# Every other keyword consumer lowers its call before it gets here (an `@deffun`'s
# kwcall shim, `plate`, a sub-model call, …). The `Statistics` twins, whose Julia
# forms take keywords, say so in their own message beside the `_slic_callable`
# table (builtin.jl).
_reject_call_kwargs(@nospecialize(x::CanonicalExpr)) =
    isempty(x.kwargs) || _keeps_call_kwargs(head(x)) || error(
        "`", _kwarg_callee_name(head(x)), "` has no keyword argument `",
        join(keys(x.kwargs), "`, `"), "`: a Stan function takes positional arguments ",
        "only, so the emitted call would drop it. Pass the value positionally, or, for ",
        "a function of your own, declare the keyword in its `@deffun` signature.",
    )
_keeps_call_kwargs(f) = _sampling_family(f) || !isnothing(_distribution_hof(f))
_kwarg_callee_name(f) = applicable(nameof, f) ? nameof(f) : f

# --- Head-first dispatch tables ------------------------------------------------
#
# `tracetype`, `_tracetype`, `fundef`, `_fundef` and `inline_body` answer per call
# node, keyed on the node's head and argument types. Every one of their rules for
# a `CanonicalExpr` is written on a `*_by_head` twin whose FIRST argument is the
# head itself, with the node's signature otherwise unchanged:
#
#     tracetype_by_head(::typeof(getindex), x::CanonicalExpr{typeof(getindex),<:Tuple{…}}) = …
#
# and each public function keeps one bridge that passes the stored head along,
# `tracetype(x::CanonicalExpr) = tracetype_by_head(x.head, x)`. The head argument
# is redundant for matching (`x.head isa H` exactly when `x isa CanonicalExpr{H}`)
# and, because rules that can answer the same call carry the same head type
# (below), for precedence: the most specific matching rule is the one it was
# without the head argument.
#
# It exists for the method TABLE. Julia files a method by its first argument's
# type name, and every `CanonicalExpr` shares one. Each `@deffun`/`@defsig`
# definition adds several methods, so with the node first they all sat in one
# unsplit list, and adding a method type-intersected it with every method
# already there: quadratic in the number of definitions. A package with 250
# `@deffun` functions spent 15 of its 19 s `using` time there (snag
# `deffun-methods-m-806280c3`). With the head first, `typeof(f)` is a type name of
# its own, so a new method meets only the overloads of its own function and the
# few rules whose head is an abstract type (a callable struct, a closure value)
# or the fallbacks. Write a new rule for a call node on the `*_by_head` twin; a method
# on the public function for a `CanonicalExpr` would bypass the table.
#
# A rule whose head bound is a `Union` (`@defsig Union{typeof.(fs)...} => …`) is
# registered once per member, each time with its node signature unchanged
# (`_head_types`). Rules that can answer the same call then always share one
# leaf first argument, so they rank by their node signatures exactly as without
# it. A `Union` first argument would rank by head and by arguments separately:
# `beta_rng(args...)` (exact head, any arguments) and the `(vector[n], vector[n])`
# row of a `Union` of RNGs would each win one position, an ambiguity, where the
# row wins on the node alone.
#
# `_backing_provenance(h, ::Val{kind}, x)` takes its head first for the same
# reason. `getfield(x, :head)` is the stored head object: `head(x)` unwraps a
# `Val{:sym}` head to the symbol.
function tracetype_by_head end
function _tracetype_by_head end
function fundef_by_head end
function _fundef_by_head end
# The head types a rule's head bound stands for, one table entry each.
_head_types(@nospecialize(H)) = H isa Union ? Base.uniontypes(H) : Any[H]
tracetype(x::CanonicalExpr) = tracetype_by_head(getfield(x, :head), x)
tracetype_by_head(_, x::CanonicalExpr) = StanType(types.anything)
_tracetype(x::CanonicalExpr, context) = begin
    seen = _noted_changes(context)
    try
        _tracetype_by_head(getfield(x, :head), x, context)
    finally
        _forget_changes!(context, seen)
    end
end
# The statements of a function that is called change nothing of the caller's (`_Change`).
_noted_changes(context) = context === nothing ? 0 : length(context.changes)
_forget_changes!(context, seen) = context === nothing ? nothing : resize!(context.changes, seen)
_tracetype_by_head(_, x::CanonicalExpr, context) = tracetype(x)

"""
    return_type_of(f, args...; kwargs...) -> StanType

Infer the Stan return type and shape of a SLIC-callable function for the given
representative Julia arguments, typed as SLIC types the call
`f(args...; kwargs...)` in a model or `@deffun` body. The result is the same
`StanType` used by the transpiler and prints as Stan syntax, for example
`real`, `vector[3]`, or `matrix[2, 4]`.

After `slic_eval` returns, `return_type_of` sees the new definitions immediately,
even in the function that published them or a task that was already running.

Keyword arguments are those a keyword `@deffun` declares
(`f(x::vector[n]; by::real=1.0)`): an omitted keyword takes its declared
default, a keyword declared without a default must be given, and a keyword the
function does not declare is an error, as at a call site. An integer argument or
keyword that sizes the result gives that size its value:
`f(x::real; k::int)::vector[k]` queried with `k=4` is `vector[4]`.

Inside an `@deffun` body, `return_type_of(f, args...)` is a transpile-time type
token and may be used in a computed type annotation.

The query covers `@deffun` functions, keyword and `@inline` ones included, and
`@defsig`-registered SLIC callables whose result is a scalar or sized Stan
container. Closures, sub-models, arbitrary Julia functions, and
tuple/user-defined-type results are not queryable through this API. Inside a
UDF, spell symbolic output dimensions explicitly (`return_type_of(f, x)[n]`)
when they are already bound by the surrounding signature.
"""
function return_type_of end

_return_type_query_name(i::Integer) = Symbol(:arg, i)
_return_type_query_name(name::Symbol) = name
_return_type_query_arg(i, x::StanExpr) = x
# A scalar integer stands for its value, as a container's dimensions do below,
# so a result it sizes (`f(x::real, k::int)::vector[k]`) reads `vector[4]`.
_return_type_query_arg(i, x::Integer) = x isa Bool ? _return_type_query_named(i, x) : stan_expr(x)
_return_type_query_arg(i, x) = _return_type_query_named(i, x)
_return_type_query_named(i, x) = begin
    name = _return_type_query_name(i)
    sx = stan_expr(name, x)
    concrete_size = map(stan_size(sx)) do dim
        hasvalue(dim) ? stan_expr(getvalue(dim), getvalue(dim)) : dim
    end
    StanExpr(name, remake(type(sx), concrete_size...))
end
_return_type_query_kwargs(kwargs) =
    (; (k => _return_type_query_arg(k, v) for (k, v) in pairs(kwargs))...)

_return_type_signature(args, kwargs=(;)) = begin
    positional = join((sprint(show, type(arg)) for arg in args), ", ")
    isempty(kwargs) && return positional
    positional * "; " * join(("$k::$(sprint(show, type(v)))" for (k, v) in pairs(kwargs)), ", ")
end
_supported_return_type(rt::StanType) = begin
    ct = center_type(rt)
    ct <: types.complex || ct <: types.any_vector || ct <: types.matrix
end
# Type the call as a SLIC call site types it. A keyword `@deffun` registers an
# `@inline` shim (functions.jl `deffun`): its expansion fills each omitted
# keyword from its declared default, refuses an undeclared or missing required
# one, and calls the `kwcall` method. That expansion, like any `@inline`
# body's, is traced in a scope of its own, so the statements it traces bind only
# there and none joins the enclosing trace's pending statements. Any other call
# keeps its keywords on the node, where `_reject_call_kwargs` refuses them.
_return_type_call(call::CanonicalExpr, context) = begin
    isnothing(inline_body(call)) && return _stan_expr(call, context)
    scope = OrderedDict{Symbol,Any}()
    _attach_trace_context!(scope, context)
    rv = _with_trace_state(scope, :inline_pending, nothing) do
        expand_inline_or_trace(call; info=scope)
    end
    rv isa StanExpr ? rv : stan_expr(rv)
end
_checked_return_type(f, args, context=nothing; kwargs=(;)) = begin
    rt = type(_return_type_call(CanonicalExpr(f, args...; kwargs...), context))
    center_type(rt) === types.anything && throw(ArgumentError(
        "return_type_of could not infer a SLIC return type for $(f)(" *
        _return_type_signature(args, kwargs) * "). Only @deffun functions (keyword and " *
        "@inline ones included) and @defsig-registered SLIC callables are supported."
    ))
    _supported_return_type(rt) || throw(ArgumentError(
        "return_type_of inferred unsupported result `$(sprint(show, rt))` for $(f). " *
        "The public query currently supports scalar and sized-container results."
    ))
    rt
end

return_type_of(f::Function, args...; kwargs...) = _with_slic_read() do
    positional = ntuple(i -> _return_type_query_arg(i, args[i]), length(args))
    keywords = _return_type_query_kwargs(kwargs)
    _checked_return_type(f, positional, TraceContext(); kwargs=keywords)
end
return_type_of(f, args...; kwargs...) = throw(ArgumentError(
    "return_type_of expects a @deffun or @defsig-registered Function " *
    "as its first argument, got $(typeof(f))."
))

tracetype_by_head(::typeof(return_type_of), x::CanonicalExpr{typeof(return_type_of),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}}) =
    _tracetype(x, nothing)
_tracetype_by_head(::typeof(return_type_of), x::CanonicalExpr{typeof(return_type_of),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}}, context) = begin
    farg = x.args[1]
    kwargs = map(v -> v isa StanExpr ? v : stan_expr(v), x.kwargs)
    rt = _checked_return_type(getvalue(farg), x.args[2:end], context; kwargs)
    _token_type(center_type(rt), stan_size(rt))
end
tracetype_by_head(::typeof(return_type_of), x::CanonicalExpr{typeof(return_type_of)}) = error(
    "return_type_of expects a @deffun or @defsig-registered function as its first " *
    "argument; closures and sub-models are not supported by this query."
)
# The in-body token (`out::return_type_of(f, x; k=v)`) types the keyword call as the
# public query does: the node keeps its keywords for `_checked_return_type`, and the
# anonymised node `_stan_expr` traces carries them too (`anon_canonical` builds a
# node from the positional arguments only).
_keeps_call_kwargs(::typeof(return_type_of)) = true
anon_canonical(x::CanonicalExpr{typeof(return_type_of)}, tok) =
    remake(x, Any[anon_arg(x.args[i], i, tok) for i in 1:length(x.args)]...; x.kwargs...)

# Stan has no arithmetic operators on plain scalar arrays (`array[] int` /
# `array[] real` / `array[] complex`). Supported elementwise forms are lowered to
# `jbroadcasted` in forward.jl before `tracetype`: binary `+`/`-`, dotted
# `.*`/`./`/`.^`, and plain scalar scaling (`scalar * array` or `array * scalar`).
# Anything that reaches this floor would otherwise transpile to invalid Stan;
# reject it loudly and name the supported spellings instead.
_is_scalar_array(t::StanType) = center_type(t) <: types.complex && l_ndim(t) >= 1
_reject_scalar_array_elementwise(x::CanonicalExpr) = begin
    any(a -> _is_scalar_array(type(a)), x.args) || return nothing
    error(
        "Scalar-array arithmetic was not lowered for `", short_expr(x), "`. Supported binary ",
        "elementwise forms are `+`, `-`, `.*`, `./`, and `.^`; plain `*` is also supported ",
        "for scalar scaling (`scalar * array` or `array * scalar`). Use `.*` for array-array ",
        "multiplication, compute another operation element-by-element in an @deffun ",
        "function-body loop, or convert to a `vector` via `to_vector(...)` first."
    )
end
# A `RaggedVector` (a ragged `plate` result, or ragged `Vector{<:AbstractVector}`
# data — both stored as `tuple(vector, array[] int)`: flat memory + inclusive group
# ends) supports only ELEMENTWISE arithmetic with numeric scalars and same-ends
# RaggedVectors, lowered before `tracetype` (`_lower_ragged_arithmetic`, builtin.jl;
# snag raggedvector-ari-19d214fa). Any other form — `pred * w` / `pred .* w` with a
# dense `w` — would otherwise fall through to the opaque `tracetype not defined` /
# `::anything` floor. Name the RaggedVector and the actual remedy instead (snag
# plate-return-tup, reported by BRM: a plate cell that slices a ragged input collects
# to a RaggedVector, and the author's downstream `pred * w` failed with a message that
# named neither).
_is_ragged_vector(t::StanType) = center_type(t) <: builtin.RaggedVector
_reject_ragged_vector_arithmetic(x::CanonicalExpr) = begin
    any(a -> a isa StanExpr && _is_ragged_vector(type(a)), x.args) || return nothing
    error(
        "`", short_expr(x), "` applies arithmetic to a whole ragged `RaggedVector` (stored as ",
        "`tuple(vector, array[] int)` — flat memory + inclusive group ends) in a form that has ",
        "no elementwise meaning. A RaggedVector supports elementwise `+`/`-`/`.*`/`./`/`.^` with ",
        "numeric scalars and with RaggedVectors that have the same group ends, unary `-`, and ",
        "scalar scaling `s * rv` / `rv * s` / `rv / s`; write `.*` / `./` / `.^` for the ",
        "elementwise product, quotient, and power. A dense vector or matrix operand is ",
        "ambiguous (per group or per element). A `plate` returns a RaggedVector by default when its ",
        "cell width is not statically fixed — e.g. the cell slices a ragged / vector-of-vectors ",
        "input (`log_rt[rows]`), which stays ragged even when every group is the same length. ",
        "If you KNOW every group is the same length, cast it to a matrix downstream with ",
        "`as_matrix(rv)` (e.g. `as_matrix(pred) * w`) — it views the flat memory as a ",
        "`matrix[K, N]` (column i = group i) with a runtime equal-length check; or assert it at ",
        "the plate LHS (`result::matrix[K, N] ~ ",
        "plate(...)`), or pass the width-driving input as a fixed-width container (an int `Matrix` ",
        "of per-cell indices). For a genuinely varying-width RaggedVector, keep it ragged — index ",
        "one group with `rv[g]` or process per group via the descriptor's `segments`."
    )
end
for H in _head_types(Union{typeof.((+, -, ^, *, /))...})
    @eval tracetype_by_head(::$H, x::CanonicalExpr{<:Union{typeof.((+, -, ^, *, /))...}}) = _tracetype(x, nothing)
    @eval _tracetype_by_head(::$H, x::CanonicalExpr{<:Union{typeof.((+, -, ^, *, /))...}}, context) = _tracetype_arithmetic(x, context)
end
_tracetype_arithmetic(x, context) = if length(x.args) > 2
    context = _context_or_new(context)
    f = head(x)
    nested = _stan_expr(CanonicalExpr(f, x.args[2:end]...), context)
    _tracetype(CanonicalExpr(f, x.args[1], nested), context)
else
    _reject_scalar_array_elementwise(x)
    _reject_ragged_vector_arithmetic(x)
    error("tracetype not defined for $(short_expr(x))!")
end
# Broadcast `.* ./ .^` route to `Base.BroadcastFunction` (unlike `.+`/`.-`, which
# `broadcast_callee` rewrites to plain `+`/`-` above). The native-container operand
# combinations Stan supports are tabulated in builtin.jl, and operands of
# different container kinds (`vector .* row_vector`, `matrix .* vector`) are
# expanded to that table's matrix rows before tracing (forward.jl
# `_lower_container_broadcast`). Reject scalar-array and RaggedVector operands
# with an actionable message, and leave any other untabulated combination (`.÷`)
# to the generic `anything` floor, which errors as soon as the result is used.
tracetype_by_head(::Base.BroadcastFunction, x::CanonicalExpr{<:Base.BroadcastFunction}) = begin
    _reject_scalar_array_elementwise(x)
    _reject_ragged_vector_arithmetic(x)
    invoke(tracetype_by_head, Tuple{Any,CanonicalExpr}, getfield(x, :head), x)
end
# Selecting scalar indices from the leading array-prefix of an
# `array[...] vector/matrix` peels those array dimensions. A partial selection
# leaves a shallower array (e.g. `array[N,T] vector[K] x; x[n]` is
# `array[T] vector[K]`); selecting the whole prefix leaves the native core. This
# general rule covers arbitrary array depth beyond the finite signature table
# below while preserving that table's core slice inference.
#
# The peeled type keeps the container's remaining sizes but not its data `value`,
# which describes the whole container. It is spelled out rather than as
# `remake(t, sizes...)`: with no sizes left — a scalar element of an
# `array[...] int` — that call is the size-keeping `remake(t)`, and the element
# came back typed as the whole array.
_strip_flat_marks(info::NamedTuple) =
    Base.structdiff(info, NamedTuple{(:nested_flat_owner, :ragged_storage, :given_row)})
_peeled_type(t, sizes) = StanType(center_type(t), Tuple(sizes), _strip_flat_marks(info(t)); value=missing)
tracetype_by_head(::typeof(getindex), x::CanonicalExpr{<:typeof(getindex),<:Tuple{<:StanExpr,Vararg{Any}}}) = begin
    value = x.args[1]
    indices = x.args[2:end]
    any(i -> i isa Colon, indices) && return tracetype(CanonicalExpr(getindex, value,
        (i isa Colon ? _colon_range_expr(value, j) : i for (j, i) in enumerate(indices))...))
    nl = l_ndim(type(value))
    if nl > 0 && !isempty(indices) && length(indices) < nl &&
        all(i -> i isa StanExpr2{<:types.int,0}, indices)
        return _peeled_type(type(value), stan_size(type(value))[length(indices)+1:end])
    elseif nl > 0 && length(indices) >= nl && all(i -> i isa StanExpr2{<:types.int,0}, indices[1:nl])
        core_type = _peeled_type(type(value), stan_size(type(value))[nl+1:end])
        rest = indices[nl+1:end]
        isempty(rest) && return core_type
        core = StanExpr(missing, core_type)
        return tracetype(CanonicalExpr(getindex, core, rest...))
    end
    t = invoke(tracetype_by_head, Tuple{Any,CanonicalExpr}, getfield(x, :head), x)
    # Only an index the signature table leaves untyped (`types.anything`, the
    # "tracetype not defined" result) takes the array-prefix rule below.
    center_type(t) === types.anything || return t
    # One index picks whole rows of a matrix.
    nl == 0 && stan_ndim(type(value)) == 2 && length(indices) == 1 &&
        return tracetype(CanonicalExpr(getindex, value, only(indices), _colon_range_expr(value, 2)))
    something(_array_multi_index_type(type(value), indices), t)
end
# Stan's multi-indexing of an array prefix: an `int` array (or a range) on an
# array axis keeps that axis with the index's length, a scalar `int` drops it,
# and the element type is unchanged — `array[S] matrix[K, K] L; L[idx]` is an
# `array[N] matrix[K, K]` for `array[N] int idx`. The signature table covers
# arrays of scalars, so this is reached only when it has no entry, e.g. for a
# whole-array gather of a plate's collected matrix cells (`L[stratum_idx]`).
# Only array-prefix axes are indexed here; `nothing` leaves the untyped result.
_array_multi_index_type(t::StanType, indices) = begin
    nl = l_ndim(t)
    (nl > 0 && 0 < length(indices) <= nl) || return nothing
    sizes = Any[]
    for i in indices
        i isa StanExpr2{<:types.int,0} && continue
        (i isa StanExpr2{<:types.int} && stan_ndim(type(i)) == 1) || return nothing
        push!(sizes, stan_size(type(i))[1])
    end
    isempty(sizes) && return nothing
    StanType(center_type(t), Tuple(vcat(sizes, collect(stan_size(t)[length(indices)+1:end]))), _strip_flat_marks(info(t)); value=missing)
end
# A colon on axis `j` is the full range of that axis (`index_shape`, so a
# constrained square matrix's second axis is its one declared size).
_colon_range_expr(x, j) = StanExpr(missing, StanType(types.int, (index_shape(x)[j],)))
# Field access via `Base.getfield(obj, position)` — `forward!(::GetPropertyExpr)`
# lowers `obj.name` to `getfield(obj, find_field_position(name))`. Kept on
# its own dispatch lane (rather than reusing `getindex`) so user-defined
# `Base.getindex(::usertype, ::int)` methods don't accidentally catch
# field accesses on usertypes.
tracetype_by_head(::typeof(Base.getfield), x::CanonicalExpr{<:typeof(Base.getfield),<:Tuple{<:StanExpr2{<:types.tup}, <:StanExpr2{<:types.int}}}) = x.args[1].type.info.arg_types[x.args[2].type.info.value]
# Julia tuple indexing `p[i]` on a plain positional tuple resolves to the same
# element type as `getfield(p, i)` — Julia permits both — so it reads the type
# from the tuple's `arg_types` rather than falling to the generic getindex rule
# (which yields `anything` and blocks any downstream use beyond `sum`). The
# user-defined `Base.getindex(::usertype, ::int)` methods register their own
# strictly-more-specific tracetype, so a usertype's element access is unaffected.
tracetype_by_head(::typeof(getindex), x::CanonicalExpr{<:typeof(getindex),<:Tuple{<:StanExpr2{<:types.tup}, <:StanExpr2{<:types.int}}}) =
    # An ARRAY of tuples (a plate's collected tuple cells) is indexed like any
    # array: `cells[i]` is the tuple element, not its `i`-th field.
    stan_ndim(type(x.args[1])) > 0 ?
        invoke(
            tracetype_by_head,
            Tuple{typeof(getindex),CanonicalExpr{<:typeof(getindex),<:Tuple{<:StanExpr,Vararg{Any}}}},
            getfield(x, :head), x,
        ) :
        x.args[1].type.info.arg_types[x.args[2].type.info.value]
# `T[d1, …, dS]`: getindex on a 0-dim type token upgrades it to a sized token.
# Retained `value = T` carries the center Stan type across resizings.
tracetype_by_head(::typeof(getindex), x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:types.tokenof{T},0},Vararg{Any}}}) where {T} = StanType(
    types.tokenof{T}, x.args[2:end]; value=T
)
# `typeof(x)` wraps x's inferred Stan type into a token of the same shape.
tracetype_by_head(::typeof(Base.typeof), x::CanonicalExpr{typeof(Base.typeof),<:Tuple{<:StanExpr}}) = begin
    xt = type(x.args[1])
    StanType(types.tokenof{center_type(xt)}, stan_size(xt); value=center_type(xt))
end

tracetype_by_head(::Colon, x::CanonicalExpr{Colon}) = StanType(types.int, (stan_call(+,stan_expr(1,1),stan_call(-,x.args[2],x.args[1])), ))
tracetype_by_head(::Val{:braces}, x::BracesExpr) = StanType(types.real, (stan_expr(length(x.args),length(x.args)),))
tracetype_by_head(::Val{:vect}, x::VectExpr) = StanType(types.vector, (stan_expr(length(x.args),length(x.args)),))
tracetype_by_head(::Val{:tuple}, x::TupleExpr) = StanType(types.tup; arg_types=map(type, x.args))
tracetype_by_head(::Val{:kw}, x::KwExpr) = type(x.args[2])
tracetype_by_head(::Val{:nt}, x::NamedTupleExpr) = StanType(types.ntup; arg_types=(;[
    kw.args[1]=>type(kw.args[2]) for kw in map(expr, x.args)
]...))
tracetype_by_head(::Val{:(::)}, x::DeclExpr) = x.args[1].type
tracetype_by_head(::Val{:for}, x::ForExpr) = StanType(types.anything)
tracetype_by_head(::Val{:while}, x::WhileExpr) = StanType(types.anything)
tracetype_by_head(::Val{:if}, x::IfExpr) = StanType(types.anything)
tracetype_by_head(::Val{:elseif}, x::ElseIfExpr) = StanType(types.anything)
# Julia gives short-circuit operators dedicated AST heads (`:&&` / `:||`),
# rather than callable function heads like `&` / `|`. Their Stan result is a
# scalar boolean (rendered as `int` elsewhere in the SLIC type system).
tracetype_by_head(::Val{:&&}, x::LogicalAndExpr) = StanType(types.bool)
tracetype_by_head(::Val{:||}, x::LogicalOrExpr) = StanType(types.bool)
# A ternary `cond ? a : b` is a real EXPRESSION, so its result type is the join
# of the two branch types (not the opaque `anything` an `if`-statement carries).
# `typejoin` follows the SLIC lattice (`int <: real`, `bool <: int`, constrained
# vectors `<: vector`, …), so `real ? real` → `real`, `int ? int` → `int`,
# `int ? real` → `real`. The size is taken from the then-branch; a genuine
# shape mismatch between branches is caught downstream by `stanc`. If either
# branch is itself untyped (`anything`), the join is `anything` and the ordinary
# `center_type != anything` assignment guard rejects it (now without crashing,
# since `TernaryExpr` renders via its own `show`).
tracetype_by_head(::Val{:ternary}, x::TernaryExpr) = StanType(
    typejoin(center_type(x.args[2]), center_type(x.args[3])),
    stan_size(x.args[2]),
)
tracetype_by_head(::Val{:block}, x::BlockExpr) = error("tracetype(::BlockExpr) not implemented — block expressions don't carry a result type; refactor the caller to trace the final expression instead.")#tracetype(expr(x.args[end]))

autokwargs(::CanonicalExpr) = (;)
# `type=T` kwarg: `forward!(::Type{<:types.anything})` wraps the symbol as a
# `tokenof{T}` StanExpr whose `.value` carries the raw Type. Unwrap so
# `StanType(ct, size; …)` receives a bare Type as it expects.
_unwrap_type_kwarg(ct::StanExpr2{<:types.tokenof,0}) = type(ct).info.value
_unwrap_type_kwarg(ct) = ct
# Check the combination HERE, where the distribution-implied keys are still
# distinguishable from the author's own, so the message can say which is which.
# `autotype(::StanType)` re-checks (it has direct callers too); the second pass
# is over an already-valid bag and is a no-op.
autotype(x::StanExpr) = begin
    implied = autokwargs(expr(x))
    kw = merge(implied, expr(x).kwargs)
    _fold_constraints(nothing, kw; implied=keys(implied))   # validates; result unused
    autotype(type(x); kw...)
end
# A size, a range bound, an index and an `::int` result are integers. `k / 2` is a
# real, as in Julia (`_lower_integer_quotient`, forward.jl), and stanc refuses a
# real in each of these places, so it is refused here, naming `÷`.
_is_real_scalar(s::StanExpr) =
    stan_ndim(s) == 0 && center_type(s) <: types.real && !(center_type(s) <: types.int)
_is_real_scalar(s) = s isa AbstractFloat
_check_integer(s, what, role) = _is_real_scalar(s) && error(
    what, " is the real `", _stan_snippet(s), "`, but ", role, " must be an integer.",
    s isa StanExpr ? " `/` gives a real (as in Julia); write `÷` for integer division. " *
        "`^` gives a real too; write `k * k` for an integer square." : "")
# A call to a `@deffun` that no method matches has no definition, so stanc would
# report its name as undeclared. A native Stan function StanBlocks has no
# signature for looks the same, but stanc resolves it.
_check_call_resolves(rv) = nothing
_check_call_resolves(rv::StanExpr) = begin
    center_type(rv) === types.anything && expr(rv) isa CanonicalExpr || return
    x = expr(rv)
    f = head(x)
    f isa Function && udf_backed(f) && !native_backed(f) && fundef(x) === nothing || return
    error(
        "`", short_expr(x), "` matches no method of `", func_name(f), "`: every `@deffun` method of it ",
        "declares other argument types. Pass the types one of them declares, or add a method for these."
    )
end
_check_integer_size(s, what) = _check_integer(s, what, "a size")
# `rep_vector(v, n)` is sized by its own argument, which Stan takes as an `int`.
_check_result_sizes(x, rv) = nothing
_check_result_sizes(x::CanonicalExpr, rv::StanExpr) = for s in stan_size(rv)
    _is_real_scalar(s) && any(a -> a === s, x.args) &&
        _check_integer_size(s, "The size of `$(short_expr(x))`")
end
# The range every element of a transform-only center already lies in
# (`_transform_only_constraints`, forward.jl).
_element_range(::Type{<:Union{types.simplex,types.stochastic_matrix}}) = (0.0, 1.0)
_element_range(::Type{<:Union{types.corr_matrix,types.cholesky_factor_corr}}) = (-1.0, 1.0)
_element_range(::Type) = (-Inf, Inf)
autotype(x::StanType; kwargs...) = begin
    ct = _unwrap_type_kwarg(get(kwargs, :type, center_type(x)))
    nsize = [
        kwargs[key]
        for key in (:m, :n, :o) if key in keys(kwargs)
    ]
    size = length(nsize) > 0 ? (nsize..., ) : get(kwargs, :size, stan_size(x))
    (length(nsize) > 0 || haskey(kwargs, :size)) &&
        foreach(s -> _check_integer_size(s, "A declared size"), size)
    (ct in (types.anything, types.real)) && (ct = [types.real, types.vector, types.matrix][1+length(size)])
    cons = _fold_constraints(nothing, kwargs)
    # A `simplex` / matrix center takes no declaration bound (forward.jl).
    _transform_only_center(ct) &&
        (cons = _transform_only_constraints(ct, cons; label="A `$(nameof(ct))` declaration"))
    StanType(ct, size; cons...)
end

# The function a `@deffun` with `N` keyword arguments defines its body on:
# `kwcall{N}()(kwargs..., f, args...)`, after Julia's `Core.kwcall`. `N` is part
# of the emitted name (`kwcall_f`, `kwcall2_f`, `kwcall3_f`) because Stan tells
# overloads apart by argument types alone: `f(x; a, b)` and `f(x, y; a)` would
# both be `kwcall_f(real, real, real)`.
#
# The type is lowercase because `nameof` of such a function is the name of its
# type. A `nameof` method would match every `nameof(f)` of a function not known at
# compile time, and loading StanBlocks would discard the compiled code of packages
# that make such a call (snag `nameof-method-fo-c3c7fab3`).
struct kwcall{N} <: Function end
Base.show(io::IO, ::kwcall) = print(io, "kwcall")
# A call with keywords draws where the function it stands for does.
_is_draw(x::CanonicalExpr{kwcall{N}}) where {N} = length(x.args) > N && _is_rng_callee(getvalue(x.args[N+1]))

# The name of the function that a call stands for.
_called_name(x) = nameof(head(x))
_called_name(x::CanonicalExpr{kwcall{N}}) where {N} = nameof(getvalue(x.args[N+1]))
# The definition of a Stan function whose body writes into the argument `name`.
_refuse_argument_write(x, name) = error(
    "@deffun ($(_called_name(x))): the body writes into its argument `$name` (an indexed or broadcast `.=` write, ",
    "or a call of a function that writes there). Stan passes arguments read-only, and in Julia the write would ",
    "change the caller's array. Copy it into a local first (`$(name)_copy = $name`) and write into the copy.",
    head(x) isa kwcall ? " A function with keyword arguments has a Stan function of its own, with `@inline` too." : "")
# A traced `body`, in which a function that is inlined can write into one of the arguments `names`
# too, as `put(v, 7.0)` does. That is not to be seen in the source of the body.
_unwritten_arguments(body, x, names) = begin
    _visit_nodes!(body) do s
        s isa Union{AssignmentExpr,UpdatingExpr} || return
        name = _base_lhs_symbol(s.args[1])
        name in names && _refuse_argument_write(x, name)
    end
    body
end

struct StanFunction3
    docstring::AbstractString
    rv_type::StanType
    # `parent` identifies the function for `func_name` mangling. For
    # @deffun UDFs it's the bare `Function` value; for lifted closures
    # (phase 2-deeper) it's the closure StanExpr, whose `func_name`
    # specialisation produces `closure_<id>` so the synthesised Stan
    # function name matches what call sites already emit.
    parent
    args::NamedTuple
    body::Vector
    source::Union{Nothing,LineNumberNode}
end
StanFunction3(docstring, rv_type, parent, args, body) =
    StanFunction3(docstring, rv_type, parent, args, body, nothing)

# A Stan function parameter has no sizes, so a size of a captured value (a closed
# over `matrix A`) is read from the parameter at the body top, once and only when
# the body uses it: `int A_m = dims(A)[1];`, as the preamble does for a declared
# argument. `_capture_parameters` (closures.jl) chose names the definition does
# not use otherwise. A size that is a parameter itself (a captured `m`) is in
# scope already.
_capture_dim_binds(f::StanFunction3) = begin
    # Cheap first pass, no body render: a function with no sized capture has no
    # candidates and returns immediately.
    captures = OrderedDict{Tuple{Symbol,String},Any}()
    foreach(c -> _collect_captures!(captures, c), _closure_arguments!([], f.args))
    cands = OrderedDict{Symbol,String}()
    params = Set{Any}(expr(v) for v in values(captures))
    for v in values(captures), (i, sz) in enumerate(stan_size(v))
        e = expr(sz)
        (e isa Symbol && !(e in params)) || continue
        axis = stan_dim_index(center_type(v), stan_ndim(v), i)
        get!(() -> string("int ", _stan_identifier(e), " = dims(", _stan_reference(expr(v)), ")[", axis, "];"), cands, e)
    end
    isempty(cands) && return String[]
    body_str = sprint(io0 -> show(StanIO(io0), StanBlock(Symbol(), f.body)))
    String[bind for (e, bind) in cands
           if occursin(Regex("\\b" * string(_stan_identifier(e)) * "\\b"), body_str)]
end

function Base.show(io::IO, f::StanFunction3)
    try
        # Materialize any referenced captured-param dims at the body top so a
        # `vector[A_m]`-style belief size (A a hoisted closure capture) resolves.
        binds = try
            _capture_dim_binds(f)
        catch
            String[]
        end
        body = isempty(binds) ? f.body : vcat(binds, f.body)
        # The leading comment renders on its own line, so it must not consume
        # the signature's break budget: feeding it to `autoprint` lets a
        # provenance comment flip a short signature to broken layout (a value
        # twin then differs from its `@deffun` twin by layout, not content).
        print(io, f.docstring)
        autoprint(
            io,
            sigtype(f.rv_type), " ", _emitted_func_name(io, f.parent, f.args), "(", func_args(f.args), ")",
            StanBlock(Symbol(), body),
        )
    catch e
        _is_stanblocks_error(e) && rethrow()
        bt = catch_backtrace()
        structured = _diagnostic_from_error(:slic_lowering_error, e, f.source)
        throw(StanBlocksError(:transpile, "function", (e, bt, Any[], structured)))
    end
end

# The Julia target runs numerics, also under AD, so it keeps full
# specialization inside the compiler's `@nospecialize` region (slic.jl).
@specialize
# Runtime half of the bounded Julia target for `@deffun`.  The macro-side
# lowering below routes global calls through
# `jcall(Val(name), _JuliaCallScope{def_mod}(), ...)`: ordinary Julia/user
# functions resolve in the definition module, while the deliberately small Stan
# compatibility set gets methods here.  Keeping the compatibility dispatch
# internal avoids adding broad methods to Base.
# These methods forward to Julia's own functions, but this module rebinds some
# Base names to SLIC builtins (`hcat`, `reshape`, ...; `@builtin_module`), and
# a builtin's `@juliacompat` body routes back through `jcall`.  Spell such a
# callee `Base.<name>` here: a bare shadowed name recurses without bound.
#
# The definition module rides in the TYPE of the scope argument.  Inference
# never propagates a `Module` constant into a callee (a module is a mutable
# value), so a lookup on a `Module` argument infers `Any` and every call in a
# `@juliacompat` body would dispatch dynamically.  As a type parameter the
# module is static, and the callee's binding resolves during inference.
# Plain `Module` scopes stay accepted for callers that hold a module value,
# such as descriptor layout evaluation.
#
# `jcall` declares no keyword arguments, and its keyword calls are
# `Core.kwcall` methods written out (as Base forwards `invokelatest`).  A
# `; kwargs...` signature would put Julia's generated keyword-body function
# between every lowered call and its callee.  When `@juliacompat` helpers call
# helpers, that same `jcall` -> body pair nests, inference's recursion limit
# widens it, and the helpers infer `Any`: every call in their loops then
# dispatched at run time (snag `juliacompat-inne-4b5d98b3`).  `Vararg{Any,N}`
# makes a call that is not inlined compile for its own arity, where a plain
# `args...` is compiled as a widened `Vararg` once it is longer than the method
# table's other signatures.  No compatibility shim takes keywords, so a keyword
# call goes to the resolved binding.
#
# `Rows` is `true` in the scope of a `@juliacompat` method's own body, where a
# Stan row vector is held as a row (`_julia_row`, below); the source recorded
# for ReactiveKernels and every `Module` scope keep `false`, and with it the
# plain vectors they always had (todo `1xk2in0`).
struct _JuliaCallScope{M,Rows} end
_JuliaCallScope{M}() where {M} = _JuliaCallScope{M,false}()
const _JuliaScope = Union{Module,_JuliaCallScope}
const _JuliaRowScope = _JuliaCallScope{<:Any,true}
# The scopes in which a value may be held as a row (`_julia_row`): a body's own,
# and descriptor evaluation's.
const _JuliaOrientedScope = Union{Module,_JuliaRowScope}
_jcall_callee(mod::Module, ::Val{name}) where {name} = getglobal(mod, name)
_jcall_callee(::_JuliaCallScope{M}, ::Val{name}) where {M,name} = getglobal(M, name)
# Names a function of the author's module that has the name of one of Stan's, such as
# `square`, for which `jcall` has methods. The lowering calls it `_own_spelling(:square)`.
struct _JuliaOwn{name} end
_jcall_callee(::_JuliaCallScope{M}, ::Val{_JuliaOwn{name}}) where {M,name} = getglobal(M, name)
const _OWN_MARK = "'own"
_own_spelling(name::Symbol) = Symbol(name, _OWN_MARK)
_is_own_spelling(name::Symbol) = endswith(string(name), _OWN_MARK)
_plain_spelling(name::Symbol) = _is_own_spelling(name) ? Symbol(chopsuffix(string(name), _OWN_MARK)) : name
# To ask a module for `Base.exp` gives the name that meaning there for good, and the block of
# definitions that asks could not define an `exp` of its own any more. So a name that the module
# hasn't used yet is looked up in the modules that it uses. Julia 1.12 has no such rule.
@static if VERSION < v"1.12-"
    _module_of(mod, name::Symbol) = Base.isbindingresolved(mod, name) ? mod : begin
        used = ccall(:jl_module_usings, Any, (Any,), mod)
        at = findfirst(m -> Base.isexported(m, name) && isdefined(m, name), used)
        at === nothing ? nothing : used[at]
    end
else
    _module_of(mod, name::Symbol) = mod
end
_module_binds(mod, name::Symbol) = (name = _plain_spelling(name); m = _module_of(mod, name); m !== nothing && isdefined(m, name))
_module_global(mod, name::Symbol) = (name = _plain_spelling(name); getglobal(something(_module_of(mod, name), mod), name))
# In a body's own scope another helper's result is a row again when that helper
# declares a `row_vector` result: its method hands its caller a plain vector, as
# it hands every caller, and `@juliacompat` defines `_julia_result_kind` for
# its argument types. `jcall` re-orients the result in its own frame
# (`_julia_result`): a wrapper frame between `jcall` and the helper would nest
# as a pair when helpers call helpers, and inference's recursion limit would
# widen it and lose the result type, as the keyword body `jcall` once had did.
# Every function argument is typed by a static parameter, so a helper and a
# function it is passed (`f(g, x)`) are compiled for what they are, never for
# `::Function`. In any other scope `_julia_result` returns the result as is.
struct _JuliaRowResult end
_julia_result_kind(::F, ::Type{T}) where {F,T} = nothing
# Whether a function writes into the argument that it gets at a place: a number, the name of a
# keyword, or 0 for any of them. A function `f!`, an `@inline` one and a closure can. The type of
# the function tells, so the compiler drops a copy that only such a function needs
# (`_deffun_julia_if_writes`). A function of plain Julia, of which nothing is noted, writes where its
# name ends in `!`.
_julia_writes(f, at::Val) = _julia_named_writer(f) && !_julia_noted(f) || _julia_writes_through(f, at)
_julia_named_writer(f) = false
@generated _julia_named_writer(::F) where {F<:Function} = isdefined(F, :instance) && endswith(string(nameof(F.instance)), "!")
# Where a function hands its argument to others, which can get a method that writes later, they tell.
_julia_writes_through(f, at::Val) = _julia_any_writes(_julia_writing_deciders(f, at))
_julia_writing_deciders(f, ::Val) = ()
_julia_any_writes(::Tuple{}) = false
_julia_any_writes(deciders::Tuple) = _julia_writes(first(deciders)...) || _julia_any_writes(Base.tail(deciders))
# Whether it is known what a function `f!` does with its arguments (`_register_julia_writes!`).
_julia_noted(f) = false
# Asks the same without the places that `f` writes into only where a function that it gets does so,
# as `total(f, v) = sum([f(e) for e in v])`. Who calls `f` asks that function itself.
struct _JuliaBesides{F}
    f::F
end
_julia_writes_besides(f, at::Val) = false
_julia_writes(b::_JuliaBesides, at::Val) = _julia_named_writer(b.f) && !_julia_noted(b.f) || _julia_writes_besides(b.f, at) || _julia_writes_through(b.f, at)
# A local function that isn't bound yet, which can turn out to write.
struct _JuliaUnbound end
_julia_writes(::_JuliaUnbound, ::Val) = true
# A tuple or an array of functions, for one of which `fs[i]` stands.
_julia_writes(fs::Union{Tuple,NamedTuple}, at::Val) = _julia_any_writes(map(f -> (f, at), values(fs)))
_julia_writes(fs::AbstractArray, at::Val) = any(f -> _julia_writes(f, at), fs)
_julia_writes(::AbstractArray{<:Union{Number,AbstractArray}}, ::Val) = false
# Whether a function that is called with `n` arguments (`nothing` where that isn't known) gives back
# the one at a place itself, as `idf(v) = v` does (`_gives_back`).
_julia_gives_back(f, at::Val, n::Val) = !(at isa Val{_OUTSIDE}) && _julia_named_writer(f) && !_julia_noted(f) || _julia_any_gives_back(_julia_giving_ways(f, at, n))
_julia_giving_ways(f, ::Val, ::Val) = ()
# In `f(g(w))` both must. `ways` has such a tuple of functions for each way to give it back.
_julia_all_give_back(::Tuple{}) = true
_julia_all_give_back(needs::Tuple) = _julia_gives_back(first(needs)...) && _julia_all_give_back(Base.tail(needs))
_julia_any_gives_back(::Tuple{}) = false
_julia_any_gives_back(ways::Tuple) = _julia_all_give_back(first(ways)) || _julia_any_gives_back(Base.tail(ways))
_julia_gives_back(fs::Union{Tuple,NamedTuple}, at::Val, n::Val) = _julia_any_gives_back(map(f -> ((f, at, n),), values(fs)))
_julia_gives_back(fs::AbstractArray, at::Val, n::Val) = any(f -> _julia_gives_back(f, at, n), fs)
_julia_gives_back(::AbstractArray{<:Union{Number,AbstractArray}}, ::Val, ::Val) = false
# The place of the arrays that a closure holds, as `w` in `z -> begin w[1] = z; 0.0 end` and in `z -> w`.
const _OUTSIDE = :__outside__
# Functions that take numbers only, so that `exp.(v)` can't give back what it was given.
const _NUMBER_FUNCTIONS = (:exp, :log, :sqrt, :abs, :expm1, :log1p, :logit, :inv_logit, :log1p_exp, :log_inv_logit, :sin, :cos, :tan, :tanh, :square, :inv, :Phi)
# A closure that writes into the arguments at the places `P`. `G` has the places of those that it
# gives back, each with the least and the greatest number of arguments.
struct _JuliaWriter{P,G,F} <: Function
    f::F
end
_JuliaWriter{P,G}(f::F) where {P,G,F} = _JuliaWriter{P,G,F}(f)
# A method with `options...` would be compiled apart where one such closure calls another, and
# then allocates in each call.
(w::_JuliaWriter)(args::Vararg{Any,N}) where {N} = w.f(args...)
Core.kwcall(options::NamedTuple, w::_JuliaWriter, args::Vararg{Any,N}) where {N} = Core.kwcall(options, w.f, args...)
@generated _julia_writes(::_JuliaWriter{P}, ::Val{at}) where {P,at} =
    at === 0 ? any(!=(_OUTSIDE), P) : at === _OUTSIDE ? at in P : 0 in P || at in P
@generated _julia_gives_back(::_JuliaWriter{P,G}, ::Val{at}, ::Val{n}) where {P,G,at,n} =
    any(((place, least, most),) -> (place === at || (at === 0 || place === 0) && at !== _OUTSIDE && place !== _OUTSIDE) && (isnothing(n) || least <= n <= most), G)
# `given` has the places that it gives back if other functions do, each with these (`_julia_any_gives_back`).
_julia_writer(f, places::Val, more::Val, gives::Val, deciders, given::Tuple) =
    _julia_writer(f, places, more, _julia_giving(gives, given...), deciders)
_julia_giving(gives::Val) = gives
_julia_giving(gives::Val{G}, (place, needs)::Tuple{Val{P},Tuple}, given::Vararg{Any,N}) where {G,P,N} =
    _julia_giving(_julia_all_give_back(needs) ? Val{(G..., P)}() : gives, given...)
_julia_writer(f, ::Val{P}, ::Val{Q}, ::Val{G}, deciders) where {P,Q,G} =
    _julia_any_writes(deciders) ? _JuliaWriter{(P..., Q...),G}(f) : P === () && G === () ? f : _JuliaWriter{P,G}(f)
# What `_written_places` finds for a function `f!` or an `@inline` one, each kept by a method, and
# `()` for a function that was looked at. `nothing` for any other function.
function _written_place end
# The same for the function that a call of it gives back (`_result_places`).
function _made_place end
# Which arguments such a function gives back itself (`_gives_back`).
function _given_place end
_noted_places(f, noted_by=_written_place) = begin
    noted = Set{Any}(Base.unwrap_unionall(m.sig).parameters[3].parameters[1] for m in methods(noted_by, Tuple{typeof(f),Val}))
    isempty(noted) ? nothing : delete!(noted, ())
end
# The functions that decide what `f` writes into (`:writes`) or gives back (`:gives`), by name, each
# kept by a method: to read its signature needs no compilation.
function _asked_by end
_note_asked!(f, kind, names, mod) = isempty(names) || _register_julia_places!(_asked_by, f, ((kind, names...),), mod)
# Whether `f` decides already what `g` does, directly or through others. If each decided the other,
# they would ask forever. These have loops, as a closure over `f` would be compiled for each function.
function _julia_decides(@nospecialize(f), @nospecialize(g), kind::Symbol, seen::Base.IdSet{Any})
    g === f && return true
    (g isa Function && !(g in seen)) || return false
    push!(seen, g)
    for m in methods(_asked_by, Tuple{typeof(g),Val})
        noted = Base.unwrap_unionall(m.sig).parameters[3].parameters[1]
        (noted === () || noted[1] !== kind) && continue
        for n in Base.tail(noted)
            _julia_decides(f, _julia_decider(n, m.module), kind, seen) && return true
        end
    end
    false
end
# Those of the names that `f` doesn't decide.
function _undecided(@nospecialize(f), names::Vector{Symbol}, kind::Symbol, mod::Module)
    left = Set{Symbol}()
    for n in names
        _julia_decides(f, _julia_decider(n, mod), kind, Base.IdSet{Any}()) || push!(left, n)
    end
    left
end
# The function of that name, if there is one by now.
_julia_decider(name::Symbol, mod::Module) = _module_binds(mod, name) ? _module_global(mod, name) : nothing
# The name in `(if @isdefined(g); g end, Val(1))`.
_decider_name(x) = x.args[1].args[2]
# Methods are added once only, because a module that is being precompiled can't replace one.
function _register_julia_writes!(f, places, through, mod)
    F = typeof(f)
    has(g, at) = any(m -> m.sig == Tuple{typeof(getglobal(@__MODULE__, g)),F,at}, methods(getglobal(@__MODULE__, g), Tuple{F,at}))
    define(g, at, value) = slic_eval(mod, :($(GlobalRef(@__MODULE__, g))(::$F, ::$at) = $value))
    add(g, at, value) = has(g, at) || define(g, at, value)
    any(m -> m.sig == Tuple{typeof(_julia_noted),F}, methods(_julia_noted, Tuple{F})) ||
        slic_eval(mod, :($(GlobalRef(@__MODULE__, :_julia_noted))(::$F) = true))
    for place in ((), places...)
        add(:_written_place, Val{place}, nothing)
        place === () && continue
        for g in (:_julia_writes, (place[2] === nothing ? (:_julia_writes_besides,) : ())...)
            add(g, place[1] === 0 ? Val : Val{place[1]}, true)
            add(g, Val{0}, true)
        end
    end
    asked = _undecided(f, Symbol[_decider_name(d) for (_, deciders) in through for d in deciders.args], :writes, mod)
    for (at, deciders) in through
        deciders = filter(d -> _decider_name(d) in asked, deciders.args)
        isempty(deciders) && continue
        at = at === 0 ? Val : Val{at}
        # Another method of the function hands it to other ones.
        has(:_julia_writing_deciders, at) ? foreach(g -> add(g, at, true), (:_julia_writes, :_julia_writes_besides)) :
            define(:_julia_writing_deciders, at, Expr(:tuple, deciders...))
        add(:_julia_writes, Val{0}, true)
    end
    _note_asked!(f, :writes, sort!(collect(asked)), mod)
end
function _register_julia_places!(noted_by, f, places, mod)
    for place in ((), places...)
        at = Val{place}
        any(m -> m.sig == Tuple{typeof(noted_by),typeof(f),at}, methods(noted_by, Tuple{typeof(f),at})) ||
            slic_eval(mod, :($(GlobalRef(@__MODULE__, nameof(noted_by)))(::$(typeof(f)), ::$at) = nothing))
    end
end
# `later` has a place, the number of arguments and the functions that must give it back too, where
# these are defined later.
function _register_julia_gives!(f, places, later, mod)
    _register_julia_places!(_given_place, f, places, mod)
    always = [(place, counts, nothing) for (place, needs, counts) in places if needs === () && !(place isa Tuple)]
    deciding = _undecided(f, Symbol[_decider_name(d) for way in later for d in way[3].args], :gives, mod)
    later = [way for way in later if all(d -> _decider_name(d) in deciding, way[3].args)]
    _note_asked!(f, :gives, sort!(collect(deciding)), mod)
    ways(p, c) = Expr(:tuple, (needs for (q, d, needs) in later if q == p && d == c)...)
    for (place, counts, value) in Iterators.flatten((always, ((p, c, ways(p, c)) for (p, c, _) in later)))
        asked, value = isnothing(value) ? (_julia_gives_back, true) : (_julia_giving_ways, value)
        any_number = place === 0 || isnothing(counts) || last(counts) === typemax(Int)
        for at in (place === 0 ? Val : Val{place}, Val{0}), n in (any_number ? (Val,) : (Val{nothing}, (Val{n} for n in counts[1]:counts[2])...))
            sig = Tuple{typeof(asked),typeof(f),at,n}
            any(m -> m.sig == sig, methods(asked, Tuple{typeof(f),at,n})) ||
                slic_eval(mod, :($(GlobalRef(@__MODULE__, nameof(asked)))(::$(typeof(f)), ::$at, ::$n) = $value))
        end
    end
end
_julia_result(::Union{_JuliaScope,Nothing}, ::F, args::Tuple, result) where {F} = result
_julia_result(::_JuliaRowScope, f::F, args::Tuple, result) where {F} =
    _julia_oriented(_julia_result_kind(f, typeof(args)), result)
# A number is no row, whatever gave it.
_julia_result(::_JuliaRowScope, f::F, args::Tuple, result::Number) where {F} = result
_julia_oriented(::Nothing, result) = result
_julia_oriented(::_JuliaRowResult, result) = _julia_row(result)
_julia_oriented(::_JuliaRowResult, result::Number) = result
# A `@juliacompat` method whose result can be or hold a row that it does not declare has a
# second one of the same signature, `_julia_held`, which hands a row on as a row. Another
# method's body calls that one. Every method says whether it has one in `_julia_places`,
# below, which is defined together with it: a call then finds the same method of both, and a
# new definition replaces both. Only a method written in plain Julia says nothing: where it
# is more specific than one that has a `_julia_held`, such a call does not reach it.
function _julia_held end
# Whether a function has `@juliacompat` methods. Each definition says so.
_julia_declares(f) = false
# Whether one of them is for a `row_vector[n]`, which takes a plain vector as well.
_julia_declares_row(f) = false
_julia_array_entries(x) = x
_julia_array_entries(x::LinearAlgebra.AdjOrTransAbsVec) = Base.vec(x)
# The same for an argument of the Julia type `T`, if that takes them.
_julia_array_entries(x, ::Type) = x
_julia_array_entries(x::LinearAlgebra.AdjOrTransAbsVec, ::Type{T}) where {T} = Base.vec(x) isa T ? Base.vec(x) : x
# Which method a call with rows is of. Julia counts a row as a matrix, so its own dispatch
# would hand one to a method for matrices, and a function of an array or of `any_vector`
# takes none. Every `@juliacompat` method therefore has one of `_julia_row_places` that takes
# the marks below where Stan takes a row: for `row_vector[n]`, `any_vector[n]`, `anything[n]`
# and an argument without a type, and the second one for an array too. Asked with a row's mark
# instead of the row, Julia finds the method that Stan does. In Julia the row of an array is
# the same as one of a matrix, so the second mark is for a function that takes no row vector.
# A `row_vector[n]` takes no plain vector there, as it takes no column in Stan: a column beside
# a row goes to a method that does. Where none does, it can still be a row of plain Julia,
# and the types of the methods themselves decide, which are those of `_julia_places`.
struct _JuliaRowArgument{T} end
struct _JuliaEntryArgument{T} end
_julia_row_argument(x) = x
_julia_row_argument(x::LinearAlgebra.AdjOrTransAbsVec) = _JuliaRowArgument{eltype(x)}()
_julia_entry_argument(x) = x
_julia_entry_argument(x::LinearAlgebra.AdjOrTransAbsVec) = _JuliaEntryArgument{eltype(x)}()
# What both give: the method's signature `S`; what its result needs, `:held` that
# `_julia_held` is called, `:row` that a declared row is made one again, `:plain` nothing; the
# positions `M` of the arguments declared a matrix; the types `W` of its keywords; and the
# positions `E` of the arguments that take a row or a column, declared `any_vector[n]` or
# `anything[n]`.
struct _JuliaDeclared{S,Needs,M,W,E} end
function _julia_places end
function _julia_row_places end
# A row in one of those is no argument of the Julia method, whose types stay as they are: a
# wider one would make calls ambiguous that have no row at all. A second method of the same
# body, `_julia_taken`, takes it, and gives the result as it is.
function _julia_taken end
# The choice: the arguments as given, all rows as their entries, or the method with the
# signature `S`, by `invoke`. All of this is known when the caller is compiled.
struct _JuliaChosen{Mode,S,Needs,W,E} end
_julia_mode(::_JuliaChosen{Mode}) where {Mode} = Mode
_julia_needs(::_JuliaChosen{Mode,S,Needs}) where {Mode,S,Needs} = Needs
_julia_given(::Nothing) = _JuliaChosen{:given,Tuple{},:unknown,@NamedTuple{},()}()
_julia_given(::_JuliaDeclared{S,Needs,M,W,E}) where {S,Needs,M,W,E} = _JuliaChosen{:given,S,Needs,W,E}()
_julia_picked(::_JuliaDeclared{S,Needs,M,W,E}) where {S,Needs,M,W,E} = _JuliaChosen{:picked,S,Needs,W,E}()
@inline _julia_declared(f::F, args::Tuple, places::P=_julia_places) where {F,P} =
    hasmethod(places, typeof((f, args...))) ? places(f, args...) : nothing
@inline function _julia_choice(f::F, args::Tuple) where {F}
    flat = map(_julia_array_entries, args)
    rows = typeof(flat) !== typeof(args)
    if _julia_declares(f)
        rows || return _julia_column_choice(f, args)
        found = _julia_declared(f, map(_julia_row_argument, args), _julia_row_places)
        found === nothing || return _julia_picked(found)
        found = _julia_declared(f, map(_julia_entry_argument, args), _julia_row_places)
        found === nothing || return _julia_picked(found)
        # What no function in Stan takes: a Julia type that a row has, a vector, a matrix. The
        # method is Julia's own choice, unless that is none or takes a row for a matrix.
        own, other = _julia_declared(f, args), _julia_declared(f, args, _julia_row_places)
        own === nothing || _julia_as_matrix(own, args) || return _julia_given(own)
        other === nothing || _julia_as_matrix(other, args) || return _julia_picked(other)
        found = _julia_declared(f, flat)
        found === nothing || return _julia_picked(found)
        own === nothing || return _julia_given(own)
        other === nothing || return _julia_picked(other)
    end
    rows && !hasmethod(f, typeof(args)) && hasmethod(f, typeof(flat)) ?
        _JuliaChosen{:flat,Tuple{},:unknown,@NamedTuple{},()}() : _julia_given(nothing)
end
# A column goes to another method than the one for a `row_vector[n]`, if there is one.
@inline function _julia_column_choice(f::F, args::Tuple) where {F}
    own = _julia_declared(f, args)
    _julia_declares_row(f) || return _julia_given(own)
    found = _julia_declared(f, args, _julia_row_places)
    found === nothing || found === own ? _julia_given(own) : _julia_picked(found)
end
_julia_is_row_type(T) = T <: LinearAlgebra.AdjOrTransAbsVec
@generated _julia_as_matrix(::_JuliaDeclared{S,Needs,M}, args::Tuple) where {S,Needs,M} =
    any(i -> i <= length(args.parameters) && _julia_is_row_type(args.parameters[i]), M)
# A row stays one where the method's argument can be a row, and is passed as its entries
# elsewhere.
@inline _julia_placed(choice::_JuliaChosen, args::Tuple) = _julia_mode(choice) === :given ? args :
    _julia_mode(choice) === :flat ? map(_julia_array_entries, args) :
    _julia_placed_by(_julia_takes_row(choice, args) ? _julia_taken_signature(choice, args) : _julia_signature(choice, args), args)
# Whether one of the rows is for an argument that takes a row or a column.
@generated _julia_takes_row(::_JuliaChosen{Mode,S,Needs,W,E}, args::Tuple) where {Mode,S,Needs,W,E} =
    any(i -> i <= length(args.parameters) && _julia_is_row_type(args.parameters[i]), E)
@generated _julia_placed_by(::Type{S}, args::Tuple) where {S} = Expr(:tuple,
    (_julia_is_row_type(T) && !(T <: fieldtype(S, i)) ? :(_julia_array_entries(args[$i])) : :(args[$i])
        for (i, T) in enumerate(args.parameters))...)
@generated function _julia_placed_options(::_JuliaChosen{Mode,S,Needs,W}, options::NamedTuple{names}) where {Mode,S,Needs,W,names}
    flat(i, name) = _julia_is_row_type(fieldtype(options, i)) && hasfield(W, name) && !(fieldtype(options, i) <: fieldtype(W, name))
    any(splat(flat), enumerate(names)) || return :options
    values = (flat(i, name) ? :(_julia_array_entries(options[$i])) : :(options[$i]) for (i, name) in enumerate(names))
    :(NamedTuple{names}($(Expr(:tuple, values...))))
end
# The signature by which `invoke` finds that method: a row in it can fit another one better.
# With a first argument `f` it is the one of a companion like `_julia_held`.
@generated function _julia_signature(::_JuliaChosen{Mode,S}, args::Tuple, f...) where {Mode,S}
    types = Any[S.parameters...]
    tail = !isempty(types) && Base.isvarargtype(types[end]) ? pop!(types) : nothing
    n = length(args.parameters)
    Tuple{f...,(n < length(types) || tail === nothing ? types[1:min(n, end)] : Any[types; tail])...}
end
# The one of its `_julia_taken`.
_julia_row_or(T) = Union{T,LinearAlgebra.AdjOrTransAbsVec}
@generated function _julia_taken_signature(::_JuliaChosen{Mode,S,Needs,W,E}, args::Tuple, f...) where {Mode,S,Needs,W,E}
    types = Any[S.parameters...]
    foreach(i -> types[i] = _julia_row_or(types[i]), E)
    :(_julia_signature(_JuliaChosen{Mode,$(Tuple{types...}),Needs,W,E}(), args, f...))
end
jcall(f, args::Vararg{Any,N}) where {N} = f(args...)
function jcall(tag::Val, scope::_JuliaScope, args::Vararg{Any,N}) where {N}
    f = _jcall_callee(scope, tag)
    _julia_result(scope, f, args, f(args...))
end
Core.kwcall(kwargs::NamedTuple, ::typeof(jcall), f, args::Vararg{Any,N}) where {N} =
    f(args...; kwargs...)
function Core.kwcall(kwargs::NamedTuple, ::typeof(jcall), tag::Val, scope::_JuliaScope, args::Vararg{Any,N}) where {N}
    f = _jcall_callee(scope, tag)
    _julia_result(scope, f, args, f(args...; kwargs...))
end
# The same for a call that a method's own body makes of a function no builtin stands for
# (`_deffun_julia_may_hold`). It is no part of `jcall`, whose body ReactiveKernels translates.
# These are generated so that each is compiled for exactly the types it is called with. Julia
# would compile a method with a tail of arguments for `::Function`, where a function is one of
# them, and the choice would be made at run time there. An argument that is an `Int` or a
# `Float64` takes one of two such calls. Where the types are not known exactly, as for `x...`
# of a vector or several such numbers, Julia infers the result from the ordinary body
# (`_julia_called`), which gives the same. It does so only where the generated one asks for
# the types of the arguments, so they are passed here.
_julia_call_source(types, scope, options, given...) = quote
    $(Expr(:meta, :inline))
    choice = _julia_choice(f, args)
    placed = _julia_placed(choice, args)
    $(given...)
    if _julia_takes_row(choice, args)
        taken = $(Expr(:call, :invoke, options..., :_julia_taken, :(_julia_taken_signature(choice, args, f)), :f, :(placed...)))
        return _julia_needs(choice) === :row ? _julia_oriented(_JuliaRowResult(), taken) : taken
    elseif _julia_needs(choice) === :held
        return _julia_mode(choice) === :picked ?
            $(Expr(:call, :invoke, options..., :_julia_held, :(_julia_signature(choice, args, f)), :f, :(placed...))) :
            $(Expr(:call, :_julia_held, options..., :f, :(placed...)))
    end
    result = _julia_mode(choice) === :picked ?
        $(Expr(:call, :invoke, options..., :f, :(_julia_signature(choice, args)), :(placed...))) :
        $(Expr(:call, :f, options..., :(placed...)))
    _julia_needs(choice) === :row ? _julia_oriented(_JuliaRowResult(), result) :
        $(scope ? :(_julia_needs(choice) === :unknown ? _julia_result(scope, f, placed, result) : result) : :result)
end
const _JULIA_CALL_OPTIONS = ((Expr(:parameters, :(options...)),), :(options = _julia_placed_options(choice, kwargs)))
# Where the types show that no argument is a row, no method has to be chosen.
const _JuliaNoRow = Union{Number,AbstractVector,DenseArray,StaticArrays.StaticArray,SubArray,Function,Type,Symbol,AbstractString,
    Nothing,Tuple,NamedTuple,LinearAlgebra.Adjoint{<:Any,<:AbstractMatrix},LinearAlgebra.Transpose{<:Any,<:AbstractMatrix}}
_julia_no_rows(_) = false
_julia_no_rows(::Tuple{Vararg{_JuliaNoRow}}) = true
_julia_no_rows(::NamedTuple{names,<:Tuple{Vararg{_JuliaNoRow}}}) where {names} = true
@inline function _julia_called(scope, f::F, args::Tuple, kwargs::NamedTuple) where {F}
    _julia_no_rows(args) && _julia_no_rows(kwargs) && !_julia_declares_row(f) || return _julia_called_with_rows(scope, f, args, kwargs)
    needs = _julia_needs(_julia_given(_julia_declares(f) ? _julia_declared(f, args) : nothing))
    needs === :held && return _julia_held(f, args...; kwargs...)
    result = f(args...; kwargs...)
    needs === :row ? _julia_oriented(_JuliaRowResult(), result) : needs === :unknown ? _julia_result(scope, f, args, result) : result
end
@eval _julia_called_with_rows(scope, f, args, kwargs) = $(_julia_call_source((), true, _JULIA_CALL_OPTIONS...))
@inline function _julia_held_call(tag::Val, scope::_JuliaRowScope, args::Vararg{Any,N}) where {N}
    f = _jcall_callee(scope, tag)
    if @generated
        _julia_call_source(args, true, ())
    else
        _julia_called(scope, f, args, (;))
    end
end
@inline function Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_held_call), tag::Val, scope::_JuliaRowScope, args::Vararg{Any,N}) where {N}
    f = _jcall_callee(scope, tag)
    if @generated
        _julia_call_source((kwargs, args), true, _JULIA_CALL_OPTIONS...)
    else
        _julia_called(scope, f, args, kwargs)
    end
end
# A call of such a function. Stan's is called where that one does not take the arguments.
@inline _julia_own_call(tag::Val{_JuliaOwn{name}}, scope::_JuliaRowScope, args::Vararg{Any,N}) where {name,N} =
    _julia_takes(_jcall_callee(scope, tag), args) ? _julia_held_call(tag, scope, args...) : jcall(Val{name}(), _julia_stan_scope(scope), args...)
@inline Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_own_call), tag::Val{_JuliaOwn{name}}, scope::_JuliaRowScope, args::Vararg{Any,N}) where {name,N} =
    _julia_takes(_jcall_callee(scope, tag), args) ? _julia_held_call(tag, scope, args...; kwargs...) : jcall(Val{name}(), _julia_stan_scope(scope), args...; kwargs...)
_julia_stan_scope(::_JuliaCallScope{M,Rows}) where {M,Rows} = _JuliaCallScope{builtin,Rows}()
# The same function where a body writes `square.(x)`: each entry decides which one is called.
struct _JuliaOwnFunction{T,S} <: Function end
@inline (::_JuliaOwnFunction{T,S})(args::Vararg{Any,N}) where {T,S,N} = _julia_own_call(T(), S(), args...)
@inline Core.kwcall(kwargs::NamedTuple, ::_JuliaOwnFunction{T,S}, args::Vararg{Any,N}) where {T,S,N} = _julia_own_call(T(), S(), args...; kwargs...)
_julia_own_function(name::Symbol, mod) = _JuliaOwnFunction{Val{_JuliaOwn{_plain_spelling(name)}},_JuliaCallScope{mod,true}}()
_own_name(::_JuliaOwnFunction{Val{_JuliaOwn{name}}}) where {name} = name
# Stan's function where a body writes `square.(x)` and its module had no `square` when the body was
# defined. By its name, Julia would call one that the module defines later (`_warn_late_own`).
struct _JuliaStanFunction{name,S} <: Function end
@inline (::_JuliaStanFunction{name,S})(args::Vararg{Any,N}) where {name,S,N} = jcall(Val{name}(), S(), args...)
@inline Core.kwcall(kwargs::NamedTuple, ::_JuliaStanFunction{name,S}, args::Vararg{Any,N}) where {name,S,N} = jcall(Val{name}(), S(), args...; kwargs...)
# What such a name means for good: Stan's function, or the one that the module got from another
# module, such as `exp`. `nothing` for a name that Stan doesn't have, or that is the module's own.
_julia_lasting_function(name, mod) = begin
    name isa Symbol && mod isa Module && !Base.isoperator(name) && _is_known_name(name) && _own_deffun(name, mod; reject=false) === nothing || return nothing
    _module_binds(mod, name) && return _julia_lasting_global(name, mod)
    _is_builtin_name(name) ? _JuliaStanFunction{name,_JuliaCallScope{builtin,true}}() : nothing
end
_julia_lasting_global(name, mod) = begin
    f = _module_global(mod, name)
    f isa Function || return nothing
    from = parentmodule(f)
    from !== mod && isdefined(from, name) && getglobal(from, name) === f ? GlobalRef(from, name) : nothing
end
# The module where a call finds that function, if `jcall` has no method of its own for it.
_julia_lasting_module(name, mod) = begin
    mod isa Module && Base.moduleroot(mod) !== Base.moduleroot(@__MODULE__) && !Base.isoperator(name) && _is_known_name(name) &&
        _own_deffun(name, mod; reject=false) === nothing || return mod
    # Such as `normal_lcdf_stable`, which no module gets by `using StanBlocks`.
    _module_binds(mod, name) || return _is_builtin_name(name) && !isempty(methods(getglobal(builtin, name))) ? builtin : mod
    lasting = _julia_lasting_global(name, mod)
    lasting === nothing ? mod : lasting.mod
end
# What `inv(x)` calls where `inv` is a variable and also one's own function (`_held_or_own`). The
# type of the variable tells, so nothing is left of the choice in the compiled code.
const _JuliaValue = Union{Number,AbstractArray,Tuple,NamedTuple,AbstractString,Symbol,Nothing,Missing}
@inline _julia_held_or_own(held, own) = held
@inline _julia_held_or_own(::_JuliaValue, own) = own
@inline _julia_either_call(held, own, args::Vararg{Any,N}) where {N} = _julia_held_apply(_julia_held_or_own(held, own), args...)
@inline _julia_either_call(::_JuliaValue, own, args::Vararg{Any,N}) where {N} = own(args...)
@inline Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_either_call), held, own, args::Vararg{Any,N}) where {N} =
    _julia_held_apply(held, args...; kwargs...)
@inline Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_either_call), ::_JuliaValue, own, args::Vararg{Any,N}) where {N} = own(args...; kwargs...)
# The same in the recorded source, where a variable is called as it is written.
@inline _julia_source_either(held, own, args::Vararg{Any,N}) where {N} = _julia_held_or_own(held, own)(args...)
@inline Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_source_either), held, own, args::Vararg{Any,N}) where {N} =
    _julia_held_or_own(held, own)(args...; kwargs...)
@inline _julia_either_broadcast(held, own, args::Vararg{Any,N}) where {N} = _julia_held_broadcast(_julia_held_or_own(held, own), args...)
# A row and a column are no arguments of each other's methods there, as in Stan (`_julia_row_places`).
@inline _julia_takes(f::F, args::Tuple) where {F} = begin
    rows = typeof(map(_julia_array_entries, args)) !== typeof(args)
    _julia_declares(f) && (rows || _julia_declares_row(f)) || return _julia_mode(_julia_choice(f, args)) !== :given || hasmethod(f, typeof(args))
    _julia_declared(f, map(_julia_row_argument, args), _julia_row_places) !== nothing ||
        rows && _julia_declared(f, map(_julia_entry_argument, args), _julia_row_places) !== nothing
end
_julia_takes_value(f, args) = _julia_takes(f, args) ? Val(true) : Val(false)
_julia_takes_types(@nospecialize(f), @nospecialize(types)) =
    Core.Compiler.return_type(_julia_takes_value, Tuple{typeof(f),Tuple{types...}}) === Val{true}
@inline _julia_own_broadcast(::T, ::S, args::Vararg{Any,N}) where {T,S,N} = _julia_broadcast(_JuliaOwnFunction{T,S}(), args...)
# The same call in the recorded source. ReactiveKernels takes the type of its result from here,
# and the value from the source that `StanBlocksReactiveKernelsExt` gives.
@inline _julia_source_call(tag::Val, scope::_JuliaRowScope, args::Vararg{Any,N}) where {N} = _julia_held_call(tag, scope, args...)
# The same for a callee that is a value. ReactiveKernels reads the compiled code of a function
# with keywords, where it translates no branch, so the questions stand in functions whose
# source `StanBlocksReactiveKernelsExt` gives.
@inline function _julia_held_apply(f, args::Vararg{Any,N}) where {N}
    if @generated
        _julia_call_source(args, false, ())
    else
        _julia_called(nothing, f, args, (;))
    end
end
@inline function Core.kwcall(kwargs::NamedTuple, ::typeof(_julia_held_apply), f, args::Vararg{Any,N}) where {N}
    if @generated
        _julia_call_source((kwargs, args), false, _JULIA_CALL_OPTIONS...)
    else
        _julia_called(nothing, f, args, kwargs)
    end
end
# A function that a body passes to `map` or writes as `f.(x)` is called there as the body
# itself would call it.
struct _JuliaHeldFunction{F} <: Function
    f::F
end
@inline (passed::_JuliaHeldFunction)(args::Vararg{Any,N}) where {N} = _julia_held_apply(passed.f, args...)
_julia_passed(f) = _julia_declares(f) ? _JuliaHeldFunction(f) : f
@inline _julia_held_broadcast(f::F, args::Vararg{Any,N}) where {F,N} = _julia_broadcast(_julia_passed(f), args...)
@inline _julia_held_map(tag::Val, scope::_JuliaRowScope, f::F, args::Vararg{Any,N}) where {F,N} = jcall(tag, scope, _julia_passed(f), args...)
# What that source depends on: whether the result is a row that `f` itself gives as a plain
# vector (`:row`), holds one somewhere (`:unsure`), or neither (`:plain`).
_julia_held_kind(@nospecialize(f), @nospecialize(types)) = begin
    choice = Core.Compiler.return_type(_julia_choice, Tuple{typeof(f),Tuple{types...}})
    needs = choice isa DataType && choice <: _JuliaChosen ? choice.parameters[3] : :unknown
    needs === :held || return needs === :row ? :row : :plain
    held = Core.Compiler.return_type(_julia_held_apply, Tuple{typeof(f),types...})
    held === Core.Compiler.return_type(_julia_source_picked, Tuple{Val{f},types...}) ? :plain : held <: _JuliaRow ? :row :
        held <: AbstractArray{<:_JuliaRow} ? :rows : :unsure
end
# The method such a call is of, where Julia's own dispatch takes another one or none, for
# argument types that are known. Its source is that of `_julia_source_picked`.
_julia_picked_method(@nospecialize(f), @nospecialize(types)) = begin
    choice = Core.Compiler.return_type(_julia_choice, Tuple{typeof(f),Tuple{types...}})
    choice isa DataType && choice <: _JuliaChosen && choice.parameters[1] === :picked || return nothing
    signature = Core.Compiler.return_type(_julia_signature, Tuple{choice,Tuple{types...}})
    signature isa DataType && signature <: Type && hasmethod(f, signature.parameters[1]) || return nothing
    picked = which(f, signature.parameters[1])
    hasmethod(f, Tuple{types...}) && which(f, Tuple{types...}) === picked ? nothing : picked
end
@inline _julia_source_picked(::Val{f}, args::Vararg{Any,N}) where {f,N} = _julia_external(_julia_held_apply(f, args...))
const _JULIA_SOURCE_PICKED = "a function called here has several methods, and Julia's dispatch would take another one " *
    "than Stan for a row or a column; the one that Stan takes has keyword arguments or defaults, whose code is not " *
    "recorded. Call a function with one method there"
@noinline _julia_source_unpicked() = throw(ArgumentError(_JULIA_SOURCE_PICKED))
const _JULIA_HELD_UNSURE = "the result of a function called here holds row vectors, " *
    "and its type is not declared; declare it"
@noinline _julia_held_unsure() = throw(ArgumentError(_JULIA_HELD_UNSURE))

# Stan vectorises its math builtins elementwise. A unary one applies to each
# element of a container. A binary or ternary one takes any mix of scalars and
# containers: each scalar goes to every element, and the containers must have
# one size (Stan Math's `apply_scalar_binary` checks it). A nested array
# recurses into its elements. Julia's methods of the same names do something
# else: `max` and `min` of two vectors compare them lexicographically, `inv` of
# a matrix inverts it, and most have no container method at all. A data-only
# bound `stan_descriptor` evaluates and a `@juliacompat` body both reach these
# builtins through `jcall`, so a container call applies the builtin's scalar
# twin to each element (snag `stanblocks-stan-458f365d`). `builtin.jl` adds
# the container methods for each builtin Stan vectorises, from the lists that
# also type them.
_julia_matching_container(tag, ref, x) = ref
_julia_matching_container(tag, ::Nothing, x::AbstractArray) = x
_julia_matching_container(::Val{name}, ref::AbstractArray, x::AbstractArray) where {name} =
    (_julia_check_matching_sizes(name, ref, x); ref)
function _julia_elementwise(tag::Val, scope, args::Vararg{Any,N}) where {N}
    Base.afoldl((ref, x) -> _julia_matching_container(tag, ref, x), nothing, args...)
    jcall.(Ref(tag), Ref(scope), args...)
end
function _julia_elementwise(tag::Val, scope::_JuliaOrientedScope, args::Vararg{Any,N}) where {N}
    Base.afoldl((ref, x) -> _julia_matching_container(tag, ref, x), nothing, args...)
    _julia_rowwise(jcall.(Ref(tag), Ref(scope), args...), args...)
end

for f in (:+, :-)
    bf = getproperty(Base, f)
    @eval begin
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaScope, x::AbstractArray, y::Number) = $bf.(x, y)
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaScope, x::Number, y::AbstractArray) = $bf.(x, y)
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaOrientedScope, x::AbstractArray, y::Number) =
            _julia_rowwise($bf.(x, y), x, y)
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaOrientedScope, x::Number, y::AbstractArray) =
            _julia_rowwise($bf.(x, y), x, y)
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaOrientedScope, x::LinearAlgebra.AdjOrTransAbsVec, y::LinearAlgebra.AdjOrTransAbsVec) =
            _julia_row_operands(nothing, x, y)($bf(_julia_row_entries(x), _julia_row_entries(y)))
        jcall(::Val{$(QuoteNode(f))}, ::_JuliaOrientedScope, x::AbstractArray, y::AbstractArray) = $bf(x, y)
    end
end
# `a + b + c` is one call in Julia.
jcall(tag::Val{:+}, scope::_JuliaOrientedScope, x, y, z, rest::Vararg{Any,N}) where {N} =
    Base.afoldl((a, b) -> jcall(tag, scope, a, b), x, y, z, rest...)
jcall(::Val{:+}, ::_JuliaOrientedScope, x::Number, y::Number, z::Number, rest::Vararg{Number,N}) where {N} =
    +(x, y, z, rest...)

# Named arguments, as `+` and `-` have. The general method takes its arguments as a tuple, and
# ReactiveKernels has no C++ for a tuple that holds an array.
jcall(::Val{:*}, ::_JuliaOrientedScope, x::Number, y::AbstractArray) = x * y
jcall(::Val{:*}, ::_JuliaOrientedScope, x::AbstractArray, y::Number) = x * y
jcall(::Val{:*}, ::_JuliaOrientedScope, x::AbstractArray, y::AbstractArray) = x * y
jcall(::Val{:/}, ::_JuliaOrientedScope, x::AbstractArray, y::Number) = x / y
jcall(::Val{:-}, ::_JuliaOrientedScope, x::AbstractArray) = -x

# Julia represents dotted operators as call heads such as `:.*`, not as
# bindings that can be looked up with `getproperty(Base, name)`.
for (f, bf) in ((Symbol(".+"), +), (Symbol(".-"), -), (Symbol(".*"), *),
                (Symbol("./"), /), (Symbol(".^"), ^),
                (Symbol(".=="), ==), (Symbol(".!="), !=),
                (Symbol(".<"), <), (Symbol(".<="), <=),
                (Symbol(".>"), >), (Symbol(".>="), >=))
    @eval jcall(::Val{$(QuoteNode(f))}, ::_JuliaScope, args...) = broadcast($bf, args...)
    @eval jcall(::Val{$(QuoteNode(f))}, ::_JuliaOrientedScope, args...) =
        _julia_broadcast($bf, args...)
end

_julia_logit(x) = log(x) - log1p(-x)
_julia_log1m(x) = log1p(-x)
# Stan Math's two-argument `log_sum_exp`, special cases included: a `-Inf`
# first argument returns the second, two `+Inf` arguments return `+Inf`, and
# otherwise the larger argument is factored out so `exp` cannot overflow.
# `log1p(exp(d))` with `d <= 0` is Stan's `log1p_exp` on that branch; spelling
# it directly keeps the derivative at a tie at 1/2 instead of routing it
# through `max`/`abs`.
function _julia_log_sum_exp(a::Real, b::Real)
    x, y = promote(float(a), float(b))
    x == -Inf && return y
    x == Inf && y == Inf && return y
    x > y ? x + log1p(exp(y - x)) : y + log1p(exp(x - y))
end
# The reduction over a vector, row vector, matrix, or real array: empty is
# `-Inf`, a non-finite maximum is returned as is, and otherwise the maximum is
# factored out.  The gradient is the softmax of `x` however AD attributes the
# maximum, because the maximum's own terms cancel.
function _julia_log_sum_exp(x::AbstractArray{<:Real})
    T = float(eltype(x))
    isempty(x) && return T(-Inf)
    m = maximum(x)
    isfinite(m) || return T(m)
    m + log(sum(exp.(x .- m)))
end

# Stan Math's gamma family.  `lgamma` is C's `lgamma_r`, `log|Γ(x)|`: finite
# where `Γ(x) < 0` (SpecialFunctions' `loggamma` throws there) and `+Inf` at the
# poles, zero and the negative integers.  At a pole `tgamma` raises a domain
# error, `digamma` is `NaN` (Boost's pole policy in Stan Math) and `trigamma`
# is `+Inf`; SpecialFunctions instead returns `Inf` from `gamma(0)` and `-Inf`
# from `digamma`, and throws from `digamma(-Inf)` and `trigamma(-Inf)`.  Stan
# Math's `is_nonpositive_integer` finds the poles, and its `floor(x) == x` test
# counts `-Inf` as one.
_julia_is_nonpositive_integer(x) = x <= zero(x) && floor(x) == x
_julia_lgamma(x) = first(SpecialFunctions.logabsgamma(x))
_julia_tgamma(x) = _julia_is_nonpositive_integer(x) ?
    throw(DomainError(x, "tgamma(x) requires x to be neither zero nor a negative integer")) :
    SpecialFunctions.gamma(x)
_julia_digamma(x) =
    _julia_is_nonpositive_integer(x) ? oftype(float(x), NaN) : SpecialFunctions.digamma(x)
_julia_trigamma(x) =
    _julia_is_nonpositive_integer(x) ? oftype(float(x), Inf) : SpecialFunctions.trigamma(x)
# Stan's `lchoose`, Stan Math's `binomial_coefficient_log`, branch for branch:
# NaN propagates; `k > n / 2` takes the symmetric `lchoose(n, n - k)`; Stan
# raises a domain error unless `n >= -1`, `k >= -1` and `n + 1 - k >= 0`;
# `k == 0` is exactly 0; and from `n + 1 = 10` (Stan Math's
# `lgamma_stirling_diff_useful`) it is `-lbeta(n + 1 - k, k + 1) - log1p(n)`, so
# three large `lgamma`s do not cancel. `k == n + 1` is `-Inf` on either branch.
function _julia_lchoose(n::Real, k::Real)
    x, y = promote(float(n), float(k))
    (isnan(x) || isnan(y)) && return oftype(x, NaN)
    x > -1 && y > x / 2 + 1e-8 && return _julia_lchoose(x, x - y)
    x >= -1 || throw(DomainError(n, "lchoose(n, k) requires n >= -1"))
    y >= -1 || throw(DomainError(k, "lchoose(n, k) requires k >= -1"))
    x + 1 - y >= 0 || throw(DomainError((n, k), "lchoose(n, k) requires n + 1 - k >= 0"))
    iszero(y) && return zero(x)
    x + 1 < 10 && return _julia_lgamma(x + 1) - _julia_lgamma(y + 1) - _julia_lgamma(x + 1 - y)
    -SpecialFunctions.logbeta(x + 1 - y, y + 1) - log1p(x)
end

# Stan Math's `check_matching_sizes` for elementwise binary builtins.
_julia_check_matching_sizes(name, x, y) = size(x) == size(y) || throw(DimensionMismatch(
    "$name requires arguments of equal size, got $(size(x)) and $(size(y))"))

jcall(::Val{:inv_logit}, ::_JuliaScope, x) = inv(one(x) + exp(-x))
jcall(::Val{:logit}, ::_JuliaScope, x) = _julia_logit(x)
jcall(::Val{:log_inv_logit}, ::_JuliaScope, x) = LogExpFunctions.loglogistic(x)
jcall(::Val{:log1m}, ::_JuliaScope, x) = _julia_log1m(x)
jcall(::Val{:log1p_exp}, ::_JuliaScope, x) = LogExpFunctions.log1pexp(x)
jcall(::Val{:log1m_exp}, ::_JuliaScope, x) = LogExpFunctions.log1mexp(x)
jcall(::Val{:lgamma}, ::_JuliaScope, x) = _julia_lgamma(x)
jcall(::Val{:tgamma}, ::_JuliaScope, x) = _julia_tgamma(x)
jcall(::Val{:lchoose}, ::_JuliaScope, n::Real, k::Real) = _julia_lchoose(n, k)
jcall(::Val{:digamma}, ::_JuliaScope, x) = _julia_digamma(x)
jcall(::Val{:trigamma}, ::_JuliaScope, x) = _julia_trigamma(x)
# Stan's `erfc` is the C++ standard library's; SpecialFunctions' Float64 method
# calls openlibm's. The stable normal and exponentially modified normal helpers
# (builtin.jl) reach it from their Julia methods.
jcall(::Val{:erfc}, ::_JuliaScope, x) = SpecialFunctions.erfc(x)
# The stable skew-normal and exponentially modified normal CDF helpers
# (builtin.jl) also reach `erf` and `is_inf`.
jcall(::Val{:erf}, ::_JuliaScope, x::Number) = SpecialFunctions.erf(x)
jcall(::Val{:is_inf}, ::_JuliaScope, x::Real) = isinf(x)
# The four integer-order Bessel functions share Stan's existing elementwise
# container dispatch. SpecialFunctions supplies the scalar numerical kernels;
# keep Stan's NaN checks for J/I and positive-argument boundary for Y/K. Each
# is a named twin, as the gamma family's are, so a backend translates the
# function rather than the `jcall` method.
function _julia_bessel_first_kind(n::Integer, x::Real)
    isnan(x) && throw(DomainError(x, "bessel_first_kind: x must not be NaN"))
    return SpecialFunctions.besselj(n, x)
end
function _julia_bessel_second_kind(n::Integer, x::Real)
    x <= 0 && throw(DomainError(x, "bessel_second_kind: x must be positive"))
    return SpecialFunctions.bessely(n, x)
end
function _julia_modified_bessel_first_kind(n::Integer, x::Real)
    isnan(x) && throw(DomainError(x, "modified_bessel_first_kind: x must not be NaN"))
    # Stan's Boost kernels for orders 0/1 return NaN at either infinity;
    # AMOS rejects those inputs. Other orders still raise a numerical error.
    isinf(x) && (n == 0 || n == 1) && return oftype(float(x), NaN)
    return SpecialFunctions.besseli(n, x)
end
function _julia_modified_bessel_second_kind(n::Integer, x::Real)
    x <= 0 && throw(DomainError(x, "modified_bessel_second_kind: x must be positive"))
    # AMOS (used by besselk) rejects positive infinity. Preserve Stan's
    # non-finite results explicitly, including the positive-infinity limit.
    isnan(x) && return oftype(float(x), NaN)
    isinf(x) && return zero(float(x))
    return SpecialFunctions.besselk(n, x)
end
jcall(::Val{:bessel_first_kind}, ::_JuliaScope, n::Integer, x::Real) = _julia_bessel_first_kind(n, x)
jcall(::Val{:bessel_second_kind}, ::_JuliaScope, n::Integer, x::Real) = _julia_bessel_second_kind(n, x)
jcall(::Val{:modified_bessel_first_kind}, ::_JuliaScope, n::Integer, x::Real) =
    _julia_modified_bessel_first_kind(n, x)
jcall(::Val{:modified_bessel_second_kind}, ::_JuliaScope, n::Integer, x::Real) =
    _julia_modified_bessel_second_kind(n, x)
# This package binds `log2` to its own builtin (Stan's zero-argument `log2()`
# shares the name), which has no Julia method.
jcall(::Val{:log2}, ::_JuliaScope, x::Number) = Base.log2(x)
jcall(::Val{:log_sum_exp}, ::_JuliaScope, x::Real, y::Real) = _julia_log_sum_exp(x, y)
jcall(::Val{:log_sum_exp}, ::_JuliaScope, x::AbstractArray{<:Real}) = _julia_log_sum_exp(x)
function jcall(::Val{:log_sum_exp}, ::_JuliaScope, x::AbstractArray{<:Real}, y::AbstractArray{<:Real})
    _julia_check_matching_sizes(:log_sum_exp, x, y)
    _julia_log_sum_exp.(x, y)
end
jcall(::Val{:square}, ::_JuliaScope, x) = x * x
# `/` on two integers is Julia's real division here as in the emitted Stan, which
# promotes the numerator (`_lower_integer_quotient`, forward.jl; decision
# `12ehvh9`); integer division is `÷`, Stan's `%/%`. It used to be `div` here, to
# match Stan's then-truncating `k / 2`.
# Stan's non-finite constants, which an unbounded coordinate of a per-coordinate
# bound is spelled with (`show.jl` prints non-finite floats this way).
jcall(::Val{:negative_infinity}, ::_JuliaScope) = -Inf
jcall(::Val{:positive_infinity}, ::_JuliaScope) = Inf
jcall(::Val{:not_a_number}, ::_JuliaScope) = NaN
# Stan's `fmin`/`fmax` are C's: a NaN argument yields the other one, where
# Julia's `min`/`max` return NaN.
jcall(::Val{:fmin}, ::_JuliaScope, x::Number, y::Number) = _julia_fmin(x, y)
jcall(::Val{:fmax}, ::_JuliaScope, x::Number, y::Number) = _julia_fmax(x, y)
# This package binds `hypot` to its own builtin, which has no Julia method.
# Stan Math's `hypot` is C++'s `std::hypot` and Julia's is the same IEEE
# function: no intermediate square that overflows or underflows, `Inf` when
# either argument is infinite (even beside a NaN), and no domain check (a
# negative side has its absolute value's length).
jcall(::Val{:hypot}, ::_JuliaScope, x::Real, y::Real) = Base.hypot(x, y)
jcall(::Val{:max}, ::_JuliaScope, x::AbstractArray) = maximum(x)
jcall(::Val{:min}, ::_JuliaScope, x::AbstractArray) = minimum(x)
# An array of vectors has the sizes and the elements of its entries as well.
jcall(::Val{:dims}, ::_JuliaScope, x) = _julia_dims(x)
_julia_dims(x) = collect(size(x))
_julia_dims(x::AbstractArray{<:AbstractArray}) =
    vcat(collect(size(x)), isempty(x) ? Int[] : _julia_dims(first(x)))
jcall(::Val{:rows}, ::_JuliaScope, x) = size(x, 1)
jcall(::Val{:cols}, ::_JuliaScope, x) = size(x, 2)
jcall(::Val{:num_elements}, ::_JuliaScope, x) = _julia_size_int(_julia_num_elements(x))
# Methods, not a test of `eltype(x)`, which ReactiveKernels does not translate.
_julia_num_elements(x) = _julia_static_length(x)
# The vectors of a list can have different lengths.
_julia_num_elements(x::AbstractArray{<:AbstractArray}) = sum(v -> _julia_size_int(_julia_num_elements(v)), x; init=0)
# Static sizes (snag `juliacompat-fixe-b2a30659`). The `@juliacompat` lowering
# passes a size it can know when the helper compiles as StaticArrays' static
# axis `SOneTo{n}`: an integer literal, a signature dimension or `rows`/`cols`/
# `num_elements` of a static-size value, `+`, `-` or `*` of such sizes, and what
# an `int` helper returns from them (`_deffun_julia_expr`). Any other size is an
# `Int`. A container whose sizes are all static and whose length is at most
# `_JULIA_STATIC_LENGTH` is a StaticArrays `SArray`, which lives on the stack;
# one with a runtime size stays a dense `Array`. The limit is StaticArrays' own
# rule of thumb: past about 100 elements a dense array is faster.
const _JuliaStaticSize = StaticArrays.SOneTo
const _JuliaStaticSizes = Tuple{_JuliaStaticSize,Vararg{_JuliaStaticSize}}
const _JuliaSize = Union{Integer,_JuliaStaticSize}
const _JULIA_STATIC_LENGTH = 100
_julia_static_size(::Val{n}) where {n} = n >= 0 ? _JuliaStaticSize{n}() : n
_julia_size_int(x) = x
_julia_size_int(::_JuliaStaticSize{n}) where {n} = n
_julia_static_fits(sizes::_JuliaStaticSizes) = prod(map(_julia_size_int, sizes)) <= _JULIA_STATIC_LENGTH
# `rows`, `cols` and `num_elements` of a value, as a static size when its type has it.
_julia_axis_size(axis::_JuliaStaticSize) = axis
_julia_axis_size(axis) = length(axis)
_julia_static_dim(x, ::Val{i}) where {i} = _julia_axis_size(axes(x, i))
_julia_static_length(x::StaticArrays.StaticArray) = _julia_static_size(Val(length(x)))
_julia_static_length(x) = length(x)
# Size arithmetic: static when both sizes are and the result is not negative,
# otherwise the lowered call it replaces.
_julia_size_op(::Val{op}, ::_JuliaScope, ::_JuliaStaticSize{a}, ::_JuliaStaticSize{b}) where {op,a,b} =
    _julia_static_size(Val(getproperty(Base, op)(a, b)))
_julia_size_op(tag::Val, scope::_JuliaScope, a, b) = jcall(tag, scope, _julia_size_int(a), _julia_size_int(b))
# A helper call in a size position: the value of the helper's size twin, which
# `_deffun_julia_expr` defines for each `int` `@juliacompat` method, or else
# the lowered call itself.
_julia_size_twin(f, args::Vararg{Any,N}) where {N} = nothing
_julia_size_callee(::_JuliaCallScope{M}, ::Val{name}) where {M,name} =
    isdefined(M, name) ? getglobal(M, name) : nothing
_julia_size_callee(mod::Module, ::Val{name}) where {name} =
    isdefined(mod, name) ? getglobal(mod, name) : nothing
function _julia_size_call(tag::Val, scope::_JuliaScope, args::Vararg{Any,N}) where {N}
    f = _julia_size_callee(scope, tag)
    choice = scope isa _JuliaRowScope && _julia_declares(f) ? _julia_choice(f, args) : _julia_given(nothing)
    size = _julia_takes_row(choice, args) ? nothing : _julia_mode(choice) === :picked ?
        invoke(_julia_size_twin, _julia_signature(choice, args, f), f, _julia_placed(choice, args)...) : _julia_size_twin(f, args...)
    size === nothing || return size
    scope isa _JuliaRowScope && _julia_needs(choice) !== :unknown ? _julia_held_call(tag, scope, args...) : jcall(tag, scope, args...)
end
# The same for a function of one's own under a name of Stan's.
_julia_own_size_call(tag::Val{_JuliaOwn{name}}, scope::_JuliaScope, args::Vararg{Any,N}) where {name,N} =
    _julia_takes(_jcall_callee(scope, tag), args) ? _julia_size_call(tag, scope, args...) :
        _julia_size_call(Val{name}(), _julia_stan_scope(scope), args...)
_julia_size_callee(scope::_JuliaCallScope, tag::Val{<:_JuliaOwn}) = _jcall_callee(scope, tag)
# A container of `x` with the given sizes: static when every size is static and
# the result is small, otherwise dense. A static vector or matrix is built from
# `ntuple(f, Val(n))`: StaticArrays' own `fill` over static axes counts its
# entries with an `Int`, and from 11 entries on its result infers `Any`.
_julia_static_array(x, ::Tuple{_JuliaStaticSize{n}}) where {n} = StaticArrays.SVector{n}(ntuple(_ -> x, Val(n)))
_julia_static_array(x, ::Tuple{_JuliaStaticSize{m},_JuliaStaticSize{n}}) where {m,n} =
    StaticArrays.SMatrix{m,n}(ntuple(_ -> x, Val(m * n)))
_julia_static_array(x, sizes::Tuple) = fill(x, map(_julia_size_int, sizes))
_julia_fill(x::Number, sizes::_JuliaStaticSizes) =
    _julia_static_fits(sizes) ? _julia_static_array(x, sizes) : fill(x, map(_julia_size_int, sizes))
_julia_fill(x, sizes::Tuple) = fill(x, map(_julia_size_int, sizes))
_julia_check_row(name, x::AbstractMatrix) = size(x, 1) == 1 || throw(DimensionMismatch(
    "$name: expected a row vector (one row), got a $(size(x, 1))×$(size(x, 2)) matrix"))
# Row vectors (todo `1xk2in0`). A Julia vector has no orientation, so in a
# `@juliacompat` body's own scope (`_JuliaRowScope`) and in descriptor
# evaluation a Stan row vector is held as a row: the `transpose` of its
# entries, a 1×n view that copies nothing. Julia's own `*`, `vcat`, `hcat`,
# `repeat`, `+` and `'` then give Stan's results: `r * v` is a real, `v * r` a
# matrix, `append_row(r, s)` a matrix, `append_col(r, s)` a row and `r'` a
# vector. A body hands a row back to its caller as the plain vector it always
# was (`_julia_external`). Julia's adjoint `x'` is a row too.
const _JuliaRow = LinearAlgebra.Transpose{<:Any,<:AbstractVector}
_julia_row(x::AbstractVector) = transpose(x)
_julia_row(x::LinearAlgebra.AdjOrTransAbsVec) = x
_julia_row(x::AbstractMatrix) = (_julia_check_row(:row_vector, x); transpose(vec(x)))
# The entries of a row, or of a vector, as a vector.
# `vec` of a real row is its `parent`, and a call ReactiveKernels translates.
_julia_row_entries(x::LinearAlgebra.AdjOrTransAbsVec) = Base.vec(x)
_julia_row_entries(x::AbstractMatrix) = (_julia_check_row(:row_vector, x); vec(x))
_julia_row_entries(x) = x
# An argument that can be a row or a column, after its sizes are read.
_julia_as_given(given, entries) = entries
_julia_as_given(given::LinearAlgebra.AdjOrTransAbsVec, entries) = given
# A result leaves a body as its callers have always received it: a row as a
# plain vector, also inside a tuple or an array. Without a declared `row_vector`
# result, what comes from an `x'` stays the adjoint it is.
_julia_external(x) = x
_julia_external(x::_JuliaRow) = Base.vec(x)
_julia_external(x::Tuple) = map(_julia_external, x)
_julia_external(x::NamedTuple) = map(_julia_external, x)
_julia_external(x::AbstractArray) = _julia_external_array(eltype(x), x)
_julia_external_array(::Type, x) = x
_julia_external_array(::Type{<:_JuliaRow}, x) = map(Base.vec, x)
# An empty `SVector{0,Union{}}` (`rep_vector(0., 0)`) holds no rows.
_julia_external_array(::Type{Union{}}, x) = x
# Broadcasting over a row gives a 1×n `Matrix`, and so do `+`, `-` and `hcat` of
# a row and an `x'`. Where all arrays among the operands are rows, the result is a
# row again; a column or a matrix among them makes it a matrix, as in Stan. What
# comes from an `x'` is an adjoint like it, which a body returns as it is.
_julia_row_operands(kind) = kind
_julia_row_operands(kind, x::LinearAlgebra.AdjointAbsVec, rest::Vararg{Any,N}) where {N} =
    _julia_row_operands(adjoint, rest...)
_julia_row_operands(kind, x::_JuliaRow, rest::Vararg{Any,N}) where {N} =
    _julia_row_operands(_julia_row_kind(kind), rest...)
_julia_row_operands(kind, x::AbstractArray, rest::Vararg{Any,N}) where {N} = nothing
_julia_row_operands(kind, x, rest::Vararg{Any,N}) where {N} = _julia_row_operands(kind, rest...)
_julia_row_kind(::Nothing) = transpose
_julia_row_kind(kind) = kind
_julia_rowwise(result, args::Vararg{Any,N}) where {N} = _julia_as_kind(_julia_row_operands(nothing, args...), result)
# The value of `x op= v`: a row stays one, where Julia's `+` of a row and an `x'` is a matrix.
_julia_updated(x, value) = value
_julia_updated(x::LinearAlgebra.AdjOrTransAbsVec, value::AbstractMatrix) = _julia_rewrap(x, _julia_row_entries(value))
_julia_as_kind(::Nothing, result) = result
_julia_as_kind(kind::F, result) where {F} = kind(_julia_row_entries(result))
# `f.(x...)` written in a body, and the dotted operators. A broadcast over rows alone
# goes over their entries: ReactiveKernels does not translate Julia's own method for it.
_julia_broadcast(f::F, args::Vararg{Any,N}) where {F,N} =
    _julia_broadcast_as(_julia_row_operands(nothing, args...), f, args...)
_julia_broadcast_as(::Nothing, f::F, args::Vararg{Any,N}) where {F,N} = broadcast(f, args...)
_julia_broadcast_as(kind::K, f::F, args::Vararg{Any,N}) where {K,F,N} =
    kind(broadcast(f, map(_julia_row_entries, args)...))
# A Stan row vector result, held as a row in a body's own scope.
_julia_row_result(::_JuliaScope, x) = x
_julia_row_result(::_JuliaRowScope, x) = _julia_row(x)
# A read `x[I...]` in a body's own scope (`_deffun_julia_slice`): a slice of a
# row is a row, and `x[i, J]` of a matrix is a row when `i` is one index and `J`
# several, as Stan's `matrix[i, J]` is. `kind` says what the read's base is: a
# name the body declares a matrix or a row (`:matrix`), one it declares a
# two-dimensional array (`:array`, whose such slice is an array), or another
# value (`:value`), where an integer matrix is an `int` array, as Stan has no
# integer matrices.
_julia_index(kind::Val, x, I::Vararg{Any,N}) where {N} =
    _julia_through_entries(x, Val(N)) ? _julia_index_entries(x, I) :
        _julia_index_all(kind, x, _julia_all_indices(x, I)...)
Base.@constprop :aggressive _julia_index(::Val, x::Union{Tuple,NamedTuple}, i::Integer) = x[i]
_julia_index(::Val, x::LinearAlgebra.AdjOrTransAbsVec, i) = _julia_index_row(x, i, _julia_getindex(parent(x), i))
_julia_index_row(x, ::Integer, value) = value
_julia_index_row(x, i, value) = _julia_rewrap(x, value)
_julia_index_all(::Val, x, I::Vararg{Any,N}) where {N} = _julia_getindex(x, I...)
_julia_index_all(::Val{:matrix}, x::AbstractMatrix, i::Integer, J) =
    _julia_index_matrix_row(J, _julia_getindex(x, i, J))
_julia_index_all(::Val{:matrix}, x::AbstractArray{<:Any,3}, n::Integer, i::Integer, J) =
    _julia_index_matrix_row(J, _julia_getindex(x, n, i, J))
_julia_index_all(::Val{:matrix}, x::AbstractArray{<:Any,4}, m::Integer, n::Integer, i::Integer, J) =
    _julia_index_matrix_row(J, _julia_getindex(x, m, n, i, J))
# An array of indices reads an array of a base that may be either.
const _JuliaSpan = Union{Colon,AbstractRange,StaticArrays.SUnitRange}
_julia_index_all(::Val{:value}, x::AbstractMatrix{<:Real}, i::Integer, J::_JuliaSpan) =
    _julia_row(_julia_getindex(x, i, J))
_julia_index_all(::Val{:value}, x::AbstractMatrix{<:Integer}, i::Integer, J::_JuliaSpan) = _julia_getindex(x, i, J)
# With three dimensions or more, it can be an array of matrices or one of numbers. That gives no row, so a
# function that reads `T[1, 2] * x` has to declare `T::matrix[m, n, k]`.
_julia_index_matrix_row(::Integer, value) = value
_julia_index_matrix_row(J, value) = _julia_row(value)
_julia_index_matrix_row(::Union{Colon,AbstractVector}, value::AbstractVector{<:AbstractArray}) = value
# The same for the source recorded for ReactiveKernels, where the read is written out:
# `value` is `x[i, J]` (`_deffun_julia_source_places`).
_julia_source_row(::Val, J, value) = value
_julia_source_row(::Val{:matrix}, J, value::AbstractVector) = _julia_index_matrix_row(J, value)
_julia_source_row(::Val{:value}, J::_JuliaSpan, value::AbstractVector{<:Real}) = _julia_row(value)
_julia_source_row(::Val{:value}, J::_JuliaSpan, value::AbstractVector{<:Integer}) = value
# When the number of trailing dimensions is known only at the indexing site,
# the recorded body and the source provider both write the same explicit slice.
function _julia_source_place(op, rank, base, args)
    indices = op === :ref ? args : args[2:end]
    place = Expr(:ref, base, indices..., fill(:(:), max(rank - length(indices), 0))...)
    op === :ref && return place
    # Keep the write a statement for translators. An assignment yields its value,
    # an update the new entries and a broadcast fill the updated array.
    result = op === :(=) ? first(args) : op === :.= ? base : place
    Expr(:block, Expr(op, place, first(args)), result)
end
@generated function _julia_source_slice(::Val{op}, base::AbstractArray{T,D}, args...) where {op,T,D}
    _julia_source_place(op, D, :base, [:(args[$i]) for i in eachindex(args)])
end
# What `for v in x` goes through. An array of matrices, or of more dimensions, is one
# Julia array, which would give its numbers. Stan gives its entries, each read when its
# round begins. A list made of a row is a vector, as in Stan.
_julia_loop_entries(x) = x
_julia_loop_entries(x::LinearAlgebra.AdjOrTransAbsVec) = Base.vec(x)
const _JuliaEntryArray = Union{AbstractArray{<:Number,3},AbstractArray{<:Number,4},
    AbstractArray{<:AbstractArray,2},AbstractArray{<:AbstractArray,3}}
_julia_loop_entries(x::_JuliaEntryArray) = (_julia_loop_entry(x, i) for i in axes(x, 1))
_julia_loop_entry(x, i) = x[i]
_julia_loop_entry(x::_JuliaEntryArray, i) = x[i, ntuple(_ -> Colon(), Val(ndims(x) - 1))...]
# The same where the body writes into `x`. A write gives a static array a new value, which
# `x` does not have, so each round reads its entry from the variable (`now`), or from the
# entry `now[I...]` of an array of static vectors, where `x` is `now[I...]` before the loop.
_julia_rounds(x, I...) = ((x, i, I) for i in eachindex(x))
_julia_rounds(x::_JuliaEntryArray, I...) = ((x, i, I) for i in axes(x, 1))
_julia_round((x, i, I), now) = _julia_loop_entry(x, i)
_julia_round((_, i, _)::Tuple{Any,Any,Tuple{}}, now) = _julia_loop_entry(now, i)
# What a call gave back has no variable to read it from.
_julia_round((x, i, _)::Tuple{Any,Any,Tuple{}}, ::Nothing) = _julia_loop_entry(x, i)
_julia_round((_, i, I)::Tuple{Union{StaticArrays.SArray,LinearAlgebra.AdjOrTrans{<:Any,<:StaticArrays.SArray}},Any,Tuple{Integer,Vararg{Integer}}},
    now::AbstractArray{<:AbstractArray}) = _julia_loop_entry(now[I...], i)
# In a comprehension, a number `u` from `for u in w` stands for `w[i]` in Stan code, so it is read
# where it is used. An entry that is an array is the array's own already.
_julia_live(u, round, now) = u
_julia_live(u::Number, round, now) = _julia_round(round, now)
# A static entry has no memory of its own, which the loop could go on through.
const _LOOP_MIXED = "a loop goes through the entry `a[i]` of an array of vectors, and its body both stores " *
    "a new vector in an entry and writes into one, and both can be `a[i]`. Give the loop a variable of its own: `v = a[i]`, then `for m in v`"
_julia_unmixed(x) = x
_julia_unmixed(x::Union{StaticArrays.SArray,LinearAlgebra.AdjOrTrans{<:Any,<:StaticArrays.SArray}}) = throw(ArgumentError(_LOOP_MIXED))
# The copy an assignment makes in Stan (`_deffun_julia_source_copies`). The vectors in an
# array are not copied themselves: ReactiveKernels refuses more bodies then.
_julia_source_copy(x) = x
_julia_source_copy(x::AbstractArray) = Base.copy(x)
_julia_source_copy(x::Union{Tuple,NamedTuple}) = map(_julia_source_copy, x)
# What is stored into a slice of an array: a row as its entries.
_julia_source_stored(x) = x
_julia_source_stored(x::LinearAlgebra.AdjOrTransAbsVec) = Base.vec(x)
# The kind of what `x[i]` holds: an array of matrices has their rows. What `rep_array(z, n...)` gives has the
# number of its counts for a kind (`_deffun_julia_value_kind`). With more dimensions than that, `z` is a matrix.
_julia_base_kind(x, kind::Val) = kind
_julia_base_kind(x::AbstractArray, kind::Val{N}) where {N} =
    eltype(x) <: AbstractArray || N isa Int && ndims(x) > N ? Val(:matrix) : kind
# The recorded source keeps an array of vectors as a matrix, so its type does not tell
# whether `A[1]` is a row vector or a vector. The lowering says what it knows
# (`_deffun_julia_kind`): `Val(:array)` for such an array, `Val(:unsure)` where it can be
# either. `gives` are functions whose result is still to be looked at.
_julia_source_row(::Val{:unsure}, J, value::AbstractVector) = throw(ArgumentError(_JULIA_SOURCE_UNSURE))
_julia_source_row(kind::Val, J, value, gives...) =
    _julia_source_row(any(_julia_source_gives_array, gives) ? Val(:unsure) : kind, J, value)
const _JULIA_SOURCE_UNSURE = "a row is read from a value that can be a matrix or an array of vectors here, " *
    "so it can be a row vector or a vector; first hold the value in a local with its declared type, " *
    "such as `A::matrix[n, k] = ...` or `A::vector[n, k] = ...`"
# An argument `x`, the `i`th one of `f`, that is or can be an array of vectors.
const _JULIA_SOURCE_ARGUMENT = "an array of vectors is passed to a function that takes the argument for a matrix, " *
    "because the argument has no declared type; in that function, write `to_vector(A[i])` for the vectors `A[i]`"
const _JULIA_SOURCE_TUPLE = "a tuple that holds an array of vectors is passed to a function that can take the array for a matrix, " *
    "because the argument has no declared type; pass the array as an argument of its own"
const _JULIA_SOURCE_METHODS = "an array of vectors is passed to a function that has a method for a matrix as well, " *
    "and that one would be called; give the two methods different names"
_julia_source_argument(f, i::Val, kind::Val, x, gives...) = begin
    mistaken = _julia_source_mistaken(typeof(f), i, typeof(kind), typeof(x), map(typeof, gives))
    isnothing(mistaken) ? x : throw(ArgumentError(mistaken))
end
# What is wrong with passing it, or `nothing`.
_julia_source_mistaken(F, ::Val{i}, K, T, gives) where {i} = begin
    K <: Union{Val{:array},Val{:unsure}} || any(G -> _julia_source_gives_array(G, (:array, :unsure)), gives) || return nothing
    least = _julia_source_takes(F, i)
    least > 0 && _julia_source_dims(T) >= least && return T <: Union{Tuple,NamedTuple} ? _JULIA_SOURCE_TUPLE : _JULIA_SOURCE_ARGUMENT
    F !== Nothing && isdefined(F, :instance) && T <: AbstractArray{<:Number} &&
        any(m -> _julia_source_diverts(m, i, T), methods(F.instance)) ? _JULIA_SOURCE_METHODS : nothing
end
# Whether `m` takes the matrix `T` that stands for an array of vectors as its `i`th
# argument, but not the array itself.
_julia_source_diverts(m::Method, i, T) = begin
    sig = Base.unwrap_unionall(m.sig)
    i < length(sig.parameters) && ndims(T) > 1 || return false
    P = sig.parameters[i+1]
    Base.isvarargtype(P) && return false
    P = Base.rewrap_unionall(P, m.sig)
    typeintersect(P, T) !== Union{} && typeintersect(P, AbstractArray{<:AbstractVector,ndims(T)-1}) === Union{}
end
# A loop over such an array, or over an array of matrices, would run over its numbers.
const _JULIA_SOURCE_LOOP = "a loop runs over the entries of an array of vectors or matrices; " *
    "write it over their indices, such as `for i in 1:n` for `A::vector[n, k]`"
_julia_source_entries(kind::Val, x, gives...) =
    _julia_source_loops(typeof(kind), typeof(x), map(typeof, gives)) ? throw(ArgumentError(_JULIA_SOURCE_LOOP)) : x
_julia_source_loops(K, T, gives) = !(T <: Union{Number,AbstractVector}) &&
    (K <: Union{Val{:array},Val{:numbers},Val{:unsure}} || T <: AbstractArray && ndims(T) > 2 ||
        any(_julia_source_gives_array, gives))
# `length` would count its numbers, and not its vectors as in Stan. Nothing tells it from a matrix.
const _JULIA_SOURCE_LENGTH = "`length` is given a value that can be a matrix or an array of vectors here; " *
    "write `num_elements(A)` for all its numbers, or its declared size, such as `n` for `A::vector[n, k]`"
_julia_source_length(x) = _julia_source_counts(typeof(x)) ? length(x) : throw(ArgumentError(_JULIA_SOURCE_LENGTH))
_julia_source_counts(T) = !(T <: AbstractArray) || T <: Union{AbstractVector,LinearAlgebra.AdjOrTransAbsVec}
# How many rounds a loop over the entry `x` of such an array has.
_julia_source_rounds(x::AbstractVector) = length(x)
_julia_source_rounds(x) = throw(ArgumentError(_JULIA_SOURCE_LOOP))
# The dimensions of an array the recorded source can have allocated, also in a tuple. The
# index that reads it from there counts as one more, which a named tuple can have as well.
_julia_source_dims(T) = 0
_julia_source_dims(::Type{T}) where {T<:Union{Tuple,NamedTuple}} = begin
    isconcretetype(T) || return typemax(Int)
    inner = maximum(map(_julia_source_dims, fieldtypes(T)); init=0)
    1 < inner < typemax(Int) ? inner + 1 : inner
end
_julia_source_dims(::Type{T}) where {T<:AbstractArray} = begin
    eltype(T) <: AbstractArray || return ndims(T)
    # The type of an array of arrays tells, unless its entries are such arrays.
    inner = _julia_source_dims(eltype(T))
    inner < 2 ? 0 : ndims(T) + inner
end
# What `@juliacompat` records of a method that such arrays concern: its argument types,
# whether its result is one (`kind`, `gives`, and `of`, the arguments that are functions
# whose result it gives) and its declared number of dimensions (`dims`, 0 where that is not
# certain), and for each argument the least number of dimensions from which on it is
# mistaken for a matrix (`takes`, 0 for never). `with_numbers` holds the same number for
# calls where the arguments at the given positions, which are indices, are numbers.
_julia_source_traits(f, ::Type) = nothing
_julia_source_all_traits(F::Type) = begin
    found = Any[]
    isdefined(F, :instance) || return found
    for m in methods(_julia_source_traits, Tuple{F,Type})
        given = Base.unwrap_unionall(Base.unwrap_unionall(m.sig).parameters[3])
        T = given.parameters[1] isa TypeVar ? given.parameters[1].ub : given.parameters[1]
        T <: Tuple && push!(found, (T, Base.invokelatest(_julia_source_traits, F.instance, T)))
    end
    filter!(((_, traits),) -> !isnothing(traits), found)
end
_julia_source_gives_array(f) = _julia_source_gives_array(typeof(f))
_julia_source_gives_array(F::Type, kinds=(:array, :numbers, :unsure), seen=Base.IdSet{Any}()) = begin
    F in seen && return false
    push!(seen, F)
    # Nothing is known of a closure.
    F <: Function && (!isdefined(F, :instance) || startswith(string(nameof(F.instance)), '#')) && return true
    any(_julia_source_all_traits(F)) do (_, traits)
        given = _julia_source_given(traits)
        traits.kind in kinds || !isempty(traits.of) || isnothing(given) || any(g -> _julia_source_gives_array(typeof(g), kinds, seen), given)
    end
end
# The functions whose result a method returns, or `nothing` while one is not defined.
_julia_source_given(traits) = try
    Base.invokelatest(traits.gives)
catch e
    e isa UndefVarError || rethrow()
    nothing
end
_julia_source_least(takes) = (takes = filter(>(0), takes); isempty(takes) ? 0 : minimum(takes))
# No function, or one that is not defined by `@juliacompat`: `i` says it.
_julia_source_takes(::Type{Nothing}, i) = i
_julia_source_takes(F::Type, i) = begin
    # No function of `@juliacompat`: nothing is known.
    isdefined(F, :instance) && _julia_source_recorded(F.instance) || return 2
    _julia_source_least(vcat(Int[traits.takes[i] for (_, traits) in _julia_source_all_traits(F) if i in eachindex(traits.takes)],
        Int[_deffun_julia_handed(m, i, Dict{Any,Int}()) for m in methods(F.instance)]))
end
_julia_source_recorded(f) = f isa Function && any(methods(f)) do m
    !isnothing(Base.invokelatest(_deffun_julia_source, m.sig))
end
_julia_source_held(x) = x
# Stands for a source that no longer fits the methods of `f`, which it calls.
_julia_source_outdated(::Val{f}) where {f} = throw(ArgumentError(_julia_source_outdated_message(f)))
_julia_source_outdated_message(f) = "`$f`, or a function it calls, has another method since this function was defined, " *
    "which gives or takes an array of vectors differently; define this function after all those methods"
# What `L[I...] .= x` spreads: a row over several rows as it is, and into one as its entries.
_julia_source_spread(x, I...) = x
_julia_source_spread(x::LinearAlgebra.AdjOrTransAbsVec, i) = Base.vec(x)
_julia_source_spread(x::LinearAlgebra.AdjOrTransAbsVec, i, j) = x
_julia_source_spread(x::LinearAlgebra.AdjOrTransAbsVec, i::Integer, j) = Base.vec(x)
_julia_source_spread(x::LinearAlgebra.AdjOrTransAbsVec, i, j::Integer) = Base.vec(x)
_julia_source_spread(x::LinearAlgebra.AdjOrTransAbsVec, i::Integer, j::Integer) = x
# Fewer indices than `x` has dimensions select all that lies behind them, as in Stan:
# `x[i]` of a matrix is its row `i`. Julia reads a single index as a linear one.
const _JuliaIndex = Union{Integer,AbstractVector{<:Integer},Colon}
_julia_all_indices(x, I::Tuple) = I
_julia_all_indices(::LinearAlgebra.AdjOrTransAbsVec, I::Tuple{_JuliaIndex}) = I
_julia_all_indices(::AbstractArray{<:Any,D}, I::Tuple{Vararg{_JuliaIndex,N}}) where {D,N} =
    (I..., ntuple(_ -> Colon(), Val(max(D - N, 0)))...)
# Stan indexes through an array into its entries: with an array of vectors,
# `x[i, j]` is `x[i][j]`, and `x[a:b, j]` holds entry `j` of each. Julia reads
# `x[i, 1]` as `x[i]`, because it allows trailing ones.
_julia_through_entries(x, ::Val) = false
_julia_through_entries(::AbstractArray{<:AbstractArray,D}, ::Val{N}) where {D,N} = N > D
_julia_split_indices(::AbstractArray{<:Any,D}, I::Tuple) where {D} = Base.IteratorsMD.split(I, Val(D))
function _julia_index_entries(x, I::Tuple)
    outer, inner = _julia_split_indices(x, I)
    entries = _julia_getindex(x, outer...)
    entry(e) = _julia_index(Val(:matrix), e, inner...)
    outer isa Tuple{Vararg{Integer}} ? entry(entries) : map(entry, entries)
end
# Index `d` of `n` into `x`, past its `D` dimensions, as an index of its entries.
_julia_entry_bound(x::AbstractArray{<:Any,D}, ::Val{d}, ::Val{n}) where {D,d,n} =
    (first(x), Val(d - D), Val(n - D))
const _JuliaStaticValue = Union{StaticArrays.StaticArray,
    LinearAlgebra.AdjOrTrans{<:Any,<:StaticArrays.StaticVector}}
_julia_repeat_static(x::_JuliaStaticValue, sizes::_JuliaStaticSizes, ::_JuliaStaticSize{k}, stack) where {k} =
    k > 0 && _julia_static_fits(sizes) ? stack(ntuple(_ -> x, Val(k))...) : nothing
_julia_repeat_static(x, sizes, copies, stack) = nothing
# Static slices (snag `juliacompat-stat-75c9ba31`). The `@juliacompat` lowering
# reads `x[a:b]` as `_julia_getindex(x, _julia_static_range(a, b))`, with each
# bound in a size position. When both bounds are static sizes the range is
# StaticArrays' `SUnitRange`, and the slice is an `SArray`, of a static or a
# dense `x` alike, when it holds at most `_JULIA_STATIC_LENGTH` elements.
# Otherwise every index is the ordinary range, and the slice is dense as before.
_julia_static_range(::_JuliaStaticSize{a}, ::_JuliaStaticSize{b}) where {a,b} =
    StaticArrays.SUnitRange{a,max(b - a + 1, 0)}()
_julia_static_range(a, b) = _julia_size_int(a):_julia_size_int(b)
_julia_dense_index(r::StaticArrays.SUnitRange) = first(r):last(r)
_julia_dense_index(i) = i
# Elements an index contributes to the slice, as far as its type tells.
_julia_slice_count(axis, ::StaticArrays.SUnitRange{a,n}) where {a,n} = n
_julia_slice_count(axis, index::StaticArrays.StaticArray) = length(index)
_julia_slice_count(::_JuliaStaticSize{n}, ::Colon) where {n} = n
_julia_slice_count(axis, index) = 1
_julia_slice_axes(x, ::Tuple{Any}) = (_julia_static_length(x),)
_julia_slice_axes(x, ::NTuple{N,Any}) where {N} = ntuple(d -> _julia_axis_size(axes(x, d)), Val(N))
# Only an array, or a tuple, has axes; any other value has its own `getindex`.
_julia_slice_fits(x, I::Tuple) = (x isa AbstractArray || x isa Tuple && length(I) == 1) &&
    prod(map(_julia_slice_count, _julia_slice_axes(x, I), I)) <= _JULIA_STATIC_LENGTH
_julia_getindex(x, I::Vararg{Any,N}) where {N} =
    _julia_slice_fits(x, I) ? x[I...] : x[map(_julia_dense_index, I)...]
_julia_getindex(x, I::Vararg{Integer,N}) where {N} = x[I...]
# `end` and `begin` in such an index, for its `n` indices: a static size along
# a static axis, so that `x[2:end]` of a static `x` is static too. A single index
# counts the entries of a row, and the first dimension of any other array.
_julia_static_lastindex(x, ::Val, ::Val{1}) = lastindex(x)
_julia_static_lastindex(x::AbstractArray, d::Val, ::Val{1}) = _julia_dim_last(x, d)
_julia_static_lastindex(x::LinearAlgebra.AdjOrTransAbsVec, d::Val, ::Val{1}) = _julia_dim_last(parent(x), d)
_julia_static_lastindex(x, d::Val, n::Val) = _julia_through_entries(x, d) ?
    _julia_static_lastindex(_julia_entry_bound(x, d, n)...) : _julia_dim_last(x, d)
_julia_dim_last(x, ::Val{d}) where {d} = lastindex(x, d)
_julia_dim_last(x::AbstractArray, ::Val{d}) where {d} = _julia_axis_last(axes(x, d))
_julia_axis_last(axis::_JuliaStaticSize) = axis
_julia_axis_last(axis) = last(axis)
_julia_static_firstindex(x, ::Val, ::Val{1}) = firstindex(x)
_julia_static_firstindex(x::AbstractArray, d::Val, ::Val{1}) = _julia_dim_first(x, d)
_julia_static_firstindex(x::LinearAlgebra.AdjOrTransAbsVec, d::Val, ::Val{1}) = _julia_dim_first(parent(x), d)
_julia_static_firstindex(x, d::Val, n::Val) = _julia_through_entries(x, d) ?
    _julia_static_firstindex(_julia_entry_bound(x, d, n)...) : _julia_dim_first(x, d)
_julia_dim_first(x, ::Val{d}) where {d} = firstindex(x, d)
_julia_dim_first(x::AbstractArray, ::Val{d}) where {d} = _julia_axis_first(axes(x, d))
_julia_axis_first(::_JuliaStaticSize) = _JuliaStaticSize{1}()
_julia_axis_first(axis) = first(axis)

jcall(::Val{:rep_vector}, ::_JuliaScope, x, n::Integer) = fill(x, n)
jcall(::Val{:rep_vector}, ::_JuliaScope, x, n::_JuliaStaticSize) = _julia_fill(x, (n,))
jcall(::Val{:rep_array}, ::_JuliaScope, x, dims::Integer...) = fill(x, dims...)
jcall(::Val{:rep_array}, ::_JuliaScope, x, dims::_JuliaSize...) = _julia_fill(x, dims)
# Copies of a matrix are one array of numbers, like a declared `a::matrix[3, k, k]`, so that `length` and the
# entries `M` of `for M in a` are the same as in Stan. Copies of a vector or a row are a list of those.
jcall(::Val{:rep_array}, ::_JuliaScope, x::AbstractMatrix{<:Number}, dims::Integer...) = _julia_copies(x, dims)
jcall(::Val{:rep_array}, ::_JuliaScope, x::AbstractMatrix{<:Number}, dims::_JuliaSize...) = _julia_copies(x, map(_julia_size_int, dims))
_julia_copies(x::LinearAlgebra.AdjOrTransAbsVec, dims::Tuple) = fill(x, dims...)
_julia_copies(x::AbstractMatrix, dims::Tuple) = repeat(Base.reshape(x, map(_ -> 1, dims)..., size(x)...), dims..., 1, 1)
jcall(::Val{:rep_matrix}, ::_JuliaScope, x::Number, m::Integer, n::Integer) = fill(x, m, n)
jcall(::Val{:rep_matrix}, ::_JuliaScope, x::Number, m::_JuliaSize, n::_JuliaSize) = _julia_fill(x, (m, n))
jcall(::Val{:rep_matrix}, ::_JuliaScope, x::AbstractVector, n::Integer) = repeat(x, 1, n)
function jcall(tag::Val{:rep_matrix}, scope::_JuliaScope, x::AbstractVector, n::_JuliaStaticSize)
    stacked = _julia_repeat_static(x, (_julia_axis_size(axes(x, 1)), n), n, Base.hcat)
    stacked === nothing ? jcall(tag, scope, x, _julia_size_int(n)) : stacked
end
# A row vector that reaches Julia as a one-row matrix (`v'`) stacks `m` copies.
# A row vector held as a plain `Vector` takes the method above (todo `15foikj`).
function jcall(::Val{:rep_matrix}, ::_JuliaScope, x::AbstractMatrix, m::Integer)
    _julia_check_row(:rep_matrix, x)
    repeat(x, m, 1)
end
function jcall(tag::Val{:rep_matrix}, scope::_JuliaScope, x::AbstractMatrix, m::_JuliaStaticSize)
    _julia_check_row(:rep_matrix, x)
    stacked = _julia_repeat_static(x, (m, _julia_axis_size(axes(x, 2))), m, vcat)
    stacked === nothing ? jcall(tag, scope, x, _julia_size_int(m)) : stacked
end
# Result reuse (snag `a-stanblocks-def-e33a9bbc`). A `@juliacompat` method whose
# result is a local bound once, at the top of its body, by `rep_vector`,
# `rep_array` or `rep_matrix` of a number, and returned as that local, also
# gets a `MutatingFunctions.apply!!` method (`_deffun_julia_destination`): the
# same body, with that one call filling the caller's `cache` instead of
# allocating. MutatingFunctions is the registry a caller with owned storage
# asks, ReactiveKernels' non-allocating preparation among them: a registered
# form keeps a cache slot for the call. `_julia_into` fills `cache` when the
# ordinary call would return an array of its type and size and `cache` shares
# no memory with the arguments (`_julia_into_owned`); otherwise it makes the
# ordinary call. Either way the body then sees what the ordinary call gives:
# every entry the fill value, then its own writes. A size whose result is a
# static array keeps the static array (`_julia_fill`); its caller holds no
# cache for it.
_julia_into(cache, tag::Val, scope::_JuliaScope, args::Vararg{Any,N}) where {N} = jcall(tag, scope, args...)
_julia_into(cache, ::Val{:rep_vector}, ::_JuliaScope, x::Number, n::Integer) = _julia_into_fill(cache, x, (n,))
_julia_into(cache, ::Val{:rep_array}, ::_JuliaScope, x::Number, dims::Vararg{Integer,N}) where {N} =
    _julia_into_fill(cache, x, dims)
_julia_into(cache, ::Val{:rep_matrix}, ::_JuliaScope, x::Number, m::Integer, n::Integer) =
    _julia_into_fill(cache, x, (m, n))
_julia_into(cache, tag::Val{:rep_vector}, scope::_JuliaScope, x::Number, n::_JuliaStaticSize) =
    _julia_into_sized(cache, tag, scope, x, (n,))
_julia_into(cache, tag::Val{:rep_array}, scope::_JuliaScope, x::Number, dims::Vararg{_JuliaSize,N}) where {N} =
    _julia_into_sized(cache, tag, scope, x, dims)
_julia_into(cache, tag::Val{:rep_matrix}, scope::_JuliaScope, x::Number, m::_JuliaSize, n::_JuliaSize) =
    _julia_into_sized(cache, tag, scope, x, (m, n))
_julia_into_sized(cache, tag, scope, x, dims::_JuliaStaticSizes) =
    _julia_static_fits(dims) ? jcall(tag, scope, x, dims...) : _julia_into_fill(cache, x, map(_julia_size_int, dims))
_julia_into_sized(cache, tag, scope, x, dims::Tuple) = _julia_into_fill(cache, x, map(_julia_size_int, dims))
_julia_into_fill(cache::Array{T,N}, x::T, dims::NTuple{N,Integer}) where {T<:Number,N} =
    size(cache) == dims ? fill!(cache, x) : fill(x, dims)
_julia_into_fill(cache, x, dims::Tuple) = fill(x, dims)
# The cache a destination method may fill: `nothing` (the ordinary call) when
# it may share memory with an argument, which the body can still read after the
# fill.
_julia_into_owned(cache::AbstractArray, args::Vararg{Any,N}) where {N} =
    any(a -> _julia_into_shares(cache, a), args) ? nothing : cache
_julia_into_shares(cache, a::AbstractArray) = Base.mightalias(cache, a)
_julia_into_shares(cache, a::Tuple) = any(x -> _julia_into_shares(cache, x), a)
_julia_into_shares(cache, a) = false

jcall(::Val{:to_vector}, ::_JuliaScope, x) = vec(x)
jcall(::Val{:to_row_vector}, ::_JuliaScope, x) = vec(x)
jcall(::Val{:to_row_vector}, ::_JuliaRowScope, x) = _julia_row(vec(x))
# `row(A, i)` and `rep_row_vector(x, n)` are Stan row vectors, held as rows in a
# body's own scope; `col(A, j)` is a vector.
jcall(::Val{:row}, ::_JuliaScope, x::AbstractMatrix, i::Integer) = x[i, :]
jcall(::Val{:row}, ::_JuliaRowScope, x::AbstractMatrix, i::Integer) = _julia_row(x[i, :])
jcall(::Val{:col}, ::_JuliaScope, x::AbstractMatrix, j::Integer) = x[:, j]
jcall(::Val{:rep_row_vector}, scope::_JuliaScope, x, n::_JuliaSize) =
    _julia_row_result(scope, jcall(Val(:rep_vector), scope, x, n))
jcall(::Val{:to_array_1d}, ::_JuliaScope, x) = collect(vec(x))
jcall(::Val{:to_array_2d}, ::_JuliaScope, x, m::Integer, n::Integer) = Base.reshape(collect(x), m, n)
jcall(::Val{:to_matrix}, ::_JuliaScope, x, m::Integer, n::Integer) = Base.reshape(collect(x), m, n)
# A static value refilled into static sizes stays static; StaticArrays checks
# that the lengths agree, as Stan does.
jcall(tag::Val{:to_matrix}, scope::_JuliaScope, x, m::_JuliaSize, n::_JuliaSize) =
    jcall(tag, scope, x, _julia_size_int(m), _julia_size_int(n))
jcall(::Val{:to_matrix}, ::_JuliaScope, x::StaticArrays.StaticArray, ::_JuliaStaticSize{m}, ::_JuliaStaticSize{n}) where {m,n} =
    Base.reshape(x, StaticArrays.Size(m, n))
jcall(::Val{:append_array}, ::_JuliaScope, xs...) = vcat(xs...)
# A row here is one of an array (`_julia_places`).
jcall(::Val{:append_array}, ::_JuliaOrientedScope, x::LinearAlgebra.AdjOrTransAbsVec, y) = vcat(Base.vec(x), y)
jcall(::Val{:append_array}, ::_JuliaOrientedScope, x, y::LinearAlgebra.AdjOrTransAbsVec) = vcat(x, Base.vec(y))
jcall(::Val{:append_array}, ::_JuliaOrientedScope, x::LinearAlgebra.AdjOrTransAbsVec, y::LinearAlgebra.AdjOrTransAbsVec) =
    vcat(Base.vec(x), Base.vec(y))
jcall(::Val{:append_row}, ::_JuliaScope, xs...) = vcat(xs...)
# Stan's `append_row` of row vectors stacks them into a matrix, one row each.
# Julia holds a row vector as a plain vector (or as a one-row matrix, `x'`), so
# `vcat` would concatenate them into one long vector. The `@juliacompat` lowering
# picks this tag when every argument is declared `row_vector` (todo 15foikj).
# A static vector's row is a static one-row matrix.
_julia_as_row(x::AbstractVector) = Base.reshape(x, 1, length(x))
_julia_as_row(x::StaticArrays.StaticVector) = Base.reshape(x, StaticArrays.Size(1, length(x)))
_julia_as_row(x::AbstractMatrix) = (_julia_check_row(:append_row, x); x)
jcall(::Val{:append_row_of_rows}, ::_JuliaScope, xs::Union{AbstractVector,AbstractMatrix}...) =
    vcat(map(_julia_as_row, xs)...)
jcall(::Val{:append_row}, ::_JuliaScope, x::AbstractMatrix, y::AbstractVector) =
    vcat(x, _julia_as_row(y))
jcall(::Val{:append_row}, ::_JuliaScope, x::AbstractVector, y::AbstractMatrix) =
    vcat(_julia_as_row(x), y)
jcall(::Val{:append_col}, ::_JuliaScope, xs...) = Base.hcat(xs...)
jcall(::Val{:append_col}, ::_JuliaOrientedScope, xs...) = _julia_rowwise(Base.hcat(xs...), xs...)
jcall(::Val{:hcat}, ::_JuliaScope, xs...) = Base.hcat(xs...)
jcall(::Val{:reshape}, ::_JuliaScope, x, dims::Integer...) = Base.reshape(x, dims...)
# The dot-product family.  Julia arrays carry no vector/row-vector distinction,
# so a Stan row vector result is a plain vector here, as for `to_row_vector`.
# `LinearAlgebra.dot` rejects unequal lengths itself; the row and column forms
# check sizes first because broadcasting would stretch a singleton dimension.
# A Stan row vector arrives as a plain vector (`A[i, :]`, `to_row_vector`) or
# as an adjoint (`x'`); a dot product is the same in either orientation.
const _JuliaDotOperand = Union{AbstractVector{<:Real},LinearAlgebra.AdjOrTransAbsVec{<:Real}}
_julia_dot_operand(x::AbstractVector) = x
_julia_dot_operand(x::LinearAlgebra.AdjOrTransAbsVec) = Base.vec(x)
jcall(::Val{:dot_product}, ::_JuliaScope, x::_JuliaDotOperand, y::_JuliaDotOperand) =
    LinearAlgebra.dot(_julia_dot_operand(x), _julia_dot_operand(y))
jcall(::Val{:dot_self}, ::_JuliaScope, x::_JuliaDotOperand) =
    LinearAlgebra.dot(_julia_dot_operand(x), _julia_dot_operand(x))
function jcall(::Val{:rows_dot_product}, ::_JuliaScope, x::AbstractMatrix{<:Real}, y::AbstractMatrix{<:Real})
    _julia_check_matching_sizes(:rows_dot_product, x, y)
    vec(sum(x .* y; dims=2))
end
function jcall(::Val{:columns_dot_product}, ::_JuliaScope, x::AbstractMatrix{<:Real}, y::AbstractMatrix{<:Real})
    _julia_check_matching_sizes(:columns_dot_product, x, y)
    vec(sum(x .* y; dims=1))
end
jcall(::Val{:rows_dot_self}, ::_JuliaScope, x::AbstractMatrix{<:Real}) = vec(sum(x .* x; dims=2))
jcall(::Val{:columns_dot_self}, ::_JuliaScope, x::AbstractMatrix{<:Real}) = vec(sum(x .* x; dims=1))
# Their column results are Stan row vectors, held as rows in a body's own scope.
function jcall(::Val{:columns_dot_product}, ::_JuliaRowScope, x::AbstractMatrix{<:Real}, y::AbstractMatrix{<:Real})
    _julia_check_matching_sizes(:columns_dot_product, x, y)
    _julia_row(vec(sum(x .* y; dims=1)))
end
jcall(::Val{:columns_dot_self}, ::_JuliaRowScope, x::AbstractMatrix{<:Real}) = _julia_row(vec(sum(x .* x; dims=1)))
# A vector is a matrix of one column and a row vector one of one row, so of
# vectors the row forms multiply entry by entry and the column forms are one dot
# product, and of row vectors the other way round (snag `in-a-deffun-juli-2c77962a`).
# A plain vector is a column; a row is held as a row (`_julia_row`).
function jcall(::Val{:rows_dot_product}, ::_JuliaScope, x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    _julia_check_matching_sizes(:rows_dot_product, x, y)
    x .* y
end
function jcall(::Val{:columns_dot_product}, scope::_JuliaScope, x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    _julia_check_matching_sizes(:columns_dot_product, x, y)
    _julia_row_result(scope, [LinearAlgebra.dot(x, y)])
end
jcall(::Val{:rows_dot_self}, ::_JuliaScope, x::AbstractVector{<:Real}) = x .* x
jcall(::Val{:columns_dot_self}, scope::_JuliaScope, x::AbstractVector{<:Real}) =
    _julia_row_result(scope, [LinearAlgebra.dot(x, x)])
function jcall(::Val{:rows_dot_product}, ::_JuliaScope, x::LinearAlgebra.AdjOrTransAbsVec{<:Real},
        y::LinearAlgebra.AdjOrTransAbsVec{<:Real})
    _julia_check_matching_sizes(:rows_dot_product, x, y)
    [LinearAlgebra.dot(parent(x), parent(y))]
end
jcall(::Val{:rows_dot_self}, ::_JuliaScope, x::LinearAlgebra.AdjOrTransAbsVec{<:Real}) =
    [LinearAlgebra.dot(parent(x), parent(x))]
# Both scope kinds spelled out: a row is also a matrix, which the row scope's
# own matrix methods above take.
for S in (_JuliaScope, _JuliaRowScope)
    @eval function jcall(::Val{:columns_dot_product}, scope::$S, x::LinearAlgebra.AdjOrTransAbsVec{<:Real},
            y::LinearAlgebra.AdjOrTransAbsVec{<:Real})
        _julia_check_matching_sizes(:columns_dot_product, x, y)
        _julia_row_result(scope, parent(x) .* parent(y))
    end
    @eval jcall(::Val{:columns_dot_self}, scope::$S, x::LinearAlgebra.AdjOrTransAbsVec{<:Real}) =
        _julia_row_result(scope, parent(x) .* parent(x))
end
# LinearAlgebra.exp uses LAPACK balancing, whose foreign call `gebal` has no
# Enzyme rule.  Scaling and squaring a short Taylor series keeps the Julia target
# differentiable through matrix products.  At norm <= 1/2, the 24-term tail
# is below 4e-33 before roundoff and squaring.
function _deffun_julia_matrix_exp(x::AbstractMatrix{<:Real})
    n, m = size(x)
    n == m || throw(DimensionMismatch("matrix_exp requires a square matrix"))
    T = promote_type(eltype(x), Float64)
    scale_norm = zero(T)
    for i in 1:n
        row_norm = zero(T)
        for j in 1:n
            row_norm += abs(x[i, j])
        end
        scale_norm = max(scale_norm, row_norm)
    end
    isfinite(scale_norm) || throw(DomainError(scale_norm, "matrix_exp requires finite entries"))
    scaled = x
    squarings = 0
    while scale_norm > 0.5
        scaled = scaled / 2
        scale_norm /= 2
        squarings += 1
    end
    unit = _julia_identity(x, T)
    # Accumulate exp(scaled) - I. Adding I here can round a slow mode
    # straight to 1, an error amplified by every subsequent squaring.
    term = unit * scaled
    remainder = term
    for k in 2:24
        term = term * scaled / k
        remainder = remainder + term
    end
    # Near 1, each ordinary squaring roughly doubles the rounding error
    # from restoring I. Limit that amplification to 2^4 for slow modes.
    ordinary = min(squarings, 4)
    if squarings > ordinary
        result = _julia_square_expm1(remainder, unit, squarings - ordinary)
    else
        result = unit + remainder
    end
    for _ in 1:ordinary
        result = result * result
    end
    result
end

# Square D + R with D a diagonal of zeros and ones. Initially D = I, so
# the update is 2R + R². Once a diagonal moves away from 1, fold its unit
# into R before squaring again: a fast decay can then tend to zero without
# cancellation in 1 + (-1 + ε). Other entries retain their small increments.
function _julia_square_expm1(R, unit, squarings)
    d = LinearAlgebra.diag(unit)
    for _ in 1:squarings
        fold = ifelse.(abs.(LinearAlgebra.diag(R)) .>= 0.5, d, zero(eltype(d)))
        R = R .+ unit .* fold
        d = d - fold
        # D² = D, and (DR + RD)[i,j] = (d[i] + d[j]) R[i,j].
        R = R * R .+ (d .+ transpose(d)) .* R
    end
    R .+ unit .* d
end

# The identity of `x`'s size and kind: a static matrix stays static, so the
# series and its squarings never leave the stack.
_julia_identity(x::StaticArrays.StaticMatrix, ::Type{T}) where {T} = StaticArrays.similar_type(x, T)(LinearAlgebra.I)
_julia_identity(x, ::Type{T}) where {T} = Matrix{T}(LinearAlgebra.I, size(x)...)
jcall(::Val{:matrix_exp}, ::_JuliaScope, x::AbstractMatrix{<:Real}) = _deffun_julia_matrix_exp(x)
function jcall(::Val{:matrix_power}, ::_JuliaScope, x::AbstractMatrix{<:Real}, n::Integer)
    n >= 0 || throw(DomainError(n, "matrix_power requires a nonnegative integer exponent"))
    all(isfinite, x) || throw(DomainError(x, "matrix_power requires finite entries"))
    Base.:^(x, n)
end
jcall(::Val{:cumulative_sum}, ::_JuliaScope, x) = cumsum(x)
jcall(tag::Val{:cumulative_sum}, scope::_JuliaScope, x::LinearAlgebra.AdjOrTransAbsVec) =
    _julia_rewrap(x, jcall(tag, scope, parent(x)))
# Stan's `head` / `tail` take `0 <= n <= length(v)` elements; a negative `n` is
# out of range, where Julia's empty `1:n` would return no elements. A row vector
# held as an adjoint stays one.
_julia_slice_length(v, n) = 0 <= n <= length(v) ? n : throw(BoundsError(v, n))
jcall(::Val{:head}, ::_JuliaScope, v::AbstractVector, n::Integer) = v[1:_julia_slice_length(v, n)]
jcall(::Val{:tail}, ::_JuliaScope, v::AbstractVector, n::Integer) =
    v[end-_julia_slice_length(v, n)+1:end]
jcall(::Val{:reverse}, ::_JuliaScope, v::AbstractVector) = Base.reverse(v)
# Stan's `segment(v, i, n)` is the `n` elements from `i`, `v[i:i + n - 1]`.
# Stan Math (`prim/fun/segment.hpp`) requires `1 <= i <= length(v)` even when
# `n == 0`, and the last index `i + n - 1` in range otherwise. A negative `n`
# is out of range, as for `head`.
function _julia_segment_range(v, i, n)
    1 <= i <= length(v) || throw(BoundsError(v, i))
    0 <= n <= length(v) - i + 1 || throw(BoundsError(v, i:i + n - 1))
    i:i + n - 1
end
jcall(::Val{:segment}, ::_JuliaScope, v::AbstractVector, i::Integer, n::Integer) =
    v[_julia_segment_range(v, i, n)]
# A static `n` (and `i`) from the `@juliacompat` lowering slices through
# `_julia_getindex` after the same checks, so the result is static whenever the
# slice's bounds are (snag `juliacompat-stat-75c9ba31`). `a + s * b + c` of two
# sizes is static when both are and the result is not negative.
_julia_size_affine(::_JuliaStaticSize{a}, ::Val{s}, ::_JuliaStaticSize{b}, ::Val{c}) where {a,s,b,c} =
    _julia_static_size(Val(a + s * b + c))
_julia_size_affine(a, ::Val{s}, b, ::Val{c}) where {s,c} = _julia_size_int(a) + s * _julia_size_int(b) + c
function jcall(::Val{:head}, ::_JuliaScope, v::AbstractVector, n::_JuliaStaticSize)
    _julia_slice_length(v, _julia_size_int(n))
    _julia_getindex(v, _julia_static_range(_JuliaStaticSize{1}(), n))
end
function jcall(::Val{:tail}, ::_JuliaScope, v::AbstractVector, n::_JuliaStaticSize)
    _julia_slice_length(v, _julia_size_int(n))
    last = _julia_static_lastindex(v, Val(1), Val(1))
    _julia_getindex(v, _julia_static_range(_julia_size_affine(last, Val(-1), n, Val(1)), last))
end
function jcall(::Val{:segment}, ::_JuliaScope, v::AbstractVector, i::_JuliaSize, n::_JuliaSize)
    _julia_segment_range(v, _julia_size_int(i), _julia_size_int(n))
    _julia_getindex(v, _julia_static_range(i, _julia_size_affine(i, Val(1), n, Val(-1))))
end
_julia_rewrap(::LinearAlgebra.Adjoint, x) = adjoint(x)
_julia_rewrap(::LinearAlgebra.Transpose, x) = transpose(x)
jcall(tag::Val{:head}, scope::_JuliaScope, v::LinearAlgebra.AdjOrTransAbsVec, n::_JuliaSize) =
    _julia_rewrap(v, jcall(tag, scope, parent(v), n))
jcall(tag::Val{:tail}, scope::_JuliaScope, v::LinearAlgebra.AdjOrTransAbsVec, n::_JuliaSize) =
    _julia_rewrap(v, jcall(tag, scope, parent(v), n))
jcall(tag::Val{:reverse}, scope::_JuliaScope, v::LinearAlgebra.AdjOrTransAbsVec) =
    _julia_rewrap(v, jcall(tag, scope, parent(v)))
jcall(tag::Val{:segment}, scope::_JuliaScope, v::LinearAlgebra.AdjOrTransAbsVec, i::_JuliaSize, n::_JuliaSize) =
    _julia_rewrap(v, jcall(tag, scope, parent(v), i, n))
# Stan Math 5.3.0 `sum_to_zero_constrain` / `sum_to_zero_free`
# (`prim/constraint/sum_to_zero_*.hpp`), loop for loop with 1-based indices. The
# free form checks its input as `check_sum_to_zero` does: nonempty, and the sum
# of all elements within `CONSTRAINT_TOLERANCE` of zero (for a matrix, the total
# only). The transform is linear, so `sum_to_zero_jacobian` adds nothing.
_julia_sum_to_zero_type(x) = promote_type(eltype(x), Float64)
function _julia_sum_to_zero_constrain(y::AbstractVector{<:Real})
    N = length(y)
    z = zeros(_julia_sum_to_zero_type(y), N + 1)
    sum_w = zero(eltype(z))
    for i in N:-1:1
        w = y[i] * inv(sqrt(i * (i + 1.0)))
        sum_w += w
        z[i] += sum_w
        z[i + 1] -= w * i
    end
    z
end
function _julia_sum_to_zero_constrain(x::AbstractMatrix{<:Real})
    N, M = size(x)
    Z = zeros(_julia_sum_to_zero_type(x), N + 1, M + 1)
    (N == 0 || M == 0) && return Z
    beta = zeros(eltype(Z), N)
    for j in M:-1:1
        ax_previous = zero(eltype(Z))
        a_j = inv(sqrt(j * (j + 1.0)))
        b_j = j * a_j
        for i in N:-1:1
            a_i = inv(sqrt(i * (i + 1.0)))
            b_i = i * a_i
            b_i_x = b_i * x[i, j] - ax_previous
            Z[i, j] = b_j * b_i_x - beta[i]
            beta[i] += a_j * b_i_x
            Z[N + 1, j] -= Z[i, j]
            Z[i, M + 1] -= Z[i, j]
            ax_previous += a_i * x[i, j]
        end
        Z[N + 1, M + 1] -= Z[N + 1, j]
    end
    Z
end
function _julia_check_sum_to_zero(z)
    isempty(z) && throw(ArgumentError(
        "sum_to_zero_unconstrain: sum_to_zero variable has size 0, but must have a non-zero size"))
    total = sum(z)
    abs(total) <= 1e-8 || throw(DomainError(total,
        "sum_to_zero_unconstrain: sum_to_zero variable does not sum to zero"))
    nothing
end
function _julia_sum_to_zero_unconstrain(z::AbstractVector{<:Real})
    _julia_check_sum_to_zero(z)
    N = length(z) - 1
    y = zeros(_julia_sum_to_zero_type(z), N)
    N == 0 && return y
    y[N] = -z[N + 1] * sqrt(N * (N + 1)) / N
    sum_w = zero(eltype(y))
    for i in N-1:-1:1
        n = Float64(i)
        w = y[i + 1] / sqrt((n + 1) * (n + 2))
        sum_w += w
        y[i] = (sum_w - z[i + 1]) * sqrt(n * (n + 1)) / n
    end
    y
end
function _julia_sum_to_zero_unconstrain(z::AbstractMatrix{<:Real})
    _julia_check_sum_to_zero(z)
    N, M = size(z) .- 1
    x = zeros(_julia_sum_to_zero_type(z), N, M)
    (N == 0 || M == 0) && return x
    beta = zeros(eltype(x), N)
    for j in M:-1:1
        ax_previous = zero(eltype(x))
        a_j = inv(sqrt(j * (j + 1.0)))
        b_j = j * a_j
        for i in N:-1:1
            a_i = inv(sqrt(i * (i + 1.0)))
            b_i = i * a_i
            x[i, j] = (z[i, j] + beta[i] + b_j * ax_previous) / (b_j * b_i)
            beta[i] += a_j * (b_i * x[i, j] - ax_previous)
            ax_previous += a_i * x[i, j]
        end
    end
    x
end
jcall(::Val{:sum_to_zero_constrain}, ::_JuliaScope, y::AbstractVecOrMat{<:Real}) =
    _julia_sum_to_zero_constrain(y)
jcall(::Val{:sum_to_zero_jacobian}, ::_JuliaScope, y::AbstractVecOrMat{<:Real}) =
    _julia_sum_to_zero_constrain(y)
jcall(::Val{:sum_to_zero_unconstrain}, ::_JuliaScope, z::AbstractVecOrMat{<:Real}) =
    _julia_sum_to_zero_unconstrain(z)
jcall(::Val{:mean}, ::_JuliaScope, x) = Statistics.mean(x)
jcall(::Val{:sd}, ::_JuliaScope, x) = Statistics.std(x)
jcall(::Val{:broadcasted_getindex}, ::_JuliaScope, x, i) = x isa AbstractArray ? x[i] : x
jcall(::Val{:jmap}, ::_JuliaScope, f, x) = map(f, x)
# Stan's `jmap` gives a vector or an array, also for a row.
jcall(::Val{:jmap}, ::_JuliaScope, f, x::LinearAlgebra.AdjOrTransAbsVec) = map(f, Base.vec(x))
# `jbroadcasted(f, args...)` runs the element loop its generated Stan function
# runs: over the leading dimension of the first array argument, slicing every
# array argument there (a vector's element, a matrix's row) and passing scalars
# through. Plain `broadcast` would iterate a matrix elementwise instead.
_julia_jb_elem(x::AbstractVector, i) = x[i]
_julia_jb_elem(x::AbstractArray, i) = collect(selectdim(x, 1, i))
_julia_jb_elem(x::LinearAlgebra.AdjOrTransAbsVec, i) = x[i]
_julia_jb_rounds(x) = axes(x, 1)
_julia_jb_rounds(x::LinearAlgebra.AdjOrTransAbsVec) = eachindex(Base.vec(x))
_julia_jb_elem(x, i) = x
function jcall(::Val{:jbroadcasted}, ::_JuliaScope, f, args...)
    k = findfirst(a -> a isa AbstractArray, args)
    k === nothing && return f(args...)
    rounds = _julia_jb_rounds(args[k])
    all(a -> !(a isa AbstractArray) || length(_julia_jb_rounds(a)) == length(rounds), args) ||
        throw(DimensionMismatch("dotted call: the containers have different lengths"))
    [f(map(a -> _julia_jb_elem(a, i), args)...) for i in rounds]
end
jcall(::Val{:reject}, ::_JuliaScope, args...) = throw(ArgumentError(join(string.(args))))

# The element type of a real-valued typed local: the promotion of every numeric
# argument's type, Float64 when none is numeric or all are integers. Fold over
# the arguments one at a time. Broadcasting over the argument tuple instead
# inferred `Any` once the arguments spanned four distinct types (a matrix, a
# vector, a real and an int), the local became an abstract `Vector`, and the
# whole helper inferred `Any` (snag `called-the-julia-391794fa`).
_deffun_julia_numeric_type(x::Number) = typeof(x)
_deffun_julia_numeric_type(x::AbstractArray{<:Number}) = eltype(x)
_deffun_julia_numeric_type(_) = Union{}
_deffun_julia_real_type(args...) = begin
    T = Base.afoldl((S, x) -> promote_type(S, _deffun_julia_numeric_type(x)), Union{}, args...)
    T <: Integer ? Float64 : T
end
_deffun_julia_alloc(tag::Val, dims::Tuple, args...) =
    _deffun_julia_alloc_dense(tag, map(_julia_size_int, dims), args...)
_deffun_julia_alloc_dense(::Val{:int}, dims::Tuple, args...) = Array{Int}(undef, dims)
_deffun_julia_alloc_dense(::Val{:real}, dims::Tuple, args...) = Array{_deffun_julia_real_type(args...)}(undef, dims)
_deffun_julia_alloc_dense(::Val{:anything}, dims::Tuple, args...) = Array{Any}(undef, dims)
# A typed local with static sizes is a static array holding Stan's value for an
# unassigned local (NaN for a real, the smallest int for an int) until the body
# fills it; a dense local stays uninitialized.
_deffun_julia_alloc(tag::Val{:real}, dims::_JuliaStaticSizes, args...) = _julia_static_fits(dims) ?
    _julia_static_array(_deffun_julia_real_type(args...)(NaN), dims) :
    _deffun_julia_alloc_dense(tag, map(_julia_size_int, dims), args...)
_deffun_julia_alloc(tag::Val{:int}, dims::_JuliaStaticSizes, args...) = _julia_static_fits(dims) ?
    _julia_static_array(typemin(Int), dims) : _deffun_julia_alloc_dense(tag, map(_julia_size_int, dims), args...)
# An array of vectors, or of rows, holds one vector of its own for each entry.
_deffun_julia_alloc(::Val{:vectors}, dims::Tuple, args...) = _deffun_julia_alloc_entries(identity, dims, args...)
_deffun_julia_alloc(::Val{:rows}, dims::Tuple, args...) = _deffun_julia_alloc_entries(_julia_row, dims, args...)
_deffun_julia_alloc_entries(hold::F, dims::Tuple, args...) where {F} =
    [hold(_deffun_julia_alloc(Val(:real), (last(dims),), args...))
     for _ in CartesianIndices(map(_julia_size_int, Base.front(dims)))]
_deffun_julia_alloc_type(::Type{T}, dims::Tuple) where {T} = Array{T}(undef, map(_julia_size_int, dims))

const _JuliaCompound = Union{AbstractArray,Tuple,NamedTuple}
# Writes in a `@juliacompat` body. The lowering rebinds the written local to
# the result (`P = _deffun_julia_setindex!!(P, v, i, j)` for `P[i, j] = v`): a
# static array is rebuilt with the new entries, without allocating, and any
# other array is written in place and returned, as before. More indices than
# `A` has dimensions reach into its entries, as in a read (`_julia_index`): the
# entry is written the same way, and stored again. Fewer write all behind them.
_deffun_julia_setindex!!(A, v, I::Vararg{Any,N}) where {N} =
    _julia_through_entries(A, Val(N)) ? _deffun_julia_set_entries!!(A, v, I) :
        _deffun_julia_store!!(A, v, _julia_all_indices(A, I)...)
_deffun_julia_store!!(A, v, I::Vararg{Any,N}) where {N} =
    (_deffun_julia_check_entry(A, v, I); setindex!(A, _deffun_julia_entry(eltype(A), v), I...); A)
_deffun_julia_store!!(A::Tuple, v, i::Integer) = Base.setindex(A, v, i)
# An entry keeps its size, as in Stan, unless it is empty.
_deffun_julia_check_entry(A, v, I::Tuple) = nothing
function _deffun_julia_check_entry(A::AbstractArray{<:AbstractArray}, v::AbstractArray, I::Tuple)
    if I isa Tuple{Vararg{Integer}}
        isassigned(A, I...) || return nothing
        old, new = _julia_entry_size(A[I...]), _julia_entry_size(v)
        old == new || prod(old) == 0 ||
            throw(DimensionMismatch("a value of size $new is assigned to an entry of size $old"))
    elseif eltype(v) <: AbstractArray
        foreach((place, entry) -> _deffun_julia_check_entry(A, entry, Tuple(place)), CartesianIndices(A)[I...], v)
    end
    nothing
end
_julia_entry_size(x) = size(x)
_julia_entry_size(x::AbstractVector) = (1, length(x)) # as a row, which a vector may stand for
# Stores an entry again that a nested write has changed. What a tuple or another
# container holds is the entry itself, so one written in place is there already.
_deffun_julia_restore!!(A::AbstractArray, old, new, I::Vararg{Any,N}) where {N} = _deffun_julia_setindex!!(A, new, I...)
_deffun_julia_restore!!(A, old, new, I::Vararg{Any,N}) where {N} = old === new ? A : _deffun_julia_setindex!!(A, new, I...)
# A row takes the kind of the rows an array holds; `x'` is another one.
_deffun_julia_entry(::Type, v) = v
_deffun_julia_entry(::Type{LinearAlgebra.Transpose{T,S}}, v::LinearAlgebra.AdjOrTransAbsVec) where {T,S<:AbstractVector} =
    transpose(convert(S, _julia_row_entries(v)))
_deffun_julia_entry(::Type{LinearAlgebra.Adjoint{T,S}}, v::LinearAlgebra.AdjOrTransAbsVec) where {T,S<:AbstractVector} =
    adjoint(convert(S, _julia_row_entries(v)))
_deffun_julia_store!!(A::StaticArrays.SArray, v, I::Vararg{Integer,N}) where {N} = Base.setindex(A, v, I...)
_deffun_julia_store!!(A::StaticArrays.SArray, v, I::Vararg{Any,N}) where {N} =
    _julia_static_update(M -> setindex!(M, v, I...), A)
function _deffun_julia_set_entries!!(A, v, I::Tuple)
    outer, inner = _julia_split_indices(A, I)
    write(entry, value) = _deffun_julia_setindex!!(entry, value, inner...)
    outer isa Tuple{Vararg{Integer}} && return _deffun_julia_store!!(A, write(A[outer...], v), outer...)
    places = CartesianIndices(A)[outer...]
    size(v) == size(places) || throw(DimensionMismatch(
        "a value of size $(size(v)) is assigned to $(size(places)) entries of an array"))
    for (place, value) in zip(places, v)
        A = _deffun_julia_store!!(A, write(A[place], value), Tuple(place)...)
    end
    A
end
# `.=` into an array of arrays stores copies, as Stan's assignment does, and fills
# each of them with a single number.
_deffun_julia_dotfill!(A, src) = A .= src
_deffun_julia_dotfill!(A::AbstractArray{<:_JuliaCompound}, src) = Base.broadcast!(_deffun_julia_owned_copy, A, src)
_deffun_julia_dotfill!(A::AbstractArray{<:AbstractArray}, src::Number) = map!(entry -> _deffun_julia_filled(entry, src), A, A)
_deffun_julia_dotassign!!(A, src) = (_deffun_julia_dotfill!(A, src); A)
_deffun_julia_dotassign!!(A::StaticArrays.SArray, src) = convert(typeof(A), Base.broadcast(_julia_second, A, src))
_deffun_julia_dotsetindex!!(A, src, I::Vararg{Any,N}) where {N} =
    _julia_through_entries(A, Val(N)) || _julia_one_entry(A, I) ? _deffun_julia_dotset_entry!!(A, src, I) :
        _deffun_julia_dotstore!!(A, src, _julia_all_indices(A, I)...)
# Whether the indices select one entry of an array of arrays, which `.=` then fills.
_julia_one_entry(A, I::Tuple) = false
_julia_one_entry(::AbstractArray{<:AbstractArray,N}, ::NTuple{N,Integer}) where {N} = true
_deffun_julia_dotstore!!(A, src, I::Vararg{Any,N}) where {N} = (_deffun_julia_dotfill!(Base.dotview(A, I...), src); A)
_deffun_julia_dotstore!!(A::StaticArrays.SArray, src, I::Vararg{Any,N}) where {N} =
    _julia_static_update(M -> _deffun_julia_dotfill!(Base.dotview(M, I...), src), A)
function _deffun_julia_dotset_entry!!(A, src, I::Tuple)
    outer, inner = _julia_split_indices(A, I)
    if !(outer isa Tuple{Vararg{Integer}})
        places = CartesianIndices(A)[outer...]
        src isa Number || inner isa Tuple{Vararg{Integer}} && size(src) == size(places) || throw(ArgumentError(
            "`.=` of these sizes into several entries of an array of vectors is not supported; write each entry in a loop"))
        for (n, place) in enumerate(places)
            A = _deffun_julia_dotset_entry!!(A, src isa Number ? src : src[n], (Tuple(place)..., inner...))
        end
        return A
    end
    entry = A[outer...]
    _deffun_julia_store!!(A, inner === () ? _deffun_julia_dotassign!!(entry, src) :
        inner isa Tuple{Vararg{Integer}} && src isa Number ? _deffun_julia_setindex!!(entry, src, inner...) :
        _deffun_julia_dotsetindex!!(entry, src, inner...), outer...)
end
_julia_second(_, x) = _deffun_julia_owned_copy(x)
_julia_second(entry::AbstractArray, x::Number) = _deffun_julia_filled(entry, x)
# A new entry: another name may hold the old one.
_deffun_julia_filled(entry, x) = _deffun_julia_dotassign!!(_deffun_julia_owned_copy(entry), x)
# A row of a static vector is written through its entries (linear indices), and
# stays a row.
const _JuliaStaticRow = LinearAlgebra.AdjOrTrans{<:Any,<:StaticArrays.SArray}
_deffun_julia_store!!(A::_JuliaStaticRow, v, i) =
    _julia_rewrap(A, _deffun_julia_store!!(parent(A), v, i))
_deffun_julia_dotassign!!(A::_JuliaStaticRow, src) =
    _julia_rewrap(A, _deffun_julia_dotassign!!(parent(A), _julia_row_entries(src)))
_deffun_julia_dotstore!!(A::_JuliaStaticRow, src, i) =
    _julia_rewrap(A, _deffun_julia_dotstore!!(parent(A), _julia_row_entries(src), i))
function _julia_static_update(write!, A::StaticArrays.SArray)
    M = StaticArrays.MArray(A)
    write!(M)
    StaticArrays.similar_type(A)(M)
end
# A local that a closure in the body also reads is written in place, because
# rebinding it would box it: it holds a mutable copy of a static value.
_deffun_julia_mutable(x::StaticArrays.SArray{S,T}) where {S,T} = isbitstype(T) ? StaticArrays.MArray(x) : Array(x)
# `a[1:2]` of static vectors: the entries get written too, and a static array cannot store such ones.
_deffun_julia_mutable(x::StaticArrays.SArray{<:Tuple,<:_JuliaCompound}) = map(_deffun_julia_mutable, Array(x))
_deffun_julia_mutable(x::_JuliaStaticRow) = _julia_rewrap(x, _deffun_julia_mutable(parent(x)))
_deffun_julia_mutable(x) = x
_deffun_julia_mutable(x::Union{Tuple,NamedTuple}) = map(_deffun_julia_mutable, x)
_deffun_julia_mutable(x::AbstractArray{T}) where {T<:_JuliaCompound} = _julia_holds_static(T) ? map(_deffun_julia_mutable, x) : x
_julia_holds_static(::Type) = false
_julia_holds_static(::Type{<:Union{StaticArrays.SArray,_JuliaStaticRow}}) = true
_julia_holds_static(::Type{<:AbstractArray{T}}) where {T<:_JuliaCompound} = _julia_holds_static(T)
_julia_holds_static(::Type{T}) where {T<:Union{Tuple,NamedTuple}} = any(_julia_holds_static, fieldtypes(T))
# `a[i] += v`: a slice of a matrix is held as a row or as a plain vector, depending
# on its indices, so the old numbers take the form of the new ones.
_deffun_julia_orient(old, new) = old
_deffun_julia_orient(old::AbstractVector, new::LinearAlgebra.AdjOrTransAbsVec) = transpose(old)
_deffun_julia_orient(old::LinearAlgebra.AdjOrTransAbsVec, new::AbstractVector) = parent(old)
# Such a write changes the array itself: one that made a new array would be lost.
_deffun_julia_in_place(A, written) = A === written ? A : throw(ArgumentError(
    "a local that a closure reads holds a `$(typeof(A))`, which cannot be written in place"))
# A local rebound inside an `if` branch or a loop body, below the binding it
# replaces (`_deffun_julia_mark_rebinds`): a value of the other kind (static or
# dense) takes the kind of the one it replaces, so the paths that join
# afterwards have one type, as Stan's declared local has one type. A dense value
# converted to a static one must have its size, as Stan checks the size of an
# assignment to a local that is not empty. A value of the same kind, and any
# value replacing an empty static one, is kept as it is.
_deffun_julia_rebind(old, new, name, fname) = new
_deffun_julia_rebind(::StaticArrays.SArray{<:Any,<:Any,N}, new::StaticArrays.SArray{<:Any,<:Any,N}, name, fname) where {N} = new
function _deffun_julia_rebind(old::StaticArrays.SArray{S,<:Any,N,L}, new::AbstractArray{<:Any,N}, name, fname) where {S,N,L}
    L == 0 && return new
    Base.size(new) == Base.size(old) || _deffun_julia_rebind_mismatch(old, new, name, fname)
    StaticArrays.similar_type(old, eltype(new))(new)
end
_deffun_julia_rebind(::Array{<:Any,N}, new::Union{StaticArrays.SArray{<:Any,<:Any,N},StaticArrays.MArray{<:Any,<:Any,N}}, name, fname) where {N} = Array(new)
# A static array that is written in place.
_deffun_julia_rebind(old::StaticArrays.MArray{<:Any,<:Any,N}, new::StaticArrays.StaticArray{<:Any,<:Any,N}, name, fname) where {N} = new
function _deffun_julia_rebind(old::StaticArrays.MArray{S,<:Any,N,L}, new::AbstractArray{<:Any,N}, name, fname) where {S,N,L}
    L == 0 && return new
    Base.size(new) == Base.size(old) || _deffun_julia_rebind_mismatch(old, new, name, fname)
    StaticArrays.similar_type(old, eltype(new))(new)
end
# A row stays a row, of the kind of the row it replaces.
_deffun_julia_rebind(old::LinearAlgebra.AdjOrTransAbsVec, new::Union{AbstractVector,LinearAlgebra.AdjOrTransAbsVec}, name, fname) =
    _julia_rewrap(old, _deffun_julia_rebind(parent(old), _julia_row_entries(new), name, fname))
@noinline _deffun_julia_rebind_mismatch(old, new, name, fname) = throw(DimensionMismatch(
    "@deffun $fname: local `$name` holds a $(join(Base.size(old), '×')) value and is rebound to a " *
    "$(join(Base.size(new), '×')) value; a local keeps its size, as Stan's declared local does."
))
# Stan assigns by value; a Julia assignment names the same array again. A local
# bound to a value of which either side is written later therefore holds a copy
# where the value shares memory with a name it was computed from
# (`_deffun_julia_mark_owned`). A new array is kept as it is. The parts of a tuple
# or a record also share no memory with each other.
# The same for a value that only another function writes: `deciders` holds such functions, each with
# the place at which it gets the value (`_julia_writes`).
_deffun_julia_if_writes(own::F, deciders::Tuple, value, others::Vararg{Any,N}) where {F,N} =
    _julia_any_writes(deciders) ? own(value, others...) : value
_deffun_julia_own(value, others::Vararg{Any,N}) where {N} = value
_deffun_julia_own(value::AbstractArray, others::Vararg{Any,N}) where {N} =
    any(o -> _deffun_julia_can_share(value, o), others) ? _deffun_julia_owned_copy(value) : value
# To look through a long list for each vector that a loop stores would take longer than the copies.
_deffun_julia_can_share(a, b) = _deffun_julia_shares(a, b)
_deffun_julia_can_share(a::AbstractArray, b::Union{Tuple,NamedTuple}) = any(y -> _deffun_julia_can_share(a, y), values(b))
@generated _deffun_julia_can_share(a::AbstractArray, b::Function) =
    foldr((i, rest) -> :(_deffun_julia_can_share(a, getfield(b, $i)) || $rest), 1:fieldcount(b); init=false)
_deffun_julia_can_share(a::AbstractArray, b::AbstractArray) = _deffun_julia_shared_entries(b) && !isbits(a) &&
    (_deffun_julia_shared_entries(a) ? length(a) * length(b) > 64 * (64 + length(a)) : length(b) > 64 + length(a)) || _deffun_julia_shares(a, b)
_deffun_julia_shared_entries(a) = eltype(a) <: _JuliaCompound && !isbitstype(eltype(a))
_deffun_julia_own(value::Union{Tuple,NamedTuple}, others::Vararg{Any,N}) where {N} =
    _deffun_julia_own_parts(_deffun_julia_own, value, others...)
_deffun_julia_own_parts(own::F, value::Tuple, others::Vararg{Any,N}) where {F,N} =
    _deffun_julia_own_rest(own, (), value, others...)
_deffun_julia_own_parts(own::F, value::NamedTuple{names}, others::Vararg{Any,N}) where {F,names,N} =
    NamedTuple{names}(_deffun_julia_own_rest(own, (), values(value), others...))
_deffun_julia_own_rest(own::F, done, ::Tuple{}, others::Vararg{Any,N}) where {F,N} = done
_deffun_julia_own_rest(own::F, done, rest, others::Vararg{Any,N}) where {F,N} =
    _deffun_julia_own_rest(own, (done..., own(first(rest), done..., others...)), Base.tail(rest), others...)
# A `@usertype` value is a record too.
_deffun_julia_own(value::types.usertype, others::Vararg{Any,N}) where {N} =
    _deffun_julia_with_fields(value, _deffun_julia_own(_deffun_julia_fields(value), others...))
_deffun_julia_fields(value::T) where {T} = ntuple(i -> getfield(value, i), Val(fieldcount(T)))
_deffun_julia_with_fields(value::T, fields) where {T} = fields === _deffun_julia_fields(value) ? value : T(fields...)
# The same beside functions that the body was given, of which those count that write into an array that they
# hold, as `z -> begin w[1] = z; 0.0 end` does.
# No number or array of numbers does. That has methods of its own, as the translators of ReactiveKernels
# can't follow the general question.
const _JuliaNumbers = Union{Number,AbstractArray{<:Number}}
_deffun_julia_own_held(value, ::Vararg{_JuliaNumbers,N}) where {N} = value
_deffun_julia_own_entries_held(value, ::Vararg{_JuliaNumbers,N}) where {N} = value
_julia_outside_writers(::_JuliaNumbers, rest::Vararg{Any,N}) where {N} = _julia_outside_writers(rest...)
_deffun_julia_own_held(value, given::Vararg{Any,N}) where {N} = _deffun_julia_beside_writers(_deffun_julia_own, value, _julia_outside_writers(given...))
_deffun_julia_own_entries_held(value, given::Vararg{Any,N}) where {N} = _deffun_julia_beside_writers(_deffun_julia_own_entries, value, _julia_outside_writers(given...))
_deffun_julia_beside_writers(own::F, value, ::Tuple{}) where {F} = value
_deffun_julia_beside_writers(own::F, value, writers::Tuple) where {F} = own(value, writers...)
_julia_outside_writers() = ()
_julia_outside_writers(f, rest::Vararg{Any,N}) where {N} =
    _julia_writes(f, Val{_OUTSIDE}()) ? (f, _julia_outside_writers(rest...)...) : _julia_outside_writers(rest...)
# `fs.get` and `fs[1]` as what decides, or `nothing` where there is no such part.
_julia_part(from, i) = nothing
_julia_part(from, ::Val{name}) where {name} = hasfield(typeof(from), name) ? getfield(from, name) : nothing
_julia_part(from::Union{Tuple,NamedTuple,AbstractVector}, i::Integer) = 1 <= i <= length(from) ? from[i] : nothing
# `A[i] = value` stores a reference only in an array of arrays (or of records),
# or below a tuple; any other array copies the numbers.
_deffun_julia_own_entry(A, value, others::Vararg{Any,N}) where {N} = value
_deffun_julia_own_entry(A::Union{AbstractArray{<:_JuliaCompound},Tuple,NamedTuple}, value, others::Vararg{Any,N}) where {N} =
    _deffun_julia_own_entries(value, others...)
# An argument beside one that is `written`, whose value is from before the call (`own`), unless one of
# the functions `givers` gives back what stands there, or one of `writers` writes into it.
_deffun_julia_own_beside(own::F, value, written, givers::Tuple, writers::Tuple, others::Vararg{Any,N}) where {F,N} =
    (written === true || _julia_any_writes(written)) && !_julia_any_gives_back(givers) && !_julia_any_writes(writers) ?
        own(value, others...) : value
_deffun_julia_own_entry_if_writes(A, deciders::Tuple, value, others::Vararg{Any,N}) where {N} =
    _julia_any_writes(deciders) ? _deffun_julia_own_entry(A, value, others...) : value
# `x[i]` as the place itself, for a function that writes into it (`put(N[1], z)`), itself or through
# another one. A read of numbers makes a new array, such as the row of a matrix. An array of arrays
# gives the entry. Stan code sees what is written (forward.jl `_given_row`).
_deffun_julia_place(deciders::Tuple, kind, x, I::Vararg{Any,N}) where {N} =
    _julia_any_writes(deciders) ? _deffun_julia_place(kind, x, I...) : _julia_index(kind, x, I...)
_deffun_julia_place(kind::Val, x, I::Vararg{Any,N}) where {N} = _julia_placed(_julia_index(kind, x, I...), x, I...)
_julia_placed(read, x, I::Vararg{Any,N}) where {N} = read
_julia_placed(read::AbstractArray, x::AbstractArray{<:Number,D}, I::Vararg{Integer,N}) where {D,N} =
    N >= D || isbits(x) ? read : _julia_place_as(read, view(x, I..., ntuple(_ -> Colon(), Val(D - N))...))
# What a function gave back, for one that writes into it. In Stan code that is the row of the
# matrix. An inner method has only read the row, so the write would be lost.
_julia_given_place(value, written, given, f, from::Vararg{Any,N}) where {N} = value
_julia_given_place(value::AbstractArray{<:Number}, written, given, f, from::Vararg{Any,N}) where {N} = begin
    # A row that one of the arguments holds as it is, as `r` in `(M, r) -> r`, isn't lost.
    (written === true || _julia_any_writes(written)) && (given === true || _julia_any_gives_back(given)) && any(m -> _julia_lost_row(value, m), from) &&
        !any(m -> _deffun_julia_shares(value, m), from) && throw(ArgumentError(string(
        f, " gives back a part of an array here, such as the row of a matrix, and the function that gets the part writes into it. ",
        "The Julia method has only a copy of the part, so the array would stay as it is. Hand on the part itself, as in `g(M[i], z)`.")))
    value
end
_julia_lost_row(row, from) = false
_julia_lost_row(row::AbstractArray{<:Number,D}, from::AbstractArray{<:Number,E}) where {D,E} =
    (row isa LinearAlgebra.AdjOrTransAbsVec ? 1 : D) < E && !(from isa LinearAlgebra.AdjOrTransAbsVec)
# A closure, as `i -> M[i]`, reads the row from a matrix that it holds.
_julia_lost_row(row, from::Union{Function,Core.Box,Tuple,NamedTuple}) = _deffun_julia_any_held(m -> _julia_lost_row(row, m), from, Any[])
_julia_place_as(read, place) = place
_julia_place_as(read::LinearAlgebra.AdjOrTransAbsVec, place::AbstractVector) = _julia_rewrap(read, place)
# A local whose entries are written in place: `rep_array(x, n)` holds `x` n times,
# also as a part of a tuple, or as the value of `A[1:n]`.
_deffun_julia_own_entries(value, others::Vararg{Any,N}) where {N} = _deffun_julia_own(value, others...)
_deffun_julia_own_entries(value::AbstractArray{<:_JuliaCompound}, others::Vararg{Any,N}) where {N} =
    _deffun_julia_entries_apart(value) && !any(o -> _deffun_julia_shares(value, o), others) ? value : _deffun_julia_owned_copy(value)
# Whether no two entries of an array of arrays share memory.
_deffun_julia_entries_apart(value) = false
_deffun_julia_entries_apart(value::Array{<:Array{<:Number}}) = allunique(map(pointer, value))
_deffun_julia_entries_apart(::Array{T}) where {T<:StaticArrays.SArray} = isbitstype(T)
_deffun_julia_own_entries(value::Union{Tuple,NamedTuple}, others::Vararg{Any,N}) where {N} =
    _deffun_julia_own_parts(_deffun_julia_own_entries, value, others...)
# `a[i]` as what a loop goes through: the entry of an array of arrays, or of a tuple, is its own.
_deffun_julia_own_source(value, others::Vararg{Any,N}) where {N} =
    any(o -> _deffun_julia_holds(o, value), others) ? value : _deffun_julia_own_entries(value, others...)
# The same beside `others`, for the entry of `owner`.
_deffun_julia_own_source_beside(value, owner, others::Vararg{Any,N}) where {N} =
    _deffun_julia_holds(owner, value) ? value : _deffun_julia_own_entries(value, others...)
_deffun_julia_own_source_beside_held(value, owner, ::Vararg{_JuliaNumbers,N}) where {N} = value
_deffun_julia_own_source_beside_held(value, owner, given::Vararg{Any,N}) where {N} =
    _deffun_julia_holds(owner, value) ? value : _deffun_julia_own_entries_held(value, given...)
_deffun_julia_holds(array, value) = false
# `value` is read from `array` with an index, so the type tells an entry from a part `array[1:2]`.
_deffun_julia_holds(array::AbstractArray{T}, value::AbstractArray) where {T<:AbstractArray} =
    isconcretetype(T) ? value isa T || _deffun_julia_holds_type(T, value) : any(entry -> entry === value || _deffun_julia_holds(entry, value), array)
_deffun_julia_holds_type(::Type, value) = false
_deffun_julia_holds_type(::Type{<:AbstractArray{T}}, value) where {T<:AbstractArray} = value isa T || _deffun_julia_holds_type(T, value)
_deffun_julia_holds(parts::Union{Tuple,NamedTuple}, value) = any(part -> part === value || _deffun_julia_holds(part, value), parts)
_deffun_julia_holds(f::Union{Function,Core.Box}, value) = _deffun_julia_any_held(part -> part === value || _deffun_julia_holds(part, value), f, Any[])
# What a struct or a dictionary holds is not looked at: an array computed from one is
# taken to share its memory.
_deffun_julia_shares(a, b) =
    a isa Union{Tuple,NamedTuple} ? any(x -> _deffun_julia_shares(x, b), values(a)) :
    a isa AbstractArray && !isbits(a) && _deffun_julia_opaque(typeof(b))
_deffun_julia_opaque(::Type{T}) where {T} =
    !isbitstype(T) && !(T <: Union{Number,AbstractString,Symbol,Module,Type,Function})
_deffun_julia_shares(a, b::Union{Tuple,NamedTuple}) = any(y -> _deffun_julia_shares(a, y), values(b))
_deffun_julia_shares(a::Union{Tuple,NamedTuple}, b::AbstractArray) = any(x -> _deffun_julia_shares(x, b), values(a))
_deffun_julia_shares(a::AbstractArray, b::AbstractArray) =
    isbits(a) || isbits(b) ? false :
    _deffun_julia_shared_entries(a) ? any(x -> _deffun_julia_shares(x, b), a) || Base.mightalias(a, b) :
    _deffun_julia_shared_entries(b) ? any(y -> _deffun_julia_shares(a, y), b) :
    eltype(b) <: Function ? _deffun_julia_any_held(c -> _deffun_julia_shares(a, c), b, Any[]) :
    Base.mightalias(a, b) || _deffun_julia_opaque(eltype(b))
# A closure shares the arrays that it holds.
@generated _deffun_julia_shares(a, b::Function) =
    foldr((i, rest) -> :(_deffun_julia_shares(a, getfield(b, $i)) || $rest), 1:fieldcount(b); init=false)
_deffun_julia_shares(a, b::Core.Box) = _deffun_julia_any_held(c -> _deffun_julia_shares(a, c), b, Any[])
# Whether `test` is true for something that `b` holds. The box of a closure that calls itself holds
# that closure, which holds the box.
_deffun_julia_any_held(@nospecialize(test), @nospecialize(b), seen::Vector{Any}) = begin
    b isa Union{Core.Box,Function,Tuple,NamedTuple,AbstractArray{<:Function}} || return test(b)::Bool
    any(s -> s === b, seen) && return false
    push!(seen, b)
    b isa Core.Box ? isdefined(b, :contents) && _deffun_julia_any_held(test, b.contents, seen) :
        b isa AbstractArray ? any(f -> _deffun_julia_any_held(test, f, seen), b) :
        any(i -> _deffun_julia_any_held(test, getfield(b, i), seen), 1:fieldcount(typeof(b)))
end
_deffun_julia_owned_copy(x) = x
_deffun_julia_owned_copy(x::AbstractArray) = _julia_over_sized(x) ? copy(x) : Base.unaliascopy(x)
# `to_vector(M)` of a static matrix is a `SizedArray`, whose copy has another type. `Base.unaliascopy` refuses that.
_julia_over_sized(x) = false
_julia_over_sized(x::StaticArrays.SizedArray) = true
_julia_over_sized(x::Union{SubArray,Base.ReshapedArray,PermutedDimsArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose}) =
    _julia_over_sized(parent(x))
_deffun_julia_owned_copy(x::Union{Tuple,NamedTuple}) = map(_deffun_julia_owned_copy, x)
_deffun_julia_owned_copy(x::AbstractArray{<:_JuliaCompound}) = map(_deffun_julia_owned_copy, x)
_deffun_julia_owned_copy(x::types.usertype) = _deffun_julia_with_fields(x, _deffun_julia_owned_copy(_deffun_julia_fields(x)))
# A vector literal of numbers is a static vector.
_deffun_julia_vect(xs::Vararg{Number,N}) where {N} =
    N <= _JULIA_STATIC_LENGTH ? StaticArrays.SVector{N}(xs...) : Base.vect(xs...)
_deffun_julia_vect(xs::Vararg{Any,N}) where {N} = Base.vect(xs...)

# Method-backed metadata survives precompilation of downstream packages. Keep
# the original Method identity so ordinary Julia replacements cannot inherit
# stale generated source.
_deffun_julia_source(::Type) = nothing
function _register_deffun_julia_source!(f, argument_types, names, body, mod, assumptions=())
    method = which(f, argument_types)
    source = (method, names, body, mod, assumptions)
    source_function = GlobalRef(@__MODULE__, :_deffun_julia_source)
    slic_eval(mod, :($source_function(::Type{$(method.sig)}) = $(QuoteNode(source))))
    nothing
end

# Record the same source for Julia compatibility helpers invoked by generated
# bodies. This macro accepts ordinary positional Julia methods only.
macro _julia_source(definition)
    call, body = definition.args
    names = Tuple(a isa Symbol ? a : a.args[1] for a in call.args[2:end])
    types = Any[a isa Symbol ? Any : a.args[2] for a in call.args[2:end]]
    f = call.args[1]
    registration = :($_register_deffun_julia_source!(
        $f, Tuple{$(types...)}, $(QuoteNode(names)), $(QuoteNode(body)), $(QuoteNode(__module__))))
    esc(_slic_definition_expr(__module__, Expr(:block, definition, registration)))
end

# The recorded source of such a loop (`_LOOP_MIXED`) has no memory that it could go on through.
@_julia_source _julia_source_mixed(x) = throw(ArgumentError(_LOOP_MIXED))

@_julia_source _julia_fmin(x::Number, y::Number) = isnan(x) ? y : isnan(y) ? x : min(x, y)
@_julia_source _julia_fmax(x::Number, y::Number) = isnan(x) ? y : isnan(y) ? x : max(x, y)

@_julia_source _deffun_julia_check_dim(x, i::Integer, expected, fname, argname) = begin
    actual = size(x, i)
    actual == expected || throw(DimensionMismatch(
        string(fname, ": dim mismatch — `", argname, "` dim ", i,
               " (= ", actual, ") does not match expected ", expected)
    ))
    nothing
end
# Rich variant for a SIZE-INFERRED shared dimension: names the argument the
# dim was inferred from and lists every site that must share it with its
# actual runtime size. `sites` is a tuple of `(argname, dimindex, size)`
# triples the caller precomputes at the check point (all site args in scope).
@_julia_source _deffun_julia_check_dim(x, i::Integer, expected, fname, argname, dimname, origin_argname, origin_i, sites) = begin
    actual = size(x, i)
    if actual != expected
        sizes_clause = join(
            (string("`", s[1], "` dim ", s[2], " (= ", s[3], ")") for s in sites),
            ", ",
        )
        throw(DimensionMismatch(
            string(fname, ": dim mismatch — `", argname, "` dim ", i,
                   " (= ", actual, ") does not match `", dimname, "` (= ", expected,
                   "), inferred from `", origin_argname, "` dim ", origin_i,
                   ". `", dimname, "` sizes: ", sizes_clause, ".")
        ))
    end
    nothing
end

_deffun_julia_validate(x, ::Val{:int}, dims::Tuple, name) = begin
    isempty(dims) ? (x isa Integer || throw(ArgumentError("$name must be an integer"))) :
        (x isa AbstractArray{<:Integer} || throw(ArgumentError("$name must be an integer array")))
    _deffun_julia_validate_dims(x, dims, name)
end
_deffun_julia_validate(x, ::Val{:real}, dims::Tuple, name) = begin
    isempty(dims) ? (x isa Real || throw(ArgumentError("$name must be real-valued"))) :
        (x isa AbstractArray{<:Real} || throw(ArgumentError("$name must be a real-valued array")))
    _deffun_julia_validate_dims(x, dims, name)
end
_deffun_julia_validate(x, ::Val{:vectors}, dims::Tuple, name) = begin
    x isa AbstractArray{<:Union{AbstractVector{<:Real},LinearAlgebra.AdjOrTransAbsVec{<:Real}}} ||
        throw(ArgumentError("$name must be an array of real-valued vectors"))
    _deffun_julia_validate_dims(x, Base.front(dims), name)
    foreach(entry -> _deffun_julia_validate_dims(_julia_row_entries(entry), (last(dims),), name), x)
    x
end
_deffun_julia_validate(x, ::Val{:rows}, dims::Tuple, name) =
    map(_julia_row, _deffun_julia_validate(x, Val(:vectors), dims, name))
_deffun_julia_validate(x, ::Val{:anything}, dims::Tuple, name) =
    _deffun_julia_validate_dims(x, dims, name)
_deffun_julia_validate_dims(x, dims::Tuple, name) = begin
    isempty(dims) && return x
    size(x) == dims || throw(DimensionMismatch(
        string(name, " has size ", size(x), ", expected ", dims)
    ))
    x
end

@nospecialize
# One SLIC overload may map to one Julia dispatch signature.
# Re-evaluating the same definition is allowed; a
# distinct SLIC signature collapsing onto the same Julia signature errors.
# Each definition says its own as a method, which is saved with a precompiled package. A list
# in memory was not, so a new definition of such a function kept the old Julia method (todo
# 1d1mmdb).
_julia_slic_signature(f, julia_key) = nothing
# A key holds an argument type as text (`"typeof(sin)"`), which a type parameter can't be.
_julia_signature_key(key) = Val(_julia_key_symbols(key))
_julia_key_symbols(x) = x
_julia_key_symbols(x::AbstractString) = Symbol(x)
_julia_key_symbols(x::Tuple) = map(_julia_key_symbols, x)
# Whether a definition in `mod` defines the Julia method of the signature `sig`. A function that
# only has methods written in plain Julia keeps those, and another package keeps its method
# with the same signature: Julia doesn't let a package replace it while it is precompiled.
_defines_julia_method(f, julia_key, slic_key, sig, mod) = begin
    key = _julia_signature_key(julia_key)
    known = Base.invokelatest(_julia_slic_signature, f, key)
    others(m) = Base.moduleroot(m) !== Base.moduleroot(mod)
    if known === nothing
        found = methods(f)
        isempty(found) && return true
        return Base.invokelatest(_julia_declares, f) && !any(m -> others(m.module) && m.sig == sig, found)
    elseif known != slic_key
        others(which(_julia_slic_signature, Tuple{typeof(f),typeof(key)}).module) && return false
        error(
            "@deffun Julia emission collision for `$(nameof(f))`: SLIC signatures ",
            "$known and $slic_key both map to $julia_key. ",
            "Remove `@juliacompat` from one definition or make its Julia dispatch distinguishable."
        )
    end
    true
end

begin
    xiscall(x, f) = Meta.isexpr(x, :call) && x.args[1] == f
    xassign(args...) = Expr(:(=), args...)
    xtuple(args...) = Expr(:tuple, args...)
    xref(args...) = Expr(:ref, args...)
    xtyped(args...) = Expr(:(::), args...)
    xpair(args...) = Expr(:call, :(=>), args...)
    xvect(args...) = Expr(:vect, args...)
    xstring(args...) = Expr(:string, args...)
    ensure_xassign(x, default=missing) = Meta.isexpr(x, :(=)) ? x : xassign(x, default)
    ensure_xtuple(x) = Meta.isexpr(x, :tuple) ? x : xtuple(x)
    ensure_xref(x) = Meta.isexpr(x, :ref) ? x : xref(x)
    ensure_xtyped(x, default_symbol=missing; default=:anything) = if Meta.isexpr(x, :(::))
        if length(x.args) == 2
            x.args[1] == Symbol("_") ? xtyped(default_symbol, x.args[2]) : x
        else
            xtyped(default_symbol, x.args[1])
        end
    else
        xtyped(x, default)
    end
    _is_symbol(::Symbol) = true
    _is_symbol(_) = false
    _is_expr(::Expr) = true
    _is_expr(_) = false
    _is_anything_type(::Type{<:types.anything}) = true
    _is_anything_type(_) = false
    ensure_xpair(x, default) = xiscall(x, :(=>)) ? x : xpair(x, default)
    ensure_xvect(x) = Meta.isexpr(x, :vect) ? x : xvect(x)
    ensure_xreturn(x::Expr) = if x.head in (:block, :macrocall)
        Expr(x.head, x.args[1:end-1]..., ensure_xreturn(x.args[end]))
    elseif x.head in (:if, :elseif)
        # A ternary `a ? b : c` also parses to `Expr(:if, …)` but with
        # VALUE branches (a statement-`if` always wraps its then-branch in a
        # `:block`). Distributing `return` INTO a ternary's value branches
        # would desugar the expression into a statement and, worse, feed a
        # `:return`-wrapped branch into `canonical`'s ternary detector. So
        # return-wrap the ternary WHOLE (→ `return (a ? b : c);`); only
        # distribute for a real statement-`if`/`elseif`. Same discriminator
        # as `canonical(::Expr)`'s ternary branch (tracing.jl).
        if x.head === :if && length(x.args) == 3 &&
                !Meta.isexpr(x.args[2], :block) && !Meta.isexpr(x.args[3], :block)
            Expr(:return, x)
        else
            Expr(x.head, x.args[1], ensure_xreturn.(x.args[2:end])...)
        end
    elseif x.head == :return
        x
    else
        Expr(:return, x)
    end
    ensure_xreturn(x) = Expr(:return, x)

    # Strip type/decl/kw wrapping to recover the bare argument *name* —
    # used wherever we need a call-position arg (typed forms are syntax
    # errors at call position).
    _name_of(a::Symbol) = a
    _name_of(a::Expr) = if a.head === :(::)
        _name_of(a.args[1])
    elseif a.head === :kw
        _name_of(a.args[1])
    else
        a
    end

    # Resolve a type name from a `@deffun`-style signature. Builtin Stan
    # types live in `types` and are spliced as Type *values* (so the
    # generated code doesn't need any user-side import). `@usertype`-
    # declared names aren't in `types`; leave them as the bare Symbol so
    # the surrounding `esc()` resolves them in the user's module via
    # standard Julia scope rules — no registry, no name-leak into `types`.
    gettype(ct::Symbol) = isdefined(types, ct) ? getproperty(types, ct) : ct
    gettype(ct::Expr) = begin
        return :($types.func{$ct})
    end

    # The value type a `T[dims...]` formal binds — the dispatch key shared by
    # `@defsig`, `@deffun` and `@slic f(...)`. A `matrix[..., m, n]` formal also
    # binds a natively-constrained square matrix (`cholesky_factor_corr`,
    # `cholesky_factor_cov`, `cov_matrix`, `corr_matrix`): Stan passes it as a
    # plain `matrix`, but it carries ONE declared size (`r_ndim(square_matrix)
    # == 1`), so it has one dim fewer than the formal. A row- or
    # column-stochastic matrix keeps both sizes, so it binds with the formal's
    # dim count, an array of them as an array of matrices. The plain branch is
    # EXACTLY `types.matrix`: an ARRAY of constrained matrices has the formal's
    # dim count but is not a matrix, so it must not match. `xformal_size` reads
    # the bound value's sizes back in the formal's shape.
    xformal_type(ct, ndims) = if ct === types.matrix && ndims >= 2
        :(Union{$StanExpr2{$ct, $ndims}, $StanExpr2{<:$types.square_matrix, $(ndims - 1)},
            $StanExpr2{<:$types.stochastic_matrix, $ndims}})
    else
        :($StanExpr2{<:$ct, $ndims})
    end
    xformal_size(formal::Expr, arg) =
        gettype(formal.args[1]) === types.matrix && length(formal.args) >= 3 ?
            :($index_shape($arg)) : :($stan_size($arg))
    xsig_valtype(x::Expr) = begin
        @assert x.head == :ref "xsig_valtype expects a `T` or `T[dims...]` `:ref` expression, got `$x` (head `$(x.head)`)."
        ct, size... = x.args
        ct = gettype(ct)
        ndims = length(size)
        if ct == types.anything && ndims == 0
            :($StanExpr2{<:$ct})
        else
            xformal_type(ct, ndims)
        end
    end
    xsig_type(x::Expr) = :(<:$(xsig_valtype(x)))
    # Type-token positional args: bare `T` or `T[dims...]` where `T` is a Stan
    # type. Dispatched via `<:StanExpr2{<:types.tokenof{<:T_t}, S}`.
    _is_type_token_sym(x) = _is_symbol(x) && isdefined(types, x) && _is_anything_type(getproperty(types, x))
    _is_type_token(x) = _is_type_token_sym(x) ||
        (Meta.isexpr(x, :ref) && _is_type_token_sym(_lhs_root(x, (:ref,))))
    _type_token_ref(x::Symbol) = xref(x)
    _type_token_ref(x::Expr) = x
    xsig_type_token(x::Expr) = begin
        @assert x.head == :ref "xsig_type_token expects a `T[dims...]` `:ref` expression, got `$x` (head `$(x.head)`)."
        _check_type_brackets(x)
        ct, size... = x.args
        ct = gettype(ct)
        :(<:$StanExpr2{<:$types.tokenof{<:$ct},$(length(size))})
    end
    # A bare size symbol IS its bound value: with `local_of`, the private local
    # the hygienic deconstruction bound it to (`_hygienic_local!`). A name the
    # deconstruction did not bind (a module constant) is read as written.
    xsig_expr(x::Expr; local_of=Dict{Symbol,Symbol}()) = begin
        @assert x.head == :ref "xsig_expr expects a `T[dims...]` `:ref` expression, got `$x` (head `$(x.head)`)."
        ct, size... = x.args
        ct = gettype(ct)
        bound(arg) = arg isa Symbol ? get(local_of, arg, arg) : arg
        size = xtuple([:($forward!($(bound(arg)); info)) for arg in canonical.(size)]...)
        :($StanType($ct, $size))
    end

    defsig(x::LineNumberNode; kwargs...) = x
    defsig(x::Expr; source=LineNumberNode(0, :none)) = if x.head == :block
        Expr(:block, defsig.(x.args; source)...)
    else
        @assert xiscall(x, :(=>)) "@defsig expects `ftype => begin ... end`, got `$x`."
        _, ftype, rhs = x.args
        @assert Meta.isexpr(rhs, :block) "@defsig RHS must be a `begin ... end` block of `args => rv` signatures, got `$rhs`."
        Expr(:block, map(sig->defsig(ftype, sig; source), rhs.args)...)
    end
    defsig(ftype, x::LineNumberNode; kwargs...) = x
    defsig(ftype, sig::Expr; source=LineNumberNode(0, :none)) = begin
        @assert xiscall(sig, :(=>)) "@defsig each line of the block must be `(args...) => rv`, got `$sig` for ftype `$ftype`."
        _, lhs, rv = sig.args
        lhs = ensure_xref.(ensure_xtuple(lhs).args)
        rv = ensure_xref(rv)
        arg_types = lhs
        lhs_type = xsig_type.(lhs)
        dim_names = OrderedSet()
        for arg_type in arg_types
            for dim_name in arg_type.args[2:end]
                _is_symbol(dim_name) || continue
                push!(dim_names, dim_name)
            end
        end

        # Head-first rows, one per head the `ftype` bound covers (see
        # "Head-first dispatch tables" above).
        hvar = gensym(:head)
        xexpr = :(x::$CanonicalExpr{<:$ftype,<:Tuple{$(lhs_type...)}})
        # Dimension names bind hygienically, as in `@deffun` (`_hygienic_local!`):
        # a dimension named `x` or `context` must not rebind the method's own.
        local_of = Dict{Symbol,Symbol}()
        info_nt = _hygienic_namedtuple(local_of, dim_names)
        push!(info_nt.args[1].args, Expr(:kw, :__trace_context__, :($_context_or_new(context))))
        xbody = Expr(:block, source, [
            xassign(xtuple(_hygienic_local!.(Ref(local_of), ensure_xlhs.(lhsi.args[2:end]))...),
                xformal_size(lhsi, :(x.args[$i])))
            for (i, lhsi) in enumerate(lhs)
        ]..., :(info = $info_nt), xsig_expr(rv; local_of))
        quote
            for $hvar in $stan._head_types($ftype)
                $stan.tracetype_by_head(::$hvar, $xexpr) = $stan._tracetype(x, nothing)
                $stan._tracetype_by_head(::$hvar, $xexpr, context) = $xbody
            end
        end
    end
    funbody(x::Expr) = begin
        @assert x.head == :block "funbody expects a `begin ... end` block, got `$x` (head `$(x.head)`)."
        funbody(x.args)
    end
    funbody(x::AbstractVector) = join(map(funbody, x), "\n")
    funbody(x::LineNumberNode) = ""
    funbody(x::String) = strip(x)
    make_stan_type(x::Symbol) = make_stan_type(xref(x))
    make_stan_type(x::Expr) = begin
        @assert x.head == :ref "make_stan_type expects a `T[dims...]` `:ref` expression, got `$x` (head `$(x.head)`)."
        ct, size... = x.args
        ct = getproperty(types, ct)
        StanType(ct, StanExpr.((size..., ), Ref(StanType(types.int))))
    end
    # A return annotation whose base type is COMPUTED (`typeof(...)` /
    # `return_type_of(...)`, optionally `[dims]`-sized) cannot be built at
    # macro-expansion time (the args aren't bound yet). Route it to the same
    # infer-from-body path as `::anything` — the body's trailing (declared)
    # expression already carries the resolved container type.
    _is_computed_ret_type(rv) = false
    _is_computed_ret_type(rv::Expr) =
        rv.head == :call || (rv.head == :ref && !(rv.args[1] isa Symbol))
    sigtype(x::Symbol) = sigtype(xref(x))
    sigtype(x::Expr) = begin
        @assert x.head == :ref "sigtype expects a `T[dims...]` `:ref` expression, got `$x` (head `$(x.head)`)."
        ct, size... = x.args
        ct = getproperty(types, ct)
        l = length(size) - r_ndim(ct)
        io = IOBuffer()
        l > 0 && print(io, "array[", join(fill("", l), ", "), "] ")
        print(io, _stan_type_name(sigtype(ct)))
        String(take!(io))
    end
    sigtype(x::Type) = x
    # Stan function signatures take UNCONSTRAINED types only ("Functions do not
    # enforce type constraints. Use "matrix" instead."), so every natively-
    # constrained square matrix — not just `cholesky_factor_corr` — signs as
    # `matrix`. Otherwise a `cov_matrix` argument emitted `cov_matrix args3` in a
    # generated companion (`multi_normal_lpdfs`, `multi_normal_vector_rng`, …).
    sigtype(x::Type{<:types.square_matrix}) = types.matrix
    sigtype(x::Type{<:types.stochastic_matrix}) = types.matrix
    sigtype(x::Type{<:types.vector}) = types.vector
    # `bool` is Stan-identical to `int` (it emits as `array[] int`), so its
    # signature type — which drives Stan-function NAMING and DEDUP — must be
    # `int`. Otherwise a generated helper reached with a `bool[]` arg and the same
    # helper reached with an `int[]` arg (e.g. `broadcasted_getindex` inside
    # `jbroadcasted`) would key as two distinct functions yet render to one
    # identical Stan signature → "already declared". `center_type` stays `bool`
    # for the `getindex` mask dispatch; only the Stan-facing signature collapses.
    sigtype(x::Type{<:types.bool}) = types.int
    sigtype(x::Type{types.circular}) = types.real
    sigtype(x::StanExpr) = sigtype(x.type)
    sigtype(x::StanType) = begin 
        ct = center_type(x)
        ct == types.anything && @error("Stan compilation will fail: `sigtype($x)` == anything")
        # @assert ct != types.anything
        l = stan_ndim(x) - r_ndim(ct)
        io = IOBuffer()
        l > 0 && print(io, "array[", join(fill("", l), ", "), "] ")
        print(io, _stan_type_name(sigtype(ct)))
        String(take!(io))
    end
    # Stan has no one-component tuple. A `Tuple`, `NamedTuple` or `@usertype` with
    # one component keeps its identity in tracing and dispatch, but Stan sees the
    # component itself: its declaration, its data and every read of it.
    # Keep sig_expr nominal too: func_name distinguishes usertype helpers.
    # Combine array dimensions before rendering (Stan cannot nest array prefixes).
    _singleton_tuple(x::StanType) = false
    _singleton_tuple(x::StanType{<:types.tup}) = length(x.info.arg_types) == 1
    _tuple_storage_type(x::StanType) = begin
        _singleton_tuple(x) || return x
        field = _tuple_storage_type(only(x.info.arg_types))
        StanType(center_type(field), (stan_size(x)..., stan_size(field)...), info(field))
    end
    # The Stan text that reads component `i` of the tuple `name` of type `x`.
    _tuple_component_access(name, x::StanType, i) =
        _singleton_tuple(x) ? Symbol(name) : Symbol(name, ".", i)
    sigtype(x::StanType{<:types.tup}) = begin
        storage = _tuple_storage_type(x)
        storage === x || return sigtype(storage)
        io = IOBuffer()
        stan_ndim(x) > 0 && print(io, "array[", join(fill("", stan_ndim(x)), ", "), "] ")
        print(io, "tuple(", join(map(sigtype, x.info.arg_types), ", "), ")")
        String(take!(io))
    end
    always_inline(x) = false
    always_inline(::StanExpr2{<:types.func}) = true
    always_inline(::StanExpr2{<:types.closure}) = true
    # 0-dim type tokens carry no runtime value — they only contribute a name
    # mangle component to the Stan function name. Sized tokens (`real[n]`)
    # _do_ render, as a Stan `tuple(int, ...)` literal at the call site.
    always_inline(::StanExpr2{<:types.tokenof,0}) = true
    expr_replace(x; kwargs...) = get(kwargs, x, x)
    expr_replace(x::Expr; kwargs...) = Expr(x.head, expr_replace.(x.args; kwargs...)...)

    ensure_xlhs(arg::Symbol; hidden=()) = arg in hidden ? Symbol("_") : arg
    ensure_xlhs(::Expr; kwargs...) = Symbol("_")
    # An integer-literal dimension (`vector[4]`) is a compile-time constant with
    # no size NAME to bind, so it destructures to `_` exactly like an `Expr` dim.
    # The emitted UDF then lowers identically to the symbolic `vector[n]` form
    # (modulo the function name). Shared by the `@deffun`/`@defsig` arg-shape
    # deconstruction (`make_deconstruct`) and the `@lhs` base path.
    ensure_xlhs(::Integer; kwargs...) = Symbol("_")

    # An argument has one name. Julia also takes `(a, b)`, for a tuple that it takes apart.
    _check_argument_name(f) = a -> begin
        Meta.isexpr(a, :parameters) && return foreach(_check_argument_name(f), a.args)
        named = Meta.isexpr(a, :kw) ? a.args[1] : a
        named = Meta.isexpr(named, :(::), 2) ? named.args[1] : named
        Meta.isexpr(named, :tuple) || return nothing
        entry(p) = p isa Expr && p.head in (:(::), :kw) ? entry(p.args[1]) : p
        read(i, p) = Meta.isexpr(p, :parameters) ? ["$(entry(q)) = t.$(entry(q))" for q in p.args] :
            Meta.isexpr(p, :...) ? ["$(entry(only(p.args))) = t[$i:end]"] : ["$(entry(p)) = t[$i]"]
        reads = join(reduce(vcat, (read(i, p) for (i, p) in enumerate(named.args)); init=String[]), "; ")
        error("@deffun `$f`: the argument `$named` takes a tuple apart, which an argument list cannot do. ",
            "Give the argument a name, for example `t`, and read its entries in the body: `$reads`.")
    end
    # Hygienic binding of author-chosen names (arguments, signature
    # dimensions) in the tracing methods `@deffun` and `@defsig` emit. Those
    # methods are evaluated in the author's module and keep their own locals
    # (`x`, `info`, `context`), so an author name must never become a Julia
    # local there: it would shadow them, or a Base function the method calls
    # (snag `deffun-argument-03fb3f25`). `local_of` maps each author name to
    # ONE gensym, created on first use, so every binding of a name (a
    # dimension two arguments share) still writes the same local. The
    # `_` placeholder stays `_`.
    _hygienic_local!(local_of, name::Symbol) =
        name === :_ ? name : get!(() -> gensym(name), local_of, name)
    # `(; a = <local of a>, n = <local of n>)`: `info` keeps the author names.
    _hygienic_namedtuple(local_of, names...) = Expr(:tuple, Expr(:parameters,
        (Expr(:kw, n, _hygienic_local!(local_of, n)) for ns in names for n in ns)...))
    # The hygienic counterpart of `(; a, n) = src`.
    _hygienic_rebind(local_of, src, names...) = Expr(:block,
        (:($(_hygienic_local!(local_of, n)) = $getproperty($src, $(QuoteNode(n))))
         for ns in names for n in ns)...)
    # A docstring is author code too: `"Applies `$op` to `a`"` reads the
    # argument `op`. It runs in a `let` of its own that binds exactly the
    # author names it mentions to their private locals, so it reads the same
    # traced values as before they became private, and cannot shadow anything
    # outside itself (snag `deffun-docstring-22b77696`).
    _hygienic_doc(local_of, doc, names...) = begin
        bound = unique(n for ns in names for n in ns
                       if n !== :_ && haskey(local_of, n) && n in _syntax_names(doc))
        isempty(bound) ? doc :
            Expr(:let, Expr(:block, (:($n = $(local_of[n])) for n in bound)...), doc)
    end

    hasvararg(args) = length(args) > 0 && Meta.isexpr(args[end], :(...))
    maybedoc(x::AbstractString) = length(strip(x)) == 0 ? "" : strip(replace("\n" * strip(x), "\n"=>"\n// ")) * "\n"
    # The collector `forward!(::AssignmentExpr)` (forward.jl) records
    # `name => traced-RHS` into while a return-type inference trace runs, so
    # body-local symbols can be resolved out of the inferred result size
    # below. Absent outside inference (plain `get` default); model infos
    # never carry it.
    _return_size_defs(::Union{StanModel,SubModel}) = nothing
    _return_size_defs(info) = get(info, :__return_size_defs__, nothing)
    # An anonymized-arg placeholder (`_arg<tok>_<i>`, functions.jl
    # `anon_canonical`) survives return-size resolution verbatim — a LATER
    # `deanon_size` substitutes it against the real call args (passes.jl).
    _is_return_size_placeholder(s::Symbol) = begin
        es = string(s)
        (length(es) > 5 && startswith(es, "_arg")) || return false
        body = es[5:end]
        us = findfirst(==('_'), body)
        us === nothing && return false
        tok, idx = body[1:us-1], body[us+1:end]
        !isempty(tok) && !isempty(idx) && all(isdigit, tok) && all(isdigit, idx)
    end
    _throw_return_size_local(s::Symbol, fname, reason::Symbol) = begin
        if fname == "plate cell"
            error(
                "plate: inferred cell size references local `$(_plain_local(s))`, ",
                reason === :reassigned ?
                    "which is reassigned in the body and cannot be expressed outside this cell. " :
                    "which cannot be expressed outside this cell (it is bound by a loop, a declaration, or an inner scope — not by a plain top-level `=` assignment). ",
                "Spell the size in terms of the sliced inputs or plate index instead",
                reason === :reassigned ? ", or compute it in a function without `@inline`." : "."
            )
        end
        error(
            "@deffun ($fname): inferred result size references function-local `$s`, ",
            reason === :reassigned ?
                "which is reassigned in the body, so it cannot be expressed in the function's arguments. " :
                "which cannot be expressed in the function's arguments (it is bound by a loop, a declaration, or an inner scope — not by a plain top-level `=` assignment). ",
            "Spell the size in terms of the arguments instead of routing it through `$s`, or annotate the return type explicitly."
        )
    end
    _resolve_return_size(s, table, fname, seen) = s
    _resolve_return_size(s::StanExpr, table, fname, seen) = begin
        e = expr(s)
        ne = _resolve_return_size(e, table, fname, seen)
        ne === e ? s : StanExpr(ne, type(s))
    end
    _resolve_return_size(e::Symbol, table, fname, seen) = begin
        _is_return_size_placeholder(e) && return e
        haskey(table, e) || _throw_return_size_local(e, fname, :unbound)
        d = table[e]
        d === nothing && _throw_return_size_local(e, fname, :reassigned)
        ed = expr(d)
        # A self-named binding (`StanExpr(:op_read_idx)` for key
        # `:op_read_idx`) is already in emission form: the fundef path's
        # anonymized args, or a caller variable that happens to share the
        # callee's arg name — in scope wherever the size lands either way.
        # Terminal, not a cycle.
        ed === e && return e
        e in seen && _throw_return_size_local(e, fname, :unbound)
        _resolve_return_size(ed, table, fname, (seen..., e))
    end
    _resolve_return_size(e::CanonicalExpr, table, fname, seen) = begin
        new_args = map(a -> _resolve_return_size(a, table, fname, seen), e.args)
        new_args == e.args ? e : remake(e, new_args...)
    end
    _resolve_return_size_arg_types(at, table, fname) = at
    _resolve_return_size_arg_types(at::Union{Tuple,NamedTuple}, table, fname) =
        map(t -> _resolve_return_size_type(t, table, fname), at)
    # Every bare Symbol reachable in a pre-trace binding's VALUE (the arg's
    # expression and its type's sizes, e.g. a caller data size var `y_n` in
    # `vector[y_n]`) is already caller-valid emission: seed it as a
    # self-named terminal so resolution keeps it verbatim. Keys bind first
    # (an arg name resolves to its anonymized value, never to itself), and
    # the body's own defs overlay last (body scope is innermost).
    _return_size_harvest!(out::Set{Symbol}, ::Any) = out
    _return_size_harvest!(out::Set{Symbol}, s::Symbol) = push!(out, s)
    _return_size_harvest!(out::Set{Symbol}, s::StanExpr) = begin
        _return_size_harvest!(out, expr(s))
        _return_size_harvest!(out, type(s))
    end
    _return_size_harvest!(out::Set{Symbol}, e::CanonicalExpr) = begin
        foreach(a -> _return_size_harvest!(out, a), e.args)
        out
    end
    _return_size_harvest!(out::Set{Symbol}, t::StanType) = begin
        foreach(s -> _return_size_harvest!(out, s), stan_size(t))
        at = get(info(t), :arg_types, nothing)
        at === nothing || foreach(x -> _return_size_harvest!(out, x), at)
        out
    end
    # A vararg pack binds as a TUPLE of (self-named) element StanExprs, both
    # via plain destructure (tracetype path: placeholder/caller exprs) and
    # via `anon_expr` (fundef path: `args1`, `args2`, …). Recurse so the
    # elements' symbols seed as terminals; the pack itself never binds as a
    # key (a size naming the whole pack has no Stan meaning).
    _return_size_harvest!(out::Set{Symbol}, t::Union{Tuple,NamedTuple,AbstractVector}) = begin
        foreach(x -> _return_size_harvest!(out, x), t)
        out
    end
    _return_size_harvest!(out::Set{Symbol}, e::Expr) = begin
        foreach(x -> _return_size_harvest!(out, x), e.args)
        out
    end
    # Mirror of `deanon_type` (passes.jl): rewrite the sizes of an inferred
    # return type through the resolution table instead of the call args.
    _resolve_return_size_type(tt::StanType, table, fname) = begin
        sz = stan_size(tt)
        # A direct return has no binding where maybe_lazy_size could recover the count.
        nsz = map(s -> _resolve_return_size(_data_count(s), table, fname, ()), sz)
        at = get(info(tt), :arg_types, nothing)
        nat = _resolve_return_size_arg_types(at, table, fname)
        sz == nsz && nat === at && return tt
        StanType(center_type(tt), nsz; [
            k => (k === :arg_types ? nat : v) for (k, v) in pairs(info(tt)) if k != :size
        ]...)
    end
    forward_return!(x; info) = forward_return!(x, "?"; info)
    forward_return!(x, fname::AbstractString; info) = begin
        # Isolate any inline-call pending statements from this throwaway
        # type-inference trace — they'd otherwise leak into the caller's
        # block (for non-inline UDFs whose tracetype evaluates an inlined
        # call as part of return-type inference).
        info = OrderedDict{Symbol,Any}(pairs(info))
        _trace_context(info) === nothing && _attach_trace_context!(info, nothing)
        # The inferred return type escapes to the CALLER, where the body's
        # locals are out of scope — but body locals bind as bare Symbols
        # (`info[name] = StanExpr(name, …)`, forward.jl), so a size spelled
        # through a local (`n_reads = max(idx); rep_vector(0., 2 * n_reads)`)
        # would escape verbatim and `deanon_size` (which only rewrites
        # `_arg<tok>_<i>` placeholders) lets it through: the caller then
        # emits `vector[(2 * n_reads)]` with `n_reads` unbound, which
        # `transpiles` accepts and stanc rejects (`Identifier "n_reads" not
        # in scope`), and a plate reads the index-free size as cell-invariant
        # and promotes a FIXED `matrix[K, N]` instead of ragged memory (snag
        # `deffun-result-si-9d9eaab2`). Resolve every size symbol through the
        # pre-trace bindings (args/size names) overlaid with the body's own
        # `name => RHS` defs, plus every bare symbol already reachable in the
        # pre-trace values (caller size vars like `y_n` in `vector[y_n]`,
        # kept verbatim), so the escaping size is always expressed in
        # arguments; refuse loudly when it cannot be.
        # The table is built FRESH here (overwriting any inherited collector):
        # a nested UDF call's own inference trace must not record into — or
        # resolve through — this table.
        table = OrderedDict{Symbol,Any}()
        caller_syms = Set{Symbol}()
        for (k, v) in pairs(info)
            v isa StanExpr && (table[k] = v)
            _return_size_harvest!(caller_syms, v)
        end
        for s in caller_syms
            # The dummy type is never read: self-named entries terminate
            # resolution before it is consulted.
            haskey(table, s) || (table[s] = StanExpr(s, StanType(types.int)))
        end
        defs = OrderedDict{Symbol,Any}()
        info[:__return_size_defs__] = defs
        rv = _with_trace_state(info, :inline_pending, Any[]) do
            forward!(x; info)
            info[RV_NAME]
        end
        merge!(table, defs)
        StanExpr(expr(rv), _resolve_return_size_type(type(rv), table, fname))
    end
    # Walk a UDF body looking for forms StanBlocks deliberately does not
    # support inside `@deffun` definitions: sampling (`~`) and `target +=`
    # (and its variants). The user-facing rule: UDFs must not introduce
    # parameters or directly manipulate the log density. Errors here surface
    # at macro-expansion time with a clear message rather than later as a
    # downstream symbol-resolution or tracing failure.
    _is_target_compound_assign(x::Expr) = begin
        s = string(x.head)
        # any compound assignment to `target` — `+=`, `.-=`, etc.
        length(s) >= 2 && s[end] == '=' && s != "==" && s != "!=" &&
            s != "<=" && s != ">=" && s != "===" && s != "=>" &&
            length(x.args) >= 1 && x.args[1] === :target
    end
    _reject_udf_forms!(::Any, fname) = nothing
    _reject_udf_forms!(x::Expr, fname) = begin
        if Meta.isexpr(x, :call) && length(x.args) >= 1 && x.args[1] === :~
            error(
                "@deffun ($fname): `~` sampling statements are not allowed in UDF bodies. ",
                "UDFs must not introduce parameters or define likelihoods — keep `~` to `@slic` model bodies."
            )
        end
        if _is_target_compound_assign(x)
            error(
                "@deffun ($fname): `target +=` (and variants) is not allowed — StanBlocks does not support direct log-density manipulation in UDFs."
            )
        end
        foreach(a -> _reject_udf_forms!(a, fname), x.args)
    end
    # Stan passes function arguments and loop variables read-only: `mg = mg ./ s`
    # in a body emitted `mg = (mg ./ s);`, which stanc rejects ("Cannot assign to
    # function argument or loop identifier", todo 1d4vme2). In Julia that rebinds
    # a local name, so an argument the body rebinds (`=`, `+=`, …) is read through
    # a local copy from the body's first statement on. A write INTO an argument
    # (`mg[1] = …`, `mg .= …`) would change the caller's array in Julia, which
    # Stan cannot, and a rebound loop variable has no Stan spelling: both are
    # refused, naming the fix.
    _udf_assign_head(h) = h === :(=) || begin
        s = string(h)
        length(s) >= 2 && s[end] == '=' && !(s in ("==", "!=", "<=", ">=", "===", "!==", "=>"))
    end
    _udf_assign_target(x::Expr) = begin
        t = x.args[1]
        Meta.isexpr(t, :(::)) ? t.args[1] : t
    end
    _udf_rebinds!(acc, x, names) = acc
    _udf_rebinds!(acc, x::Expr, names) = begin
        if x.head === :->
            # A closure binds its own names, but can assign those around it (`_outer_targets`).
            own = _syntax_names(x.args[1])
            union!(acc.rebound, filter(in(names), _outer_names(x.args[2], own)))
            union!(acc.alone, filter(in(names), acc.rebound))
            union!(acc.written, filter(in(names), _written_outside(x.args[2], own)))
            return acc
        end
        if x.head === :for
            foreach(a -> _udf_rebinds!(acc, a, names), x.args[2:end])
            return acc
        end
        if _udf_assign_head(x.head) && !isempty(x.args)
            t = _udf_assign_target(x)
            broadcast = startswith(string(x.head), ".")
            parts = Meta.isexpr(t, :tuple)
            for t in (parts ? t.args : (t,))
                if t isa Symbol && t in names
                    push!(broadcast ? acc.written : acc.rebound, t)
                    broadcast || parts || push!(acc.alone, t)
                elseif Meta.isexpr(t, :ref) && t.args[1] isa Symbol && t.args[1] in names
                    push!(acc.written, t.args[1])
                end
            end
        end
        foreach(a -> _udf_rebinds!(acc, a, names), x.args)
        acc
    end
    # `alone` leaves out what is only assigned as a part of a tuple.
    _udf_new_rebinds(names) = (; rebound=Set{Symbol}(), written=Set{Symbol}(), alone=Set{Symbol}())
    _rebound_loop_var(::Any) = nothing
    _rebound_loop_var(x::Expr) = begin
        if x.head === :for && Meta.isexpr(x.args[1], :(=)) && x.args[1].args[1] isa Symbol
            v = x.args[1].args[1]
            acc = _udf_rebinds!(_udf_new_rebinds(()), x.args[2], (v,))
            rebound = _deffun_julia_range(x.args[1].args[2]) ? acc.rebound : acc.alone
            isempty(rebound) && isempty(acc.written) || return v
        end
        # The last variable of `for i in 1:m, j in 1:n` (`_joint_loop` copies the others).
        if x.head === :for && Meta.isexpr(x.args[1], :block)
            s = last(_block_statements(x.args[1]))
            if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && _deffun_julia_range(s.args[2])
                v = s.args[1]
                v in _udf_rebinds!(_udf_new_rebinds(()), x.args[2], (v,)).rebound && return v
            end
        end
        for a in x.args
            v = _rebound_loop_var(a)
            v === nothing || return v
        end
        nothing
    end
    # The body to trace, and the refusal its Stan definition raises instead, if any.
    # The refusal waits for that definition: the Julia method of a `@juliacompat`
    # function that only Julia calls still behaves as Julia does.
    _copy_rebound_args(body, args, fname) = begin
        v = _rebound_loop_var(body)
        v === nothing || return (body,
            "@deffun ($fname): the loop body assigns its loop variable `$v`, which Stan " *
            "keeps read-only. Bind a local instead (`j = $v + 1`) and use that.")
        acc = _udf_rebinds!(_udf_new_rebinds(args), body, args)
        written = filter(a -> _writes_argument(body, a), acc.written)
        isempty(written) || return (body, minimum(written))
        (_copy_assigned_args(body, args, acc.rebound), nothing)
    end
    # Whether a body can write into the caller's array: not after a statement of its own that
    # assigns the argument, as in `p = 0.5 * p; p[2] = q`.
    _writes_argument(body, a) = begin
        stmts = _block_statements(body)
        assigns(s) = s isa Expr && _udf_assign_head(s.head) && !startswith(string(s.head), ".") &&
            a in _loop_names(_udf_assign_target(s))
        k = findfirst(assigns, stmts)
        k === nothing && return any(s -> a in _udf_rebinds!(_udf_new_rebinds((a,)), s, (a,)).written, stmts)
        _written_early(stmts[1:k], a)
    end
    # Whether these statements write into `a`. A closure does where it is called, not where it is
    # defined: `writers` holds the names of those that do.
    _written_early(stmts, a) = begin
        writers = Set{Symbol}()
        any(stmts) do s
            writes = a in _udf_rebinds!(_udf_new_rebinds((a,)), s, (a,)).written || !isdisjoint(_syntax_names(s), writers)
            defines = Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && Meta.isexpr(s.args[2], :->)
            writes && defines && push!(writers, s.args[1])
            writes && !defines
        end
    end
    # An argument that the body assigns (`v = …`, `v += …`) is another variable than the
    # caller's from then on, so the body works with a copy of it. The copy stands before the
    # first statement that assigns the argument, or before a closure above that reads it, since
    # the closure reads the new value later. What the body writes into the argument before is
    # written into the caller's.
    _copy_assigned_args(body, args; inlined=true) =
        _copy_assigned_args(body, args, _udf_rebinds!(_udf_new_rebinds(args), body, args).rebound; inlined)
    _copy_assigned_args(body, args, assigned; inlined=true, at_once=false) = begin
        isempty(assigned) && return body
        stmts = _block_statements(body)
        for a in args
            a in assigned || continue
            uses(s) = _udf_rebinds!(_udf_new_rebinds((a,)), s, (a,))
            first_assigned = something(findfirst(s -> a in uses(s).rebound, stmts), 1)
            k = something(findfirst(s -> _closure_mentions(s, a), stmts[1:first_assigned-1]), first_assigned)
            inlined && _written_early(stmts[k:first_assigned-1], a) && error(
                "A function writes into its argument `$a` and assigns it later, and a closure above reads it. ",
                "Stan has one variable for the caller's array and the new one. Give the new one another name.")
            own = Symbol(a, "__local")
            # In Julia code, `x = 2.0 * x` gives the new variable its value at once.
            direct = at_once && k == first_assigned && Meta.isexpr(stmts[k], :(=), 2) && stmts[k].args[1] === a &&
                !_closure_mentions(stmts[k].args[2], a) && !(a in uses(stmts[k].args[2]).rebound)
            stmts = Any[stmts[1:k-1]..., Expr(:(=), own, direct ? stmts[k].args[2] : a),
                (_subst_syms(s, Dict(a => own)) for s in stmts[k+direct:end])...]
        end
        Expr(:block, stmts...)
    end

    _closure_mentions(x, name) = false
    _closure_mentions(x::Expr, name) = x.head in (:quote, :inert) ? false :
        x.head === :-> ? !(name in _syntax_names(x.args[1])) && name in _syntax_names(x.args[2]) :
        any(a -> _closure_mentions(a, name), x.args)

    # In Julia a closure that assigns a name of the scope around it changes that variable. Stan
    # gave the closure a variable of its own there (todo 14esqx0). Such a target `w` is marked
    # here as `outer(w)`, and `_outer_assignments` (closures.jl) assigns the variable where the
    # closure is called. `visible` holds the names of the scopes around `x`, and `outside` those
    # of them that lie outside the closure `x` stands in.
    _outer_targets(x, visible) = _outer_targets(x, union(visible, _scope_names!(Set{Symbol}(), x)), Set{Symbol}())
    _outer_targets(x, visible, outside) = x
    _outer_targets(x::Expr, visible, outside) = begin
        x.head in (:quote, :inert, :macrocall) && return x
        recur(a) = _outer_targets(a, visible, outside)
        # Of the names, each scope gets only those that it mentions (`_mentioned`).
        inside(a, own, outside) = _outer_targets(a, _scope_names!(union!(_mentioned(a, visible), own), a), setdiff!(_mentioned(a, outside), own))
        if x.head === :->
            own = _syntax_names(x.args[1])
            return Expr(:->, x.args[1], inside(x.args[2], own, visible))
        elseif x.head === :do && Meta.isexpr(x.args[1], :call) && x.args[1].args[1] === :plate
            # The block of a plate is no closure. What it assigns belongs to the cell.
            block = x.args[2]
            return Expr(:do, recur(x.args[1]), Expr(:->, block.args[1], inside(block.args[2], _syntax_names(block.args[1]), Set{Symbol}())))
        elseif x.head === :for || x.head === :generator
            specs = x.head === :for ? _block_statements(x.args[1]) : x.args[2:end]
            own = Set{Symbol}(n for s in specs if Meta.isexpr(s, :(=), 2) for n in _loop_names(s.args[1]))
            head(s) = Meta.isexpr(s, :(=), 2) ? Expr(:(=), s.args[1], recur(s.args[2])) : s
            x.head === :generator && return Expr(:generator, inside(x.args[1], own, outside), map(head, specs)...)
            return Expr(:for, Meta.isexpr(x.args[1], :block) ? Expr(:block, map(head, specs)...) : head(x.args[1]),
                inside(x.args[2], own, outside))
        elseif x.head === :while
            return Expr(:while, recur(x.args[1]), inside(x.args[2], Set{Symbol}(), outside))
        elseif x.head === :(=)
            mark(t) = t isa Symbol && t in outside ? Expr(:outer, t) :
                Meta.isexpr(t, :(::), 2) && t.args[1] in outside ? Expr(:outer, t.args[1]) : t
            t = x.args[1]
            return Expr(:(=), Meta.isexpr(t, :tuple) ? Expr(:tuple, map(mark, t.args)...) : mark(t), map(recur, x.args[2:end])...)
        elseif x.head === :(::) && length(x.args) == 2 && x.args[1] in outside
            return Expr(:(::), Expr(:outer, x.args[1]), x.args[2])
        end
        Expr(x.head, map(recur, x.args)...)
    end
    # Those of the `names` that are in `x`. A copy of all of them for each loop and closure of a body
    # would cost the square of its length.
    _mentioned(x, names) = filter!(in(names), _syntax_names(x))
    # What is assigned in a scope itself. Loops, comprehensions and closures have their own.
    _scope_names!(names, x) = names
    _scope_names!(names, x::Expr) = begin
        x.head in (:for, :while, :generator, :->, :quote, :inert, :macrocall) && return names
        x.head === :(=) && union!(names, _loop_names(x.args[1]))
        x.head === :(::) && length(x.args) == 2 && union!(names, _loop_names(x.args[1]))
        x.head === :call && x.args[1] === :~ && length(x.args) == 3 && union!(names, _loop_names(x.args[2]))
        foreach(a -> _scope_names!(names, a), x.args)
        names
    end

    # A loop variable is a new variable in Julia, whatever has its name outside. The emitted
    # Stan has one variable for each name, so the loop wrote into the outer one, or stanc
    # refused the name (todo 0xf4r4r). Such a loop variable gets a name of its own here, in
    # loops and in comprehensions. `bound` holds the names bound where `x` stands: arguments,
    # loop variables around it and what was assigned before. `taken` holds all names in use.
    _own_loop_names(x, bound, taken) = x
    _own_loop_names(x::Expr, bound, taken) = begin
        if x.head in (:quote, :inert)
            return x
        elseif x.head === :block
            return Expr(:block, Any[_own_loop_names(a, bound, taken) for a in x.args]...)
        elseif x.head === :for
            around = copy(bound)
            head, body = _own_iterations(_block_statements(x.args[1]), Any[x.args[2]], around, taken)
            return Expr(:for, length(head) == 1 ? only(head) : Expr(:block, head...), only(body))
        elseif x.head === :generator
            around = copy(bound)
            head, value = _own_iterations(x.args[2:end], Any[x.args[1]], around, taken)
            return Expr(:generator, only(value), head...)
        elseif x.head === :while
            around = copy(bound)
            return Expr(:while, Any[_own_loop_names(a, around, taken) for a in x.args]...)
        elseif x.head === :->
            # A closure binds its own arguments, which its loops can hide too.
            return Expr(:->, x.args[1], _own_loop_names(x.args[2], union(bound, _loop_names(x.args[1])), taken))
        elseif x.head === :(::) && length(x.args) == 2
            foreach(n -> push!(bound, n), _loop_names(x.args[1]))
            return x
        end
        y = Expr(x.head, Any[_own_loop_names(a, bound, taken) for a in x.args]...)
        _udf_assign_head(x.head) && !isempty(x.args) && union!(bound, _loop_names(_udf_assign_target(x)))
        y
    end
    # The names a binding `i`, `i::int` or `(i, e)` gives. A write into `a[i]` gives none.
    _loop_names(x) = Symbol[]
    _loop_names(x::Symbol) = x === :_ ? Symbol[] : Symbol[x]
    _loop_names(x::Expr) = x.head in (:tuple, :parameters) ? reduce(vcat, map(_loop_names, x.args); init=Symbol[]) :
        x.head === :(::) && length(x.args) == 2 || x.head === :outer ? _loop_names(x.args[1]) : Symbol[]
    # `specs` are the iterations `i = 1:n` of one loop, from the outer to the inner. A later
    # one reads the variables of those before it, and so does the body.
    _own_iterations(specs, body, bound, taken) = begin
        head, names = Any[], Dict{Symbol,Symbol}()
        for (k, s) in enumerate(specs)
            if !(Meta.isexpr(s, :(=)) && length(s.args) == 2)
                push!(head, _subst_loop_names(s, names))
                continue
            end
            source = _own_loop_names(_subst_loop_names(s.args[2], names), bound, taken)
            for n in _loop_names(s.args[1])
                delete!(names, n)
                n in bound || (push!(bound, n); continue)
                own = names[n] = _own_loop_name(n, taken)
                push!(taken, own); push!(bound, own)
            end
            push!(head, Expr(:(=), _subst_loop_names(s.args[1], names), source))
        end
        head, Any[_own_loop_names(_subst_loop_names(b, names), bound, taken) for b in body]
    end
    # `(; r, s) = t` takes the fields `r` and `s` of `t`, wherever they stand in it. A tuple in Stan
    # has no names, and `(r, s) = t` goes by place there. So Stan code gets `r = t.r` and `s = t.s`,
    # as the Julia method does (`_deffun_julia_properties`). `gives` says whether the value of a
    # statement is used, as that of the last one in a function is: it is all of `t`. `once` is for
    # what stands in a model or its plates, where a variable gets one value.
    _named_targets(body, names=(); once=false) = _named_targets(body, union!(Set{Symbol}(names), _syntax_names(body)), !once, once)
    _named_targets(x, taken, gives, once) = x
    _named_targets(x::Expr, taken, gives, once) = begin
        x.head in (:quote, :inert) && return x
        inside(a, gives=false, once=false) = begin
            y = _named_targets(a, taken, gives, once)
            parts = _by_field(y, taken, gives, once)
            parts === nothing ? y : Expr(:block, parts...)
        end
        # What a loop binds stays as written.
        source(a) = Meta.isexpr(a, :block) ? Expr(:block, map(source, a.args)...) :
            Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], inside(a.args[2], true)) : inside(a, true)
        x.head === :block && return Expr(:block, Iterators.flatten(map(enumerate(x.args)) do (i, a)
            last = gives && i == length(x.args)
            y = _named_targets(a, taken, last, once)
            something(_by_field(y, taken, last, once), (y,))
        end)...)
        x.head in (:if, :elseif) && return Expr(x.head, inside(x.args[1], true), Any[inside(a, gives) for a in x.args[2:end]]...)
        _is_doc_macrocall(x) && return Expr(:macrocall, x.args[1:end-1]..., _named_targets(x.args[end], taken, gives, once))
        # The loop of a `@plate`. A `@scan` can read what a variable was in the round before.
        plate = once && _annotated_loop(x) === :plate
        x.head === :macrocall && return Expr(:macrocall, x.args[1:2]...,
            Any[plate && Meta.isexpr(a, :for) ? Expr(:for, source(a.args[1]), inside(a.args[2], false, true)) : inside(a) for a in x.args[3:end]]...)
        x.head === :for && return Expr(:for, source(x.args[1]), inside(x.args[2]))
        x.head === :while && return Expr(:while, inside(x.args[1], true), inside(x.args[2]))
        x.head === :let && return Expr(:let, source(x.args[1]), inside(x.args[2], gives))
        x.head === :local && return Expr(:local, Any[Meta.isexpr(a, :(=), 2) ? source(a) : _named_targets(a, taken, true, once) for a in x.args]...)
        once && _is_tilde_stmt(x) && return Expr(:call, x.args[1:2]..., inside(x.args[3], true, true))
        # `plate(xs) do x … end` gives the value of its body.
        once && _is_do_plate(x) && return Expr(:do, inside(x.args[1], true), Expr(:->, x.args[2].args[1], inside(x.args[2].args[2], true, true)))
        x.head === :generator && return Expr(:generator, inside(x.args[1], true), map(source, x.args[2:end])...)
        x.head in (:->, :function, :(=)) && return Expr(x.head, x.args[1], Any[inside(a, true) for a in x.args[2:end]]...)
        Expr(x.head, Any[inside(a, true) for a in x.args]...)
    end
    # The statements for one with a named target, also after `local` or a docstring, and `nothing`
    # for any other.
    _by_field(x, taken, gives, once) = nothing
    _by_field(x::Expr, taken, gives, once) = begin
        Meta.isexpr(x, :(=), 2) && _takes_fields(x.args[1]) && return _take_fields(x, taken, gives, once)
        Meta.isexpr(x, :local, 1) || _is_doc_macrocall(x) || return nothing
        parts = _by_field(x.args[end], taken, gives, once)
        parts === nothing && return nothing
        x.head === :local && return Any[Meta.isexpr(p, :(=)) ? Expr(:local, p) : p for p in parts]
        Any[Expr(:macrocall, x.args[1:end-1]..., parts[1]), parts[2:end]...]
    end
    _takes_fields(x) = Meta.isexpr(x, :tuple) && any(a -> Meta.isexpr(a, :parameters) || _takes_fields(a), x.args)
    _take_fields(x, taken, gives, once) = begin
        target, value = x.args
        names = _loop_names(target)
        fields = Meta.isexpr(target, :tuple, 1) && Meta.isexpr(target.args[1], :parameters) ? _written_fields(value) : nothing
        if fields !== nothing
            absent = setdiff(names, keys(fields))
            isempty(absent) || error("`$x`: the right side has no field `$(first(absent))`.")
            gives || return _take_written_fields(target.args[1].args, names, fields, taken, once)
        end
        whole = value isa Symbol && !(value in _syntax_names(target)) ? value : _record_name(names, taken)
        reads = _field_reads!(Any[], target, whole)
        Any[(whole === value ? () : (Expr(:(=), whole, value),))..., reads..., (gives ? (whole,) : ())...]
    end
    _has_call(x) = false
    _has_call(x::Expr) = x.head !== :-> && (x.head in (:do, :(=)) || _is_dotted_call(x) ||
        x.head === :call && !(x.args[1] isa Symbol && Base.isoperator(x.args[1])) || any(_has_call, x.args))
    _is_do_plate(x) = Meta.isexpr(x, :do, 2) && Meta.isexpr(x.args[1], :call) && x.args[1].args[1] === :plate && Meta.isexpr(x.args[2], :->, 2)
    _record_name(names, taken) = _fresh_name!(Symbol(isempty(names) ? :value : first(names), :__record), taken)
    # `(; r, s) = (; s = a, r = 1.0)`. In `(; s = r, r = s)`, Julia reads both before it assigns one,
    # and a call in one field can change what another one is. A record in Stan has no functions.
    _take_written_fields(targets, names, fields, taken, once) = begin
        functions = filter(p -> Meta.isexpr(fields[_julia_arg_name(p)], :->), targets)
        values = filter(((_, v),) -> !Meta.isexpr(v, :->), fields)
        others = filter(p -> haskey(values, _julia_arg_name(p)), targets)
        written(ps) = Any[Expr(:(=), p, fields[_julia_arg_name(p)]) for p in ps]
        apart = length(values) == length(others) <= 1 ||
            all(((_, v),) -> v isa Number || v isa Symbol && !(v in names), values)
        apart && return Any[written(others)..., written(functions)...]
        # `(; n, v::vector[n]) = …` needs `n` before `v`.
        reads_target = any(((_, v),) -> !isdisjoint(_syntax_names(v), names), values) ||
            any(p -> Meta.isexpr(p, :(::), 2) && !isdisjoint(_syntax_names(p.args[2]), names), targets)
        if once && allunique(names) && !reads_target
            # In the order of the fields, since a call can write into an array that a later one reads.
            target(n) = (i = findfirst(p -> _julia_arg_name(p) === n, others); i === nothing ? _fresh_name!(Symbol(n, :__field), taken) : others[i])
            return Any[(Expr(:(=), target(n), v) for (n, v) in values if n in names || _has_call(v))..., written(functions)...]
        end
        whole = _record_name(names, taken)
        record = Expr(:tuple, Expr(:parameters, (Expr(:kw, n, v) for (n, v) in values)...))
        Any[Expr(:(=), whole, record), _field_reads!(Any[], Expr(:tuple, Expr(:parameters, others...)), whole)..., written(functions)...]
    end
    _field_reads!(reads, target, value) = begin
        _takes_fields(target) || return push!(reads, Expr(:(=), target, value))
        for (i, a) in enumerate(target.args)
            Meta.isexpr(a, :parameters) ? foreach(p -> push!(reads, Expr(:(=), p, Expr(:., value, QuoteNode(_julia_arg_name(p))))), a.args) :
                _field_reads!(reads, a, Expr(:ref, value, i))
        end
        reads
    end
    # The fields of `(; a = x, b)`, or `nothing` for a value that doesn't say what they are.
    _written_fields(x) = nothing
    _written_fields(x::Expr) = begin
        Meta.isexpr(x, :tuple, 1) && Meta.isexpr(x.args[1], :parameters) || return nothing
        fields = OrderedDict{Symbol,Any}()
        for a in x.args[1].args
            name, value = a isa Symbol ? (a, a) : Meta.isexpr(a, :kw, 2) ? a.args :
                Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode ? (a.args[2].value, a) : return nothing
            name isa Symbol || return nothing
            fields[name] = value
        end
        fields
    end
    # Whether a name is that of a record that got one above, also in an inlined body.
    _is_unnamed_record(x::CanonicalExpr) = !isempty(x.args) && _is_unnamed_record(first(x.args))
    _is_unnamed_record(x) = x isa Symbol && occursin(r"__record(_\d+)?(__il_\d+)?$", String(x))
    # In Julia `for i in a, j in b` is one loop: `break` leaves all of it, and every round
    # binds all its variables anew, also one that the body assigned. Stan has a loop for each
    # variable, so `break` left the inner one only, and a new value of `i` stayed for the
    # rounds of `j` (todo 12ur3y7). Where a body does one of these, both versions get nested
    # loops that do as Julia's one loop.
    _joint_loops(body) = _joint_loops(body, _syntax_names(body))
    _joint_loops(x, taken) = x
    _joint_loops(x::Expr, taken) = begin
        x.head in (:quote, :inert, :macrocall) && return x
        args = Any[_joint_loops(a, taken) for a in x.args]
        x.head === :block || return Expr(x.head, args...)
        Expr(:block, Iterators.flatten(_joint_loop(a, taken) for a in args)...)
    end
    _joint_loop(x, taken) = (x,)
    _joint_loop(x::Expr, taken) = begin
        x.head === :for && Meta.isexpr(x.args[1], :block) || return (x,)
        specs = filter(s -> !(s isa LineNumberNode), x.args[1].args)
        length(specs) > 1 && all(s -> Meta.isexpr(s, :(=), 2), specs) || return (x,)
        vars = [_loop_names(s.args[1]) for s in specs]
        leaves = _leaves_loop(x.args[2])
        writes = _udf_rebinds!(_udf_new_rebinds(()), x.args[2], reduce(vcat, vars))
        # Of two variables with one name the body has the later one.
        level(n) = findlast(names -> n in names, vars)
        assigned = [n for n in writes.rebound if level(n) < length(specs)]
        written = leaves ? setdiff(union(writes.rebound, writes.written), assigned) : Symbol[]
        leaves || !isempty(assigned) || return (x,)
        # The loop gives its value to `own`, and the body has a copy of that in `round`. Neither
        # is the name itself, which can be a variable outside the loop.
        fresh(n) = (name = _own_loop_name(n, taken); push!(taken, name); name)
        changed = sort!(union(assigned, written))
        own = Dict{Symbol,Symbol}(n => fresh(n) for n in changed)
        round = Dict{Symbol,Symbol}(n => fresh(n) for n in changed)
        head, names = Any[], Dict{Symbol,Symbol}()
        for (k, s) in enumerate(specs)
            source = _subst_loop_names(s.args[2], names)
            foreach(n -> level(n) == k ? haskey(own, n) && (names[n] = own[n]) : delete!(names, n), vars[k])
            push!(head, Expr(:(=), _subst_loop_names(s.args[1], names), source))
        end
        copies(ns) = Any[Expr(:(=), round[n], own[n]) for n in sort!(collect(ns))]
        body = Expr(:block, copies(assigned)..., _block_statements(_subst_loop_names(x.args[2], round))...)
        leaves || return (Expr(:for, Expr(:block, head...), body),)
        left = fresh(:left)
        loop = _leave_loops(body, left)
        for k in reverse(eachindex(specs))
            k == length(specs) || (loop = Expr(:block, loop, Expr(:if, :($left == 1), Expr(:block, Expr(:break)))))
            loop = Expr(:for, head[k], Expr(:block, copies(n for n in written if level(n) == k)..., loop.args...))
        end
        (Expr(:(=), left, 0), loop)
    end
    # Whether a `break` in a loop's body leaves that loop, and the body that notes it in `left`.
    _leaves_loop(x) = false
    _leaves_loop(x::Expr) = x.head === :break || !(x.head in (:for, :while, :->, :quote, :inert, :macrocall)) && any(_leaves_loop, x.args)
    _leave_loops(x, left) = x
    _leave_loops(x::Expr, left) = begin
        _leaves_loop(x) || return x
        x.head === :break && return Expr(:block, Expr(:(=), left, 1), x)
        x.head === :&& && Meta.isexpr(x.args[2], :break) && return Expr(:if, x.args[1], _leave_loops(x.args[2], left))
        x.head === :block || return Expr(x.head, Any[_leave_loops(a, left) for a in x.args]...)
        Expr(:block, Iterators.flatten(Meta.isexpr(a, :break) ? _leave_loops(a, left).args : (_leave_loops(a, left),) for a in x.args)...)
    end
    # Julia evaluates what a loop goes through once, before the loop. The emitted Stan reads an
    # entry of it in every round (`e = f(y)[i]`), so it saw what the body had changed (todo
    # 1s4msap). Such a source is marked here, and gets a local where it is traced
    # (`_loop_source`). A variable and an entry `a[i]` are held there if they are replaced, also by
    # a function or closure that the body calls (`_trace_held`).
    _held_sources(x) = x
    _held_sources(x::Expr) = begin
        x.head in (:quote, :inert, :macrocall) && return x
        args = Any[_held_sources(a) for a in x.args]
        x.head in (:for, :generator) || return Expr(x.head, args...)
        body = x.head === :for ? args[2] : args[1]
        changed = _changed_names!(_no_changes(), body)
        # A comprehension goes through what a function gives back itself. For a loop that is a copy, which
        # any write can need, as `u` can be the array that `f(v)` gives back.
        calls = x.head === :for && (_calls_function(body) || !isempty(changed.written))
        held(s) = Meta.isexpr(s, :(=), 2) ? Expr(:(=), s.args[1], _held_source(s.args[2], changed, calls)) : s
        x.head === :generator && return Expr(:generator, body, map(held, args[2:end])...)
        Expr(:for, Meta.isexpr(args[1], :block) ? Expr(:block, map(held, _block_statements(args[1]))...) : held(args[1]), body)
    end
    # Where a function writes into the list `b`, itself or by a call of a closure in it, `c = b` in one
    # of its closures is a copy in Julia. The closure's own body doesn't show that, so such a binding gets
    # what decides it (`_same_lists`): nothing where it is certain, else functions and argument places.
    _owned_in_closures(body, args, mod) = _has_closure(body) ?
        _owned_in_closures(body, _deffun_julia_writes(Any[a for a in args if a isa Symbol], body, _writes_scope(mod), Dict{Symbol,Int}()), false) : body
    _owned_in_closures(x, facts, inside::Bool) = x
    _owned_in_closures(x::Expr, facts, inside::Bool) = begin
        recur(a, inside=inside) = _owned_in_closures(a, facts, inside)
        x.head in (:quote, :inert) && return x
        x.head === :-> && length(x.args) == 2 && return Expr(:->, x.args[1], recur(x.args[2], true))
        # `v = b` in `for v in b` is no binding of the list.
        x.head === :for && return Expr(:for, x.args[1], recur(x.args[2]))
        x.head === :generator && return Expr(:generator, recur(x.args[1]), x.args[2:end]...)
        args = Any[recur(a) for a in x.args]
        inside && x.head === :(=) && length(args) == 2 && args[1] isa Symbol || return Expr(x.head, args...)
        names = _value_reads!(Set{Symbol}(), x.args[2])
        decides = isempty(names) ? false : _deffun_julia_written(Symbol[args[1]; collect(names)], facts)
        decides === false ? Expr(:(=), args...) :
            Expr(:(=), args[1], Expr(:call, _owned_list, args[2], (Expr(:tuple, by, at isa Symbol ? QuoteNode(at) : at) for (by, at) in (decides === true ? () : decides))...))
    end
    _has_closure(x) = false
    _has_closure(x::Expr) = !(x.head in (:quote, :inert)) && (x.head === :-> || any(_has_closure, x.args))
    _calls_function(x) = false
    _calls_function(x::Expr) = x.head === :call && !(x.args[1] isa Symbol && Base.isoperator(x.args[1])) || any(_calls_function, x.args)
    _held_source(x, changed, calls) = x
    _held_source(x::Expr, changed, calls) = begin
        if x.head === :call && x.args[1] in (:enumerate, :zip, :(:))
            return Expr(:call, x.args[1], Any[_held_source(a, changed, calls) for a in x.args[2:end]]...)
        end
        reads = _value_reads!(Set{Symbol}(), x)
        any(in(union(changed.assigned, changed.written)), reads) ? Expr(:call, _loop_source, x, x.head === :call) :
            x.head === :call && !isempty(reads) && calls ? Expr(:call, _called_source, x) : x
    end
    # What a loop's body does with the entry `a[i]` that the loop goes through: `stored`, a new
    # vector in its place (`a[1] = v`), after which Julia goes on through the old one, and
    # `written`, a write into the entry (`a[1, 2] = 9.0`, `a[1][2] = 9.0`, `a[1] .= v`).
    _entry_changes(changed, source) = begin
        a, index = source.args[1], source.args[2:end]
        stores = filter(((root, J, _),) -> root === a && !_deffun_julia_other_entry(index, J, changed.assigned), changed.stores)
        stored(s) = s[3] && length(s[2]) <= length(index)
        (; stored=any(stored, stores), written=!all(stored, stores))
    end
    # Two entries are others for certain where their indices tell: `1` and `2`, or `i` and
    # `i - 1` where the body doesn't assign `i`.
    _deffun_julia_other_entry(I, J, assigned) = any(zip(I, J)) do (i, j)
        (a, m), (b, n) = _index_offset(i), _index_offset(j)
        a == b && m != n && isdisjoint(_syntax_names(a), assigned)
    end
    _index_offset(x) = (x, 0)
    _index_offset(x::Integer) = (nothing, x)
    _index_offset(x::Expr) = begin
        x.head === :call && length(x.args) == 3 && x.args[1] in (:+, :-) && x.args[3] isa Integer || return (x, 0)
        a, m = _index_offset(x.args[2])
        a, x.args[1] === :+ ? m + x.args[3] : m - x.args[3]
    end
    # The names whose value an expression reads. The size of a variable stays the same.
    _value_reads!(names, x) = names
    _value_reads!(names, x::Symbol) = push!(names, x)
    _value_reads!(names, x::Expr) = begin
        x.head in (:quote, :inert) && return names
        x.head === :call && x.args[1] in (:length, :size, :num_elements, :rows, :cols, :dims, :eachindex, :axes) && return names
        foreach(a -> _value_reads!(names, a), x.args)
        names
    end
    # The names that statements assign (`v = x`), and write into by an index, a dotted
    # assignment or a function `f!`. `stores` holds each write by an index: the array, the index,
    # and whether that entry gets a new value or its content is written.
    _no_changes() = (; assigned=Set{Symbol}(), written=Set{Symbol}(), stores=Any[])
    _changed_names!(acc, x) = acc
    _changed_names!(acc, x::Expr) = begin
        x.head in (:->, :quote, :inert) && return acc
        if x.head === :for
            _changed_names!(acc, x.args[2])
            return acc
        elseif x.head === :(::) && Meta.isexpr(x.args[1], :outer)
            push!(acc.assigned, only(x.args[1].args))
        elseif _udf_assign_head(x.head) && !isempty(x.args)
            target = _udf_assign_target(x)
            dotted = startswith(string(x.head), ".")
            union!(dotted ? acc.written : acc.assigned, _loop_names(target))
            for a in (Meta.isexpr(target, :tuple) ? target.args : (target,))
                # `v[i]`, `a[i][j]` and `p.a[i]`
                root = _deffun_julia_owner(a)
                a isa Expr && root isa Symbol && push!(acc.written, root)
                root isa Symbol && (a isa Expr && a.head !== :(::) || dotted) || continue
                push!(acc.stores, (root, _entry_steps(a), !dotted))
            end
        elseif x.head === :call && x.args[1] isa Symbol && endswith(string(x.args[1]), "!")
            # A function `f!` writes into its arguments.
            foreach(a -> a isa Symbol && push!(acc.written, a), x.args[2:end])
        end
        foreach(a -> _changed_names!(acc, a), x.args)
        acc
    end
    # The indices and fields from a variable to what `a[i][j]` or `p.a[i]` names.
    _entry_steps(x) = Any[]
    _entry_steps(x::Expr) = x.head === :ref ? Any[_entry_steps(x.args[1])..., x.args[2:end]...] :
        x.head === :. ? Any[_entry_steps(x.args[1])..., x.args[2] isa Symbol ? QuoteNode(x.args[2]) : x.args[2]] : Any[]
    # What a loop's body changes, also through the local `functions` that it names, which are there by name.
    # `more(body, params)` gives other names that a body writes. `changing` has the functions that change something
    # themselves among those that a function calls (`_changing_functions`), if that is known, and `kept` what each
    # of them changes.
    _loop_changes(body, functions, more, kept, changing=nothing) = begin
        acc = _changed_names!(_no_changes(), body)
        union!(acc.written, more(body, ()))
        left = Symbol[n for n in _syntax_names(body) if haskey(functions, n)]
        isnothing(changing) || (left = collect(foldl((all, n) -> union!(all, changing[n]), left; init=Set{Symbol}())))
        reads = Set{Symbol}(left)
        while !isempty(left)
            for made in kept(pop!(left))
                union!(acc.assigned, made.assigned)
                union!(acc.written, made.written)
                append!(acc.stores, made.stores)
                isnothing(changing) || continue
                for n in made.called
                    n in reads || (push!(reads, n); push!(left, n))
                end
            end
        end
        acc
    end
    # What the local functions of a name change themselves, and the local functions that they name.
    _own_changes(name, functions, more=(_, _) -> ()) = map(functions[name]) do (_, params, inner)
        own = mapreduce(_deffun_julia_parameter_names, vcat, params; init=Symbol[])
        made = _changed_names!(_no_changes(), inner)
        union!(made.written, more(inner, params))
        (; assigned=setdiff!(made.assigned, own), written=setdiff!(made.written, own),
            stores=filter!(s -> !(s[1] in own), made.stores), called=Symbol[n for n in _syntax_names(inner) if haskey(functions, n)])
    end
    # For each local function those that change something themselves, among it and all that it calls, also through
    # others. A walk along a chain of functions for each of them would cost the square of its length.
    _changing_functions(functions, kept) = begin
        changing, callers, left = Dict{Symbol,Set{Symbol}}(), Dict{Symbol,Vector{Symbol}}(), Tuple{Symbol,Symbol}[]
        for name in keys(functions)
            changing[name] = Set{Symbol}()
            for made in kept(name)
                foreach(n -> push!(get!(Vector{Symbol}, callers, n), name), made.called)
                isempty(made.assigned) && isempty(made.written) && isempty(made.stores) || push!(left, (name, name))
            end
        end
        while !isempty(left)
            name, f = pop!(left)
            f in changing[name] && continue
            push!(changing[name], f)
            foreach(n -> push!(left, (n, f)), get(callers, name, ()))
        end
        changing
    end
    # The defaults that a call can leave out, group by group, with the sizes they read (`n` of
    # an `x::vector[n]` before them) taken from the argument and with loop variables of their
    # own. A size that two arguments share is that of the first.
    _inline_defaults(groups, arg_names, arg_types, is_token) = begin
        sizes, before = Dict{Symbol,Any}(), Set{Symbol}()
        arguments = Set{Any}(Iterators.flatten((arg_names, (s.name for specs in groups for s in specs))))
        bind!(name, type, tok) = begin
            name isa Symbol && push!(before, name)
            tok && return
            for (i, d) in enumerate(type.args[2:end])
                d isa Symbol && d !== :_ && !(d in arguments) && get!(sizes, d, :($_inline_formal_dim($name, $i)))
            end
        end
        foreach(bind!, arg_names, arg_types, is_token)
        map(groups) do specs
            map(collect(Any, specs)) do s
                value = s.default
                if value !== missing
                    around = union(before, keys(sizes))
                    value = _outer_targets(_named_targets(value, around), around)
                    value = _own_loop_names(value, copy(around), union!(_syntax_names(value), around))
                    value = _held_sources(value)
                    written = Set{Symbol}()
                    _collect_locals!(value, written)
                    value = _subst_syms(value, filter(((d, _),) -> !(d in written), sizes))
                end
                formal = ensure_xtyped(s.formal)
                bind!(s.name, ensure_xref(formal.args[2]), false)
                (s.name, value)
            end
        end
    end
    _own_loop_name(n, taken) = begin
        k = 1
        while (own = Symbol(n, "__loop", k == 1 ? "" : k)) in taken; k += 1; end
        own
    end
    # Renames what the body reads. A closure's own argument of that name is another variable,
    # and so is that of a loop inside, which `_own_loop_names` renames itself afterwards.
    _subst_loop_names(x, names) = isempty(names) ? x : _subst_loop_names!(x, names)
    _subst_loop_names!(x, names) = x
    _subst_loop_names!(x::Symbol, names) = get(names, x, x)
    _subst_loop_names!(x::Expr, names) = begin
        recur(a) = _subst_loop_names!(a, names)
        without(hidden) = filter(((n, _),) -> !(n in hidden), names)
        if x.head === :->
            inner = without(_loop_names(x.args[1]))
            return Expr(:->, x.args[1], _subst_loop_names(x.args[2], inner))
        elseif x.head in (:for, :generator)
            specs = x.head === :for ? _block_statements(x.args[1]) : x.args[2:end]
            inner, head = names, Any[]
            for s in specs
                Meta.isexpr(s, :(=)) && length(s.args) == 2 || (push!(head, _subst_loop_names(s, inner)); continue)
                source = _subst_loop_names(s.args[2], inner)
                hidden = _loop_names(s.args[1])
                inner = filter(((n, _),) -> !(n in hidden), inner)
                push!(head, Expr(:(=), s.args[1], source))
            end
            return x.head === :for ?
                Expr(:for, length(head) == 1 ? only(head) : Expr(:block, head...), _subst_loop_names(x.args[2], inner)) :
                Expr(:generator, _subst_loop_names(x.args[1], inner), head...)
        elseif x.head === :kw
            return Expr(:kw, x.args[1], recur(x.args[2]))
        elseif x.head === :parameters
            return Expr(:parameters, Any[a isa Symbol && haskey(names, a) ? Expr(:kw, a, names[a]) : recur(a) for a in x.args]...)
        elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
            return Expr(:., recur(x.args[1]), x.args[2])
        elseif x.head === :tuple && any(a -> Meta.isexpr(a, :(=)), x.args)
            # The labels of a named tuple.
            return Expr(:tuple, Any[Meta.isexpr(a, :(=)) ? Expr(:(=), a.args[1], recur(a.args[2])) : recur(a) for a in x.args]...)
        elseif x.head in (:quote, :inert)
            return x
        end
        Expr(x.head, map(recur, x.args)...)
    end

    deffun(x::LineNumberNode; kwargs...) = x
    # Macrocall args may start with a LineNumberNode carrying the call site;
    # otherwise the surrounding source is propagated.
    _macrocall_source(arg::LineNumberNode, source) = arg
    _macrocall_source(_, source) = source
    _is_lpxf_macrocall(x) = _is_macrocall(x, Symbol("@lpxf"))
    _is_lhs_macrocall(x) = _is_macrocall(x, Symbol("@lhs"))
    _is_at_inline_macrocall(x) = _is_macrocall(x, Symbol("@inline"))
    # Reserved markers bypass Julia's macro argument checks. Both the block
    # scan and the recursive lowering must see the entire annotated expression.
    _deffun_marker_body(x) = begin
        length(x.args) == 3 || error(
            "@deffun: `$(x.args[1])` expects one argument, got $(length(x.args) - 2). ",
            "Wrap one definition or put several in a single `begin … end` block."
        )
        x.args[3]
    end
    _peel_macros(x) = begin
        is_lhs = false
        is_lpxf = false
        is_inline = false
        cur = x
        while Meta.isexpr(cur, :macrocall) && (
                _is_lhs_macrocall(cur) || _is_lpxf_macrocall(cur) ||
                _is_at_inline_macrocall(cur) || _is_juliacompat_macrocall(cur) ||
                _is_stanonly_macrocall(cur)
            )
            is_lhs    |= _is_lhs_macrocall(cur)
            is_lpxf   |= _is_lpxf_macrocall(cur)
            is_inline |= _is_at_inline_macrocall(cur)
            cur = _deffun_marker_body(cur)
        end
        (cur, is_lhs, is_lpxf, is_inline)
    end
    _lpxf_inline_fname(inner) = begin
        fsig = Meta.isexpr(inner, :(=)) ? inner.args[1] : inner
        fcall = Meta.isexpr(fsig, :(::)) ? fsig.args[1] : fsig
        Meta.isexpr(fcall, :call) || error(
            "@deffun: inline @lpxf annotation must precede a function call or definition, got $inner"
        )
        f = fcall.args[1]
        _is_symbol(f) || error(
            "@deffun: inline @lpxf annotation requires a bare-Symbol function name, got `$f`"
        )
        f
    end
    # The signature `call`, annotated with the return type `rv` when it has one.
    _returning(call, rv) = rv === :anything ? call : Expr(:(::), call, rv)

    _is_juliacompat_macrocall(x) = _is_macrocall(x, Symbol("@juliacompat"))
    _is_stanonly_macrocall(x) = _is_macrocall(x, Symbol("@stanonly"))

    _julia_arg_name(x::Symbol) = x
    _julia_arg_name(x::Expr) = if x.head === :(::) && length(x.args) == 1
        nothing
    elseif x.head in (:(::), :kw, :(...))
        _julia_arg_name(x.args[1])
    else
        nothing
    end
    _julia_arg_name(_) = nothing

    _julia_vector_type(ct::Symbol) = ct in (
        :vector, :row_vector, :any_vector, :simplex, :ordered,
        :positive_ordered, :unit_vector,
    )
    _julia_matrix_type(ct::Symbol) = ct in (
        :matrix, :square_matrix, :cov_matrix, :corr_matrix,
        :cholesky_factor_cov, :cholesky_factor_corr,
        :stochastic_matrix, :row_stochastic_matrix, :column_stochastic_matrix,
    )
    _julia_scalar_type(ct::Symbol) = ct in (:anything, :int, :real, :complex)
    _deffun_julia_glue_type(t::Symbol) = t in (:tup, :ntup, :tokenof)
    _deffun_julia_glue_type(t::Expr) = t.head === :ref && !isempty(t.args) &&
        t.args[1] isa Symbol && _deffun_julia_glue_type(t.args[1])
    _deffun_julia_glue_type(_) = false
    _deffun_julia_glue_arg(x::Expr) = x.head === :(::) ? _deffun_julia_glue_type(x.args[end]) :
        (x.head === :kw ? _deffun_julia_glue_arg(x.args[1]) : false)
    _deffun_julia_glue_arg(_) = false

    # Return `(Julia annotation or nothing, Julia dispatch key, SLIC key,
    # dimensions)`.  The Julia key deliberately forgets constraints and the
    # vector-vs-row-vector distinction; the registry then catches a collapse.
    _deffun_julia_type(t::Symbol) = _deffun_julia_type(xref(t))
    _deffun_julia_type(t::Expr) = begin
        if t.head != :ref
            return (t, (:exact, repr(t)), (:exact, repr(t)), Any[])
        end
        ct, dims... = t.args
        ct isa Symbol || return (nothing, (:unsupported, repr(t)), (:computed, repr(t)), dims)
        nd = length(dims)
        slic_key = (ct, nd)
        if ct === :anything && nd == 0
            return (nothing, (:any,), slic_key, dims)
        elseif ct === :int && nd == 0
            return (Integer, (:integer,), slic_key, dims)
        elseif ct === :real && nd == 0
            return (Real, (:real,), slic_key, dims)
        elseif ct === :complex && nd == 0
            return (Number, (:number,), slic_key, dims)
        elseif ct === :int && nd > 0
            jt = :(AbstractArray{<:Integer,$nd})
            return (jt, (:int_array, nd), slic_key, dims)
        elseif ct === :real && nd > 0
            jt = :(AbstractArray{<:Real,$nd})
            return (jt, (:real_array, nd), slic_key, dims)
        elseif ct === :anything && nd > 0
            jt = :(AbstractArray{<:Any,$nd})
            return (jt, (:array, nd), slic_key, dims)
        elseif ct === :row_vector && nd == 1
            # A caller passes a plain vector; a body that calls another
            # passes the row it holds (`_julia_row`).
            return (:(Union{AbstractVector{<:Real},$(LinearAlgebra.AdjOrTransAbsVec){<:Real}}),
                (:real_array, 1), slic_key, dims)
        elseif _julia_vector_type(ct) && nd == 1
            return (:(AbstractVector{<:Real}), (:real_array, 1), slic_key, dims)
        elseif ct === :matrix && nd >= 2
            jt = nd == 2 ? :(AbstractMatrix{<:Real}) : :(AbstractArray{<:Real,$nd})
            return (jt, (:real_array, nd), slic_key, dims)
        elseif _julia_matrix_type(ct) && nd == 2
            return (:(AbstractMatrix{<:Real}), (:real_array, 2), slic_key, dims)
        elseif (_julia_vector_type(ct) || _julia_matrix_type(ct))
            return (nothing, (:unsupported, repr(t)), slic_key, dims)
        end
        # User types and exact Julia type expressions retain ordinary Julia
        # dispatch. They have no SLIC-container collapse to detect here.
        nd == 0 ? (ct, (:exact, ct), slic_key, dims) :
            (nothing, (:unsupported, repr(t)), slic_key, dims)
    end

    _deffun_julia_mapped_arg(arg::Symbol) = (arg, (:any,), (:anything, 0), Any[])
    _deffun_julia_mapped_arg(arg::Expr) = if arg.head === :(::)
        name, t = length(arg.args) == 1 ? (nothing, arg.args[1]) : arg.args
        jt, jk, sk, dims = _deffun_julia_type(t)
        jk[1] === :unsupported && error(
            "@deffun Julia emission: unsupported argument type `$t`. ",
            "Remove `@juliacompat` if the signature is intentionally Stan-only."
        )
        mapped = if isnothing(name)
            isnothing(jt) ? arg : Expr(:(::), jt)
        else
            isnothing(jt) ? name : Expr(:(::), name, jt)
        end
        (mapped, jk, sk, dims)
    elseif arg.head === :kw
        mapped, jk, sk, dims = _deffun_julia_mapped_arg(arg.args[1])
        (Expr(:kw, mapped, arg.args[2]), jk, sk, dims)
    elseif arg.head === :(...)
        name = arg.args[1]
        (Expr(:(...), name), (:vararg,), (:vararg,), Any[])
    else
        (arg, (:any,), (:anything, 0), Any[])
    end

    _deffun_julia_local_names!(names, ::Any) = names
    _deffun_julia_local_names!(names, x::Expr) = begin
        # A `for` binds with `=` as well, and a tuple or a record binds each of its names.
        if x.head in (:(=), :->)
            for a in _deffun_julia_targets(x.args[1])
                n = _julia_arg_name(a)
                isnothing(n) || push!(names, n)
            end
        end
        foreach(a -> _deffun_julia_local_names!(names, a), x.args)
        names
    end

    # Names the signature or the body declares `row_vector` (`x::row_vector[n]`).
    _deffun_julia_type_center(t::Symbol) = t
    _deffun_julia_type_center(t::Expr) = t.head === :ref ? t.args[1] : nothing
    _deffun_julia_type_center(_) = nothing
    _deffun_julia_row_vectors!(rows, _) = rows
    _deffun_julia_row_vectors!(rows, x::Expr) = begin
        x.head === :(::) && length(x.args) == 2 && x.args[1] isa Symbol &&
            _deffun_julia_type_center(x.args[2]) === :row_vector && push!(rows, x.args[1])
        foreach(a -> _deffun_julia_row_vectors!(rows, a), x.args)
        rows
    end
    # `append_row(r1, r2, …)` of declared row vectors is a matrix in Stan, but
    # Julia's `vcat` of the plain vectors that hold them is one long vector. Lower
    # it to the row-stacking tag (`jcall(::Val{:append_row_of_rows}, …)`).
    _deffun_julia_row_appends(x, rows) = x
    _deffun_julia_row_appends(x::Expr, rows) = begin
        closure = _deffun_julia_closure_arguments(x)
        isnothing(closure) || (rows = setdiff(rows, closure))
        args = map(a -> _deffun_julia_row_appends(a, rows), x.args)
        x.head === :call && args[1] === :append_row && length(args) > 1 &&
            all(a -> a isa Symbol && a in rows, args[2:end]) &&
            return Expr(:call, :append_row_of_rows, args[2:end]...)
        Expr(x.head, args...)
    end

    _deffun_julia_unsupported_call(s::Symbol) =
        occursin(r"_(lp[dm]f|lc?cdf|cdf|rng)$|^ode_", string(s)) ||
        s in (:reduce_sum, :reduce_sum_static, :simple_reduce_sum)

    # A definition whose *own* name is in the probability / RNG / ODE /
    # `reduce_sum` family sits outside the deterministic compatibility layer by
    # construction: the same predicate that rejects such a *call* settles the
    # *definition* too, and a `foo_lpmf` overload that recurses into `foo_lpmf`
    # can never obtain a Julia method however it is annotated.  Even an explicit
    # `@juliacompat` therefore skips the Julia target, exactly like signature-only
    # stubs, type-token glue, and qualified/existing-function extensions.  The
    # elementwise `_lpdfs`/`_lpmfs` companions belong to the same families, and
    # only a definition of one is skipped: a call of one is not refused above.
    _deffun_julia_excluded_definition(s::Symbol) =
        _deffun_julia_unsupported_call(s) || occursin(r"_(lp[dm]f|lc?cdf|cdf)s$", string(s))

    # A call in a method's own body whose callee can have a `_julia_held` method: a function
    # that is none of Julia's or ours, or that is not defined yet.
    _deffun_julia_may_hold(f::Symbol, def_mod) = _deffun_julia_generic_call(f, def_mod) &&
        (!_module_binds(def_mod, f) || (callee = _module_global(def_mod, f); callee isa Function && !(callee isa Core.Builtin) &&
            !(Base.moduleroot(parentmodule(callee)) in (Base, Core, @__MODULE__))))
    _deffun_julia_call(f, args, locals, def_mod, fname, rows=false, static=nothing) = begin
        # A Julia range keeps its syntax in the emitted body. There is no
        # Stan compatibility shim for colon; calling it directly preserves
        # the definition module's binding and structured loop information.
        f === :(:) && return Expr(:call, f, args...)
        params = !isempty(args) && Meta.isexpr(args[1], :parameters) ? (args[1],) : ()
        positional = isempty(params) ? args : args[2:end]
        s = _syntax_name(f)
        !isnothing(s) && _deffun_julia_unsupported_call(_plain_spelling(s)) && error(
            "@deffun ($fname): Julia emission does not implement `$(_plain_spelling(s))`. ",
            "Probability, RNG, ODE, and reduce_sum parity is outside the deterministic compatibility layer; ",
            "remove the explicit `@juliacompat` opt-in."
        )
        if f isa Symbol && !(f in locals)
            own = _is_own_spelling(f)
            tag = own ? :($Val{$_JuliaOwn{$(QuoteNode(_plain_spelling(f)))}}()) : :($Val{$(QuoteNode(f))}())
            # One's own function that is defined later has no part in this call (`_warn_late_own`).
            home = own ? def_mod : _julia_lasting_module(f, def_mod)
            held = home !== builtin && _deffun_julia_may_hold(f, def_mod)
            scope = :($stan._JuliaCallScope{$(held ? def_mod : home),$(rows || held || own)}())
            called = own ? :_julia_own_call : isnothing(static) ? (held ? :_julia_source_call : :jcall) : held ? :_julia_held_call :
                f in (:map, :jmap) && !isempty(positional) && _deffun_julia_passes(positional[1], locals, def_mod) ? :_julia_held_map : :jcall
            Expr(:call, :($stan.$called), params..., tag, scope, positional...)
        elseif !isnothing(static) && !Meta.isexpr(f, :curly)
            Expr(:call, :($stan._julia_held_apply), params..., f, positional...)
        else
            # A local (a higher-order argument) or computed callee is called as
            # written.  Passed to `jcall` instead, a function argument is never
            # called in the generated method, so Julia compiles that method for
            # `::Function` and every call through it dispatches at run time.
            Expr(:call, f, params..., positional...)
        end
    end

    _deffun_julia_passes(f, locals, def_mod) = !Meta.isexpr(f, (:->, :function, :...)) &&
        (!(f isa Symbol) || f in locals || _deffun_julia_may_hold(f, def_mod))
    # The static lowering holds an array of vectors as one. The recorded source keeps
    # a dense array there, which ReactiveKernels translates.
    _deffun_julia_alloc_tag(ct::Symbol, dims, static) = ct === :int ? :int : ct === :anything ? :anything :
        isnothing(static) || length(dims) < 2 || !_julia_vector_type(ct) ? :real :
        ct === :row_vector ? :rows : :vectors
    _deffun_julia_local_type(t::Symbol) = (t, Any[])
    _deffun_julia_local_type(t::Expr) = t.head === :ref ? (t.args[1], Any[t.args[2:end]...]) : (t, Any[])

    # Builtins whose arguments at these positions are sizes. The static lowering
    # passes each one as a static size when the compiler can know it.
    _deffun_julia_size_positions(f::Symbol, nargs) =
        f in (:rep_vector, :rep_row_vector) ? (nargs == 2 ? (2,) : ()) :
        f in (:rep_array, :rep_matrix) ? Tuple(2:nargs) :
        f === :to_matrix && nargs == 3 ? (2, 3) :
        f in (:head, :tail) && nargs == 2 ? (2,) :
        f === :segment && nargs == 3 ? (2, 3) : ()
    _deffun_julia_size_positions(f, nargs) = ()
    _deffun_julia_plain_args(args) = !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args)
    # Julia's updating operators, written into an indexed local.
    _deffun_julia_update_op(head::Symbol) = head in (
        :+=, :-=, :*=, :/=, :\=, :^=, :÷=, :%=, :|=, :&=, :⊻=, :<<=, :>>=, :>>>=,
    ) ? Symbol(chop(string(head))) : nothing
    # An index of `base` that a rewritten write no longer reads inside its
    # brackets: a bare `:` is `Colon()`, and `begin`/`end` are the bounds of
    # `base` (an inner index keeps its own), as Julia lowers them.
    _deffun_julia_index(x, base, d, n) = x === :(:) ? :($(Base.Colon)()) : _deffun_julia_slice_bounds(x, base, d, n)
    # A static slice (`_julia_getindex`): a read `x[i...]` with a range index
    # `a:b`, of a local, an argument or a computed value, with plain indices. So is
    # a read whose indices may be more than the dimensions of its base, or fewer
    # (`_julia_index`): any but one number of an array declared with as many.
    _deffun_julia_range(x) = Meta.isexpr(x, :call) && length(x.args) == 3 && x.args[1] === :(:)
    # The names a closure takes as arguments, or `nothing` where `x` is none.
    _deffun_julia_closure_arguments(x) =
        x.head in (:->, :function) && length(x.args) == 2 || x.head === :(=) && Meta.isexpr(x.args[1], :call) ?
            Symbol[n for a in (Meta.isexpr(x.args[1], :call) ? x.args[1].args[2:end] : (x.args[1],))
                for n in _deffun_julia_argument_names(a)] : nothing
    # Those of one argument, or of a list of them: `(a; b)` is a block, and a default comes as `=` or `kw`.
    _deffun_julia_argument_names(x) = x isa Symbol ? Symbol[x] : Symbol[]
    _deffun_julia_argument_names(x::Expr) =
        x.head in (:tuple, :parameters, :block, :...) ? reduce(vcat, map(_deffun_julia_argument_names, x.args); init=Symbol[]) :
        x.head in (:kw, :(=)) || x.head === :(::) && length(x.args) == 2 ? _deffun_julia_argument_names(x.args[1]) : Symbol[]
    _deffun_julia_static_slice(x::Expr, static) = !isnothing(static) && x.head === :ref &&
        length(x.args) >= 2 && (any(i -> _deffun_julia_range(i) || i === :(:), x.args[2:end]) ||
            x.args[1] in static.oriented ||
            get(static.numeric, x.args[1], 0) != length(x.args) - 1 && _deffun_julia_value_base(x.args[1], static)) &&
        _deffun_julia_plain_args(x.args[2:end]) &&
        (!(x.args[1] isa Symbol) || x.args[1] in static.locals)
    # A base that holds a value: `T[x, y]` of a type or a global name is a literal.
    _deffun_julia_value_base(x, static) = x isa Symbol && x in static.locals
    _deffun_julia_value_base(x::Expr, static) =
        x.head === :ref || x.head === :. && !Meta.isexpr(x.args[2], :tuple) ?
            _deffun_julia_value_base(x.args[1], static) : x.head !== :curly
    # `end` and `begin` in its indices, which no longer sit in brackets: the
    # marker lowers to a static size in a size position (a range bound) and to
    # an `Int` anywhere else.
    _deffun_julia_slice_bounds(x, base, d, n) = x === :end || x === :begin ?
        Expr(:__deffun_julia_bound__, base, d, n, x) : x
    _deffun_julia_slice_bounds(x::Expr, base, d, n) = x.head === :ref ? x :
        Expr(x.head, map(a -> _deffun_julia_slice_bounds(a, base, d, n), x.args)...)
    _deffun_julia_bound(x) = begin
        base, d, n, which = x.args
        f = which === :end ? :_julia_static_lastindex : :_julia_static_firstindex
        :($stan.$f($base, $Val{$d}(), $Val{$n}()))
    end
    _deffun_julia_mentions_bound(x) = x === :end || x === :begin
    _deffun_julia_has_bound(x) = _deffun_julia_mentions_bound(x) || x isa Expr && any(_deffun_julia_has_bound, x.args)
    _deffun_julia_mentions_bound(x::Expr) = x.head !== :ref && any(_deffun_julia_mentions_bound, x.args)
    # `_julia_index`: a row read of a matrix, or a slice of a row, is a row.
    _deffun_julia_read_kind(base, static) = begin
        name = _deffun_julia_write_root(base)
        kind = :($Val{$(QuoteNode(something(_deffun_julia_value_kind(name, static), :value)))}())
        name isa Symbol ? :($stan._julia_base_kind($name, $kind)) : kind
    end
    _deffun_julia_slice(x, locals, def_mod, fname, promote_args, static, read=:($stan._julia_index), first...) = begin
        recur(a) = _deffun_julia_transform(a, locals, def_mod, fname, promote_args, static)
        size(a) = _deffun_julia_size(a, locals, def_mod, fname, promote_args, static)
        base, indices = x.args[1], x.args[2:end]
        n = length(indices)
        # A computed value read with `end`/`begin` is evaluated once.
        bind = !(base isa Symbol) && any(_deffun_julia_mentions_bound, indices)
        name = bind ? gensym(:sliced) : base
        lowered = map(enumerate(indices)) do (d, i)
            i === :(:) && return :($(Base.Colon)())
            i = _deffun_julia_slice_bounds(i, name, d, n)
            _deffun_julia_range(i) || return recur(i)
            :($stan._julia_static_range($(size(i.args[2])), $(size(i.args[3]))))
        end
        kind = _deffun_julia_read_kind(base, static)
        call = :($read($(first...), $kind, $(bind ? name : recur(base)), $(lowered...)))
        bind ? Expr(:let, Expr(:(=), name, recur(base)), Expr(:block, call)) : call
    end

    # The size lowering, for a size position of the static lowering: a static
    # size where the compiler can know it (`_julia_static_size`, an `Int`
    # otherwise), and the ordinary lowering for anything else.
    _deffun_julia_size(x, locals, def_mod, fname, promote_args, static) = begin
        recur(a) = _deffun_julia_transform(a, locals, def_mod, fname, promote_args, static)
        size(a) = _deffun_julia_size(a, locals, def_mod, fname, promote_args, static)
        scope = :($stan._JuliaCallScope{$def_mod,true}())
        x isa Int && x >= 0 && return :($stan._JuliaStaticSize{$x}())
        x isa Symbol && return get(static.sizes, x, x)
        Meta.isexpr(x, :__deffun_julia_size__) && return size(x.args[1])
        Meta.isexpr(x, :__deffun_julia_bound__) && return _deffun_julia_bound(x)
        Meta.isexpr(x, (:__deffun_julia_own__, :__deffun_julia_beside__)) && return size(x.args[1])
        if Meta.isexpr(x, :call) && x.args[1] isa Symbol && !(x.args[1] in locals) &&
                _deffun_julia_plain_args(x.args[2:end])
            f, args = x.args[1], x.args[2:end]
            if f in (:rows, :cols) && length(args) == 1
                return :($stan._julia_static_dim($(recur(args[1])), $Val{$(f === :rows ? 1 : 2)}()))
            elseif f === :num_elements && length(args) == 1
                return :($stan._julia_num_elements($(recur(args[1]))))
            elseif f in (:+, :-, :*) && length(args) >= 2
                tag = :($Val{$(QuoteNode(f))}())
                return foldl((a, b) -> :($stan._julia_size_op($tag, $scope, $a, $b)), map(size, args))
            elseif _is_own_spelling(f)
                return :($stan._julia_own_size_call($Val{$_JuliaOwn{$(QuoteNode(_plain_spelling(f)))}}(), $scope, $(map(recur, args)...)))
            elseif f !== :(:) && !_deffun_julia_unsupported_call(f)
                return :($stan._julia_size_call($Val{$(QuoteNode(f))}(), $scope, $(map(recur, args)...)))
            end
        end
        recur(x)
    end

    # What the left side of an assignment binds or writes: names and indexed
    # places, those of a tuple at any depth.
    _deffun_julia_targets(x) = Any[x]
    _deffun_julia_targets(x::Expr) = x.head in (:tuple, :parameters, :...) ?
        mapreduce(_deffun_julia_targets, vcat, x.args; init=Any[]) :
        x.head === :(::) ? _deffun_julia_targets(x.args[1]) : Any[x]
    # `(; a, b) = p` as `a = p.a` and `b = p.b`, so that every pass sees what is bound.
    # What a loop or a `let` binds stays as written.
    _deffun_julia_properties(x) = x
    _deffun_julia_properties(x::Expr) = begin
        bound = x.head in (:for, :let) ? x.args[1:1] : x.head === :generator ? x.args[2:end] : ()
        args = Any[any(b -> b === a, bound) ? a : _deffun_julia_properties(a) for a in x.args]
        # Julia can't document a block, and a docstring in a function has no effect.
        _is_doc_macrocall(x) && Meta.isexpr(args[end], :block) && return args[end]
        # `local (; a, b) = p` is a `local` of a block now.
        x.head === :local && any(a -> Meta.isexpr(a, :block), args) && return Expr(:block,
            Expr(:local, filter(!isnothing, map(_julia_arg_name, mapreduce(
                a -> _deffun_julia_targets(Meta.isexpr(a, :(=)) ? a.args[1] : a), vcat, x.args)))...), args...)
        x.head === :(=) && Meta.isexpr(args[1], :tuple, 1) && Meta.isexpr(args[1].args[1], :parameters) ||
            return Expr(x.head, args...)
        _deffun_julia_property_reads(args[1].args[1].args, args[2])
    end
    _deffun_julia_property_reads(parts, record) = begin
        fields = map(_julia_arg_name, parts)
        whole = record isa Symbol && !(record in fields) ? record : gensym(:record)
        Expr(:block, (whole === record ? () : (:($whole = $record),))...,
            (:($part = $whole.$field) for (part, field) in zip(parts, fields))..., whole)
    end
    # The body with names of their own for the variables of separate blocks. Stan has another
    # `A` in each block that declares one, while everything that is known here is kept by
    # name. Only a name declared with a type somewhere can need separating.
    _deffun_julia_apart(body, arguments) = begin
        typed = Set{Symbol}()
        nested = Base.IdSet{Expr}()
        _deffun_julia_scopes!(typed, nested, body)
        (isempty(nested) || isempty(setdiff!(typed, arguments))) && return body
        facts = IdDict{Any,Dict{Symbol,_JuliaScopeUse}}()
        counts = _deffun_julia_scope_uses!(facts, body, typed)
        whole = (; facts, counts, nested, renamed=Set{Symbol}())
        _deffun_julia_apart(body, whole, Set{Symbol}(), Dict{Symbol,_JuliaScopeUse}())
    end
    # Only paths to inner scopes need a rewrite. In particular, keep a
    # straight-line body as is, even when it declares a typed variable.
    _deffun_julia_scopes!(typed, nested, x) = false
    _deffun_julia_scopes!(typed, nested, x::Expr) = begin
        Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol && push!(typed, x.args[1])
        found = x.head in (:if, :elseif, :for, :let, :while) || !isnothing(_deffun_julia_closure(x))
        for a in x.args
            found |= _deffun_julia_scopes!(typed, nested, a)
        end
        found && push!(nested, x)
        found
    end

    # A name can be bound somewhere in a statement (important to a closure) without
    # being assigned on every path before it is read (important to an earlier `if`).
    struct _JuliaScopeUse
        count::Int
        first::Symbol
        binds::Bool
    end
    _deffun_julia_use(uses, name) = get(uses, name, _JuliaScopeUse(0, :none, false))
    _deffun_julia_then(a, b) = _JuliaScopeUse(a.count + b.count,
        a.first === :none ? b.first : a.first, a.binds || b.binds)
    # Summarize the original syntax bottom up. A shared expression has the
    # same facts at each occurrence, but its later uses depend on its position.
    _deffun_julia_scope_uses!(facts, x, typed) = get!(facts, x) do
        uses = Dict{Symbol,_JuliaScopeUse}()
        x isa Symbol && x in typed && (uses[x] = _JuliaScopeUse(1, :read, false))
        uses
    end
    _deffun_julia_scope_uses!(facts, x::Expr, typed) = begin
        haskey(facts, x) && return facts[x]
        uses = Dict{Symbol,_JuliaScopeUse}()
        if x.head in (:if, :elseif)
            _deffun_julia_branch_uses!(uses, facts, x, typed)
            return facts[x] = uses
        end
        for a in x.args
            mergewith!(_deffun_julia_then, uses, _deffun_julia_scope_uses!(facts, a, typed))
        end
        facts[x] = uses
        (isempty(uses) || x.head === :block) && return uses
        local_scope = x.head in (:for, :while, :let, :generator, :quote, :inert) || !isnothing(_deffun_julia_closure(x))
        targets = x.head !== :(=) ? () : x.args[1] isa Symbol ? (x.args[1],) :
            Set(n for n in _deffun_julia_targets(x.args[1]) if n isa Symbol)
        for (name, u) in uses
            binds = !local_scope && u.binds
            use = :read
            if x.head in (:for, :while)
                # Even a complete assignment in a loop can be skipped.
                if !haskey(facts[x.args[1]], name) && _deffun_julia_use(facts[x.args[2]], name).first !== :read
                    use = :none
                end
            elseif Meta.isexpr(x, :(::), 2) && x.args[1] === name
                binds = true
                use = :bound
            elseif name in targets
                binds = true
                haskey(facts[x.args[2]], name) || (use = :bound)
            end
            uses[name] = _JuliaScopeUse(u.count, use, binds)
        end
        uses
    end

    # Treat a chain of elseif clauses as one list of alternatives. A condition
    # can read the incoming value. Only a binding in every arm can replace it.
    _deffun_julia_branch_uses!(uses, facts, x, typed) = begin
        assigned = Dict{Symbol,Int}()
        arm(a, condition=false) = begin
            for (name, u) in _deffun_julia_scope_uses!(facts, a, typed)
                prev = _deffun_julia_use(uses, name)
                reads = u.first === :read || (condition && u.first !== :none)
                !condition && u.first === :bound && (assigned[name] = get(assigned, name, 0) + 1)
                uses[name] = _JuliaScopeUse(prev.count + u.count, reads ? :read : prev.first, prev.binds || u.binds)
            end
        end
        n = 1  # the final else counts even when it is missing
        while true
            arm(x.args[1], true)
            arm(x.args[2])
            n += 1
            length(x.args) == 3 || break
            x = x.args[3]
            if !Meta.isexpr(x, :elseif)
                arm(x)
                break
            end
        end
        for (name, count) in assigned
            u = uses[name]
            count == n && u.first === :none && (uses[name] = _JuliaScopeUse(u.count, :bound, u.binds))
        end
    end

    # Scan backwards. Save the next use only where an inner scope needs
    # lookahead, and only for names in that statement. At the end of a block
    # the next use comes from the enclosing block.
    _deffun_julia_later(args, whole, later) = begin
        after = Dict{Int,Dict{Symbol,_JuliaScopeUse}}()
        next = Dict{Symbol,_JuliaScopeUse}()
        for i in reverse(eachindex(args))
            needed = args[i] in whole.nested
            needed && (after[i] = Dict{Symbol,_JuliaScopeUse}())
            for (name, u) in whole.facts[args[i]]
                tail = get(next, name, _deffun_julia_use(later, name))
                needed && (after[i][name] = tail)
                next[name] = _deffun_julia_then(u, tail)
            end
        end
        after
    end
    _deffun_julia_apart(x, whole, seen, later) = x
    _deffun_julia_apart(x::Expr, whole, seen, later) = begin
        x in whole.nested || return x
        same(a) = _deffun_julia_apart(a, whole, seen, later)
        inside(a, bound=(); lifts=false, captures=false) = begin
            uses = whole.facts[a]
            isempty(uses) && return a
            outer = Set{Symbol}(name for name in keys(uses) if name in seen ||
                captures && _deffun_julia_use(later, name).binds)
            union!(outer, bound)
            block = _deffun_julia_apart(a, whole, copy(outer), later)
            replacements = Dict{Symbol,Symbol}()
            # A nested rewrite can remove a binding from this scope.
            locals = block === a ? (n for (n, u) in uses if u.binds) :
                _deffun_julia_block_names!(Set{Symbol}(), block)
            for name in locals
                haskey(uses, name) && !(name in outer) || continue
                # A nested block may already have taken some occurrences for itself.
                uses[name].count < whole.counts[name].count || name in whole.renamed || continue
                lifts && _deffun_julia_use(later, name).first === :read && continue
                replacements[name] = gensym(name)
            end
            isempty(replacements) ? block : _deffun_julia_renamed(block, replacements, whole.renamed)
        end
        names(specs) = Symbol[n for s in specs for n in _deffun_julia_targets(Meta.isexpr(s, :(=)) ? s.args[1] : s) if n isa Symbol]
        closure = _deffun_julia_closure(x)
        if x.head in (:quote, :inert)
            return x
        elseif x.head === :block
            after = _deffun_julia_later(x.args, whole, later)
            out = Any[]
            for (i, statement) in enumerate(x.args)
                if haskey(after, i)
                    push!(out, _deffun_julia_apart(statement, whole, seen, after[i]))
                    _deffun_julia_block_names!(seen, out[end])
                else
                    push!(out, statement)
                    for (name, u) in whole.facts[statement]
                        u.binds && push!(seen, name)
                    end
                end
            end
            return Expr(:block, out...)
        elseif x.head in (:if, :elseif)
            return Expr(x.head, same(x.args[1]), map(a -> Meta.isexpr(a, :elseif) ? same(a) : inside(a; lifts=true), x.args[2:end])...)
        elseif x.head in (:for, :let, :while)
            return Expr(x.head, same(x.args[1]), inside(x.args[2], x.head === :while ? () : names(_block_statements(x.args[1]))))
        elseif !isnothing(closure) && !(x.args[1] isa Symbol && x.head === :(=))
            bound = Symbol[n for p in closure[2] for n in _deffun_julia_parameter_names(p)]
            return Expr(x.head, x.args[1], inside(x.args[2], bound; captures=true))
        end
        Expr(x.head, map(same, x.args)...)
    end
    # The names a block binds itself, and not in a loop or a closure.
    _deffun_julia_block_names!(out, x) = out
    _deffun_julia_block_names!(out, x::Expr) = begin
        Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol && push!(out, x.args[1])
        x.head === :(=) && union!(out, filter(n -> n isa Symbol, _deffun_julia_targets(x.args[1])))
        isnothing(_deffun_julia_closure(x)) && !(x.head in (:for, :while, :let, :generator, :quote, :inert)) &&
            foreach(a -> _deffun_julia_block_names!(out, a), x.args)
        out
    end
    # Rename all of a block's locals together. A loop or function shadows only
    # the names it binds. Its other references still see the enclosing block.
    _deffun_julia_renamed(x, names, changed) = x
    _deffun_julia_renamed(x::Symbol, names, changed) = begin
        haskey(names, x) || return x
        push!(changed, x)
        names[x]
    end
    _deffun_julia_renamed(x::Expr, names, changed) = begin
        same(a) = _deffun_julia_renamed(a, names, changed)
        value(s) = Meta.isexpr(s, :(=)) ? Expr(:(=), s.args[1], same(s.args[2])) : s
        shadow(f, bound) = begin
            hidden = Pair{Symbol,Symbol}[]
            for n in bound
                haskey(names, n) && push!(hidden, n => pop!(names, n))
            end
            result = f()
            foreach(p -> (names[p.first] = p.second), hidden)
            result
        end
        target(s) = Meta.isexpr(s, :(=)) ? s.args[1] : s
        targets(specs) = (n for s in specs for n in _deffun_julia_targets(target(s)))
        spec(s) = begin
            lhs = shadow(() -> same(target(s)), _deffun_julia_targets(target(s)))
            Meta.isexpr(s, :(=)) ? Expr(:(=), lhs, same(s.args[2])) : lhs
        end
        closure = _deffun_julia_closure(x)
        if x.head in (:quote, :inert) || isempty(names)
            return x
        elseif !isnothing(closure)
            return shadow((n for p in closure[2] for n in _deffun_julia_parameter_names(p))) do
                Expr(x.head, map(same, x.args)...)
            end
        elseif x.head in (:for, :let)
            specs = _block_statements(x.args[1])
            header = map(spec, specs)
            body = shadow(() -> same(x.args[2]), targets(specs))
            return Expr(x.head, length(header) == 1 ? only(header) : Expr(:block, header...), body)
        elseif x.head === :generator
            iterspecs(a) = Meta.isexpr(a, :filter) ? a.args[2:end] : (a,)
            bounds = targets(s for a in x.args[2:end] for s in iterspecs(a))
            iter(a) = Meta.isexpr(a, :filter) ?
                Expr(:filter, shadow(() -> same(a.args[1]), bounds), map(spec, a.args[2:end])...) : spec(a)
            return Expr(:generator, shadow(() -> same(x.args[1]), bounds), map(iter, x.args[2:end])...)
        elseif x.head === :kw
            return Expr(:kw, x.args[1], same(x.args[2]))
        elseif x.head === :parameters
            # In `(; a)` the label keeps the original occurrence of a.
            return Expr(:parameters, map(a -> a isa Symbol && haskey(names, a) ? Expr(:kw, a, names[a]) : same(a), x.args)...)
        elseif x.head === :tuple
            # `(a = 1, b = 2)` names fields.
            return Expr(:tuple, map(a -> Meta.isexpr(a, :(=)) ? value(a) : same(a), x.args)...)
        end
        Expr(x.head, map(same, x.args)...)
    end
    # A target as its variable followed by the fields and indices that lead to the place.
    _deffun_julia_place(x) = Any[x]
    _deffun_julia_place(x::Expr) = x.head in (:ref, :.) ?
        Any[_deffun_julia_place(x.args[1]); x.args[2:end]] : Any[x]
    # The variable for which the order of the assignments to `targets` can matter: an
    # index reads it, or two places in it can be the same one. `nothing` if there is none.
    _deffun_julia_ordered_target(targets) = begin
        places = filter(p -> p[1] isa Symbol && p[1] !== :_, map(_deffun_julia_place, targets))
        read = Set{Symbol}()
        foreach(p -> foreach(i -> _deffun_julia_closure_names!(read, i, true), p[2:end]), places)
        literal(i) = i isa Union{Integer,QuoteNode}
        # A range keeps its dimension, so what follows it need not line up.
        ranged(i) = i === :(:) || Meta.isexpr(i, :call) && i.args[1] === :(:)
        leading(p) = Iterators.takewhile(!ranged, p[2:end])
        apart(p, q) = any(((i, j),) -> literal(i) && literal(j) && i != j, zip(leading(p), leading(q)))
        for (n, p) in enumerate(places)
            (p[1] in read || any(q -> p[1] === q[1] && !apart(p, q), places[1:n-1])) && return p[1]
        end
        nothing
    end
    # The tuple `target` of an assignment with a temporary for each part `splits`
    # selects, and the assignments of those temporaries to the parts.
    _deffun_julia_tuple_parts(target, splits) = begin
        stores = Expr[]
        part(a) = if Meta.isexpr(a, :...)
            Expr(:..., part(only(a.args)))
        elseif splits(a)
            temp = gensym(:part)
            push!(stores, :($a = $temp))
            temp
        else
            a
        end
        Expr(:tuple, map(part, target.args)...), stores
    end

    # The recorded source with every indexed place as Stan means it. ReactiveKernels reads
    # that source as Julia, where `M[2]` of a matrix is one number, and `out[2, 1]` of an
    # array of vectors is `out[2]`. `names.ranks` maps the names whose number of dimensions
    # is known (`_deffun_julia_source_ranks`): their places get the missing `:`. For any
    # other base the type decides, which ReactiveKernels knows while it translates. So
    # only the form that applies is translated. Where several dimensions are
    # missing, `_julia_source_slice` writes the index once its rank is known.
    # With `names.rows` it also holds Stan's row vectors as rows, as the Julia method does
    # (`_julia_row`). Those the body declares (`names.row_vectors`) are stored as plain
    # vectors, which an indexed write needs, and are rows wherever they are used.
    # With `names.plain`, `x` stands where a row and its entries as a vector give the same,
    # as in `sum(M[1, :])`. A row is not made there, because the C++ target has none. The
    # same holds for a local that is only used in such places (`names.uses`).
    _deffun_julia_source_places(x, names) = x
    _deffun_julia_source_places(x::Symbol, names) = begin
        # Handed on as a function, it is given a value there.
        x === :length && _deffun_julia_own_call(x, names) && return GlobalRef(StanBlocks, :_julia_source_length)
        x in names.untyped && (names.assumed[x] = (2, 2, Set{Symbol}()))
        names.plain && return x
        push!(names.uses, x)
        names.rows && x in names.row_vectors ? _deffun_julia_source_call(:_julia_row, x) : x
    end
    _deffun_julia_source_places(x::Expr, names) = begin
        same(a) = _deffun_julia_source_places(a, names)
        recur(a) = _deffun_julia_source_places(a, names.plain ? (; names..., plain=false, summed=false) : names)
        flat(a) = _deffun_julia_source_places(a, names.plain ? names : (; names..., plain=true))
        entries(a) = names.rows ? _deffun_julia_source_call(:_julia_row_entries, a) : a
        place(a) = Meta.isexpr(a, :ref) && length(a.args) >= 2 && _deffun_julia_plain_args(a.args[2:end]) &&
            _deffun_julia_value_base(a.args[1], names)
        whole(base, indices, n) = _julia_source_place(:ref, n, base, indices)
        known(a) = get(names.ranks, a.args[1], 0) >= length(a.args) - 1
        unknown(a) = place(a) && !known(a)
        # An argument without a type that this takes for a matrix, from `least` dimensions on.
        # If its arguments `counts` are numbers, only from `others` on.
        takes(name, least, others=least, counts=()) = if name isa Symbol && name in names.untyped
            before = get(names.assumed, name, (least, others, Set{Symbol}()))
            names.assumed[name] = (min(least, before[1]), min(others, before[2]), union(before[3], counts))
        end
        # `use(form, kind)` for the form of `base[indices...]` that the type of `base` selects.
        select(use, base, indices, kind) = begin
            n = length(indices)
            form(rank) = use(whole(base, indices, rank), kind)
            # With no missing dimension or just one, the result can be a row.
            # With more, leave the number of colons to the type of this particular base.
            outer = _deffun_julia_outer_indices(Expr(:ref, base, indices...), names; linear=false)
            rhs = x.head === :ref ? () : (startswith(string(x.head), '.') ? recur(x.args[2]) : stored(flat(x.args[2])),)
            many = _deffun_julia_source_call(:_julia_source_slice, :($Val{$(QuoteNode(x.head))}()), base, rhs..., outer...)
            arrays = _deffun_julia_source_cases(base, form(n),
                (AbstractArray{<:Any,d} => form(d) for d in max(3, n):n+1)..., AbstractArray => many)
            # The special vector and matrix cases below take at most three indices.
            n > 3 && return arrays
            # More indices than the array has go on into its entries, and an array of
            # matrices has their rows.
            entry(k, m) = use(Expr(:ref, whole(base, indices[1:k], k), indices[k+1:end]..., fill(:(:), m - n + k)...),
                _deffun_julia_ambiguous(kind) ? kind : :matrix)
            row(rank) = n == 1 ? _deffun_julia_source_cases(base, form(rank),
                LinearAlgebra.AdjOrTransAbsVec => use(whole(base, indices, 1), :row)) : form(rank)
            vectors = n == 1 ? (AbstractVector => form(1),) :
                n == 2 ? (AbstractVector{<:AbstractMatrix} => entry(1, 2), AbstractVector{<:AbstractArray} => entry(1, 1),
                    AbstractVector => form(2)) : (AbstractVector => entry(1, 2),)
            _deffun_julia_source_cases(base, arrays, vectors..., AbstractMatrix => n == 3 ? entry(2, 1) : row(2))
        end
        # The names a `let`, a loop, a comprehension or a closure binds are others inside it.
        inside(a, bound, closure=false) = begin
            inner = _deffun_julia_source_shadow((; names..., plain=false, summed=false), bound)
            _deffun_julia_source_places(a, closure ? _deffun_julia_source_facts(a, inner) : inner)
        end
        stored(a) = names.rows ? _deffun_julia_source_call(:_julia_source_stored, a) : a
        # An operand as a vector, for a place where that is enough.
        operand(a) = Meta.isexpr(a, :ref) || !isnothing(_deffun_julia_elementwise_args(a, names)) ||
            _deffun_julia_orientation(a, names) in (:number, :column, :matrix) ? flat(a) : stored(flat(a))
        bound(specs) = Symbol[n for s in specs for n in (Meta.isexpr(s, :(=)) ? _deffun_julia_targets(s.args[1]) : (s,)) if n isa Symbol]
        # What a loop runs over: `value`, the lowered `a`. Only the types tell whether what
        # is no vector here is an array of matrices.
        entries_of(a, value) = begin
            kind = _deffun_julia_kind(a, names)
            _deffun_julia_ambiguous(kind) || !_deffun_julia_range(a) &&
                !(_deffun_julia_orientation(a, names) in (:number, :column, :row)) || return value
            _deffun_julia_source_call(:_julia_source_entries, _deffun_julia_kind_value(kind), value, _deffun_julia_pending(kind)...)
        end
        spec(s) = Meta.isexpr(s, :(=)) ? Expr(:(=), s.args[1], entries_of(s.args[2], recur(s.args[2]))) : s
        # The left side of an assignment binds its names, and stores into its places.
        target(a) = a isa Symbol ? a : Meta.isexpr(a, (:tuple, :parameters)) ? Expr(a.head, map(target, a.args)...) :
            Meta.isexpr(a, :(::), 2) ? Expr(:(::), a.args[1], recur(a.args[2])) : recur(a)
        op = _deffun_julia_update_op(x.head)
        # `=`, `.=`, `+=`, `.+=` and so on.
        assigns = endswith(string(x.head), "=") && length(x.args) == 2
        if x.head === :__deffun_julia_result__
            return names.rows ? _deffun_julia_source_call(names.row_result ? :_julia_row_entries : :_julia_external, flat(x.args[1])) :
                recur(x.args[1])
        elseif Meta.isexpr(x, :(::), 2) && Meta.isexpr(x.args[2], :ref)
            # The brackets of a type, as in `out::typeof(f(x[1]))[n]`, hold sizes.
            return Expr(:(::), x.args[1], Expr(:ref, map(recur, x.args[2].args)...))
        elseif place(x)
            root, indices = x.args[1], map(flat, x.args[2:end])
            single = all(i -> _deffun_julia_index_class(i, names) === :one, indices)
            owner = _deffun_julia_write_root(root)
            # One entry is a number, unless a tuple or a literal holds it.
            !names.plain && owner isa Symbol && (!single || owner in names.containers) && push!(names.uses, owner)
            base = root isa Symbol ? root : single ? flat(root) : same(root)
            kind = _deffun_julia_source_kind(root, names)
            # One entry of as many dimensions as indices is a number in any case, and one of
            # one more is a row or a vector, which gives the same in a plain place. For what
            # only counts or adds up the entries, any array gives the same.
            every = _deffun_julia_all_indices(x)
            least(ones) = names.plain ? ones + 2 : ones == length(every) ? ones + 1 : 2
            ones = count(i -> _deffun_julia_index_class(i, names) === :one, every)
            given = filter(i -> i isa Symbol && i in names.untyped && i in names.parameters && haskey(names.positions, i) &&
                isnothing(_deffun_julia_index_class(i, names)), every)
            names.summed || takes(owner, least(ones), least(ones + length(given)), given)
            read(form, kind) = _deffun_julia_source_read(form, kind, names)
            known(x) && return read(whole(base, indices, names.ranks[root]), kind)
            root isa Symbol && length(indices) == 1 && _deffun_julia_orientation(root, names) === :column && return read(whole(base, indices, 1), :array)
            _deffun_julia_owner(base) isa Symbol && !_deffun_julia_indexed(base) &&
                return select(read, base, indices, kind)
            # A computed base is evaluated once.
            name = gensym(:base)
            return Expr(:block, :($name = $base), select(read, name, indices, kind))
        elseif x.head === :(=) && Meta.isexpr(x.args[1], :tuple) && any(unknown, _deffun_julia_targets(x.args[1]))
            parts, stores = _deffun_julia_tuple_parts(x.args[1], unknown)
            value = gensym(:tuple)
            return Expr(:block, :($value = $(recur(x.args[2]))), :($(target(parts)) = $value), map(recur, stores)..., value)
        elseif assigns && place(x.args[1])
            base, indices = x.args[1].args[1], map(flat, x.args[1].args[2:end])
            # A place of several entries can be given a row, unless it is part of a vector.
            store(form, kind=nothing) = begin
                classes = [_deffun_julia_index_class(i, names) for i in form.args[2:end]]
                spread = names.rows && startswith(string(x.head), '.') && count(!=(:one), classes) > 1
                value = spread ? recur(x.args[2]) : flat(x.args[2])
                value = spread ? _deffun_julia_source_call(:_julia_source_spread, value,
                        _deffun_julia_outer_indices(form, names)...) :
                    !names.rows || length(classes) == 1 && get(names.ranks, base, 0) == 1 || all(==(:one), classes) ? value : stored(value)
                kind === :row || return Expr(x.head, form, value)
                # A row is written through its entries.
                row = gensym(:row)
                Expr(:block, :($row = $(_deffun_julia_source_call(:_julia_row_entries, base))),
                    Expr(x.head, Expr(:ref, row, form.args[2:end]...), value),
                    :($base = $(_deffun_julia_source_call(:_julia_rewrap, base, row))))
            end
            known(x.args[1]) && return store(whole(base, indices, names.ranks[base]))
            base isa Symbol && length(indices) == 1 && _deffun_julia_orientation(base, names) === :column && return store(whole(base, indices, 1))
            # `L[2][1] = v` stays as written: translators refuse to store into an entry.
            return base isa Symbol ? select(store, base, indices, nothing) : store(Expr(:ref, base, indices...))
        elseif assigns && names.rows && _deffun_julia_assigned(x.args[1]) in names.row_vectors
            name = _deffun_julia_assigned(x.args[1])
            isnothing(op) || return Expr(:(=), name, entries(recur(Expr(:call, op, name, x.args[2]))))
            return Expr(x.head, target(x.args[1]), entries(flat(x.args[2])))
        elseif assigns
            name, value = x.args[1], x.args[2]
            name isa Symbol || return Expr(x.head, target(name), recur(value))
            vector = !isnothing(names.oriented_uses) && !(name in names.oriented_uses)
            orientation = _deffun_julia_orientation(name, names)
            if x.head === :(=)
                vector || return Expr(:(=), name, recur(value))
                # A local whose orientation is known, and does not matter, holds a vector.
                return Expr(:(=), name, orientation in (nothing, :number, :column, :matrix) ? flat(value) : operand(value))
            end
            # An update by numbers, or by what lies as the local does, needs no row.
            given = _deffun_julia_orientation(value, names)
            aligned = !isnothing(orientation) && (given === :number ||
                given == orientation && (startswith(string(x.head), '.') || x.head in (:+=, :-=)))
            aligned || push!(names.uses, name)
            value = vector && aligned ? operand(value) : recur(value)
            names.rows && startswith(string(x.head), '.') && !(orientation in (:number, :column, :matrix)) || return Expr(x.head, name, value)
            # Translators do not write into a row, but into its entries.
            row = gensym(:row)
            return _deffun_julia_source_cases(name, Expr(x.head, name, value), LinearAlgebra.AdjOrTransAbsVec => Expr(:block,
                :($row = $(_deffun_julia_source_call(:_julia_row_entries, name))), Expr(x.head, row, stored(value)),
                :($name = $(_deffun_julia_source_call(:_julia_rewrap, name, row)))))
        elseif x.head === :kw
            return Expr(:kw, x.args[1], recur(x.args[2]))
        elseif x.head === :parameters
            # `(; r)` is `(; r = r)`.
            return Expr(:parameters, map(a -> recur(a) === a ? a : a isa Symbol ? Expr(:kw, a, recur(a)) : recur(a), x.args)...)
        elseif x.head === :->
            return Expr(:->, x.args[1], inside(x.args[2],
                Symbol[n for n in map(_julia_arg_name, Meta.isexpr(x.args[1], :tuple) ? x.args[1].args : (x.args[1],)) if n isa Symbol], true))
        elseif x.head === :for && !isnothing((live = _deffun_julia_source_live_loop(x, names);))
            return recur(live)
        elseif x.head in (:let, :for)
            header, inner, checks, here = Any[], (; names..., plain=false, summed=false), Any[], Symbol[]
            for s in _block_statements(x.args[1])
                # Each name is bound before the next value is read.
                value = Meta.isexpr(s, :(=)) ? _deffun_julia_source_places(s.args[2], inner) : nothing
                if x.head === :for && !isnothing(value)
                    checked = entries_of(s.args[2], value)
                    # ReactiveKernels reads an array again in each round only where the loop
                    # names it, so the check of a name comes before the loop.
                    value isa Symbol && checked !== value && !(value in here) ? push!(checks, checked) : (value = checked)
                end
                push!(header, isnothing(value) ? s : Expr(:(=), s.args[1], value))
                append!(here, bound((s,)))
                inner = _deffun_julia_source_shadow(inner, bound((s,)))
            end
            block = Expr(x.head, length(header) == 1 ? only(header) : Expr(:block, header...), _deffun_julia_source_places(x.args[2], inner))
            return isempty(checks) ? block : Expr(:block, checks..., block)
        elseif x.head === :generator
            specs = mapreduce(a -> Meta.isexpr(a, :filter) ? a.args[2:end] : Any[a], vcat, x.args[2:end]; init=Any[])
            return Expr(:generator, inside(x.args[1], bound(specs)), map(x.args[2:end]) do a
                Meta.isexpr(a, :filter) ? Expr(:filter, inside(a.args[1], bound(specs)), map(spec, a.args[2:end])...) : spec(a)
            end...)
        elseif x.head in (:local, :global)
            return Expr(x.head, map(a -> a isa Symbol ? a : recur(a), x.args)...)
        elseif x.head === :tuple
            return Expr(:tuple, map(same, x.args)...)
        elseif x.head === :vect && _deffun_julia_plain_args(x.args)
            return Expr(:vect, map(names.plain ? operand : recur, x.args)...)
        elseif x.head in (:if, :elseif)
            return Expr(x.head, recur(x.args[1]), map(same, x.args[2:end])...)
        elseif x.head === :block && names.plain && !isempty(x.args)
            return Expr(:block, map(recur, x.args[1:end-1])..., same(x.args[end]))
        elseif x.head === :call && x.args[1] in _DEFFUN_JULIA_UNORIENTED && _deffun_julia_own_call(x.args[1], names)
            # The matrix that stands for an array of vectors has another `length`, but the same sum.
            certain(a) = a in names.dense || _deffun_julia_orientation(a, names) in (:row, :column)
            f = x.args[1] !== :length || all(certain, x.args[2:end]) ? x.args[1] : GlobalRef(StanBlocks, :_julia_source_length)
            return Expr(:call, f, map(a -> a isa Symbol && a in names.untyped ? a :
                _deffun_julia_source_places(a, (; names..., plain=true, summed=true)), x.args[2:end])...)
        elseif names.plain && !isnothing(_deffun_julia_elementwise_args(x, names))
            args = map(operand, _deffun_julia_elementwise_args(x, names))
            return x.head === :. ? Expr(:., x.args[1] isa Symbol ? x.args[1] : recur(x.args[1]), Expr(:tuple, args...)) :
                Expr(:call, x.args[1], args...)
        elseif names.rows && x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple) &&
                _deffun_julia_plain_args(x.args[2].args)
            return _deffun_julia_source_call(:_julia_broadcast, recur(x.args[1]),
                map(a -> _deffun_julia_source_argument(nothing, 0, a, recur(a), names), x.args[2].args)...)
        elseif x.head === :call && x.args[1] isa Symbol
            f, args = x.args[1], x.args[2:end]
            # Its closures are part of the body. Any other function has to know that an
            # argument is an array of vectors, and is refused one where it does not.
            # Stan has no operators for arrays.
            (haskey(names.closures, f) || Base.isoperator(f) || !(f in names.locals) && !_deffun_julia_generic_call(f, names)) &&
                return Expr(:call, f, map(recur, args)...)
            classes = _deffun_julia_classes(args, names)
            f in names.locals && return Expr(:call, f, map(a -> _deffun_julia_source_argument(nothing, 0, a, recur(a), names), args)...)
            return Expr(:call, f, map(enumerate(args)) do (i, a)
                untyped = a isa Symbol && a in names.untyped
                untyped || _deffun_julia_guarded(_deffun_julia_kind(a, names)) || return recur(a)
                least = isnothing(classes) ? 2 : _deffun_julia_source_takes(f, i, classes, names)
                before = untyped ? get(names.assumed, a, nothing) : nothing
                value = recur(a)
                if untyped
                    # Handed on, the argument is what the other function takes it for.
                    isnothing(before) ? delete!(names.assumed, a) : (names.assumed[a] = before)
                    least == 0 || takes(a, abs(least))
                end
                # A copy is what `a` is (`_deffun_julia_kind`).
                least == 0 || f in (:copy, :identity) ? value :
                    _deffun_julia_source_argument(least < 0 ? f : nothing, i, a, value, names, abs(least))
            end...)
        elseif x.head === :call
            return Expr(:call, recur(x.args[1]), map(a -> _deffun_julia_source_argument(nothing, 0, a, recur(a), names), x.args[2:end])...)
        end
        Expr(x.head, map(recur, x.args)...)
    end
    # A loop over the entry `a[i]` of an array of vectors, whose body writes into `a`, or
    # `nothing` for any other. The recorded source holds `a` as a matrix, where `a[i]` is a new
    # vector, so each round reads its number from `a`, as in Julia and Stan (todo 1q36p6t).
    _deffun_julia_source_live_loop(x, names) = begin
        changed = _changed_names!(_no_changes(), x.args[2])
        isempty(changed.written) && return nothing
        specs = _block_statements(x.args[1])
        held, entry, mixed = Any[], Any[], Any[]
        live(target, source) = begin
            if Meta.isexpr(source, :call) && source.args[1] === :enumerate && Meta.isexpr(target, :tuple, 2) && length(source.args) == 2
                t, c = live(target.args[2], source.args[2])
                return Expr(:tuple, target.args[1], t), Expr(:call, :enumerate, c)
            elseif Meta.isexpr(source, :call) && source.args[1] === :zip && Meta.isexpr(target, :tuple, length(source.args) - 1)
                parts = map(live, target.args, source.args[2:end])
                return Expr(:tuple, map(first, parts)...), Expr(:call, :zip, map(last, parts)...)
            end
            copied = Meta.isexpr(source, :call, 2) && source == :($stan._julia_source_copy($(source.args[2])))
            a = copied ? source.args[2] : source
            Meta.isexpr(a, :ref) && a.args[1] isa Symbol && a.args[1] in changed.written && !(a.args[1] in changed.assigned) &&
                all(i -> _deffun_julia_index_class(i, names) in (:one, nothing), a.args[2:end]) && _deffun_julia_source_kind(a.args[1], names) === :array ||
                return target, source
            entry_of = _entry_changes(changed, a)
            entry_of.stored && !entry_of.written && return target, source
            entry_of.stored && (push!(mixed, _deffun_julia_source_call(:_julia_source_mixed, a)); return target, source)
            index = map(a.args[2:end]) do i
                isdisjoint(_syntax_names(i), union(changed.assigned, changed.written)) && return i
                push!(held, :($(gensym(:index)) = $i))
                last(held).args[1]
            end
            at = gensym(:at)
            push!(entry, :($target = $(Expr(:ref, a.args[1], index..., at))))
            at, :(1:$(_deffun_julia_source_call(:_julia_source_rounds, a)))
        end
        for (i, s) in enumerate(specs)
            Meta.isexpr(s, :(=), 2) || continue
            target, source = live(s.args...)
            isempty(mixed) || return _loop_over(specs[1:i-1], Expr(:block, first(mixed)))
            isempty(entry) && continue
            # What comes before and after it in `for i in 1:n, m in a[i], ...` are loops of their
            # own. A `break` in such a loop is written out already (`_joint_loops`).
            loop = Expr(:block, held..., _loop_over([:($target = $source)], Expr(:block, entry..., _loop_over(specs[i+1:end], x.args[2]))))
            return _loop_over(specs[1:i-1], loop)
        end
        nothing
    end
    _loop_over(specs, body) = isempty(specs) ? body : Expr(:for, length(specs) == 1 ? only(specs) : Expr(:block, specs...), body)
    # `yes` of the first type in `cases` that `base` has, and `other` for none of them.
    _deffun_julia_source_cases(base, other, cases...) =
        foldr(((T, yes), no) -> Expr(:if, _deffun_julia_source_isa(base, T), yes, no), cases; init=other)
    # Functions that give the same for a row as for the vector of its entries.
    const _DEFFUN_JULIA_UNORIENTED = (:sum, :prod, :mean, :sd, :variance, :log_sum_exp, :dot_product, :dot_self,
        :num_elements, :length, :to_vector, :to_row_vector, :to_array_1d)
    # Whether `f` is that function, and not one of the body or of its module.
    _deffun_julia_own_call(f, names) = f isa Symbol && !(f in names.locals) &&
        (!_deffun_julia_generic_call(f, names) || !_module_binds(names.def_mod, f) ||
            isdefined(Base, f) && _module_global(names.def_mod, f) === getglobal(Base, f))
    # What the body tells about its names, from everything it binds to each of them:
    # `containers`, the tuples and literals, whose entries can be rows, and `orientations`.
    _deffun_julia_source_facts(body, names) = begin
        row_vectors, vectors, bound = _around(names.row_vectors), Set{Symbol}(), OrderedDict{Symbol,Vector{Any}}()
        _deffun_julia_vectors!(row_vectors, vectors, body)
        inner = Set{Symbol}()
        _deffun_julia_bound_values!(bound, body, inner)
        containers, orientations = _around(names.containers), _around(names.orientations)
        # A name of an outer scope, or an argument, has a value from there as well, and one
        # that a closure binds can change at an unknown time.
        foreach(name -> (name in names.scope || name in inner) && push!(bound[name], nothing), keys(bound))
        names = (; names..., row_vectors, containers, orientations, scope=_around(names.scope, Set{Symbol}(keys(bound))),
            judged=IdDict{Any,Any}())
        _settle_in_order(bound) do name, values
            empty!(names.judged)
            before = (name in containers, haskey(orientations, name), get(orientations, name, nothing))
            any(a -> _deffun_julia_holds_entries(a, names), values) && push!(containers, name)
            if !(name in vectors || name in row_vectors)
                # What the first value tells holds for the others, as for `s + x` after `s = 0.0`.
                orientations[name] = nothing in values ? nothing : _deffun_julia_orientation(first(values), names)
                all(a -> _deffun_julia_orientation(a, names) == orientations[name], values) || (orientations[name] = nothing)
            end
            before != (name in containers, haskey(orientations, name), get(orientations, name, nothing))
        end
        empty!(names.judged)
        names
    end
    # `look(name, values)` at each name of `bound` after the names that its `values` mention, so that once is
    # enough. Where names depend on each other, those that mention one are looked at again when `look` tells that
    # it has changed. Rounds over all names until nothing changes would need one for each name of a chain.
    _settle_in_order(look, bound) = begin
        order, place, users = Symbol[], Dict{Symbol,Int}(), Dict{Symbol,Vector{Symbol}}()
        visit(name) = begin
            place[name] = 0
            for n in _syntax_names(Expr(:block, bound[name]...))
                haskey(bound, n) || continue
                push!(get!(Vector{Symbol}, users, n), name)
                haskey(place, n) || visit(n)
            end
            push!(order, name)
            place[name] = length(order)
        end
        foreach(name -> haskey(place, name) || visit(name), keys(bound))
        left, waiting, looks = BinaryMinHeap(collect(eachindex(order))), trues(length(order)), zeros(Int, length(order))
        while !isempty(left)
            i = pop!(left)
            waiting[i] = false
            look(order[i], bound[order[i]]) && (looks[i] += 1) <= length(order) || continue
            for j in (place[n] for n in get(users, order[i], ()))
                waiting[j] || (waiting[j] = true; push!(left, j))
            end
        end
    end
    # The results of a body (`_deffun_julia_mark_results`).
    _deffun_julia_results!(out, x) = out
    _deffun_julia_results!(out, x::Expr) = begin
        x.head === :__deffun_julia_result__ ? push!(out, x.args[1]) : foreach(a -> _deffun_julia_results!(out, a), x.args)
        out
    end
    # The facts inside a scope that binds the names `bound` anew.
    _deffun_julia_source_shadow(names, bound) = begin
        hidden = Set{Symbol}(bound)
        without(all) = _around(all, empty(all.here), hidden)
        (; names..., orientations=_around(names.orientations, Dict{Symbol,Any}(name => nothing for name in bound)), judged=IdDict{Any,Any}(),
            scope=without(names.scope), row_vectors=without(names.row_vectors), ranks=without(names.ranks), numbers=without(names.numbers),
            dense=without(names.dense))
    end
    # The values a body binds to each name, and `nothing` for one that is not written there.
    # `inner` collects those that closures bind.
    _deffun_julia_bound_values!(bound, x, inner) = nothing
    _deffun_julia_bound_values!(bound, x::Expr, inner) = begin
        bind(name, value) = name isa Symbol && push!(get!(Vector{Any}, bound, name), value)
        opaque(a) = foreach(name -> bind(name, nothing), _deffun_julia_targets(a))
        if x.head in (:->, :function, :do)
            # What a closure binds is its own, or changes a local at an unknown time.
            own = Dict{Symbol,Vector{Any}}()
            foreach(a -> _deffun_julia_bound_values!(own, a, inner), x.args)
            union!(inner, keys(own))
            return nothing
        elseif Meta.isexpr(x, :(=), 2)
            target, value = x.args
            while Meta.isexpr(value, :(=), 2)
                value = value.args[2]
            end
            Meta.isexpr(target, :(::), 2) && (target = target.args[1])
            if Meta.isexpr(target, :tuple)
                parts = target.args
                paired = Meta.isexpr(value, :tuple) && length(value.args) == length(parts) &&
                    _deffun_julia_plain_args(value.args) && all(a -> a isa Symbol, parts)
                paired ? foreach(bind, parts, value.args) :
                    foreach(name -> bind(name, Expr(:__deffun_julia_part__, value)), _deffun_julia_targets(target))
            else
                bind(target, value)
            end
        elseif endswith(string(x.head), "=") && length(x.args) == 2 && x.args[1] isa Symbol
            bind(x.args[1], _deffun_julia_updated(x))
        elseif x.head === :for
            foreach(s -> Meta.isexpr(s, :(=)) && opaque(s.args[1]), _block_statements(x.args[1]))
        end
        foreach(a -> _deffun_julia_bound_values!(bound, a, inner), x.args)
    end
    # The value `name op= value` gives.
    _deffun_julia_updated(x) = begin
        name, value = x.args
        op = Symbol(chop(string(x.head)))
        op === :. ? value : Expr(:call, op, name, value)
    end
    # The values an expression can have, by its branches.
    _deffun_julia_outcomes(x) = Any[x]
    _deffun_julia_outcomes(x::Expr) = x.head in (:if, :elseif) ? mapreduce(_deffun_julia_outcomes, vcat, x.args[2:end]) :
        x.head === :block && !isempty(x.args) ? _deffun_julia_outcomes(x.args[end]) : Any[x]
    # Whether a value is a tuple or a literal, or a part of one.
    _deffun_julia_holds_entries(x, names) = x isa Symbol && x in names.containers
    _deffun_julia_holds_entries(x::Expr, names) = x.head in (:tuple, :vect) ||
        x.head in (:ref, :., :__deffun_julia_part__) && _deffun_julia_holds_entries(x.args[1], names) ||
        x.head in (:if, :elseif, :block) && any(a -> _deffun_julia_holds_entries(a, names), _deffun_julia_outcomes(x))
    # Whether a value is an array of vectors. The recorded source allocates one as a matrix,
    # so its type does not tell, while `A[1]` is a row of a matrix and a vector of such an
    # array. `nothing` for a value whose type does tell, or that has one dimension, `:matrix`
    # for one that is no such array, `:array` for one that is, `:numbers` for an array of
    # numbers, which has no rows either but is a matrix in Julia too, `:unsure` where it can be
    # either, and an expression with the functions to be looked at when ReactiveKernels
    # translates (`_deffun_julia_pending`). What the analysis does not know is `:unsure`.
    #
    # All scopes of a body are taken together, by name: a name that is a matrix in one place
    # and an array in another is `:unsure` in both. An argument without a type counts as a
    # matrix, and callers refuse to pass anything else (`_deffun_julia_source_argument`).
    # A block without any such array (`names.peers.arrays`) needs none of this.
    _deffun_julia_kind(x, names) = nothing
    _deffun_julia_kind(x::Symbol, names) = !names.peers.arrays ? nothing : haskey(names.kinds, x) ? names.kinds[x] :
        haskey(names.closures, x) || x in names.integers || x in names.numbers || x in (:(:), :end, :begin) ? nothing :
        x in names.locals ? :unsure : :matrix
    _deffun_julia_kind(x::Expr, names) = begin
        names.peers.arrays || return nothing
        same(a) = _deffun_julia_kind(a, names)
        # What a value made from these is, unless it is known better.
        # Stan has no arithmetic of arrays, so what comes from an array of numbers is an entry
        # there. Each part is looked at once, because expressions can be deep.
        made(args, other=:matrix; arithmetic=false) = begin
            kinds = Any[same(a) for a in args]
            arithmetic && filter!(!=(:numbers), kinds)
            kind = foldl(_deffun_julia_merged_kind, kinds; init=nothing)
            kind === :numbers ? kind : _deffun_julia_ambiguous(kind) ? :unsure : isnothing(kind) ? other : kind
        end
        x.head in (:quote, :inert, :line, :->, :function, :do) && return nothing
        x.head === :__deffun_julia_declared__ && return x.args[1]
        x.head in (:__deffun_julia_part__, :__deffun_julia_result__, :return, :kw, :...) && return isempty(x.args) ? nothing : same(x.args[end])
        x.head in (:if, :elseif, :block) && return _deffun_julia_joined_kind(filter(a -> a !== x, _deffun_julia_outcomes(x)), names)
        x.head in (:let, :(=), :local) && return isempty(x.args) ? nothing : same(x.args[end])
        x.head in (:for, :while) && return nothing
        x.head in (:tuple, :parameters) && return _deffun_julia_joined_kind(x.args, names)
        x.head in (:&&, :||, :comparison) && return nothing
        if x.head === :ref
            kind = same(x.args[1])
            _deffun_julia_ambiguous(kind) || return kind
            # An entry of an array of vectors is a vector, and one of an array of numbers is
            # a number or an array with one dimension.
            owner, indices = _deffun_julia_write_root(x), _deffun_julia_all_indices(x)
            n = owner isa Symbol ? get(names.depths, owner, 0) : 0
            n == 0 && (n = kind === :numbers ? 3 : typemax(Int))
            return length(indices) >= n - 1 && all(i -> _deffun_julia_index_class(i, names) === :one, indices) ? nothing : kind
        end
        x.head === :. && return Meta.isexpr(x.args[2], :tuple) ? made(x.args[2].args) : same(x.args[1])
        # The type of a comprehension or a literal tells what it holds, unless that is such an array.
        x.head === :vect && return made(x.args, nothing)
        x.head === :comprehension && return same(x.args[1])
        x.head === :generator && return made(x.args[1:1], nothing)
        x.head === :call || return made(x.args)
        f, args = x.args[1], x.args[2:end]
        haskey(names.closures, f) && return _deffun_julia_joined_kind(
            mapreduce(((_, body),) -> _deffun_julia_closure_results!(Any[body], body), vcat, names.closures[f]), names)
        if !(f isa Symbol) || f in names.locals
            # A function the body is given, or one of another module.
            f in names.parameters && return Expr(:__deffun_julia_pending__, f)
            g = _deffun_julia_qualified(f, names)
            return isnothing(g) || Base.invokelatest(_julia_source_gives_array, g) ? :unsure : made(args)
        end
        f === :(:) && return nothing
        f in _DEFFUN_JULIA_UNORIENTED && _deffun_julia_own_call(f, names) && return nothing
        f === :append_array && return _deffun_julia_joined_kind(args, names)
        f in (:head, :tail, :segment, :reverse, :copy, :identity) && !isempty(args) && return same(args[1])
        f === :to_array_2d && return :numbers
        f === :rep_array && return isempty(args) || _deffun_julia_orientation(args[1], names) !== :number ?
            (length(args) > 2 ? :array : :unsure) : length(args) > 2 ? :numbers : nothing
        (f in (:+, :-, Symbol(".+"), Symbol(".-"), Symbol(".*"), Symbol("./"), Symbol(".^")) ||
            f in (:*, :/) && count(a -> !(a isa Number) && !(a in names.integers || a in names.numbers), args) < 2) &&
            return made(args, nothing; arithmetic=true)
        (f in (:rep_matrix, :to_matrix, :append_row, :append_col, :diag_matrix, :identity_matrix, :cov_exp_quad) ||
            startswith(string(f), "gp_") && endswith(string(f), "_cov")) && return :matrix
        !Base.isoperator(f) && _deffun_julia_generic_call(f, names) && _deffun_julia_function(f, names) ||
            return made(args; arithmetic=Base.isoperator(f))
        foldl(_deffun_julia_merged_kind, _deffun_julia_result_kinds(f, args, names); init=nothing)
    end
    _deffun_julia_joined_kind(args, names) = foldl((kind, a) -> _deffun_julia_merged_kind(kind, _deffun_julia_kind(a, names)), args; init=nothing)
    # The number of dimensions of such an array, or 0 where it is not known.
    _deffun_julia_dims(x, names) = 0
    _deffun_julia_dims(x::Symbol, names) = get(names.depths, x, 0)
    _deffun_julia_dims(x::Expr, names) = begin
        x.head === :__deffun_julia_declared__ && return x.args[2]
        x.head === :call && x.args[1] isa Symbol || return 0
        f, args = x.args[1], x.args[2:end]
        haskey(names.closures, f) || f in names.locals ? 0 :
            f === :to_array_2d ? 2 :
            f === :rep_array ? (_deffun_julia_plain_args(args) && _deffun_julia_kind(x, names) === :numbers ? length(args) - 1 : 0) :
            !Base.isoperator(f) && _deffun_julia_generic_call(f, names) && _deffun_julia_function(f, names) ?
                _deffun_julia_result_dims(f, _deffun_julia_classes(args, names), names) : 0
    end
    _deffun_julia_result_dims(f, classes, names) = begin
        dims = Int[method.dims for method in get(names.peers.results, f, ()) if _deffun_julia_selects(method.classes, classes)]
        _module_binds(names.def_mod, f) &&
            append!(dims, Int[isnothing(traits) ? 0 : traits.dims for (_, traits) in _deffun_julia_methods(f, classes, names)])
        !isempty(dims) && allequal(dims) ? dims[1] : 0
    end
    _deffun_julia_ambiguous(kind) = kind in (:array, :numbers, :unsure) || Meta.isexpr(kind, :__deffun_julia_pending__)
    # Whether a function has to know it of an argument.
    _deffun_julia_guarded(kind) = kind !== :numbers && _deffun_julia_ambiguous(kind)
    _deffun_julia_merged_kind(a, b) = a == b || isnothing(b) ? a : isnothing(a) ? b : a === :unsure || b === :unsure ? :unsure :
        a in (:array, :numbers) && b in (:array, :numbers) ? :array :
        !(a isa Expr) && !(b isa Expr) ? :unsure : begin
            parts = union(a isa Expr ? a.args : Any[QuoteNode(a)], b isa Expr ? b.args : Any[QuoteNode(b)])
            kinds = filter(p -> p isa QuoteNode, parts)
            # A function that turns out to give an array, beside a matrix, is `:unsure` as well.
            length(kinds) > 1 || !(kinds in ([], [QuoteNode(:matrix)])) ? :unsure : Expr(:__deffun_julia_pending__, parts...)
        end
    # `Val(kind)`, and the functions whose results are still to be looked at.
    _deffun_julia_kind_value(kind) = :($Val{$(QuoteNode(kind in (:array, :unsure) ? kind : :value))}())
    _deffun_julia_pending(kind) = Meta.isexpr(kind, :__deffun_julia_pending__) ? filter(p -> !(p isa QuoteNode), kind.args) : Any[]
    _deffun_julia_all_indices(x) = reduce(vcat, _deffun_julia_brackets(x); init=Any[])
    # Everything a closure returns.
    _deffun_julia_closure_results!(out, x) = out
    _deffun_julia_closure_results!(out, x::Expr) = begin
        x.head === :return && append!(out, x.args)
        x.head in (:->, :function, :do) || foreach(a -> _deffun_julia_closure_results!(out, a), x.args)
        out
    end
    # The kind and the number of dimensions of a declared type, and whether it is one array of
    # numbers in Julia too (`names.dense`), or `nothing` for a type that does not tell.
    _deffun_julia_declared_kind(t) = begin
        t isa Union{Symbol,Expr} || return nothing
        ct, dims = _deffun_julia_local_type(t)
        ct isa Symbol || return nothing
        n = max(length(dims), _julia_matrix_type(ct) ? 2 : 0)
        given(kind) = Expr(:__deffun_julia_declared__, kind, n, _julia_matrix_type(ct) || ct in (:real, :int, :complex))
        _julia_matrix_type(ct) || ct === :row_vector && n > 1 ? given(:matrix) :
            ct in (:real, :int, :complex) ? given(n > 1 ? :numbers : nothing) :
            _julia_vector_type(ct) || ct === :anything && n > 1 ? given(n > 1 ? :array : nothing) : nothing
    end
    # The number of dimensions, or 0 where it is not certain: an array of `anything` can
    # hold arrays.
    _deffun_julia_declared_dims(t) = begin
        kind = _deffun_julia_declared_kind(t)
        isnothing(kind) || first(_deffun_julia_local_type(t)) === :anything ? 0 : kind.args[2]
    end
    # Everything that gives a name its value, in all scopes of a body: `given`, by name, and
    # `closures`, the parameters and the body of those bound to a name. `declared` are the
    # names whose type tells instead.
    _deffun_julia_given!(out, x, declared=Set{Symbol}()) = nothing
    _deffun_julia_given!(out, x::Expr, declared=_deffun_julia_declared_names!(Set{Symbol}(), x)) = begin
        give(name, value) = name isa Symbol && push!(get!(Vector{Any}, out.given, name), value)
        part(value) = Expr(:__deffun_julia_part__, value)
        spread(target, value) = target isa Symbol ? give(target, value) :
            Meta.isexpr(target, :(::)) ? spread(target.args[1], value) :
            foreach(name -> give(name, part(value)), _deffun_julia_targets(target))
        x.head in (:quote, :inert) && return nothing
        closure = _deffun_julia_closure(x)
        if !isnothing(closure)
            name, params, body = closure
            isnothing(name) || push!(get!(Vector{Any}, out.closures, name), (params, body))
            names = Symbol[n for p in params for n in _deffun_julia_parameter_names(p)]
            # Only a call that the body writes passes a value that is not guarded.
            foreach(n -> give(n, 0), names)
            foreach(p -> Meta.isexpr(p, (:kw, :(=))) && foreach(n -> give(n, p.args[2]), _deffun_julia_parameter_names(p)), params)
            # What it gives a name of the code around it does not have the type declared there:
            # in Stan that is a variable of its own.
            return _deffun_julia_given!(out, body, _deffun_julia_declared_names!(Set{Symbol}(), body))
        elseif x.head === :call && x.args[1] isa Symbol
            push!(get!(Vector{Any}, out.calls, x.args[1]), x.args[2:end])
        elseif Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol
            kind = _deffun_julia_declared_kind(x.args[2])
            isnothing(kind) || give(x.args[1], kind)
        elseif x.head in (:for, :let, :generator, :filter)
            specs = x.head in (:for, :let) ? _block_statements(x.args[1]) : x.args[2:end]
            for s in specs
                Meta.isexpr(s, :(=)) && isnothing(_deffun_julia_closure(s)) && spread(s.args[1], x.head === :let ? s.args[2] : part(s.args[2]))
            end
        elseif endswith(string(x.head), "=") && length(x.args) == 2 && !(x.head in (:(==), :!=, :<=, :>=))
            target, value = x.args
            while Meta.isexpr(value, :(=), 2)
                value = value.args[2]
            end
            typed = Meta.isexpr(target, :(::), 2) && !isnothing(_deffun_julia_declared_kind(target.args[2]))
            owner = Meta.isexpr(target, :(::), 2) ? target.args[1] : _deffun_julia_write_root(target)
            # A Julia local with a declared type can still be given a value of another one.
            typed || x.head !== :(=) || foreach(name -> name isa Symbol && push!(out.again, name),
                Meta.isexpr(target, (:tuple, :parameters)) ? _deffun_julia_targets(target) : (target,))
            if typed || owner in declared
            elseif target isa Symbol
                give(target, x.head === :(=) ? value : _deffun_julia_updated(x))
            elseif Meta.isexpr(target, :tuple) && Meta.isexpr(value, :tuple) && length(value.args) == length(target.args) &&
                    _deffun_julia_plain_args(value.args) && all(a -> a isa Symbol, target.args)
                foreach((name, v) -> name in declared || give(name, v), target.args, value.args)
            elseif Meta.isexpr(target, (:tuple, :parameters))
                foreach(name -> name isa Symbol ? name in declared || give(name, part(value)) : give(_deffun_julia_write_root(name), part(value)),
                    _deffun_julia_targets(target))
            else
                give(owner, Expr(:__deffun_julia_part__, :entry, value))
            end
        end
        foreach(a -> _deffun_julia_given!(out, a, declared), x.args)
    end
    # The names whose declared type tells what they hold, in this scope and not in its closures.
    _deffun_julia_declared_names!(out, x) = out
    _deffun_julia_declared_names!(out, x::Expr) = begin
        Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol && !isnothing(_deffun_julia_declared_kind(x.args[2])) && push!(out, x.args[1])
        isnothing(_deffun_julia_closure(x)) && foreach(a -> _deffun_julia_declared_names!(out, a), x.args)
        out
    end
    # `(name, parameters, body)` of a function that `x` defines, with `nothing` for no name.
    _deffun_julia_closure(x) = nothing
    _deffun_julia_closure(x::Expr) = begin
        params(a) = Meta.isexpr(a, :tuple) ? a.args : Any[a]
        signature(a) = Meta.isexpr(a, (:(::), :where)) ? signature(a.args[1]) : a
        x.head === :-> && return (nothing, params(x.args[1]), x.args[2])
        x.head === :(=) && length(x.args) == 2 && x.args[1] isa Symbol && Meta.isexpr(x.args[2], :->) &&
            return (x.args[1], params(x.args[2].args[1]), x.args[2].args[2])
        (x.head === :(=) || x.head === :function) && length(x.args) == 2 || return nothing
        call = signature(x.args[1])
        Meta.isexpr(call, :call) ? (call.args[1] isa Symbol ? call.args[1] : nothing, call.args[2:end], x.args[2]) :
            x.head === :function ? (nothing, params(call), x.args[2]) : nothing
    end
    _deffun_julia_parameter_names(p) = p isa Symbol ? Symbol[p] : Meta.isexpr(p, (:(::), :kw, :(=), :...)) ?
        _deffun_julia_parameter_names(p.args[1]) : Meta.isexpr(p, (:tuple, :parameters)) ?
        Symbol[n for a in p.args for n in _deffun_julia_parameter_names(a)] : Symbol[]
    # The kinds of all names of a body (`_deffun_julia_kind`), from those of its arguments.
    _deffun_julia_source_kinds(body, names, arguments) = begin
        out = (; given=Dict{Symbol,Vector{Any}}(), closures=Dict{Symbol,Vector{Any}}(), calls=Dict{Symbol,Vector{Any}}(),
            again=Set{Symbol}())
        _deffun_julia_given!(out, body)
        # A name that is bound to something else as well is any function.
        closures = filter(((name, _),) -> !haskey(out.given, name) && !haskey(arguments, name), out.closures)
        for (name, methods) in closures, (params, _) in methods, args in get(out.calls, name, Any[])
            paired = _deffun_julia_plain_args(args) && length(args) == length(params) &&
                !any(p -> Meta.isexpr(p, (:kw, :(=), :..., :parameters)), params)
            for (i, p) in enumerate(params), n in _deffun_julia_parameter_names(p)
                append!(get!(Vector{Any}, out.given, n), paired ? args[i:i] : args)
            end
        end
        kinds, depths = Dict{Symbol,Any}(arguments), Dict{Symbol,Int}()
        parameters = filter(name -> !haskey(out.given, name) && !haskey(out.closures, name), keys(arguments))
        foreach(name -> get!(kinds, name, nothing), keys(out.given))
        foreach(name -> haskey(names.known_dims, name) && (depths[name] = names.known_dims[name]), parameters)
        for (name, values) in out.given
            all(v -> Meta.isexpr(v, :__deffun_julia_declared__), values) && !haskey(arguments, name) || continue
            allequal(map(v -> v.args[2], values)) && (depths[name] = values[1].args[2])
            all(v -> v.args[3], values) && !(name in out.again) && push!(names.dense, name)
        end
        names = (; names..., kinds, depths, closures, parameters)
        names.peers.arrays || return names
        first_kinds, declared = copy(kinds), length(depths)
        _deffun_julia_settle_kinds!(names, out.given)
        # These kinds tell which methods a call can select, and so the dimensions of its
        # result. With those, more of its entries are known to be vectors or numbers.
        while true
            before = length(depths)
            for (name, values) in out.given
                haskey(depths, name) && continue
                # A write into an entry leaves them as they are.
                dims = Int[_deffun_julia_dims(v, names) for v in values if !(Meta.isexpr(v, :__deffun_julia_part__) && length(v.args) > 1)]
                haskey(arguments, name) && push!(dims, get(names.known_dims, name, 0))
                !isempty(dims) && allequal(dims) && dims[1] > 0 && (depths[name] = dims[1])
            end
            before == length(depths) && break
        end
        length(depths) > declared && _deffun_julia_settle_kinds!(names, out.given, first_kinds)
        names
    end
    _deffun_julia_settle_kinds!(names, given, from=names.kinds) = begin
        merge!(names.kinds, from)
        while true
            empty!(names.judged)
            before = copy(names.kinds)
            for (name, values) in given
                names.kinds[name] = _deffun_julia_merged_kind(names.kinds[name], _deffun_julia_joined_kind(values, names))
            end
            before == names.kinds && return nothing
        end
    end
    # Whether `f` is a function that `@juliacompat` defines or can still define.
    _deffun_julia_function(f::Symbol, names) = get!(names.functions, f) do
        haskey(names.peers.results, f) || !_module_binds(names.def_mod, f) ||
            Base.invokelatest(_julia_source_recorded, _module_global(names.def_mod, f))
    end
    # What the methods of `f` that these arguments can select give.
    _deffun_julia_result_kinds(f, args, names) = begin
        classes = _deffun_julia_classes(args, names)
        kinds = _deffun_julia_method_kinds(f, classes, names)
        # The results of functions that the call passes.
        found = _module_binds(names.def_mod, f) ? _deffun_julia_methods(f, classes, names) : Any[]
        for i in Int[i for (_, traits) in found if !isnothing(traits) for i in traits.of]
            a = isnothing(classes) ? nothing : args[i]
            push!(kinds, a isa Symbol && (haskey(names.closures, a) || a in names.parameters || !(a in names.locals)) ?
                _deffun_julia_kind(Expr(:call, a, Expr(:..., :_)), names) : :unsure)
        end
        kinds
    end
    _deffun_julia_classes(args, names) = _deffun_julia_plain_args(args) ? Any[_deffun_julia_class(a, names) for a in args] : nothing
    _deffun_julia_method_kinds(f, classes, names) = begin
        kinds = Any[]
        for method in get(names.peers.results, f, ())
            _deffun_julia_selects(method.classes, classes) || continue
            push!(kinds, method.kind === :unknown ? Expr(:__deffun_julia_pending__, f) : method.kind === :row ? nothing : method.kind)
        end
        _module_binds(names.def_mod, f) || return isempty(kinds) ? Any[Expr(:__deffun_julia_pending__, f)] : kinds
        for (_, traits) in _deffun_julia_methods(f, classes, names)
            given = isnothing(traits) ? () : _julia_source_given(traits)
            push!(kinds, !isnothing(traits) && !isnothing(traits.kind) ? traits.kind :
                isnothing(given) ? Expr(:__deffun_julia_pending__, f) :
                any(g -> Base.invokelatest(_julia_source_gives_array, g), given) ? :unsure : :matrix)
        end
        # A method that is still to be defined.
        isempty(kinds) ? Any[Expr(:__deffun_julia_pending__, f)] : kinds
    end
    # From how many dimensions on `f` mistakes an array of vectors, its `i`th argument, for a
    # matrix: 0 for never, and a negative number where that is known at translation only.
    _deffun_julia_source_takes(f, i, classes, names) = begin
        peers = filter(method -> _deffun_julia_selects(method.classes, classes), get(names.peers.results, f, []))
        any(method -> isnothing(method.classes) || !(method.classes[i] in (Number, AbstractArray{<:Any,1})), peers) && return -2
        _module_binds(names.def_mod, f) || return isempty(peers) ? -2 : 0
        f in (:size, :axes) && return length(classes) == 2 ? 0 : 2
        _deffun_julia_function(f, names) || return 2
        found = _deffun_julia_methods(f, classes, names)
        any(((m, _),) -> any(n -> _julia_source_diverts(m, i, Array{Float64,n}), 2:4), found) && return -2
        known = get(() -> Dict{Any,Int}(), names, :handed)
        least = Int[_deffun_julia_handed(m, i, known) for (m, _) in found]
        for (_, traits) in found
            !isnothing(traits) && i in eachindex(traits.takes) || continue
            others, given = traits.with_numbers[i]
            push!(least, all(j -> get(classes, j, nothing) === Number, given) ? others : traits.takes[i])
        end
        _julia_source_least(least)
    end
    # The methods of `f` that arguments of these classes can select, with their traits.
    _deffun_julia_methods(f, classes, names) = begin
        g = _module_global(names.def_mod, f)
        traits = Base.invokelatest(_julia_source_all_traits, Core.Typeof(g))
        out = Any[]
        for m in Base.invokelatest(methods, g)
            sig = Base.unwrap_unionall(m.sig)
            T = Base.rewrap_unionall(Tuple{sig.parameters[2:end]...}, m.sig)
            isnothing(classes) || m.isva || length(classes) == length(sig.parameters) - 1 && all(enumerate(classes)) do (i, class)
                isnothing(class) || typeintersect(Base.rewrap_unionall(sig.parameters[i+1], m.sig), class) !== Union{}
            end || continue
            # A method that default values give has fewer arguments than its traits.
            n = length(sig.parameters) - 1
            i = findfirst(traits) do (given, _)
                own = Base.unwrap_unionall(given)
                length(own.parameters) >= n && (T == given || length(own.parameters) > n &&
                    T == Base.rewrap_unionall(Tuple{own.parameters[1:n]...}, given))
            end
            push!(out, (m, isnothing(i) ? nothing : last(traits[i])))
        end
        out
    end
    # The function `A.B.f` names, or `nothing`.
    _deffun_julia_qualified(x, names) = begin
        path = Any[]
        while Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
            pushfirst!(path, x.args[2].value)
            x = x.args[1]
        end
        !isempty(path) && x isa Symbol && !(x in names.locals) || return nothing
        foldl((m, name) -> m isa Module && isdefined(m, name) ? getglobal(m, name) : nothing, pushfirst!(path, x); init=names.def_mod)
    end
    # The type an argument has for certain, or `nothing`, and whether a method takes it.
    _deffun_julia_class(a, names) = begin
        # The type of an array of vectors is another one in Julia.
        kind = _deffun_julia_kind(a, names)
        _deffun_julia_ambiguous(kind) && kind !== :numbers && return nothing
        rank = a isa Symbol ? get(names.ranks, a, 0) : 0
        rank > 0 && return AbstractArray{<:Any,rank}
        orientation = _deffun_julia_orientation(a, names)
        orientation === :number ? Number : orientation === :column ? AbstractVector : orientation === :matrix ? AbstractMatrix : nothing
    end
    _deffun_julia_selects(method, given) = isnothing(method) || isnothing(given) || length(method) == length(given) &&
        all(((a, b),) -> isnothing(a) || isnothing(b) || typeintersect(a, b) !== Union{}, zip(method, given))
    # `value`, the lowered argument `a`, `i`th one of `f` or of an unknown function
    # (`nothing`), which refuses an array of vectors where the function would mistake it.
    _deffun_julia_source_argument(f, i, a, value, names, least=2) = begin
        a isa Expr && a.head in (:parameters, :kw, :...) && return isempty(a.args) || !names.peers.arrays ? value :
            Expr(a.head, value.args[1:end-1]..., _deffun_julia_source_argument(nothing, 0, a.args[end], value.args[end], names))
        kind = _deffun_julia_kind(a, names)
        _deffun_julia_guarded(kind) && !(_deffun_julia_orientation(a, names) in (:number, :row, :column)) || return value
        _deffun_julia_source_call(:_julia_source_argument, f, :($Val{$(isnothing(f) ? least : i)}()), _deffun_julia_kind_value(kind), value,
            _deffun_julia_pending(kind)...)
    end
    # How a value lies: `:number`, `:row`, `:column`, or `:matrix` for one of two dimensions. Where the body does not tell what a
    # base is, its name and the kinds of its indices, which are the same for the same.
    _deffun_julia_orientation(x, names) = x isa Number ? :number : nothing
    _deffun_julia_orientation(x::Symbol, names) = x in names.integers || x in names.numbers ? :number :
        x in names.row_vectors ? :row : haskey(names.orientations, x) ? names.orientations[x] :
        get(names.ranks, x, 0) == 1 ? :column : _deffun_julia_is_matrix(x, names) ? :matrix : nothing
    _deffun_julia_is_matrix(x, names) = get(names.ranks, x, 0) == 2 && _deffun_julia_source_kind(x, names) === :matrix
    # Each expression is judged once (`names.judged`), also where many contain it.
    _deffun_julia_orientation(x::Expr, names) = get!(() -> _deffun_julia_judge(x, names), names.judged, x)
    _deffun_julia_judge(x, names) = begin
        args = _deffun_julia_elementwise_operands(x, names)
        if !isnothing(args)
            kinds = filter!(!=(:number), Any[_deffun_julia_orientation(a, names) for a in args])
            return isempty(kinds) ? :number : allequal(kinds) ? first(kinds) : nothing
        elseif x.head === :call
            f = x.args[1]
            f in (:to_row_vector, :rep_row_vector, :row) && _deffun_julia_own_call(f, names) && return :row
            f in (:to_vector, :rep_vector) && _deffun_julia_own_call(f, names) && return :column
            f in (:rep_matrix, :identity_matrix, :diag_matrix) && _deffun_julia_own_call(f, names) && return :matrix
            return f in _DEFFUN_JULIA_UNORIENTED && f !== :to_array_1d && _deffun_julia_own_call(f, names) ? :number : nothing
        end
        Meta.isexpr(x, :ref) && length(x.args) >= 2 && x.args[1] isa Symbol && _deffun_julia_plain_args(x.args[2:end]) || return nothing
        root, indices = x.args[1], x.args[2:end]
        classes = Any[something(_deffun_julia_index_class(i, names), Some(i)) for i in indices]
        single, n = all(==(:one), classes), length(indices)
        all(c -> c isa Symbol && c in (:one, :span, :several), classes) || return (root, classes)
        lies = _deffun_julia_orientation(root, names)
        lies in (:row, :column) && return n > 1 ? nothing : single ? :number : lies
        rank, kind = lies === :matrix ? 2 : get(names.ranks, root, 0), _deffun_julia_source_kind(root, names)
        single && rank == n && return :number
        kind === :unsure || Meta.isexpr(kind, :__deffun_julia_pending__) || root in names.containers ? nothing :
            (kind === :matrix || lies === :matrix) && rank == 2 && n <= 2 ? (single ? (n == 1 ? :row : :number) :
                n == 1 || count(==(:one), classes) == 0 ? nothing : first(classes) === :one ? :row : :column) :
            kind === :array && rank == 2 && n <= 2 ? (n == 1 && !single || count(==(:one), classes) == 0 ? nothing : :column) :
            (root, classes)
    end
    # The operands of a call that works entry by entry.
    _deffun_julia_elementwise_operands(x, names) = begin
        x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple) && _deffun_julia_plain_args(x.args[2].args) &&
            return x.args[2].args
        x.head === :call && _deffun_julia_own_call(x.args[1], names) && _deffun_julia_plain_args(x.args[2:end]) || return nothing
        f, args = x.args[1], x.args[2:end]
        number(a) = _deffun_julia_orientation(a, names) === :number
        f in (:+, :-, Symbol(".+"), Symbol(".-"), Symbol(".*"), Symbol("./"), Symbol(".^"), :exp, :log, :sqrt, :square, :abs,
            :inv, :inv_logit, :log1p, :expm1) || f === :* && count(!number, args) <= 1 ||
            f === :/ && length(args) == 2 && number(args[2]) ? args : nothing
    end
    # Those of a call that gives the same for vectors as for the rows it has: all of them
    # lie alike, or are numbers.
    _deffun_julia_elementwise_args(x, names) = nothing
    _deffun_julia_elementwise_args(x::Expr, names) =
        _deffun_julia_orientation(x, names) in (nothing, :number, :matrix) ? nothing : _deffun_julia_elementwise_operands(x, names)
    _deffun_julia_indexed(x) = Meta.isexpr(x, :ref) || Meta.isexpr(x, :.) && _deffun_julia_indexed(x.args[1])
    # What an index selects, as far as it is written: one entry, a range of them, or a
    # list. `nothing` where only its type tells. Stan has no arithmetic of index arrays.
    _deffun_julia_index_class(i, names) = i === :(:) ? :span :
        i isa Integer || i === :end || i === :begin || i in names.integers ? :one : nothing
    _deffun_julia_index_class(i::Expr, names) = _deffun_julia_range(i) ? :span :
        i.head in (:vect, :comprehension) ? :several :
        i.head === :call && i.args[1] in (:+, :-, :*, :÷, :%, :min, :max, :div, :rem, :mod) ? :one : nothing
    # The indices of `form` as they are outside of its brackets, where `end` has no meaning.
    _deffun_julia_outer_indices(form, names; linear=length(form.args) == 2) = begin
        base = form.args[1]
        outer(i, d) = i === :end ? (linear ? :($(Base.length)($base)) : :($(Base.size)($base, $d))) : i === :begin ? 1 :
            i isa Expr && i.head !== :ref ? Expr(i.head, map(a -> outer(a, d), i.args)...) : i
        Any[i === :(:) ? :($(Base.Colon)()) : outer(i, d) for (d, i) in enumerate(form.args[2:end])]
    end
    # `out[i][j]`, or the `j`th entry of each vector where `i` selects several of them.
    _deffun_julia_source_read(form, kind, names) = begin
        inner = form.args[1]
        single = _deffun_julia_source_oriented(form, kind, names)
        Meta.isexpr(inner, :ref) || return single
        several = filter(i -> _deffun_julia_index_class(i, names) !== :one, inner.args[2:end])
        isempty(several) && return single
        entry = gensym(:entry)
        read = _deffun_julia_source_oriented(Expr(:ref, entry, form.args[2:end]...), kind, names)
        each = Expr(:comprehension, Expr(:generator, read, :($entry = $inner)))
        any(i -> !isnothing(_deffun_julia_index_class(i, names)), several) && return each
        several = [o for (i, o) in zip(inner.args[2:end], _deffun_julia_outer_indices(inner, names)) if i in several]
        Expr(:if, mapfoldr(i -> _deffun_julia_source_isa(i, Integer), (a, b) -> Expr(:&&, a, b), several), single, each)
    end
    # The read `form` as a row, where it is one: `x[i, J]` of a matrix with one `i` and
    # several `J` (`_julia_source_row`), and several entries of a row.
    _deffun_julia_source_oriented(form, kind, names) = begin
        indices = form.args[2:end]
        J, class = last(_deffun_julia_outer_indices(form, names)), _deffun_julia_index_class(last(indices), names)
        names.rows && !names.plain && class !== :one || return form
        row(kind, J) = Meta.isexpr(kind, :__deffun_julia_pending__) ?
            _deffun_julia_source_call(:_julia_source_row, _deffun_julia_kind_value(kind), J, form, _deffun_julia_pending(kind)...) :
            _deffun_julia_source_call(:_julia_source_row, kind isa Expr ? kind : :($Val{$(QuoteNode(kind))}()), J, form)
        n = length(indices)
        n == 1 && return kind !== :row ? form : isnothing(class) ? row(:matrix, J) : _deffun_julia_source_call(:_julia_row, form)
        # A read that is known to select several rows, or an entry of an array.
        kind in (:matrix, :unsure) || kind isa Expr || kind === :value && n == 2 || return form
        _deffun_julia_index_class(indices[n-1], names) in (:span, :several) && return form
        class === :several && kind === :value && return form
        row(kind, isnothing(class) ? J : :($(Base.Colon)()))
    end
    # What a base with that name holds: the rows of a matrix, or arrays. The recorded
    # source keeps an array of vectors that the body allocates as a matrix.
    _deffun_julia_source_kind(x, names) = begin
        root = _deffun_julia_write_root(x)
        root in names.row_vectors && return :row
        kind = _deffun_julia_kind(x, names)
        _deffun_julia_ambiguous(kind) && return kind
        kind = _deffun_julia_value_kind(root, names) === :matrix ? :matrix : :value
        # What `x[i]` holds is a matrix where `x` is an array of them.
        root === x || kind === :matrix ? kind : root isa Symbol ?
            _deffun_julia_source_call(:_julia_base_kind, root, _deffun_julia_kind_value(kind)) : :matrix
    end
    _deffun_julia_source_call(f, args...) = Expr(:call, GlobalRef(StanBlocks, f), args...)
    # Whether something is declared an array of row vectors.
    _deffun_julia_lists_rows(x) = false
    _deffun_julia_lists_rows(x::Expr) = begin
        ct, dims = Meta.isexpr(x, :(::)) ? _deffun_julia_local_type(x.args[end]) : (nothing, ())
        ct === :row_vector && length(dims) > 1 || any(_deffun_julia_lists_rows, x.args)
    end
    # The names declared as one row vector, and as arrays of vectors.
    _deffun_julia_vectors!(row_vectors, vectors, x, all=false) = nothing
    _deffun_julia_vectors!(row_vectors, vectors, x::Expr, all=false) = begin
        if Meta.isexpr(x, :(::), 2) && x.args[1] isa Symbol
            ct, dims = _deffun_julia_local_type(x.args[2])
            ct === :row_vector && length(dims) == 1 && push!(row_vectors, x.args[1])
            ct isa Symbol && ct !== :row_vector && _julia_vector_type(ct) && length(dims) > 1 && push!(vectors, x.args[1])
        end
        !all && x.head in (:->, :function, :do) || foreach(a -> _deffun_julia_vectors!(row_vectors, vectors, a, all), x.args)
    end
    # The names that hold one integer wherever the body reads them: a loop's variable over
    # a range, and what is declared `int`. `bound` counts those bindings.
    _deffun_julia_integers!(bound, x) = bound
    _deffun_julia_integers!(bound, x::Expr) = begin
        name = Meta.isexpr(x, :(::), 2) && x.args[2] === :int ? x.args[1] : nothing
        name isa Symbol && (bound[name] = get(bound, name, 0) + 1)
        # `_deffun_julia_bindings!` counts these twice, as it does `n::int = v`.
        x.head === :for && for s in _block_statements(x.args[1])
            Meta.isexpr(s, :(=)) && s.args[1] isa Symbol && _deffun_julia_range(s.args[2]) &&
                (bound[s.args[1]] = get(bound, s.args[1], 0) + 2)
        end
        Meta.isexpr(x, :(=)) && Meta.isexpr(x.args[1], :(::), 2) && x.args[1].args[2] === :int &&
            (bound[x.args[1].args[1]] = get(bound, x.args[1].args[1], 0) + 1)
        foreach(a -> _deffun_julia_integers!(bound, a), x.args)
        bound
    end
    # Whether the source can hold a row at all: a body that cannot keeps the plain form.
    _deffun_julia_holds_rows(x, def_mod, locals, peers) = false
    _deffun_julia_holds_rows(x::GlobalRef, def_mod, locals, peers) = x.name in (:_julia_row, :_julia_source_row)
    _deffun_julia_holds_rows(x::Expr, def_mod, locals, peers) = x.head === Symbol("'") ||
        x.head === :call && x.args[1] isa Symbol && !(x.args[1] in locals) && _deffun_julia_gives_row(x.args[1], def_mod, peers) ||
        any(a -> _deffun_julia_holds_rows(a, def_mod, locals, peers), x.args)
    # A function that is not defined yet, and not in the same block either, may give one.
    _deffun_julia_gives_row(f::Symbol, def_mod, peers) =
        f in (:row, :rep_row_vector, :to_row_vector, :columns_dot_product, :columns_dot_self, :transpose) ||
        _deffun_julia_generic_call(f, def_mod) && (any(method -> method.kind === :row, get(peers.results, f, ())) ||
            (_module_binds(def_mod, f) ? length(methods(_julia_result_kind, Tuple{Core.Typeof(_module_global(def_mod, f)),Type})) > 1 :
                !haskey(peers.results, f)))
    # The functions of a `@deffun` block, by name: for each method what it declares to return
    # (`kind`: `:row`, or that of `_deffun_julia_kind`, or `:unknown`), and the types of its
    # arguments (`classes`). And whether the block can meet an array of vectors at all.
    _deffun_julia_peers(x, def_mod, is_juliacompat) = begin
        results = Dict{Symbol,Vector{Any}}()
        own = _own_names(x, def_mod)
        is_juliacompat || _deffun_julia_marks(x) || return (; results, arrays=false, own, writes=_writes_scope(def_mod))
        _deffun_julia_peers!(results, x, own)
        x = _plain_callees(x, def_mod, own)
        (; results, own, writes=_block_places(x, def_mod, own), arrays=isnothing(def_mod) || _deffun_julia_meets_arrays(x, def_mod, results))
    end
    # What the functions of a block write into (`_written_places`): only a function `f!` and an
    # `@inline` one get their caller's array. Another block can have given the name a method, or
    # can do so later, which the type of the function tells then.
    _block_places(x, def_mod, own) = begin
        inlined, functions = _block_functions!((Any[], Any[]), x, own, false)
        scope = _writes_scope(def_mod)
        for (name, _, _) in (inlined..., functions...)
            old = isnothing(def_mod) || !_module_binds(def_mod, name) ? nothing : Some(_module_global(def_mod, name))
            scope.known[name] = isnothing(old) ? Set{Any}() : something(_noted_places(something(old)), Set{Any}())
            scope.made[name] = isnothing(old) ? Set{Any}() : something(_noted_places(something(old), _made_place), _writes_anything())
            scope.gives[name] = isnothing(old) ? Set{Any}() : something(_noted_places(something(old), _given_place), Set{Any}())
        end
        by_name(functions) = foldl((out, f) -> (push!(get!(Vector{Any}, out, f[1]), f); out), functions; init=OrderedDict{Symbol,Vector{Any}}())
        _settled_places!(scope, by_name(inlined), by_name(Any[inlined..., functions...]))
        for (name, _, _) in inlined
            push!(scope.known[name], (0, name, nothing))
            union!(scope.gives[name], _gives_by_type(name))
        end
        scope
    end
    _block_functions!(out, x, own, inlined) = out
    _block_functions!(out, x::Expr, own, inlined) = begin
        if x.head in (:block, :macrocall)
            inlined |= x.head === :macrocall && x.args[1] === Symbol("@inline")
            foreach(a -> _block_functions!(out, a, own, inlined), x.args)
        else
            f = _deffun_julia_closure(x)
            isnothing(f) || !(f[1] isa Symbol) || push!(out[inlined || endswith(string(f[1]), "!") ? 1 : 2],
                (f[1] in own ? _own_spelling(f[1]) : f[1], f[2], f[3]))
        end
        out
    end
    _deffun_julia_marks(x) = false
    _deffun_julia_marks(x::Expr) = x.head in (:block, :macrocall) &&
        (_is_juliacompat_macrocall(x) || any(_deffun_julia_marks, x.args))
    _deffun_julia_peers!(results, x, own) = nothing
    _deffun_julia_peers!(results, x::Expr, own) = begin
        x.head in (:block, :macrocall) && return foreach(a -> _deffun_julia_peers!(results, a, own), x.args)
        signature = x.head in (:(=), :function) ? x.args[1] : x
        call, rv = Meta.isexpr(signature, :(::), 2) ? signature.args : (signature, nothing)
        Meta.isexpr(call, :call) && call.args[1] isa Symbol || return nothing
        declared = _deffun_julia_declared_kind(rv)
        kind = Meta.isexpr(rv, :ref) && rv.args[1] === :row_vector && length(rv.args) == 2 ? :row :
            isnothing(declared) ? :unknown : declared.args[1]
        dims = _deffun_julia_declared_dims(rv)
        class(a) = begin
            Meta.isexpr(a, :(::)) || return nothing
            given = _deffun_julia_declared_kind(a.args[end])
            isnothing(given) ? nothing : given.args[2] == 0 ? Number : AbstractArray{<:Any,given.args[2]}
        end
        classes = _deffun_julia_plain_args(call.args[2:end]) ? Any[class(a) for a in call.args[2:end]] : nothing
        push!(get!(Vector{Any}, results, call.args[1] in own ? _own_spelling(call.args[1]) : call.args[1]), (; kind, dims, classes))
        nothing
    end
    # Whether one is declared there, or can come out of a function. In a function, `closures`
    # are the names it binds to closures, and `given` its parameters.
    _deffun_julia_meets_arrays(x, def_mod, results, closures=Set{Symbol}(), given=Set{Symbol}()) = false
    _deffun_julia_meets_arrays(x::Expr, def_mod, results, closures=Set{Symbol}(), given=Set{Symbol}()) = begin
        closure = _deffun_julia_closure(x)
        if !isnothing(closure)
            params = Symbol[n for p in closure[2] for n in _deffun_julia_parameter_names(p)]
            closures = setdiff!(_deffun_julia_closure_bindings!(_mentioned(x, closures), closure[3]), params)
            given = union!(_mentioned(x, given), params)
        end
        if Meta.isexpr(x, :(::), 2)
            kind = _deffun_julia_declared_kind(x.args[2])
            isnothing(kind) || !(kind.args[1] in (:array, :numbers)) || return true
        elseif x.head === :call && x.args[1] isa Symbol && !(x.args[1] in closures)
            f = x.args[1]
            (f in given || f in (:rep_array, :to_array_2d)) && return true
            if !Base.isoperator(f) && _deffun_julia_generic_call(f, def_mod)
                # One that is defined later can give one.
                _module_binds(def_mod, f) || haskey(results, f) || return true
                _module_binds(def_mod, f) && Base.invokelatest(_julia_source_gives_array, _module_global(def_mod, f)) && return true
            end
        elseif x.head === :call && x.args[1] isa Expr
            f = _deffun_julia_qualified(x.args[1], (; locals=Set{Symbol}(), def_mod))
            (isnothing(f) || Base.invokelatest(_julia_source_gives_array, f)) && return true
        end
        any(a -> _deffun_julia_meets_arrays(a, def_mod, results, closures, given), x.args)
    end
    # The names a body binds to closures.
    _deffun_julia_closure_bindings!(out, x) = out
    _deffun_julia_closure_bindings!(out, x::Expr) = begin
        closure = _deffun_julia_closure(x)
        isnothing(closure) || isnothing(closure[1]) || push!(out, closure[1])
        foreach(a -> _deffun_julia_closure_bindings!(out, a), x.args)
        out
    end
    # What a recorded source takes for granted of the functions it calls: which results are
    # arrays of vectors, and which arguments may be. A method that is defined later can
    # change that (`_deffun_julia_outdated`).
    _deffun_julia_assumptions!(out, x, names) = out
    _deffun_julia_assumptions!(out, x::Expr, names) = begin
        (isnothing(names.def_mod) || x.head in (:quote, :inert)) && return out
        foreach(a -> _deffun_julia_assumptions!(out, a, names), x.args)
        f = x.head === :call ? x.args[1] : nothing
        f isa Symbol && !haskey(names.closures, f) && !(f in names.locals) && !Base.isoperator(f) && _module_binds(names.def_mod, f) &&
            _deffun_julia_generic_call(f, names) && _deffun_julia_function(f, names) || return out
        classes = _deffun_julia_classes(x.args[2:end], names)
        # The arguments of this function that the call hands on.
        from = isnothing(classes) ? () : Tuple(a isa Symbol && a in names.parameters ? get(names.positions, a, 0) : 0 for a in x.args[2:end])
        get!(() -> _deffun_julia_assumed(f, classes, 0, names), out, (f, classes, from, 0))
        isnothing(classes) || for (i, a) in enumerate(x.args[2:end])
            a in names.untyped || _deffun_julia_guarded(_deffun_julia_kind(a, names)) || continue
            get!(() -> _deffun_julia_assumed(f, classes, i, names), out, (f, classes, from, i))
        end
        out
    end
    # What the result is if it is or can be such an array, with its dimensions, and `false`
    # otherwise, or from how many dimensions on the `i`th argument may not be an array of
    # vectors. `nothing` where that is looked at in any case.
    _deffun_julia_assumed(f, classes, i, names) = begin
        if i == 0
            # What a function that is passed gives is known to the call only.
            any(((_, traits),) -> !isnothing(traits) && !isempty(traits.of), _deffun_julia_methods(f, classes, names)) && return true
            kind = foldl(_deffun_julia_merged_kind, _deffun_julia_method_kinds(f, classes, names); init=nothing)
            Meta.isexpr(kind, :__deffun_julia_pending__) ||
                return _deffun_julia_ambiguous(kind) && (kind, _deffun_julia_result_dims(f, classes, names))
            # Without such an array in the block, nothing looks at it.
            return names.peers.arrays ? nothing : false
        end
        least = _deffun_julia_source_takes(f, i, classes, names)
        least < 0 ? nothing : least == 0 ? typemax(Int) : least
    end
    _deffun_julia_assuming(def_mod, handed) =
        (; def_mod, peers=(; results=Dict{Symbol,Vector{Any}}(), arrays=true, own=Set{Symbol}(), writes=_writes_scope(def_mod)), functions=Dict{Symbol,Bool}(), handed)
    _deffun_julia_holds(f, classes, i, before, names) = begin
        now = _deffun_julia_assumed(f, classes, i, names)
        i == 0 ? now === before || isnothing(now) : !isnothing(now) && now >= before
    end
    # The function whose methods no longer are what `assumptions` say, or `nothing`, in a call
    # with arguments of these types. What an argument that is handed on may be is for the
    # callers to look at (`_deffun_julia_handed`).
    _deffun_julia_outdated(assumptions, def_mod, types) = begin
        for ((f, classes, from, i), before) in assumptions
            i > 0 && from[i] > 0 && continue
            names = _deffun_julia_assuming(def_mod, Dict{Any,Int}())
            _deffun_julia_holds(f, classes, i, before, names) && continue
            # The types can rule the new method out.
            actual = isnothing(classes) ? nothing :
                Any[j > 0 && isnothing(class) ? types.parameters[j] : class for (class, j) in zip(classes, from)]
            _deffun_julia_holds(f, actual, i, before, names) || return f
        end
        nothing
    end
    # 2 where `m` hands its `i`th argument on to a function that has changed since, and may
    # take it for a matrix now, and 0 otherwise. `known` holds what one question has found
    # so far, because functions can call each other.
    _deffun_julia_handed(m, i, known) = get(known, (m, i)) do
        known[(m, i)] = 0
        source = Base.invokelatest(_deffun_julia_source, m.sig)
        isnothing(source) && return 0
        names = _deffun_julia_assuming(source[4], known)
        known[(m, i)] = any(source[5]) do ((f, classes, from, j), before)
            j > 0 && from[j] == i && !_deffun_julia_holds(f, classes, j, before, names)
        end ? 2 : 0
    end
    # Whether `jcall` has no method of its own for `f`, and calls what the module binds.
    _deffun_julia_generic_call(f::Symbol, def_mod) = begin
        found(name) = methods(jcall, Tuple{Val{name},_JuliaCallScope{def_mod,true},Vararg})
        length(found(f)) == 1 && only(found(f)) === only(found(gensym(:none)))
    end
    _deffun_julia_generic_call(f::Symbol, names::NamedTuple) =
        get!(() -> _deffun_julia_generic_call(f, names.def_mod), names.generic, f)
    # The calls whose value depends on the scope (`_JuliaRowScope`). Any other one, such as
    # `2.0 * x`, takes and gives rows as Julia's own function does.
    _deffun_julia_row_call(f::Symbol, def_mod, peers) =
        !_deffun_julia_generic_call(f, def_mod) || _deffun_julia_gives_row(f, def_mod, peers)
    # A `GlobalRef`, which the lowering leaves as it is, so that translators see the test.
    _deffun_julia_source_isa(x, T) = Expr(:call, GlobalRef(Core, :isa), x, T)
    # The names of an array whose number of dimensions is known there: arguments, by the
    # Julia types of their method (`args`), the typed locals the source allocates, and those of
    # `numeric` (`_deffun_julia_declared!`). An array of `anything` can hold arrays, so
    # more indices than that are for its type to decide. So is any index into a name that
    # is bound again, because it can hold another value then.
    _deffun_julia_source_ranks(body, args, numeric, counts) = begin
        ranks, bound = copy(numeric), Dict{Symbol,Int}()
        for (name, key) in args
            isnothing(name) && continue
            bound[name] = 0
            key[1] in (:int_array, :real_array, :array) && (ranks[name] = key[2])
        end
        _deffun_julia_allocated!(ranks, bound, body)
        filter(((name, _),) -> get(counts, name, 0) == get(bound, name, 1), ranks)
    end
    _deffun_julia_allocated!(ranks, bound, x) = nothing
    _deffun_julia_allocated!(ranks, bound, x::Expr) = begin
        # `_deffun_julia_bindings!` counts `x::T = v` twice.
        typed = x.head === :(=) && Meta.isexpr(x.args[1], :(::)) ? x.args[1] : x
        if Meta.isexpr(typed, :(::), 2) && typed.args[1] isa Symbol
            name, (_, dims) = typed.args[1], _deffun_julia_local_type(typed.args[2])
            bound[name] = typed === x ? 1 : 2
            typed === x && !isempty(dims) && (ranks[name] = length(dims))
        end
        x.head in (:->, :function, :do) || foreach(a -> _deffun_julia_allocated!(ranks, bound, a), typed === x ? x.args : x.args[2:end])
        nothing
    end

    # The ordinary (dense) lowering when `static` is `nothing`: the body the
    # source of the method records for ReactiveKernels, whose JAX translation
    # owns allocation and indexed updates itself. The Julia method itself takes
    # the static lowering (`_deffun_julia_expr`), which also passes literal and
    # static sizes as static sizes, makes a vector literal of numbers a static
    # vector, and rebinds a written local (`_deffun_julia_setindex!!`), so that
    # a body whose sizes the compiler can know runs on StaticArrays.
    # `static.sizes` maps a size local to its static companion; `static.locals`
    # holds every name the body binds or declares; `static.captured` holds the
    # written locals a closure reads, which are written in place.
    # `rows`: whether its calls hold a Stan row vector as a row (`_JuliaRowScope`).
    # A name that no path can have bound yet.
    # An argument always is, and the translators of ReactiveKernels have no form for the question.
    _deffun_julia_if_defined(n, static=nothing) = _deffun_julia_is_argument(n, static) ? n : Expr(:if, Expr(:isdefined, n), n, nothing)
    _deffun_julia_is_argument(n, static) = !isnothing(static) && n in static.arguments
    _deffun_julia_calls(x) = false
    _deffun_julia_calls(x::Expr) = x.head === :call || any(_deffun_julia_calls, x.args)
    _deffun_julia_transform(x, locals, def_mod, fname, promote_args, static=nothing, rows=!isnothing(static)) = x
    _deffun_julia_transform(x::Expr, locals, def_mod, fname, promote_args, static=nothing, rows=!isnothing(static)) = begin
        recur(a) = _deffun_julia_transform(a, locals, def_mod, fname, promote_args, static, rows)
        size(a) = isnothing(static) ? recur(a) : _deffun_julia_size(a, locals, def_mod, fname, promote_args, static)
        # A written local in the static lowering (`_deffun_julia_setindex!!`).
        holds(base) = !isnothing(static) && base isa Symbol && base in static.locals
        rebinds(base) = holds(base) && !(base in static.captured)
        stored(base, write) = rebinds(base) ? :($base = $write) : :($stan._deffun_julia_in_place($base, $write))
        # A local a closure reads holds a mutable copy of a static value, and so does one that is
        # handed to a function that writes into it.
        # `o = v -> h(v)` can stand before `h = put`, and a copy before the function that needs it.
        defined(n) = _deffun_julia_if_defined(n, static)
        decider(by) = by in locals && !_deffun_julia_is_argument(by, static) ? Expr(:if, Expr(:isdefined, by), by, :($stan._JuliaUnbound())) : defined(_plain_spelling(by))
        # `fs.get`, if `fs` has a `get`.
        part(by) = by
        part(by::Expr) = :($stan._julia_part($(part(by.args[1])), $(by.args[2] isa QuoteNode ? :(Val($(by.args[2]))) : by.args[2])))
        decider(by::Expr) = (owner = _deffun_julia_owner(by); _deffun_julia_is_argument(owner, static) ? part(by) :
            Expr(:if, Expr(:isdefined, owner), part(by), nothing))
        decides(deciders) = Expr(:tuple, (at isa Tuple ? Expr(:tuple, :($stan._JuliaBesides($(decider(by)))), :($Val{$(QuoteNode(last(at)))}())) :
            Expr(:tuple, decider(by), :($Val{$(QuoteNode(at))}())) for (by, at) in deciders)...)
        # The functions that must all give something back (`_gives_back`).
        asks(needs) = Expr(:tuple, (:(($(decider(by)), $Val{$(QuoteNode(at))}(), $Val{$n}())) for (by, at, n) in needs)...)
        mutable_rhs(name, rhs) = begin
            handed = isnothing(static) ? false : name in static.captured || get(static.handed, name, false)
            handed === false ? rhs : handed === true ? :($stan._deffun_julia_mutable($rhs)) :
                :($stan._deffun_julia_if_writes($stan._deffun_julia_mutable, $(decides(handed)), $rhs))
        end
        turns_mutable(name) = name in static.captured || haskey(static.handed, name)
        update_op = _deffun_julia_update_op(x.head)
        # What is known of a name by its declaration does not hold for the argument of a
        # closure that has the same name.
        closure = !isnothing(static) && _deffun_julia_closure_arguments(x)
        if closure isa Vector && any(n -> n in static.oriented || n in static.arrays || haskey(static.copies, n) || haskey(static.numeric, n) || haskey(static.sizes, n), closure)
            inner = (; static..., sizes=filter(((n, _),) -> !(n in closure), static.sizes), oriented=setdiff(static.oriented, closure), arrays=setdiff(static.arrays, closure),
                copies=filter(((n, _),) -> !(n in closure), static.copies), numeric=filter(((n, _),) -> !(n in closure), static.numeric))
            return Expr(x.head, recur(x.args[1]), _deffun_julia_transform(x.args[2], locals, def_mod, fname, promote_args, inner, rows))
        end
        # A write into an indexed place of a local, one bracket at a time: the entry
        # each bracket leads to is read, written, and stored again where it was.
        written(target) = !isnothing(static) && Meta.isexpr(target, :ref) &&
            holds(_deffun_julia_write_root(target)) && all(_deffun_julia_plain_args, _deffun_julia_brackets(target))
        # `first` runs before all of that: Julia evaluates `v` in `a[i][j] = v` before `a[i]` and
        # `j`. Only with an `end` in the last bracket, it needs `a[i]` before `v`.
        write_into(store, target, first=()) = begin
            brackets = _deffun_julia_brackets(target)
            stmts, places, base = Any[], Any[], _deffun_julia_write_root(target)
            kind = _deffun_julia_read_kind(target, static)
            before = any(_deffun_julia_has_bound, last(brackets)) ? length(brackets) : 1
            for (level, indices) in enumerate(brackets)
                level == before && append!(stmts, first)
                temps = [gensym(:index) for _ in indices]
                for (d, (t, i)) in enumerate(zip(temps, indices))
                    push!(stmts, :($t = $(recur(_deffun_julia_index(i, base, d, length(indices))))))
                end
                entry = gensym(:entry)
                push!(places, (base, temps, entry))
                level == length(brackets) && break
                push!(stmts, :($entry = $stan._julia_index($kind, $base, $(temps...))))
                base = entry
            end
            base, temps, _ = pop!(places)
            # Julia reads the variable `i` once more to store in `a[i] += v`, after `v`.
            again = Any[:($t = $(recur(i))) for (t, i) in zip(temps, last(brackets)) if i isa Symbol && i in locals]
            write = store(stmts, base, temps, :($stan._julia_index($kind, $base, $(temps...))), again)
            for (outer, indices, entry) in reverse(places)
                write = :($stan._deffun_julia_restore!!($outer, $entry, $write, $(indices...)))
            end
            push!(stmts, stored(_deffun_julia_write_root(target), write))
        end
        if !isnothing(static) && x.head === :__deffun_julia_size__
            return size(x.args[1])
        elseif x.head === :__deffun_julia_result__
            # A value the body returns (`_deffun_julia_mark_results`).
            (isnothing(static) || static.held) && return recur(x.args[1])
            return Expr(:call, static.row_result ? :($stan._julia_row_entries) : :($stan._julia_external), recur(x.args[1]))
        elseif x.head === :__deffun_julia_into__
            # The fill a destination method gives its cache
            # (`_deffun_julia_destination`): the lowered `jcall` with the cache.
            cache, call = x.args
            lowered = recur(call)
            Meta.isexpr(lowered, :call) && length(lowered.args) >= 3 && lowered.args[1] == :($stan.jcall) ||
                error("@deffun ($fname): internal error lowering the destination fill `$call`.")
            return Expr(:call, :($stan._julia_into), cache, lowered.args[2:end]...)
        elseif x.head === :__deffun_julia_either__
            return :($stan._julia_held_or_own($(recur(x.args[1])), $(x.args[2])))
        elseif (x.head === :call || _is_dotted_call(x)) && Meta.isexpr(x.args[1], :__deffun_julia_either__)
            # `_plain_callees`: the variable, or one's own function.
            held, own = x.args[1].args
            args = map(recur, x.head === :call ? x.args[2:end] : x.args[2].args)
            n = count(a -> Meta.isexpr(a, :parameters), args)
            called = x.head !== :call ? :_julia_either_broadcast : isnothing(static) ? :_julia_source_either : :_julia_either_call
            return Expr(:call, :($stan.$called), args[1:n]..., recur(held), own, args[n+1:end]...)
        elseif x.head === :. && x.args[1] isa Symbol && _is_own_spelling(x.args[1])
            name = _plain_spelling(x.args[1])
            return :($stan._julia_own_broadcast($Val{$stan._JuliaOwn{$(QuoteNode(name))}}(), $stan._JuliaCallScope{$def_mod,true}(),
                $(map(recur, x.args[2].args)...)))
        elseif _is_dotted_call(x) && x.args[1] isa Symbol && !(x.args[1] in locals) &&
                (lasting = _julia_lasting_function(x.args[1], def_mod)) !== nothing
            args = map(recur, x.args[2].args)
            return isnothing(static) || !_deffun_julia_plain_args(x.args[2].args) ? Expr(:., lasting, Expr(:tuple, args...)) :
                :($stan._julia_broadcast($lasting, $(args...)))
        elseif !isnothing(static) && x.head === :. && length(x.args) == 2 &&
                Meta.isexpr(x.args[2], :tuple) && _deffun_julia_plain_args(x.args[2].args)
            # `f.(x...)`: a broadcast over rows is a row (`_julia_broadcast`).
            called = _deffun_julia_passes(x.args[1], locals, def_mod) ? :_julia_held_broadcast : :_julia_broadcast
            return :($stan.$called($(recur(x.args[1])), $(map(recur, x.args[2].args)...)))
        elseif x.head === :__deffun_julia_own__
            # `_deffun_julia_mark_owned`; a name no path has bound yet is skipped.
            others = map(defined, x.args[3:end])
            x.args[2] isa Symbol && return :($stan.$(x.args[2])($(recur(x.args[1])), $(others...)))
            own, deciders... = x.args[2]
            return :($stan._deffun_julia_if_writes($stan.$own, $(decides(deciders)), $(recur(x.args[1])), $(others...)))
        elseif x.head === :__deffun_julia_beside__
            # `_deffun_julia_beside`. The value comes first, as it can bind a name of the `givers`.
            value, own, written, givers, writers = x.args[1:5]
            return :($stan._deffun_julia_own_beside($stan.$own, $(recur(value)), $(written === true ? true : decides(written)),
                $(Expr(:tuple, map(asks, givers)...)), $(decides(writers)), $(map(defined, x.args[6:end])...)))
        elseif x.head === :__deffun_julia_entries__
            return :($stan._julia_loop_entries($(recur(only(x.args)))))
        elseif x.head === :__deffun_julia_rounds__
            return :($stan._julia_rounds($(map(recur, x.args)...)))
        elseif x.head === :__deffun_julia_mixed__
            return :($stan._julia_unmixed($(recur(only(x.args)))))
        elseif x.head === :__deffun_julia_round__
            return :($stan._julia_round($(x.args[1]), $(recur(x.args[2]))))
        elseif x.head === :__deffun_julia_given__
            value, deciders, given, f = x.args[1:4]
            return :($stan._julia_given_place($(recur(value)), $(deciders === true ? true : decides(deciders)),
                $(given === true ? true : Expr(:tuple, map(asks, given)...)), $f, $(map(defined, x.args[5:end])...)))
        elseif x.head === :__deffun_julia_live__
            return :($stan._julia_live($(x.args[1]), $(x.args[2]), $(recur(x.args[3]))))
        elseif x.head === :__deffun_julia_own_entry__
            array, value, deciders = x.args[1:3]
            others = map(defined, x.args[4:end])
            return deciders === () ? :($stan._deffun_julia_own_entry($array, $(recur(value)), $(others...))) :
                :($stan._deffun_julia_own_entry_if_writes($array, $(decides(deciders)), $(recur(value)), $(others...)))
        elseif x.head === :__deffun_julia_writer__
            # A closure, with what it gives back and the places it writes into (`_JuliaWriter`).
            gives, given, places = x.args[2], x.args[3], x.args[4:end]
            always = Tuple(unique(place for (place, by, _) in places if !(by isa Symbol)))
            depends = [(place, by, at) for (place, by, at) in places if by isa Symbol && !(place in always)]
            return :($stan._julia_writer($(recur(x.args[1])), $Val{$(QuoteNode(always))}(), $Val{$(QuoteNode(Tuple(unique(first.(depends)))))}(),
                $Val{$(QuoteNode(gives))}(), $(decides([(by, at) for (_, by, at) in depends])),
                $((isempty(given) ? () : (Expr(:tuple, (:(($Val{$(QuoteNode(at))}(), $(asks(needs)))) for (at, needs) in given)...),))...)))
        elseif x.head === :__deffun_julia_place__
            place, deciders = x.args[1], x.args[2:end]
            _deffun_julia_static_slice(place, static) || return recur(place)
            return _deffun_julia_slice(place, locals, def_mod, fname, promote_args, static,
                :($stan._deffun_julia_place), (isempty(deciders) ? () : (decides(deciders),))...)
        elseif x.head === :__deffun_julia_rebind__
            # `_deffun_julia_mark_rebinds`; an update `x op= v` is Julia's
            # `x = op(x, v)`, with `op` as the definition module binds it.
            name, value = x.args[1], recur(x.args[2])
            length(x.args) == 3 && (value = :($stan._julia_updated($name, $(Expr(:call, x.args[3].value, name, value)))))
            return :($name = $(mutable_rhs(name, :($stan._deffun_julia_rebind($name, $value, $(QuoteNode(name)), $(QuoteNode(fname)))))))
        elseif (x.head === :(=) || !isnothing(update_op)) && written(x.args[1])
            value = gensym(:value)
            rhs = recur(x.args[2])
            isnothing(update_op) && return Expr(:block, write_into(x.args[1], (:($value = $rhs),)) do stmts, base, temps, old, again
                :($stan._deffun_julia_setindex!!($base, $value, $(temps...)))
            end..., value)
            stmts = write_into(x.args[1]) do stmts, base, temps, old, again
                # Julia's own lowering of `a[i] op= v`: `op` as the definition
                # module binds it, and `a[i]` as the right-hand side would read it.
                if update_op in (:+, :-)
                    before, change = gensym(:before), gensym(:change)
                    push!(stmts, :($before = $old), :($change = $rhs))
                    old, rhs = :($stan._deffun_julia_orient($before, $change)), change
                end
                push!(stmts, :($value = $(Expr(:call, update_op, old, rhs))))
                _deffun_julia_calls(x.args[2]) && append!(stmts, again)
                :($stan._deffun_julia_setindex!!($base, $value, $(temps...)))
            end
            return Expr(:block, stmts..., value)
        elseif x.head === :.= && holds(x.args[1])
            return stored(x.args[1], :($stan._deffun_julia_dotassign!!($(x.args[1]), $(recur(x.args[2])))))
        elseif x.head === :.= && written(x.args[1])
            src = recur(x.args[2])
            return Expr(:block, write_into((stmts, base, temps, old, again) ->
                :($stan._deffun_julia_dotsetindex!!($base, $src, $(temps...))), x.args[1])...)
        elseif !isnothing(static) && x.head === :.= && Meta.isexpr(x.args[1], :.)
            return :($stan._deffun_julia_dotfill!($(recur(x.args[1])), $(recur(x.args[2]))))
        elseif x.head === :vect && !isnothing(static) && !isempty(x.args) && _deffun_julia_plain_args(x.args)
            return :($stan._deffun_julia_vect($(map(recur, x.args)...)))
        elseif !isnothing(static) && x.head === :__deffun_julia_bound__
            return :($stan._julia_size_int($(_deffun_julia_bound(x))))
        elseif !isnothing(static) && endswith(string(x.head), "=") && !isempty(x.args) &&
                Meta.isexpr(x.args[1], :ref)
            # Any other write into an indexed place keeps its indices as written.
            target = x.args[1]
            return Expr(x.head, Expr(:ref, map(recur, target.args)...), map(recur, x.args[2:end])...)
        elseif _deffun_julia_static_slice(x, static)
            return _deffun_julia_slice(x, locals, def_mod, fname, promote_args, static)
        elseif x.head === :(=) && Meta.isexpr(x.args[1], :(::))
            lhs, rhs = x.args
            name, t = lhs.args
            name isa Symbol || error(
                "@deffun ($fname): Julia emission supports typed local declarations only for bare-symbol locals; remove `@juliacompat`."
            )
            ct, dims = _deffun_julia_local_type(t)
            rhs = recur(rhs)
            tdims = map(recur, dims)
            if ct isa Symbol
                tag = _deffun_julia_alloc_tag(ct, dims, static)
                row = !isnothing(static) && ct === :row_vector && tag === :real
                row && (rhs = :($stan._julia_row_entries($rhs)))
                !isnothing(static) && ct === :real && length(dims) == 1 && (rhs = :($stan._julia_array_entries($rhs)))
                value = :($stan._deffun_julia_validate(
                    $rhs, $Val{$(QuoteNode(tag))}(), ($(tdims...),), $(QuoteNode(name))
                ))
                row && (value = :($stan._julia_row($value)))
                return Expr(:(=), name, mutable_rhs(name, value))
            end
            return Expr(:(=), name, mutable_rhs(name, :($stan._deffun_julia_validate_dims(
                $rhs, ($(tdims...),), $(QuoteNode(name))
            ))))
        elseif x.head === :(=) && x.args[1] isa Symbol
            return Expr(:(=), x.args[1], mutable_rhs(x.args[1], recur(x.args[2])))
        elseif !isnothing(static) && !isnothing(update_op) && holds(x.args[1])
            return Expr(:(=), x.args[1], mutable_rhs(x.args[1], :($stan._julia_updated($(x.args[1]), $(Expr(:call, update_op, x.args[1], recur(x.args[2])))))))
        elseif !isnothing(static) && x.head in (:for, :let, :generator, :filter)
            # What a loop, a `let` or a comprehension binds stays an `=` of its own. A
            # `let` can bind more names, so there a closure's local gets its own `=`.
            splits(a) = x.head === :let && any(turns_mutable, _deffun_julia_targets(a))
            bindings(s) = if Meta.isexpr(s, :block)
                mapreduce(bindings, vcat, s.args; init=Any[])
            elseif Meta.isexpr(s, :(=)) && Meta.isexpr(s.args[1], :tuple)
                local target, stores = _deffun_julia_tuple_parts(s.args[1], splits)
                Any[Expr(:(=), recur(target), recur(s.args[2])), mapreduce(bindings, vcat, stores; init=Any[])...]
            else
                Any[recur(s)]
            end
            if x.head in (:for, :let)
                bound = bindings(x.args[1])
                return Expr(x.head, length(bound) == 1 ? only(bound) : Expr(:block, bound...),
                    map(recur, x.args[2:end])...)
            end
            return Expr(x.head, recur(x.args[1]), mapreduce(bindings, vcat, x.args[2:end])...)
        elseif !isnothing(static) && x.head === :(=) && Meta.isexpr(x.args[1], :tuple)
            # A part a closure reads, or one stored by index, is an assignment of its
            # own. So a closure's local is bound once: a second binding would box it.
            targets, value = _deffun_julia_targets(x.args[1]), recur(x.args[2])
            places = filter(a -> Meta.isexpr(a, :ref), targets)
            # In `(v[i], i) = …` the right side decides whether Julia stores at the old or
            # the new `i`. So, as in Stan, the left side neither reads a variable it
            # assigns, nor assigns one twice. Stan refuses `(v[1], v[2]) = …` as well, but
            # accepts it where `v` is a tuple, which only the types tell. Its order never
            # matters, so entries with different literal indices pass.
            again = _deffun_julia_ordered_target(targets)
            isnothing(again) || error(
                "@deffun ($fname): `$(x.args[1]) = …` assigns `$again` twice, or also reads it on the left. Stan refuses that, because the order would decide the result. Assign the parts one at a time."
            )
            isempty(places) && !any(turns_mutable, targets) && return Expr(:(=), recur(x.args[1]), value)
            target, stores = _deffun_julia_tuple_parts(x.args[1], a -> !(a isa Symbol) || turns_mutable(a))
            whole = gensym(:tuple)
            return Expr(:block, :($whole = $value), :($target = $whole), map(recur, stores)..., whole)
        elseif x.head === :(::) && length(x.args) == 2 && x.args[1] isa Symbol
            name, t = x.args
            ct, dims = _deffun_julia_local_type(t)
            isempty(dims) && error(
                "@deffun ($fname): Julia emission cannot allocate unsized local `$name::$t`; initialize it or remove `@juliacompat`."
            )
            tdims = map(size, dims)
            if ct isa Symbol
                tag = _deffun_julia_alloc_tag(ct, dims, static)
                value = :($stan._deffun_julia_alloc(
                    $Val{$(QuoteNode(tag))}(), ($(tdims...),), $(promote_args...)
                ))
                !isnothing(static) && ct === :row_vector && tag === :real && (value = :($stan._julia_row($value)))
                return Expr(:(=), name, mutable_rhs(name, value))
            elseif Meta.isexpr(ct, :call) && ct.args[1] === :typeof
                type_expr = recur(ct)
                return Expr(:(=), name, :($stan._deffun_julia_alloc_type($type_expr, ($(tdims...),))))
            end
            error(
                "@deffun ($fname): Julia emission cannot allocate computed local type `$t`; remove `@juliacompat`."
            )
        elseif x.head === :call
            # In `(v -> square(v))(x)`, the function is written there itself.
            f = _deffun_julia_written_function(x.args[1]) ? recur(x.args[1]) : x.args[1]
            positions = isnothing(static) || !_deffun_julia_plain_args(x.args[2:end]) || f in locals ? () :
                _deffun_julia_size_positions(f, length(x.args) - 1)
            args = [i in positions ? size(a) : recur(a) for (i, a) in enumerate(x.args[2:end])]
            return _deffun_julia_call(f, args, locals, def_mod, fname,
                rows !== false && (!isnothing(static) || f isa Symbol && _deffun_julia_row_call(f, def_mod, rows)), static)
        end
        Expr(x.head, map(recur, x.args)...)
    end

    # Names a size position of the body reads (directly or through `+`, `-`,
    # `*`): the candidates for a static companion.
    _deffun_julia_size_symbols!(out, x::Symbol) = push!(out, x)
    _deffun_julia_size_symbols!(out, x::Expr) = begin
        Meta.isexpr(x, :call) && x.args[1] in (:+, :-, :*) &&
            foreach(a -> _deffun_julia_size_symbols!(out, a), x.args[2:end])
        Meta.isexpr(x, :__deffun_julia_size__) && _deffun_julia_size_symbols!(out, x.args[1])
        out
    end
    _deffun_julia_size_symbols!(out, _) = out
    _deffun_julia_size_uses!(out, x, locals) = out
    _deffun_julia_size_uses!(out, x::Expr, locals) = begin
        if x.head === :call && !(x.args[1] in locals) && _deffun_julia_plain_args(x.args[2:end])
            for i in _deffun_julia_size_positions(x.args[1], length(x.args) - 1)
                _deffun_julia_size_symbols!(out, x.args[i + 1])
            end
        elseif x.head === :(::) && length(x.args) == 2 && Meta.isexpr(x.args[2], :ref)
            foreach(d -> _deffun_julia_size_symbols!(out, d), x.args[2].args[2:end])
        elseif x.head === :ref
            for i in x.args[2:end]
                _deffun_julia_range(i) && foreach(b -> _deffun_julia_size_symbols!(out, b), i.args[2:3])
            end
        end
        x.head === :__deffun_julia_size__ && _deffun_julia_size_symbols!(out, x.args[1])
        foreach(a -> _deffun_julia_size_uses!(out, a, locals), x.args)
        out
    end
    # Every binding of a name in the body (assignments, updates, loop variables,
    # closure arguments), and the locals written by index or by `.=`, `.+=` and the like.
    _deffun_julia_bindings!(counts, written, x) = counts
    _deffun_julia_bindings!(counts, written, x::Expr) = begin
        bind(n) = n isa Symbol && (counts[n] = get(counts, n, 0) + 1)
        if x.head === :(=) || _deffun_julia_fills(x.head) || !isnothing(_deffun_julia_update_op(x.head))
            for lhs in _deffun_julia_targets(x.args[1])
                if Meta.isexpr(lhs, :ref) || _deffun_julia_fills(x.head)
                    root = _deffun_julia_owner(lhs)
                    root isa Symbol && push!(written, root)
                else
                    bind(lhs)
                end
            end
        elseif x.head === :(::) && length(x.args) == 2
            bind(x.args[1])
        elseif x.head === :call && x.args[1] isa Symbol && endswith(string(x.args[1]), "!")
            union!(written, filter(a -> a isa Symbol, x.args[2:end]))
        elseif x.head === :for
            spec = x.args[1]
            for s in _block_statements(spec)
                Meta.isexpr(s, :(=)) && bind(s.args[1])
            end
        elseif x.head === :->
            lhs = x.args[1]
            foreach(a -> bind(_julia_arg_name(a)), Meta.isexpr(lhs, :tuple) ? lhs.args : (lhs,))
        end
        foreach(a -> _deffun_julia_bindings!(counts, written, a), x.args)
        counts
    end
    # Whether an assignment with this head writes into the memory its target has: `.=`, `.+=`, `.*=`.
    _deffun_julia_fills(head) = head in (
        :.=, :.+=, :.-=, :.*=, :./=, :.\=, :.^=, :.÷=, :.%=, :.|=, :.&=, :.⊻=, :.<<=, :.>>=, :.>>>=)
    # The local that `out[i] = v` or `out[i][j] = v` writes into, and all locals of
    # which an entry is itself written in place (`out[i][j] = v`, `out[i, j] = v`,
    # `out[i] .= v`). `numeric` holds the names known to hold numbers.
    _deffun_julia_write_root(x) = Meta.isexpr(x, :ref) ? _deffun_julia_write_root(x.args[1]) : x
    # The local whose memory a write into `p.a[i]` changes.
    _deffun_julia_owner(x) = Meta.isexpr(x, :ref) || Meta.isexpr(x, :.) && !Meta.isexpr(x.args[2], :tuple) ?
        _deffun_julia_owner(x.args[1]) : x
    # The variable whose field `p.a` is.
    _deffun_julia_field_owner(x) = nothing
    _deffun_julia_field_owner(x::Expr) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode ?
        (x.args[1] isa Symbol ? x.args[1] : _deffun_julia_field_owner(x.args[1])) : nothing
    # The indices of `out[i][j]`, one bracket at a time.
    _deffun_julia_brackets(x) = Meta.isexpr(x, :ref) ? Any[_deffun_julia_brackets(x.args[1])..., x.args[2:end]] : Any[]
    _deffun_julia_entry_writes!(out, x, numeric) = out
    _deffun_julia_entry_writes!(out, x::Expr, numeric) = begin
        if _deffun_julia_fills(x.head) || x.head === :(=) || !isnothing(_deffun_julia_update_op(x.head))
            for lhs in _deffun_julia_targets(x.args[1])
                root = _deffun_julia_owner(lhs)
                root isa Symbol || continue
                field = root !== _deffun_julia_write_root(lhs)
                inside = Meta.isexpr(lhs, :ref) ?
                    field || _deffun_julia_fills(x.head) || Meta.isexpr(lhs.args[1], :ref) ||
                        length(lhs.args) >= 3 && !haskey(numeric, root) :
                    field && _deffun_julia_fills(x.head)
                inside && push!(out, root)
            end
        end
        foreach(a -> _deffun_julia_entry_writes!(out, a, numeric), x.args)
        out
    end
    # What a call writes into. A function `f!`, an `@inline` function and a closure can write into
    # an array that they are given, also where it is an entry or a field (`f!(a[1], z)`,
    # `p(q.a, z)`), so the body that calls them writes that array (todo 1n39cpj). What is known of
    # a function is a set of `(place, by, at)`: it writes into its argument at `place`, which is a
    # number, the name of a keyword, or 0 for any of them. Where `by` is `nothing`, it always
    # does, and `at` is `:itself` where it does so itself (`_writes_anything` has `:unknown`). Otherwise
    # it hands the argument to another
    # function, which gets it at `at` (`nothing`: at the same place, as that function is called
    # itself): the one named `by`, or the one it is given itself as its argument
    # `by[1]`. The type of that function tells whether it writes (`_julia_writes`).
    #
    # In a `scope`, `known` has these sets for the functions of the block and for all names that
    # a body binds, and `made` those of the functions that a call of such a function gives back.
    # `gives` has the arguments that each function gives back itself (`_gives_back`). `own` has the
    # names of arguments, which can hold a function, and `here` the other names that the body binds.
    # A body inside another one refers to the scope `around` it, which has the other names
    # (`_places_of`): a copy of them for each closure of a body would cost the square of its length.
    # `asked` has the names whose sets were read, while `_settled_places!` looks. `changes` keeps what local
    # functions change (`_generator_changes`).
    struct _WriteScope
        known::Dict{Symbol,Set{Any}}
        made::Dict{Symbol,Set{Any}}
        gives::Dict{Symbol,Set{Any}}
        own::Set{Symbol}
        here::Set{Symbol}
        around::Union{Nothing,_WriteScope}
        def_mod::Any
        asked::Set{Symbol}
        changes::Dict{Symbol,Any}
    end
    _WriteScope(own, here, around, def_mod) = _WriteScope(Dict{Symbol,Set{Any}}(), Dict{Symbol,Set{Any}}(), Dict{Symbol,Set{Any}}(),
        own, here, around, def_mod, Set{Symbol}(), Dict{Symbol,Any}())
    _writes_scope(def_mod) = _WriteScope(Set{Symbol}(), Set{Symbol}(), nothing, def_mod)
    _binds(scope, name) = name in scope.own || name in scope.here
    # Whether a name is an argument (`:value`) or another variable (`:bound`) of a body, or `nothing`.
    _variable_of(::Nothing, name) = nothing
    _variable_of(scope, name) = name in scope.here ? :bound : name in scope.own ? :value : _variable_of(scope.around, name)
    # The set of a name in `known`, `made` or `gives` (`of`), or `nothing`. What is read from around is kept.
    _places_of(::Nothing, of, name) = nothing
    _places_of(scope, of, name) = begin
        all = getproperty(scope, of)
        push!(scope.asked, name)
        haskey(all, name) && return all[name]
        _binds(scope, name) && return nothing
        places = _places_of(scope.around, of, name)
        isnothing(places) ? nothing : (all[name] = of === :gives ? _given_inside(places, scope) : _places_inside(places, scope, of === :made))
    end
    _has_places(scope, name) = !isnothing(_places_of(scope, :known, name)) || !isnothing(_variable_of(scope, name))
    # A function from outside can be decided by a name that means something else here. What it has `made` can
    # also stand for a value with such a name.
    _places_inside(places, scope, made=false) = begin
        hidden(n) = _binds(scope, n)
        gone(place) = made && place isa Tuple && place[1] === :outer && any(hidden, _syntax_names(place[2]))
        any(((place, by, _),) -> hidden(by) || gone(place), places) || return places
        Set{Any}(hidden(by) ? (place, nothing, nothing) : (place, by, at) for (place, by, at) in places if !gone(place))
    end
    _given_inside(places, scope) = begin
        hidden(n) = _binds(scope, n)
        Set{Any}((place isa Tuple && !_goes_through(place) && hidden(_deffun_julia_owner(only(place))) ? (:_,) : place,
            _each_need(d -> hidden(d[1] isa Expr ? _deffun_julia_owner(d[1]) : d[1]) ? nothing : (d,), needs), counts) for (place, needs, counts) in places)
    end
    _inner_scope(params, body, scope) = begin
        own = Set{Symbol}(n for p in params for n in _deffun_julia_parameter_names(p))
        given = _given_values!(OrderedDict{Symbol,Vector{Any}}(), body)
        bound = union!(Set{Symbol}(keys(_deffun_julia_bindings!(Dict{Symbol,Int}(), Set{Symbol}(), body))), keys(given))
        inner = _WriteScope(own, bound, scope, scope.def_mod)
        asked = Set{Symbol}()
        for (name, functions) in given
            around = _has_places(scope, name)
            inner.known[name] = name in own ? Set{Any}(((0, name, nothing),)) : around ? copy(_places_inside(_function_places(name, scope), inner)) : Set{Any}()
            inner.made[name] = name in own || around ? _writes_anything() : Set{Any}()
            # Only of a name that always is the same closure is it known here what that gives back.
            name in own || around || length(functions) > 1 || isnothing(_given_closure(only(functions))) ? push!(asked, name) :
                (inner.gives[name] = Set{Any}())
        end
        foreach(name -> inner.gives[name] = _gives_as_variable(name), asked)
        _settled_places!(inner, given, given, asked)
    end
    # Adds what the functions `given` to each name write into and give back, and what those that they
    # give back write into. The type of the names `asked` tells what they give back.
    # The functions of a name are looked at again only where the sets of a name that they ask for have grown.
    _settled_places!(scope, given, makers=given, asked=()) = begin
        left = collect(Symbol, union(keys(given), keys(makers)))
        waiting, asking = Set{Symbol}(left), Dict{Symbol,Set{Symbol}}()
        while !isempty(left)
            name = popfirst!(left)
            delete!(waiting, name)
            empty!(scope.asked)
            known, made, gives = Set{Any}(), Set{Any}(), Set{Any}()
            for f in get(given, name, ())
                closure = _given_closure(f)
                inner = isnothing(closure) ? nothing : _inner_scope(closure[2], closure[3], scope)
                union!(known, isnothing(closure) ? _call_places(f, scope) : _written_places(closure[2], closure[3], scope, inner))
                isnothing(closure) || name in asked || union!(gives, _given_back(closure[2], closure[3], scope, inner))
                name in asked && Meta.isexpr(f, :call) && union!(gives, _held_by_call(f, scope))
                makers === given && union!(made, isnothing(closure) ? _made_places(f, scope) : _result_places(closure[2], closure[3], scope, inner))
            end
            makers === given || foreach(f -> union!(made, _made_places(f, scope)), get(makers, name, ()))
            foreach(n -> push!(get!(Set{Symbol}, asking, n), name), scope.asked)
            grown = false
            for (all, found) in ((scope.known, known), (scope.made, made), (scope.gives, gives))
                isempty(found) && continue
                before = length(all[name])
                grown |= length(union!(all[name], found)) > before
            end
            grown || continue
            for n in get(asking, name, ())
                n in waiting || (push!(waiting, n); push!(left, n))
            end
        end
        empty!(scope.asked)
        scope
    end
    # All values that a body gives its names, as far as they are written there: `rd` after
    # `f = rd`, and `fs` for `for f in fs` or `fs[1] = f`, as an entry counts as its array. The
    # argument of a closure can be anything (`nothing`).
    _given_values!(out, x) = out
    _given_values!(out, x::Expr) = begin
        x.head in (:quote, :inert) && return out
        give(t, value) = nothing
        give(t::Symbol, value) = push!(get!(Vector{Any}, out, t), value)
        give(t::Expr, value) = if Meta.isexpr(t, (:tuple, :parameters))
            each = Meta.isexpr(value, :tuple) && length(value.args) == length(t.args) && _deffun_julia_plain_args(value.args) && _deffun_julia_plain_args(t.args)
            foreach(((i, a),) -> give(a, each ? value.args[i] : value), enumerate(t.args))
        else
            root = t.head in (:(::), :..., :kw) ? t.args[1] : _deffun_julia_owner(t)
            root === t || give(root, value)
        end
        # What `enumerate` counts is a number.
        entry(t, c) = Meta.isexpr(c, :call) && c.args[1] in (:enumerate, :zip) && Meta.isexpr(t, :tuple) &&
            length(t.args) == length(c.args) - (c.args[1] === :zip) ?
            foreach(entry, t.args, c.args[1] === :zip ? c.args[2:end] : Any[0, c.args[2:end]...]) : give(t, c)
        closure = _deffun_julia_closure(x)
        if !isnothing(closure)
            give(closure[1], x)
            foreach(n -> give(n, nothing), Symbol[n for p in closure[2] for n in _deffun_julia_parameter_names(p)])
            return _given_values!(out, closure[3])
        elseif x.head in (:for, :generator, :filter)
            for s in (x.head === :for ? _block_statements(x.args[1]) : x.args[2:end])
                Meta.isexpr(s, :(=), 2) || (_given_values!(out, s); continue)
                entry(s.args...)
                _given_values!(out, s.args[2])
            end
            return _given_values!(out, x.args[x.head === :for ? 2 : 1])
        elseif x.head === :(=) && length(x.args) == 2
            give(x.args...)
        elseif _deffun_julia_fills(x.head) || !isnothing(_deffun_julia_update_op(x.head))
            give(x.args[1], nothing)
        end
        foreach(a -> _given_values!(out, a), x.args)
        out
    end
    _parameter_places(params) = begin
        place_of, i = Dict{Symbol,Any}(), 0
        for p in params
            named = Meta.isexpr(p, :parameters)
            named || (i += 1)
            foreach(n -> place_of[n] = named ? n : Meta.isexpr(p, :...) ? 0 : i, _deffun_julia_parameter_names(p))
        end
        place_of
    end
    # The arguments whose default can have the array of another argument, as `(u, v)` for `u = v`, `u = v[1]`,
    # `u = same(v)` and `u = (; a = v)`.
    _default_arrays(params, scope) = begin
        place_of = _parameter_places(params)
        given = Iterators.flatten(Meta.isexpr(p, :parameters) ? p.args : (p,) for p in params)
        out = Tuple{Symbol,Symbol}[]
        for p in given
            Meta.isexpr(p, :kw, 2) && length(_deffun_julia_parameter_names(p)) == 1 || continue
            u = only(_deffun_julia_parameter_names(p))
            held = (_deffun_julia_owner(b) for a in _written_out(p.args[2], scope) for (b, _) in _standing_for(a, scope))
            foreach(v -> v isa Symbol && haskey(place_of, v) && push!(out, (u, v)), unique!(Any[_deffun_julia_owner(p.args[2]), held...]))
        end
        out
    end
    # `inner` is the `_inner_scope` of the body, where it is known already.
    _written_places(params, body, scope, inner=nothing) = begin
        place_of = _parameter_places(params)
        apart = _assigned_apart(params, body, scope, inner)
        inner = apart === body && !isnothing(inner) ? inner : _inner_scope(params, apart, scope)
        body = apart
        places, written = Set{Any}(), Set{Symbol}()
        _deffun_julia_bindings!(Dict{Symbol,Int}(), written, body)
        foreach(n -> haskey(place_of, n) && push!(places, (place_of[n], nothing, :itself)), written)
        reads = nothing
        for (a, by, at, _) in _handed_over!(Any[], body, inner)
            given = by isa Symbol ? get(place_of, by, nothing) : nothing
            written_at(place) = push!(places, isnothing(given) ? (place, by, at) : given === 0 ? (place, nothing, nothing) : (place, (given,), at))
            place = get(place_of, _deffun_julia_owner(a), nothing)
            isnothing(place) || (written_at(place); continue)
            # What a local function gives back, as `h` with `h = g` or `z -> v`.
            a isa Union{Symbol,Expr} || continue
            isnothing(reads) && (reads = _deffun_julia_function_reads(body, _given_functions(body, keys(place_of), inner)))
            foreach(n -> haskey(place_of, n) && written_at(place_of[n]), _held_by_function(a, reads))
        end
        # A call that leaves out `u` in `f(v, u = v)` writes into `v` where the body writes into `u`.
        for (u, v) in reverse(_default_arrays(params, inner))
            foreach(((place, by, at),) -> place == place_of[u] &&
                push!(places, (place_of[v], by, at === :itself ? nothing : at)), collect(places))
        end
        places
    end
    # The same for the function that a call gives back, as `mk(t)` with `mk(t) = u -> t * sum(u)`.
    # Where an argument of `mk` decides, `by` is `(:of, place)`. An argument that the function holds and
    # gives back is there as `((:held, place), needs, counts)` (`_gives_back`).
    _result_places(params, body, scope, inner=nothing) = begin
        results = _results!(copy(_deffun_julia_outcomes(body)), body)
        gives(r) = r isa Symbol || !isnothing(_deffun_julia_closure(r)) || Meta.isexpr(r, :if) ||
            Meta.isexpr(r, :call) && r.args[1] isa Symbol && !Base.isoperator(r.args[1]) &&
                (!isnothing(_places_of(scope, :made, r.args[1])) || isnothing(scope.def_mod) || !_module_binds(scope.def_mod, r.args[1]) ||
                    !isnothing(_noted_places(_module_global(scope.def_mod, r.args[1]), _made_place)))
        all(gives, results) || return _writes_anything()
        place_of = _parameter_places(params)
        inner = isnothing(inner) ? _inner_scope(params, body, scope) : inner
        places = Set{Any}(begin
            given = by isa Symbol ? get(place_of, by, nothing) : nothing
            isnothing(given) ? (place, by, at) : given === 0 ? (place, nothing, nothing) : (place, (:of, given), at)
        end for r in results for (place, by, at) in _call_places(r, inner))
        # What the functions that it gives back hold, one call later. A name means nothing outside, so
        # what is decided by one isn't known there.
        keep(b, n, needs, counts) = begin
            names = _syntax_names(b)
            k = b isa Symbol ? get(place_of, b, nothing) : nothing
            any(in(inner.here), names) || k === 0 || isnothing(k) && any(m -> haskey(place_of, m), names) || n > _MOST_CALLS ||
                push!(places, (isnothing(k) ? (:outer, b, n) : (:held, 1, k, n), needs === () ? () : nothing, counts))
        end
        for r in results
            foreach(((b, needs, counts),) -> b isa Tuple && !_goes_through(b) && keep(only(b), 2, needs, counts),
                Meta.isexpr(r, :call) ? _held_by_call(r, inner) : _gives_back(r, inner))
            for (place, needs, counts) in _made_places(r, inner)
                place isa Tuple || continue
                place[1] === :outer ? keep(place[2], place[3] + 1, needs, counts) : place[4] >= _MOST_CALLS ||
                    push!(places, ((:held, place[2] + 1, place[3], place[4] + 1), needs, counts))
            end
        end
        places
    end
    # A made function has what it holds in the same set, as `(place, needs, counts)`: `(:held, j, k, n)`
    # for the argument at `k` of the `j`th call, which the `n`th call gives back itself, and
    # `(:outer, b, n)` for `b` from outside. `mkc(v) = z -> v` has `(:held, 1, 1, 2)`.
    _MOST_CALLS = 4
    # The same for what the call `x` gives: there is one call less to come.
    _later_by_call(x, scope) = begin
        out, given = Any[], _given_arguments(x)
        for (place, needs, counts) in _made_places(x.args[1], scope)
            place isa Tuple || continue
            if place[1] === :outer
                push!(out, ((:outer, place[2], place[3] - 1), needs, counts))
            elseif place[2] > 1
                push!(out, ((:held, place[2] - 1, place[3], place[4] - 1), needs, counts))
            else
                foreach(((b, more),) -> push!(out, ((:outer, b, place[4] - 1), _both_needs(needs, more), counts)),
                    (s for (k, a) in given if k === place[3] for s in _standing_for(a, scope)))
            end
        end
        out
    end
    # What `mkc(w)` holds and gives back when it is called (`_gives_back`).
    _held_by_call(x, scope) = Any[((place[2],), needs, counts) for (place, needs, counts) in _later_by_call(x, scope) if place[1] === :outer && place[3] == 1]
    _results!(out, x) = out
    _results!(out, x::Expr) = begin
        x.head in (:->, :quote, :inert) && return out
        x.head === :return && append!(out, _deffun_julia_outcomes(x.args[1]))
        foreach(a -> _results!(out, a), x.args)
        filter!(r -> !Meta.isexpr(r, :return), out)
    end
    # The call that keeps what a function writes into, for its callers in other blocks.
    _deffun_julia_noted_writes(f, params, body, def_mod, peers) = begin
        body = _plain_callees(body, def_mod, peers.own)
        inner = _inner_scope(params, body, peers.writes)
        places = sort!(collect(Any, _written_places(params, body, peers.writes, inner)); by=repr)
        # Any of them can get a method that writes in a later block, so its type is asked too.
        always = Set{Any}(place for (place, by, _) in places if isnothing(by))
        later(place, by) = by isa Symbol && !(place in always) && !isnothing(def_mod)
        through = [at => Expr(:tuple, (Expr(:tuple, _deffun_julia_if_defined(_plain_spelling(by)), :($Val{$(QuoteNode(to))}()))
            for (place, by, to) in places if place === at && later(place, by))...) for at in unique(place for (place, by, _) in places if later(place, by))]
        # A name means nothing in another module, so what a later function decides, this one's type tells.
        named((by, _...)) = by isa Symbol
        # Nor can one's own argument and a later function decide together (`f(later(v))`).
        gives = Any[(place, isnothing(needs) || allequal(map(named, needs)) ? needs : nothing, counts)
            for (place, needs, counts) in _given_back(params, body, peers.writes, inner) if !(place isa Tuple) || _goes_through(place)]
        always_given = Set{Any}((place, counts) for (place, needs, counts) in gives if needs === ())
        filter!(((place, needs, counts),) -> needs === () || !((place, counts) in always_given), gives)
        sort!(gives; by=repr)
        by_later(needs) = !isnothing(needs) && any(named, needs)
        gives_later = [:(($(QuoteNode(place)), $counts, $(QuoteNode(Expr(:tuple, (:(($(_deffun_julia_if_defined(_plain_spelling(by))), $(Val(to)), $(Val(n))))
            for (by, to, n) in needs)...))))) for (place, needs, counts) in gives if by_later(needs)]
        gives = unique!(Any[(place, by_later(needs) ? ((:later, nothing, nothing),) : needs, counts) for (place, needs, counts) in gives])
        mod = isnothing(def_mod) ? :(@__MODULE__) : def_mod
        # The callers of a function that had no such method don't ask its type.
        old = isnothing(def_mod) || endswith(string(f), "!") || !_module_binds(def_mod, f) ? nothing : _module_global(def_mod, f)
        isempty(places) || !(old isa Function) || !Base.invokelatest(_julia_declares, old) || !isnothing(_noted_places(old)) ||
            @warn "`$(_plain_spelling(f))` gets a method here that writes into its argument, and it had only methods that don't. The Julia method of a function " *
                "that calls `$(_plain_spelling(f))` and is defined already makes no copy for it, so the caller's array can change. Define this method before the functions that call it."
        quote
            $stan._register_julia_writes!($f, $(QuoteNode(Tuple(p for p in places if !(p[2] isa Symbol)))), $(QuoteNode(Tuple(through))), $mod)
            $stan._register_julia_gives!($f, $(QuoteNode(Tuple(gives))), ($(gives_later...),), $mod)
        end
    end
    # And what a function that it gives back writes into, where that is known.
    _deffun_julia_noted_results(f, params, body, def_mod, peers) = begin
        # By now the scope says of each `@inline` function of the block that it can get another method.
        places = _result_places(params, _plain_callees(body, def_mod, peers.own), peers.writes)
        places = filter(((place, _...),) -> !(place isa Tuple && place[1] === :outer), places)
        # A function that it calls can get a method that writes in a later block, so the type of the
        # closure is asked.
        if any(((place, by, _),) -> by isa Symbol || place === 0 && isnothing(by), places)
            held = filter(((place, _...),) -> place isa Tuple, places)
            # Another method can have told more.
            isempty(held) && (isnothing(def_mod) || !_module_binds(def_mod, f) || isnothing(_noted_places(_module_global(def_mod, f), _made_place)) && return nothing)
            places = union!(_writes_anything(), held)
        end
        :($stan._register_julia_places!($stan._made_place, $f, $(QuoteNode(Tuple(sort!(collect(Any, places); by=repr)))),
            $(isnothing(def_mod) ? :(@__MODULE__) : def_mod)))
    end
    # An argument that a function assigns and also writes into is a variable of its own from the
    # assignment on, as in Stan code (`_copy_assigned_args`). The body with these variables.
    _assigned_apart(params, body, scope, inner=nothing) = body
    _assigned_apart(params, body::Expr, scope, inner=nothing) = begin
        names = Symbol[n for p in params for n in _deffun_julia_parameter_names(p)]
        assigned = isempty(names) ? Set{Symbol}() : Set{Symbol}(_udf_rebinds!(_udf_new_rebinds(names), body, names).rebound)
        isempty(assigned) && return body
        written = Set{Symbol}()
        _deffun_julia_bindings!(Dict{Symbol,Int}(), written, body)
        foreach(((a, _...),) -> (root = _deffun_julia_owner(a)) isa Symbol && push!(written, root),
            _handed_over!(Any[], body, isnothing(inner) ? _inner_scope(params, body, scope) : inner))
        apart = intersect(assigned, written)
        isempty(apart) ? body : _copy_assigned_args(body, names, apart; inlined=false, at_once=true)
    end
    # The same for a function and all closures in it.
    _deffun_julia_own_arguments(params, body, scope) =
        _assigned_apart(params, _closures_apart(body, _inner_scope(params, body, scope)), scope)
    _closures_apart(x, scope) = x
    _closures_apart(x::Expr, scope) = x.head in (:quote, :inert) ? x :
        x.head === :-> ? Expr(:->, x.args[1], _deffun_julia_own_arguments(_deffun_julia_closure(x)[2], x.args[2], scope)) :
        Expr(x.head, map(a -> _closures_apart(a, scope), x.args)...)
    # Nothing is known. Where such a function is called, its type tells (`_deffun_julia_mark_owned`).
    _writes_anything() = Set{Any}(((0, nothing, :unknown),))
    # What a call of `f` writes into. A tuple or an array stands for any function in it.
    _call_places(f, scope) = begin
        places = Set{Any}()
        for g in _deffun_julia_outcomes(f)
            closure = _given_closure(g)
            union!(places, !isnothing(closure) ? _written_places(closure[2], closure[3], scope) :
                isnothing(g) ? _writes_anything() : g isa Symbol ? _function_places(g, scope) : g isa Expr ? _value_places(g, scope) : _resolved_places(g))
        end
        places
    end
    # The body of a closure that Stan code is made from has the functions themselves (forward.jl `_same_lists`).
    _resolved_places(f) = (g = _resolved_function(f); isnothing(g) ? () : something(_noted_places(g), _named_writer(g) ? _writes_anything() : ()))
    _resolved_function(f) = nothing
    _resolved_function(f::Function) = f
    _resolved_function(f::GlobalRef) = isdefined(f.mod, f.name) ? _resolved_function(getglobal(f.mod, f.name)) : nothing
    _named_writer(f::Function) = endswith(string(nameof(f)), "!")
    _given_closure(f) = _deffun_julia_closure(f)
    _given_closure(f::Tuple) = f
    _value_places(x, scope) = begin
        x.head === :call && return _made_by_call(x, scope)
        # An argument, or one's own function of that name.
        x.head === :__deffun_julia_either__ && return union(_call_places(x.args[1], scope),
            x.args[2] isa _JuliaOwnFunction ? _function_places(_own_spelling(_own_name(x.args[2])), scope) : _call_places(x.args[2], scope))
        x.head in (:tuple, :vect, :parameters) && return union(Set{Any}(), map(a -> _call_places(a, scope), x.args)...)
        x.head in (:kw, :(=)) && return _call_places(x.args[2], scope)
        x.head in (:(::), :...) && return _call_places(x.args[1], scope)
        x.head in (:ref, :.) || return _writes_anything()
        root = _deffun_julia_owner(x)
        root isa Symbol && _has_places(scope, root) && return _function_places(root, scope)
        named = _module_path(x, scope.def_mod)
        isnothing(named) ? _writes_anything() : something(_noted_places(something(named)),
            endswith(string(x.args[2].value), "!") ? _writes_anything() : Set{Any}())
    end
    # What `Other.f` stands for.
    _module_path(x, mod) = nothing
    _module_path(x::Symbol, mod) = isnothing(mod) || !_module_binds(mod, x) ? nothing : Some(_module_global(mod, x))
    _module_path(x::Expr, mod) = begin
        Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
        around = _module_path(x.args[1], mod)
        !isnothing(around) && something(around) isa Module && isdefined(something(around), x.args[2].value) ?
            Some(getglobal(something(around), x.args[2].value)) : nothing
    end
    _function_places(f::Symbol, scope) = begin
        places = _places_of(scope, :known, f)
        isnothing(places) || return places
        by_type, variable = Set{Any}(((0, f, nothing),)), _variable_of(scope, f)
        isnothing(variable) || return variable === :value ? by_type : _writes_anything()
        named = endswith(string(f), "!") ? _writes_anything() : ()
        (Base.isoperator(f) || isnothing(scope.def_mod) || !_deffun_julia_generic_call(f, scope.def_mod)) && return named
        # One that is defined later.
        _module_binds(scope.def_mod, f) || return by_type
        noted = _noted_places(_module_global(scope.def_mod, f))
        isnothing(noted) ? named : union!(noted, by_type)
    end
    # What the function that a call gives back writes into, as `f` after `f = mk(t)`. It can be
    # anything where nothing is known of `mk`.
    _made_places(f, scope) = begin
        places = Set{Any}()
        for g in _deffun_julia_outcomes(f)
            # `(g = mk(z))(w)` (`_named_callees`).
            Meta.isexpr(g, :(=), 2) && (union!(places, _made_places(g.args[2], scope)); continue)
            closure = _given_closure(g)
            union!(places, !isnothing(closure) ? _result_places(closure[2], closure[3], scope) :
                g isa Symbol ? _function_results(g, scope) : _writes_anything(),
                Meta.isexpr(g, :call) ? filter(((place, _...),) -> place[end] > 1, _later_by_call(g, scope)) : ())
        end
        places
    end
    _function_results(f, scope) = begin
        places = _places_of(scope, :made, f)
        isnothing(places) || return places
        (!isnothing(_variable_of(scope, f)) || isnothing(scope.def_mod) || !_module_binds(scope.def_mod, f)) && return _writes_anything()
        something(_noted_places(_module_global(scope.def_mod, f), _made_place), _writes_anything())
    end
    _made_by_call(x, scope) = begin
        places, given = Set{Any}(), _given_arguments(x)
        for (place, by, at) in _made_places(x.args[1], scope)
            place isa Tuple && continue
            by isa Tuple && by[1] === :of || (push!(places, (place, by, at)); continue)
            functions = filter(g -> g[1] === by[2], given)
            if length(functions) != 1
                union!(places, _writes_anything())
            elseif isnothing(at)
                # It gives back that function itself.
                union!(places, _call_places(functions[1][2], scope))
            else
                foreach(((b, t, _),) -> push!(places, b isa Tuple ? (place, nothing, nothing) : (place, b, t)), _place_deciders(functions[1][2], at, scope))
            end
        end
        places
    end
    # Which arguments a call of `f` gives back itself, as `idf(v) = v` does with its first. In Stan
    # code such a call of an `@inline` function, a function `f!` or a closure stands for the argument,
    # so `put(idf(w), z)` writes `w`. What another function gives is a value. The set has
    # `(place, needs, counts)`: the place as above, or `(name,)` for a variable from outside, and
    # `counts` the least and the greatest number of arguments of the method, or `nothing`. It does so if
    # each `(by, at, n)` of `needs` holds: the function `by` gives back its argument at `at`, called
    # with `n` ones (`_julia_gives_back`). With none it always does, and `nothing` is unknown.
    # `(:through, k)` stands for what the closure at the place `k` holds and gives back, as in `ap(f, z) = f(z)`.
    _goes_through(place) = place isa Tuple && length(place) == 2
    _gives_by_type(name) = Set{Any}(((0, ((name, nothing, nothing),), nothing),))
    # A variable can be a closure that gives back what it holds, as `g(1.0)` does with `g = z -> w`. Of
    # `fs.get` and `fs[1]` that function decides, and not the others in `fs`.
    _gives_as_variable(name, f=name) = begin
        by = _is_plain_part(f) ? f : name
        push!(_gives_by_type(by), ((name,), ((by, _OUTSIDE, nothing),), nothing))
    end
    _is_plain_part(x) = x isa Symbol
    _is_plain_part(x::Expr) = _is_plain_part(x.args[1]) && (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode || Meta.isexpr(x, :ref, 2) && x.args[2] isa Integer)
    _gives_back(f, scope) = begin
        closure = _given_closure(f)
        isnothing(closure) || return _given_back(closure[2], closure[3], scope)
        unknown = Set{Any}(((0, nothing, nothing),))
        noted(g, name, otherwise) = begin
            places = _noted_places(g, _given_place)
            isnothing(places) ? otherwise :
                Set{Any}((place, _each_need(((by, at, n),) -> ((by === :later ? name : by, at, n),), needs), counts) for (place, needs, counts) in places)
        end
        # `(g = mk(z))(w)` (`_named_callees`).
        Meta.isexpr(f, :(=), 2) && f.args[1] isa Symbol &&
            return union!(_gives_by_type(f.args[1]), Meta.isexpr(f.args[2], :call) ? _held_by_call(f.args[2], scope) : ())
        Meta.isexpr(f, :call) && return union!(unknown, _held_by_call(f, scope))
        if Meta.isexpr(f, (:ref, :.))
            root = _deffun_julia_owner(f)
            root isa Symbol && _has_places(scope, root) && return _gives_as_variable(root, f)
            named = _module_path(f, scope.def_mod)
            return isnothing(named) ? unknown : noted(something(named), root, unknown)
        end
        resolved = _resolved_function(f)
        isnothing(resolved) || return noted(resolved, f, _named_writer(resolved) ? Set{Any}(((0, (), nothing),)) : Set{Any}())
        f isa Symbol || return unknown
        places = _places_of(scope, :gives, f)
        isnothing(places) || return places
        isnothing(_variable_of(scope, f)) || return _gives_as_variable(f)
        named = endswith(string(f), "!") ? Set{Any}(((0, (), nothing),)) : Set{Any}()
        (Base.isoperator(f) || isnothing(scope.def_mod) || !_deffun_julia_generic_call(f, scope.def_mod)) && return named
        # One that is defined later.
        _module_binds(scope.def_mod, f) || return _gives_by_type(f)
        g = _module_global(scope.def_mod, f)
        places = noted(g, f, named)
        # One that is known can get another method in a later block.
        isnothing(_noted_places(g, _given_place)) ? places : union!(places, _gives_by_type(f))
    end
    # What `with` makes of each one, which is `nothing` where it isn't known, or all that it needs.
    _each_need(with, ::Nothing) = nothing
    _each_need(with, needs::Tuple) = foldl(_both_needs, map(with, needs); init=())
    _both_needs(a, b) = isnothing(a) || isnothing(b) ? nothing : Tuple(unique((a..., b...)))
    _given_back(params, body, scope, inner=_inner_scope(params, body, scope)) = begin
        place_of, given = _parameter_places(params), Set{Any}()
        names = collect(Symbol, keys(place_of))
        assigned = isempty(names) || !(body isa Expr) ? Set{Symbol}() : _udf_rebinds!(_udf_new_rebinds(names), body, names).rebound
        # What stands for one that is not given: `u` in `f(v, u = v)`, at its place.
        positional = filter(p -> !Meta.isexpr(p, :parameters), params)
        optional = Dict{Symbol,Any}(only(_deffun_julia_parameter_names(p)) => (i, p.args[2]) for (i, p) in enumerate(positional)
            if Meta.isexpr(p, (:kw, :(=)), 2) && length(_deffun_julia_parameter_names(p)) == 1)
        least = count(p -> !Meta.isexpr(p, (:kw, :(=), :...)), positional)
        most = any(p -> Meta.isexpr(p, :...), positional) ? typemax(Int) : length(positional)
        # `ap(f, z) = f(z)` gives back what the closure `f` holds and gives back, and so does `idf(ap(f, z))`.
        own_place(n) = n isa Symbol && !(n in assigned) && !(n in inner.here) ? get(place_of, n, 0) : 0
        through(x) = Any[]
        through(x::Expr) = begin
            x.head === :call || return Any[]
            own_place(x.args[1]) === 0 || return Any[own_place(x.args[1])]
            places, out = _given_arguments(x), Any[]
            for (place, needs, _) in _gives_back(x.args[1], inner), (p, a) in places
                _goes_through(place) && p === place[2] ? push!(out, own_place(a)) :
                    !(place isa Tuple) && needs === () && (place === 0 || p === place) && append!(out, through(a))
            end
            unique!(filter!(!=(0), out))
        end
        add(x, least, most) = begin
            foreach(k -> push!(given, ((:through, k), (), (least, most))), through(x))
            added(x, least, most)
        end
        added(x, least, most) = for (b, needs) in _standing_for(x, inner)
            root = _deffun_julia_owner(b)
            # A variable of the function itself is a value.
            root isa Symbol && !(root in assigned) && (haskey(place_of, root) || !(root in inner.here)) || continue
            needs = _each_need(needs) do (by, at, n)
                by isa Expr && (haskey(place_of, _deffun_julia_owner(by)) || _deffun_julia_owner(by) in inner.here) && (by = _deffun_julia_owner(by))
                k = get(place_of, by, nothing)
                k === 0 || by in inner.here ? nothing : ((isnothing(k) ? by : (k,), at, n),)
            end
            i, value = get(optional, root, (0, nothing))
            i === 0 || least >= i || add(value, least, min(most, i - 1))
            most >= i && push!(given, (get(place_of, root, (root,)), needs, (max(least, i), most)))
        end
        # One that is chosen, as in `z > 0.0 ? v : u`, is a value in Stan code.
        # A record that is written out there holds its parts themselves, as `(; a = v, b = 2.0)` does.
        parts(x) = Meta.isexpr(x, :tuple) || _makes_record(x, inner) ? _written_out(x, inner) : Any[x]
        foreach(x -> foreach(part -> add(part, least, most), parts(x)), _returned!(Any[_last_value(body)], body))
        given
    end
    _last_value(x) = Meta.isexpr(x, :block) && !isempty(x.args) ? _last_value(x.args[end]) : x
    _returned!(out, x) = out
    _returned!(out, x::Expr) = begin
        x.head in (:->, :quote, :inert) && return out
        x.head === :return && push!(out, _last_value(x.args[1]))
        foreach(a -> _returned!(out, a), x.args)
        out
    end
    # The variables, entries and fields that an expression stands for in Stan code, as
    # `(place, needs)` with what decides (`_gives_back`): a name, `a[1]` and `q.a` for themselves, a
    # call for what it gives back, and anything else, such as `a[1:2]`, for none.
    _standing_for(x, scope) = x isa Symbol ? Any[(x, ())] : Any[]
    _standing_for(x::Expr, scope) = begin
        if x.head === :ref ? !any(i -> _deffun_julia_range(i) || i === :(:), x.args[2:end]) : Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
            return Any[(Expr(x.head, b, x.args[2:end]...), needs) for (b, needs) in _standing_for(x.args[1], scope)]
        end
        x.head === :call || return Any[]
        out = Any[]
        for (place, a, needs) in _given_by_call(x, scope)
            place isa Tuple ? push!(out, (a, needs)) :
                foreach(((b, more),) -> push!(out, (b, _both_needs(needs, more))), _standing_for(a, scope))
        end
        unique!(out)
    end
    _always_stands(stands) = any(((_, needs),) -> needs === (), stands)
    # The arguments that a call gives back, as `(place, argument, needs)`.
    _given_by_call(x, scope) = begin
        given, out = _given_arguments(x), Any[]
        n = any(a -> Meta.isexpr(a, :...), x.args[2:end]) ? nothing : count(a -> !Meta.isexpr(a, (:parameters, :kw)), x.args[2:end])
        fits(counts, n) = isnothing(counts) || isnothing(n) || counts[1] <= n <= counts[2]
        # What the argument at `p` needs, one for each way. A function that is handed on decides itself.
        ways(p, (by, at, m)) = begin
            by isa Tuple || return Any[((by, something(at, Some(p)), isnothing(at) ? n : m),)]
            functions = filter(g -> g[1] === by[1], given)
            length(functions) == 1 || return Any[nothing]
            Any[_each_need(((g, t, l),) -> g isa Tuple ? nothing : ((g, something(t, Some(at)), isnothing(t) ? m : l),), needs)
                for (i, needs, inside) in _gives_back(functions[1][2], scope) if !(i isa Tuple) && (i === 0 || at === 0 || i === at) && fits(inside, m)]
        end
        for (place, needs, counts) in _gives_back(x.args[1], scope)
            fits(counts, n) || continue
            if _goes_through(place)
                functions = filter(g -> g[1] === place[2], given)
                length(functions) == 1 || continue
                foreach(((b, more, _),) -> b isa Tuple && !_goes_through(b) && push!(out, (b, only(b), more)), _gives_back(functions[1][2], scope))
                continue
            end
            place isa Tuple && (push!(out, (place, only(place), _each_need(((by, at, l),) -> by isa Tuple ? nothing :
                ((by, at, at === _OUTSIDE && isnothing(l) ? n : l),), needs))); continue)
            for (p, a) in given
                place === 0 || p === 0 || p === place || continue
                all = isnothing(needs) ? Any[nothing] : foldl((some, d) -> Any[_both_needs(b, c) for b in some for c in ways(p, d)], needs; init=Any[()])
                foreach(way -> push!(out, (p, a, way)), all)
            end
        end
        out
    end
    # `mk(z)(w)` as `(g = mk(z))(w)` and `mk(z).put(w)` as `(g = mk(z).put)(w)`, so that the type of `g` can
    # be asked for. So is the `mk(z)` of `ap(mk(z), w)`, if it decides what `ap` gives back.
    _named_callees(x, scope) = x
    _named_callees(x::Expr, scope) = begin
        x.head in (:quote, :inert) && return x
        args = map(a -> _named_callees(a, scope), x.args)
        x.head === :call || return Expr(x.head, args...)
        named(a) = Meta.isexpr(a, :call) ? Expr(:(=), gensym(:called), a) : a
        deciding = Set{Any}(only(by) for (_, needs, _) in _gives_back(x.args[1], scope) if !isnothing(needs) for (by, _...) in needs if by isa Tuple)
        first_place = Meta.isexpr(get(args, 2, nothing), :parameters) ? 2 : 1
        made(a) = Meta.isexpr(a, (:ref, :.)) && Meta.isexpr(_deffun_julia_owner(a), :call)
        Expr(:call, (i == 1 && made(a) ? Expr(:(=), gensym(:called), a) : i == 1 || i - first_place in deciding ? named(a) : a for (i, a) in enumerate(args))...)
    end
    # The arguments of a call as pairs of place and value. After `x...` the places aren't known.
    _given_arguments(x) = begin
        given, i, counted = Any[], 0, true
        for a in x.args[2:end]
            if Meta.isexpr(a, (:parameters, :kw))
                for k in (a.head === :kw ? (a,) : a.args)
                    push!(given, Meta.isexpr(k, :kw) ? k.args[1] => k.args[2] : k isa Symbol ? k => k :
                        Meta.isexpr(k, :., 2) && k.args[2] isa QuoteNode ? k.args[2].value => k : 0 => (Meta.isexpr(k, :...) ? k.args[1] : k))
                end
            elseif Meta.isexpr(a, :...)
                counted = false
                push!(given, 0 => a.args[1])
            else
                push!(given, (counted ? (i += 1) : 0) => a)
            end
        end
        given
    end
    # Whether a call of `f` writes into its argument at `place`, as `(by, at, itself)`: always
    # where `by` is `nothing`. `itself` is `:unknown` where nothing is known of `f`, and else `true`.
    _place_deciders(f, place, scope) = Set{Any}(isnothing(by) ? (nothing, nothing, at === :unknown ? at : true) : (by, something(at, Some(place)), true)
        for (i, by, at) in _call_places(f, scope) if i === 0 || place === 0 || i === place)
    # The arguments of the calls in `x` that are written there, as `(argument, by, at, itself)`. `itself`
    # is `false` for an array that only belongs to such an argument, as `w` does to `same(w)`, and `:maybe`
    # where it isn't known which function decides, as for one that the call leaves to its default.
    _handed_over!(out, x, scope) = out
    _handed_over!(out, x::Expr, scope) = begin
        x.head in (:quote, :inert) && return out
        # `f(w) do v … end` hands the closure on as the first argument.
        if x.head === :do && Meta.isexpr(x.args[1], :call)
            f, args... = x.args[1].args
            options = !isempty(args) && Meta.isexpr(args[1], :parameters) ? 1 : 0
            x = Expr(:call, f, args[1:options]..., x.args[2], args[options+1:end]...)
        end
        x.head === :generator && _written_sources!(out, x, scope)
        x.head === :call && _call_handed_over!(out, x, scope)
        foreach(a -> _handed_over!(out, a, scope), x.args)
        out
    end
    _call_handed_over!(out, x, scope) = begin
        isempty(_call_places(x.args[1], scope)) && return out
        given = _given_arguments(x)
        for (place, whole) in given, a in _written_out(whole, scope)
            deciders = _place_deciders(x.args[1], place, scope)
            isempty(deciders) && continue
            others = filter!(!=(a), unique!(Any[first(b) for b in Iterators.flatten((_standing_for(a, scope), _around_part(a, scope)))]))
            # Which part of a record the function writes isn't known, so each counts.
            hand(by, at, itself) = (push!(out, (a, by, at, itself)); foreach(b -> push!(out, (b, by, at, false)), others))
            for (by, at, itself) in deciders
                by isa Tuple || (hand(by, at, itself); continue)
                # A function that is handed on decides. What that one is handed itself isn't looked at.
                functions = filter(g -> g[1] === by[1], given)
                for (b, t, known) in (length(functions) == 1 ? _place_deciders(functions[1][2], at, scope) : (((), nothing, false),))
                    # Of `g` in `ap(g, row(M, 2))` nothing may be known here, as after `g = mk(2.0).get`. Then it is asked itself.
                    b isa Tuple ? hand(nothing, nothing, :maybe) :
                        known === :unknown && _is_name_path(functions[1][2]) ? hand(functions[1][2], at, true) : hand(b, t, true)
                end
            end
        end
        out
    end
    _is_name_path(f) = f isa Symbol || Meta.isexpr(f, :., 2) && _is_name_path(f.args[1])
    # What the call in `pair(w)[1]` stands for. If it gives back a tuple, a part of that can be `w` itself.
    _around_part(a, scope) = Meta.isexpr(a, (:ref, :.)) ? (Meta.isexpr(a.args[1], :call) ? _standing_for : _around_part)(a.args[1], scope) : Any[]
    # An argument, or the parts of a tuple or record that is written out there: `w` in `f((; a = w, b = 2.0))`
    # and in `f(Box(w, 2.0))` with a `@usertype` `Box`.
    _written_out(a, scope) = begin
        parts(args) = mapreduce(b -> _written_out(b, scope), vcat, args; init=Any[])
        Meta.isexpr(a, (:tuple, :parameters)) ? parts(a.args) : Meta.isexpr(a, (:kw, :(=)), 2) ? parts(a.args[2:2]) :
            Meta.isexpr(a, :...) ? parts(a.args[1:1]) : _makes_record(a, scope) ? parts(a.args[2:end]) : Any[a]
    end
    _makes_record(a, scope) = Meta.isexpr(a, :call) && a.args[1] isa Symbol && isnothing(_variable_of(scope, a.args[1])) &&
        (T = _module_path(a.args[1], scope.def_mod); !isnothing(T) && something(T) isa Type && something(T) <: types.usertype)
    # In `[put(v, z) for v in a]`, `v` is the entry of `a` itself, as in Stan code, so `a` is written.
    _written_sources!(out, x, scope) = begin
        inside = Set{Symbol}()
        _deffun_julia_bindings!(Dict{Symbol,Int}(), inside, x.args[1])
        written = Any[((n, nothing, nothing, false) for n in inside)..., _handed_over!(Any[], x.args[1], scope)...]
        arrays(c) = Meta.isexpr(c, :call) && c.args[1] in (:enumerate, :zip) ? mapreduce(arrays, vcat, c.args[2:end]; init=Any[]) : Any[c]
        for s in x.args[2:end]
            Meta.isexpr(s, :(=), 2) || continue
            targets = _deffun_julia_targets(s.args[1])
            for (a, by, at, _) in written, c in (_deffun_julia_owner(a) in targets ? arrays(s.args[2]) : ())
                _deffun_julia_range(c) || foreach(b -> push!(out, (Expr(:ref, b, 1), by, at, false)), unique!(Any[c, first.(_standing_for(c, scope))...]))
            end
        end
    end
    # What a body writes. `written` has the arrays that it writes into, and `entries` those of
    # which it writes an entry in place. `handed` has for each array that it hands to a function
    # what decides whether that function writes (`_place_deciders`), or `true` where it always
    # does. An entry of an array of numbers is a number.
    _deffun_julia_writes(params, body, scope, numeric) = begin
        inner, counts, written = _inner_scope(params, body, scope), Dict{Symbol,Int}(), Set{Symbol}()
        _deffun_julia_bindings!(counts, written, body)
        entries = _deffun_julia_entry_writes!(Set{Symbol}(), body, numeric)
        names = Set{Symbol}(n for p in params for n in _deffun_julia_parameter_names(p))
        given = setdiff!(_given_functions(body, names, inner), keys(numeric))
        reads, functions = _deffun_julia_function_reads(body, given), Dict{Symbol,Vector{Any}}()
        foreach(f -> push!(get!(Vector{Any}, functions, f[1]), f), first(_deffun_julia_local_functions(body)))
        # Their names from outside, and the function itself.
        mentions = Dict{Symbol,Set{Symbol}}(name => Set{Symbol}([name]) for name in keys(functions))
        foreach(((name, all),) -> foreach(f -> union!(mentions[name], setdiff!(_syntax_names(f[3]),
            mapreduce(_deffun_julia_parameter_names, vcat, f[2]; init=Symbol[]))), all), functions)
        deciders = Dict{Symbol,Set{Any}}()
        for (a, by, at, _) in _handed_over!(Any[], body, inner)
            # A function that gets `z -> w` can write into what that gives back.
            foreach(n -> push!(get!(Set{Any}, deciders, n), (by, at)), _held_by_function(a, reads))
            root = _deffun_julia_owner(a)
            root isa Symbol && !(Meta.isexpr(a, :ref) && a.args[1] === root && length(a.args) > get(numeric, root, typemax(Int))) || continue
            push!(get!(Set{Any}, deciders, root), (by, at))
        end
        handed = Dict{Symbol,Any}(n => (nothing, nothing) in d ? true : sort!(collect(Any, d); by=repr) for (n, d) in deciders)
        for (n, d) in handed
            d === true || continue
            push!(written, n)
            haskey(numeric, n) || push!(entries, n)
        end
        (; written, entries, handed, scope=inner, body_scope=inner, counts, functions, mentions,
            mentioned=foldl(union!, values(mentions); init=Set{Symbol}()), loop_changes=Dict{Symbol,Any}(), changing=Dict{Symbol,Any}(), reads,
            arguments=_around(names), near=names, given, renamed=Set{Symbol}(),
            holders=_function_holders(body, union(given, keys(functions))), visible=_around(_scope_names!(copy(names), body)), outside=_around(Set{Symbol}()))
    end
    # Names, or facts by name, that are found `here` beside those `around`, of which the ones that are `hidden` mean
    # something else. Each loop and closure of a body has its names so, because a copy for each would cost the square
    # of its length.
    struct _Around{T}
        here::T
        hidden::Set{Symbol}
        around::Union{Nothing,_Around{T}}
    end
    _around(here::Union{AbstractSet,AbstractDict}) = _Around(here, Set{Symbol}(), nothing)
    _around(around::_Around{T}, here=empty(around.here), hidden=Set{Symbol}()) where {T} = _Around{T}(here, hidden, around)
    _is_here(names::AbstractSet, n) = n in names
    _is_here(facts::AbstractDict, n) = haskey(facts, n)
    # Those that tell about the name `n`, or `nothing`.
    _layer(all::_Around, n) = begin
        while !_is_here(all.here, n)
            (n in all.hidden || isnothing(all.around)) && return nothing
            all = all.around
        end
        all.here
    end
    Base.in(n, names::_Around{<:AbstractSet}) = !isnothing(_layer(names, n))
    Base.haskey(facts::_Around{<:AbstractDict}, n) = !isnothing(_layer(facts, n))
    Base.get(facts::_Around{<:AbstractDict}, n, default) = (here = _layer(facts, n); isnothing(here) ? default : here[n])
    Base.getindex(facts::_Around{<:AbstractDict}, n) = (here = _layer(facts, n); isnothing(here) ? throw(KeyError(n)) : here[n])
    Base.push!(names::_Around{<:AbstractSet}, n) = (push!(names.here, n); names)
    Base.setindex!(facts::_Around{<:AbstractDict}, fact, n) = (facts.here[n] = fact; facts)
    Base.isempty(names::_Around{<:AbstractSet}) = _all_hidden(names, Set{Symbol}())
    # No more names are looked at than there are `hidden` ones.
    _all_hidden(::Nothing, hidden) = true
    _all_hidden(names, hidden) = issubset(names.here, hidden) && _all_hidden(names.around, union(hidden, names.hidden))
    # What each local function can share: the names that it has itself (`reads`), also with the place of the function
    # in the body and its parameters (`places`). Of the functions that a body is `given` nothing is known.
    struct _FunctionReads
        given::Set{Symbol}
        reads::Dict{Symbol,Vector{Symbol}}
        places::Dict{Symbol,Vector{Tuple{Int,Vector{Symbol},Vector{Symbol}}}}
    end
    Base.haskey(reads::_FunctionReads, n) = n in reads.given || haskey(reads.reads, n)
    Base.get(reads::_FunctionReads, n, default) = get(reads.reads, n, default)
    # The names whose memory a function in `x` can give back, where it is written out or a local one.
    # A local one also holds what the functions before it hold, that it has.
    _held_by_function(x, reads) = Symbol[]
    _held_by_function(x::Symbol, reads) = begin
        held = Symbol[]
        foreach(((place, names, params),) -> append!(held, setdiff(_read_before(names, reads.places, place), params)), get(reads.places, x, ()))
        unique!(held)
    end
    # These `names` and what those of them that are functions before `place` read, also through others.
    _read_before(names, places, place) = begin
        found, seen, left = Symbol[], Set{Symbol}(), reverse(names)
        while !isempty(left)
            n = pop!(left)
            n in seen && continue
            push!(seen, n)
            push!(found, n)
            foreach(((at, more, _),) -> at < place && append!(left, Iterators.reverse(more)), get(places, n, ()))
        end
        found
    end
    _held_by_function(x::Expr, reads) = begin
        closure = _deffun_julia_closure(x)
        isnothing(closure) || return setdiff(_deffun_julia_value_names(closure[3], reads),
            mapreduce(_deffun_julia_parameter_names, vcat, closure[2]; init=Symbol[]))
        x.head in (:tuple, :vect, :parameters) ? mapreduce(a -> _held_by_function(a, reads), vcat, x.args; init=Symbol[]) :
            x.head in (:kw, :(=)) ? _held_by_function(x.args[2], reads) : Symbol[]
    end
    # The other names that can hold one of the functions `names`, as `fs` in `fs = (; put = g)`.
    _function_holders(body, names) = begin
        # The names that a value can hold, and `:->` for a function that is written there.
        held!(out, x) = x isa Symbol ? push!(out, x) : out
        held!(out, x::Expr) = x.head === :-> ? push!(out, :->) : x.head in (:quote, :inert) ? out :
            foldl(held!, x.head === :call ? x.args[2:end] : x.head in (:ref, :., :(::)) ? x.args[1:1] : x.args; init=out)
        found = _names_reached(Symbol[:->, names...], _renamings(x -> held!(Set{Symbol}(), x), body; to=(targets, held) -> (held, targets)))
        setdiff!(found, names, (:->,))
    end
    # The assignments `t = x` of a body, each as the names `from` which it leads to others (`to`). `held(x)` are the
    # names in `x`, and `to` says which way it goes: here from `t` to what it stands for.
    _renamings(held, body; to=(targets, held) -> (targets, held)) = begin
        out = Tuple{Any,Any}[]
        renamed(x) = nothing
        renamed(x::Expr) = begin
            # `(g, b) = fs` too.
            x.head === :(=) && length(x.args) == 2 && !Meta.isexpr(x.args[1], (:call, :where)) &&
                push!(out, to(_deffun_julia_targets(x.args[1]), held(x.args[2])))
            foreach(renamed, x.args)
        end
        renamed(body)
        out
    end
    # The names that these `steps` lead to from `names`, which are among them. Each step is taken once.
    _names_reached(names, steps) = begin
        found, left = Set{Symbol}(names), collect(Symbol, names)
        from = Dict{Symbol,Vector{Int}}()
        for (i, (here, _)) in enumerate(steps), n in here
            n isa Symbol && push!(get!(Vector{Int}, from, n), i)
        end
        taken = falses(length(steps))
        while !isempty(left)
            for i in pop!(from, pop!(left), ())
                taken[i] && continue
                taken[i] = true
                for t in steps[i][2]
                    n = _deffun_julia_owner(t)
                    n isa Symbol && !(n in found) && (push!(found, n); push!(left, n))
                end
            end
        end
        found
    end
    # Whether one of these names is written: `true`, `false`, or what decides it.
    _deffun_julia_written(names, facts) = any(in(facts.written), names) ? true :
        _any_decides(Any[_handed_to(n, facts) for n in names if haskey(facts.handed, n)])
    # What decides whether the array `n` is written, or `true` or `false`. What does has another meaning in a closure
    # of which a parameter has its name (`renamed`).
    _handed_to(n, facts) = (d = get(facts.handed, n, false); d isa Bool || !any(((by, _),) -> by in facts.renamed, d) ? d : true)
    _any_decides(all) = any(d -> d === true, all) ? true :
        (left = unique!(Any[d for ds in all if ds !== false for d in ds]); isempty(left) ? false : left)
    # The body of a closure, with a mutable copy of a static argument that it hands to a function which
    # writes into it, or that it writes into itself in place (`captured`, `_deffun_julia_captured`).
    # What it writes otherwise is bound to the name.
    _deffun_julia_writable(params, places, captured, body) = begin
        holds = Any[]
        for (i, p) in enumerate(params)
            names = _deffun_julia_parameter_names(p)
            by = Any[by isa Symbol ? (by, to) : (nothing, nothing) for (place, by, to) in places if place === i && (to !== :itself || !isdisjoint(names, captured))]
            length(names) == 1 && !Meta.isexpr(p, :...) && !isempty(by) || continue
            own = any(isnothing ∘ first, by) ? :_deffun_julia_mutable : (:_deffun_julia_mutable, unique!(by)...)
            push!(holds, Expr(:(=), only(names), Expr(:__deffun_julia_own__, only(names), own)))
        end
        isempty(holds) ? body : Expr(:let, Expr(:block, holds...), body)
    end
    # `value` with memory of its own (`own`) where it is `written`.
    _deffun_julia_owned(value, own, written, names) = written === false ? value :
        Expr(:__deffun_julia_own__, value, written === true ? own : (own, written...), names...)
    # An argument can be the same array as another one, which the body writes into. Stan code has a copy
    # then, as an assignment makes one, so a value that shares memory with such an argument gets one too.
    # In a closure, that goes for the variables around it as well (`near`).
    # `owner` is the array of which the value is an entry.
    _deffun_julia_beside_arguments(value, own, names, facts; stands=(), writers=(), owner=()) = begin
        isempty(names) && return value
        beside(value, own, written, names) = isempty(stands) || written === false ? _deffun_julia_owned(value, own, written, (owner..., names...)) :
            _deffun_julia_beside(value, own, written, stands, writers, names)
        for n in sort!(setdiff(collect(Symbol, facts.near), names))
            value = beside(value, own, _deffun_julia_written((n,), facts), (n,))
        end
        # A function that this one was given can write into an array that it holds, which is the argument.
        isempty(facts.given) ? value : beside(value, Symbol(own, :_held), true, sort!(collect(Symbol, facts.given)))
    end
    # Those of the arguments `names` that can be functions, or hold some: what a body calls, as `g` and `fs`
    # in `g(z)` and `fs.put(z)`, what it hands to a function, and `g` where `h = g` is one. The type of
    # the argument tells whether it is one (`_julia_writes`).
    _given_functions(body, names, scope) = isempty(names) ? Set{Symbol}() : filter!(in(names), _called_functions(body, scope))
    _called_functions(body, scope) = begin
        found, none = Set{Symbol}(), Dict{Symbol,Vector{Symbol}}()
        note(x) = union!(found, _deffun_julia_value_names!(Symbol[], x, none))
        takes_functions(f) = !(f isa Symbol) || !Base.isoperator(f) && (isnothing(scope.def_mod) || _deffun_julia_generic_call(f, scope.def_mod))
        called(x) = nothing
        called(x::Expr) = begin
            x.head in (:quote, :inert) && return nothing
            dotted = x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple)
            if x.head === :call || dotted
                f, given = x.args[1], dotted ? x.args[2].args : last.(_given_arguments(x))
                root = _deffun_julia_owner(f)
                root isa Symbol && push!(found, root)
                # `map(g, v)` calls its first argument.
                foreach(note, takes_functions(f) ? given : length(given) > 1 && !Base.isoperator(f) ? given[1:1] : ())
            end
            foreach(called, x.args)
        end
        called(body)
        _names_reached(found, _renamings(x -> _deffun_julia_value_names!(Symbol[], x, none), body))
    end
    # The same for a value that stands for `stands` in Stan code (`_standing_for`), if the functions
    # that decide do give that back. Then it is no copy, and neither is one that one of `writers` writes.
    _deffun_julia_beside(value, own, written, stands, writers, names) = _always_stands(stands) ? value :
        Expr(:__deffun_julia_beside__, value, own, written === true ? true : (written...,),
            Tuple(unique(needs for (_, needs) in stands if !isnothing(needs))), (writers...,), names...)
    # Marks the assignments whose value must not share memory with a name it reads
    # (`_deffun_julia_own`): those where the assigned local, or such a name, is
    # written by index or `.=` somewhere in the body. So does the value of
    # `A[i] = value` (`_deffun_julia_own_entry`), and the parts of a tuple of which
    # one is written. A local in `entries` has its entries written in place, so
    # they share no memory with each other either (`_deffun_julia_own_entries`).
    # The fill of a destination method is its own memory already
    # (`_julia_into_owned`), but `rep_array(x, n)` of a vector holds `x` there too.
    # `facts` is what `_deffun_julia_writes` finds. Where only another function writes, the copy
    # is made if that function does (`_deffun_julia_if_writes`).
    _deffun_julia_mark_owned(x, facts) = x
    _deffun_julia_mark_owned(x::Expr, facts) = begin
        recur(a) = _deffun_julia_mark_owned(a, facts)
        reads = facts.reads
        written(names) = _deffun_julia_written(names, facts)
        # What a loop or a comprehension goes through: the entry `a[i]` of an array of vectors stays that vector.
        # `b[1:2][1]` is a value, as `b[1:2]` is.
        is_entry(c) = c.head === :ref && !isempty(_standing_for(c, facts.scope))
        own(c) = is_entry(c) ? :_deffun_julia_own_source : :_deffun_julia_own_entries
        beside_source(value, c, names, stands) = is_entry(c) && _deffun_julia_owner(c) isa Symbol ?
            _deffun_julia_beside_arguments(value, :_deffun_julia_own_source_beside, names, facts; owner=(_deffun_julia_owner(c),)) :
            _deffun_julia_beside_arguments(value, :_deffun_julia_own_entries, names, facts; stands=c.head === :ref ? _standing_for(c, facts.scope) : stands)
        if x.head === :for
            facts = (; facts..., visible=_around(facts.visible, _scope_names!(Set{Symbol}(_loop_names(x.args[1])), x.args[2])))
            kept(name) = get!(() -> _own_changes(name, facts.functions), facts.loop_changes, name)
            changed = _loop_changes(x.args[2], facts.functions, (_, _) -> (), kept, get!(() -> _changing_functions(facts.functions, kept), facts.changing, :loop))
            return _deffun_julia_rounds(_deffun_julia_entries(_deffun_julia_own_sources(x, written, reads; beside=beside_source) do c, names, decides
                    _deffun_julia_owned(c, own(c), decides, names)
                end, 1), recur(x.args[2])) do s, body, refused
                target, source = s.args
                names = _deffun_julia_value_names(source, reads)
                entry = Any[]
                s = Expr(:(=), _deffun_julia_live_rounds!(entry, target, source, changed)...)
                # An inlined function can write into the variable that Stan refuses to assign.
                targets = _deffun_julia_targets(target)
                decides = _any_decides(Any[written(names), refused ? _handed_to(target, facts) : written(targets)])
                value = _deffun_julia_beside_arguments(_deffun_julia_owned(target, :_deffun_julia_own, decides, names), :_deffun_julia_own, names, facts)
                value === target || push!(entry, Expr(:(=), target, value))
                # `let` binds the names once, so a closure that reads one does not box it.
                isempty(entry) ? nothing : (s, Expr(:block, foldr((e, b) -> Expr(:let, e, b), entry; init=body)))
            end
        end
        if x.head === :generator
            sources = setdiff(_syntax_names(Expr(:tuple, (Meta.isexpr(s, :(=), 2) ? s.args[2] : s for s in x.args[2:end])...)), (:end, :begin, :(:)))
            x = _deffun_julia_own_sources((c, names, decides) -> _deffun_julia_owned(c, own(c), decides, names), x, written, reads, facts.scope; beside=beside_source)
            changed = _generator_changes(x.args[1], facts)
            # Two arguments can be the same vector. In `both(w, w)` a write through the second name changes
            # the number read through the first one too, and so can a function that this one was given.
            isdisjoint(changed.written, facts.near) && isempty(_given_functions(x.args[1], facts.given, facts.scope)) ||
                union!(changed.written, facts.near, sources)
            return _deffun_julia_live_entries(recur(x.args[1]), _deffun_julia_entries(x, 2).args[2:end], changed, facts.scope)
        elseif x.head === :->
            _, params, body = _deffun_julia_closure(x)
            own = Set{Symbol}(n for p in params for n in _deffun_julia_parameter_names(p))
            outside = _around(facts.visible, Set{Symbol}(), own)
            around = setdiff(facts.given, own)
            given = union(around, _given_functions(body, own, facts.scope))
            inner = (; facts..., scope=_inner_scope(params, body, facts.scope), arguments=_around(facts.arguments, own), outside,
                given, reads=_FunctionReads(union(facts.reads.given, given), facts.reads.reads, facts.reads.places), renamed=union(facts.renamed, own), visible=_around(outside, _scope_names!(copy(own), body)))
            changed = filter!(in(outside), _generator_changes(body, inner).written)
            # Only what the closure writes itself. It would hold any other name for this alone, and a variable
            # that a closure holds is slow where it gets a new value.
            inner = (; inner..., near=union(own, changed))
            places = collect(Any, _written_places(params, body, facts.scope, inner.scope))
            if !isempty(changed)
                push!(places, (_OUTSIDE, nothing, nothing))
            else
                # It holds a function that can write into what that one holds.
                isempty(around) && isempty(facts.holders) || append!(places, (_OUTSIDE, g, _OUTSIDE) for g in _called_functions(body, facts.scope)
                    if g in around || g in facts.holders && g in outside)
            end
            closure = Expr(:->, x.args[1], _deffun_julia_writable(params, places, facts.captured, _deffun_julia_mark_owned(body, inner)))
            gives_back = sort!(unique!(Any[((place isa Tuple ? _OUTSIDE : place, counts...), needs) for (place, needs, counts) in _given_back(params, body, facts.scope, inner.scope)
                if !(_goes_through(place) || isnothing(needs)) && !any(d -> d[1] isa Tuple, needs)]); by=repr)
            gives, depends = Tuple(at for (at, needs) in gives_back if needs === ()), Tuple(g for g in gives_back if g[2] !== ())
            return isempty(places) && isempty(gives) && isempty(depends) ? closure :
                Expr(:__deffun_julia_writer__, closure, gives, depends, sort!(collect(Any, places); by=repr)...)
        elseif x.head === :call
            return _deffun_julia_mark_call(x, facts, ())
        end
        x.head === :(=) && !Meta.isexpr(x.args[1], (:call, :where)) || return Expr(x.head, map(recur, x.args)...)
        lhs, rhs = x.args
        # A literal closure (even wrapped in `_JuliaWriter`) is a function, which `_deffun_julia_own`
        # leaves alone. Its body still needs copy checks. Follow its captures at a call that can
        # return an array so binding each closure in a chain takes constant work outside its body.
        lhs isa Symbol && Meta.isexpr(rhs, :->) && return Expr(:(=), lhs, recur(rhs))
        if Meta.isexpr(rhs, :__deffun_julia_into__)
            names = _deffun_julia_value_names(rhs.args[2].args[2], reads)
            target = Meta.isexpr(lhs, :(::)) ? lhs.args[1] : lhs
            target in facts.entries && return Expr(:(=), lhs, _deffun_julia_owned(rhs, :_deffun_julia_own_entries, true, names))
            value = _deffun_julia_beside_arguments(_deffun_julia_owned(rhs, :_deffun_julia_own, written(names), names), :_deffun_julia_own, names, facts)
            return Expr(:(=), lhs, _deffun_julia_owned(value, :_deffun_julia_own_entries, written((target,)) === true ? false : written((target,)), names))
        end
        if Meta.isexpr(lhs, :ref)
            names = _deffun_julia_value_names(rhs, reads)
            root = _deffun_julia_owner(lhs)
            root isa Symbol || return Expr(:(=), lhs, recur(rhs))
            # An array from outside keeps the value, and nothing is known of what is written there.
            decides = root in facts.entries || root in facts.arguments || !isempty(facts.outside) && !isempty(names) ? true :
                _any_decides(Any[written(names), _handed_to(root, facts)])
            value = _deffun_julia_beside_arguments(recur(rhs), :_deffun_julia_own, names, facts)
            return Expr(:(=), lhs, decides === false ? value :
                Expr(:__deffun_julia_own_entry__, root, value, decides === true ? () : (decides...,), names...))
        end
        targets = _deffun_julia_targets(lhs)
        names = _deffun_julia_value_names(rhs, reads)
        # The array a local held before is no longer reached through its name.
        length(targets) == 1 && filter!(!=(only(targets)), names)
        targets = map(_deffun_julia_write_root, targets)
        value = recur(rhs)
        any(in(facts.entries), targets) &&
            return Expr(:(=), lhs, _deffun_julia_owned(value, :_deffun_julia_own_entries, true, names))
        # A closure hands a variable of the function around it what it was given itself.
        hands_out = !isempty(names) && any(in(facts.outside), targets)
        decides = isempty(names) && length(targets) == 1 ? false : hands_out ? true : written(Any[targets..., names...])
        value = _deffun_julia_beside_arguments(_deffun_julia_owned(value, :_deffun_julia_own, decides, names), :_deffun_julia_own, names, facts)
        entries = _any_decides(Any[_handed_to(n, facts) for n in targets])
        Expr(:(=), lhs, entries === true ? value : _deffun_julia_owned(value, :_deffun_julia_own_entries, entries, names))
    end
    # A call, with its arguments as the function that it calls needs them. Where the call stands for one
    # of them itself, the functions `writers`, each with a place, write into that one too.
    _deffun_julia_mark_call(x, facts, writers) = begin
        recur(a) = _deffun_julia_mark_owned(a, facts)
        handed = _call_handed_over!(Any[], x, facts.scope)
        append!(handed, [(n, by, at, false) for (a, by, at, _) in handed for n in _held_by_function(a, facts.reads)])
        append!(handed, (n, nothing, nothing, false) for n in _closure_writes(x, facts))
        isempty(writers) || append!(handed, ((a, by, at, true) for (place, a, _) in _given_by_call(x, facts.scope) if !(place isa Tuple) for (by, at) in writers))
        isempty(handed) && return Expr(:call, map(recur, x.args)...)
        # The type of a function that nothing is known of tells what it writes.
        f = Meta.isexpr(x.args[1], :(=), 2) ? x.args[1].args[1] : x.args[1]
        places(a) = unique(place for (place, b) in _given_arguments(x) if any(c -> c === a, _written_out(b, facts.scope)))
        handed = Any[itself !== :unknown ? (a, by, at, itself) : f isa Symbol ? (a, f, length(places(a)) == 1 ? only(places(a)) : 0, true) :
            (a, by, at, false) for (a, by, at, itself) in handed]
        Expr(:call, recur(x.args[1]), map(a -> _deffun_julia_handed_value(a, handed, facts), x.args[2:end])...)
    end
    # An argument of a call that writes into the arguments `handed` (`_call_handed_over!`). In
    # `put(N[1], z)` it is the place in `N` itself for a function that writes there itself, also
    # where `N[1]` is a copy as a value. One that is computed, as in `f(w, to_vector(w))`, has its
    # value from before the call, as in Stan code, unless it stands for a variable itself
    # (`_standing_for`).
    _deffun_julia_handed_value(a, handed, facts) = begin
        recur(b) = _deffun_julia_mark_owned(b, facts)
        same(b) = _deffun_julia_handed_value(b, handed, facts)
        Meta.isexpr(a, :kw) && return Expr(:kw, a.args[1], same(a.args[2]))
        # A tuple that is written out holds its parts themselves, in Stan code too.
        Meta.isexpr(a, :(=), 2) && return Expr(:(=), a.args[1], same(a.args[2]))
        Meta.isexpr(a, (:parameters, :..., :tuple)) && return Expr(a.head, map(same, a.args)...)
        _makes_record(a, facts.scope) && return Expr(:call, a.args[1], map(same, a.args[2:end])...)
        a isa Expr && isnothing(_deffun_julia_closure(a)) || return recur(a)
        always = (nothing, nothing)
        found(which) = unique!(Any[(by, at) for (b, by, at, itself) in handed if which(b, itself)])
        itself, stands = found((b, itself) -> b === a && itself !== false), _standing_for(a, facts.scope)
        # Who gets a part that another function gave back is refused only if it writes there for certain.
        certain = found((b, itself) -> b === a && itself === true)
        deciders = always in itself ? () : (sort!(itself; by=repr)...,)
        # What must give a row back, where that is known.
        given(b) = (ways = unique!(Any[needs for (_, _, needs) in _given_by_call(b, facts.scope) if !isnothing(needs)]); () in ways ? true : Tuple(ways))
        # A function that is handed on is asked itself, so the type of the one that gets it only tells the rest.
        besides(f, at) = begin
            f isa Symbol && isnothing(_variable_of(facts.scope, f)) || return at
            noted = _places_of(facts.scope, :known, f)
            if isnothing(noted)
                named = _module_path(f, facts.scope.def_mod)
                noted = isnothing(named) ? nothing : _noted_places(something(named))
            end
            !isnothing(noted) && any(((i, by, _),) -> i === at && by isa Tuple, noted) ? (:besides, at) : at
        end
        place(b) = b
        place(b::Expr) = isempty(itself) || isempty(_standing_for(b, facts.scope)) ? recur(b) :
            b.head === :ref ? Expr(:__deffun_julia_place__, Expr(:ref, place(b.args[1]), map(recur, b.args[2:end])...), deciders...) :
            b.head === :. ? Expr(:., place(b.args[1]), b.args[2]) :
            Expr(:__deffun_julia_given__, _deffun_julia_mark_call(b, facts, itself), always in certain ? true : Any[(f, besides(f, at)) for (f, at) in deciders if f !== nothing], given(b),
                b.args[1] isa Symbol ? string("`", _plain_spelling(b.args[1]), "`") : "A closure",
                unique!(Any[n for n in (_deffun_julia_owner(c) for (_, c, _) in _given_by_call(b, facts.scope)) if n isa Symbol])...)
        value, writers = place(a), found((b, _) -> b === a)
        # Stan refuses a write into a value.
        !isempty(stands) && (_deffun_julia_owner(a) isa Symbol || always in writers) && return value
        names = _deffun_julia_value_names(a, facts.reads)
        written = found((b, _) -> isempty(stands) && b === a || _deffun_julia_owner(b) in names)
        # The function can write into another argument of this body, which is the same array, as in `f(same(v), u)`.
        value = _deffun_julia_beside_arguments(value, :_deffun_julia_own, names, facts; stands, writers)
        (isempty(names) || isempty(written)) && return value
        written = always in written ? true : sort!(written; by=repr)
        isempty(stands) ? _deffun_julia_owned(value, :_deffun_julia_own, written, names) :
            _deffun_julia_beside(value, :_deffun_julia_own, written, stands, writers, names)
    end
    # A loop that writes into the array it goes through (`changed`), so that a static array is
    # read anew in each round (`_julia_rounds`): the loop's new target and source, with the
    # assignments that begin a round added to `entry`.
    # In a comprehension, which has a `scope`, a call can stand for the array too (`_standing_for`).
    _deffun_julia_live_rounds!(entry, target, source, changed, scope=nothing) = begin
        again(t, c) = _deffun_julia_live_rounds!(entry, t, c, changed, scope)
        if Meta.isexpr(source, :call) && Meta.isexpr(target, :tuple)
            if source.args[1] === :enumerate && length(source.args) == length(target.args) == 2
                t, c = again(target.args[2], source.args[2])
                return Expr(:tuple, target.args[1], t), Expr(:call, :enumerate, c)
            elseif source.args[1] === :zip && length(source.args) == length(target.args) + 1
                parts = map(again, target.args, source.args[2:end])
                return Expr(:tuple, map(first, parts)...), Expr(:call, :zip, map(last, parts)...)
            end
        end
        Meta.isexpr(source, :__deffun_julia_entries__) || return (target, source)
        array = only(source.args)
        call = array
        while Meta.isexpr(call, :__deffun_julia_beside__); call = call.args[1]; end
        if !isnothing(scope) && Meta.isexpr(call, :call)
            any(((b, _),) -> _deffun_julia_owner(b) in changed.written, _standing_for(call, scope)) || return (target, source)
            at = Symbol(_loop_names(target)..., :__at)
            push!(entry, Expr(:(=), target, Expr(:__deffun_julia_round__, at, nothing)))
            return at, Expr(:__deffun_julia_rounds__, array)
        end
        now = array
        while Meta.isexpr(now, :__deffun_julia_own__) && (now.args[2] isa Tuple ? first(now.args[2]) : now.args[2]) in
                (:_deffun_julia_own_source, :_deffun_julia_own_source_beside, :_deffun_julia_own_source_beside_held)
            now = now.args[1]
        end
        root, index = now isa Symbol ? (now, ()) : Meta.isexpr(now, :ref) ? (now.args[1], now.args[2:end]) : (_deffun_julia_field_owner(now), ())
        root in changed.written && !(root in changed.assigned) || return (target, source)
        entry_of = Meta.isexpr(now, :ref) ? _entry_changes(changed, now) : (; stored=false, written=false)
        entry_of.stored && !entry_of.written && return (target, source)
        entry_of.stored && (array = Expr(:__deffun_julia_mixed__, array))
        reads = _syntax_names(Expr(:tuple, index...))
        if !isdisjoint(reads, (:end, :begin))
            # `end` means something only inside `a[end]`, which is read anew in each round.
            isdisjoint(reads, union(changed.assigned, changed.written, (:(:),))) || return (target, source)
            root, index = now, ()
        end
        at = Symbol(_loop_names(target)..., :__at)
        push!(entry, Expr(:(=), target, Expr(:__deffun_julia_round__, at, Meta.isexpr(now, :.) ? now : root)))
        at, Expr(:__deffun_julia_rounds__, array, index...)
    end
    # What the body of a comprehension writes, also through the functions that it calls. Where it is
    # not `whole`, only what the local functions write that it names. What such a function writes is kept with the
    # innermost scope that binds a name of it: inside of that, it means the same everywhere.
    _generator_changes(body, facts, whole=true) = begin
        scope = facts.scope
        more(b, params) = begin
            b === body && !whole && return ()
            inside = b === body ? facts.scope : _inner_scope(params, b, scope)
            out = _closure_changes!(Set{Symbol}(), b)
            for (a, _...) in _handed_over!(Any[], b, inside)
                root = _deffun_julia_owner(a)
                root isa Symbol && push!(out, root)
                union!(out, _held_by_function(a, facts.reads))
            end
            out
        end
        kept(name) = begin
            scope = facts.scope
            while scope !== facts.body_scope && !any(n -> _binds(scope, n), facts.mentions[name])
                scope = scope.around
            end
            get!(() -> _own_changes(name, facts.functions, more), scope.changes, name)
        end
        # Where no closure around has a name of its own that a function mentions, all mean the same as in the body.
        while scope !== facts.body_scope && isdisjoint(scope.own, facts.mentioned) && isdisjoint(scope.here, facts.mentioned)
            scope = scope.around
        end
        scope === facts.body_scope || return _loop_changes(body, facts.functions, more, kept)
        _loop_changes(body, facts.functions, more, kept, get!(() -> _changing_functions(facts.functions, kept), facts.changing, :call))
    end
    # What the closures that are written out in `x` write around them, as `w` in `f(z -> begin w[1] = z; 0.0 end)`.
    _closure_changes!(out, x) = out
    _closure_changes!(out, x::Expr) = begin
        x.head in (:quote, :inert) && return out
        closure = _deffun_julia_closure(x)
        isnothing(closure) && (foreach(a -> _closure_changes!(out, a), x.args); return out)
        inside = _closure_changes!(copy(_changed_names!(_no_changes(), closure[3]).written), closure[3])
        union!(out, setdiff(inside, mapreduce(_deffun_julia_parameter_names, vcat, closure[2]; init=Symbol[])))
    end
    # What the closures in a call write outside, as `p` writes `w` in `p(to_vector(w))` with
    # `p = u -> begin w[1] = 0.0; u[1] end`.
    _closure_writes(x, facts) = begin
        names, literal = _syntax_names(x), filter(!isnothing, map(_deffun_julia_closure, mapreduce(a -> _written_out(a, facts.scope), vcat, x.args)))
        isempty(literal) && !any(n -> haskey(facts.functions, n), names) && return Set{Symbol}()
        out = copy(_generator_changes(Expr(:tuple, (a for a in x.args if isnothing(_deffun_julia_closure(a)))...), facts, false).written)
        for (_, params, body) in literal
            own = mapreduce(_deffun_julia_parameter_names, vcat, params; init=Symbol[])
            union!(out, setdiff(_generator_changes(body, facts).written, own))
        end
        out
    end
    # A comprehension with the marked `body`. A number from an array that the body writes is read where
    # the body uses it, as in Stan code (`_julia_live`).
    _deffun_julia_live_entries(body, specs, changed, scope) = begin
        entry = Any[]
        specs = map(s -> Meta.isexpr(s, :(=), 2) ? Expr(:(=), _deffun_julia_live_rounds!(entry, s.args..., changed, scope)...) : s, specs)
        for e in reverse(entry)
            u, now = e.args
            u isa Symbol && !(u in changed.assigned) && (body = _deffun_julia_live(body, u, Expr(:__deffun_julia_live__, u, now.args...)))
            body = Expr(:let, e, Expr(:block, body))
        end
        Expr(:generator, body, specs...)
    end
    # `x` with `now` for the number `u`, except where another variable has that name. The marks keep the
    # names that they compare, and a number has no entries and no fields.
    _deffun_julia_live(x, u, now) = x === u ? now : x
    _deffun_julia_live(x::Expr, u, now) = begin
        recur(a) = _deffun_julia_live(a, u, now)
        only_at(k) = Expr(x.head, (i == k ? recur(a) : a for (i, a) in enumerate(x.args))...)
        x.head in (:quote, :inert, :__deffun_julia_round__, :__deffun_julia_live__) && return x
        x.head === :-> && return u in _lambda_names(x.args[1]) ? x : only_at(2)
        x.head in (:kw, :__deffun_julia_own_entry__) && return only_at(2)
        x.head in (:__deffun_julia_own__, :__deffun_julia_beside__, :__deffun_julia_writer__, :__deffun_julia_place__) && return only_at(1)
        x.head in (:generator, :for) && u in _syntax_names(Expr(:tuple, (s.args[1] for s in (x.head === :for ? _block_statements(x.args[1]) : x.args[2:end]) if Meta.isexpr(s, :(=)))...)) && return x
        x.head === :parameters && return Expr(:parameters, (a === u ? Expr(:kw, a, now) : recur(a) for a in x.args)...)
        x.head in (:ref, :.) && x.args[1] === u && return Expr(x.head, u, map(recur, x.args[2:end])...)
        Expr(x.head, map(recur, x.args)...)
    end
    # A loop or a generator (`from` is where its bindings start) that goes through the
    # entries of each container, also inside `enumerate` and `zip` (`_julia_loop_entries`).
    _deffun_julia_entries(x, from) = begin
        entries(c) = _deffun_julia_range(c) ? c :
            Meta.isexpr(c, :call) && c.args[1] in (:enumerate, :zip) ? Expr(:call, c.args[1], map(entries, c.args[2:end])...) :
            Expr(:__deffun_julia_entries__, c)
        bound(s) = Meta.isexpr(s, :(=)) ? Expr(:(=), s.args[1], entries(s.args[2])) :
            Meta.isexpr(s, :block) ? Expr(:block, map(bound, s.args)...) : s
        Expr(x.head, (i < from || x.head === :for && i > from ? a : bound(a) for (i, a) in enumerate(x.args))...)
    end
    # What a loop goes through is a value, as in Stan, also where it is an array that the body
    # writes (`to_vector(v)`, `v'`) or holds one (`a[1:2]`). `own(source, names, decides)` copies it,
    # where `written(names)` gives `decides` (`_deffun_julia_written`).
    # Only a name, the entry `a[i]` of an array of vectors and a field `p.a` stay the array itself.
    # In a comprehension, which has a `scope`, so does a call that gives one of them back.
    # `beside(value, source, names, stands)` does the same where the body writes into an array that can be the same one.
    _deffun_julia_own_sources(own, x, written, reads, scope=nothing; beside=(value, _...) -> value) = begin
        source(c) = c
        source(c::Expr) = begin
            c.head === :call && c.args[1] in (:enumerate, :zip) && return Expr(:call, c.args[1], map(source, c.args[2:end])...)
            (_deffun_julia_range(c) || _deffun_julia_field_owner(c) !== nothing) && return c
            names = _deffun_julia_value_names(c, reads)
            decides = written(names)
            stands = isnothing(scope) ? Any[] : _standing_for(c, scope)
            value = decides === false ? c : isempty(stands) || c.head !== :call ? own(c, names, decides) :
                _deffun_julia_beside(c, :_deffun_julia_own_entries, decides, stands, (), names)
            decides === true ? value : beside(value, c, names, stands)
        end
        bound(s) = Meta.isexpr(s, :(=), 2) ? Expr(:(=), s.args[1], source(s.args[2])) :
            Meta.isexpr(s, (:block, :filter)) ? Expr(s.head, map(bound, s.args)...) : s
        x.head === :generator && return Expr(:generator, x.args[1], map(bound, x.args[2:end])...)
        Expr(:for, bound(x.args[1]), x.args[2:end]...)
    end
    # A loop whose variable is a copy of the entry it goes through, as in Stan, where
    # `copied(spec, body, refused)` gives `target = source` and the body with that copy, or
    # `nothing` where the body writes neither into the variable nor into an array it can share. A range
    # gives numbers. Stan refuses (`refused`) a write into the variable of `for v in a`
    # alone, and Julia then keeps its own meaning (`_copy_rebound_args`).
    _deffun_julia_rounds(copied, x, body, first=true) = begin
        specs = _block_statements(x.args[1])
        for (i, s) in enumerate(specs)
            Meta.isexpr(s, :(=)) && !_deffun_julia_range(s.args[2]) || continue
            # What comes after it in `for v in a, i in 1:n` belongs to one round of `v`.
            rest = i == length(specs) ? body :
                Expr(:block, _deffun_julia_rounds(copied, _loop_over(specs[i+1:end], body), body, false))
            loop = copied(s, rest, first && length(specs) == 1 && s.args[1] isa Symbol)
            isnothing(loop) || return Expr(:for, i == 1 ? loop[1] : Expr(:block, specs[1:i-1]..., loop[1]), loop[2])
        end
        Expr(:for, x.args[1], body)
    end
    # The names whose memory the value of an expression can share. An index and a
    # callee are none, and an operator with dots makes a new array. In `f.(b)` with a list `b`, `f` can
    # give the vectors themselves, but a function such as `exp` only takes numbers. A local function can hand back what it reads from outside (`reads`),
    # wherever it is called, also where it is written (`(i -> v)(1)`). A function that the body was
    # given can hand back what it holds, and an operator makes a new array.
    # Following `reads` for one call can reach a whole chain of local functions. Keep the
    # order of first use without searching all the names already seen at each step.
    _deffun_julia_value_names(x, reads) = collect(_deffun_julia_value_names!(OrderedSet{Symbol}(), x, reads))
    _deffun_julia_value_names!(out, x, reads) = out
    _deffun_julia_value_names!(out, x::Symbol, reads) = begin
        (x in out || x in (:end, :begin, :(:), :_)) && return out
        push!(out, x)
        foreach(n -> _deffun_julia_value_names!(out, n, reads), get(reads, x, ()))
        out
    end
    _deffun_julia_value_names!(out, x::Expr, reads) = begin
        dotted = x.head === :call && x.args[1] isa Symbol && startswith(string(x.args[1]), ".")
        fresh = x.head === :call && x.args[1] in (:+, :-, :*, :/, :\) && length(x.args) > 2 && !any(a -> Meta.isexpr(a, :...), x.args)
        hands_back(f) = haskey(reads, Meta.isexpr(f, (:ref, :.)) ? _deffun_julia_owner(f) : f) || _deffun_julia_written_function(f)
        read = dotted || fresh ? () :
            x.head in (:call, :kw) ? x.args[(x.head === :call && hands_back(x.args[1]) ? 1 : 2):end] :
            x.head === :. && Meta.isexpr(x.args[2], :tuple) ? (x.args[1] in _NUMBER_FUNCTIONS && !haskey(reads, x.args[1]) ? () : x.args) :
            x.head in (:ref, :., :(::)) ? x.args[1:1] :
            x.head === :macrocall ? x.args[3:end] : x.args
        foreach(a -> _deffun_julia_value_names!(out, a, reads), read)
        out
    end
    _deffun_julia_written_function(f) = Meta.isexpr(f, (:->, :if, :block, :let, :call, :(=), :__deffun_julia_writer__))
    # The names from outside that the value of each local function can share. Another
    # local function it calls is one of them, and stands for what that one reads. So is
    # the function that a second name (`h = g`) stands for.
    # Each local function as its name, its parameters and its body.
    # `given` are arguments that can be functions, for which another name can stand too.
    _deffun_julia_local_functions(x, given=()) = begin
        functions, reads = _deffun_julia_named_functions!(Any[], x), Dict{Symbol,Vector{Symbol}}(g => Symbol[] for g in given)
        foreach(f -> (reads[f[1]] = Symbol[]), functions)
        _deffun_julia_second_names!(functions, reads, x, _called_names!(Set{Symbol}(), x))
        functions, reads
    end
    _deffun_julia_function_reads(x, given=()) = begin
        functions, reads = _deffun_julia_local_functions(x, given)
        # Only what each one has itself. `_deffun_julia_value_names!` goes on from there.
        known, places = Dict{Symbol,Vector{Symbol}}(name => Symbol[] for name in keys(reads)), Dict{Symbol,Vector{Tuple{Int,Vector{Symbol},Vector{Symbol}}}}()
        for (place, (name, params, body)) in enumerate(functions)
            inside = mapreduce(_deffun_julia_parameter_names, vcat, params; init=Symbol[])
            all = _deffun_julia_value_names!(Symbol[], body, known)
            # A parameter with the name of a function before this one counts as that function.
            shadows = filter(n -> n in inside && haskey(places, n), all)
            names = setdiff(isempty(shadows) ? all : union(all, _read_before(shadows, places, place)), inside)
            union!(reads[name], names)
            push!(get!(Vector{Tuple{Int,Vector{Symbol},Vector{Symbol}}}, places, name), (place, names, inside))
        end
        _FunctionReads(Set{Symbol}(), reads, places)
    end
    # Adds the names that are given a local function known so far, or one that a call gives and that is
    # called itself (`called`), as in `p = mk(w); p(1.0)`. They come in the order of their assignments, and one that
    # is given a name known later in the next `round`, so that each assignment is looked at where it can be one.
    _deffun_julia_second_names!(functions, reads, x, called) = begin
        given, by, left = _value_bindings!(Any[], x), Dict{Symbol,Vector{Int}}(), BinaryMinHeap{Tuple{Int,Int}}()
        for (i, (name, value)) in enumerate(given)
            haskey(reads, name) && continue
            for v in _deffun_julia_outcomes(value), n in (name in called ? (v, _deffun_julia_owner(v)) : (v,))
                n isa Symbol ? push!(get!(Vector{Int}, by, n), i) : name in called && Meta.isexpr(n, :call) && push!(left, (1, i))
            end
        end
        foreach(n -> foreach(i -> push!(left, (1, i)), get(by, n, ())), collect(keys(reads)))
        while !isempty(left)
            round, i = pop!(left)
            name, value = given[i]
            haskey(reads, name) && continue
            push!(functions, (name, (), value))
            reads[name] = Symbol[]
            foreach(k -> push!(left, (k > i ? round : round + 1, k)), get(by, name, ()))
        end
    end
    _value_bindings!(out, x) = out
    _value_bindings!(out, x::Expr) = begin
        x.head === :(=) && x.args[1] isa Symbol && push!(out, (x.args[1], x.args[2]))
        foreach(a -> _value_bindings!(out, a), x.args)
        out
    end
    _called_names!(out, x) = out
    _called_names!(out, x::Expr) = begin
        x.head === :call && x.args[1] isa Symbol && push!(out, x.args[1])
        foreach(a -> _called_names!(out, a), x.args)
        out
    end
    _deffun_julia_named_functions!(out, x) = out
    _deffun_julia_named_functions!(out, x::Expr) = begin
        closure = _deffun_julia_closure(x)
        isnothing(closure) || closure[1] isa Symbol && push!(out, closure)
        foreach(a -> _deffun_julia_named_functions!(out, a), x.args)
        out
    end
    # The recorded source with the copies Stan's assignment makes. ReactiveKernels reads
    # `e = v` as Julia, where both names are one array, so a later `e[1] = 5.0` would
    # change `v` too. Where the assigned local, or a name its value can share memory with,
    # is written by index or `.=` somewhere in the body, the value is a copy. What a name
    # holds is not always known, so `_julia_source_copy` leaves a number as it is. `facts`
    # has the names `written`, those whose entries are numbers (`plain`), and what each local
    # function can hand back from outside (`reads`).
    _deffun_julia_source_copies(x, facts) = x
    _deffun_julia_source_copies(x::Expr, facts) = begin
        recur(a) = _deffun_julia_source_copies(a, facts)
        x.head === :for && return _deffun_julia_rounds(_deffun_julia_own_sources(x, names -> any(in(facts.written), names), facts.reads) do c, names, _
                :($stan._julia_source_copy($c))
            end, recur(x.args[2])) do s, body, refused
            target, source = s.args
            names = _deffun_julia_value_names(source, facts.reads)
            any(n -> n in facts.written && !(n in facts.plain), names) ||
                any(in(refused ? facts.handed : facts.written), _deffun_julia_targets(target)) || return nothing
            (s, Expr(:block, Expr(:(=), target, :($stan._julia_source_copy($target))), body.args...))
        end
        x.head === :generator && return Expr(:generator, recur(x.args[1]), x.args[2:end]...)
        x.head === :(=) && !Meta.isexpr(x.args[1], (:call, :where, :ref)) || return Expr(x.head, map(recur, x.args)...)
        _deffun_julia_row_helper(x.args...) && return x
        Expr(:(=), x.args[1], _deffun_julia_source_copy(x.args[1], recur(x.args[2]), facts))
    end
    _deffun_julia_source_copy(target, value, facts) = begin
        always = any(t -> _deffun_julia_owner(t) in facts.written, _deffun_julia_targets(target))
        parts = Meta.isexpr(target, :tuple) && !any(a -> Meta.isexpr(a, (:..., :parameters)), target.args) ? target.args : ()
        same(t, v) = _deffun_julia_source_copy(t, v, facts)
        # `(a, b) = (v, w)` and `(a, b) = t`: only the parts that are written.
        if !isempty(parts) && Meta.isexpr(value, :tuple) && length(parts) == length(value.args) &&
                !any(a -> Meta.isexpr(a, (:..., :parameters, :(=))), value.args)
            return Expr(:tuple, map(same, parts, value.args)...)
        elseif always && !isempty(parts) && value isa Symbol && !(value in facts.written)
            return Expr(:tuple, (same(t, :($value[$i])) for (i, t) in enumerate(parts))...)
        end
        _deffun_julia_copied(value, always, facts)
    end
    # `value` with a copy of what it can share: a name, `v'`, the value of a branch or a
    # block, an entry of an array literal, a part of a tuple, the result of a function that
    # can hand back its argument, and `a[1]`, `t[1]` or `t.a`.
    _deffun_julia_copied(value, always, facts) = value
    _deffun_julia_copied(value::Symbol, always, facts) =
        always || value in facts.written ? :($stan._julia_source_copy($value)) : value
    _deffun_julia_copied(value::Expr, always, facts) = begin
        same(a) = _deffun_julia_copied(a, always, facts)
        value.head in (:if, :elseif) && return Expr(value.head, value.args[1], map(same, value.args[2:end])...)
        value.head in (:tuple, :parameters) && return Expr(value.head, map(value.args) do a
            Meta.isexpr(a, (:(=), :kw)) && return Expr(a.head, a.args[1], same(a.args[2]))
            part = same(a)
            # `(; a, t.b)` names its parts after what it reads.
            part === a || value.head === :tuple || Meta.isexpr(a, :...) ? part :
                Expr(:kw, a isa Symbol ? a : a.args[2].value, part)
        end...)
        value.head in (Symbol("'"), :(::), :...) && return Expr(value.head, same(value.args[1]), value.args[2:end]...)
        value.head in (:block, :let) && !isempty(value.args) &&
            return Expr(value.head, value.args[1:end-1]..., same(value.args[end]))
        # An array of vectors holds the vectors it is made of.
        value.head === :vect && return Expr(:vect, map(same, value.args)...)
        value.head in (:comprehension, :generator) && return Expr(value.head, same(value.args[1]), value.args[2:end]...)
        shares() = always || any(in(facts.written), _deffun_julia_value_names(value, facts.reads))
        # One index gives a number, unless the name can be a tuple or an array of vectors.
        part = value.head === :ref ? length(value.args) == 2 && !(value.args[1] in facts.plain) :
            value.head === :. && value.args[2] isa QuoteNode
        (part || value.head === :(=) || value.head === :call && _deffun_julia_hands_back(value)) && shares() ?
            :($stan._julia_source_copy($value)) : value
    end
    # Whether a call in the recorded source can give an array it was given: one of a local
    # function or of one defined elsewhere, `to_vector`, `reshape`, and what this lowering
    # wraps around a value. The other methods of `jcall` make a new array, though its entries
    # can be vectors they were given, and so does an operator, except `+v`.
    _deffun_julia_hands_back(x) = begin
        f = x.args[1]
        _deffun_julia_written_function(f) && return true
        name = _syntax_name(f)
        name === :jcall || return f isa Symbol && f !== :(:) || name in (
            :_deffun_julia_validate, :_julia_source_call, :_julia_own_call, :_julia_source_either, :_julia_source_stored,
            :_julia_row_entries, :_julia_row, :_julia_external)
        at = findfirst(a -> Meta.isexpr(a, :call, 1) && Meta.isexpr(a.args[1], :curly, 2) && a.args[1].args[1] === Val, x.args)
        isnothing(at) && return true
        tag = x.args[at].args[1].args[2].value
        tag in (:to_vector, :to_row_vector, :reshape) && return true
        # After the tag come the scope and the operands.
        Base.isoperator(tag) && return length(x.args) == at + 2 && tag in (:+, :*)
        !any(methods(jcall, Tuple{Val{tag},Vararg{Any}})) do m
            Base.unwrap_unionall(m.sig).parameters[2] === Val{tag}
        end
    end
    _deffun_julia_declares_anything(x) = x isa Expr && (Meta.isexpr(x, :(::)) &&
        (Meta.isexpr(x.args[end], :ref) ? x.args[end].args[1] : x.args[end]) === :anything ||
        any(_deffun_julia_declares_anything, x.args))
    # The helper through which a row is written (`_deffun_julia_source_places`): the row
    # itself was copied where it was assigned.
    _deffun_julia_row_helper(target, value) = target isa Symbol && startswith(string(target), "##row#") &&
        Meta.isexpr(value, :call, 2) && _syntax_name(value.args[1]) === :_julia_row_entries
    # Marks the rebindings of the static lowering that `_deffun_julia_rebind`
    # converts (todo 1i3c11o): an assignment or update of a local inside an
    # `if` branch or a loop body (or `let`) below the binding it replaces, whose
    # value joins the other paths afterwards. `levels` maps a bound name to the
    # nesting level of its binding; a nested block binds into a copy, because
    # its bindings do not reach the statements after it. A straight-line
    # rebinding stays as written: no other path joins it. Closures,
    # comprehensions and the right-hand sides are left alone, and so is a
    # local a closure reads (written in place instead).
    _deffun_julia_mark_rebinds(x, levels, level, captured) = x
    _deffun_julia_mark_rebinds(x::Expr, levels, level, captured) = begin
        nested(b, inner=copy(levels)) = _deffun_julia_mark_rebinds(b, inner, level + 1, captured)
        bind!(name) = name isa Symbol && get!(levels, name, level)
        rebound(name) = name isa Symbol && !(name in captured) && get(levels, name, level) < level
        # The names a `for` iteration or a `let` binds: new locals of the block.
        fresh!(inner, s) = s isa Symbol ? (inner[s] = level + 1) :
            Meta.isexpr(s, (:(=), :(::))) ? fresh!(inner, s.args[1]) :
            Meta.isexpr(s, (:tuple, :block)) ? foreach(a -> fresh!(inner, a), s.args) : nothing
        op = _deffun_julia_update_op(x.head)
        if x.head === :block
            Expr(:block, map(a -> _deffun_julia_mark_rebinds(a, levels, level, captured), x.args)...)
        elseif x.head in (:if, :elseif)
            Expr(x.head, x.args[1], map(nested, x.args[2:end])...)
        elseif x.head === :while
            Expr(x.head, x.args[1], nested(x.args[2]))
        elseif x.head in (:for, :let)
            inner = copy(levels)
            fresh!(inner, x.args[1])
            Expr(x.head, x.args[1], nested(x.args[2], inner))
        elseif x.head === :(=) && x.args[1] isa Symbol
            rebound(x.args[1]) && return Expr(:__deffun_julia_rebind__, x.args[1], x.args[2])
            bind!(x.args[1])
            x
        elseif !isnothing(op) && x.args[1] isa Symbol
            rebound(x.args[1]) ? Expr(:__deffun_julia_rebind__, x.args[1], x.args[2], QuoteNode(op)) : x
        elseif x.head === :(=) && Meta.isexpr(x.args[1], (:(::), :tuple))
            foreach(bind!, _deffun_julia_targets(x.args[1]))
            x
        elseif x.head === :(::) && length(x.args) == 2
            bind!(x.args[1])
            x
        else
            x
        end
    end
    # Names a closure in the body (a lambda, a `do` block, a comprehension) reads.
    _deffun_julia_closure_names!(out, x, inside=false) = (inside && x isa Symbol && push!(out, x); out)
    _deffun_julia_closure_names!(out, x::Expr, inside=false) = begin
        inside = inside || x.head in (:->, :do, :comprehension, :generator)
        foreach(a -> _deffun_julia_closure_names!(out, a, inside), x.args)
        out
    end
    # A closure made by a call (`h = keep(w)`) needs the same mutable storage as
    # a literal closure (`h = z -> w`). A new SVector on each write leaves h with the old one.
    _deffun_julia_captured(body, facts) = begin
        names = _deffun_julia_closure_names!(Set{Symbol}(), body)
        foreach(read -> union!(names, read), values(facts.reads.reads))
        intersect!(names, facts.written)
    end
    # The expressions an `int` helper returns, marked as size positions for its
    # size twin: the body's last expression (through `if` branches) and every
    # `return`. A closure keeps its own returns.
    _deffun_julia_mark_size_returns(x, tail) = tail ? Expr(:__deffun_julia_size__, x) : x
    _deffun_julia_mark_size_returns(x::LineNumberNode, tail) = x
    _deffun_julia_mark_size_returns(x::Expr, tail) = begin
        mark(a, t) = _deffun_julia_mark_size_returns(a, t)
        if x.head === :block
            last = findlast(a -> !(a isa LineNumberNode), x.args)
            Expr(:block, (mark(a, tail && i == last) for (i, a) in enumerate(x.args))...)
        elseif x.head in (:if, :elseif)
            Expr(x.head, mark(x.args[1], false), (mark(a, tail) for a in x.args[2:end])...)
        elseif x.head === :return
            Expr(:return, mark(x.args[1], true))
        elseif x.head in (:->, :function, :do)
            x
        elseif tail && !(x.head in (:(=), :for, :while, :(::), :.=, :local, :global)) &&
                isnothing(_deffun_julia_update_op(x.head))
            Expr(:__deffun_julia_size__, x)
        else
            Expr(x.head, (mark(a, false) for a in x.args)...)
        end
    end

    # The values a body returns, marked for `_julia_external`: the body's last
    # expression (through blocks, `let` and `if` branches; an assignment there
    # returns its local) and every `return`. A closure keeps its own returns.
    _deffun_julia_result(x) = Expr(:__deffun_julia_result__, x)
    _deffun_julia_assigned(lhs) = lhs isa Symbol ? lhs :
        Meta.isexpr(lhs, :(::)) && length(lhs.args) == 2 && lhs.args[1] isa Symbol ? lhs.args[1] : nothing
    _deffun_julia_mark_results(x, tail) = tail ? _deffun_julia_result(x) : x
    _deffun_julia_mark_results(x::LineNumberNode, tail) = x
    _deffun_julia_mark_results(x::Expr, tail) = begin
        mark(a, t) = _deffun_julia_mark_results(a, t)
        if x.head === :block
            last = findlast(a -> !(a isa LineNumberNode), x.args)
            out = Expr(:block)
            for (i, a) in enumerate(x.args)
                # A final assignment stays a statement of its block, followed
                # by the local it returns.
                if tail && i == last && a isa Expr && (a.head === :(=) || !isnothing(_deffun_julia_update_op(a.head))) &&
                        !isnothing(_deffun_julia_assigned(a.args[1]))
                    push!(out.args, Expr(a.head, a.args[1], mark(a.args[2], false)),
                        _deffun_julia_result(_deffun_julia_assigned(a.args[1])))
                else
                    push!(out.args, mark(a, tail && i == last))
                end
            end
            out
        elseif x.head in (:if, :elseif)
            Expr(x.head, mark(x.args[1], false), (mark(a, tail) for a in x.args[2:end])...)
        elseif x.head === :let
            Expr(:let, x.args[1], mark(x.args[2], tail))
        elseif x.head === :return
            isempty(x.args) ? x : Expr(:return, mark(x.args[1], true))
        elseif x.head in (:->, :function, :do)
            x
        elseif tail && (x.head === :(=) || !isnothing(_deffun_julia_update_op(x.head))) &&
                !isnothing(_deffun_julia_assigned(x.args[1]))
            Expr(:block, Expr(x.head, x.args[1], mark(x.args[2], false)),
                _deffun_julia_result(_deffun_julia_assigned(x.args[1])))
        elseif tail && !(x.head in (:(=), :for, :while, :(::), :.=, :local, :global)) &&
                isnothing(_deffun_julia_update_op(x.head))
            _deffun_julia_result(x)
        else
            Expr(x.head, (mark(a, false) for a in x.args)...)
        end
    end
    # The local a destination method fills (`_julia_into`, snag
    # `a-stanblocks-def-e33a9bbc`), as `(name, index)` of the top-level
    # statement that binds it, or `nothing`. The body returns that local and
    # nothing else: its last statement is the bare name (or `return name`), with
    # no other `return` outside a closure. The local is bound exactly once, by
    # that statement, to `rep_vector(x, n)`, `rep_array(x, dims...)` or
    # `rep_matrix(x, m, n)`, optionally through a typed declaration that is not a
    # row vector. It is no argument, and no closure writes it. Every other write
    # is an indexed write or `.=`, which a dense array takes in place.
    _deffun_julia_returns(x) = 0
    _deffun_julia_returns(x::Expr) = x.head in (:->, :function, :do) ? 0 :
        (x.head === :return) + sum(_deffun_julia_returns, x.args; init=0)
    _deffun_julia_destination_local(body, arg_names, counts, captured, locals) = begin
        Meta.isexpr(body, :block) || return nothing
        last = findlast(a -> !(a isa LineNumberNode), body.args)
        isnothing(last) && return nothing
        tail = body.args[last]
        name = Meta.isexpr(tail, :return, 1) ? tail.args[1] : tail
        name isa Symbol || return nothing
        _deffun_julia_returns(body) == Meta.isexpr(tail, :return) || return nothing
        (name in arg_names || name in captured) && return nothing
        for (i, st) in enumerate(body.args)
            Meta.isexpr(st, :(=), 2) || continue
            lhs, rhs = st.args
            if Meta.isexpr(lhs, :(::), 2)
                lhs.args[1] === name || continue
                _deffun_julia_type_center(lhs.args[2]) === :row_vector && return nothing
            elseif lhs !== name
                continue
            end
            Meta.isexpr(rhs, :call) && length(rhs.args) >= 3 || return nothing
            g, gargs = rhs.args[1], rhs.args[2:end]
            g in (:rep_vector, :rep_array, :rep_matrix) && !(g in locals) &&
                _deffun_julia_plain_args(gargs) || return nothing
            g === :rep_vector && length(gargs) != 2 && return nothing
            g === :rep_matrix && length(gargs) != 3 && return nothing
            # Every binding of the name is this statement's (a typed
            # declaration counts its `::` too).
            own = _deffun_julia_bindings!(Dict{Symbol,Int}(), Set{Symbol}(), st)
            get(counts, name, 0) == get(own, name, 0) || return nothing
            return (name, i)
        end
        nothing
    end
    # Names the signature or the body declares (`x::T`) by the kind of their
    # type: rows and matrices, whose reads `_julia_index` orients, and
    # two-dimensional arrays, whose row slices are arrays. `numeric` maps the names
    # that are arrays of numbers for certain to their number of dimensions.
    _deffun_julia_declared!(out, x) = out
    _deffun_julia_declared!(out, x::Expr) = begin
        if x.head === :(::) && length(x.args) == 2 && x.args[1] isa Symbol
            ct, dims = _deffun_julia_local_type(x.args[2])
            if ct === :row_vector || (ct isa Symbol && _julia_matrix_type(ct))
                push!(out.oriented, x.args[1])
            elseif ct in (:real, :int, :anything) && length(dims) >= 2
                push!(out.arrays, x.args[1])
            end
            (ct in (:real, :int) || ct isa Symbol && (_julia_matrix_type(ct) || _julia_vector_type(ct) && ct !== :any_vector && length(dims) == 1)) &&
                (out.numeric[x.args[1]] = length(dims))
        elseif x.head === :(=) && x.args[1] isa Symbol
            f = Meta.isexpr(x.args[2], :call) ? x.args[2].args[1] : nothing
            f in (:rep_matrix, :rep_vector) && (out.numeric[x.args[1]] = f === :rep_matrix ? 2 : 1)
            kind = _deffun_julia_value_kind(x.args[2], out)
            kind isa Int ? (out.copies[x.args[1]] = kind) :
                isnothing(kind) || push!(kind === :array ? out.arrays : out.oriented, x.args[1])
        end
        x.head in (:->, :function, :do) || foreach(a -> _deffun_julia_declared!(out, a), x.args)
        out
    end

    # Whether a value of two dimensions is a matrix or an array, as far as its
    # expression tells: Stan has no arithmetic of arrays, and does not transpose them.
    # Copies of a value, `rep_array(z, n...)`, have the number of the counts `n`.
    _deffun_julia_value_kind(x, names) = nothing
    _deffun_julia_value_kind(x::Symbol, names) =
        x in names.arrays ? :array : x in names.oriented ? :matrix : get(names.copies, x, nothing)
    _deffun_julia_value_kind(x::Expr, names) = begin
        x.head === Symbol("'") && return :matrix
        x.head === :call || return nothing
        f, args = x.args[1], x.args[2:end]
        f === :to_array_2d ? :array :
            f === :rep_array && length(args) > 1 && _deffun_julia_plain_args(args) ? length(args) - 1 :
            f === :rep_array && length(args) > 2 ? :array :
            f === :append_array && !isempty(args) ? _deffun_julia_value_kind(args[1], names) :
            f in (:+, :-, :*, :/, :\, :.+, :.-, :.*, :./, :rep_matrix, :to_matrix, :append_row, :append_col,
                :diag_matrix, :identity_matrix, :transpose) ? :matrix : nothing
    end

    # The body's statements, with each row argument held as a row in a binding
    # of its own (a closure that reads one captures a local assigned once).
    _deffun_julia_holding(holds, stmts) = isempty(holds) ? stmts :
        Any[Expr(:let, Expr(:block, holds...), Expr(:block, stmts...))]

    _deffun_julia_dim_symbols!(out, x::Symbol) = (push!(out, x); out)
    _deffun_julia_dim_symbols!(out, x::Expr) = begin
        args = x.head === :call ? x.args[2:end] : x.args
        foreach(a -> _deffun_julia_dim_symbols!(out, a), args)
        out
    end
    _deffun_julia_dim_symbols!(out, _) = out

    # Named functions and `do` blocks, for which a body has no Julia code.
    _deffun_julia_defines(x) = false
    _deffun_julia_defines(x::Expr) = x.head === :do ||
        x.head in (:function, :(=)) && Meta.isexpr(_deffun_julia_signature_call(x.args[1]), :call) || any(_deffun_julia_defines, x.args)
    _deffun_julia_signature_call(x) = Meta.isexpr(x, (:where, :(::))) ? _deffun_julia_signature_call(x.args[1]) : x

    # The sizes (`n` of `x::vector[n]`) that the default of argument `i` reads, each with the
    # assignment that takes it from the first argument before it that has it.
    _deffun_julia_sizes_read(value, names, mapped, i) = begin
        read, found = _syntax_names(value), OrderedDict{Symbol,Expr}()
        for (name, item) in zip(names[1:i-1], mapped), (k, dim) in enumerate(item[4])
            dim isa Symbol && dim in read && !(dim in names) && dim !== :_ && !(name in (nothing, :_)) || continue
            entries = length(item[4]) == 1 ? :($stan._julia_row_entries($name)) : name
            get!(found, dim, :($dim = $Base.size($entries, $k)))
        end
        found
    end

    # The value of a default, with the steps that the body of a function of `args` gets; `rows`
    # are those declared `row_vector`. It is `nothing` where a body cannot have one.
    _deffun_julia_default(value, args, rows, def_mod, f, scope) = _deffun_julia_defines(value) ? nothing : try
        names = Set{Symbol}(n for n in map(_julia_arg_name, args) if n isa Symbol && n !== :_)
        body = _deffun_julia_row_appends(_deffun_julia_properties(Expr(:block, value)), rows)
        locals = _deffun_julia_local_names!(copy(names), body)
        counts = _deffun_julia_bindings!(Dict{Symbol,Int}(), Set{Symbol}(), body)
        declared = (; oriented=Set{Symbol}(), arrays=Set{Symbol}(), copies=Dict{Symbol,Int}(), numeric=Dict{Symbol,Int}())
        foreach(a -> _deffun_julia_declared!(declared, a), (args..., body))
        facts = _deffun_julia_writes(args, body, scope, declared.numeric)
        # A later argument isn't bound yet.
        static = (; sizes=Dict{Symbol,Symbol}(), locals=union(locals, keys(counts)), arguments=(), row_result=false, held=true, facts.handed,
            captured=_deffun_julia_captured(body, facts), declared...)
        body = _named_callees(body, facts.scope)
        body = _deffun_julia_mark_owned(body, (; facts..., static.captured))
        body = _deffun_julia_mark_rebinds(body, Dict{Symbol,Int}(n => 0 for n in names), 0, static.captured)
        _deffun_julia_transform(body, locals, def_mod, f, Any[names...], static)
    catch e
        e isa ErrorException || rethrow()
        nothing
    end

    _deffun_julia_expr(fcall, rv, body; source, def_mod, peers) = begin
        ismissing(body) && return nothing
        f = fcall.args[1]
        f isa Symbol || return nothing
        body = _plain_callees(body, def_mod, peers.own)
        _deffun_julia_excluded_definition(f) && return nothing
        all_args = Any[fcall.args[2:end]...]
        any(_is_type_token, all_args) && return nothing
        any(_deffun_julia_glue_arg, all_args) && return nothing
        positional = !isempty(all_args) && Meta.isexpr(all_args[1], :parameters) ? all_args[2:end] : all_args
        params = !isempty(all_args) && Meta.isexpr(all_args[1], :parameters) ? all_args[1] : nothing
        flat_args = isnothing(params) ? copy(positional) : vcat(positional, params.args)

        mapped = map(_deffun_julia_mapped_arg, flat_args)
        mapped_pos = mapped[1:length(positional)]
        # The type of a keyword decides about no method, so it can take a row there.
        takes_row(a) = Meta.isexpr(a, :kw) ? Expr(:kw, takes_row(a.args[1]), a.args[2:end]...) :
            Expr(:(::), a.args[1:end-1]..., :($Union{$(a.args[end]),$(LinearAlgebra.AdjOrTransAbsVec)}))
        mapped_kw = [item[3] in ((:any_vector, 1), (:anything, 1)) ? (takes_row(item[1]), item[2:end]...) : item
            for item in mapped[length(positional)+1:end]]
        # A `row_vector` argument is read as its entries (a body that calls
        # another passes a row), sized, and then held as a row.
        row_arg(a) = (a = Meta.isexpr(a, :kw) ? a.args[1] : a;
            Meta.isexpr(a, :(::)) && length(a.args) == 2 &&
            _deffun_julia_local_type(a.args[2]) isa Tuple{Symbol,Vector{Any}} &&
            first(_deffun_julia_local_type(a.args[2])) === :row_vector &&
            length(last(_deffun_julia_local_type(a.args[2]))) == 1)
        row_args = Symbol[_julia_arg_name(a) for a in flat_args
            if row_arg(a) && !isnothing(_julia_arg_name(a)) && _julia_arg_name(a) !== :_]
        # A default is a value of a body too: a call in it that gets a row gets it as one. It
        # reads the arguments before it, a `row_vector` as a row. It stays as written where it
        # reads none or a body refuses it, where a call from outside leaves out a positional
        # argument, and where its value is not of the Julia type that its argument has. With
        # such a type a list or `A[i]` that reads no row stays as written too, which Julia takes
        # for a `Vector` and for an entry. It is plain Julia then, and reads a plain vector for
        # a row, as the result of another function was one.
        as_written(value, read, i) = begin
            given = Expr[]
            for (item, a) in zip(mapped[1:i-1], flat_args), n in (_julia_arg_name(a),)
                n in read || continue
                entries = :($stan._julia_array_entries)
                item[2][1] === :exact ? push!(given, :($n = $entries($n, $(annotation(item[1]))))) :
                    item[2][1] === :vararg ? push!(given, :($n = $(Base.map)($entries, $n))) :
                    item[3][1] in (:row_vector, :any_vector, :anything) && item[3][2] < 2 && push!(given, :($n = $entries($n)))
            end
            isempty(given) ? value : Expr(:let, Expr(:block, given...), Expr(:block, value))
        end
        annotation(a) = Meta.isexpr(a, :kw) ? annotation(a.args[1]) : a.args[end]
        # A default can also read a size that an argument before it gives, as the body does:
        # `n` of `x::vector[n]`. The first argument that has it decides.
        default_value(value, i) = begin
            sized = _deffun_julia_sizes_read(value, map(_julia_arg_name, flat_args), mapped, i)
            isempty(sized) ? sized_default(value, i, Symbol[]) : Expr(:let, Expr(:block, Base.values(sized)...),
                Expr(:block, sized_default(value, i, collect(keys(sized)))))
        end
        holds_closure(x) = Meta.isexpr(x, :->) || x isa Expr && !(x.head in (:quote, :inert)) && any(holds_closure, x.args)
        sized_default(value, i, dims) = begin
            read = intersect(_syntax_names(value), map(_julia_arg_name, flat_args[1:i-1]))
            # A closure that calls a function of Stan's, which the module doesn't have, is lowered as in a
            # body. Otherwise it would call one's own of that name, if that is defined later.
            if isempty(read)
                called = Set{Symbol}()
                holds_closure(value) && !isnothing(def_mod) && _add_stan_calls!(called, def_mod, value, peers.own)
                return any(g -> !_module_binds(def_mod, g), called) ? something(_deffun_julia_default(value, Any[], Set{Symbol}(), def_mod, f, peers.writes), value) : value
            end
            written = as_written(value, read, i)
            typed = mapped[i][2][1] === :exact
            typed && written === value && Meta.isexpr(value, (:vect, :hcat, :vcat, :ref)) && return value
            held = filter(in(read), row_args)
            lowered = _deffun_julia_default(value, Any[flat_args[1:i-1]..., dims...], Set{Symbol}(held), def_mod, f, peers.writes)
            isnothing(lowered) && return written
            isempty(held) || (lowered = Expr(:let, Expr(:block, (:($n = $stan._julia_row($stan._julia_row_entries($n))) for n in held)...),
                Expr(:block, lowered)))
            if typed
                # No function takes the two: ReactiveKernels reads this code as it is lowered.
                found = gensym(:default)
                return Expr(:let, :($found = $lowered), Expr(:block,
                    Expr(:if, :($(Core.isa)($found, $(annotation(mapped[i][1])))), found, written)))
            end
            # The entries of a row are what an argument declared a vector or an array takes.
            type, dims = mapped[i][3]
            dims == 1 && !(type in (:row_vector, :any_vector, :anything)) ? :($stan._julia_row_entries($lowered)) : lowered
        end
        mapped_kw = map(enumerate(mapped_kw)) do (i, item)
            Meta.isexpr(item[1], :kw) || return item
            (Expr(:kw, item[1].args[1], default_value(item[1].args[2], length(positional) + i)), item[2:end]...)
        end
        # Julia does not specialize a method on an argument it only passes on
        # when that argument is a function or a vararg tail: such a helper
        # compiles once for `::Function` or `Vararg{Float64}`, and every call
        # through it dispatches at run time and boxes its results. A system
        # tag passed through a walk (`walk(system, x...) = step(system, x...)`)
        # is that case. Each untyped positional argument therefore gets its
        # own static parameter, and a vararg tail `Vararg{Any,N}`, which Julia
        # always specializes; dispatch is unchanged. Beside keywords Julia knows a tail only
        # as `x...`: it hands one that is declared as a `Vararg` to the body as one tuple.
        static_params = Symbol[]
        specialized(arg) = if arg isa Symbol
            push!(static_params, gensym(:T))
            Expr(:(::), arg, static_params[end])
        elseif Meta.isexpr(arg, :(...)) && arg.args[1] isa Symbol && isnothing(params)
            push!(static_params, gensym(:N))
            Expr(:(::), arg.args[1], :($Vararg{$Any,$(static_params[end])}))
        else
            arg
        end
        # A keyword too: a body passes one that is a function on (`_julia_held_apply`).
        specialized_keyword(arg) = arg isa Symbol ? specialized(arg) : Meta.isexpr(arg, :kw) ?
            Expr(:kw, specialized_keyword(arg.args[1]), arg.args[2:end]...) : arg
        julia_call_args = Any[]
        if !isnothing(params)
            push!(julia_call_args, Expr(:parameters, map(specialized_keyword, first.(mapped_kw))...))
        end
        # A default that reads an argument or a size has Stan's value in `_julia_held` only
        # (`shorter`, below), which a call from outside that leaves it out then takes as well.
        # Julia evaluates any other default itself.
        reads_arguments = any(((i, a),) -> Meta.isexpr(a, :kw) && default_value(a.args[2], i) !== a.args[2], enumerate(first.(mapped_pos)))
        without_defaults(args) = reads_arguments ? Any[Meta.isexpr(a, :kw) ? a.args[1] : a for a in args] : args
        append!(julia_call_args, map(specialized, without_defaults(first.(mapped_pos))))
        with_params(call) = isempty(static_params) ? call : Expr(:where, call, static_params...)
        julia_call = with_params(Expr(:call, f, julia_call_args...))

        arg_names = filter(!isnothing, _julia_arg_name.(flat_args))
        locals = Set{Symbol}(arg_names)
        julia_source_body = _deffun_julia_properties(Meta.isexpr(body, :block) ? body : Expr(:block, source, body))
        rows = _deffun_julia_row_vectors!(Set{Symbol}(
            _julia_arg_name(a) for a in flat_args if Meta.isexpr(a, :(::)) && length(a.args) == 2 &&
                _deffun_julia_type_center(a.args[2]) === :row_vector), julia_source_body)
        isempty(rows) || (julia_source_body = _deffun_julia_row_appends(julia_source_body, rows))
        julia_source_body = _deffun_julia_own_arguments(all_args, julia_source_body, peers.writes)
        _deffun_julia_local_names!(locals, julia_source_body)
        promote_args = Any[n for n in arg_names if n !== :_]

        # Size-inferred shared dimensions: a dim SYMBOL that is not itself an
        # argument name is bound from the first array arg that carries it and
        # checked against every later one. Collect all its sites up front so a
        # failing check can name the inference source and list every site's
        # size (mirrors the Stan-emission `reject`; user request 2026-08-14).
        julia_dim_sites = OrderedDict{Symbol,Vector{Tuple{Symbol,Int}}}()
        for (arg, item) in zip(flat_args, mapped)
            name = _julia_arg_name(arg)
            (isnothing(name) || name === :_) && continue
            for (i, dim) in enumerate(item[4])
                (dim isa Symbol && dim !== :(_) && !(dim in arg_names)) || continue
                push!(get!(julia_dim_sites, dim, Tuple{Symbol,Int}[]), (name, i))
            end
        end
        known = Set{Symbol}(arg_names)
        dim_preamble = Any[]
        seen_dims = Set{Symbol}()
        dim_origin = OrderedDict{Symbol,Tuple{Symbol,Int}}()
        for (arg, item) in zip(flat_args, mapped)
            name = _julia_arg_name(arg)
            isnothing(name) && continue
            name === :_ && begin
                any(dim -> dim isa Symbol && dim in _syntax_names(julia_source_body), item[4]) && error(
                    "@deffun ($f): Julia emission cannot bind a body-used dimension from anonymous argument `$arg`; name the argument or remove `@juliacompat`."
                )
                continue
            end
            dims = item[4]
            for (i, dim) in enumerate(dims)
                dim === :(_) && continue
                if dim isa Symbol && !(dim in known) && !(dim in seen_dims)
                    push!(seen_dims, dim)
                    push!(known, dim)
                    push!(locals, dim)
                    # `Base.size` by value: an argument may be named `size`.
                    push!(dim_preamble, :($dim = $Base.size($name, $i)))
                    dim_origin[dim] = (name, i)
                else
                    syms = _deffun_julia_dim_symbols!(Set{Symbol}(), dim)
                    unknown = setdiff(syms, known)
                    isempty(unknown) || error(
                        "@deffun ($f): Julia emission cannot derive dimension expression `$dim`; unknown symbols $(collect(unknown)). Remove `@juliacompat`."
                    )
                    if dim isa Symbol && haskey(julia_dim_sites, dim)
                        # A size-inferred shared dim: name where it came from
                        # and list every site's size. `sites_expr` reads each
                        # site's runtime size at the check point.
                        origin_arg, origin_i = first(julia_dim_sites[dim])
                        sites_expr = Expr(:tuple, (
                            :(($(QuoteNode(an)), $ii, $Base.size($an, $ii)))
                            for (an, ii) in julia_dim_sites[dim]
                        )...)
                        push!(dim_preamble, :($stan._deffun_julia_check_dim(
                            $name, $i, $dim, $(QuoteNode(f)), $(QuoteNode(name)),
                            $(QuoteNode(dim)), $(QuoteNode(origin_arg)), $origin_i, $sites_expr
                        )))
                    else
                        push!(dim_preamble, :($stan._deffun_julia_check_dim(
                            $name, $i, $dim, $(QuoteNode(f)), $(QuoteNode(name))
                        )))
                    end
                end
            end
        end

        # Keyword/default/vararg wrappers keep their existing lowered-code
        # route. Only a complete positional body has this argument binding.
        positional_only = isnothing(params) && all(a -> a isa Symbol ||
                (Meta.isexpr(a, :(::)) && length(a.args) == 2), first.(mapped_pos)) &&
                all(n -> !isnothing(n) && n !== :_, _julia_arg_name.(positional))

        # The Julia method runs the static lowering (`_deffun_julia_transform`;
        # snag `juliacompat-fixe-b2a30659`). A local that a size position reads
        # gets a static companion: a signature dimension the body never rebinds
        # takes the static size of its argument's axis, and a local assigned
        # once, at the top of the body, the size lowering of its value. An `int`
        # helper also gets a size twin, whose returned expressions are size
        # positions: a call to it in a size position of another body reads the
        # twin, so `n_states(x)::int = 3` sizes `rep_vector(0., n_states(x))`.
        counts = _deffun_julia_bindings!(Dict{Symbol,Int}(), Set{Symbol}(), julia_source_body)
        declared = (; oriented=Set{Symbol}(), arrays=Set{Symbol}(), copies=Dict{Symbol,Int}(), numeric=Dict{Symbol,Int}())
        foreach(a -> _deffun_julia_declared!(declared, a), flat_args)
        _deffun_julia_declared!(declared, julia_source_body)
        facts = _deffun_julia_writes(all_args, julia_source_body, peers.writes, declared.numeric)
        # A size twin needs plain positional arguments; an anonymous one, as
        # in `n_states(::typeof(system))::int = 3`, is fine.
        twin_body = isnothing(params) && rv === :int &&
            all(a -> a isa Symbol || Meta.isexpr(a, :(::)), first.(mapped_pos)) ?
            _deffun_julia_mark_size_returns(julia_source_body, true) : nothing
        uses = _deffun_julia_size_uses!(Set{Symbol}(), julia_source_body, locals)
        isnothing(twin_body) || _deffun_julia_size_uses!(uses, twin_body, locals)
        top_name(st) = Meta.isexpr(st, :(=)) ? (st.args[1] isa Symbol ? st.args[1] :
            Meta.isexpr(st.args[1], :(::)) && st.args[1].args[1] isa Symbol && st.args[1].args[2] === :int ?
            st.args[1].args[1] : nothing) : nothing
        top = Dict{Symbol,Any}()
        for st in julia_source_body.args
            name = top_name(st)
            isnothing(name) || name in arg_names || name in seen_dims || get(counts, name, 0) != 1 ||
                (top[name] = st.args[2])
        end
        while true
            n = length(uses)
            foreach(((name, value),) -> name in uses && _deffun_julia_size_symbols!(uses, value), top)
            length(uses) == n && break
        end
        sizes = Dict{Symbol,Symbol}(name => Symbol("##size#", name) for name in uses
            if haskey(top, name) || (haskey(dim_origin, name) && !haskey(counts, name)))
        rv_center, rv_dims = rv isa Union{Symbol,Expr} ? _deffun_julia_local_type(rv) : (nothing, Any[])
        row_result = rv_center === :row_vector && length(rv_dims) == 1
        static = (; sizes, locals=union(locals, keys(counts)), arguments=Set{Symbol}(arg_names), row_result, held=false, facts.handed,
            captured=_deffun_julia_captured(julia_source_body, facts),
            declared...)
        row_entries = Any[:($n = $stan._julia_row_entries($n)) for n in row_args]
        row_holds = Any[:($n = $stan._julia_row($n)) for n in row_args]
        # A row or a column, for `any_vector[n]` and `anything[n]`, is sized by its entries too,
        # and then held as it was given. By position, only `_julia_taken` can get a row there.
        takes_either(item) = item[3] in ((:any_vector, 1), (:anything, 1))
        either_names(items) = Symbol[name for name in _julia_arg_name.(first.(filter(takes_either, items)))
            if !isnothing(name) && name !== :_]
        either_keywords = either_names(mapped_kw)
        size_preamble = Any[:($(sizes[dim]) = $stan._julia_static_dim($name, $Val{$i}()))
            for (dim, (name, i)) in dim_origin if haskey(sizes, dim)]
        # Nothing can be written into a static value (`[1.0, z]` in a call). The body itself binds a new
        # one to the name, but a function that it calls, or one of its closures, needs a mutable copy.
        writable = Any[_deffun_julia_transform(:($n = $n), locals, def_mod, f, promote_args, static)
            for n in unique(arg_names) if n in static.captured || haskey(static.handed, n)]
        # The arguments are bound on entry, at the body's own level.
        marked(b) = begin
            b = _named_callees(b, facts.scope)
            b = _deffun_julia_mark_owned(b, (; facts..., static.captured))
            _deffun_julia_mark_rebinds(b, Dict{Symbol,Int}(n => 0 for n in arg_names), 0, static.captured)
        end
        static_body(b, static=static; either=either_keywords) = begin
            given = [name => gensym(name) for name in either]
            Expr(:block, source, row_entries..., Iterators.flatten((:($g = $n), :($n = $stan._julia_row_entries($n))) for (n, g) in given)...,
                dim_preamble..., size_preamble...,
                _deffun_julia_holding(Any[row_holds..., (:($n = $stan._julia_as_given($g, $n)) for (n, g) in given)..., writable...], map(marked(b).args) do st
            name = top_name(st)
            (isnothing(name) || !haskey(top, name) || !haskey(sizes, name)) &&
                return _deffun_julia_transform(st, locals, def_mod, f, promote_args, static)
            companion = sizes[name]
            value = _deffun_julia_size(st.args[2], locals, def_mod, f, promote_args, static)
            assign = Expr(:(=), st.args[1], :($stan._julia_size_int($companion)))
            Expr(:block, :($companion = $value), _deffun_julia_transform(assign, locals, def_mod, f, promote_args, static))
        end)...)
        end
        julia_body = static_body(_deffun_julia_mark_results(julia_source_body, true))
        # The method's recorded source keeps the dense lowering: the same values,
        # in the form ReactiveKernels' JAX translation reads.
        recorded = _deffun_julia_apart(julia_source_body, union(arg_names, seen_dims))
        # What is known by name, for the names it has now.
        own = (; locals=_deffun_julia_local_names!(copy(locals), recorded), counts=Dict{Symbol,Int}(),
            declared=(; oriented=Set{Symbol}(), arrays=Set{Symbol}(), copies=Dict{Symbol,Int}(), numeric=Dict{Symbol,Int}()))
        _deffun_julia_bindings!(own.counts, Set{Symbol}(), recorded)
        foreach(a -> _deffun_julia_declared!(own.declared, a), (flat_args..., recorded))
        integers = _deffun_julia_integers!(Dict{Symbol,Int}(), recorded)
        filter!(((name, n),) -> n == get(own.counts, name, 0), integers)
        for a in (flat_args..., seen_dims...)
            name = a isa Symbol ? (a in seen_dims ? a : nothing) :
                Meta.isexpr(a, :(::), 2) && a.args[2] === :int ? a.args[1] : nothing
            name isa Symbol && !haskey(own.counts, name) && (integers[name] = 0)
        end
        row_vectors, vectors = Set{Symbol}(), Set{Symbol}()
        foreach(a -> _deffun_julia_vectors!(row_vectors, vectors, a), flat_args)
        # What the arguments hold. Callers see to it that one without a type is no array of
        # vectors where that matters (`names.assumed`).
        kinds, untyped = Dict{Symbol,Any}(name => nothing for name in seen_dims), Set{Symbol}()
        # An array of row vectors is read as a matrix is, but is not one array of numbers in Julia.
        known_dims, dense = Dict{Symbol,Int}(), Set{Symbol}()
        for a in flat_args
            name = _julia_arg_name(a)
            name isa Symbol || continue
            kind = Meta.isexpr(a, :(::)) ? _deffun_julia_declared_kind(a.args[end]) : nothing
            isnothing(kind) && push!(untyped, name)
            kinds[name] = isnothing(kind) ? :matrix : kind.args[1]
            isnothing(kind) && continue
            known_dims[name] = _deffun_julia_declared_dims(a.args[end])
            kind.args[3] && get(own.counts, name, 0) == 0 && push!(dense, name)
        end
        numbers = Set{Symbol}(a.args[1] for a in flat_args if Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol &&
            a.args[2] in (:real, :int) && get(own.counts, a.args[1], 0) == 0)
        assumed = Dict{Symbol,Any}()
        positions = Dict{Symbol,Int}(_julia_arg_name(a) => i for (i, a) in enumerate(first.(mapped_pos)) if _julia_arg_name(a) isa Symbol)
        names = _deffun_julia_source_facts(recorded, _deffun_julia_source_kinds(recorded, (; ranks=_around(_deffun_julia_source_ranks(recorded,
                [(_julia_arg_name(a), item[2]) for (a, item) in zip(flat_args, mapped)], own.declared.numeric, own.counts)),
            locals=union(own.locals, keys(own.counts)), own.declared.oriented, own.declared.arrays, own.declared.copies, row_vectors=_around(row_vectors), row_result, integers=keys(integers),
            numbers=_around(numbers), dense=_around(dense), containers=_around(Set{Symbol}()), orientations=_around(Dict{Symbol,Any}()),
            scope=_around(Set{Symbol}(arg_names)), assumed, untyped, positions, known_dims,
            judged=IdDict{Any,Any}(), generic=Dict{Symbol,Bool}(), functions=Dict{Symbol,Bool}(), rows=true, plain=false, summed=false, def_mod, peers), kinds))
        # Which locals are used where a row matters: fewer of them, once those that only
        # pass a value to the others are known.
        marked_source, uses_row, places = _deffun_julia_mark_results(recorded, true), nothing, nothing
        for _ in 1:3
            found = Set{Symbol}()
            empty!(assumed)
            places = _deffun_julia_source_places(marked_source, (; names..., uses=found, oriented_uses=uses_row))
            uses_row == found && break
            uses_row = found
        end
        source_rows = _deffun_julia_holds_rows(places, def_mod, names.locals, peers)
        source_rows || (places = _deffun_julia_source_places(recorded, (; names..., rows=false, uses=Set{Symbol}(), oriented_uses=nothing, assumed=Dict{Symbol,Any}())))
        transformed = _deffun_julia_transform(places, own.locals, def_mod, f, promote_args, nothing, source_rows ? peers : false)
        # A write into a row goes through its entries there, so both forms are read.
        written_there = Set{Symbol}()
        foreach(b -> _deffun_julia_bindings!(Dict{Symbol,Int}(), written_there, b), (recorded, transformed))
        handed_there = Set{Symbol}(keys(_deffun_julia_writes(all_args, recorded, peers.writes, own.declared.numeric).handed))
        union!(written_there, handed_there)
        # An array of `anything` can hold vectors, and other names can hold that array.
        plain = any(_deffun_julia_declares_anything, (flat_args..., recorded)) ? Set{Symbol}() :
            Set{Symbol}(n for n in union(arg_names, keys(own.counts)) if !isnothing(_deffun_julia_orientation(n, names)))
        source_body = Expr(:block, source, row_entries..., dim_preamble..., _deffun_julia_source_copies(transformed,
            (; written=written_there, handed=handed_there, plain, reads=_deffun_julia_function_reads(transformed))).args...)
        julia_key = Tuple(item[2] for item in mapped_pos)
        slic_key = Tuple(item[3] for item in mapped_pos)
        # `_julia_held` hands a row on as one. Where the result can be or hold a row that the
        # function does not declare, it has the body, and the function gives what it gives
        # with plain vectors.
        named(a) = a === :_ ? gensym(:arg) : !(a isa Expr) ? a :
            a.head === :(::) ? Expr(:(::), length(a.args) == 1 ? gensym(:arg) : named(a.args[1]), a.args[end]) :
            a.head in (:kw, :...) ? Expr(a.head, named(a.args[1]), a.args[2:end]...) : a
        held_args = map(named, first.(mapped_pos))
        given_args = Any[Meta.isexpr(a, :kw) ? a.args[1] : a for a in held_args]
        handed = Any[Meta.isexpr(a, :...) ? Expr(:..., _julia_arg_name(a)) : _julia_arg_name(a) for a in held_args]
        options = isnothing(params) ? () :
            (Expr(:parameters, (Expr(:kw, name, name) for name in map(_julia_arg_name, params.args))...),)
        signature(args, callee...) = begin
            empty!(static_params)
            call = Expr(:call, callee[1], (isnothing(params) ? () : (Expr(:parameters, map(specialized_keyword, first.(mapped_kw))...),))...,
                callee[2:end]..., map(specialized, args)...)
            with_params(call)
        end
        of_function(callee) = (:($stan.$callee), Expr(:(::), :($typeof($f))))
        # An argument can have the function's name.
        itself = f in arg_names ? GlobalRef(def_mod, f) : f
        # An array of rows is read as a matrix is, and hands on rows.
        lists_rows = any(_deffun_julia_lists_rows, (flat_args..., recorded))
        holds = !row_result &&
            (rv_center in (:row_vector, :any_vector) || isnothing(rv_center) || rv_center === :anything && isempty(rv_dims) || !(rv_center isa Symbol)) &&
            (rv_center in (:row_vector, :any_vector) || any(r -> !(_deffun_julia_orientation(r, names) in (:number, (isempty(either_keywords) ? (:column,) : ())..., (lists_rows ? () : (:matrix,))...)),
                _deffun_julia_results!(Any[], marked_source)))
        held_def = nothing
        if holds
            held_body = static_body(_deffun_julia_mark_results(julia_source_body, true), (; static..., held=true))
            julia_body = Expr(:block, source,
                :($stan._julia_external($(Expr(:call, :($stan._julia_held), options..., itself, handed...)))))
            julia_call = signature(without_defaults(held_args), f)
            held_def = Expr(:(=), signature(given_args, of_function(:_julia_held)...), Expr(:block, source, held_body))
        end
        either_positions = Tuple(findall(takes_either, mapped_pos))
        taking(args) = Any[i in either_positions ? takes_row(a) : a for (i, a) in enumerate(args)]
        taken_def = isempty(either_positions) ? nothing : Expr(:(=), signature(taking(given_args), of_function(:_julia_taken)...),
            Expr(:block, source, static_body(_deffun_julia_mark_results(julia_source_body, true), (; static..., held=true);
                either=either_names(mapped))))
        # What the arguments are declared, for a call with rows (`_julia_row_places`).
        declared_type(a) = a isa Symbol ? Any : Meta.isexpr(a, :kw) ? declared_type(a.args[1]) :
            Meta.isexpr(a, :...) ? :($Vararg{$Any}) : a.args[end]
        marked_type(item) = begin
            type, center = declared_type(item[1]), item[3][1]
            row = Union{LinearAlgebra.AdjOrTransAbsVec{<:Real},_JuliaRowArgument{<:Real},_JuliaEntryArgument{<:Real}}
            item[3] == (:row_vector, 1) ? row : item[3] == (:any_vector, 1) ? :($Union{$type,$row}) :
                item[3] == (:anything, 1) ? :($Union{$type,$(LinearAlgebra.AdjOrTransAbsVec),$_JuliaRowArgument,$_JuliaEntryArgument}) :
                item[3] in ((:real, 1), (:int, 1)) ? :($Union{$type,$(center === :int ? _JuliaEntryArgument{<:Integer} : _JuliaEntryArgument{<:Real})}) : type
        end
        types, marked_types = map(declared_type ∘ first, mapped_pos), map(marked_type, mapped_pos)
        matrices = Tuple(i for (i, item) in enumerate(mapped_pos) if item[2] in ((:real_array, 2), (:int_array, 2), (:array, 2)))
        keyword_types = [(_julia_arg_name(a), declared_type(a)) for a in first.(mapped_kw) if !(a isa Symbol || Meta.isexpr(a, :kw) && a.args[1] isa Symbol) && !Meta.isexpr(a, :...)]
        places_of(n, needs) = Expr(:block, map(((:_julia_places, types), (:_julia_row_places, marked_types))) do (places, given)
            # Julia 1.14 keeps a call of it in the compiled caller unless its effects are declared.
            Expr(:macrocall, GlobalRef(Base, Symbol("@assume_effects")), source, QuoteNode(:total),
                Expr(:(=), Expr(:call, of_function(places)..., (Expr(:(::), t) for t in given[1:n])...),
                    Expr(:block, source, :($_JuliaDeclared{$Tuple{$(types[1:n]...)},$(QuoteNode(needs)),$matrices,
                        $NamedTuple{$(Tuple(first.(keyword_types))),$Tuple{$(last.(keyword_types)...)}},$(Tuple(i for i in either_positions if i <= n))}()))))
        end...)
        # A call that leaves out arguments with defaults is one with them, of whatever method
        # that is. The defaults are read once, in `_julia_held`.
        defaults = findall(a -> Meta.isexpr(a, :kw), held_args)
        # Where the body writes into `u` of `f(v, u = v)`, a `v` of fixed length gets a copy that both are.
        shared = Dict{Symbol,Any}()
        for (u, v) in reverse(_default_arrays(all_args, facts.scope))
            decides = _any_decides(Any[get(shared, u, false), _deffun_julia_written((u,), facts)])
            decides === false || (shared[v] = _any_decides(Any[get(shared, v, false), decides]))
        end
        shorter = map(defaults) do i
            # A function that is left out itself can't be asked.
            asked(d) = d === true || any(((by, _),) -> _deffun_julia_owner(by) in handed[i:end], d) ? true : d
            writable = Any[_deffun_julia_transform(:($n = $n), locals, def_mod, f, promote_args,
                (; static..., captured=Set{Symbol}(), handed=Dict{Symbol,Any}(n => asked(shared[n])))) for n in handed[1:i-1] if haskey(shared, n)]
            # A name is an argument's only in the defaults after it, as in Julia.
            values = Dict(j => gensym(handed[j]) for j in defaults if j >= i)
            filled = (Expr(:(=), values[j], Expr(:let, Expr(:block, (:($(handed[l]) = $(values[l])) for l in i:j-1)...),
                Expr(:block, default_value(held_args[j].args[2], j)))) for j in defaults if j >= i)
            slurped = isnothing(params) ? () : (Expr(:parameters, :(options...)),)
            defines(callee, args) = begin
                empty!(static_params)
                call = with_params(Expr(:call, :($stan.$callee), slurped..., Expr(:(::), :($typeof($f))), map(specialized, args)...))
                Expr(:(=), call, Expr(:block, source, writable..., filled..., Expr(:call, :($stan._julia_held_apply), slurped..., itself, (get(values, j, handed[j]) for j in 1:defaults[end])...)))
            end
            public(args) = begin
                empty!(static_params)
                call = with_params(Expr(:call, f, slurped..., map(specialized, args)...))
                Expr(:(=), call, Expr(:block, source, :($stan._julia_external($(Expr(:call, :($stan._julia_held), slurped..., itself, handed[1:i-1]...))))))
            end
            Expr(:block, places_of(i - 1, :held),
                Expr(:(=), Expr(:call, of_function(:_julia_size_twin)..., (Expr(:(::), t) for t in types[1:i-1])...), nothing),
                defines(:_julia_held, given_args[1:i-1]),
                reads_arguments ? public(given_args[1:i-1]) : nothing,
                any(<(i), either_positions) ? defines(:_julia_taken, taking(given_args[1:i-1])) : nothing)
        end
        # Once for each function: a package may not define a method twice.
        declares_row = any(item -> item[3] == (:row_vector, 1), mapped_pos) ?
            :($(Base.invokelatest)($stan._julia_declares_row, $f) || ($stan._julia_declares_row(::$typeof($f)) = true)) : nothing
        places_def = Expr(:block, :($(Base.invokelatest)($stan._julia_declares, $f) || ($stan._julia_declares(::$typeof($f)) = true)), declares_row, shorter...,
            places_of(length(types), holds ? :held : row_result ? :row : :plain))
        julia_def = Expr(:(=), julia_call, julia_body)
        empty!(static_params)
        twin_call = Expr(:call, :($stan._julia_size_twin), Expr(:(::), :($typeof($f))),
            map(specialized, given_args)...)
        # One that has none says so, or a call would find the twin of another method.
        twin_def = Expr(:(=), with_params(twin_call), isnothing(twin_body) ? nothing : static_body(twin_body))
        # A declared `row_vector` result is a row again in a calling body's own
        # scope (`_julia_result`), for the argument types this method takes.
        trait_args = first.(mapped_pos)
        trait_type(a) = a isa Symbol ? Any : Meta.isexpr(a, :(::)) ? a.args[end] : nothing
        row_trait = row_result &&
            all(a -> !isnothing(trait_type(a)), trait_args) ?
            :($stan._julia_result_kind(::$typeof($f), ::$Type{<:$Tuple{$(map(trait_type, trait_args)...)}}) =
                $stan._JuliaRowResult()) : nothing
        # What a caller's recorded source has to know about this one (`_julia_source_traits`).
        declared_result = _deffun_julia_declared_kind(rv)
        result_dims = _deffun_julia_declared_dims(rv)
        result_kind = isnothing(declared_result) ? _deffun_julia_joined_kind(_deffun_julia_results!(Any[], marked_source), names) :
            declared_result.args[1]
        # A result of a function it is given: the positions of those among the arguments.
        waits = _deffun_julia_pending(result_kind)
        of = Tuple(i for (i, a) in enumerate(first.(mapped_pos)) if _julia_arg_name(a) in waits && _julia_arg_name(a) in names.parameters)
        gives = filter(f -> !(f in names.parameters), waits)
        assumed_of = [get(assumed, something(_julia_arg_name(a), :_), (0, 0, ())) for a in first.(mapped_pos)]
        takes = Tuple(first.(assumed_of))
        with_numbers = Tuple((least, Tuple(names.positions[name] for name in given)) for (_, least, given) in assumed_of)
        assumptions = Tuple(k => v for (k, v) in _deffun_julia_assumptions!(Dict{Any,Any}(), recorded, names) if !isnothing(v))
        source_traits = !_deffun_julia_ambiguous(result_kind) && all(==(0), takes) ? nothing :
            :($stan._julia_source_traits(::$typeof($f), ::$Type{<:$Tuple{$(map(a -> something(trait_type(a), Any), trait_args)...)}}) =
                (; kind=$(QuoteNode(result_kind in (:array, :numbers, :unsure) ? result_kind : nothing)), dims=$result_dims,
                    takes=$takes, with_numbers=$with_numbers, of=$of, gives=() -> ($(gives...),)))
        # A destination method (`_julia_into`): the same body, with the fill
        # that binds its result filling `cache`. Positional arguments only.
        destination = positional_only ? _deffun_julia_destination_local(
            julia_source_body, arg_names, counts, union(static.captured, (n for (n, d) in static.handed if d === true)), locals) : nothing
        dest_def = nothing
        if !isnothing(destination)
            name, i = destination
            cache = gensym(:cache)
            st = julia_source_body.args[i]
            filled = Expr(:(=), st.args[1], Expr(:__deffun_julia_into__, cache, st.args[2]))
            dest_source = Expr(:block, julia_source_body.args[1:i-1]..., filled,
                julia_source_body.args[i+1:end]...)
            empty!(static_params)
            dest_call = with_params(Expr(:call, GlobalRef(MutatingFunctions, :apply!!),
                Expr(:(::), cache, AbstractArray), Expr(:(::), :($typeof($f))),
                map(specialized, first.(mapped_pos))...))
            dest_def = Expr(:(=), dest_call, Expr(:block,
                :($cache = $stan._julia_into_owned($cache, $(arg_names...))),
                static_body(_deffun_julia_mark_results(dest_source, true))))
        end
        source_registration = nothing
        types = map(first.(mapped_pos)) do arg
            Meta.isexpr(arg, :(::)) ? last(arg.args) : Any
        end
        if positional_only
            source_registration = :($stan._register_deffun_julia_source!(
                $f, Tuple{$(types...)}, $(QuoteNode(Tuple(arg_names))),
                $(QuoteNode(source_body)), $(QuoteNode(def_mod)), $(QuoteNode(assumptions))))
        end
        quote
            if $stan._defines_julia_method($f, $(QuoteNode(julia_key)), $(QuoteNode(slic_key)),
                    Tuple{$typeof($f),$(types...)}, $(QuoteNode(def_mod)))
                $stan._julia_slic_signature(::$typeof($f), ::$typeof($(_julia_signature_key(julia_key)))) = $(QuoteNode(slic_key))
                $held_def
                $taken_def
                $places_def
                $julia_def
                $dest_def
                $twin_def
                $row_trait
                $source_traits
                $source_registration
            end
        end
    end

    # Signature-dimension analysis shared by `@deffun` expansion and value-based
    # UDFs (`ValueUDF`, valuefamily.jl): which dims get an emitted preamble
    # binding, which get runtime shape checks, which trace-time size names stay
    # hidden, and the access→dim alias table for typed-assignment validation.
    # Both surfaces analyze names at definition time, then resolve native axes
    # against actual argument types when lifting a specialization. Keep them on
    # this single analysis so one body emits one Stan function on either surface.
    _udf_size_analysis(f, arg_names, arg_types, is_token, body, rv; actuals=nothing) = begin
        # Collect every signature-dimension binding as a candidate first.  A
        # named dimension only belongs in the emitted function preamble when
        # this UDF's body / return annotation references it, or when a later
        # occurrence needs it as the reference side of a runtime shape check.
        # Keeping the use analysis local to this definition avoids emitting an
        # `int n = dims(x)[1];` merely because `n` appeared in the signature.
        fun_size_candidates = OrderedDict()
        required_fun_sizes = Set{Symbol}()
        # Keep the semantic source of each signature-size name alongside the
        # emitted Stan binding. During anonymous UDF tracing, `n` and
        # `dims(x)[1]` are distinct syntax even though the function preamble
        # explicitly equates them; typed-assignment validation needs that
        # relationship to compare shapes accurately.
        #
        # The table is keyed by the ACCESS EXPRESSION and maps back to the
        # canonical dimension name, because the relation is many-to-one: for
        # `f(loc::vector[n], scale::vector[n])` BOTH `dims(loc)[1]` and
        # `dims(scale)[1]` ARE `n`. A `dim_name => access` map can only hold
        # one of them, which made a size inferred from a NON-FIRST argument
        # unequatable to the signature symbol — `draws::vector[n] = <RHS sized
        # off scale>` threw outright.
        #
        # Every entry is backed by the emitted Stan, so the compile-time
        # equality never outruns what Stan enforces: the FIRST occurrence of a
        # dim is its defining binding (`int n = dims(loc)[1];`, below), and each
        # SUBSEQUENT non-token occurrence is guarded by the runtime `reject`
        # pushed below. Token args are deliberately excluded from the subsequent
        # case (they skip that check — `tok && continue`), so nothing there is
        # aliased on an unchecked assumption.
        #
        # Keys are `Symbol(access)` so the frozen table can be a NamedTuple.
        fun_size_alias_names = OrderedDict{Symbol,Symbol}()
        # When a dim name appears in multiple args (e.g.
        # `f(x::vector[n], y::vector[n])`), the first occurrence binds it
        # via `int n = dims(x)[1];` and each subsequent occurrence becomes
        # a runtime shape check that aborts with a `reject` message
        # naming the offending arg / dim.
        fun_checks = String[]
        # Pass 1 — collect every signature-dimension occurrence in signature
        # order, keeping the Stan expression that reads its runtime size. A dim
        # that appears N times has ONE binding site (the first) and N-1 shape
        # checks. Collecting the full site list up front lets each `reject`
        # name WHERE the dim was inferred and enumerate EVERY argument that
        # must share it, each with its actual runtime size — a check exists
        # only when a dim has >= 2 sites, so the enumeration is always
        # meaningful (user request 2026-08-14).
        fun_size_sites = OrderedDict{Symbol,Vector{Any}}()
        # Whether the size is itself an `int` argument, as in `f(s::vector[n], n::int)`.
        # `s` is checked against its value, as in the Julia method.
        given(dim_name) = actuals !== nothing && let a = actuals[findfirst(==(dim_name), arg_names)]
            a isa StanExpr && center_type(a) <: types.int && stan_ndim(a) == 0
        end
        for (arg_index, (arg_name, arg_type, tok)) in enumerate(zip(arg_names, arg_types, is_token))
            for (i, dim_name) in enumerate(arg_type.args[2:end])
                _is_symbol(dim_name) || continue
                dim_name == :(_) && continue
                is_argument = dim_name in arg_names
                is_argument && (tok || !given(dim_name)) && continue
                access = if tok
                    _token_size_access(_stan_identifier(arg_name), length(arg_type.args) - 1, i)
                else
                    ct, nd = actuals === nothing ?
                        (gettype(arg_type.args[1]), length(arg_type.args) - 1) :
                        (center_type(actuals[arg_index]), stan_ndim(actuals[arg_index]))
                    _container_size_access(_stan_identifier(arg_name), ct, nd, i)
                end
                if is_argument
                    fun_size_alias_names[Symbol(access)] = dim_name
                    size = _stan_identifier(dim_name)
                    # `dims` of an array without entries ends there, and Stan has no other size to compare.
                    ct, nd = center_type(actuals[arg_index]), stan_ndim(actuals[arg_index])
                    holds = join((string(_container_size_access(_stan_identifier(arg_name), ct, nd, j), " > 0 && ") for j in 1:min(i - 1, _array_ndim(ct, nd))))
                    push!(fun_checks, string("if (", holds, access, " != ", size, ") reject(\"", f, ": dim mismatch — `", arg_name,
                        "` dim ", i, " (= \", ", access, ", \") does not match the argument `", dim_name, "` (= \", ", size, ", \").\");"))
                    continue
                end
                push!(get!(fun_size_sites, dim_name, Any[]), (arg_name, i, access, tok))
            end
        end
        # Pass 2 — the FIRST occurrence binds the dim (`int n = dims(x)[1];`);
        # each SUBSEQUENT non-token occurrence becomes a runtime shape check
        # that aborts with a `reject` naming the offending arg/dim, the
        # argument the dim was inferred from, and every site's actual size.
        # Token args are excluded from the check (usually internal dispatch
        # glue) but still listed among the sizes.
        for (dim_name, sites) in pairs(fun_size_sites)
            origin_arg, origin_i, origin_access, _ = first(sites)
            # Sound because of the `reject`s emitted below: the first
            # occurrence defines the binding and every later non-token
            # occurrence is guarded against it.
            fun_size_alias_names[Symbol(origin_access)] = dim_name
            fun_size_candidates[dim_name] = string("int ", _stan_identifier(dim_name), " = ", origin_access, ";")
            # A Stan `reject` argument list: literal text with each size access
            # spliced as its own expression (`… (= ", dims(x)[1], ") …`).
            sizes_clause = join(
                (string("`", an, "` dim ", ii, " (= \", ", acc, ", \")")
                 for (an, ii, acc, _t) in sites),
                ", ",
            )
            for (arg_name, i, access, tok) in Iterators.drop(sites, 1)
                tok && continue
                push!(required_fun_sizes, dim_name)
                fun_size_alias_names[Symbol(access)] = dim_name
                msg = string(
                    "\"", f, ": dim mismatch — `", arg_name, "` dim ", i,
                    " (= \", ", access, ", \") does not match `", dim_name,
                    "` (= \", ", _stan_identifier(dim_name), ", \"), inferred from `", origin_arg,
                    "` dim ", origin_i, ". `", dim_name, "` sizes: ",
                    sizes_clause, ".\"",
                )
                push!(fun_checks, string("if (", access, " != ", _stan_identifier(dim_name), ") reject(", msg, ");"))
            end
        end
        for dim_name in keys(fun_size_candidates)
            (dim_name in _syntax_names(body) || dim_name in _syntax_names(rv)) || continue
            push!(required_fun_sizes, dim_name)
        end
        fun_sizes = OrderedDict(
            dim_name => binding
            for (dim_name, binding) in pairs(fun_size_candidates)
            if dim_name in required_fun_sizes
        )
        hidden_size_names = union(
            Set(arg_names),
            setdiff(Set(keys(fun_size_candidates)), required_fun_sizes),
        )
        (; fun_sizes, fun_checks, hidden_size_names, fun_size_alias_names, fun_size_candidates)
    end

    deffun(x::Expr; docstring="", source=LineNumberNode(0, :none), is_lhs=false, is_lpxf=false, is_inline=false, is_juliacompat=false, is_stanonly=false, emit_julia=true, _shim_kwarg_specs=nothing, _omitted_specs=(), def_mod=nothing, peers=_deffun_julia_peers(x, def_mod, is_juliacompat)) = if x.head == :block
        seen_lpxf_bases = Set{Symbol}()
        for arg in x.args
            _is_expr(arg) || continue
            inner, _, arg_is_lpxf, _ = _peel_macros(arg)
            arg_is_lpxf || continue
            f = _lpxf_inline_fname(inner)
            base = _lpxf_base(f)
            base in seen_lpxf_bases && error(
                "@deffun: duplicate inline @lpxf annotation for base name `$base`. ",
                "At most one @lpxf-annotated method may register hooks per base function."
            )
            push!(seen_lpxf_bases, base)
        end
        Expr(:block, deffun.(x.args; docstring, source, is_lhs, is_lpxf, is_inline, is_juliacompat, is_stanonly, emit_julia, def_mod, peers)...)
    elseif x.head == :macrocall && (
            _is_lpxf_macrocall(x) || _is_lhs_macrocall(x) ||
            _is_at_inline_macrocall(x) || _is_juliacompat_macrocall(x) ||
            _is_stanonly_macrocall(x)
        )
        inner_source = _macrocall_source(x.args[2], source)
        new_is_lhs    = is_lhs    || _is_lhs_macrocall(x)
        new_is_lpxf   = is_lpxf   || _is_lpxf_macrocall(x)
        new_is_inline = is_inline || _is_at_inline_macrocall(x)
        new_is_juliacompat = is_juliacompat || _is_juliacompat_macrocall(x)
        new_is_stanonly = is_stanonly || _is_stanonly_macrocall(x)
        deffun(_deffun_marker_body(x); docstring, source=inner_source, is_lhs=new_is_lhs, is_lpxf=new_is_lpxf, is_inline=new_is_inline, is_juliacompat=new_is_juliacompat, is_stanonly=new_is_stanonly, emit_julia, _shim_kwarg_specs, _omitted_specs, def_mod, peers)
    elseif x.head == :macrocall
        _is_doc_macrocall(x) || error(
            "@deffun: unexpected macrocall head `$(x.args[1])` (expected `@doc` / `@inline` / `@juliacompat` / `@stanonly` / `@lpxf` / `@lhs`). ",
            "If a new doc-providing or annotation macro should be allowed, extend `_is_doc_macrocall` (syntax.jl) or add a marker next to `_is_lpxf_macrocall` (functions.jl)."
        )
        # @assert x.args[3] isa String
        deffun(x.args[4]; docstring=:($maybedoc($(x.args[3]))), source, is_lhs, is_lpxf, is_inline, is_juliacompat, is_stanonly, emit_julia, _shim_kwarg_specs, def_mod, peers)
    else
        # @assert x.head == :(=)
        fsig, body = ensure_xassign(x).args
        definition_lnn = ismissing(body) ? source : something(_last_source_lnn(body), source)
        fcall, rv = ensure_xtyped(fsig).args
        @assert Meta.isexpr(fcall, :call) "@deffun: function signature must be a `:call` expression like `f(args...)::T`, got `$fcall`."
        body = _joint_loops(body)
        # A default can have loops too. The name of a keyword is its first argument.
        fcall = Expr(:call, fcall.args[1], Any[_joint_loops(a) for a in fcall.args[2:end]]...)
        f, all_args... = fcall.args
        _check_declared_brackets(x)
        foreach(_check_argument_name(f), all_args)
        julia_surface = emit_julia && is_juliacompat && !is_stanonly ?
            _deffun_julia_expr(fcall, rv, body; source, def_mod, peers) : nothing
        isnothing(julia_surface) || (julia_surface = Expr(:block, julia_surface, _deffun_julia_noted_results(f, all_args, body, def_mod, peers)))
        # Stan code asks what a function writes into as well, whether or not it has a Julia method (forward.jl `_given_row`).
        # A function of another module, as in `Other.f(x) = …`, has no note.
        emit_julia && !ismissing(body) && _is_symbol(f) && (is_inline || endswith(string(f), "!")) &&
            (julia_surface = Expr(:block, julia_surface, _deffun_julia_noted_writes(f, all_args, body, def_mod, peers)))

        # Kwargs (`f(x; sigma=1.0, alpha=2.0) = body`) mirror Julia's own
        # lowering: emit a canonical body method in which each kwarg is a
        # parameter of its own, in declaration order, ahead of the function:
        # `kwcall{2}()(sigma, alpha, ::typeof(f), x)::T = body`. They are not
        # packed into one named tuple: a Stan tuple cannot hold a function, so
        # a function-valued kwarg beside another one lost its identity there
        # (snag `function-valued-3d11a3cb`), a kwarg's annotation was dropped,
        # and `stan_descriptor` could not evaluate the call. An `@inline` shim
        # delegates to that method; its inline_body carries the kwarg names +
        # defaults so call-site expansion fills them from call-site kwargs or
        # the registered defaults. A kwarg with no default (`f(x; sigma)`) is
        # *required*: its default slot carries the sentinel `missing` and
        # call-site expansion errors if it is omitted. The shim's positional
        # signature (no `:parameters` block) is what gets registered for
        # dispatch; kwargs don't participate in dispatch (Julia's rule).
        # Stan-side the canonical name auto-mangles to `kwcall2_f` (`kwcall_f`
        # for one kwarg) via `func_name` since the function arg is
        # `always_inline`.
        if !isempty(all_args) && Meta.isexpr(all_args[1], :parameters)
            _is_symbol(f) || error("@deffun: kwargs require a bare-Symbol fname, got `$f`.")
            ismissing(body) && error("@deffun: kwargs require a body.")
            params = all_args[1]
            positional = all_args[2:end]
            kwarg_specs = []
            for p in params.args
                if Meta.isexpr(p, :kw)
                    # Optional kwarg with a default: `sigma=1.0` / `sigma::real=1.0`.
                    nt = p.args[1]
                    kw_name = Meta.isexpr(nt, :(::)) ? nt.args[1] : nt
                    push!(kwarg_specs, (name=kw_name, default=p.args[2], formal=nt))
                elseif _is_symbol(p) || Meta.isexpr(p, :(::))
                    # Required kwarg with no default: `sigma` / `sigma::real`.
                    # The sentinel `missing` in the `default` slot marks it as
                    # required; call-site expansion (forward.jl) errors — the
                    # SLIC analogue of Julia's `UndefKeywordError` — if omitted.
                    # A real default is always an AST node (Symbol/Expr/literal),
                    # so the *value* `missing` can never collide with one.
                    kw_name = Meta.isexpr(p, :(::)) ? p.args[1] : p
                    push!(kwarg_specs, (name=kw_name, default=missing, formal=p))
                else
                    error(
                        "@deffun: unrecognised keyword argument `$p`. ",
                        "Write `f(x; sigma)` (required) or `f(x; sigma=1.0)` (with default)."
                    )
                end
            end

            # Positional defaults are Julia surface syntax only.  The
            # canonical method receives every positional argument;
            # defaults are represented by the inline shim/trampolines below.
            canonical_positional = [Meta.isexpr(p, :kw) ? p.args[1] : p for p in positional]
            positional_names = [_name_of(p) for p in canonical_positional]

            # Canonical body method. Its head is spliced as a bare Function
            # value at args[1] of the inner `:call` Expr; SLIC resolves it via
            # `forward!(::Function)`.
            keyword_method = kwcall{length(kwarg_specs)}()
            kwarg_formals = [Meta.isexpr(p, :kw) ? p.args[1] : p for p in params.args]
            canonical_body = Expr(:block, source, body.args...)
            canonical_call = Expr(:call, keyword_method, kwarg_formals...,
                Expr(:(::), Expr(:call, :typeof, f)),
                canonical_positional...)
            canonical_sig = _returning(canonical_call, rv)
            canonical_def = Expr(:(=), canonical_sig, canonical_body)

            # Inline shim: positional-only signature; kwargs live in the
            # inline_body metadata. The body passes their values on.
            shim_call = Expr(:call, f, positional...)
            shim_sig = _returning(shim_call, rv)
            shim_body = Expr(:block, source,
                Expr(:call, keyword_method, (s.name for s in kwarg_specs)...,
                    _ITSELF, positional_names...))
            shim_def = Expr(:(=), shim_sig, shim_body)
            inline_shim = Expr(:macrocall, Symbol("@inline"), source, shim_def)

            return Expr(:block,
                # `function f end` first so the canonical method's
                # `::typeof(f)` dispatch can reference it.
                Expr(:function, f),
                isnothing(julia_surface) ? nothing : julia_surface,
                deffun(canonical_def; docstring, source, is_lhs=false, is_lpxf=false, is_inline=false, is_juliacompat, is_stanonly, emit_julia=false, def_mod),
                deffun(inline_shim; docstring, source, is_lhs, is_lpxf, is_inline=true,
                    is_juliacompat, is_stanonly, emit_julia=false, _shim_kwarg_specs=kwarg_specs, def_mod),
            )
        end

        # Default positional args (`f(x, y=1.0)`): emit one `@inline`
        # trampoline per omitted-suffix arity that fills the default(s),
        # then fall through to register the full method below. This mirrors
        # Julia's "default args = sugar for multiple methods" semantics.
        default_idxs = findall(a -> Meta.isexpr(a, :kw), all_args)
        if !isempty(default_idxs)
            ismissing(body) && error("@deffun: default positional args require a body.")
            first_default = minimum(default_idxs)
            all(i -> Meta.isexpr(all_args[i], :kw), first_default:length(all_args)) ||
                error("@deffun: default positional args must be trailing — got `$fcall`.")
            _is_symbol(f) || error("@deffun: defaults require a bare-Symbol fname, got `$f`.")
            n = length(all_args)
            stripped = [Meta.isexpr(a, :kw) ? a.args[1] : a for a in all_args]
            arg_names_only = [_name_of(s) for s in stripped]
            # The shim of a function with keywords calls its `kwcall` method, which has all of
            # them, and so do the trampolines here.
            full_body = _shim_kwarg_specs === nothing ?
                Expr(:block, source, Expr(:call, _ITSELF, arg_names_only...)) : body
            defs = []
            # Trampolines: `f(x, ...)` for each k in [first_default-1, n-1].
            for k in (first_default - 1):(n - 1)
                tramp_args = stripped[1:k]
                omitted = [(name=arg_names_only[i], default=all_args[i].args[2], formal=stripped[i]) for i in (k+1):n]
                tramp_call = Expr(:call, f, tramp_args...)
                tramp_sig = _returning(tramp_call, rv)
                # `@deffun` expects bodies to be `begin ... end` blocks.
                tramp_def = Expr(:(=), tramp_sig, full_body)
                # `@inline` so the trampoline doesn't emit a Stan function;
                # the call to `f` with defaults filled goes straight through.
                push!(defs, (Expr(:macrocall, Symbol("@inline"), source, tramp_def), omitted))
            end
            # The full method, with defaults stripped to plain args.
            full_call = Expr(:call, f, stripped...)
            full_sig = _returning(full_call, rv)
            push!(defs, (Expr(:(=), full_sig, body), ()))
            return Expr(:block,
                Expr(:function, f),
                isnothing(julia_surface) ? nothing : julia_surface,
                [
                    deffun(d; docstring, source, is_lhs, is_lpxf, is_inline, is_juliacompat, is_stanonly, emit_julia=false,
                        _shim_kwarg_specs, _omitted_specs=omitted, def_mod) for (d, omitted) in defs
                ]...,
            )
        end

        args = all_args
        # Trailing `!` in the function name is a synonym for `@inline`.
        # The Julia mutation-convention name is preserved verbatim — the only
        # actionable thing for SLIC is "inline this UDF at every call site."
        f_via_bang = _is_symbol(f) && endswith(string(f), "!")
        f_via_bang && (is_inline = true)
        f_parts = _is_symbol(f) ? _companion_parts(f) : nothing
        f_is_lpxf_named = f_parts !== nothing && f_parts.kind === :density
        f_parts !== nothing && f_parts.kind in (:density, :cdf) && (rv = :real)
        if (is_lhs || is_lpxf) && !f_is_lpxf_named
            error(
                "@deffun: @lhs/@lpxf annotation requires a `_lpdf`/`_lpmf`-suffixed function name, got `$f`"
            )
        end
        if is_inline && (is_lhs || is_lpxf)
            error(
                "@deffun: @inline / `!` cannot be combined with @lhs / @lpxf — inlined UDFs do not register the lpxf/likelihood/rng triad."
            )
        end
        if is_inline && ismissing(body)
            error("@deffun @inline / `!`: inline UDFs require a body, not a signature stub.")
        end
        ftype = :(typeof($f))
        args, vararg = if hasvararg(args)
            args[1:end-1], args[end]
        else
            args, nothing
        end
        is_token = Bool[_is_type_token(arg) for arg in args]
        args = map(zip(args, is_token, eachindex(args))) do (arg, tok, i)
            if tok
                xtyped(Symbol("anontok__", i), _type_token_ref(arg))
            else
                ensure_xtyped(arg, Symbol("arg__", i))
            end
        end
        arg_names = map(arg->arg.args[1], args)
        sig_names = copy(arg_names)
        arg_types = map(arg->ensure_xref(arg.args[2]), args)
        # A sized container center type (`matrix`, `vector`, `row_vector`,
        # `cholesky_factor_corr`, `simplex`, …) carries an inherent rank
        # `r_ndim(ct) >= 1`, so a `@deffun` argument must spell at least that many
        # bracket dimensions (`vector[n]`, `matrix[m, n]`). A DIMENSIONLESS
        # container arg (`I_mat::matrix`) registers a `tracetype` (or `inline_body`)
        # method keyed on `ndim == 0` via `xsig_type`, which no real
        # matrix/vector argument (`ndim >= 1`) can ever match: the call falls
        # through to the generic `tracetype_by_head(_, ::CanonicalExpr)` fallback, resolves
        # to `::anything`, and only surfaces LATER as the opaque `tracetype not
        # defined for … = f(::matrix, ::vector)::anything!` assertion
        # (`forward.jl`), naming neither the argument nor the fix. Reject it HERE,
        # at signature parse, with an author-facing message that does. Skip a
        # type-token arg and the `@lhs` observation argument (arg 1): an
        # `@lhs`-annotated `_lpdf` intentionally leaves its bare observation
        # container unsized — its shape is driven from the sampled LHS and the arg
        # is dropped from the base tracetype dispatch (builtin
        # `lkj_corr_cholesky_lpdf(L::cholesky_factor_corr, …)`).
        for (i, (arg, arg_type, tok)) in enumerate(zip(args, arg_types, is_token))
            tok && continue
            (is_lhs && i == 1) && continue
            ct_sym = arg_type.args[1]
            (_is_symbol(ct_sym) && isdefined(types, ct_sym)) || continue
            ct = getproperty(types, ct_sym)
            (ct isa Type && hasmethod(r_ndim, Tuple{Type{ct}})) || continue
            rn = r_ndim(ct)
            nbrackets = length(arg_type.args) - 1
            if rn > nbrackets
                dims = rn == 1 ? "n" : rn == 2 ? "m, n" : join(("n$k" for k in 1:rn), ", ")
                error(
                    "@deffun ", f, ": argument `", arg.args[1], "::", ct_sym,
                    "` needs explicit dimensions — a `", ct_sym, "` is a sized ",
                    "container of rank ", rn, ", so spell it `", arg.args[1], "::",
                    ct_sym, "[", dims, "]`. A dimensionless `matrix`/`vector`/",
                    "`row_vector` (or other sized-container) argument cannot be ",
                    "dispatched: it resolves to `anything` and only surfaces later ",
                    "as the opaque `tracetype not defined for … ::anything!` ",
                    "assertion. Add the dims, e.g. `vector[n]`, `matrix[m, n]`, ",
                    "`cholesky_factor_corr[n]`.",
                )
            end
        end
        lhs_type = map(zip(arg_types, is_token)) do (at, tok)
            tok ? xsig_type_token(at) : xsig_type(at)
        end
        if !isnothing(vararg)
            push!(sig_names, vararg.args[1])
            # push!(arg_types, vararg.args[1])
            push!(lhs_type, :(Vararg{Any}))
        end

        _sizes = _udf_size_analysis(f, arg_names, arg_types, is_token, body, rv)
        fun_sizes = _sizes.fun_sizes
        hidden_size_names = _sizes.hidden_size_names
        fun_size_candidates = _sizes.fun_size_candidates
        # The trace-time deconstruction binds exactly the size names this
        # definition emits Stan bindings for; everything else destructures to
        # `_`. The `@lhs` base tracetype below needs a DIFFERENT hidden set (it
        # is a separate, Stan-less tracetype whose result reads the observation
        # argument's declared shape), so build the block from a parameterised
        # helper rather than baking one `hidden` in.
        # Argument and dimension names bind hygienically (`_hygienic_local!`);
        # `info` carries them under the author's names, and tracing resolves
        # the body's names through `info`, never through Julia scope.
        local_of = Dict{Symbol,Symbol}()
        hyg(name) = _hygienic_local!(local_of, name)
        make_deconstruct(hidden) = Expr(:block,
            xassign(xtuple(hyg.(arg_names)...,
                (isnothing(vararg) ? () : (Expr(:..., hyg(vararg.args[1])),))...), :(x.args)),
            [
                xassign(xtuple(hyg.(ensure_xlhs.(args_type.args[2:end]; hidden))...),
                    tok ? :($stan_size($(hyg(args_name)))) : xformal_size(args_type, hyg(args_name)))
                for (args_name, args_type, tok) in zip(arg_names, arg_types, is_token)
            ]...,
            :(info = $(_hygienic_namedtuple(local_of, sig_names, keys(fun_sizes))))
        )
        deconstruct = make_deconstruct(hidden_size_names)
        # Abstract formals can receive either orientation. Resolve their native
        # dims accesses from the specialization's actual types before anonymizing.
        actual_sizes = gensym(:actual_sizes)
        analyze_actual_sizes = :($actual_sizes = $_udf_size_analysis(
            $(QuoteNode(f)), $(QuoteNode(arg_names)), $(QuoteNode(arg_types)),
            $(QuoteNode(is_token)), $(QuoteNode(body)), $(QuoteNode(rv)); actuals=x.args))
        anon_deconstruct = Expr(
            :block,
            analyze_actual_sizes,
            deconstruct.args...,
            :(info = $merge($anon_formals(info, $(QuoteNode(body))), (; __size_alias_names__ = (; $actual_sizes.fun_size_alias_names...)))),
            _hygienic_rebind(local_of, :info, sig_names, keys(fun_sizes)),
            :(info = $OrderedDict{Symbol,Any}($pairs(info))),
            (rv === :int ? (:(info[:__integer_result__] = $(string(f))),) : ())...
        )

        stmts = []
        rv_expr = xsig_expr(ensure_xref(rv); local_of)
        stan_fundef = nothing
        # For inline UDFs we keep the original (un-`ensure_xreturn`'d) body
        # for substitution; the canonicalized + return-wrapped form is only
        # needed for the regular fundef path.
        original_body = body
        # Inline UDFs re-trace their body in the CALLER's scope, where the size
        # names (`n` in `x::vector[n]`) — which the non-inline path binds via the
        # emitted `int n = dims(x)[i];` preamble — are undefined. Prepend explicit
        # logical-dimension bindings so an inline body's `out::vector[n]` (fresh
        # result) resolves. Only for dims the body actually uses, once per dim
        # (first arg wins); non-token args only (token dims are dispatch glue).
        # The inline rename machinery turns each into a fresh local, so these
        # never leak into the caller's scope.
        inline_body_ast = original_body
        if !ismissing(original_body) && Meta.isexpr(original_body, :block)
            _size_binds = Any[]
            # A name of an argument that the call leaves out is no size.
            _seen_dims = Set{Symbol}(s.name for s in (_omitted_specs..., something(_shim_kwarg_specs, ())...))
            for (an, at, tok) in zip(arg_names, arg_types, is_token)
                tok && continue
                for (i, dn) in enumerate(at.args[2:end])
                    (_is_symbol(dn) && dn !== :(_) && !(dn in arg_names) && !(dn in _seen_dims)) || continue
                    dn in _syntax_names(original_body) || continue
                    push!(_seen_dims, dn)
                    push!(_size_binds, :($dn = $_inline_formal_dim($an, $i)))
                end
            end
            isempty(_size_binds) || (inline_body_ast = Expr(:block, _size_binds..., original_body.args...))
        end
        if !ismissing(body)
            @assert Meta.isexpr(body, :block) "@deffun: function body must be a `begin ... end` block, got `$body`."
            _reject_udf_forms!(body, f)
            # An inlined UDF (`@inline`, or a `!` name) runs in its caller's scope,
            # where writing into an argument writes the caller's variable, as meant.
            around = Set{Symbol}(n for n in (arg_names..., (d for at in arg_types for d in at.args[2:end])...) if n isa Symbol)
            body, inline_body_ast = _named_targets(body, around), _named_targets(inline_body_ast, around)
            body, inline_body_ast = _outer_targets(body, around), _outer_targets(inline_body_ast, around)
            body, stan_refusal = is_inline ? (body, nothing) : _copy_rebound_args(body, arg_names, f)
            # Only a function `f!` is meant to assign the caller's variable.
            endswith(string(f), "!") || (inline_body_ast = _copy_assigned_args(inline_body_ast,
                [arg_names; [s.name for s in (_omitted_specs..., something(_shim_kwarg_specs, ())...)]]; inlined=is_inline))
            in_use = union!(_syntax_names(inline_body_ast), _syntax_names(body), around)
            body = _own_loop_names(body, copy(around), in_use)
            body = _held_sources(body)
            inline_body_ast = _own_loop_names(inline_body_ast, copy(around), in_use)
            inline_body_ast = _held_sources(inline_body_ast)
            body, inline_body_ast = _owned_in_closures(body, arg_names, def_mod), _owned_in_closures(inline_body_ast, arg_names, def_mod)
            # `void` UDFs run for side effects only — don't wrap the trailing
            # expression in a `return`, and force the inferred return type.
            if rv != :void
                body = ensure_xreturn(body)
            end
            sig_rv = if rv == :anything || _is_computed_ret_type(rv)
                rv_expr = :($forward_return!($(canonical(body)), $(string(f)); info).type)
                :($rv_expr)
            else
                make_stan_type(rv)
            end
            stan_fundef = :($StanFunction3(
                $(_hygienic_doc(local_of, docstring, sig_names, keys(fun_sizes))),
                $sig_rv,
                $f,
                $(_hygienic_namedtuple(local_of, sig_names)), $vcat(
                    $collect($values($actual_sizes.fun_sizes)),
                    $actual_sizes.fun_checks,
                    $_unwritten_arguments($forward!($(canonical(body)); info), x, $(Tuple(sig_names)))
                ),
                $stan._deref_lnn($stan._current_lnn(info)),
            ))
            stan_refusal === nothing || (stan_fundef = stan_refusal isa Symbol ?
                :($_refuse_argument_write(x, $(QuoteNode(stan_refusal)))) : :($error($stan_refusal)))
        end

        # Every rule this definition registers is keyed on its head first (see
        # "Head-first dispatch tables" above): one method table entry per
        # overload, filed under `typeof(f)`.
        hexpr = :(::$ftype)
        xexpr = :(x::$CanonicalExpr{<:$ftype,<:Tuple{$(lhs_type...)}})
        if _is_symbol(f)
            push!(stmts, :(function $f end))
            isnothing(julia_surface) || push!(stmts, julia_surface)
            # Fail LOUDLY at load time if this StanBlocks-context builtin name was
            # not also added to the `@builtin_module` manifest (see
            # `_assert_builtin_registered`). No-op for user-side `@deffun`, whose
            # stub lands in the user's own module and resolves without a manifest.
            def_mod === nothing || push!(stmts, :($stan._assert_builtin_registered($(QuoteNode(f)), $def_mod)))
        end
        # Capture + inject the user function's defining module into
        # `info[:__mod__]` so nested `forward!`s inside the body (e.g.
        # `rv_expr = forward_return!(body; info)` when `rv == :anything`)
        # resolve names against the user's module rather than the
        # default `Main`. Without this, a user-side @deffun whose body
        # recurses into another user-side function (e.g.
        # `_lpmfs(...) = ... _lpmf(...)`) fails the inner symbol lookup
        # because the lookup falls back to `Main` and only checks
        # `StanBlocks.builtin` first. `fundef` already does this below;
        # tracetype needs it for the same reason.
        #
        # Prefer the defining module the `@deffun` macro threads in via
        # `def_mod` (= the macro's `__module__`). Deriving it instead from
        # `parentmodule(typeof(head(x)))` is wrong for a Base-extended
        # `@deffun Base.foo(...)=...`, where it yields `Base` (not the user
        # module), so the body's sibling lookup runs with `mod=Base` and the
        # user-module sibling isn't found. We fall back to that `parentmodule`
        # derivation only when `def_mod` isn't threaded (e.g. a direct
        # internal `deffun` call) — for a normal `@deffun f(...)=...` the two
        # agree, so the fallback never changes established behavior.
        capture_mod = isnothing(def_mod) ? :(__fundef_mod__ = $parentmodule(typeof($head(x)))) : :(__fundef_mod__ = $def_mod)
        inject_mod = :(info[$(QuoteNode(:__mod__))] = __fundef_mod__)
        # `tracetype`'s `info` is typically a NamedTuple (immutable), so
        # convert to OrderedDict before injecting `:__mod__`. (`fundef`
        # uses `anon_deconstruct` which already does the conversion.)
        promote_info = :(info = $OrderedDict{Symbol,Any}($pairs(info)))
        inject_context = :($_attach_trace_context!(info, context))
        if is_inline
            # Inline UDFs do not produce a Stan function (no `functions {}`
            # entry) and do not register `tracetype` — the call site fully
            # substitutes the body and re-traces it in the caller's scope, so
            # neither tracetype-based dispatch nor the fundef payload is ever
            # consulted. We do register `inline_body` keyed on the same arg
            # signature so the call-site lookup picks the right method.
            arg_names_tuple = Expr(:tuple, [QuoteNode(n) for n in arg_names]...)
            vararg_qn = isnothing(vararg) ? :(nothing) : QuoteNode(vararg.args[1])
            omitted, keywords = _inline_defaults((_omitted_specs, something(_shim_kwarg_specs, ())),
                arg_names, arg_types, is_token)
            default_meta = Expr(:tuple, (Expr(:tuple, QuoteNode(n), QuoteNode(d)) for (n, d) in omitted)...)
            kwarg_meta = if _shim_kwarg_specs === nothing
                :(())
            else
                # Pair each kwarg name (Symbol) with its default value Expr
                # — defaults are quoted as AST so they can be canonicalised
                # and forwarded at the call site. A *required* kwarg carries
                # the sentinel `missing` (not an AST) here; `expand_inline!`
                # errors if such a kwarg is omitted at the call site.
                Expr(:tuple, [
                    Expr(:tuple, QuoteNode(n), QuoteNode(d))
                    for (n, d) in keywords
                ]...)
            end
            push!(stmts, :($stan.inline_body_by_head($hexpr, $xexpr) = (
                arg_names = $arg_names_tuple,
                vararg_name = $vararg_qn,
                body = $(QuoteNode(inline_body_ast)),
                defaults = $default_meta,
                kwargs = $kwarg_meta,
                source = $source,
                itself = $head(x),
                mod = $(isnothing(def_mod) ? :($parentmodule(typeof($head(x)))) : def_mod),
            )))
        else
            push!(stmts, quote
                $stan.tracetype_by_head($hexpr, $xexpr) = $stan._tracetype(x, nothing)
                $stan._tracetype_by_head($hexpr, $xexpr, context) = $(Expr(:block, source, capture_mod, deconstruct, promote_info, inject_context, inject_mod, rv_expr))
            end)
            if !ismissing(body)
                push!(stmts, :($stan._descriptor_julia_by_head($hexpr, $xexpr) =
                    $(is_juliacompat && !is_stanonly)))
                push!(stmts, quote
                    $stan.fundef_by_head($hexpr, $xexpr) = $stan._fundef(x, nothing)
                    $stan._fundef_by_head($hexpr, $xexpr, context) = $stan._with_slic_diagnostic(
                        :slic_lowering_error,
                        "function",
                        context,
                        $(QuoteNode(definition_lnn)),
                    ) do
                        $(Expr(:block, source, capture_mod, anon_deconstruct, inject_context, inject_mod, stan_fundef))
                    end
                end)
                # Mark the NAME as UDF-backed. `fundef` alone cannot answer
                # "should this function have had a Stan definition?" — it falls
                # back to `nothing` both for a native Stan function (correct)
                # and for a UDF whose signature simply did not match (a bug).
                # Each marker is signature-specific; the name-level query below
                # asks whether ANY such method exists for this function singleton.
                marker = _backed_marker(:udf, f, hexpr, xexpr, stan)
            else
                # A body-less signature declares a function Stan ALREADY has —
                # StanBlocks owes it no definition. See `_check_lpxf_resolves`
                # for why a name needs both markers rather than one.
                marker = _backed_marker(:native, f, hexpr, xexpr, stan)
            end
            isnothing(marker) || push!(stmts, marker)
        end
        _is_symbol(f) || return Expr(:block, stmts...)
        if is_lhs
            isempty(arg_types) && error(
                "@deffun: @lhs requires an explicit observation argument so the base ",
                "tracetype can infer the sampled value's type. ",
                "`@lhs $f(args...)` has no signature info to drive the inference — ",
                "either drop the `@lhs` annotation or pin the obs type, e.g. ",
                "`@lhs $f(y::vector[n], ...)`."
            )
            base_f = _lpxf_base(f)
            base_ftype = :(typeof($base_f))
            base_hexpr = :(::$base_ftype)
            base_xexpr = :(_x::$CanonicalExpr{<:$base_ftype,<:Tuple{$(lhs_type[2:end]...)}})
            y_type = arg_types[1] == :(anything[]) ? :(real[]) : arg_types[1]
            y_expr = StanExpr(
                missing,
                StanType(getproperty(types, y_type.args[1]), ntuple(i->StanExpr(missing, StanType(types.int)), length(y_type.args)-1))
            )
            reconstruct = :(x = $CanonicalExpr($f, $y_expr, _x.args...))
            # This tracetype RETURNS the observation argument's declared shape,
            # so every signature dimension named in that shape must be bound —
            # independently of whether the UDF body reads it. The `_lpdf`
            # deconstruction hides a dimension the body never mentions, because
            # there the binding's only purpose is the emitted `int n =
            # dims(x)[i];` Stan local, which would be dead (§R5 addendum,
            # `9335898`). Sharing one hidden set made `@lhs f(x::vector[m, n])`
            # with an `n`-free body destructure `n` to `_` and then reference it
            # here — `UndefVarError: n` at trace time, before any Stan is
            # emitted (snag `deffun-hidden-si-facb90e5`). `base_f` has NO Stan
            # definition (`fundef` is `nothing` right below), so unhiding here
            # adds no dead local; the two blocks simply want different sets.
            base_deconstruct = make_deconstruct(setdiff(
                hidden_size_names,
                Set{Symbol}(
                    dim_name
                    for dim_name in keys(fun_size_candidates)
                    if dim_name in _syntax_names(y_type)
                ),
            ))
            push!(stmts, :(function $base_f end))
            push!(stmts, quote
                $stan.tracetype_by_head($base_hexpr, $base_xexpr) = $stan._tracetype(_x, nothing)
                $stan._tracetype_by_head($base_hexpr, $base_xexpr, context) = $(Expr(:block, source, reconstruct, base_deconstruct, xsig_expr(y_type; local_of)))
                $stan.fundef_by_head($base_hexpr, $base_xexpr) = nothing
            end)
        end
        if is_lpxf
            push!(stmts, lpxf_register(f; source))
        end
        Expr(:block, stmts...)
    end
    
end

fundef(x) = nothing
_fundef(x, _context) = fundef(x)
fundef(x::CanonicalExpr) = fundef_by_head(getfield(x, :head), x)
fundef_by_head(_, x::CanonicalExpr) = nothing
# A descriptor can inspect this capability without running an author function.
# Exact call signatures keep mixed Stan-only / Julia-compatible overloads apart.
_descriptor_julia_by_head(_, ::CanonicalExpr) = nothing
_fundef(x::CanonicalExpr, context) = begin
    seen = _noted_changes(context)
    try
        _fundef_by_head(getfield(x, :head), x, context)
    finally
        _forget_changes!(context, seen)
    end
end
_fundef_by_head(_, x::CanonicalExpr, context) = fundef(x)

# --- Provenance markers for `@deffun`-registered names ------------------------
#
# `fundef` answers "does THIS argument shape have a Stan definition?" — it
# cannot answer "SHOULD it have had one?", because it falls back to `nothing`
# both for a native Stan function (correct: Stan supplies it) and for a UDF
# whose signature simply failed to match (a bug: nothing supplies it). These two
# markers record, per NAME, which kinds of registration a name has:
#
#   `udf_backed`    — at least one bodyful `@deffun` overload, so StanBlocks
#                     emits a Stan definition for some shape.
#   `native_backed` — at least one body-less signature, i.e. a name Stan (or a
#                     `@defsig`-declared external) already provides.
#
# A name can be BOTH: `lkj_corr_cholesky_lpdf` declares the native
# `(cholesky_factor_corr, real)` signature body-less AND adds a bodyful
# array-of-factors helper. Only `udf_backed && !native_backed` — a name Stan has
# never heard of — lets `_check_lpxf_resolves` conclude an unmatched shape is
# unresolvable rather than merely unmodelled by SLIC's signature table.
# Provenance is recorded as one ordinary method PER REGISTERED SIGNATURE. That
# makes every marker as unique as the `tracetype` / `fundef` method emitted beside
# it: overloads of one name coexist without a mutable name-level dedup registry,
# and package extensions can add markers through normal method registration.
#
# `_has_backing` asks the method table whether ANY signature for the exact
# function singleton has the requested provenance. This query runs only on the
# unresolved-density diagnostic path. The marker takes the head FIRST, like the
# rules it sits beside (see "Head-first dispatch tables"), so the query reads only
# that function's markers. The exact head parameter is important:
# `CanonicalExpr{<:typeof(h)}` is a broad UnionAll in a `methods` query, while
# `CanonicalExpr{typeof(h)}` excludes unrelated function singleton types.
function _backing_provenance end
_has_backing(kind, h::Function) = !isempty(methods(
    _backing_provenance,
    Tuple{typeof(h),Val{kind},CanonicalExpr{typeof(h)}},
))
_has_backing(_, _) = false
udf_backed(h) = _has_backing(:udf, h)
native_backed(h) = _has_backing(:native, h)

_backed_marker(kind, f, hexpr, xexpr, stan) = begin
    _is_symbol(f) || return nothing
    marker = Expr(:., stan, QuoteNode(:_backing_provenance))
    kind_type = Expr(:curly, Val, QuoteNode(kind))
    Expr(:(=), Expr(:call, marker, hexpr, Expr(:(::), kind_type), xexpr), nothing)
end
Base.@nospecializeinfer sig_expr(@nospecialize(x)) = x
Base.@nospecializeinfer sig_expr(@nospecialize(x::Union{Tuple,NamedTuple})) = _anymap(sig_expr, x)
sig_expr(x::Vector) = map(sig_expr, x)
Base.@nospecializeinfer sig_expr(@nospecialize(x::CanonicalExpr)) = remake(x, sig_expr(x.args)...)
Base.@nospecializeinfer sig_expr(@nospecialize(x::StanExpr)) = StanExpr(:_, sig_expr(type(x)))
sig_expr_size(x::StanExpr) = StanExpr(:_, StanType(types.int, ()))
# A constrained type stays in the key, although Stan's signature has none: the call can mean
# another method than one with a plain vector (`_record_names!`).
Base.@nospecializeinfer sig_expr(@nospecialize(x::StanType)) = StanType(center_type(x), map(sig_expr_size, stan_size(x)))
_square_matrix_sig_size(::Tuple{}) = ()
_square_matrix_sig_size(size::Tuple) = (size..., last(size))
# One size per index axis: the declared sizes, except that a constrained square
# matrix's trailing size fills both of its matrix axes. Colon desugaring and a `matrix[..., m, n]` formal read sizes here.
index_shape(x) = stan_size(x)
index_shape(x::StanExpr2{<:types.square_matrix}) = _square_matrix_sig_size(stan_size(x))

# Stan's dims reports both Eigen axes: a row vector is (1, n). Our type
# stores only n, preceded by any Stan array dimensions. Map that final
# logical axis to the column axis wherever we read a runtime extent.
stan_dim_index(ct, ndims, i) = i
stan_dim_index(::Type{<:types.row_vector}, ndims, i) = i == ndims ? i + 1 : i

# Inline bodies bind dimension names after argument substitution, when abstract
# formals have concrete shapes. This tracing-only operation emits no Stan call.
function _inline_formal_dim end
expand_inline_or_trace(x::CanonicalExpr{typeof(_inline_formal_dim)}; info) =
    index_shape(x.args[1])[expr(x.args[2])]
sig_expr(x::StanType{<:types.tup}) = StanType(center_type(x), map(sig_expr_size, stan_size(x)); arg_types=sig_expr(info(x).arg_types))
sig_expr(x::StanType{<:types.func}) = StanType(center_type(x), map(sig_expr_size, stan_size(x)); value=sig_expr(info(x).value))
# A closure arg's function-dedup key MUST preserve its per-site `id`.
# `func_name(::StanExpr2{<:types.closure})` mangles the emitted Stan function
# name on that id (`f_closure_<id>`), so two DISTINCT closure literals with
# identical bodies — distinct ids → distinct names `f_closure_1`/`f_closure_2`
# — must collect as TWO definitions. The generic `sig_expr(::StanExpr)` wipes
# `expr` to `:_` and the generic `sig_expr(::StanType)` drops `info.value`,
# losing the id: both keys collapsed to one, so only `f_closure_1` was defined
# while the second call site still emitted `f_closure_2(...)` → stanc rejects
# with "undeclared identifier". Keying on the id realigns dedup with naming.
# An argument of a collected call has its id already.
sig_expr(x::StanExpr2{<:types.closure}) =
    haskey(type(x).info, :value) ? StanExpr(type(x).info.value.id, sig_expr(type(x))) : x
# A usertype argument adds its tag to the call's Stan name (`sum_RaggedVector(…)`),
# a function only StanBlocks can define. With no definition behind it (a native
# Stan function, or a signature-only stub reached through an untyped formal such as
# `Base.sum(x)::real`), `transpiles()` accepted the program and stanc rejected the
# undeclared name (snag selecting-severa-027a8191). Refuse it here, naming the value
# and the two spellings that exist. Calls with their own rendering (`rv.1`) carry
# no such name.
_reject_undefined_usertype_call(@nospecialize(x::CanonicalExpr)) = begin
    i = findfirst(a -> a isa StanExpr2{<:types.usertype} && !always_inline(a), x.args)
    # A block isn't a call. It can declare a variable of such a type.
    (isnothing(i) || x isa BlockExpr) && return
    which(Base.show, Tuple{IO,typeof(x)}) === which(Base.show, Tuple{IO,CanonicalExpr}) || return
    T = center_type(x.args[i]).name.name
    error(
        "`", short_expr(x), "` passes a whole `", T, "` to a function with no Stan ",
        "definition for it: the program would call `", func_name(head(x), x.args), "`, ",
        "which stanc rejects as an undeclared identifier. A ", T, " is a vector of ",
        "groups (`x[g]` is group g, `length(x)` the number of groups). Apply the ",
        "function to one group (`f(x[g])`) or to the entries of every group laid end ",
        "to end (`f(x.mem)`)."
    )
end
# The function registry is only a dictionary of emitted definitions; it does
# not own tracing state. Thread the model's context through this walk so a
# closure first encountered in a UDF cannot reuse a model-level closure's id.
Base.@nospecializeinfer fetch_functions!(@nospecialize(x::CanonicalExpr); info, context=nothing) = begin
    sx = sig_expr(x)
    _haskey_erased(info, sx) && return
    def = _fundef(x, context)
    isnothing(def) && _reject_undefined_usertype_call(x)
    _setindex_erased!(info, def, sx)
    isnothing(def) && return
    fetch_subfunctions!(def.body; info, context)
end
# A sampling statement is emitted VERBATIM as Stan (`lhs ~ dist(args…)`, show.jl),
# while the `dist_lpdf` UDF standing behind it is pulled into the functions block
# by `fetch_functions!` below. Those two halves can silently disagree: `lpxf_expr`
# maps `dist` → `dist_lpdf` for EVERY registered distribution, but when no
# `@deffun` signature matches the ARGUMENT SHAPES, `tracetype` degrades to
# `anything` and the generic `fundef(x) = nothing` fallback yields no definition —
# so the `~` reaches Stan with nothing behind it and only stanc objects, in a
# message ("no dist_lpdf function exists for distribution dist") that names
# neither SLIC nor the shape mismatch that actually caused it.
#
# NATIVE Stan distributions must NOT be caught by this check, and `anything`
# alone does not separate them: SLIC does not tabulate every native signature
# either, so a perfectly valid `L::cholesky_factor_corr[k] ~ lkj_corr_cholesky(2.)`
# also traces to `anything` with no `fundef` — and is correct, because stanc
# resolves it natively. The `udf_backed`/`native_backed` marker pair is what does
# separate them: both are registered per NAME at `@deffun` expansion, so together
# they answer "is this a name Stan has never heard of?" independently of shapes.
# Note `lkj_corr_cholesky_lpdf` is BOTH — hence the check needs the pair, not just
# `udf_backed`.
#
# TOP-LEVEL sampling already failed on this, one pass later, via the auto-GQ
# `_lpdfs` assertion in show.jl — but a ragged plate-sliced obs skips auto-GQ
# entirely (the ragged carve-out: no `<base>_gen` twin), so nothing raised at all
# and the break surfaced only from stanc, far from its cause. Fail here instead,
# naming the signature that did not resolve.
_check_lpxf_resolves(lpxf) = begin
    center_type(lpxf) === types.anything || return
    x = expr(lpxf)
    fundef(x) === nothing || return
    h = head(x)
    (udf_backed(h) && !native_backed(h)) || return
    error(
        "slic: unresolved sampling distribution — no registered signature matches `",
        short_expr(x), "`.\n",
        "The distribution IS registered, but every `@deffun` overload declares a ",
        "different argument shape, so the `~` would be emitted with no function ",
        "definition behind it and stanc would reject it as an unknown distribution.\n",
        "Fix: match a registered signature — e.g. make every distribution argument a ",
        "`vector[n]` of the same length instead of mixing `vector` and scalar args — ",
        "or add a `@deffun` overload for this shape."
    )
end
fetch_functions!(x::SamplingExpr; info, context=nothing) = begin
    lhs, rhs = x.args
    lpmf = _dual_lpmf_call(lhs, rhs)
    lpxf = isnothing(lpmf) ? lpxf_expr(lhs, rhs) : lpmf
    _check_lpxf_resolves(lpxf)
    fetch_functions!(expr(lpxf); info, context)
    # A prior that no likelihood reaches but that cannot be re-drawn stays a
    # sampled parameter (`_gq_redrawable`, passes.jl): it has no draw, so none
    # is fetched. Fetching it traced a `restricted` prior's truncated draw, which
    # demanded a CDF companion that its plain kernel never needs (snag
    # `restricted-over-6703b50a`).
    kept = qual(lhs) == :parameter && !_gq_redrawable(lhs, rhs)
    if qual(lhs) == :data || (lqual(lhs) == :undefined && !kept)
        fetch_functions!(expr(likelihood_expr(lhs, rhs)); info, context)
        # Mirror the gq push: wrap `lhs` into a tokenof token so the per-shape
        # `*_rng` @deffun overloads dispatch. Without this, `rng_expr` misses
        # entirely — it no longer accepts plain StanExprs as the first arg.
        # A parameter re-draw goes through `redraw_rng_expr` (bounds honoured),
        # exactly as the gq push does, so the truncation helpers it emits are
        # fetched too.
        token = _shape_token(lhs)
        draw = qual(lhs) == :data ? rng_expr(token, rhs) : redraw_rng_expr(token, rhs)
        fetch_functions!(expr(draw); info, context)
    end
end
fetch_subfunctions!(x; info, context=nothing) = nothing
# A side-effect walk over heterogeneous containers: one compiled loop, not a
# `map` per container type (snag `stanblocks-trans-f759fe4f`).
Base.@nospecializeinfer fetch_subfunctions!(@nospecialize(xs::Union{Tuple,NamedTuple,Vector}); info, context=nothing) =
    (for x in xs; fetch_subfunctions!(x; info, context); end; nothing)
Base.@nospecializeinfer fetch_subfunctions!(@nospecialize(x::StanExpr); info, context=nothing) = fetch_subfunctions!((expr(x), type(x)); info, context)
Base.@nospecializeinfer fetch_subfunctions!(@nospecialize(x::StanType); info, context=nothing) = fetch_subfunctions!((stan_size(x), x.info); info, context)
Base.@nospecializeinfer fetch_subfunctions!(@nospecialize(x::CanonicalExpr); info, context=nothing) = begin
    fetch_functions!(x; info, context)
    fetch_subfunctions!((x.args, x.kwargs); info, context)
end
# `tok` namespaces a call's anonymized-arg placeholders (`_arg<tok>_<i>`) per
# `stan_expr`/`anon_canonical` invocation. Without it, every nesting level
# reused `_arg1`, `_arg2`, …; a UDF whose inferred return type carries a
# symbolic size expression referencing its own params (anonymized to `_argN`)
# would have those `_argN` re-substituted by an INNER call's `deanon_size`
# (whose args are different), aliasing a param to the wrong value. That
# corrupted symbolic sizes threaded through HOFs (e.g. `getindex_slice`'s
# `vector[max(0, ends-start+1)]`), surfacing later as
# `tracetype not defined for (anything - anything)`. The per-call `tok` keeps
# each level's placeholders distinct so `deanon_size` only ever substitutes
# the placeholders it actually introduced. The explicit TraceContext supplies
# the counter; the names never reach Stan output because they are always
# deanonymized away.
#
# These walkers run once per traced call, over argument tuples whose concrete
# types differ per call shape. They build results in `Any` vectors and do not
# specialize on the walked value, so each compiles once instead of once per
# shape. The `ntuple` closures they replace were also unrolled and constant-
# propagated per argument position, recursively through nested `arg_types`
# (snag `stanblocks-trans-f759fe4f`: ~20 s of one model's inference).
Base.@nospecializeinfer anon_size_arg_types(@nospecialize(at), i, tok, fields) = at
Base.@nospecializeinfer _anon_size_arg_types(@nospecialize(at), i, tok, fields) =
    Any[anon_size_type(at[field], i, tok, (fields..., field)) for field in 1:length(at)]
Base.@nospecializeinfer anon_size_arg_types(@nospecialize(at::Tuple), i, tok, fields) = Tuple(_anon_size_arg_types(at, i, tok, fields))
Base.@nospecializeinfer anon_size_arg_types(@nospecialize(at::NamedTuple), i, tok, fields) =
    NamedTuple{keys(at)}(Tuple(_anon_size_arg_types(at, i, tok, fields)))
Base.@nospecializeinfer anon_size_type(@nospecialize(T::StanType), i, tok, fields=()) = begin
    sizes = Any[
        StanExpr(CallSizeRef(tok, i, fields, dimension), type(s))
        for (dimension, s) in enumerate(stan_size(T))
    ]
    at = get(info(T), :arg_types, nothing)
    nat = anon_size_arg_types(at, i, tok, fields)
    remake(T, sizes...; (at === nothing ? (;) : (; arg_types=nat))...)
end
anon_arg(x::StanExpr, i::Int, tok) =
    StanExpr(Symbol(:_arg, tok, :_, i), anon_size_type(type(x), i, tok))
Base.@nospecializeinfer anon_arg(@nospecialize(x), i::Int, tok) = x
Base.@nospecializeinfer anon_canonical(@nospecialize(x::CanonicalExpr), tok) =
    remake(x, Any[anon_arg(x.args[i], i, tok) for i in 1:length(x.args)]...)
anon_canonical(x::CanonicalExpr{Colon}, tok) = x   # needs real args for range size
anon_canonical(x::BlockExpr, tok) = x               # args is Vector, not Tuple
anon_canonical(x::CanonicalExprV{:nt}, tok) = x     # preserve named tuple structure
# The arguments of a definition as its body sees them, with the captures of the
# closures among them as parameters (`_capture_parameters`, closures.jl).
anon_formals(args::NamedTuple, body) = anon_info(_capture_parameters(args, body))
anon_info(x::NamedTuple) = (;[
    key=>anon_expr(key, value)
    for (key, value) in pairs(x)
]...)
anon_expr(key, x) = error("anon_expr not defined for key `$key` with value of type `$(typeof(x))` — add a specialization if this type needs an anon representation.")
# Elements are numbered by their running count of non-inlined entries.
Base.@nospecializeinfer anon_expr(key, @nospecialize(x::Tuple)) = begin
    out = Any[]
    idx = 0
    for xi in x
        idx += !always_inline(xi)
        push!(out, anon_expr(Symbol(key, idx), xi))
    end
    (out...,)
end
# The Stan text that reads size `i` of a function argument: a container's own
# dimension, or a sized token's tuple field. Stan has no 1-element tuple type, so a
# 1-dim token is passed as a plain `int`. `@deffun` binds its signature sizes to
# the same text, which is how a size inferred here is recognised as that binding.
# The dimensions of an array type that are those of the array itself, not of its vectors or matrices.
_array_ndim(ct, nd) = nd - (ct <: types.matrix ? 2 : ct <: Union{types.vector,types.row_vector} ? 1 : 0)
_container_size_access(name, ct, nd, i) = string("dims(", name, ")[", stan_dim_index(ct, nd, i), "]")
_token_size_access(name, nd, i) = nd == 1 ? string(name) : string(name, ".", i)
anon_expr(key, x::StanExpr) = StanExpr(key, StanType(center_type(x), ([
    StanExpr(_container_size_access(_stan_reference(key), center_type(x), stan_ndim(x), i), StanType(types.int))
    for i in eachindex(stan_size(x))
]...,)))
anon_expr(key, x::StanExpr2{<:types.func}) = StanExpr(type(x).info.value, type(x))
# Closures have no Stan-side existence (always_inline), but the record must reach
# the receiver UDF body so `inline_body` dispatch can pull it off the type and
# substitute. The formal's name is not used: the closure is the value.
anon_expr(key, x::StanExpr2{<:types.closure}) = _closure_stan_expr(type(x).info.value)
# Sized type tokens expose their dims as tuple fields of the Stan arg (e.g.
# `name.1`, `name.2`) so the function body can reference them by the original
# Julia name via `int n = name.1;` preamble (see @deffun `fun_sizes`).
anon_expr(key, x::StanExpr2{<:types.tokenof,S}) where {S} = StanExpr(
    key,
    StanType(center_type(x), ([
        StanExpr(_token_size_access(_stan_reference(key), S, i), StanType(types.int))
        for i in 1:S
    ]...,); value=type(x).info.value),
)
anon_expr(key, x::StanExpr2{<:types.tup}) = begin
    StanExpr(key, StanType(center_type(x); arg_types=([
        anon_expr(_tuple_component_access(key, type(x), i), StanExpr(:_, arg_type)).type
        for (i, arg_type) in enumerate(x.type.info.arg_types)
    ]...,)))
end
anon_expr(key, x::StanExpr2{<:types.ntup}) = begin
    # arg_types = x.type.info.arg_types
    StanExpr(key, StanType(center_type(x); arg_types=(;[
        name=>anon_expr(_tuple_component_access(key, type(x), i), StanExpr(:_, arg_type)).type
        for (i, (name, arg_type)) in enumerate(pairs(x.type.info.arg_types))
    ]...,)))
end
func_name(x::Symbol) = x
func_name(x::QuoteNode) = func_name(x.value)
func_name(x::Expr) = if x.head == :.
    func_name(x.args[end])
else
    error("func_name(::Expr) only handles `:.` heads (module-qualified refs), got head `$(x.head)` in `$x`.")
end
# Julia permits a leading underscore in a function binding; Stan does not.
# Escape the receiver before suffix/specialisation mangling so definitions,
# calls, descriptors, and dependency signatures all share the same legal name.
_stan_callable_name(name::AbstractString) = startswith(name, "_") ? "u" * name : name
Base.@nospecializeinfer func_name(@nospecialize(f), @nospecialize(args)) = begin
    # Stan gives probability and RNG suffixes semantic meaning, so a UDF's
    # suffix must remain the final component after HOF-specialisation fragments.
    # Inspect the receiver alone: scanning the combined receiver + arguments
    # mistakes a function-valued argument such as `normal_lpdf` for the outer
    # function's suffix and makes call-site and definition names disagree.
    receiver = _stan_callable_name(join(vcat(func_name(f)), "_"))
    _specialized_func_name(receiver, func_name(args))
end
_specialized_func_name(receiver, fragments) = begin
    fragments = _escape_density_fragment(fragments)
    suffix_idxs = findfirst(_STAN_SUFFIX, receiver)
    if isnothing(suffix_idxs)
        join(vcat(receiver, fragments), "_")
    else
        suffix = receiver[suffix_idxs]
        base = receiver[1:suffix_idxs[1]-1]
        join(vcat(base, fragments), "_") * suffix
    end
end
# A `~` statement names a density by its family (`simplex_prior`) plus the
# specialisation fragments, so a last fragment that is a function argument named
# with a density suffix (`uniform_simplex_lpdf`) sampled as
# `simplex_prior_…_uniform_simplex_lpdf(…)`, which still ends in `_lpdf`, and
# stanc rejects it (todo 06lvabf). That fragment gets `_arg`, the same for the
# family and its density (`…_uniform_simplex_lpdf_arg_lpdf`), which keeps the
# `~` and the definition in lockstep. Other fragments keep their names.
const _STAN_SUFFIX = r"_(rng|lu?p[md]fs?|lccdf|lcdf)$"
const _DENSITY_SUFFIX = r"_lu?p[md]f$"
_escape_density_fragment(fragments) = begin
    isempty(fragments) && return fragments
    last = fragments[end]
    last isa AbstractString && occursin(_DENSITY_SUFFIX, last) || return fragments
    vcat(fragments[1:end-1], last * "_arg")
end
func_name(args::NamedTuple) = func_name(values(args))
Base.@nospecializeinfer func_name(@nospecialize(args::Tuple)) = begin
    out = []
    for arg in args
        out = vcat(out, func_name(arg))
    end
    out
end
func_name(x) = []
func_name(x::StanExpr) = always_inline(x) ? [func_name(type(x).info.value)] : []
# Closures: each `(x) -> body` site gets a fresh monotonic id at construction
# time (see `_make_closure` in slic.jl). The id alone is enough — two
# textually-distinct lambdas at the same site already have distinct ids,
# so HOF receivers (`simple_reduce_sum_helper`, etc.) get distinct mangled
# Stan names per closure they are specialised against.
func_name(x::StanExpr2{<:types.closure}) = ["closure", string(type(x).info.value.id)]
# Usertype StanExprs contribute their nominal tag to the mangled receiver
# name (e.g. `getindex_RaggedVector`), so a `Base.getindex(rv::RaggedVector,
# i::int)` UDF gets a distinct Stan helper name from the generic
# tup-getindex tracetype rule. The argument *itself* is still emitted as
# a regular Stan-side function arg (it's not `always_inline`).
func_name(x::StanExpr2{<:types.usertype}) = [string(center_type(x).name.name)]
# Type tokens always contribute their center type to the mangled Stan name,
# including sized tokens that are rendered at the call site.
func_name(x::StanExpr2{<:types.tokenof}) = [func_name(type(x).info.value)]
func_name(::Type{T}) where {T<:types.anything} = string(T.name.name)
func_name(x::Function) = string(x)
func_name(::kwcall{N}) where {N} = N == 1 ? "kwcall" : string("kwcall", N)

# A Julia module is part of a callable's identity, whereas Stan has one flat
# function namespace. Allocate names once per emission from the collected
# call signatures, in first-use order. A family and its companions share a
# module/stem key, including a sampling head that has no emitted definition.
# No global registry, module-name guessing, object-id suffix or AST mutation.
_callable_stem(name) = replace(name, _STAN_SUFFIX => "")
_callable_key(f::Function) = (parentmodule(f), _callable_stem(_stan_callable_name(string(func_name(f)))))
_keeps_stan_name(_) = false
_keeps_stan_name(f::Function) = native_backed(f) || _spells_stan_library(f)
_collect_name_callables!(acc, x) = nothing
_collect_name_callables!(acc, f::Function) = (push!(acc, f); nothing)
_collect_name_callables!(acc, xs::Union{Tuple,NamedTuple}) =
    foreach(x -> _collect_name_callables!(acc, x), xs)
_collect_name_callables!(acc, x::StanExpr) =
    always_inline(x) && hasvalue(x) ? _collect_name_callables!(acc, getvalue(x)) : nothing

# Two records that differ only in what Stan does not see (a one-component record
# and its component, or two sets of field names) reach Stan as one type, so
# methods of one function that differ only there would share a Stan signature.
# `_record_shape` is what Stan drops: each record argument's position, kind,
# field names and component shapes. `()` without a record. Positions count from
# the end, so a density and its family's draw, which has no left-hand side, agree.
_record_shape(args) = _shape(_type_record_shape, args)
_shape(of, args) = begin
    shape = Any[]
    position = Ref(0)
    foreach(a -> _shape!(of, shape, position, a), args)
    Tuple(position[] - i => s for (i, s) in shape)
end
# Stan's signatures drop the constrained types as well: a `simplex` is a `vector` there. So this
# is all that tells apart two calls with one Stan signature: their records and constrained types.
_arguments_shape(args) = (_record_shape(args), _shape(_type_constraint, args))
# A generated function that is not passed the records themselves carries the shape instead
# (`ReduceSumReconstruct`, builtin.jl).
_call_shape(f, args) = _arguments_shape(args)
_type_constraint(T) = nothing
_type_constraint(T::StanType) = (ct = center_type(T); sigtype(ct) === ct ? nothing : nameof(ct))
_type_constraint(T::StanType{<:types.tup}) = begin
    parts = Tuple(_type_constraint(t) for t in values(T.info.arg_types))
    all(isnothing, parts) ? nothing : parts
end
_shape!(of, shape, position, xs::Union{Tuple,NamedTuple}) =
    foreach(x -> _shape!(of, shape, position, x), xs)
_shape!(of, shape, position, x) = (position[] += 1; nothing)
_shape!(of, shape, position, x::StanExpr) = begin
    position[] += 1
    s = of(type(x))
    s === nothing || push!(shape, position[] => s)
    nothing
end
_type_record_shape(T) = nothing
_type_record_shape(T::StanType{<:types.tup}) = begin
    fields = T.info.arg_types
    (nameof(center_type(T)), fields isa NamedTuple ? keys(fields) : length(fields),
     Tuple(_type_record_shape(t) for t in values(fields)))
end
# The functions that share one Stan stem: a function, a family and its companions.
_name_family(f) = nothing
_name_family(f::Function) = _callable_key(f)
_name_family(x::StanExpr) = _name_family(_callee(x))
_name_family(x::StanExpr2{<:types.closure}) = (types.closure, join(func_name(x), "_"))
# The function a solver or `reduce_sum` holds as a token.
_callee(x::StanExpr) = always_inline(x) && hasvalue(x) ? getvalue(x) : nothing
# The Stan signature a definition prints: its name and its argument types. Each
# printed argument is its type, a space and its name.
_stan_signature(def, names) = (_named_func_name(def.parent, def.args, names),
    [String(first(rsplit(string(a), ' '; limit=2))) for a in func_args(def.args).iterator])

# The Stan names of one emission: `modules` renames a `(module, stem)` that
# shares its stem with another module, `records` maps a family to the stem of
# each shape (`_call_shape`) it is called with, for families whose methods would clash.
# `repeated` has the calls whose definition is the same as an earlier one, which Stan gets once.
# `stans` has the calls of such families that have no definition. They mean Stan's own function, whatever
# name one's own has.
struct _EmissionNames
    modules::Dict{Tuple{Module,String},String}
    records::Dict{Any,Dict{Any,String}}
    repeated::Set{Any}
    stans::Set{Any}
end
_EmissionNames(modules=Dict{Tuple{Module,String},String}()) =
    _EmissionNames(modules, Dict{Any,Dict{Any,String}}(), Set{Any}(), Set{Any}())
# A function that only the compiler makes is never Stan's.
_can_be_stans(f) = true
_stans_call(f, args) = (f, sig_expr(args))
_stans_call(f::StanExpr, args) = _stans_call(_callee(f), args)
# The definitions that Stan gets, in first-use order.
_emitted_definitions(functions, names) =
    [def for (call, def) in pairs(functions) if def !== nothing && (isempty(names.repeated) || !(call in names.repeated))]
_fresh_stem!(reserved, stem, i=2) = begin
    while string(stem, "__", i) in reserved
        i += 1
    end
    candidate = string(stem, "__", i)
    push!(reserved, candidate)
    candidate, i + 1
end

function _emission_names(functions)
    groups = OrderedDict{String,Any}()
    reserved = Set{String}()
    for (call, def) in pairs(functions)
        # ValueUDF/closure labels also reserve their original spelling.
        push!(reserved, _callable_stem(_stan_callable_name(join(vcat(func_name(head(call))), "_"))))
        callables = Function[]
        _collect_name_callables!(callables, (head(call), call.args))
        for f in callables
            key = _callable_key(f)
            push!(reserved, key[2])
            group = get!(groups, key[2]) do
                OrderedDict{Module,Set{Function}}()
            end
            push!(get!(() -> Set{Function}(), group, key[1]), f)
        end
    end
    names = Dict{Tuple{Module,String},String}()
    defined = Set{Any}(head(call) for (call, def) in pairs(functions) if def !== nothing)
    for (stem, group) in groups
        # A word of the Stan language, such as `parameters`, names no function there. Stan's own
        # `print` has no definition here.
        word = any(Iterators.flatten(values(group))) do f
            name = Symbol(func_name(f))
            # Nor does one's own function that has the name of one of Stan's. One that only
            # StanBlocks has, such as `density`, can be a variable's too: `density = density(x)`.
            f in defined && string(name) == stem && name in _STAN_RESERVED_IDENTIFIERS ||
                _is_builtin_name(name) && f !== getproperty(builtin, name) && !occursin(_STAN_SUFFIX, string(name)) ||
                # `+` is `add` in the name of a helper, and no function of one's own.
                name in _STAN_FUNCTION_NAMES && (_is_builtin_name(name) || nameof(f) === name) &&
                    !(isdefined(builtin, name) && f === getproperty(builtin, name)) && !_keeps_stan_name(f)
        end
        length(group) > 1 || word || continue
        # Native functions, and Julia functions spelled as one (`length` is
        # `num_elements`), must keep Stan's name. Otherwise the first module
        # keeps the old spelling, so unrelated model output remains unchanged.
        # `exp` of Julia is Stan's, and keeps the name beside one's own `exp` too.
        meant(f) = (name = Symbol(func_name(f)); _is_known_name(name) && f === getproperty(builtin, name))
        native = Set(mod for (mod, fs) in group if any(f -> _keeps_stan_name(f) || word && meant(f), fs))
        keep = isempty(native) && !word ? first(keys(group)) : nothing
        i = 2
        for mod in keys(group)
            (mod in native || mod === keep) && continue
            names[(mod, stem)], i = _fresh_stem!(reserved, stem, i)
        end
    end
    _record_names!(_EmissionNames(names), functions, reserved)
end
# Give the methods of a family that share a Stan signature distinct stems. The first one collected
# keeps the family's own, except that Stan's function comes first. Every shape is listed, so a
# lookup that misses is a bug here. Two sets of records always count as two methods. Two sets of
# constrained types do only if their Stan code differs: `f(v::vector[n])` is one function for a
# `simplex` and a `vector`, unless it calls another one that isn't. Definitions with the same code
# are written once, also two for the same types, as a closure has them that two functions pass on.
_record_names!(names, functions, reserved) = begin
    families = OrderedDict{Any,Vector{Any}}()
    for (call, def) in pairs(functions)
        family = _definition_family(call, def)
        family === nothing || push!(get!(() -> Any[], families, family), (call, def, _call_shape(head(call), call.args)))
    end
    foreach(_add_stans_own!, values(families))
    # Only definitions can clash. Other calls may have no Stan name to ask for.
    filter!(((_, calls),) -> count(x -> x[2] !== nothing, calls) > 1, families)
    isempty(families) && return names
    for calls in values(families), (call, def, _) in calls
        def isa StanFunction3 || !_can_be_stans(head(call)) || push!(names.stans, _stans_call(head(call), call.args))
    end
    methods = Dict{Any,Dict{Any,Any}}(family => Dict{Any,Any}(shape => first(shape) for (_, _, shape) in calls) for (family, calls) in families)
    # A name that changes here changes the code of the functions that call it.
    while true
        taken = copy(reserved)
        empty!(names.records)
        # The signatures depend on no stem but the family's own.
        shared = Dict(family => _by_signature(calls, names) for (family, calls) in families)
        for (family, calls) in families
            _family_stems!(names, family, calls, shared[family], methods[family], taken)
        end
        _tell_methods_apart!(methods, shared, names) && continue
        union!(reserved, taken)
        for groups in values(shared), group in groups, same in _by_method(group, methods)
            union!(names.repeated, first.(same[2:end]))
        end
        return names
    end
end
# Stan's own function, as one of the methods of one's own: `sum(v::simplex[n])` clashes with Stan's
# `sum(vector)`. It stands for the calls that Stan would send to one's own function although that
# isn't meant, such as `sum(o)` of an `ordered`, and for a plain call that the program doesn't have.
# `parent` and `args` are those of the definition that it clashes with.
struct _StansOwn
    parent
    args::NamedTuple
end
_add_stans_own!(calls) = begin
    any(((_, _, shape),) -> !isempty(last(shape)), calls) || return
    clashing = OrderedDict{Any,Any}()
    for (call, def, _) in calls
        def === nothing || get!(clashing, _plain_call(call), def)
    end
    for (i, (call, def, shape)) in pairs(calls)
        own = def === nothing ? get(clashing, _plain_call(call), nothing) : nothing
        own === nothing || (calls[i] = (call, _StansOwn(own.parent, own.args), shape))
    end
    for (plain, def) in clashing
        f = head(plain)
        f isa Function && _is_stans_own(f, plain) || continue
        push!(calls, (plain, _StansOwn(def.parent, def.args), _call_shape(f, plain.args)))
    end
end
# The methods are asked for first, since `_fundef` traces the body of a function that has one.
# `hasmethod` is false if several fit equally well. Then these are one's own, or signatures of
# Stan's, that a call of the program fits better.
_is_stans_own(f, x) = begin
    rule, trace = Tuple{typeof(f),typeof(x),Nothing}, Tuple{typeof(f),typeof(x)}
    # The head of `y ~ f(x)` has a type as well, and is no function.
    !_sampling_family(f) && hasmethod(_fundef_by_head, rule) && which(_fundef_by_head, rule) === which(_fundef_by_head, Tuple{Any,CanonicalExpr,Any}) || return false
    fundef(x) === nothing && (!hasmethod(tracetype_by_head, trace) || center_type(tracetype(x)) !== types.anything)
end
# The call with the types that Stan sees.
_plain_call(x::CanonicalExpr) = remake(x, Any[_without_constraint(a) for a in x.args]...)
_without_constraint(x) = x
_without_constraint(xs::Union{Tuple,NamedTuple}) = _anymap(_without_constraint, xs)
_without_constraint(x::StanExpr) = _type_constraint(type(x)) === nothing ? x : StanExpr(expr(x), _without_constraint(type(x)))
_without_constraint(T::StanType) = _type_constraint(T) === nothing ? T : StanType(sigtype(center_type(T)), index_shape(StanExpr(:_, T)))
_without_constraint(T::StanType{<:types.tup}) = StanType(center_type(T), stan_size(T); arg_types=_anymap(_without_constraint, T.info.arg_types))
_definition_family(call, def) = begin
    family = _name_family(head(call))
    family === nothing && def !== nothing ? _name_family(def.parent) : family
end
_by_signature(calls, names) = begin
    groups = OrderedDict{Any,Vector{Any}}()
    for x in calls
        x[2] === nothing || push!(get!(() -> Any[], groups, _stan_signature(x[2], names)), x)
    end
    collect(values(groups))
end
_by_method(group, methods) = begin
    rv = OrderedDict{Any,Vector{Any}}()
    foreach(x -> push!(get!(() -> Any[], rv, methods[_definition_family(x[1], x[2])][x[3]]), x), group)
    collect(values(rv))
end
_family_stems!(names, family, calls, groups, method, reserved) = begin
    clashing = union(Set{Any}(), (ms for ms in (Set{Any}(method[x[3]] for x in group) for group in groups) if length(ms) > 1)...)
    isempty(clashing) && return
    ordered = unique(method[shape] for (_, def, shape) in calls if def !== nothing)
    stans = Set{Any}(method[shape] for (_, def, shape) in calls if def isa _StansOwn)
    keep = isempty(intersect(stans, clashing)) ? first(filter(in(clashing), ordered)) : nothing
    stem = get(names.modules, family, last(family))
    stems = Dict{Any,String}()
    i = 2
    for m in ordered
        if m in clashing && !(m in stans) && m != keep
            stems[m], i = _fresh_stem!(reserved, stem, i)
        else
            stems[m] = stem
        end
    end
    # A call without a definition keeps the family's own stem (`names.stans`).
    names.records[family] = Dict{Any,String}(shape => stem for (_, def, shape) in calls if def === nothing)
    for (_, def, shape) in calls
        def === nothing || (names.records[family][shape] = stems[method[shape]])
    end
end
# Split the methods whose definitions have one name and signature and different code.
_tell_methods_apart!(methods, shared, names) = begin
    split = false
    for groups in values(shared), group in groups, same in _by_method(group, methods)
        length(same) > 1 || continue
        sources = [_comparable_source(x[2], names) for x in same]
        allequal(sources) && continue
        split = true
        _check_one_source_each(same, sources, names)
        for (x, source) in zip(same, sources)
            method = methods[_definition_family(x[1], x[2])]
            i = findfirst(==(source), unique(sources))
            i == 1 || (method[x[3]] = (method[x[3]], i))
        end
    end
    split
end
# The code of a definition. The compiler's own locals (`comprehension_result__lc_3`) are numbered from
# one in each, since their numbers count all functions of the program. Long lines stay whole: where
# they break depends on these numbers too. A local has a declaration (`vector[n] x__lc_3`, `for (i__il_2
# in 1:n)`); another name of that form is a function's.
_comparable_source(::_StansOwn, names) = nothing
_comparable_source(def, names) = begin
    source = _definition_source(def, names; maybreak=false)
    declared = Set(only(m.captures) for m in eachmatch(r"(?:[\w\]>)] |for \()(\w+__(?:il|lc)_\d+)\b(?!\()", source))
    locals = Dict{String,Int}()
    replace(source, r"\w+__(?:il|lc)_\d+\b" => name -> !(name in declared) ? name :
        string(replace(name, r"\d+$" => ""), "#", get!(() -> length(locals) + 1, locals, String(name))))
end
# A call finds the name of its method by the types of its arguments, so two definitions for the same
# types can't both have one.
_check_one_source_each(same, sources, names) = begin
    first_source = Dict{Any,Any}()
    for ((_, def, shape), source) in zip(same, sources)
        get!(first_source, shape, source) == source && continue
        name, types = _stan_signature(def, names)
        labels = unique(foldl(_family_labels!, first.(same); init=Symbol[]))
        isempty(labels) || error("`", name, "` is needed for two value families with the label `", first(labels), "`, and what they do ",
            "differs. Labels must be unique per definition. Rename one family.")
        error("StanBlocks: the program needs two definitions of `", name, "(", join(types, ", "), ")` for arguments of the ",
            "same types, and their Stan code differs, so a call can't tell which one it means. This is a bug in ",
            "StanBlocks. Giving the functions that lead there different names, or writing the closure at each call, can avoid it.")
    end
end
# The labels of the value families in the arguments of a call (`sig_expr`, valuefamily.jl).
_family_labels!(labels, x) = labels
_family_labels!(labels, x::StanExpr) = hasvalue(x) ? _family_labels!(labels, getvalue(x)) : labels
_family_labels!(labels, x::CanonicalExpr) = foldl(_family_labels!, x.args; init=labels)
_family_labels!(labels, x::Tuple) = !isempty(x) && x[1] === :valuefamily ? push!(labels, x[2]) : foldl(_family_labels!, x; init=labels)
_named_fragment(x, names) = func_name(x)
_named_fragment(f::Function, names) = begin
    key = _callable_key(f)
    alias = get(names.modules, key, nothing)
    alias === nothing ? string(func_name(f)) : _with_stem(f, last(key), alias)
end
_with_stem(f, stem, alias) = begin
    escaped = _stan_callable_name(string(func_name(f)))
    alias * escaped[nextind(escaped, lastindex(stem)):end]
end
# A called function's own part of its Stan name. Only here are its arguments
# known, so only here can their shape select the stem.
_named_receiver(x::StanExpr, args, names) = _name_family(x) === nothing ?
    _named_fragment(x, names) : _named_receiver(_callee(x), args, names)
_named_receiver(f::StanExpr2{<:types.closure}, args, names) = begin
    stems = get(names.records, _name_family(f), nothing)
    stems === nothing ? _named_fragment(f, names) : _shape_stem(stems, f, args)
end
_shape_stem(stems, f, args) = begin
    shape = _call_shape(f, args)
    haskey(stems, shape) || error(
        "StanBlocks: `", last(_name_family(f)), "` has methods that share one Stan signature, and a call to it ",
        "with the record arguments and constrained types ", shape, " was not collected, so it cannot be told ",
        "which one it means. This is a bug in StanBlocks; giving the methods different ",
        "function names avoids it."
    )
    stems[shape]
end
_named_receiver(f, args, names) =
    _stans_call(f, args) in names.stans ? _named_fragment(f, names) : _own_receiver(f, args, names)
_own_receiver(f, args, names) = begin
    family = _name_family(f)
    stems = family === nothing ? nothing : get(names.records, family, nothing)
    stems === nothing ? _named_fragment(f, names) : _with_stem(f, last(family), _shape_stem(stems, f, args))
end
_named_fragment(x::StanExpr, names) =
    always_inline(x) && hasvalue(x) && getvalue(x) isa Function ?
        [_named_fragment(getvalue(x), names)] : func_name(x)
_named_fragment(xs::Union{Tuple,NamedTuple}, names) = begin
    out = Any[]
    for x in xs
        append!(out, vcat(_named_fragment(x, names)))
    end
    out
end
_named_func_name(f, args, names) = _specialized_func_name(
    _stan_callable_name(join(vcat(_named_receiver(f, args, names)), "_")),
    _named_fragment(args, names),
)
_emitted_func_name(io, f, args) = func_name(f, args)
# Operator + renamed-function Stan-name table, generated as an @eval loop
# (mirrors the operator @eval loop in show.jl). Each entry maps a Julia
# function to its Stan-side name fragment used for call-site mangling.
for (f, nm) in (
    (&, "and"), (|, "or"), (>=, "gte"), (>, "gt"), (==, "eq"), (!=, "ne"),
    (<=, "lte"), (<, "lt"), (+, "add"), (-, "sub"), (*, "mul"),
    (/, "div"), (÷, "idiv"), (^, "pow"),
)
    @eval func_name(::typeof($f)) = $nm
end
# Julia functions that StanBlocks spells as a Stan library function. A native
# call such as `length(n)` prints as Stan's `num_elements(n)`, so
# `_emission_names` must never give such a function a module-qualified alias.
# Stan has no `num_elements__2` (todo 0yuprgh).
_spells_stan_library(f) = false
for (f, nm) in ((length, "num_elements"), (size, "size"), (_array_entries, "size"),
    (minimum, "min"), (maximum, "max"), (abs2, "square"))
    @eval func_name(::typeof($f)) = $nm
    @eval _spells_stan_library(::typeof($f)) = true
end
func_args(args::NamedTuple) = begin
    # A capture is threaded once, whichever closures capture it (a
    # `sequential_marginalize` observe/simulate pair both closing over `sigma`).
    # `expand_call_args` drops the same repeats from a call, so the definition and
    # the call stay positionally aligned.
    seen = Set{Tuple{Symbol,String}}()
    parts = []
    for (k, v) in pairs(args)
        parts = vcat(parts, _dedup_func_args!(seen, k, v))
    end
    Join(parts, ", ")
end
func_args(arg::Pair) = func_args(arg...)
# Closure phase 2: a closure passed to a Stan-emitted UDF lifts its captures into
# positional args at its place in the receiver's signature. In the definition each
# capture is the parameter it became (`_capture_parameters`, closures.jl).
_dedup_func_args!(seen, name, f::StanExpr2{<:types.closure}) = [
    sigtype(v) * " " * string(_stan_identifier(expr(v))) for v in _new_captures!(seen, f)
]
_dedup_func_args!(seen, name, value) = func_args(name, value)
# The elements of a vararg pack are numbered as `anon_expr(key, ::Tuple)` numbers them.
_dedup_func_args!(seen, name, values::Tuple) = begin
    parts = []
    idx = 0
    for v in values
        idx += !always_inline(v)
        parts = vcat(parts, _dedup_func_args!(seen, Symbol(name, idx), v))
    end
    parts
end
# The captures of `f` that no earlier closure of the same argument list passed.
_new_captures!(seen, f) = begin
    captures = filter(((id, _),) -> !(id in seen), _captures(f))
    union!(seen, keys(captures))
    collect(values(captures))
end
func_args(name, ::StanExpr2{<:types.func}) = []
# Call-site arg expansion: when a closure flows into a `:call` CanonicalExpr's
# args, render its captures in place. Stan-side, the receiver's signature
# already absorbs the captures via `func_args` above; call-site arg lists
# need to thread the actual capture values at matching positions. Closures
# with no captures expand to zero args (transparent); closures with captures
# splice each capture value as a positional arg.
expand_call_args(args) = begin
    rv = Any[]
    seen = Set{Tuple{Symbol,String}}()
    for a in args
        _splat_or_keep!(rv, seen, a)
    end
    rv
end
_splat_or_keep!(rv, seen, f::StanExpr2{<:types.closure}) = (append!(rv, _new_captures!(seen, f)); nothing)
_splat_or_keep!(rv, seen, a) = (push!(rv, a); nothing)
# What `Base.show(::CanonicalExpr)` (and its `<:ODESolver` / `<:ReduceSumFunction`
# specialisations) want as the rendered Stan-side arg list: closures expanded
# to their capture values, then `always_inline`-typed StanExprs (functions,
# 0-dim tokens, capture-free closures) filtered out. Single helper so each
# show specialisation stays a one-liner.
stan_call_args(args) = filter(!always_inline, expand_call_args(args))
# Captures of a function-position closure (used by ODE-solver fetch/show:
# closures at args[1] must thread their captures into the builtin's
# trailing args, since `expand_call_args` only operates on the rendered
# args list and the function-position arg gets folded into the receiver
# name instead).
_closure_captures(f::StanExpr2{<:types.closure}) = Tuple(values(_captures(f)))
_closure_captures(_) = ()
# 0-dim tokens: no Stan-side arg. 1-dim tokens: a plain `int` (Stan has no
# 1-element tuple type). N>1-dim tokens: pack dims into a single
# `tuple(int, …)` parameter; the function body then unpacks fields via `.i`.
func_args(name, ::StanExpr2{<:types.tokenof,0}) = []
func_args(name, ::StanExpr2{<:types.tokenof,1}) = "int " * string(_stan_identifier(name))
func_args(name, ::StanExpr2{<:types.tokenof,S}) where {S} = "tuple(" * join(fill("int", S), ", ") * ") " * string(_stan_identifier(name))
func_args(name, value::StanExpr2) = sigtype(value) * " " * string(_stan_identifier(name))
func_args(name, value::Tuple) = reduce(vcat, [
    func_args(Symbol(name, i), vali)
    for (i, vali) in enumerate(filter(!always_inline, value))
]; init=[])
