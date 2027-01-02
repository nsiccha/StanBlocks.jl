const RV_NAME = gensym("RV")
"""
The AST and the data, pre-tracing. Can be instantiated via `stan_instantiate`.

The `mod` field stores the defining module (set automatically by `@slic`), used for
symbol resolution during tracing — functions defined via `@deffun` in package extensions
are found by checking `mod` before falling back to `Main`.

**Warning:**

Repeatedly instantiating `SlicModel`s is inefficient, as the tracing is redone for every instantiation.
Instead, get the `StanModel` first (via `model = stan_model(slic_model)`) and update its data (via `new_model = model(;x=new_x)`).

**Rebinding:** `m(; k = v)` and a traced `StanModel(; k = v)` refuse a name `k`
the traced program never reads, since binding it would change nothing.
Construction data may hold unread names.

**Data computed before the model was built:** a producer that computes data
from other data in Julia declares it with the `derived` keyword,
`SlicModel(body, data, mod; derived = (; z_x = :x))` (sources may be a tuple,
`(; z = (:a, :b))`). A rebind or `Base.merge` that replaces `x` without `z_x`
is then an error, because `z_x` would keep the values computed from the old
`x`. Bind the recomputed `z_x` in the same call, or rebuild the data with the
producer.
"""
struct SlicModel#{M,D}
    model#::M
    data#::D
    mod::Module
    observations
    # Data the producer computed from other data before building the model
    # (`derived = (; z_x = (:x,))`: `z_x` was computed from `x`). A rebind that
    # replaces a source without the data computed from it is refused
    # (`_check_derived_rebind`).
    derived::NamedTuple
    # Names bound by a rebind call `m(; k = v)`, which the trace of this model
    # must read (`_check_rebind_keys`). Construction data is not recorded.
    rebound::Tuple{Vararg{Symbol}}
    SlicModel(model, data, mod=Main, observations=(); derived=(;)) =
        new(model, data, mod, _checked_observations(observations),
            _checked_derived(derived), ())
    # Internal copies preserve the validated declarations and pending checks.
    SlicModel(x::SlicModel; body=x.model, data=x.data, observations=x.observations,
              derived=x.derived, rebound=x.rebound) =
        new(body, data, x.mod, observations, derived, rebound)
end
# Observation stems the producer declares for `~` targets that bind no data
# (snag `unbound-observat-d32ac924`). The trace cannot tell an unbound
# observation (`z ~ normal(…)` with no `z` column) from a prior — the two are
# syntactically identical, and every syntactic rule misfires (a data-sized sink
# prior would twin too) — so the identity is declared, never inferred. The
# declaration tracks STATEMENTS, not bindings: a declared stem that IS bound
# takes the ordinary bound path (twin + `_likelihood`, declaration ignored), a
# declared stem that stays a sampled parameter (it feeds a bound likelihood)
# gets no twin, and a declared stem with no `~` statement is silently ignored.
_checked_observations(obs::Symbol) = (obs,)
_checked_observations(obs::Tuple{Vararg{Symbol}}) = obs
_checked_observations(obs) = begin
    tup = Tuple(o for o in obs)
    for o in tup
        o isa Symbol || error(
            "`SlicModel` observation declarations must be `Symbol`s, got `", o,
            "` (`", typeof(o), "`). Declare the `~` target's bare name, e.g. ",
            "`SlicModel(body, data, mod, (:z,))`."
        )
    end
    tup
end
# `derived` normalised to a `NamedTuple` from each derived data name to the
# names it was computed from: a `NamedTuple`, a dict or pairs, with one source
# `Symbol` or a collection of them per entry.
_checked_derived(x::NamedTuple) = _checked_derived(pairs(x))
_checked_derived(x::NamedTuple{()}) = x
_checked_derived(x) = begin
    sources = OrderedDict{Symbol,Tuple{Vararg{Symbol}}}()
    for entry in x
        entry isa Pair || error(
            "`SlicModel(…; derived)` takes pairs `derived_name => source_names`, got `", entry, "`.")
        name, from = entry
        name isa Symbol || error(
            "`SlicModel(…; derived)`: a derived data name must be a `Symbol`, got `", name,
            "` (`", typeof(name), "`).")
        from isa Symbol || applicable(iterate, from) || error(
            "`SlicModel(…; derived)` expects a source name or collection of names for `", name, "`.")
        from = from isa Symbol ? (from,) : Tuple(from)
        for s in from
            s isa Symbol || error(
                "`SlicModel(…; derived)`: `", name, "` lists source `", s, "` (`", typeof(s),
                "`); sources are the `Symbol` names of the data it was computed from.")
        end
        name in from && error(
            "`SlicModel(…; derived)`: `", name, "` lists itself as one of its own sources.")
        haskey(sources, name) && error("`SlicModel(…; derived)`: `", name, "` is declared twice.")
        sources[name] = from
    end
    (; sources...)
end
# Two models' derivations together; one derived name may not be declared from
# different sources.
_merge_derived(a::NamedTuple, b::NamedTuple) = begin
    for (name, from) in pairs(b)
        haskey(a, name) && Set(a[name]) != Set(from) && error(
            "`Base.merge`: the models declare `", name, "` as computed from different data (`",
            join(a[name], "`, `"), "` and `", join(from, "`, `"), "`).")
    end
    merge(a, b)
end
# Replacing a source without its precomputed outputs leaves stale data.
_check_derived_rebind(derived::NamedTuple, names) = begin
    isempty(derived) && return nothing
    bound = Set(names)
    _check_derivations(derived, "`model(; …)`") do name, source
        source in bound && !(name in bound)
    end
end
_check_derivations(stale_source, derived, operation) = begin
    stale = Tuple{Symbol,Vector{Symbol}}[]
    for (name, from) in pairs(derived)
        hit = Symbol[s for s in from if stale_source(name, s)]
        isempty(hit) || push!(stale, (name, hit))
    end
    isempty(stale) && return nothing
    lines = map(stale) do (name, hit)
        string("`", name, "` was computed from `", join(hit, "`, `"), "`")
    end
    error(
        operation, " would leave stale data. ", join(lines, ". "), ". ",
        "Bind the recomputed data in the same call (`",
        join((string(name, " = …") for (name, _) in stale), ", "),
        "`), or rebuild the model's data with the tool that produced the model.")
end
# What `maybecv(name)` binds: an observation with no values, to predict given
# a fit (tracing.jl).
struct CVMark
    name::Symbol
end
Base.show(io::IO, x::CVMark) = print(io, "maybecv(:", x.name, ")")
# A name standing for a values-free observation: the marked name, the author's
# spelling, and where it stands for it. `via = :plate`: a plate cell's do-block
# parameter, `param`, of plate `plate`. `via = :keyword`: a called submodel's
# keyword `param`, of the call whose left-hand side is `plate`, bound to the
# values-free name (`node ~ f(; obs = y)`), so the callee's own array `obs` is
# the draw.
const _CVCell = @NamedTuple{marked::Symbol, param::Symbol, plate::Symbol, via::Symbol}
# What a called submodel's keyword receives for a values-free name (snag
# `values-free-fore-ae8fef99`): no value, only the marked name the callee's
# array of that name is drawn as (`_forward_call_kwargs`, `maybedata!`).
struct _ValuesFreeKeyword
    marked::Symbol
end
"The inferred Stan model, post-tracing. Can be instantiated via `stan_instantiate`."
struct StanModel#{M,V,B}
    meta#::M
    vars#::V
    blocks#::B
end
struct SubModel#{P,N,L}
    parent#::P
    name#::N
    locals#::L
    # Names of the model, at this call, that a value of the submodel would be stored under (`u_z`).
    taken#::Set{Symbol}
end
SubModel(parent, name, locals) = SubModel(parent, name, locals, _names_taken(parent, name))
_names_taken(parent, name) = begin
    root, start = _plate_root_info(parent), _names_start(parent, name)
    Set{Symbol}(k for k in keys(root) if k isa Symbol && startswith(string(k), start) && !_is_own_storage(k, start; root))
end
# How the names start under which the submodel that `parent` calls as `name` stores its values.
_names_start(parent, name) = string(_plate_global_name(parent, name), "_")
# Whether `k` is where the submodel whose names start with `start` stores a value.
_is_own_storage(k, start; root) =
    # What a loop around the call stores for it is the submodel's own. So is the storage of a `plate(…) do` in the
    # submodel once the plate around the call has declared it. Its discovery probe has looked for clashes before.
    # After that plate, a call `out_r ~ …` is another one than the `r ~ …` in the cells of `out`.
    _plate_context_entry(k; info=root) !== nothing ||
        _plate_enclosing(root) !== nothing && !_in_plate_probe(root) && startswith(string(_plate_flat_owner(root[k])), start)

# A change that a statement makes to the variable `name`: a new value where `index` is `nothing`,
# else a write at that index. `replaced`: the entry there gets a new value (`a[1] = v`). Otherwise
# its content is written (`a[1] .= v`), which who holds the entry sees too. `certain`: it is made
# wherever a later statement runs, so it is in no branch or loop that has ended. `handed`: a
# function `f!` assigned its argument there, which is meant for the variable it was called with.
# `old`: it is a write into the array that the variable had before it got a new one.
struct _Change
    name::Symbol
    index::Any
    replaced::Bool
    certain::Bool
    handed::Bool
    old::Bool
end
# The row `A[i]` of a matrix that a call got (`_given_row`), where another function decides whether the call
# writes into it. `open`: the call is still traced. `written`: something wrote into the row. `read` has the message
# for a row that is read after another write into the matrix.
mutable struct _GivenRow
    called::String
    open::Bool
    written::Bool
    read::Union{Nothing,String}
end
# What a call calls, whether by the name of the function, and its rows of that kind.
struct _Called
    f::Any
    named::Bool
    rows::Vector{_GivenRow}
end
# All mutable compiler scratch belongs to one explicit transpilation. Keeping it
# on the model / UDF `info` graph makes nested tracing and re-entrancy visible in
# the call graph; no state is inherited implicitly from the current Julia Task.
mutable struct TraceContext
    inline_counter::Int
    closure_counter::Int
    anon_counter::Int
    expr_stack::Vector{Any}
    current_lnn::Base.RefValue{Any}
    inline_pending::Union{Nothing,Vector{Any}}
    ragged_density_targets::Tuple
    plate_context::Any
    # `@deffun` statement lists being traced (innermost last) and the active
    # `if` branch scopes; see "Branch scope" in forward.jl.
    stmt_frames::Vector{Any}
    branch_scopes::Vector{Any}
    # LHS names of plates whose cell collects no result (forward.jl).
    resultless_plates::Set{Symbol}
    # Names that annotated loops gave to their submodel calls `f ~ sub(…)`, which a submodel
    # without `return` doesn't bind (forward.jl `_plate_fresh_name!`).
    loop_calls::Set{Symbol}
    # LHS names of submodel calls whose submodel has no `return`, so the LHS
    # binds nothing, each with the call as written (forward.jl
    # `_note_returnless_call!`).
    returnless_calls::Dict{Symbol,Any}
    # Depth of compiler-owned `for` loops being traced. A model body has no
    # loops of its own, so an indexed `~` met at depth 0 is one the author
    # wrote (a slice statement, forward.jl); one inside a loop is the compiler's.
    loop_depth::Int
    # Distributed ragged-law scratch assignments, by variable (passes.jl
    # `_ragged_scratch_assign`): each generated-quantities statement that reads
    # one re-declares it inside its own local scope.
    ragged_scratch::OrderedDict{Symbol,Any}
    # Values-free `maybecv(name)` observations (tracing.jl `_cv_marks`): the
    # hygienic plate-cell name of each one observed through a plate positional,
    # mapped to its marked name plus, for messages, the author's do-block
    # parameter and the plate; and the marked names some `~` observed.
    # `cv_marked` records any `maybecv` binding seen during tracing, including
    # a plate-cell or submodel input whose raw data leave the `data` block.
    cv_cells::Dict{Symbol,_CVCell}
    cv_observed::Set{Symbol}
    cv_marked::Bool
    # Latents an embedded-Laplace statement integrated out (laplace.jl), each a
    # draw that a later likelihood term may not read.
    laplace_latents::Set{Symbol}
    # The one-axis compiler-owned loop a plate is traced inside, for a nested
    # plate's flattened storage (forward.jl `_plate_enclosing`); `nothing` at
    # model scope.
    plate_enclosing::Any
    # Partly missing series an observed `@scan` reads back (missing_scans.jl):
    # each series by its data name; the completed series each consuming scan
    # declared, which takes that name once the model-body statement holding
    # the scan is traced; and that model body.
    missing_series::OrderedDict{Symbol,Any}
    missing_completed::OrderedDict{Symbol,Any}
    missing_declared::Set{Symbol}
    root_body::Any
    # Inlined helpers' locals, by emitted name, that the helper's own body
    # rebinds at model scope (forward.jl `_mark_reassigned!`).
    reassigned::Set{Symbol}
    # Inlined helpers' locals first bound inside an `if` branch at model
    # scope: out of scope after it (forward.jl `_forward_if!`).
    branch_locals::Set{Symbol}
    # Indexed model bodies and demand depth for forward parameter references.
    # Keys are the scope's binding dictionaries, shared by `remake(info; …)`.
    parameter_scopes::IdDict{Any,Any}
    parameter_demand::Int
    # Whole-vector observations split at trace time, distinct from series
    # that can be split again when rebinding a traced model.
    split_observations::Set{Symbol}
    # Names a generated data size may not take: those the traced bodies bind or
    # write and the sizes named so far. And, by data variable, the name each of
    # its default size names (`y_n`) was given (tracing.jl `_name_sizes!`).
    taken_names::Set{Symbol}
    size_names::Dict{Symbol,Dict{Symbol,Symbol}}
    # What the traced statements change, in the order in which they run (`_Change`).
    changes::Vector{_Change}
    # The variables that hold an array from before such a change (forward.jl `_hold_array`): the
    # name and the index it had, and whether another array is there for certain now.
    held_arrays::Dict{Symbol,Tuple{Symbol,Tuple,Bool}}
    # The variables, or the entries `a[i]`, that the body being traced has as arguments that it
    # assigns, each as the array's name and the index.
    assigned_arguments::Vector{Any}
    # The call that is the whole value of the `return` being traced (forward.jl `_forward_return!`).
    returned_call::Any
    # Locals of inlined bodies that get a later Stan block than their first value asks for, each
    # with its qualifier and cv flag (forward.jl `_trace_unsplit`).
    raised::Dict{Symbol,Tuple{Symbol,Bool}}
    # What inlined bodies write into, by the name in Stan code (forward.jl `_split_model`).
    rewritten::Set{Symbol}
    # The values that were moved before a loop, by their name in Stan code, and those that a round
    # of the loop changes, so that they stay in it: each with the loop's namespace and its
    # expression (forward.jl `_plate_hoist_invariants`, `_changed_in_loop`).
    hoisted::Dict{Symbol,Any}
    in_loop::Set{Any}
    # The closures that hold a value they were given, by the scope that binds them (forward.jl
    # `_GivenClosures`), and the variables that hold such a value, in the order in which they came.
    given_closures::IdDict{Any,Any}
    held_names::Vector{Symbol}
    # What the tuples of a model were made from (builtin.jl `_data_part`): by the variable's name in
    # Stan code the traced value, and how often each variable that it reads had changed. And how
    # often a variable got another value, or was written into, after its first one.
    tuple_values::Dict{Symbol,Any}
    versions::Dict{Symbol,Int}
    # 1 in the body of an inlined function or closure, 2 in a loop there, else 0.
    inlined::Int
    # The comparisons of two value families, each as the two functions and the types of the call
    # (valuefamily.jl `_value_same_function`).
    compared_families::Set{Any}
    # The arrays that a variable of an inlined body stands for in Julia, each as its name, the index
    # of the entry, and whether the variable only holds it, as a tuple does (forward.jl `_note_given_back`).
    given_back::Dict{Symbol,Vector{Tuple{Symbol,Tuple,Bool}}}
    # The memory of a list of vectors that has a name already, or was passed on (builtin.jl `_with_own_memory`).
    shared_memory::Set{Symbol}
    # The variables of inlined bodies that get one value only (builtin.jl `_is_settled`).
    settled::Set{Symbol}
    # The computed arguments that got a variable, as a body writes into them (forward.jl `_expand_inline!`).
    apart::Vector{Any}
    # Every `break` and `continue` of the loop being traced, with the types of the variables there
    # (forward.jl `_in_rounds`).
    loop_exits::Vector{Any}
    # Numbers the stored copies of lists of vectors (tracing.jl `_next_copy_id`).
    copy_counter::Int
    # What the comprehensions around a statement go through (forward.jl `_is_copied_source`).
    loop_sources::Tuple
    # The names that each traced body binds, by its scope's binding dictionary, as in `parameter_scopes`
    # (`_check_submodel_name`).
    statement_names::IdDict{Any,Any}
    # What the loops of submodels have stored at the root, with how the names of that submodel start
    # (`_check_own_name`).
    stored_by::Dict{Symbol,String}
end
TraceContext() = TraceContext(0, 0, 0, Any[], Ref{Any}(nothing), Any[], (), nothing, Any[], Any[], Set{Symbol}(), Set{Symbol}(), Dict{Symbol,Any}(), 0, OrderedDict{Symbol,Any}(), Dict{Symbol,_CVCell}(), Set{Symbol}(), false, Set{Symbol}(), nothing, OrderedDict{Symbol,Any}(), OrderedDict{Symbol,Any}(), Set{Symbol}(), nothing, Set{Symbol}(), Set{Symbol}(), IdDict{Any,Any}(), 0, Set{Symbol}(), Set{Symbol}(), Dict{Symbol,Dict{Symbol,Symbol}}(), _Change[], Dict{Symbol,Tuple{Symbol,Tuple,Bool}}(), Any[], nothing, Dict{Symbol,Tuple{Symbol,Bool}}(), Set{Symbol}(), Dict{Symbol,Any}(), Set{Any}(), IdDict{Any,Any}(), Symbol[], Dict{Symbol,Any}(), Dict{Symbol,Int}(), 0, Set{Any}(), Dict{Symbol,Vector{Tuple{Symbol,Tuple,Bool}}}(), Set{Symbol}(), Set{Symbol}(), Any[], Any[], 0, (), IdDict{Any,Any}(), Dict{Symbol,String}())
_context_or_new(context) = context === nothing ? TraceContext() : context
"""
A named sub-model function, produced by `@slic f(args...) = body`. The value
`SubmodelFn{:f, identity}(mod)` is bound to `f`; each `@slic f(...) = ...` adds a call
method on that binding's type, returning `SlicModel(body, data, mod)` and binding the
positional args by name into the sub-model's data. Multiple definitions of the same
`f` add methods → native multiple-dispatch. A call to a `SubmodelFn` is embedded as a
sub-model by `stan_expr(::CanonicalExpr{<:SubmodelFn})` (the value it returns is a
`SlicModel`, which flows through the existing embedding path). Contrast the anonymous
`SlicModel` value built by `@slic begin ... end`.
"""
struct SubmodelFn{name,identity}
    owner::Module
end
abstract type AbstractStanType end
struct StanExpr{E,T<:AbstractStanType}
    expr::E
    type::T
    StanExpr{E,T}(expr, type) where {E,T<:AbstractStanType} = new{E,T}(expr, type)
end
# A `Type`-valued expr (a `tokenof{T}` head, e.g. the `RaggedVector` in
# `RaggedVector(mem, ends)`) states `E = typeof(expr)` explicitly. Given an `expr`
# known only as `::Type{<:X}`, Julia 1.10 infers the default constructor's `E` as
# `Type{<:X}`, but the runtime value is a `StanExpr{DataType}`. Code compiled
# against that unsound type can then fail with "fatal error in type inference
# (type bound)" (snag raggedvector-ari-19d214fa: `2.0 .* rv`).
StanExpr(expr::Type, type::T) where {T<:AbstractStanType} = StanExpr{typeof(expr),T}(expr, type)
# Expression nodes name a nested call by its HEAD only (`_shallow_type`): a traced
# call is `StanExpr{CanonicalExpr{H}}`, and a `CanonicalExpr`'s argument-tuple
# parameter lists each argument call as `CanonicalExpr{H}`, never with that call's
# own argument types. Keying either on the full `typeof` put the whole expression
# tree into the type domain: every distinct sub-expression shape minted a new
# concrete type, and every walker plus the Base generics it calls was re-inferred
# and re-compiled per shape and per model (snag `stanblocks-trans-f759fe4f`: 100%
# of a mid-size model's ~4 min transpile was JIT). Dispatch on a call still sees
# its arguments one level down, which is all `tracetype`/`@defsig` match on.
Base.@nospecializeinfer StanExpr(@nospecialize(expr), @nospecialize(type::AbstractStanType)) =
    StanExpr{_shallow_type(expr),typeof(type)}(expr, type)
_shallow_type(x) = typeof(x)
struct StringStanType <: AbstractStanType
    val::AbstractString
end
Base.show(io::IO, x::StringStanType) = print(io, x.val)
struct StanType{T,S} <: AbstractStanType
    size::NTuple{S,StanExpr}
    info#::I
    StanType(T,size=tuple(), info=(;); kwargs...) = new{T,length(size)}(size, _merge_info(info, kwargs))
end
# `merge(info, kwargs)` built at run time: Base's NamedTuple `merge` is compiled
# per pair of field-type signatures, and type metadata comes in many (snag
# `stanblocks-trans-f759fe4f`). Same key order and override rule as `merge`.
Base.@nospecializeinfer _merge_info(@nospecialize(info::NamedTuple), @nospecialize(kwargs)) = begin
    isempty(kwargs) && return info
    names = Symbol[keys(info)...]
    vals = Any[values(info)...]
    for (key, value) in pairs(kwargs)
        i = findfirst(==(key), names)
        i === nothing ? (push!(names, key); push!(vals, value)) : (vals[i] = value)
    end
    NamedTuple{(names...,)}((vals...,))
end
_merge_info(info, kwargs) = merge(info, kwargs)
StanExpr2{T,S,E} = StanExpr{E,StanType{T,S}}
struct StanBlock{N}
    content#::C
    StanBlock(N,content=[]) = new{N}(content)
end

struct CanonicalExpr{H,A}
    head::H
    args::A
    kwargs#::K
    # Maybe a bit dangerous
    # Constructed for every node of every model: compiled once, not per head and
    # argument types (snag `stanblocks-trans-f759fe4f`).
    Base.@nospecializeinfer CanonicalExpr(head::Symbol, @nospecialize(args...); kwargs...) = CanonicalExpr(Val(head), args...; kwargs...)
    Base.@nospecializeinfer CanonicalExpr(@nospecialize(head), @nospecialize(args...); kwargs...) = canonical(new{typeof(head),Tuple{map(_shallow_type, args)...}}(head, args, (;kwargs...)))
    Base.@nospecializeinfer CanonicalExpr(head::Val{:block}, @nospecialize(args...); kwargs...) = new{Val{:block},typeof(collect(args))}(head, collect(args), (;kwargs...))
    # CanonicalExpr(head::Val{:tuple})
end
_shallow_type(::CanonicalExpr{H}) where {H} = CanonicalExpr{H}
# `map(f, xs)` over the heterogeneous (named) tuples the compiler walks, compiled
# once: Base's `map` is instantiated per container type, and nearly every traced
# call presents a new one (snag `stanblocks-trans-f759fe4f`).
Base.@nospecializeinfer _anymap(f, @nospecialize(xs::Tuple)) = Tuple(Any[f(xs[i]) for i in 1:length(xs)])
Base.@nospecializeinfer _anymap(f, @nospecialize(xs::NamedTuple)) = NamedTuple{keys(xs)}(_anymap(f, values(xs)))
# Dictionaries keyed by expression nodes (the functions-block registry): one
# compiled lookup and insert for every node type.
Base.@nospecializeinfer _haskey_erased(d, @nospecialize(k)) = haskey(d, k)
Base.@nospecializeinfer _setindex_erased!(d, @nospecialize(v), @nospecialize(k)) = (d[k] = v; d)
CanonicalExprV{H,A} = CanonicalExpr{Val{H},A}
BlockExpr{A} = CanonicalExprV{:block,A}
AssignmentExpr{L,R} = CanonicalExprV{:(=),Tuple{L,R}}
# A statement that updates an existing binding in place: Stan's compound
# assignments and the bare-name rebind (`name = rhs` of a bound local lowers to a
# `.=`-headed node, forward.jl).
UpdatingExpr = Union{
    CanonicalExprV{Symbol("+=")}, CanonicalExprV{Symbol("-=")}, CanonicalExprV{Symbol("*=")},
    CanonicalExprV{Symbol("/=")}, CanonicalExprV{Symbol(".=")},
}
SamplingExpr{L,R} = CanonicalExprV{:(~),Tuple{L,R}} 
Colon2Expr{L,T} = CanonicalExpr{Colon,T} 
ReturnExpr{V} = CanonicalExprV{:return,Tuple{V}} 
DocumentExpr{L,R} = CanonicalExprV{:document,Tuple{L,R}} 
QuoteExpr{T} = CanonicalExprV{:quote,T} 
TupleExpr{T} = CanonicalExprV{:tuple,T} 
KwExpr{T} = CanonicalExprV{:kw,T} 
NamedTupleExpr{T} = CanonicalExprV{:nt,T} 
GetPropertyExpr{T} = CanonicalExprV{:.,T} 
BracesExpr{T} = CanonicalExprV{:braces,T} 
VectExpr{T} = CanonicalExprV{:vect,T} 
DeclExpr{T} = CanonicalExprV{:(::),T} 
ComprehensionExpr{T} = CanonicalExprV{:comprehension,T}
GeneratorExpr{T} = CanonicalExprV{:generator,T}
FilterExpr{T} = CanonicalExprV{:filter,T}
ForExpr{T} = CanonicalExprV{:for,T}
WhileExpr{T} = CanonicalExprV{:while,T}
ColonExpr{T} = CanonicalExprV{:(:),T}
IfExpr{T} = CanonicalExprV{:if,T}
ElseIfExpr{T} = CanonicalExprV{:elseif,T}
LogicalAndExpr{T} = CanonicalExprV{:&&,T}
LogicalOrExpr{T} = CanonicalExprV{:||,T}
# A ternary conditional EXPRESSION `cond ? a : b` — distinct head from the
# `if`-STATEMENT (`:if`). Julia parses both to `Expr(:if, …)`, but a ternary's
# branches are bare VALUES while a statement's are `:block`s; `canonical` splits
# them so the value form lowers to Stan's `cond ? a : b` operator (a real result
# type from the branches) instead of being (mis)handled as block-bodied control
# flow. See `canonical(::Expr)` (tracing.jl), `tracetype`/`forward!`/`show`.
TernaryExpr{T} = CanonicalExprV{:ternary,T}
BreakExpr{T} = CanonicalExprV{:break,T}
ContinueExpr{T} = CanonicalExprV{:continue,T}
StringExpr{T} = CanonicalExprV{:string,T}
SplatExpr{T} = CanonicalExprV{:...,T}


model(x::SlicModel) = x.model
data(x::SlicModel) = x.data
meta(x::StanModel) = x.meta
# Producer-declared observation stems for `~` targets that bind no data
# (`SlicModel(…, observations)`; snag `unbound-observat-d32ac924`). Absent on
# hand-built traces — default `()`, the no-declaration status quo.
_model_observations(x::StanModel) = get(meta(x), :observations, ())
_model_observations(x::SubModel) = _model_observations(parent(x))
_model_observations(_) = ()
_trace_context(x::StanModel) = get(x.meta, :_trace_context, nothing)
_trace_context(x::SubModel) = _trace_context(parent(x))
_trace_context(x::AbstractDict) = get(x, :__trace_context__, nothing)
_trace_context(x::NamedTuple) = get(x, :__trace_context__, nothing)
_trace_context(_) = nothing
_attach_trace_context!(info::AbstractDict, context) = begin
    info[:__trace_context__] = _context_or_new(context)
    info
end
# A field of the trace's context, or `default` outside a trace.
_trace_field(info, field::Symbol, default=nothing) = begin
    context = _trace_context(info)
    context === nothing ? default : getfield(context, field)
end
_with_trace_state(body::Function, info, field::Symbol, value) = begin
    context = _trace_context(info)
    context === nothing && return body()
    old = getfield(context, field)
    setfield!(context, field, value)
    try
        body()
    finally
        setfield!(context, field, old)
    end
end
_next_trace_id!(context::TraceContext, field::Symbol) = begin
    id = getfield(context, field) + 1
    setfield!(context, field, id)
    id
end
_next_trace_id!(info, field::Symbol) = begin
    context = _trace_context(info)
    context === nothing && error("internal: trace state is missing while allocating `$field`.")
    _next_trace_id!(context, field)
end
_expr_stack(x) = _trace_field(x, :expr_stack)
_current_lnn(x) = _trace_field(x, :current_lnn)
vars(x::StanModel) = x.vars
blocks(x::StanModel) = x.blocks
remake(x::StanModel; kwargs...) = StanModel((;x.meta..., kwargs...), x.vars, x.blocks)
block(x::StanModel, name) = blocks(x)[name]
Base.getindex(x::StanModel, name) = getindex(vars(x), name)
Base.setindex!(x::StanModel, value, name) = setindex!(vars(x), value, name)
Base.keys(x::StanModel) = keys(vars(x))
# Drop a name from model scope. `forward!(::ForExpr)`/`backward!(::ForExpr)` add a
# loop index then `pop!` it once the body is traced; this was only reachable with a
# plain-Dict UDF scope before compiler-injected `for`s (Feature-1 ragged-simplex,
# plating) landed loops in the top-level model body, where `info` is a StanModel.
Base.pop!(x::StanModel, name) = pop!(vars(x), name)
Base.parent(x::SubModel) = x.parent
name(x::SubModel) = x.name
locals(x::SubModel) = x.locals
remake(x::SubModel; kwargs...) = SubModel(remake(parent(x); kwargs...), name(x), locals(x), x.taken)
Base.getindex(x::SubModel, name) = getindex(locals(x), name)
Base.setindex!(x::SubModel, value, name) = begin
    _check_own_name(x, name)
    stored = name isa Symbol && !(name in keys(x)) ? _plate_global_name(x, name) : nothing
    root = _plate_root_info(x)
    new = stored !== nothing && !(stored in keys(root))
    _bind!(x, value, name)
    # What only stands for a value of the caller has no name of its own there.
    new && stored in keys(root) && _note_stored!(stored, x)
    nothing
end
# What a submodel binds, its callers bind too, under their names for it.
_bind!(x::StanModel, value, name) = setindex!(x, value, name)
_bind!(x::SubModel, value, name) = begin
    # A local bound to a caller EXPRESSION — a keyword given a slice or a plate
    # cell of caller data (`sub(; ys = rows)` in a plate cell) — has no root
    # binding of its own, so new metadata for it (the cv taint of a held-out
    # observation) re-types the alias in this scope only, as a plate's
    # do-block parameter is re-typed at model scope. Flattening it minted a
    # root binding `<lhs>_ys` that an enclosing plate then promoted to per-cell
    # storage: the observation became a fresh draw, or a nested plate's
    # observation a parameter (snag `transpile-a-nest-9789d814`).
    _is_expression_alias(x, value, name) && return (locals(x)[name] = value)
    _check_submodel_name(x, name)
    _bind!(parent(x), supvalue(x, value), supname(x, name))
    setindex!(locals(x), getindex(parent(x), supname(x, name)), name)
end
# A symbol-valued local is represented by its FLATTENED name in the parent
# model (`theta_x`, not `x`).  Replacing its type metadata later (qualifier,
# declaration role, likelihood reachability) must keep that one prefix rather
# than feeding the already-prefixed symbol through `supvalue` a second time.
#
# A local that ALIASES a caller binding — a keyword argument `obs = y` binds
# `obs` to the caller's `y` — is not flattened: its new metadata (an
# observation's slice record, cv taint, a `@scan`'s `scan_observed` mark) belongs
# to `y` itself, at the root, and to every scope's view of it. Flattening it
# minted a second data variable `<lhs>_obs` that later statements observed in
# place of `y` (snag `scan-inside-call-2ea17cef`).
_bind!(x::SubModel, value::StanExpr{Symbol}, local_name) = begin
    aliased = _submodel_alias(x, value, local_name)
    aliased === nothing || return _set_aliased!(x, aliased, type(value))
    _check_submodel_name(x, local_name)
    parent_name = supname(x, local_name)
    _bind!(parent(x), StanExpr(parent_name, type(value)), parent_name)
    setindex!(locals(x), getindex(parent(x), parent_name), local_name)
end
# What a submodel binds must not take over another value of the same flattened name: `z` of `u ~ sub(…)` is
# `u_z`, and with a `u_z ~ …` beside the call, both drew one variable. `taken` has what the model held before
# the call. The bodies around it say what they bind later.
_check_submodel_name(::StanModel, local_name) = nothing
_check_submodel_name(x::SubModel, local_name) = begin
    local_name isa Symbol && !(local_name in keys(x)) || return nothing
    stored = _plate_global_name(x, local_name)
    clash, scope, n = stored in x.taken, x, local_name
    while !clash && scope isa SubModel
        scope, n = parent(scope), supname(scope, n)
        clash = n in _statement_names(scope)
    end
    clash && error("`", name(x), " ~ …` calls a submodel whose `", local_name, "` is stored as `", stored,
        "`, and the model has another `", stored, "`. Rename one of them.")
end
# What a loop of a submodel that `x` has called stored is at the root only. A value of `x` itself must not
# take it over.
_check_own_name(x::SubModel, local_name) = begin
    local_name isa Symbol && !(local_name in keys(x)) || return nothing
    stored, start, root = _plate_global_name(x, local_name), _names_start(parent(x), name(x)), _plate_root_info(x)
    stored in keys(root) && get(_trace_field(root, :stored_by, (;)), stored, start) != start &&
        !_is_own_storage(stored, start; root) &&
        error("`", name(x), " ~ …` calls a submodel that stores two values as `", stored, "`. One is its `", local_name,
            "`. The other can come from a submodel: the `z` of `r ~ sub(…)` is stored as `r_z`. Rename one of them.")
    nothing
end
_note_stored!(_, ::StanModel) = nothing
_note_stored!(stored, info::SubModel) = begin
    context = _trace_context(info)
    context === nothing || (context.stored_by[stored] = _names_start(parent(info), name(info)))
    nothing
end
# Whether the value `name` of a model or submodel is the `z` of one that it calls, as `r_z` for `r ~ sub(…)`. If
# `sub` computes it, or has it as data, its own `r_z ~ …` would observe it.
_is_from_submodel(name, info) = false
_is_from_submodel(name, info::Union{StanModel,SubModel}) = name isa Symbol && name in keys(info) && begin
    stored, context = _plate_global_name(info, name), _trace_context(info)
    # A name that stands for an argument has no value of its own.
    context !== nothing && haskey(context.stored_by, stored) && info[name] isa StanExpr && expr(info[name]) === stored &&
        context.stored_by[stored] != _own_start(info)
end
_own_start(::StanModel) = nothing
_own_start(x::SubModel) = _names_start(parent(x), name(x))
# True when `value` re-types a local that holds a caller expression rather
# than a flattened binding of this submodel.
_is_expression_alias(x::SubModel, value, local_name) = begin
    value isa StanExpr && !(expr(value) isa Symbol) || return false
    current = get(locals(x), local_name, nothing)
    current isa StanExpr && !(expr(current) isa Symbol) || return false
    !(supname(x, local_name) in keys(parent(x))) || _plate_global_name(x, local_name) in x.taken
end
# The root name `local_name` aliases when `value` re-types that alias, else `nothing`.
_submodel_alias(x::SubModel, value::StanExpr{Symbol}, local_name) = begin
    local_name isa Symbol || return nothing
    current = get(locals(x), local_name, nothing)
    (current isa StanExpr{Symbol} && expr(current) === expr(value)) || return nothing
    target = expr(value)
    target === _plate_global_name(x, local_name) && return nothing   # its own flattened name
    target in keys(_plate_root_info(x)) ? target : nothing
end
_set_aliased!(x::SubModel, target::Symbol, T) = begin
    root = _plate_root_info(x)
    root[target] = StanExpr(target, T)
    scope = x
    while scope isa SubModel
        for k in collect(keys(locals(scope)))
            v = locals(scope)[k]
            v isa StanExpr{Symbol} && expr(v) === target && (locals(scope)[k] = root[target])
        end
        scope = parent(scope)
    end
    root[target]
end
Base.keys(x::SubModel) = keys(locals(x))
# Compiler-owned loops temporarily register their index in whichever scope is
# tracing the body.  Remove both views when that scope is a flattened submodel.
Base.pop!(x::SubModel, local_name) = begin
    value = pop!(locals(x), local_name)
    pop!(parent(x), supname(x, local_name))
    value
end
supname(x::SubModel, post) = Symbol(name(x), "_", post)
supvalue(x::SubModel, value) = value
supvalue(x::SubModel, value::StanExpr{Symbol}) = StanExpr(supname(x, expr(value)), type(value))
expr(x::StanExpr) = x.expr
type(x::StanExpr) = x.type
type(x::Function) = StanType(types.func{typeof(x)}; qual=:data)
remake(x::StanExpr; kwargs...) = StanExpr(expr(x), remake(type(x); kwargs...))
weak_remake(x::StanExpr; kwargs...) = StanExpr(expr(x), weak_remake(type(x); kwargs...))
center_type(x::StanExpr) = center_type(type(x))
center_type(::StanType{T}) where {T} = T
stan_size(x::StanExpr) = stan_size(type(x))
stan_size(x::StanType) = x.size
stan_size(x, i) = stan_size(x)[i]
stan_ndim(x) = length(stan_size(x))
info(x::StanType) = x.info
remake(x::StanType, args...; kwargs...) = StanType(center_type(x), args, info(x); kwargs...)
remake(x::StanType; kwargs...) = StanType(center_type(x), stan_size(x), info(x); kwargs...)
weak_remake(x::StanType; kwargs...) = StanType(center_type(x), stan_size(x), info(x); kwargs..., info(x)...)
name(::StanBlock{N}) where {N} = replace(string(N), "_"=>" ")
content(x::StanBlock) = x.content

FunctionsBlock = StanBlock{:functions}
DataBlock = StanBlock{:data}
TransformedDataBlock = StanBlock{:transformed_data}
ParametersBlock = StanBlock{:parameters}
TransformedParametersBlock = StanBlock{:transformed_parameters}
ModelBlock = StanBlock{:model}
GeneratedQuantitiesBlock = StanBlock{:generated_quantities}
remake(x::StanBlock{N}, c) where {N} = StanBlock(N, c)

head(x::CanonicalExpr) = x.head
head(::CanonicalExprV{H}) where {H} = H
Base.@nospecializeinfer remake(@nospecialize(x::CanonicalExpr), @nospecialize(args...); kwargs...) = CanonicalExpr(head(x), args...; kwargs...)

StanModel(name=gensym("stan_model")) = StanModel(
    (;name, _trace_context=TraceContext()),
    OrderedDict(),
    (;
        functions=StanBlock(:functions,OrderedDict()),
        data=StanBlock(:data,OrderedDict()),
        transformed_data=StanBlock(:transformed_data),
        parameters=StanBlock(:parameters,OrderedDict()),
        transformed_parameters=StanBlock(:transformed_parameters),
        model=StanBlock(:model),
        generated_quantities=StanBlock(:generated_quantities)
    ),
)
replace_name(x::Expr) = replace_name(canonical(x))
replace_name(x::Union{SamplingExpr,AssignmentExpr}) = _replace_key(x.args[1])
replace_name(x::DeclExpr) = _replace_key(x)
# A docstring in front of a statement does not change what it defines.
replace_name(x::DocumentExpr) = replace_name(x.args[2])
replace_name(::ReturnExpr) = RV_NAME
replace_name(::Any) = missing
# A statement's replacement KEY is what its LHS *names*, so a typed LHS keys on
# the bare name: `beta::vector[k] ~ normal(…)` must override the base's
# `beta ~ std_normal(…)`, which is the whole point of a `Base.merge` splice
# (swap one statement's distribution, keep the rest). Keying on the whole
# `DeclExpr` made those two look like different statements — the override was
# appended instead of replacing, and the leftover key then reached a
# `Symbol`-only lookup as a bare `MethodError`.
# Snag `slicmodel-value-8e7afcdb`, reported by BayesianRegressionModels.
_replace_key(x) = x
_replace_key(x::DeclExpr) = x.args[1]
# Where a statement's LHS sits in its RAW AST: `x ~ rhs` parses to
# `Expr(:call, :~, lhs, rhs)`, `x = rhs` to `Expr(:(=), lhs, rhs)`. `0` means
# "not a shape whose LHS we rewrite" (a `return`, or anything unrecognised).
_lhs_position(x::Expr) =
    _is_tilde_stmt(x) ? 2 :
    Meta.isexpr(x, :(=), 2) ? 1 : 0
_lhs_position(x) = 0
# An override's LHS declares; OMITTING a declaration means "unchanged", not
# "cleared". So when a spliced statement's LHS is a bare name and the base
# statement it replaces DECLARED that name (`rho :: vector[n_axes] ~ …`), the
# override supplies the RHS and the base supplies the declaration.
#
# Replacing the statement wholesale instead dropped the type and size, which
# does not fail — it silently RESCOPES the parameter (`rho` becomes a scalar)
# into a well-formed but different model, and the mismatch surfaces passes
# later in whatever first consumes the wrong shape, naming neither the
# parameter nor the merge. Swapping one statement's distribution while keeping
# its declaration is the whole point of the splice surface, so it must not
# require every caller to know and repeat each sub-model's declared form.
#
# An override that WANTS a different declaration still writes its own
# (`rho :: real ~ …`), so nothing becomes inexpressible.
# Snag `merge-plain-over-f228c5b2`, reported by BayesianRegressionModels.
#
# The same holds for a docstring: an override without one keeps the base's.
_replace_statement(base, override) = begin
    statement = _inherit_lhs_decl(_undocumented(base), _undocumented(override))
    documented = _is_doc_macrocall(override) ? override : _is_doc_macrocall(base) ? base : nothing
    documented === nothing ? statement : _document_as(documented, statement)
end
_document_as(documented::Expr, statement) = Expr(:macrocall, documented.args[1:end-1]...,
    _is_doc_macrocall(documented.args[end]) ? _document_as(documented.args[end], statement) : statement)
_inherit_lhs_decl(base::Expr, override::Expr) = begin
    bi, oi = _lhs_position(base), _lhs_position(override)
    oi == 0 && return override
    declaration = Meta.isexpr(base, :(::), 2) ? base :
        bi == 0 ? nothing : base.args[bi]
    Meta.isexpr(declaration, :(::), 2) || return override
    Meta.isexpr(override.args[oi], :(::)) && return override
    out = copy(override)
    out.args[oi] = declaration
    out
end
_inherit_lhs_decl(_base, override) = override
# Only whole names have a safe insertion point before their first use. An
# unmatched element is not a replacement of its vector's declaration/prior:
# inserting it can double-count a density, lose bounds, or leave RNG holes.
# Exact indexed statement replacements have already been consumed below.
_check_splice_insertion(::Symbol, _raw) = nothing
_check_splice_insertion(_key, raw) = throw(ArgumentError(
    "Base.merge(submodel, …): cannot insert a spliced statement with an unmatched " *
    "non-Symbol LHS: `" * sprint(print, raw) * "`. Indexed overrides require an " *
    "existing statement with exactly the same LHS; they do not replace a whole " *
    "vector prior or transfer element bounds to its declaration. For heterogeneous " *
    "vector priors, replace the whole name with a custom @lpxf family, declare its " *
    "support with StanBlocks.autokwargs, and provide its sized _rng companion."
))
top_replace_components(x::Expr; rep::OrderedDict) = begin
    @assert x.head == :block "top_replace_components expects a `begin ... end` block, got `$x` (head `$(x.head)`)."
    args = []
    for arg in x.args
        override = pop!(rep, replace_name(arg), nothing)
        push!(args, isnothing(override) ? arg : _replace_statement(arg, override))
    end
    for (key, raw) in rep
        _check_splice_insertion(key, raw)
    end
    i = 1
    while i <= length(args)
        for key in keys(rep)
            key in _syntax_names(args[i]) || continue
            insert!(args, i, pop!(rep, key))
            i -= 1
            break
        end
        i += 1
    end
    append!(args, values(rep))
    Expr(:block, args...)
end
# `Base.merge(submodel, stmts..., fixed::NamedTuple)` — model composition:
#
# - statement arguments override body statements whose LHS-name matches and
#   append the rest;
# - NamedTuple arguments FIX their names: matching sampling/assignment
#   statements are removed and the supplied values become model data.
#
# Fixed bindings are applied after all statement splices, independent of their
# argument position. This makes the mixed form unambiguous: in
# `Base.merge(model, :(x ~ prior()), (; x=value))`, the explicit value wins and
# `x ~ prior()` does not survive as a likelihood contribution.
#
# This REPLACES the old positional-call splice (`submodel(quote … end)`); a
# positional sub-model call now errors loudly (see the call operator below).
# Flatten into one erased buffer: a vcat fold copies the accumulated statements
# at every step, and specializing on each statement tuple adds compiler work.
Base.@nospecializeinfer _unblock_into!(out::Vector{Any}, @nospecialize(x)) = begin
    if x isa BlockExpr || (x isa Expr && x.head === :block)
        for arg in x.args
            _unblock_into!(out, arg)
        end
    elseif !(x isa LineNumberNode)
        push!(out, x)
    end
    out
end
unblock(x::BlockExpr) = _unblock_into!(Any[], x)
unblock(x::Expr) = x.head === :block ? _unblock_into!(Any[], x) : [x]
unblock(x::LineNumberNode) = []
unblock(x) = [x]
# Canonicalise ONLY to derive the replacement key and to validate the statement
# shape — splice the argument through UNCHANGED. A `@slic` body is raw Julia AST,
# so canonicalising the overrides used to leave `model(merged)` a MIXED tree, and
# `show` on a `CanonicalExpr` is the *Stan* emitter (§R8): it assumes every node
# has already been traced. Printing a spliced body to inspect it therefore died in
# the emitter (`MethodError: no method matching type(::Symbol)`, show.jl's
# `DeclExpr` method) — and making that emitter tolerate untraced nodes would hide
# a genuine compiler bug, so the body is kept raw instead. `forward!(::SlicModel)`
# canonicalises the whole body anyway, so nothing downstream loses information.
# Snag `slicmodel-value-8e7afcdb`, reported by BayesianRegressionModels.
_check_splice_stmt(raw, ::Union{SamplingExpr,AssignmentExpr,ReturnExpr}) = raw
_check_splice_stmt(raw, x::DocumentExpr) = _check_splice_stmt(raw, x.args[2])
_check_splice_stmt(raw, _canonical) = error(
    "Base.merge(submodel, …): every spliced statement must be a sampling (`x ~ …`), ",
    "an assignment (`x = …`) or a `return …`; got `", raw, "`."
)
_splice_body(x::SlicModel, args...) = begin
    rep = OrderedDict{Any,Any}()
    statements = Any[]
    for arg in args
        _unblock_into!(statements, arg)
    end
    for raw in statements
        c = canonical(raw)
        _check_splice_stmt(raw, c)
        rep[replace_name(c)] = raw
    end
    top_replace_components(model(x); rep)
end
_without_fixed_components(x::Expr, fixed_names) = begin
    @assert x.head == :block "_without_fixed_components expects a `begin ... end` block, got `$x` (head `$(x.head)`)."
    Expr(:block, filter(x.args) do arg
        key = replace_name(arg)
        ismissing(key) || !(key in fixed_names)
    end...)
end
_merge_parts(args) = begin
    stmts = Any[]
    fixed = NamedTuple()
    for arg in args
        if arg isa NamedTuple
            fixed = merge(fixed, arg)
        else
            push!(stmts, arg)
        end
    end
    stmts, fixed
end
# A `SlicModel` argument contributes its whole self: its body statements splice
# like any other override/append override, and its bound data merges into the
# result's data. That data does NOT go through the `fixed` path — a `fixed` name
# has its defining statement REMOVED (fixing a parameter to a value), but a
# merged model's data names are OBSERVATIONS whose likelihood statements must
# survive the merge. `docstring` is model metadata carried inside `data`, not a
# data binding, so it is dropped (the base model `x` keeps its own).
_model_data_only(x::SlicModel) = (;
    (k => v for (k, v) in pairs(data(x)) if k !== :docstring)...
)
# Check the final bindings, including merges with several model overlays.
# A later model can repeat an input unchanged. A fixed value always wins.
_check_derived_merge(derived, x, args, fixed) = begin
    isempty(derived) && return nothing
    owner = Dict{Symbol,Int}()
    for (i, arg) in pairs(args)
        arg isa SlicModel || continue
        for key in keys(data(arg))
            key === :docstring || (owner[key] = i)
        end
    end
    _check_derivations(derived, "`Base.merge(model, …)`") do name, source
        haskey(fixed, name) && return false
        haskey(fixed, source) && return true
        i, j = get(owner, name, 0), get(owner, source, 0)
        j <= i && return false
        original = data(i == 0 ? x : args[i])
        !haskey(original, source) || !isequal(original[source], data(args[j])[source])
    end
end
# `Base.merge(base, overlays...)` — model composition. Each overlay is one of:
#
# - a statement AST (`:(x ~ …)`, `quote … end`): overrides the base statement
#   whose LHS-name matches and appends the rest;
# - a `NamedTuple`: FIXES its names — matching sampling/assignment statements are
#   removed and the supplied values become model data;
# - another `SlicModel`: its body statements splice as above, and its bound data
#   merges in as data bindings (NOT fixed — its likelihoods survive).
#
# Fixed bindings are applied after all statement splices, independent of argument
# position, so the mixed form stays unambiguous: in `Base.merge(model, :(x ~
# prior()), (; x=value))` the explicit value wins and `x ~ prior()` does not
# survive as a likelihood contribution.
Base.merge(x::SlicModel, args...) = begin
    model_data = NamedTuple()
    observations = Tuple(x.observations)
    derived = x.derived
    rebound = x.rebound
    parts = Any[]
    for arg in args
        if arg isa SlicModel
            append!(parts, unblock(model(arg)))
            model_data = merge(model_data, _model_data_only(arg))
            observations = Tuple(union(observations, arg.observations))
            derived = _merge_derived(derived, arg.derived)
            rebound = Tuple(union(rebound, arg.rebound))
        else
            push!(parts, arg)
        end
    end
    stmts, fixed = _merge_parts(parts)
    _check_derived_merge(derived, x, args, fixed)
    body = _splice_body(x, stmts...)
    merged_data = merge(data(x), pairs(model_data))
    # A fixed name's defining statement is REMOVED, so the observation ceases
    # to exist as a statement — drop it from the declaration (which tracks
    # statements, not bindings). A merely BOUND observation keeps its
    # statement, so re-data preserves the declaration verbatim instead.
    observations = Tuple(o for o in observations if !(o in keys(fixed)))
    if !isempty(fixed)
        body = _without_fixed_components(body, keys(fixed))
        merged_data = merge(merged_data, pairs(fixed))
    end
    SlicModel(x; body, data=merged_data, observations, derived, rebound)
end

_submodel_positional_error(args...) = error(
    "A @slic sub-model was called with positional argument(s). ",
    "Data inputs are KEYWORD arguments (`submodel(; X=X)`); statement-splice overrides ",
    "now use `Base.merge(submodel, stmts...)` (e.g. `Base.merge(base, quote … end)`); and ",
    "positional scalar inputs require a named sub-model function declared with `@slic f(args...) = …`."
)
# A rebind. It refuses to replace data that other bound data was computed
# from without that data (`_check_derived_rebind`), and records each name so
# the trace of the result can refuse one it never reads (`_check_rebind_keys`).
(x::SlicModel)(; kwargs...) = begin
    _check_derived_rebind(x.derived, keys(kwargs))
    SlicModel(x; data=merge(data(x), kwargs), rebound=Tuple(union(x.rebound, keys(kwargs))))
end
# Binding a child call's arguments is composition. Only an explicit call
# from Julia rebinds the top-level model.
_call_submodel(x::SlicModel; kwargs...) = SlicModel(x; data=merge(data(x), kwargs))
_call_submodel(x, args...; kwargs...) = x(args...; kwargs...)
(x::SlicModel)(arg, args...; kwargs...) = _submodel_positional_error(arg, args...)

# The four constraint keys a StanType carries in its `info` alongside its size.
# One tuple, because four sites need the same set — `constraints` (show.jl), the
# descriptor projection, and the two places user kwargs get folded into a
# declared type (`autotype`, and forward.jl's typed-LHS sampling path).
const CONSTRAINT_KEYS = (:lower, :upper, :offset, :multiplier)
const BOUND_KEYS  = (:lower, :upper)
const AFFINE_KEYS = (:offset, :multiplier)

# Stan's declaration grammar admits a BOUND pair (`lower`/`upper`) or an AFFINE
# pair (`offset`/`multiplier`) — never both. `real<lower=0, multiplier=s> x;` is
# a stanc SYNTAX error, so left to reach the emitter it surfaces as an
# unattributed parse failure on generated source the author never wrote, with no
# line that corresponds to anything in the `@slic` block. Reject it at trace
# time, where the kwarg still has a name and a model to point at.
#
# `implied` names the keys that came from the distribution rather than the
# author (`exponential`→`lower=0`, `beta`→`[0,1]`): `tau ~ exponential(1.;
# multiplier=s)` is a genuine collision, but blaming the author for a `lower=`
# they never wrote is the confusing half, so say where it came from.
_check_constraint_combination(name, cons; implied=()) = begin
    bounds = filter(in(BOUND_KEYS), keys(cons))
    affine = filter(in(AFFINE_KEYS), keys(cons))
    (isempty(bounds) || isempty(affine)) && return cons
    src(k) = k in implied ? "`$k=` (implied by the distribution)" : "`$k=`"
    where = name === nothing ? "" : " on `$name`"
    error(
        "Stan cannot combine a bound with an affine transform in one declaration",
        where, ": ", join(map(src, bounds), " and "), " cannot be used together ",
        "with ", join(map(src, affine), " and "), ". Stan applies `offset`/",
        "`multiplier` to an UNBOUNDED parameter; a bounded one is already ",
        "reparameterised by its own transform. Drop the affine pair, or declare ",
        "the parameter unbounded and enforce the bound in the model."
    )
end

# A custom distribution's `autokwargs` method runs as ordinary Julia, outside
# the SLIC forward pass. Literal vector bounds therefore arrive here as runtime
# vectors / `adjoint(vector)` wrappers (or, for callers constructing syntax,
# bare `Expr(:vect, ...)`) rather than as typed `StanExpr`s. Preserve them as
# native Stan VECTOR expressions before the constraint is stored in a
# `StanType`: leaving the Julia carrier raw makes `fetch_data!` reject it, while
# printing a raw `Expr(:vect, ...)` would use Stan's ARRAY-literal spelling.
_constraint_value(x) = x
_constraint_vector_literal(xs) = begin
    vect = CanonicalExpr(:vect, xs...)
    # These entries are numeric literals, so the bound is data even though it
    # was constructed outside the forward pass that normally qualifies it.
    StanExpr(vect, remake(tracetype(vect); qual=:data))
end
_constraint_value(x::AbstractVector{<:Real}) = _constraint_vector_literal(x)
_constraint_value(x::AbstractMatrix{<:Real}) = begin
    p = parent(x)
    p isa AbstractVector && size(x) == (1, length(p)) ?
        _constraint_vector_literal(p) : x
end
_constraint_value(x::Expr) =
    x.head === :vect && all(a -> a isa Real, x.args) ?
        _constraint_vector_literal(x.args) : x

# Project a kwarg bag onto the constraint keys, normalising literal vector
# expressions and validating the combination. Both folding sites call this, so
# inferred and explicitly typed sampling declarations cannot drift.
_fold_constraints(name, kw; implied=()) = _check_constraint_combination(
    name, (;[key => _constraint_value(kw[key]) for key in CONSTRAINT_KEYS if key in keys(kw)]...); implied
)

qual(x) = :data
qual(x::StanExpr) = qual(type(x))
qual(x::StanType) = get(info(x), :qual, :undefined)
_is_fresh_decl(x::StanExpr) = get(info(type(x)), :fresh_decl, false)
_decl_role(x::StanExpr) = get(info(type(x)), :decl_role, :none)
_decl_role(x::StanType) = get(info(x), :decl_role, :none)
# A fresh declaration that its indexed fills define: its qualifier is promoted
# across every fill (forward.jl `forward!(::AssignmentExpr)`).
_is_fill_target(x::StanExpr) = _is_fresh_decl(x) && _decl_role(x) === :fill
lqual(x) = :undefined
lqual(x::StanExpr) = lqual(type(x))
lqual(x::StanType) = get(info(x), :lqual, :undefined) 
cqual(x) = qual(x) == :data ? :d : lqual(x) == :undefined ? :g : :p
getvalue(x::StanExpr) = getvalue(type(x))
getvalue(x::StanType) = get(info(x), :value, missing)
getvalue(x::DocumentExpr) = getvalue(x.args[2])
hasvalue(x::StanExpr) = !ismissing(getvalue(x))
hasvalue(x::StanType) = !ismissing(getvalue(x))
Base.@nospecializeinfer cv(@nospecialize(x)) = false
cv(x::StanExpr) = cv(type(x))
cv(x::StanType) = get(info(x), :cv, false) || any(cv, stan_size(x))

# Generic fallback. The one non-native value we accept is a Tables.jl source (a
# `DataFrame`, a row/column table, …). Tables.jl is an INTERFACE package (traits
# + generic access, no shared supertype), so there is nothing to dispatch on —
# the idiomatic consumer check is the `Tables.istable` trait. It lives here in
# the generic fallback, so every more-specific value (Integer, vectors,
# NamedTuple, the ragged carrier) still dispatches natively and only a
# genuinely-unknown value reaches the trait check; a non-table still errors.
stan_type(expr, value; kwargs...) =
    Tables.istable(value) ? _table_stan_type(expr, value; kwargs...) :
    error("Do not know how to handle `stan_type($expr, $value)`")

# A table is special: all its columns share ONE length (the row count). So it
# ingests as a single `ntup` whose fields are the columns, ALL keyed off one
# shared row-count size `<name>_nrow` — never independent per-column sizes. Each
# column reuses the ordinary column ingest (`stan_type(col)`: float→`vector`,
# int→`array[] int`, with the right qual) with only its size swapped to the
# shared `nrow`, so the column→Stan-type mapping stays single-sourced. Columns
# are addressed by name in the body (`df.age`) via the existing ntup field access.
_table_column_type(name, col, nrow) = remake(stan_type(name, col), nrow)
_table_stan_type(expr, tbl; kwargs...) = begin
    cols = Tables.columntable(tbl)   # NamedTuple of columns, equal-length by the Tables contract
    isempty(cols) && error("StanBlocks: table `$expr` has no columns; nothing to ingest.")
    nrow = stan_expr(Symbol(expr, "_nrow"), length(first(cols)))
    arg_types = (; (name => _table_column_type(Symbol(expr, "_", name), col, nrow)
                    for (name, col) in pairs(cols))...)
    StanType(types.ntup, tuple(); arg_types, value=cols, kwargs...)
end
stan_type(expr, value::Integer; kwargs...) = StanType(types.int; value, kwargs..., qual=:data)
# A values-free mark changes which program the model is, so it is bound where
# the model is traced, never ingested as data (re-binding a traced model, a
# submodel keyword, a fixed merge value).
stan_type(expr, value::CVMark; kwargs...) = error(
    "`", expr, " = ", value, "` marks an observation with no values; it cannot be data. ",
    "Bind it on the `SlicModel` being compiled (`m(; ", value.name, " = maybecv(:", value.name,
    "))`, then trace it), not on a traced model or inside a submodel.")
stan_type(expr, value::AbstractFloat; kwargs...) = StanType(types.real; value, kwargs...)
stan_type(expr, value::AbstractVector{<:Real}; kwargs...) = StanType(
    types.vector,
    stan_expr.((Symbol(expr, "_n"), ), size(value));
    value, kwargs...
)
# Bottom-eltype vectors overlap the integer and ragged methods. Preserve the
# integer-array dispatch they had before ragged ingestion was introduced.
stan_type(expr, value::AbstractVector{Union{}}; kwargs...) = begin
    isempty(value) || throw(ArgumentError("Bottom-eltype data vector `$expr` must be empty; supply defined numeric values for a nonempty input."))
    _integer_vector_stan_type(expr, value; kwargs...)
end
stan_type(expr, value::AbstractMatrix{<:Real}; kwargs...) = StanType(
    types.matrix,
    stan_expr.((Symbol(expr, "_m"), Symbol(expr, "_n"), ), size(value));
    value, kwargs...
)
_integer_vector_stan_type(expr, value, element=types.int; kwargs...) = StanType(
    element,
    stan_expr.((Symbol(expr, "_n"), ), size(value));
    value, kwargs..., qual=:data
)
stan_type(expr, value::AbstractVector{Bool}; kwargs...) = _integer_vector_stan_type(expr, value, types.bool; kwargs...)
stan_type(expr, value::AbstractVector{<:Integer}; kwargs...) = _integer_vector_stan_type(expr, value; kwargs...)
stan_type(expr, value::AbstractMatrix{<:Integer}; kwargs...) = StanType(
    _integer_element(value),
    stan_expr.((Symbol(expr, "_m"), Symbol(expr, "_n"), ), size(value));
    value, kwargs..., qual=:data
)
# A column of Boolean data is a mask (`x[flags[:, 1]]`), so an array keeps its element type.
_integer_element(::AbstractArray{<:Integer}) = types.int
_integer_element(::AbstractArray{Bool}) = types.bool
# A rank-3+ array is the equal-rank container: a real one is
# `matrix[d1, …, dN]`, whose final two dimensions are the native matrix and
# every leading one a Stan array prefix (`array[A_d1] matrix[A_d2, A_d3] A;`) —
# the reading a `@deffun` `matrix[K, N, J]` annotation and its Julia method's
# equal-rank dense array already share, so `A[i, j, k]` names one element on
# every target. An integer one is `array[d1, …, dN] int`. Vectors and matrices
# keep their more specific methods above.
_array_sizes(expr, value) = begin
    ndims(value) == 0 && throw(ArgumentError(
        "Data `$expr` is a zero-dimensional array; pass its element `$expr[]` as a scalar."))
    stan_expr.(ntuple(i -> Symbol(expr, "_d", i), ndims(value)), size(value))
end
stan_type(expr, value::AbstractArray{<:Real}; kwargs...) =
    StanType(types.matrix, _array_sizes(expr, value); value, kwargs...)
stan_type(expr, value::AbstractArray{<:Integer}; kwargs...) =
    StanType(_integer_element(value), _array_sizes(expr, value); value, kwargs..., qual=:data)
# String literals — used as messages for `reject` / `print`. The
# `value` carries the raw text; the rendered form quotes it.
stan_type(expr, value::AbstractString; kwargs...) = StanType(types.anything; value, kwargs..., qual=:data)
stan_type(expr, value::Function; kwargs...) = StanType(types.func{typeof(value)}; value, qual=:data, kwargs...)
# A tuple's value is its components' INGESTED values, not the caller's: a field
# that ingests to another representation (a ragged vector-of-vectors becomes
# `(mem, ends)`) must reach `prepare_for_stan` in the layout the Stan tuple
# declares, as it does at top level. Keeping the raw value made NamedTuple data
# with a ragged field unencodable.
stan_type(expr, value::Tuple; kwargs...) = begin
    arg_types = ntuple(i->stan_type(Symbol(expr, "_", i), value[i]), length(value))
    StanType(types.tup, tuple(); arg_types, value=map(getvalue, arg_types), kwargs...)
end
stan_type(expr, value::NamedTuple; kwargs...) = begin
    arg_types = (;[key=>stan_type(Symbol(expr, "_", key), val) for (key, val) in pairs(value)]...)
    StanType(types.ntup, tuple(); arg_types, value=map(getvalue, arg_types), kwargs...)
end
# The groups of `x`, flattened column-major into one fresh `Vector{T}`, in one
# pass over its elements. `reduce(vcat, x; init)` is not Base's `reduce(vcat, x)`:
# the `init` selects the generic left fold, which copies everything so far at each
# group, 8·T·G²/2 bytes for G groups of T reals (snag `stan-descriptor-4e1c6bcb`).
_flat_groups(::Type{T}, x) where {T} = begin
    mem = sizehint!(T[], sum(length, x; init=0))
    for group in x
        append!(mem, vec(group))
    end
    mem
end
"""
Encode a vector of real-valued subvectors as a ragged vector: a `NamedTuple` with
`mem::Vector` (concatenation of all subvectors) and `ends::Vector{Int}` (inclusive
1-based end indices of each subvector in `mem`).

Passing a `Vector{<:AbstractVector{<:Real}}` directly as a data kwarg to a `SlicModel`
applies this transformation automatically.
"""
to_ragged(x::AbstractVector{<:AbstractVector{T}}) where {T<:Real} = (;
    mem=_flat_groups(T, x),
    ends=cumsum(length.(x)),
)
"""
Encode a vector of matrices as a ragged matrix: a `NamedTuple` with
`mem::Vector` (each matrix flattened column-major, concatenated), `ends::Vector{Int}`
(inclusive 1-based end index of each matrix in `mem`), and `rows`/`cols::Vector{Int}`
(each matrix's size). Integer matrices keep integer memory, as a dense
`Matrix{<:Integer}` is `array[m, n] int` and a ragged `Vector{Vector{Int}}` keeps its
integer `mem`; the g-th group is then an `array[rows[g], cols[g]] int`, not a real
`matrix` (snag `pass-a-vector-ma-b68fc7c9`). `Bool` memory stays `Bool`, so that a column
of a group is a mask; Stan gets it as 0 and 1.

Passing a `Vector{<:AbstractMatrix{<:Real}}` directly as a data kwarg to a `SlicModel`
applies this transformation automatically.
"""
to_ragged(x::AbstractVector{<:AbstractMatrix{T}}) where {T<:Real} = (;
    mem=_flat_groups(_ragged_matrix_eltype(T), x),
    ends=cumsum(length.(x)),
    rows=Int[size(m, 1) for m in x],
    cols=Int[size(m, 2) for m in x],
)
"""
Encode a vector of vectors of real-valued subvectors (two ragged levels) as a nested
ragged vector: a `NamedTuple` with `mem::Vector` (every innermost subvector,
concatenated), `ends::Vector{Int}` (the inclusive 1-based end of each innermost
subvector in `mem`) and `groups::Vector{Int}` (the inclusive end of each outer group,
counted in innermost subvectors). Integer subvectors keep integer memory.

Passing a `Vector{<:AbstractVector{<:AbstractVector{<:Real}}}` directly as a data
kwarg to a `SlicModel` applies this transformation automatically.
"""
to_ragged(x::AbstractVector{<:AbstractVector{<:AbstractVector{T}}}) where {T<:Real} = (;
    mem=_flat_groups(T, Iterators.flatten(x)),
    ends=cumsum(Int[length(v) for group in x for v in group]),
    groups=cumsum(Int[length(group) for group in x]),
)
_ragged_matrix_eltype(::Type{T}) where {T<:Real} = float(T)
_ragged_matrix_eltype(::Type{T}) where {T<:Integer} = promote_type(T, Int)
_ragged_matrix_eltype(::Type{Bool}) = Bool
# `stan_type(expr, ::AbstractVector{<:AbstractVector{<:Real}})` and its matrix twin —
# ragged DATA ingest — live in `builtin.jl` (after `RaggedVector`/`RaggedMatrix` are
# defined), minting a nominal `RaggedVector`/`RaggedMatrix` so ragged data is a
# first-class indexable container everywhere (decision
# 2026-07-17T00-14-01-598-1g0cf6y, approach B). `to_ragged` stays here.
