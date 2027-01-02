# --- Recognising raw syntax --------------------------------------------------
#
# Model bodies are inspected as raw `Expr`s before they are canonicalised: by the
# annotated-loop pre-pass, missing-data rewrites, `merge`, `laplace_marginal`, and
# the definition macros. What counts as a sampling statement, a documented
# statement or a reserved macro is decided here only.

# The name a callee or macro head spells: `f`, `Module.f`, or the `GlobalRef` that
# macro expansion leaves. `nothing` for any other expression.
_syntax_name(x::Symbol) = x
_syntax_name(x::GlobalRef) = x.name
_syntax_name(x) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode ? x.args[2].value : nothing

_is_macrocall(x, name::Symbol) = Meta.isexpr(x, :macrocall) && _syntax_name(x.args[1]) === name

# A docstring on a statement or definition. `"""…"""` before an expression parses
# to a `GlobalRef(Core, @doc)` call; `@doc "…" x` may also be written out.
_is_doc_macrocall(x) = _is_macrocall(x, Symbol("@doc"))
# The statement itself, without its docstrings.
_undocumented(s) = _is_doc_macrocall(s) ? _undocumented(s.args[end]) : s

# `:plate` for `@plate for … end`, `:scan` for `@scan begin … end`, else `nothing`.
# The two are reserved (`_SLIC_RESERVED_MACROS`), so `slic_macroexpand` keeps them
# for the inliner, which needs the raw loop.
_annotated_loop(s) =
    _is_macrocall(s, Symbol("@plate")) ? :plate : _is_macrocall(s, Symbol("@scan")) ? :scan : nothing

# `lhs ~ rhs` parses to `Expr(:call, :~, lhs, rhs)`.
_is_tilde_stmt(s) = Meta.isexpr(s, :call, 3) && s.args[1] === :~
# `f.(args...)` parses to `Expr(:., f, Expr(:tuple, args...))`; a field access
# `x.name` has a `QuoteNode` there. A walk that renames reads visits the arguments
# of the first and only the object of the second.
_is_dotted_call(x) = Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple)
# `_held_or_own(sd, Main.sd, x)` is a call `sd(x)` where `sd` is a variable and also one's own function,
# and the text doesn't tell what the variable holds. If that is a function, the call means it. This is
# known when the statement is translated (`_decide_calls`), and when Julia runs it. `sd.(x)` has the same form.
function _held_or_own end
_held_or_own_call(head, held, own, args) = begin
    is_options(a) = Meta.isexpr(a, :parameters)
    given = head === :call ? args : only(args).args
    given = (filter(is_options, given)..., held, own, filter(!is_options, given)...)
    head === :call ? Expr(:call, _held_or_own, given...) : Expr(:., _held_or_own, Expr(:tuple, given...))
end
_is_held_or_own(x) = false
_is_held_or_own(x::Expr) = (x.head === :call || _is_dotted_call(x)) && x.args[1] === _held_or_own
# Its variable, one's own function, and what makes the call of one of them.
_held_or_own_parts(x::Expr) = begin
    given = x.head === :call ? x.args[2:end] : x.args[2].args
    options = filter(a -> Meta.isexpr(a, :parameters), given)
    held, own, args... = filter(a -> !Meta.isexpr(a, :parameters), given)
    held, own, f -> x.head === :call ? Expr(:call, f, options..., args...) : Expr(:., f, Expr(:tuple, options..., args...))
end
# The call as its author wrote it.
_written_calls(x) = x
_written_calls(x::Expr) = begin
    x = Expr(x.head, map(_written_calls, x.args)...)
    _is_held_or_own(x) || return x
    held, _, call = _held_or_own_parts(x)
    call(held)
end
# The two sides of a `lhs ~ rhs` or `lhs = rhs` statement. Any other statement has
# no left-hand side and is its own right-hand side.
_stmt_lhs(s) = _is_tilde_stmt(s) ? s.args[2] : Meta.isexpr(s, :(=)) ? s.args[1] : nothing
_stmt_rhs(s) = _is_tilde_stmt(s) ? s.args[3] : Meta.isexpr(s, :(=)) ? s.args[2] : s

# Parts of a left-hand side: without its type annotation (`x::T`), the array an
# element `x[i]` belongs to, and the name at the root of any nesting of the two.
_untyped_lhs(lhs) = Meta.isexpr(lhs, :(::)) ? lhs.args[1] : lhs
_ref_base(lhs) = Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? lhs.args[1] : nothing
_lhs_root(x::Symbol, through=(:(::), :ref)) = x
_lhs_root(x::Expr, through=(:(::), :ref)) = x.head in through ? _lhs_root(x.args[1], through) : nothing
_lhs_root(x, through=(:(::), :ref)) = nothing

# A type takes all of its sizes in one pair of brackets, an array's own before its
# element's: `vector[m, n]` is `m` vectors of length `n`. Every reader of a type splits
# it into a name and one list of sizes, so `vector[n][m]` was read as `vector[m]` and
# declared the wrong shape (todo `071c8e8`).
_check_type_brackets(T, name=nothing) = begin
    root, pairs = _written_calls(T), Vector{Any}[]
    while Meta.isexpr(root, :ref)
        pushfirst!(pairs, root.args[2:end])
        root = root.args[1]
    end
    length(pairs) > 1 || return nothing
    spell(pairs) = string(root, ("[" * join(sizes, ", ") * "]" for sizes in pairs)...)
    label = name === nothing ? "" : string(name, "::")
    error(
        "`", label, spell(pairs), "` has ", length(pairs), " pairs of brackets, but a type takes ",
        "all of its sizes in one. An array of `", spell(pairs[1:end-1]), "` puts its own sizes ",
        "first: write `", label, spell([reduce(vcat, reverse(pairs))]), "`."
    )
end
# The same for every `x::T` within `x`. In a body `(v[1])[n]` sizes the value `v[1]`, which
# is no type at all; `_decl_computed_type` (forward.jl) says so once it is traced.
_check_declared_brackets(x) = nothing
_check_declared_brackets(x::Expr) = begin
    if x.head === :(::)
        root = _lhs_root(x.args[end], (:ref,))
        root isa Symbol && !isdefined(types, root) ||
            _check_type_brackets(x.args[end], x.args[1:end-1]...)
    end
    foreach(_check_declared_brackets, x.args)
end

# The statements of a `begin … end` block; any other expression is one statement.
_block_statements(b) = Meta.isexpr(b, :block) ? b.args : Any[b]

# Every name raw syntax spells, whether it binds, reads or calls it. `refs` counts the
# names of `GlobalRef`s too, which macro expansion leaves for the names a macro writes.
_syntax_names(x, refs=false) = _syntax_names!(Set{Symbol}(), x, refs)
_syntax_names!(names, x, refs=false) = names
_syntax_names!(names, x::Symbol, refs=false) = push!(names, x)
_syntax_names!(names, x::GlobalRef, refs=false) = refs ? push!(names, x.name) : names
_syntax_names!(names, x::Expr, refs=false) = (foreach(a -> _syntax_names!(names, a, refs), x.args); names)
_syntax_names!(names, x::CanonicalExpr, refs=false) = begin
    foreach(a -> _syntax_names!(names, a, refs), x.args)
    foreach(a -> _syntax_names!(names, a, refs), values(x.kwargs))
    names
end

# The arguments a lambda's left side names: `x`, `(x, y)`, `(xs...)`.
_lambda_names(x) = Symbol[]
_lambda_names(x::Symbol) = Symbol[x]
_lambda_names(x::Expr) = x.head in (:tuple, :..., :(::), :parameters) ?
    reduce(vcat, map(_lambda_names, x.head === :(::) ? x.args[1:1] : x.args); init=Symbol[]) : Symbol[]
# The names that raw syntax reads from outside: all but those in `bound` and those that a
# closure, a loop or a comprehension in it binds. `calls` gets the ones it calls, and `held`
# those that stand in a closure, which is read where it is called.
_free_names!(reads, calls, x, bound, held=nothing) = nothing
_free_names!(reads, calls, x::Symbol, bound, held=nothing) = (x in bound || push!(reads, x); nothing)
_free_names!(reads, calls, x::Expr, bound, held=nothing) = begin
    recur(a, bound=bound) = _free_names!(reads, calls, a, bound, held)
    if x.head in (:quote, :inert)
    elseif x.head === :kw
        recur(x.args[2])
    elseif x.head === :-> && length(x.args) == 2
        inner = union(bound, _lambda_names(x.args[1]))
        recur(x.args[2], inner)
        held === nothing || _free_names!(held, held, x.args[2], inner)
    elseif x.head === :(::) && length(x.args) == 2
        # A declared type names no variable. Its sizes can, and so can a computed type.
        recur(x.args[1])
        type, sizes = Meta.isexpr(x.args[2], :ref) ? (x.args[2].args[1], x.args[2].args[2:end]) : (x.args[2], ())
        type isa Symbol || recur(type)
        foreach(a -> recur(a), sizes)
    elseif x.head in (:for, :generator)
        specs = x.head === :generator ? x.args[2:end] : Meta.isexpr(x.args[1], :block) ? x.args[1].args : x.args[1:1]
        inner = bound
        for s in specs
            Meta.isexpr(s, :(=), 2) || (recur(s, inner); continue)
            recur(s.args[2], inner)
            inner = union(inner, _lambda_names(s.args[1]))
        end
        recur(x.head === :for ? x.args[2] : x.args[1], inner)
    elseif x.head === :macrocall
        foreach(a -> recur(a), x.args[3:end])
    elseif x.head === :. && length(x.args) == 2 && !Meta.isexpr(x.args[2], :tuple)
        recur(x.args[1])
    elseif x.head === :tuple
        foreach(a -> recur(Meta.isexpr(a, :(=), 2) ? a.args[2] : a), x.args)
    elseif (x.head === :call || x.head === :.) && x.args[1] isa Symbol
        x.args[1] in bound || push!(calls, x.args[1])
        foreach(a -> recur(a), x.args[2:end])
    else
        foreach(a -> recur(a), x.args)
    end
    nothing
end

# How often syntax can read `name`. What a loop or a closure reads counts twice.
_read_count(name, x) = 0
_read_count(name, x::Symbol) = Int(x === name)
_read_count(name, x::Expr) = (x.head in (:for, :while, :generator, :->) ? 2 : 1) *
    sum(a -> _read_count(name, a), x.head === :kw ? x.args[2:end] : x.args; init=0)

# Raw syntax with its names replaced through `m`: by another name (a renamed cell or
# inline local) or by a value (an `@inline` argument). A keyword or named-tuple
# label names an input, not a binding of this scope, so only its value is replaced;
# the shorthand `f(; x)` keeps its label too. Where the function's `vararg` is
# splatted (`args...`), the call receives its values as separate arguments. Without
# `callees`, a called name stays: `m` replaces a plain value, and calling its name
# means the function (`y ~ beta(a, b)` beside a latent `beta`).
_subst_syms(x, m, vararg=nothing, callees=true) = x
_subst_syms(x::Symbol, m, vararg=nothing, callees=true) = get(m, x, x)
# The argument `A[1]`, or one that a call gives back, in `f(vs..., A[1])`. The Julia method doesn't know at which place
# it stands (`_forward_in_order`).
_after_spread(x) = x
_subst_syms(x::Expr, m, vararg=nothing, callees=true) = begin
    x.head === :kw && return Expr(:kw, x.args[1], _subst_syms(x.args[2], m, vararg, callees))
    if x.head === :-> && length(x.args) == 2
        # A closure's own argument is another variable than one of that name outside.
        own = _lambda_names(x.args[1])
        inner = any(k -> haskey(m, k), own) ? filter(((k, _),) -> !(k in own), m) : m
        return Expr(:->, x.args[1], _subst_syms(x.args[2], inner, vararg in own ? nothing : vararg, callees))
    end
    called = x.head === :call || Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple)
    args, spread = Any[], false
    for (i, a) in enumerate(x.args)
        if vararg !== nothing && Meta.isexpr(a, :..., 1) && a.args[1] === vararg
            append!(args, m[vararg])
            spread = x.head === :call
        elseif spread && Meta.isexpr(a, (:ref, :tuple, :call, :.))
            push!(args, Expr(:call, _after_spread, _subst_syms(a, m, vararg, callees)))
        elseif x.head === :parameters && a isa Symbol
            push!(args, Expr(:kw, a, _subst_syms(a, m, vararg, callees)))
        elseif i == 1 && called && !callees && a isa Symbol
            push!(args, a)
        else
            push!(args, _subst_syms(a, m, vararg, callees))
        end
    end
    Expr(x.head, args...)
end
