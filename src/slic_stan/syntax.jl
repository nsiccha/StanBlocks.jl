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

# The statements of a `begin … end` block; any other expression is one statement.
_block_statements(b) = Meta.isexpr(b, :block) ? b.args : Any[b]
