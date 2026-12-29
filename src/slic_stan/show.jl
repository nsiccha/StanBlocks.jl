struct Join
    iterator
    delim
end
Base.show(io::IO, x::Join) = _print_joined(io, x.iterator, x.delim)
# Emission prints heterogeneous tuples of expressions; these loops compile once
# instead of once per tuple type, as Base's varargs `print` and `join` do
# (snag `stanblocks-trans-f759fe4f`).
Base.@nospecializeinfer _print_joined(io, @nospecialize(itr), delim) = begin
    first = true
    for x in itr
        first || print(io, delim)
        first = false
        print(io, _printable(x))
    end
end
Base.@nospecializeinfer _print_each(io, @nospecialize(xs), range=1:length(xs)) =
    for i in range
        print(io, _printable(xs[i]))
    end

abstract type WrappedIO <: IO end
Base.parent(io::WrappedIO) = io.parent
Base.write(io::WrappedIO, arg) = error("WrappedIO `write` not defined for argument of type `$(typeof(arg))`; add a specialized Base.write method.")#write(parent(io), arg)
Base.write(io::WrappedIO, arg::Char) = write(parent(io), arg)
Base.write(io::WrappedIO, arg::Symbol) = write(parent(io), arg)
Base.write(io::WrappedIO, arg::Array) = write(parent(io), arg)
# Julia 1.14 writes the digits of a number as a view of its buffer.
Base.write(io::WrappedIO, arg::StridedArray) = write(parent(io), arg)
Base.write(io::WrappedIO, arg::Union{SubString{String}, String}) = write(parent(io), arg)
Base.write(io::WrappedIO, arg::UInt8) = write(parent(io), arg)
struct StanIO{P} <: WrappedIO
    parent::P
    info
    StanIO(parent; kwargs...) = new{typeof(parent)}(parent, kwargs)
end
remake(io::StanIO, p=parent(io); kwargs...) = StanIO(p; io.info..., kwargs...)
_emitted_func_name(io::StanIO, f, args) = haskey(io.info, :callable_names) ?
    _named_func_name(f, args, io.info[:callable_names]) : func_name(f, args)
_names_by_record(io::StanIO, f) = haskey(io.info, :callable_names) &&
    !isempty(io.info[:callable_names].records) &&
    haskey(io.info[:callable_names].records, _name_family(f))
_sampled_func_name(io::StanIO, lhs, rhs) = begin
    names = io.info[:callable_names]
    f, args = head(rhs), rhs.args
    lpmf = _dual_lpmf_call(lhs, rhs)
    density = expr(isnothing(lpmf) ? lpxf_expr(lhs, rhs; validate=false) : lpmf)
    # Only the density tells which one is meant. `f(s, p)` alone is also the head of another statement.
    stans = density isa CanonicalExpr && _stans_call(head(density), density.args) in names.stans
    _specialized_func_name(stans ? _named_fragment(f, names) : _own_receiver(f, (lhs, args...), names), _named_fragment(args, names))
end
current_indent(io) = repeat("    ", get(io, :_autoprint_indent, 0))
current_indent(io::StanIO) = repeat("    ", current_indent_level(io))
current_indent_level(io::StanIO) = get(io.info, :current_indent_level, 0)
indent(io) = IOContext(io, :_autoprint_indent => 1 + get(io, :_autoprint_indent, 0))
indent(io::StanIO) = remake(io; current_indent_level=1+current_indent_level(io))
maybe_indent(io, x::StanBlock) = indent(io)
# The body of a function, a branch or a loop, and the model block, declare Stan's local variables.
maybe_indent(io, x::Union{StanBlock{Symbol()},ModelBlock}) = _local_scope(indent(io))
_local_scope(io) = io
_local_scope(io::StanIO) = remake(io; local_scope=true)
_in_local_scope(io) = false
_in_local_scope(io::StanIO) = get(io.info, :local_scope, false)
maybe_indent(io, x::FunctionsBlock) = io
nobreak(io) = StanIO(io; maybreak=false)
nobreak(io::StanIO) = remake(io; maybreak=false)
maybreak(io) = true
maybreak(io::StanIO) = get(io.info, :maybreak, true)
line_limit(io) = 100


_autoprint_buf(io::StanIO) = (buf = IOBuffer(); (remake(nobreak(io), buf), buf))
_autoprint_buf(io) = (buf = IOBuffer(); (buf, buf))
_is_join(::Join) = true
_is_join(_) = false
Base.@nospecializeinfer autoprint(io, @nospecialize(args...)) = if maybreak(io)
    bufio, buf = _autoprint_buf(io)
    _print_each(bufio, args)
    rv = String(take!(buf))
    if length(rv) <= line_limit(io)
        print(io, rv)
    else
        idx = findfirst(i -> _is_join(args[i]), 1:length(args))
        if isnothing(idx)
            # No breakable join point — e.g. a 1-dim tokenof size expression
            # built from ragged_start/ragged_end bounds (the single-arg call
            # below). Emit the long line as-is: valid Stan, just unbroken.
            print(io, rv)
        else
            iio = indent(io)
            _print_each(io, args, 1:idx-1)
            print(io, "\n", current_indent(iio))
            print(iio, Join(args[idx].iterator, rstrip(args[idx].delim) * "\n" * current_indent(iio)))
            print(io, "\n", current_indent(io))
            _print_each(io, args, idx+1:length(args))
        end
    end
else
    _print_each(io, args)
end
# Emission prints each node through `show(::StanIO, …)`. From here to the end of
# the file every method compiles once for its declared signature, not once per
# node type of every model (snag `stanblocks-trans-f759fe4f`). The `WrappedIO`
# writes above stay specialized: they run per character.
@nospecialize
# Base's `print(io, x)` would compile per node type before reaching `show`.
Base.print(io::StanIO, x::Union{CanonicalExpr,StanExpr,StanType}) = (show(io, x); nothing)
Base.show(io::StanIO, x::StanModel) = begin
    io = remake(io; callable_names=_emission_names(content(block(x, :functions))))
    print(io, maybedoc(get(x.meta, :docstring, "")))
    print(io, Join(blocks(x), "\n"))
end
Base.show(io::StanIO, x::StanExpr) = _show_stan_expr(io, type(x), x)
_show_stan_expr(io, ::StringStanType, x) = print(io, expr(x), "::", type(x))
_show_stan_expr(io, _t, x) = print(io, _printable(expr(x)))
_show_stan_expr(io::StanIO, _t, x::StanExpr{Symbol}) = print(io, _stan_reference(expr(x)))
_show_stan_expr(io::StanIO, ::StringStanType, x::StanExpr{Symbol}) = print(io, expr(x), "::", type(x))
# A String-valued StanExpr is one of two things, discriminated by its center
# type. A MESSAGE literal (reject/print — center `anything`) renders QUOTED.
# A raw-Stan-code SIZE fragment (center `int` — an @deffun arg-placeholder
# `dims(a)[1]` from `anon_expr`, or a sized-token dim `name.i`) renders
# UNQUOTED: it is a Stan expression, and a quoted string in a `vector[...]`
# size position is invalid Stan (the inferred whole-vector-local snag —
# primer §180.2 / stanblocks-use §5).
Base.show(io::StanIO, x::StanExpr{<:AbstractString}) =
    center_type(x) <: types.int ? print(io, expr(x)) : print(io, '"', expr(x), '"')
# Sized type tokens render as Stan tuple literals at the call site. 0-dim
# tokens are always_inline'd away, so no call-site form is needed for them.
# 1-dim tokens render as a bare int (Stan has no 1-element tuple type).
Base.show(io::StanIO, x::StanExpr2{<:types.tokenof,1}) = autoprint(io, stan_size(x)[1])
Base.show(io::StanIO, x::StanExpr2{<:types.tokenof}) = autoprint(io, "(", Join(stan_size(x), ", "), ")")
Base.show(io::StanIO, ::Colon) = print(io, ":")
# Stan has no literal for a non-finite real: Julia's `Inf`, `-Inf` and `NaN`
# spellings are undeclared identifiers to stanc. A Julia float reaches Stan text
# wherever a value is emitted rather than traced from source — e.g. an
# `autokwargs` / `ValueFamily(; support=)` bound vector with an unbounded
# coordinate, `lower=[-Inf, 0.0]` (snag `coordinate-speci-a6a09904`) — so spell
# the non-finite values with Stan's nullary builtins. Stan treats an infinite
# bound as absent (identity transform, no Jacobian term). Finite floats keep
# Julia's shortest round-trip spelling. The method names exactly the IEEE union
# because Base's own `show(::IO, ::T) where T<:IEEEFloat` is more specific in
# the value slot: an `AbstractFloat` method here would be ambiguous with it.
# Stan has no boolean literal either: `true` and `false` are reserved words, and
# a condition is an integer. `while true` emitted `while(true)`, which stanc
# refuses.
Base.show(io::StanIO, x::Bool) = print(io, x ? "1" : "0")
Base.show(io::StanIO, x::Union{Float16,Float32,Float64}) =
    isnan(x) ? print(io, "not_a_number()") :
    isinf(x) ? print(io, signbit(x) ? "negative_infinity()" : "positive_infinity()") :
    invoke(show, Tuple{IO,typeof(x)}, io, x)
# The ordinary `Base.show(::IO, ::SlicModel/::StanModel)` methods are semantic
# summaries in `quarto.jl`. Stan emission is deliberately available only through
# this `StanIO` method and the explicit `stan_code(model)` entry point.
Base.show(io::IO, x::StanBlock) = begin
    print(io, name(x), " {\n")
    map(stmt->block_print(maybe_indent(io, x), x, stmt), _block_statements(io, x))
    print(io, current_indent(io), "}")
end
_block_statements(io, x) = collect(values(content(x)))
_block_statements(io::StanIO, x::FunctionsBlock) = haskey(io.info, :callable_names) ?
    _emitted_definitions(content(x), io.info[:callable_names]) : collect(values(content(x)))
line_terminator(x::StanExpr) = line_terminator(expr(x))
line_terminator(x) = ";\n"
line_terminator(x::String) = endswith(rstrip(x), ";") ? "\n" : ";\n"
line_terminator(x::IfExpr) = "\n"
line_terminator(x::ElseIfExpr) = "\n"
line_terminator(x::WhileExpr) = "\n"
line_terminator(x::ForExpr) = "\n"
block_print(io, ::StanBlock, ::LineNumberNode) = nothing
block_print(io, ::StanBlock, x) = print(io, current_indent(io), x, line_terminator(x))
block_print(io, ::StanBlock, x::SamplingExpr{<:Any,<:StanExpr{<:CanonicalExpr{typeof(flat)}}}) = nothing
block_print(io, b::StanBlock, x::BlockExpr) = map(stmt->block_print(io, b, stmt), x.args)
# A compiler local's declaration, fill loop or update as loop scratch (forward.jl
# `_trace_scratch_wrap`) prints as the statement itself.
block_print(io, b::StanBlock, x::CanonicalExpr{typeof(_loop_scratch),<:Tuple{StanExpr{<:Union{DeclExpr,ForExpr,WhileExpr,IfExpr,UpdatingExpr}}}}) =
    block_print(io, b, only(x.args))
# A local scope around a generated-quantities statement (passes.jl
# `_ragged_scoped`): its leading declarations are Stan locals, not outputs.
block_print(io, b::StanBlock, x::StanExpr{<:CanonicalExpr{typeof(_ragged_scope)}}) = begin
    print(io, current_indent(io), "{\n")
    foreach(stmt -> block_print(_local_scope(indent(io)), b, stmt), expr(x).args)
    print(io, current_indent(io), "}\n")
end
block_print(io, ::DeclarativeBlock, x) = !always_inline(x) && print(io, current_indent(io), type(x), " ", _stan_reference(expr(x)), line_terminator(x))
block_print(io, b::DeclarativeBlock, x::DocumentExpr) = begin
    print(io, current_indent(io), commentstring(x.args[1]))
    block_print(io, b, x.args[2])
end
block_print(io, ::FunctionsBlock, x) = isnothing(x) || print(io, x, "\n")
constraints(x::StanType) = (;[
    key=>getindex(info(x), key)
    for key in CONSTRAINT_KEYS if key in keys(info(x))
]...)
Base.show(io::IO, x::StanExpr) = print(io, _printable(expr(x)), "::", type(x))
Base.show(io::IO, x::StanType) = show(StanIO(io), x)
Base.show(io::StanIO, x::StanType) = begin
    l, r = lr_size(x)
    length(l) > 0 && autoprint(io, "array[", Join(l, ", "), "] ")
    print(io, _printable(center_type(x)))
    cons = constraints(x)
    length(cons) > 0 && autoprint(io, "<", Join(map((k,v)->Join((k,v), "="), keys(cons), values(cons)), ", "), ">")
    length(r) > 0 && autoprint(io, "[", Join(r, ", "), "]")
end
Base.show(io::IO, x::StanType{<:types.tup}) = show(StanIO(io), x)
Base.show(io::StanIO, x::StanType{<:types.tup}) = begin
    storage = _tuple_storage_type(x)
    storage === x || return show(io, storage)
    stan_ndim(x) > 0 && autoprint(io, "array[", Join(stan_size(x), ", "), "] ")
    autoprint(io, "tuple(", Join(x.info.arg_types, ", ") , ")")
end
Base.show(io::IO, x::AssignmentExpr{<:StanExpr{Symbol}}) = begin
    name, rhs = x.args
    # A `short_expr` display placeholder carries a `StringStanType` rhs and is
    # only ever rendered by the error formatter itself (functions.jl:127). Skip
    # the code-emission assert for it so formatting a genuinely-untypeable
    # assignment cannot crash on `center_type(::StringStanType)` — same class as
    # snag `error-formatter-79e40522` (snag `multinomial-cust-59569d79`).
    type(rhs) isa StringStanType ||
        @assert center_type(rhs) != types.anything "tracetype not defined for $name = $(short_expr(rhs))!"
    _print_binding(io, name, type(rhs), rhs)
end
Base.show(io::IO, x::AssignmentExpr{<:StanExpr{<:DeclExpr}}) = (b = expr(x.args[1]).args[1]; _print_binding(io, b, type(b), x.args[2]))
# `s = tau` gives `s` the type of `tau`, with its bound. In a block of the model Stan checks a bound
# where the block ends, when a local of an inlined body can have another value, and rejects the draw
# without a message. Stan's local variables have no bound at all.
_print_binding(io, name, T, value) =
    print(io, _decl_type(io, expr(name), T), " ", _stan_reference(expr(name)), " = ", value)
Base.show(io::IO, x::AssignmentExpr) = print(io, x.args[1], " = ", x.args[2])
# A loop-local scratch binding (forward.jl `_loop_scratch`) declares a Stan
# local, which carries no constraint: a bound or a constrained center
# (`simplex`, `cov_matrix`, …) would be a stanc error there.
Base.show(io::IO, x::CanonicalExpr{typeof(_loop_scratch)}) = begin
    stmt = only(x.args)
    if stmt isa DocumentExpr
        print(io, commentstring(stmt.args[1]), current_indent(io))
        stmt = stmt.args[2]
    end
    stmt isa StanExpr && (stmt = expr(stmt))
    lhs, rhs = stmt.args
    binding = _loop_scratch_binding(lhs)
    T = expr(lhs) isa Symbol ? type(rhs) : type(binding)
    print(io, _local_decl_type(T), " ", _stan_reference(expr(binding)), " = ", rhs)
end
_decl_type(io, name, T) = _in_local_scope(io) ? _local_decl_type(T) : _block_decl_type(name, T)
# The type that a block of the model declares for a variable of type `T`.
_block_decl_type(name, T) = _is_inline_local_name(name) ? _local_decl_type(T) : T
_local_center(ct) = ct <: types.square_matrix || ct <: types.stochastic_matrix ? types.matrix :
    ct <: types.vector ? types.vector : ct === types.circular ? types.real : ct
_local_decl_type(T::StringStanType) = T
_local_decl_type(T::StanType{<:types.tup}) =
    StanType(center_type(T), stan_size(T), merge(_unconstrained_info(T), (; arg_types=map(_local_decl_type, T.info.arg_types))))
_local_decl_type(T::StanType) = begin
    ct, dims = center_type(T), stan_size(T)
    StanType(_local_center(ct), ct <: types.square_matrix ? _square_matrix_sig_size(dims) : dims, _unconstrained_info(T))
end

prettystring(f) = " $f "
prettystring(f::Base.BroadcastFunction) = " .$(f.f) "
Base.show(io::IO, x::CanonicalExpr) = begin
    fname = _emitted_func_name(io, head(x), x.args)
    # `stan_call_args` expands closure args to their captures and drops
    # always_inline args (functions, 0-dim tokens, capture-free closures).
    # `func_name` still operates on the *unexpanded* args so the mangled
    # receiver name reflects the closure's identity, not just its captures.
    fargs = stan_call_args(x.args)
    if length(fargs) > 1 && _uses_probability_bar(fname)
        autoprint(io, fname, "(", fargs[1], " | ", Join(fargs[2:end], ", "), ")")
    else
        autoprint(io, fname, "(", Join(fargs, ", "), ")")
    end
end
# An ODE solver with a Jacobian UDF names it right after `f`. Neither function
# takes part in the other's name: each is mangled on the arguments Stan calls it
# with, which are the ones its definition is collected with.
Base.show(io::IO, x::CanonicalExpr{<:ODEJacobianCall}) = begin
    rest, called = _ode_rest(x), _ode_rhs_call_args(x)
    jac = _ode_has_jacobian(x) ? (_emitted_func_name(io, _ode_jacobian_arg(x), called),) : ()
    autoprint(io, head(x), "(", Join((
        _emitted_func_name(io, x.args[1], called), jac..., stan_call_args(rest)...,
        _closure_captures(x.args[1])...), ", "
    ), ")")
end
Base.show(io::IO, x::CanonicalExpr{<:AlgebraSolver}) = autoprint(io, head(x), "(", Join(
    # Higher-order solvers fold the function arg into the receiver name (mangled
    # on the arguments Stan calls it with), then emit the remaining args. If
    # `args[1]` is a closure, its captures must *also* be threaded as
    # trailing args so Stan's solver forwards them to the lifted
    # function — `expand_call_args` only catches closures in the args
    # being rendered, not the function-position arg.
    (_emitted_func_name(io, x.args[1], _algebra_rhs_call_args(x)), stan_call_args(x.args[2:end])...,
     _closure_captures(x.args[1])...), ", "
), ")")
# Torsten's functor solvers take the right-hand side by name in the first slot
# like the ODE solvers above, but call it with a fixed signature, so there are
# no closure captures to thread: a capturing closure has already been replaced
# by its capture-free adapter (`_pmx_adapter_call`, builtin.jl). The name is that of
# the method for the signature Torsten calls, not for the solver's own arguments.
Base.show(io::IO, x::CanonicalExpr{<:PMXFunctorSolver}) = autoprint(io, head(x), "(", Join(
    (_emitted_func_name(io, x.args[1], _pmx_rhs_call(x, nothing).args), stan_call_args(x.args[2:end])...), ", "
), ")")
commentstring(x::String) = "// " * replace(x, "\n"=>"\n    // ") * "\n"
# A docstring arg can arrive traced (a `StanExpr` wrapping the String) rather
# than a bare String — e.g. a doc comment on a sub-model whose body was forwarded.
# Unwrap to the underlying value and re-dispatch (loud MethodError if it isn't a
# String, matching the bare-String-only contract).
commentstring(x::StanExpr) = commentstring(expr(x))
Base.show(io::IO, x::DocumentExpr) = print(io, commentstring(x.args[1]), current_indent(io), x.args[2])
Base.show(io::IO, x::ReturnExpr) = print(io, "return ", x.args[1])
Base.show(io::IO, x::TupleExpr) = autoprint(io, "(", Join(x.args, ", "), ")")
Base.show(io::IO, x::NamedTupleExpr) = autoprint(io, "(", Join([arg.args[2] for arg in expr.(x.args)], ", "), ")")
Base.show(io::IO, x::VectExpr) = autoprint(io, "[", Join(x.args, ", "), "]'")
Base.show(io::IO, x::DeclExpr) = print(io, _decl_type(io, expr(x.args[1]), type(x.args[1])), " ", _stan_reference(expr(x.args[1])))
Base.show(io::IO, x::Colon2Expr) = print(io, Join(x.args, ":"))
Base.show(io::IO, x::ColonExpr) = print(io, Join(x.args, ":"))
Base.show(io::IO, ::BreakExpr) = print(io, "break")
Base.show(io::IO, ::ContinueExpr) = print(io, "continue")
Base.show(io::IO, x::ForExpr) = begin
    head, body = x.args
    idx, rhs = head.args 
    print(io, "for(", _stan_reference(idx), " in ", rhs, ")", StanBlock(Symbol(), body.args))
end
Base.show(io::IO, x::WhileExpr) = begin
    head, body = x.args
    print(io, "while(", head, ")", StanBlock(Symbol(), body.args))
end
_else_branch(e::BlockExpr) = (" else", StanBlock(Symbol(), e.args))
_else_branch(e::StanExpr{<:ElseIfExpr}) = _elseif_branch(e, expr(e))
_else_branch(e::ElseIfExpr) = _elseif_branch(e, e)
# An `elseif` whose condition needs statements first (the body of an `@inline`
# helper it calls, forward.jl `_forward_condition!`) renders as an `else` block
# that runs them, then an ordinary `if`: like Julia, it evaluates them only once
# every earlier condition failed.
_elseif_branch(e, x::ElseIfExpr) = begin
    setup, cond = _elseif_parts(x.args[1])
    isempty(setup) && return (" else ", e)
    (" else", StanBlock(Symbol(), Any[setup..., remake(x, CanonicalExpr(:block, cond), x.args[2:end]...)]))
end
# A nested `if` DIRECTLY in the else slot (no wrapping block, no `:elseif`
# node) is the shape programmatic generators emit for K-way dispatch chains
# (BRM's `_sb_mixture_family` RNG dispatch; snag `k-5-mixturemodel-6105de92`).
# Surface syntax cannot spell it, so it never reaches the `BlockExpr` method
# above — render it as Stan's ordinary `else if`, same as `:elseif`.
_else_branch(e::StanExpr{<:IfExpr}) = (" else ", e)
_else_branch(e::IfExpr) = (" else ", e)
_else_branch(e) = error("if/elseif rendering: expected a BlockExpr or ElseIfExpr branch, got `$(typeof(e))`.")

_if_condition(x::IfExpr) = x.args[1]
_if_condition(x::ElseIfExpr) = begin
    setup, cond = _elseif_parts(x.args[1])
    isempty(setup) || error("if/elseif rendering: an elseif condition with $(length(setup)) statement(s) before it, outside an else branch.")
    cond
end
# An `elseif` condition is a block (Julia's parse): the condition last, after
# the statements it needs first.
_elseif_parts(x::BlockExpr) = begin
    args = filter(a -> !(a isa LineNumberNode), x.args)
    isempty(args) && error("if/elseif rendering: an elseif condition holds no expression.")
    args[1:end-1], args[end]
end
_elseif_parts(x) = error("if/elseif rendering: expected a BlockExpr elseif condition, got `$(typeof(x))`.")

_show_if(io::IO, x::Union{IfExpr,ElseIfExpr}) = begin
    print(io, "if(", _if_condition(x), ")", StanBlock(Symbol(), x.args[2].args))
    if length(x.args) == 3
        print(io, _else_branch(x.args[3])...)
    end
end
Base.show(io::IO, x::IfExpr) = _show_if(io, x)
Base.show(io::IO, x::ElseIfExpr) = _show_if(io, x)
# Ternary conditional EXPRESSION → Stan's `cond ? a : b` operator. Unlike the
# `if`-statement above, the branches are values (`x.args[2]`/`[3]`), not blocks,
# so they render inline; the outer parens keep it safe in any expression
# position (e.g. `real m = ((a < b) ? a : b);`).
Base.show(io::IO, x::TernaryExpr) =
    print(io, "(", x.args[1], " ? ", x.args[2], " : ", x.args[3], ")")
Base.show(io::IO, x::LogicalAndExpr) = print(io, "(", Join(x.args, " && "), ")")
Base.show(io::IO, x::LogicalOrExpr) = print(io, "(", Join(x.args, " || "), ")")
Base.show(io::IO, x::CanonicalExpr{typeof(adjoint)}) = print(io, "(", x.args[1], "')")
Base.show(io::IO, x::CanonicalExpr{typeof(range)}) = autoprint(io, "linspaced_vector(", Join((x.args[end], x.args[1], x.args[2]), ", "), ")")
Base.show(io::IO, x::CanonicalExpr{typeof(getindex)}) = autoprint(io, x.args[1], "[", Join(x.args[2:end], ", "), "]")
# Field access (`obj.name`, lowered via `forward!(::GetPropertyExpr)` to
# `Base.getfield(obj, position)`) renders as Stan's positional tuple
# access `obj.N`, or the object itself when it has one component.
Base.show(io::IO, x::CanonicalExpr{typeof(Base.getfield),<:Tuple{<:StanExpr2{<:types.tup}, <:StanExpr2{<:types.int}}}) = begin
    print(io, x.args[1])
    _singleton_tuple(type(x.args[1])) || print(io, ".", x.args[2])
end
# Julia tuple indexing `p[i]` on a plain positional tuple is the same
# positional access as `getfield(p, i)` — Julia permits both on a tuple — so
# it must render as Stan's `p.N`, not the generic `p[i]` bracket above (which
# is invalid on a tuple: stanc rejects it). The `<:types.usertype` getindex
# method below is strictly more specific, so a usertype's element access still
# routes to its Stan helper rather than positional access.
Base.show(io::IO, x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:types.tup}, <:StanExpr2{<:types.int}}}) =
    # An array of tuples (a plate's collected tuple cells) takes the bracket.
    stan_ndim(type(x.args[1])) > 0 ? autoprint(io, x.args[1], "[", x.args[2], "]") :
        _singleton_tuple(type(x.args[1])) ? print(io, x.args[1]) :
        print(io, x.args[1], ".", x.args[2])
# User-defined `Base.getindex(::usertype, ::int)` methods (e.g.
# `RaggedVector` group access) route through a real Stan helper function
# rather than Stan's native `r[i]` (which on a tuple-rendered usertype
# would mean positional field access — the wrong semantics). The mangled
# helper name is produced by `func_name` with the usertype tag
# contributing.
Base.show(io::IO, x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:types.usertype}, <:StanExpr2{<:types.int}}}) = autoprint(io,
    _emitted_func_name(io, getindex, x.args), "(", Join(stan_call_args(x.args), ", "), ")"
)
for f in (-,+,*,\,/,^,.*,./,.^,<,<=,==,!=,>=,>,&,|)
    @eval Base.show(io::IO, x::CanonicalExpr{typeof($f)}) = autoprint(io, "(", Join(x.args, prettystring($f)), ")")
    @eval Base.show(io::IO, x::CanonicalExpr{typeof($f),Tuple{A}}) where {A} = print(io, "(", string($f), x.args[1], ")")
end
Base.show(io::IO, x::CanonicalExpr{typeof(÷)}) = autoprint(io, "(", Join(x.args, " %/% "), ")")
Base.show(io::IO, x::CanonicalExpr{typeof(%)}) = autoprint(io, "(", Join(x.args, " % "), ")")
for f in (Meta.quot(:(~)), Meta.quot(:(=)))
    @eval Base.show(io::IO, x::CanonicalExprV{$f}) = print(io, Join(x.args, prettystring($f)))
end
Base.show(io::IO, x::SamplingExpr) = print(io, Join(x.args, " ~ "))
# An explicit-suffix density head (`y ~ …_lpmf(…)`, `y ~ …_lpdf(…)`) must print
# comma-separated in SAMPLING position: Stan requires the `|` bar only for
# density calls in EXPRESSION position (`f(x) = … normal_lpdf(y | …)`), and
# rejects it after `~` (stanc `Ill-formed expression`, observed 2026-09-17 —
# the first valid program to put an explicit suffix in `~` position; bare
# heads are unaffected either way). The generic `CanonicalExpr` printer above
# keeps the bar for expression position, where it is mandatory.
Base.show(io::StanIO, x::SamplingExpr) = begin
    lhs, rhs = x.args
    print(io, lhs, " ~ ")
    rc = rhs isa CanonicalExpr ? rhs :
        (rhs isa StanExpr && expr(rhs) isa CanonicalExpr ? expr(rhs) : nothing)
    # A family whose methods differ only in their records is named by the density
    # `~` selects, which also takes the left-hand side.
    by_record = !isnothing(rc) && _names_by_record(io, head(rc))
    name = isnothing(rc) ? nothing : by_record ?
        _sampled_func_name(io, lhs, rc) : _emitted_func_name(io, head(rc), rc.args)
    parts = _companion_parts(name)
    if by_record || (parts !== nothing && parts.kind in (:density, :cdf))
        print(io, name, "(", Join(stan_call_args(rc.args), ", "), ")")
    else
        print(io, rhs)
    end
end

# Stan's compound assignments. Each lowers to itself (forward.jl
# `_forward_updating_assignment!`) and prints joined by the operator. `/=` was
# missing (snag `compile-a-deffun-0cacca7d`), so its head fell through to a
# function lookup: `Could not find /= in model, builtin, …`.
for f in (:+=,:-=,:*=,:/=)
    qf = Meta.quot(f)
    @eval forward!(x::CanonicalExprV{$qf}; info) = _forward_updating_assignment!(x; info)
    @eval Base.show(io::IO, x::CanonicalExprV{$qf}) = print(io, Join(x.args, prettystring($qf)))
end
@eval forward!(x::CanonicalExprV{:(.=)}; info) = _forward_updating_assignment!(x; info)
@eval Base.show(io::IO, x::CanonicalExprV{:(.=)}) = print(io, Join(x.args, " = "))
@specialize
