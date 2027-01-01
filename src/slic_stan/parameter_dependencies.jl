# A model is still traced in source order, except that a read may demand a
# later parameter's declaration/prior. Trace that statement once, along with
# its prerequisites, into the caller's pending buffer. The resulting order is
# a dependency order for both backward reachability and generated quantities:
# a prior-only parameter's RNG must precede the calculation that reads it.
# Computed results do not acquire general forward visibility.
mutable struct _ParameterScope
    info::Any
    body::Any
    definitions::Dict{Symbol,Int}
    states::Vector{UInt8}             # unseen / tracing / traced
    children::Dict{Int,Any}          # prepared scope, or false for a distribution
    position::Int
end

mutable struct _SubmodelInput
    value::Any
    caller::_ParameterScope
    position::Int
    resolving::Bool
end
maybedata!(info::SubModel, key, value::_SubmodelInput) = (locals(info)[key] = value)

_parameter_scope_key(info::StanModel) = vars(info)
_parameter_scope_key(info::SubModel) = locals(info)
_parameter_scope_key(info) = nothing
_parameter_scope(info) = begin
    context = _trace_context(info)
    context === nothing && return nothing
    # Plate discovery/emission re-traces compiler-owned loops in the same
    # binding dictionary. Those bodies have their own declaration machinery.
    (context.loop_depth != 0 || context.plate_context !== nothing) && return nothing
    get(context.parameter_scopes, _parameter_scope_key(info), nothing)
end
_parameter_statement(x::DocumentExpr) = _parameter_statement(x.args[2])
_parameter_statement(x) = x
_parameter_lhs_name(x::Symbol) = x
_parameter_lhs_name(x::DeclExpr) = _parameter_lhs_name(x.args[1])
_parameter_lhs_name(x) = nothing
_parameter_definition(x::Union{AssignmentExpr,SamplingExpr}) = _parameter_lhs_name(x.args[1])
_parameter_definition(x) = nothing

# The names that the statements of a body bind, outside its loops and branches, whose locals have names
# of their own.
_bound_by(x::Symbol) = x
_bound_by(x::DeclExpr) = _bound_by(x.args[1])
_bound_by(x::Union{AssignmentExpr,SamplingExpr}) = _bound_by(x.args[1])
_bound_by(x::CanonicalExprV{:getindex}) = _bound_by(x.args[1])
_bound_by(x) = nothing
_statement_names(info) = begin
    context = _trace_context(info)
    context === nothing ? () : get(context.statement_names, _parameter_scope_key(info), ())
end
_register_parameter_scope(body, info) = begin
    context = _trace_context(info)
    key = _parameter_scope_key(info)
    context === nothing || key === nothing || (context.statement_names[key] = Set{Any}(
        _bound_by(_parameter_statement(arg)) for arg in (body isa BlockExpr ? body.args : (body,))))
    (context === nothing || key === nothing || context.loop_depth != 0 ||
        context.plate_context !== nothing) && return nothing
    body = body isa BlockExpr ? body : CanonicalExpr(:block, body)
    definitions = Dict{Symbol,Int}()
    for (i, arg) in enumerate(body.args)
        name = _parameter_definition(_parameter_statement(arg))
        # Repeated observations have no unique declaration. Keep the first;
        # existing sampling validation still checks every later statement.
        name === nothing || get!(definitions, name, i)
    end
    scope = _ParameterScope(info, body, definitions, zeros(UInt8, length(body.args)),
        Dict{Int,Any}(), 0)
    context.parameter_scopes[key] = scope
    scope
end

_forward_model_body(body; info) = begin
    scope = _register_parameter_scope(body, info)
    scope === nothing ? _with_trace_state(() -> forward!(body; info), info, :root_body, body) :
        _forward_scope_body(scope)
end
_forward_scope_body(scope::_ParameterScope) = begin
    # At the call's original position all inputs retain their ordinary eager
    # validation. During early declaration discovery only inputs actually read
    # by that declaration are resolved, allowing result feedback via others.
    for name in collect(keys(scope.info))
        _resolve_submodel_input!(scope.info, name)
    end
    _with_trace_state(scope.info, :root_body, scope.body) do
        forward!(scope.body; info=scope.info)
    end
end
_at_parameter_statement(f, scope, i) = begin
    previous = scope.position
    scope.position = i
    try
        f()
    finally
        scope.position = previous
    end
end
_parameter_cycle(name) = error("Cyclic parameter dependency while resolving `", name,
    "`: its declaration or prior needs a value that depends on that same parameter.")
_forward_indexed_statement(scope, i) = begin
    scope.states[i] == 2 && return nothing
    statement = scope.body.args[i]
    scope.states[i] == 1 && _parameter_cycle(_parameter_definition(_parameter_statement(statement)))
    scope.states[i] = 1
    resolved = _at_parameter_statement(scope, i) do
        forward!(_decide_calls(statement; scope.info); scope.info)
    end
    scope.states[i] = 2
    resolved
end
_demand_parameter_statement!(scope, i) = begin
    scope.states[i] == 2 && return nothing
    context = _trace_context(scope.info)
    resolved = _with_trace_state(scope.info, :parameter_demand, context.parameter_demand + 1) do
        _forward_indexed_statement(scope, i)
    end
    pending = _get_inline_pending(scope.info)
    pending === nothing && error("internal: parameter dependency has no enclosing statement buffer")
    _is_inert_block_stmt(resolved) || resolved === nothing || push!(pending, resolved)
    nothing
end

_resolve_submodel_input!(info, name) = begin
    name in keys(info) || return nothing
    value = info[name]
    value isa _SubmodelInput || return nothing
    value.resolving && _parameter_cycle(name)
    value.resolving = true
    resolved = _at_parameter_statement(value.caller, value.position) do
        _forward_submodel_keyword(value.value; info=value.caller.info)
    end
    # Remove the placeholder also for a values-free keyword, which binds no
    # value and instead registers the observation mark in TraceContext.
    delete!(locals(info), name)
    maybedata!(info, name, resolved)
    nothing
end

# The sub-model a later `~` calls, or `nothing` for anything else. This only looks
# ahead, so a head that names nothing is not an error here: `plate` is syntax, not
# a binding, and an unknown family is reported where its own statement is traced.
_parameter_callee(rhs::Union{SlicModel,SubmodelFn}, info) = rhs
_parameter_callee(rhs::Union{Symbol,GlobalRef}, info) = begin
    callee = _parameter_head(rhs, info)
    callee isa SlicModel ? callee : nothing
end
_parameter_callee(rhs::CanonicalExpr, info) = begin
    callee = _parameter_head(head(rhs), info)
    callee isa Union{SlicModel,SubmodelFn} ? callee : nothing
end
_parameter_callee(rhs, info) = nothing
_parameter_head(h::Union{SlicModel,SubmodelFn}, info) = h
_parameter_head(h::Symbol, info) = _try_symbol_lookup(h; info, callee=true)
_parameter_head(h::GlobalRef, info) = _globalref_value(h; info, callee=true)
_parameter_head(h, info) = nothing
_prepare_parameter_child(scope, i) = begin
    statement = _parameter_statement(scope.body.args[i])
    statement isa SamplingExpr{Symbol} || return false
    name, rhs = statement.args
    if haskey(scope.children, i)
        child = scope.children[i]
        child === nothing && _parameter_cycle(name)
        return child
    end
    scope.children[i] = nothing
    callee = _parameter_callee(rhs, scope.info)
    callee === nothing && return (scope.children[i] = false)
    child = if rhs isa CanonicalExpr
        # Positional arguments select native SubmodelFn dispatch, so their
        # types must be known before choosing a body. Keywords do not dispatch.
        args = _at_parameter_statement(scope, i) do
            forward!(rhs.args; info=scope.info)
        end
        kwargs = map(v -> _SubmodelInput(v, scope, i, false), rhs.kwargs)
        _call_submodel(callee, args...; kwargs...)
    else
        callee
    end
    child isa SlicModel || return (scope.children[i] = false)
    _note_returnless_call!(scope.info, name, rhs, child)
    child_info = SubModel(scope.info, name, Dict{Any,Any}())
    _resolve_submodel_input!(scope.info, name)
    if name in keys(scope.info) && qual(scope.info[name]) == :data
        slot = _submodel_observation_slot(child)
        locals(child_info)[slot] = scope.info[name]
        child = _strip_submodel_returns(child)
    end
    child_info, body = _prepare_model_body(child, child_info)
    scope.children[i] = _register_parameter_scope(body, child_info)
end
_forward_prepared_submodel(name, info, wanted=_ -> true) = begin
    scope = _parameter_scope(info)
    scope === nothing && return nothing
    i = get(scope.definitions, name, 0)
    (i == 0 || i != scope.position) && return nothing
    # Ordinary calls keep their established eager-input path. Only a body
    # already opened by a forward reference owns deferred inputs to finish.
    child = get(scope.children, i, false)
    child isa _ParameterScope && wanted(child) ? _holding_before(() -> _forward_scope_body(child); info) : nothing
end
_is_started(child) = false
_is_started(scope::_ParameterScope) = any(!iszero, scope.states) || any(_is_started, values(scope.children))

_forward_parameter_reference(name::Symbol, info) = begin
    scope = _parameter_scope(info)
    scope === nothing && return nothing
    i = get(scope.definitions, name, 0)
    # A statement reading its own name reads nothing a later statement declares:
    # `y ~ normal(y, 1.0)` is an unbound `y`, not a cycle through another value.
    i != 0 && i == scope.position && return nothing
    # A function keeps its name against a flattened one. Testing whether
    # `effect_shift` is a parameter of a later `effect ~ component(xs)` forwards
    # that call's positional arguments, which may not be bound yet.
    i == 0 && _try_symbol_lookup(name; info, callee=true) !== nothing && return nothing
    _scope_parameter(scope, name)
end
_scope_parameter(scope, name::Symbol) = begin
    info = scope.info
    i = get(scope.definitions, name, 0)
    if i != 0
        statement = _parameter_statement(scope.body.args[i])
        if statement isa SamplingExpr
            child = _prepare_parameter_child(scope, i)
            # A submodel's returned value is computed, not a parameter.
            child === false || return nothing
            _demand_parameter_statement!(scope, i)
            return name in keys(info) ? info[name] : nothing
        elseif _trace_context(info).parameter_demand > 0 && i < scope.position
            # A parameter's dimensions, bounds or prior can use an earlier
            # local calculation; demand that prerequisite with the declaration.
            _demand_parameter_statement!(scope, i)
            return name in keys(info) ? info[name] : nothing
        end
        return nothing
    end
    # Resolve flattened names without a scan of every submodel. An underscore
    # can belong to a local name or to a nesting boundary; try the longest
    # matching statement name first, just as the normal scope flattens it.
    spelling = String(name)
    for split in reverse(findall(==('_'), spelling))
        split == firstindex(spelling) && continue
        split == lastindex(spelling) && continue
        prefix = Symbol(spelling[firstindex(spelling):prevind(spelling, split)])
        i = get(scope.definitions, prefix, 0)
        i == 0 && continue
        child = _prepare_parameter_child(scope, i)
        child isa _ParameterScope || continue
        local_name = Symbol(spelling[nextind(spelling, split):end])
        # A bound input is not a parameter declared by this instance.
        local_name in keys(child.info) && continue
        parameter = _scope_parameter(child, local_name)
        parameter === nothing || return parameter
    end
    nothing
end
