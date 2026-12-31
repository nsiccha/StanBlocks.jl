# The source of `@juliacompat` functions, for every back end of ReactiveKernels
# (JAX, C++, FlatPPL) and its preparation of Julia code. The JAX translations of
# Stan's builtins are in `StanBlocksReactiveKernelsJAXExt`, which loads with
# ReactiveKernelsJAX, so none of this waits for that package.
module StanBlocksReactiveKernelsExt

using StanBlocks
using ReactiveKernels: TraceableSource, register_source_provider!

# Buffer element promotion is native Julia type work, not numerical work for
# JAX. Expose the equivalent concrete constructor; RK owns allocation shapes,
# indexed updates and host-array ownership in the translated body.
function allocation_source(f, argument_types)
    result_type = Base.promote_op(f, argument_types.parameters...)
    isconcretetype(result_type) && result_type <: Array || return nothing
    element = eltype(result_type)
    isconcretetype(element) || return nothing
    names = (:kind, :dims,
        (Symbol(:argument_, i) for i in 3:length(argument_types.parameters))...)
    TraceableSource(names, :(Array{$element}(undef, dims)), StanBlocks)
end

# A body calls other `@juliacompat` functions by the functions below, which choose between the
# methods of one when they are compiled. Here they call the function itself, whose source is
# recorded, and a row it gives as a plain vector is one again. A function with keywords has no
# recorded source, so its compiled code is read.
const HELD_CALLS = (StanBlocks._julia_held_call, StanBlocks._julia_source_call, StanBlocks._julia_held_apply,
    StanBlocks._julia_held_broadcast, StanBlocks._julia_held_map, StanBlocks._julia_source_picked,
    StanBlocks._julia_own_call, StanBlocks._julia_own_broadcast)
# Where a body calls a variable that has the name of one's own function, its type tells which one is
# meant. One's own is a value of a type that has its name and module.
const EITHER_CALLS = (StanBlocks._julia_held_or_own, StanBlocks._julia_either_call, StanBlocks._julia_source_either,
    StanBlocks._julia_either_broadcast)
function either_source(f, argument_types)
    types = argument_types.parameters
    names = Tuple(Symbol(:argument_, i) for i in eachindex(types))
    own = types[1] <: StanBlocks._JuliaValue
    f === StanBlocks._julia_held_or_own && return TraceableSource(names, own ? names[2] : names[1], StanBlocks)
    dotted, args = f === StanBlocks._julia_either_broadcast, names[3:end]
    call = if own && types[2] <: StanBlocks._JuliaOwnFunction
        T, scope = types[2].parameters
        :($(dotted ? :_julia_own_broadcast : :_julia_own_call)($(T()), $(scope()), $(args...)))
    else
        called = own ? names[2] : names[1]
        dotted ? :(_julia_held_broadcast($called, $(args...))) :
            f === StanBlocks._julia_either_call ? :(_julia_held_apply($called, $(args...))) : :($called($(args...)))
    end
    TraceableSource(names, call, StanBlocks)
end
function held_source(f, argument_types)
    types = argument_types.parameters
    names = Tuple(Symbol(:argument_, i) for i in eachindex(types))
    f === StanBlocks._julia_source_picked && return picked_source(only(types[1].parameters), types[2:end])
    f === StanBlocks._julia_held_broadcast && return TraceableSource(names, :(_julia_broadcast($(names...))), StanBlocks)
    call = :(jcall($(names...)))
    f === StanBlocks._julia_held_map && return TraceableSource(names, call, StanBlocks)
    if f === StanBlocks._julia_own_broadcast
        entries = map(T -> T <: AbstractArray ? eltype(T) : T, types[3:end])
        return TraceableSource(names, Expr(:., own_or_stan(types[2], only(types[1].parameters), entries), Expr(:tuple, names[3:end]...)), StanBlocks)
    end
    # A call of the author's function under a name of Stan's, which means Stan's where that one
    # doesn't take the arguments.
    owned = types[1] <: Val && only(types[1].parameters) isa Type
    if f === StanBlocks._julia_own_call && !StanBlocks._julia_takes_types(StanBlocks._jcall_callee(types[2].instance, types[1].instance), types[3:end])
        plain = Val(only(only(types[1].parameters).parameters))
        return TraceableSource(names, :(jcall($plain, $(StanBlocks._julia_stan_scope(types[2].instance)), $(names[3:end]...))), StanBlocks)
    end
    recorded = f === StanBlocks._julia_source_call || f === StanBlocks._julia_own_call
    called = recorded || f === StanBlocks._julia_held_call
    callee = called ? StanBlocks._jcall_callee(types[2].instance, types[1].instance) :
        types[1] <: Function && isdefined(types[1], :instance) ? types[1].instance : nothing
    kind = callee isa Function ? StanBlocks._julia_held_kind(callee, types[(called ? 3 : 2):end]) : :plain
    # `types[1]` is `Val{name}` and `types[2]` has the module of the call. The kind says whether
    # the result is a row, so nothing of `jcall` is needed. That one hands its arguments on as a
    # tuple, for which ReactiveKernels has no C++ where it holds an array.
    called && callee isa Function &&
        (call = Expr(:call, GlobalRef(types[2].parameters[1], owned ? only(only(types[1].parameters).parameters) : only(types[1].parameters)), names[3:end]...))
    # A method that Julia's dispatch would not take is called by its source.
    if callee isa Function
        given = called ? 3 : 2
        isnothing(StanBlocks._julia_picked_method(callee, types[given:end])) ||
            (call = :(_julia_source_picked($(Val(callee)), $(names[given:end]...))))
    end
    # An array of rows is a matrix here, which a recorded source reads as such an array. Compiled
    # code doesn't.
    refused = kind === :unsure || kind === :rows && !recorded
    TraceableSource(names, kind === :row ? :(_julia_row($call)) : refused ? :(_julia_held_unsure()) : call, StanBlocks)
end

own_or_stan(scope, own, types) = begin
    mod, name = scope.parameters[1], only(own.parameters)
    StanBlocks._julia_takes_types(getglobal(mod, name), types) ? GlobalRef(mod, name) :
        StanBlocks._JuliaStanFunction{name,typeof(StanBlocks._julia_stan_scope(scope()))}()
end

function picked_source(f, types)
    method = StanBlocks._julia_picked_method(f, types)
    source = isnothing(method) ? nothing : recorded_source(method, Tuple{typeof(f),types...})
    callee = gensym(:callee)
    isnothing(source) && return TraceableSource((callee, (Symbol(:argument_, i) for i in eachindex(types))...),
        :(_julia_source_unpicked()), StanBlocks)
    rows = Set{Symbol}(name for (name, T) in zip(source.argument_names, types) if StanBlocks._julia_is_row_type(T))
    TraceableSource((callee, source.argument_names...), row_sized(source.body, rows), source.mod)
end
# The sizes `n` in `a::any_vector[n]` are those of the entries where `a` is a row.
const SIZE_READS = (:($Base.size), :($StanBlocks._deffun_julia_check_dim))
row_sized(x, rows) = x
row_sized(x::Expr, rows) = begin
    isempty(rows) && return x
    args = Any[row_sized(a, rows) for a in x.args]
    x.head === :call && args[1] in SIZE_READS && args[2] in rows && (args[2] = :($StanBlocks._julia_row_entries($(args[2]))))
    Expr(x.head, args...)
end

# The array can be a local or the result of a call. Its type is available here,
# even when the enclosing function has no declared array argument.
function slice_source(argument_types)
    op, base = argument_types.parameters[1:2]
    applicable(ndims, base) || throw(ArgumentError("indexing an array of unknown rank requires a declared number of dimensions"))
    names = Tuple(Symbol(:argument_, i) for i in 3:length(argument_types.parameters))
    # A colon must be written in the brackets, not passed as a callable index.
    args = [T === Colon ? :(:) : name for (name, T) in zip(names, argument_types.parameters[3:end])]
    body = StanBlocks._julia_source_place(only(op.parameters), ndims(base), :base, args)
    TraceableSource((:op, :base, names...), body, StanBlocks)
end

function deffun_source(f, argument_types::Type{<:Tuple})
    StanBlocks._with_slic_read() do
        hasmethod(f, argument_types) || return nothing
        if f === StanBlocks._deffun_julia_alloc || f === StanBlocks._deffun_julia_alloc_type
            return allocation_source(f, argument_types)
        elseif f === StanBlocks._julia_source_slice
            return slice_source(argument_types)
        elseif f in HELD_CALLS
            return held_source(f, argument_types)
        elseif f in EITHER_CALLS
            return either_source(f, argument_types)
        elseif f isa StanBlocks._JuliaOwnFunction
            names = Tuple(Symbol(:argument_, i) for i in 1:length(argument_types.parameters))
            T, scope = typeof(f).parameters
            return TraceableSource(names, :(_julia_own_call($(T()), $(scope()), $(names...))), StanBlocks)
        elseif f isa StanBlocks._JuliaStanFunction
            names = Tuple(Symbol(:argument_, i) for i in 1:length(argument_types.parameters))
            name, scope = typeof(f).parameters
            return TraceableSource(names, :(jcall($(Val(name)), $(scope()), $(names...))), StanBlocks)
        end
        recorded_source(which(f, argument_types), argument_types)
    end
end

function recorded_source(method, argument_types)
    source = StanBlocks._deffun_julia_source(method.sig)
    isnothing(source) && return nothing
    original, names, body, mod, assumptions = source
    original === method || return nothing
    # Methods defined since then can have changed what the source relies on.
    changed = StanBlocks._deffun_julia_outdated(assumptions, mod, argument_types)
    isnothing(changed) || (body = :($(StanBlocks._julia_source_outdated)($(Val(changed)))))
    TraceableSource(names, body, mod)
end

function __init__()
    register_source_provider!(deffun_source)
end

end
