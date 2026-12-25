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

# A function with keywords has no recorded source, so its compiled code is read. It calls
# other `@juliacompat` functions by `_julia_held_call` and `_julia_held_apply`, which choose
# between two methods of one function when they are compiled. Here they call the function
# itself, whose source is recorded, and a row it gives as a plain vector is one again.
function held_source(f, argument_types)
    types = argument_types.parameters
    first_argument = f === StanBlocks._julia_held_call ? 3 : 2
    callee = f === StanBlocks._julia_held_call ? StanBlocks._jcall_callee(types[2].instance, types[1].instance) :
        types[1] <: Function && isdefined(types[1], :instance) ? types[1].instance : nothing
    kind = callee isa Function ? StanBlocks._julia_held_kind(callee, types[first_argument:end]) : :plain
    names = Tuple(Symbol(:argument_, i) for i in eachindex(types))
    call = :(jcall($(names...)))
    TraceableSource(names, kind === :row ? :(_julia_row($call)) : kind === :unsure ? :(_julia_held_unsure()) : call, StanBlocks)
end

function deffun_source(f, argument_types::Type{<:Tuple})
    StanBlocks._with_slic_read() do
        hasmethod(f, argument_types) || return nothing
        if f === StanBlocks._deffun_julia_alloc || f === StanBlocks._deffun_julia_alloc_type
            return allocation_source(f, argument_types)
        elseif f === StanBlocks._julia_held_call || f === StanBlocks._julia_held_apply
            return held_source(f, argument_types)
        end
        method = which(f, argument_types)
        source = StanBlocks._deffun_julia_source(method.sig)
        isnothing(source) && return nothing
        original, names, body, mod, assumptions = source
        original === method || return nothing
        # Methods defined since then can have changed what the source relies on.
        changed = StanBlocks._deffun_julia_outdated(assumptions, mod, argument_types)
        isnothing(changed) || (body = :($(StanBlocks._julia_source_outdated)($(Val(changed)))))
        TraceableSource(names, body, mod)
    end
end

function __init__()
    register_source_provider!(deffun_source)
end

end
