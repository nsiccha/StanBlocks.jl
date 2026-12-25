using TestItemRunner

# Loading StanBlocks must leave the compiled code of packages loaded before it
# usable. A `show` method on a `Type` matches every call that prints a type not
# known at compile time, and an `==`, `hash` or `nameof` method on a subtype of
# `Function` every comparison, dictionary lookup or `nameof` of functions, in any
# package. Julia then discards that code and compiles it again: 30 s of machine
# code in one session (snags `loading-stanbloc-ad0a6d69` and
# `nameof-method-fo-c3c7fab3`). A fresh process compiles one function of each
# kind, loads StanBlocks and looks whether their code is still valid.
@testitem "loading StanBlocks keeps other packages' compiled code" tags=[:slic, :regression] begin
    using StanBlocks

    probe = raw"""
    # Only StanBlocks' own methods are under test, so load its dependencies first.
    for dependency in ARGS
        name, uuid = split(dependency, '=')
        Base.require(Base.PkgId(Base.UUID(uuid), name))
    end

    names_type(x::Ref{Any}) = string("a ", typeof(x[]))
    compares_functions(fs::Vector{Function}) = fs[1] == fs[2]
    looks_up_function(d::Dict{Function,Int}, fs::Vector{Function}) = haskey(d, fs[1])
    names_function(fs::Vector{Function}) = nameof(fs[1])
    const FS = Function[sin, cos]
    names_type(Ref{Any}(1)), compares_functions(FS), looks_up_function(Dict{Function,Int}(sin => 1), FS), names_function(FS)

    is_valid(f) = any(Base.specializations(only(methods(f)))) do mi
        isdefined(mi, :cache) || return false
        code = mi.cache
        while true
            code.max_world == typemax(UInt) && return true
            isdefined(code, :next) || return false
            code = code.next
        end
    end
    report(when) = for f in (names_type, compares_functions, looks_up_function, names_function)
        println(when, '\t', nameof(f), '\t', is_valid(f))
    end

    report("compiled")
    using StanBlocks
    report("loaded")
    # Positive control: the method shapes StanBlocks must not define.
    struct ControlType end
    Base.show(io::IO, ::Type{ControlType}) = print(io, "control")
    struct ControlFunction <: Function end
    Base.:(==)(::ControlFunction, ::ControlFunction) = true
    Base.hash(::ControlFunction, h::UInt) = h
    Base.nameof(::ControlFunction) = :control
    report("control")
    """
    dependencies = Base.parsed_toml(joinpath(pkgdir(StanBlocks), "Project.toml"))["deps"]
    arguments = ["$name=$uuid" for (name, uuid) in dependencies]
    output = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $probe $arguments`, String)
    valid = Dict((when, name) => value == "true" for (when, name, value) in split.(split(chomp(output), '\n'), '\t'))
    @test length(valid) == 12
    for name in ("names_type", "compares_functions", "looks_up_function", "names_function")
        @test (name, valid[("compiled", name)]) == (name, true)
        @test (name, valid[("loaded", name)]) == (name, true)
        @test (name, valid[("control", name)]) == (name, false)
    end
end
