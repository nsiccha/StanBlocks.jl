"""
A new definition of a `@deffun @juliacompat` function replaces its Julia method, also where a
precompiled package defines the function.

StanBlocks kept its list of Julia methods in memory, and what a package adds to that while it
is precompiled isn't saved. The package's own methods then looked like methods written in
plain Julia, which are never replaced (todo 1d1mmdb).
"""
@testitem "slic: a function of a precompiled package gets the Julia method of a new definition" tags=[:slic, :deffun, :regression] begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    packages = mktempdir()
    # A new id each time, so that a second run in one session doesn't meet the loaded packages.
    write_package(name, deps, source) = begin
        uuid = string(Base.UUID(rand(UInt128)))
        mkpath(joinpath(packages, name, "src"))
        write(joinpath(packages, name, "Project.toml"), """
            name = "$name"
            uuid = "$uuid"
            version = "0.1.0"

            [deps]
            StanBlocks = "$(Base.PkgId(StanBlocks).uuid)"
            $deps
            """)
        write(joinpath(packages, name, "src", "$name.jl"), source)
        Base.PkgId(Base.UUID(uuid), name)
    end
    first_package = write_package("StanBlocksTestDefines", "", """
        module StanBlocksTestDefines
        using StanBlocks
        import StanBlocks.stan: @deffun
        plain(x) = 1.0
        @deffun @juliacompat begin
            scaled(x::vector[n])::vector[n] = begin 2.0 * x end
            total(x::vector[n])::real = begin sum(scaled(x)) end
            of_row(x::row_vector[n])::real = begin sum(x) end
            extended(x::vector[n])::real = begin sum(x) end
            beside(x::vector[n])::real = begin sum(x) end
            taken(x::vector[n])::real = begin sum(x) end
        end
        beside(x::Real) = 100.0
        end
        """)
    second_package = write_package("StanBlocksTestExtends",
        "StanBlocksTestDefines = \"$(first_package.uuid)\"", """
        module StanBlocksTestExtends
        using StanBlocks
        import StanBlocks.stan: @deffun
        import StanBlocksTestDefines: extended, beside, taken
        @deffun @juliacompat extended(x::real)::real = begin 10.0 * x end
        # The first package has a Julia method with this signature, and keeps it.
        @deffun @juliacompat beside(x::real)::real = begin 2.0 * x end
        @deffun @juliacompat taken(x::any_vector[n])::real = begin 3.0 * sum(x) end
        end
        """)
    # The compiled files go to a folder of their own.
    pushfirst!(DEPOT_PATH, mktempdir())
    push!(LOAD_PATH, packages)
    defines = try
        module_of(id) = (m = Base.require(id); @test Base.isprecompiled(id); m)
        module_of(second_package)
        module_of(first_package)
    finally
        filter!(!=(packages), LOAD_PATH)
        popfirst!(DEPOT_PATH)
    end
    value(name, args...) = Base.invokelatest(getglobal(defines, name), args...)
    @test value(:scaled, [1.0, 2.0]) == [2.0, 4.0]
    # The method that the second package adds.
    @test value(:extended, 3.0) == 30.0
    @test value(:extended, [1.0, 2.0]) == 3.0
    @test value(:beside, 3.0) == 100.0
    @test value(:beside, [1.0, 2.0]) == 3.0
    @test value(:taken, [1.0, 2.0]) == 3.0

    Core.eval(defines, :(@deffun @juliacompat scaled(x::vector[n])::vector[n] = begin 5.0 * x end))
    @test value(:scaled, [1.0, 2.0]) == [5.0, 10.0]
    @test value(:total, [1.0, 2.0]) == 15.0
    @test length(methods(getglobal(defines, :scaled))) == 1
    # A method written in plain Julia stays.
    Core.eval(defines, :(@deffun @juliacompat plain(x::real)::real = begin 2.0 * x end))
    @test value(:plain, 3.0) == 1.0
    # Two signatures of Stan that are one in Julia are refused, as within a module.
    @test_throws "collision" Core.eval(defines, :(@deffun @juliacompat of_row(x::any_vector[n])::real = begin 2.0 * sum(x) end))
    @test value(:of_row, [1.0, 2.0]) == 3.0
end
