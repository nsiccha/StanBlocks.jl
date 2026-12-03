using Pkg, TOML

Pkg.activate(@__DIR__)
# Julia 1.10 ignores [sources]: install the published source overrides and
# develop this checkout explicitly, as in the other integration environment.
sources = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]
withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
    Pkg.add([PackageSpec(; name, url=source["url"], rev=source["rev"])
        for (name, source) in sources if haskey(source, "url")])
    Pkg.develop(path=normpath(joinpath(@__DIR__, "../..")))
end
Pkg.instantiate()
Pkg.precompile()
