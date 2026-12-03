# Instantiate the test environment the way CI does: develop this checkout into
# it, and take every package `test/Project.toml` sources by url from that url.
# Julia 1.11 and later honor `[sources]` themselves; Julia 1.10 ignores the
# table, so without the explicit add it would test against the registered
# release. BridgeStan comes from its dogfood line this way: its
# `release_memory` is what `test/release_memory.jl` calls.
#
#     julia --project=test test/ci_instantiate.jl
using Pkg, TOML

if VERSION < v"1.11"
    sources = get(TOML.parsefile(joinpath(@__DIR__, "Project.toml")), "sources", Dict{String,Any}())
    specs = [PackageSpec(; name, url=source["url"], rev=get(source, "rev", nothing),
                 subdir=get(source, "subdir", nothing))
             for (name, source) in sources if haskey(source, "url")]
    # Resolve declared Git sources independently first: Julia 1.10 ignores
    # [sources], and developing StanBlocks before an unregistered test
    # dependency is available fails during that first resolve.
    project = dirname(Base.active_project())
    mktempdir() do bootstrap
        source_paths = PackageSpec[]
        try
            Pkg.activate(bootstrap)
            withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
                isempty(specs) || Pkg.add(specs)
            end
            names = Set(spec.name for spec in specs)
            append!(source_paths, [PackageSpec(path=info.source)
                                   for info in values(Pkg.dependencies()) if info.name in names])
        finally
            Pkg.activate(project)
        end
        Pkg.develop([PackageSpec(path=dirname(@__DIR__)); source_paths])
        # Restore the declared URL/revision identities after the batched
        # develop; only StanBlocks itself remains a local path dependency.
        isempty(specs) || Pkg.add(specs)
    end
else
    Pkg.develop(path=dirname(@__DIR__))
end
Pkg.instantiate()
