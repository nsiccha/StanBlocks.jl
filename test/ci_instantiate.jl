#     julia --project=test test/ci_instantiate.jl
#
# The optional integration suites call the same setup with their own project.
using Pkg, TOML

function instantiate_test_project(project)
    Pkg.activate(project)
    withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
        if VERSION < v"1.11"
            develop_test_sources(project)
        else
            # Pkg honors the active project's [sources] on Julia 1.11+.
            Pkg.develop(path=dirname(@__DIR__))
        end
    end
    Pkg.instantiate()
end

# Julia 1.10 ignores [sources]. Resolve the Git dependencies together first
# so unregistered packages are available when we develop this checkout.
function develop_test_sources(project)
    sources = TOML.parsefile(joinpath(project, "Project.toml"))["sources"]
    specs = [PackageSpec(; name, url=source["url"], rev=get(source, "rev", nothing),
                 subdir=get(source, "subdir", nothing))
             for (name, source) in sources if haskey(source, "url")]
    paths = mktempdir() do bootstrap
        try
            Pkg.activate(bootstrap)
            isempty(specs) || Pkg.add(specs)
            names = Set(spec.name for spec in specs)
            [PackageSpec(path=info.source) for info in values(Pkg.dependencies()) if info.name in names]
        finally
            Pkg.activate(project)
        end
    end
    Pkg.develop([PackageSpec(path=dirname(@__DIR__)); paths])
    # Restore the published revisions (including BridgeStan's julia subdir).
    # Only StanBlocks itself remains a local path dependency.
    isempty(specs) || Pkg.add(specs)
end

if abspath(PROGRAM_FILE) == @__FILE__
    instantiate_test_project(@__DIR__)
end
