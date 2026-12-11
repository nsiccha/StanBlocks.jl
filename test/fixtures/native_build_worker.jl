# Exercise the production artifact layer in separate processes without loading
# the unrelated DSL/compiler. All inputs name this test's own worktree/env.
# StanBlocks' own dependencies load by UUID: under `Pkg.test` they are not
# direct dependencies of the sandbox project, which also drops `@stdlib`.
using BridgeStan
const SHA = Base.require(Base.PkgId(Base.UUID("ea8e919c-243c-51af-8825-aaa63cd721ce"), "SHA"))
const FileWatching = Base.require(Base.PkgId(
    Base.UUID("7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"), "FileWatching"))
using .FileWatching: Pidfile, watch_file
const JSON = Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"), "JSON"))
include(ARGS[1])
directory, index = ARGS[2], parse(Int, ARGS[3])
ENV["STANBLOCKS_BUILD_DIR"] = directory
write(joinpath(directory, "ready-$index"), "ready")
while !isfile(joinpath(directory, "start"))
    sleep(0.01)
end
source = "data { real y; } parameters { real theta; } model { theta ~ normal(0, 1); y ~ normal(theta, 1); }"
model = _instantiate_artifact(source, JSON.json((; y=Float64(index)));
    path=nothing, make_args=["STAN_THREADS=true"], warn=false)
@assert BridgeStan.param_names(model) == ["theta"]
println("RESULT ", BridgeStan.log_density(model, [0.0]))
