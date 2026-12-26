# The lint that all our documentation sites share, from the DocsFits commit that
# Project.toml pins. It needs no installed package: `julia docs/lint.jl`.
# Through git, because raw.githubusercontent.com refuses some GitHub runners (503).
using TOML
include("pages.jl")
let source = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["DocsFits"], dir = mktempdir()
    run(`git clone -q --no-checkout $(source["url"]) $dir`)
    run(`git -C $dir checkout -q --detach $(source["rev"])`)
    include(joinpath(dir, "src", "Lint.jl"))
end
Lint.lint_docs(@__DIR__, PAGES; figure="DocsExamples.figure(",
    example_contains=["DocsExamples.model_block(", "DocsExamples.reproduce("])
