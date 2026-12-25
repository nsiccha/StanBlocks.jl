using Documenter, DocumenterVitepress, StanBlocks, BridgeStan
using AlgebraOfVega: write_vitepress_head
using DocsFits: vitepress_theme_install

include("examples.jl")
include("lint.jl")  # also defines `PAGES`

const DEVBRANCH = "devibe"

# DocsFits' script draws the figures, and AlgebraOfVega supplies what it loads. Both
# write into `src`, where Git ignores them. The site serves every script itself.
let site = joinpath(@__DIR__, "src", ".vitepress")
    vitepress_theme_install(joinpath(site, "theme"))
    write_vitepress_head(joinpath(site, "vega-head.mts"), joinpath(@__DIR__, "src", "public"); source=:vendor)
end

# The model-source panels run stanc before an example compiles a model, so
# BridgeStan's lazy compiler setup has not run yet on a fresh machine.
let path = BridgeStan.get_bridgestan_path(; download = true)
    StanBlocks.with_toolchain_lock(path) do
        target = Sys.iswindows() ? "bin/stanc.exe" : "bin/stanc"
        stanc = joinpath(path, target)
        isfile(stanc) || run(`make -C $path $target`)
        isfile(stanc) || error("BridgeStan setup has no stanc binary at $stanc")
    end
end

makedocs(
    sitename = "StanBlocks.jl",
    modules = [StanBlocks],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/StanBlocks.jl",
        devurl = "dev",
        devbranch = DEVBRANCH,
        build_vitepress = false,
    ),
    pages = PAGES,
    checkdocs = :exports,
    warnonly = false,
)

# The examples' sources and receipts are copied only into the build tree.
DocsExamples.publish_assets(joinpath(@__DIR__, "build", ".documenter", "public"))
# VitePress builds here, after these files are in place, not inside makedocs. Only
# makedocs' own build installs the npm packages, so install them for a clean checkout.
cd(@__DIR__) do
    run(`$(DocumenterVitepress.npm_cmd()) install --engine-strict --strict-peer-deps --no-audit --no-fund`)
end
DocumenterVitepress.build_docs(joinpath(@__DIR__, "build"))
DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/StanBlocks.jl",
    devbranch = DEVBRANCH,
    push_preview = true,
)
