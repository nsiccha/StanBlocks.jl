module PosteriorDBWeb

using HTMXObjects
# `using Treebars` (no symbol list — we only need its `__init__` to fire and
# activate HTMXObjectsTreebarsExt, which is what makes `RecordingRoutes`
# show live polling progress instead of blocking).
using Treebars
using HTMXObjects: RecordingRoutes
using DynamicObjects
import PosteriorDB
using StanBlocks
import StanBlocks: slic_implementation
import StanBlocks.stan: stan_code, instantiate
using LogDensityProblems
using Statistics, Random
using StanLogDensityProblems


pdb() = PosteriorDB.database()


# --- Stanc badge/error helpers (used in stanc @include, card.index, and gallery_card) ---
#
# Rendered via HTMXObjects' semantic vocabulary (`SemanticStatus` /
# `SemanticSection` + `SemanticCode`), the ten-element set SbPMX upstreamed: a
# stanc verdict is a genuine status, and the rejection text is compiler output
# shown as a code block. Styling keys off the meaning, not hand-rolled markup.

# Render a stanc pass/fail status from a Bool. `nothing` → empty string (no sidecar yet).
stanc_badge(ok::Bool) = ok ?
    SemanticStatus(:ok; detail="stanc accepted the generated Stan code") :
    SemanticStatus(:fail; detail="stanc rejected the generated Stan code — see error below")
stanc_badge(::Nothing) = ""
stanc_badge(sidecar::AbstractString) = stanc_badge(sidecar == "OK")

# Render a stanc error section. Returns `""` for nothing/empty/"OK";
# otherwise shows the compiler output as a code block.
stanc_error_block(::Nothing) = ""
function stanc_error_block(sidecar::AbstractString)
    (isempty(sidecar) || sidecar == "OK") && return ""
    SemanticDisclosure("stanc rejected the generated Stan code", SemanticCode(:text, sidecar))
end


# --- Test helpers (throw on failure; route safety wrapper renders the error article) ---

transpile_check(post) = (code=stan_code(post),)

# `stanc_check(code)` lives upstream in StanBlocks (src/slic_stan/test.jl) and
# is imported via `using StanBlocks`. Discovery: $STANC_PATH → BridgeStan's
# bin/stanc, or error. The previous local fallback to a hardcoded cmdstan
# path is intentionally dropped.

compile_check(post) = (dimension=LogDensityProblems.dimension(instantiate(post)),)

function compare_logdensities(reference, test; stat_f=median, m=200)
    n = LogDensityProblems.dimension(test)
    X = randn((n, m))
    reference_lpdfs = [LogDensityProblems.logdensity(reference, x) for x in eachcol(X)]
    test_lpdfs = [LogDensityProblems.logdensity(test, x) for x in eachcol(X)]
    finite_idxs = filter(i -> isfinite(reference_lpdfs[i] + test_lpdfs[i]), 1:m)
    length(finite_idxs) == 0 && return nothing
    ref = reference_lpdfs[finite_idxs]
    tst = test_lpdfs[finite_idxs]
    adjusted = tst .+ median(ref - tst)
    (;
        absolute_constant_difference=stat_f(abs.(ref .- tst)),
        relative_remaining_difference=stat_f(abs.((ref .- adjusted) ./ ref))
    )
end

function correct_check(posterior)
    post = slic_implementation(posterior)
    problem = instantiate(post)
    ref_stan_path = PosteriorDB.path(PosteriorDB.implementation(PosteriorDB.model(posterior), "stan"))
    ref_data = PosteriorDB.load(PosteriorDB.dataset(posterior), String)
    ref_problem = StanLogDensityProblems.StanProblem(ref_stan_path, ref_data; nan_on_error=true, make_args=["STAN_THREADS=true"])
    result = compare_logdensities(ref_problem, problem)
    isnothing(result) && error("No finite evaluations")
    result.relative_remaining_difference < 1e-6 ||
        error("Relative difference: $(result.relative_remaining_difference)")
    (stats=result,)
end

# Repo root (web/src/ → web/ → repo root). Used for sandbox, cache, docs paths.
_REPO_ROOT = dirname(dirname(@__DIR__))

# --- Posterior checks --------------------------------------------------------

# What the dashboard checks of a PosteriorDB posterior. `run` throws on a failure.
const POSTERIOR_CHECKS = (;
    transpile=(; label="Transpiles", run=post -> transpile_check(slic_implementation(post))),
    compile=(; label="Compiles", run=post -> compile_check(slic_implementation(post))),
    correct=(; label="Correct", run=correct_check),
)

# The results of the checks, in one object for as long as the app runs. A failed
# check leaves no file, and every request builds an `AppContext` of its own, so
# only an object that outlives the request still knows of the failure. After a
# restart a failed check is unchecked again; one that passed is read from disk.
@dynamicstruct struct CheckResults
    __cache_path__ = joinpath(_REPO_ROOT, "web", "cache")
    # Computed again on each read as long as it fails.
    @cached result(name::String, kind::Symbol) =
        POSTERIOR_CHECKS[kind].run(PosteriorDB.posterior(pdb(), name))
end

"""
    check_status(results, name, kind) -> :ready, :failed or :unstarted

How the check `kind` of the posterior `name` stands: passed, failed at its last
run, or not run, a run in progress included. Runs nothing.
"""
function check_status(results, name, kind)
    haskey(POSTERIOR_CHECKS, kind) || error("There is no check `$kind`, only ", join(keys(POSTERIOR_CHECKS), ", "))
    state = DynamicObjects.materialization_state(results, :result, String(name), kind)
    # `:stored_partial` is an empty file, left by a run that was cut off.
    state in (:ready, :stored) ? :ready : state in (:failed, :stored_partial) ? :failed : :unstarted
end

# --- Sandbox gallery (read-only view of `web/sandbox/`) ----------------------
#
# Reuses the existing on-disk sandbox dir as a read-only `HTMXObjects.Gallery`.
# The interactive `/sandbox` editor is left untouched — the gallery exposes
# the *same files* via the new `gallery_grid` primitive so the docs
# `record_gallery` flow can ship the entire sandbox as static recordings.
_SANDBOX_GALLERY_DIR = joinpath(_REPO_ROOT, "web", "sandbox")
_sandbox_gallery = Gallery(_SANDBOX_GALLERY_DIR)

# Where the `/sandbox` editor writes: Run, Rename, Delete, Toggle expect and the
# compile/stanc results. Unset, this is `web/sandbox` itself, as in a
# development checkout. A deployment whose checkout must stay clean (the gordito
# one-off service, `deploy/gordito/launch.sh`: the KB refuses to restart or
# switch a dirty checkout) sets `STANBLOCKS_SANDBOX_DIR` to a folder outside
# it. The editor then lists the repository's snippets plus the saved ones, reads
# each snippet file from the save folder first, and leaves the repository's
# snippets as committed. Read when the app builds its sandbox, not at precompile.
function _sandbox_save_dir()
    dir = strip(get(ENV, "STANBLOCKS_SANDBOX_DIR", ""))
    isempty(dir) ? _SANDBOX_GALLERY_DIR : abspath(expanduser(dir))
end

# Recording configuration. The IP that actually drives `record!` lives
# upstream as `HTMXObjects.RECORDING_STATE` (its own `:parallel` cache);
# this `SbAppData` only carries the wiring (`recording_dir`,
# `recording_base`, `recording_paths`) consumed by the
# `@include record_gallery = RecordingRoutes(…)` mount on `AppContext`.
# Any future polling IP can live here; the DO cache is always threadsafe
# now (`cache_type` was removed 2026-07-07, decision 2canrl).
@dynamicstruct struct SbAppData
    recording_dir  = joinpath(_REPO_ROOT, "docs", "src", "public", "live-sb")
    recording_base = get(ENV, "RECORD_BASE_PREFIX", "/StanBlocks.jl/dev/live-sb")
    recording_paths = let ids = [it.id for it in _sandbox_gallery.items]
        vcat(["/sandbox/gallery"],
             ["/sandbox/snippet/$id" for id in ids])
    end
end

const APPDATA = SbAppData()


@htmx struct AppContext

    # Recording wiring (`recording_dir`, `recording_base`, `recording_paths`)
    # lives on `APPDATA` so the canonical `@include record_gallery =
    # RecordingRoutes(…)` mount below can pull the field values at struct-
    # definition time. The actual recording IP cache lives upstream on
    # `HTMXObjects.RECORDING_STATE` (`:parallel`); `APPDATA` only carries
    # the configuration.
    __appdata__ = APPDATA

    __cache_path__ = joinpath(_REPO_ROOT, "web", "cache")

    # `__init__` hands `route!` one object, which every request then shares.
    check_results = CheckResults()

    @cached posterior_names = sort([
        pn for pn in PosteriorDB.posterior_names(pdb())
        if !isnothing(slic_implementation(PosteriorDB.posterior(pdb(), pn)))
    ])

    # All per-posterior data, rendering, and routes. Mounted at
    # `/posterior/<name>/...`. `check_action(kind)` renders one check from its
    # state in `check_results`.
    @include posterior(name::String) = begin
        # `_convert_param(::AbstractString, ::Type{<:AbstractString})` is a
        # no-op in HTMXObjects, so `name::String` only affects
        # dispatch — the value still arrives as `SubString`. PosteriorDB
        # requires `String`.
        pdb_posterior = PosteriorDB.posterior(pdb(), String(name))

        detail_id = "detail-$name"
        toggle    = "on click toggle @hidden on #$detail_id"

        dataset_name, model_name = let parts = split(name, "-"; limit=2)
            length(parts) == 2 ? (parts[1], parts[2]) : (name, "")
        end

        @include check_action(kind::Symbol) = begin
            label     = POSTERIOR_CHECKS[kind].label
            check_url = "/posterior/$name/check/$kind"
            status    = check_status(check_results, name, kind)
            target    = "#$(__parent__.detail_id)"
            on_load   = "on htmx:afterOnLoad if not me.hasAttribute('data-batch') then remove @hidden from $target end remove @data-batch from me"

            cell = if status == :unstarted
                h.td("-"; data_status="muted",
                    hx_get=check_url, hx_target=target, hx_swap="innerHTML", _=on_load)
            elseif status == :failed
                h.td("FAIL"; data_status="error",
                    hx_get=check_url, hx_target=target, hx_swap="innerHTML", _=on_load)
            else
                h.td("PASS"; data_status="success",
                    _="on click toggle @hidden on $target")
            end

            # Reads `result` only when it is there: a failed one would run again.
            section = if status == :unstarted
                ""
            elseif status == :failed
                h.section(
                    h.p(h.strong(label, ": "), status_badge(:failed; label="FAIL"), " ",
                        h.a("Re-run to view error"; hx_get=check_url, hx_target="closest tr", hx_swap="outerHTML")),
                )
            else
                result = check_results.result(String(name), kind)
                h.section(
                    h.p(h.strong(label, ": "), status_badge(:done; label="PASS")),
                    hasproperty(result, :code) ? h.details(
                        h.summary("Generated Stan code"),
                        h.pre(result.code; class="pdb-stan-output");
                        open=""
                    ) : "",
                    hasproperty(result, :stats) ? h.p(
                        h.strong("Stats: "),
                        "abs diff = $(result.stats.absolute_constant_difference), rel diff = $(result.stats.relative_remaining_difference)"
                    ) : "",
                )
            end
        end
        check_actions = [check_action(kind) for kind in keys(POSTERIOR_CHECKS)]

        # Dashboard banner color: red if any check has failed; green only when all
        # have passed; otherwise neutral (some not run).
        banner_status = let statuses = [action.status for action in check_actions]
            any(==(:failed), statuses) ? "error" : all(==(:ready), statuses) ? "success" : "accent"
        end

        summary_cells = [
            h.td(name; _=toggle),
            h.td(dataset_name; _=toggle),
            h.td(model_name; _=toggle),
            [action.cell for action in check_actions]...,
        ]

        row = [
            h.tr(summary_cells...; id="row-$name"),
            h.tr(; id=detail_id, hidden=""),
        ]

        updated_summary = h.tr(summary_cells...;
            id="row-$name", hx_swap_oob="outerHTML:#row-$name")

        detail = h.td(; colspan="6")(
            h.div(; class="htmxo-status-banner", data_status=banner_status)(
                h.h4(name),
                [action.section for action in check_actions]...,
            )
        )

        # Per-check route bundle: /posterior/<name>/check/<kind>. A check that
        # passed is not run again until it is cleared.
        @include check = begin
            do_check(kind::Symbol) = begin
                # First the check, then what renders its new state.
                check_results.result(String(name), kind)
                [__parent__.detail, h.template(__parent__.updated_summary)]
            end
            @get transpile() = do_check(:transpile)
            @get compile()   = do_check(:compile)
            @get correct()   = do_check(:correct)
        end

        @get clear_cache() = begin
            for kind in keys(POSTERIOR_CHECKS)
                @clear_cache! check_results.result(String(name), kind)
            end
            h.p("Cache cleared for $name")
        end

        # Read reference Stan on-demand (only /ref route needs it, not the index).
        @get ref() = read(
            PosteriorDB.path(PosteriorDB.implementation(PosteriorDB.model(pdb_posterior), "stan")),
            String)

        @get model() = h.div(detail)
    end

    @get index() = h.div(
        h.h2("PosteriorDB Models ($(length(posterior_names)) implemented)"),
        h.input(;
            type="search",
            id="search",
            placeholder="Filter posteriors...",
            _="on input set query to my value.toLowerCase() for row in <tr/> in #posterior-tbody if row.textContent.toLowerCase() contains query remove @hidden from row else add @hidden to row end end on keydown[key is 'Enter'] halt the event for row in <tr[id^='row-']/> in #posterior-tbody if row matches ':not([hidden])' set target to null for cell in <td[data-status]:not([data-status='success'])/> in row if target is null set target to cell end end if target is not null add @data-batch to target send click to target end end end",
        ),
        h.table(class="striped htmxo-sortable-table"; role="grid")(
            h.thead(
                h.tr(
                    h.th("Posterior"; _="on click call sortTable(0, me)"),
                    h.th("Dataset"; _="on click call sortTable(1, me)"),
                    h.th("Model"; _="on click call sortTable(2, me)"),
                    h.th("Transpiles"; _="on click call sortTable(3, me)"),
                    h.th("Compiles"; _="on click call sortTable(4, me)"),
                    h.th("Correct"; _="on click call sortTable(5, me)"),
                )
            ),
            h.tbody(reduce(vcat, [posterior(pn).row for pn in posterior_names]; init=[])...; id="posterior-tbody")
        ),
    )

    __page__(content) = htmx(
        h.body(
            h.header(class="container")(
                h.h1("StanBlocks.jl PosteriorDB Dashboard"),
                h.nav(h.a("PosteriorDB"; href=__self__), " | ", h.a("Tests"; href=__self__/"tests"), " | ", h.a("Sandbox"; href=__self__/"sandbox"), " | ", h.a("Gallery"; href=__self__/"sandbox/gallery"), " | ", h.a("Structure"; href=__self__/"structure")),
            ),
            h.main(class="container")(h.div(content; id="content"))
        );
        pico_version="2",
        extra_head=(
            h.style("""
                :root { --pico-font-size: 100%; }

                .htmxo-status-banner section { margin-bottom: 0.5rem; }
                .pdb-stan-output { white-space: pre-wrap; max-height: 400px; overflow: auto; font-size: 0.85em; }

                .pdb-sandbox-toolbar { display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; }
                .pdb-sandbox-toolbar > h3 { margin: 0; }
                .pdb-sandbox-toolbar > button { padding: 0.2rem 0.6rem; }

                .pdb-code-large { max-height: 600px; overflow: auto; }
                .pdb-snippet-input { font-family: monospace; width: 100%; resize: vertical; margin: 0; }
                .pdb-snippet-output { max-height: 200px; overflow: auto; cursor: default; }
                .pdb-snippet-header { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
                .pdb-name-input { outline: none; min-width: 3em; }
                .pdb-icon-btn { margin: 0; padding: 0.1rem 0.4rem; }
                .pdb-icon-btn[data-variant="text"] { font-size: 0.75em; }
                .pdb-icon-btn[data-variant="del"]  { color: var(--pico-del-color); }
                .pdb-icon-link { text-decoration: none; color: inherit; padding: 0.1rem 0.4rem; }
                .pdb-snippet-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; }
                .pdb-snippet-result-row { padding: 0.1rem 0; font-family: monospace; font-size: 0.85em; }
                .pdb-stanc-output { font-size: 0.85em; max-height: 300px; overflow: auto; white-space: pre-wrap; }

                /* Wide-layout pages opt in by emitting their root with `data-layout="wide"`. */
                main.container:has([data-layout="wide"]) { max-width: 100%; padding: 0 1rem; }
                #content:has(> [data-layout="wide"])    { max-width: 100%; }
            """),
            htmxo_gallery_styles(),
            htmxo_syntax_head()...,
            h.script("document.addEventListener('DOMContentLoaded',function(){document.body.addEventListener('htmx:afterSettle',function(){document.querySelectorAll('code[class*=\"language-\"]').forEach(function(el){if(!el.querySelector('span.token')){Prism.highlightElement(el);}});});});"),
            sortable_table_js(),
            sortable_table_styles(),
        ),
    )

    # --- Test routes (via @include — registers under /tests/) ---
    @include tests = TestRoutes(project=pkgdir(StanBlocks))

    @get clear_cache() = begin
        DynamicObjects.clear_cache!(check_results, :result)
        foreach(rm, Base.filter(f -> endswith(f, ".sjl"), readdir(__cache_path__; join=true)))
        h.p("Cache cleared")
    end

    # DO/HTMXO type-tree introspection. `DynamicObjects.structure` returns a
    # `Node{:pre, …}` that's `Base.showable("text/html", …)` — Cobweb auto-
    # renders HTML-showable children, so embedding it directly works.
    @get structure() = h.div(
        h.h2("AppContext type structure"),
        h.p(h.small("DynamicObjects.structure(AppContext) — bond colors mark identical worst-case dependency sets")),
        DynamicObjects.structure(AppContext),
    )

    # Per-check-kind routes for batch operations across all posteriors.
    # Mounted at `/checks/<check>/{filter|recheck}[/<status>]`.
    @include checks(check::String) = begin
        kind = Symbol(check)

        names_with(status::String) = begin
            out = String[]
            for pn in __parent__.posterior_names
                s = check_status(check_results, pn, kind)
                show = status == "pass"      ? s == :ready    :
                       status == "fail"      ? s == :failed   :
                       status == "unchecked" ? s == :unstarted : true
                show && push!(out, pn)
            end
            out
        end

        @get filter(status::String="all") = join(names_with(status), "\n")

        # Batch recheck, one line per posterior. One that fails again does not stop
        # the others; its error goes to the error log.
        @get recheck(status::String="fail") = begin
            lines = String[]
            for pn in names_with(status)
                outcome = try
                    check_results.result(pn, kind)
                    "PASS"
                catch err
                    DynamicObjects.unwrap_error(err) isa InterruptException && rethrow()
                    record_error(err, catch_backtrace(), __req__)
                    "FAIL"
                end
                push!(lines, "$outcome $pn")
            end
            join(lines, "\n")
        end
    end

    # --- Sandbox: interactive SLIC editor + read-only gallery ---
    #
    # All sandbox-related state, helpers, and routes live in this `@include`
    # bundle. URLs mount under `/sandbox/...`; per-snippet routes live under
    # `/sandbox/snippet/<name>/...` via the indexed `@include snippet(name)`
    # sub-bundle. See `SbAppData.record_gallery` for the recording driver,
    # which hardcodes the public URL list.
    @include sandbox = begin
        # The repository's snippets, and the folder every write goes to (the
        # same folder unless STANBLOCKS_SANDBOX_DIR names another; see
        # `_sandbox_save_dir`).
        path = _SANDBOX_GALLERY_DIR
        save_path = _sandbox_save_dir()

        # A snippet's file (`suffix` "" for the code, ".status", ".expect", …):
        # the save folder's copy when it has one, else the repository's.
        snippet_file(name, suffix) = let saved = joinpath(save_path, name * ".jl" * suffix)
            isfile(saved) ? saved : joinpath(path, name * ".jl" * suffix)
        end

        snippets() = begin
            isdir(path) || mkpath(path)
            isdir(save_path) || mkpath(save_path)
            local names = sort!(unique!([f[1:end-3] for dir in unique([path, save_path])
                                         for f in readdir(dir) if endswith(f, ".jl")]))
            Pair{String,String}[name => read(snippet_file(name, ""), String) for name in names]
        end

        # Per-`code` derivations: transpile, render the result, render the
        # editor form. `result` evaluates user-typed SLIC source (throws on
        # parse / transpile failure — `snippet(name).card` wraps this in
        # `safely(; obj=__self__)` to contain errors).
        @include draft(code) = begin
            result = begin
                exprs = Meta.parseall(code).args
                rv = nothing
                for expr in exprs
                    expr isa LineNumberNode && continue
                    rv = Base.eval(@__MODULE__, expr)
                end
                m = rv::StanBlocks.stan.SlicModel
                # Descriptor-driven transpile (the SbPMX pattern): build the
                # model's `stan_descriptor`, read its derived operations / model
                # inputs / outputs, and run the `:transpile` operation for the
                # Stan source — rather than calling `stan_code` directly.
                # `invokelatest` because the eval above may define new @deffun
                # methods the descriptor has to dispatch on; the whole read runs
                # inside one closure so it all sees the latest world.
                descriptor = Base.invokelatest(stan_descriptor, m)
                meta = Base.invokelatest(descriptor) do d
                    (operations=join(string.(getproperty.(d.operations, :name)), ", "),
                     inputs=join([string(i.name) for i in d.inputs if !i.derived && !i.inlined], ", "),
                     outputs=join(string.(getproperty.(d.outputs, :name)), ", "),
                     code=stan_execute(d, :transpile))
                end
                (model=m, descriptor=descriptor, operations=meta.operations,
                 inputs=meta.inputs, outputs=meta.outputs, code=meta.code)
            end

            output = h.div(; id="sandbox-output")(
                SemanticGroup(
                    SemanticStatus(:ok; detail="transpiled to Stan"),
                    SemanticFields(
                        operations=result.operations,
                        inputs=isempty(result.inputs) ? "—" : result.inputs,
                        outputs=isempty(result.outputs) ? "—" : result.outputs,
                    ),
                    SemanticCode(:stan, result.code),
                ),
            )

            editor(; name="", target="#sandbox-output", standalone=false) = h.form(;
                hx_post=__parent__/"run", hx_target=target, hx_swap="outerHTML",
            )(
                name == "" ? "" : h.input(; name="name", type="hidden", value=name),
                standalone ? h.input(; name="standalone", type="hidden", value="1") : "",
                h.textarea(code; name="code", rows="15",
                    class="pdb-snippet-input",
                    _="on keydown[(shiftKey or ctrlKey) and key is 'Enter'] halt the event send submit to closest <form/> on keydown[key is 'Escape'] halt the event set editor to closest .pdb-snippet-editor add @hidden to editor remove @hidden from previous <pre/> from editor"),
            )
        end

        default_slic_code = """@slic (;y=randn(10)) begin
        mu ~ normal(0, 1)
        sigma ~ gamma(1, 1)
        y ~ normal(mu, sigma)
    end"""

        # Per-snippet bundle. Owns ALL per-name derivations and per-snippet
        # routes (mounted at `/sandbox/snippet/<name>/...`).
        @include snippet(name::String) = begin
            file_path = __parent__.snippet_file(name, "")
            # Writes (code and sidecars) go to the save folder.
            saved_path = joinpath(__parent__.save_path, name * ".jl")
            # Only a snippet with code in the save folder can be renamed or
            # deleted: with a separate save folder, a repository snippet stays
            # as committed (saving an edit of it adds a copy that takes
            # precedence). Without one, every snippet qualifies, as before.
            writable = isfile(saved_path)
            code = read(file_path, String)

            read_sidecar(suffix; default=nothing) = let p = __parent__.snippet_file(name, ".$suffix")
                isfile(p) ? read(p, String) : default
            end
            status = read_sidecar("status")
            stan_sidecar = read_sidecar("stan")
            expect = read_sidecar("expect"; default="pass")
            should_fail = expect == "fail"

            # Delegate draft(code) to sandbox so sub-structs (card, stanc) can
            # reach it via a single __parent__ instead of __parent__.__parent__.
            draft(code) = __parent__.draft(code)

            # Stanc verification: cached sidecar (read at construction), the
            # render fragments that depend on it, and the live re-run route.
            # Mounted at `/sandbox/snippet/<name>/stanc`.
            @include stanc = begin
                sidecar = read_sidecar("stanc")

                badge       = stanc_badge(sidecar)
                error_block = stanc_error_block(sidecar)

                @get index() = begin
                    r = __parent__.draft(code).result
                    sc = stanc_check(r.code)
                    if sc.ok
                        h.div(h.span("stanc: OK"; data_status="success"),
                            isempty(sc.output) ? "" : h.pre(sc.output; class="pdb-stanc-output"))
                    else
                        h.div(h.span("stanc: FAIL"; data_status="error"),
                            h.pre(sc.output; class="pdb-stanc-output"))
                    end
                end
            end

            # Sort key: 0 unexpected fail, 1 untried, 2 stanc fails, 3 pass, 4 xfail.
            sort_key = begin
                ok = isnothing(status) ? nothing : status == "PASS"
                stanc_ok = isnothing(stanc.sidecar) ? nothing : stanc.sidecar == "OK"
                if !isnothing(ok) && !ok && !should_fail
                    0
                elseif isnothing(ok)
                    1
                elseif ok && !isnothing(stanc_ok) && !stanc_ok
                    2
                elseif ok
                    3
                else
                    4
                end
            end

            # Card rendering: id (DOM id), the cheap `lazy` variant (cached
            # sidecar state, no re-eval), the heavy `full` variant
            # (re-evaluates, writes status/stan/stanc sidecars). Both
            # variants share `id`, `snippet_header`, and the editor block.
            @include card = begin
                id = "snippet-$name"
                snippet_url = __parent__   # the snippet's URL (parent-prefix)

                snippet_header(name_node, badge_node, stanc_node;
                        refresh_url, standalone=false, show_macroexpand=false) =
                    h.div(; class="pdb-snippet-header")(
                        name_node,
                        badge_node, stanc_node,
                        h.button("↻"; type="button", class="pdb-icon-btn",
                            hx_get=refresh_url, hx_target="#$id", hx_swap="outerHTML"),
                        h.button(should_fail ? "xfail" : "should pass";
                            type="button", class="pdb-icon-btn", data_variant="text",
                            hx_get=snippet_url/"toggle_expect", hx_target="#$id", hx_swap="outerHTML"),
                        writable ?
                            h.button("✕"; type="button", class="pdb-icon-btn", data_variant="del",
                                hx_delete=snippet_url/"delete", hx_target="#$id", hx_swap="outerHTML",
                                hx_confirm="Delete snippet '$name'?") : "",
                        standalone ? "" : h.a("⧉"; href=snippet_url, target="_blank", class="pdb-icon-link"),
                        show_macroexpand ?
                            h.a("macro"; href=snippet_url/"macroexpand", target="_blank",
                                class="pdb-icon-link", title="Show macroexpanded code") : "",
                    )

                code_block(; standalone=false) = h.div(
                    h.pre(h.code(code; class="language-julia");
                        class="pdb-snippet-output",
                        title="Ctrl+click to edit",
                        _="on click[ctrlKey or shiftKey] halt the event set editor to the next .pdb-snippet-editor add @hidden to me remove @hidden from editor focus() the first <textarea/> in editor"),
                    h.div(; class="pdb-snippet-editor", hidden="")(
                        __parent__.draft(code).editor(; name, target="#$id", standalone),
                    ),
                )

                # Heavy: re-evaluates code, writes status/stan/stanc sidecars,
                # renders the full card. Wraps eval in `safely` so transpile
                # errors render as a contained error article.
                index(; standalone=false) = safely(; obj=__parent__) do
                    d = __parent__.draft(code)
                    mkpath(dirname(saved_path))
                    write("$saved_path.status", "PASS")
                    write("$saved_path.stan", d.result.code)
                    sc = stanc_check(d.result.code)
                    write("$saved_path.stanc", sc.ok ? "OK" : sc.output)
                    refresh_url = standalone ? snippet_url : snippet_url/"refresh"
                    badge = should_fail ?
                        SemanticStatus(:warn; detail="XPASS — expected failure but transpiled; toggle 'should pass' if intentional") :
                        SemanticStatus(:ok; detail="PASS")
                    h.div(; id, class="htmxo-status-banner", data_status="success")(
                        snippet_header(
                            writable ?
                                h.strong(name; contenteditable="true", class="pdb-name-input",
                                    _="on blur if my textContent.trim() is not '$name' fetch $(snippet_url/"rename")?to=\${my.textContent.trim()} then put the result into #$id.outerHTML") :
                                h.strong(name),
                            badge,
                            stanc_badge(sc.ok);
                            refresh_url,
                            standalone,
                            show_macroexpand=true,
                        ),
                        code_block(; standalone),
                        stanc_error_block(sc.ok ? "" : sc.output),
                        standalone ? d.output :
                        h.details(
                            h.summary("Stan code"),
                            d.output,
                        ),
                    )
                end

                # Cheap: renders cached sidecar state, no re-eval. Used by
                # the gallery grid and the editor's snippet list.
                lazy = begin
                    banner_status = isnothing(status) ? "accent" :
                        status == "PASS" ? "success" :
                        should_fail ? "warning" : "error"
                    badge = isnothing(status) ? "" :
                        status == "PASS" ? SemanticStatus(:ok; detail="PASS") :
                        should_fail ? SemanticStatus(:warn; detail="XFAIL") :
                        SemanticStatus(:fail; detail=status)
                    h.div(; id, class="htmxo-status-banner", data_status=banner_status)(
                        snippet_header(
                            h.strong(name),
                            badge,
                            stanc.badge;
                            refresh_url=snippet_url/"refresh",
                        ),
                        code_block(),
                        stanc.error_block,
                    )
                end
            end

            @get index() = card.index(standalone=true)
            @get refresh() = card.index()

            @get macroexpand() = begin
                exprs = Meta.parseall(code).args
                mod = @__MODULE__
                expanded = String[]
                for expr in exprs
                    expr isa LineNumberNode && continue
                    ex = Base.macroexpand(mod, expr)
                    push!(expanded, sprint(Base.show_unquoted, ex))
                end
                h.pre(h.code(join(expanded, "\n\n"); class="language-julia"))
            end

            @get rename(; to="") = begin
                local target = strip(to)
                isempty(target) && return card.index()
                writable || error("snippet '$name' is a repository snippet, and this app saves to " *
                    "$(__parent__.save_path), not into its checkout; rename it in a development checkout")
                local new_path = joinpath(__parent__.save_path, target * ".jl")
                # The sidecars move with the code, so none is left under the
                # old name for a later snippet of that name to show.
                for suffix in ("", ".status", ".expect", ".stanc", ".stan")
                    isfile(saved_path * suffix) && mv(saved_path * suffix, new_path * suffix; force=true)
                end
                __parent__.snippet(String(target)).card.index()
            end

            @get toggle_expect() = begin
                ep = "$saved_path.expect"
                mkpath(dirname(ep))
                write(ep, expect == "fail" ? "pass" : "fail")
                __parent__.snippet(name).card.lazy
            end

            @delete delete() = begin
                writable || error("snippet '$name' is a repository snippet, and this app saves to " *
                    "$(__parent__.save_path), not into its checkout; delete it in a development checkout")
                for suffix in ("", ".status", ".expect", ".stanc", ".stan")
                    fp = saved_path * suffix
                    isfile(fp) && rm(fp)
                end
                # Deleting a saved copy of a repository snippet shows the
                # repository's version again.
                isfile(joinpath(__parent__.path, name * ".jl")) ?
                    __parent__.snippet(name).card.lazy : ""
            end
        end

        # Read-only gallery card renderer — reads sidecar state via the
        # per-snippet bundle. Stan source is shown only when cached
        # (`.jl.stan` written by `snippet(name).card` on editor view, or by
        # the recording flow). Eval-into-`Main` is too expensive +
        # state-polluting to run 132× on every gallery render.
        # Read-only gallery card, composed from HTMXObjects' semantic vocabulary
        # (`SemanticCard` / `SemanticStatus` / `SemanticSection` / `SemanticCode`) —
        # the SbPMX presentation pattern. Interactive editing lives on `/sandbox`;
        # here each snippet is pure presentation reading its cached sidecars.
        gallery_card(item) = safely(; obj=__self__, req=__req__) do
            s = snippet(item.id)
            transpile_state = isnothing(s.status) ? :pending :
                              s.status == "PASS" ? :ok : :fail
            transpile_detail = isnothing(s.status) ? "not compiled" :
                               s.status == "PASS" ? "transpiles" : "transpile failed"
            head = Any[SemanticStatus(transpile_state; detail=transpile_detail)]
            s.stanc.badge == "" || push!(head, s.stanc.badge)
            push!(head, SemanticLink("View snippet", __self__/"snippet/$(item.id)"))
            children = Any[SemanticGroup(head...)]
            isempty(item.description) || push!(children, SemanticProse(item.description))
            push!(children, SemanticCode(:julia, s.code))
            transpile_state == :fail &&
                push!(children, SemanticDisclosure("Transpile error", SemanticCode(:text, strip(s.status))))
            isnothing(s.stan_sidecar) ||
                push!(children, SemanticDisclosure("Generated Stan", SemanticCode(:stan, s.stan_sidecar)))
            s.stanc.error_block == "" || push!(children, s.stanc.error_block)
            SemanticCard(item.title, children...; anchor=item.id)
        end

        # Per-snippet `safely` wrap: a broken probe (its card-task throwing
        # `TaskFailedException`) renders a contained error card instead of
        # 500-ing every route that calls `list()` (run, refresh_all, index).
        list() = h.div(; id="snippet-list", class="pdb-snippet-grid")(
            [safely(; obj=snippet(name)) do
                snippet(name).card.lazy
            end for (name, _) in sort(snippets(), by=p -> (snippet(first(p)).sort_key, first(p)))]...
        )

        # Batch compile bundle. Mounted at `/sandbox/compile/...`.
        # `one(name, code)` writes the PASS sidecar on success or the
        # one-line error message in the FAIL sidecar; `summary(items)`
        # renders the batch summary (the route safety wrapper isn't a fit
        # for individual entries — we want the summary to render even if
        # some entries fail).
        @include compile = begin
            one(name, code) = begin
                t0 = time()
                ok, msg = try
                    r = __parent__.draft(code).result
                    write(joinpath(__parent__.save_path, name * ".jl.stan"), r.code)
                    true, ""
                catch e
                    false, String(first(split(sprint(showerror, e), "\n")))
                end
                write(joinpath(__parent__.save_path, name * ".jl.status"), ok ? "PASS" : msg)
                (name=name, ok=ok, msg=msg, dt=time() - t0)
            end

            summary(items) = begin
                results = [one(n, c) for (n, c) in items]
                n_pass = count(r -> r.ok, results)
                n_fail = length(results) - n_pass
                total_time = sum(r -> r.dt, results; init=0.0)
                h.div(
                    h.p(
                        h.strong("$(n_pass)/$(length(results)) passed"),
                        n_fail > 0 ? h.span(" ($n_fail failed)"; data_status="error") : "",
                        h.small(" in $(round(total_time; digits=2))s"),
                    ),
                    [h.div(; class="pdb-snippet-result-row")(
                        h.span(r.ok ? "PASS" : "FAIL"; data_status=r.ok ? "success" : "error"),
                        " ", r.name,
                        h.small(" $(round(r.dt*1000; digits=0))ms"),
                        r.ok ? "" : h.small(" - ", r.msg; data_status="error"),
                    ) for r in results]...,
                )
            end

            @get all() = summary(__parent__.snippets())

            @get failures() = begin
                to_compile = Base.filter(__parent__.snippets()) do (n, _)
                    s = __parent__.snippet(n)
                    isnothing(s.status) || (s.status != "PASS" && !s.should_fail)
                end
                isempty(to_compile) ? h.p("No unexpected failures or untried snippets") : summary(to_compile)
            end
        end

        @get index() = h.div(; data_layout="wide")(
            h.h2("SLIC Sandbox"),
            h.div(; class="pdb-sandbox-toolbar")(
                h.h3("Saved Snippets"),
                h.button("Compile Failures"; type="button",
                    hx_get=__self__/"compile/failures", hx_target="#compile-all-output", hx_swap="innerHTML"),
                h.button("Spot Check (5)"; type="button",
                    hx_get=__self__/"spot_check", hx_target="#compile-all-output", hx_swap="innerHTML"),
                h.button("Compile All"; type="button",
                    hx_get=__self__/"compile/all", hx_target="#compile-all-output", hx_swap="innerHTML"),
                h.button("Verify stanc"; type="button",
                    hx_get=__self__/"stanc_all", hx_target="#compile-all-output", hx_swap="innerHTML"),
            ),
            list(),
            h.div(; id="compile-all-output")(""),
            h.h3("New"),
            draft(default_slic_code).editor(),
            h.div(; id="sandbox-output")(""),
        )

        @post run(; code="", name="", standalone="") = begin
            local from_card = !isempty(strip(name))
            local snippet_name = String(strip(name))
            if isempty(snippet_name)
                local m = match(r"@slic\s+(?:\([^)]*\)\s+)?begin\s*\n\s*(\w+)", code)
                local base = isnothing(m) ? "snippet" : m[1]
                local existing = first.(snippets())
                snippet_name = base
                local i = 1
                while snippet_name in existing
                    i += 1
                    snippet_name = "$(base)_$i"
                end
            end
            isdir(save_path) || mkpath(save_path)
            write(joinpath(save_path, snippet_name * ".jl"), code)
            if from_card
                snippet(snippet_name).card.index(standalone=standalone=="1")
            else
                [draft(code).output, h.template(list())]
            end
        end

        @get refresh_all() = list()

        @get spot_check(; n="5") = begin
            num = parse(Int, n)
            passes = Base.filter(snippets()) do (nm, _)
                s = snippet(nm).status
                !isnothing(s) && s == "PASS"
            end
            sample = passes[Random.randperm(length(passes))[1:min(num, length(passes))]]
            isempty(sample) ? h.p("No passing snippets to spot check") : compile.summary(sample)
        end

        @get stanc_all() = begin
            items = snippets()
            results = map(items) do (nm, _)
                s = snippet(nm)
                if isnothing(s.stan_sidecar)
                    (name=nm, ok=nothing, output="no cached .stan — compile first")
                else
                    sc = stanc_check(s.stan_sidecar)
                    (name=nm, ok=sc.ok, output=sc.output)
                end
            end
            verified = count(r -> r.ok === true, results)
            failed = count(r -> r.ok === false, results)
            skipped = count(r -> isnothing(r.ok), results)
            h.div(
                h.p(
                    h.strong("stanc: $verified verified"),
                    failed > 0 ? h.span(", $failed failed"; data_status="error") : "",
                    skipped > 0 ? h.span(", $skipped skipped"; data_status="muted") : "",
                ),
                [h.div(; class="pdb-snippet-result-row")(
                    isnothing(r.ok) ? h.span("SKIP"; data_status="muted") :
                    r.ok ? h.span("OK"; data_status="success") : h.span("FAIL"; data_status="error"),
                    " ", r.name,
                    (!isnothing(r.ok) && !r.ok) ? h.small(" - ", r.output; data_status="error") : "",
                ) for r in results]...,
            )
        end

        # Read-only view of `web/sandbox/` rendered via
        # `HTMXObjects.gallery_grid`. Same files as `/sandbox` but no editor
        # / CRUD; this is what the docs `record_gallery` flow ships as
        # static recordings. `__page__` provides the chrome and gallery
        # styles; this route returns bare content with `data-layout="wide"`.
        @get gallery() = h.div(; data_layout="wide")(
            gallery_grid(_sandbox_gallery.items;
                section_titles=_sandbox_gallery.section_titles,
                card_renderer=gallery_card),
        )
    end

    # `/record_gallery` — canonical `RecordingRoutes` mount. Dumps
    # `/sandbox/gallery` + every `/sandbox/snippet/<id>` URL into
    # `docs/src/public/live-sb/`. `?force=true` invalidates the upstream
    # `RECORDING_STATE` cache and re-records. Override the deploy URL prefix
    # via `RECORD_BASE_PREFIX` (handled in `SbAppData.recording_base`).
    @include record_gallery = RecordingRoutes(;
        app_type=AppContext,
        paths=__appdata__.recording_paths,
        record_dir=__appdata__.recording_dir,
        record_base=__appdata__.recording_base,
        label="Recording StanBlocks sandbox gallery",
    )

end

function __init__()
    # Mount with the operation transport SbPMX uses (src/SbPMX.jl __init__).
    # `:auto` is already the framework default — a route that declares nothing
    # polls without blocking — so this is the explicit, self-documenting form:
    # slow sandbox operations (transpile + stanc + BridgeStan) poll for progress
    # rather than blocking the request past the grace window.
    route!(AppContext(; check_results=CheckResults());
        operation_policy=OperationPolicy(:auto; poll_interval="200ms", keep_progress=true))
end

end # module PosteriorDBWeb
