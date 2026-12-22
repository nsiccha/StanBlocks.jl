using SelectiveTests
# Load the package without copying its exports into `Main`. Fresh-workspace
# integration tests must not pass through `forward!`'s last-resort Main lookup.
import StanBlocks

# Items with these tags need packages that the ordinary test environment lacks.
# `test/<tag>/runtests.jl` runs them in their own environment and sets the variable.
const OPTIONAL_SUITES = (reactivekernels="STANBLOCKS_TEST_REACTIVEKERNELS",
                         symbolics="STANBLOCKS_TEST_SYMBOLICS")

function skip_optional_suite(item)
    for (tag, variable) in pairs(OPTIONAL_SUITES)
        tag in item.tags && get(ENV, variable, "") != "true" &&
            return "runs only when $variable=true"
    end
    return nothing
end

function annotate_github_failure(err)
    get(ENV, "GITHUB_ACTIONS", "") == "true" || return

    # The public Actions API exposes annotations even when GitHub withholds the
    # raw job log. A TestSetException's normal display contains only aggregate
    # counts, while `errors_and_fails` carries the actionable nested exception
    # and backtrace. Preserve a few of those in one queryable annotation;
    # workflow-command messages require percent/newline escaping. Keep below
    # GitHub's annotation payload ceiling.
    report = sprint() do io
        showerror(io, err)
        hasproperty(err, :errors_and_fails) || return
        for (i, failure) in enumerate(Iterators.take(err.errors_and_fails, 3))
            println(io, "\n\nFailure $i:")
            show(io, failure)
        end
    end
    message = first(report, min(length(report), 60_000))
    escaped = replace(message, '%' => "%25", '\r' => "%0D", '\n' => "%0A")
    println("::error title=StanBlocks test failure::", escaped)
end

# `?run_test_items` explains the arguments. Here `--file` and `--name` select by a
# case-insensitive part, and an item needs every `--tag`, because the optional
# suites add their own tag to the caller's.
try
    run_test_items(; root=dirname(@__DIR__), item_flag="--htmxo-test", verbose=true,
                   matches=(text, part) -> occursin(lowercase(part), lowercase(text)),
                   tags=all, skip=skip_optional_suite)
catch err
    annotate_github_failure(err)
    rethrow()
end
