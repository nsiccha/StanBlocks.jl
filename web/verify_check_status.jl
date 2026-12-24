# Verify what the dashboard reports about a check of a posterior: that a failed
# one shows as FAIL on later requests, that a recheck goes on after a failure, and
# that clearing forgets it.
#
#     julia --project=web web/verify_check_status.jl
#
# Exits nonzero on a failure. A script beside the app and not a `@testitem`,
# because the package's test environment does not hold the app. The failing
# posteriors are made up: PosteriorDB has none of that name, so every check of one
# throws. The passing check only transpiles, so no C++ toolchain is needed.

using PosteriorDBWeb
using PosteriorDBWeb: AppContext, CheckResults
using PosteriorDBWeb.HTMXObjects: ERROR_DIR, dispatch, route!

const PASSING = "eight_schools-eight_schools_centered"
const FAILING = ["made_up-first", "made_up-second"]
const CACHE = mktempdir()
ERROR_DIR[] = mktempdir()

# The app as `serve` starts it, on a cache folder of its own.
start() = route!(AppContext(; __cache_path__=CACHE, posterior_names=[FAILING; PASSING],
    check_results=CheckResults(; __cache_path__=CACHE)))
get_page(path; headers=[]) = dispatch(:GET, path; headers, operation_policy=:blocking)
body(path) = String(get_page(path).body)
# The lines a route answers with, without the page around them.
answer(path) = split(String(get_page(path; headers=["HX-Request" => "true"]).body), '\n'; keepempty=false)
listed(status) = answer("/checks/transpile/filter/$status")
# The row of a posterior in the table, up to its hidden detail row.
row(name) = first(split(last(split(body("/"), "id=\"row-$name\""; limit=2)), "id=\"detail-$name\""))

failures = String[]
check(name, cond) = cond ? println("  ok    $name") : (println("  FAIL  $name"); push!(failures, name))

start()
println("Before any check:")
check("every check is unchecked", listed("unchecked") == [FAILING; PASSING])
check("the table says neither FAIL nor PASS", !occursin(r"FAIL|PASS", join(row.([FAILING; PASSING]))))

println("\nA failed check:")
check("the request reports the error", get_page("/posterior/$(FAILING[1])/check/transpile").status >= 400)
check("a later request lists it as failed", listed("fail") == FAILING[1:1])
check("its row says FAIL", occursin("FAIL", row(FAILING[1])))
check("its page says FAIL and offers another run",
      occursin("FAIL", body("/posterior/$(FAILING[1])/model")) && occursin("Re-run", body("/posterior/$(FAILING[1])/model")))
check("its other checks are still unchecked",
      answer("/checks/compile/filter/unchecked") == [FAILING; PASSING])
check("the other posterior is still unchecked", FAILING[2] in listed("unchecked"))

println("\nA recheck:")
check("one that fails again does not stop the others",
      answer("/checks/transpile/recheck/all") == ["FAIL $(FAILING[1])", "FAIL $(FAILING[2])", "PASS $PASSING"])
check("the failed ones are listed", listed("fail") == FAILING)
check("the passed one is listed", listed("pass") == [PASSING])
check("its row says PASS", occursin("PASS", row(PASSING)))
check("each error is in the error log", length(readdir(ERROR_DIR[])) >= 3)
check("only the failed ones run again",
      answer("/checks/transpile/recheck/fail") == "FAIL " .* FAILING)

println("\nCleared:")
check("the answer names the posterior", occursin(FAILING[1], body("/posterior/$(FAILING[1])/clear_cache")))
check("a cleared failure is unchecked", listed("unchecked") == FAILING[1:1])

println("\nA restarted app:")
start()
check("knows what passed", listed("pass") == [PASSING])
check("does not know the failures", listed("unchecked") == FAILING)
get_page("/posterior/$(FAILING[1])/check/transpile")
check("has a failure and a pass to forget", listed("unchecked") == FAILING[2:2])
get_page("/clear_cache")
check("knows nothing once everything is cleared", listed("unchecked") == [FAILING; PASSING])
check("answers a check with its new state", occursin("PASS", body("/posterior/$PASSING/check/transpile")))
check("refuses a check it does not have", get_page("/checks/made_up/filter").status >= 400)

if !isempty(failures)
    println("\n$(length(failures)) FAILURE(S):")
    foreach(f -> println("  - $f"), failures)
    exit(1)
end
println("\nAll checks passed.")
