# SelectiveTests tests the command line itself (`run_test_items`). These are the
# choices `test/runtests.jl` and the optional suites' runners make on top of it.
@testitem "test runner: loose file and name matching, optional suites, failure annotation" tags=[:regression] begin
    function run_runner(args...; runner="runtests.jl", env...)
        path = joinpath(pkgdir(StanBlocks), "test", runner)
        settings = ["GITHUB_ACTIONS" => "false", "STANBLOCKS_TEST_SYMBOLICS" => nothing,
                    "STANBLOCKS_TEST_REACTIVEKERNELS" => nothing]
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $path $args`,
                     settings..., (string(name) => value for (name, value) in env)...)
        out, err = IOBuffer(), IOBuffer()
        process = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
        out, err = String(take!(out)), String(take!(err))
        return (; ok=success(process), out, err, listed=filter(startswith("test/"), split(out, r"\r?\n")))
    end

    empty_data = "test/empty_data.jl::slic: bottom-eltype empty data preserves the integer-array contract"
    boolean_data = "test/boolean_data.jl::slic: Boolean data serializes as Stan integers across containers"
    # The parts match in any case; only the exact keys are exact.
    loose = run_runner("--list", "--htmxo-test=$empty_data", "--htmxo-test", boolean_data,
                       "--file=EMPTY_DATA", "--name=Bottom-Eltype")
    @test loose.ok
    @test loose.listed == [empty_data]

    # The ordinary environment lacks what an optional suite needs, and says so
    # before any item runs. GitHub shows the reason as an annotation.
    refused = run_runner("--tag=symbolics"; GITHUB_ACTIONS="true")
    @test !refused.ok
    @test occursin("runs only when STANBLOCKS_TEST_SYMBOLICS=true", refused.err)
    @test occursin(r"^::error title=StanBlocks test failure::.*STANBLOCKS_TEST_SYMBOLICS=true"m, refused.out)
    @test !occursin("Test Summary", refused.out)

    # A suite's own runner enables it, and narrows the caller's selection to it.
    symbolics = run_runner("--list", "--tag=slic"; runner=joinpath("symbolics", "runtests.jl"))
    @test symbolics.ok
    @test !isempty(symbolics.listed)
    @test all(startswith("test/ode_jacobian.jl::"), symbolics.listed)
    kernels = run_runner("--list"; runner=joinpath("reactivekernels", "runtests.jl"))
    @test kernels.ok
    @test !isempty(kernels.listed)
    @test all(startswith("test/reactivekernels_"), kernels.listed)
end
