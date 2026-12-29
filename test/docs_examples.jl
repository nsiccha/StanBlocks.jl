"""
The golf page of the docs shows stored results. The docs build refuses them if the Stan code of the
model is another one than they were computed with, but it runs only after a landing. If this test
fails, run `julia --project=docs research/golf/fit.jl` and commit what it writes.
"""
@testitem "docs: the golf results belong to the current Stan code" tags=[:slic, :regression] begin
    golf = joinpath(@__DIR__, "..", "research", "golf")
    example = Module(:GolfExample)
    Base.include(example, joinpath(golf, "model.jl"))
    code = Base.invokelatest(example.stan_code, example.model)
    @test occursin("stan_source_sha256 = \"$(bytes2hex(StanBlocks.SHA.sha256(code)))\"", read(joinpath(golf, "receipt.toml"), String))
end
