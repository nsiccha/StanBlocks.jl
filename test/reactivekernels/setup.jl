include("../ci_instantiate.jl")
instantiate_test_project(@__DIR__)
Pkg.precompile()
