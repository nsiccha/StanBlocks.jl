"""
Verify `slic: a value conditional in a data-only size has resolved dims`.

Snag stan-descriptor-031aa848 (from a downstream module): a `@deffun` whose
result is sized by a ternary of data-only ints, `vector[D > 0 ? D : A + B - 1]`,
emitted a valid Stan program, but `stan_descriptor` could not evaluate the
output's `dims`: its data-only evaluator looked `ternary` up as a function and
found none. A value conditional (`cond ? a : b`, `a && b`, `a || b`) is Stan's
own lazy operator, so the descriptor evaluates it as Stan does and runs only
the operands Stan runs: an unselected `ks[1]` of an empty `ks` never runs.
"""
@testitem "slic: a value conditional in a data-only size has resolved dims" tags=[:slic, :descriptor, :regression] setup=[StanBlocksImports] begin
    dims(m, names) = (d = Dict(o.name => o.dims for o in stan_descriptor(m).outputs);
        Dict(n => d[n] for n in names))

    # The reported shape: a `@deffun` result sized by a ternary with a keyword
    # cap, bound at model scope from parameters (a transformed parameter).
    @deffun prefix_of(a::vector[A], b::vector[B]; D::int = 0)::vector[D > 0 ? D : A + B - 1] =
        head(append_row(a, b), D > 0 ? D : A + B - 1)
    sized = @slic (; n = 3, m = 4, cap = 2, y = 0.0) begin
        a::vector[n] ~ std_normal()
        b::vector[m] ~ std_normal()
        whole = prefix_of(a, b)
        part = prefix_of(a, b; D = cap)
        y ~ normal(sum(whole) + sum(part), 1.0)
    end
    @test occursin(r"vector\[\(\(\w+ > 0\) \? \w+ : ", stan_code(sized))
    @test dims(sized, (:whole, :part)) == Dict(:whole => (6,), :part => (2,))
    # Rebinding re-evaluates, and a zero cap takes the other branch.
    rebound = StanBlocks.stan_model(sized)(; n = 2, m = 2, cap = 0, y = 0.0)
    @test dims(rebound, (:whole, :part)) == Dict(:whole => (3,), :part => (3,))

    # Model-scope conditionals are transformed data that sizes read. `&&` and
    # `||` give Stan's int, and only the operands Stan evaluates run: with an
    # empty `ks`, `ks[1]` is in an unselected operand and must not be read.
    picked = @slic (; ks = [4, 1], K = 3, y = 0.0) begin
        n_u = length(ks) > 0 && ks[1] > 2 ? ks[1] : K
        n_v = length(ks) == 0 || K > 5 ? 1 : 2
        u::vector[n_u] ~ std_normal()
        v::vector[n_v] ~ std_normal()
        s ~ normal(0.0, 1.0; lower = K > 5 ? 1.0 : 0.0)
        y ~ normal(sum(u) + sum(v) + s, 1.0)
    end
    lower(m) = only(o for o in stan_descriptor(m).outputs if o.name === :s).constraint_values.lower
    @test dims(picked, (:u, :v)) == Dict(:u => (4,), :v => (2,))
    @test lower(picked) == 0.0
    empty_ks = StanBlocks.stan_model(picked)(; ks = Int[], K = 3, y = 0.0)
    @test dims(empty_ks, (:u, :v)) == Dict(:u => (3,), :v => (1,))
    large_k = StanBlocks.stan_model(picked)(; ks = [1], K = 7, y = 0.0)
    @test dims(large_k, (:u, :v)) == Dict(:u => (7,), :v => (1,))
    @test lower(large_k) == 1.0
end
