"""
Verify `slic: what a closure was given before a plate is held before its loop`.

A closure keeps the value that it was given (`g = hl_add(w[1])`), also if a later statement
writes into `w`. Where a `@plate` or `@scan` cell writes into it, the value is held before the
loop, so its variable is one of the model. What a cell itself holds belongs to the cell.
"""
@testmodule HeldBeforeLoops begin
    using StanBlocks
    import BridgeStan
    import StanBlocks.stan: @deffun
    @deffun begin
        @inline hl_set!(w, x) = begin w[1] = x; w end
        @inline hl_add(s) = z -> z + s
        # The closure is given `s`, and only one branch calls it after `s` has changed.
        @inline hl_branch(x, k) = begin
            s = 2.0 * x
            g = hl_add(s)
            t = 0.0
            if k > 1
                s = s + 1.0
                t = g(x)
            else
                s = s - 1.0
            end
            t + s
        end
        # The closure is never called, so what it was given isn't needed.
        @inline hl_unread(x, k) = begin
            s = 1.0 * x
            if k > 1
                g = hl_add(s)
                s = s + 1.0
            end
            s
        end
    end
    hl_branch_julia(x, k) = k > 1 ? (x + 2x) + (2x + 1) : 2x - 1
    const data = (; d=0.5, u=[2.0, 3.0, 5.0], y=[0.1, 0.2, 0.3], n=3, ks=[1, 2, 3])
    model(stmts...) = StanBlocks.stan.SlicModel(Expr(:block, :(m ~ std_normal()), stmts...), Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    normlp(x, mean) = sum(@. -0.5 * (x - mean)^2 - 0.5 * log(2pi))
    lp(program, m) = BridgeStan.log_density(StanBlocks.stan.instantiate(program).model, [m]; propto=false)
end

@testitem "slic: what a closure was given before a plate is held before its loop" tags=[:slic, :deffun, :regression, :bridgestan] setup=[StanBlocksImports, HeldBeforeLoops] begin
    using .HeldBeforeLoops: data, model, lp, normlp, hl_branch_julia
    (; d, u, y, ks) = data
    given = (:(w::vector[1]), :(hl_set!(w, d)), :(g = hl_add(w[1])))
    m = 0.7
    cases = (
        "a plate" => model(given..., :(begin
            @plate for i in 1:3
                hl_set!(w, u[i])
                y[i] ~ normal(g(m), 1.0)
            end
        end)) => normlp(y, m + d),
        "a cell that doesn't call it" => model(given..., :(h = g(m)), :(begin
            @plate for i in 1:3
                hl_set!(w, u[i])
                y[i] ~ normal(h, 1.0)
            end
        end)) => normlp(y, m + d),
        "a do-form plate" => model(given..., :(h ~ plate(u) do e
            hl_set!(w, e)
            g(m)
        end), :(y ~ normal(h, 1.0))) => normlp(y, m + d),
        "a nested plate" => model(given..., :(begin
            @plate for i in 1:3
                @plate for j in 1:2
                    hl_set!(w, u[j])
                    q[j] = g(m) * u[j]
                end
                y[i] ~ normal(q[1] + q[2], 1.0)
            end
        end)) => normlp(y, (m + d) * (u[1] + u[2])),
        "a scan" => model(given..., :(begin
            @scan begin
                h[1] = m
                for i in 2:3
                    hl_set!(w, u[i])
                    h[i] = g(h[i-1])
                end
            end
        end), :(y ~ normal(h, 1.0))) => normlp(y, m .+ d .* (0:2)),
        "a range that the cell changes" => model(:(k::int[1]), :(hl_set!(k, n)), :(begin
            @plate for i in 1:k[1]
                hl_set!(k, 1)
                y[i] ~ normal(m, 1.0)
            end
        end)) => normlp(y, m),
        "a value that the cell holds" => model(:(begin
            @plate for i in 1:3
                y[i] ~ normal(hl_branch(m, ks[i]), 1.0)
            end
        end)) => normlp(y, hl_branch_julia.(m, ks)),
    )
    for (label, (program, likelihood)) in cases
        @testset "$label" begin
            @test lp(program, m) ≈ normlp(m, 0.0) + likelihood
        end
    end
end

@testitem "slic: a cell doesn't hold a value that nothing reads" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, HeldBeforeLoops] begin
    using .HeldBeforeLoops: model
    import StanBlocks.stan: stan_code
    held(call) = occursin("source__il", stan_code(model(:(begin
        @plate for i in 1:3
            y[i] ~ normal($call, 1.0)
        end
    end))))
    @test held(:(hl_branch(m, ks[i])))
    @test !held(:(hl_unread(m, ks[i])))
end
