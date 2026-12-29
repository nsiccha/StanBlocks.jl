"""
Verify `slic: what a closure was given before a plate is held before its loop`.

A closure keeps the value that it was given (`g = hl_add(w[1])`), also if a later statement
writes into `w`. Where a `@plate` or `@scan` cell writes into it, the value is held before the
loop, so its variable is one of the model. What a cell itself holds belongs to the cell.
"""
@testmodule HeldBeforeLoops begin
    using StanBlocks
    import BridgeStan
    import StanBlocks.stan: @deffun, @usertype, RaggedVector
    @deffun begin
        @inline hl_set!(w, x) = begin w[1] = x; w end
        @inline hl_replace!(A, x) = begin
            for i in 1:2
                A[1][1] = x
                A[1] = rep_vector(x, 2)
            end
            A
        end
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
        # The same in an `elseif`.
        @inline hl_unread_elseif(x, k) = begin
            s = 1.0 * x
            if k > 2
                s = s + 2.0
            elseif k > 1
                g = hl_add(s)
                s = s + 1.0
            end
            s
        end
    end
    hl_branch_julia(x, k) = k > 1 ? (x + 2x) + (2x + 1) : 2x - 1
    const data = (; d=0.5, u=[2.0, 3.0, 5.0], y=[0.1, 0.2, 0.3], n=3, ks=[1, 2, 3], ends=[1])
    model(stmts...) = StanBlocks.stan.SlicModel(Expr(:block, :(m ~ std_normal()), stmts...), Dict{Symbol,Any}(pairs(data)), @__MODULE__)
    # Submodels that write into the caller's `w` and then read what they were given.
    const hl_writes = @slic (; x=0.5) begin
        hl_set!(w, x)
        return f(a) * x
    end
    const hl_reads = @slic (; x=0.5) begin
        hl_set!(w, x)
        return v * a
    end
    const hl_entry = @slic (; x=0.5) begin
        hl_set!(w, x)
        return v[1] * a
    end
    const hl_replace = @slic begin
        hl_replace!(A, x)
        return v[1]
    end
    @slic hl_places(v, w, x, a) = begin
        hl_set!(w, x)
        return v * a
    end
    const hl_plates = @slic begin
        @plate for i in 1:3
            hl_set!(w, xs[i])
            q[i] = f(a)
        end
        return sum(q)
    end
    const hl_inside = @slic begin
        r ~ hl_writes(; f=f, w=w, x=x, a=a)
        return r + f(a)
    end
    const hl_makes = @slic begin
        h = hl_add(w[1])
        hl_set!(w, x)
        return h(a)
    end
    const hl_observed = @slic begin
        hl_set!(w, x)
        z ~ normal(f(a), 1.0)
        return z
    end
    # A closure written in the submodel reads its input `v`, also in a plate and after the submodel.
    const hl_writes_closure = @slic begin
        h = z -> z + v
        hl_set!(w, x)
        return h(a)
    end
    const hl_plates_closure = @slic begin
        h = z -> z + v
        @plate for i in 1:3
            hl_set!(w, xs[i])
            q[i] = h(a)
        end
        return sum(q)
    end
    const hl_gives = @slic begin
        hl_set!(w, x)
        return f
    end
    const hl_gives_closure = @slic begin
        hl_set!(w, x)
        return z -> z + v
    end
    const hl_after = @slic begin
        hl_set!(w, x)
        return hl_add(w[1])
    end
    const hl_calls = @slic begin
        return f(a)
    end
    # What holds the array itself shows the write.
    @usertype struct HlBox
        c::vector
        s::real
    end
    const hl_ragged = @slic begin
        hl_set!(w, x)
        return sum(rv[1]) * a
    end
    const hl_boxed = @slic begin
        hl_set!(w, x)
        return b.c[1] * a + b.s
    end
    const hl_reshaped = @slic begin
        hl_set!(w, x)
        return M[1, 1] * a
    end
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

"""
A submodel reads what it was given as the caller wrote it. If it writes into `w` first, `w[1]` is
another value then (todo `1gdiedt`).
"""
@testitem "slic: a submodel that writes into an array reads what it was given before" tags=[:slic, :deffun, :regression, :bridgestan] setup=[StanBlocksImports, HeldBeforeLoops] begin
    using .HeldBeforeLoops: data, model, lp, normlp
    (; d, u, y) = data
    m = 0.7
    start = (:(w::vector[1]), :(hl_set!(w, d)))
    given = (start..., :(g = hl_add(w[1])))
    ends = :(y ~ normal(r, 1.0))
    # Before each cell, `w[1]` is what the cell before it wrote.
    before = [d, u[1], u[2]]
    cases = (
        "a closure" => model(given..., :(r ~ hl_writes(; f=g, w=w, x=u[1], a=m)), ends) => normlp(y, (m + d) * u[1]),
        "a closure that the model calls afterwards" => model(given..., :(r ~ hl_writes(; f=g, w=w, x=u[1], a=m)), :(h = g(m)),
            :(y ~ normal(r + h, 1.0))) => normlp(y, (m + d) * u[1] + m + d),
        "a closure written in the call" => model(start..., :(r ~ hl_writes(; f=hl_add(w[1]), w=w, x=u[1], a=m)), ends) => normlp(y, (m + d) * u[1]),
        "a plate in the submodel" => model(given..., :(r ~ hl_plates(; f=g, w=w, xs=u, a=m)), ends) => normlp(y, 3 * (m + d)),
        "a submodel in the submodel" => model(given..., :(r ~ hl_inside(; f=g, w=w, x=u[1], a=m)), ends) => normlp(y, (m + d) * (u[1] + 1)),
        "a closure of the submodel" => model(start..., :(r ~ hl_makes(; w=w, x=u[1], a=m)), ends) => normlp(y, m + d),
        "an observation" => model(given..., :(y ~ hl_observed(; f=g, w=w, x=u[1], a=m))) => normlp(y, m + d),
        "a number" => model(start..., :(r ~ hl_reads(; v=w[1], w=w, x=u[1], a=m)), ends) => normlp(y, d * m),
        "a computed number" => model(start..., :(r ~ hl_reads(; v=2.0 * w[1] + 1.0, w=w, x=u[1], a=m)), ends) => normlp(y, (2d + 1) * m),
        "a number by its place" => model(start..., :(r ~ hl_places(w[1], w, u[1], m)), ends) => normlp(y, d * m),
        "a closure written in the submodel" => model(start..., :(r ~ hl_writes_closure(; v=w[1], w=w, x=u[1], a=m)), ends) => normlp(y, m + d),
        "such a closure in a plate" => model(start..., :(r ~ hl_plates_closure(; v=w[1], w=w, xs=u, a=m)), ends) => normlp(y, 3 * (m + d)),
        "a closure that the submodel gives back" => model(start..., :(r ~ hl_gives(; f=hl_add(w[1]), w=w, x=u[1])), :(y ~ normal(r(m), 1.0))) => normlp(y, m + d),
        "its own closure that it gives back" => model(start..., :(r ~ hl_gives_closure(; v=w[1], w=w, x=u[1])), :(hl_set!(w, u[2])),
            :(y ~ normal(r(m), 1.0))) => normlp(y, m + d),
        "a value captured after the write and before another" => model(start..., :(r ~ hl_after(; w=w, x=u[1])), :(hl_set!(w, u[2])),
            :(y ~ normal(r(m), 1.0))) => normlp(y, m + u[1]),
        "the caller's r_f and the input f of r" => model(:(r_f = z -> z + 10.0), :(r ~ hl_calls(; f=z -> z + 1.0, a=m)),
            :(y ~ normal(r + r_f(m), 1.0))) => normlp(y, (m + 1.0) + (m + 10.0)),
        "the same names across a write" => model(start..., :(r_f = z -> z + 10.0), :(r ~ hl_writes(; f=hl_add(w[1]), w=w, x=u[1], a=m)),
            :(y ~ normal(r + r_f(m), 1.0))) => normlp(y, (m + d) * u[1] + (m + 10.0)),
        "a ragged view of the array" => model(start..., :(r ~ hl_ragged(; rv=RaggedVector(w, ends), w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "the array in a type of one's own" => model(start..., :(r ~ hl_boxed(; b=HlBox(w, w[1]), w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m + d),
        "a selected field" => model(start..., :(r ~ hl_entry(; v=HlBox(w, d).c, w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "a selected named field" => model(start..., :(r ~ hl_entry(; v=(; p=w, q=d).p, w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "a selected tuple entry" => model(start..., :(r ~ hl_entry(; v=(w, d)[1], w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "a computed field" => model(start..., :(r ~ hl_entry(; v=HlBox(2.0 * w, d).c, w=w, x=u[1], a=m)), ends) => normlp(y, 2d * m),
        "a field selected on one side" => model(start..., :(r ~ hl_entry(; v=n > 1 ? HlBox(w, w[1]).c : w, w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "a scalar field" => model(start..., :(r ~ hl_reads(; v=(w, w[1])[2], w=w, x=u[1], a=m)), ends) => normlp(y, d * m),
        "the array in another shape" => model(start..., :(r ~ hl_reshaped(; M=reshape(w, 1, 1), w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        # The array itself is the one that the submodel writes into, in Julia too.
        "the array" => model(start..., :(r ~ hl_entry(; v=w, w=w, x=u[1], a=m)), ends) => normlp(y, u[1] * m),
        "a cell that calls the submodel" => model(given..., :(begin
            @plate for i in 1:3
                r ~ hl_writes(; f=g, w=w, x=u[i], a=m)
                y[i] ~ normal(r, 1.0)
            end
        end)) => normlp(y, (m + d) .* u),
        "a closure written in a cell" => model(start..., :(begin
            @plate for i in 1:3
                r ~ hl_writes(; f=hl_add(w[1]), w=w, x=u[i], a=m)
                y[i] ~ normal(r, 1.0)
            end
        end)) => normlp(y, (m .+ before) .* u),
        "a number written in a cell" => model(start..., :(begin
            @plate for i in 1:3
                r ~ hl_reads(; v=w[1], w=w, x=u[i], a=m)
                y[i] ~ normal(r, 1.0)
            end
        end)) => normlp(y, before .* m),
    )
    for (label, (program, likelihood)) in cases
        @testset "$label" begin
            @test lp(program, m) ≈ normlp(m, 0.0) + likelihood
        end
    end
end

@testitem "slic: a submodel reads an entry that a loop changes and replaces" tags=[:slic, :deffun, :regression] setup=[StanBlocksImports, HeldBeforeLoops] begin
    using .HeldBeforeLoops: model
    import StanBlocks.stan: stan_code
    program = model(:(A::vector[1, 2]), :(hl_set!(A, rep_vector(d, 2))),
        :(r ~ hl_replace(; A=A, v=A[1], x=m)), :(y ~ normal(r, 1.0)))
    @test_throws "Caused by: `A` is read before a call or in a loop" stan_code(program)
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
    @test !held(:(hl_unread_elseif(m, ks[i])))
end
