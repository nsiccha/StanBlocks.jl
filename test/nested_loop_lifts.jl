"""
A loop nested in another loop's cell is traced twice: in the enclosing loop's
discovery probe, which decides what that loop stores, and in its emit trace. Both
must move the same values out of the nested loop (`_plate_hoist_invariants`).

They did not for a value that the compiler computes an index for (snag
`nested-loop-mask-f24c470c`). The probe bound the positions of `sum(x[mask])` in a
statement of their own and so left the sum in the loop, and the emit trace moved it
to a name that the enclosing loop never stored: "Identifier `loop_j__pl_inv1` not in
scope". The same goes for groups of a ragged value selected by a list, and for the
integer part of a tuple that holds parameters, which became an integer parameter.

A whole binding (`s = sum(x)`) failed the other way round: the probe moved it, and the
emit trace took it for a value with one entry per round of the nested loop.
"""
@testitem "slic: a value read through a mask or a group list is moved out of a nested loop in both traces" tags=[:slic, :plate, :scan, :ragged, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using LogDensityProblems

    @slic called(w, m, a) = begin
        @plate for j in 1:3
            r[j] = a * w[j] + sum(w[m])
        end
        out = sum(r)
        return out
    end
    x, keep = [1.0, 2.0, 4.0], [true, false, true]
    # A mask gives the program of its positions, except for the `findall`.
    code(sel) = stan_code(@slic (; n=2, x, sel, y=[0.1, 0.3]) begin
        a ~ std_normal()
        @plate for i in 1:n
            t ~ called(x, sel, a)
            out[i] = t
        end
        y ~ normal(out, 1.0)
    end)
    for sel in (keep, findall(keep))
        c = code(sel)
        @test stanc_check(c; warn_pedantic=false).ok
        td = stan_block(c, "transformed data")
        @test occursin("vector[n] loop_i_t_loop_j__pl_inv1;", td)
        @test occursin("loop_i_t_loop_j__pl_inv1[i] = sum(x[", td)
        @test occursin("+ loop_i_t_loop_j__pl_inv1[i])", stan_block(c, "transformed parameters"))
    end
    @test replace(stan_block(code(keep), "transformed data"), "findall(sel, x_n)" => "sel") ==
        stan_block(code(findall(keep)), "transformed data")

    # In a likelihood, on a matrix axis and in the `do` form.
    y2 = [0.1 0.2 0.3; 0.4 0.5 0.6]
    @test stanc_compiles(@slic (; n=2, x, keep, y2) begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                y2[i, j] ~ normal(a * sum(x[keep]), 1.0)
            end
        end
    end)
    @test stanc_compiles(@slic (; n=2, X=[1.0 2.0; 3.0 4.0; 5.0 6.0], keep, y2) begin
        a ~ std_normal()
        @plate for i in 1:n
            @plate for j in 1:3
                y2[i, j] ~ normal(a * X[j, i] + sum(X[keep, 1]), 1.0)
            end
        end
    end)
    @test stanc_compiles(@slic (; ys=[[0.1, 0.2], [0.3]], x, keep) begin
        a ~ std_normal()
        out ~ plate(ys) do yy
            inner ~ plate(yy) do yi
                yi ~ normal(a * sum(x[keep]), 1.0)
                a * sum(x[keep])
            end
            sum(inner)
        end
    end)

    # A single loop computes the positions and the sum once.
    single = stan_code(@slic (; n=2, x, keep, y=[0.1, 0.3]) begin
        a ~ std_normal()
        @plate for i in 1:n
            out[i] = a * x[i] + sum(x[keep])
        end
        y ~ normal(out, 1.0)
    end)
    @test stanc_check(single; warn_pedantic=false).ok
    @test occursin("real loop_i__pl_inv1 = sum(x[boolmask_idx_", stan_block(single, "transformed data"))
    @test !occursin("findall(", stan_block(single, "transformed parameters"))

    # The log density is that of the loops as Julia runs them.
    d = (; n=2, x, keep, g=[1, 2, 1], keeps=[[true, false, true], [false, false, true]],
        xs=[[1.2, 0.4, 0.9], [1.0, 0.0], [0.3, -0.2, 0.8, 0.1]], sel=[1, 3],
        y1=[10.0, 20.0], y2=[1.0, 2.0], y3=[3.0, 4.0], y4=[5.0, 6.0], y5=[7.0, 8.0])
    model = @slic d begin
        a ~ std_normal()
        z::vector[3] ~ std_normal()
        @plate for i in 1:n
            t ~ called(x, keep, a)
            o1[i] = t
            # Two values for each cell: the comparison and the sum.
            @plate for j in 1:3
                r2[j] = a * x[j] + sum(x[g .== i])
            end
            o2[i] = sum(r2)
            @scan begin
                s[1] = a
                for j in 2:3
                    s[j] = s[j - 1] + a * sum(x[keeps[i]]) * x[j]
                end
            end
            o3[i] = sum(s)
            @plate for j in 1:3
                r4[j] = a * j + sum(xs[sel][2]) + i
            end
            o4[i] = sum(r4)
            m = g .== i
            @plate for j in 1:3
                r5[j] = x[j] + sum(z[m])
            end
            o5[i] = sum(r5)
        end
        y1 ~ normal(o1, 1.0)
        y2 ~ normal(o2, 1.0)
        y3 ~ normal(o3, 1.0)
        y4 ~ normal(o4, 1.0)
        y5 ~ normal(o5, 1.0)
    end
    @test stanc_compiles(model)
    reference(q) = begin
        a, z, lp = q[1], q[2:4], -sum(abs2, q) / 2
        for i in 1:d.n
            m = d.g .== i
            s = accumulate((s, j) -> s + a * sum(x[d.keeps[i]]) * x[j], 2:3; init=a)
            means = (
                sum(a * x[j] + sum(x[keep]) for j in 1:3),
                sum(a * x[j] + sum(x[m]) for j in 1:3),
                a + sum(s),
                sum(a * j + sum(d.xs[d.sel][2]) + i for j in 1:3),
                sum(x[j] + sum(z[m]) for j in 1:3),
            )
            lp -= sum(abs2, getindex.((d.y1, d.y2, d.y3, d.y4, d.y5), i) .- means) / 2
        end
        lp
    end
    p = instantiate(model)
    q0 = zeros(4)
    for q in ([0.3, -0.2, 0.5, 1.1], [-1.4, 0.7, 0.0, -0.6])
        @test LogDensityProblems.logdensity(p, q) - LogDensityProblems.logdensity(p, q0) ≈ reference(q) - reference(q0)
    end
end

@testitem "slic: a whole binding is moved out of a nested loop in both traces" tags=[:slic, :plate, :scan, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    using LogDensityProblems

    x, keep = [1.0, 2.0, 4.0], [true, false, true]
    # No index at all, positions, and a mask.
    for f in (:(sum(x)), :(sum(x[pos])), :(sum(x[keep])))
        m = @eval @slic (; n=2, x=$x, keep=$keep, pos=[1, 3], y=[0.1, 0.3]) begin
            a ~ std_normal()
            @plate for i in 1:n
                @plate for j in 1:3
                    s = $f
                    r[j] = a * x[j] + s
                end
                out[i] = sum(r)
            end
            y ~ normal(out, 1.0)
        end
        code = stan_code(m)
        @test stanc_compiles(m)
        # One value for each cell of the outer loop, none for a round of the inner one.
        td = stan_block(code, "transformed data")
        @test occursin("vector[n] loop_j_s;", td)
        @test occursin("loop_j_s[i] = sum(x", td)
        @test occursin("+ loop_j_s[i])", stan_block(code, "transformed parameters"))
    end

    # The `do` form assigns it once for each outer cell, too.
    doform = stan_code(@slic (; ys=[[0.1, 0.2], [0.3]], x) begin
        a ~ std_normal()
        out ~ plate(ys) do yy
            inner ~ plate(yy) do yi
                s = sum(x)
                yi ~ normal(a * s, 1.0)
                a * s
            end
            sum(inner)
        end
    end)
    @test stanc_check(doform; warn_pedantic=false).ok
    @test occursin(r"out_inner_s\[plate_i__pl_1\] = sum\(x\);", stan_block(doform, "transformed data"))
    @test !occursin("out_inner_s[plate_i__pl_1] = out_inner__pl_inv", doform)

    # Loops over `j` in a cell, each with an `s` of its own: one that reads a parameter,
    # one that differs by inner round and so stays, and two that differ by outer cell. A
    # moved value (`u`) reads another one.
    @slic called(w, a) = begin
        @plate for j in 1:3
            s = a * sum(w)
            r[j] = w[j] + s
        end
        out = sum(r)
        return out
    end
    d = (; n=2, x, y1=[10.0, 20.0], y2=[1.0, 2.0], y3=[3.0, 4.0])
    model = @slic d begin
        a ~ std_normal()
        @plate for i in 1:n
            t ~ called(x, a)
            o1[i] = t
            @plate for j in 1:3
                s = x[j] * i
                r1[j] = a * s
            end
            @plate for j in 1:3
                s = exp(x[i])
                u = 2.0 * s
                v = x[j] * u
                r2[j] = a * v + s
            end
            o2[i] = sum(r1) + sum(r2)
            @scan begin
                c[1] = a
                for j in 2:3
                    s = sum(x) + i
                    c[j] = c[j - 1] * s + x[j]
                end
            end
            o3[i] = sum(c) / 10.0
        end
        y1 ~ normal(o1, 1.0)
        y2 ~ normal(o2, 1.0)
        y3 ~ normal(o3, 1.0)
    end
    @test stanc_compiles(model)
    reference(q) = begin
        a = only(q)
        lp = -a^2 / 2
        for i in 1:d.n
            s = exp(x[i])
            c = accumulate((c, j) -> c * (sum(x) + i) + x[j], 2:3; init=a)
            means = (sum(x[j] + a * sum(x) for j in 1:3), sum(a * x[j] * (i + 2.0 * s) + s for j in 1:3), (a + sum(c)) / 10)
            lp -= sum(abs2, getindex.((d.y1, d.y2, d.y3), i) .- means) / 2
        end
        lp
    end
    # Three loops deep: the binding is moved out of the innermost one.
    ys = [[0.1, 0.2], [0.3]]
    deep = @slic (; ys, x) begin
        a ~ std_normal()
        out ~ plate(ys) do yy
            inner ~ plate(yy) do yi
                t ~ called(x, a)
                yi ~ normal(t, 1.0)
                t
            end
            sum(inner)
        end
    end
    @test stanc_compiles(deep)
    deep_reference(q) = begin
        t = sum(x) + 3 * only(q) * sum(x)
        -only(q)^2 / 2 - sum(y -> (y - t)^2, reduce(vcat, ys)) / 2
    end
    for (m, lp) in ((model, reference), (deep, deep_reference))
        p = instantiate(m)
        for q in ([0.3], [-1.4])
            @test LogDensityProblems.logdensity(p, q) - LogDensityProblems.logdensity(p, [0.0]) ≈ lp(q) - lp([0.0])
        end
    end
end

@testitem "slic: a loop that reads the integer part of a tuple declares no integer parameter" tags=[:slic, :plate, :tuple, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    d = (; n=2, x=[1.0, 2.0, 4.0], g=[1, 0, 1], y=[0.1, 0.3], y2=[0.1 0.2 0.3; 0.4 0.5 0.6])
    for m in (
        (@slic d begin
            a ~ std_normal()
            t = (sum(g), a .* x)
            @plate for i in 1:n
                out[i] = a * x[i] * (t[1] + 1)
            end
            y ~ normal(out, 1.0)
        end),
        (@slic d begin
            a ~ std_normal()
            t = (sum(g), a .* x)
            @plate for i in 1:n
                @plate for j in 1:3
                    y2[i, j] ~ normal(a * (t[1] + 1), 1.0)
                end
            end
        end),
    )
        @test stanc_compiles(m)
        @test !occursin("int", stan_block(stan_code(m), "parameters"))
    end
end
