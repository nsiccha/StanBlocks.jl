"""
A random draw is a generated quantity, whatever it reads. The rule looks at the
called function's name, and a dotted call `normal_rng.(mu, s)` lowers to an element
loop whose callee is the loop. So the dotted spelling was one fixed draw per run in
transformed data, a likelihood could read it without a message, and a plate lifted
it out of its loop and shared one draw between all cells.
"""
@testitem "slic: a dotted random draw is a generated quantity" tags=[:slic, :plate, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    import StanBlocks.stan: maybecv

    # From data alone, over a vector, a row vector and a matrix.
    for mu in ([0.0, 1.0], [0.0 1.0; 2.0 3.0])
        unread = @slic (; mu, y = [0.1, 0.2]) begin
            s ~ exponential(1)
            z = normal_rng.(mu, 1.0)
            y ~ normal(0, s)
        end
        code = stan_code(unread)
        @test !occursin("_rng", stan_block(code, "transformed data"))
        @test occursin("normal_rng", stan_block(code, "generated quantities"))
        @test stanc_compiles(unread)
    end

    # A likelihood that reads the draw is refused, as for `normal_rng(mu, 1.0)`,
    # and the message names the draw.
    for observe in (:(y ~ normal(z, s)), :(y ~ normal(normal_rng.(mu, 1.0), s)), :(y ~ normal(normal_rng.(v, 1.0), s)))
        reads = StanBlocks.SlicModel(quote
            s ~ exponential(1)
            v::vector[2] ~ std_normal()
            z = normal_rng.(mu, 1.0)
            $observe
        end, Dict{Symbol,Any}(:mu => [0.0, 1.0], :y => [0.1, 0.2]), @__MODULE__)
        err = try; stan_code(reads); nothing; catch e; sprint(showerror, e); end
        @test err !== nothing
        @test occursin("random draw", err)
        @test !occursin("reads :", err)
    end

    # Held out, both twins read the draw in generated quantities.
    held = @slic (; mu = [0.0, 1.0], y = maybecv(:y, [0.1, 0.2])) begin
        s ~ exponential(1)
        z = normal_rng.(mu, 1.0)
        y ~ normal(z, s)
    end
    @test !occursin("_rng", stan_block(stan_code(held), "model"))
    @test stanc_compiles(held)

    # Every plate cell has its own draw, also when all arguments are scalars.
    for draw in (:(normal_rng.(mu, 1.0)), :(normal_rng.(m0, 1.0)))
        cells = StanBlocks.SlicModel(quote
            s ~ exponential(1)
            @plate for i in 1:3
                z = $draw
                y[i] ~ normal(0, s)
            end
        end, Dict{Symbol,Any}(:mu => [0.0, 1.0], :m0 => 0.5, :y => [0.1, 0.2, 0.3]), @__MODULE__)
        code = stan_code(cells)
        @test !occursin("_rng", stan_block(code, "transformed data"))
        gq = stan_block(code, "generated quantities")
        @test occursin(r"for\s*\(i in 1:3\)\s*\{[^}]*normal_rng"s, gq)
        @test stanc_compiles(cells)
    end
end
