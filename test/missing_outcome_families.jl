"""
A partly missing outcome `y ~ family(…)` is split into its observed and its missing
entries, which is the model only if the entries of `y` are independent given the
arguments. Which families couple them was a list of names. A user's whole-vector
density, `dirichlet` and a module-qualified name were not on it, so an AR(1) treated
the two values beside a gap as neighbours, without a message. The split now asks the
family for a density of one entry, and refuses a family that has none.
"""
@testitem "slic: a partly missing outcome needs a density of one entry" tags=[:slic, :missing, :regression, :stanc, :bridgestan] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    @deffun begin
        # A walk: each entry's law reads the one before it.
        @lhs @lpxf mo_walk_lpdf(y::vector[n], mu::real, phi::real, s::real)::real =
            normal_lpdf(y[2:n], mu + phi * y[1:(n-1)], s)
        mo_walk_lpdfs(y::vector[n], mu::real, phi::real, s::real)::real = mo_walk_lpdf(y, mu, phi, s)
        mo_walk_rng(vector[n], mu::real, phi::real, s::real)::vector[n] = rep_vector(mu, n)
        # Independent entries, with the density of one entry defined.
        @lpxf mo_shifted_lpdf(y::real, mu::real, s::real)::real = normal_lpdf(y, mu + 1, s)
        mo_shifted_lpdf(y::vector[n], mu::real, s::real)::real = sum(mo_shifted_lpdfs(y, mu, s))
        mo_shifted_lpdfs(y::vector[n], mu::real, s::real)::vector[n] = begin
            rv::vector[n]
            for i in 1:n
                rv[i] = mo_shifted_lpdf(y[i], mu, s)
            end
            rv
        end
        mo_shifted_rng(vector[n], mu::real, s::real)::vector[n] = to_vector(normal_rng(rep_vector(mu + 1, n), s))
    end
    y = [0.1, missing, 0.3, 0.2]
    refusal(m) = try; stan_code(m); ""; catch e; sprint(showerror, e); end

    walk = @slic (; y) begin
        phi ~ std_normal()
        y ~ mo_walk(0.0, phi, 1.0)
    end
    msg = refusal(walk)
    @test occursin("Partly-missing vector `y ~ mo_walk(...)`", msg)
    @test occursin("mo_walk_lpdf(y::real, …)", msg)     # the way out for independent entries
    @test occursin("Partly-missing vector `p ~ dirichlet(...)`",
        refusal(@slic (; p = [0.1, missing, 0.3], a = [1.0, 1.0, 1.0]) begin
            p ~ dirichlet(a)
        end))
    @test occursin("inherently-joint", refusal(@slic (; y, S = [1.0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]) begin
        y ~ StanBlocks.stan.builtin.multi_normal(rep_vector(0.0, 4), S)
    end))

    shifted = @slic (; y) begin
        mu ~ std_normal()
        y ~ mo_shifted(mu, 1.0)
    end
    @test stanc_compiles(shifted)
    normlpdf(x, m) = -(x - m)^2 / 2 - log(2pi) / 2
    mktempdir() do dir
        cd(dir) do
            problem = stan_instantiate(shifted)
            # Nothing else reads `y`, so its missing entry is a draw, not a parameter.
            hand(q) = normlpdf(q[1], 0) + sum(v -> normlpdf(v, q[1] + 1), (0.1, 0.3, 0.2))
            a, b = [0.4], [-1.1]
            @test LogDensityProblems.logdensity(problem, a) - LogDensityProblems.logdensity(problem, b) ≈ hand(a) - hand(b)
        end
    end

    # The built-in families whose entries are independent, with a vector argument.
    for law in (:(normal(m, 1.0)), :(student_t(3.0, m, 1.0)), :(cauchy(m, 1.0)), :(std_normal()), :(lognormal(m, 1.0)),
                :(gamma(2.0, 1.0)), :(beta(2.0, 2.0)), :(truncated_normal(m, one, lo, hi)))
        model = StanBlocks.SlicModel(quote
            y ~ $law
        end, Dict{Symbol,Any}(:y => [0.1, missing, 0.3], :m => [0.0, 0.1, 0.2], :one => ones(3),
            :lo => zeros(3), :hi => ones(3)), @__MODULE__)
        @test occursin("y_mis", stan_code(model))
        @test stanc_compiles(model)
    end
end
