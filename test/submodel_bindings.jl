"""
Data a submodel marks for itself with `maybecv` (todo 05jxwk8). `maybecv(:z, v)`
is a `StanExpr`, and `maybedata!(::SubModel, …)` treated every `StanExpr` as a
caller's keyword expression: it kept the name `z` and declared nothing, so the
embedded submodel died in `backward!` with `KeyError: key :z not found`. The
submodel's own marked data is now declared under the receiving left-hand side
(`s_z` for `s ~ sub(…)`), as its plain data already was, and the program is a
prediction program with no `:fit`.
"""
@testitem "slic: a submodel's own maybecv data is declared under its call's left-hand side" tags=[:slic, :submodel, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block, stanc_compiles
    import StanBlocks.stan: stan_descriptor, maybecv
    zdat = [0.3, -0.2, 0.1]
    operations(m) = [o.name for o in stan_descriptor(m).operations]
    sub_cv = @slic (; z = maybecv(:z, zdat)) begin
        sigma_z ~ std_normal(; lower = 0.)
        z ~ normal(mu, sigma_z)
    end
    sub_plain = @slic (; z = zdat) begin
        sigma_z ~ std_normal(; lower = 0.)
        z ~ normal(mu, sigma_z)
    end
    # `@slic` resolves a callee by module binding, never a Julia local.
    marked = @slic (; y = 0.4) begin
        mu ~ std_normal()
        y ~ normal(mu, 1.0)
        s ~ sub_cv(; mu)
    end
    plain = @slic (; y = 0.4) begin
        mu ~ std_normal()
        y ~ normal(mu, 1.0)
        s ~ sub_plain(; mu)
    end

    # Positive control: plain submodel-owned data is declared as `s_z` and fitted.
    let code = stan_code(plain)
        @test stanc_compiles(plain)
        @test occursin("s_z;", stan_block(code, "data"))
        @test occursin("s_z ~", stan_block(code, "model"))
        @test :fit in operations(plain)
    end
    # The marked twin: same declaration, its likelihood leaves the model block
    # for its generated-quantities twins, and the program offers no `:fit`.
    let code = stan_code(marked)
        @test stanc_compiles(marked)
        @test occursin("s_z;", stan_block(code, "data"))
        @test !occursin("s_z ~", stan_block(code, "model"))
        gq = stan_block(code, "generated quantities")
        @test occursin("s_z_likelihood", gq) && occursin("s_z_gen", gq)
        @test occursin("s_sigma_z;", stan_block(code, "parameters"))
        ops = operations(marked)
        @test :predict in ops && :pointwise_loglik in ops && !(:fit in ops)
    end

    # Two instances declare two data variables, and a model-scope `z` with
    # other values stays a separate binding.
    twice = @slic (; y = 0.4, z = [1.0, 2.0]) begin
        mu ~ std_normal()
        y ~ normal(mu, 1.0)
        z ~ normal(mu, 1.0)
        a ~ sub_cv(; mu)
        b ~ sub_cv(; mu)
    end
    let code = stan_code(twice)
        @test stanc_compiles(twice)
        data = stan_block(code, "data")
        @test occursin("a_z;", data) && occursin("b_z;", data) && occursin(r"\bz;", data)
        @test occursin(r"\bz ~", stan_block(code, "model"))
        @test !(:fit in operations(twice))
    end

    # The caller's own marked data passed as a keyword still keeps its name.
    sub_obs = @slic begin
        sigma_z ~ std_normal(; lower = 0.)
        z ~ normal(mu, sigma_z)
    end
    passed = @slic (; y = 0.4, z = maybecv(:z, zdat)) begin
        mu ~ std_normal()
        y ~ normal(mu, 1.0)
        s ~ sub_obs(; mu, z)
    end
    let code = stan_code(passed)
        @test stanc_compiles(passed)
        @test occursin(r"\bz;", stan_block(code, "data"))
        @test !occursin("s_z", code)
        @test !(:fit in operations(passed))
    end
end

"""
A submodel with no `return` never binds its call's left-hand side (stanblocks-use
§3, Form B). Reading that name said only `Could not find hh in model, builtin,
Main or Main!`, which reads like a scoping failure (todo 12ehr96). The read now
names the call, the submodel and the missing `return`. The submodel's flattened
names and an unread left-hand side behave as before.
"""
@testitem "slic: reading the left-hand side of a return-less submodel call names the missing return" tags=[:slic, :submodel, :regression] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stan_block
    noreturn = @slic begin
        x ~ normal(0., 1.)
        x
    end
    reads_lhs = @slic (; yy = 1.0) begin
        hh ~ noreturn()
        yy ~ normal(hh, 1.)
    end
    msg = try
        stan_code(reads_lhs)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("`hh` is the left-hand side of `hh ~ noreturn(…)`", msg)
    @test occursin("`noreturn` has no `return`", msg)
    @test occursin("its final `x` is a bare value, not a return", msg)
    @test occursin("return <value>", msg)
    @test !occursin("Could not find hh", msg)

    # A read placed before the call reaches the same message.
    reads_first = @slic (; yy = 1.0) begin
        yy ~ normal(hh, 1.)
        hh ~ noreturn()
    end
    msg_first = try
        stan_code(reads_first)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("`noreturn` has no `return`", msg_first)

    # Unchanged: the flattened internal name, and a left-hand side nobody reads.
    flattened = @slic (; yy = 1.0) begin
        hh ~ noreturn()
        yy ~ normal(hh_x, 1.)
    end
    @test occursin("real hh_x;", stan_block(stan_code(flattened), "parameters"))
    unread = @slic (; yy = 1.0) begin
        hh ~ noreturn()
        yy ~ normal(0., 1.)
    end
    # No likelihood reaches `hh_x` there, so it is a prior draw.
    @test occursin("hh_x", stan_block(stan_code(unread), "generated quantities"))
    # An unrelated unknown name keeps the generic message.
    unknown = @slic (; yy = 1.0) begin
        yy ~ normal(nothere, 1.)
    end
    @test_throws "Could not find nothere" stan_code(unknown)
end
