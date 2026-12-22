"""
Verify `slic: one-component data is declared, encoded and re-bound as its component`.

Stan has no tuple of one component. `NamedTuple` data with one field, a
one-element `Tuple` and a one-column table were declared `tuple(vector[n]) df;`,
which stanc rejects (todo `1jsre6k`). Each is now declared as its component, and
its JSON holds the component's value with no object around it.
"""
@testitem "slic: one-component data is declared, encoded and re-bound as its component" tags=[:slic, :descriptor, :interface, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup, DescriptorJSON, InterfaceJSON] begin
    using .StanBlocksTestSetup: stanc_compiles, stan_block
    data_json(m) = StanBlocks.JSON.parse(stan_data_json(m))

    record = @slic (; df = (; age = [1.0, 2.0, 3.0])) begin
        b ~ normal(0, 1)
        df.age ~ normal(b, 1)
    end
    code = stan_code(record)
    @test occursin("vector[df_age_n] df;", stan_block(code, "data"))
    @test occursin("df ~ normal(b, 1);", stan_block(code, "model"))
    @test stanc_compiles(record)
    @test data_json(record) == Dict("df" => [1.0, 2.0, 3.0], "df_age_n" => 3)
    @test data_json(stan_model(record)(; df = (; age = [4.0, 5.0]))) ==
        Dict("df" => [4.0, 5.0], "df_age_n" => 2)

    positional = @slic (; t = ([1.0, 2.0],)) begin
        b ~ normal(0, 1)
        t[1] ~ normal(b, 1)
    end
    @test occursin("t ~ normal(b, 1);", stan_block(stan_code(positional), "model"))
    @test stanc_compiles(positional)
    @test data_json(positional) == Dict("t" => [1.0, 2.0], "t_1_n" => 2)

    table = @slic (; df = [(grp = 1,), (grp = 2,)], y = [0.1, 0.2]) begin
        b ~ normal(0, 1; n = 2)
        y ~ normal(b[df.grp], 1)
    end
    @test occursin("array[df_nrow] int df;", stan_block(stan_code(table), "data"))
    @test stanc_compiles(table)
    @test data_json(table) == Dict("df" => [1, 2], "df_nrow" => 2, "y" => [0.1, 0.2], "y_n" => 2)
    @test data_json(stan_model(table)(; df = [(grp = 2,), (grp = 1,), (grp = 1,)], y = [0.1, 0.2, 0.3]))["df"] == [2, 1, 1]

    # A size whose default name the author uses is renamed there too.
    taken = @slic (; df = (; age = [1.0, 2.0, 3.0]), df_age_n = 2.0) begin
        b ~ normal(0, df_age_n)
        df.age ~ normal(b, 1)
    end
    @test occursin("vector[df_age_n_1] df;", stan_block(stan_code(taken), "data"))
    @test stanc_compiles(taken)
    @test data_json(stan_model(taken)(; df = (; age = [4.0, 5.0]))) ==
        Dict("df" => [4.0, 5.0], "df_age_n_1" => 2, "df_age_n" => 2.0)

    # Nesting: only the one-component levels disappear.
    nested = @slic (; df = (; deep = (; X = [1.0 2.0; 3.0 4.0; 5.0 6.0])), rec = (; one = (; r = [[1.0], [2.0, 3.0]]), k = 2.0)) begin
        b ~ normal(0, rec.k; n = 2)
        rec.one.r.mem ~ normal(df.deep.X * b, 1)
    end
    data = stan_block(stan_code(nested), "data")
    @test occursin("matrix[df_deep_X_m, df_deep_X_n] df;", data)
    @test occursin("tuple(tuple(vector[rec_one_r_mem_n], array[rec_one_r_ends_n] int), real) rec;", replace(data, r"\s+" => " "))
    @test stanc_compiles(nested)
    @test data_json(nested)["df"] == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    @test data_json(nested)["rec"] == Dict("1" => Dict("1" => [1.0, 2.0, 3.0], "2" => [1, 3]), "2" => 2.0)

    # The descriptor keeps the field, and the interface says how it is encoded.
    df = only(i for i in stan_descriptor(record).inputs if i.name === :df)
    @test df.type == :ntup && df.fields.age.size == (:df_age_n,) && df.fields.age.value == [1.0, 2.0, 3.0]
    entries = Dict(e["name"] => e for e in stan_interface(nested)["data"])
    @test entries["df"]["encoding"] == "field"
    @test only(entries["df"]["fields"])["encoding"] == "field"
    @test entries["rec"]["encoding"] == "tuple"
    @test [f["encoding"] for f in entries["rec"]["fields"]] == ["field", "value"]

    # Knowing only the descriptor, or only the interface and the raw values, a
    # consumer writes the JSON StanBlocks writes.
    raw = Dict("df" => Dict("age" => [1.0, 2.0, 3.0]))
    parsed(x) = StanBlocks.JSON.parse(StanBlocks.JSON.json(x))
    @test parsed(descriptor_json(stan_descriptor(record))) == data_json(record)
    @test parsed(interface_json(parsed(stan_interface(record)), raw)) == data_json(record)
end

"""
Verify `slic: a one-component record is its component wherever Stan sees it`.

The same rule for a record that is not data: a `@deffun` argument and return
value, a local, a plate cell and a `reduce_sum` argument. A helper's own sizes
read the argument itself, also for a one-field `@usertype`, whose local was
declared `vector[dims(x.1)[1]]`.
"""
@testitem "slic: a one-component record is its component wherever Stan sees it" tags=[:slic, :plate, :regression, :stanc] setup=[StanBlocksImports, StanBlocksTestSetup] begin
    using .StanBlocksTestSetup: stanc_compiles
    using StanBlocks: @usertype
    @usertype struct OneFieldBox
        v::vector
    end
    @deffun begin
        one_field_sum(x::ntup)::real = begin
            w = x.a
            z = w .* 2.0
            return sum(z)
        end
        one_field_box_sum(x::OneFieldBox)::real = begin
            w = x.v
            z = w .* 2.0
            return sum(z)
        end
        one_field_record(v::vector[n]) = (; w = v)
        one_field_shown(x)::real = begin
            print(x)
            return 1.0
        end
        one_field_part(y::real[n], start::int, stop::int, p::ntup)::real = normal_lpdf(to_vector(y), p.mu, 1.0)
        one_field_total(y::vector[n], p::ntup)::real = reduce_sum(one_field_part, to_array_1d(y), 1, p)
    end
    cell_record = @slic begin
        a ~ normal(0, 1)
        return (; m = a + b)
    end

    m = @slic (; df = (; a = [1.0, 2.0]), y = [0.1, 0.2]) begin
        b ~ normal(one_field_sum(df) + one_field_box_sum(OneFieldBox(y)) + one_field_shown(df), 1)
        pair = (b,)
        r = one_field_record(y)
        r.w ~ normal(pair[1], 1)
        z ~ normal(one_field_total(y, (; mu = b)), 1)
        @plate for i in eachindex(y)
            cell ~ cell_record(; b)
            y[i] ~ normal(cell.m, 1)
        end
    end
    code = stan_code(m)
    @test !occursin(r"tuple\([^,()]*\)", code)
    @test occursin("real one_field_sum(vector x)", replace(code, r"\(\s+" => "(", r"\s+\)" => ")"))
    @test occursin("vector one_field_record(vector v)", code)
    @test !occursin("x.1", code)
    @test stanc_compiles(m)

    # Two fields are still a tuple.
    two = stan_code(@slic (; df = (; a = [1.0, 2.0], s = 1.0)) begin
        b ~ normal(0, df.s)
        df.a ~ normal(b, 1)
    end)
    @test occursin("tuple(vector[df_a_n], real) df;", two)
end

"""
Verify `slic: one-component data gives the density of its component`.

The compiled model reads the unwrapped JSON, before and after a re-bind.
"""
@testitem "slic: one-component data gives the density of its component" tags=[:slic, :regression, :bridgestan] setup=[StanBlocksImports] begin
    record = @slic (; df = (; age = [1.0, 2.0, 3.5])) begin
        b ~ normal(0, 1)
        df.age ~ normal(b, 1)
    end
    density(age, b) = -(b^2 + sum(abs2, age .- b)) / 2
    for (problem, age) in (
        (instantiate(record), [1.0, 2.0, 3.5]),
        (instantiate(stan_model(record)(; df = (; age = [4.0, -1.0]))), [4.0, -1.0]),
    )
        at(b) = LogDensityProblems.logdensity_and_gradient(problem, [b])
        for b in (-0.7, 1.3)
            lp, gradient = at(b)
            @test lp - at(0.0)[1] ≈ density(age, b) - density(age, 0.0) atol = 1e-12
            @test only(gradient) ≈ -b + sum(age .- b) atol = 1e-12
        end
    end
end
