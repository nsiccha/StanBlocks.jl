"""
A data array declares its sizes as data variables of their own: `y_n` for a
vector `y`, `x_m` and `x_n` for a matrix `x`. Those names never replace a name
the author uses (snag `data-column-name-16e1c927`). Trials `y_n` beside
successes `y` used to be refused as two bindings of one data variable, and a
parameter or local called `y_n` made a program stanc rejects. A size whose
default name is taken is now `y_n_1`, whatever the author's value is: a scalar
`y_n` that happened to equal `length(y)` used to share the length's variable,
so rebinding `y` on a traced model overwrote it.
"""
@testitem "slic: a generated size never takes a name the author uses" tags=[:slic, :regression, :descriptor, :stanc] begin
    using StanBlocks
    SB = StanBlocks
    names(m) = Set(keys(SB.stan_data(stan_model(m))))
    compiles(m) = SB.stanc_check(stan_code(m); warn_pedantic=false).ok
    thrown(f) = try
        f(); ""
    catch e
        sprint(showerror, e)
    end

    # The reported model, in both data orders.
    trials(data) = SB.SlicModel(quote
        eta ~ normal(0, 1)
        y ~ binomial_logit(y_n, rep_vector(eta, 3))
    end, data, @__MODULE__)
    for data in ((; y=[1, 2, 0], y_n=[3, 4, 5]), (; y_n=[3, 4, 5], y=[1, 2, 0]))
        m = trials(data)
        code = stan_code(m)
        @test occursin("array[y_n_1] int y;", code) && occursin("array[y_n_n] int y_n;", code)
        d = SB.stan_data(stan_model(m))
        @test d == Dict(:y => [1, 2, 0], :y_n => [3, 4, 5], :y_n_1 => 3, :y_n_n => 3)
        @test compiles(m)
    end

    # The author supplies `y_n`; only the generated sizes are derived.
    desc = stan_descriptor(trials((; y=[1, 2, 0], y_n=[3, 4, 5])))
    @test StanBlocks.required_inputs(desc) == (:y, :y_n)
    @test Set(i.name for i in desc.inputs if i.derived) == Set([:y_n_1, :y_n_n])
    computed = Dict(i["name"] => i["computed"] for i in
        stan_interface(trials((; y=[1, 2, 0], y_n=[3, 4, 5])))["data"] if !i["supplied"])
    @test computed["y_n_1"]["of"] == "y" && computed["y_n_n"]["of"] == "y_n"

    # Rebinding a traced model updates each size under the name it was given.
    traced = stan_model(trials((; y=[1, 2, 0], y_n=[3, 4, 5])))
    @test SB.stan_data(traced(; y=[1, 1], y_n=[2, 2])) ==
        Dict(:y => [1, 1], :y_n => [2, 2], :y_n_1 => 2, :y_n_n => 2)

    # One number of trials for every row, also when it equals the row count:
    # rebinding `y` leaves it alone, and a new value is kept.
    for n in (10, 3)
        m = trials((; y=[1, 2, 0], y_n=n))
        @test SB.stan_data(stan_model(m)) == Dict(:y => [1, 2, 0], :y_n => n, :y_n_1 => 3)
        t = stan_model(m)
        @test SB.stan_data(t(; y=[1, 2, 0, 1]))[:y_n] == n
        @test SB.stan_data(t(; y_n=7, y=[1, 2, 0, 1])) ==
            Dict(:y => [1, 2, 0, 1], :y_n => 7, :y_n_1 => 4)
        @test compiles(m)
    end

    # A name the body binds is the author's too.
    parameter = @slic (; y=[0.1, 0.2, 0.3]) begin
        y_n ~ normal(0, 1)
        y ~ normal(y_n, 1)
    end
    computed_local = @slic (; y=[0.1, 0.2, 0.3], x=[1.0, 2.0, 3.0]) begin
        y_n = x .* 2
        b ~ normal(0, 1)
        y ~ normal(b * y_n, 1)
    end
    @test names(parameter) == Set([:y, :y_n_1]) && compiles(parameter)
    @test names(computed_local) == Set([:x, :x_n, :y, :y_n_1]) && compiles(computed_local)

    # Every kind of size: a matrix, a rank-3 array, a ragged vector, and a
    # chain in which each name is the default size name of the one before.
    others = @slic (; x=[1.0 2.0; 3.0 4.0; 5.0 6.0], x_m=[1.0, 2.0, 3.0], x_n=[0.1, 0.2, 0.3],
            A=ones(2, 3, 4), A_d1=[1.0, 2.0, 3.0], g=[[1.0, 2.0], [3.0]], g_ends_n=[1.0, 2.0, 3.0],
            y=[1.0, 2.0, 3.0], y_n=[1.0, 2.0, 3.0], y_n_n=[1.0, 2.0]) begin
        b ~ normal(0, 1)
        y ~ normal(x * rep_vector(b, 2) + x_m + x_n + A_d1 * A[1, 1, 1] + y_n, 1)
        y_n_n ~ normal(b, 1)
        g_ends_n ~ normal(b, 1)
        g ~ normal(b, 1)
    end
    d = SB.stan_data(stan_model(others))
    @test (d[:x_m_1], d[:x_n_1], d[:x_m_n], d[:x_n_n]) == (3, 2, 3, 3)
    @test (d[:A_d1_1], d[:A_d2], d[:A_d3], d[:A_d1_n]) == (2, 3, 4, 3)
    @test (d[:g_mem_n], d[:g_ends_n_1], d[:g_ends_n_n]) == (3, 2, 3)
    @test (d[:y_n_1], d[:y_n_n_1], d[:y_n_n_n]) == (3, 3, 2)
    @test compiles(others)
    let r = SB.stan_data(stan_model(others)(; g=[[1.0], [2.0], [3.0, 4.0]]))
        @test (r[:g_mem_n], r[:g_ends_n_1], r[:g_ends_n]) == (4, 3, [1.0, 2.0, 3.0])
    end

    # A submodel's own data, against its own names and against the caller's.
    counted = @slic (; k=[1, 2, 0], k_n=[3, 4, 5]) begin
        eta ~ normal(0, 1)
        k ~ binomial_logit(k_n, rep_vector(eta, 3))
        return eta
    end
    measured = @slic (; k=[0.1, 0.2, 0.3]) begin
        eta ~ normal(0, 1)
        k ~ normal(eta, 1)
        return eta
    end
    own = SB.SlicModel(:(begin h ~ $counted(); y ~ normal(h, 1) end), (; y=0.5), @__MODULE__)
    caller = SB.SlicModel(:(begin h ~ $measured(); h_k_n ~ normal(h, 1) end), (; h_k_n=[0.5, 0.6]), @__MODULE__)
    @test names(own) == Set([:h_k, :h_k_n, :h_k_n_1, :h_k_n_n, :y]) && compiles(own)
    @test names(caller) == Set([:h_k, :h_k_n, :h_k_n_1, :h_k_n_n]) && compiles(caller)

    # A split outcome keeps the count its body may read, and the names of its
    # other parts follow the same rule.
    split = @slic (; y=[1.0, missing, 0.0], y_obs_n=[0.5, 0.6, 0.7]) begin
        eta ~ normal(0, 1)
        y ~ normal(eta + y_ii_mis_n, 1)
        y_obs_n ~ normal(eta, 1)
    end
    let d = SB.stan_data(stan_model(split))
        @test (d[:y_ii_mis_n], d[:y_obs_n_1], d[:y_obs_n_n]) == (1, 2, 3)
    end
    @test compiles(split)
    @test occursin("`y_ii_mis_n`", thrown(() -> stan_code(@slic((; y=[1.0, missing], y_ii_mis_n=2.0), begin
        y ~ normal(y_ii_mis_n, 1)
    end))))

    # Without a clash the names are the plain ones.
    plain = @slic (; x=[1.0 2.0; 3.0 4.0], y=[0.1, 0.2]) begin
        b ~ normal(0, 1)
        y ~ normal(x * rep_vector(b, 2), 1)
    end
    @test names(plain) == Set([:x, :x_m, :x_n, :y, :y_n])

    # A submodel's data can still land on a size the caller's data was given
    # before the call was traced. The error says which name is the size.
    late = @slic (; tau_n=[7.0, 8.0]) begin
        eta ~ normal(0, 1)
        tau_n ~ normal(eta, 1)
        return eta
    end
    msg = thrown(() -> stan_code(SB.SlicModel(
        :(begin h ~ $late(); h_tau ~ normal(h, 1) end), (; h_tau=[5.0, 6.0, 7.0]), @__MODULE__)))
    @test occursin("Two bindings declare the data variable `h_tau_n`", msg)
    @test occursin("`h_tau_n` is the generated name of a size of the data `h_tau`", msg)
end
