"""
Decision `0e2ualz` (todo `1maw0p2`) covers two silent errors at both
the SlicModel and StanModel layers.

- a rebound name the traced program never reads changes nothing;
- data a producer computed from other data before building the model
  (declared with `SlicModel(…; derived)`) would keep its old values when
  only its source is rebound.

A downstream module materializes transformed columns in Julia and binds both
the raw and the transformed column; its program read the raw column only for
a row count, so a raw rebind silently left the transformed column stale. The
models here are synthetic stand-ins for that shape. Construction data,
composition, submodel keyword inputs and late binding keep working.
"""
@testitem "slic: a rebind that cannot change the model is an error" tags=[:slic, :regression] begin
    using StanBlocks, Statistics
    SB = StanBlocks
    stdz(v) = (v .- mean(v)) ./ std(v)
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.3, 0.1, 0.9, 1.4, 2.0]
    # Not an affine image of `x`, so its standardization differs.
    x2 = [10.0, 0.0, 3.0, 80.0, 5.0]
    @test stdz(x2) != stdz(x)
    thrown(f) = try
        f(); ""
    catch e
        sprint(showerror, e)
    end

    # --- A rebound name the program never reads -------------------------
    unread = @slic (; x, z_x = stdz(x), y) begin
        a ~ normal(0.0, 1.0)
        b ~ normal(0.0, 1.0)
        y ~ normal(a .+ b .* z_x, 1.0)
    end
    # Construction data may hold names the program does not read.
    traced = stan_model(unread)
    @test !(:x in keys(SB.stan_data(traced)))
    msg = thrown(() -> stan_model(unread(; x = x2)))
    @test occursin("binds `x`, which the traced program never reads", msg)
    @test occursin("never reads", thrown(() -> stan_code(unread(; yy = y))))
    @test occursin("never reads", thrown(() -> stan_model(unread(; yy = y)(; y))))
    msg = thrown(() -> traced(; x = x2))
    @test occursin("binds `x`, which the traced program never reads", msg)
    desc = stan_descriptor(traced)
    @test occursin("binds `yy`", thrown(() -> stan_execute(desc, :instantiate; yy = y, warn = false)))
    # A rebound name that is read still rebinds, at both layers.
    @test SB.stan_data(stan_model(unread(; z_x = stdz(x2))))[:z_x] == stdz(x2)
    @test SB.stan_data(traced(; z_x = stdz(x2)))[:z_x] == stdz(x2)
    # A values-free forecast is consumed during tracing without a data entry.
    @test !haskey(SB.stan_data(stan_model(unread(; y = SB.maybecv(:y)))), :y)
    # The docstring is model metadata, never data.
    @test stan_model(unread(; docstring = "rebound")) isa SB.StanModel

    # --- Data computed from other data before the model was built --------
    # The program reads the raw column too, so only the declaration can tell
    # that `z_x` goes stale.
    body = SB.model(@slic begin
        a ~ normal(0.0, 1.0)
        b ~ normal(0.0, 1.0)
        y ~ normal(rep_vector(a, num_elements(x)) .+ b .* z_x, 1.0)
    end)
    derived = SB.SlicModel(body, (; x, z_x = stdz(x), y), @__MODULE__; derived = (; z_x = :x))
    @test derived.derived == (; z_x = (:x,))
    dtraced = stan_model(derived)
    @test :x in keys(SB.stan_data(dtraced))
    msg = thrown(() -> derived(; x = x2))
    @test occursin("`z_x` was computed from `x`", msg)
    @test occursin("z_x = …", msg)
    msg = thrown(() -> dtraced(; x = x2))
    @test occursin("`z_x` was computed from `x`", msg)
    # Rebinding the source with its recomputed data, or the data alone, works.
    both = SB.stan_data(stan_model(derived(; x = x2, z_x = stdz(x2))))
    @test both[:x] == x2 && both[:z_x] == stdz(x2)
    @test SB.stan_data(dtraced(; x = x2, z_x = stdz(x2)))[:z_x] == stdz(x2)
    @test SB.stan_data(stan_model(derived(; z_x = stdz(x2))))[:z_x] == stdz(x2)
    @test SB.stan_data(dtraced(; z_x = stdz(x2)))[:z_x] == stdz(x2)
    # The declaration survives a rebind, and so does the obligation.
    @test occursin("`z_x` was computed from `x`", thrown(() -> derived(; y = y .+ 1)(; x = x2)))
    @test occursin("`z_x` was computed from `x`", thrown(() -> dtraced(; y = y .+ 1)(; x = x2)))
    @test occursin("`z_x` was computed from `x`",
        thrown(() -> stan_execute(stan_descriptor(derived), :instantiate; x = x2)))
    # One source can feed several columns. Replacing just one leaves the other stale.
    multi = SB.SlicModel(body, (; x, z_x = stdz(x), y), @__MODULE__;
        derived = (; z_x = (:x, :u), y = :x))
    @test occursin("`y` was computed from `x`", thrown(() -> multi(; x = x2, z_x = stdz(x2))))
    @test occursin("`z_x` was computed from `u`", thrown(() -> stan_model(multi)(; u = x2)))

    # Composition: a fixed value replaces; a merged-in model replaces only a
    # value that differs from the base's.
    @test occursin("`z_x` was computed from `x`", thrown(() -> Base.merge(derived, (; x = x2))))
    sub_same = @slic (; v = [0.5, 0.7], x) begin
        w ~ normal(0.0, 1.0)
        v ~ normal(w, 1.0)
    end
    sub_diff = @slic (; v = [0.5, 0.7], x = x2) begin
        w ~ normal(0.0, 1.0)
        v ~ normal(w, 1.0)
    end
    composed = Base.merge(derived, sub_same)
    @test composed.derived == derived.derived
    @test :v in keys(SB.stan_data(stan_model(composed)))
    @test SB.stan_data(stan_model(composed(; v = [1.5, 1.7])))[:v] == [1.5, 1.7]
    @test occursin("`z_x` was computed from `x`", thrown(() -> Base.merge(derived, sub_diff)))
    @test occursin("`z_x` was computed from `x`",
        thrown(() -> Base.merge(sub_same, derived, (; x = x2))))
    @test occursin("`z_x` was computed from `x`", thrown(() -> stan_model(composed)(; x = x2)))
    @test SB.stan_data(stan_model(Base.merge(derived, (; x = x2, z_x = stdz(x2)))))[:x] == x2

    # --- Late binding and submodel keyword inputs keep working -----------
    late = @slic begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu, 1.0)
    end
    @test SB.stan_data(stan_model(late(; y)))[:y] == y
    @test SB.stan_data(stan_model(late(; y)(; y = y .+ 1)))[:y] == y .+ 1
    shaped = @slic begin
        v::vector[dims(x)[1]] ~ normal(0.0, 1.0)
    end
    @test SB.stan_data(stan_model(shaped(; x)))[:x_n] == length(x)
    sub = @slic begin
        w ~ normal(0.0, 1.0)
        v ~ normal(w, s)
    end
    outer = @slic (; q = [0.1, 0.2]) begin
        node ~ sub(; v = q, s = 1.0)
    end
    @test stan_model(outer) isa SB.StanModel
    # `q` is read only as the submodel's keyword input.
    @test SB.stan_data(stan_model(outer(; q = [0.3, 0.4])))[:q] == [0.3, 0.4]
    # The child's local `s` cannot make an unrelated top-level rebind valid.
    @test occursin("binds `s`", thrown(() -> stan_model(outer(; s = 2.0))))

    # --- A partly missing vector observed elementwise ---------------------
    # The trace splits it into observed values and indices; re-tracing the
    # rebound `SlicModel` splits again, a traced `StanModel` cannot.
    ym = [0.3, missing, 0.9]
    partly = @slic (; y = ym) begin
        mu ~ normal(0.0, 1.0)
        y ~ normal(mu, 1.0)
    end
    ptraced = stan_model(partly)
    @test occursin("trace the model again", thrown(() -> ptraced(; y = [0.1, missing, 0.2])))
    @test SB.stan_data(stan_model(partly(; y = [0.1, missing, 0.2])))[:y_obs] == [0.1, 0.2]

    # An observed scan supports re-splitting on both rebind paths.
    series = @slic (; y = ym, T = length(ym)) begin
        phi ~ uniform(-1, 1)
        @scan begin
            y[1] ~ normal(0.0, 1.0)
            for t in 2:T
                y[t] ~ normal(phi * y[t-1], 1.0)
            end
        end
    end
    new_series = [1.5, missing, 0.4]
    @test SB.stan_data(stan_model(series(; y = new_series)))[:y_obs] == [1.5, 0.4]
    @test SB.stan_data(stan_model(series)(; y = new_series))[:y_obs] == [1.5, 0.4]

    # --- Malformed declarations ------------------------------------------
    @test occursin("lists itself", thrown(() -> SB.SlicModel(body, (; x), @__MODULE__; derived = (; z_x = :z_x))))
    @test occursin("`Symbol` names", thrown(() -> SB.SlicModel(body, (; x), @__MODULE__; derived = (; z_x = ("x",)))))
    @test occursin("declared twice", thrown(() -> SB.SlicModel(body, (; x);
        derived = [:z_x => :x, :z_x => :y])))
end
