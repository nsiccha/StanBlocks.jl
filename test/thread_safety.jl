using TestItemRunner

@testitem "thread safety: named submodels own their namespace" tags=[:slic, :regression] begin
    using StanBlocks

    function workspace(offset)
        # Same names even for the modules: name-based tokens cannot isolate this.
        mod = Module(:RepeatedWorkspace)
        Core.eval(mod, :(using StanBlocks))
        Core.eval(mod, quote
            @slic latent(scale) = begin
                z ~ normal($offset, scale)
                return z
            end
        end)
        mod
    end
    a, b = workspace(1.25), workspace(2.75)
    @test typeof(a.latent) !== typeof(b.latent)
    @test Base.invokelatest(a.latent, 1.0).mod === a
    @test Base.invokelatest(b.latent, 1.0).mod === b
    model(mod) = Core.eval(mod, :(@slic (; y=0.0) begin
        mu ~ latent(1.0)
        y ~ normal(mu, 1.0)
    end))
    code_a = Base.invokelatest(stan_code, model(a))
    code_b = Base.invokelatest(stan_code, model(b))
    @test occursin("1.25", code_a) && !occursin("2.75", code_a)
    @test occursin("2.75", code_b) && !occursin("1.25", code_b)
    # Adding a method in one module preserves its existing binding and the other.
    binding = a.latent
    Core.eval(a, :(@slic latent(scale, offset) = begin
        z ~ normal(offset, scale)
        return z
    end))
    @test a.latent === binding
    @test Base.invokelatest(a.latent, 1.0, 0.5).mod === a
    @test Base.invokelatest(stan_code, model(b)) == code_b
    # Aliasing/importing a foreign binding must not silently replace its methods.
    foreign = Module(:ForeignBinding)
    Core.eval(foreign, :(using StanBlocks))
    Core.eval(foreign, Expr(:const, Expr(:(=), :latent, QuoteNode(a.latent))))
    @test_throws ArgumentError Core.eval(foreign, :(@slic latent(scale) = begin
        z ~ normal(-99.0, scale)
        return z
    end))
    @test Base.invokelatest(stan_code, model(a)) == code_a
end

@testitem "thread safety: concurrent runtime families and old tasks" tags=[:slic, :regression] begin
    using StanBlocks
    # Also exercise cooperative task scheduling in single-thread test runners.
    # Run with --threads=2 to also exercise simultaneous Julia threads.
    data = (; y=[0.25, -0.5])
    before = deepcopy(data)
    function bundle(offset)
        definition = :(shift(x::real)::real = begin
            x + $offset
        end)
        compile_slic_bundle(data, [:(latent() = begin
            z ~ normal(shift(0.0), 1.0)
            return z
        end)], quote
            mu ~ latent()
            y ~ normal(mu, 1.0)
        end; udf_definitions=[(; definition, markers=:juliacompat)])
    end
    # Distinct definitions share the same Julia-signature registry, while each
    # private workspace must retain its own helper and named submodel semantics.
    expected = [bundle(i + 0.125).code for i in 1:8]
    actual = fetch.([Threads.@spawn(bundle(i + 0.125).code) for i in 1:8])
    @test actual == expected
    @test data == before

    mod = Module(:OldTaskDefinitions)
    Core.eval(mod, :(using StanBlocks))
    ready = Channel{Nothing}(1)
    models = Channel{Any}(1)
    old_task = Threads.@spawn begin
        put!(ready, nothing)
        stan_code(take!(models))
    end
    take!(ready)
    slic = slic_eval(mod, quote
        @deffun @juliacompat offset(x::real)::real = x + 3.25
        @slic latent() = begin
            z ~ normal(offset(0.0), 1.0)
            return z
        end
        @slic (; y=0.0) begin
            mu ~ latent()
            y ~ normal(mu, 1.0)
        end
    end)
    put!(models, slic)
    @test occursin("3.25", fetch(old_task))
    @test Base.invokelatest(mod.offset, 2.0) == 5.25
    @test stan_code(slic) == stan_code(stan_model(slic))

    failed = Module(:FailedDefinitions)
    Core.eval(failed, :(using StanBlocks))
    @test_throws Exception slic_eval(failed, quote
        @deffun begin
            @juliacompat collision(x::vector[n])::vector[n] = x
            @juliacompat collision(x::row_vector[n])::row_vector[n] = x
        end
    end)
    # A failed definition must release the gate and leave other namespaces usable.
    @test bundle(1.125).code == expected[1]
end

@testitem "thread safety: return_type_of sees newly published definitions" tags=[:slic, :shapes, :regression] begin
    using StanBlocks

    function query(defs)
        (string(return_type_of(defs.square_value, 2.0)),
         string(return_type_of(defs.shift_value, 2.0)),
         string(return_type_of(defs.shift_value, 2.0; by=1.0)),
         string(return_type_of(defs.copies, 2.0; n=4)))
    end

    function publish_and_query()
        mod = Module(:RuntimeTypeQueries)
        Core.eval(mod, :(using StanBlocks))
        ready = Channel{Nothing}(1)
        published = Channel{NamedTuple}(1)
        old_task = Threads.@spawn begin
            put!(ready, nothing)
            query(take!(published))
        end
        take!(ready)
        defs = slic_eval(mod, quote
            @deffun square_value(x::real)::real = x * x
            @deffun shift_value(x::real; by::real=0.0)::real = x + by
            @deffun copies(x::real; n::int)::vector[n] = rep_vector(x, n)
            struct Sample
                value::Float64
            end
            StanBlocks.stan_type(expr, x::Sample; kwargs...) =
                StanBlocks.stan_type(expr, x.value; kwargs...)
            (; square_value, shift_value, copies, sample=Sample(2.0))
        end)
        put!(published, defs)

        # Both callers started before slic_eval installed the tracing methods.
        expected = ("real", "real", "real", "vector[4]")
        @test query(defs) == expected
        @test fetch(old_task) == expected
        # Argument conversion also needs the newly published method.
        @test string(return_type_of(defs.shift_value, defs.sample; by=defs.sample)) == "real"
        # The public query enforces the same keyword rules as a SLIC call.
        @test_throws "required keyword argument `n`" return_type_of(defs.copies, 2.0)
        @test_throws "unknown kwarg `bad`" return_type_of(defs.shift_value, 2.0; bad=1.0)
        @test_throws "has no keyword argument `by`" return_type_of(defs.square_value, 2.0; by=1.0)
    end
    publish_and_query()
end

@testitem "thread safety: old tasks evaluate newly published descriptor helpers" tags=[:slic, :descriptor, :regression] begin
    using StanBlocks

    mod = Module(:OldTaskDescriptorDefinitions)
    Core.eval(mod, :(using StanBlocks))
    mktemp() do path, io
        # A regular file prevents any native metadata build from masking a
        # failure to evaluate the newly published Julia helper.
        withenv("STANBLOCKS_BUILD_DIR" => path) do
            ready = Channel{Nothing}(1)
            models = Channel{Any}(3)
            old_task = Threads.@spawn begin
                put!(ready, nothing)
                [stan_descriptor(take!(models); name=:runtime_metadata) for _ in 1:3]
            end
            take!(ready)
            slic = slic_eval(mod, quote
                @deffun @juliacompat bound(k::real)::real = sqrt(k)
                @slic (; k=4.0, y=0.0) begin
                    a ~ normal(0.0, 1.0; lower=bound(k))
                    y ~ normal(a, 1.0)
                end
            end)
            traced = stan_model(slic)
            for model in (slic, traced, traced(; k=9.0))
                put!(models, model)
            end
            descriptors = fetch(old_task)
            @test [only(o for o in d.outputs if o.name === :a).constraint_values.lower
                for d in descriptors] == [2.0, 2.0, 3.0]
            @test all(d -> d.name === :runtime_metadata, descriptors)
        end
    end
end

@testitem "thread safety: parallel readers and exclusive publication" tags=[:slic, :regression] begin
    using StanBlocks
    entered, release = Channel{Nothing}(2), Channel{Nothing}(2)
    readers = [Threads.@spawn(StanBlocks._with_slic_read() do
        put!(entered, nothing)
        take!(release)
        # A waiting writer cannot deadlock an already admitted nested reader.
        StanBlocks._with_slic_read(() -> :read)
    end) for _ in 1:2]
    take!(entered)
    take!(entered) # Both readers must enter BEFORE either one is released.
    writer_started, writer_entered = Channel{Nothing}(1), Channel{Nothing}(1)
    writer = Threads.@spawn begin
        put!(writer_started, nothing)
        StanBlocks._with_slic_definitions() do
            put!(writer_entered, nothing)
            StanBlocks._with_slic_definitions() do
                StanBlocks._with_slic_read(() -> :write)
            end
        end
    end
    take!(writer_started)
    @test !isready(writer_entered)
    put!(release, nothing)
    put!(release, nothing)
    @test fetch.(readers) == [:read, :read]
    @test fetch(writer) == :write
    @test isready(writer_entered)
    @test_throws ErrorException StanBlocks._with_slic_read(() -> error("reader"))
    @test_throws ErrorException StanBlocks._with_slic_definitions(() -> error("writer"))
    @test_throws ArgumentError StanBlocks._with_slic_read() do
        StanBlocks._with_slic_definitions(() -> nothing)
    end
    @test StanBlocks._with_slic_read(() -> :released) == :released
end
