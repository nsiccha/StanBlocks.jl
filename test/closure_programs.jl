"""
Programs that are put together at random: functions make closures from numbers, arrays, tuples and
`c ? w : v`, and blocks, branches and loops assign or write into what the closures were given. Some
closures are called by one that is written before them, and some take the name of one that ended. Stan
code and the Julia method have to give what the same statements give in plain Julia (todo 1g9d281).
"""
@testmodule ClosurePrograms begin
    using StanBlocks, Random
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    const X = [1.0, 2.0, 3.0]
    const MAKERS = [:(mk(z) = begin v -> begin v * z end end), :(mkc(v) = begin z -> begin v[1] + z * v[2] end end),
        :(mkq(q) = begin z -> begin q.a[1] * q.b + z end end), :(mktu(q) = begin z -> begin q[1][2] * q[2] + z end end),
        :(mkw(v) = begin z -> begin v[1] = z; v[1] + v[2] end end), :(mkk(z) = begin a -> begin (b -> begin a * b + z end) end end),
        :(mk2(a, b) = begin z -> begin a[1] + 3.0 * b[2] + z end end), :(via(f) = begin v -> begin f(v) + 1.0 end end),
        :(put(v, z) = begin v[1] = z; v[2] end), :(ap(f, v) = begin f(v) end)]
    # `writes` allows writes into an entry, which a model refuses for a parameter.
    mutable struct Program
        rng::Xoshiro
        writes::Bool
        closures::Vector{Symbol}
        count::Int
        # Names of closures that ended with a loop, and with a branch of the present statement list.
        loops::Vector{Symbol}
        branches::Vector{Symbol}
    end
    one_of(p, xs...) = rand(p.rng, xs)
    condition(p) = one_of(p, :(s > 0.0), :(t > 2.0), :(x[1] > 0.0), :(x[1] > 5.0), :(w[1] > 1.5))
    call(p, z) = isempty(p.closures) ? :s : :($(rand(p.rng, p.closures))($z))
    number(p, simple=false) = begin
        plain() = one_of(p, 0.5, 2.0, 3.0, :s, :s, :t, :t, :(x[$(rand(p.rng, 1:3))]), :(w[1]), :(u[2]))
        # `j` can be 5, which is no index.
        simple || rand(p.rng) > 0.1 || return :(j <= 3 ? $(one_of(p, :w, :u, :x))[j] : $(plain()))
        (simple || rand(p.rng, Bool)) && return plain()
        one_of(p, :($(plain()) + $(plain())), :(0.5 * $(plain())), :($(condition(p)) ? $(plain()) : $(plain())), call(p, plain()))
    end
    array(p) = begin
        plain() = one_of(p, :w, :w, :u, :u, :(2.0 * $(one_of(p, :w, :u, :x))), :($(number(p, true)) * $(one_of(p, :w, :u, :x))))
        one_of(p, plain(), plain(), :(to_vector($(plain()))), :($(condition(p)) ? $(plain()) : $(plain())))
    end
    made(p) = one_of(p, :(mk($(number(p)))), :(mk($(number(p)))), :(mkc($(array(p)))), :(mkc($(array(p)))), :(mkq((; a=$(array(p)), b=$(number(p))))),
        :(mktu(($(array(p)), $(number(p))))), :($(p.writes ? :mkw : :mkc)($(one_of(p, :w, :u)))), :(mkk($(number(p)))($(number(p)))),
        :(mk2($(array(p)), $(array(p)))), isempty(p.closures) ? :(mk(s)) : :(via($(rand(p.rng, p.closures)))))
    name!(p) = begin
        ended = one_of(p, p.loops, p.branches)
        isempty(ended) ? Symbol(:h, p.count += 1) : popat!(ended, rand(p.rng, eachindex(ended)))
    end
    bind!(p, value) = (name = name!(p); push!(p.closures, name); :($name = $value))
    # `$early` calls the closure that is only made after it.
    bind_early!(p, value) = begin
        early, name = name!(p), name!(p)
        push!(p.closures, early, name)
        [:($early = v -> begin $name(v) + t end), :($(one_of(p, :s, :t)) = $(one_of(p, 0.5, :s, :(w[1])))), :($name = $value)]
    end
    statement(p, depth) = begin
        kind = rand(p.rng, 1:(depth > 0 ? 20 : 16))
        number_name, array_name = one_of(p, :s, :t), one_of(p, :w, :u)
        kind == 5 ? bind_early!(p, made(p)) : kind < 5 ? bind!(p, made(p)) :
        kind == 6 && !isempty(p.closures) ? bind!(p, one_of(p, rand(p.rng, p.closures), :(v -> begin $(rand(p.rng, p.closures))(v) + s end))) :
        kind == 7 && rand(p.rng, Bool) ? :(j = $(one_of(p, 1, 2, 5))) : kind <= 9 ? :($number_name = $(number(p))) : kind == 10 ? :($number_name += $(number(p, true))) :
        kind == 11 ? :($array_name = $(rand(p.rng, (0.5, 2.0))) * $(one_of(p, :w, :u, :x))) :
        kind == 12 ? (p.writes ? :($array_name[$(rand(p.rng, 1:2))] = $(number(p))) : :($array_name = $(number(p)) * x)) :
        kind <= 15 ? :(e = 0.7 * e + $(call(p, number(p, true)))) :
        kind == 16 ? :(e = 0.7 * e + $(one_of(p, p.writes ? :(put($array_name, $(number(p, true)))) : :(u[1] + t), isempty(p.closures) ? :t : :(ap($(rand(p.rng, p.closures)), 2.0))))) :
        block(p, kind, depth - 1)
    end
    block(p, kind, depth) = begin
        outside, branches = copy(p.closures), p.branches
        p.branches = Symbol[]
        body = list(p, depth, rand(p.rng, 2:4))
        p.branches = branches
        kind == 17 && return Expr(:block, body...)
        # Only the statements of the branch or the loop know its closures.
        append!(kind == 20 ? p.loops : p.branches, setdiff(p.closures, outside))
        p.closures = outside
        kind == 20 ? :(for i in 1:2; $(body...); end) : Expr(:if, one_of(p, :(x[1] > 0.0), condition(p)), Expr(:block, body...))
    end
    list(p, depth, n) = reduce(vcat, (statement(p, depth) for _ in 1:n); init=Any[])
    statements(seed; writes=true) = begin
        p = Program(Xoshiro(seed), writes, Symbol[], 0, Symbol[], Symbol[])
        body = list(p, 2, 9)
        Expr(:block, :(s = 2.0), :(t = 5.0), :(e = 0.0), :(j = 1), :(w = 1.0 * x), :(u = 2.0 * x), body..., (:(e = 0.7 * e + $h(1.5)) for h in p.closures)...,
            :(e + 0.1 * s + 0.01 * t + 0.001 * (w[1] + 2.0 * w[2]) + 0.0001 * (u[1] + 2.0 * u[2])))
    end
    # In a model, each `x` is the parameter or the data `d`, which has the same values here.
    mixed(rng, x) = x
    mixed(rng, x::Symbol) = x === :x ? rand(rng, (:x, :d)) : x
    mixed(rng, x::Expr) = Expr(x.head, Any[mixed(rng, a) for a in x.args]...)
    module Plain
        to_vector(v) = vec(v)
    end
    for maker in MAKERS
        Core.eval(Plain, maker)
        Core.eval(@__MODULE__, :(@deffun @juliacompat @inline $maker))
    end
    # Stan has one variable for an array, so some programs are refused, and the message says what to change.
    refused(f) = try
        f(); false
    catch err
        message = sprint(showerror, err)
        occursin("Give the new one another name", message) || rethrow()
        true
    end
    model_code(model) = Base.invokelatest(StanBlocks.stan_code, model)
    # What Stan gives for the variables `v_1` to `v_n`, and the log density.
    run_stan(model, n) = begin
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in 1:n], BridgeStan.log_density(p.model, X; propto=false)
    end
end

@testitem "slic: random programs with closures give in a function what they give in Julia" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ClosurePrograms] begin
    C = ClosurePrograms
    model(names) = Core.eval(C, :(@slic (; K=3, y=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        y ~ normal(x[1], 1.0)
        $([:($(Symbol(:v_, i)) = $f(x)) for (i, f) in enumerate(names)]...)
    end))
    wanted = Pair{Symbol,Float64}[]
    for seed in 1:40
        f, body = Symbol(:program_, seed), C.statements(seed)
        Core.eval(C.Plain, :($f(x) = $body))
        want = Base.invokelatest(getproperty(C.Plain, f), copy(C.X))
        Core.eval(C, :(@deffun @juliacompat $f(x::vector[k])::real = $body))
        @test Base.invokelatest(getproperty(C, f), copy(C.X)) ≈ want
        C.refused(() -> C.model_code(model([f]))) || push!(wanted, f => want)
    end
    @test length(wanted) >= 30
    values, _ = C.run_stan(model(first.(wanted)), length(wanted))
    @testset "$f" for ((f, want), value) in zip(wanted, values)
        @test value ≈ want
    end
end

@testitem "slic: random programs with closures give in a model what they give in Julia" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ClosurePrograms] begin
    C = ClosurePrograms
    model(names) = Core.eval(C, :(@slic (; K=3, d=$(C.X), y=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        $([:($(Symbol(:v_, i)) = $f(x, d) + 0.0 * x[1]) for (i, f) in enumerate(names)]...)
        y ~ normal(+(0.0, $([Symbol(:v_, i) for i in eachindex(names)]...)), 1.0)
    end))
    wanted = Pair{Symbol,Float64}[]
    for seed in 101:120
        f, body = Symbol(:program_, seed), C.mixed(C.Xoshiro(seed), C.statements(seed; writes=false))
        Core.eval(C.Plain, :($f(x, d) = $body))
        Core.eval(C, :(@deffun @juliacompat @inline $f(x, d) = $body))
        C.refused(() -> C.model_code(model([f]))) || push!(wanted, f => Base.invokelatest(getproperty(C.Plain, f), copy(C.X), copy(C.X)))
    end
    @test length(wanted) >= 15
    values, density = C.run_stan(model(first.(wanted)), length(wanted))
    @testset "$f" for ((f, want), value) in zip(wanted, values)
        @test value ≈ want
    end
    @test density ≈ -0.5 * sum(abs2, C.X) - 0.5 * abs2(0.2 - sum(last, wanted)) - 2 * log(2pi)
end
