"""
Programs that are put together at random: functions make closures from numbers, arrays, tuples and
`c ? w : v`, and blocks, branches and loops assign or write into what the closures were given. Some
closures are called by one that is written before them, some assign a variable and call another one,
and some take the name of one that ended. Stan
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
        :(put(v, z) = begin v[1] = z; v[2] end), :(ap(f, v) = begin f(v) end),
        :(mks(v) = begin z -> begin sum(v) * z end end), :(mkss(a, b) = begin z -> begin sum(a) + 3.0 * sum(b) + z end end)]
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
    # Outside of `c ? a : b`, a condition can call a closure that assigns something.
    called_condition(p) = rand(p.rng) < 0.7 ? condition(p) : :($(call(p, number(p, true))) > $(one_of(p, 1.0, 4.0)))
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
    # A part of an array, also an empty one (`j` can be 5), and one of two parts with their own sizes.
    part(p) = begin
        plain() = one_of(p, :($(one_of(p, :w, :u))[$(one_of(p, :(1:2), :(2:3), :(3:3), :(j:3), :(3:1)))]), array(p))
        one_of(p, plain(), :($(condition(p)) ? $(plain()) : $(plain())), :($(condition(p)) ? $(plain()) : $(condition(p)) ? $(plain()) : $(plain())))
    end
    made(p) = one_of(p, :(mks($(part(p)))), :(mks($(part(p)))), :(mkss($(part(p)), $(part(p)))), :(mk($(number(p)))), :(mk($(number(p)))), :(mkc($(array(p)))), :(mkc($(array(p)))), :(mkq((; a=$(array(p)), b=$(number(p))))),
        :(mktu(($(array(p)), $(number(p))))), :($(p.writes ? :mkw : :mkc)($(one_of(p, :w, :u)))), :(mkk($(number(p)))($(number(p)))),
        :(mk2($(array(p)), $(array(p)))), isempty(p.closures) ? :(mk(s)) : :(via($(rand(p.rng, p.closures)))))
    name!(p, ended=one_of(p, p.loops, p.branches)) = begin
        isempty(ended) ? Symbol(:h, p.count += 1) : popat!(ended, rand(p.rng, eachindex(ended)))
    end
    bind!(p, value) = (name = name!(p); push!(p.closures, name); :($name = $value))
    # `$early` calls the closure that is only made after it.
    bind_early!(p, value) = begin
        # The branch that bound a name keeps it for `early`, so that is no name to take here.
        name = name!(p, p.loops)
        early = name!(p)
        push!(p.closures, early, name)
        [:($early = v -> begin $name(v) + t end), :($(one_of(p, :s, :t)) = $(one_of(p, 0.5, :s, :(w[1])))), :($name = $value)]
    end
    # A closure that assigns a variable and calls another closure.
    changing(p) = begin
        number_name, f = one_of(p, :s, :t), isempty(p.closures) ? :abs : rand(p.rng, p.closures)
        one_of(p, :(v -> begin $number_name = v; $f(v) + $number_name end), :(v -> begin $number_name = 0.5 * $number_name + v; $f(1.0) end),
            :(v -> begin if v > 1.0; $number_name = v; end; $f(v) + $number_name end), :(v -> begin e1 = $f(v); w = v * x; e1 + $f(1.0) end))
    end
    statement(p, depth) = begin
        kind = rand(p.rng, 1:(depth > 0 ? 20 : 16))
        number_name, array_name = one_of(p, :s, :t), one_of(p, :w, :u)
        kind == 5 ? bind_early!(p, made(p)) : kind < 5 ? bind!(p, made(p)) :
        kind == 6 && !isempty(p.closures) ? bind!(p, one_of(p, rand(p.rng, p.closures), :(v -> begin $(rand(p.rng, p.closures))(v) + s end), changing(p), changing(p))) :
        kind == 7 && rand(p.rng, Bool) ? :(j = $(one_of(p, 1, 2, 5))) : kind <= 9 ? :($number_name = $(number(p))) : kind == 10 ? :($number_name += $(number(p, true))) :
        kind == 11 ? :($array_name = $(rand(p.rng, (0.5, 2.0))) * $(one_of(p, :w, :u, :x))) :
        kind == 12 ? (p.writes ? :($array_name[$(rand(p.rng, 1:2))] = $(number(p))) : :($array_name = $(number(p)) * x)) :
        kind == 13 ? :(e = 0.7 * e + $(one_of(p, :(sum([$(call(p, :(0.5 * m))) for m in 1:2])), :($(call(p, 0.5)) * $(call(p, :s)))))) :
        kind <= 15 ? :(e = 0.7 * e + $(call(p, number(p, true)))) :
        kind == 16 ? :(e = 0.7 * e + $(one_of(p, p.writes ? :(put($array_name, $(number(p, true)))) : :(u[1] + t), isempty(p.closures) ? :t : :(ap($(rand(p.rng, p.closures)), 2.0))))) :
        block(p, kind, depth - 1)
    end
    # The statements of a branch or a loop. Nothing else knows its closures.
    inside!(p, depth, ended) = begin
        outside, branches = copy(p.closures), p.branches
        p.branches = Symbol[]
        body = list(p, depth, rand(p.rng, 2:4))
        p.branches = branches
        append!(ended, setdiff(p.closures, outside, ended))
        p.closures = outside
        Expr(:block, body...)
    end
    block(p, kind, depth) = begin
        if kind == 17
            branches, p.branches = p.branches, Symbol[]
            body = Expr(:block, list(p, depth, rand(p.rng, 2:4))...)
            p.branches = branches
            return body
        elseif kind == 20
            # In a model, the name of a closure stays taken after the loop.
            ended = p.writes ? p.loops : Symbol[]
            rand(p.rng, Bool) && return :(for i in 1:2; $(inside!(p, depth, ended).args...); end)
            n = Symbol(:n, p.count += 1)
            more = one_of(p, :($n < 2), :($n < 2 && $(condition(p))))
            return Expr(:block, :($n = 0), :(while $more; $n = $n + 1; $(inside!(p, depth, ended).args...); end))
        end
        first_condition, ended = one_of(p, :(x[1] > 0.0), called_condition(p)), Symbol[]
        branches = Any[inside!(p, depth, ended)]
        # The branches bind different names, since a name after them would be one of several closures.
        rand(p.rng) < 0.4 && push!(branches, Expr(:elseif, Expr(:block, called_condition(p)), inside!(p, depth, ended), inside!(p, depth, ended)))
        append!(p.branches, ended)
        Expr(:if, first_condition, branches...)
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
        occursin(r"Give the (new one|changed value|new array) another name|give the value that it changes to another name", message) || rethrow()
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
