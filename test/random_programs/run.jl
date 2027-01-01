# Random small programs that write into arrays which have more than one name: the value of the Julia
# method and of the compiled Stan program for each, or why there is no program.
#
#     julia --project=test test/random_programs/run.jl OUT N SEED [KIND] [PROGRAMS]
#
# KIND is `lists` (the default, lists of vectors), `vectors` (vectors, matrices, their rows and arrays of
# vectors, where a function often gets the same one as two arguments) or `functions` (the same with closures
# that hold such a vector, and give it back or write into it). PROGRAMS, such as `3,17`, runs only those.
# The programs depend on N, SEED and KIND only, so two versions of StanBlocks can be compared.
#
# OUT gets one line per program, separated by tabs: number, `agree`, `DIFFER` or `stop`, the value in
# Julia, the value in Stan, the message and the program. No program should be `DIFFER`. One that stops
# should do so with a message that says what to write instead.
module RandomPrograms
using StanBlocks, Random
import StanBlocks.stan: @deffun, instantiate, stan_model, stan_code
import BridgeStan

const X = [1.0, 2.0]

@deffun @juliacompat begin
    @inline fz_put(v, z) = begin v[1] = z; sum(v) end
    @inline fz_put_list(b, z) = begin b[1][1] = z; sum(b[1]) end
    @inline fz_new(b, v) = begin b[1] = v; 0.0 end
    @inline fz_same(v) = begin v end
    @inline fz_call(g, z) = begin g(z) end
    @inline fz_puts(g, z) = begin e = fz_put(g(1.0), z); 0.5 * e end
    @inline fz_field(p, z) = begin e = fz_put(p.a, z); e + p.b end
    @inline fz_second(v, z) = begin v[2] = z; 0.25 end
    @inline fz_first(v, t) = begin v[1] * t[2] end
    @inline fz_both(v, u) = begin v[1] = 2.0; u[1] = u[1] + 1.0; v[1] end
    @inline fz_fill(v, z) = begin for i in 1:2; v[i] = z * i; end; sum(v) end
    @inline fz_read(v) = begin v[1] + 10.0 * v[2] end
    @inline fz_mat(A, z) = begin A[1, 1] = z; A[1, 1] + A[2, 1] end
    fz_plain(x::vector[n], s::real) = begin [s * x for i in 1:2] end
end

pick(r, xs) = xs[rand(r, 1:length(xs))]
block(statements) = "begin " * join(statements, "; ") * " end"
names_c(statement) = occursin(r"\bc\b", statement)

# A program is the text of its inline functions and of the function that calls them.

# The vectors `v` and `u` are often the same, and `c` is a second name for one of them.
function vector_program(r, k)
    second = pick(r, ("c = v", "c = v", "c = v", "c = u", "c = fz_same(v)", "c = v[1:2]", "c = 1.0 * v", "c = v; d = c",
        "if x[1] > 0.0; c = v; else; c = u; end", "if x[1] > 0.0; c = 1.0 * v; else; c = v; end",
        "c = 1.0 * v; if x[1] > 0.0; c = v; end"))
    writes = ["u[1] = 7.0", "u[1] = 7.0", "u[2] = 6.0", "s += fz_put(u, 5.0)", "s += fz_put(u, 4.0)",
        "s += fz_fill(u, 1.5)", "u .= 3.0", "s += fz_both(u, z)", "v[1] = 8.0", "s += fz_put(v, 2.5)",
        "c[1] = 4.5", "s += fz_put(c, 3.5)", "z[1] = 9.0", "for i in 1:2; u[i] = 2.0 * i; end",
        "if x[1] > 0.0; u[1] = 6.5; end",
        # Closures that are written out in a call.
        "s += fz_call(q -> begin u[1] = q; 0.5 end, 5.25)", "s += fz_call(q -> fz_put(u, q), 4.75)", "s += fz_puts(q -> u, 3.75)",
        # A record that is written out in a call.
        "s += fz_field((; a = u, b = 0.5), 2.25)", "s += fz_field((; a = v, b = z[1]), 3.25)",
        "s += fz_field((; a = u, b = 2.0 * u[1]), 1.5)", "s += fz_field((; a = u, b = sum(v)), 2.0)",
        # Neighbouring entries, and all of them in the opposite order.
        "for i in 1:1; u[i + 1] = c[i]; end", "for i in 1:1; c[i] = u[i + 1]; end", "for i in 1:2; u[3 - i] = 2.0 * c[i]; end",
        "c = v", "c = u", "c = 1.0 * c", "if x[1] > 0.0; c = v; end", "if x[1] < 0.0; c = 2.0 * v; end"]
    reads = ["s += 10.0 * c[1]", "s += 100.0 * v[1]", "s += 1000.0 * u[1]", "s += 17.0 * fz_read(c)", "s += 29.0 * z[1]"]
    body = String[]
    rand(r) < 0.4 && push!(body, pick(r, filter(!names_c, writes)))
    push!(body, second)
    foreach(_ -> push!(body, pick(r, rand(r) < 0.7 ? writes : reads)), 1:rand(r, 1:2))
    append!(body, shuffle(r, reads)[1:rand(r, 1:5)])
    kind = pick(r, (:vector, :vector, :vector, :matrix, :entries, :rows))
    shape = pick(r, (:inline, :inline, :nested, :lambda, :loop, :branch))
    shape === :loop && (body = ["for j in 1:2", body..., "end"])
    shape === :branch && (body = ["if x[2] > 0.0", body..., "end"])
    code = block(["s = 0.0", body..., "s"])
    first_entry = kind === :matrix ? "[1, 1]" : "[1]"
    if kind === :matrix
        # The same body on the entries of a matrix.
        code = replace(code, r"\b([uvcdz])\[([12i]|i \+ 1|3 - i)\]" => s"\1[\2, 1]", "c = v[1:2]" => "c = v[1:2, 1:2]",
            "fz_read(c)" => "c[2, 1]", r"fz_(put|fill)\((\w), ([\d.]+|q)\)" => s"fz_mat(\2, \3)",
            r"fz_puts\(q -> (\w), ([\d.]+)\)" => s"fz_mat(\1, \2)",
            r"fz_field\(\(; a = (\w), b = [^)]*\), ([\d.]+)\)" => s"fz_mat(\1, \2)",
            r"fz_both\((\w), (\w)\)" => s"fz_mat(\1, 1.25)")
    end
    head = kind === :vector ? ["w = 1.0 * x", "y = 2.0 * x"] :
        kind === :matrix ? ["w = x * x'", "y = 2.0 * (x * x')"] :
        kind === :rows ? ["a = x * x'", "y = 2.0 * x'"] : ["a = rep_array(x, 2)", "y = 2.0 * x"]
    entries = kind in (:entries, :rows)
    w = entries ? "a[1]" : "w"
    v, u, z = pick(r, ((w, w, "y"), (w, w, "y"), (w, w, w), (w, "y", "y"), (w, "y", w),
        entries ? ("a[1]", "a[2]", "y") : ("y", w, "y")))
    functions, call = "@inline fz_g$k(v, u, z, x) = $code", "fz_g$k($v, $u, $z, x)"
    if shape === :nested
        functions = "begin\n@inline fz_h$k(v, u, z, x) = $code\n" *
            "@inline fz_g$k(v, u, z, x) = begin fz_h$k(v, u, z, x) + 0.5 * v$first_entry end\nend"
    elseif shape === :lambda
        functions, call = "", "g($v, $u, $z)"
        push!(head, "g = (v, u, z) -> $code")
    end
    functions, block([head..., "s0 = $call", "s0 + 0.001 * $w$first_entry + 0.0001 * y$first_entry"])
end

# `put` writes into the vector `held` and `get` gives it back. A function gets them as arguments, often with
# the same vector as `v` or `u`, or a closure reads them from the function around it.
function function_program(r, k)
    entries, around = rand(r) < 0.3, rand(r) < 0.35
    w = entries ? "a[1]" : "w"
    head = entries ? ["a = rep_array(x, 2)", "y = 2.0 * x"] : ["w = 1.0 * x", "y = 2.0 * x"]
    held = pick(r, (w, w, w, "y", entries ? "a[2]" : "y"))
    putting = pick(r, ("q -> begin $held[1] = q; 0.5 end", "q -> begin $held[2] = $held[1] + q; $held[1] end", "q -> fz_put($held, q)",
        "q -> begin $held[1] * q end"))
    getting = pick(r, ("q -> $held", "q -> $held", "q -> fz_same($held)", "q -> 1.0 * $held", "q -> $held[1:2]"))
    way = around ? pick(r, (:own, :handed)) : pick(r, (:own, :own, :field, :renamed, :handed))
    put(z) = way === :field ? "fs.put($z)" : way === :renamed ? "p($z)" : way === :handed ? "fz_call(put, $z)" : "put($z)"
    get_ = way === :field ? "fs.get(1.0)" : way === :handed ? "fz_call(get, 1.0)" : "get(1.0)"
    second = pick(r, ("c = v", "c = v", "c = $get_", "c = $get_", "c = u", "c = fz_same(v)", "c = v[1:2]"))
    source = pick(r, ("v", "to_vector(v)", "v[1:2]", "c", get_))
    writes = ["u[1] = 7.0", "s += fz_put(u, 5.0)", "s += $(put("7.5"))", "s += $(put("7.5"))", "s += $(put("3.5"))", "c[1] = 4.5",
        "s += fz_put(c, 2.5)", "v[2] = 8.0", "c = v", "c = $get_",
        "s += sum([e + fz_put(u, 1.5) for e in $source])", "s += sum([e + $(put("1.25")) for e in $source])",
        "s += sum([e + fz_second(u, 1.75) for e in $source])", "s += sum([$(put("2.5")) + e for e in $source])",
        "s += fz_put($get_, 4.25)", "s += fz_second($get_, 5.5)", "s += t[1] * fz_first(c, t)",
        "for e in $source; u[2] = 2.75; s += e; end", "for e in $source; s += e + $(put("2.25")); end",
        "s += fz_field((; a = u, b = 0.5), 2.25)", "s += fz_field((; a = $get_, b = 0.5), 3.25)", "s += fz_field((; a = u, b = sum($get_)), 1.25)",
        "s += fz_call(q -> $(put("q")), 1.5)", "s += fz_puts(q -> u, 3.75)", "s += fz_puts(q -> $get_, 4.75)",
        "s += sum([fz_call(q -> begin u[2] = q; 0.5 end, 2.25) + e for e in $source])", "s += sum([e + fz_puts(q -> u, 1.25) for e in $source])"]
    around && append!(writes, ["$w[1] = 6.25", "$w[1] = 6.25", "s += fz_put($w, 6.75)"])
    reads = ["s += 10.0 * c[1]", "s += 100.0 * v[1]", "s += 1000.0 * u[1]", "s += 17.0 * fz_read(c)", "s += 29.0 * sum($get_)"]
    body = way === :renamed ? ["p = put"] : String[]
    rand(r) < 0.3 && push!(body, pick(r, ("u[2] = 1.75", "s += $(put("0.25"))")))
    push!(body, second)
    foreach(_ -> push!(body, pick(r, writes)), 1:rand(r, 1:3))
    append!(body, shuffle(r, reads)[1:rand(r, 1:5)])
    rand(r) < 0.2 && (body = ["for j in 1:2", body..., "end"])
    code = block(["s = 0.0", "t = (0.5, 2.0)", body..., "s"])
    v, u = pick(r, ((w, w), (w, w), (w, "y"), ("y", w), (held, "y")))
    if around
        functions, call = "", "g($v, $u)"
        append!(head, ["put = $putting", "get = $getting", "g = (v, u) -> $code"])
    elseif way === :field
        functions, call = "@inline fz_g$k(fs, v, u) = $code", "fz_g$k((; put = $putting, get = $getting, other = q -> $(pick(r, (held, "y")))), $v, $u)"
    else
        functions, call = "@inline fz_g$k(put, get, v, u) = $code", "fz_g$k($putting, $getting, $v, $u)"
    end
    functions, block([head..., "s0 = $call", "s0 + 0.001 * $w[1] + 0.0001 * y[1]"])
end

# The lists of vectors `b` and `d` are often the same, `u` is often a vector of one of them, and `c` is
# a second name for a list or for a part of it.
function list_program(r, k)
    list(s) = pick(r, ("[$s * x for i in 1:2]", "[$s * x for i in 1:2]", "fz_plain(x, $s)"))
    head, same = ["b = $(list("2.0"))"], rand(r) < 0.5
    same || push!(head, "d = $(list("3.0"))")
    d = same ? "b" : "d"
    u = pick(r, ("b[1]", "b[1]", "b[2]", "$d[1]", "x_"))
    u == "x_" && push!(head, "x_ = 1.5 * x")
    shape = pick(r, (:inline, :inline, :closure_in, :closure_top, :branch, :outer_write))
    second = pick(r, ("c = b", "c = b", "c = b", "c = b[1:2]", "c = fz_same(b)", "c = d", "c = 3.0 .* b"))
    writes = ["s += 3.0 * fz_put(u, 7.0)", "s += 3.0 * fz_put(u, 7.0)", "u[1] = 9.0", "s += 5.0 * fz_put(b[1], 5.0)",
        "b[1][1] = 8.0", "b[2][1] = 6.5", "s += fz_put(c[1], 4.0)", "c[2][1] = 6.0", "d[1] = 4.0 * v",
        "s += fz_new(d, 5.0 * v)", "s += fz_put_list(b, 3.0)", "s += fz_put_list(c, 2.5)", "s += fz_put(d[2], 1.5)",
        "s += fz_call(q -> begin b[1][1] = q; 0.5 end, 4.5)", "s += fz_call(q -> fz_put(d[1], q), 2.75)", "s += fz_puts(q -> b[1], 3.25)",
        "s += fz_puts(q -> u, 1.75)", "s += fz_field((; a = b[1], b = 0.5), 2.75)", "s += fz_field((; a = u, b = 0.5), 3.75)", "s += fz_field((; a = b[1], b = b[1][1] + 1.0), 2.25)"]
    reads = ["s += 10.0 * c[1][1]", "s += 100.0 * b[1][1]", "s += 1000.0 * d[1][1]", "s += 17.0 * u[1]", "s += 29.0 * c[2][1]"]
    body = String[]
    rand(r) < 0.5 && push!(body, pick(r, filter(!names_c, writes)))
    push!(body, second)
    foreach(_ -> push!(body, pick(r, rand(r) < 0.7 ? writes : reads)), 1:rand(r, 1:3))
    append!(body, reads)
    shape === :branch && (body = ["if v[1] > 0.0", body..., "else", "s = $(rand(r, 1:9)).0", "end"])
    code = block(["s = 0.0", body..., "s"])
    functions, call = "@inline fz_g$k(b, u, d, v) = $code", "s0 = fz_g$k(b, $u, $d, x)"
    if shape === :closure_in && rand(r) < 0.5
        functions = "@inline fz_g$k(b, d, v) = begin p = u -> $code; p($(replace(u, "x_" => "v"))) end"
        call = "s0 = fz_g$k(b, $d, 1.0 * x)"
    elseif shape === :closure_in
        functions = "@inline fz_g$k(b, w, d, v) = begin p = u -> $code; p(w) end"
    elseif shape in (:closure_top, :outer_write)
        # The closure reads the lists of the function around it.
        same && push!(head, "d = [3.0 * x for i in 1:2]")
        push!(head, "v = 1.0 * x")
        functions, call = "", "p = u -> $code; $(shape === :outer_write ? "b[1][1] = 2.25; " : "")s0 = p($(replace(u, "x_" => "v")))"
    end
    functions, block([head..., call, "s0 + 0.001 * b[1][1] + 0.0001 * b[2][1]"])
end

parse_program(s) = Meta.parse(replace(s, "; else;" => "; else ", r"(if [^;]*);" => s"\1; "))
# StanBlocks wraps what stops it in an error of its own.
interrupted(e) = e isa InterruptException || e isa LoadError && interrupted(e.error) ||
    e isa StanBlocks.StanBlocksError && interrupted(e.cause isa Tuple ? first(e.cause) : e.cause)
short(e) = first(replace(sprint(showerror, e), r"\s+" => " "), 400)
wrapper(k) = Symbol(:fz_f, k)
model(ks) = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
    x::vector[K] ~ normal(0.0, 1.0)
    obs ~ normal(x[1], 1.0)
    $((:($(Symbol(:v_, k)) = $(wrapper(k))(x)) for k in ks)...)
end))

# The Julia value of each program and whether there is Stan code for it.
function julia_values!(stops, programs, ks)
    values = Dict{Int,Any}()
    for k in ks
        functions, body = programs[k]
        try
            isempty(functions) || Core.eval(@__MODULE__, :(@deffun @juliacompat $(parse_program(functions))))
            Core.eval(@__MODULE__, :(@deffun @juliacompat $(wrapper(k))(x::vector[n])::real = $(parse_program(body))))
            values[k] = Base.invokelatest(getglobal(@__MODULE__, wrapper(k)), copy(X))
            Base.invokelatest(stan_code, model([k]))
        catch e
            interrupted(e) && rethrow()
            stops[k] = short(e)
        end
    end
    values
end

# One Stan program computes them all. If it doesn't compile, each half is tried on its own.
function stan_values!(values, stops, ks)
    isempty(ks) && return values
    try
        Base.invokelatest() do
            compiled = instantiate(stan_model(model(ks))).model
            names = BridgeStan.param_names(compiled; include_tp=true, include_gq=true)
            drawn = BridgeStan.param_constrain(compiled, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(compiled, 1))
            foreach(k -> values[k] = only(drawn[names .== "v_$k"]), ks)
        end
    catch e
        interrupted(e) && rethrow()
        length(ks) == 1 && return (stops[only(ks)] = "no Stan value: " * short(e); values)
        half = length(ks) ÷ 2
        stan_values!(values, stops, ks[1:half])
        stan_values!(values, stops, ks[half+1:end])
    end
    values
end

function run(out, n, seed, kind="lists", only_these="")
    make = kind == "vectors" ? vector_program : kind == "functions" ? function_program : kind == "lists" ? list_program :
        error("KIND is lists, vectors or functions, not $kind")
    r = MersenneTwister(seed)
    programs = [make(r, k) for k in 1:n]
    ks = isempty(only_these) ? collect(1:n) : parse.(Int, split(only_these, ','))
    stops = Dict{Int,String}()
    julia = julia_values!(stops, programs, ks)
    stan = stan_values!(Dict{Int,Any}(), stops, filter(k -> !haskey(stops, k), ks))
    verdict(k) = haskey(stops, k) ? "stop" : stan[k] ≈ julia[k] ? "agree" : "DIFFER"
    open(out, "w") do io
        for k in ks
            println(io, join((k, verdict(k), get(julia, k, "-"), get(stan, k, "-"), get(stops, k, ""), join(programs[k], " || ")), '\t'))
        end
    end
    println(join(("$what $(count(k -> verdict(k) == what, ks))" for what in ("agree", "DIFFER", "stop")), ", "))
end
end

RandomPrograms.run(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4:end]...)
