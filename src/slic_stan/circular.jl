# Circular values use a fixed auxiliary radial law. In polar coordinates the
# density is r * normal(r | 1, 0.1) * prior(theta): integrating out r changes
# only a constant, so the declared angular law is preserved without a Jacobian.
# Keeping r near one avoids the narrow wedge near zero of a normal 2-vector.
@deffun begin
    circular_angle(v::vector[2])::real = atan2(v[2], v[1])
    circular_angle(v::vector[n, 2])::real[n] = begin
        out::real[n]
        for i in 1:n
            out[i] = circular_angle(v[i])
        end
        out
    end
    circular_radius_log_density(v::vector[2])::real = normal_lpdf(norm2(v), 1.0, 0.1)
    circular_radius_log_density(v::vector[n, 2])::real = begin
        lp = 0.0
        for i in 1:n
            lp += circular_radius_log_density(v[i])
        end
        lp
    end
    circular_wrap(x::real)::real = atan2(sin(x), cos(x))
    circular_wrap(x::real[n])::real[n] = begin
        out::real[n]
        for i in 1:n
            out[i] = circular_wrap(x[i])
        end
        out
    end
end

_check_circular_shape(sizes; name, info) = begin
    _plate_in_enclosing_loop(info) && error(
        "Circular declaration `", name, "` inside a plate or scan is not supported yet; ",
        "declare circular parameters at model or submodel scope.")
    length(sizes) <= 1 && all(s -> stan_ndim(s) == 0, sizes) || error(
        "Circular declaration `", name, "` takes no size or one scalar integer size: ",
        "`circular` or `circular[n]`.")
    nothing
end

_circular_constraints(cons, rhs; name) = begin
    written = filter(in(CONSTRAINT_KEYS), keys(rhs.kwargs))
    isempty(written) || error(
        "Circular declaration `", name, "` does not take bound or affine kwargs; ",
        "specify the angular support in its prior, on [-pi, pi].")
    # In particular, von_mises' inferred [0, 2pi] interval is a coordinate
    # convention for an ordinary real, not a restriction on a circular angle.
    ((;), rhs)
end

_declare_circular!(b, x; info) = begin
    name, t = expr(x), type(x)
    free_name = Symbol(name, :_circular)
    haskey(content(b), free_name) &&
        get(type(content(b)[free_name]).info, :circular_owner, nothing) === name && return nothing
    free_name in keys(info) && error(
        "Cannot declare the compiler-owned `", free_name, "` behind `", name,
        "::circular`: the model already defines that name.")
    free = StanExpr(free_name, StanType(types.vector, (stan_size(t)..., stan_expr(2));
        qual=:parameter, circular_owner=name))
    info[free_name] = free
    _declare!(b, free; info)
    push!(block(info, :transformed_parameters),
        CanonicalExpr(:(=), x, stan_call(circular_angle, free)); info)
    target = StanExpr(:target, StanType(types.real; qual=:parameter))
    push!(block(info, :model), CanonicalExpr(:+=, target, stan_call(circular_radius_log_density, free)); info)
    nothing
end

# The principal interval is the support a circular angle implies, as `lower=0`
# is for `positive_ordered` (`_center_support`, passes.jl). A native family is
# truncated there: the fitted statement carries the normaliser whenever it
# depends on a parameter (`_truncated_sampling_rhs`, passes.jl), so
# `theta::circular ~ normal(mu, 1)` gives `mu` no hidden Phi tilt (todo
# 1l1odrx), and the re-draw is the same truncated law. The von Mises family
# has unit mass on every full period, so it needs no truncation. A bound the
# family's own support already sets inside the interval (`exponential` implies
# lower=0) stays the family's.
# Data-qualified literals (`_literal_expr`), so a family with data arguments
# keeps its constant normaliser and its lean native statement.
_circular_support() = (; lower=_literal_expr(-Float64(pi)), upper=_literal_expr(Float64(pi)))
_circular_support(rhs::CanonicalExpr) = begin
    head(rhs) === builtin.von_mises && return (;)
    implied = autokwargs(rhs)
    inside(k) = begin
        b = _bound_value(get(implied, k, nothing))
        b isa Real && (k === :lower ? b >= -pi : b <= pi)
    end
    (; (k => v for (k, v) in pairs(_circular_support()) if !inside(k))...)
end
# A native, non-HOF family: its truncation to the interval is known here. A
# custom family or a distribution HOF is its author's contract (`_implied_support`,
# passes.jl): the fitted density is its own on the principal interval.
_circular_native_family(family) =
    _builtin_family(family) && isnothing(_distribution_hof(family))
# A prior no likelihood reaches is re-drawn only when its draw is exactly the
# fitted law: von Mises, or a native family truncated to the interval. Any other
# prior stays a sampled parameter, like a non-exchangeable ordered prior.
_circular_redrawable(rhs) = begin
    family = _sampling_head(rhs)
    family === builtin.von_mises || _circular_native_family(family)
end

_circular_redraw(lhs, rhs, token) = begin
    real_token = StanExpr(types.real,
        StanType(types.tokenof{types.real}, stan_size(token); value=types.real, qual=:data))
    call = expr(rhs)
    family = _sampling_head(rhs)
    if family === builtin.von_mises
        # Stan's draw is on a 2pi interval centred at mu, which need not be
        # the principal interval exposed by atan2 in a fitted program.
        draw = _check_redraw_resolves(lhs, rhs, rng_expr(real_token, rhs))
        return stan_call(circular_wrap, draw)
    end
    _check_redraw_improper(lhs, rhs)
    if _circular_native_family(family)
        bounded = StanExpr(remake(call, call.args...; _circular_support(call)..., call.kwargs...), type(rhs))
        return _check_redraw_resolves(lhs, rhs, redraw_rng_expr(real_token, bounded))
    end
    # A custom family's or HOF's own draw, mapped to the principal interval
    # (a cv-held-out angle, or one whose prior reads a draw).
    stan_call(circular_wrap, _check_redraw_resolves(lhs, rhs, redraw_rng_expr(real_token, rhs)))
end
