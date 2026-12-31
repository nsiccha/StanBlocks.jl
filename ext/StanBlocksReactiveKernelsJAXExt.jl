# JAX translations of Stan's builtins whose Julia twins ReactiveKernels cannot
# translate from their source, written with the names ReactiveKernelsJAX declares.
module StanBlocksReactiveKernelsJAXExt

using StanBlocks
import ReactiveKernels, ReactiveKernelsJAX
using ReactiveKernelsJAX: Context, Operand

# The Julia implementation uses a differentiable Taylor series; JAX has its
# own matrix exponential with its own derivative. This preserves the operation
# without translating the Julia implementation's data-dependent while loop.
function ReactiveKernelsJAX.translate_call(ctx::Context,
        ::typeof(StanBlocks._deffun_julia_matrix_exp), args::Vector{Operand})
    argument = only(args)
    isempty(argument.extent) && iszero(argument.padded) || throw(ArgumentError(
        "StanBlocks matrix_exp JAX translation requires an unpadded dense matrix; " *
        "padded ragged matrices are not supported."))
    ReactiveKernelsJAX.result(StanBlocks._deffun_julia_matrix_exp, args,
        "jax.scipy.linalg.expm(" * argument.code * ")")
end

# Stan's `log_sum_exp` is ReactiveKernels' tie-exact translation of the
# LogExpFunctions function of the same shape, value for value (snag
# `jax-source-has-n-a3964196`). Of two scalars, also elementwise when
# broadcast, it is `logaddexp`: a `-Inf` argument gives the other, two `+Inf`
# give `+Inf`, and a tie's derivative is 1/2 per argument. Of an array it is
# `logsumexp`: `-Inf` when empty, a non-finite maximum as is, and the padding
# of a ragged row excluded. The Julia twin spells those cases as early
# returns, which RK does not translate.
ReactiveKernelsJAX.elementwise(::typeof(StanBlocks._julia_log_sum_exp)) =
    ReactiveKernelsJAX.elementwise(ReactiveKernels.LogExpFunctions.logaddexp)
ReactiveKernelsJAX.translate_call(ctx::Context,
        ::typeof(StanBlocks._julia_log_sum_exp), args::Vector{Operand}) =
    ReactiveKernelsJAX.translate_call(ctx, ReactiveKernels.LogExpFunctions.logsumexp, args)

# The rest of Stan's math builtins whose Julia twins branch (todo `1q0bqgu`,
# after snag `jax-source-has-n-a3964196`). Each is Stan's rule over
# ReactiveKernels' translation of the SpecialFunctions function the twin calls,
# so the numerics stay RK's (`lgamma`, log|gamma(x)|, is JAX's `gammaln`
# itself); it applies to scalars and elementwise in broadcasts. A domain error
# of the twin is an RK runtime check.
const SF = StanBlocks.SpecialFunctions

const _HELPERS = Dict{String,String}(
    "_stanblocks_lgamma" => """
def _stanblocks_lgamma(x):
    # Stan's lgamma, log|gamma(x)|: +inf at the poles and at both infinities,
    # where the host twin's SciPy gammaln gives -inf at -inf.
    return jnp.where(x == -jnp.inf, jnp.inf, jsp.gammaln(x))
""",
    "_stanblocks_pole" => """
def _stanblocks_pole(x):
    # Stan Math's is_nonpositive_integer: zero, a negative integer or -inf.
    return (x <= 0) & (jnp.floor(x) == x)
""",
    "_stanblocks_lchoose_k" => """
def _stanblocks_lchoose_k(n, k):
    # Stan Math's binomial_coefficient_log takes k > n / 2 as n - k.
    return jnp.where((n > -1) & (k > n / 2 + 1e-8), n - k, k)
""",
    "_stanblocks_lchoose" => """
def _stanblocks_lchoose(n, k, log_beta):
    # Stan Math's binomial_coefficient_log of n and the reflected k: NaN for a
    # NaN argument, 0 at k = 0, three lgammas below n + 1 = 10, and from there
    # -log_beta - log1p(n), log_beta being lbeta(n + 1 - k, k + 1). Each branch
    # is evaluated on arguments valid for it.
    small = n + 1 < 10
    ns, ks = jnp.where(small, n, 0.0), jnp.where(small, k, 0.0)
    gammas = jsp.gammaln(ns + 1) - jsp.gammaln(ks + 1) - jsp.gammaln(ns + 1 - ks)
    value = jnp.where(small, gammas, -log_beta - jnp.log1p(jnp.where(small, 9.0, n)))
    value = jnp.where(k == 0, 0.0, value)
    return jnp.where(jnp.isnan(n) | jnp.isnan(k), jnp.nan, value)
""",
)
_helper!(ctx::Context, name) = ReactiveKernelsJAX.helper!(ctx, name, _HELPERS[name])
_bind!(ctx::Context, hint, code, T) = ReactiveKernelsJAX.bind!(ctx, hint, Operand(code, T))
_result(f, args, code) =
    Operand(code, ReactiveKernelsJAX.return_type(f, Any[a.T isa Type ? a.T : Any for a in args]))
_check!(ctx::Context, valid, message, E = DomainError) =
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
                            [Operand(valid, Bool), Operand(repr(message), E)])

ReactiveKernelsJAX.elementwise(::typeof(StanBlocks._julia_lgamma)) =
    "_stanblocks_lgamma" => _HELPERS["_stanblocks_lgamma"]

# At a pole `digamma` is NaN and `trigamma` +Inf; RK's function is evaluated
# at 1/2 there, so no pole's infinite derivative reaches the gradient: it is
# zero there, the derivative of the twin's constant.
for (twin, f, value) in ((StanBlocks._julia_digamma, SF.digamma, "jnp.nan"),
                         (StanBlocks._julia_trigamma, SF.trigamma, "jnp.inf"))
    @eval function ReactiveKernelsJAX.elementwise_call(ctx::Context, ::typeof($twin),
                                                       args::Vector{Operand})
        x = ReactiveKernelsJAX.bind!(ctx, :x, only(args))
        pole = _bind!(ctx, :pole, _helper!(ctx, "_stanblocks_pole") * "(" * x.code * ")", Bool)
        inner = ReactiveKernelsJAX.call(ctx, $f,
            [Operand("jnp.where(" * pole.code * ", 0.5, " * x.code * ")", x.T)])
        _result($twin, args, "jnp.where(" * pole.code * ", " * $value * ", " * inner.code * ")")
    end
end

function ReactiveKernelsJAX.elementwise_call(ctx::Context, ::typeof(StanBlocks._julia_lchoose),
                                             args::Vector{Operand})
    n, k = (_bind!(ctx, name, "1.0 * (" * a.code * ")", Float64) for (name, a) in zip((:n, :k), args))
    reflected = _bind!(ctx, :k, _helper!(ctx, "_stanblocks_lchoose_k") * "(" * n.code * ", " *
                                k.code * ")", Float64)
    # Checked after the reflection, as the twin's recursive call checks; a NaN
    # argument returns before any check.
    nan = "jnp.isnan(" * n.code * ") | jnp.isnan(" * k.code * ") | "
    _check!(ctx, nan * "(" * n.code * " >= -1)", "lchoose(n, k) requires n >= -1")
    _check!(ctx, nan * "(" * reflected.code * " >= -1)", "lchoose(n, k) requires k >= -1")
    _check!(ctx, nan * "(" * n.code * " + 1 - " * reflected.code * " >= 0)",
            "lchoose(n, k) requires n + 1 - k >= 0")
    large = "(" * n.code * " + 1 >= 10)"
    log_beta = ReactiveKernelsJAX.call(ctx, SF.logbeta, [
        Operand("jnp.where(" * large * ", " * n.code * " + 1 - " * reflected.code * ", 1.0)", Float64),
        Operand("jnp.where(" * large * ", " * reflected.code * " + 1, 1.0)", Float64)])
    _result(StanBlocks._julia_lchoose, args, _helper!(ctx, "_stanblocks_lchoose") * "(" *
            n.code * ", " * reflected.code * ", " * log_beta.code * ")")
end

# Stan's `modified_bessel_first_kind` is RK's `besseli` (a literal order 0 or 1
# is `jax.scipy.special`'s own function), NaN at either infinity for orders 0
# and 1. Where the twin raises, the module does: a NaN argument, and AMOS's
# errors, at either infinity for any other order and where the value overflows.
function ReactiveKernelsJAX.elementwise_call(ctx::Context,
        ::typeof(StanBlocks._julia_modified_bessel_first_kind), args::Vector{Operand})
    order, x = args
    x = ReactiveKernelsJAX.bind!(ctx, :x, x)
    _check!(ctx, "jnp.logical_not(jnp.isnan(" * x.code * "))",
            "modified_bessel_first_kind: x must not be NaN")
    low = order.code in ("0", "1") ? "True" :
        "((" * order.code * ") == 0) | ((" * order.code * ") == 1)"
    value = ReactiveKernelsJAX.bind!(ctx, :value, ReactiveKernelsJAX.call(ctx, SF.besseli, [order, x]))
    _check!(ctx, "jnp.isfinite(" * x.code * ") | " * low,
            "modified_bessel_first_kind: input argument magnitude too large", ErrorException)
    _check!(ctx, "jnp.isinf(" * x.code * ") | jnp.isfinite(" * value.code * ")",
            "modified_bessel_first_kind: overflow", ErrorException)
    _result(StanBlocks._julia_modified_bessel_first_kind, args,
            "jnp.where(jnp.isinf(" * x.code * "), jnp.nan, " * value.code * ")")
end

# A `@juliacompat` body calls a builtin through `jcall`. ReactiveKernels defines
# that as a function of the module, whose order is a parameter and no longer a
# literal, so this call is translated where it stands. Any other builtin takes the
# ordinary route.
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks.jcall), args::Vector{Operand}) =
    first(args).T === Val{:modified_bessel_first_kind} ?
        ReactiveKernelsJAX.call(ctx, StanBlocks._julia_modified_bessel_first_kind, args[3:end]) :
        ReactiveKernelsJAX.source_call(ctx, StanBlocks.jcall, args)

# Where the recorded source cannot tell a matrix from an array of vectors, these say so.
# Nothing is known of a closure, which is no function here: `Function` stands for one.
_function_type(x::Operand) = x.T === Nothing ? Nothing :
    (f = ReactiveKernelsJAX.function_of(x); f isa Function ? typeof(f) : Function)
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_source_row), args::Vector{Operand}) =
    args[3].T <: AbstractVector && (args[1].T === Val{:unsure} || any(g -> StanBlocks._julia_source_gives_array(_function_type(g)), args[4:end])) ?
        ReactiveKernelsJAX.refuse(StanBlocks._JULIA_SOURCE_UNSURE, ReactiveKernelsJAX.location(ctx)) :
        ReactiveKernelsJAX.source_call(ctx, StanBlocks._julia_source_row, args[1:3])
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_source_argument), args::Vector{Operand}) = begin
    mistaken = StanBlocks._julia_source_mistaken(_function_type(args[1]), args[2].T(), args[3].T, args[4].T, map(_function_type, args[5:end]))
    isnothing(mistaken) ? ReactiveKernelsJAX.source_call(ctx, StanBlocks._julia_source_held, args[4:4]) :
        ReactiveKernelsJAX.refuse(mistaken, ReactiveKernelsJAX.location(ctx))
end
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_source_entries), args::Vector{Operand}) =
    StanBlocks._julia_source_loops(args[1].T, args[2].T, map(_function_type, args[3:end])) ?
        ReactiveKernelsJAX.refuse(StanBlocks._JULIA_SOURCE_LOOP, ReactiveKernelsJAX.location(ctx)) :
        ReactiveKernelsJAX.source_call(ctx, StanBlocks._julia_source_held, args[2:2])
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_source_counted), args::Vector{Operand}) =
    StanBlocks._julia_source_counts(only(args).T) ? ReactiveKernelsJAX.source_call(ctx, StanBlocks._julia_source_held, args) :
        ReactiveKernelsJAX.refuse(StanBlocks._JULIA_SOURCE_LENGTH, ReactiveKernelsJAX.location(ctx))
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_source_outdated), args::Vector{Operand}) =
    ReactiveKernelsJAX.refuse(StanBlocks._julia_source_outdated_message(only(args[1].T.parameters)), ReactiveKernelsJAX.location(ctx))
ReactiveKernelsJAX.translate_call(ctx::Context, ::typeof(StanBlocks._julia_held_unsure), args::Vector{Operand}) =
    ReactiveKernelsJAX.refuse(StanBlocks._JULIA_HELD_UNSURE, ReactiveKernelsJAX.location(ctx))

# JAX has no Bessel function J, Y or K of integer order (its `bessel_jn` loses
# accuracy from moderate arguments), and RK translates none: an upstream
# boundary (stanblocks-use §5), named here rather than as a branch RK cannot
# translate.
for (twin, name) in ((StanBlocks._julia_bessel_first_kind, "bessel_first_kind"),
                     (StanBlocks._julia_bessel_second_kind, "bessel_second_kind"),
                     (StanBlocks._julia_modified_bessel_second_kind, "modified_bessel_second_kind"))
    @eval ReactiveKernelsJAX.elementwise_call(ctx::Context, ::typeof($twin), args::Vector{Operand}) =
        ReactiveKernelsJAX.refuse("Stan's `", $name, "` has no JAX translation: JAX has no ",
            "accurate Bessel function of this kind and ReactiveKernels translates none ",
            "(an upstream boundary)", ReactiveKernelsJAX.location(ctx))
end

end
