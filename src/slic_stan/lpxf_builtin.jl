# `maybe_index(x, idx)` is a trace-time rewriting hook inserted by the
# partly-missing-vector body pre-pass.  After `forward!` resolves the head
# symbol to the bare function `builtin.maybe_index` (via canonical's
# StanExpr2{<:types.func} rewrite), this dispatch intercepts before
# `stan_expr` would need a `tracetype` for `maybe_index`:
#   ndim 0 (scalar) → return `x` unchanged (drop `idx`)
#   ndim 1 (vector) → return `x[idx]`
#   otherwise       → loud error (matrix / array not supported)
expand_inline_or_trace(x::CanonicalExpr{typeof(builtin.maybe_index)}; info) = begin
    nd = stan_ndim(x.args[1])
    nd == 0 && return x.args[1]
    nd == 1 && return stan_call(getindex, x.args[1], x.args[2])
    error(
        "maybe_index: only scalar (rank 0) and vector (rank 1) distribution args are " *
        "supported for partly-missing-vector imputation; got rank-$(nd) for " *
        "$(expr(x.args[1])). Matrix or inherently-joint distribution args cannot be " *
        "element-wise indexed. Use an explicit obs/mis split model instead."
    )
end
# A traced call's `StanExpr` type names only its head (types.jl), so the
# `dims(X)[i]` shape is matched on the getindex's runtime arguments.
fold_shape_query(x::StanExpr{<:CanonicalExpr{typeof(getindex)}}) = _fold_dims_index(x, expr(x).args...)
_fold_dims_index(x, _args...) = x
_fold_dims_index(x, query::StanExpr{<:CanonicalExpr{typeof(builtin.dims)}}, index::StanExpr{<:Integer}) = begin
    arg = expr(query).args[1]::StanExpr
    i = expr(index)
    sz = _dims_query_shape(arg)
    if 1 <= i <= length(sz)
        candidate = sz[i]
        qual(candidate) == :data ? fold_shape_query(candidate) : x
    else
        x
    end
end
_dims_query_shape(x) = stan_size(x)
_dims_query_shape(x::StanExpr2{<:types.row_vector}) = (
    stan_size(x)[1:end-1]..., StanExpr(1, StanType(types.int)), last(stan_size(x)),
)
fetch_data!(x::StanType{<:types.tup}; info) = fetch_data!((stan_size(x), x.info.arg_types); info)

# A distribution HOF has one base-family token among its arguments and owns a
# continuous/discrete pair of aggregate + pointwise wrappers. Registration is
# deliberately generic: future combinators can opt in without adding new
# sampling, likelihood, or RNG lowering methods.
_distribution_hof(::Any) = nothing
# The implementation functions of the combinator `head`, by naming convention:
# `<head>_lpdf`/`_lpmf` and their pointwise and `_rng` companions in builtin.jl.
_hof_companions(head::Symbol) = (; head = getfield(builtin, head), (
    key => getfield(builtin, Symbol(head, :_, key)) for key in (:lpdf, :lpmf, :lpdfs, :lpmfs, :rng)
)...)
const _TRUNCATED_VARIANTS = (
    lower = _hof_companions(:lower_conditioning),
    upper = _hof_companions(:upper_conditioning),
    both = _hof_companions(:conditioning),
)
const _CENSORED_VARIANTS = (
    lower = _hof_companions(:lower_clamping),
    upper = _hof_companions(:upper_clamping),
    both = _hof_companions(:clamping),
)
const _WEIGHTED_HOF = (;
    name = :weighted,
    family_arg = 1,
    data_args = (2,),
    requires_data_lhs = true,
    # The family slot may also hold one of these bounded combinators, whose own
    # arguments are then this HOF's trailing ones; in the token form its bounds
    # are written on `weighted` and forwarded to it.
    nestable = (:truncated, :censored, :interval_censored),
    forwarded_kwargs = (:lower, :upper),
    _hof_companions(:weighted)...,
)
_distribution_hof(::typeof(builtin.weighted)) = _WEIGHTED_HOF
_distribution_hof(::typeof(builtin.truncated)) = (
    name = :truncated,
    family_arg = 1,
    data_args = (),
    requires_data_lhs = false,
    optional_kwargs = (:lower, :upper),
    variants = _TRUNCATED_VARIANTS,
)
_distribution_hof(::typeof(builtin.censored)) = (
    name = :censored,
    family_arg = 1,
    data_args = (),
    # A censored (clamped) law has threshold atoms and is therefore not a valid
    # continuously-parameterised HMC prior. It is an observation model.
    requires_data_lhs = true,
    optional_kwargs = (:lower, :upper),
    variants = _CENSORED_VARIANTS,
)
# `restricted` is Stan's `real<lower=lo> x; x ~ family(args);`: the bounds go on
# the declaration and the model block keeps the family's plain kernel, with no
# truncation normaliser. It never reaches the companion selection below: it
# lowers to the bounded base-family call (its `expand_inline_or_trace` below).
_distribution_hof(::typeof(builtin.restricted)) = (
    name = :restricted,
    family_arg = 1,
    data_args = (),
    requires_data_lhs = false,
    optional_kwargs = (:lower, :upper),
)
# The implementation heads those combinators lower to, their bounds positional.
for (name, requires_data_lhs, variants) in (
        (:truncated, false, values(_TRUNCATED_VARIANTS)),
        (:censored, true, values(_CENSORED_VARIANTS)),
        (:interval_censored, true, (_hof_companions(:interval_evidence_impl),)),
    ), variant in variants
    spec = (; name, family_arg = 1, data_args = (), requires_data_lhs, variant...)
    @eval _distribution_hof(::typeof($(variant.head))) = $spec
end
_distribution_hof(::typeof(builtin.interval_censored)) =
    _distribution_hof(builtin.interval_evidence_impl)

_family_function(x::StanExpr2{<:types.func}) = type(x).info.value
_family_function(x) = error(
    "distribution HOF: expected a base distribution function token, got $(type(x))"
)
# The HOF spec of a resolved call head, or `nothing` for any other head.
_hof_spec_of(x::StanExpr2{<:types.func}) = _distribution_hof(_family_function(x))
_hof_spec_of(x) = nothing
# The same rule as `_retry_shadowed_builtin_call` (forward.jl) for two calls it cannot
# reach (todo `0vjh4md`): the author's own function is used where the builtin of its name
# does not fit. A combinator (`weighted`, `truncated`, …) refuses an argument that is no
# family before the call is traced, so what stands in its family slot decides first.
_own_combinator(x, builtin_head; info) = begin
    spec = _hof_spec_of(builtin_head)
    spec === nothing && return nothing
    own = _own_function(head(x), _family_function(builtin_head); info)
    own !== nothing && (udf_backed(own) || _has_inline_body(own)) || return nothing
    i = spec.family_arg
    i <= length(x.args) && _names_family(x.args[i]; info) ? nothing : own
end
_names_family(x; info) = _family_value_token(x) !== nothing
_names_family(x::StanExpr2{<:types.func}; info) = true
_names_family(x::Union{Symbol,GlobalRef,Function}; info) = begin
    f = _forward_family_slot(x, info)
    f isa StanExpr2{<:types.func} || _family_value_token(f) !== nothing
end
_names_family(x::CanonicalExpr; info) = begin
    f = _forward_head(head(x), info)
    f isa StanExpr2{<:types.func} || return _family_value_token(f) !== nothing
    _sampling_family(_family_function(f)) || _hof_spec_of(f) !== nothing
end
# A function passed to `reduce_sum`, a solver or an element loop (`f.(x)`, `jmap`) is
# looked up before its arguments are known. `_passed_callees` (builtin.jl) gives its
# argument positions, what it is called with, and whether an `@inline` one can be passed:
# Stan's own functions need a definition to call.
_passed_callees(_) = nothing
_own_callees(x, resolved; info) = begin
    passed = _passed_callees(resolved)
    passed === nothing && return resolved
    args = collect(Any, resolved.args)
    changed = false
    for i in passed.slots
        args[i] isa StanExpr2{<:types.func} || continue
        bv = _family_function(args[i])
        called = passed.args(resolved)
        # One's own function comes first, and Stan's where that one does not fit.
        name = x.args[i]
        if name isa Symbol && bv === _own_deffun(name, get_module(info)) || name isa GlobalRef && bv === _called_own(name)
            _defines(bv, called, passed.inline; info) && continue
            known = name isa Symbol ? name : name.name
            bv = getproperty(builtin, known)
            token = forward!(bv; info)
            # StanBlocks writes `abs2` of Julia and Stan's own without a definition.
            defines = udf_backed(bv) || _has_inline_body(bv) || _distribution_hof(bv) !== nothing
            !defines || known in _STAN_FUNCTION_NAMES || _defines(token, called, passed.inline; info) ||
                _neither_fits_error(known, bv, CanonicalExpr(args[i], called...); info)
            args[i] = token
            changed = true
            continue
        end
        own = _own_function(x.args[i], bv; info)
        own === nothing && continue
        (native_backed(bv) || _defines(bv, called, passed.inline; info)) && continue
        token = forward!(own; info)
        _defines(token, called, passed.inline; info) ||
            _neither_fits_error(x.args[i], bv, CanonicalExpr(token, called...); info)
        args[i] = token
        changed = true
    end
    changed ? CanonicalExpr(head(resolved), args...; resolved.kwargs...) : resolved
end
_defines(f, args, inline; info) = begin
    call = CanonicalExpr(f, args...)
    inline && inline_body(call) !== nothing || _fundef(call, _trace_context(info)) !== nothing
end
_is_compile_time_nothing(x) = x === nothing || x === :nothing ||
    (x isa QuoteNode && x.value === nothing)
_forward_call_kwargs(
    x::CanonicalExpr,
    resolved_head::StanExpr2{<:types.func},
    before=Any[];
    info,
    called=resolved_head,
) = _forward_function_kwargs(x, _family_function(resolved_head), before; info, called)
_forward_function_kwargs(x, f, before; info, called=nothing) = begin
    _check_call_keywords(f, x)
    spec = _distribution_hof(f)
    optional = isnothing(spec) ? () :
        (get(spec, :optional_kwargs, ())..., get(spec, :forwarded_kwargs, ())...)
    isempty(optional) && (isempty(x.kwargs) || !_sampling_family(f)) &&
        return _forward_keywords(x.kwargs, before; info, called)
    # A distribution HOF owns these kwargs at trace time. Explicit `nothing`
    # is equivalent to omission and must disappear before generic symbol/type
    # resolution; present bounds remain on the canonical call so `autotype`
    # can also use them as parameter constraints.
    # A Julia vector spliced into a bound is one Stan literal. Generic
    # forwarding would turn it into a Julia vector of separate StanExprs.
    kept = (;[
        key => (key in BOUND_KEYS ? _constraint_value(value) : value)
        for (key, value) in pairs(x.kwargs)
        if !(key in optional && _is_compile_time_nothing(value))
    ]...)
    _forward_keywords(kept, before; info, called)
end
# A sampling family or public combinator refuses a keyword it does not take:
# dropping it changed the model without a word (`y ~ normal(mu, s; uper = hi)` lost
# its truncation, todo 1o5urqm; `censored(normal(mu, s); lower=lo, uper=hi)` its
# upper bound, snag in-cell-interval-c354f5f4). Any sampling call may carry the
# keywords of the declaration it implies: its shape (`autotype`, functions.jl) and
# its constraints (a bound truncates, `offset`/`multiplier` reparametrize). A
# family takes exactly those, plus the marker `restricted` lowers to; a combinator
# takes its own bounds besides the shape. Only the public combinator heads are
# checked: the implementation calls they lower to keep their bounds as kwargs for
# `autotype`. Any other call is left alone.
const _SAMPLING_SHAPE_KWARGS = (:type, :m, :n, :o, :size)
_check_call_keywords(f, x::CanonicalExpr) =
    _sampling_family(f) ? _check_family_keywords(f, x) : nothing
_check_family_keywords(f, x::CanonicalExpr) = begin
    unknown = Tuple(
        k for k in keys(x.kwargs)
        if !(k in _SAMPLING_SHAPE_KWARGS || k in CONSTRAINT_KEYS || k === _RESTRICTED_KEY)
    )
    isempty(unknown) || error(
        "$(nameof(f)): no keyword argument `", join(unknown, "`, `"), "`. A sampling ",
        "family takes the bounds `lower=`/`upper=` (a bound truncates the family), ",
        "the transform `offset=`/`multiplier=` and the shape keywords ",
        "`type`/`n`/`m`/`o`/`size`; its parameters are positional.",
    )
    nothing
end
_check_call_keywords(
    f::Union{typeof(builtin.truncated),typeof(builtin.censored),typeof(builtin.weighted),
        typeof(builtin.restricted)},
    x::CanonicalExpr,
) = begin
    spec = _distribution_hof(f)
    own = (get(spec, :optional_kwargs, ())..., get(spec, :forwarded_kwargs, ())...)
    unknown = Tuple(k for k in keys(x.kwargs) if !(k in own || k in _SAMPLING_SHAPE_KWARGS))
    isempty(unknown) || error(
        "$(spec.name): no keyword argument `", join(unknown, "`, `"), "`. ",
        _hof_keyword_help(f),
    )
    nothing
end
_check_call_keywords(f::typeof(builtin.interval_censored), x::CanonicalExpr) = begin
    bounds = Tuple(k for k in keys(x.kwargs) if k in BOUND_KEYS)
    isempty(bounds) || error(
        "interval_censored: ",
        :upper in bounds ?
            "`lower=`/`upper=` are taken only with one family call as the only " *
            "positional argument, directly on a sampling statement. " :
            "the interval needs its upper endpoint, `upper=`. ",
        _hof_keyword_help(f),
    )
    unknown = Tuple(k for k in keys(x.kwargs) if !(k in _SAMPLING_SHAPE_KWARGS))
    isempty(unknown) || error(
        "interval_censored: no keyword argument `", join(unknown, "`, `"), "`. ",
        _hof_keyword_help(f),
    )
    nothing
end
_hof_keyword_help(::Union{typeof(builtin.truncated),typeof(builtin.censored),typeof(builtin.restricted)}) =
    "Its bounds are `lower=` and `upper=`."
_hof_keyword_help(::typeof(builtin.weighted)) =
    "Its only keywords are `lower=` and `upper=`, which bound a `truncated` or " *
    "`censored` token in its family slot."
_hof_keyword_help(::typeof(builtin.interval_censored)) =
    "Write the interval positionally, `interval_censored(normal(mu, s), lo, hi)` or " *
    "`interval_censored(normal, lo, hi, mu, s)`, or by keyword on the family call: " *
    "`y ~ interval_censored(normal(mu, s); upper = hi)` is the interval `(y, hi]`, " *
    "`lower = lo` makes it `(lo, hi]`, and the same call may sit in `weighted`'s " *
    "family slot."
# The position of a HOF call's BASE family. A nestable combinator in the family
# slot (`weighted(lower_clamping, w, normal, lo, mu, sigma)`) takes this HOF's
# trailing arguments as its own, so kind, carrier and RNG checks look through it.
_hof_trailing_arg(spec) = spec.family_arg + length(spec.data_args) + 1
_check_nestable(spec, inner) = begin
    nestable = get(spec, :nestable, ())
    inner.name in nestable || error(
        "$(spec.name): the family slot takes a base distribution family",
        isempty(nestable) ? "" : " or one of `$(join(nestable, "`, `"))`",
        "; `$(inner.name)` cannot be nested here",
    )
    nothing
end
# Bounds reach a nested combinator from exactly one place; a key given on both
# the HOF and its family must not silently resolve to either.
_disjoint_kwargs(spec, outer::NamedTuple, inner::NamedTuple) = begin
    duplicate = intersect(keys(outer), keys(inner))
    isempty(duplicate) || error(
        "$(spec.name): `", join(duplicate, "=`, `"), "=` is given both on `$(spec.name)` ",
        "and on the combinator in its family slot; write it once",
    )
    (; outer..., inner...)
end
_hof_base_family_index(spec, args) = begin
    i = spec.family_arg
    length(args) >= i || error("distribution HOF: missing family argument $i")
    inner = _distribution_hof(_family_function(args[i]))
    isnothing(inner) && return i
    _check_nestable(spec, inner)
    j = _hof_trailing_arg(spec)
    j - 1 + _hof_base_family_index(inner, args[j:end])
end
_distribution_hof_family(spec, rhs::CanonicalExpr) =
    _family_function(rhs.args[_hof_base_family_index(spec, rhs.args)])
_validate_distribution_hof(spec, lhs, rhs::CanonicalExpr; unbound=false) = begin
    if spec.requires_data_lhs && qual(lhs) != :data && !unbound
        error(
            "$(spec.name): observations must be data-qualified; $(spec.name) priors are not supported"
        )
    end
    for i in spec.data_args
        length(rhs.args) >= i || error("distribution HOF: missing data argument $i")
        qual(rhs.args[i]) == :data || error(
            "$(spec.name): likelihood control arguments must be data-qualified; " *
            "parameter-dependent likelihood weights are not supported"
        )
    end
    nothing
end

# Stan emits every parameter declaration before its transformed-parameters
# block. Consequently a parameter constraint may depend on data (including a
# transformed-data binding) or an earlier genuine parameter, but never on a
# parameter-dependent assignment. Qualifiers alone cannot express that
# distinction: both sampled parameters and transformed-parameter values are
# `:parameter`-qualified, so `forward!` records their declaration provenance in
# `decl_role` and this sampling chokepoint validates the resolved leaves.
_constraint_dependencies!(deps, x::StanExpr{Symbol}) = (push!(deps, x); deps)
_constraint_dependencies!(deps, x::StanExpr) = _constraint_dependencies!(deps, expr(x))
_constraint_dependencies!(deps, x::CanonicalExpr) = begin
    _constraint_dependencies!(deps, x.args)
    _constraint_dependencies!(deps, values(x.kwargs))
end
_constraint_dependencies!(deps, x::Union{Tuple,AbstractArray}) = begin
    foreach(v -> _constraint_dependencies!(deps, v), x)
    deps
end
_constraint_dependencies!(deps, x::NamedTuple) = _constraint_dependencies!(deps, values(x))
_constraint_dependencies!(deps, x) = deps

_validate_parameter_constraint_scope(lhs) = begin
    for (key, constraint) in pairs(constraints(type(lhs)))
        dependencies = StanExpr[]
        _constraint_dependencies!(dependencies, constraint)
        for dependency in dependencies
            dependency_qual = qual(dependency)
            dependency_role = _decl_role(dependency)
            in_scope = dependency_qual === :data ||
                (dependency_qual === :parameter && dependency_role in (:sampled, :unfilled))
            in_scope && continue
            error(
                "Parameter `$(expr(lhs))` has `$(key)=$(expr(constraint))`, but its " *
                "constraint depends on `$(expr(dependency))`, a transformed-parameter " *
                "value. Stan parameter declarations precede transformed parameters; " *
                "a constraint may reference only data or an earlier sampled parameter."
            )
        end
    end
    nothing
end

validate_sampling_rhs(lhs, rhs::StanExpr{<:CanonicalExpr}; info) = begin
    unbound = _declared_observation_lhs(lhs; info)
    unbound || _validate_parameter_constraint_scope(lhs)
    canonical = expr(rhs)
    _check_restricted_lhs(lhs, canonical; unbound)
    spec = _distribution_hof(head(canonical))
    isnothing(spec) || _validate_distribution_hof(spec, lhs, canonical; unbound)
    _check_split_outcome(lhs, canonical; info)
    _check_matrix_variate_args(lhs, canonical)
    nothing
end
# A `matrix` variate of an elementwise family (`z::matrix[m, n] ~ normal(…)`, or
# matrix data) resolves through the matrix overloads in builtin.jl, which take
# each argument as a scalar or as a matrix of the variate's shape (snag
# matrix-parameter-94e1f96c). Stan has no other argument form for it: a vector
# location would reach stanc as an ill-typed `z ~ normal(mu_vec, 1)`, which
# neither the call's type (`real`, the native stub's) nor `_check_lpxf_resolves`
# (the name is native-backed) flags. The families opt in in builtin.jl.
_matrix_variate_family(f) = false
_check_matrix_variate_args(lhs, rhs::CanonicalExpr) = begin
    family = head(rhs)
    _matrix_variate_family(family) || return
    center_type(lhs) <: types.matrix || return
    for (i, arg) in enumerate(rhs.args)
        (stan_ndim(arg) == 0 || center_type(arg) <: types.matrix) && continue
        error(
            "`", _base_lhs_symbol(lhs), " ~ ", nameof(family), "(…)` samples a `matrix`, but ",
            "argument ", i, " of `", nameof(family), "` is a `", sigtype(arg), "`. A matrix ",
            "variate takes each argument of an elementwise family as a scalar or as a `matrix` ",
            "of the variate's own shape; there is no `vector`, `row_vector` or array argument ",
            "form. Pass a matrix: `rep_matrix(mu, n)` repeats a `vector[m]` location `mu` ",
            "across the `n` columns, and `rep_matrix(mu, m)` repeats a `row_vector[n]` one ",
            "down the `m` rows."
        )
    end
end
_check_matrix_variate_args(lhs, rhs) = nothing
_declared_observation_lhs(lhs; info) = begin
    key = _sampling_lhs_key(lhs)
    key === nothing && return false
    key in _model_observations(info) && return true
    # The simulated trajectory of an observed `@scan` array is that observation's
    # draw (forward.jl, `_observed_scan_shadow`).
    key in keys(info) && (get(type(info[key]).info, :unbound_observation, nothing) !== nothing ||
        _obs_shadow_of(info[key]) !== nothing)
end
# Forward tracing cannot yet know whether a declared missing response is a draw
# or a latent parameter. Recheck at block placement, after activity analysis.
validate_sampled_rhs(lhs, rhs::StanExpr{<:CanonicalExpr}; info) = begin
    _validate_parameter_constraint_scope(lhs)
    _check_restricted_lhs(lhs, expr(rhs))
    spec = _distribution_hof(head(expr(rhs)))
    isnothing(spec) || _validate_distribution_hof(spec, lhs, expr(rhs))
    nothing
end
_distribution_sample_shape(at, rhs::StanExpr{<:CanonicalExpr}) = begin
    call = expr(rhs)
    if _matrix_variate_family(head(call))
        # The native scalar-token RNG has no matrix overload. Its sized
        # companion does: use a plain matrix argument to supply that shape,
        # retaining the family's inferred support. Joint families do not opt in.
        for arg in call.args
            center_type(arg) === types.matrix && stan_ndim(arg) == 2 || continue
            return StanType(types.matrix, stan_size(arg), info(at))
        end
    end
    _hof_sample_shape(at, call)
end
_hof_sample_shape(at, rhs::CanonicalExpr) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return at
    # Likelihood weights do not introduce a predictive sample axis. A weighted
    # base family's RNG already exposes its shape; a nested combinator's
    # controls shape the draw exactly as they would without the weights.
    if spec.name === :weighted
        family = _family_function(rhs.args[spec.family_arg])
        isnothing(_distribution_hof(family)) && return at
        return _hof_sample_shape(at, CanonicalExpr(family, rhs.args[_hof_trailing_arg(spec):end]...))
    end
    shaped = filter(a -> stan_ndim(a) > 0, rhs.args)
    isempty(shaped) && return at
    shape = stan_size(first(shaped))
    length(shape) == 1 || return at
    ct = _probability_kind(_distribution_hof_family(spec, rhs)) === :lpmf ?
        types.int : types.vector
    StanType(ct, shape, info(at))
end
# The parts of the name of a family's density: its stem, and `:lpdf` or `:lpmf`.
_density_parts(family) = begin
    name = nameof(lpxf_expr(family))
    _is_density_name(name) || error(
        "distribution HOF: family $(nameof(family)) resolves to $name; " *
        "expected an _lpdf or _lpmf family"
    )
    _companion_parts(name)
end
_probability_kind(family) = _density_parts(family).suffix
_hof_variant(spec, rhs::CanonicalExpr) = begin
    optional = get(spec, :optional_kwargs, ())
    isempty(optional) && return spec
    present = Tuple(key for key in optional if key in keys(rhs.kwargs))
    mode = present == (:lower,) ? :lower :
        present == (:upper,) ? :upper :
        present == (:lower, :upper) ? :both : error(
            "$(spec.name): provide at least one of `lower=` or `upper=`"
        )
    getproperty(spec.variants, mode)
end
_hof_call_args(spec, rhs::CanonicalExpr) = begin
    optional = get(spec, :optional_kwargs, ())
    isempty(optional) && return rhs.args
    i = spec.family_arg
    bounds = Any[rhs.kwargs[key] for key in optional if key in keys(rhs.kwargs)]
    Tuple(vcat(collect(rhs.args[1:i]), bounds, collect(rhs.args[i+1:end])))
end
_hof_probability(spec, family, rhs) = begin
    variant = _hof_variant(spec, rhs)
    _probability_kind(family) === :lpdf ? variant.lpdf : variant.lpmf
end
_hof_pointwise(spec, family, rhs) = begin
    variant = _hof_variant(spec, rhs)
    _probability_kind(family) === :lpdf ? variant.lpdfs : variant.lpmfs
end
_hof_rng(spec, rhs) = _hof_variant(spec, rhs).rng

const CdfCapableBuiltinFamily = Union{typeof.((
    builtin.std_normal, builtin.normal, builtin.student_t, builtin.cauchy,
    builtin.beta, builtin.beta_proportion, builtin.lognormal, builtin.exponential,
    builtin.gamma, builtin.inv_gamma, builtin.weibull, builtin.uniform,
    builtin.chi_square, builtin.inv_chi_square, builtin.scaled_inv_chi_square,
    builtin.frechet, builtin.rayleigh, builtin.von_mises,
    builtin.double_exponential, builtin.logistic, builtin.gumbel,
    builtin.skew_normal, builtin.exp_mod_normal, builtin.skew_double_exponential,
    builtin.pareto, builtin.pareto_type_2,
    builtin.bernoulli, builtin.binomial, builtin.beta_binomial,
    builtin.neg_binomial, builtin.neg_binomial_2, builtin.poisson,
    builtin.discrete_range,
))...}

# Keep optional-bound mode in the call head/positional args, not only in
# `CanonicalExpr.kwargs`: later compiler passes intentionally rebuild call ASTs
# without kwargs after `autotype` has consumed declaration constraints. The
# rewrite therefore preserves the bounds twice for exactly one stage: as
# positional probability/RNG inputs, and as support constraints for autotype.
const OptionalBoundDistributionHOF = Union{
    typeof(builtin.truncated), typeof(builtin.censored)
}
# A distribution CALL in the family position — `censored(normal(mu, sigma);
# lower=lo)` — desugars to the token form `censored(normal, mu, sigma;
# lower=lo)` before the variant rewrite below. The family call's arguments are
# appended AFTER the HOF's own remaining positionals, matching each combinator's
# token-form layout (`weighted(fam, w, args...)`, `interval_censored(fam, lo, hi,
# args...)`), so data/control argument positions are unchanged by the splice and
# every downstream check (sampling validation, likelihood, RNG) sees exactly the
# token form. A family that is neither a function token nor a call keeps the
# loud `_family_function` refusal here instead of crashing in the re-trace's
# `tracetype` (snag hof-call-form-fa-b2bfce08).
_hof_call_family_splice(spec, x::CanonicalExpr) = begin
    i = spec.family_arg
    length(x.args) >= i || _distribution_hof_family(spec, x)
    fam = x.args[i]
    fam isa StanExpr2{<:types.func} && return nothing
    inner = expr(fam)
    inner isa CanonicalExpr || _distribution_hof_family(spec, x)
    fam_head = head(inner)
    fam_fn = fam_head isa StanExpr2{<:types.func} ? type(fam_head).info.value : fam_head
    fam_fn isa Function || _distribution_hof_family(spec, x)
    nested = _distribution_hof(fam_fn)
    if !isnothing(nested)
        _check_nestable(spec, nested)
        # A combinator call (`weighted(censored(normal(mu, s); lower=lo), w)`)
        # has already traced to its implementation call, whose bounds are
        # positional; its kwargs only repeat them for a parameter's `autotype`.
        # A public head still owns its bounds, for the nested token-form rewrite.
        bounds = haskey(nested, :optional_kwargs) ? inner.kwargs : (;)
        return CanonicalExpr(
            head(x),
            x.args[1:i-1]...,
            stan_expr(fam_fn),
            x.args[i+1:end]...,
            inner.args...;
            _disjoint_kwargs(spec, x.kwargs, bounds)...,
        )
    end
    isempty(inner.kwargs) || error(
        "$(spec.name): the family call `$(nameof(fam_fn))(...)` takes only " *
        "positional arguments; keyword argument(s) " *
        "`$(join(keys(inner.kwargs), ", "))` belong on `$(spec.name)` itself"
    )
    CanonicalExpr(
        head(x),
        x.args[1:i-1]...,
        stan_expr(fam_fn),
        x.args[i+1:end]...,
        inner.args...;
        x.kwargs...,
    )
end
# A family VALUE (`ValueFamily`, valuefamily.jl) in a distribution HOF call is
# read BEFORE the arguments are traced and becomes its family token, the
# `types.func` StanExpr a function family traces to. Raw or module-bound (token
# form, `censored(fam, mu, s; lower=lo)`, or the base family trailing a nested
# combinator token, `weighted(censored, w, fam, mu, s; lower=lo)`) a forwarded
# value is swapped for it; no other HOF argument is ever a family value. As the
# head of the family-slot call (`censored(fam(mu, s); lower=lo)`) the call is
# spliced to that token form here, untraced. A value family's call matches its
# density overloads strictly, so with scalar-only overloads and vector
# arguments it would refuse a sampling shape the slot never samples; a function
# family's call traces leniently and keeps the traced splice above. The inner
# arguments are traced where the call stood, so declarations keep the order the
# call form gives a function family. Snag valuefamily-as-t-c50cc47d.
_family_value_token(x) = nothing
_family_values_tokenized(args) = map(args) do a
    token = _family_value_token(a)
    isnothing(token) ? a : token
end
_forward_call_args(x::CanonicalExpr, resolved_head::StanExpr2{<:types.func}; info, called=resolved_head) = begin
    spec = _distribution_hof(_family_function(resolved_head))
    isnothing(spec) && return _forward_in_order(x; info, called)
    i = spec.family_arg
    fam = i <= length(x.args) ? x.args[i] : nothing
    called = _is_canonical_expr(fam) ? _family_value_token(_forward_head(head(fam), info)) : nothing
    # A bare family name resolves as a call head does (`_forward_family_slot`),
    # so neither a same-named value nor the parameter being sampled captures it:
    # `beta ~ restricted(beta, 2, 2; …)` (snag `parameter-named-c73ee917`).
    traced = Any[]
    trace_next!(f) = push!(traced, _trace_after!(f, (_, v, changes) -> _held_before(v, changes; info), traced; info))
    if isnothing(called)
        for (j, a) in enumerate(x.args)
            trace_next!(() -> j == i && a isa Union{Symbol,GlobalRef} ? _forward_family_slot(a, info) : forward!(a; info))
        end
        return _family_values_tokenized(Tuple(traced))
    end
    isempty(fam.kwargs) || error(
        "$(spec.name): the family call `$(nameof(type(called).info.value))(...)` takes " *
        "only positional arguments; keyword argument(s) " *
        "`$(join(keys(fam.kwargs), ", "))` belong on `$(spec.name)` itself"
    )
    foreach(a -> trace_next!(() -> forward!(a; info)), (x.args[1:i-1]..., fam.args..., x.args[i+1:end]...))
    n = length(fam.args)
    _family_values_tokenized((traced[1:i-1]..., called, traced[i+n:end]..., traced[i:i+n-1]...))
end
# The implementation call a bounded combinator lowers to: optional bounds select
# the lower/upper/two-sided variant and become positional, `interval_censored`
# renames to its implementation head, and a variant head is already lowered.
_hof_impl_call(x::CanonicalExpr{<:OptionalBoundDistributionHOF}; kwargs...) = begin
    spec = _distribution_hof(head(x))
    # An erased observation endpoint remains positional until activity analysis
    # has checked the censored site, but is not a declaration constraint.
    retained = (; (k => v for (k, v) in pairs(kwargs) if !_erased_censoring_endpoint(v))...)
    CanonicalExpr(_hof_variant(spec, x).head, _hof_call_args(spec, x)...; retained...)
end
_hof_impl_call(x::CanonicalExpr{typeof(builtin.interval_censored)}; kwargs...) =
    CanonicalExpr(builtin.interval_evidence_impl, x.args...; kwargs...)
_hof_impl_call(x::CanonicalExpr; kwargs...) = CanonicalExpr(head(x), x.args...; kwargs...)
expand_inline_or_trace(
    x::CanonicalExpr{<:Union{OptionalBoundDistributionHOF,typeof(builtin.interval_censored)}};
    info,
) = begin
    spliced = _hof_call_family_splice(_distribution_hof(head(x)), x)
    spliced !== nothing && return forward!(spliced; info)
    forward!(_hof_impl_call(x; x.kwargs...); info)
end
# `restricted(family, args...; lower, upper)` lowers to the bounded base-family
# call `family(args...; lower, upper)` the kwarg spelling builds, marked so
# that the fitted density keeps the plain kernel where the kwarg spelling
# truncates (`_normalised_truncation`). Everything else is that call's:
# `autotype` puts the bounds on the declaration, and a re-draw in generated
# quantities is the truncated draw (`_user_bounded_redraw`), the law of the
# restricted variable given its arguments. The key is not a writable keyword,
# so the marker cannot be spelled on a base family directly. A value family
# (`ValueFamily`, valuefamily.jl) lowers the same way: its call takes the bounds
# as a function family's does, and they meet its `support=` as they meet a
# builtin's implied support (snag `restricted-over-6703b50a`).
const _RESTRICTED_KEY = Symbol("#restricted")
_is_restricted(rhs::StanExpr) = _is_restricted(expr(rhs))
_is_restricted(rhs::CanonicalExpr) = haskey(rhs.kwargs, _RESTRICTED_KEY)
_is_restricted(rhs) = false
expand_inline_or_trace(x::CanonicalExpr{typeof(builtin.restricted)}; info) = begin
    spec = _distribution_hof(head(x))
    spliced = _hof_call_family_splice(spec, x)
    spliced !== nothing && return forward!(spliced; info)
    family = _family_function(x.args[spec.family_arg])
    nested = _distribution_hof(family)
    isnothing(nested) || _check_nestable(spec, nested)
    any(in(keys(x.kwargs)), BOUND_KEYS) || error(
        "restricted: provide at least one of `lower=` or `upper=`",
    )
    forward!(CanonicalExpr(family, x.args[spec.family_arg+1:end]...;
        x.kwargs..., _RESTRICTED_KEY => true); info)
end
# A restricted law is a prior. On an observation the plain kernel is the bare
# family, so the bounds would change nothing but a support check; a truncated
# likelihood is `truncated(...)`.
_check_restricted_lhs(lhs, rhs; unbound=false) = begin
    _is_restricted(rhs) || return nothing
    (qual(lhs) == :data || unbound) || return nothing
    error(
        "restricted: `", _base_lhs_symbol(lhs), "` is an observation, and `restricted` ",
        "is a prior: it bounds a parameter's declaration and keeps the family's plain ",
        "kernel. On an observation the plain kernel is the bare family ",
        "(`y ~ normal(mu, s)`); a truncated likelihood is `truncated(normal, mu, s; ",
        "lower=lo)`.",
    )
end
# `y ~ interval_censored(normal(mu, s); upper = hi)` is BRM's spelling (decision
# 0jz7uw4): the observation is the interval's lower endpoint, unless `lower = lo`
# names another. The `~` statement is rewritten as it is built, before anything
# is traced, to the positional `y ~ interval_censored(normal(mu, s), y, hi)`, so
# every later pass (ragged and plate twins, the descriptor) sees only that form.
# The same call in `weighted`'s family slot is rewritten too. Every other keyword
# use of `interval_censored` is left for `_check_call_keywords` to refuse.
const _IntervalCensoredHead = Union{Val{:interval_censored},typeof(builtin.interval_censored)}
const _CensoredHead = Union{Val{:censored},typeof(builtin.censored)}
const _WeightedHead = Union{Val{:weighted},typeof(builtin.weighted)}
canonical(x::SamplingExpr{<:Any,<:CanonicalExpr{<:Union{_IntervalCensoredHead,_CensoredHead,_WeightedHead}}}) = begin
    lhs, rhs = x.args
    rewritten = _observation_endpoint_rhs(lhs, rhs)
    rewritten === rhs ? x : CanonicalExpr(:(~), lhs, rewritten)
end
_observation_endpoint_rhs(lhs, rhs) = rhs
_observation_endpoint_rhs(lhs, rhs::CanonicalExpr{<:_WeightedHead}) = begin
    isempty(rhs.args) && return rhs
    # Token-form weighted(censored, w, family, args...; lower=y).
    if rhs.args[1] === :censored || rhs.args[1] === builtin.censored
        return _self_censoring_endpoints(lhs, rhs)
    end
    family = _observation_endpoint_rhs(lhs, rhs.args[1])
    family === rhs.args[1] && return rhs
    CanonicalExpr(head(rhs), family, rhs.args[2:end]...; rhs.kwargs...)
end
_observation_endpoint_rhs(lhs, rhs::CanonicalExpr{<:_IntervalCensoredHead}) = begin
    kw = rhs.kwargs
    given(k) = haskey(kw, k) && !_is_compile_time_nothing(kw[k])
    given(:upper) && length(rhs.args) == 1 && rhs.args[1] isa CanonicalExpr || return rhs
    observed = _observed_endpoint(lhs)
    lower = given(:lower) ? kw[:lower] :
        observed === nothing ? (return rhs) : CanonicalExpr(_observed_lower_endpoint, observed)
    rest = (; (k => v for (k, v) in pairs(kw) if !(k in BOUND_KEYS))...)
    CanonicalExpr(head(rhs), rhs.args[1], lower, kw[:upper]; rest...)
end
_observation_endpoint_rhs(lhs, rhs::CanonicalExpr{<:_CensoredHead}) =
    _self_censoring_endpoints(lhs, rhs)
_self_censoring_endpoints(lhs, rhs) = begin
    observed = _observed_endpoint(lhs)
    observed === nothing && return rhs
    matches(k, v) = k in BOUND_KEYS && isequal(v, observed)
    any(matches(k, v) for (k, v) in pairs(rhs.kwargs)) || return rhs
    kw = (; (k => (matches(k, v) ? CanonicalExpr(_observed_censoring_endpoint, observed) : v)
             for (k, v) in pairs(rhs.kwargs))...)
    CanonicalExpr(head(rhs), rhs.args...; kw...)
end
_observed_endpoint(lhs::Symbol) = lhs
_observed_endpoint(lhs::CanonicalExprV{:getindex}) = lhs
_observed_endpoint(lhs::DeclExpr) = _observed_endpoint(lhs.args[1])
_observed_endpoint(lhs) = nothing
# The defaulted lower endpoint: the observation itself, forwarded exactly as the
# positional spelling would forward it. For a declared missing observation,
# leave an erased function token: its predictive RNG does not use endpoints.
# Activity analysis still rejects an interval used as an actual latent prior.
function _observed_lower_endpoint end
_omitted_observation_lhs(lhs; info) = begin
    key = _sampling_lhs_key(lhs)
    _declared_observation_lhs(lhs; info) &&
        (key ∉ keys(info) || qual(info[key]) !== :data)
end
forward!(x::CanonicalExpr{typeof(_observed_lower_endpoint)}; info) = begin
    lhs = only(x.args)
    key = _sampling_lhs_key(lhs)
    if _omitted_observation_lhs(lhs; info)
        return stan_expr(_observed_lower_endpoint)
    end
    key === nothing || key in keys(info) || error(
        "`", key, " ~ interval_censored(…; upper = …)` takes the interval's lower ",
        "endpoint from the observed `", key, "`, which has no data. Bind `", key,
        "`, or give the lower endpoint as `lower = …`."
    )
    forward!(lhs; info)
end
# A self-bound endpoint is data belonging to the observation event. Defer its
# read until binding is known, without erasing the censored-family marker that
# prevents a missing response used by fitted descendants becoming a prior.
function _observed_censoring_endpoint end
forward!(x::CanonicalExpr{typeof(_observed_censoring_endpoint)}; info) = begin
    lhs = only(x.args)
    _omitted_observation_lhs(lhs; info) && return stan_expr(_observed_censoring_endpoint)
    forward!(lhs; info)
end
_erased_censoring_endpoint(x) = false
_erased_censoring_endpoint(x::StanExpr2{<:types.func}) =
    _family_function(x) === _observed_censoring_endpoint
# Token form of a nested combinator — `weighted(censored, w, normal, mu, sigma;
# lower=lo)` — lowers its family to the implementation call, exactly as the
# combinator alone would: `weighted(lower_clamping, w, normal, lo, mu, sigma)`.
# The forwarded bounds belong to that combinator, so a base family refuses them
# rather than silently dropping them.
_nested_hof_call(spec, x::CanonicalExpr) = begin
    i = spec.family_arg
    family = _family_function(x.args[i])
    forwarded = get(spec, :forwarded_kwargs, ())
    bounds = (; (k => v for (k, v) in pairs(x.kwargs) if k in forwarded)...)
    rest = (; (k => v for (k, v) in pairs(x.kwargs) if !(k in forwarded))...)
    nested = _distribution_hof(family)
    if isnothing(nested)
        isempty(bounds) || error(
            "$(spec.name): `", join(keys(bounds), "=`, `"), "=` bounds a combinator ",
            "in the family slot — `$(spec.name)(censored($(nameof(family))(…); lower=lo), w)` ",
            "or `$(spec.name)(censored, w, $(nameof(family)), …; lower=lo)`; ",
            "`$(nameof(family))` alone is a base family",
        )
        return nothing
    end
    haskey(nested, :optional_kwargs) || isempty(bounds) || error(
        "$(spec.name): `", join(keys(bounds), "=`, `"), "=` on `$(spec.name)` has no ",
        "`truncated`/`censored` token to bound — a combinator call carries its own ",
        "bounds, and `interval_censored` takes them positionally or on its family ",
        "call, `$(spec.name)(interval_censored(normal(mu, s); upper = hi), w)`",
    )
    j = _hof_trailing_arg(spec)
    inner = CanonicalExpr(family, x.args[j:end]...; bounds...)
    impl = _hof_impl_call(something(_hof_call_family_splice(nested, inner), inner))
    head(impl) === family && return nothing
    CanonicalExpr(
        head(x),
        x.args[1:i-1]...,
        stan_expr(head(impl)),
        x.args[i+1:j-1]...,
        impl.args...;
        rest...,
    )
end
# Companion selection (`lpxf_expr`/`likelihood_expr`/`rng_expr`) bypasses this
# expansion, so a call built directly — a ragged group's twin — lowers its
# nested combinator token here.
_normalized_hof_call(rhs::CanonicalExpr) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return rhs
    something(_nested_hof_call(spec, rhs), rhs)
end
expand_inline_or_trace(
    x::CanonicalExpr{typeof(builtin.weighted)};
    info,
) = begin
    spec = _distribution_hof(head(x))
    spliced = _hof_call_family_splice(spec, x)
    spliced !== nothing && return forward!(spliced; info)
    nested = _nested_hof_call(spec, x)
    nested !== nothing && return forward!(nested; info)
    invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
end
# Where a custom `@lpxf` family's `<base><suffix>` companion would be bound.
_family_companion_binding(family, suffix::Symbol) =
    (parentmodule(lpxf_expr(family)), Symbol(_density_parts(family).stem, suffix))
_family_probability_companion(family, suffix::Symbol) = begin
    if parentmodule(family) === builtin && !(family isa CdfCapableBuiltinFamily)
        error(
            "distribution HOF: built-in family $(nameof(family)) has no Stan " *
            "`$(nameof(family))$(suffix)` companion; choose a CDF-capable family"
        )
    end
    mod, companion_name = _family_companion_binding(family, suffix)
    isdefined(mod, companion_name) || error(
        "distribution HOF: family $(nameof(family)) requires companion " *
        "`$companion_name`, but it is not defined in $mod"
    )
    getfield(mod, companion_name)
end
_has_logccdf(family) = parentmodule(family) === builtin ?
    family isa CdfCapableBuiltinFamily : isdefined(_family_companion_binding(family, :_lccdf)...)
logcdf_expr(family) = _family_probability_companion(family, :_lcdf)
logccdf_expr(family) = _family_probability_companion(family, :_lccdf)
# `normal` overrides its Stan-native companions with the erfc reformulation
# (builtin.jl): Stan Math's `normal_lcdf`/`normal_lccdf` reverse-mode AD rules
# are inaccurate (~1e-6) and `normal_lccdf` diverges past ~9σ, so every
# `censored`/`truncated`/`interval_censored(normal, …)` tail mass would inherit
# a wrong gradient. The erfc form `log(0.5·erfc(∓z/√2))` autodiffs exactly and
# is value-identical; past 35σ an asymptotic branch replaces it before `erfc`
# underflows. See snags censored-normal-410c4e35 and fit-a-left-censo-942540f9.
logcdf_expr(::typeof(builtin.normal)) = builtin.normal_lcdf_stable
logccdf_expr(::typeof(builtin.normal)) = builtin.normal_lccdf_stable
# `student_t` likewise: Stan Math's `student_t_lcdf`/`student_t_lccdf` have a
# NaN gradient where the bound equals the location (a 0·∞/0 Jacobian at t = 0)
# and lose the tail mass to `1 - x` cancellation; the builtin.jl pair is
# analytic at t = 0 and forms neither difference. snag native-student-t-b7023f91.
logcdf_expr(::typeof(builtin.student_t)) = builtin.student_t_lcdf_stable
logccdf_expr(::typeof(builtin.student_t)) = builtin.student_t_lccdf_stable
# `lognormal` likewise: Stan Math's `lognormal_lcdf`/`lognormal_lccdf` take
# log(erfc(·)) of the log-scale z-score and return -Inf (gradient NaN) past
# ~38σ; the builtin.jl pair is the stable normal pair at log y.
# snag bounded-lognorma-c225e536.
logcdf_expr(::typeof(builtin.lognormal)) = builtin.lognormal_lcdf_stable
logccdf_expr(::typeof(builtin.lognormal)) = builtin.lognormal_lccdf_stable
# `skew_normal` and `exp_mod_normal` likewise. Stan Math's `skew_normal_lcdf`
# forms Φ(z) - 2T(z, α), which cancels to noise in the lower tail of a
# right-skewed law (and its lccdf mirror); `exp_mod_normal_lcdf` rounds
# 1 + erf((z - λσ)/√2) to 0 once z - λσ < -8.3, so the CDF collapses to Φ(z)
# (13 % off in the log at λσ = 10), and is NaN past λσ ≈ 37.7. The builtin.jl
# pairs are accurate relative to their own size everywhere.
# snag odl-native-and-s-929bc7d0.
logcdf_expr(::typeof(builtin.skew_normal)) = builtin.skew_normal_lcdf_stable
logccdf_expr(::typeof(builtin.skew_normal)) = builtin.skew_normal_lccdf_stable
logcdf_expr(::typeof(builtin.exp_mod_normal)) = builtin.exp_mod_normal_lcdf_stable
logccdf_expr(::typeof(builtin.exp_mod_normal)) = builtin.exp_mod_normal_lccdf_stable
# Stan's CDFs and CCDFs of these families lose a small tail, and those of the
# incomplete-beta ones have NaN or wrong gradients in the shapes; the builtin.jl
# versions evaluate each tail itself. snag truncated-rng-re-bd555cae.
for family in (:neg_binomial_2, :neg_binomial, :binomial, :beta, :beta_proportion,
               :cauchy, :logistic, :gumbel, :frechet)
    @eval logcdf_expr(::typeof(builtin.$family)) = builtin.$(Symbol(family, :_lcdf_precise))
    @eval logccdf_expr(::typeof(builtin.$family)) = builtin.$(Symbol(family, :_lccdf_precise))
end

# `interval_logmass(family, lo, hi, args...)` is the log mass of (lo, hi], the
# `interval_censored` likelihood. A family with its own interval builtin (which
# also stays exact for an interval narrower than the CDFs can resolve) uses
# it; every other family takes `interval_logmass_cdf`, the CDF difference on
# the side of the median holding less mass.
interval_logmass_expr(family) = builtin.interval_logmass_cdf
interval_logmass_expr(::typeof(builtin.skew_normal)) = builtin.skew_normal_interval_lprob
interval_logmass_expr(::typeof(builtin.exp_mod_normal)) = builtin.exp_mod_normal_interval_lprob
expand_inline_or_trace(
    x::CanonicalExpr{typeof(builtin.interval_logmass),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = begin
    family = _family_function(x.args[1])
    target = interval_logmass_expr(family)
    forward!(target === builtin.interval_logmass_cdf ?
        CanonicalExpr(target, x.args...) : CanonicalExpr(target, x.args[2:end]...); info)
end

# The truncated draws' inversion (`*_conditioning_inverse_rng`, builtin.jl) reads
# a family's upper tail through `conditioning_logccdf`, and so does a two-sided
# truncated density: the family's log CCDF (`logccdf_expr`). A custom family needs
# only `_lcdf` for a two-sided `truncated`, and without `_lccdf` gets `log1m_exp` of
# its log CDF, as precise as the CDF scale allows. snag truncated-rng-re-bd555cae.
expand_inline_or_trace(
    x::CanonicalExpr{typeof(builtin.conditioning_logccdf),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = begin
    family = _family_function(x.args[1])
    rest = x.args[2:end]
    _has_logccdf(family) && return forward!(CanonicalExpr(logccdf_expr(family), rest...); info)
    forward!(CanonicalExpr(builtin.log1m_exp,
        forward!(CanonicalExpr(logcdf_expr(family), rest...); info)); info)
end
# `tails` of a two-sided truncated density (`conditioning_log_mass_scaled`): a
# built-in family has an accurate CCDF and one mode, except the periodic
# `von_mises`. A custom family promises neither.
_conditioning_tails(family) = _builtin_family(family) && family !== builtin.von_mises
expand_inline_or_trace(
    x::CanonicalExpr{typeof(builtin.conditioning_log_mass),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = forward!(CanonicalExpr(builtin.conditioning_log_mass_scaled, x.args[1],
    Int(_conditioning_tails(_family_function(x.args[1]))), x.args[2:end]...); info)
# Where a truncated density has no upper tail left: the end of the family's
# support. A binomial's is its number of trials, past which Stan's density throws.
# Stan's `von_mises` CDF starts at -pi, not at the start of the support.
_range_end(x::CanonicalExpr) = get(autokwargs(x), :upper, CanonicalExpr(builtin.positive_infinity))
_range_end(x::CanonicalExpr{<:Union{typeof.((builtin.binomial, builtin.binomial_logit, builtin.beta_binomial))...}}) = x.args[1]
_range_end(::CanonicalExpr{typeof(builtin.von_mises)}) = CanonicalExpr(builtin.positive_infinity)
expand_inline_or_trace(
    x::CanonicalExpr{typeof(builtin.conditioning_range_end),<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = forward!(_range_end(CanonicalExpr(_family_function(x.args[1]), x.args[2:end]...)); info)
# A family's implied support (its `autokwargs`), where a one-sided real inversion
# stops widening its bracket: past it Stan's CDFs of bounded families throw.
# Unbounded sides are infinite.
_support_side(::typeof(builtin.conditioning_support_lower)) = (:lower, builtin.negative_infinity)
_support_side(::typeof(builtin.conditioning_support_upper)) = (:upper, builtin.positive_infinity)
expand_inline_or_trace(
    x::CanonicalExpr{<:Union{
        typeof(builtin.conditioning_support_lower),typeof(builtin.conditioning_support_upper),
    },<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = begin
    key, unbounded = _support_side(head(x))
    support = autokwargs(CanonicalExpr(_family_function(x.args[1]), x.args[2:end]...))
    forward!(haskey(support, key) ? support[key] : CanonicalExpr(unbounded); info)
end

# `validate=false` only for a copy of an observation whose `~` was validated
# already: the embedded-Laplace likelihood function (laplace.jl) reads the data
# through a function argument, which is not data-qualified there.
lpxf_expr(lhs, rhs::StanExpr; validate=true) = lpxf_expr(lhs, expr(rhs); validate)
lpxf_expr(lhs, rhs::CanonicalExpr; validate=true) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return stan_call(lpxf_expr(head(rhs)), lhs, rhs.args...)
    validate && _validate_distribution_hof(spec, lhs, rhs)
    family = _distribution_hof_family(spec, rhs)
    stan_call(_hof_probability(spec, family, rhs), lhs, _hof_call_args(spec, rhs)...)
end
for lpxf_rhs in (
    :dummy_lpdf,
    :truncated_normal_lpdf,
    :truncated_student_t_lpdf,
    :flat_lpdf, :std_normal_lpdf, :normal_lpdf, :student_t_lpdf, :cauchy_lpdf,
    :beta_lpdf, :beta_proportion_lpdf, :lognormal_lpdf, :exponential_lpdf, :gamma_lpdf,
    :inv_gamma_lpdf, :weibull_lpdf, :uniform_lpdf,
    :chi_square_lpdf, :inv_chi_square_lpdf, :scaled_inv_chi_square_lpdf,
    :frechet_lpdf, :rayleigh_lpdf, :loglogistic_lpdf, :von_mises_lpdf,
    :double_exponential_lpdf, :logistic_lpdf, :gumbel_lpdf,
    :skew_normal_lpdf, :exp_mod_normal_lpdf, :skew_double_exponential_lpdf,
    :pareto_lpdf, :pareto_type_2_lpdf, :wiener_lpdf,
    :dirichlet_lpdf, :dirichlet_rows_lpdf, :dirichlet_columns_lpdf, :multi_normal_lpdf, :multi_normal_prec_lpdf, :multi_normal_cholesky_lpdf,
    :multi_gp_lpdf, :multi_gp_cholesky_lpdf,
    :multi_student_t_lpdf, :multi_student_t_cholesky_lpdf,
    :gaussian_dlm_obs_lpdf,
    :lkj_corr_lpdf, :lkj_corr_cholesky_lpdf,
    :wishart_lpdf, :inv_wishart_lpdf, :inv_wishart_cholesky_lpdf, :wishart_cholesky_lpdf,
    :normal_id_glm_lpdf,
    :bernoulli_lpmf, :bernoulli_logit_lpmf, :bernoulli_logit_glm_lpmf,
    :binomial_lpmf, :binomial_logit_lpmf, :beta_binomial_lpmf,
    :neg_binomial_lpmf, :neg_binomial_2_lpmf, :neg_binomial_2_log_lpmf,
    :neg_binomial_2_log_glm_lpmf,
    :poisson_lpmf, :poisson_log_lpmf, :poisson_log_glm_lpmf,
    :discrete_range_lpmf, :hypergeometric_lpmf, :multinomial_lpmf,
    :dirichlet_multinomial_lpmf,
    :categorical_lpmf, :categorical_logit_lpmf,
    :ordered_logistic_lpmf,
)
    base_rhs = _companion_parts(lpxf_rhs).stem
    rng_rhs = Symbol(base_rhs, "_rng")
    lpxfs_rhs = Symbol(lpxf_rhs, "s")

    @eval lpxf_expr(::typeof(builtin.$base_rhs)) = builtin.$lpxf_rhs
    @eval rng_expr(::typeof(builtin.$base_rhs)) = builtin.$rng_rhs
    @eval likelihood_expr(::typeof(builtin.$base_rhs)) = builtin.$lpxfs_rhs
    @eval _sampling_family(::typeof(builtin.$base_rhs)) = true
end

# Dual-kind closure families: one bare `~` name serving BOTH real and integer
# observations. Stan resolves a bare `y ~ foo(…)` to the `_lpdf`/`_lpmf`
# specialization by the variate type itself (stanc: "`~` should refer to a
# distribution without its suffix"), so the model emission needs no variant
# selection — but the DEFINITIONS must match: a closure-specialised `_lpdf`
# wrapper with an int first arg is illegal Stan, so for int lhs the fetch must
# pull the `_lpmf` specialization INSTEAD of the `_lpdf` one. `_dual_lpmf_call`
# builds that call; `fetch_functions!(::SamplingExpr)` consults it. The GQ
# likelihood twin (`_lpdfs`, a plain function) and the rng draw (token
# dispatch to the `int[T]` overload) need no selection. Families opt in by
# defining the trait; everything else falls through to `nothing` (zero
# behaviour change outside opt-in families).
_dual_lpmf_variant(family) = nothing
_dual_lpmf_variant(::typeof(builtin.hmm_forward)) = builtin.hmm_forward_lpmf
_dual_lpmf_call(lhs, rhs::StanExpr) = _dual_lpmf_call(lhs, expr(rhs))
_dual_lpmf_call(lhs, rhs::CanonicalExpr) = begin
    variant = _dual_lpmf_variant(head(rhs))
    isnothing(variant) && return nothing
    center_type(lhs) <: types.int || return nothing
    stan_call(variant, lhs, rhs.args...)
end
_dual_lpmf_call(lhs, rhs) = nothing

lpxf_expr(x) = error("$x is missing `lpxf_expr`")
likelihood_expr(lhs, rhs::StanExpr) = likelihood_expr(lhs, expr(rhs))
likelihood_expr(lhs, rhs::CanonicalExpr) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return stan_call(likelihood_expr(head(rhs)), lhs, rhs.args...)
    _validate_distribution_hof(spec, lhs, rhs)
    family = _distribution_hof_family(spec, rhs)
    stan_call(_hof_pointwise(spec, family, rhs), lhs, _hof_call_args(spec, rhs)...)
end
likelihood_expr(rhs) = error("$rhs is missing `likelihood_expr`")
# gq `~` synthesis: `rng_expr(token, rhs)` builds either `rng_fn(args...)` (for
# scalar tokens — prefers Stan's native rng signatures) or `rng_fn(token, args...)`
# (for sized tokens — dispatched into per-shape `*_rng` @deffun overloads).
# The token is a `tokenof{T}` StanExpr carrying the wanted output shape.
rng_expr(token, rhs::StanExpr) = rng_expr(token, expr(rhs))
# `std_normal` is Stan's one ZERO-argument family, and every distribution HOF's
# rng body reaches its base draw as `predictive(family, args...)` — which with no
# trailing args is the SELECTOR's token-returning form, not a call (the
# `DistributionFamilySelector` contract below). So `lower_conditioning_rng(std_normal, lo)`
# traced its draw as a `func`, and re-drawing a truncated `std_normal` prior died
# in `fetch_functions!`/`sig_expr` with "NamedTuple has no field value". For the
# RNG call only, spell the family as `normal(0, 1)` — the same law; the density
# and pointwise companions keep emitting the `std_normal` forms they always did.
# Family args are the TRAILING positional args of every HOF rng
# (`<variant>_rng(family, bounds…, args...)`), so appending is layout-safe.
_hof_rng_args(spec, rhs::CanonicalExpr) = begin
    args = _hof_call_args(spec, rhs)
    i = _hof_base_family_index(spec, args)
    _family_function(args[i]) === builtin.std_normal || return args
    (args[1:i-1]..., stan_expr(builtin.normal), args[i+1:end]..., stan_expr(0.0), stan_expr(1.0))
end
# Only the predictive law loses omitted self endpoints. Independent endpoints
# still clamp, and activity analysis has already checked the original family.
_predictive_rhs(rhs) = rhs
_predictive_rhs(rhs::CanonicalExpr{<:Union{typeof(builtin.lower_clamping),typeof(builtin.upper_clamping)}}) = begin
    family, bound, args... = rhs.args
    _erased_censoring_endpoint(bound) || return rhs
    CanonicalExpr(_family_function(family), args...)
end
_predictive_rhs(rhs::CanonicalExpr{typeof(builtin.clamping)}) = begin
    family, lower, upper, args... = rhs.args
    lo, hi = _erased_censoring_endpoint(lower), _erased_censoring_endpoint(upper)
    lo && hi && return CanonicalExpr(_family_function(family), args...)
    lo && return CanonicalExpr(builtin.upper_clamping, family, upper, args...)
    hi && return CanonicalExpr(builtin.lower_clamping, family, lower, args...)
    rhs
end
_predictive_rhs(rhs::CanonicalExpr{typeof(builtin.weighted)}) = begin
    family, weight, args... = rhs.args
    inner = CanonicalExpr(_family_function(family), args...)
    rewritten = _predictive_rhs(inner)
    rewritten === inner && return rhs
    CanonicalExpr(builtin.weighted, stan_expr(head(rewritten)), weight, rewritten.args...)
end
# Probe only signature availability; errors in a matching body still propagate.
# ValueUDF specializes this hook to distinguish an absent overload from its
# deliberately loud no-overload diagnostic.
_rng_candidate(call::CanonicalExpr, context) = _stan_expr(call, context)
_resolved_rng(draw) = draw !== nothing && center_type(draw) !== types.anything
_scalar_rng_fallback(token, call::CanonicalExpr, plain, context) = begin
    _resolved_rng(plain) && return plain
    sized = _rng_candidate(CanonicalExpr(head(call), token, call.args...), context)
    _resolved_rng(sized) && return sized
    # Preserve the original diagnostic when neither signature matches.
    plain === nothing ? _stan_expr(call, context) : plain
end
_scalar_rng_expr(token, call::CanonicalExpr, context=nothing) =
    _scalar_rng_fallback(token, call, _rng_candidate(call, context), context)

# Scalar token path: keep an existing tokenless RNG preferred, then try the
# explicit scalar token. Container tokens keep their existing mandatory slot.
rng_expr(token::StanExpr2{<:types.tokenof,0}, rhs::CanonicalExpr) = begin
    predictive = _predictive_rhs(rhs)
    predictive === rhs || return rng_expr(token, predictive)
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return _scalar_rng_expr(token, CanonicalExpr(rng_expr(head(rhs)), rhs.args...))
    _distribution_hof_family(spec, rhs)
    stan_call(_hof_rng(spec, rhs), _hof_rng_args(spec, rhs)...)
end
# Sized token path: prepend token so per-shape @deffun overloads dispatch.
rng_expr(token::StanExpr2{<:types.tokenof}, rhs::CanonicalExpr) = begin
    predictive = _predictive_rhs(rhs)
    predictive === rhs || return rng_expr(token, predictive)
    spec = _distribution_hof(head(rhs))
    isnothing(spec) && return stan_call(rng_expr(head(rhs)), token, rhs.args...)
    _distribution_hof_family(spec, rhs)
    stan_call(_hof_rng(spec, rhs), token, _hof_rng_args(spec, rhs)...)
end
# A `row_vector` draw, the twin of a matrix-row observation `y[i, :] ~ …`, is the
# transpose of the family's `vector` draw. The sized companions draw vectors, and
# no family defines a `row_vector` one, so the twin called an undeclared
# `lognormal_row_vector_rng` (todo 0uc7rmf).
rng_expr(token::StanExpr2{<:types.tokenof{types.row_vector}}, rhs::CanonicalExpr) = begin
    stan_call(adjoint, rng_expr(_type_token(types.vector, stan_size(token)), rhs))
end
rng_expr(x) = begin
    spec = _distribution_hof(x)
    isnothing(spec) && error("$x is missing `rng_expr`")
    spec.rng
end
# A sampled symbol's own USER bound — `sigma ~ normal(0, 1; lower=0)`, the
# half-normal — is a truncation of the family (`stanblocks-use` §8). Bounds the
# family already implies (`exponential` ⇒ `lower=0`) are its support, not a
# truncation: a bound that merely restates one is skipped, a different one
# (`exponential(1; lower=0.5)`) truncates. `offset=`/`multiplier=` are
# reparameterisations, never truncations.
_bound_value(x::StanExpr) = _bound_value(expr(x))
_bound_value(x) = x
# A traced vector literal wraps each entry in a StanExpr. A family's
# `autokwargs` can supply the same entries as plain numbers. Compare only
# literals, never the current values of data that can be rebound.
_bound_vector_entries(x) = nothing
_bound_vector_entries(x::VectExpr) = x.args
_bound_vector_entries(x::CanonicalExpr{typeof(builtin.to_vector)}) =
    length(x.args) == 1 ? _bound_vector_entries(_bound_value(only(x.args))) : nothing
_restates_implied_bound(user, implied) = begin
    implied === nothing && return false
    a = _bound_value(_constraint_value(user))
    b = _bound_value(_constraint_value(implied))
    isequal(a, b) && return true
    xs, ys = _bound_vector_entries(a), _bound_vector_entries(b)
    (xs === nothing || ys === nothing || length(xs) != length(ys)) && return false
    all(eachindex(xs)) do i
        x = _bound_number(xs[i])
        x !== nothing && isequal(x, _bound_number(ys[i]))
    end
end
_truncation_bounds(rhs::CanonicalExpr) = begin
    isnothing(_distribution_hof(head(rhs))) || return (;)   # a HOF owns its own bounds
    # `flat(; lower=a)` declares the support of an improper uniform: it has no
    # mass to normalise, so its bounds never truncate it. Truncating it asked
    # for a `flat_lccdf` whenever a bound was a parameter.
    head(rhs) === builtin.flat && return (;)
    implied = autokwargs(rhs)
    (; [
        key => rhs.kwargs[key]
        for key in BOUND_KEYS
        if key in keys(rhs.kwargs) && !_restates_implied_bound(rhs.kwargs[key], get(implied, key, nothing))
    ]...)
end
# The implementation call an authored `truncated(family, args...; bounds...)`
# lowers to (`expand_inline_or_trace`), built from a base-family call. Its
# family slot is the family's token: a function family's `stan_expr`, a value
# family's `_family_value_token` (valuefamily.jl), as the HOF's own family-slot
# reader builds them (`_forward_call_args`).
_family_slot_token(family) = begin
    token = _family_value_token(family)
    isnothing(token) ? stan_expr(family) : token
end
_truncated_impl_call(rhs::CanonicalExpr, bounds; kwargs...) = begin
    spec = _distribution_hof(builtin.truncated)
    call = CanonicalExpr(builtin.truncated, _family_slot_token(head(rhs)), rhs.args...; bounds...)
    CanonicalExpr(_hof_variant(spec, call).head, _hof_call_args(spec, call)...; kwargs...)
end
# When that symbol is RE-DRAWN in generated quantities — prior-only lowering with
# no likelihood, or a cv-flipped re-draw — the draw must come from the truncated
# prior: `normal_rng(0, 1)` for a `<lower=0>` half-normal is a negative scale half
# the time, silently (snag prior-predictive-7e463983). Route such a re-draw
# through the `truncated` HOF's rejection sampler, exactly as an authored
# `sigma ~ truncated(normal, 0, 1; lower=0)` would draw. A bounded observation
# samples from the `truncated` call itself (`_normalised_truncation`), so its
# `<obs>_gen` twin draws from it through `rng_expr`.
_user_bounded_redraw(rhs::CanonicalExpr) = begin
    bounds = _truncation_bounds(rhs)
    isempty(bounds) && return rhs
    rng_expr(head(rhs))   # a family with no rng at all fails here, with its own message
    _truncated_impl_call(rhs, bounds)
end
redraw_rng_expr(token, rhs::StanExpr) = redraw_rng_expr(token, expr(rhs))
redraw_rng_expr(token, rhs::CanonicalExpr) = rng_expr(token, _user_bounded_redraw(rhs))
# The FITTED density carries the truncation too. The model block spells the bound
# as the parameter's `<lower=0>` declaration plus its `~` statement, and a bare
# `sigma ~ normal(0, s)` is the truncated density only because the normaliser it
# drops, `-log(1 - F(0 | 0, s))`, is a constant. With a parameter location —
# `x ~ normal(mu, 1; lower=0)` — it is not: the bare family silently gave `mu`
# the prior `N(mu | 0, 1)·Φ(mu)` while the re-draw above drew from the truncated
# law (todo 1l1odrx). Such a statement samples from the call an authored
# `truncated(normal, mu, 1; lower=0)` lowers to; a provably constant normaliser
# keeps the lean native statement. `support` adds the bound a declaration implies
# without a kwarg (`positive_ordered`, `_center_support`).
#
# An `observed` LHS is truncated whatever its normaliser: data carry no declared
# bound, so only the `truncated` call checks the support, normalises the
# pointwise `<obs>_likelihood` and draws `<obs>_gen` from the truncated law. A
# bare call silently ignored the bound in all three.
_normalised_truncation(rhs::StanExpr; support=(;), observed=false) = begin
    c = expr(rhs)
    c isa CanonicalExpr || return rhs
    # `restricted(...)` keeps the plain kernel; `_check_restricted_lhs` refuses
    # it on an observation before it gets here.
    _is_restricted(c) && return observed ? error(
        "restricted: an observation keeps no restricted law (`_check_restricted_lhs`)",
    ) : rhs
    bounds = _truncation_bounds(remake(c, c.args...; support..., c.kwargs...))
    isempty(bounds) && return rhs
    !observed && _constant_truncation_normaliser(c, bounds) && return rhs
    StanExpr(_truncated_impl_call(c, bounds; c.kwargs...), type(rhs))
end
_normalised_truncation(rhs; support=(;), observed=false) = rhs
# The normaliser is constant when it reads no parameter: every family argument and
# bound is data. A family symmetric about its location and cut once, at that
# location, keeps half its mass whatever its other arguments: `normal(0, s;
# lower=0)` is the half-normal for every `s`, normaliser `log 2`.
_constant_truncation_normaliser(rhs::CanonicalExpr, bounds) =
    all(a -> qual(a) == :data, (rhs.args..., values(bounds)...)) ||
    _cut_at_symmetry_centre(head(rhs), rhs.args, bounds)
_symmetry_centre(family) = nothing
_symmetry_centre(::Union{typeof.((
    builtin.normal, builtin.cauchy, builtin.logistic, builtin.double_exponential,
))...}) = 1
_symmetry_centre(::typeof(builtin.student_t)) = 2
_cut_at_symmetry_centre(family, args, bounds) = begin
    i = _symmetry_centre(family)
    (i === nothing || length(bounds) != 1 || length(args) < i) && return false
    _same_bound(only(values(bounds)), args[i])
end

# Base-family companion selectors are compile-time calls. With no trailing
# arguments they return the selected function token; with trailing arguments
# they immediately trace a call to that function. In either form the selector
# itself is absent from emitted Stan.
const DistributionFamilySelector = Union{
    typeof(builtin.density), typeof(builtin.pointwise), typeof(builtin.predictive),
    typeof(builtin.logcdf), typeof(builtin.logccdf)
}
_family_selector_target(::typeof(builtin.density), family) = lpxf_expr(family)
_family_selector_target(::typeof(builtin.pointwise), family) = likelihood_expr(family)
_family_selector_target(::typeof(builtin.predictive), family) = rng_expr(family)
_family_selector_target(::typeof(builtin.logcdf), family) = logcdf_expr(family)
_family_selector_target(::typeof(builtin.logccdf), family) = logccdf_expr(family)
_family_selector_target(selector, family, rest) = _family_selector_target(selector, family)
_family_selector_call(selector, family, rest; info) =
    CanonicalExpr(_family_selector_target(selector, family, rest), rest...)
_family_selector_call(::typeof(builtin.predictive), family, rest; info) = begin
    call = CanonicalExpr(rng_expr(family), rest...)
    # Explicit tokens are the caller's selection, including sized containers.
    center_type(first(rest)) <: types.tokenof && return call
    context = _trace_context(info)
    plain = _rng_candidate(call, context)
    _resolved_rng(plain) && return call
    ct = _probability_kind(family) === :lpmf ? types.int : types.real
    expr(_scalar_rng_fallback(_type_token(ct), call, plain, context))
end
# A nested combinator (`weighted`'s `density(lower_clamping, y, normal, lo, mu,
# sigma)`) has no fixed companion: its `_lpdf`/`_lpmf` twin follows its own base
# family, which trails the observation. Select it exactly as its `~` would.
_family_selector_target(
    selector::Union{typeof(builtin.density),typeof(builtin.pointwise)}, family, rest,
) = begin
    spec = _distribution_hof(family)
    isnothing(spec) && return _family_selector_target(selector, family)
    call = CanonicalExpr(family, rest[2:end]...)
    base = _distribution_hof_family(spec, call)
    selector === builtin.density ? _hof_probability(spec, base, call) :
        _hof_pointwise(spec, base, call)
end
expand_inline_or_trace(
    x::CanonicalExpr{<:DistributionFamilySelector,<:Tuple{<:StanExpr2{<:types.func},Vararg{Any}}};
    info,
) = begin
    family = _family_function(x.args[1])
    rest = x.args[2:end]
    isempty(rest) ? forward!(_family_selector_target(head(x), family, rest); info) :
        forward!(_family_selector_call(head(x), family, rest; info); info)
end
