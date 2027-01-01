# A density in the manifest declares its whole family.
builtin_module_names(x::Symbol) = begin
    _is_density_name(x) || return x
    stem = _companion_parts(x).stem
    [x; Symbol(x, :s); stem; [Symbol(stem, suffix) for suffix in (:_rng, :_cdf, :_lccdf, :_lcdf)]]
end
builtin_module_names(x::Expr) = _builtin_module_names!(Any[], x)
_builtin_module_names!(out, x::Expr) = begin
    for arg in x.args
        _builtin_module_names!(out, arg)
    end
    out
end
_builtin_module_names!(out, x::Symbol) = begin
    names = builtin_module_names(x)
    names isa Symbol ? push!(out, names) : append!(out, names)
    out
end
_head_or_type(x::Expr) = x.head
_head_or_type(x) = typeof(x)
macro builtin_module(x)
    @assert Meta.isexpr(x, :vcat) "@builtin_module expects a `[names...]` vector literal, got `$x` (head `$(_head_or_type(x))`)."
    # A higher-order distribution can provide both `_lpdf` and `_lpmf`
    # wrappers under one base name. Their generated base/RNG/CDF companion
    # names overlap, so keep the manifest declarative and deduplicate here.
    names = unique(builtin_module_names(x))
    esc(Expr(:block,
        Expr(:toplevel,
            Expr(:module, true, :builtin, Expr(:block, [
                Expr(:function, name)
                for name in names
            ]...))
        ),
        [
            Expr(:const, Expr(:(=), name, Expr(:(.), :builtin, QuoteNode(name))))
            for name in names
        ]...
    ))
end

@builtin_module [
    weighted_lpdf
    weighted_lpmf
    # Public distribution-HOF tokens match Julia's distribution vocabulary;
    # collision-free conditioning/clamping names remain implementation details.
    truncated censored interval_censored restricted
    lower_conditioning_lpdf lower_conditioning_lpmf
    upper_conditioning_lpdf upper_conditioning_lpmf
    conditioning_lpdf conditioning_lpmf
    lower_clamping_lpdf lower_clamping_lpmf
    upper_clamping_lpdf upper_clamping_lpmf
    clamping_lpdf clamping_lpmf
    interval_evidence_impl_lpdf interval_evidence_impl_lpmf
    lower_conditioning_cell_rng upper_conditioning_cell_rng conditioning_cell_rng
    conditioning_outside
    lower_conditioning_inverse_rng upper_conditioning_inverse_rng conditioning_inverse_rng
    conditioning_edge conditioning_ccdf_tail conditioning_cdf_tail conditioning_midpoint
    conditioning_bisect conditioning_bracket_up conditioning_bracket_down
    neg_binomial_2_lccdf_precise neg_binomial_lccdf_precise binomial_lccdf_precise
    beta_lccdf_precise beta_proportion_lccdf_precise cauchy_lccdf_precise
    logistic_lccdf_precise gumbel_lccdf_precise frechet_lccdf_precise
    neg_binomial_2_lcdf_precise neg_binomial_lcdf_precise binomial_lcdf_precise
    beta_lcdf_precise beta_proportion_lcdf_precise cauchy_lcdf_precise
    logistic_lcdf_precise gumbel_lcdf_precise frechet_lcdf_precise
    positive_parameter log_inc_beta_lower log_inc_beta std_gumbel_lccdf std_gumbel_lcdf
    ordered_rejection_rng ordered_rejection_unsorted
    # Circular declarations (circular.jl): the exposed angle, the auxiliary
    # radius law, and the wrap of a generated draw onto the principal interval.
    circular_angle circular_radius_log_density circular_wrap
    lower_clamping_cell_rng upper_clamping_cell_rng clamping_cell_rng
    jbroadcasted_rng
    # Sequential-marginalization families (forward filter): the general
    # `sequential_marginalize` HOF and the matrix-parameterized `kalman` instance.
    sequential_marginalize_lpdf sequential_marginalize_lpdfs sequential_marginalize_rng
    kalman_lpdf kalman_lpdfs kalman_rng
    hmm_forward_lpdf hmm_forward_lpdfs hmm_forward_rng
    hmm_forward_lpmf
    flat_lpdf
    std_normal_lpdf
    normal_lpdf
    student_t_lpdf
    cauchy_lpdf
    beta_lpdf
    beta_proportion_lpdf
    beta_binomial_lpmf
    binomial_lpmf
    binomial_logit_lpmf
    lognormal_lpdf
    chi_square_lpdf
    inv_chi_square_lpdf
    scaled_inv_chi_square_lpdf
    exponential_lpdf
    gamma_lpdf
    inv_gamma_lpdf
    weibull_lpdf
    frechet_lpdf
    rayleigh_lpdf
    loglogistic_lpdf
    uniform_lpdf
    von_mises_lpdf
    neg_binomial_2_lpmf
    bernoulli_lpmf
    bernoulli_logit_lpmf
    bernoulli_logit_glm_lpmf
    ordered_logistic_lpmf
    multi_normal_lpdf
    multi_normal_prec_lpdf
    multi_normal_cholesky_lpdf
    multi_gp_lpdf
    multi_gp_cholesky_lpdf
    multi_student_t_lpdf
    multi_student_t_cholesky_lpdf
    gaussian_dlm_obs_lpdf
    dirichlet_lpdf
    dirichlet_rows_lpdf
    dirichlet_columns_lpdf
    lkj_corr_lpdf
    lkj_corr_cholesky_lpdf
    wishart_lpdf
    inv_wishart_lpdf
    inv_wishart_cholesky_lpdf
    wishart_cholesky_lpdf

    vector_std_normal_rng
    vector_exponential_rng
    log1m
    to_vector
    to_row_vector
    to_matrix
    rep_array
    rep_vector
    rep_matrix
    linspaced_array
    linspaced_int_array
    robust_linspaced_int_array
    linspaced_vector
    to_array_1d
    to_array_2d
    to_int
    csr_matrix_times_vector
    cholesky_decompose
    diag_pre_multiply
    diag_post_multiply
    mdivide_right_tri_low
    add_diag 
    gp_exp_quad_cov 
    inv_logit logit
    log_inv_logit
    log1m_exp
    Phi
    ode_rk45 ode_rk45_tol
    ode_ckrk ode_ckrk_tol
    ode_adams ode_adams_tol
    ode_bdf ode_bdf_tol
    # `ode_*(f, jacobian(f), …)`: the derived analytic Jacobian UDF (ODEJacobian),
    # and Stan's check of a Jacobian UDF against autodiff.
    jacobian ode_jacobian_error
    solve_newton solve_newton_tol
    solve_powell solve_powell_tol
    # Stan's embedded Laplace approximation (Stan >= 2.37), lowered from
    # `z ~ laplace_marginal(prior) do z … end` (laplace.jl).
    laplace_marginal laplace_marginal_tol laplace_latent_rng laplace_latent_tol_rng
    # Torsten (metrumresearchgroup/Torsten) PK event-schedule solvers.
    pmx_solve_onecpt pmx_solve_twocpt
    pmx_solve_onecpt_effcpt pmx_solve_twocpt_effcpt pmx_solve_linode
    pmx_solve_rk45 pmx_solve_bdf pmx_solve_adams
    pmx_solve_onecpt_rk45 pmx_solve_onecpt_bdf pmx_solve_twocpt_rk45 pmx_solve_twocpt_bdf
    pmx_append_each
    append_array
    append_row
    append_col
    hcat
    reshape
    ragged_n ragged_total ragged_start ragged_end ragged_length as_matrix
    ragged_common_ends ragged_matched_group
    ragged_select_length ragged_select_total ragged_select_ends ragged_select_index
    ragged_sum ragged_mean
    # Two-level ragged offsets (`NestedRaggedVector`).
    ragged_prefix nested_ragged_start nested_ragged_end nested_ragged_ends
    # A family companion applied per group of a RaggedVector (decision 11dxlp0).
    ragged_group_density ragged_group_pointwise ragged_group_rng ragged_group_args
    # Stan 2.37 exposed constraint transforms (Feature 1) — @deffun sigs below.
    sum_to_zero_constrain sum_to_zero_unconstrain sum_to_zero_jacobian
    simplex_constrain simplex_unconstrain simplex_jacobian
    # The log-space stick-breaking simplex of `simplex ~ dirichlet(a)` with a
    # parameter-dependent `a` (passes.jl `_distribute_stick_simplex!`).
    stick_log_simplex stick_dirichlet_lpdf dirichlet_stick_log_simplex dirichlet_stick_lpdf
    dirichlet_stick_tails stick_beta_log_density
    ordered_constrain ordered_unconstrain ordered_jacobian
    positive_ordered_constrain positive_ordered_unconstrain positive_ordered_jacobian
    cholesky_factor_corr_jacobian cholesky_factor_cov_jacobian
    lower_bound_jacobian upper_bound_jacobian lower_upper_bound_jacobian offset_multiplier_jacobian
    diag_matrix
    mdivide_left_tri_low
    one_hot_vector
    sd
    mean
    cumulative_sum
    log_sum_exp
    lgamma
    matrix_exp
    log1p_exp log1m_exp
    sort_asc sort_desc
    sort_indices_asc sort_indices_desc
    dot_product rows_dot_product
    dims rows cols
    reject
    positive_infinity negative_infinity not_a_number
    # Stan also exposes a zero-argument `log2()` constant; registering the
    # shared name here keeps both it and the unary overload on one callable.
    log2

    reduce_sum reduce_sum_static simple_reduce_sum simple_reduce_sum_helper

    broadcasted_getindex dotted_call_count dotted_entries
    jbroadcasted jmap jsum

    # Compile-time distribution-family selectors. These consume a base family
    # token (e.g. `normal`) and disappear before Stan emission.
    density pointwise predictive logcdf logccdf
    # The truncated draws' inverse-CDF fallback (lpxf_builtin.jl): the most
    # precise upper-tail log CCDF a family has, and its implied support.
    conditioning_logccdf conditioning_support_lower conditioning_support_upper
    conditioning_log_mass conditioning_log_mass_scaled conditioning_log_upper_mass conditioning_checked
    conditioning_log_cdf conditioning_range_end
    # The `interval_censored` log mass (lpxf_builtin.jl): a family's own
    # interval builtin, else `interval_logmass_cdf`.
    interval_logmass interval_logmass_cdf interval_logmass_cdf_finite

    # Unary math (Stan-specific, not Julia builtins)
    square inv_sqrt log_diff_exp log_mix atan2
    is_inf is_nan
    Phi_approx inv_Phi inv_cloglog
    erf erfc tgamma digamma trigamma
    lambert_w0
    lbeta lchoose inc_beta gamma_p gamma_q
    bessel_first_kind bessel_second_kind
    modified_bessel_first_kind modified_bessel_second_kind
    # Log-space first-kind modified Bessel (Stan >= 2.24; real order `v`).
    # The form a periodic Hilbert-space GP basis needs so a small length
    # scale cannot overflow `exp(1/rho^2)`. Shapes are in the `@defsig`
    # block below, beside `log_sum_exp`.
    log_modified_bessel_first_kind
    owens_t binary_log_loss
    fma fmin fmax fdim fmod hypot cbrt

    # Array/vector operations
    norm1 norm2 distance squared_distance
    quantile num_elements segment variance

    # Matrix operations
    col row
    sub_col sub_row
    trace determinant log_determinant log_determinant_spd
    inverse inverse_spd chol2inv generalized_inverse
    eigenvalues_sym eigenvectors_sym
    crossprod tcrossprod
    quad_form quad_form_diag quad_form_sym
    trace_quad_form trace_gen_quad_form
    multiply_lower_tri_self_transpose
    dot_self columns_dot_product columns_dot_self rows_dot_self
    softmax log_softmax diagonal
    rep_row_vector linspaced_row_vector
    identity_matrix symmetrize_from_lower_tri
    mdivide_left_spd mdivide_right_spd
    matrix_power matrix_exp_multiply scale_matrix_exp_multiply

    # Additional GP covariance functions
    gp_exponential_cov gp_matern32_cov gp_matern52_cov
    gp_periodic_cov gp_dot_prod_cov

    # Additional distributions
    double_exponential_lpdf logistic_lpdf gumbel_lpdf
    skew_normal_lpdf exp_mod_normal_lpdf
    pareto_lpdf pareto_type_2_lpdf
    wiener_lpdf
    discrete_range_lpmf
    hypergeometric_lpmf
    multinomial_lpmf dirichlet_multinomial_lpmf
    categorical_lpmf categorical_logit_lpmf
    poisson_lpmf poisson_log_lpmf
    neg_binomial_lpmf neg_binomial_2_log_lpmf
    skew_double_exponential_lpdf

    # No-op "distribution": `y ~ dummy(args...)` marks `y` observed while
    # contributing +0 to the density. Lets a prediction-only model keep a
    # scalar observed marker (`y = 1`) without resizing it to the prediction
    # grid. `_lpdf` auto-expands to `dummy` / `dummy_lpdfs` / `dummy_rng` etc.
    dummy_lpdf

    # Partly-missing-vector imputation helpers (auto-inserted by the body
    # pre-pass; not normally called directly by users).
    # `maybe_index` is a trace-time rewrite hook (lpxf_builtin.jl); it is
    # never emitted as a Stan function.  `merge_missing` is a real @deffun
    # that assembles the full vector in generated quantities when prior-only,
    # or transformed parameters when the completed vector feeds a likelihood.
    maybe_index
    merge_missing
    # The partly missing series an observed `@scan` reads back
    # (missing_scans.jl): its observed and imputed values over its positions.
    merge_scan_missing

    # erfc-stable normal log-CDF/CCDF companions (`@deffun` bodies + full
    # rationale beside the native CDF companions below). Selected for the
    # `normal` family by `logcdf_expr`/`logccdf_expr` (lpxf_builtin.jl) so
    # censored/truncated/interval-censored normal tail masses autodiff exactly.
    # Must be registered here too: `@deffun` builtins are asserted against this
    # manifest (`_assert_builtin_registered`). snag censored-normal-410c4e35.
    # `std_normal_lcdf_tail` is their shared deep-tail branch past 35σ (snag
    # fit-a-left-censo-942540f9).
    normal_lcdf_stable
    normal_lccdf_stable
    std_normal_lcdf_tail
    # Stable scaled log-CDF `log Φ(z) + z²/2` and the two densities whose Stan
    # Math kernels take `log(erfc(·))` directly and underflow in deep tails
    # (`@deffun` bodies + rationale beside `std_normal_lcdf_tail`; snag
    # ap3-native-skew-db722fb4).
    std_normal_scaled_lcdf_tail
    std_normal_scaled_lcdf
    exp_mod_normal_lpdf_stable
    skew_normal_lpdf_stable
    # The exp_mod_normal law from a standardized residual, log scale and log
    # rate, finite where the scale or λσ exceeds Float64, and the scaled form it
    # shares with `exp_mod_normal_lpdf_stable` (snag evaluate-the-unc-30e61f31).
    exp_mod_normal_standardized_core
    exp_mod_normal_lpdf_standardized
    # Stable log CDF / CCDF and interval log mass of `exp_mod_normal` and
    # `skew_normal`, selected for those families by `logcdf_expr` /
    # `logccdf_expr` / `interval_logmass_expr` (lpxf_builtin.jl), and their
    # shared pieces (`@deffun` bodies + rationale beside
    # `exp_mod_normal_lpdf_standardized`; snag odl-native-and-s-929bc7d0).
    std_normal_inv_mills_cf_excess
    std_normal_scaled_lcdf_slope
    exp_mod_normal_std_cdf_gap
    exp_mod_normal_std_logcdf
    exp_mod_normal_std_logccdf_sum
    exp_mod_normal_std_logccdf
    exp_mod_normal_std_logccdf_given
    exp_mod_normal_lcdf_stable
    exp_mod_normal_lccdf_stable
    std_interval_cdf_gap
    std_interval_cdf_lmass
    std_interval_legendre_nodes
    std_interval_legendre_logweights
    exp_mod_normal_std_interval_core
    exp_mod_normal_interval_lprob
    exp_mod_normal_interval_lprob_standardized
    skew_normal_std_mills
    skew_normal_tail_integral
    skew_normal_std_lower_tail
    skew_normal_std_logcdf_pos
    skew_normal_std_logccdf_pos
    skew_normal_std_logcdf
    skew_normal_std_logccdf
    skew_normal_lcdf_stable
    skew_normal_lccdf_stable
    skew_normal_std_interval_core
    skew_normal_interval_lprob
    skew_normal_interval_lprob_standardized
    # Student-t log-CDF/CCDF companions with a finite gradient where the
    # observation equals the location (Stan Math's are NaN there) and no
    # `1 - x` cancellation in either tail; selected for the `student_t` family
    # like the normal pair above (`@deffun` bodies + rationale beside
    # `std_normal_lcdf_tail`; snag native-student-t-b7023f91).
    std_student_t_lcdf
    std_student_t_lcdf_center
    std_student_t_ltail
    std_student_t_ltail_far
    std_student_t_tail_series
    student_t_lcdf_stable
    student_t_lccdf_stable
    # LogNormal log-CDF/CCDF through the stable normal pair (selected for the
    # `lognormal` family like the normal pair), and the normalized mean and
    # variance of a lower-truncated LogNormal with their inverse-Mills-ratio
    # helpers (`@deffun` bodies + rationale beside `std_normal_lcdf_tail`;
    # snag bounded-lognorma-c225e536).
    lognormal_lcdf_stable
    lognormal_lccdf_stable
    std_normal_inv_mills_cf_depth
    std_normal_inv_mills_cf
    std_normal_scaled_lcdf_mills
    std_normal_inv_mills
    lognormal_truncated_moments
    lognormal_truncated_mean
    lognormal_truncated_variance

    # Longitudinal dose/time-response building blocks. The obs model is a
    # censored normal w/ limits of quantification (`truncated_normal` — the
    # name says truncated, but the semantics are censoring);
    # `truncated_normal_lpdf` auto-expands to the
    # truncated_normal / _lpdfs / _rng / _cdf / _lccdf / _lcdf family. The mean
    # kernels (`biomarker_time_response` single-peak bump, `biomarker_dose_response`
    # log-sigmoid) + index/broadcast helpers are composed downstream (e.g. by a
    # BRM grouped term: kernels here, the consumer composes log_y).
    # `truncated_student_t_lpdf` = the heavy-tailed obs variant (same censoring
    # contract, + a leading `dof` arg, branches on the LOQ limits).
    truncated_normal_lpdf
    truncated_student_t_lpdf
    biomarker_time_response
    biomarker_dose_response
    linear_idxs
    broadcasted_max
    broadcasted_gt
]

# GLM distributions — defined outside @builtin_module to avoid Revise conflicts
for glm in (:normal_id_glm_lpdf, :poisson_log_glm_lpmf, :neg_binomial_2_log_glm_lpmf)
    for name in builtin_module_names(glm)
        @eval builtin function $name end
        @eval const $name = builtin.$name
    end
end

# Stan's `head`, `tail` and `reverse` share their names with StanBlocks' own
# `head` (a call node's function) and Base's `reverse`, so they cannot have the
# package-level alias the manifest adds (`const head = builtin.head`): it would
# replace those functions inside this package. They are defined in `builtin`
# alone, where a body's names resolve (`_is_builtin_name`), and this package
# spells them `builtin.head`, `builtin.tail` and `builtin.reverse`.
for name in (:head, :tail, :reverse)
    @eval builtin function $name end
end
# `head(v, n)` / `tail(v, n)` are the first / last `n` elements of a vector, row
# vector or array, and `reverse(v)` all of them in reverse order. Stan's array
# overloads are generic in the element type (`array[] T head(array[] T, int)`),
# so the result is typed like `getindex`'s peel (`_peeled_type`, functions.jl):
# the argument's type with its leading size replaced, at any array depth. Taken
# from a vector itself, the elements lose a `simplex`/`ordered` constraint and
# the result is a plain `vector` (`row_vector`). A matrix or a scalar has no
# such overload and stays untyped.
_sequence_core(::Type{<:types.vector}) = types.vector
_sequence_core(::Type{<:types.row_vector}) = types.row_vector
_sequence_core(_) = nothing
_sequence_type(t::StanType, sizes) = if l_ndim(t) > 0
    StanType(center_type(t), sizes, info(t); value=missing)
else
    core = _sequence_core(center_type(t))
    isnothing(core) ? StanType(types.anything) : StanType(core, sizes)
end
for H in _head_types(Union{typeof(builtin.head),typeof(builtin.tail)})
    @eval tracetype_by_head(::$H, x::CanonicalExpr{<:Union{typeof(builtin.head),typeof(builtin.tail)},<:Tuple{<:StanExpr,<:StanExpr2{<:types.int,0}}}) =
        _sequence_type(type(x.args[1]), (x.args[2], stan_size(type(x.args[1]))[2:end]...))
end
tracetype_by_head(::typeof(builtin.reverse), x::CanonicalExpr{typeof(builtin.reverse),<:Tuple{<:StanExpr}}) =
    _sequence_type(type(x.args[1]), stan_size(type(x.args[1])))

for name in DECLARATION_TYPES
    T = getproperty(types, name)
    @eval builtin const $name = $T
end

autokwargs(::CanonicalExpr{<:Union{typeof.((beta, beta_proportion))...}}) = (;lower=0, upper=1)
autokwargs(::CanonicalExpr{typeof(von_mises)}) = (;lower=0, upper=2pi)
autokwargs(x::CanonicalExpr{typeof(uniform)}) = (;lower=x.args[1], upper=x.args[2])
autokwargs(::CanonicalExpr{<:Union{typeof.((lognormal,chi_square,inv_chi_square,scaled_inv_chi_square,exponential,gamma,inv_gamma,weibull,frechet,rayleigh,loglogistic,pareto,pareto_type_2))...}}) = (;lower=0.)
autokwargs(::CanonicalExpr{<:Union{typeof.((logistic,gumbel,skew_normal,exp_mod_normal,double_exponential,skew_double_exponential))...}}) = (;)

import Statistics

@deffun begin 
    reduce_sum(args...)::real
    reduce_sum_static(args...)::real
    "Sum one contribution per input element using parallel slices with grainsize 1; shared arguments are passed unchanged."
    @stanonly simple_reduce_sum(f, x, args...)::real = reduce_sum(simple_reduce_sum_helper, x, 1, f, args...)
    # Stan's `reduce_sum` only accepts `T[]` arrays as its data argument, not
    # `vector` (or its `simplex`/`ordered`/`positive_ordered` subtypes, or
    # `row_vector`). Auto-convert via `to_array_1d` so users can call
    # `simple_reduce_sum(f, ::any_vector, ...)` directly. `any_vector` covers
    # all 1-d vector-like Stan types in the SLIC hierarchy.
    "Sum one contribution per input element using parallel slices with grainsize 1; shared arguments are passed unchanged."
    @stanonly simple_reduce_sum(f, x::any_vector[n], args...)::real = reduce_sum(simple_reduce_sum_helper, to_array_1d(x), 1, f, args...)
    "Sum the per-element contribution over this slice; shared arguments are unchanged."
    @juliacompat simple_reduce_sum_helper(x_slice::anything[n], slice_start, slice_end, f, args...)::real = begin
        rv = 0.
        for i in 1:n
            rv += f(x_slice[i], args...)
        end
        rv
    end
    positive_infinity()::real
    negative_infinity()::real
    not_a_number()::real
    log2()::real
    reject(args...)::anything
    # --- Stan 2.37 exposed constraint-transform functions (Feature 1: ragged
    # non-trivial constrained parameters). Bodyless — these are Stan built-ins
    # (2.37+, wrapped by BridgeStan 2.7.0); SB only needs their signatures to
    # emit `<family>_jacobian(free_slice)` calls per ragged slice. `_jacobian`
    # constrains AND increments the target Jacobian implicitly (no `jacobian +=`
    # block needed). simplex: free vector[n] (=N-1) <-> simplex vector[n+1] (=N).
    # sum_to_zero is linear (isometric), so its `_jacobian` adds nothing; the
    # matrix form has zero row and column sums, one larger in each dimension.
    # The `@juliacompat` methods are `jcall` shims (functions.jl).
    sum_to_zero_constrain(y::vector[n])::vector[n+1]
    sum_to_zero_jacobian(y::vector[n])::vector[n+1]
    sum_to_zero_unconstrain(x::vector[n])::vector[n-1]
    sum_to_zero_constrain(y::matrix[m,n])::matrix[m+1,n+1]
    sum_to_zero_jacobian(y::matrix[m,n])::matrix[m+1,n+1]
    sum_to_zero_unconstrain(x::matrix[m,n])::matrix[m-1,n-1]
    simplex_constrain(y::vector[n])::vector[n+1]
    simplex_jacobian(y::vector[n])::vector[n+1]
    simplex_unconstrain(x::vector[n])::vector[n-1]
    ordered_constrain(y::vector[n])::vector[n]
    ordered_jacobian(y::vector[n])::vector[n]
    ordered_unconstrain(x::vector[n])::vector[n]
    positive_ordered_constrain(y::vector[n])::vector[n]
    positive_ordered_jacobian(y::vector[n])::vector[n]
    positive_ordered_unconstrain(x::vector[n])::vector[n]
    cholesky_factor_corr_jacobian(y::vector[n], K::int)::matrix[K,K]
    cholesky_factor_cov_jacobian(y::vector[n], M::int, N::int)::matrix[M,N]
    # Elementwise bound / affine transforms. A constrained `ordered` parameter is
    # one of these applied to an `ordered` free vector (`_ordered_transform`).
    lower_bound_jacobian(y::vector[n], lb::real)::vector[n]
    upper_bound_jacobian(y::vector[n], ub::real)::vector[n]
    lower_upper_bound_jacobian(y::vector[n], lb::real, ub::real)::vector[n]
    offset_multiplier_jacobian(y::vector[n], offset::real, multiplier::real)::vector[n]
    Base.log1p(x::real)::real
    Base.inv(::vector[n])::vector[n]
    Base.print(args...)::anything
    Base.size(x)::int
    Base.range(start::int, stop::int)::vector[stop]
    Base.sum(x)::real
    Base.sum(x::int[m])::int
    Base.sum(x::int[m,n])::int
    Base.sum(x::int[m,n,o])::int
    Base.:\(A::matrix[m, m], b::vector[m])::vector[m]
    mean(x)::real
    dims(x::anything[_])::int[1]
    dims(x::anything[_, _])::int[2]
    dims(x::anything[_, _, _])::int[3]
    cols(::matrix[m,n])::int
    rows(::matrix[m,n])::int
    # cumulative_sum moved to @defsig (see below) to include row_vector form
    diag_matrix(x::anything[n])::matrix[n,n]
    sd(x)::real
    one_hot_vector(n, k)::vector[n]
    mdivide_left_tri_low(::matrix[m,m], ::vector[m])::vector[m]
    mdivide_left_tri_low(::matrix[m,m], ::matrix[m,n])::matrix[m,n]
    linspaced_array(n, x, y)::real[n]
    linspaced_int_array(n, args...)::int[n]
    "Return n evenly spaced integers, with an empty array when n is zero."
    @stanonly robust_linspaced_int_array(n, args...)::int[n] = if n == 0
        rv::int[n]
        rv 
    else
        linspaced_int_array(n, args...)
    end
    linspaced_vector(n, x, y)::vector[n]
    to_matrix(v, m, n)::matrix[m,n]
    # Sparse CSR matrix-vector product: A*b for an m x n matrix A supplied in
    # compressed-row form (w = nonzero values, v = column indices, u = row start
    # pointers). Result size is the int arg `m` (size-from-int-arg, cf. range).
    csr_matrix_times_vector(m::int, n::int, w::vector[nw], v::int[nv], u::int[nu], b::vector[nb])::vector[m]
    rep_array(x::bool, n)::bool[n]
    rep_array(x::bool, m, n)::bool[m, n]
    rep_array(x::int, n)::int[n]
    rep_array(x::int, m, n)::int[m, n]
    rep_array(x::real, n)::real[n]
    rep_array(x::real, m, n)::real[m, n]
    rep_array(x::int[k], n)::int[n, k]
    rep_array(x::real[k], n)::real[n, k]
    rep_array(x::int, l, m, n)::int[l, m, n]
    rep_array(x::real, l, m, n)::real[l, m, n]
    rep_array(x::vector[k], n)::vector[n, k]
    rep_array(x::vector[k], m, n)::vector[m, n, k]
    rep_array(x::row_vector[k], n)::row_vector[n, k]
    rep_array(x::row_vector[k], m, n)::row_vector[m, n, k]
    rep_array(x::matrix[k, l], n)::matrix[n, k, l]
    rep_array(x::matrix[k, l], m, n)::matrix[m, n, k, l]
    rep_vector(v, n)::vector[n]
    rep_matrix(v::vector[m], n)::matrix[m, n]
    # A row vector repeats DOWN the rows: `m` copies of `rv` stacked.
    rep_matrix(rv::row_vector[n], m)::matrix[m, n]
    rep_matrix(x::real, m, n)::matrix[m,n]
    to_array_2d(v, m, n)::real[m,n]
    # Stan's native matrix → 2-D real array (row-major). Matrix data ingests as
    # `matrix`, so this is how data reaches an `array[,] real` slot such as
    # Torsten's per-event `x_r`.
    to_array_2d(x::matrix[m, n])::real[m, n]
    # Stan's dot product takes either orientation on either side, or two real
    # arrays (an int array promotes).
    dot_product(x::vector[n], y::vector[n])::real
    dot_product(x::vector[n], y::row_vector[n])::real
    dot_product(x::row_vector[n], y::vector[n])::real
    dot_product(x::row_vector[n], y::row_vector[n])::real
    dot_product(x::real[n], y::real[n])::real
    matrix_exp(x::matrix[m,m])::matrix[m,m]
    rows_dot_product(x::matrix[m,n], y::matrix[m,n])::vector[m]
    # A vector has n one-element rows, a row vector one n-element row.
    rows_dot_product(x::vector[n], y::vector[n])::vector[n]
    rows_dot_product(x::row_vector[n], y::row_vector[n])::vector[1]
    append_col(x::anything[n], y::anything[n])::matrix[n,2]
    append_col(x::matrix[m, n1], y::matrix[m, n2])::matrix[m, n1+n2]
    append_col(x::anything[m], y::matrix[m, n2])::matrix[m, 1+n2]
    append_col(x::matrix[m, n1], y::anything[m])::matrix[m, n1+1]
    # Two row_vectors concatenate COLUMN-wise into a longer row_vector (NOT a
    # matrix — that is `append_row`'s row-stacking). These forms are strictly
    # more specific than the `anything[n]` rule above, so they dispatch first.
    append_col(x::row_vector[m], y::row_vector[n])::row_vector[m+n]
    append_col(x::row_vector[n], y::real)::row_vector[n+1]
    append_col(x::real, y::row_vector[n])::row_vector[n+1]
    append_array(lhs::anything[m],rhs::anything[n])::real[m+n]
    append_array(lhs::bool[m],rhs::bool[n])::bool[m+n]
    append_array(lhs::int[m],rhs::int[n])::int[m+n]
    append_array(lhs::anything[m],rhs::real)::real[m+1]
    append_row(lhs::vector[m],rhs::real)::vector[m+1]
    append_row(lhs::vector[m],rhs::vector[n])::vector[m+n]
    append_row(::real, ::vector[n])::vector[n+1]
    append_row(::matrix[m1,n], ::matrix[m2,n])::matrix[m1+m2,n]
    append_row(x::row_vector[n], y::row_vector[n])::matrix[2, n]
    append_row(x::matrix[m, n], y::row_vector[n])::matrix[m+1, n]
    append_row(x::row_vector[n], y::matrix[m, n])::matrix[m+1, n]
    flat_lpdf(args...)
    # Observation weighting is an ordinary higher-order distribution family.
    # `family` is an always-inline base token, encoded into the emitted wrapper
    # name (`weighted_normal_lpdf`, `weighted_poisson_lpmf`, ...). The selector
    # calls below resolve through the same @lpxf registry as sampling/GQ.
    @stanonly begin
    "Multiply the base log density or mass by the common observation weight."
    weighted_lpdf(y, family, weight::real, args...) =
        weight * density(family, y, args...)
    "Multiply the base log density or mass by the common observation weight."
    weighted_lpmf(y, family, weight::real, args...) =
        weight * density(family, y, args...)
    # `lp` is deliberately UNannotated: `pointwise` carries its own size. A
    # builtin family sizes it by `y` (= `n`), but a custom `@lpxf` family whose
    # `_lpdfs`/`_lpmfs` twin is sized by one of ITS OWN arg tokens infers a
    # different-but-runtime-equal size (e.g. `vector[dims(args3)[1]]`). Forcing
    # `lp::vector[n]` here rejects that custom case at trace time; the
    # `weight .* lp` runtime dim-guard still enforces the equality.
    "Sum the elementwise products of observation weights and base log probabilities."
    weighted_lpdf(y::anything[n], family, weight::vector[n], args...) = begin
        lp = pointwise(family, y, args...)
        sum(weight .* lp)
    end
    "Sum the elementwise products of observation weights and base log probabilities."
    weighted_lpmf(y::anything[n], family, weight::vector[n], args...) = begin
        lp = pointwise(family, y, args...)
        sum(weight .* lp)
    end
    "Multiply each pointwise log probability by the common observation weight."
    weighted_lpdfs(y, family, weight::real, args...) =
        weight * pointwise(family, y, args...)
    "Multiply each pointwise log probability by the common observation weight."
    weighted_lpmfs(y, family, weight::real, args...) =
        weight * pointwise(family, y, args...)
    "Return the elementwise products of observation weights and base log probabilities."
    weighted_lpdfs(y::anything[n], family, weight::vector[n], args...)::vector[n] = begin
        lp = pointwise(family, y, args...)
        weight .* lp
    end
    "Return the elementwise products of observation weights and base log probabilities."
    weighted_lpmfs(y::anything[n], family, weight::vector[n], args...)::vector[n] = begin
        lp = pointwise(family, y, args...)
        weight .* lp
    end
    "Draw from the base distribution; likelihood weights do not change its predictive distribution."
    weighted_rng(family, weight, args...) =
        predictive(family, args...)

    # Mathematical truncation (`truncated`) ---------------------------------
    # Public optional kwargs select one of these lower/upper/two-sided
    # implementation families at trace time. Only concrete bounds reach Stan.
    "Return the base log probability minus log P(Y >= lo), with -infinity outside the allowed interval."
    lower_conditioning_lpdf(y::real, family, lo, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y >= lo
            rv[1] = density(family, y, args...) - conditioning_checked(logccdf(family, lo, args...))
        end
        rv[1]
    end
    "Return the base log probability minus log P(Y >= lo), with -infinity outside the allowed interval."
    lower_conditioning_lpmf(y::int, family, lo, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y >= lo
            rv[1] = density(family, y, args...) - conditioning_checked(logccdf(family, lo - 1, args...))
        end
        rv[1]
    end
    # A truncated draw redraws the base family until it lands in range, then,
    # after 100 misses, inverts the base CDF on the range (`*_inverse_rng`
    # below). The mixture is exact: a redraw that lands is a draw from the
    # truncated law, and so is the inversion.
    "Draw from the base distribution conditional on Y >= lo; use inverse-CDF sampling after 100 unsuccessful base draws."
    lower_conditioning_rng(family, lo, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        attempts::int[1]
        draw[1] = predictive(family, args...)
        attempts[1] = 1
        while draw[1] < lo && attempts[1] < 100
            draw[1] = predictive(family, args...)
            attempts[1] = attempts[1] + 1
        end
        if draw[1] < lo
            draw[1] = lower_conditioning_inverse_rng(draw[1], family, lo, args...)
        end
        draw[1]
    end

    "Return the base log probability minus log P(Y <= hi), with -infinity outside the allowed interval."
    upper_conditioning_lpdf(y::real, family, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y <= hi
            rv[1] = density(family, y, args...) - conditioning_checked(conditioning_log_cdf(family, hi, args...))
        end
        rv[1]
    end
    "Return the base log probability minus log P(Y <= hi), with -infinity outside the allowed interval."
    upper_conditioning_lpmf(y::int, family, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y <= hi
            rv[1] = density(family, y, args...) - conditioning_checked(conditioning_log_cdf(family, hi, args...))
        end
        rv[1]
    end
    "Draw from the base distribution conditional on Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws."
    upper_conditioning_rng(family, hi, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        attempts::int[1]
        draw[1] = predictive(family, args...)
        attempts[1] = 1
        while draw[1] > hi && attempts[1] < 100
            draw[1] = predictive(family, args...)
            attempts[1] = attempts[1] + 1
        end
        if draw[1] > hi
            draw[1] = upper_conditioning_inverse_rng(draw[1], family, hi, args...)
        end
        draw[1]
    end

    # The log mass a truncated density divides by. Where it is -Inf the density
    # would be +Inf, so the evaluation is rejected, as the draw is.
    "Return the log probability of the allowed interval; reject when floating point cannot represent it."
    conditioning_checked(log_mass::real)::real = begin
        if is_nan(log_mass) == 1 || log_mass == negative_infinity()
            reject("truncated: no probability within the bounds is representable in floating point")
        end
        log_mass
    end
    "Return log P(Y <= hi); zero at and past the end of the support, where Stan's CDF has no finite gradient."
    conditioning_log_cdf(family, hi, args...)::real =
        hi >= conditioning_range_end(family, args...) ? 0. : logcdf(family, hi, args...)
    # `conditioning_log_mass(family, lp, edge, hi, args...)` is log P(edge < Y <= hi)
    # for an observation with log density `lp` inside the range. It is traced as
    # `conditioning_log_mass_scaled` (lpxf_builtin.jl), which subtracts CDFs, except
    # where P(Y <= edge) is so near 1 that they lose digits: there it subtracts
    # survival probabilities. `tails` is 1 for a family whose log CCDF is accurate
    # and whose density falls away from one mode. Any other family is asked for its
    # CCDF only where the two CDFs round to the same number. The draw below changes
    # scale at the median; a density also needs gradients, which some CCDFs of Stan
    # do not give far out, so it stays on the CDF scale for longer.
    "Compute log P(edge < Y <= hi), from CDFs, or from survival probabilities where the CDFs are too near one."
    conditioning_log_mass_scaled(family, tails::int, lp::real, edge, hi, args...)::real = begin
        rv::real[1]
        log_cdf_edge = logcdf(family, edge, args...)
        rv[1] = negative_infinity()
        if log_cdf_edge < (tails == 1 ? log(0.999) : 0.)
            log_cdf_hi = conditioning_log_cdf(family, hi, args...)
            if log_cdf_hi >= 0
                rv[1] = log1m_exp(log_cdf_edge)
            elseif log_cdf_hi > log_cdf_edge
                rv[1] = log_diff_exp(log_cdf_hi, log_cdf_edge)
            end
        end
        if rv[1] == negative_infinity()
            rv[1] = conditioning_log_upper_mass(family, tails, lp, edge, hi, args...)
        end
        rv[1]
    end
    # A survival probability that underflows has a NaN derivative, and Stan's
    # reverse pass multiplies it by a zero adjoint. An upper end that takes nothing
    # from the mass is therefore not evaluated: at or past the end of the support,
    # or, for a family with one mode, where the density is below e^-200 of the
    # density at the observation. (A U-shaped beta never falls that far.)
    "Compute log P(edge < Y <= hi) from survival probabilities, skipping an upper end beyond which no probability is left."
    conditioning_log_upper_mass(family, tails::int, lp::real, edge, hi, args...)::real = begin
        rv::real[1]
        rv[1] = conditioning_logccdf(family, edge, args...)
        if hi < conditioning_range_end(family, args...)
            if tails == 0 || density(family, hi, args...) >= lp - 200
                rv[1] = log_diff_exp(rv[1], conditioning_logccdf(family, hi, args...))
            end
        end
        rv[1]
    end

    # Two-sided inclusive truncation.
    "Return the base log probability minus log P(lo <= Y <= hi), with -infinity outside the allowed interval."
    conditioning_lpdf(y::real, family, lo, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if lo >= hi
            reject("truncated: lower bound must be less than upper bound")
        else
            if y >= lo
                if y <= hi
                    rv[1] = density(family, y, args...)
                    rv[1] = rv[1] - conditioning_checked(conditioning_log_mass(family, rv[1], lo, hi, args...))
                end
            end
        end
        rv[1]
    end
    "Return the base log probability minus log P(lo <= Y <= hi), with -infinity outside the allowed interval."
    conditioning_lpmf(y::int, family, lo, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if lo > hi
            reject("truncated: lower bound must not exceed upper bound")
        else
            if y >= lo
                if y <= hi
                    rv[1] = density(family, y, args...)
                    rv[1] = rv[1] - conditioning_checked(conditioning_log_mass(family, rv[1], lo - 1, hi, args...))
                end
            end
        end
        rv[1]
    end
    "Return 1 when x lies outside the inclusive interval [lo, hi], and 0 otherwise."
    conditioning_outside(x, lo, hi)::int = begin
        rv::int[1]
        rv[1] = 0
        if x < lo
            rv[1] = 1
        else
            if x > hi
                rv[1] = 1
            end
        end
        rv[1]
    end
    "Draw from the base distribution conditional on lo <= Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws."
    conditioning_rng(family, lo, hi, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        attempts::int[1]
        draw[1] = predictive(family, args...)
        attempts[1] = 1
        while conditioning_outside(draw[1], lo, hi) == 1 && attempts[1] < 100
            draw[1] = predictive(family, args...)
            attempts[1] = attempts[1] + 1
        end
        if conditioning_outside(draw[1], lo, hi) == 1
            draw[1] = conditioning_inverse_rng(draw[1], family, lo, hi, args...)
        end
        draw[1]
    end

    # Inverse-CDF draws (snag truncated-rng-re-bd555cae). Redrawing alone needs
    # about 1/mass attempts, so a range holding 1e-7 of the base law's mass
    # exhausted any budget. The inversion takes the smallest x in the range with
    # tail(x) <= t, for a decreasing `tail` of the base CDF and a t that places a
    # uniform draw between the range's ends on that scale: an integer draw is the
    # exact quantile, a real one is bisected until no float lies between the
    # brackets. Each scale keeps its precision in its own tail, so a lower bound
    # inverts the log CCDF, an upper bound the log CDF, and a two-sided range the
    # CCDF when it lies above the base median. The first argument is the missed
    # draw, which only selects the integer or real method. A range whose mass is
    # not representable in floating point on its scale rejects, saying so.
    "Return log P(Y > x), a decreasing scale for inverse-CDF sampling."
    conditioning_ccdf_tail(family, x, args...)::real = conditioning_logccdf(family, x, args...)
    "Return -log P(Y <= x), a decreasing scale for inverse-CDF sampling."
    conditioning_cdf_tail(family, x, args...)::real = -logcdf(family, x, args...)
    # The last point below the range: `lo - 1` for a count, `lo` for a real.
    "Return the last integer below the inclusive lower bound, lo - 1."
    conditioning_edge(x::int, lo) = lo - 1
    "Return the continuous lower bound as the CDF interval edge."
    conditioning_edge(x::real, lo) = lo
    # (a + b) ÷ 2, without forming a + b or b - a, either of which can leave
    # Stan's 32-bit integers.
    "Compute the integer midpoint with truncation toward zero without overflowing a + b."
    conditioning_midpoint(a::int, b::int)::int =
        a ÷ 2 + b ÷ 2 + ((a - 2 * (a ÷ 2)) + (b - 2 * (b ÷ 2))) ÷ 2
    # The smallest x in (a, b] with tail(x) <= t, given tail(a) > t >= tail(b).
    "Bisect (a, b] to find the smallest integer with decreasing tail value at most t."
    conditioning_bisect(x::int, tail, family, t::real, a::int, b::int, args...)::int = begin
        bracket::int[2]
        bracket[1] = a
        bracket[2] = b
        while bracket[1] + 1 < bracket[2]
            mid = conditioning_midpoint(bracket[1], bracket[2])
            if tail(family, mid, args...) <= t
                bracket[2] = mid
            else
                bracket[1] = mid
            end
        end
        bracket[2]
    end
    "Bisect (a, b] until no representable midpoint remains; return its upper endpoint with tail value at most t."
    conditioning_bisect(x::real, tail, family, t::real, a, b, args...)::real = begin
        bracket::real[2]
        mid::real[1]
        bracket[1] = a
        bracket[2] = b
        mid[1] = 0.5 * bracket[1] + 0.5 * bracket[2]
        while bracket[1] < mid[1] && mid[1] < bracket[2]
            if tail(family, mid[1], args...) <= t
                bracket[2] = mid[1]
            else
                bracket[1] = mid[1]
            end
            mid[1] = 0.5 * bracket[1] + 0.5 * bracket[2]
        end
        bracket[2]
    end
    # The open end of a one-sided range: from a known end, double the step until
    # tail crosses t. A count stops at Stan's largest integer, a real at the
    # family's support, where its CDF is still defined.
    "Expand an upper bracket until its decreasing tail value is at most t; reject beyond the representable support."
    conditioning_bracket_up(x::int, tail, family, t::real, a::int, args...)::int = begin
        b::int[1]
        step::int[1]
        b[1] = a + 1
        step[1] = 1
        while tail(family, b[1], args...) > t
            if b[1] == 2147483647
                reject("truncated: the draw lies above Stan's largest integer")
            end
            if b[1] > 2147483647 - step[1]
                b[1] = 2147483647
            else
                b[1] = b[1] + step[1]
            end
            if step[1] < 1073741824
                step[1] = 2 * step[1]
            end
        end
        b[1]
    end
    "Expand an upper bracket until its decreasing tail value is at most t; reject beyond the representable support."
    conditioning_bracket_up(x::real, tail, family, t::real, a, args...)::real = begin
        support = conditioning_support_upper(family, args...)
        b::real[1]
        step::real[1]
        step[1] = fmax(1.0, fmax(a, -a))
        b[1] = fmin(a + step[1], support)
        while tail(family, b[1], args...) > t
            if b[1] >= support
                reject("truncated: the draw lies above the family's support")
            end
            step[1] = 2 * step[1]
            b[1] = fmin(a + step[1], support)
        end
        if is_inf(b[1]) == 1
            reject("truncated: the draw lies above the largest finite real")
        end
        b[1]
    end
    "Expand a lower bracket until its decreasing tail value exceeds t; reject beyond the representable support."
    conditioning_bracket_down(x::int, tail, family, t::real, b::int, args...)::int = begin
        a::int[1]
        step::int[1]
        a[1] = b - 1
        step[1] = 1
        while tail(family, a[1], args...) <= t
            if a[1] == -2147483647
                reject("truncated: the draw lies below Stan's smallest integer")
            end
            if a[1] < -2147483647 + step[1]
                a[1] = -2147483647
            else
                a[1] = a[1] - step[1]
            end
            if step[1] < 1073741824
                step[1] = 2 * step[1]
            end
        end
        a[1]
    end
    "Expand a lower bracket until its decreasing tail value exceeds t; reject beyond the representable support."
    conditioning_bracket_down(x::real, tail, family, t::real, b, args...)::real = begin
        support = conditioning_support_lower(family, args...)
        a::real[1]
        step::real[1]
        step[1] = fmax(1.0, fmax(b, -b))
        a[1] = fmax(b - step[1], support)
        while tail(family, a[1], args...) <= t
            if a[1] <= support
                reject("truncated: the draw lies below the family's support")
            end
            step[1] = 2 * step[1]
            a[1] = fmax(b - step[1], support)
        end
        if is_inf(a[1]) == 1
            reject("truncated: the draw lies below the smallest finite real")
        end
        a[1]
    end
    "Draw from the base distribution conditional on Y >= lo by inverse-CDF sampling on a stable tail scale."
    lower_conditioning_inverse_rng(x, family, lo, args...) = begin
        edge = conditioning_edge(x, lo)
        log_mass = conditioning_logccdf(family, edge, args...)
        if is_nan(log_mass) == 1 || log_mass == negative_infinity()
            reject("truncated: no probability above the lower bound is representable in floating point")
        end
        t = log1m(uniform_rng(0, 1)) + log_mass
        conditioning_bisect(x, conditioning_ccdf_tail, family, t, edge,
            conditioning_bracket_up(x, conditioning_ccdf_tail, family, t, edge, args...), args...)
    end
    "Draw from the base distribution conditional on Y <= hi by inverse-CDF sampling on a stable tail scale."
    upper_conditioning_inverse_rng(x, family, hi, args...) = begin
        log_mass = logcdf(family, hi, args...)
        if is_nan(log_mass) == 1 || log_mass == negative_infinity()
            reject("truncated: no probability below the upper bound is representable in floating point")
        end
        t = -(log1m(uniform_rng(0, 1)) + log_mass)
        conditioning_bisect(x, conditioning_cdf_tail, family, t,
            conditioning_bracket_down(x, conditioning_cdf_tail, family, t, hi, args...), hi, args...)
    end
    "Draw from the base distribution conditional on lo <= Y <= hi by inverse-CDF sampling on a stable tail scale."
    conditioning_inverse_rng(x, family, lo, hi, args...) = begin
        if lo > hi
            reject("truncated: lower bound must not exceed upper bound")
        end
        draw::typeof(x)[1]
        edge = conditioning_edge(x, lo)
        log_cdf_edge = logcdf(family, edge, args...)
        log_v = log1m(uniform_rng(0, 1))
        if log_cdf_edge > log(0.5)
            log_ccdf_edge = conditioning_logccdf(family, edge, args...)
            log_ccdf_hi = conditioning_logccdf(family, hi, args...)
            log_mass = log_diff_exp(log_ccdf_edge, log_ccdf_hi)
            if is_nan(log_mass) == 1 || log_mass == negative_infinity()
                reject("truncated: no probability between the bounds is representable in floating point")
            end
            draw[1] = conditioning_bisect(x, conditioning_ccdf_tail, family,
                log_sum_exp(log_ccdf_hi, log_v + log_mass), edge, hi, args...)
        else
            log_cdf_hi = logcdf(family, hi, args...)
            log_mass = log_diff_exp(log_cdf_hi, log_cdf_edge)
            if is_nan(log_mass) == 1 || log_mass == negative_infinity()
                reject("truncated: no probability between the bounds is representable in floating point")
            end
            draw[1] = conditioning_bisect(x, conditioning_cdf_tail, family,
                -log_sum_exp(log_cdf_edge, log_v + log_mass), edge, hi, args...)
        end
        draw[1]
    end

    # Ordered re-draw by rejection (`_ordered_rejection`, passes.jl) ---------
    # `rng` is a family's resolved vector draw. Stan's `ordered` check is strict,
    # so a tie is a rejection too. An ordered vector has no CDF to invert, so
    # the redraws stop with a `reject` after 100000 attempts.
    "Return 1 if adjacent entries fail strict increasing order, and 0 otherwise."
    ordered_rejection_unsorted(x::vector[n])::int = begin
        rv::int[1]
        rv[1] = 0
        for i in 2:n
            if x[i] <= x[i - 1]
                rv[1] = 1
            end
        end
        rv[1]
    end
    "Redraw the whole vector until its entries are strictly increasing; reject after 100000 unsuccessful draws."
    ordered_rejection_rng(vector[n], rng, args...)::vector[n] = begin
        draw::vector[n]
        attempts::int[1]
        draw = rng(vector[n], args...)
        attempts[1] = 1
        while ordered_rejection_unsorted(draw) == 1
            if attempts[1] >= 100000
                reject("ordered: rejection sampler found no increasing draw in 100000 attempts; the prior rarely draws its elements in order")
            end
            draw = rng(vector[n], args...)
            attempts[1] = attempts[1] + 1
        end
        draw
    end

    # Threshold censoring (`censored`) --------------------------------------
    "Return the censored log likelihood: log P(Y <= lo) at lo, the base log probability in the interior, and -infinity outside the limits."
    lower_clamping_lpdf(y::real, family, lo, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y == lo
            rv[1] = logcdf(family, lo, args...)
        else
            if y > lo
                rv[1] = density(family, y, args...)
            end
        end
        rv[1]
    end
    "Return the censored log likelihood: log P(Y <= lo) at lo, the base log probability in the interior, and -infinity outside the limits."
    lower_clamping_lpmf(y::int, family, lo, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y == lo
            rv[1] = logcdf(family, lo, args...)
        else
            if y > lo
                rv[1] = density(family, y, args...)
            end
        end
        rv[1]
    end
    "Draw from the base distribution and return max(Y, lo), placing out-of-range draws at their censoring limits."
    lower_clamping_rng(family, lo, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        draw[1] = predictive(family, args...)
        if draw[1] < lo
            draw[1] = lo
        end
        draw[1]
    end

    "Return the censored log likelihood: log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits."
    upper_clamping_lpdf(y::real, family, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y == hi
            rv[1] = logccdf(family, hi, args...)
        else
            if y < hi
                rv[1] = density(family, y, args...)
            end
        end
        rv[1]
    end
    "Return the censored log likelihood: log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits."
    upper_clamping_lpmf(y::int, family, hi, args...)::real = begin
        rv::real[1]
        rv[1] = negative_infinity()
        if y == hi
            rv[1] = logccdf(family, hi - 1, args...)
        else
            if y < hi
                rv[1] = density(family, y, args...)
            end
        end
        rv[1]
    end
    "Draw from the base distribution and return min(Y, hi), placing out-of-range draws at their censoring limits."
    upper_clamping_rng(family, hi, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        draw[1] = predictive(family, args...)
        if draw[1] > hi
            draw[1] = hi
        end
        draw[1]
    end

    # Two-sided censoring.
    "Return the censored log likelihood: log P(Y <= lo) at lo and log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits."
    clamping_lpdf(y::real, family, lo, hi, args...)::real = begin
        rv::real[1]
        if lo >= hi
            reject("censored: lower bound must be less than upper bound")
        end
        rv[1] = negative_infinity()
        if y == lo
            rv[1] = logcdf(family, lo, args...)
        else
            if y == hi
                rv[1] = logccdf(family, hi, args...)
            else
                if y > lo
                    if y < hi
                        rv[1] = density(family, y, args...)
                    end
                end
            end
        end
        rv[1]
    end
    "Return the censored log likelihood: log P(Y <= lo) at lo and log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits."
    clamping_lpmf(y::int, family, lo, hi, args...)::real = begin
        rv::real[1]
        if lo >= hi
            reject("censored: lower bound must be less than upper bound")
        end
        rv[1] = negative_infinity()
        if y == lo
            rv[1] = logcdf(family, lo, args...)
        else
            if y == hi
                rv[1] = logccdf(family, hi - 1, args...)
            else
                if y > lo
                    if y < hi
                        rv[1] = density(family, y, args...)
                    end
                end
            end
        end
        rv[1]
    end
    "Draw from the base distribution and return min(max(Y, lo), hi), placing out-of-range draws at their censoring limits."
    clamping_rng(family, lo, hi, args...) = begin
        draw::typeof(predictive(family, args...))[1]
        draw[1] = predictive(family, args...)
        if draw[1] < lo
            draw[1] = lo
        else
            if draw[1] > hi
                draw[1] = hi
            end
        end
        draw[1]
    end

    # Genuine interval evidence: latent value is known only to lie in
    # `(lower, upper]`. The observed marker drives shape; predictive draws stay
    # on the uncoarsened base-family scale.
    # The mass is `interval_logmass` (lpxf_builtin.jl): the family's own
    # interval builtin, else `interval_logmass_cdf` below. Both take it on the
    # side of the median holding less of it: log(F(hi) - F(lo)) alone loses an
    # interval above the median, where both log CDFs round to 0 (snag
    # odl-native-and-s-929bc7d0).
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpdf(y, family, lo, hi, args...)::real = begin
        rv::real[1]
        if lo >= hi
            reject("interval_censored: lower bound must be less than upper bound")
        end
        rv[1] = interval_logmass(family, lo, hi, args...)
        rv[1]
    end
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpmf(y, family, lo, hi, args...)::real = begin
        rv::real[1]
        if lo >= hi
            reject("interval_censored: lower bound must be less than upper bound")
        end
        rv[1] = interval_logmass(family, lo, hi, args...)
        rv[1]
    end
    # An infinite end is answered without evaluating the family there:
    # (-∞, hi] is the log CDF at hi, (lo, ∞) the log CCDF at lo.
    "Compute log P(lo < Y <= hi) from the more accurate tail, handling infinite endpoints directly."
    interval_logmass_cdf(family, lo, hi, args...)::real =
        is_inf(lo) ? (is_inf(hi) ? 0. : logcdf(family, hi, args...)) :
            (is_inf(hi) ? conditioning_logccdf(family, lo, args...) :
                interval_logmass_cdf_finite(
                    logcdf(family, lo, args...), conditioning_logccdf(family, lo, args...),
                    logcdf(family, hi, args...), conditioning_logccdf(family, hi, args...)))
    "Compute interval log probability from log CDFs and log survival probabilities at its finite endpoints."
    interval_logmass_cdf_finite(la::real, ua::real, lb::real, ub::real)::real =
        std_interval_cdf_lmass(la, ua, lb, ub, std_interval_cdf_gap(la, ua, lb, ub))
    "Sum log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpdf(y::anything[n], family, lo, hi, args...)::real =
        sum(interval_evidence_impl_lpdfs(y, family, lo, hi, args...))
    "Sum log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpmf(y::anything[n], family, lo, hi, args...)::real =
        sum(interval_evidence_impl_lpmfs(y, family, lo, hi, args...))
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpdfs(y::anything[n], family, lo, hi, args...)::vector[n] =
        jbroadcasted(interval_evidence_impl_lpdf, y, family, lo, hi, args...)
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpmfs(y::anything[n], family, lo, hi, args...)::vector[n] =
        jbroadcasted(interval_evidence_impl_lpmf, y, family, lo, hi, args...)
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpdfs(y, family, lo, hi, args...) =
        interval_evidence_impl_lpdf(y, family, lo, hi, args...)
    "Return log P(lo < Y <= hi) for each observed interval; the observation marker carries shape only."
    interval_evidence_impl_lpmfs(y, family, lo, hi, args...) =
        interval_evidence_impl_lpmf(y, family, lo, hi, args...)
    "Draw on the original base-distribution scale; interval evidence does not censor the predictive draw."
    interval_evidence_impl_rng(family, lo, hi, args...) =
        predictive(family, args...)
    end
    # `dummy` no-op distribution: `y ~ dummy(args...)` contributes +0. Bodies
    # ignore their args; monomorphization emits a concrete Stan
    # `real dummy_lpdf(<y>, <args>) { return 0.; }` per call-site signature, so
    # the native `y ~ dummy(args...);` resolves. `dummy_lpdfs` is the gq
    # pointwise-likelihood term, `dummy_rng` the gq draw — both trivially 0.
    "Contribute zero log density regardless of the observation or parameters."
    @stanonly dummy_lpdf(y, args...) = 0.
    "Return a zero pointwise log-density contribution regardless of the arguments."
    @stanonly dummy_lpdfs(y, args...) = 0.
    "Return zero as the predictive value of the no-op family."
    @stanonly dummy_rng(args...) = 0.
    std_normal_lpdf(args...)
    normal_lpdf(args...)
    student_t_lpdf(args...)
    cauchy_lpdf(args...)
    beta_lpdf(args...)
    beta_proportion_lpdf(args...)
    beta_binomial_lpmf(args...)
    binomial_lpmf(args...)
    binomial_logit_lpmf(args...)
    lognormal_lpdf(args...)
    chi_square_lpdf(args...)
    inv_chi_square_lpdf(args...)
    scaled_inv_chi_square_lpdf(args...)
    scaled_inv_chi_square_rng(::real, ::real)::real
    exponential_lpdf(args...)
    gamma_lpdf(args...)
    inv_gamma_lpdf(args...)
    weibull_lpdf(args...)
    frechet_lpdf(args...)
    rayleigh_lpdf(args...)
    loglogistic_lpdf(args...)
    uniform_lpdf(args...)
    von_mises_lpdf(args...)
    neg_binomial_2_lpmf(args...)
    bernoulli_lpmf(args...)
    bernoulli_logit_lpmf(args...)
    bernoulli_logit_glm_lpmf(args...)
    normal_id_glm_lpdf(args...)
    poisson_log_glm_lpmf(args...)
    neg_binomial_2_log_glm_lpmf(args...)
    @lhs multi_normal_lpdf(obs::vector[n], loc::vector[n], cov)
    @lhs multi_normal_cholesky_lpdf(obs::vector[n], loc::vector[n], scale)
    @lhs dirichlet_lpdf(w::simplex[n], alpha::vector[n])
    @lhs lkj_corr_lpdf(L::corr_matrix, x::real)
    @lhs lkj_corr_cholesky_lpdf(L::cholesky_factor_corr, x::real)
    @lhs wishart_lpdf(L::cov_matrix[m], x::real, sigma::matrix[m,m])
    @lhs wishart_cholesky_lpdf(L::cholesky_factor_cov[m], x::real, sigma::matrix[m,m])
    # Sized ELEMENT densities over any natively-constrained square matrix (an
    # array element `L[i]`, a plate cell). The unsized `@lhs` rows above only
    # name a family's support type; a value sized by its one dim
    # (`r_ndim(square_matrix) == 1`) needs these to type the density call.
    lkj_corr_lpdf(L::square_matrix[n], eta::real)::real
    lkj_corr_cholesky_lpdf(L::square_matrix[n], eta::real)::real
    # Likewise a sized dirichlet density: one row or column of a stochastic
    # matrix (`dirichlet_rows_lpdf` / `dirichlet_columns_lpdf`).
    dirichlet_lpdf(w::vector[n], alpha::vector[n])::real
    wishart_lpdf(W::square_matrix[n], nu::real, Sigma::matrix[n,n])::real
    inv_wishart_lpdf(W::square_matrix[n], nu::real, Sigma::matrix[n,n])::real
    wishart_cholesky_lpdf(L::square_matrix[n], nu::real, LSigma::matrix[n,n])::real
    inv_wishart_cholesky_lpdf(L::square_matrix[n], nu::real, LSigma::matrix[n,n])::real

    lognormal_rng(loc::real, scale::real)::real
    student_t_rng(nu::real, loc::real, scale::real)::real
    multi_normal_rng(loc::vector[n], args...)::vector[n]
    multi_normal_cholesky_rng(loc::vector[n], scale)::vector[n]
    multi_student_t_rng(nu::real, loc::vector[n], scale)::vector[n]
    multi_student_t_cholesky_rng(nu::real, loc::vector[n], scale)::vector[n]
    wishart_rng(nu::real, Sigma::matrix[n,n])::matrix[n,n]
    inv_wishart_rng(nu::real, Sigma::matrix[n,n])::matrix[n,n]
    wishart_cholesky_rng(nu::real, L::matrix[n,n])::matrix[n,n]
    inv_wishart_cholesky_rng(nu::real, L::matrix[n,n])::matrix[n,n]
    bernoulli_rng(::vector[n])::int[n]
    bernoulli_logit_rng(::real)::int
    bernoulli_logit_rng(::vector[n])::int[n]
    bernoulli_logit_glm_rng(X::matrix[m,n], alpha, beta)::int[m]
    "Draw one Bernoulli response per design row with log odds alpha + X*beta; an empty design gives an empty result."
    @stanonly bernoulli_logit_glm_rng(X::matrix[m,n], alpha::real, beta) = bernoulli_logit_glm_rng(X, rep_vector(alpha, m), beta)
    # `bernoulli_logit_glm_rng` above is the ONLY `*_glm_rng` Stan Math ships
    # (checked against `stanc --dump-stan-math-signatures`, 2.39.0). Declaring
    # the other three GLM families' rngs as native would emit calls stanc
    # rejects, so define them as SB functions over the linear predictor
    # `alpha + X * beta` — the same lowering `binomial_logit_rng` gets below.
    # Empty-segment guard (todo 19n8abc): a 0-row `X` with a scalar `sigma` /
    # `phi` replays the 2-arg-loop segfault, so the lowered plain forms
    # early-return exactly like their sized-token overloads below.
    "Draw one normal response per design row with mean alpha + X*beta; an empty design gives an empty result."
    @stanonly normal_id_glm_rng(X::matrix[m,n], alpha::real, beta, sigma)::vector[m] = if m == 0
        rv::vector[m]
        rv
    else
        to_vector(normal_rng(rep_vector(alpha, m) + X * beta, sigma))
    end
    "Draw one normal response per design row with mean alpha + X*beta; an empty design gives an empty result."
    @stanonly normal_id_glm_rng(X::matrix[m,n], alpha::vector[m], beta, sigma)::vector[m] = if m == 0
        rv::vector[m]
        rv
    else
        to_vector(normal_rng(alpha + X * beta, sigma))
    end
    "Draw one Poisson response per design row with log mean alpha + X*beta; an empty design gives an empty result."
    @stanonly poisson_log_glm_rng(X::matrix[m,n], alpha::real, beta)::int[m] = if m == 0
        rv::int[m]
        rv
    else
        poisson_log_rng(rep_vector(alpha, m) + X * beta)
    end
    "Draw one Poisson response per design row with log mean alpha + X*beta; an empty design gives an empty result."
    @stanonly poisson_log_glm_rng(X::matrix[m,n], alpha::vector[m], beta)::int[m] = if m == 0
        rv::int[m]
        rv
    else
        poisson_log_rng(alpha + X * beta)
    end
    "Draw one negative-binomial response per design row with log mean alpha + X*beta; an empty design gives an empty result."
    @stanonly neg_binomial_2_log_glm_rng(X::matrix[m,n], alpha::real, beta, phi)::int[m] = if m == 0
        rv::int[m]
        rv
    else
        neg_binomial_2_log_rng(rep_vector(alpha, m) + X * beta, phi)
    end
    "Draw one negative-binomial response per design row with log mean alpha + X*beta; an empty design gives an empty result."
    @stanonly neg_binomial_2_log_glm_rng(X::matrix[m,n], alpha::vector[m], beta, phi)::int[m] = if m == 0
        rv::int[m]
        rv
    else
        neg_binomial_2_log_rng(alpha + X * beta, phi)
    end
    beta_rng(args...)::real
    binomial_rng(args...)::int
    # Stan Math ships `binomial_logit_lpmf` but NO `binomial_logit_rng` in any
    # signature (stanc 2.39 `--dump-stan-math-signatures`), so a native
    # declaration here emits a call stanc rejects ("not implemented for
    # distribution binomial_logit"). Every form lowers to `binomial_rng` over
    # `inv_logit(eta)`, as the sized-token overloads further down do. The scalar
    # form is the draw of a scalar observation (snag sbbrmi-on-a-brm-234397df):
    # `y[i] ~ binomial_logit(n[i], eta)` in a plate cell, or a scalar `y`.
    # Empty-segment guard (todo 19n8abc): a scalar beside an empty container is
    # expanded to the container's length, so no native call mixes the two.
    "Draw one binomial count with N trials and log odds eta."
    @stanonly binomial_logit_rng(N::int, eta::real)::int = binomial_rng(N, inv_logit(eta))
    "Draw one binomial count per trial count, each with the matching log odds."
    @stanonly binomial_logit_rng(N::int[m], eta::vector[m])::int[m] = binomial_rng(N, inv_logit(eta))
    "Draw one binomial count per log odds, all with the same N trials."
    @stanonly binomial_logit_rng(N::int, eta::vector[m])::int[m] = binomial_rng(rep_array(N, m), inv_logit(eta))
    "Draw one binomial count per trial count, all with the same log odds eta."
    @stanonly binomial_logit_rng(N::int[m], eta::real)::int[m] = binomial_rng(N, rep_vector(inv_logit(eta), m))
    "Reuse a scalar unchanged at every position of an elementwise broadcast."
    @juliacompat broadcasted_getindex(x, i) = x
    "Return the number of calls that a dotted call makes, after checking that its containers have the same length."
    @juliacompat dotted_call_count(n::int, m::int)::int = begin
        @stan_assert n == m "dotted call: the containers have different lengths. f.(a, b) calls f once with each pair of elements, so a and b must have the same number of them."
        n
    end
    "Return the entries of a matrix argument of a dotted call column by column, after checking that it has m rows and n columns."
    @juliacompat dotted_entries(x::matrix[r, c], m::int, n::int)::vector[m * n] = begin
        @stan_assert r == m && c == n "dotted call: the matrices have different shapes, or one that `c ? A : B` or a function gives has not the shape that StanBlocks expects. f.(A, B) calls f once with each pair of entries, so A and B must have the same number of rows and of columns."
        to_vector(x)
    end
    "Read element i of a container used in elementwise broadcasting."
    @juliacompat broadcasted_getindex(x::anything[m], i) = x[i]
    # `jbroadcasted(f, args...)` is a TRACE-LEVEL construct (custom tracetype +
    # fundef below, not a fixed-arity @deffun): arbitrary arity, any array-arg
    # positions, and an INFERRED output container (int element → array[] int,
    # real element → vector[n]). Its Stan function is generated per call shape.
    @stanonly begin
    # Empty-segment guard (todo 19n8abc): same scalar-`1` mix as the
    # `std_normal_rng` sized overloads below — `n == 0` returns the empty draw.
    "Draw n independent standard normal values as a vector; n = 0 returns an empty vector."
    vector_std_normal_rng(n::int)::vector[n] = if n == 0
        rv::vector[n]
        rv
    else
        to_vector(normal_rng(rep_vector(0, n), 1))
    end
    # Sized-token rng overloads are generated via `@eval @deffun` loops below
    # (after the block closes). See comment at the @eval block.
    "Return one normalized bernoulli log probability per observation, retaining shared distribution parameters."
    bernoulli_lpmfs(args...) = bernoulli_lpmf(args...)
    "Return one normalized bernoulli log probability per observation, retaining shared distribution parameters."
    bernoulli_lpmfs(obs::anything[n], args...) = jbroadcasted(bernoulli_lpmfs, obs, args...)
    "Return one normalized bernoulli logit log probability per observation, retaining shared distribution parameters."
    bernoulli_logit_lpmfs(args...) = bernoulli_logit_lpmf(args...)
    "Return one normalized bernoulli logit log probability per observation, retaining shared distribution parameters."
    bernoulli_logit_lpmfs(obs::anything[n], args...) = jbroadcasted(bernoulli_logit_lpmfs, obs, args...)
    "Return one Bernoulli log probability per design row with log odds alpha + X[i, :]*beta."
    bernoulli_logit_glm_lpmfs(y::int[n], X::matrix[n,k], alpha, beta) = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = bernoulli_logit_lpmf(y[i], alpha + X[i, :] * beta)
        end
        rv
    end
    "Return one normal log probability per design row with mean alpha + X[i, :]*beta."
    normal_id_glm_lpdfs(y::anything[n], X::matrix[n,k], alpha, beta, sigma) = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = normal_lpdf(y[i], alpha + X[i, :] * beta, sigma)
        end
        rv
    end
    "Return one Poisson log probability per design row with log mean alpha + X[i, :]*beta."
    poisson_log_glm_lpmfs(y::int[n], X::matrix[n,k], alpha, beta) = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = poisson_log_lpmf(y[i], alpha + X[i, :] * beta)
        end
        rv
    end
    "Return one negative-binomial log probability per design row with log mean alpha + X[i, :]*beta."
    neg_binomial_2_log_glm_lpmfs(y::int[n], X::matrix[n,k], alpha, beta, phi) = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = neg_binomial_2_lpmf(y[i], exp(alpha + X[i, :] * beta), phi)
        end
        rv
    end
    "Return one normalized binomial log probability per observation, retaining shared distribution parameters."
    binomial_lpmfs(args...) = binomial_lpmf(args...)
    "Return one normalized binomial log probability per observation, retaining shared distribution parameters."
    binomial_lpmfs(y::int[n], args...) = jbroadcasted(binomial_lpmfs, y, args...)
    "Return one normalized binomial logit log probability per observation, retaining shared distribution parameters."
    binomial_logit_lpmfs(args...) = binomial_logit_lpmf(args...)
    "Return one normalized binomial logit log probability per observation, retaining shared distribution parameters."
    binomial_logit_lpmfs(y::int[n], args...) = jbroadcasted(binomial_logit_lpmfs, y, args...)
    # Stan's native multinomial density omits the total count N because it is
    # recoverable as sum(obs), while multinomial_rng requires N. SLIC's auto-GQ
    # contract forwards exactly the density-family arguments, so expose an
    # explicit-N overload that keeps density and predictive calls symmetric.
    # The batched form is one composition per row and produces one pointwise
    # likelihood value / predictive draw per row.
    "Return the normalized multinomial log probability per count composition, checking each supplied total against its observed sum."
    @lhs multinomial_lpmf(obs::int[K], probs::vector[K], N::int)::real = begin
        if sum(obs) != N
            reject("multinomial: explicit N must equal sum(obs)")
        end
        multinomial_lpmf(obs, probs)
    end
    "Return one normalized multinomial log probability per count composition, checking each supplied total against its observed sum."
    multinomial_lpmfs(obs::int[K], probs::vector[K], N::int)::real =
        multinomial_lpmf(obs, probs, N)
    "Sum normalized multinomial log probability per count composition, checking each supplied total against its observed sum."
    @lhs multinomial_lpmf(obs::int[n,K], probs::vector[K], row_N::int[n])::real =
        sum(multinomial_lpmfs(obs, probs, row_N))
    "Return one normalized multinomial log probability per count composition, checking each supplied total against its observed sum."
    multinomial_lpmfs(obs::int[n,K], probs::vector[K], row_N::int[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = multinomial_lpmf(obs[i, :], probs, row_N[i])
        end
        rv
    end
    # Single draw sized by the one container (`N` is a count, not a vectorized
    # arg); the row form is an explicit loop — both outside the guarded class
    # (audit todo 19n8abc).
    "Draw multinomial count compositions with the supplied total count for each observation."
    multinomial_rng(int[K], probs::vector[K], N::int)::int[K] =
        multinomial_rng(probs, N)
    "Draw multinomial count compositions with the supplied total count for each observation."
    multinomial_rng(int[n,K], probs::vector[K], row_N::int[n])::int[n,K] = begin
        rv::int[n,K]
        for i in 1:n
            rv[i, :] = multinomial_rng(probs, row_N[i])
        end
        rv
    end
    # Dirichlet-multinomial has multinomial's asymmetry (Stan's density reads
    # N as sum(obs), its RNG needs N), so it takes the same explicit-N contract
    # and the same single / shared-alpha row-batched forms. `alpha` is the
    # strictly positive concentration vector; Stan Math rejects a zero or
    # non-finite entry. The `_lpmf` calls are Stan's normalised density, so the
    # pointwise twin carries the multinomial coefficient and Gamma terms. Both
    # RNG forms sit outside the empty-segment guarded class, as multinomial's
    # do (audit todo 19n8abc).
    "Return the normalized Dirichlet-multinomial log probability per count composition, checking each supplied total against its observed sum."
    @lhs dirichlet_multinomial_lpmf(obs::int[K], alpha::vector[K], N::int)::real = begin
        if sum(obs) != N
            reject("dirichlet_multinomial: explicit N must equal sum(obs)")
        end
        dirichlet_multinomial_lpmf(obs, alpha)
    end
    "Return one normalized Dirichlet-multinomial log probability per count composition, checking each supplied total against its observed sum."
    dirichlet_multinomial_lpmfs(obs::int[K], alpha::vector[K], N::int)::real =
        dirichlet_multinomial_lpmf(obs, alpha, N)
    "Sum normalized Dirichlet-multinomial log probability per count composition, checking each supplied total against its observed sum."
    @lhs dirichlet_multinomial_lpmf(obs::int[n,K], alpha::vector[K], row_N::int[n])::real =
        sum(dirichlet_multinomial_lpmfs(obs, alpha, row_N))
    "Return one normalized Dirichlet-multinomial log probability per count composition, checking each supplied total against its observed sum."
    dirichlet_multinomial_lpmfs(obs::int[n,K], alpha::vector[K], row_N::int[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = dirichlet_multinomial_lpmf(obs[i, :], alpha, row_N[i])
        end
        rv
    end
    "Draw dirichlet multinomial count compositions with the supplied total count for each observation."
    dirichlet_multinomial_rng(int[K], alpha::vector[K], N::int)::int[K] =
        dirichlet_multinomial_rng(alpha, N)
    "Draw dirichlet multinomial count compositions with the supplied total count for each observation."
    dirichlet_multinomial_rng(int[n,K], alpha::vector[K], row_N::int[n])::int[n,K] = begin
        rv::int[n,K]
        for i in 1:n
            rv[i, :] = dirichlet_multinomial_rng(alpha, row_N[i])
        end
        rv
    end
    # A vector-valued plate cell is collected as matrix[k, n], one observation
    # per column. Stan's categorical-logit primitive accepts only one vector of
    # logits at a time, so provide the density and pointwise companions for the
    # public matrix form explicitly instead of relying on row-wise broadcasting.
    "Sum categorical log probabilities, using column i of eta as the logits for observation i."
    categorical_logit_lpmf(y::int[n], eta::matrix[k,n])::real = begin
        rv = 0.0
        for i in 1:n
            rv += categorical_logit_lpmf(y[i], eta[:, i])
        end
        rv
    end
    "Return one categorical log probability per observation, using its own column of logits."
    categorical_logit_lpmfs(y::int[n], eta::matrix[k,n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = categorical_logit_lpmf(y[i], eta[:, i])
        end
        rv
    end
    # Shared-simplex form: n draws against one probability vector (e.g.
    # `s ~ dirichlet(…); y::int[n] ~ categorical(s)`). The scalar fallback
    # carries the REQUIRED `::real` (as the joint families' `_lpdfs` do): the singular
    # `categorical_lpmf(args...)` stub is itself unannotated (snag
    # sbbrmi-of-s-diri-78c6f9e7).
    "Return one normalized categorical log probability per observation, retaining shared distribution parameters."
    categorical_lpmfs(args...)::real = categorical_lpmf(args...)
    "Return one normalized categorical log probability per observation, retaining shared distribution parameters."
    categorical_lpmfs(y::int[n], p::vector[k])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = categorical_lpmf(y[i], p)
        end
        rv
    end
    # Explicit-size spelling of the array density below; the sizes are implied by
    # `L` itself, so it delegates.
    "Evaluate the LKJ Cholesky-factor log density; the explicit size arguments describe the factor array."
    @lhs lkj_corr_cholesky_lpdf(L::cholesky_factor_corr[m,n], x::real, m::int, n::int)::real =
        lkj_corr_cholesky_lpdf(L, x)
    # A CONSTRAINED-MATRIX element (`cholesky_factor_corr[K]`, e.g. a per-stratum
    # plate cell, snag stanblocks-plate-248f67d3) is itself ndim-1, so the
    # `anything[n]` broadcast form below would steal the fetch from the scalar
    # fallback and then broadcast over the constraint size — peeling the matrix
    # to `anything`. Route the element to the density DIRECTLY: more specific
    # center, same arity, so the ndim-2 whole-array broadcast is untouched.
    "Return the lkj corr cholesky log density for each whole multivariate observation, without splitting its coordinates."
    lkj_corr_cholesky_lpdfs(L::cholesky_factor_corr[m], x::real)::real = lkj_corr_cholesky_lpdf(L, x)
    "Return the lkj corr cholesky log density for each whole multivariate observation, without splitting its coordinates."
    lkj_corr_cholesky_lpdfs(L::anything[n], x) = jbroadcasted(lkj_corr_cholesky_lpdfs, L, x)
    "Return one normalized ordered logistic log probability per observation, retaining shared distribution parameters."
    ordered_logistic_lpmfs(args...) = ordered_logistic_lpmf(args...)
    "Return one normalized ordered logistic log probability per observation, retaining shared distribution parameters."
    ordered_logistic_lpmfs(y::int[n], eta::vector[n], c::vector[m]) = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = ordered_logistic_lpmf(y[i], eta[i], c)
        end
        rv
    end
    "Draw one ordered-logistic category per predictor using the shared cutpoints."
    ordered_logistic_rng(eta::vector[n], c::vector[m])::int[n] = begin
        rv::int[n]
        for i in 1:n
            rv[i] = ordered_logistic_rng(eta[i], c)
        end
        rv
    end
    # Token form delegates to the explicit-loop form above — no guard (todo 19n8abc).
    "Draw one ordered-logistic category per predictor using the shared cutpoints."
    ordered_logistic_rng(int[n], eta::vector[n], c::vector[m])::int[n] = ordered_logistic_rng(eta, c)
    # One scalar predictor shared by n observations (`y ~ ordered_logistic(0, c)`,
    # an intercept-only ordinal model). Stan takes a scalar predictor only beside a
    # scalar outcome: it has no `ordered_logistic_lpmf(array[] int, real, vector)`,
    # unlike `ordered_probit_lpmf`, and no vectorized rng at all. So the density
    # needs an overload as much as the two generated-quantities companions do; the
    # draw alone transpiles into a program stanc rejects (snag
    # `transpiling-a-br-4ceb7247`). All three repeat the predictor and reuse the
    # vector forms, whose loops run zero times on empty data. No `@lhs`: an untyped
    # fresh `z ~ ordered_logistic(eta, c)` stays one category.
    "Sum the ordered logistic log probabilities of observations that share one scalar predictor."
    ordered_logistic_lpmf(y::int[n], eta::real, c::vector[m])::real =
        ordered_logistic_lpmf(y, rep_vector(eta, n), c)
    "Return one normalized ordered logistic log probability per observation, with one scalar predictor shared by all."
    ordered_logistic_lpmfs(y::int[n], eta::real, c::vector[m])::vector[n] =
        ordered_logistic_lpmfs(y, rep_vector(eta, n), c)
    "Draw n independent ordered-logistic categories that share one scalar predictor and the cutpoints."
    ordered_logistic_rng(int[n], eta::real, c::vector[m])::int[n] =
        ordered_logistic_rng(rep_vector(eta, n), c)
    # Single native arg — same immunity as the 1-arg loops (todo 19n8abc):
    # no `n == 0` guard. The `to_vector` is load-bearing: the vectorized
    # native returns `array[] real`, so without it stanc rejects the helper
    # (snag replaying-a-zero-ab1b204c).
    "Draw n independent exponential values with the common rate and return a vector."
    vector_exponential_rng(rate::real, n::int)::vector[n] = to_vector(exponential_rng(rep_vector(rate, n)))
    end
    # Stan's `lkj_corr_cholesky_rng(int K, real eta)` returns a K×K Cholesky
    # factor. WITHOUT the `::matrix[n,n]` the tracetype is `anything`, so the
    # auto-GQ redraw of a cv-tainted `L::cholesky_factor_corr[K] ~
    # lkj_corr_cholesky(eta)` blew up in `stan_code` with
    # `tracetype not defined for L::anything = lkj_corr_cholesky_rng(...)`
    # (snag build-a-declarat-ab2d2471; the trap was already recorded in the
    # primer's cv section). `matrix` — not `cholesky_factor_corr` — matches the
    # `dirichlet_rng`/`simplex` precedent: a gq redraw declares the natural
    # unconstrained container, not the constrained parameter type.
    lkj_corr_cholesky_rng(n::int, eta::real)::matrix[n,n]
    # Plain-corr twin of the above: same int-dimension native, unconstrained
    # matrix draw (the `matrix`, not `corr_matrix`, precedent stands).
    lkj_corr_rng(n::int, eta::real)::matrix[n,n]

    # Scalar log-CDF companion signatures used by distribution HOFs. The
    # `@builtin_module` manifest declares names for every probability family,
    # including families for which Stan has no CDF. Only this Stan-supported
    # set is admitted by the capability gate in lpxf_builtin.jl.
    normal_cdf(args...)
    std_normal_lcdf(args...)
    std_normal_lccdf(args...)
    normal_lcdf(args...)
    normal_lccdf(args...)
    # Numerically stable erfc reformulation of the normal log-CDF/CCDF, selected
    # for the `normal` family by `logcdf_expr`/`logccdf_expr` (lpxf_builtin.jl) so
    # every `censored`/`truncated`/`interval_censored(normal, …)` tail mass emits
    # these instead of Stan's native companions. Stan Math's own
    # `normal_lcdf`/`normal_lccdf` reverse-mode AD rules are inaccurate (~1e-6 vs
    # ~1e-14 finite-difference truth) in the practical regime, and `normal_lccdf`
    # diverges (value -Inf, gradient +Inf) past ~9σ where the erfc form is still
    # correct to ~37σ. `log(0.5·erfc(∓z/√2))` (z = (x-loc)/scale) autodiffs
    # through exact-derivative primitives (`erfc`, `log`). See snag
    # censored-normal-410c4e35 for the isolated-kernel measurement. The normal
    # and exponentially modified normal helpers below are `@juliacompat`: their
    # Julia methods evaluate the same expressions, with `erfc` from
    # SpecialFunctions (functions.jl), so a Julia caller (an RK observation law)
    # gets the law the emitted Stan computes.
    #
    # Past ~37.6σ the erfc form breaks: `erfc` goes subnormal (gradient ±Inf),
    # then underflows to 0 (value -Inf, gradient 0·Inf = NaN). A NaN gradient
    # survives a `log_sum_exp` whose other term is finite, so a censored mixture
    # rejects every start (snag fit-a-left-censo-942540f9). Beyond 35σ the
    # helpers therefore switch to `std_normal_lcdf_tail`, the asymptotic
    # Mills-ratio expansion log Φ(z) = -z²/2 - log(-z) - log(2π)/2 + log1p(S),
    # S = Σₖ₌₁⁶ (-1)ᵏ(2k-1)!!/z²ᵏ, again built from exact-derivative primitives.
    # At |z| ≥ 35 the first omitted term is < 3.3e-17, so value and gradient sit
    # at the double-precision floor (within 1.6e-16 relative of a 512-bit
    # reference, out to 1e8σ). Stan's native `std_normal_lcdf` is no substitute: its
    # deep-tail gradient is off by 7e-6 at 40σ and 4e-4 at 60σ (BridgeStan
    # 2.9.0). The ternary evaluates only the selected branch, so no underflowed
    # erfc node reaches the AD tape; for |z| ≤ 35 the erfc branch is unchanged.
    #
    # The expansion is kept in its scaled form `log Φ(z) + z²/2` =
    # log(erfcx(-z/√2)/2) (`std_normal_scaled_lcdf_tail`), so a caller that
    # adds `z²/2` back never forms the large opposite-signed pair
    # `-z²/2 + z²/2`. `std_normal_scaled_lcdf` is that scaled log-CDF for all z
    # (erfc form within 35σ, absolute error ≲ 1.4e-13 there).
    #
    # Stan Math 5.3.0/5.4.0 `exp_mod_normal_lpdf` and `skew_normal_lpdf` take
    # `log(erfc(r))` directly, so past r ≈ 26.5 the value is -Inf and the
    # gradient NaN (exp_mod_normal: 0/0) or -Inf (skew_normal). The `_stable`
    # densities below are the same normalized laws written through the stable
    # normal log-CDF: exp_mod_normal(y | μ, σ, λ) = log λ + λ(μ - y) + λ²σ²/2 +
    # log Φ(z), z = (y - μ)/σ - λσ, taken for z < 0 as
    # log λ - ((y - μ)/σ)²/2 + [log Φ(z) + z²/2], which drops the λ(μ - y) +
    # λ²σ²/2 versus -z²/2 cancellation at large λσ; skew_normal(y | ξ, ω, α) =
    # log 2 + normal_lpdf(y | ξ, ω) + log Φ(α(y - ξ)/ω). snag
    # ap3-native-skew-db722fb4; upstream stan-dev/math#3406.
    #
    # `exp_mod_normal_lpdf_standardized(u, log_sigma, log_lambda)` is the same
    # exp_mod_normal law, log p(y | μ, σ, λ), from u = (y - μ)/σ, log σ and
    # log λ, so it stays finite when σ or τ = λσ exceeds Float64 (snag
    # evaluate-the-unc-30e61f31). With log τ = log σ + log λ and r = u/τ the
    # law is log λ - u²/2 + [log Φ(u - τ) + (u - τ)²/2]. For log τ > 20 and
    # r < 1/2, |u - τ| > e²⁰/2, and the bracket's Mills expansion
    # -log(τ - u) - log(2π)/2 + log1p(S), S = -1/(u - τ)² + …, has
    # |S| < 1.7e-17. With log(τ - u) = log τ + log1p(-r) the law is then
    # -log σ - log(2π)/2 - u²/2 - log1p(-r), with S dropped: τ is never formed
    # and no two large terms cancel. Otherwise τ = exp(log τ) is finite
    # (at most e^709) and `exp_mod_normal_standardized_core` evaluates the
    # scaled form, the one `exp_mod_normal_lpdf_stable` evaluates with τ = λσ.
    # r ≥ 1/2 with log τ > 709 means u > 4e307, where the log density is below
    # -8e614, so -Inf. Each branch is a ternary, so exp(log τ) is never formed
    # where it overflows: Stan's reverse pass runs every node on the tape, and
    # an unused node with an infinite partial still adds 0·∞ = NaN.
    #
    # At u = +∞ the density's limit is -Inf for every τ > 0, and the scaled
    # form returns it directly: once τ = exp(log τ) underflows to 0 (log τ
    # below about -745), τ(τ/2 - u) would be 0·(-∞) = NaN (snag
    # emg-standardized-3a08ab62, an overflowed residual in a downstream SMC).
    # u = -∞ already reaches -Inf through the z < -35 branch.
    @juliacompat begin
    "Approximate log Phi(z) + z^2/2 in the far negative normal tail using the Mills expansion."
    std_normal_scaled_lcdf_tail(z::real)::real = begin
        w = inv(square(z))
        -log(-z) - 0.9189385332046728 +
            log1p(w * (-1 + w * (3 + w * (-15 + w * (105 + w * (-945 + w * 10395))))))
    end
    "Approximate log Phi(z) in the far negative normal tail without underflowing the probability."
    std_normal_lcdf_tail(z::real)::real = -0.5 * square(z) + std_normal_scaled_lcdf_tail(z)
    "Compute log Phi(z) + z^2/2, using a tail expansion when z is below -35."
    std_normal_scaled_lcdf(z::real)::real =
        z < -35 ? std_normal_scaled_lcdf_tail(z) :
            log(erfc(-z / sqrt(2.))) - log(2.) + 0.5 * square(z)
    # On the side holding more than half the mass, log1m of the small
    # complement keeps the log-probability accurate relative to its own size as
    # it approaches 0 (log(erfc(·)) - log 2 is only absolutely accurate there,
    # so log1m_exp of it lost all digits once the mass was within 1e-16 of 1;
    # snag bounded-lognorma-c225e536).
    # An infinite bound is answered before (x - loc)/scale is formed, as for
    # Student-t: that node's scale-partial -(x - loc)/scale² is infinite there,
    # and Stan's reverse pass multiplies it by a zero adjoint, 0·∞ = NaN, so
    # an interval's -∞ end or a truncation's ±∞ data bound had a NaN gradient
    # with the right value (todo 0x8rwg0).
    "Compute log P(Y <= x) for a normal distribution, preserving small tail probabilities and handling infinite bounds directly."
    normal_lcdf_stable(x::real, loc::real, scale::real)::real =
        is_inf(x) ? (x < 0 ? negative_infinity() : 0.) :
        ((x - loc) / scale < -35 ? std_normal_lcdf_tail((x - loc) / scale) :
            ((x - loc) / scale <= 0 ? log(erfc(-(x - loc) / (scale * sqrt(2.)))) - log(2.) :
                log1m(0.5 * erfc((x - loc) / (scale * sqrt(2.))))))
    "Compute log P(Y > x) for a normal distribution, preserving small tail probabilities and handling infinite bounds directly."
    normal_lccdf_stable(x::real, loc::real, scale::real)::real =
        is_inf(x) ? (x > 0 ? negative_infinity() : 0.) :
        ((x - loc) / scale > 35 ? std_normal_lcdf_tail((loc - x) / scale) :
            ((x - loc) / scale >= 0 ? log(erfc((x - loc) / (scale * sqrt(2.)))) - log(2.) :
                log1m(0.5 * erfc(-(x - loc) / (scale * sqrt(2.))))))
    # The two z < 0 branches are `std_normal_scaled_lcdf(z)`'s, written out with
    # the same arithmetic: a call to an `_lcdf`-named function has no Julia
    # method (the `@juliacompat` family-name rule), so `std_normal_scaled_lcdf`
    # itself stays Stan-only in this group.
    "Evaluate the exponentially modified normal log density from u = (y - mu)/sigma and tau = lambda*sigma without cancelling large quadratic terms."
    exp_mod_normal_standardized_core(u::real, log_lambda::real, tau::real)::real = begin
        z = u - tau
        z < -35 ? log_lambda - 0.5 * square(u) + std_normal_scaled_lcdf_tail(z) :
            (z < 0 ? log_lambda - 0.5 * square(u) + (normal_lcdf_stable(z, 0., 1.) + 0.5 * square(z)) :
                (is_inf(u) ? negative_infinity() :
                    log_lambda + tau * (0.5 * tau - u) + normal_lcdf_stable(z, 0., 1.)))
    end
    "Evaluate the exponentially modified normal log density using a scaled normal tail to avoid underflow and cancellation."
    exp_mod_normal_lpdf_stable(y::real, mu::real, sigma::real, lambda::real)::real =
        exp_mod_normal_standardized_core((y - mu) / sigma, log(lambda), lambda * sigma)
    "Evaluate the exponentially modified normal log density from a standardized residual, log scale and log rate, including extreme scale-rate products."
    exp_mod_normal_lpdf_standardized(u::real, log_sigma::real, log_lambda::real)::real = begin
        log_tau = log_sigma + log_lambda
        r = log_tau > 20 ? u * exp(-log_tau) : 1.
        r < 0.5 ? -log_sigma - 0.9189385332046728 - 0.5 * square(u) - log1p(-r) :
            (log_tau > 709 ? negative_infinity() :
                exp_mod_normal_standardized_core(u, log_lambda, exp(log_tau)))
    end
    # -0.2257913526447274 = log(2) - log(2π)/2. At an infinite z the limit is
    # -Inf for every α, answered before α·z, which is 0·∞ = NaN at α = 0.
    "Evaluate the skew-normal log density using a stable normal log CDF; an infinite standardized residual has log density -infinity."
    skew_normal_lpdf_stable(y::real, xi::real, omega::real, alpha::real)::real = begin
        z = (y - xi) / omega
        is_inf(z) ? negative_infinity() :
            -0.5 * square(z) - log(omega) - 0.2257913526447274 + normal_lcdf_stable(alpha * z, 0., 1.)
    end
    # Laplace's continued fraction for the reciprocal Mills ratio,
    # φ(x)/Φ(-x) = x + 1/(x + 2/(x + 3/(x + …))), x ≥ 2. 8 + 400/x² terms of the
    # backward recurrence reach 2e-16 (measured for x ≥ 1.5). `_excess` is the
    # part after x, so φ(x)/Φ(-x) - x is formed without cancellation.
    "Choose the continued-fraction depth so (depth - 8)*x^2 is at least 400."
    std_normal_inv_mills_cf_depth(x::real)::int = begin
        n = 8
        while (n - 8) * square(x) < 400
            n = n + 1
        end
        n
    end
    "Compute phi(x)/Phi(-x) - x by a backward continued fraction, avoiding subtraction of nearly equal terms."
    std_normal_inv_mills_cf_excess(x::real)::real = begin
        t = 0.
        k = std_normal_inv_mills_cf_depth(x)
        while k > 0
            t = 1 / (x + (k + 1) * t)
            k = k - 1
        end
        t
    end
    "Compute phi(x)/Phi(-x) by Laplace's continued fraction in the positive tail."
    std_normal_inv_mills_cf(x::real)::real = x + std_normal_inv_mills_cf_excess(x)
    # log Φ(c) + c²/2 to a few ulps of its own size; -0.918… = -log(2π)/2.
    "Compute log Phi(c) + c^2/2 with a continued fraction in the negative tail."
    std_normal_scaled_lcdf_mills(c::real)::real =
        c <= -2 ? -log(std_normal_inv_mills_cf(-c)) - 0.9189385332046728 :
            (c < 0 ? log(erfc(-c / sqrt(2.))) - log(2.) + 0.5 * square(c) :
                log1m(0.5 * erfc(c / sqrt(2.))) + 0.5 * square(c))
    # The inverse Mills ratio φ(c)/Φ(c); 0.797… = √(2/π).
    "Compute the inverse Mills ratio phi(c)/Phi(c), using a continued fraction in the negative tail."
    std_normal_inv_mills(c::real)::real =
        c <= -2 ? std_normal_inv_mills_cf(-c) :
            0.7978845608028654 * exp(-0.5 * square(c)) / erfc(-c / sqrt(2.))
    # S'(c) for S(c) = log Φ(c) + c²/2: φ(c)/Φ(c) + c, positive and increasing,
    # without the cancellation of φ(c)/Φ(c) ≈ -c for c ≪ 0.
    "Compute the positive derivative phi(c)/Phi(c) + c without negative-tail cancellation."
    std_normal_scaled_lcdf_slope(c::real)::real =
        c <= -2 ? std_normal_inv_mills_cf_excess(-c) : std_normal_inv_mills(c) + c

    # Stable log CDF / CCDF / interval mass of the exponentially modified normal
    # (snag odl-native-and-s-929bc7d0). Stan Math 5.3.0's `exp_mod_normal_lcdf`
    # rounds 1 + erf((z - λσ)/√2) to 0 once z - λσ < -8.3, so its CDF collapses to
    # Φ(z) (13 % off in the log at λσ = 10); it forms exp(λ²σ²/2) (NaN past
    # λσ ≈ 37.7) and subtracts two nearly equal terms in the lower tail.
    #
    # Standardized, U = (Y - μ)/σ = Z + E with Z ~ N(0, 1), E ~ Exp(τ), τ = λσ:
    #   1 - F(u) = Q(u) + φ(u)Φ(u - τ)/φ(u - τ)      (two positive terms; below
    #              the median, where it is near 1, log1m_exp of log F instead)
    #   log F(u) = log Φ(u) + log1m_exp(-D),  D = S(u) - S(u - τ) = ∫_{u-τ}^{u} S'(x) dx,
    # S(c) = log Φ(c) + c²/2 as above. log φ(u)Φ(u - τ)/φ(u - τ) is
    # `exp_mod_normal_standardized_core(u, 0., τ)`, the density's own term, so
    # exp(τ²/2) is never formed. D is small where E dominates (small τ) or deep
    # in the lower tail (|u| ≫ τ); there it is an 8-point Gauss–Legendre rule
    # on S' (positive, increasing). S' varies on scale max(1, |x|) below 0, but
    # above it S' = x + φ(x)/Φ(x), whose second term decays on scale 1/x, so the
    # rule spans at most 0.5·max(1, -u) for u ≤ 0 and 0.5/max(1, u) above.
    # Elsewhere D is the difference, without cancellation there: for u ≥ τ it
    # is τ(u - τ/2) + log Φ(u) - log Φ(u - τ), both near 0. For log τ > 709,
    # where τ is not representable, S(u - τ) = -log(τ - u) - log(2π)/2 to below
    # 1e-600. For log τ < -709, where τ is subnormal or 0, D = τ S'(u) to a
    # relative τ/S'(u) · max S'' (below 1e-300 over every double u), so
    # log D = log τ + log S'(u) and log(1 - e^(-D)) = log D - D/2 + … is log D
    # to 2e-18 once log D < -40. Above that S'(u) > e^669 and log τ > -750, so
    # D = e^(log τ + 700) · (S'(u)·e^-700), whose first exponent is exact (it is
    # within a factor 2 of 700) and whose factors are normal doubles; e^(log D)
    # would carry log S'(u)'s rounding, ~1e-13 at 709, into D. 9.859…e-305 =
    # e^-700. F is then τ(uΦ(u) + φ(u)) to first order, the
    # mass of the exponential's first stretch; with τ formed, D was 0 and
    # log F -Inf (snag emg-standardized-3a08ab62).
    "Compute S(u) - S(u - tau), where S(x) = log Phi(x) + x^2/2, integrating its derivative when the difference is small."
    exp_mod_normal_std_cdf_gap(u::real, tau::real)::real = begin
        gap = 0.
        if tau <= (u <= 0 ? 0.5 * fmax(1., -u) : 0.5 / fmax(1., u))
            x = [-0.9602898564975363, -0.7966664774136267, -0.525532409916329, -0.1834346424956498,
                 0.1834346424956498, 0.525532409916329, 0.7966664774136267, 0.9602898564975363]
            w = [0.10122853629037626, 0.22238103445337448, 0.31370664587788727, 0.362683783378362,
                 0.362683783378362, 0.31370664587788727, 0.22238103445337448, 0.10122853629037626]
            for i in 1:8
                gap = gap + w[i] * std_normal_scaled_lcdf_slope(u - 0.5 * tau * (1 - x[i]))
            end
            gap = 0.5 * tau * gap
        else
            gap = normal_lcdf_stable(u, 0., 1.) - exp_mod_normal_standardized_core(u, 0., tau)
        end
        gap
    end
    # Both from log τ: τ = exp(log τ) is formed only where it is a normal double.
    # The Mills form for log τ > 709 needs τ - u > τ/2; past u = τ/2, D is at
    # least about τ²/8, beyond Float64, and log F = log Φ(u) (log1p(-u/τ) would
    # leave its domain once u > τ). F ≤ Φ(u), so log F is -Inf where log Φ(u)
    # is (u below about -1.3e154), not -Inf - (-Inf) = NaN; F(+∞) = 1.
    "Compute log P(Z + E <= u), with Z standard normal and E exponential of rate exp(log_tau), retaining extreme-rate limits."
    exp_mod_normal_std_logcdf(u::real, log_tau::real)::real = begin
        lphi = normal_lcdf_stable(u, 0., 1.)
        log_gap = log_tau < -709 && is_inf(u) == 0 ? log_tau + log(std_normal_scaled_lcdf_slope(u)) : 0.
        is_inf(lphi) ? lphi :
            (is_inf(u) ? 0. :
            (log_tau > 709 ?
                (u * exp(-log_tau) < 0.5 ?
                    lphi + log1m_exp(-(std_normal_scaled_lcdf_mills(u) +
                        0.9189385332046728 + log_tau + log1p(-u * exp(-log_tau)))) :
                    lphi) :
                (log_tau < -709 ?
                    lphi + (log_gap < -40 ? log_gap :
                        log1m_exp(-exp(log_tau + 700) * (std_normal_scaled_lcdf_slope(u) * 9.85967654375977e-305))) :
                    lphi + log1m_exp(-exp_mod_normal_std_cdf_gap(u, exp(log_tau))))))
    end
    # The sum Q(u) + φ(u)Φ(u - τ)/φ(u - τ): accurate relative to its own size
    # where it is at most 1/2; below the median it is 1 - F with F formed by
    # cancellation, so there the log CCDF is log1m_exp of the log CDF instead.
    "Compute the log survival probability of a standard normal plus an exponential as a sum of two nonnegative tail terms."
    exp_mod_normal_std_logccdf_sum(u::real, log_tau::real)::real =
        log_tau > 709 ?
            (u * exp(-log_tau) < 0.5 ?
                log_sum_exp(normal_lccdf_stable(u, 0., 1.),
                    -0.5 * square(u) - 0.9189385332046728 - log_tau - log1p(-u * exp(-log_tau))) :
                negative_infinity()) :
            log_sum_exp(normal_lccdf_stable(u, 0., 1.), exp_mod_normal_standardized_core(u, 0., exp(log_tau)))
    "Compute log P(Z + E > u), switching to the complement of the CDF when that preserves relative accuracy."
    exp_mod_normal_std_logccdf(u::real, log_tau::real)::real = begin
        s = exp_mod_normal_std_logccdf_sum(u, log_tau)
        s > -0.6931471805599453 ? log1m_exp(exp_mod_normal_std_logcdf(u, log_tau)) : s
    end
    # Both from one log CDF: below the median the log CCDF is its log1m_exp.
    "Compute the log survival probability, reusing the supplied log CDF lc below the median."
    exp_mod_normal_std_logccdf_given(u::real, log_tau::real, lc::real)::real =
        lc < -0.6931471805599453 ? log1m_exp(lc) : exp_mod_normal_std_logccdf_sum(u, log_tau)
    # An infinite bound is answered before (y - μ)/σ is formed: that node's
    # σ-partial is infinite there (Stan's reverse pass runs every node).
    "Compute log P(Y <= y) for an exponentially modified normal distribution without subtracting nearly equal tail probabilities."
    exp_mod_normal_lcdf_stable(y::real, mu::real, sigma::real, lambda::real)::real =
        is_inf(y) ? (y < 0 ? negative_infinity() : 0.) :
            exp_mod_normal_std_logcdf((y - mu) / sigma, log(lambda) + log(sigma))
    "Compute log P(Y > y) for an exponentially modified normal distribution, handling infinite bounds directly."
    exp_mod_normal_lccdf_stable(y::real, mu::real, sigma::real, lambda::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.) :
            exp_mod_normal_std_logccdf((y - mu) / sigma, log(lambda) + log(sigma))

    # The log mass of (a, b] from the log CDF and CCDF at both ends, taken on
    # the side of the median holding less of it: log(S(a) - S(b)) when a is
    # above the median, log(F(b) - F(a)) when b is below it, else
    # log(1 - F(a) - S(b)). `std_interval_cdf_gap` is the log ratio inside
    # log1m_exp: near 0 the interval holds a fraction of that side's mass the
    # difference cannot resolve (each log CDF is exact to about 1e-16 of its own
    # size), and a family's interval builtin integrates its density instead.
    # When the inner end's log mass on that side is -Inf the whole side is
    # below Float64, so is the interval's: the gap is then -Inf, which makes
    # the mass -Inf, where the difference was -Inf - (-Inf) = NaN (snag
    # emg-standardized-3a08ab62).
    "Choose the log probability ratio for an interval difference from the less cancellation-prone tail."
    std_interval_cdf_gap(la::real, ua::real, lb::real, ub::real)::real =
        ua < la ? (is_inf(ua) ? negative_infinity() : ub - ua) :
            (lb < ub ? (is_inf(lb) ? negative_infinity() : la - lb) : log_sum_exp(la, ub))
    "Recover interval log probability from endpoint log CDFs, log survival probabilities and their selected log ratio."
    std_interval_cdf_lmass(la::real, ua::real, lb::real, ub::real, gap::real)::real =
        ua < la ? ua + log1m_exp(gap) : (lb < ub ? lb + log1m_exp(gap) : log1m_exp(gap))
    # An 8-point Gauss–Legendre rule on [-1, 1] and its log weights: the log mass
    # of (c - h, c + h] is lhw + log_sum_exp(log w + lpdf(c + h·x)), h = exp(lhw).
    "Return the eight Gauss-Legendre quadrature nodes on [-1, 1]."
    std_interval_legendre_nodes()::vector[8] =
        [-0.9602898564975363, -0.7966664774136267, -0.525532409916329, -0.1834346424956498,
         0.1834346424956498, 0.525532409916329, 0.7966664774136267, 0.9602898564975363]
    "Return the logarithms of the eight Gauss-Legendre quadrature weights on [-1, 1]."
    std_interval_legendre_logweights()::vector[8] =
        [-2.290374582723506, -1.5033629969804017, -1.159296978552829, -1.014223944532757,
         -1.014223944532757, -1.159296978552829, -1.5033629969804017, -2.290374582723506]
    # (a, b] in standardized units, with its center c and log half-width lhw
    # (a = c - h, b = c + h, h = exp(lhw)), and log τ.
    "Compute exponentially modified normal log mass on (a, b], integrating the density when endpoint probabilities are too close."
    exp_mod_normal_std_interval_core(a::real, b::real, c::real, lhw::real, log_tau::real)::real = begin
        la = exp_mod_normal_std_logcdf(a, log_tau)
        ua = exp_mod_normal_std_logccdf_given(a, log_tau, la)
        lb = exp_mod_normal_std_logcdf(b, log_tau)
        ub = exp_mod_normal_std_logccdf_given(b, log_tau, lb)
        gap = std_interval_cdf_gap(la, ua, lb, ub)
        out = 0.
        if gap > -0.002
            x = std_interval_legendre_nodes()
            lp::vector[8]
            for i in 1:8
                lp[i] = exp_mod_normal_lpdf_standardized(c + exp(lhw) * x[i], 0., log_tau)
            end
            out = lhw + log_sum_exp(std_interval_legendre_logweights() + lp)
        else
            out = std_interval_cdf_lmass(la, ua, lb, ub, gap)
        end
        out
    end
    # log P(lo < Y ≤ hi). lo == hi is an empty interval (-Inf); lo > hi rejects.
    "Compute log P(lo < Y <= hi) for an exponentially modified normal; equal bounds give -infinity and reversed bounds reject."
    exp_mod_normal_interval_lprob(lo::real, hi::real, mu::real, sigma::real, lambda::real)::real = begin
        if hi < lo
            reject("exp_mod_normal_interval_lprob: lo must not exceed hi")
        end
        lo == hi ? negative_infinity() :
            (is_inf(lo) ? (lo > 0 ? negative_infinity() : exp_mod_normal_lcdf_stable(hi, mu, sigma, lambda)) :
                (is_inf(hi) ? exp_mod_normal_lccdf_stable(lo, mu, sigma, lambda) :
                    exp_mod_normal_std_interval_core((lo - mu) / sigma, (hi - mu) / sigma,
                        (0.5 * lo + 0.5 * hi - mu) / sigma, log(0.5 * hi - 0.5 * lo) - log(sigma),
                        log(lambda) + log(sigma))))
    end
    # The interval (u - h, u + h] of the standardized residual U = (Y - μ)/σ,
    # h = exp(log_half_width), with log σ and log λ: σ, λσ and h are never formed
    # where they leave Float64. Past e^709 the half-width covers every double.
    # Otherwise an infinite center (an overflowed residual) leaves an empty
    # interval, log mass -Inf, answered before c ± h is formed.
    "Compute exponentially modified normal log mass around a standardized center with half-width exp(log_half_width), retaining log scale and log rate."
    exp_mod_normal_interval_lprob_standardized(center::real, log_half_width::real, log_sigma::real,
            log_lambda::real)::real =
        log_half_width > 709 ? 0. :
            (is_inf(center) ? negative_infinity() :
                exp_mod_normal_std_interval_core(center - exp(log_half_width), center + exp(log_half_width),
                    center, log_half_width, log_sigma + log_lambda))

    # Stable log CDF / CCDF / interval mass of the skew-normal (snag
    # odl-native-and-s-929bc7d0). Stan Math 5.3.0's `skew_normal_lcdf` forms
    # Φ(z) - 2T(z, α) (Owen's T), which cancels to rounding noise in the lower tail
    # of a right-skewed law (log CDF -41.4 against a true -125.2 at z = -3, α = 5),
    # and its `skew_normal_lccdf` mirrors that. No step below subtracts two nearly
    # equal masses. For the standard law (ξ = 0, ω = 1), h ≥ 0, α ≥ 0, with
    # k = √(1 + α²), δ = α/k, H = kh and b = αh:
    #   P(Z ≤ -h) = 2φ(H)/(k√(2π)) ∫_0^∞ exp(-bw - w²/2) M(H + δw) dw,
    # M(x) = Q(x)/φ(x) the Mills ratio: the density is 2φ(kt)M(-αt)/√(2π), and
    # M(δs) = ∫_0^∞ exp(-δsw - w²/2) dw integrates s out in closed form. The
    # integrand is positive and smooth, and exp(-H²/2) stays a logarithm. The
    # integral is a fixed rule: 32-point half-range Gauss–Hermite (weight
    # e^(-w²/2) on [0, ∞)) for b ≤ 4, 32-point Gauss–Laguerre in u = bw + w²/2
    # beyond (both computed at 512 bits). Against a 192-bit quadrature of the
    # integral the first is within 8e-15 up to b = 10 and the second from
    # b = 2.5 on (the substitution's branch point at u = -b²/2 slows it below
    # that), so the switch at 4 has margin on both sides. The other quadrants
    # follow exactly:
    # F(z) - F(-z) = Φ(z) - Φ(-z) for z > 0 (T is even in z), so
    # F(z) = erf(z/√2) + F(-z) and 1 - F(z) = 2Q(z) - F(-z) ≥ Q(z), each a sum
    # or a difference that loses at most a factor 2; α < 0 is the mirror
    # F(z; α) = 1 - F(-z; -α).
    # M(x), x ≥ 0: erfc·exp below 10 (relative error ≤ x²/2 ulps), the
    # continued fraction (≤ 12 terms) beyond.
    "Compute the normal Mills ratio Phi(-x)/phi(x) for nonnegative x, using a continued fraction in the far tail."
    skew_normal_std_mills(x::real)::real =
        x < 10 ? 1.2533141373155003 * erfc(0.7071067811865476 * x) * exp(0.5 * square(x)) :
            1 / std_normal_inv_mills_cf(x)
    "Integrate exp(-b*w - w^2/2) times the normal Mills ratio at H + d*w over w >= 0 using fixed Gaussian quadrature."
    skew_normal_tail_integral(b::real, H::real, d::real)::real = begin
        s = 0.
        if b <= 4.0
            x = [0.010128781896912147, 0.05319424244367038, 0.12997871759518695, 0.2393691656090844,
                 0.3798543436482733, 0.5496455979334752, 0.7467901653542002, 0.9692758581539489,
                 1.2151197927567845, 1.4824375520891862, 1.7694927318704563, 2.0747292170304297,
                 2.3967897407266667, 2.734524585497435, 3.0869940526534756, 3.4534678594306283,
                 3.8334241424043385, 4.226550390562291, 4.632748495051341, 5.052146267879434,
                 5.485118365418631, 5.93232076586201, 6.394745207225159, 6.8738041367849725,
                 7.371464544977495, 7.890464600740636, 8.434680157505573, 9.009785727262104,
                 9.624559242192175, 10.293819327568544, 11.04655434209949, 11.959025340918634]
            w = [0.025972431101089037, 0.059985222947424574, 0.0925255755855183,
                 0.12168023193887471, 0.14463354393578778, 0.15803265747135647, 0.15901159060138292,
                 0.14659315210010407, 0.12277657817622414, 0.09246888730922384,
                 0.061937180648328365, 0.03647724564200707, 0.018671713174269924,
                 0.008210642440967997, 0.003065342546002568, 0.0009599454341255168,
                 0.00024901490865472995, 5.279972103866912e-5, 9.019914910011276e-6,
                 1.2218174905261208e-6, 1.2888426437837339e-7, 1.0368268508261238e-8,
                 6.205495877164426e-10, 2.681447130674893e-11, 8.05814564577952e-13,
                 1.6050948279880587e-14, 1.9876930795612066e-16, 1.3994029230829748e-18,
                 4.9039442025006345e-21, 6.889367999769572e-24, 2.5812175755969876e-27,
                 9.281477150840713e-32]
            for i in 1:32
                s = s + w[i] * exp(-b * x[i]) * skew_normal_std_mills(H + d * x[i])
            end
        else
            x = [0.04448936583326702, 0.23452610951961853, 0.5768846293018864, 1.0724487538178176,
                 1.7224087764446454, 2.5283367064257947, 3.4922132730219944, 4.616456769749767,
                 5.903958504174244, 7.358126733186241, 8.982940924212595, 10.783018632539973,
                 12.763697986742725, 14.931139755522556, 17.292454336715316, 19.855860940336054,
                 22.630889013196775, 25.628636022459247, 28.862101816323474, 32.346629153964734,
                 36.10049480575197, 40.14571977153944, 44.509207995754934, 49.22439498730864,
                 54.33372133339691, 59.89250916213402, 65.97537728793505, 72.68762809066271,
                 80.18744697791352, 88.7353404178924, 98.82954286828397, 111.7513980979377]
            w = [0.10921834195238497, 0.21044310793881324, 0.235213229669848, 0.19590333597288104,
                 0.12998378628607177, 0.07057862386571744, 0.03176091250917507,
                 0.011918214834838558, 0.0037388162946115247, 0.0009808033066149551,
                 0.0002148649188013642, 3.920341967987947e-5, 5.9345416128686326e-6,
                 7.416404578667552e-7, 7.604567879120781e-8, 6.350602226625806e-9,
                 4.281382971040929e-10, 2.3058994918913362e-11, 9.799379288727094e-13,
                 3.2378016577292665e-14, 8.171823443420719e-16, 1.5421338333938235e-17,
                 2.1197922901636187e-19, 2.0544296737880453e-21, 1.3469825866373952e-23,
                 5.661294130397359e-26, 1.4185605454630368e-28, 1.9133754944542244e-31,
                 1.1922487600982224e-34, 2.671511219240137e-38, 1.3386169421062562e-42,
                 4.510536193898974e-48]
            for i in 1:32
                r = sqrt(square(b) + 2 * x[i])
                s = s + w[i] * skew_normal_std_mills(H + d * (2 * x[i] / (r + b))) / r
            end
        end
        s
    end
    # log P(Z ≤ -h), h ≥ 0, α ≥ 0; -1.1447… = log 2 - log(2π) = -log π. At
    # h = ∞ it is -Inf, answered before α·h (0·∞ = NaN at α = 0).
    "Compute log P(Z <= -h) for a standard skew-normal with h >= 0 and nonnegative shape a, using a positive tail integral."
    skew_normal_std_lower_tail(h::real, a::real)::real = begin
        k = hypot(1., a)
        is_inf(h) ? negative_infinity() :
            -1.1447298858494002 - log(k) - 0.5 * square(k * h) +
                log(skew_normal_tail_integral(a * h, k * h, a / k))
    end
    # α ≥ 0. Above 0 the log CCDF is formed first; past the median (log CCDF
    # below log 1/2) the log CDF is its log1m_exp, which keeps it exact as F → 1.
    # 1 - F(z) = 2Q(z) - F(-z) ≤ 2Q(z), so where log Q(z) is -Inf (z past about
    # 1.3e154, where z²/2 overflows) the log CCDF is -Inf too, not
    # -Inf - (-Inf) = NaN (snag emg-standardized-3a08ab62).
    "Compute the standard skew-normal log CDF for nonnegative shape a, combining a stable lower tail with symmetry."
    skew_normal_std_logcdf_pos(z::real, a::real)::real = begin
        out = 0.
        if z <= 0
            out = skew_normal_std_lower_tail(-z, a)
        else
            g = skew_normal_std_lower_tail(z, a)
            lq = normal_lccdf_stable(z, 0., 1.)
            lc = is_inf(lq) ? lq : lq + log1p(-expm1(g - lq))
            out = lc < -0.6931471805599453 ? log1m_exp(lc) :
                log_sum_exp(log(erf(0.7071067811865476 * z)), g)
        end
        out
    end
    # Above 0 and still below the median (1 - F > 1/2) the log CCDF is
    # log1m_exp of the positive-sum F, exact as it approaches 0.
    "Compute the standard skew-normal log survival probability for nonnegative shape a, preserving the small complementary tail."
    skew_normal_std_logccdf_pos(z::real, a::real)::real = begin
        out = 0.
        if z <= 0
            out = log1m_exp(skew_normal_std_lower_tail(-z, a))
        else
            g = skew_normal_std_lower_tail(z, a)
            lq = normal_lccdf_stable(z, 0., 1.)
            lc = is_inf(lq) ? lq : lq + log1p(-expm1(g - lq))
            out = lc > -0.6931471805599453 ?
                log1m_exp(log_sum_exp(log(erf(0.7071067811865476 * z)), g)) : lc
        end
        out
    end
    "Compute the standard skew-normal log CDF, reflecting both value and shape when the shape is negative."
    skew_normal_std_logcdf(z::real, a::real)::real =
        a >= 0 ? skew_normal_std_logcdf_pos(z, a) : skew_normal_std_logccdf_pos(-z, -a)
    "Compute the standard skew-normal log survival probability, reflecting negative shapes into the positive-shape calculation."
    skew_normal_std_logccdf(z::real, a::real)::real =
        a >= 0 ? skew_normal_std_logccdf_pos(z, a) : skew_normal_std_logcdf_pos(-z, -a)
    "Compute log P(Y <= y) for a skew-normal distribution using a positive tail integral and exact infinite-bound limits."
    skew_normal_lcdf_stable(y::real, xi::real, omega::real, alpha::real)::real =
        is_inf(y) ? (y < 0 ? negative_infinity() : 0.) : skew_normal_std_logcdf((y - xi) / omega, alpha)
    "Compute log P(Y > y) for a skew-normal distribution using a positive tail integral and exact infinite-bound limits."
    skew_normal_lccdf_stable(y::real, xi::real, omega::real, alpha::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.) : skew_normal_std_logccdf((y - xi) / omega, alpha)
    # As `exp_mod_normal_std_interval_core`: (a, b] in standardized units, its
    # center c and log half-width lhw.
    "Compute standard skew-normal log mass on (a, b], integrating the density when endpoint probabilities are too close."
    skew_normal_std_interval_core(a::real, b::real, c::real, lhw::real, alpha::real)::real = begin
        la = skew_normal_std_logcdf(a, alpha)
        ua = skew_normal_std_logccdf(a, alpha)
        lb = skew_normal_std_logcdf(b, alpha)
        ub = skew_normal_std_logccdf(b, alpha)
        gap = std_interval_cdf_gap(la, ua, lb, ub)
        out = 0.
        if gap > -0.002
            x = std_interval_legendre_nodes()
            lp::vector[8]
            for i in 1:8
                lp[i] = skew_normal_lpdf_stable(c + exp(lhw) * x[i], 0., 1., alpha)
            end
            out = lhw + log_sum_exp(std_interval_legendre_logweights() + lp)
        else
            out = std_interval_cdf_lmass(la, ua, lb, ub, gap)
        end
        out
    end
    "Compute log P(lo < Y <= hi) for a skew-normal; equal bounds give -infinity and reversed bounds reject."
    skew_normal_interval_lprob(lo::real, hi::real, xi::real, omega::real, alpha::real)::real = begin
        if hi < lo
            reject("skew_normal_interval_lprob: lo must not exceed hi")
        end
        lo == hi ? negative_infinity() :
            (is_inf(lo) ? (lo > 0 ? negative_infinity() : skew_normal_lcdf_stable(hi, xi, omega, alpha)) :
                (is_inf(hi) ? skew_normal_lccdf_stable(lo, xi, omega, alpha) :
                    skew_normal_std_interval_core((lo - xi) / omega, (hi - xi) / omega,
                        (0.5 * lo + 0.5 * hi - xi) / omega, log(0.5 * hi - 0.5 * lo) - log(omega), alpha)))
    end
    # (z - h, z + h] of the standard law Z = (Y - ξ)/ω, h = exp(log_half_width);
    # an infinite center is an empty interval, as for exp_mod_normal above.
    "Compute standard skew-normal log mass on center +/- exp(log_half_width), preserving extreme-width limits."
    skew_normal_interval_lprob_standardized(center::real, log_half_width::real, alpha::real)::real =
        log_half_width > 709 ? 0. :
            (is_inf(center) ? negative_infinity() :
                skew_normal_std_interval_core(center - exp(log_half_width), center + exp(log_half_width),
                    center, log_half_width, alpha))
    end
    @stanonly begin
    # Stan Math 5.3.0/5.4.0 `student_t_lcdf`, `student_t_lccdf` and
    # `student_t_cdf` work with q = ν/t², t = (y - μ)/σ. At t = 0 the Jacobian
    # 2r²q/t is 0·∞/0, so every partial (y, ν, μ, σ) is NaN exactly where the
    # observation equals the location, although the value log(1/2) is right;
    # below |t| ≈ 1e-154 t² underflows to the same point. A censored Student-t
    # likelihood whose limit equals the location therefore has a NaN gradient.
    # The same kernels form 1 - x and 1 - I by subtraction, which loses the
    # tail mass (stan-dev/math#2923, open PR #3433 fixes those but keeps 2r²q/t).
    #
    # `std_student_t_lcdf(t, ν)` = log P(T_ν ≤ t), from exact-derivative pieces:
    # - u·max(1, (ν+1)/2) < 1e-8, u = t²/ν: the series
    #   F(t) = 1/2 + t f₀ ₂F₁(1/2, (ν+1)/2; 3/2; -u),
    #   f₀ = 1/(√ν B(1/2, ν/2)) the density at 0, kept to u²: each term is at
    #   most 1e-8 times the one before, so the first omitted one is below 1e-24
    #   relative. It is analytic at t = 0, where its derivative is the density.
    # - otherwise the one-sided tail mass log P(T_ν ≤ -|t|) (`std_student_t_ltail`),
    #   taken for t > 0 as log1m_exp of it. For t² ≤ 4 it is
    #   log(1 - I_r(1/2, ν/2)) - log 2, r = t²/(ν+t²), and the complement
    #   1 - I_r is at least 0.045; beyond, by symmetry, log I_x(ν/2, 1/2) - log 2,
    #   x = ν/(ν+t²), which carries the small tail mass directly. r and x are
    #   formed without subtraction. `beta_lccdf`/`beta_lcdf` give the partial in
    #   r or x in closed form and call Stan's incomplete-beta shape gradient only
    #   when ν is a parameter.
    # - past t² = 4, a tail mass below e^-700 would underflow `beta_lcdf` (log 0,
    #   NaN partial). There log I_x(a, 1/2), a = ν/2, is taken in log space as
    #   log[x^a (1-x)^(1/2) / (a B(a, 1/2))] + log ₂F₁(a+1/2, 1; a+1; x)
    #   (DLMF 8.17.8). Each series term is below x times the one before; the loop
    #   runs only in that region, where it needs about 0.03ν terms, so it
    #   converges before its 1e5-term cap for ν below about 3e6. The log
    #   prefactor bounds the tail mass from below, so it is the branch test.
    # ±∞ return -∞ / 0 with a zero gradient, as Stan's kernels do. Stan's reverse
    # pass runs every node on the tape, and an unused node with an infinite
    # partial still adds 0·∞ = NaN (r^-1/2 at t = 0, 2t at t = ±∞). So each branch
    # is a ternary, and the only node formed before its branch is chosen is the
    # far-tail log prefactor, whose partials are finite there.
    "Sum the positive incomplete-beta tail series until its next term is negligible or the iteration limit is reached."
    std_student_t_tail_series(x::real, a::real)::real = begin
        s = 1.0
        term = 1.0
        k = 0
        while term > 1e-17 * s && k < 100000
            term = term * x * (a + 0.5 + k) / (a + 1 + k)
            s = s + term
            k = k + 1
        end
        s
    end
    "Compute the smaller Student-t tail in log space, using an incomplete-beta series when the probability would underflow."
    std_student_t_ltail_far(t::real, nu::real)::real = begin
        u = square(t) / nu
        a = 0.5 * nu
        lp = -a * log1p(u) - 0.5 * log1p(inv(u)) - log(a) - lbeta(a, 0.5) - log(2.)
        lp > -700 ? beta_lcdf(inv(1 + u), a, 0.5) - log(2.) :
            lp + log(std_student_t_tail_series(inv(1 + u), a))
    end
    "Compute log P(T > abs(t)) for a standard Student-t with nu degrees of freedom."
    std_student_t_ltail(t::real, nu::real)::real =
        square(t) <= 4 ? beta_lccdf(square(t) / (nu + square(t)), 0.5, 0.5 * nu) - log(2.) :
            std_student_t_ltail_far(t, nu)
    "Approximate the standard Student-t log CDF near zero with a smooth series that retains the derivative at the center."
    std_student_t_lcdf_center(t::real, nu::real)::real = begin
        u = square(t) / nu
        c = 0.5 * nu + 0.5
        log1p(2 * t * exp(-lbeta(0.5, 0.5 * nu) - 0.5 * log(nu)) *
            (1 - c * u / 3 * (1 - 0.3 * (c + 1) * u))) - log(2.)
    end
    "Compute the standard Student-t log CDF using a central series, stable tails and symmetry."
    std_student_t_lcdf(t::real, nu::real)::real =
        is_inf(t) ? (t < 0 ? negative_infinity() : 0.) :
            (square(t) * fmax(1., 0.5 * nu + 0.5) < 1e-8 * nu ? std_student_t_lcdf_center(t, nu) :
                (t < 0 ? std_student_t_ltail(t, nu) : log1m_exp(std_student_t_ltail(t, nu))))
    # An infinite bound is answered before (y - μ)/σ is formed: that node's
    # σ-partial -(y - μ)/σ² is infinite there (an interval's -∞ lower end).
    "Compute log P(Y <= y) for a Student-t distribution, retaining derivatives at the location and handling infinite bounds directly."
    student_t_lcdf_stable(y::real, nu::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y < 0 ? negative_infinity() : 0.) : std_student_t_lcdf((y - mu) / sigma, nu)
    "Compute log P(Y > y) for a Student-t distribution by reflecting the standardized residual."
    student_t_lccdf_stable(y::real, nu::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.) : std_student_t_lcdf((mu - y) / sigma, nu)
    # LogNormal log-CDF/CCDF: the stable normal pair at log y, so a support
    # mass below a double's range (log P(X ≥ 1) = -804.6 for μ = -40, σ = 1)
    # keeps a finite value and gradient where Stan's `lognormal_lccdf` takes
    # log(erfc(·)) and returns -Inf. y ≤ 0 and y = ∞ are answered before
    # log y is formed: its partial 1/y is infinite at 0 (the tape trap above).
    "Compute log P(Y <= y) for a lognormal via the stable normal CDF of log(y); nonpositive y has zero probability."
    lognormal_lcdf_stable(y::real, mu::real, sigma::real)::real =
        y <= 0 ? negative_infinity() : (is_inf(y) ? 0. : normal_lcdf_stable(log(y), mu, sigma))
    "Compute log P(Y > y) for a lognormal via the stable normal survival probability of log(y); nonpositive y has survival probability one."
    lognormal_lccdf_stable(y::real, mu::real, sigma::real)::real =
        y <= 0 ? 0. : (is_inf(y) ? negative_infinity() : normal_lccdf_stable(log(y), mu, sigma))
    # Normalized moments of X | X ≥ L, X ~ LogNormal(μ, σ), L > 0. With
    # x = (log L - μ)/σ and F(x) = φ(x)/Φ(-x), the reciprocal Mills ratio,
    #   E[X | X ≥ L] = L·F(x)/F(x - σ),
    #   Var[X | X ≥ L]/E² = F(x - σ)²/(F(x)F(x - 2σ)) - 1.
    # The textbook forms exp(μ + σ²/2)·Φ(σ - x)/Φ(-x) and E[X²] - E² fail where
    # truncation matters: Φ(-x) underflows past x ≈ 38; Stan has no erfcx, so
    # log Φ(c) + c²/2 from erfc carries an error of c²/2 ulps; and the variance
    # is a second difference of log F at spacing σ, which cancels like 1/σ²
    # (x = 15, σ = 0.2 loses six digits). So that difference is never formed
    # by subtraction:
    # - All three nodes x₀ = x, x₁ = x - σ, x₂ = x - 2σ at least 2: Laplace's
    #   continued fraction F(x) = x + 1/(x + 2/(x + 3/(x + …))) runs in
    #   divided-difference (Opitz) arithmetic. The upper-triangular matrix of
    #   f(xᵢ), f[xᵢ, xᵢ₊₁] and f[x₀, x₁, x₂] is closed under +, × and inversion,
    #   so F(x₁)² - F(x₀)F(x₂) = σ²(F[x₀,x₁]F[x₁,x₂] - 2F(x₁)F[x₀,x₁,x₂]) comes
    #   out with no cancellation for any σ. 8 + 400/x₂² terms of the backward
    #   recurrence reach 2e-16 (measured for x ≥ 1.5).
    # - Otherwise, for σ ≥ 0.5: the direct second difference of
    #   S(c) = log Φ(c) + c²/2 at c = -x₀, -x₁, -x₂ (log Φ alone when every node
    #   is ≥ 0), with the continued fraction for c ≤ -2. σ ≥ 0.5 bounds the
    #   cancellation.
    # - Otherwise (σ < 0.5, midpoint c₁ = -x₁ > -2.5): a Taylor series about the
    #   midpoint, log[F(x₁)²/(F(x₀)F(x₂))] = σ² + Σₖ Q₂ₖ₋₁σ²ᵏ/k, where Qₙ are the
    #   Taylor coefficients at c₁ of the inverse Mills ratio q = φ(c)/Φ(c). From
    #   q' = -q(c + q): (n + 1)Qₙ₊₁ = -c₁Qₙ - Qₙ₋₁ - Σᵢ QᵢQₙ₋ᵢ. q's poles (the
    #   zeros of Φ) lie at least 2.8 from the real axis, so 8 terms suffice.
    # The mean's first difference is formed the same way, so its gradient does
    # not lose 1/σ either: 1 + σF[x₀,x₁]/F(x₁) in the continued fraction, and
    # for σ < 0.1 the series log E = μ + σ²/2 + Σₙ (-1)ⁿ⁺¹Qₙ₋₁σⁿ/n of
    # log Φ(c₁) - log Φ(c₁ - σ); for wider σ, log L + S(-x₁) - S(-x₀).
    # Against an 80-digit reference over σ from 1e-9 to 20 and x from -1e3 to
    # 1e6 (L = 1), the relative error is below 8e-14 for the variance and, for
    # |μ| ≤ 10 and σ ≤ 3, 2e-15 for the mean (beyond, the rounding of
    # exp(μ + σ²/2) itself: 1.6e-14 at μ = 300). Everything is arithmetic, log,
    # exp, erfc and loops over values, so Stan's reverse mode differentiates
    # it. L ≤ 0 truncates nothing (the plain LogNormal moments); L = ∞ gives ∞.
    # The continued-fraction helpers (`std_normal_inv_mills_cf` and friends)
    # are in the `@juliacompat` group above, which the skew-normal and
    # exponentially modified normal CDFs share.
    # Mean and variance together: [E, Var].
    "Return [mean, variance] of a lognormal conditional on Y >= lb, using stable Mills-ratio differences for severe truncation."
    lognormal_truncated_moments(mu::real, sigma::real, lb::real)::vector[2] = begin
        rv::vector[2]
        if lb <= 0
            rv[1] = exp(mu + 0.5 * square(sigma))
            rv[2] = expm1(square(sigma)) * exp(2 * mu + square(sigma))
        elseif is_inf(lb)
            rv[1] = positive_infinity()
            rv[2] = positive_infinity()
        else
            x0 = (log(lb) - mu) / sigma
            x1 = x0 - sigma
            x2 = x0 - 2 * sigma
            if x2 >= 2
                # Matrices of T_k = 1/(x + (k + 1)T_{k+1}): diagonal t0, t1, t2,
                # first divided differences t01, t12, second t02; F = x + T_1.
                t0 = 0.
                t1 = 0.
                t2 = 0.
                t01 = 0.
                t12 = 0.
                t02 = 0.
                k = std_normal_inv_mills_cf_depth(x2)
                while k > 0
                    g0 = x0 + (k + 1) * t0
                    g1 = x1 + (k + 1) * t1
                    g2 = x2 + (k + 1) * t2
                    g01 = 1 + (k + 1) * t01
                    g12 = 1 + (k + 1) * t12
                    g02 = (k + 1) * t02
                    t0 = 1 / g0
                    t1 = 1 / g1
                    t2 = 1 / g2
                    t01 = -g01 * t0 * t1
                    t12 = -g12 * t1 * t2
                    t02 = (g01 * g12 - g02 * g1) * t0 * t1 * t2
                    k = k - 1
                end
                f1 = x1 + t1
                # F(x0)/F(x1) = 1 + σF[x0, x1]/F(x1), with no difference of F.
                rv[1] = lb * (1 + sigma * (1 + t01) / f1)
                rv[2] = square(rv[1] * sigma) * ((1 + t01) * (1 + t12) - 2 * f1 * t02) /
                    ((x0 + t0) * (x2 + t2))
            else
                d = 0.
                lm = 0.
                if sigma >= 0.1
                    # log E: log Φ difference where both nodes are ≥ 0 (c = -x),
                    # else log L + S(-x1) - S(-x0).
                    if x0 < 0
                        lm = mu + 0.5 * square(sigma) + log1m(0.5 * erfc(-x1 / sqrt(2.))) -
                            log1m(0.5 * erfc(-x0 / sqrt(2.)))
                    else
                        lm = log(lb) + std_normal_scaled_lcdf_mills(-x1) - std_normal_scaled_lcdf_mills(-x0)
                    end
                end
                if sigma >= 0.5
                    if x0 <= 0
                        d = square(sigma) + log1m(0.5 * erfc(-x2 / sqrt(2.))) -
                            2 * log1m(0.5 * erfc(-x1 / sqrt(2.))) + log1m(0.5 * erfc(-x0 / sqrt(2.)))
                    else
                        d = std_normal_scaled_lcdf_mills(-x2) - 2 * std_normal_scaled_lcdf_mills(-x1) +
                            std_normal_scaled_lcdf_mills(-x0)
                    end
                else
                    # Taylor coefficients q[n + 1] = Qₙ of φ(c)/Φ(c) at c₁ = -x1.
                    c1 = -x1
                    q = rep_vector(0., 16)
                    q[1] = std_normal_inv_mills(c1)
                    for j in 1:15
                        acc = c1 * q[j]
                        if j > 1
                            acc = acc + q[j - 1]
                        end
                        for i in 1:j
                            acc = acc + q[i] * q[j + 1 - i]
                        end
                        q[j + 1] = -acc / j
                    end
                    d = square(sigma)
                    p = square(sigma)
                    for j in 1:8
                        d = d + q[2 * j] * p / j
                        p = p * square(sigma)
                    end
                    if sigma < 0.1
                        # log E = μ + σ²/2 + log Φ(c₁) - log Φ(c₁ - σ), as its
                        # series Σₙ (-1)ⁿ⁺¹Qₙ₋₁σⁿ/n (ratio ≤ σ/2.8).
                        lm = mu + 0.5 * square(sigma)
                        p = sigma
                        for j in 1:16
                            lm = lm + q[j] * p / j
                            p = -p * sigma
                        end
                    end
                end
                rv[1] = exp(lm)
                rv[2] = square(rv[1]) * expm1(d)
            end
        end
        rv
    end
    "Return the mean of a lognormal conditional on Y >= lb; a nonpositive bound leaves the original distribution."
    lognormal_truncated_mean(mu::real, sigma::real, lb::real)::real =
        lognormal_truncated_moments(mu, sigma, lb)[1]
    "Return the variance of a lognormal conditional on Y >= lb; a nonpositive bound leaves the original distribution."
    lognormal_truncated_variance(mu::real, sigma::real, lb::real)::real =
        lognormal_truncated_moments(mu, sigma, lb)[2]
    # Both log tails of nine families, for conditioning and censoring
    # (`logcdf_expr`/`logccdf_expr`, lpxf_builtin.jl; snag truncated-rng-re-bd555cae).
    # Stan Math computes one tail as `log(1 - …)` of the other, which is -Inf below
    # ~1e-16 of mass (`neg_binomial_2_lccdf(249 | 70, 50)`; the mass is 5.1e-21).
    # For the incomplete-beta families its derivatives in the shapes, and those of
    # `inc_beta`, come from a series whose prefactor underflows. They are NaN in
    # the bulk already for large shapes (`neg_binomial_2_lccdf(300 | 300, 1e5)`),
    # and wrong without a message where the series is cut off.
    "Return a shape or scale; reject one that is not positive, as Stan's distribution functions do."
    positive_parameter(x::real)::real = begin
        if is_nan(x) == 1 || x <= 0
            reject("a shape or scale parameter must be positive, but is ", x)
        end
        x
    end
    # DLMF 8.17.22 by the modified Lentz method. It converges in about
    # sqrt(max(a, b)) steps for x < (a + 1) / (a + b + 2), and automatic
    # differentiation of the loop gives the derivatives. For a whole b the
    # fraction ends after b steps while its derivative in b goes on, so the loop
    # carries that derivative too (`dc` and `dd`, of log c and log d) and runs
    # until both have converged.
    "Compute the log of the regularized incomplete beta function I_x(a, b) for x below its mean, with y = 1 - x."
    log_inc_beta_lower(a::real, b::real, x::real, y::real)::real = begin
        c = 1.0
        d = inv(1 - (a + b) * x / (a + 1))
        h = d
        dc = 0.0
        dd = x * d / (a + 1)
        change = 1.0
        slope = 1.0
        m = 0
        while (abs(change) > 1e-16 || abs(slope) > 1e-16) && m < 100000
            m = m + 1
            q = m * x / ((a + 2 * m - 1) * (a + 2 * m))
            k = q * (b - m)
            dd = -(q + k * dd) * d
            d = inv(1 + k * d)
            dd = dd * d
            dc = (q - k * dc) / c
            c = 1 + k / c
            dc = dc / c
            h = h * c * d
            slope = dc + dd
            q = -(a + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            k = q * (a + b + m)
            dd = -(q + k * dd) * d
            d = inv(1 + k * d)
            dd = dd * d
            dc = (q - k * dc) / c
            c = 1 + k / c
            dc = dc / c
            h = h * c * d
            change = c * d - 1
            slope = b * (slope + dc + dd)
        end
        if m == 100000
            reject("the incomplete beta function did not converge at shapes ", a, " and ", b)
        end
        a * (x < 0.5 ? log(x) : log1m(y)) + b * (y < 0.5 ? log(y) : log1m(x)) - lbeta(a, b) - log(a) + log(h)
    end
    # I_x(a, b) = 1 - I_y(b, a). Both x and y are passed, so neither is formed by
    # subtraction where the caller knows it.
    "Compute the log of the regularized incomplete beta function I_x(a, b), with y = 1 - x."
    log_inc_beta(a::real, b::real, x::real, y::real)::real =
        x < (a + 1) / (a + b + 2) ? log_inc_beta_lower(positive_parameter(a), positive_parameter(b), x, y) :
            log1m_exp(log_inc_beta_lower(positive_parameter(b), positive_parameter(a), y, x))
    "Compute log P(Y > n) for a negative binomial with mean mu and precision phi."
    neg_binomial_2_lccdf_precise(n::int, mu::real, phi::real)::real =
        n < 0 ? 0.0 : log_inc_beta(n + 1.0, phi, mu / (mu + phi), phi / (mu + phi))
    "Compute log P(Y <= n) for a negative binomial with mean mu and precision phi."
    neg_binomial_2_lcdf_precise(n::int, mu::real, phi::real)::real =
        n < 0 ? negative_infinity() : log_inc_beta(phi, n + 1.0, phi / (mu + phi), mu / (mu + phi))
    "Compute log P(Y > n) for a negative binomial with shape alpha and inverse scale beta."
    neg_binomial_lccdf_precise(n::int, alpha::real, beta::real)::real =
        n < 0 ? 0.0 : log_inc_beta(n + 1.0, alpha, inv(1 + beta), beta / (1 + beta))
    "Compute log P(Y <= n) for a negative binomial with shape alpha and inverse scale beta."
    neg_binomial_lcdf_precise(n::int, alpha::real, beta::real)::real =
        n < 0 ? negative_infinity() : log_inc_beta(alpha, n + 1.0, beta / (1 + beta), inv(1 + beta))
    "Compute log P(Y > n) for Binomial(N, theta)."
    binomial_lccdf_precise(n::int, N::int, theta::real)::real =
        n < 0 ? 0.0 : (n >= N ? negative_infinity() : log_inc_beta(n + 1.0, N - n, theta, 1 - theta))
    "Compute log P(Y <= n) for Binomial(N, theta)."
    binomial_lcdf_precise(n::int, N::int, theta::real)::real =
        n < 0 ? negative_infinity() : (n >= N ? 0.0 : log_inc_beta(N - n, n + 1.0, 1 - theta, theta))
    "Compute log P(Y > y) for a beta distribution."
    beta_lccdf_precise(y::real, alpha::real, beta::real)::real =
        y <= 0 ? 0.0 : (y >= 1 ? negative_infinity() : log_inc_beta(beta, alpha, 1 - y, y))
    "Compute log P(Y <= y) for a beta distribution."
    beta_lcdf_precise(y::real, alpha::real, beta::real)::real =
        y <= 0 ? negative_infinity() : (y >= 1 ? 0.0 : log_inc_beta(alpha, beta, y, 1 - y))
    "Compute log P(Y > y) for a beta distribution with mean mu and precision kappa."
    beta_proportion_lccdf_precise(y::real, mu::real, kappa::real)::real =
        beta_lccdf_precise(y, mu * kappa, (1 - mu) * kappa)
    "Compute log P(Y <= y) for a beta distribution with mean mu and precision kappa."
    beta_proportion_lcdf_precise(y::real, mu::real, kappa::real)::real =
        beta_lcdf_precise(y, mu * kappa, (1 - mu) * kappa)
    # An infinite y is answered before y - mu is formed: that node's derivative in
    # the scale is infinite there.
    "Compute log P(Y > y) for a Cauchy distribution from the angle of its upper tail."
    cauchy_lccdf_precise(y::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.0) : log(atan2(positive_parameter(sigma), y - mu)) - log(pi)
    "Compute log P(Y <= y) for a Cauchy distribution from the angle of its lower tail."
    cauchy_lcdf_precise(y::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y > 0 ? 0.0 : negative_infinity()) : log(atan2(positive_parameter(sigma), mu - y)) - log(pi)
    "Compute log P(Y > y) for a logistic distribution."
    logistic_lccdf_precise(y::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.0) : -log1p_exp((y - mu) / positive_parameter(sigma))
    "Compute log P(Y <= y) for a logistic distribution."
    logistic_lcdf_precise(y::real, mu::real, sigma::real)::real =
        is_inf(y) ? (y > 0 ? 0.0 : negative_infinity()) : -log1p_exp((mu - y) / positive_parameter(sigma))
    # The two ends are answered before exp(-z) is formed, which overflows on one
    # side; at both cuts the answer already is the value to the last digit.
    "Compute log P(Z > z) for a standard Gumbel variable."
    std_gumbel_lccdf(z::real)::real = z < -7 ? 0.0 : (z > 37 ? -z : log1m_exp(-exp(-z)))
    "Compute log P(Z <= z) for a standard Gumbel variable."
    std_gumbel_lcdf(z::real)::real = z < -700 ? negative_infinity() : -exp(-z)
    "Compute log P(Y > y) for a Gumbel distribution."
    gumbel_lccdf_precise(y::real, mu::real, beta::real)::real =
        is_inf(y) ? (y > 0 ? negative_infinity() : 0.0) : std_gumbel_lccdf((y - mu) / positive_parameter(beta))
    "Compute log P(Y <= y) for a Gumbel distribution."
    gumbel_lcdf_precise(y::real, mu::real, beta::real)::real =
        is_inf(y) ? (y > 0 ? 0.0 : negative_infinity()) : std_gumbel_lcdf((y - mu) / positive_parameter(beta))
    # The log of a Frechet variable is a Gumbel variable.
    "Compute log P(Y > y) for a Frechet distribution."
    frechet_lccdf_precise(y::real, alpha::real, sigma::real)::real =
        y <= 0 ? 0.0 : (is_inf(y) ? negative_infinity() :
            std_gumbel_lccdf(positive_parameter(alpha) * log(y / positive_parameter(sigma))))
    "Compute log P(Y <= y) for a Frechet distribution."
    frechet_lcdf_precise(y::real, alpha::real, sigma::real)::real =
        y <= 0 ? negative_infinity() : (is_inf(y) ? 0.0 :
            std_gumbel_lcdf(positive_parameter(alpha) * log(y / positive_parameter(sigma))))
    end
    student_t_lcdf(args...)
    student_t_lccdf(args...)
    cauchy_lcdf(args...)
    cauchy_lccdf(args...)
    beta_lcdf(args...)
    beta_lccdf(args...)
    beta_proportion_lcdf(args...)
    beta_proportion_lccdf(args...)
    lognormal_lcdf(args...)
    lognormal_lccdf(args...)
    exponential_lcdf(args...)
    exponential_lccdf(args...)
    gamma_lcdf(args...)
    gamma_lccdf(args...)
    inv_gamma_lcdf(args...)
    inv_gamma_lccdf(args...)
    weibull_lcdf(args...)
    weibull_lccdf(args...)
    uniform_lcdf(args...)
    uniform_lccdf(args...)
    chi_square_lcdf(args...)
    chi_square_lccdf(args...)
    inv_chi_square_lcdf(args...)
    inv_chi_square_lccdf(args...)
    scaled_inv_chi_square_lcdf(args...)
    scaled_inv_chi_square_lccdf(args...)
    frechet_lcdf(args...)
    frechet_lccdf(args...)
    rayleigh_lcdf(args...)
    rayleigh_lccdf(args...)
    von_mises_lcdf(args...)
    von_mises_lccdf(args...)
    double_exponential_lcdf(args...)
    double_exponential_lccdf(args...)
    logistic_lcdf(args...)
    logistic_lccdf(args...)
    gumbel_lcdf(args...)
    gumbel_lccdf(args...)
    skew_normal_lcdf(args...)
    skew_normal_lccdf(args...)
    exp_mod_normal_lcdf(args...)
    exp_mod_normal_lccdf(args...)
    skew_double_exponential_lcdf(args...)
    skew_double_exponential_lccdf(args...)
    pareto_lcdf(args...)
    pareto_lccdf(args...)
    pareto_type_2_lcdf(args...)
    pareto_type_2_lccdf(args...)
    bernoulli_lcdf(args...)
    bernoulli_lccdf(args...)
    binomial_lcdf(args...)
    binomial_lccdf(args...)
    beta_binomial_lcdf(args...)
    beta_binomial_lccdf(args...)
    neg_binomial_lcdf(args...)
    neg_binomial_lccdf(args...)
    neg_binomial_2_lcdf(args...)
    neg_binomial_2_lccdf(args...)
    poisson_lcdf(args...)
    poisson_lccdf(args...)
    discrete_range_lcdf(args...)
    discrete_range_lccdf(args...)
    student_t_cdf(args...)

    # The three-or-more-operand definitions below give the Julia methods and the
    # operand shapes `_concat_tree_shape` accepts. In a trace those calls lower to a
    # balanced tree of binary calls instead (see "Concatenation of three or more
    # operands" below), so their Stan overloads are emitted only for a call that
    # the tree does not take, which then fails with this definition's diagnostic.
    "Concatenate three or more inputs along rows, preserving their argument order."
    @juliacompat append_row(x, y, z, args...) = append_row(append_row(x, y), z, args...)
    "Concatenate three or more inputs along columns, preserving their argument order."
    @juliacompat append_col(x, y, z, args...) = append_col(append_col(x, y), z, args...)

    # hcat for building a design matrix from column vectors. Narrow on purpose:
    # Stan's matrix / array-of-vectors / array-of-ints are distinct types, so
    # add more signatures only as sbimpl (or other callers) actually need them.
    "Form a matrix by concatenating the supplied columns in order."
    @juliacompat hcat(x::vector[n])::matrix[n,1] = to_matrix(x, n, 1)
    "Form a matrix by concatenating the supplied columns in order."
    @juliacompat hcat(x::vector[n], y::vector[n])::matrix[n,2] = append_col(x, y)
    "Form a matrix by concatenating the supplied columns in order."
    @juliacompat hcat(x::matrix[m, n], y::vector[m])::matrix[m, n+1] = append_col(x, y)
    "Form a matrix by concatenating the supplied columns in order."
    @juliacompat hcat(x, y, z, args...) = hcat(hcat(x, y), z, args...)

    # reshape: vector -> matrix, matching Base.reshape(v, m, k) with fully
    # specified dims. Grow as needed.
    "Reshape in column-major order, preserving element type and requiring the same number of entries."
    @juliacompat reshape(v::vector[n], m::int, k::int)::matrix[m, k] = to_matrix(v, m, k)
    # An integer array reshapes to a 2-D integer array (`array[m, k] int`), column-major
    # like Base.reshape: Stan's `to_matrix` would make it real, and Stan has no integer
    # reshape. An integer `RaggedMatrix` group is read through this (snag
    # pass-a-vector-ma-b68fc7c9).
    "Reshape in column-major order, preserving element type and requiring the same number of entries."
    @juliacompat reshape(v::int[n], m::int, k::int)::int[m, k] = begin
        @stan_assert n == m * k "reshape: an integer array of length n cannot be reshaped to m rows and k columns unless n == m * k."
        out::int[m, k]
        for j in 1:k
            for i in 1:m
                out[i, j] = v[(j - 1) * m + i]
            end
        end
        out
    end
    # A row vector (what a matrix row `M[i, :]` traces as) reshapes column-major
    # like a vector; Stan's `to_matrix` takes it directly (snag
    # `dotted-call-over-fc81a4d9`). Stan-only: a Julia row is not a Julia vector.
    "Reshape in column-major order, preserving element type and requiring the same number of entries."
    reshape(v::row_vector[n], m::int, k::int)::matrix[m, k] = to_matrix(v, m, k)

    # `jmap(f, x)` — element-wise map whose output CONTAINER is inferred from
    # `f`'s per-element return type (`typeof(f(x[1]))`): an `int`-returning `f`
    # over an `int` array gives `array[] int`, a `real`-returning `f` gives
    # `vector[n]`. A single definition therefore covers both element kinds — no
    # separate real `map` / int `imap` (`ibroadcasted`) variants are needed
    # (prong 3). `x::anything[n]` accepts a `vector` / `row_vector` / `array[] T`
    # (1-dim); `jbroadcasted` remains the arbitrary-arity elementwise construct.
    "Apply f separately to each input element; the result element type follows f and the input length is preserved."
    @juliacompat jmap(f, x::anything[n]) = begin
        rv::typeof(f(x[1]))[n]
        for i in 1:n
            rv[i] = f(x[i])
        end
        rv
    end

    # Legacy ragged-vector accessors operating on bare `ntup` values. Kept
    # for back-compat with existing models; new code should prefer the
    # `RaggedVector` usertype + Julia-dispatched `Base.length` /
    # `Base.getindex` methods declared below.
    "Return the number of groups in the ragged value."
    ragged_n(x::ntup)::int = size(x.ends)
    "Return the total number of entries across all ragged groups."
    ragged_total(x::ntup)::int = num_elements(x.mem)
    "Return the one-based start of group i in flat storage: 1 for the first group, otherwise the previous inclusive end plus 1."
    ragged_start(x::ntup, i::int)::int = if i == 1
        1
    else
        1 + x.ends[i-1]
    end
    "Return the inclusive end of group i in flat storage."
    ragged_end(x::ntup, i::int)::int = x.ends[i]
    "Return the length of group i from its inclusive start and end; an empty group has length zero."
    ragged_length(x::ntup, i::int)::int = ragged_end(x, i) - ragged_start(x, i) + 1

    # New distribution lpdf/lpmf stubs
    double_exponential_lpdf(args...)
    logistic_lpdf(args...)
    gumbel_lpdf(args...)
    skew_normal_lpdf(args...)
    exp_mod_normal_lpdf(args...)
    pareto_lpdf(args...)
    pareto_type_2_lpdf(args...)
    wiener_lpdf(args...)
    discrete_range_lpmf(args...)
    hypergeometric_lpmf(args...)
    multinomial_lpmf(args...)
    dirichlet_multinomial_lpmf(args...)
    categorical_lpmf(args...)
    categorical_logit_lpmf(args...)
    ordered_logistic_lpmf(args...)
    poisson_lpmf(args...)
    poisson_log_lpmf(args...)
    neg_binomial_lpmf(args...)
    neg_binomial_2_log_lpmf(args...)
    skew_double_exponential_lpdf(args...)

    # RNG signatures for distributions already in @builtin_module
    gamma_rng(::real, ::real)::real
    inv_gamma_rng(::real, ::real)::real
    chi_square_rng(::real)::real
    inv_chi_square_rng(::real)::real
    weibull_rng(::real, ::real)::real
    frechet_rng(::real, ::real)::real
    rayleigh_rng(::real)::real
    loglogistic_rng(::real, ::real)::real
    uniform_rng(::real, ::real)::real
    von_mises_rng(::real, ::real)::real
    neg_binomial_2_rng(::real, ::real)::int
    neg_binomial_2_rng(::vector[n], ::real)::int[n]
    neg_binomial_2_rng(::real, ::vector[n])::int[n]
    neg_binomial_2_rng(::vector[n], ::vector[n])::int[n]
    neg_binomial_2_log_rng(::real, ::real)::int
    neg_binomial_2_log_rng(::vector[n], ::real)::int[n]
    neg_binomial_2_log_rng(::real, ::vector[n])::int[n]
    neg_binomial_2_log_rng(::vector[n], ::vector[n])::int[n]
    beta_binomial_rng(::int, ::real, ::real)::int
    binomial_rng(::int, ::real)::int
    binomial_rng(::int[n], ::real)::int[n]
    binomial_rng(::int[n], ::vector[n])::int[n]
    bernoulli_rng(::real)::int

    # New distribution RNG signatures
    double_exponential_rng(::real, ::real)::real
    logistic_rng(::real, ::real)::real
    gumbel_rng(::real, ::real)::real
    skew_normal_rng(::real, ::real, ::real)::real
    exp_mod_normal_rng(::real, ::real, ::real)::real
    skew_double_exponential_rng(::real, ::real, ::real)::real
    pareto_rng(::real, ::real)::real
    pareto_type_2_rng(::real, ::real, ::real)::real
    categorical_rng(::vector[n])::int
    categorical_logit_rng(::vector[n])::int
    ordered_logistic_rng(::real, ::vector[m])::int
    poisson_rng(::real)::int
    poisson_rng(::vector[n])::int[n]
    poisson_log_rng(::real)::int
    poisson_log_rng(::vector[n])::int[n]
    neg_binomial_rng(::real, ::real)::int
    neg_binomial_rng(::vector[n], ::real)::int[n]
    neg_binomial_rng(::real, ::vector[n])::int[n]
    neg_binomial_rng(::vector[n], ::vector[n])::int[n]
    discrete_range_rng(::int, ::int)::int
    dirichlet_rng(::vector[n])::vector[n]
    multinomial_rng(::vector[n], ::int)::int[n]
    dirichlet_multinomial_rng(::vector[n], ::int)::int[n]

    # Matrix construction
    rep_row_vector(x, n)::row_vector[n]
    linspaced_row_vector(n, x, y)::row_vector[n]
    identity_matrix(n::int)::matrix[n,n]
    symmetrize_from_lower_tri(::matrix[n,n])::matrix[n,n]

    # Matrix slicing
    col(A::matrix[m,n], j)::vector[m]
    row(A::matrix[m,n], i)::row_vector[n]
    sub_col(A::matrix[m,n], i, j, nrow)::vector[nrow]
    sub_row(A::matrix[m,n], i, j, ncol)::row_vector[ncol]
    segment(v::vector[m], i::int, n)::vector[n]
    segment(v::row_vector[m], i::int, n)::row_vector[n]
    segment(v::int[m], i::int, n)::int[n]
    segment(v::anything[m], i::int, n)::real[n]

    # num_elements
    num_elements(::vector[n])::int
    num_elements(::row_vector[n])::int
    num_elements(::matrix[m,n])::int
    num_elements(::anything[n])::int
    num_elements(::anything[_, _])::int
    num_elements(::anything[_, _, _])::int

    # rows/cols for vectors
    rows(::vector[n])::int
    rows(::row_vector[n])::int
    cols(::vector[n])::int
    cols(::row_vector[n])::int

    # Softmax (in @builtin_module, so @deffun can reference builtin.softmax)
    softmax(v::vector[n])::vector[n]
    log_softmax(v::vector[n])::vector[n]

    # Scalar math
    square(x::real)::real
    log_diff_exp(x::real, y::real)::real
    log_mix(theta::real, lp1::real, lp2::real)::real
    atan2(y::real, x::real)::real
    fma(x::real, y::real, z::real)::real
    fmin(x::real, y::real)::real
    fmax(x::real, y::real)::real
    fdim(x::real, y::real)::real
    fmod(x::real, y::real)::real
    hypot(x::real, y::real)::real
    binary_log_loss(y::int, y_hat::real)::real
    lbeta(a::real, b::real)::real
    # Stan's beta function. `beta` is also the distribution family; a call with
    # two scalars in an expression is the function (snag `deffun-stanonly-4ebe77d7`).
    beta(a::real, b::real)::real
    lchoose(n::real, k::real)::real
    inc_beta(a::real, b::real, x::real)::real
    gamma_p(a::real, x::real)::real
    gamma_q(a::real, x::real)::real
    owens_t(h::real, a::real)::real
    bessel_first_kind(v::int, x::real)::real
    bessel_second_kind(v::int, x::real)::real
    modified_bessel_first_kind(v::int, x::real)::real
    modified_bessel_second_kind(v::int, x::real)::real
    # Log space, so a large `z` does not overflow; the order `v` may be any real.
    log_modified_bessel_first_kind(v::real, z::real)::real
    is_inf(x::real)::int
    is_nan(x::real)::int

    # GP covariance functions
    gp_exponential_cov(x::real[n], sigma::real, l::real)::matrix[n,n]
    gp_exponential_cov(x1::real[m], x2::real[n], sigma::real, l::real)::matrix[m,n]
    gp_matern32_cov(x::real[n], sigma::real, l::real)::matrix[n,n]
    gp_matern32_cov(x1::real[m], x2::real[n], sigma::real, l::real)::matrix[m,n]
    gp_matern52_cov(x::real[n], sigma::real, l::real)::matrix[n,n]
    gp_matern52_cov(x1::real[m], x2::real[n], sigma::real, l::real)::matrix[m,n]
    gp_periodic_cov(x::real[n], sigma::real, l::real, p::real)::matrix[n,n]
    gp_periodic_cov(x1::real[m], x2::real[n], sigma::real, l::real, p::real)::matrix[m,n]
    gp_dot_prod_cov(x::real[n], sigma::real)::matrix[n,n]
    gp_dot_prod_cov(x1::real[m], x2::real[n], sigma::real)::matrix[m,n]

    "Invert a permutation of 1:n so the result at position x[i] equals i."
    Base.invperm(x::int[n])::int[n] = begin
        rv = rep_array(0, n)
        for i in 1:n
            rv[x[i]] = i
        end
        rv
    end

    # Assemble a full vector from observed and imputed-missing parts.
    # Emitted into `transformed_parameters` by the body pre-pass when a
    # partly-missing data vector is detected (auto-detect Union{Missing}).
    "Reassemble observed and imputed entries into their original positions using the two index arrays."
    @juliacompat merge_missing(y_obs::vector[n_obs], y_mis::vector[n_mis], ii_obs::int[n_obs], ii_mis::int[n_mis])::vector[n_obs+n_mis] = begin
        y::vector[n_obs+n_mis]
        for i in 1:n_obs
            y[ii_obs[i]] = y_obs[i]
        end
        for i in 1:n_mis
            y[ii_mis[i]] = y_mis[i]
        end
        y
    end

    # The values a `@scan` reads back from a partly missing series, laid out
    # like the series (`_missing_series_prelude`, missing_scans.jl). `ii[i]` is
    # `k > 0` for the `k`-th observed value, `-k` for the `k`-th imputed one,
    # and `0` for an entry after the series' last observed one, which no
    # density reads (its draw is in generated quantities).
    "Lay observed and imputed entries out over a series' positions using its position codes, with zero after the last observed entry."
    @juliacompat merge_scan_missing(y_obs::vector[n_obs], y_mis::vector[n_mis], ii::int[n])::vector[n] = begin
        y::vector[n]
        for i in 1:n
            if ii[i] > 0
                y[i] = y_obs[ii[i]]
            elseif ii[i] < 0
                y[i] = y_mis[0 - ii[i]]
            else
                y[i] = 0.0
            end
        end
        y
    end
    "Lay observed entries out over a series' positions using its position codes, with zero after the last observed entry."
    @juliacompat merge_scan_missing(y_obs::vector[n_obs], ii::int[n])::vector[n] = begin
        y::vector[n]
        for i in 1:n
            if ii[i] > 0
                y[i] = y_obs[ii[i]]
            else
                y[i] = 0.0
            end
        end
        y
    end
end
# `reshape` keeps the element type, so a column of reshaped Boolean data is a mask, and
# so is a column of one group of a list of Boolean matrices (`_ragged_matrix_group`).
_tracetype_by_head(::typeof(builtin.reshape), x::CanonicalExpr{typeof(builtin.reshape),<:Tuple{<:StanExpr2{<:types.bool,1},<:StanExpr2{<:types.int,0},<:StanExpr2{<:types.int,0}}}, context) =
    StanType(types.bool, (x.args[2], x.args[3]))

# The other companions of the six bounded combinators above. All are the same
# reductions of the scalar density and the scalar draw, so only the names, the
# bounds and the documentation differ. `jbroadcasted` emits an explicit
# `for i in 1:n` loop, so an empty observation or token runs zero iterations and
# needs no guard (todo 19n8abc).
for (head, bounds, law, draw, sized_draw) in (
    (:lower_conditioning, (:lo,),
        "the base log probability minus log P(Y >= lo), with -infinity outside the allowed interval",
        "Draw from the base distribution conditional on Y >= lo; use inverse-CDF sampling after 100 unsuccessful base draws.",
        "Draw independently from the base distribution conditional on Y >= lo; use inverse-CDF sampling after 100 unsuccessful base draws."),
    (:upper_conditioning, (:hi,),
        "the base log probability minus log P(Y <= hi), with -infinity outside the allowed interval",
        "Draw from the base distribution conditional on Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws.",
        "Draw independently from the base distribution conditional on Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws."),
    (:conditioning, (:lo, :hi),
        "the base log probability minus log P(lo <= Y <= hi), with -infinity outside the allowed interval",
        "Draw from the base distribution conditional on lo <= Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws.",
        "Draw independently from the base distribution conditional on lo <= Y <= hi; use inverse-CDF sampling after 100 unsuccessful base draws."),
    (:lower_clamping, (:lo,),
        "the censored log likelihood: log P(Y <= lo) at lo, the base log probability in the interior, and -infinity outside the limits",
        "Draw from the base distribution and return max(Y, lo), placing out-of-range draws at their censoring limits.",
        "Draw from the base distribution and return max(Y, lo), placing out-of-range draws at their censoring limits."),
    (:upper_clamping, (:hi,),
        "the censored log likelihood: log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits",
        "Draw from the base distribution and return min(Y, hi), placing out-of-range draws at their censoring limits.",
        "Draw from the base distribution and return min(Y, hi), placing out-of-range draws at their censoring limits."),
    (:clamping, (:lo, :hi),
        "the censored log likelihood: log P(Y <= lo) at lo and log P(Y >= hi) at hi, the base log probability in the interior, and -infinity outside the limits",
        "Draw from the base distribution and return min(max(Y, lo), hi), placing out-of-range draws at their censoring limits.",
        "Draw from the base distribution and return min(max(Y, lo), hi), placing out-of-range draws at their censoring limits."),
)
    for (kind, T) in ((:lpdf, :real), (:lpmf, :int))
        lpxf, lpxfs = Symbol(head, :_, kind), Symbol(head, :_, kind, :s)
        @eval @deffun @stanonly begin
            @doc $(string("Sum ", law, " over observations.")) $lpxf(y::anything[n], family, $(bounds...), args...)::real =
                sum($lpxfs(y, family, $(bounds...), args...))
            @doc $(string("Return ", law, " for each observation.")) $lpxfs(y::$T, family, $(bounds...), args...) =
                $lpxf(y, family, $(bounds...), args...)
            @doc $(string("Return ", law, " for each observation.")) $lpxfs(y::anything[n], family, $(bounds...), args...)::vector[n] =
                jbroadcasted($lpxf, y, family, $(bounds...), args...)
        end
    end
    rng, cell = Symbol(head, :_rng), Symbol(head, :_cell_rng)
    @eval @deffun @stanonly begin
        @doc $draw $cell(dummy, family, $(bounds...), args...) =
            $rng(family, $(bounds...), args...)
        @doc $sized_draw $rng(vector[n], family, $(bounds...), args...)::vector[n] =
            jbroadcasted($cell, rep_vector(0., n), family, $(bounds...), args...)
        @doc $sized_draw $rng(real[n], family, $(bounds...), args...)::real[n] =
            to_array_1d(jbroadcasted($cell, rep_vector(0., n), family, $(bounds...), args...))
        @doc $sized_draw $rng(int[n], family, $(bounds...), args...)::int[n] =
            jbroadcasted($cell, rep_array(0, n), family, $(bounds...), args...)
    end
end
# A joint family's observation has one density however many coordinates it has, so
# its pointwise companion is the `_lpdf` itself. The explicit `::real` is REQUIRED:
# without it the varargs signature monomorphises to a Stan function with return type
# `anything`, which `stanc` rejects (a constrained per-cell parameter in a plate,
# `cell[g] ~ dirichlet(…)`, fetches `dirichlet_lpdfs`; snag
# plate-constraine-90607054).
for dist in (:multi_normal, :multi_normal_cholesky, :multi_normal_prec, :multi_student_t,
             :multi_student_t_cholesky, :wishart, :inv_wishart, :wishart_cholesky,
             :inv_wishart_cholesky, :lkj_corr, :lkj_corr_cholesky, :dirichlet)
    doc = "Return the $(replace(string(dist), '_' => ' ')) log density for each whole multivariate observation, without splitting its coordinates."
    @eval @deffun @stanonly @doc $doc $(Symbol(dist, :_lpdfs))(args...)::real = $(Symbol(dist, :_lpdf))(args...)
end
# `weighted` and `interval_censored` draw from the base family itself: a sized
# draw forwards the token to that family's own companion and inherits its guard.
for (rng, bounds, draw) in (
    (:weighted_rng, (:weight,),
        "Draw from the base distribution; likelihood weights do not change its predictive distribution."),
    (:interval_evidence_impl_rng, (:lo, :hi),
        "Draw on the original base-distribution scale; interval evidence does not censor the predictive draw."),
), T in (:real, :vector, :int)
    @eval @deffun @doc $draw @stanonly $rng($T[n], family, $(bounds...), args...) =
        predictive(family, $T[n], args...)
end

# --- Concatenation of three or more operands ----------------------------------
# `hcat`, `append_col` and `append_row` of three or more operands lower at trace
# time to a balanced tree of Stan's binary `append_col` / `append_row` (snag
# `generate-stan-wi-ade7712e`). Their vararg definitions peel one operand per
# call, and Stan has no varargs, so each arity was its own UDF: K columns gave K
# overloads of up to K parameters, O(K²) source and trace work (K = 48: 55 KB of
# Stan, about a minute to generate), and a left-nested chain that copies
# O(n·K²) values per evaluation. The tree is K - 1 native calls nested
# ⌈log₂ K⌉ deep and copies O(n·K·log K).
#
# Only the operand shapes the vararg definitions accept take the tree, and each
# gives the result type the definition gives; any other call keeps the
# definition and its diagnostic. Two scalars cannot meet in a binary call, so a
# run of them becomes one literal first. The Julia methods are unchanged.
const _NaryConcat = Union{typeof(hcat),typeof(append_col),typeof(append_row)}
_concat_binary(::typeof(append_row)) = append_row
_concat_binary(_) = append_col
_concat_is(a::StanExpr, T) = (ct = center_type(a); ct <: T && stan_ndim(a) == r_ndim(ct))
_concat_is(_, T) = false
_concat_scalar(a::StanExpr) = stan_ndim(a) == 0 && center_type(a) <: types.real
_concat_scalar(::Real) = true
_concat_scalar(_) = false
# The shapes whose left fold the vararg definition accepts. `hcat` has a
# signature for a vector or matrix followed by a vector.
_concat_tree_shape(::typeof(hcat), args) =
    _concat_is(first(args), Union{types.vector,types.matrix}) &&
    all(a -> _concat_is(a, types.vector), args[2:end])
_concat_tree_shape(f, args) = _concat_containers(f, args) || _concat_with_scalars(f, args)
_concat_containers(::typeof(append_col), args) =
    all(a -> _concat_is(a, Union{types.vector,types.matrix}), args) ||
    all(a -> _concat_is(a, types.row_vector), args)
_concat_containers(::typeof(append_row), args) =
    all(a -> _concat_is(a, types.vector), args) ||
    all(a -> _concat_is(a, Union{types.row_vector,types.matrix}), args)
# A scalar joins only its partner (`append_col(row_vector, real)`,
# `append_row(vector, real)`), and the left fold starts by joining the first two
# operands, so they cannot both be scalars.
_concat_partner(::typeof(append_col)) = types.row_vector
_concat_partner(::typeof(append_row)) = types.vector
_concat_with_scalars(f, args) =
    !(_concat_scalar(args[1]) && _concat_scalar(args[2])) &&
    all(a -> _concat_scalar(a) || _concat_is(a, _concat_partner(f)), args)
# Each run of two or more adjacent scalars becomes one literal of the partner
# container: `[a, b]'`, a vector, for `append_row`, and its transpose for
# `append_col`. A lone scalar then has a container on each side.
_concat_pack(f, args; info) = begin
    out = Any[]
    i = firstindex(args)
    while i <= lastindex(args)
        j = i
        while _concat_scalar(args[i]) && j < lastindex(args) && _concat_scalar(args[j + 1])
            j += 1
        end
        push!(out, j == i ? args[i] : _concat_literal(f, args[i:j]; info))
        i = j + 1
    end
    out
end
_concat_literal(::typeof(append_row), run; info) =
    forward!(CanonicalExpr(Val(:vect), run...); info)
_concat_literal(::typeof(append_col), run; info) =
    forward!(CanonicalExpr(adjoint, CanonicalExpr(Val(:vect), run...)); info)
_concat_tree(f, args; info) = length(args) == 1 ? only(args) : begin
    mid = cld(length(args), 2)
    forward!(CanonicalExpr(f,
        _concat_tree(f, args[firstindex(args):mid]; info),
        _concat_tree(f, args[mid+1:end]; info),
    ); info)
end
expand_inline_or_trace(x::CanonicalExpr{<:_NaryConcat}; info) =
    if length(x.args) >= 3 && isempty(x.kwargs) && isnothing(inline_body(x)) &&
            _concat_tree_shape(head(x), x.args)
        f = _concat_binary(head(x))
        _concat_tree(f, _concat_pack(f, collect(x.args); info); info)
    else
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
    end

# --- Sequential marginalization ------------------------------------------------
# `sequential_marginalize` is the general "integrate out a sequential latent" combinator: a
# forward filter over an observation series `y`, taking user PREDICT / OBSERVE /
# SIMULATE functions rather than fixed linear-algebra objects. Given an initial
# belief `b0` and
#   predict  :: belief -> belief             one-step state prediction
#   observe  :: (belief, yₜ) -> (belief, ℓₜ) condition on yₜ; ℓₜ = log p(yₜ|y₁:ₜ₋₁)
#   simulate :: belief -> (belief, yₜ)       draw yₜ from the one-step predictive
# it provides the marginal log-density ∑ₜ ℓₜ (`_lpdf`), the per-observation
# leave-future-out conditionals [ℓ₁ … ℓ_T] (`_lpdfs`) and forward-simulated
# predictive draws (`_rng`). `belief` may be any value (scalar, tuple, vector …)
# so long as the three functions agree on its type. Because Stan has no
# first-class functions the closures are resolved at trace time and inlined into
# one generated UDF per call site (the capture-dedup in `func_args` /
# `expand_call_args` lets predict/observe/simulate share captured parameters).
# A belief whose SIZE derives from a captured matrix (e.g. a Kalman `(m,P)` tuple
# where `m = A*m` is sized by the captured `A`) is fully supported: the hoisted
# capture's dims are materialized at the UDF body top (`int A_m = dims(A)[1];`,
# `functions.jl` `_capture_dim_binds`), so an EKF / matrix-Kalman expressed
# through this HOF transpiles and compiles. (The matrix-parameterized `kalman`
# family below remains the ergonomic shortcut for the linear-Gaussian case.)
@deffun @stanonly begin
    "Sum the conditional log probabilities from a user-supplied predict/update filter, integrating out the latent states."
    @lpxf sequential_marginalize_lpdf(y::anything[T], b0, predict, observe, simulate)::real =
        sum(sequential_marginalize_lpdfs(y, b0, predict, observe, simulate))
    "Return one conditional log probability per time step from a user-supplied predict/update filter, integrating out the latent states."
    sequential_marginalize_lpdfs(y::anything[T], b0, predict, observe, simulate)::vector[T] = begin
        # The `sm_` prefix only tells these locals apart from the model's names in
        # the emitted Stan. predict/observe/simulate may capture a variable of any
        # name: one the body uses gets another as a parameter
        # (`_capture_parameters`, closures.jl).
        sm_ll::vector[T]
        sm_b = b0
        for sm_t in 1:T
            sm_bp = predict(sm_b)
            sm_step = observe(sm_bp, y[sm_t])
            sm_b = sm_step[1]
            sm_ll[sm_t] = sm_step[2]
        end
        sm_ll
    end
    # Explicit `for sm_t in 1:T` loop — empty input runs zero iterations, no
    # guard (audit todo 19n8abc). Same for the `kalman` / `hmm_forward` draws.
    "Simulate an observation series by alternating prediction and simulation from the initial belief."
    sequential_marginalize_rng(vector[T], b0, predict, observe, simulate)::vector[T] = begin
        sm_yy::vector[T]
        sm_b = b0
        for sm_t in 1:T
            sm_bp = predict(sm_b)
            sm_step = simulate(sm_bp)
            sm_b = sm_step[1]
            sm_yy[sm_t] = sm_step[2]
        end
        sm_yy
    end
end

# --- Kalman filter (linear-Gaussian) -------------------------------------------
# Matrix-parameterized convenience family with two observation shapes:
#   SCALAR obs      `y ~ kalman(m0, P0, A, Q, c, r)` — yₜ = c'·zₜ + N(0, r),
#                    c::vector[K], r::real, y::vector[T].
#   MULTIVARIATE obs `y ~ kalman(m0, P0, A, Q, C, R)` — yₜ = C·zₜ + N(0, R),
#                    C::matrix[d,K], R::matrix[d,d], y::matrix[T,d] (row t = yₜ).
# zₜ = A·zₜ₋₁ + N(0, Q). Declared matrix dims keep the state size in UDF scope
# (unlike the closure route above). Returns the exact marginal log-density;
# `_lpdfs` gives the per-step one-step-ahead conditionals and `_rng`
# forward-simulates the series.
@deffun @stanonly begin
    "Sum the conditional log probabilities from the linear-Gaussian Kalman filter, integrating out the latent states."
    @lpxf kalman_lpdf(y::vector[T], m0::vector[K], P0::matrix[K,K],
                      A::matrix[K,K], Q::matrix[K,K], c::vector[K], r::real)::real =
        sum(kalman_lpdfs(y, m0, P0, A, Q, c, r))
    "Return one conditional log probability per time step from the linear-Gaussian Kalman filter, integrating out the latent states."
    kalman_lpdfs(y::vector[T], m0::vector[K], P0::matrix[K,K],
                 A::matrix[K,K], Q::matrix[K,K], c::vector[K], r::real)::vector[T] = begin
        ll::vector[T]
        m = m0
        P = P0
        for t in 1:T
            mp = A * m
            Pp = quad_form_sym(P, A') + Q
            yhat = c' * mp
            S = quad_form_sym(Pp, c) + r
            Kg = Pp * c / S
            m = mp + Kg * (y[t] - yhat)
            P = Pp - Kg * (c' * Pp)
            ll[t] = normal_lpdf(y[t], yhat, sqrt(S))
        end
        ll
    end
    "Simulate an observation series using the one-step predictive normal and its updated filtering state."
    kalman_rng(vector[T], m0::vector[K], P0::matrix[K,K],
               A::matrix[K,K], Q::matrix[K,K], c::vector[K], r::real)::vector[T] = begin
        yy::vector[T]
        m = m0
        P = P0
        for t in 1:T
            mp = A * m
            Pp = quad_form_sym(P, A') + Q
            yhat = c' * mp
            S = quad_form_sym(Pp, c) + r
            yt = normal_rng(yhat, sqrt(S))
            Kg = Pp * c / S
            m = mp + Kg * (yt - yhat)
            P = Pp - Kg * (c' * Pp)
            yy[t] = yt
        end
        yy
    end
end

# Multivariate-observation overloads of `kalman` (C::matrix[d,K], R::matrix[d,d];
# y::matrix[T,d], row t = yₜ). `@lhs` — not `@lpxf` — registers the base tracetype
# for this signature; the scalar block above already registered kalman's
# lpxf/rng/likelihood dispatch hooks, and one @lpxf per base name is the limit.
# Multiple dispatch selects this overload from the matrix argument shapes.
@deffun @stanonly begin
    "Sum the conditional log probabilities from the linear-Gaussian Kalman filter, integrating out the latent states."
    @lhs kalman_lpdf(y::matrix[T,d], m0::vector[K], P0::matrix[K,K],
                     A::matrix[K,K], Q::matrix[K,K], C::matrix[d,K], R::matrix[d,d])::real =
        sum(kalman_lpdfs(y, m0, P0, A, Q, C, R))
    "Return one conditional log probability per time step from the linear-Gaussian Kalman filter, integrating out the latent states."
    kalman_lpdfs(y::matrix[T,d], m0::vector[K], P0::matrix[K,K],
                 A::matrix[K,K], Q::matrix[K,K], C::matrix[d,K], R::matrix[d,d])::vector[T] = begin
        ll::vector[T]
        m = m0
        P = P0
        for t in 1:T
            mp = A * m
            Pp = quad_form_sym(P, A') + Q
            yhat = C * mp
            S = quad_form_sym(Pp, C') + R
            Kg = mdivide_right_spd(Pp * C', S)
            m = mp + Kg * (row(y, t)' - yhat)
            P = Pp - Kg * C * Pp
            ll[t] = multi_normal_lpdf(row(y, t)', yhat, S)
        end
        ll
    end
    "Simulate an observation series using the one-step predictive normal and its updated filtering state."
    kalman_rng(matrix[T,d], m0::vector[K], P0::matrix[K,K],
               A::matrix[K,K], Q::matrix[K,K], C::matrix[d,K], R::matrix[d,d])::matrix[T,d] = begin
        yy::matrix[T,d]
        m = m0
        P = P0
        for t in 1:T
            mp = A * m
            Pp = quad_form_sym(P, A') + Q
            yhat = C * mp
            S = quad_form_sym(Pp, C') + R
            yt = multi_normal_rng(yhat, S)
            Kg = mdivide_right_spd(Pp * C', S)
            m = mp + Kg * (yt - yhat)
            P = Pp - Kg * C * Pp
            yy[t,:] = yt'
        end
        yy
    end
end

# --- Hidden Markov model (discrete latent states) -------------------------------
# `y ~ hmm_forward(rho, Gamma, emit, emit_rng)` — forward-filter marginal
# likelihood for a K-state HMM (user decision `07j39xa`, option A). The emission
# is USER code: `emit(yₜ)::vector[K]` returns the per-state log-density row,
# closing over emission parameters like any HOF closure. An HMM couples each
# observation to the parameters through that user-chosen emission, so there is
# no fixed linear-algebra object to take as args (the `kalman` mold does not
# fit). The package owns the fixed forward recursion over the filtered state
# probs `alpha::vector[K]`, in log space via `log_sum_exp`; `emit_rng(k)`
# draws `yₜ | zₜ = k` for the `_rng` forward-simulation leg (`categorical_rng`
# draws the state, `one_hot_vector` re-points the belief at the draw). `K`
# unifies from the declared `rho::vector[K]` / `Gamma::matrix[K,K]` dims (the
# kalman pattern — no capture scoping work). `Gamma` is row-stochastic
# (`Gamma[m,n] = p(zₜ=n | zₜ₋₁=m)`), matching Stan's `hmm_marginal` convention.
# Internal locals are `hmm_`-prefixed, as `sequential_marginalize`'s are `sm_`.
# DISCRETE observations use the SAME bare spelling (`y ~ hmm_forward(…)`): Stan
# resolves a bare `~` to the `_lpdf`/`_lpmf` specialization by the variate type
# itself. The `hmm_forward_lpmf` wrapper below exists so the fetch can pull the
# `_lpmf` specialization INSTEAD of the `_lpdf` one for int lhs (a
# closure-specialised `_lpdf` wrapper with an int first arg is illegal Stan;
# see `_dual_lpmf_call`, lpxf_builtin.jl). Plain `@deffun`, deliberately NOT
# `@lpxf` (that would overwrite the base hooks). The `_lpdfs` leg is shared and
# obs-generic (`anything[T]`); the `int[T]` rng overload serves the GQ draw.
@deffun @stanonly begin
    "Sum the conditional log probabilities from the finite-state hidden Markov forward filter, integrating out the latent states."
    @lpxf hmm_forward_lpdf(y::anything[T], rho::vector[K], Gamma::matrix[K,K],
                           emit, emit_rng)::real =
        sum(hmm_forward_lpdfs(y, rho, Gamma, emit, emit_rng))
    "Sum the conditional log probabilities from the finite-state hidden Markov forward filter, integrating out the latent states."
    hmm_forward_lpmf(y::int[T], rho::vector[K], Gamma::matrix[K,K],
                     emit, emit_rng)::real =
        sum(hmm_forward_lpdfs(y, rho, Gamma, emit, emit_rng))
    "Return one conditional log probability per time step from the finite-state hidden Markov forward filter, integrating out the latent states."
    hmm_forward_lpdfs(y::anything[T], rho::vector[K], Gamma::matrix[K,K],
                      emit, emit_rng)::vector[T] = begin
        hmm_ll::vector[T]
        hmm_alpha = rho
        for hmm_t in 1:T
            hmm_ap = Gamma' * hmm_alpha
            hmm_joint = log(hmm_ap) + emit(y[hmm_t])
            hmm_ell = log_sum_exp(hmm_joint)
            hmm_alpha = exp(hmm_joint - hmm_ell)
            hmm_ll[hmm_t] = hmm_ell
        end
        hmm_ll
    end
    "Simulate latent transitions and emissions, applying a transition before the first observation."
    hmm_forward_rng(vector[T], rho::vector[K], Gamma::matrix[K,K],
                    emit, emit_rng)::vector[T] = begin
        hmm_yy::vector[T]
        hmm_alpha = rho
        for hmm_t in 1:T
            hmm_ap = Gamma' * hmm_alpha
            hmm_z = categorical_rng(hmm_ap)
            hmm_yt = emit_rng(hmm_z)
            hmm_alpha = one_hot_vector(rows(rho), hmm_z)
            hmm_yy[hmm_t] = hmm_yt
        end
        hmm_yy
    end
    "Simulate latent transitions and emissions, applying a transition before the first observation."
    hmm_forward_rng(int[T], rho::vector[K], Gamma::matrix[K,K],
                    emit, emit_rng)::int[T] = begin
        hmm_yy::int[T]
        hmm_alpha = rho
        for hmm_t in 1:T
            hmm_ap = Gamma' * hmm_alpha
            hmm_z = categorical_rng(hmm_ap)
            hmm_yt = emit_rng(hmm_z)
            hmm_alpha = one_hot_vector(rows(rho), hmm_z)
            hmm_yy[hmm_t] = hmm_yt
        end
        hmm_yy
    end
end

# Elementwise vectorised-lpdf/lpmf companions — one top-level @eval @deffun loop
# (mirrors the *_rng loop below). `deffun` maps over a begin-block statement-wise,
# so lifting these out of the @deffun block above is equivalent; `$(params...)`
# preserves each dist's exact param names so emitted Stan is byte-identical. Each
# dist gets a scalar-passthrough fallback + an `obs::anything[n]` broadcasted form.
# Joint dists (multi_normal/dirichlet), the matrix lkj form, the args...-splat
# forms (bernoulli/binomial), the GLM + ordered_logistic custom bodies, and dummy
# stay hand-written in the @deffun block above.
#
# `_elementwise_pointwise` marks a companion that broadcasts its scalar density
# over the observation (`jbroadcasted`, which aligns every array argument with
# it), so its family treats the elements independently. An exchangeable
# ordered prior relies on it (`_exchangeable_prior`, passes.jl). A family with
# a shared or row-structured argument (`categorical(p)`, `ordered_logistic(eta,
# c)`, the GLMs, a custom `@lpxf` family) is not one.
_elementwise_pointwise(f) = false
for lpmfs in (bernoulli_lpmfs, bernoulli_logit_lpmfs, binomial_lpmfs, binomial_logit_lpmfs)
    @eval _elementwise_pointwise(::typeof($lpmfs)) = true
end
# `std_normal` has no parameters; its observation's `y_likelihood` twin used to
# fail to trace for want of `std_normal_lpdfs` (todo 0s2pan0).
for (base, params) in (
    (:std_normal_lpdf, ()),
    (:normal_lpdf, (:loc, :scale)),
    (:cauchy_lpdf, (:loc, :scale)),
    (:lognormal_lpdf, (:loc, :scale)),
    (:gamma_lpdf, (:alpha, :beta)),
    (:beta_lpdf, (:alpha, :beta)),
    (:exponential_lpdf, (:rate,)),
    (:uniform_lpdf, (:lo, :hi)),
    (:neg_binomial_lpmf, (:alpha, :beta)),
    (:neg_binomial_2_lpmf, (:mu, :phi)),
    (:neg_binomial_2_log_lpmf, (:eta, :phi)),
    (:poisson_lpmf, (:lambda,)),
    (:poisson_log_lpmf, (:alpha,)),
    (:inv_gamma_lpdf, (:alpha, :beta)),
    (:double_exponential_lpdf, (:mu, :sigma)),
    (:logistic_lpdf, (:mu, :sigma)),
    (:weibull_lpdf, (:alpha, :sigma)),
    (:gumbel_lpdf, (:mu, :beta)),
    (:chi_square_lpdf, (:nu,)),
    (:skew_normal_lpdf, (:mu, :sigma, :alpha)),
    (:skew_double_exponential_lpdf, (:mu, :sigma, :tau)),
    (:frechet_lpdf, (:alpha, :sigma)),
    (:rayleigh_lpdf, (:sigma,)),
    (:loglogistic_lpdf, (:alpha, :beta)),
    (:von_mises_lpdf, (:mu, :kappa)),
    (:inv_chi_square_lpdf, (:nu,)),
    (:scaled_inv_chi_square_lpdf, (:nu, :sigma)),
    (:exp_mod_normal_lpdf, (:mu, :sigma, :lambda)),
    (:pareto_lpdf, (:y_min, :alpha)),
    (:pareto_type_2_lpdf, (:mu, :lambda, :alpha)),
    (:beta_binomial_lpmf, (:trials, :alpha, :beta)),
    (:student_t_lpdf, (:nu, :loc, :scale)),
)
    lpdfs = Symbol(base, :s)
    @eval @deffun @doc "Return the normalized log probability for a single observation." @stanonly $lpdfs(args...) = $base(args...)
    @eval @deffun @doc "Return one normalized log probability per observation, broadcasting distribution parameters elementwise." @stanonly $lpdfs(obs::anything[n], $(params...)) = jbroadcasted($lpdfs, obs, $(params...))
    @eval _elementwise_pointwise(::typeof($lpdfs)) = true
end

# --- Ragged vector/matrix usertypes + Julia-dispatched accessors -------------
# A ragged vector is conceptually `Vector{<:AbstractVector{<:Real}}` — a
# variable-length collection of real subvectors. A RaggedMatrix uses the same
# flat-memory scheme for varying matrix shapes and carries per-group row/column
# sizes. SLIC encodes either as a tagged ntup with fields:
#   mem  :: vector[total]   — concatenation of all subvectors
#   ends :: int[n_groups]   — inclusive 1-based end index of each subvector
# Standard Julia dispatch on the `RaggedVector` tag drives `length(rv)`
# / `rv[i]` so users don't need bespoke `ragged_*` accessors.
@usertype struct RaggedVector
    mem  :: vector
    ends :: int[]
end
@usertype struct RaggedMatrix
    mem  :: vector
    ends :: int[]
    rows :: int[]
    cols :: int[]
end
# Two-level ragged data (`Vector{Vector{Vector{<:Real}}}`): a vector of
# RaggedVectors. `mem` concatenates every innermost vector, `ends` holds the
# inclusive end of each innermost vector in `mem` (as a RaggedVector's `ends`), and
# `groups` the inclusive end of each outer group counted in innermost vectors. So
# `x[e]` is the RaggedVector of group `e`'s vectors and `x[e][s]` one vector.
@usertype struct NestedRaggedVector
    mem    :: vector
    ends   :: int[]
    groups :: int[]
end
# The columns / rows of a matrix as a container ("EachCol / EachRow" below).
@usertype struct EachCol
    X :: matrix
end
@usertype struct EachRow
    X :: matrix
end
const _RaggedContainer = Union{RaggedVector,RaggedMatrix,NestedRaggedVector}
const _MatrixView = Union{EachCol,EachRow}
const _PairedContainer = Union{_RaggedContainer,_MatrixView}
# Built-in usertypes get aliased into the `builtin` submodule so SLIC's
# `_is_builtin_name` lookup picks them up at any user `@slic` site —
# same convention used for `vector`/`real`/etc. above.
for T in Base.uniontypes(_PairedContainer)
    @eval builtin const $(nameof(T)) = $T
end

# Ragged DATA (`Vector{Vector{<:Real}}`) → nominal `RaggedVector` at ingest, so it is a
# first-class indexable container in ANY model body (`y[g]` slices to the g-th group
# vector), not only inside a plate. Both components are DATA, so a materialised
# `tuple(vector, array[] int)` data var is legal — the compile-time-pairing dance
# (above) exists only to avoid an int *parameter* tuple. Because
# `RaggedVector <: types.usertype <: types.ntup` with `arg_types` keyed `(:mem, :ends)`,
# every existing certified-ntup consumer (`_ragged_group_arg`, `_plate_is_ragged_iterable`)
# keeps matching; the NEW `y[g]`-anywhere capability comes from `RaggedVector`'s getindex
# dispatch (a bound data name is not a construction → the tuple-representation UDF).
# (decision 2026-07-17T00-14-01-598-1g0cf6y, approach B — unify data/param ragged carriers.)
stan_type(expr, value::AbstractVector{<:AbstractVector{<:Real}}; kwargs...) =
    _ragged_data_type(RaggedVector, expr, to_ragged(value); kwargs...)
# Each component of the encoded `r` is ordinary data (`<expr>_mem`, `<expr>_ends`, …).
_ragged_data_type(T, expr, r::NamedTuple; kwargs...) = StanType(T, tuple();
    arg_types=NamedTuple{keys(r)}(map((k, v) -> stan_type(Symbol(expr, "_", k), v), keys(r), values(r))),
    value=r, kwargs...,
)

# `RaggedMatrix` extends the same flat-memory representation to matrix-valued
# groups. `ends` indexes each flattened matrix, while data-qualified `rows` and
# `cols` reconstruct the selected group with `to_matrix`. Matrix DATA
# (`Vector{<:AbstractMatrix{<:Real}}`, e.g. one design matrix per group) ingests as
# one, so `X[g]` is the g-th matrix anywhere (snag `ragged-matrix-da-163255e9`).
stan_type(expr, value::AbstractVector{<:AbstractMatrix{<:Real}}; kwargs...) =
    _ragged_data_type(RaggedMatrix, expr, to_ragged(value); kwargs...)
# Three-level vector DATA (`Vector{Vector{Vector{<:Real}}}`, e.g. readings per
# subject per endpoint) ingests as a `NestedRaggedVector`: one data tuple
# `tuple(vector, array[] int, array[] int)`, integer memory staying integer as for
# a RaggedVector. `x[e]` is group `e`'s RaggedVector anywhere the model reads it.
stan_type(expr, value::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}}; kwargs...) =
    _ragged_data_type(NestedRaggedVector, expr, to_ragged(value); kwargs...)

# A `RaggedVector` is a COMPILE-TIME pairing of its two components, never a
# materialised Stan tuple. Reason: when `mem` is parameter-derived
# (transformed parameters) and `ends` is data — the ragged constrained
# parameter case — the tuple `(mem, ends)` would land in `transformed
# parameters` as `tuple(vector, array[] int)`, and Stan forbids an
# integer-valued (transformed) parameter (the `ends` component):
# "(Transformed) Parameters cannot be integers." Bundling `mem` with `ends`
# also poisons every group-size expression, since `ragged_length(rv, i)`
# would carry `mem`'s parameter qual into a Stan size declaration.
#
# So the constructor binds VERBATIM (emitting no Stan statement, like a
# closure) and `length(rv)` / `rv[i]` / `rv.field` lower to expressions over
# the SEPARATE `mem` (vector) and `ends` (int[]) StanExprs. Every offset and
# group length then references only `ends` (data), keeping them data-qualified
# — so the per-group slice `rv[g] = mem[start(g):end(g)]` is valid Stan (a
# parameter vector sliced by data indices). The all-data case (both components
# data) lowers identically, just landing in `transformed data`.

# `ends`-array-taking ragged offset accessors: data-computable (the offsets
# depend only on the data `ends` array), so they stay legal inside Stan size
# declarations. Overloads of the legacy `x::ntup` accessors above — additive,
# so no `@builtin_module` manifest edit (and no live-app const wedge, §R13).
@deffun begin
    "Return the one-based start of group i in flat storage: 1 for the first group, otherwise the previous inclusive end plus 1."
    @juliacompat ragged_start(ends::int[k], i::int)::int = if i == 1
        1
    else
        1 + ends[i-1]
    end
    "Return the inclusive end of group i in flat storage."
    @juliacompat ragged_end(ends::int[k], i::int)::int = ends[i]
    # Data-qualified group length: `ragged_length(ends, g)` is legal in a Stan
    # size declaration, so a downstream `z::vector[ragged_length(ends, g)]` param
    # can be sized by a group. (`length(rv[g])` would instead be `num_elements`
    # of a parameter-valued slice, which — like `length(<any param vector>)` —
    # is not folded to a data size, §R9; size from `ends` for a top-level decl.)
    "Return the length of group i from its inclusive start and end; an empty group has length zero."
    @juliacompat ragged_length(ends::int[k], i::int)::int = ragged_end(ends, i) - ragged_start(ends, i) + 1
end

# Tuple-representation accessors (retained). These fire when a RaggedVector is
# a genuine Stan tuple VALUE — i.e. a `@deffun`/sub-model PARAMETER of type
# RaggedVector, where `rv` is a bound name (not a construction). There the tuple
# is a legal function-argument type (Stan forbids an int tuple only as a
# top-level (transformed) parameter DECLARATION, not as a function arg), so
# passing the whole RaggedVector into a function keeps its size info intact.
@deffun begin
    "Return the number of groups, which is also the final one-based index."
    Base.length(rv::RaggedVector)::int = size(rv.ends)
    "Return the number of groups, which is also the final one-based index."
    Base.lastindex(rv::RaggedVector)::int = size(rv.ends)
    "Return the contiguous flat-storage slice for ragged group i."
    Base.getindex(rv::RaggedVector, i::int)::typeof(rv.mem[1])[ragged_length(rv, i)] =
        rv.mem[ragged_start(rv, i):ragged_end(rv, i)]
    "Return the number of groups, which is also the final one-based index."
    Base.length(rv::RaggedMatrix)::int = size(rv.ends)
    "Return the number of groups, which is also the final one-based index."
    Base.lastindex(rv::RaggedMatrix)::int = size(rv.ends)
    "Reconstruct ragged matrix i from its flat slice in column-major order and its stored row and column counts."
    Base.getindex(rv::RaggedMatrix, i::int)::matrix[rv.rows[i],rv.cols[i]] =
        to_matrix(
            rv.mem[ragged_start(rv, i):ragged_end(rv, i)],
            rv.rows[i],
            rv.cols[i],
        )
    # Downstream cast: view a ragged flat `(mem, ends)` — e.g. a ragged `plate`
    # result — as a dense `matrix[K, N]`, column `i` = group `i`, WHEN every group
    # is the same length `K`. A plate returns ragged by default (its cell width is
    # not statically fixed); `as_matrix` is how the author ASSERTS uniformity so the
    # result supports matrix arithmetic (`as_matrix(pred) * w`). The per-group
    # equal-length loop `reject`s a genuinely ragged value at runtime; `mem` is
    # group-concatenated, so column-major `to_matrix` lands each group in its own
    # column. `ends` is data, so the `matrix[ragged_length(ends,1), n]` result size
    # is data-qualified. The user-facing 1-arg `as_matrix(rv::RaggedVector)` is
    # lowered to this 2-arg impl by the inline hook below. Snag
    # plate-return-tup-5c3fa1c8 (BRM); NO auto-lowering — this is the explicit
    # downstream override the plate contract intends.
    "Place each ragged group in one matrix column; reject unless every group has the same length."
    as_matrix(mem::vector[m], ends::int[n])::matrix[ragged_length(ends, 1), n] = begin
        k = ragged_length(ends, 1)
        for i in 1:n
            @stan_assert ragged_length(ends, i) == k "as_matrix: the ragged value is not a matrix — group i has a different length than group 1; every group must be the same length to view it as a matrix[K, N]. Keep it ragged (index per group with rv[g] / the descriptor's segments) if the widths genuinely differ."
        end
        to_matrix(mem, k, n)
    end
end

# Two-level ragged offsets (`NestedRaggedVector`). Outer group `e` spans the
# innermost vectors `ragged_start(groups, e):ragged_end(groups, e)`, so its flat
# memory runs from the entry after the vectors before it to the end of its last
# vector, and its own RaggedVector ends are those vectors' ends counted from that
# start. Every value depends only on the data `ends` and `groups`, so it sizes
# declarations: `@juliacompat`.
@deffun begin
    "Return the number of flat-storage entries in groups 1 through j; zero when j is zero."
    @juliacompat ragged_prefix(ends::int[k], j::int)::int = if j == 0
        0
    else
        ends[j]
    end
    "Return the one-based flat-storage start of outer group e of a two-level ragged value."
    @juliacompat nested_ragged_start(ends::int[k], groups::int[m], e::int)::int =
        ragged_prefix(ends, ragged_start(groups, e) - 1) + 1
    "Return the inclusive flat-storage end of outer group e of a two-level ragged value."
    @juliacompat nested_ragged_end(ends::int[k], groups::int[m], e::int)::int =
        ragged_prefix(ends, ragged_end(groups, e))
    "Return the inner ends of outer group e, counted from that group's own flat-storage start."
    @juliacompat nested_ragged_ends(ends::int[k], groups::int[m], e::int)::int[ragged_length(groups, e)] = begin
        lo = ragged_start(groups, e)
        n = ragged_length(groups, e)
        before = ragged_prefix(ends, lo - 1)
        rv::int[n]
        for j in 1:n
            rv[j] = ends[lo + j - 1] - before
        end
        rv
    end
end
# A bound `NestedRaggedVector` (a data tuple, a `@deffun` argument) counts its
# outer groups; `x[e]` is lowered by the hook below, since a `@deffun` cannot
# return a RaggedVector.
@deffun begin
    "Return the number of outer groups, which is also the final one-based index."
    Base.length(rv::NestedRaggedVector)::int = size(rv.groups)
    "Return the number of outer groups, which is also the final one-based index."
    Base.lastindex(rv::NestedRaggedVector)::int = size(rv.groups)
end

# Group selection `rv[idx]` and group reductions `sum(rv)` / `mean(rv)` over a
# ragged value's flat `(mem, ends)`, lowered by the hooks below. A RaggedVector is a
# vector of groups, as Julia's vector of vectors: `rv[idx]` is the groups `idx`, and
# `sum(rv)` adds the groups elementwise (`rv[1] + rv[2] + …`). The selection offsets
# depend only on the data `ends` and `idx`, so they size declarations and are
# evaluated in Julia by the descriptor: `@juliacompat`. Snag selecting-severa-027a8191.
@deffun begin
    # Length of the selected group `g`, which must be one of the groups.
    "Return the selected group length after checking that its one-based index is in range."
    @juliacompat ragged_select_length(ends::int[n], g::int)::int = begin
        @stan_assert g >= 1 && g <= n "RaggedVector selection: rv[idx] selects groups 1 to length(rv), and idx holds a value outside that range."
        ragged_length(ends, g)
    end
    # Number of entries in the groups `idx`.
    "Sum the lengths of the selected groups, including repeated selections."
    @juliacompat ragged_select_total(ends::int[n], idx::int[k])::int = begin
        total = 0
        for j in 1:k
            total = total + ragged_select_length(ends, idx[j])
        end
        total
    end
    # Inclusive ends of the groups `idx`, laid end to end: the selection's own ends.
    "Return cumulative inclusive ends for the selected groups in selection order."
    @juliacompat ragged_select_ends(ends::int[n], idx::int[k])::int[k] = begin
        rv::int[k]
        total = 0
        for j in 1:k
            total = total + ragged_select_length(ends, idx[j])
            rv[j] = total
        end
        rv
    end
    # Positions in `mem` of the groups `idx`, laid end to end: `mem[...]` gathers them.
    "Return flat-storage indices that gather the selected groups in order, preserving repeated selections."
    @juliacompat ragged_select_index(ends::int[n], idx::int[k])::int[ragged_select_total(ends, idx)] = begin
        total = ragged_select_total(ends, idx)
        rv::int[total]
        pos = 0
        for j in 1:k
            for e in ragged_start(ends, idx[j]):ragged_end(ends, idx[j])
                pos = pos + 1
                rv[pos] = e
            end
        end
        rv
    end
    # `rv[1] + rv[2] + … + rv[n]`; every group must have the length of group 1.
    "Add ragged groups elementwise; reject unless every group has the same length."
    ragged_sum(mem::vector[m], ends::int[n])::vector[ragged_length(ends, 1)] = begin
        k = ragged_length(ends, 1)
        rv = rep_vector(0.0, k)
        for i in 1:n
            @stan_assert ragged_length(ends, i) == k "sum: the RaggedVector's groups have different lengths. sum(rv) adds the groups elementwise (rv[1] + rv[2] + ...), so every group must have the same length; sum(rv.mem) is the total of every entry."
            rv = rv + mem[ragged_start(ends, i):ragged_end(ends, i)]
        end
        rv
    end
    "Add ragged groups elementwise; reject unless every group has the same length."
    ragged_sum(mem::int[m], ends::int[n])::int[ragged_length(ends, 1)] = begin
        k = ragged_length(ends, 1)
        rv = rep_array(0, k)
        for i in 1:n
            @stan_assert ragged_length(ends, i) == k "sum: the RaggedVector's groups have different lengths. sum(rv) adds the groups elementwise (rv[1] + rv[2] + ...), so every group must have the same length; sum(rv.mem) is the total of every entry."
            lo = ragged_start(ends, i)
            for j in 1:k
                rv[j] = rv[j] + mem[lo + j - 1]
            end
        end
        rv
    end
    "Average ragged groups elementwise; every group must have the same length."
    ragged_mean(mem::anything[m], ends::int[n])::vector[ragged_length(ends, 1)] =
        to_vector(ragged_sum(mem, ends)) / n
end

# A container's constructor binds verbatim into `info` (mirrors the closure
# verbatim-bind) so its component StanExprs survive, and emits no Stan
# declaration (`nothing` → `forward!(::BlockExpr)` skips it).
forward!(x::AssignmentExpr{Symbol,<:StanExpr2{<:_PairedContainer}}; info) = begin
    name, rhs = x.args
    name in keys(info) && _is_submodel_info(info) && return nothing
    held = _with_held_group(rhs; info)
    held === rhs || (rhs = held; x = remake(x, name, rhs))
    name in keys(info) && error(
        nameof(center_type(rhs)), ": rebinding `", _plain_local(name), "` is not supported. Stan code has it as ",
        join(keys(type(rhs).info.arg_types), ", ", " and "), ", whose sizes can't change. Give the new value another name.")
    shared = _trace_field(info, :shared_memory)
    # `c = b` in an inlined body that writes into neither is `b` itself in Julia (`_same_lists`).
    if haskey(type(rhs).info, :same_list)
        rhs = _without_mark(rhs, :same_list)
        # What a function computes from `b` is a list of its own.
        computed = _is_called(rhs) || _is_construction(rhs) && !(expr(_ragged_mem(rhs)) isa Union{Symbol,CanonicalExpr{typeof(getindex)}})
        shared === nothing || computed || (push!(shared, name); info[name] = rhs; return nothing)
        x = remake(x, name, rhs)
    end
    shared === nothing || delete!(shared, name)
    if !_is_model_decl_scope(info) || _is_inline_local_name(name)
        # What a function gives back is computed once, where it is assigned. Bound like a constructor,
        # every read would call the function again, with what its arguments hold by then. In Julia,
        # `c = b` copies if one of them is written into.
        if _is_called(rhs) || _is_stored(rhs)
            traced = invoke(forward!, Tuple{AssignmentExpr{Symbol,<:StanExpr}}, x; info)
            name in keys(info) && (info[name] = _with_present_sizes(info[name]; info))
            return traced
        end
        _is_construction(rhs) && (rhs = _with_own_memory(rhs, name; info))
    elseif _is_called(rhs) && _draws_random(rhs)
        return invoke(forward!, Tuple{AssignmentExpr{Symbol,<:StanExpr}}, x; info)
    elseif _is_construction(rhs)
        rhs = _with_own_memory(rhs, name; info)
    end
    info[name] = rhs
    nothing
end
# `y = x[k]` and `y = 2.0 .* x[k]` keep the group of that `k`, so `k` is held.
_with_held_group(c; info) = c
_with_held_group(c::StanExpr2{<:RaggedVector}; info) = begin
    computed, record = _ragged_elementwise_record(c), _nested_ragged_record(c)
    if computed !== nothing
        operands = map(a -> _with_held_group(a; info), computed.operands)
        return all(map(===, operands, computed.operands)) ? c : forward!(CanonicalExpr(computed.f, operands...); info)
    end
    record === nothing || !any(n -> _can_change(n; info), _read_names(record.group)) ? c : _read_group(record, _hold_source(record.group; info); info)
end
_is_called(c) = expr(c) isa CanonicalExpr && !_is_construction(c) && !(expr(c) isa _FieldRead)
# A local variable or a field of one, not an argument, which Stan code can't write into.
_is_stored(c) = expr(c) isa Symbol ? get(type(c).info, :decl_role, nothing) === :derived : _is_field(expr(c)) && _is_stored(expr(c).args[1])
# What is computed from the list has the size that the list has, also if the count that gave it changes.
_with_present_sizes(c; info) = c
_with_present_sizes(c::StanExpr2{<:RaggedVector}; info) = begin
    T = type(c)
    (_is_model_decl_scope(info) || !any(n -> _can_change(n; info), _read_names(map(stan_size, Tuple(values(T.info.arg_types)))))) && return c
    sized(i, A) = StanType(center_type(A), (_trace_stan_call(length, _ragged_field(c, i; info); info),), A.info)
    A = T.info.arg_types
    StanExpr(expr(c), StanType(center_type(T), stan_size(T), merge(T.info, (; arg_types=NamedTuple{keys(A)}(map(sized, (1, 2), values(A)))))))
end
# A list of vectors is a construction over the memory that a comprehension fills. Under another name
# it is a copy in Julia, if one of the two is written into, and `b[1:2]` and `2.0 .* b` are new
# vectors. So each name gets a memory of its own, unless nobody else has it (`_share_memory!`).
_with_own_memory(c, name; info) = c
_with_own_memory(c::StanExpr2{<:_RaggedContainer}, name; info) = begin
    x, pending = expr(c), _get_inline_pending(info)
    memory, shared, known = x.args[1], _trace_field(info, :shared_memory), _trace_field(info, :given_back)
    (pending === nothing || shared === nothing) && return c
    # Nobody can write into what a plate collects, and the plate around it knows its groups by this record.
    _is_model_decl_scope(info) && _nested_ragged_record(c) !== nothing && return c
    if _is_comprehension_name(expr(memory))
        # Under a name, Julia has copies of the vectors that are written into (`_note_statement!`). An
        # inlined body doesn't tell whether its caller writes into one that it was given.
        expr(memory) in shared || return (push!(shared, expr(memory)); _forget_copied!(known, expr(memory), name); c)
    elseif expr(memory) isa Symbol || !any(n -> _can_change(n; info), _read_names(memory))
        return c
    end
    own = _fresh_comprehension_result(info)
    push!(pending, _trace_scratch_wrap(forward!(CanonicalExpr(:(=), own, memory); info); info))
    # A submodel's variable has another name in Stan code.
    now = expr(info[own])
    push!(shared, now)
    # In a model, only an array that was declared can be written into, and so can its copy.
    _is_model_decl_scope(info) && expr(memory) isa Symbol && _is_fill_target(_current_variable(memory; info)) &&
        (info[own] = remake(info[own]; fresh_decl=true, decl_role=:fill))
    expr(memory) isa Symbol && haskey(known, expr(memory)) && (known[now] = copy(known[expr(memory)]); _forget_copied!(known, now, name))
    forward!(CanonicalExpr(head(x), info[own], x.args[2:end]...); info)
end
# The body with the variable `name` knows its own arrays, and not whether two of its arguments are the same.
_forget_copied!(known, memory, name) = _is_inline_local_name(name) ? haskey(known, memory) &&
    filter!(a -> _inline_body(first(a)) != _inline_body(name), known[memory]) : delete!(known, memory)
_inline_body(n) = (m = match(r"__il_\d+$", String(n)); m === nothing ? "" : m.match)
# An argument keeps its value, and so does a variable of a model, unless it was declared to be filled.
_can_change(n; info) = !_is_settled(n; info) && (_is_comprehension_name(n) || _is_inline_local_name(n) || (k = _variable_key(info, n); k !== nothing && info[k] isa StanExpr &&
    (_is_model_decl_scope(info) ? _is_fresh_decl(info[k]) : get(type(info[k]).info, :decl_role, nothing) !== nothing)))
# A number that the body assigns once keeps its value, and so does the index of a loop in its round.
_is_settled(n; info) = begin
    key, settled = _variable_key(info, n), _trace_field(info, :settled)
    # A list or a tuple can be written into, which is no assignment of its name.
    (key === nothing || settled === nothing || !_is_number(info[key])) && return false
    _is_inline_local_name(key) ? key in settled : any(f -> f.info === info, _stmt_frames(info)) &&
        maximum(f -> f.info === info ? _times_assigned(f.stmts, key) : 0, _stmt_frames(info)) == 1
end
# An inlined body gets new names, and a name can come back where a trace was undone.
_note_settled!(rename, stmts; info) = begin
    settled = _trace_field(info, :settled)
    settled === nothing || foreach(((n, own),) -> _times_assigned(stmts, n) == 1 ? push!(settled, own) : delete!(settled, own), pairs(rename))
end
# What only loops assign is another variable in each of them, so the largest count of one loop holds.
_times_assigned(x, name) = (n = _assignments(x, name); n.here == 0 ? n.most : n.here + n.inside)
_assignments(x, name) = (here=0, inside=0, most=0)
_assignments(xs::Union{Tuple,AbstractVector}, name) = foldl(xs; init=(here=0, inside=0, most=0)) do n, x
    m = _assignments(x, name)
    (here=n.here + m.here, inside=n.inside + m.inside, most=max(n.most, m.most))
end
_assignments(x::StanExpr, name) = _assignments(expr(x), name)
_assignments(x::Union{CanonicalExpr,Expr}, name) = begin
    _statement_head(x) in (:for, :while, :generator) && return (n = _times_assigned(x.args, name); (here=0, inside=n, most=n))
    assigning = _is_assigning(_statement_head(x))
    n = _assignments(assigning ? x.args[2:end] : x.args, name)
    # `k::int` without a value belongs to what is around the loops that assign `k`.
    (assigning ? _assigns(x.args[1], name) : _statement_head(x) === :(::) && _assigns(x, name)) ? merge(n, (; here=n.here + 1)) : n
end
_is_assigning(head) = head in (:(=), :+=, :-=, :*=, :/=, :^=, :÷=, :%=, Symbol(".="))
_statement_head(x::Expr) = x.head
_statement_head(x::CanonicalExpr) = head(x)
# Also in `(k, n) = …`, `(; k, n) = …`, `k::int = …`, and in a closure that assigns the variable outside, `outer(k) = …`.
_assigns(target, name) = target === name
_assigns(target::StanExpr, name) = _assigns(expr(target), name)
_assigns(target::Union{CanonicalExpr,Expr}, name) = _statement_head(target) in (:tuple, :nt, :parameters, :kw, :outer) ?
    any(a -> _assigns(a, name), target.args) : _statement_head(target) === :(::) && _assigns(target.args[1], name)
# The variables of an inlined body are gone after it, so a list that it gives back is nobody else's.
_release_memory!(value, stmts; info) = nothing
_release_memory!(value::StanExpr2{<:RaggedVector}, stmts; info) = begin
    shared = _trace_field(info, :shared_memory)
    shared !== nothing && _is_construction(value) && any(s -> _assigned_variable(s) === expr(_ragged_mem(value)) || _declares(s, expr(_ragged_mem(value))), stmts) &&
        delete!(shared, expr(_ragged_mem(value)))
    nothing
end
_declares(s, name) = false
_declares(s::StanExpr, name) = _declares(expr(s), name)
_declares(s::DeclExpr, name) = expr(s.args[1]) === name
_declares(s::CanonicalExpr{typeof(_loop_scratch)}, name) = _declares(only(s.args), name)
# A list stands for its memory and the group ends, so a change of a vector in it is none of the list.
_reads_changed(value::StanExpr2{<:_PairedContainer}, changes) = _is_construction(value) ? any(a -> _reads_changed(a, changes), expr(value).args) :
    invoke(_reads_changed, Tuple{StanExpr,Any}, value, changes)
_held_before(value::StanExpr2{<:_PairedContainer}, changes; info) = !_is_construction(value) ?
    invoke(_held_before, Tuple{StanExpr,Any}, value, changes; info) : !_reads_changed(value, changes) ? value :
    forward!(CanonicalExpr(head(expr(value)), map(a -> _held_before(a, changes; info), expr(value).args)...); info)
_share_memory!(value; info) = (shared = _trace_field(info, :shared_memory); shared === nothing ||
    union!(shared, Iterators.filter(_is_comprehension_name, _names_in!(Set{Symbol}(), value))); nothing)

# A container StanExpr is a COMPILE-TIME CONSTRUCTION iff its `expr` is the
# constructor `CanonicalExpr` — the model-body case a verbatim-bind produces.
# A container *parameter* inside a `@deffun` body is
# instead a bound Symbol and stays a real Stan tuple: the accessor hooks below
# fire ONLY for constructions, and a bound container reads through the
# tuple-representation UDFs above (`_trace_container_read`). This lets a carrier be
# passed to a function without losing its size info. Only the constructor counts:
# another call that yields a container, such as field `k` of a tuple that holds
# ragged values (`getfield(t, k)`, from a sub-model's `return (; a = rv_a, rv)` kept
# per cell), is bound like a Symbol, so `t.a.mem` reads `t.1.1`, not the tuple
# (snag `return-two-per-r-eae6be9c`).
_is_construction(c::StanExpr, T=_PairedContainer) = begin
    e = expr(c)
    e isa CanonicalExpr || return false
    h = head(e)
    h isa StanExpr && expr(h) isa Type && expr(h) <: T
end
_trace_container_read(x; info) = fold_shape_query(_trace_stan_expr(x, info))

# --- A tuple's parts that are data --------------------------------------------
# Stan keeps a tuple in one variable, and all of it depends on a parameter as soon as one part does.
# A declared size can't read any part of it then: `s = r.p[2]` with `r = (; q, p = a .* t)` was
# declared with the ends `r.2.2`, which stanc rejects, although they are the data `t.2` (snag
# ragged-value-in-23d58c57). So where a model reads an integer part that is data, or a container
# with such tables, it reads what the tuple was made from. In a `@deffun` body a size can read
# anything, so nothing changes there.
#
# What the new variable `target` was made from, if that is a tuple.
_note_tuple!(target, value; info) = nothing
_note_tuple!(target::StanExpr{Symbol}, value; info) = begin
    notes = _is_model_decl_scope(info) ? _trace_field(info, :tuple_values) : nothing
    notes === nothing && return
    # Another branch of an inlined body can have had a variable of this name.
    delete!(notes, expr(target))
    center_type(value) <: types.tup && !_in_compiler_loop(info) || return
    source = _tuple_source(value; info)
    source === nothing && return
    versions = something(source.versions, Dict{Symbol,Int}(n => _version(n; info) for n in _read_names(source.value)))
    notes[expr(target)] = (; source.value, versions, own=_version(expr(target); info), hoisted=IdDict{Any,Any}())
    nothing
end
# The traced value of a tuple, or of a part of one, where it can be told and still is the same. With
# it the `versions` of what it reads, or `nothing` for a value that is traced just now.
_tuple_source(x; info) = nothing
_tuple_source(x::StanExpr; info) = _tuple_source(x, expr(x); info)
_tuple_source(x, e; info) = nothing
_tuple_source(x, ::Union{TupleExpr,NamedTupleExpr}; info) = (; value=x, versions=nothing)
_tuple_source(x, e::Symbol; info) = begin
    note = _tuple_note(e; info)
    note === nothing || !_same_versions((e,), Dict(e => note.own); info) ? nothing : (; note.value, note.versions)
end
_tuple_source(x, e::CanonicalExpr; info) = begin
    _is_field(e) || return _is_construction(x, types.usertype) ? (; value=x, versions=nothing) : nothing
    around = _tuple_source(e.args[1]; info)
    around === nothing && return nothing
    part = _tuple_part(around.value, expr(around.value), e.args[2]; info)
    part isa StanExpr && _same_versions(_read_names(part), around.versions; info) || return nothing
    source = _tuple_source(part; info)
    source === nothing || source.versions === nothing ? (; value=part, around.versions) : source
end
# Part `k` of a tuple: what stands there if it is written out, else a read of it.
_tuple_part(x, ::Union{Symbol,CanonicalExpr}, k; info) = _is_construction(x, types.usertype) ?
    expr(x).args[expr(k)] : _trace_stan_expr(CanonicalExpr(Base.getfield, x, k), info)
_tuple_part(x, e::Union{TupleExpr,NamedTupleExpr}, k; info) = begin
    part = e.args[expr(k)]
    part isa StanExpr{<:KwExpr} ? expr(part).args[2] : part
end
_tuple_note(n; info) = (notes = _trace_field(info, :tuple_values); notes === nothing ? nothing : get(notes, n, nothing))
_version(n; info) = get(_trace_field(info, :versions), n, 0)
# In a loop of an inlined body, a statement that comes later can have changed any variable in the
# round before.
_same_versions(names, before; info) = _trace_field(info, :inlined, 0) < 2 &&
    all(n -> before === nothing || _version(n; info) == get(before, n, 0), names)
# The data that the integer part `x` of a tuple is, or `nothing`. What takes time to compute gets a
# variable in transformed data, one for all reads in the same block of statements. In a loop it is
# read from the tuple.
_data_part(x; info) = begin
    _is_model_decl_scope(info) && qual(x) != :data && center_type(x) <: types.int || return nothing
    source = _tuple_source(x; info)
    source === nothing && return nothing
    part = source.value
    center_type(part) <: types.int && qual(part) == :data && !cv(part) || return nothing
    _is_cheap_read(part) && return part
    pending, note = _get_inline_pending(info), _tuple_note(_written_variable(x); info)
    (pending === nothing || note === nothing || _plate_in_enclosing_loop(info) || _in_compiler_loop(info)) && return nothing
    block, held = get(note.hoisted, part, (nothing, nothing))
    block === pending && expr(held) in keys(info) && return held
    held = _hoist_index(part, :tuple_part_; info)
    note.hoisted[part] = (pending, held)
    held
end
_is_cheap_read(x) = x isa Union{Symbol,Integer}
_is_cheap_read(x::StanExpr) = _is_cheap_read(expr(x))
_is_cheap_read(x::CanonicalExpr) = (_is_size_call(x) || _is_field(x) || head(x) in (+, -, *, ÷) ||
    head(x) === getindex && all(i -> stan_ndim(type(i)) == 0, x.args[2:end])) && all(_is_cheap_read, x.args)
_or_data_part(read; info) = something(_data_part(read; info), read)
expand_inline_or_trace(x::CanonicalExpr{typeof(Base.getfield),<:Tuple{<:StanExpr2{<:types.tup},<:StanExpr2{<:types.int}}}; info) =
    _or_data_part(_trace_container_read(x; info); info)
# A container in a tuple as a construction over the tuple's memory and the data tables, if its
# tables are data. `EachCol` and `EachRow` have no tables, so one that a function returns becomes a
# construction too, and a column of it takes its size from the matrix's type.
_open_container(c; info) = begin
    (_is_construction(c) || !_is_model_decl_scope(info) || qual(c) == :data) && return c
    memory, tables... = [_trace_stan_expr(CanonicalExpr(Base.getfield, c, stan_expr(k, k)), info)
        for k in eachindex(values(type(c).info.arg_types))]
    parts = map(t -> _data_part(t; info), tables)
    any(isnothing, parts) ? c : forward!(CanonicalExpr(center_type(c), memory, parts...); info)
end
# A construction is no variable, but its components are (`_hold_value`).
_hold_value(x::CanonicalExpr, value::StanExpr2{<:_PairedContainer}; info) = _is_construction(value) ?
    forward!(remake(x, map(a -> _hold_source(a; info), x.args)...); info) : _hold_source(value; info)
_ragged_mem(rv::StanExpr) = expr(rv).args[1]
_ragged_ends(rv::StanExpr) = expr(rv).args[2]
_view_matrix(v::StanExpr) = expr(v).args[1]
# `rv.mem` / `rv.ends` / `EachCol(X).X` → the stored component; field access lowers
# to `getfield(rv, position)`, resolved against the constructor arguments here.
expand_inline_or_trace(x::CanonicalExpr{typeof(Base.getfield),<:Tuple{<:StanExpr2{<:_PairedContainer},<:StanExpr2{<:types.int}}}; info) =
    _is_construction(x.args[1]) ? expr(x.args[1]).args[expr(x.args[2])] : _or_data_part(_trace_container_read(x; info); info)
# `length(rv)` / `lastindex(rv)` → the number of groups, columns or rows, read off
# one component.
expand_inline_or_trace(x::CanonicalExpr{<:Union{typeof(length),typeof(lastindex)},<:Tuple{<:StanExpr2{<:_PairedContainer}}}; info) = begin
    c = _open_container(only(x.args); info)
    _is_construction(c) ? _construction_length(c; info) : _trace_container_read(x; info)
end
# `num_elements(rv)` → the numbers in all groups, as of an array of vectors (todo 0ue6n2j).
expand_inline_or_trace(x::CanonicalExpr{typeof(builtin.num_elements),<:Tuple{<:StanExpr2{<:_RaggedContainer}}}; info) =
    _trace_stan_call(builtin.num_elements, _ragged_field(_open_container(only(x.args); info), 1; info); info)
_construction_length(rv::StanExpr2{<:RaggedVector}; info) = begin
    nested = _nested_ragged_record(rv)
    nested === nothing ? _trace_stan_call(length, _ragged_ends(rv); info) :
        _trace_stan_call(builtin.ragged_length, nested.groups, nested.group; info)
end
_construction_length(rm::StanExpr2{<:RaggedMatrix}; info) = _trace_stan_call(length, _ragged_ends(rm); info)
_construction_length(x::StanExpr2{<:NestedRaggedVector}; info) = _trace_stan_call(length, expr(x).args[3]; info)
_construction_length(v::StanExpr2{<:EachCol}; info) = _trace_stan_call(builtin.cols, _view_matrix(v); info)
_construction_length(v::StanExpr2{<:EachRow}; info) = _trace_stan_call(builtin.rows, _view_matrix(v); info)
# `mem[start(tables…):stop(tables…)]`: one group of flat memory, cut at the offsets
# `start` and `stop` read from the container's tables.
_trace_group_span(mem, start, stop, tables...; info) = begin
    lo = _trace_stan_call(start, tables...; info)
    hi = _trace_stan_call(stop, tables...; info)
    _trace_stan_call(getindex, mem, _trace_stan_call(Colon(), lo, hi; info); info)
end
_trace_group(mem, ends, i; info) =
    _trace_group_span(mem, builtin.ragged_start, builtin.ragged_end, ends, i; info)

# Distribution arguments in a compiler-owned ragged prior loop are mapped only
# when their carrier is itself ragged. This keeps shared scalar/dense arguments
# shared and makes e.g. `p::simplex[Ks] ~ dirichlet(alpha)` index a ragged
# `alpha` as `alpha[g]` without inventing ambiguous auto-indexing for ordinary
# vectors.
expand_inline_or_trace(x::CanonicalExpr{typeof(_ragged_group_arg)}; info) = begin
    arg, g = x.args
    if center_type(arg) <: RaggedVector || center_type(arg) <: RaggedMatrix
        forward!(CanonicalExpr(getindex, arg, g); info)
    elseif center_type(arg) <: types.ntup && keys(type(arg).info.arg_types) == (:mem, :ends)
        # Fallback for a bare `(mem, ends)` ntup that is NOT the nominal
        # `RaggedVector`. Since 197f5be nested-vector DATA mints a `RaggedVector`
        # and so takes the branch above; this reaches only a hand-built
        # `(; mem, ends)` named-tuple carrier — still semantically ragged, so slice
        # this certified representation the same way. Dense vectors remain shared
        # distribution arguments because auto-indexing them would be ambiguous.
        mem = forward!(CanonicalExpr(Base.getfield, arg, 1); info)
        ends = forward!(CanonicalExpr(Base.getfield, arg, 2); info)
        _trace_group(mem, ends, g; info)
    else
        arg
    end
end

# --- ragged observation: generated-quantities companions ---------------------
# snag ragged-observati-6a26481b. `forward.jl` injects the gq twin loop as SOURCE,
# but source cannot spell family-companion selection (`rng_expr` / `lpxf_expr`,
# including the distribution-HOF specs in `lpxf_builtin.jl`). These two markers
# carry `(group prototype, base-family token, per-group args…)` through the
# retrace and rebuild the distribution call HERE, where the registry is in scope.
#
# Rebuilding the call rather than special-casing each family is what makes nested
# base-family HOFs (`weighted`, `conditioned`, `clamped`, …) route through the
# very same group RHS: `lpxf_expr`/`rng_expr`'s own HOF dispatch does the work.
_ragged_group_call(x::CanonicalExpr) = _normalized_hof_call(
    CanonicalExpr(_family_function(x.args[2]), x.args[3:end]...; x.kwargs...))
# The BASE family of a group RHS — one level through a distribution HOF, so
# `weighted(normal, w, …)` is judged by `normal`, exactly as `lpxf_expr` /
# `likelihood_expr` resolve it. The HOF itself has no `lpxf_expr` method.
_ragged_base_family(rhs::CanonicalExpr) = begin
    spec = _distribution_hof(head(rhs))
    isnothing(spec) ? head(rhs) : _distribution_hof_family(spec, rhs)
end
# A ragged observation's carrier and its family's probability KIND must agree: a
# discrete family (`_lpmf`) needs an INTEGER-valued group (an int-backed
# `RaggedVector` — `mem::array[] int`), a continuous family (`_lpdf`) a real
# `vector` group. A discrete draw into a real carrier (or a real draw into an
# int carrier) has no valid Stan form, so reject the MISMATCH at tracing with
# both the family and the carrier named. `ct` is the center type of the group
# slice (int for an integer ragged observation), so a discrete family over an
# integer ragged observation now lowers exactly like a real one (snag
# ragged-int-obser-771dd259 — the integer ragged carrier).
_ragged_carrier_kind(ct) = ct <: types.int ? :lpmf : :lpdf
_assert_ragged_family_carrier(rhs::CanonicalExpr, ct) = begin
    family = _ragged_base_family(rhs)
    kind = _probability_kind(family)
    kind === _ragged_carrier_kind(ct) || error(
        kind === :lpmf ?
        string("Ragged observation: family `", nameof(family), "` is discrete (resolves to ",
            nameof(lpxf_expr(family)), "), but the ragged observation is real-valued (`", _stan_type_name(ct),
            "`). A discrete family needs an INTEGER-valued ragged observation — pass ",
            "`Vector{Vector{Int}}` data (its groups then back an `array[] int`).") :
        string("Ragged observation: family `", nameof(family), "` is continuous (resolves to ",
            nameof(lpxf_expr(family)), "), but the ragged observation is integer-valued. Its ",
            "predictive draw has no integer form — pass real (`Float64`) ragged data, or use ",
            "a discrete family."),
    )
    rhs
end
# A group draw is the ONE place a family's SIZED rng companion becomes mandatory:
# a ragged group is a `vector`, so the scalar `foo_rng(args…)` Stan ships natively
# is not enough. Without a `foo_rng(vector[n], args…)::vector[n]` overload the
# failure surfaces from deep inside `tracetype` as an internal
# `` `tracetype` not defined for _arg30_2::anything ``, which names neither the
# family nor what is missing. Re-raise with both.
_ragged_dense_total_arg(::CanonicalExpr) = nothing
_ragged_dense_total_arg(rhs::CanonicalExpr{<:Union{typeof(builtin.multinomial),typeof(builtin.dirichlet_multinomial)}}) =
    length(rhs.args) == 2 && stan_ndim(rhs.args[2]) > 0 ? rhs.args[2] : nothing
_ragged_missing_sized_rng(rhs::CanonicalExpr, ct, detail) = begin
    family = _ragged_base_family(rhs)
    total = _ragged_dense_total_arg(rhs)
    total === nothing || error(
        "Ragged observation: family `", nameof(family), "` needs a scalar integer total ",
        "`N` per group, but received `", sigtype(type(total)), "`. Its sized predictive ",
        "companion exists. Ragged broadcasting slices ragged carriers; dense arguments ",
        "are passed whole to each group. Use `@plate for k in 1:G` and index each ",
        "per-group value explicitly, for example `ys[k] ~ ", nameof(family),
        "(parameters[k], totals[k])`. ", detail,
    )
    rng = try string(nameof(rng_expr(head(rhs)))) catch; string(nameof(family), "_rng") end
    shape = _stan_type_name(ct)
    error(
        "Ragged observation: family `", nameof(family), "` has no SIZED predictive ",
        "companion, so its per-group draw cannot be built. A ragged group is a Stan ",
        "`", shape, "`, not a scalar, so `", rng, "` needs the sized-token overload\n",
        "    @deffun ", rng, "(", shape, "[n], <the family's args…>)::", shape, "[n] = …\n",
        "alongside its scalar form — the same protocol every other vector-shaped ",
        "predictive draw uses (see `normal_rng(vector[n], …)` in `builtin.jl`). ", detail,
    )
end
_ragged_group_rng(token, rhs::CanonicalExpr, ct) = begin
    rv = try
        rng_expr(token, rhs)
    catch e
        _ragged_missing_sized_rng(rhs, ct, string("Underlying error: ", sprint(showerror, e)))
    end
    # A missing sized overload does not always THROW: `@deffun` dispatch can fall
    # through to an untyped/vararg form that traces to `anything`, which only fails
    # later, at the slice assignment, as an internal `` `tracetype` not defined for
    # _argNN::anything ``. Catch that shape here, where the family is still known.
    center_type(rv) === types.anything && _ragged_missing_sized_rng(
        rhs, ct, "It resolved to an untyped (`anything`) result instead.",
    )
    rv
end
expand_inline_or_trace(x::CanonicalExpr{typeof(_ragged_group_draw)}; info) = begin
    proto = x.args[1]
    ct = center_type(proto)
    rhs = _assert_ragged_family_carrier(_ragged_group_call(x), ct)
    # Sized token — the SAME protocol every other vector-shaped predictive draw
    # uses, so a custom `@lpxf` family only needs its ordinary sized
    # `foo_rng(vector[n], args…)::vector[n]` companion (stanblocks-use §8). For an
    # integer ragged observation `ct` is `int`, so the token selects the discrete
    # `foo_rng(int[n], …)::int[n]` overload (builtin.jl `$drng(int[n], …)` block).
    _ragged_group_rng(_shape_token(proto), rhs, ct)
end
expand_inline_or_trace(x::CanonicalExpr{typeof(_ragged_group_density)}; info) = begin
    rhs = _assert_ragged_family_carrier(_ragged_group_call(x), center_type(x.args[1]))
    # The AGGREGATE density of the whole group — one scalar. Never `_lpdfs`.
    lpxf_expr(x.args[1], rhs)
end

# --- direct family-companion calls on a ragged value ------------------------
# Decision `11dxlp0` (groupwise direct-call adapters). A `ys ~ foo(args…)` over a
# ragged `ys` already lowers group by group (above). A DIRECT call of one of the
# family's companions on a whole RaggedVector, typically inside another
# `@deffun`, used to fail: it traced with no Stan definition behind it and was
# refused as `foo_RaggedVector_lpdf`, or it typed as `anything`. Such a call now
# applies the same per-group protocol, with ragged arguments sliced per group and
# scalar or dense arguments shared:
#
#   foo_lpdf(ys, args…)    sum over g of foo_lpdf(ys[g], args_g…)        (real)
#   foo_lpdfs(ys, args…)   [foo_lpdf(ys[g], args_g…) for g]   (vector[length(ys)])
#   foo_rng(args…)         each group from foo_rng(vector[n_g], args_g…), as a
#                          RaggedVector with the first ragged argument's ends
#
# `foo_lpdfs` is groupwise, like a ragged observation's `<obs>_likelihood`: a
# group's density is joint for a vector family (`multi_normal`), so concatenating
# elementwise `_lpdfs` would change what the family means. Element-level
# pointwise values for factorising families are todo `1kf2m4c`.
#
# Only calls with no Stan definition take this path: a family that defines its
# own method for the whole RaggedVector (or accepts it untyped) keeps it, so no
# program that already compiled changes.
_companion_kind(f) = nothing
_companion_kind(f::Function) = begin
    parts = _companion_parts(nameof(f))
    parts === nothing || parts.kind === :cdf ? nothing : (parts.kind, string(parts.stem))
end
_is_ragged_value(a) = a isa StanExpr && center_type(a) <: RaggedVector
# The argument whose groups the call ranges over: the variate of a density, the
# first ragged argument of a draw. A draw that already takes a size token keeps
# the sized-token protocol.
_ragged_companion_carrier(::Val, args) =
    !isempty(args) && _is_ragged_value(first(args)) ? 1 : nothing
_ragged_companion_carrier(::Val{:draw}, args) =
    any(a -> a isa StanExpr2{<:types.tokenof}, args) ? nothing : findfirst(_is_ragged_value, args)
# The family's other companions share its module and base name (`foo_lpdfs` →
# `foo_lpdf`, `foo_rng` → `foo`); this is the naming every family registration
# uses (`builtin_module_names`, `@lpxf`).
_companion_sibling(f::Function, name) = begin
    mod = parentmodule(f)
    sym = Symbol(name)
    isdefined(mod, sym) || error(
        "`", nameof(f), "` on a RaggedVector applies the family per group, which needs ",
        "its companion `", name, "`; `", mod, "` defines no `", name, "`."
    )
    getproperty(mod, sym)
end
_ragged_companion_call(x::CanonicalExpr, rv; info) = begin
    any(_is_ragged_value, x.args) || return nothing   # every traced call passes here
    kind_base = _companion_kind(head(x))
    isnothing(kind_base) && return nothing
    kind, base = kind_base
    i = _ragged_companion_carrier(Val(kind), x.args)
    isnothing(i) && return nothing
    _fundef(x, _trace_context(info)) === nothing || return nothing
    isempty(x.kwargs) || error(
        "`", short_expr(x), "` applies `", nameof(head(x)), "` per group of a RaggedVector; ",
        "the per-group call takes positional arguments only, but keyword argument(s) ",
        join(keys(x.kwargs), ", "), " were given."
    )
    _lower_ragged_companion(Val(kind), head(x), base, x.args, i; info)
end
_lower_ragged_companion(::Val{:density}, f, base, args, i; info) =
    forward!(CanonicalExpr(ragged_group_density, f, args...); info)
_lower_ragged_companion(::Val{:pointwise}, f, base, args, i; info) = begin
    density = _companion_sibling(f, chop(String(nameof(f))))
    forward!(CanonicalExpr(ragged_group_pointwise, density, args...); info)
end
_lower_ragged_companion(::Val{:draw}, f, base, args, i; info) = begin
    layout = args[i]
    ct = _probability_kind(_companion_sibling(f, base)) === :lpmf ? types.int : types.vector
    mem = forward!(CanonicalExpr(Base.getfield, layout, 1); info)
    ends = forward!(CanonicalExpr(Base.getfield, layout, 2); info)
    total = _trace_stan_call(num_elements, mem; info)
    token = _type_token(ct, (total,))
    draws = forward!(CanonicalExpr(ragged_group_rng, token, f, layout, args...); info)
    # A draw must be made once: a RaggedVector over an unbound call would redraw
    # it at every use of the result, so the memory is bound first.
    forward!(CanonicalExpr(RaggedVector, _bind_ragged_draw(draws, nameof(f); info), ends); info)
end
_bind_ragged_draw(draws, fname; info) = begin
    pending = _get_inline_pending(info)
    pending === nothing && error(
        "`", fname, "` on a RaggedVector draws every group into one memory vector, which ",
        "needs a statement to bind it to; call it on the right of an assignment."
    )
    name = _fresh_inline_name(:ragged_draw__, info)
    push!(pending, forward!(CanonicalExpr(:(=), name, draws); info))
    info[name]
end
# `ragged_group_args(g, args…)` inside the adapters below: the arguments of group
# `g`, each ragged one sliced (`_ragged_group_arg`), every other one shared. It
# is a trace-time marker that splats into the per-group call and emits nothing.
expand_inline_or_trace(x::CanonicalExpr{typeof(ragged_group_args)}; info) = begin
    g, args = first(x.args), x.args[2:end]
    Tuple(forward!(CanonicalExpr(_ragged_group_arg, a, g); info) for a in args)
end
@deffun begin
    @stanonly begin
    "Add a family's log density over the groups of a RaggedVector, slicing ragged arguments per group."
    ragged_group_density(lpxf, y::RaggedVector, args...)::real = begin
        acc = 0.0
        for g in 1:length(y)
            acc .= acc + lpxf(y[g], ragged_group_args(g, args...)...)
        end
        acc
    end
    "Return one log density per group of a RaggedVector, slicing ragged arguments per group."
    ragged_group_pointwise(lpxf, y::RaggedVector, args...)::vector[length(y)] = begin
        out::vector[length(y)]
        for g in 1:length(y)
            out[g] = lpxf(y[g], ragged_group_args(g, args...)...)
        end
        out
    end
    "Draw every group of a RaggedVector layout from a family's sized companion, slicing ragged arguments per group."
    ragged_group_rng(vector[m], rng, layout::RaggedVector, args...)::vector[m] = begin
        out::vector[m]
        for g in 1:length(layout)
            out[ragged_start(layout.ends, g):ragged_end(layout.ends, g)] =
                rng(vector[ragged_length(layout.ends, g)], ragged_group_args(g, args...)...)
        end
        out
    end
    "Draw every group of a RaggedVector layout from a family's sized companion, slicing ragged arguments per group."
    ragged_group_rng(int[m], rng, layout::RaggedVector, args...)::int[m] = begin
        out::int[m]
        for g in 1:length(layout)
            out[ragged_start(layout.ends, g):ragged_end(layout.ends, g)] =
                rng(int[ragged_length(layout.ends, g)], ragged_group_args(g, args...)...)
        end
        out
    end
    end
end

# Stan sees a Boolean vector (data or a comparison such as `cmt .== 1`) as
# an integer array. Replace each mask with its true positions before tracing
# the integer indices. A scalar Boolean keeps ordinary integer indexing.
# Hoist data-derived positions so `distribute!` computes them once in
# transformed data, even when the indexed value depends on parameters.
#
# INSIDE A PLATE loop (`_plate_in_enclosing_loop`) the hoist is SUPPRESSED and
# the `findall` stays inline: a per-cell mask is data-derived, so the hoisted `idx`
# would land in the transformed-data COPY of the plate loop that `distribute!` splits
# off — out of scope in the model COPY where the cmt-keyed obs uses it (stanc
# "Identifier not in scope"). Recomputing the index inline keeps it in the using
# block. An explicit `idx = findall(...)` cell local is a binding the plate emitter
# can promote instead: a data-only one is stored once in transformed data and read
# back per cell (forward.jl). Snags plate-cell-int, use-a-native-sli-0c201703.
expand_inline_or_trace(x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2,<:StanExpr2{<:types.bool}}}; info) =
    _getindex_bool_mask(x; info)
_getindex_bool_mask(x::CanonicalExpr; info) = begin
    value, mask = x.args
    stan_ndim(type(mask)) >= 1 || return fold_shape_query(_trace_stan_expr(x, info))
    # A single index selects whole groups on ragged values.
    idx = _mask_positions(mask, _broadcast_count(value); info)
    forward!(CanonicalExpr(getindex, value, idx); info)
end
_mask_positions(mask, extent; info) = begin
    # Check the whole mask, including trailing false entries, on every binding.
    positions = forward!(CanonicalExpr(Base.findall, mask, extent); info)
    _hoist_index(positions, :boolmask_idx_; info)
end
_is_bool_mask(i) = i isa StanExpr2{<:types.bool,1}
_lower_axis_masks(x; info) = begin
    value, indices = x.args[1], Base.tail(x.args)
    any(_is_bool_mask, indices) || return x
    # Use the original axes even when a scalar index drops a dimension.
    # As for `:`, a constrained square matrix has two axes of the same size.
    shape = index_shape(value)
    lowered = map(enumerate(indices)) do (axis, i)
        _is_bool_mask(i) ? _mask_positions(i, shape[axis]; info) : i
    end
    remake(x, value, lowered...)
end
# Bind an index computation to a fresh `<stem><id>` in its own statement, so a
# data-derived one lands in `transformed data` (computed once) and every use reads
# the name. With no statement context, or inside a plate loop, it stays inline (see
# above), in the loop's discovery probe as in its emit trace. A probe that bound it
# saw a queued statement that the emit trace never makes, so the two traces
# disagreed on what a nested loop lifts (`_plate_probe_hoistable`), and the emit
# trace lifted `sum(x[mask])` to a name the enclosing loop never stored (snag
# nested-loop-mask-f24c470c).
_hoist_index(val, stem; info) = begin
    pending = _get_inline_pending(info)
    (pending === nothing || _plate_in_enclosing_loop(info)) && return val
    name = _fresh_inline_name(stem, info)
    push!(pending, forward!(CanonicalExpr(:(=), name, val); info))
    info[name]
end
# A ragged value indexed by a boolean mask selects groups like the integer indices
# `findall(mask)`. Breaks the tie between the mask hook above and the ragged
# getindex hooks below.
expand_inline_or_trace(x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:_RaggedContainer},<:StanExpr2{<:types.bool}}}; info) =
    _getindex_bool_mask(x; info)

# `rv[idx]` with an integer array or a range selects GROUPS, as Julia's `vv[idx]`
# does on a vector of vectors: the groups `idx`, in that order, as a RaggedVector
# construction (so every RaggedVector consumer takes it). Its memory gathers the
# selected entries and its ends are the selected lengths laid end to end; both index
# arrays are computed from the data `ends` and `idx` and hoisted. A ragged data
# input, a plate result, an arithmetic result and a `@deffun` argument all select
# the same way. Snag selecting-severa-027a8191.
_is_group_selection(idx) = stan_ndim(type(idx)) == 1
# A range index `a:b` is not a Stan value outside an index position; spell it out.
_index_array(idx; info) = begin
    e = expr(idx)
    (e isa CanonicalExpr && head(e) isa Colon && length(e.args) == 2) || return idx
    _trace_stan_call(builtin.robust_linspaced_int_array, only(stan_size(type(idx))), e.args...; info)
end
_ragged_select(rv, idx; info) = begin
    ends = _ragged_field(rv, 2; info)
    idx = _index_array(idx; info)
    sel_ends = _hoist_index(_trace_stan_call(builtin.ragged_select_ends, ends, idx; info), :ragged_select_ends_; info)
    sel_index = _hoist_index(_trace_stan_call(builtin.ragged_select_index, ends, idx; info), :ragged_select_index_; info)
    mem = forward!(CanonicalExpr(getindex, _ragged_field(rv, 1; info), sel_index); info)
    (; idx, mem, ends=sel_ends)
end

_select_groups(rv::StanExpr2{<:RaggedVector}, idx; info) = begin
    sel = _ragged_select(rv, idx; info)
    forward!(CanonicalExpr(RaggedVector, sel.mem, sel.ends); info)
end
_select_groups(rm::StanExpr2{<:RaggedMatrix}, idx; info) = begin
    sel = _ragged_select(rm, idx; info)
    rows = forward!(CanonicalExpr(getindex, _ragged_field(rm, 3; info), sel.idx); info)
    cols = forward!(CanonicalExpr(getindex, _ragged_field(rm, 4; info), sel.idx); info)
    forward!(CanonicalExpr(RaggedMatrix, sel.mem, sel.ends, rows, cols); info)
end

# `rv[i]` reads one group (`_read_group`), before `tracetype`, so a construction
# never needs a tuple-taking UDF or a materialised tuple. A container whose groups
# only its bound tuple holds reads through the `getindex_<container>` UDF.
expand_inline_or_trace(x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:_RaggedContainer},<:StanExpr2{<:types.int}}}; info) = begin
    rv, i = _open_container(x.args[1]; info), x.args[2]
    _is_group_selection(i) && return _select_groups(rv, i; info)
    group = _read_group(rv, i; info)
    group === nothing ? _trace_container_read(x; info) : group
end
# `rv[i]` → `mem[ragged_start(ends, i):ragged_end(ends, i)]` (a parameter vector
# sliced by data bounds).
_read_group(rv::StanExpr2{<:RaggedVector}, i; info) = begin
    _is_construction(rv) || return nothing
    record = _ragged_elementwise_record(rv)
    record === nothing || return _ragged_elementwise_group(record, i; info)
    nested = _nested_ragged_record(rv)
    nested === nothing || return forward!(CanonicalExpr(getindex,
        CanonicalExpr(RaggedVector, nested.mem, nested.ends), _nested_ragged_inner(nested, i; info)); info)
    _trace_group(_ragged_mem(rv), _ragged_ends(rv), i; info)
end
# `as_matrix(rv)` on a ragged CONSTRUCTION → lower to the 2-arg `as_matrix(mem, ends)`
# impl on the bare components, so the `matrix[ragged_length(ends,1), n]` result size
# references the DATA `ends` symbol directly (never the param-containing tuple, which
# stanc rejects in a size declaration). The runtime uniform-width `reject` lives in
# that impl. Snag plate-return-tup-5c3fa1c8.
expand_inline_or_trace(x::CanonicalExpr{typeof(as_matrix),<:Tuple{<:StanExpr2{<:RaggedVector}}}; info) = begin
    rv = _open_container(x.args[1]; info)
    if _is_construction(rv)
        _trace_stan_call(builtin.as_matrix, _ragged_mem(rv), _ragged_ends(rv); info)
    else
        error(
            "as_matrix: expected a ragged `plate` result / RaggedVector construction; got a ",
            "bound RaggedVector value. Call `as_matrix` on the ragged result directly ",
            "(`as_matrix(pred)`), not on a name rebound from one."
        )
    end
end
# `rm[i]` → reconstruct the selected flat slice with its data-only dimensions: a
# `matrix` from real memory, an `array[rows[i], cols[i]] int` from integer memory
# (integer matrix data, snag pass-a-vector-ma-b68fc7c9). A bound real RaggedMatrix (a
# data tuple, a `@deffun` argument) reads through the `getindex_RaggedMatrix` UDF; a
# bound integer one is sliced inline here, because that UDF returns a real `matrix`.
_read_group(rm::StanExpr2{<:RaggedMatrix}, i; info) =
    _is_construction(rm) || _ragged_int_memory(rm) ?
        _ragged_matrix_group((_ragged_field(rm, k; info) for k in 1:4)..., i; info) : nothing
_ragged_matrix_group(mem, ends, rows, cols, i; info) = begin
    slice = _trace_group(mem, ends, i; info)
    nr = _trace_stan_call(getindex, rows, i; info)
    nc = _trace_stan_call(getindex, cols, i; info)
    f = center_type(type(slice)) <: types.int ? builtin.reshape : builtin.to_matrix
    _trace_stan_call(f, slice, nr, nc; info)
end
# Whether a ragged carrier's flat memory is integer (integer matrix data).
_ragged_int_memory(rv) = begin
    at = get(type(rv).info, :arg_types, nothing)
    at isa NamedTuple && haskey(at, :mem) || return false
    at.mem isa StanType && center_type(at.mem) <: types.int
end
# `sum(rv)` / `mean(rv)` reduce over the GROUPS, as Julia's `sum`/`mean` of a vector
# of vectors do: `sum(rv) == rv[1] + rv[2] + …`, as long as each group (every group
# must have that length; Stan checks at runtime). The total of every entry is
# `sum(rv.mem)`. Snag selecting-severa-027a8191.
expand_inline_or_trace(x::CanonicalExpr{typeof(sum),<:Tuple{<:StanExpr2{<:RaggedVector}}}; info) =
    _ragged_reduce(builtin.ragged_sum, only(x.args); info)
expand_inline_or_trace(x::CanonicalExpr{typeof(builtin.mean),<:Tuple{<:StanExpr2{<:RaggedVector}}}; info) =
    _ragged_reduce(builtin.ragged_mean, only(x.args); info)
_ragged_reduce(f, rv; info) =
    _trace_stan_call(f, _ragged_field(rv, 1; info), _ragged_field(rv, 2; info); info)
# Stan's reductions take a one-dimensional array, a vector or a matrix, never an
# `array[m, n] int` (dense `Matrix{Int}` data, an integer `RaggedMatrix` group):
# `sum(D)` traced and stanc rejected it (todo 03a19oe). Like Julia's `sum` of a
# matrix it reduces every element, which is the reduction of `to_array_1d(D)`.
const _ArrayReduction = Union{typeof.((sum, prod, builtin.mean, max, min, maximum, minimum))...}
expand_inline_or_trace(x::CanonicalExpr{<:_ArrayReduction,<:Tuple{<:StanExpr2{<:types.real}}}; info) =
    stan_ndim(only(x.args)) >= 2 && isnothing(inline_body(x)) ?
        forward!(CanonicalExpr(head(x), CanonicalExpr(builtin.to_array_1d, only(x.args))); info) :
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
# Stan has no reduction of one number, and Julia's is that number: `sum.(v)` over a vector is `v`.
for f in (sum, prod, max, min, maximum, minimum)
    @eval tracetype_by_head(::typeof($f), x::CanonicalExpr{typeof($f),<:Tuple{<:StanExpr2{<:types.real,0}}}) =
        StanType(center_type(only(x.args)))
end
expand_inline_or_trace(x::CanonicalExpr{<:_ArrayReduction,<:Tuple{<:StanExpr2{<:types.real,0}}}; info) =
    !isnothing(inline_body(x)) ? invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info) :
    head(x) === builtin.mean ? forward!(CanonicalExpr(*, 1.0, only(x.args)); info) : only(x.args)
# Julia's two-argument `min`/`max` of scalars. Stan's `min`/`max` take two
# integers only; for any real operand it has `fmin`/`fmax`, so `min(d[t], a)`
# traced as `real` and stanc rejected the program ("Ill-typed arguments supplied
# to function min: (real, real)"; snag deterministic-sc-bcbb5d7f). They differ
# from Julia's only on a NaN operand, where they return the other one
# (`_julia_fmin`, the Julia twin the descriptor evaluates).
const _ScalarMinMax = Union{typeof(min),typeof(max)}
_fminmax(::typeof(min)) = builtin.fmin
_fminmax(::typeof(max)) = builtin.fmax
expand_inline_or_trace(x::CanonicalExpr{<:_ScalarMinMax,<:Tuple{<:StanExpr2{<:types.real,0},<:StanExpr2{<:types.real,0}}}; info) =
    isnothing(inline_body(x)) && !all(a -> center_type(a) <: types.int, x.args) ?
        forward!(CanonicalExpr(_fminmax(head(x)), x.args...); info) :
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)

# --- NestedRaggedVector: a vector of RaggedVectors ----------------------------
# `x[e]` is outer group `e` as a RaggedVector construction: its memory is the flat
# span of the group's vectors and its ends are theirs counted from that span's
# start, so the RaggedVector consumers (`x[e][s]`, `length(x[e])`, a plate
# positional, a submodel keyword, `@deffun` arguments) take it. The construction
# records `(x, e)`, so a read of one inner vector or of the group's length goes to
# `x`'s own tables instead of rebuilding the shifted ends. `x[idx]` selects outer
# groups as Julia's `vvv[idx]` does.
_nested_ragged_record(rv) = get(type(rv).info, :nested_ragged_group, nothing)
_read_group(x::StanExpr2{<:NestedRaggedVector}, e; info) =
    _read_group(NamedTuple{(:mem, :ends, :groups)}(ntuple(k -> _ragged_field(x, k; info), 3)), e; info)
_read_group((; mem, ends, groups)::NamedTuple, e; info) = begin
    span = _trace_group_span(mem, builtin.nested_ragged_start, builtin.nested_ragged_end, ends, groups, e; info)
    inner = _trace_stan_call(builtin.nested_ragged_ends, ends, groups, e; info)
    rv = forward!(CanonicalExpr(RaggedVector, span, inner); info)
    remake(rv; nested_ragged_group=(; mem, ends, groups, group=e))
end
# Innermost vector `s` of outer group `e`: vector `ragged_start(groups, e) + s - 1`.
_nested_ragged_inner(record, s; info) = begin
    lo = _trace_stan_call(builtin.ragged_start, record.groups, record.group; info)
    expr(s) isa Integer || return _trace_stan_call(+, lo, _trace_stan_call(-, s, 1; info); info)
    expr(s) == 1 ? lo : _trace_stan_call(+, lo, expr(s) - 1; info)
end
_select_groups(x::StanExpr2{<:NestedRaggedVector}, idx; info) = begin
    mem, ends, groups = (_ragged_field(x, k; info) for k in 1:3)
    idx = _index_array(idx; info)
    # The innermost vectors of the selected groups, in order; then their entries.
    inner = _hoist_index(_trace_stan_call(builtin.ragged_select_index, groups, idx; info), :ragged_select_index_; info)
    sel_groups = _hoist_index(_trace_stan_call(builtin.ragged_select_ends, groups, idx; info), :ragged_select_ends_; info)
    sel_ends = _hoist_index(_trace_stan_call(builtin.ragged_select_ends, ends, inner; info), :ragged_select_ends_; info)
    sel_index = _hoist_index(_trace_stan_call(builtin.ragged_select_index, ends, inner; info), :ragged_select_index_; info)
    sel_mem = forward!(CanonicalExpr(getindex, mem, sel_index); info)
    forward!(CanonicalExpr(NestedRaggedVector, sel_mem, sel_ends, sel_groups); info)
end

# --- Per-element reads of a ragged group --------------------------------------
# Snag scan-per-step-re-621a8f94 (reported by BRM). A plate cell sees a ragged
# input as one group: the slice `ys.mem[ragged_start(ys.ends, g):ragged_end(ys.ends, g)]`
# (`_plate_input_accessor`), the same slice of a cell-local's flat memory, or
# `rv[g]` of a bound RaggedVector. A loop over the group that indexes it by a
# scalar, or bounds itself by its length, re-reads the whole group at every
# step: the C++ stanc emits copies an `int`-array slice and a gather
# (`mu[rows[g]]`) on each read, so a `@scan` over a group of `n` rows was
# O(n^2). These reads go to the flat memory instead:
#
#   group[t]       → mem[ragged_start(ends, g) + t - 1]
#   length(group)  → ragged_length(ends, g)
#   x[I][t]        → x[I[t]]         (`I` an integer index array)
#
# `x[I][t]` is exact. `group[t]` no longer checks `t` against the group's own
# length, as the flat reads of an observed group already do (`_ragged_element`
# in forward.jl). A general slice `x[a:b][t]` keeps Stan's bound check on `t`.
_same_rendering(a, b) = sprint(show, a) == sprint(show, b)
_traced_call(x, f, n) = begin
    e = x isa StanExpr ? expr(x) : x
    e isa CanonicalExpr && head(e) === f && length(e.args) == n ? e : nothing
end
# `(; mem, ends, group)` of `mem[ragged_start(ends, g):ragged_end(ends, g)]`.
_ragged_slice_group(x; info) = begin
    e = _traced_call(x, getindex, 2)
    e === nothing && return nothing
    r = e.args[2] isa StanExpr ? expr(e.args[2]) : e.args[2]
    (r isa CanonicalExpr && head(r) isa Colon && length(r.args) == 2) || return nothing
    lo = _traced_call(r.args[1], builtin.ragged_start, 2)
    hi = _traced_call(r.args[2], builtin.ragged_end, 2)
    (lo === nothing || hi === nothing) && return nothing
    all(i -> _same_rendering(lo.args[i], hi.args[i]), 1:2) || return nothing
    (; mem=e.args[1], ends=lo.args[1], group=lo.args[2])
end
# `rv[g]` of a bound RaggedVector (traced as `getindex_RaggedVector(rv, g)`); a
# construction's `rv[g]` already traces to the slice above.
_ragged_bound_group(x; info) = begin
    e = _traced_call(x, getindex, 2)
    e === nothing && return nothing
    rv, g = e.args
    (rv isa StanExpr2{<:RaggedVector} && !_is_construction(rv)) || return nothing
    (; mem=_ragged_field(rv, 1; info), ends=_ragged_field(rv, 2; info), group=g)
end
_ragged_group(x; info) = something(_ragged_slice_group(x; info), _ragged_bound_group(x; info), Some(nothing))
_is_scalar_int(x) = x isa StanExpr2{<:types.int} && stan_ndim(type(x)) == 0
_is_index_array(x) = x isa StanExpr2{<:types.int} && stan_ndim(type(x)) == 1 &&
    !(expr(x) isa CanonicalExpr && head(expr(x)) isa Colon)
# An index no signature takes (a `getindex` a module defines may take a real).
_check_integer_index(x, rv) = center_type(rv) === types.anything && foreach(
    i -> _check_integer(i, "The index of `$(_stan_snippet(x.args[1]))`", "an index"), x.args[2:end])
expand_inline_or_trace(x::CanonicalExpr{typeof(getindex)}; info) = begin
    if !(length(x.args) == 2 && _is_scalar_int(x.args[2]))
        length(x.args) > 2 && (x = _lower_axis_masks(x; info))
        rv = invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
        _check_integer_index(x, rv)
        return rv
    end
    sliced, t = x.args
    g = _ragged_group(sliced; info)
    g === nothing || return forward!(canonical(
        Expr(:ref, g.mem, _ragged_offset(_trace_stan_call(builtin.ragged_start, g.ends, g.group; info), t))
    ); info)
    gather = _traced_call(sliced, getindex, 2)
    gather !== nothing && _is_index_array(gather.args[2]) && return forward!(canonical(
        Expr(:ref, gather.args[1], Expr(:ref, gather.args[2], t))
    ); info)
    rv = invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
    _is_field(x) ? _or_data_part(rv; info) : rv
end
# `length(a)` of an array of vectors is the number of vectors, as in Julia. Stan's `num_elements`,
# which `length` prints as elsewhere, counts the numbers in all of them (todo 0ue6n2j).
expand_inline_or_trace(x::CanonicalExpr{<:Union{typeof(length),typeof(lastindex),typeof(builtin.num_elements)}}; info) = begin
    head(x) === length && length(x.args) == 1 && _is_vector_array(type(x.args[1])) &&
        return _vector_count(x.args[1]; info)
    g = length(x.args) == 1 ? _ragged_group(x.args[1]; info) : nothing
    g === nothing ? invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info) :
        _trace_stan_call(builtin.ragged_length, g.ends, g.group; info)
end
# With two dimensions of vectors, those of one entry times the entries. An empty array has no `a[1]`.
_vector_count(a; info) = begin
    n = _trace_stan_call(_array_entries, a; info)
    l_ndim(type(a)) == 1 && return n
    one, zero = _literal_expr(1), _literal_expr(0)
    inner = _vector_count(_trace_stan_call(getindex, a, one; info); info)
    _trace_stan_expr(CanonicalExpr(:ternary, _trace_stan_call(==, n, zero; info), zero, _trace_stan_call(*, n, inner; info)), info)
end

# --- Elementwise arithmetic on RaggedVector operands --------------------------
# Snag raggedvector-ari-19d214fa (reported by BRM). A RaggedVector is flat memory
# split into groups, so ELEMENTWISE arithmetic is arithmetic on `mem` that keeps
# the group `ends`: `2.0 * rv`, `a + b * rv`, `rv / s`, `rv .^ 2`, `-rv`, and
# `rv1 + rv2` / `rv1 .* rv2` when both carry the same `ends`. The accepted forms
# mirror the scalar-array ones (`_lower_scalar_array_broadcast` /
# `_lower_scalar_array_scale`, forward.jl): binary `+`/`-` and dotted
# `.*`/`./`/`.^` between RaggedVectors and numeric scalars, unary `-`, and scalar
# scaling `s * rv` / `rv * s` / `rv / s`. Every other form — a dense operand (per
# group or per element?), `rv * rv`, `s / rv`, plain `^` — returns `nothing` and
# keeps the actionable `_reject_ragged_vector_arithmetic` floor.
#
# The result is a RaggedVector CONSTRUCTION, so every consumer of one (`rv[g]`,
# `length`, `.mem`/`.ends`, `as_matrix`, ragged observations, inline RaggedVector
# UDFs) takes it unchanged. It also records its operands, so `rv[g]` slices each
# operand by group BEFORE the arithmetic (`2.0 * x[g]`) instead of recomputing the
# whole-memory result once per group.
#
# Two RaggedVector operands must share their group ends. Identical `ends`
# expressions need no check. Otherwise differing trace-time values fail here, and
# Stan rejects at runtime too, because a `StanModel` rebinds data without
# re-tracing: the whole-object `ends` go through `ragged_common_ends`, and each
# group slice validates only its own two boundaries (`ragged_matched_group`).
@deffun begin
    "Return the first group-end array after verifying that both ragged operands have identical partitions."
    ragged_common_ends(ends::int[n], other::int[m])::int[n] = begin
        @stan_assert n == m "RaggedVector arithmetic: the two operands have different numbers of groups; elementwise arithmetic needs the same group ends."
        for i in 1:n
            @stan_assert ends[i] == other[i] "RaggedVector arithmetic: the two operands have different group ends; elementwise arithmetic needs the same group ends."
        end
        ends
    end
    "Return group i after checking that its boundaries agree in both ragged operands."
    ragged_matched_group(ends::int[n], other::int[m], i::int)::int = begin
        @stan_assert n == m "RaggedVector arithmetic: the two operands have different numbers of groups; elementwise arithmetic needs the same group ends."
        @stan_assert ends[i] == other[i] "RaggedVector arithmetic: the two operands have different group ends; elementwise arithmetic needs the same group ends."
        if i > 1
            @stan_assert ends[i-1] == other[i-1] "RaggedVector arithmetic: the two operands have different group ends; elementwise arithmetic needs the same group ends."
        end
        i
    end
end
_is_ragged_arithmetic_scalar(a) = a isa StanExpr && _is_numeric_scalar(type(a))
_ragged_arithmetic_form(f, args) = begin
    all(a -> _is_ragged_value(a) || _is_ragged_arithmetic_scalar(a), args) || return false
    n = length(args)
    f === (-) && n == 1 && return true
    n == 2 || return false
    f === (+) || f === (-) ||
        (f isa Base.BroadcastFunction && _broadcast_op(f) in (+, -, *, /, ^)) ||
        (f === (*) && count(_is_ragged_arithmetic_scalar, args) == 1) ||
        (f === (/) && _is_ragged_arithmetic_scalar(args[2]))
end
_ragged_elementwise_record(rv) = get(type(rv).info, :ragged_elementwise, nothing)
_ragged_field(rv, i; info) = forward!(CanonicalExpr(Base.getfield, rv, i); info)
# The ends a group slice of `rv` is cut at. An arithmetic result names its first
# RaggedVector operand's ends: its own group slices validate the other operand.
_ragged_group_ends(rv; info) = begin
    record = _ragged_elementwise_record(rv)
    record === nothing ? _ragged_field(rv, 2; info) : record.group_ends
end
_ragged_common_ends(rvs; info) = begin
    ends = map(rv -> _ragged_field(rv, 2; info), rvs)
    length(ends) == 1 && return only(ends)
    a, b = ends
    _same_rendering(a, b) && return a
    hasvalue(a) && hasvalue(b) && getvalue(a) != getvalue(b) && error(
        "RaggedVector arithmetic: the operands have different group ends (`", a, "` = ",
        getvalue(a), ", `", b, "` = ", getvalue(b), "). Elementwise arithmetic between two ",
        "RaggedVectors needs the same groups; index one group with `rv[g]` to combine ",
        "groups of different sizes.",
    )
    _trace_stan_call(builtin.ragged_common_ends, a, b; info)
end
_lower_ragged_arithmetic(x::CanonicalExpr; info) = begin
    any(_is_ragged_value, x.args) || return nothing
    f = head(x)
    # `a + b + rv` / `a * b * rv` arrive n-ary: fold left into binary steps.
    (f === (+) || f === (*)) && length(x.args) > 2 && return forward!(
        CanonicalExpr(f, CanonicalExpr(f, x.args[1], x.args[2]), x.args[3:end]...); info,
    )
    _ragged_arithmetic_form(f, x.args) || return nothing
    rvs = filter(_is_ragged_value, collect(x.args))
    mems = map(a -> _is_ragged_value(a) ? _ragged_field(a, 1; info) : a, x.args)
    mem = forward!(CanonicalExpr(f, mems...); info)
    ends = _ragged_common_ends(rvs; info)
    rv = forward!(CanonicalExpr(RaggedVector, mem, ends); info)
    remake(rv; ragged_elementwise=(;
        f, operands=x.args, group_ends=_ragged_group_ends(first(rvs); info),
    ))
end
# Group `g` of an arithmetic result: the same arithmetic over each operand's group.
_ragged_elementwise_group(record, g; info) = begin
    slices = map(record.operands) do a
        _is_ragged_value(a) || return a
        ends = _ragged_group_ends(a; info)
        ag = _same_rendering(ends, record.group_ends) ? g :
            _trace_stan_call(builtin.ragged_matched_group, record.group_ends, ends, g; info)
        forward!(CanonicalExpr(getindex, a, ag); info)
    end
    forward!(CanonicalExpr(record.f, slices...); info)
end

# --- EachCol / EachRow — first-class column/row VIEWS of a matrix -------------
# `EachCol(X)` / `EachRow(X)` make a matrix's columns / rows an indexable container
# everywhere (`EachCol(X)[j]` = the j-th column) and a plate iterable — the
# eachcol/eachrow analogue of RaggedVector (decision 2026-07-17T02-25-53-568-igj5dy).
# Like RaggedVector, a construction is a COMPILE-TIME view (verbatim-bound, emitting
# no wrapper tuple): `[j]` lowers directly to Stan's native `col(X, j)` / `row(X, i)`,
# `length` to `cols(X)` / `rows(X)`.
# Accessors for a bound view (a @deffun / submodel param), rather than a
# construction. Its single matrix field is transparent in emitted Stan.
@deffun begin
    "Return the number of columns, which is also the final one-based index."
    Base.length(ec::EachCol)::int = cols(ec.X)
    "Return the number of columns, which is also the final one-based index."
    Base.lastindex(ec::EachCol)::int = cols(ec.X)
    "Return the selected matrix column with its original orientation."
    Base.getindex(ec::EachCol, j::int)::vector[rows(ec.X)] = col(ec.X, j)
    "Return the number of rows, which is also the final one-based index."
    Base.length(er::EachRow)::int = rows(er.X)
    "Return the number of rows, which is also the final one-based index."
    Base.lastindex(er::EachRow)::int = rows(er.X)
    "Return the selected matrix row with its original orientation."
    Base.getindex(er::EachRow, i::int)::row_vector[cols(er.X)] = row(er.X, i)
end

# `EachCol(X)[j]` → `col(X, j)`; `EachRow(X)[i]` → `row(X, i)` (construction case).
_view_read(::StanExpr2{<:EachCol}) = builtin.col
_view_read(::StanExpr2{<:EachRow}) = builtin.row
expand_inline_or_trace(x::CanonicalExpr{typeof(getindex),<:Tuple{<:StanExpr2{<:_MatrixView},<:StanExpr2{<:types.int}}}; info) = begin
    v, i = _open_container(x.args[1]; info), x.args[2]
    _is_construction(v) ? _trace_stan_call(_view_read(v), _view_matrix(v), i; info) : _trace_container_read(x; info)
end

# --- Sized-token rng overloads (generated via @eval @deffun) -----------------
# gq `x::T[n] ~ dist(args...)` synthesizes `dist_rng(T[n], args...)` which
# dispatches here on the token's shape. Stan's native `*_rng` broadcasts scalars
# against vector args natively, so we only need `rep_vector` in the all-scalar
# case (to give Stan a shape to work with). Our convention: output is always
# `vector[n]` / `int[n]` (not Stan's native `real[n]`), so the vector-token
# path wraps continuous rngs in `to_vector`.

# Define a family's sized draw `drng(T[n], params...)` as `draw`, an expression over
# those names. Every such draw starts with the empty-draw guard (snag
# sized-rng-compan-225549a9, todo 19n8abc): Stan Math ≤ 5.3.0 sizes a vectorized
# draw off ALL its arguments, counting a scalar as size 1, so a scalar beside an
# empty container runs the draw loop once over a null data pointer (SIGSEGV, proven
# for student_t under ASan). Stan Math 5.4.0 fixes it (stan-dev/math#3389); until a
# BridgeStan release ships that (todo 0s3azjb), a draw of size 0 returns at once. A
# draw whose native call takes a single argument, or that loops over scalar calls,
# has nothing to inflate its size and needs no guard.
const _SIZED_DRAW_DOC = "Draw independent values of the requested size, broadcasting scalar parameters and preserving the requested container type."
_define_sized_draw(drng, T, params, draw; n=:n, doc=_SIZED_DRAW_DOC) =
    @eval @deffun @doc $doc $drng($T[$n], $(params...))::$T[$n] = if $n == 0
        rv::$T[$n]
        rv
    else
        $draw
    end
# Both continuous containers: the native call, whose result is `array[] real`.
_define_continuous_draws(drng, params, args; doc=_SIZED_DRAW_DOC, native=drng) = begin
    _define_sized_draw(drng, :real, params, :($native($(args...))); doc)
    _define_sized_draw(drng, :vector, params, :(to_vector($native($(args...)))); doc)
end

# std_normal token (0-arg). The zero-arg `std_normal_rng()` scalar form is unaffected.
_define_continuous_draws(:std_normal_rng, (), (:(rep_vector(0, n)), 1); native=:normal_rng,
    doc="Draw n independent standard normal values; n = 0 returns an empty result.")

# 2-arg continuous families. Two semantic cases:
#   - all scalar: need `rep_vector` so Stan produces a shaped output
#   - catch-all (at least one shape-[n] container): Stan native broadcasts
# Julia dispatch picks the more-specific `(a::real, b::real)` when both scalar.
for dist in (:normal, :cauchy, :lognormal, :gamma, :inv_gamma, :beta, :uniform,
             :weibull, :frechet, :double_exponential, :logistic, :gumbel,
             :pareto, :scaled_inv_chi_square, :von_mises, :loglogistic)
    drng = Symbol(dist, :_rng)
    _define_continuous_draws(drng, (:(a::real), :(b::real)), (:(rep_vector(a, n)), :b))
    _define_continuous_draws(drng, (:a, :b), (:a, :b))
end

# 1-arg continuous families: immune, no guard (`_define_sized_draw`).
for dist in (:exponential, :chi_square, :inv_chi_square, :rayleigh)
    drng = Symbol(dist, :_rng)
    for (param, arg) in ((:(a::real), :(rep_vector(a, n))), (:a, :a))
        @eval @deffun @doc $_SIZED_DRAW_DOC $drng(real[n], $param)::real[n] = $drng($arg)
        @eval @deffun @doc $_SIZED_DRAW_DOC $drng(vector[n], $param)::vector[n] = to_vector($drng($arg))
    end
end

# 3-arg continuous families. Two leading-arg regimes:
#   - SCALAR leading arg (`nu::real`) — `student_t`'s dof, or a scalar location:
#     rep_vector the SECOND arg in the all-scalar case so Stan has a shape to
#     draw against; a vector second/third arg broadcasts natively.
#   - VECTOR leading arg, in either orientation — a per-observation LOCATION.
#     `skew_double_exponential` / `skew_normal` / `exp_mod_normal` /
#     `pareto_type_2` in a regression emit `dist(mu_vec, sigma, tau)` with a
#     scalar OR vector scale, so the auto-GQ sized-token draw is
#     `dist_rng(<token>, vector, scale, real)`. The location is already
#     `vector[n]`, so delegate straight to native — the family's `@defsig` below
#     lists `(vector[n], vector[n], real)` / `(vector[n], vector[n], vector[n])`
#     and `(vector[n], real, real)` / `(vector[n], real, vector[n])`. Without
#     these overloads that draw matches no method and the generated-quantities
#     block fails to trace (snags stanblocks-skew, sbbrmi-response-f3ed0938).
for dist in (:student_t, :skew_normal, :exp_mod_normal,
             :skew_double_exponential, :pareto_type_2)
    drng = Symbol(dist, :_rng)
    _define_continuous_draws(drng, (:(nu::real), :(a::real), :(b::real)), (:nu, :(rep_vector(a, n)), :b))
    _define_continuous_draws(drng, (:(nu::real), :a, :b), (:nu, :a, :b))
    _define_continuous_draws(drng, (:(loc::any_vector[n]), :(scale::any_vector[n]), :b), (:loc, :scale, :b))
    _define_continuous_draws(drng, (:(loc::any_vector[n]), :(scale::real), :b), (:loc, :scale, :b))
end

# A matrix variate for the continuous elementwise families (snag
# matrix-parameter-94e1f96c). Stan vectorises these families over a scalar,
# `vector`, `row_vector` or 1-D array variate, never a `matrix`, so a
# `z::matrix[m, n] ~ normal(0, 1)` prior or a `Y ~ normal(mu, sigma)` matrix
# observation emitted a statement stanc rejects (`Ill-typed arguments supplied
# to function "normal": (matrix, real, real)`), and its generated-quantities
# draw had no companion at all. Each family gets three matrix overloads, whose
# arguments are scalars or matrices of the variate's own shape
# (`_check_matrix_variate_args`, lpxf_builtin.jl, refuses any other shape at
# trace time); `matrix_variate_arg` flattens a matrix argument like the variate:
#   - the density, a Stan UDF overload of the library name (as
#     `multinomial_lpmf` above), so the model block keeps `z ~ normal(0, 1);`.
#     Its body calls the family's `_lupdf`, which inherits the caller's propto
#     flag: a `~` drops the normalising constants exactly as
#     `to_vector(z) ~ normal(0, 1)` does, and an explicit `normal_lpdf(z | 0, 1)`
#     keeps them;
#   - the pointwise companion, one entry per element, laid out like the variate;
#   - the sized `_rng`, the family's vector draw reshaped column-major, which
#     is how `to_vector` lays the variate out.
# No `@lhs`: it would register a base `normal(::real, ::real)` tracetype
# returning a matrix, which every untyped `x ~ normal(0, 1)` would then pick
# up. The variate's shape comes from a typed LHS, observed data, or a matrix
# argument of an untyped fresh sample (`_distribution_sample_shape`).
@eval builtin function matrix_variate_arg end
const matrix_variate_arg = builtin.matrix_variate_arg
@deffun @doc "Reuse a scalar distribution parameter across every matrix entry." matrix_variate_arg(x::real, m::int, n::int)::real = x
@deffun @doc "Flatten a matrix parameter columnwise after checking that its shape matches the observed matrix." matrix_variate_arg(x::matrix[o, p], m::int, n::int)::vector[o * p] = begin
    @stan_assert o == m && p == n "matrix variate: a matrix argument of an elementwise family must have the variate's own shape."
    to_vector(x)
end
for (dist, params) in (
    (:std_normal, ()),
    (:normal, (:loc, :scale)), (:cauchy, (:loc, :scale)), (:lognormal, (:loc, :scale)),
    (:gamma, (:alpha, :beta)), (:inv_gamma, (:alpha, :beta)), (:beta, (:alpha, :beta)),
    (:uniform, (:lo, :hi)), (:weibull, (:alpha, :sigma)), (:frechet, (:alpha, :sigma)),
    (:double_exponential, (:mu, :sigma)), (:logistic, (:mu, :sigma)),
    (:gumbel, (:mu, :beta)), (:pareto, (:y_min, :alpha)),
    (:scaled_inv_chi_square, (:nu, :sigma)), (:von_mises, (:mu, :kappa)),
    (:loglogistic, (:alpha, :beta)),
    (:exponential, (:rate,)), (:chi_square, (:nu,)), (:inv_chi_square, (:nu,)),
    (:rayleigh, (:sigma,)),
    (:student_t, (:nu, :loc, :scale)), (:skew_normal, (:mu, :sigma, :alpha)),
    (:exp_mod_normal, (:mu, :sigma, :lambda)),
    (:skew_double_exponential, (:mu, :sigma, :tau)),
    (:pareto_type_2, (:mu, :lambda, :alpha)),
)
    dlpdf, dlupdf = Symbol(dist, :_lpdf), Symbol(dist, :_lupdf)
    dlpdfs, drng = Symbol(dist, :_lpdfs), Symbol(dist, :_rng)
    @eval builtin function $dlupdf end
    @eval const $dlupdf = builtin.$dlupdf
    @eval @deffun $dlupdf(args...)::real
    @eval _matrix_variate_family(::typeof(builtin.$dist)) = true
    flat_args = [:(matrix_variate_arg($p, m, n)) for p in params]
    @eval @deffun @doc "Sum independent entrywise log densities of a matrix, allowing scalar or matching-matrix parameters and omitting parameter-independent terms." $dlpdf(obs::matrix[m, n], $(params...))::real =
        $dlupdf(to_vector(obs), $(flat_args...))
    @eval @deffun @doc "Return one normalized log density per matrix entry in the original matrix shape." $dlpdfs(obs::matrix[m, n], $(params...))::matrix[m, n] =
        to_matrix($dlpdfs(to_vector(obs), $(flat_args...)), m, n)
    @eval @deffun @doc "Draw independent values for each matrix entry, allowing scalar or matching-matrix parameters." $drng(matrix[m, n], $(params...))::matrix[m, n] =
        to_matrix($drng(vector[m * n], $(flat_args...)), m, n)
end

# 1-arg discrete families (output is int[n]; no to_vector wrap): immune, no guard.
for dist in (:bernoulli, :bernoulli_logit, :poisson, :poisson_log)
    drng = Symbol(dist, :_rng)
    @eval @deffun @doc $_SIZED_DRAW_DOC $drng(int[n], p::real)::int[n] = $drng(rep_vector(p, n))
    @eval @deffun @doc $_SIZED_DRAW_DOC $drng(int[n], p)::int[n] = $drng(p)
end

# 2-arg discrete families.
for dist in (:neg_binomial, :neg_binomial_2, :neg_binomial_2_log)
    drng = Symbol(dist, :_rng)
    _define_sized_draw(drng, :int, (:(a::real), :(b::real)), :($drng(rep_vector(a, n), b)))
    _define_sized_draw(drng, :int, (:a, :b), :($drng(a, b)))
end

# Families with a trial count. `N::int[n]` is already a container, so Stan
# broadcasts a scalar parameter natively. The lpmf also broadcasts a scalar trial
# count across vector observations: expand it to the observation length, so Stan's
# native RNG returns int[n] instead of the token call falling through to the scalar
# catch-all. Stan ships `binomial_logit_lpmf` (and a fused `binomial_logit_glm_lpmf`)
# but NO `binomial_logit_rng` in any flavour, so its draw is `binomial_rng(N,
# inv_logit(eta))`; that is what makes SBBRMI's generated quantities for a
# `BinomialLogit(N, eta)` likelihood compile under stanc.
for (dist, params, draw) in (
    (:binomial, (:p,), N -> :(binomial_rng($N, p))),
    (:binomial_logit, (:eta,), N -> :(binomial_rng($N, inv_logit(eta)))),
    (:beta_binomial, (:a, :b), N -> :(beta_binomial_rng($N, a, b))),
)
    drng = Symbol(dist, :_rng)
    doc = "Draw n independent $(replace(string(dist), '_' => ' ')) values, broadcasting scalar parameters across observations."
    _define_sized_draw(drng, :int, (:(N::int[n]), params...), draw(:N); doc)
    _define_sized_draw(drng, :int, (:(N::int), params...), draw(:(rep_array(N, n))); doc)
end

# The GLM families: one response per design-matrix row. The generated-quantities path
# also passes the observed array's sized token; unwrap it, asserting that the output
# and matrix row counts agree. `bernoulli_logit_glm_rng` is the only `*_glm_rng` in
# Stan Math; the plain forms of the other three (declared with bodies above) lower to
# the base family's rng over `alpha + X * beta`.
for (dist, T, params, response, scale) in (
    (:bernoulli_logit_glm, :int, (:alpha, :beta), "Bernoulli response", "log odds"),
    (:normal_id_glm, :vector, (:alpha, :beta, :sigma), "normal response", "mean"),
    (:normal_id_glm, :real, (:alpha, :beta, :sigma), "normal response", "mean"),
    (:poisson_log_glm, :int, (:alpha, :beta), "Poisson response", "log mean"),
    (:neg_binomial_2_log_glm, :int, (:alpha, :beta, :phi), "negative-binomial response", "log mean"),
)
    drng = Symbol(dist, :_rng)
    draw = :($drng(X, $(params...)))
    _define_sized_draw(drng, T, (:(X::matrix[m, n]), params...), T === :real ? :(to_array_1d($draw)) : draw; n=:m,
        doc="Draw one $response per design row with $scale alpha + X*beta; an empty design gives an empty result.")
end

# dirichlet: native already returns vector[n]; token path just unwraps. Single
# draw sized by the one container arg — no scalar-inflated vectorized loop, so
# outside the guarded class (audit todo 19n8abc).
@deffun @doc "Draw one probability simplex with the supplied concentration vector." dirichlet_rng(vector[n], alpha::vector[n])::vector[n] = dirichlet_rng(alpha)

# Row- and column-stochastic matrices (Stan ≥ 2.36) have a simplex in every row
# (column), so `G::row_stochastic_matrix[m, n] ~ dirichlet(alpha)` is one
# dirichlet per row (column) with a shared concentration. A Stan function takes
# either kind as a plain `matrix` (`sigtype`), so one `dirichlet_lpdf(matrix,
# vector)` per kind would render the same Stan signature twice. Each kind is
# instead its own internal family, `dirichlet_rows` / `dirichlet_columns`, which
# the typed declaration selects (`_stochastic_family`, forward.jl). Stan has no
# matrix `dirichlet_rng`: a re-draw fills one row (column) per native draw. A
# loop over an empty dimension runs zero times, so neither re-draw is in the
# guarded class (audit todo 19n8abc).
@deffun begin
    "Sum the dirichlet log density of every row of the row-stochastic matrix, each with the same concentration vector."
    @lhs dirichlet_rows_lpdf(G::row_stochastic_matrix[m, n], alpha::vector[n])::real = begin
        rv = 0.0
        for i in 1:m
            rv += dirichlet_lpdf(G[i, :]', alpha)
        end
        rv
    end
    "Sum the dirichlet log density of every column of the column-stochastic matrix, each with the same concentration vector."
    @lhs dirichlet_columns_lpdf(G::column_stochastic_matrix[m, n], alpha::vector[m])::real = begin
        rv = 0.0
        for j in 1:n
            rv += dirichlet_lpdf(G[:, j], alpha)
        end
        rv
    end
    "Return the summed row-wise dirichlet log density of the whole row-stochastic matrix."
    dirichlet_rows_lpdfs(args...)::real = dirichlet_rows_lpdf(args...)
    "Return the summed column-wise dirichlet log density of the whole column-stochastic matrix."
    dirichlet_columns_lpdfs(args...)::real = dirichlet_columns_lpdf(args...)
    "Draw a row-stochastic matrix whose rows are independent dirichlet draws with the supplied concentration vector."
    dirichlet_rows_rng(row_stochastic_matrix[m, n], alpha::vector[n])::matrix[m, n] = begin
        rv::matrix[m, n]
        for i in 1:m
            rv[i, :] = dirichlet_rng(alpha)'
        end
        rv
    end
    "Draw a column-stochastic matrix whose columns are independent dirichlet draws with the supplied concentration vector."
    dirichlet_columns_rng(column_stochastic_matrix[m, n], alpha::vector[m])::matrix[m, n] = begin
        rv::matrix[m, n]
        for j in 1:n
            rv[:, j] = dirichlet_rng(alpha)
        end
        rv
    end
end

# The stick-breaking simplex in log space (snag `hierarchical-spa-1a7808bd`,
# decision `18ro7g0`). Stan holds a `simplex` in linear space: at a small
# concentration its weights fall below about e^-1000 and round to 0, where
# `dirichlet` answers +Inf, and a coordinate's scale follows its concentration,
# a funnel once the concentration is sampled. Stick k of x ~ Dirichlet(a) is
# V_k ~ Beta(a_k, b_k) with b_k = a_{k+1} + … + a_K, written in the free
# coordinate s_k through
#     logit V_k = log_inv_logit(s_k) / A_k - log_inv_logit(-s_k) / B_k,
# so `log x` is formed without forming `x`. The density is that of `s`, per
# stick Beta(V_k | a_k, b_k) |dV_k/ds_k|, and stays a sum of moderate terms
# however small a concentration gets. Splitting it into Dirichlet(x | a) plus
# log|dx/ds| would not: both grow like log σ(s)/a and cancel, losing the
# density entirely once a concentration falls below about 1e-15 (measured on
# the reporter's model, todo `1ejsuw7`). SLIC's frame is fully non-centred,
# A_k = a_k and B_k = b_k (decision `1r1i2of`): on the reporter's model it beat
# centring a stick by its concentration (R-hat 1.044-1.049 against 1.049-1.061
# over three seeds, and no underflow). The lowering of a parameter's
# `simplex ~ dirichlet(a)` (passes.jl `_distribute_stick_simplex!`) calls the
# map in transformed parameters and adds the density in the model block.
# `stick_simplex_stan()` (instantiate.jl) prints these definitions for a
# hand-written program.
@deffun begin
    # Accumulate from the right. Subtracting prefix sums from the total
    # can round a tiny positive tail to zero.
    "Return b[k] = a[k+1] + … + a[m] for the m - 1 sticks."
    dirichlet_stick_tails(a::vector[m])::vector[m - 1] =
        reverse(cumulative_sum(reverse(tail(a, m - 1))))
    """
    Map free coordinates `s` to `log x` of the stick-breaking simplex x. Stick k
    is V_k with logit V_k = log_inv_logit(s[k]) / A[k] - log_inv_logit(-s[k]) / B[k].
    """
    stick_log_simplex(s::vector[n], A::vector[n], B::vector[n])::vector[n + 1] = begin
        lx::vector[n + 1]
        lrest = 0.0
        for k in 1:n
            p = log_inv_logit(s[k]) / A[k]
            q = log_inv_logit(-s[k]) / B[k]
            l = log_sum_exp(p, q)
            lx[k] = lrest + p - l
            lrest += q - l
        end
        lx[n + 1] = lrest
        lx
    end
    "Sum the log Beta stick densities and Jacobians with shapes a, b and scales A, B."
    stick_beta_log_density(s::vector[n], a::vector[n], b::vector[n], A::vector[n], B::vector[n])::real = begin
        lp = 0.0
        for k in 1:n
            ls = log_inv_logit(s[k])
            lm = log_inv_logit(-s[k])
            l = log_sum_exp(ls / A[k], lm / B[k])
            lp += a[k] / A[k] * ls + b[k] / B[k] * lm - (a[k] + b[k]) * l - lbeta(a[k], b[k]) +
                log(inv_logit(-s[k]) / A[k] + inv_logit(s[k]) / B[k])
        end
        lp
    end
    """
    Return the log density of the free coordinates `s` of x ~ Dirichlet(a) in
    the stick frame with scales `A`, `B`: per stick, Beta(V_k | a_k, b_k)
    |dV_k/ds_k|, computed without forming V_k.
    """
    stick_dirichlet_lpdf(s::vector[n], a::vector[m], A::vector[n], B::vector[n])::real = begin
        @stan_assert m == n + 1 "stick_dirichlet_lpdf: a simplex of K components has K - 1 free coordinates"
        stick_beta_log_density(s, head(a, n), dirichlet_stick_tails(a), A, B)
    end
    "Map free coordinates `s` to `log x` of x ~ Dirichlet(a) in the fully non-centred stick frame (A = a, B = b)."
    dirichlet_stick_log_simplex(s::vector[n], a::vector[m])::vector[m] = begin
        @stan_assert m == n + 1 "dirichlet_stick_log_simplex: a simplex of K components has K - 1 free coordinates"
        stick_log_simplex(s, head(a, n), dirichlet_stick_tails(a))
    end
    "Return the log density of the free coordinates `s` of x ~ Dirichlet(a) in the fully non-centred stick frame (A = a, B = b)."
    dirichlet_stick_lpdf(s::vector[n], a::vector[m])::real = begin
        @stan_assert m == n + 1 "dirichlet_stick_lpdf: a simplex of K components has K - 1 free coordinates"
        a_head = head(a, n)
        b = dirichlet_stick_tails(a)
        stick_beta_log_density(s, a_head, b, a_head, b)
    end
    "Map each element of an array of free coordinates to `log x` of a Dirichlet(a) simplex in the fully non-centred stick frame."
    dirichlet_stick_log_simplex(s::vector[N, n], a::vector[m])::vector[N, m] = begin
        a_head = head(a, m - 1)
        b = dirichlet_stick_tails(a)
        lx::vector[N, m]
        for i in 1:N
            lx[i] = stick_log_simplex(s[i], a_head, b)
        end
        lx
    end
    "Return the summed log density of an array of free coordinates of Dirichlet(a) simplexes in the fully non-centred stick frame."
    dirichlet_stick_lpdf(s::vector[N, n], a::vector[m])::real = begin
        a_head = head(a, m - 1)
        b = dirichlet_stick_tails(a)
        rv = 0.0
        for i in 1:N
            rv += stick_beta_log_density(s[i], a_head, b, a_head, b)
        end
        rv
    end
end

# A row- (column-) stochastic matrix declared `~ dirichlet(alpha)` samples one
# dirichlet per row (column): the typed declaration (forward.jl) swaps the family
# for its kind's internal one above before tracing the call.
# It is declared with exactly its two sizes. An array of them is the plate of its
# cells, which collects as `array[outer...] <kind>[N, M]` and samples or
# re-draws each cell.
_check_stochastic_sizes(ct::Type{<:types.stochastic_matrix}, sizes; name, type_expr) =
    length(sizes) == 2 || error(
        "Typed-LHS sampling `", name, "::", pretty_type_expr(type_expr), "`: a `", nameof(ct),
        "` takes exactly two sizes, `", nameof(ct), "[N, M]`.",
        length(sizes) > 2 ? string(" For an array of them, sample each in a plate cell: `", name,
            " ~ plate(; outer = …) do i; ", name, "::", nameof(ct), "[N, M] ~ …; ", name, " end`.") : "",
    )
_stochastic_dirichlet(::Type{types.row_stochastic_matrix}) = builtin.dirichlet_rows
_stochastic_dirichlet(::Type{types.column_stochastic_matrix}) = builtin.dirichlet_columns
_stochastic_family(ct::Type{<:types.stochastic_matrix}, rhs; info) = begin
    _is_canonical_expr(rhs) || return rhs
    h = _forward_head(head(rhs), info)
    h isa StanExpr2{<:types.func} && _family_function(h) === builtin.dirichlet || return rhs
    CanonicalExpr(_stochastic_dirichlet(ct), rhs.args...; rhs.kwargs...)
end

# categorical / categorical_logit: repeat one shared probability/logit vector.
# Explicit `for i in 1:n` loops with scalar native calls — empty input runs
# zero iterations, so no guard (audit todo 19n8abc).
@deffun @doc "Draw n independent categories from the shared probability vector." categorical_rng(int[n], p::vector[k])::int[n] = begin
    rv::int[n]
    for i in 1:n
        rv[i] = categorical_rng(p)
    end
    rv
end
@deffun @doc "Draw n independent categories from the shared logits." categorical_logit_rng(int[n], eta::vector[k])::int[n] = begin
    rv::int[n]
    for i in 1:n
        rv[i] = categorical_logit_rng(eta)
    end
    rv
end

# Plate-produced varying logits use matrix[k, n], with one categorical vector
# per observation column. Match the density overload above in auto-GQ draws.
@deffun @doc "Draw one category per column of logits." categorical_logit_rng(int[n], eta::matrix[k,n])::int[n] = begin
    rv::int[n]
    for i in 1:n
        rv[i] = categorical_logit_rng(eta[:, i])
    end
    rv
end

# Multivariate location families. The sized token of one vector just unwraps: the
# native already returns vector[n]. Stan Math ships no `multi_normal_prec_rng`
# (verified via `stanc --dump-stan-math-signatures`), so that draw goes through the
# covariance form. Exact: N(mu, Omega^-1) == N(mu, inv(Omega)).
#
# Array-of-vector draws (`array[m] vector[n]`, SLIC `vector[m, n]`): the density
# side accepts the whole array, so `b::vector[m, n] ~ multi_*(…)` is one sampled
# carrier — written by hand, or produced by a plate whose single cell is a
# shared-argument multivariate prior (`_plate_vectorized_sample`, forward.jl).
# When no likelihood reaches it (a prior-only program) or it is cv-held-out, it
# is re-drawn in generated quantities, where each Stan multivariate RNG returns
# one vector: draw row by row, from a shared location or from row `i`'s own.
# snag centered-ranef-p-892a7790.
#
# `for i in 1:m` runs zero iterations for an empty array, and each native call is
# sized by its location vector alone, so none is in the guarded class (todo 19n8abc).
for (dist, native, lead, scale) in (
    (:multi_normal, :multi_normal, (), :cov),
    (:multi_normal_cholesky, :multi_normal_cholesky, (), :scale),
    (:multi_normal_prec, :multi_normal, (), :prec),
    (:multi_student_t, :multi_student_t, (:nu,), :scale),
    (:multi_student_t_cholesky, :multi_student_t_cholesky, (:nu,), :scale),
)
    drng, native_rng = Symbol(dist, :_rng), Symbol(native, :_rng)
    doc = "Draw independent $(replace(string(dist), '_' => ' ')) vector observations, retaining the requested single-vector or array-of-vectors shape."
    # The inverse is taken once, ahead of an array's loop.
    setup, arg = dist === :multi_normal_prec ? ((:(cov = inverse(prec)),), :cov) : ((), scale)
    single = dist === :multi_normal_prec ? :(inverse(prec)) : scale
    @eval @deffun @doc $doc $drng(vector[n], $(lead...), loc::vector[n], $scale)::vector[n] =
        $native_rng($(lead...), loc, $single)
    for (location, row) in ((:(loc::vector[n]), :loc), (:(loc::vector[m, n]), :(loc[i])))
        @eval @deffun @doc $doc $drng(vector[m, n], $(lead...), $location, $scale)::vector[m, n] = begin
            $(setup...)
            rv::vector[m, n]
            for i in 1:m
                rv[i] = $native_rng($(lead...), $row, $arg)
            end
            rv
        end
    end
end

# Natively-constrained square-matrix PARAMETERS. A family over `cov_matrix`,
# `corr_matrix`, `cholesky_factor_cov` or `cholesky_factor_corr` samples a single
# matrix (`<ct>[n]`, sized by one dim since `r_ndim(square_matrix) == 1`) or an
# array of them (`<ct>[m, n]`, i.e. `array[m] <ct>[n]`). Stan's densities take
# one matrix, so the array form is a UDF overload of the same `_lpdf` name that
# sums the element densities (typed by the sized element signatures beside the
# `@lhs` rows); `As ~ family(...)` then resolves to it. Its trailing arguments
# stay untyped so it never reads `dims(L)[2]`, which an empty array lacks. When
# no likelihood reaches the parameter (a prior-only program) or it is
# cv-held-out, it is re-drawn in generated quantities from the sized token of its
# DECLARED shape, `square_matrix[n]` or `square_matrix[m, n]` whatever the
# constrained family (the mangled name still carries it, e.g.
# `lkj_corr_cholesky_cholesky_factor_corr_rng`). The draw is a plain `matrix`,
# after the `dirichlet_rng`/`simplex` precedent; the lkj natives take the
# DIMENSION, not a container. Array draws loop `for i in 1:m`, which runs zero
# times for an empty array, and no native call is scalar-inflated, so all are
# outside the guarded class (todo 19n8abc).
for (dist, params, draw) in (
    (:wishart, (:nu, :Sigma), :(wishart_rng(nu, Sigma))),
    (:inv_wishart, (:nu, :Sigma), :(inv_wishart_rng(nu, Sigma))),
    (:wishart_cholesky, (:nu, :LSigma), :(wishart_cholesky_rng(nu, LSigma))),
    (:inv_wishart_cholesky, (:nu, :LSigma), :(inv_wishart_cholesky_rng(nu, LSigma))),
    (:lkj_corr, (:eta,), :(lkj_corr_rng(n, eta))),
    (:lkj_corr_cholesky, (:eta,), :(lkj_corr_cholesky_rng(n, eta))),
)
    dlpdf = Symbol(dist, :_lpdf)
    drng = Symbol(dist, :_rng)
    @eval @deffun @doc "Sum log densities over the array of square-matrix observations." $dlpdf(L::square_matrix[m, n], $(params...))::real = begin
        rv = 0.0
        for i in 1:m
            rv += $dlpdf(L[i], $(params...))
        end
        rv
    end
    @eval @deffun @doc "Draw one square matrix of the requested dimension from the base matrix distribution." $drng(square_matrix[n], $(params...))::matrix[n, n] = $draw
    @eval @deffun @doc "Draw an array of independent square matrices from the base matrix distribution." $drng(square_matrix[m, n], $(params...))::matrix[m, n, n] = begin
        rv::matrix[m, n, n]
        for i in 1:m
            rv[i] = $draw
        end
        rv
    end
end
# Matrix-draw families observed as plain data: the gq token is a 2-dim matrix,
# so the sized-token slot is `matrix[n,m]`. Each delegates to its native form.
@deffun @doc "Draw a wishart matrix with the requested matrix dimensions." wishart_rng(matrix[n,m], nu, Sigma)::matrix[n,m] = wishart_rng(nu, Sigma)
@deffun @doc "Draw a inv wishart matrix with the requested matrix dimensions." inv_wishart_rng(matrix[n,m], nu, Sigma)::matrix[n,m] = inv_wishart_rng(nu, Sigma)
@deffun @doc "Draw a wishart cholesky matrix with the requested matrix dimensions." wishart_cholesky_rng(matrix[n,m], nu, L)::matrix[n,m] = wishart_cholesky_rng(nu, L)
@deffun @doc "Draw a inv wishart cholesky matrix with the requested matrix dimensions." inv_wishart_cholesky_rng(matrix[n,m], nu, L)::matrix[n,m] = inv_wishart_cholesky_rng(nu, L)
@deffun @doc "Draw a lkj corr matrix with the requested matrix dimensions." lkj_corr_rng(matrix[n,m], eta)::matrix[n,m] = lkj_corr_rng(n, eta)
@deffun @doc "Draw a lkj corr cholesky matrix with the requested matrix dimensions." lkj_corr_cholesky_rng(matrix[n,m], eta)::matrix[n,m] = lkj_corr_cholesky_rng(n, eta)

# =============================================================================
# Longitudinal dose/time-response building blocks.
# Contract: StanBlocks ships the censored obs-model
# triad + the parametric mean KERNELS + index/broadcast helpers; a downstream
# term composes e.g. `log_y = baseline[series] + affectable .* time_resp .* exp(dose_resp)`
# and wires its own hierarchy. All resolve via the builtin path (no import).
# =============================================================================
@deffun begin
    # --- censored-normal observation model (limits of quantification) --------
    @stanonly begin
    # Scalar form: obs at/below the lower LOQ contributes the left-tail mass
    # (`normal_lcdf_stable`), at/above the upper LOQ the right-tail mass
    # (`normal_lccdf_stable`), otherwise the usual density. The gradients of
    # Stan's own pair are off by 2e-5 (relative) at ten standard deviations.
    # Indexed-accumulator idiom (real[1]) keeps a single trailing return without
    # early-return-in-branch.
    "Return the censored normal log likelihood: use the lower or upper tail at the observation outside the limits, and the density inside."
    truncated_normal_lpdf(obs::real, loc::real, scale::real, lloq::real, uloq::real)::real = begin
        rv::real[1]
        rv[1] = normal_lpdf(obs, loc, scale)
        if obs <= lloq
            rv[1] = normal_lcdf_stable(obs, loc, scale)
        else
            if obs >= uloq
                rv[1] = normal_lccdf_stable(obs, loc, scale)
            end
        end
        rv[1]
    end
    # Pointwise vector form (generated_quantities log-lik term).
    "Return pointwise censored normal log likelihood: use the lower or upper tail at the observation outside the limits, and the density inside."
    truncated_normal_lpdfs(obs::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = truncated_normal_lpdf(obs[i], loc[i], scale[i], lloq[i], uloq[i])
        end
        rv
    end
    # Vector form = sum of pointwise; `@lhs` opts it into base-level
    # `obs ~ truncated_normal(loc, scale, lloq, uloq)` sampling.
    "Sum censored normal log likelihood: use the lower or upper tail at the observation outside the limits, and the density inside."
    @lhs truncated_normal_lpdf(obs::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::real =
        sum(truncated_normal_lpdfs(obs, loc, scale, lloq, uloq))
    # Posterior-predictive draw: sample then clamp into [lloq, uloq]. Per-element
    # `normal_rng(loc[i], scale[i])`, matching the `_lpdfs` loop idiom right above.
    # HISTORY: this form was originally FORCED — the whole-vector
    # `draws::vector[n] = to_vector(normal_rng(loc, scale))` infers its size from
    # `scale` (`dims(scale)[1]`), and the signature-dimension alias table recorded
    # `n` only against the FIRST `vector[n]` arg `loc`, so the typed-assignment
    # shape check threw. That gap is CLOSED (functions.jl `fun_size_alias_names`
    # now records every guarded occurrence), so the whole-vector form transpiles
    # too; the per-element draw is kept because it is correct Stan, costs nothing,
    # and reads like its `_lpdfs` sibling.
    "Draw independent normal values and clamp each draw to its lower and upper quantification limits."
    truncated_normal_rng(loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = fmin(fmax(lloq[i], normal_rng(loc[i], scale[i])), uloq[i])
        end
        rv
    end
    # Sized-token gq path (delegates to the native form; cf. multi_normal_rng).
    # Bare `vector[n]` (no `::`) is the token slot, matching the tokenof shape.
    # The delegate is the explicit per-element loop above — no guard (todo 19n8abc).
    "Draw independent normal values and clamp each draw to its lower and upper quantification limits."
    truncated_normal_rng(vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] =
        truncated_normal_rng(loc, scale, lloq, uloq)

    # Heavy-tailed censored obs model. Direct analog of `truncated_normal` + a
    # leading `dof` arg. NOTE the censored branches evaluate the tail mass at the
    # LOQ LIMITS (`lloq`/`uloq`), whereas `truncated_normal_lpdf` evaluates it at
    # `obs`; the two coincide when a censored observation is recorded at its
    # limit, and each family keeps its own published semantics. `~
    # truncated_student_t(dof, loc, scale, lloq, uloq)` samples; SLIC auto-emits
    # the GQ log-lik + predictive draw. The tail masses take the stable
    # `student_t_lcdf_stable`/`student_t_lccdf_stable`: Stan's native pair has a
    # NaN gradient when `loc` equals the limit (snag native-student-t-b7023f91).
    "Return the censored Student-t log likelihood: use the lower or upper tail at the corresponding quantification limit outside the limits, and the density inside."
    truncated_student_t_lpdf(obs::real, dof::real, loc::real, scale::real, lloq::real, uloq::real)::real = begin
        rv::real[1]
        rv[1] = student_t_lpdf(obs, dof, loc, scale)
        if obs <= lloq
            rv[1] = student_t_lcdf_stable(lloq, dof, loc, scale)
        else
            if obs >= uloq
                rv[1] = student_t_lccdf_stable(uloq, dof, loc, scale)
            end
        end
        rv[1]
    end
    # Pointwise vector form (generated_quantities log-lik term).
    "Return pointwise censored Student-t log likelihood: use the lower or upper tail at the corresponding quantification limit outside the limits, and the density inside."
    truncated_student_t_lpdfs(obs::vector[n], dof::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = truncated_student_t_lpdf(obs[i], dof[i], loc[i], scale[i], lloq[i], uloq[i])
        end
        rv
    end
    # Vector form = sum of pointwise; `@lhs` opts it into base-level
    # `obs ~ truncated_student_t(dof, loc, scale, lloq, uloq)` sampling.
    "Sum censored Student-t log likelihood: use the lower or upper tail at the corresponding quantification limit outside the limits, and the density inside."
    @lhs truncated_student_t_lpdf(obs::vector[n], dof::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::real =
        sum(truncated_student_t_lpdfs(obs, dof, loc, scale, lloq, uloq))
    # Posterior-predictive draw: sample then clamp into [lloq, uloq]. Per-element
    # `student_t_rng(dof[i], loc[i], scale[i])`, same rationale as
    # `truncated_normal_rng` above (originally forced by the size-alias gap, now
    # kept for symmetry with the `_lpdfs` loop).
    "Draw independent Student-t values and clamp each draw to its lower and upper quantification limits."
    truncated_student_t_rng(dof::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = fmin(fmax(lloq[i], student_t_rng(dof[i], loc[i], scale[i])), uloq[i])
        end
        rv
    end
    # Sized-token gq path (delegates to the native form; cf. multi_normal_rng).
    # Bare `vector[n]` (no `::`) is the token slot, matching the tokenof shape.
    # The delegate is the explicit per-element loop above — no guard (todo 19n8abc).
    "Draw independent Student-t values and clamp each draw to its lower and upper quantification limits."
    truncated_student_t_rng(vector[n], dof::vector[n], loc::vector[n], scale::vector[n], lloq::vector[n], uloq::vector[n])::vector[n] =
        truncated_student_t_rng(dof, loc, scale, lloq, uloq)
    end

    # --- parametric mean kernels (per-observation; BRM does the [series] index) ---
    # Single-peak time response: with xi = (log t - loc)*exp(log_slope), the
    # value exp(log_inv_logit(xi)+log_inv_logit(-xi))*mag peaks once at log t=loc
    # and →0 as t→0 or t→∞ (log_slope stored unconstrained → exp() positive).
    "Return mag * logistic(xi) * logistic(-xi) elementwise, with xi = (log_time - loc)*exp(log_slope); the peak at loc is mag/4."
    @juliacompat biomarker_time_response(log_time::vector[n], loc::vector[n], log_slope::vector[n], mag::vector[n])::vector[n] = begin
        xi::vector[n] = (log_time - loc) .* exp(log_slope)
        exp(log_inv_logit(xi) + log_inv_logit(-xi)) .* mag
    end
    # Log dose response (sigmoid in log space): caller exp()s it in the compose.
    "Return log logistic((log_dose - loc)*exp(log_slope)) elementwise."
    @juliacompat biomarker_dose_response(log_dose::vector[n], loc::vector[n], log_slope::vector[n])::vector[n] = begin
        xi::vector[n] = (log_dose - loc) .* exp(log_slope)
        log_inv_logit(xi)
    end

    # --- index / broadcast helpers (transformed-data) ------------------------
    # Column-major linear indices: `xy` with `vec(M)[xy] == M[x,y]` for an
    # (max(x) × max(y)) matrix `M`.
    "Convert paired row and column indices to column-major linear indices, using max(x) as the row count."
    @juliacompat linear_idxs(x::int[n], y::int[n])::int[n] = begin
        m = max(x)
        rv::int[n]
        for i in 1:n
            rv[i] = x[i] + (y[i] - 1) * m
        end
        rv
    end
    # Elementwise max(x[i], y) / (x[i] > y) for a vector x and scalar y.
    "Return the maximum of each vector entry and the shared scalar y."
    @juliacompat broadcasted_max(x::vector[n], y::real)::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = fmax(x[i], y)
        end
        rv
    end
    "Return 1.0 where a vector entry exceeds y, and 0.0 elsewhere."
    @juliacompat broadcasted_gt(x::vector[n], y::real)::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = x[i] > y
        end
        rv
    end
    # True-positions of a 0/1 integer mask, à la Julia's `findall(mask)`. Returns
    # the 1-based indices where `m[i] != 0` as a data-sized `int[sum(m)]` array —
    # so `idx = findall(cmt .== 1)` materialises a transformed-data integer index
    # column ONCE (`cmt` is data), and both `y[idx]` and `mu[idx]` share it at zero
    # runtime/gradient cost. Boolean-mask indexing (which Stan lacks) is thus
    # expressed as ordinary integer-array indexing over a precomputed index.
    "Return the one-based positions of nonzero entries in a 0/1 integer mask."
    Base.findall(m::int[n])::int[sum(m)] = begin
        k = sum(m)
        rv::int[k]
        j = 1
        for i in 1:n
            if m[i] != 0
                rv[j] = i
                j += 1
            end
        end
        rv
    end
    "Check that the mask covers the indexed axis and return its true positions."
    Base.findall(m::int[n], extent::int)::int[sum(m)] = begin
        @stan_assert n == extent "Boolean indexing requires one mask entry per indexed element or group."
        findall(m)
    end
end

# The math builtins Stan vectorises elementwise: unary ones, binary ones over
# real arguments, binary ones whose first argument is an int (a Bessel order, a
# binary label), and the ternary `fma`. The `@defsig` groups below type them
# over containers (stanc 2.39's tables); their Julia twins apply the scalar twin
# to each element (`_julia_elementwise`, functions.jl).
const _ELEMENTWISE_UNARY = (sqrt, inv_sqrt, exp, log, log10, sin, cos, asin, acos, tan, atan,
    cosh, sinh, tanh, acosh, asinh, atanh,
    log1m, inv_logit, logit, log_inv_logit, log1m_exp, expm1, Phi, lgamma, abs,
    log1p_exp, Base.inv, Base.log1p,
    exp2, log2, cbrt, ceil, floor, round, trunc,
    square, erf, erfc, tgamma, digamma, trigamma,
    Phi_approx, inv_Phi, inv_cloglog, lambert_w0)
const _ELEMENTWISE_BINARY = (fmin, fmax, fdim, fmod, hypot, atan2, lbeta, lchoose, log_diff_exp,
    owens_t, gamma_p, gamma_q, log_modified_bessel_first_kind)
const _ELEMENTWISE_INT_BINARY = (binary_log_loss, bessel_first_kind, bessel_second_kind,
    modified_bessel_first_kind, modified_bessel_second_kind)
# Each with its argument count.
const _ELEMENTWISE_NARY = (
    ((f, 2) for f in (_ELEMENTWISE_BINARY..., _ELEMENTWISE_INT_BINARY...))..., (fma, 3),
)
# Whether Stan applies `f` elementwise over a container, so that a dotted call
# `f.(x)` over native containers is the undotted Stan call `f(x)` (forward.jl
# `_broadcast_call_is_native`; the `@defsig` groups below decide which argument
# shapes have an overload).
_is_native_elementwise(f) =
    any(g -> g === f, _ELEMENTWISE_UNARY) || any(((g, _),) -> g === f, _ELEMENTWISE_NARY)
_broadcast_callee(h::StanExpr2{<:types.func}) = type(h).info.value
for f in _ELEMENTWISE_UNARY
    @eval jcall(tag::Val{$(QuoteNode(nameof(f)))}, scope::_JuliaScope, x::AbstractArray) =
        _julia_elementwise(tag, scope, x)
end
# One method per mix of scalar and container arguments that holds a container;
# the all-scalar call stays with the scalar twin.
for (f, n) in _ELEMENTWISE_NARY, kinds in Iterators.product(ntuple(_ -> (Number, AbstractArray), n)...)
    all(==(Number), kinds) && continue
    xs = [Symbol(:x, i) for i in 1:n]
    @eval jcall(tag::Val{$(QuoteNode(nameof(f)))}, scope::_JuliaScope,
        $((:($x::$k) for (x, k) in zip(xs, kinds))...)) = _julia_elementwise(tag, scope, $(xs...))
end

@defsig begin
    Union{typeof.(_ELEMENTWISE_UNARY)...} => begin
        (real,)=>real
        (vector[n],)=>vector[n]
        (row_vector[n],)=>row_vector[n]
        (real[n],)=>real[n]
        (matrix[m,n],)=>matrix[m,n]
    end
    # An integer keeps its type, as in Stan and Julia. Typed `real`, `abs(k) / 2`
    # skipped the promotion of `_lower_integer_quotient` (forward.jl) and Stan
    # truncated it; the same goes for unary `+` / `-`, `prod` and `segment`.
    typeof(abs) => begin
        (int,) => int
        (int[n],) => int[n]
    end
    # real -> int conversion. Stan's `to_int` requires a `data`-qualified
    # argument; StanBlocks places deterministic functions of data in
    # `transformed data`, where the argument is data-qualified, so a data-side
    # `to_int(round(...))` (dPCR partition counts) satisfies Stan's contract.
    typeof(to_int) => begin
        (real,) => int
        (real[n],) => int[n]
    end
    Union{typeof.((log_sum_exp, ))...} => begin
        (real, real) => real
        (vector[n], vector[n]) => vector[n]
    end
    # Binary builtins Stan vectorises: a scalar with a container, or two
    # containers of one kind (stanc rejects `fmax(vector, row_vector)` and
    # `fmax(array[] real, vector)`). `types.int <: types.real`, so every row
    # also takes an int scalar, and the `real[n]` rows an `int[n]` in either
    # slot, which stanc promotes to `array[] real` (the mixed
    # `(array[] int, array[] real)` pair included; verified on stanc3 v2.39.0).
    # The scalar rows are in the "Scalar math" block. Nested arrays
    # (`array[] vector`, `array[,] real`) are not registered.
    Union{typeof.(_ELEMENTWISE_BINARY)...} => begin
        (real, vector[n]) => vector[n]
        (vector[n], real) => vector[n]
        (vector[n], vector[n]) => vector[n]
        (real, row_vector[n]) => row_vector[n]
        (row_vector[n], real) => row_vector[n]
        (row_vector[n], row_vector[n]) => row_vector[n]
        (real, matrix[m,n]) => matrix[m,n]
        (matrix[m,n], real) => matrix[m,n]
        (matrix[m,n], matrix[m,n]) => matrix[m,n]
        (real, real[n]) => real[n]
        (real[n], real) => real[n]
        (real[n], real[n]) => real[n]
    end
    # The int-first-argument binaries: an int with any container, or an int
    # array with a scalar or a 1-D container (stanc has no
    # `(array[] int, matrix)`).
    Union{typeof.(_ELEMENTWISE_INT_BINARY)...} => begin
        (int, vector[n]) => vector[n]
        (int, row_vector[n]) => row_vector[n]
        (int, matrix[m,n]) => matrix[m,n]
        (int, real[n]) => real[n]
        (int[n], real) => real[n]
        (int[n], vector[n]) => vector[n]
        (int[n], row_vector[n]) => row_vector[n]
        (int[n], real[n]) => real[n]
    end
    # `fma(x, y, z)`: scalars mixed with ONE of vector, row_vector or matrix
    # (stanc has no array forms).
    typeof(fma) => begin
        (vector[n], real, real) => vector[n]
        (real, vector[n], real) => vector[n]
        (real, real, vector[n]) => vector[n]
        (vector[n], vector[n], real) => vector[n]
        (vector[n], real, vector[n]) => vector[n]
        (real, vector[n], vector[n]) => vector[n]
        (vector[n], vector[n], vector[n]) => vector[n]
        (row_vector[n], real, real) => row_vector[n]
        (real, row_vector[n], real) => row_vector[n]
        (real, real, row_vector[n]) => row_vector[n]
        (row_vector[n], row_vector[n], real) => row_vector[n]
        (row_vector[n], real, row_vector[n]) => row_vector[n]
        (real, row_vector[n], row_vector[n]) => row_vector[n]
        (row_vector[n], row_vector[n], row_vector[n]) => row_vector[n]
        (matrix[m,n], real, real) => matrix[m,n]
        (real, matrix[m,n], real) => matrix[m,n]
        (real, real, matrix[m,n]) => matrix[m,n]
        (matrix[m,n], matrix[m,n], real) => matrix[m,n]
        (matrix[m,n], real, matrix[m,n]) => matrix[m,n]
        (real, matrix[m,n], matrix[m,n]) => matrix[m,n]
        (matrix[m,n], matrix[m,n], matrix[m,n]) => matrix[m,n]
    end
    # Matrix reductions returning real
    Union{typeof.((trace, determinant, log_determinant, log_determinant_spd))...} => begin
        (matrix[m,n],) => real
    end
    # Square-matrix-in, square-matrix-out
    Union{typeof.((inverse, inverse_spd, chol2inv, symmetrize_from_lower_tri))...} => begin
        (matrix[n,n],) => matrix[n,n]
    end
    typeof(generalized_inverse) => begin
        (matrix[m,n],) => matrix[n,m]
    end
    typeof(eigenvalues_sym) => begin
        (matrix[n,n],) => vector[n]
    end
    typeof(eigenvectors_sym) => begin
        (matrix[n,n],) => matrix[n,n]
    end
    typeof(crossprod) => begin
        (matrix[m,n],) => matrix[n,n]
    end
    typeof(tcrossprod) => begin
        (matrix[m,n],) => matrix[m,m]
    end
    typeof(multiply_lower_tri_self_transpose) => begin
        (matrix[m,n],) => matrix[m,m]
    end
    typeof(matrix_power) => begin
        (matrix[n,n], int[]) => matrix[n,n]
    end
    typeof(matrix_exp_multiply) => begin
        (matrix[m,m], matrix[m,n]) => matrix[m,n]
    end
    typeof(scale_matrix_exp_multiply) => begin
        (real[], matrix[m,m], matrix[m,n]) => matrix[m,n]
    end
    typeof(mdivide_left_spd) => begin
        (matrix[m,m], vector[m]) => vector[m]
        (matrix[m,m], matrix[m,n]) => matrix[m,n]
    end
    typeof(mdivide_right_spd) => begin
        (row_vector[m], matrix[m,m]) => row_vector[m]
        (matrix[m,n], matrix[n,n]) => matrix[m,n]
    end
    Union{typeof.((dot_self,))...} => begin
        (vector[n],) => real
        (row_vector[n],) => real
    end
    # The row/column products and self products also take a vector (n rows,
    # one column) or a row vector (one row, n columns).
    typeof(columns_dot_product) => begin
        (matrix[m,n], matrix[m,n]) => row_vector[n]
        (vector[n], vector[n]) => row_vector[1]
        (row_vector[n], row_vector[n]) => row_vector[n]
    end
    typeof(columns_dot_self) => begin
        (matrix[m,n],) => row_vector[n]
        (vector[n],) => row_vector[1]
        (row_vector[n],) => row_vector[n]
    end
    typeof(rows_dot_self) => begin
        (matrix[m,n],) => vector[m]
        (vector[n],) => vector[n]
        (row_vector[n],) => vector[1]
    end
    Union{typeof.((sort_asc, sort_desc))...} => begin
        (int[n],)=>int[n]
        (real[n],)=>real[n]
        (vector[n],)=>vector[n]
        (row_vector[n],)=>row_vector[n]
    end
    Union{typeof.((sort_indices_asc, sort_indices_desc))...} => begin
        (anything[n],)=>int[n]
        (vector[n],)=>int[n]
        (row_vector[n],)=>int[n]
    end
    # Quad forms: B'*A*B
    typeof(quad_form) => begin
        (matrix[m,m], vector[m]) => real
        (matrix[m,m], matrix[m,n]) => matrix[n,n]
    end
    typeof(quad_form_diag) => begin
        (matrix[m,m], vector[m]) => matrix[m,m]
        (matrix[m,m], row_vector[m]) => matrix[m,m]
    end
    typeof(quad_form_sym) => begin
        (matrix[m,m], vector[m]) => real
        (matrix[m,m], matrix[m,n]) => matrix[n,n]
    end
    Union{typeof.((trace_quad_form,))...} => begin
        (matrix[m,m], matrix[m,n]) => real
        (matrix[m,m], vector[m]) => real
    end
    typeof(trace_gen_quad_form) => begin
        (matrix[n,n], matrix[m,m], matrix[m,n]) => real
    end
    # diagonal
    typeof(diagonal) => begin
        (matrix[n,n],) => vector[n]
    end
    # row/col
    typeof(col) => begin
        (matrix[m,n], int[]) => vector[m]
    end
    typeof(row) => begin
        (matrix[m,n], int[]) => row_vector[n]
    end
    # norm / distance
    Union{typeof.((norm1, norm2))...} => begin
        (vector[n],) => real
        (row_vector[n],) => real
        (real[n],) => real
    end
    Union{typeof.((distance, squared_distance))...} => begin
        (vector[n], vector[n]) => real
        (row_vector[n], row_vector[n]) => real
    end
    # cumulative_sum for row_vector (already has vector, add row_vector)
    typeof(cumulative_sum) => begin
        (int[m],)=>int[m]
        (real[m],)=>real[m]
        (vector[m],)=>vector[m]
        (row_vector[m],)=>row_vector[m]
    end
    typeof(÷) => begin 
        (int, int) => int
    end
    # `/` of two integers is real, as in Julia: the emitted quotient promotes
    # its numerator (`_lower_integer_quotient`, forward.jl; decision `12ehvh9`),
    # and an elementwise `1 ./ Ks` infers its element type from this row.
    typeof(/) => begin
        (int, int) => real
    end
    # Stan's `int ^ int` is a real, with the value Julia gives (decision `14515l6`).
    typeof(^) => begin
        (int, int) => real
    end
    # Stan's `%` keeps the dividend's sign, as Julia's does.
    typeof(%) => begin
        (int, int) => int
    end
    Union{typeof.((+, -, *))...} => begin
        (int, int) => int
    end
    # The product, minimum and maximum of two Booleans are Boolean in Julia, so
    # `x[f .* h]` selects the entries where both hold.
    Union{typeof.((*, min, max))...} => begin
        (bool, bool) => bool
    end
    typeof(.*) => begin
        (bool, bool) => bool
    end
    typeof(abs) => begin
        (bool,) => bool
    end
    Union{typeof.((+, -, ^, *, /))...} => begin
        (real,) => real
        (vector[n],) => vector[n]
        (row_vector[n],) => row_vector[n]
        (int, real) => real
        (real, int) => real
        (real, real) => real
        # NOTE: scalar-array operand rows (`(int[n], int[n])`, `(int[n], int)`,
        # `(int, int[n])`, `(real[n], real[n])`, `(real, real[n])`) are deliberately
        # ABSENT — Stan has no elementwise `+ - * / ^` on `array[] int` / `array[] real`,
        # so they are rejected loudly by `_reject_scalar_array_elementwise` (functions.jl)
        # rather than silently emitting invalid Stan. Do not re-add them.
        (int, vector[n]) => vector[n]
        (real, vector[n]) => vector[n]
        (int, row_vector[n]) => row_vector[n]
        (real, row_vector[n]) => row_vector[n]
        (real, matrix[m,n]) => matrix[m,n]
        (vector[n], real) => vector[n]
        (vector[n], int) => vector[n]
        (vector[n], vector[m]) => vector[n]
        (row_vector[n], real) => row_vector[n]
        (row_vector[n], int) => row_vector[n]
        (row_vector[n], row_vector[m]) => row_vector[n]
        (matrix[m,n], real) => matrix[m,n]
    end
    Union{typeof.((+, -))...} => begin 
        (int,) => int
        (matrix[m,n],) => matrix[m,n]
        (matrix[m,n],matrix[m,n]) => matrix[m,n]
    end
    Union{typeof.((*, ))...} => begin
        (vector[m], row_vector[n]) => matrix[m,n]
        (row_vector[n], vector[n]) => real
        (row_vector[m], matrix[m,n]) => row_vector[n]
        (matrix[m,n], vector[n]) => vector[m]
        (matrix[m,n], matrix[n,o]) => matrix[m,o]
    end
    typeof(adjoint) => begin
        (vector[n],) => row_vector[n]
        (row_vector[n],) => vector[n]
        (matrix[m,n],) => matrix[n,m]
    end
    typeof(transpose) => begin
        (vector[n],) => row_vector[n]
        (row_vector[n],) => vector[n]
        (matrix[m,n],) => matrix[n,m]
    end
    typeof(getindex) => begin 
        (int[m], int) => int
        (bool[m], int) => bool
        (bool[m,n], int, int) => bool
        # A plate reads a mask as a range of flat storage (ragged) or a
        # whole row (fixed width). A model also takes a column or a block of a
        # Boolean matrix. All these reads must preserve the mask type.
        (bool[m], int[n]) => bool[n]
        (bool[m,n], int) => bool[n]
        (bool[m,n], int[o], int) => bool[o]
        (bool[m,n], int, int[o]) => bool[o]
        (bool[m,n], int[o], int[p]) => bool[o, p]
        (int[m], int[n]) => int[n]
        (int[m,n], int) => int[n]
        (int[m,n], int[o], int) => int[o]
        (int[m,n], int, int) => int
        # Array row-slice (`y[i, :]` desugars to `y[i, 1:n]`) and sub-array
        # (`y[a:b, c:d]`), mirroring the `matrix[m,n]` rows below. Without the
        # `(int[m,n], int, int[o])` row an int-array row-slice assignment
        # `y[i, :] = multinomial_rng(...)` degraded to `anything` (snag
        # multinomial-cust-59569d79).
        (int[m,n], int, int[o]) => int[o]
        (int[m,n], int[o], int[p]) => int[o, p]
        (real[m], int) => real
        (real[m], int[n]) => real[n]
        (real[m,n], int) => real[n]
        (real[m,n], int[o], int) => real[o]
        (real[m,n], int, int[o]) => real[o]
        (real[m,n], int[o], int[p]) => real[o, p]
        (vector[m], int[n]) => vector[n]
        (row_vector[m], int[n]) => row_vector[n]
        (any_vector[m], int) => real
        # Leave a whole entry `vs[i]` to the array-prefix rule in functions.jl.
        # A `vector[m,n]` signature here also matches arrays of simplexes and
        # ordered vectors, erasing the constraint before overload resolution.
        (any_vector[m,n], int, int) => real
        (vector[m,n], int[o], int) => real[o]
        (vector[m,n], int, int[o]) => vector[o]
        (vector[m,n], int[p], int[q]) => vector[p, q]
        (matrix[m,n], int, int) => real
        (matrix[m,n], int[o], int) => vector[o]
        (matrix[m,n], int, int[p]) => row_vector[p]
        (matrix[m,n], int[o], int[p]) => matrix[o, p]
        (matrix[m,n,k], int, int, int) => real
        (matrix[m,n,k], int, int[o], int) => vector[o]
        (matrix[m,n,k], int, int, int[p]) => row_vector[p]
        (matrix[m,n,k], int, int[o], int[p]) => matrix[o,p]
        # A constrained square matrix (or an array of them) indexes through the
        # `matrix[...]` rows above as K-by-K (`xformal_type`). Specialisation: a
        # block of a Cholesky-correlation factor taken from an array of them
        # (`L[g, :, :]`, the per-cell `lkj_corr_cholesky_lpdf` loop) stays one.
        (cholesky_factor_corr[m,n], int, int[o], int[p]) => cholesky_factor_corr[o]
    end
    typeof(std_normal_rng) => begin 
        () => real
    end
    Union{typeof.((normal_rng, cauchy_rng))...} => begin 
        (int, int) => real
        (int, real) => real
        (real, int) => real
        (real, real) => real
        (int, int[n]) => real[n]
        (int, any_vector[n]) => real[n]
        (real, int[n]) => real[n]
        (real, any_vector[n]) => real[n]
        (int[n], real) => real[n]
        (any_vector[n], real) => real[n]
        (any_vector[n], any_vector[n]) => real[n]
    end
    typeof(exponential_rng) => begin
        (real,)=>real
        (vector[n],)=>real[n]
    end
    Union{typeof.((lognormal_rng, gamma_rng, inv_gamma_rng, beta_rng, uniform_rng,
                    weibull_rng, frechet_rng, loglogistic_rng, von_mises_rng,
                    double_exponential_rng, logistic_rng, gumbel_rng,
                    pareto_rng, scaled_inv_chi_square_rng, neg_binomial_2_rng))...} => begin
        (real, real) => real
        (real, any_vector[n]) => real[n]
        (any_vector[n], real) => real[n]
        (any_vector[n], any_vector[n]) => real[n]
    end
    Union{typeof.((chi_square_rng, inv_chi_square_rng, rayleigh_rng))...} => begin
        (real,) => real
        (vector[n],) => real[n]
    end
    Union{typeof.((student_t_rng, skew_normal_rng, exp_mod_normal_rng,
                    skew_double_exponential_rng, pareto_type_2_rng))...} => begin
        (real, real, real) => real
        # Every argument vectorises in either orientation, including a shaped
        # third argument beside two scalars (the student_t scale case).
        (real, real, any_vector[n]) => real[n]
        (real, any_vector[n], real) => real[n]
        (real, any_vector[n], any_vector[n]) => real[n]
        (any_vector[n], real, real) => real[n]
        (any_vector[n], real, any_vector[n]) => real[n]
        (any_vector[n], any_vector[n], real) => real[n]
        (any_vector[n], any_vector[n], any_vector[n]) => real[n]
    end
    typeof(beta_binomial_rng) => begin
        (int[n], real, real) => int[n]
        (int[n], vector[n], real) => int[n]
        (int[n], real, vector[n]) => int[n]
        (int[n], vector[n], vector[n]) => int[n]
    end
    # Stan's `int .* int` is an integer, as in Julia. Typed `real`, `(n .* k) / 2`
    # skipped the promotion of `_lower_integer_quotient` (forward.jl) and Stan
    # rounded it. (`n ./ k` is lowered to the real quotient before it is typed.)
    typeof(.*) => begin
        (int, int) => int
    end
    # Stan's elementwise operators `.*` / `./` / `.^` (`elt_multiply`,
    # `elt_divide`, `pow`) take two operands of one native container type, or a
    # container and a scalar, and return that container — the complete
    # non-complex, non-array census of stanc 2.39 `--dump-stan-math-signatures`
    # (snag matrix-elementwi-c69bbd9a). Keyed on exactly these three: `.÷` and
    # the dotted comparisons also canonicalize to a `Base.BroadcastFunction`, but
    # Stan has no such operator for any operand type, so they must fail at trace
    # time instead of typing and rendering `BroadcastFunction(div)(…)` into the
    # program.
    Union{typeof(.*), typeof(./), typeof(.^)} => begin
        (real, real) => real
        # NOTE: scalar-array operand rows (`(real[n], real[n])`, `(real[n], real)`,
        # `(real, real[n])`, `(int[n], int)`, `(int[n], int[n])`) are deliberately
        # ABSENT — Stan has no elementwise `.* ./ .^` on `array[] int` / `array[] real`,
        # so they are rejected loudly by the `Base.BroadcastFunction` `tracetype` guard
        # (functions.jl) rather than silently emitting invalid Stan. Do not re-add them.
        (vector[n], real) => vector[n]
        (real, vector[n]) => vector[n]
        (vector[n], vector[n]) => vector[n]
        (row_vector[n], real) => row_vector[n]
        (real, row_vector[n]) => row_vector[n]
        (row_vector[n], row_vector[n]) => row_vector[n]
        (matrix[m,n], real) => matrix[m,n]
        (real, matrix[m,n]) => matrix[m,n]
        (matrix[m,n], matrix[m,n]) => matrix[m,n]
    end
    typeof(cholesky_decompose) => begin
        (matrix[n,n],) => matrix[n,n]
    end
    typeof(mdivide_right_tri_low) => begin
        (row_vector[n], matrix[n,n]) => row_vector[n] 
    end
    typeof(diag_pre_multiply) => begin
        (vector[m], matrix[m,n]) => matrix[m,n]
    end
    typeof(diag_post_multiply) => begin
        (matrix[m,n], vector[n]) => matrix[m,n] 
        (matrix[m,n], row_vector[n]) => matrix[m,n] 
    end
    typeof(gp_exp_quad_cov) => begin 
        # One-dimensional inputs (`array[] real`).
        (real[n], real, real) => matrix[n,n]
        (real[m], real[n], real, real) => matrix[m,n]
        # Multidimensional inputs (`array[] vector`), matching Stan's four
        # native self/cross-covariance overloads. `vector[n,d]` is SLIC's
        # spelling for `array[n] vector[d]`; the per-axis native scale is an
        # `array[d] real`, hence `real[d]` rather than `vector[d]` here.
        (vector[n,d], real, real) => matrix[n,n]
        (vector[n,d], real, real[d]) => matrix[n,n]
        (vector[m,d], vector[n,d], real, real) => matrix[m,n]
        (vector[m,d], vector[n,d], real, real[d]) => matrix[m,n]
    end
    typeof(size) => begin
        (vector[n],)=>int
        (real[n],)=>int
    end
    typeof(log_sum_exp) => begin 
        (real[n], ) => real
        (matrix[m,n], ) => real
        (row_vector[n], ) => real
        (vector[n], ) => real
    end
    Union{typeof.((|, &, ==, !=, <, <=, >, >=))...} => begin
        # Boolean-valued: `bool` (a subtype of `int`, so still an int everywhere
        # except that a `bool[n]` result used as a `getindex` argument means a
        # boolean mask). A scalar comparison stays semantically an int (renders as
        # `int`), so nothing downstream changes except mask-shaped indexing.
        (anything, anything) => bool
    end
    # step: Base.step is exported; Stan's step(real)->int dispatches on it
    typeof(step) => begin
        (real,) => int
        (int,) => int
    end
    # Julia functions with different Stan names (func_name overrides in functions.jl):
    #   length → num_elements,  minimum/maximum → min/max,
    #   LinearAlgebra.dot → dot_product,  abs2 → square
    typeof(length) => begin
        (vector[n],) => int
        (row_vector[n],) => int
        (matrix[m,n],) => int
        (real[n],) => int
        (int[n],) => int
        (anything[m,n],) => int
        (anything[m,n,o],) => int
    end
    # The entries of an array of vectors, row vectors or matrices, for the bound
    # of a loop over it (`_entry_count`, forward.jl).
    typeof(_array_entries) => begin
        (anything[m,n],) => int
        (anything[m,n,o],) => int
        (anything[m,n,o,p],) => int
    end
    Union{typeof.((minimum, maximum))...} => begin
        (real[n],) => real
        (int[n],) => int
        (vector[n],) => real
        (row_vector[n],) => real
    end
    typeof(abs2) => begin
        (real,) => real
        (int,) => real
        (vector[n],) => vector[n]
        (row_vector[n],) => row_vector[n]
        (matrix[m,n],) => matrix[m,n]
    end
    # prod/variance: Base.prod and Statistics.var are exported; must use @defsig not @deffun
    typeof(prod) => begin
        (real[n],) => real
        (int[n],) => int
        (vector[n],) => real
        (row_vector[n],) => real
        (matrix[m,n],) => real
    end
    typeof(variance) => begin
        (real[n],) => real
        (vector[n],) => real
        (row_vector[n],) => real
        (matrix[m,n],) => real
    end
    # quantile: Base function
    typeof(quantile) => begin
        (real[n], real) => real
        (vector[n], real) => real
        (row_vector[n], real) => real
    end
    # add_diag with vector/row_vector diagonal
    typeof(add_diag) => begin
        (matrix[n,n], real) => matrix[n,n]
        (matrix[n,n], vector[n]) => matrix[n,n]
        (matrix[n,n], row_vector[n]) => matrix[n,n]
    end
    # to_vector for row_vector and int array
    typeof(to_vector) => begin
        (vector[n],) => vector[n]
        (row_vector[n],) => vector[n]
        (real[n],) => vector[n]
        (int[n],) => vector[n]
        (matrix[m,n],) => vector[m*n]
    end
    typeof(to_row_vector) => begin
        (vector[n],) => row_vector[n]
        (row_vector[n],) => row_vector[n]
        (real[n],) => row_vector[n]
        (int[n],) => row_vector[n]
        (matrix[m,n],) => row_vector[m*n]
    end
    typeof(to_array_1d) => begin
        (vector[n],) => real[n]
        (row_vector[n],) => real[n]
        (int[n],) => int[n]
        (real[m,n],) => real[m*n]
        (int[m,n],) => int[m*n]
        (matrix[m,n],) => real[m*n]
    end
    # min/max for more types
    Union{typeof.((min, max))...} => begin
        (int, int) => int
        (real, real) => real
        (int, real) => real
        (real, int) => real
        (int[n],) => int
        (real[n],) => real
        (vector[n],) => real
        (row_vector[n],) => real
        (matrix[m,n],) => real
    end
end

# Julia's own functions for builtins the `@builtin_module` manifest declares
# as fresh functions. A body that names `mean` resolves the builtin, but one
# that holds the VALUE `Statistics.mean` (BRM's model scope, a `$(f)` splice)
# reached no tracetype and failed as `mean(::vector)::anything` (snag
# `mean-vector-trac-306ef1b4`). Each pair computes the same thing:
# `Statistics.std` / `Statistics.var` are Stan's `sd` / `variance` (both divide
# by N - 1; one element gives Stan 0, Julia NaN), `quantile` is Hyndman-Fan
# type 7 in both, and `hcat` / `reshape` are the `@juliacompat` forms written
# to match Base. `builtin.reverse` has no package-level alias (see its
# definition). Julia's `hypot` also takes one or three and more arguments;
# Stan's takes two, so those calls stop at trace time. Not here: `gamma`,
# `beta` and `binomial` are SLIC distribution families, while Julia's are
# special functions; `Base.tail` drops a tuple's first element, which is not
# Stan's `tail`.
for (f, g) in (
    (Statistics.mean, mean), (Statistics.std, sd), (Statistics.var, variance),
    (Statistics.quantile, quantile),
    (SpecialFunctions.erf, erf), (SpecialFunctions.erfc, erfc),
    (SpecialFunctions.digamma, digamma), (SpecialFunctions.trigamma, trigamma),
    (Base.log2, log2), (Base.cbrt, cbrt), (Base.fma, fma), (Base.hypot, hypot),
    (Base.hcat, hcat), (Base.reshape, reshape), (Base.reverse, builtin.reverse),
)
    @eval _slic_callable(::typeof($f)) = $g
end
# Of those, the Statistics functions take keywords in Julia and Stan's take none,
# so a keyword cannot reach the emitted call (functions.jl, `_reject_call_kwargs`).
_reject_call_kwargs(x::CanonicalExpr{<:Union{typeof.((mean, sd, variance, quantile))...}}) =
    isempty(x.kwargs) || error(
        "`", nameof(head(x)), "` takes no keyword arguments in Stan, so `",
        join(keys(x.kwargs), "`, `"), "` cannot be honoured; the keyword forms of ",
        "Julia's `Statistics` functions (`mean(x; dims=1)`, `std(x; corrected=false)`) ",
        "have no Stan counterpart. Call it without keywords, or write the computation out.",
    )

# Stan's per-axis multidimensional GP overload accepts `array[] real`, whereas
# an ordinary dense real vector in SLIC has Stan type `vector`. Keep the native
# @defsig rows exact and provide the consumer-facing vector convenience as a
# real UDF adapter; registering `(array[] vector, real, vector)` as native would
# transpile but fail stanc's signature check.
@deffun begin
    @stanonly begin
    "Evaluate the squared-exponential covariance with one length scale per coordinate, accepting length scales as a vector."
    gp_exp_quad_cov(x::vector[n,d], sigma::real,
                    length_scale::vector[d])::matrix[n,n] =
        gp_exp_quad_cov(x, sigma, to_array_1d(length_scale))
    "Evaluate the squared-exponential covariance with one length scale per coordinate, accepting length scales as a vector."
    gp_exp_quad_cov(x1::vector[m,d], x2::vector[n,d], sigma::real,
                    length_scale::vector[d])::matrix[m,n] =
        gp_exp_quad_cov(x1, x2, sigma, to_array_1d(length_scale))
    end
end

const TolODESolver = Union{typeof.((ode_rk45_tol, ode_ckrk_tol, ode_adams_tol, ode_bdf_tol))...}
const NoTolODESolver = Union{typeof.((ode_rk45, ode_ckrk, ode_adams, ode_bdf))...}
const ODESolver = Union{TolODESolver, NoTolODESolver}
const TolAlgebraSolver = Union{typeof.((solve_newton_tol, solve_powell_tol))...}
const NoTolAlgebraSolver = Union{typeof.((solve_newton, solve_powell))...}
const AlgebraSolver = Union{TolAlgebraSolver, NoTolAlgebraSolver}
const ReduceSumFunction = Union{typeof.((reduce_sum, reduce_sum_static))...}

# Argument positions of an ODE solver call. Stan's overloads take
# `(f, y0, t0, times, [rel_tol, abs_tol, max_num_steps,] args...)` or, with an
# analytic Jacobian UDF, `(f, jac, y0, …)` (the `nsiccha/stanc3` `dde-solver`
# line): a function in the second slot shifts everything after it by one.
_is_function_token(::StanExpr2{<:Union{types.func,types.closure}}) = true
_is_function_token(_) = false
_ode_has_jacobian(x::CanonicalExpr{<:ODESolver}) = _is_function_token(x.args[2])
# `ode_jacobian_error(f, jac, t, y, args...)` returns the largest difference
# between `jac` and the autodiff Jacobian of `f` at `(t, y, args...)`, relative
# to max(1, |entry|). Its arguments are those of the solver's `f` and `jac`.
const ODEJacobianCheck = typeof(ode_jacobian_error)
const ODEJacobianCall = Union{ODESolver,ODEJacobianCheck}
_ode_has_jacobian(x::CanonicalExpr{ODEJacobianCheck}) = true
_ode_t0(x::CanonicalExpr{ODEJacobianCheck}) = x.args[3]
_ode_y0(x::CanonicalExpr{ODEJacobianCheck}) = x.args[4]
_ode_rest(x::CanonicalExpr{ODEJacobianCheck}) = x.args[3:end]
_ode_variadic(x::CanonicalExpr{ODEJacobianCheck}) = (x.args[5:end]..., _closure_captures(x.args[1])...)
tracetype_by_head(::ODEJacobianCheck, x::CanonicalExpr{ODEJacobianCheck}) = begin
    length(x.args) >= 4 && _is_function_token(x.args[1]) && _is_function_token(x.args[2]) || error(
        "`ode_jacobian_error(f, jac, t, y, args...)` takes the right-hand side `f`, its ",
        "Jacobian `jac`, a time and a state; got `", short_expr(x), "`."
    )
    StanType(types.real)
end
_ode_offset(x::CanonicalExpr{<:ODESolver}) = _ode_has_jacobian(x) ? 1 : 0
_ode_controls(::CanonicalExpr{<:TolODESolver}) = 3
_ode_controls(::CanonicalExpr{<:NoTolODESolver}) = 0
_ode_y0(x::CanonicalExpr{<:ODESolver}) = x.args[2 + _ode_offset(x)]
_ode_t0(x::CanonicalExpr{<:ODESolver}) = x.args[3 + _ode_offset(x)]
_ode_times(x::CanonicalExpr{<:ODESolver}) = x.args[4 + _ode_offset(x)]
# Everything after `f` (and `jac`), as rendered at the call site.
_ode_rest(x::CanonicalExpr{<:ODESolver}) = x.args[(2 + _ode_offset(x)):end]
# The trailing arguments Stan forwards to `f` (and `jac`): the caller's, then
# the captures of a closure `f`, which the call threads after them.
_ode_variadic(x::CanonicalExpr{<:ODESolver}) =
    (x.args[(5 + _ode_offset(x) + _ode_controls(x)):end]..., _closure_captures(x.args[1])...)
# The arguments Stan calls `f` and `jac` with: `(t, y, args...)`.
_ode_rhs_call_args(x::CanonicalExpr{<:ODEJacobianCall}) = (_ode_t0(x), _ode_y0(x), _ode_variadic(x)...)

_passed_callees(x::CanonicalExpr{<:ReduceSumFunction}) = (; slots=(1,), args=_reduce_sum_call_args, inline=false)
_passed_callees(x::CanonicalExpr{<:ODESolver}) =
    (; slots=_ode_has_jacobian(x) ? (1, 2) : (1,), args=_ode_rhs_call_args, inline=false)
_passed_callees(x::CanonicalExpr{<:AlgebraSolver}) = (; slots=(1,), args=_algebra_rhs_call_args, inline=false)
# The element loops call `f` with one element of what they iterate over.
_passed_callees(x::CanonicalExpr{<:Union{typeof(jbroadcasted),typeof(jmap)}}) =
    (; slots=(1,), args=x -> map(a -> _jb_elem(a, nothing), x.args[2:end]), inline=true)
_passed_callees(x::CanonicalExpr{typeof(simple_reduce_sum)}) =
    (; slots=(1,), args=x -> (_jb_elem(x.args[2], nothing), x.args[3:end]...), inline=true)

tracetype_by_head(::ODESolver, x::CanonicalExpr{<:ODESolver}) = StanType(
    types.vector, (stan_size(_ode_times(x), 1), stan_size(_ode_y0(x), 1))
)

# Stan's algebraic solvers return a vector with the initial guess's extent.
# The residual receives that vector followed by the caller's variadic inputs;
# solver tolerances are controls, not residual arguments.
for H in _head_types(AlgebraSolver)
    @eval tracetype_by_head(::$H, x::CanonicalExpr{<:$H,<:Tuple{Any,StanExpr2{<:types.vector,1},Vararg}}) =
        StanType(types.vector, (stan_size(x.args[2], 1),))
end
_algebra_args(x::CanonicalExpr{<:NoTolAlgebraSolver}) = x.args[3:end]
_algebra_args(x::CanonicalExpr{<:TolAlgebraSolver}) = x.args[6:end]
# The arguments Stan calls the residual with.
_algebra_rhs_call_args(x) = (x.args[2], _algebra_args(x)..., _closure_captures(x.args[1])...)
fetch_functions!(x::CanonicalExpr{<:AlgebraSolver}; info, context=nothing) = fetch_functions!(
    CanonicalExpr(x.args[1], _algebra_rhs_call_args(x)...); info, context
)

# ── Torsten `pmx_solve_*` analytical (closed-form) PK solvers ──
# Torsten (metrumresearchgroup/Torsten) extends Stan — a pmx-aware stanc3 fork plus
# a `torsten_math` submodule — with NONMEM-style event-schedule solvers. The
# analytical compartment models take the event arrays
#   time, amt, rate, ii  :: array[] real     (AutoDiffable)
#   evid, cmt, addl, ss   :: array[] int      (data)
# followed by the PK parameters `theta` (+ optional biovar/tlag), and return a
# `matrix[nCmt, nEvent]` of per-compartment amounts at each event. nCmt is fixed
# per model (onecpt = depot+central = 2; twocpt = +peripheral = 3); nEvent is the
# leading dim of the first argument (`time`) — the same shape-from-an-argument
# pattern as the native `ODESolver` tracetype above. `func_name(x::Function)`
# emits the bare Stan name and the generic `CanonicalExpr` show renders the
# positional call, so only the return-type tracetype is needed (no show method).
_pmx_solve_tracetype(x, ncmt) = StanType(
    types.matrix, (stan_expr(ncmt, ncmt), stan_size(x.args[1], 1))
)
tracetype_by_head(::typeof(pmx_solve_onecpt), x::CanonicalExpr{typeof(pmx_solve_onecpt)}) = _pmx_solve_tracetype(x, 2)
tracetype_by_head(::typeof(pmx_solve_twocpt), x::CanonicalExpr{typeof(pmx_solve_twocpt)}) = _pmx_solve_tracetype(x, 3)
# The effect-compartment variants append one effect compartment to the same
# closed-form models and take the same argument layout.
tracetype_by_head(::typeof(pmx_solve_onecpt_effcpt), x::CanonicalExpr{typeof(pmx_solve_onecpt_effcpt)}) = _pmx_solve_tracetype(x, 3)
tracetype_by_head(::typeof(pmx_solve_twocpt_effcpt), x::CanonicalExpr{typeof(pmx_solve_twocpt_effcpt)}) = _pmx_solve_tracetype(x, 4)
# `pmx_solve_linode(time, …, ss, K, biovar, tlag)` solves `y' = K y` by matrix
# exponential. nCmt is the row count of `K`: a `matrix`, or an `array[] matrix`
# (one system matrix per event), whose rows are its second-to-last dimension.
tracetype_by_head(::typeof(pmx_solve_linode), x::CanonicalExpr{typeof(pmx_solve_linode)}) = StanType(
    types.matrix, (stan_size(x.args[9], stan_ndim(x.args[9]) - 1), stan_size(x.args[1], 1))
)

# ── Torsten functor (general-ODE) and coupled event solvers ──
#   pmx_solve_{rk45,bdf,adams}(f, nCmt, time, amt, rate, ii, evid, cmt, addl, ss,
#       theta[, biovar, tlag][, x_r, x_i][, rel_tol, abs_tol, max_num_steps
#       [, as_rel_tol, as_abs_tol, as_max_num_steps]])     → matrix[nCmt, nEvent]
#   pmx_solve_{onecpt,twocpt}_{rk45,bdf}(f, nOde, time, …, ss, theta, biovar,
#       tlag[, <tolerances>])                               → matrix[nPK + nOde, nEvent]
# The first family integrates the user's ODE `f` over the same NONMEM event
# schedule as the analytical solvers. The coupled family solves the one-/two-
# compartment PK states (nPK = 2 / 3) in closed form and only the user's `nOde`
# downstream states numerically; `f` receives the PK amounts as `y_pk`.
#
# Torsten's pmx stanc fixes the RHS signature; it is NOT Stan's variadic ODE
# interface, so the solver cannot forward trailing arguments to `f`:
#   vector f(real t, vector y, array[] real theta, data array[] real x_r, data array[] int x_i)
#   vector f(real t, vector y, vector y_pk, array[] real theta, data array[] real x_r, data array[] int x_i)
# Parameters reach `f` through `theta` (one row per event when `theta` is an
# `array[,] real`), data through the optional per-event `x_r`/`x_i` rows; Torsten
# passes empty arrays when they are omitted (and the coupled family has none).
# The RHS is fetched at exactly that call (`_pmx_rhs_call`), and the solver call
# names it in the function slot (`show(::CanonicalExpr{<:PMXFunctorSolver})`). A
# closure that captures values cannot be threaded through that fixed signature
# as it is; the call is rewritten to a generated adapter first (below).
const PMXODESolver = Union{typeof.((pmx_solve_rk45, pmx_solve_bdf, pmx_solve_adams))...}
const PMXCoupledSolver = Union{typeof.((
    pmx_solve_onecpt_rk45, pmx_solve_onecpt_bdf, pmx_solve_twocpt_rk45, pmx_solve_twocpt_bdf,
))...}
const PMXFunctorSolver = Union{PMXODESolver, PMXCoupledSolver}
_pmx_n_pk(::CanonicalExpr{<:Union{typeof(pmx_solve_onecpt_rk45), typeof(pmx_solve_onecpt_bdf)}}) = 2
_pmx_n_pk(::CanonicalExpr{<:Union{typeof(pmx_solve_twocpt_rk45), typeof(pmx_solve_twocpt_bdf)}}) = 3
_pmx_check_functor_call(x::CanonicalExpr) = begin
    _pmx_check_arguments(x)
    # `expand_inline_or_trace` replaces a capturing closure by its capture-free
    # adapter before the call is traced; one arriving here bypassed that rewrite.
    isempty(_closure_captures(x.args[1])) || error(
        "$(nameof(head(x))): internal error — a capturing right-hand-side closure ",
        "reached the solver's tracetype without the theta-packing rewrite."
    )
end
# `has_theta = false`: the short-closure form of the ODE family (below) omits it.
_pmx_check_arguments(x::CanonicalExpr, has_theta = true) = begin
    fname = nameof(head(x))
    nmin = has_theta ? 11 : 10
    length(x.args) >= nmin || error(
        "$fname: expected at least $nmin arguments `(f, n, time, amt, rate, ii, evid, cmt, ",
        "addl, ss", has_theta ? ", theta" : "", ", …)`, got $(length(x.args))."
    )
    n = x.args[2]
    (center_type(n) <: types.int && stan_ndim(n) == 0) || error(
        "$fname: the second argument (the compartment / ODE count) must be an `int`, ",
        "got `$(sigtype(n))`."
    )
end
tracetype_by_head(::PMXODESolver, x::CanonicalExpr{<:PMXODESolver}) = begin
    _pmx_check_functor_call(x)
    StanType(types.matrix, (x.args[2], stan_size(x.args[3], 1)))
end
tracetype_by_head(::PMXCoupledSolver, x::CanonicalExpr{<:PMXCoupledSolver}) = begin
    _pmx_check_functor_call(x)
    n_cmt = stan_expr(CanonicalExpr(+, stan_expr(_pmx_n_pk(x)), x.args[2]))
    StanType(types.matrix, (n_cmt, stan_size(x.args[3], 1)))
end
_pmx_row(a, context) = stan_ndim(a) >= 2 ? _jb_elem(a, context) : a
_pmx_state(n) = StanExpr(:_, StanType(types.vector, (n,)))
_pmx_states(x::CanonicalExpr{<:PMXODESolver}) = (_pmx_state(x.args[2]),)
_pmx_states(x::CanonicalExpr{<:PMXCoupledSolver}) =
    (_pmx_state(x.args[2]), _pmx_state(stan_expr(_pmx_n_pk(x))))
# The optional tail after `theta` (argument 11, so the tail starts at `from`),
# as `(biovar_tlag, x_r_x_i, tolerances)`: `biovar, tlag` are arrays, the
# per-event `x_r, x_i` are 2-D arrays that follow them (ODE family only), and the
# tolerances are scalars.
_pmx_tail(x::CanonicalExpr{<:PMXODESolver}, from = 12) = begin
    tail = x.args[from:end]
    nb = length(tail) >= 2 && stan_ndim(tail[1]) >= 1 ? 2 : 0
    nx = nb == 2 && length(tail) >= 4 && stan_ndim(tail[3]) == 2 ? 2 : 0
    (tail[1:nb], tail[nb+1:nb+nx], tail[nb+nx+1:end])
end
_pmx_tail(x::CanonicalExpr{<:PMXCoupledSolver}, from = 12) =
    (x.args[from:min(from + 1, end)], (), x.args[from+2:end])
_pmx_has_data_rows(x) = !isempty(_pmx_tail(x)[2])
_pmx_data_rows(x, context) = _pmx_has_data_rows(x) ?
    (_jb_elem(x.args[14], context), _jb_elem(x.args[15], context)) :
    (StanExpr(:_, StanType(types.real, (stan_expr(0),))),
     StanExpr(:_, StanType(types.int, (stan_expr(0),))))
_pmx_rhs_call(x::CanonicalExpr{<:PMXFunctorSolver}, context) = CanonicalExpr(
    x.args[1], _jb_elem(x.args[3], context), _pmx_states(x)...,
    _pmx_row(x.args[11], context), _pmx_data_rows(x, context)...,
)
fetch_functions!(x::CanonicalExpr{<:PMXFunctorSolver}; info, context=nothing) = begin
    rhs = _pmx_rhs_call(x, context)
    fetch_functions!(rhs; info, context)
    # A right-hand side with no method for Torsten's call gets no definition and
    # would reach stanc as an undeclared identifier.
    get(info, sig_expr(rhs), nothing) === nothing && error(
        nameof(head(x)), ": the right-hand side `", _pmx_rhs_label(x.args[1]), "` has no ",
        "method for Torsten's call `(", join(_pmx_rhs_slots(x), ", "), ")` with types `(",
        join(map(a -> sigtype(a), rhs.args), ", "), ")`. Define it with that signature, ",
        "or call a function taking other arguments through a closure: ",
        "`(", join(_pmx_short_slots(x), ", "), ") -> f(", join(_pmx_short_slots(x), ", "), ", …)`."
    )
end
_pmx_rhs_label(f::StanExpr2{<:types.func}) = nameof(type(f).info.value)
_pmx_rhs_label(f::Function) = nameof(f)
_pmx_rhs_label(_) = "f"

# ── Capturing closures as functor right-hand sides: a generated adapter ──
# Torsten calls the right-hand side with its fixed signature, so a closure's
# captured values cannot follow as trailing call arguments the way `ode_rk45`
# threads them (`show(::CanonicalExpr{<:ODESolver})`). The call is rewritten
# before it is traced instead:
#   - each capture is flattened onto the END of an argument Torsten forwards to
#     the right-hand side: autodiff reals onto `theta` (onto every row of a
#     per-event `array[,] real` theta), model-scope data reals onto `x_r`, ints
#     onto `x_i`.
#     Reaching `x_r`/`x_i` inserts Torsten's documented defaults `biovar = 1`,
#     `tlag = 0` when the call omitted them, and empty per-event rows for the
#     other one of the pair when only one carries captures;
#   - the closure is replaced by a capture-free closure at Torsten's arity whose
#     body first re-reads each capture from that tail, re-binds the user's own
#     argument to the leading part, and then runs the user's body. It lifts to a
#     Stan function through the ordinary closure `_fundef`.
# Reading the captures from the END leaves the user's own arguments any size,
# so only a capture needs a literal size. The coupled solvers forward no
# `x_r`/`x_i`: their data reals ride `theta`, and an int capture is refused.
#
# A closure may also take just `(t, y)` (coupled: `(t, y, y_pk)`) and reach
# everything else through captures; the adapter supplies the remaining slots.
# The ODE family's call then omits `theta` as well, because only the right-hand
# side reads it. A coupled solver's call keeps it: its closed-form PK
# compartments read their parameters from the front of `theta`.
# A `@deffun` with extra arguments, `f(t, y, cl, v, ka)`, is called through
# such a closure: `(t, y) -> f(t, y, cl, v, ka)`.
@deffun begin
    @stanonly begin
    # A per-event `theta`/`x_r`/`x_i` argument with `extra` appended to each row.
    "Append the same extra values to every event row, preserving the element type and row count."
    pmx_append_each(rows::real[n, k], extra::real[m])::real[n, k + m] = begin
        out::real[n, k + m]
        for i in 1:n
            out[i] = append_array(rows[i], extra)
        end
        out
    end
    "Append the same extra values to every event row, preserving the element type and row count."
    pmx_append_each(rows::int[n, k], extra::int[m])::int[n, k + m] = begin
        out::int[n, k + m]
        for i in 1:n
            out[i] = append_array(rows[i], extra)
        end
        out
    end
    end
end
_pmx_rhs_slots(::CanonicalExpr{<:PMXODESolver}) = (:t, :y, :theta, :x_r, :x_i)
_pmx_rhs_slots(::CanonicalExpr{<:PMXCoupledSolver}) = (:t, :y, :y_pk, :theta, :x_r, :x_i)
_pmx_short_slots(::CanonicalExpr{<:PMXODESolver}) = (:t, :y)
_pmx_short_slots(::CanonicalExpr{<:PMXCoupledSolver}) = (:t, :y, :y_pk)
_pmx_forwards_data(::CanonicalExpr{<:PMXODESolver}) = true
_pmx_forwards_data(::CanonicalExpr{<:PMXCoupledSolver}) = false
_pmx_call_has_theta(::CanonicalExpr{<:PMXODESolver}, short) = !short
_pmx_call_has_theta(::CanonicalExpr{<:PMXCoupledSolver}, short) = true
# Only a full-arity closure without captures is already Torsten-shaped.
_pmx_needs_adapter(f, x) = false
_pmx_needs_adapter(f::StanExpr2{<:types.closure}, x) = !isempty(_closure_captures(f)) ||
    length(type(f).info.value.arg_names) != length(_pmx_rhs_slots(x))
expand_inline_or_trace(x::CanonicalExpr{<:PMXFunctorSolver}; info) =
    _pmx_needs_adapter(x.args[1], x) ?
        forward!(_pmx_adapter_call(x, type(x.args[1]).info.value; info); info) :
        invoke(expand_inline_or_trace, Tuple{CanonicalExpr}, x; info)
_pmx_adapter_call(x, cl; info) = begin
    fname = nameof(head(x))
    slots = _pmx_rhs_slots(x)
    short_slots = _pmx_short_slots(x)
    (isnothing(cl.vararg_name) && length(cl.arg_names) in (length(short_slots), length(slots))) || error(
        "$fname: the right-hand-side closure takes `(", join(vcat(string.(collect(cl.arg_names)),
        isnothing(cl.vararg_name) ? String[] : ["$(cl.vararg_name)..."]), ", "), ")`, but Torsten ",
        "calls it as `(", join(slots, ", "), ")`; a closure may also take just `(",
        join(short_slots, ", "), ")` and capture everything else."
    )
    short = length(cl.arg_names) == length(short_slots)
    has_theta = _pmx_call_has_theta(x, short)
    _pmx_check_arguments(x, has_theta)
    # The short slots are a prefix of Torsten's, so `zip` names exactly those.
    user = Dict(zip(slots, cl.arg_names))
    body = _without_owned!(Any[], cl.body)
    stmts = _block_statements(body)
    referenced = _syntax_names(body)
    taken = union(referenced, cl.arg_names)
    caps = [_pmx_capture(x, name, v; info) for (name, v) in cl.captures]
    names = copy(user)
    prologue = Any[]
    packed = Dict{Symbol,Any}()
    for slot in (:theta, :x_r, :x_i)
        here = filter(c -> c.slot === slot, caps)
        isempty(here) && continue
        order, packed[slot] = _pmx_pack(here)
        a = names[slot] = _fresh_name!(Symbol(slot, :_ext), taken)
        o = _fresh_name!(Symbol(slot, :_end), taken)
        push!(prologue, :($o = size($a) - $(sum(c -> c.len, order))))
        get(user, slot, nothing) in referenced && push!(prologue, :($(user[slot]) = $a[1:$o]))
        first = 1
        for c in order
            push!(prologue, :($(c.name) = $(_pmx_unpack(c.T, c.dims, a, o, first))))
            first += c.len
        end
    end
    for slot in slots
        haskey(names, slot) || (names[slot] = _fresh_name!(slot, taken))
    end
    adapter = _closure_stan_expr((
        arg_names = Tuple(names[s] for s in slots),
        vararg_name = nothing,
        body = Expr(:block, prologue..., stmts...),
        captures = OrderedDict{Symbol,Any}(),
        kwargs = (),
        source = cl.source,
        id = _next_closure_id(info),
        mod = cl.mod,
    ))
    biovar_tlag, data, tol = _pmx_tail(x, has_theta ? 12 : 11)
    all(a -> stan_ndim(a) == 0, tol) || error(
        "$fname: after ", has_theta ? "`theta`" : "the event arrays", " expected ",
        "`biovar, tlag`", _pmx_forwards_data(x) && !short ? ", then `x_r, x_i`," : "",
        " and then scalar tolerances; got an array among the tolerances."
    )
    short && !isempty(data) && error(
        "$fname: the closure `(", join(cl.arg_names, ", "), ")` cannot read the `x_r`/`x_i` ",
        "the call passes; take `(", join(slots, ", "), ")` to read them, or capture the data."
    )
    if haskey(packed, :x_r) || haskey(packed, :x_i)
        n = x.args[2]
        isempty(biovar_tlag) && (biovar_tlag = (
            CanonicalExpr(builtin.rep_array, 1.0, n), CanonicalExpr(builtin.rep_array, 0.0, n),
        ))
        x_r, x_i = isempty(data) ? (nothing, nothing) : data
        data = (
            _pmx_rows_with(x, x_r, get(packed, :x_r, nothing), 0.0),
            _pmx_rows_with(x, x_i, get(packed, :x_i, nothing), 0),
        )
    end
    CanonicalExpr(
        head(x), adapter, x.args[2:10]...,
        _pmx_theta_with(has_theta ? x.args[11] : nothing, get(packed, :theta, nothing)),
        biovar_tlag..., data..., tol...,
    )
end
# A capture as the adapter carries it: the slot it rides, its center type, and
# its literal value shape (`()` for a scalar) and flat length.
_pmx_capture(x, name, v; info) = begin
    fname = nameof(head(x))
    T = center_type(v)
    shape = _pmx_capture_shape(T, v)
    isnothing(shape) && error(
        "$fname: the right-hand-side closure captures `$name` of type `$(sigtype(v))`, ",
        "which cannot be packed into Torsten's `theta`/`x_r`/`x_i`. A capture may be an ",
        "`int` or `real` scalar or 1-D array, a `vector`, a `row_vector` or a `matrix`; ",
        "pass anything else through `theta` yourself."
    )
    dims = map(_pmx_literal_size, shape)
    any(isnothing, dims) && error(
        "$fname: the right-hand-side closure captures `$name` of type `$(sigtype(v))`, ",
        "whose size is not a literal. The generated right-hand side reads each capture ",
        "from the end of `theta`/`x_r`/`x_i` and cannot see a data size; capture its ",
        "elements as scalars, or pass it through `theta` yourself."
    )
    (; name, T, dims, value = v, len = prod(dims; init = 1), slot = _pmx_capture_slot(x, name, v, T; info))
end
_pmx_capture_shape(::Type{<:types.real}, v) = stan_ndim(v) <= 1 ? stan_size(v) : nothing
_pmx_capture_shape(::Type{<:types.any_vector}, v) = stan_ndim(v) == 1 ? stan_size(v) : nothing
_pmx_capture_shape(::Type{<:types.matrix}, v) = length(index_shape(v)) == 2 ? index_shape(v) : nothing
_pmx_capture_shape(::Type, v) = nothing
_pmx_literal_size(s::Integer) = Int(s)
_pmx_literal_size(s::StanExpr) = _pmx_literal_size(expr(s))
_pmx_literal_size(_) = nothing
_pmx_capture_slot(x, name, v, ::Type{<:types.int}; info) = _pmx_forwards_data(x) ? :x_i : error(
    "$(nameof(head(x))): the right-hand-side closure captures the int `$name`, but the ",
    "coupled solvers forward no `x_i` to the right-hand side, and `theta` holds reals. ",
    "Capture a real instead, or solve the whole system with `pmx_solve_rk45`/`bdf`/`adams`."
)
# Torsten's `x_r` is data-only. Inside a `@deffun` body even a `:data`-qualified
# value is a function argument (or derived from one), which Stan never treats
# as data, so only a model-scope data real rides `x_r`.
_pmx_capture_slot(x, name, v, ::Type; info) =
    qual(v) == :data && _pmx_forwards_data(x) && _is_model_decl_scope(info) ? :x_r : :theta
# The captures riding one slot in packed order — real scalars first, as one
# `[…]` literal — and the 1-D array they pack to at the call site.
_pmx_real_scalar(c) = isempty(c.dims) && !(c.T <: types.int)
_pmx_pack(caps) = begin
    scalars = filter(_pmx_real_scalar, caps)
    others = filter(!_pmx_real_scalar, caps)
    parts = Any[_pmx_flat(c.T, c.value, c.dims) for c in others]
    isempty(scalars) || pushfirst!(parts, CanonicalExpr(
        builtin.to_array_1d, CanonicalExpr(:vect, (c.value for c in scalars)...)
    ))
    (vcat(scalars, others), foldl((a, b) -> CanonicalExpr(builtin.append_array, a, b), parts))
end
_pmx_flat(::Type{<:types.int}, v, dims) = isempty(dims) ? CanonicalExpr(builtin.rep_array, v, 1) : v
_pmx_flat(::Type{<:types.real}, v, dims) = v
_pmx_flat(::Type, v, dims) = CanonicalExpr(builtin.to_array_1d, v)
# The adapter's expression re-reading a capture at `a[o + first]` onward, where
# `o` is the length of the user's own part of `a`.
_pmx_unpack(::Type{<:types.real}, dims, a, o, first) =
    isempty(dims) ? :($a[$o + $first]) : _pmx_segment(a, o, first, only(dims))
_pmx_unpack(::Type{<:types.vector}, dims, a, o, first) =
    :(to_vector($(_pmx_segment(a, o, first, only(dims)))))
_pmx_unpack(::Type{<:types.row_vector}, dims, a, o, first) =
    :(to_row_vector($(_pmx_segment(a, o, first, only(dims)))))
_pmx_unpack(::Type{<:types.matrix}, (m, n), a, o, first) =
    :(to_matrix($(_pmx_segment(a, o, first, m * n)), $m, $n))
_pmx_segment(a, o, first, len) = :($a[($o + $first):($o + $(first + len - 1))])
_pmx_theta_with(theta, ::Nothing) = theta
# Torsten refuses an empty `theta` ("the number of parameters per event is 0"),
# so a short closure with nothing to pack gets a placeholder it never reads.
_pmx_theta_with(::Nothing, ::Nothing) = CanonicalExpr(builtin.rep_array, 0.0, 1)
_pmx_theta_with(::Nothing, packed) = packed
_pmx_theta_with(theta, packed) = stan_ndim(theta) == 2 ?
    CanonicalExpr(builtin.pmx_append_each, theta, packed) :
    CanonicalExpr(builtin.append_array, theta, packed)
# A per-event `x_r`/`x_i` argument carrying `packed` on every row: the call's own
# rows extended, or `packed` repeated once per event (`empty` columns without it).
_pmx_rows_with(x, ::Nothing, ::Nothing, empty) =
    CanonicalExpr(builtin.rep_array, empty, CanonicalExpr(size, x.args[3]), 0)
_pmx_rows_with(x, rows, ::Nothing, _) = rows
_pmx_rows_with(x, ::Nothing, packed, _) =
    CanonicalExpr(builtin.rep_array, packed, CanonicalExpr(size, x.args[3]))
_pmx_rows_with(x, rows, packed, _) = CanonicalExpr(builtin.pmx_append_each, rows, packed)

# ── Generalised `jbroadcasted(f, a1, …, ak)` — trace-level element loop ──
# Applies `f` element-wise over its iterated args (any arity, any position):
# iterated args (anything with a leading dimension — `vector`/`row_vector`,
# `array[] T`, `matrix`) are indexed per element, scalar args pass through, and
# the loop size comes from the first iterated arg. The output CONTAINER is
# INFERRED from `f`'s per-element return type — an `int` element gives
# `array[] int`, a `real` element gives `vector[n]` — so int-array broadcasting
# stays int while the real path (every `*_lpmfs`/`*_lpdfs` caller, whose data /
# location args are native `vector`s) is unchanged. The iterability predicate is
# `stan_ndim >= 1` (NOT `l_ndim`, which is `array[]`-only and misses `vector`s —
# that gap silently broke the vectorised `normal(vector, real)` likelihood). The
# Stan function is generated per call shape (mirrors the @deffun body build + the
# reduce_sum trace-level fundef); `broadcasted_getindex` does the per-arg slice.
# A container of groups (`_holds_groups`, forward.jl) goes through one group at a time.
_jb_iterated(a) = stan_ndim(type(a)) >= 1 || _holds_groups(a)
_jb_elem(a, context) = !_jb_iterated(a) ? a :
    _holds_groups(a) ? _first_group(a, context) :
    _stan_expr(CanonicalExpr(getindex, a, stan_expr(1, 1)), context)
_first_group(a, context) = begin
    scope = _attach_trace_context!(OrderedDict{Symbol,Any}(), context)
    _with_trace_state(() -> forward!(CanonicalExpr(getindex, a, 1); info=scope), scope, :inline_pending, Any[])
end
_jb_semantic_rng(f::StanExpr2{<:types.func}) =
    endswith(string(nameof(type(f).info.value)), "_rng")
_jb_semantic_rng(_) = false
_is_density_callee(f::StanExpr2{<:types.func}) = occursin(_DENSITY_CALLEE, string(nameof(type(f).info.value)))
_is_density_callee(_) = false
_jb_parent(f) = _jb_semantic_rng(f) ? jbroadcasted_rng : jbroadcasted
_loops_over_rng(x::CanonicalExpr{<:Union{typeof(jbroadcasted),typeof(jmap)}}) = _jb_semantic_rng(first(x.args))
# Stan permits RNG calls only from generated quantities or from a user-defined
# function whose own name ends `_rng`. A broadcasted RNG cell therefore uses a
# semantic-suffix receiver for BOTH the call site and its generated definition;
# ordinary deterministic `jbroadcasted` names stay byte-identical.
func_name(::typeof(jbroadcasted), args) = invoke(
    func_name,
    Tuple{Any,Any},
    _jb_parent(first(args)),
    args,
)
# Emission's module-aware naming must retain the same semantic RNG receiver.
_named_func_name(::typeof(jbroadcasted), args, names) = invoke(
    _named_func_name,
    Tuple{Any,Any,Any},
    _jb_parent(first(args)),
    args,
    names,
)
const _DOTTED_LENGTHS = "dotted call: the containers have different lengths. f.(a, b) calls f once with each pair of elements, so a and b must have the same number of them."
_jb_infer(x::CanonicalExpr, context=nothing) = begin
    context = _context_or_new(context)
    f, dargs = x.args[1], x.args[2:end]
    ai = findfirst(_jb_iterated, dargs)
    isnothing(ai) && error("jbroadcasted: needs at least one iterated (vector/array) argument")
    n = _broadcast_count(dargs[ai])
    elem_rt = type(_stan_expr(CanonicalExpr(f, map(a -> _jb_elem(a, context), dargs)...), context))
    stan_ndim(elem_rt) == 0 || error("jbroadcasted: `f` must return a scalar per element (got `$(sigtype(elem_rt))`)")
    # Preserve the exact int-family element center type: `int` stays `array[] int`
    # and `bool` (a comparison result) stays `array[] bool` (a mask), so
    # `cmt .== 1` is boolean-mask-indexable; a `real` element → `vector[n]`.
    container = center_type(elem_rt) <: types.int ? center_type(elem_rt) : types.vector
    (; f, dargs, ai, n, container)
end
tracetype_by_head(::typeof(jbroadcasted), x::CanonicalExpr{typeof(jbroadcasted)}) = _tracetype(x, nothing)
_tracetype_by_head(::typeof(jbroadcasted), x::CanonicalExpr{typeof(jbroadcasted)}, context) = begin
    inf = _jb_infer(x, context)
    StanType(inf.container, (inf.n,))
end
fundef_by_head(::typeof(jbroadcasted), x::CanonicalExpr{typeof(jbroadcasted)}) = _fundef(x, nothing)
_fundef_by_head(::typeof(jbroadcasted), x::CanonicalExpr{typeof(jbroadcasted)}, context) = begin
    inf = _jb_infer(x, context)
    k = length(inf.dargs)
    argnames = [Symbol("x", i) for i in 1:k]
    n_expr = StanExpr(:n, StanType(types.int, ()))
    # `nameof` gives the parseable type-token symbol for the body decl / return:
    # `:int`, `:vector`, or `:bool` (which renders as `int`). All are valid tokens.
    container_sym = nameof(inf.container)
    slices = [
        !_jb_iterated(inf.dargs[j]) ? argnames[j] :
            _holds_groups(inf.dargs[j]) ? :($(argnames[j])[i]) :
            :($broadcasted_getindex($(argnames[j]), i))
        for j in 1:k
    ]
    body_ast = Expr(:block,
        :(rv :: $container_sym[n]),
        Expr(:for, :(i = 1:n), Expr(:block, :(rv[i] = f($(slices...))))),
        :rv,
    )
    args = anon_formals((; f=inf.f, (argnames[i] => inf.dargs[i] for i in 1:k)...), body_ast)
    info = OrderedDict{Symbol,Any}(pairs(args))
    info[:n] = n_expr
    _attach_trace_context!(info, context)
    info[:__mod__] = parentmodule(typeof(jbroadcasted))
    counts = [string(expr(_broadcast_count(args[argnames[j]]))) for j in 1:k if _jb_iterated(inf.dargs[j])]
    n_decl = string("int n = ", first(counts), ";")
    # Julia refuses containers of different lengths, where the loop would stop at the first one's.
    checks = [string("if (", count, " != n) reject(\"", _DOTTED_LENGTHS, "\");") for count in counts[2:end]]
    StanFunction3(
        "", StanType(inf.container, (n_expr,)), _jb_parent(inf.f), args,
        [n_decl, checks..., forward!(canonical(ensure_xreturn(body_ast)); info)],
    )
end

# ── `comprehension_lengths_<key>(x1, …)` — a ragged comprehension's group lengths ──
# Generated per length template (`ComprehensionLengths`, forward.jl): an
# `array[count] int` whose entry `i - lo + 1` is the template's length for
# `i in lo:hi`. The call's type sizes the result by its `count` argument, so a
# caller reads `sum(comprehension_lengths_<key>(…))` in its own arguments.
func_name(L::ComprehensionLengths) =
    string("comprehension_lengths_", string(hash(L.key) % UInt32; base=36))
_collect_name_callables!(acc, ::ComprehensionLengths) = nothing
_template_key(x::Type{<:types.anything}) = _stan_type_name(x)
# The functions registry keys a call by `sig_expr`, which compares the head by
# `===`. The template's traced values carry trace-specific types, so key the head
# by its `key` alone: one definition per template, whichever trace met it first.
sig_expr(x::CanonicalExpr{ComprehensionLengths}) = CanonicalExpr(
    ComprehensionLengths(head(x).key, nothing, 0, nothing, nothing, nothing), sig_expr(x.args)...)
tracetype_by_head(::ComprehensionLengths, x::CanonicalExpr{ComprehensionLengths}) = _tracetype(x, nothing)
_tracetype_by_head(L::ComprehensionLengths, x::CanonicalExpr{ComprehensionLengths}, context) =
    StanType(types.int, (L.count_arg == 0 ? L.count : x.args[L.count_arg],))
fundef_by_head(::ComprehensionLengths, x::CanonicalExpr{ComprehensionLengths}) = _fundef(x, nothing)
_fundef_by_head(L::ComprehensionLengths, x::CanonicalExpr{ComprehensionLengths}, context) = begin
    names = [Symbol(:x, j) for j in eachindex(x.args)]
    args = (; (names[j] => anon_expr(names[j], x.args[j]) for j in eachindex(x.args))...)
    info = OrderedDict{Symbol,Any}(pairs(args))
    _attach_trace_context!(info, context)
    info[:__mod__] = parentmodule(ComprehensionLengths)
    k = _is_literal_one(L.lo) ? :i : :(i - $(L.lo) + 1)
    body_ast = Expr(:block,
        :(rv :: int[$(L.count)]),
        Expr(:for, :(i = $(L.lo):$(L.hi)), Expr(:block, :(rv[$k] = $(L.len)))),
        :rv,
    )
    StanFunction3(
        "// Group lengths of a ragged comprehension.\n", StanType(types.int, (L.count,)), L, args,
        [forward!(canonical(ensure_xreturn(body_ast)); info)],
    )
end

fetch_functions!(x::CanonicalExpr{<:ODEJacobianCall}; info, context=nothing) = begin
    rhs_args = _ode_rhs_call_args(x)
    fetch_functions!(CanonicalExpr(x.args[1], rhs_args...); info, context)
    _ode_has_jacobian(x) &&
        fetch_functions!(CanonicalExpr(_ode_jacobian_arg(x), rhs_args...); info, context)
    nothing
end

# ── Analytic Jacobian UDFs for the ODE solvers: `ode_rk45(f, jacobian(f), …)` ──
# Stan's `dde-solver` line (`nsiccha/math` + `nsiccha/stanc3`) adds an overload
# of every ODE solver taking a second function `jac` right after `f`. `jac`
# takes `f`'s arguments `(t, y, args...)` and returns one N×(N+P) matrix
# `[df/dy | df/dargs]`, where P counts the real scalars of the trailing
# arguments in order (matrices column-major, arrays element by element) and
# integers get no columns. The solvers then compute sensitivities from it
# instead of nesting autodiff through `f`.
#
# A hand-written `jac` (a `@deffun`, or a closure) passes through as Stan's
# call. `jacobian(f)` in that slot instead names the Jacobian of `f` itself:
# StanBlocks derives it symbolically from `f`'s traced body when the program
# is emitted, which needs Symbolics.jl loaded (`StanBlocksSymbolicsExt`).
"""
    ODEJacobian(f, sizes)

The Jacobian UDF that `jacobian(f)` names in the second slot of an ODE solver
call. `f` is the right-hand side: a function value, or a closure `StanExpr`.
`sizes` is `nothing` on the token `jacobian(f)` traces to; the solver call
pins it to `(N, size of each trailing argument...)`, which the generated
function is specific to, so it is part of the emitted name.
"""
struct ODEJacobian <: Function
    f
    sizes
end
ODEJacobian(f) = ODEJacobian(f, nothing)
_function_token(J::ODEJacobian) = StanExpr(J, StanType(types.func{ODEJacobian}; value=J, qual=:data))

_ode_jacobian_rhs(f::StanExpr2{<:types.func}) = getvalue(f)
_ode_jacobian_rhs(f::StanExpr2{<:types.closure}) = f
_ode_jacobian_rhs(f) = error(
    "`jacobian(f)` takes the ODE right-hand side: a `@deffun`, a function or a ",
    "closure. Got `", short_expr(f), "`."
)
expand_inline_or_trace(x::CanonicalExpr{typeof(builtin.jacobian)}; info) = begin
    length(x.args) == 1 || error(
        "`jacobian(f)` takes one argument, the ODE right-hand side `f`; got ",
        length(x.args), "."
    )
    _function_token(ODEJacobian(_ode_jacobian_rhs(only(x.args))))
end

_same_rhs(a::StanExpr2{<:types.func}, b) = getvalue(a) === b
_same_rhs(a::StanExpr2{<:types.closure}, b::StanExpr2{<:types.closure}) =
    type(a).info.value.id == type(b).info.value.id
_same_rhs(a, b) = false
_ode_literal_sizes(what, a) = begin
    sizes = map(_literal_int, stan_size(type(a)))
    any(isnothing, sizes) && error(
        "`jacobian(f)`: ", what, " `", short_expr(a), "` is a `", type(a),
        "`. The derived Jacobian is a matrix with one column per state and per ",
        "real scalar of the trailing arguments, so every size must be a literal ",
        "when the program is emitted."
    )
    Tuple(sizes)
end
# The sizes the generated Jacobian is specific to: the state count, then each
# trailing argument's sizes, in the order Stan passes them.
_ode_jacobian_sizes(x::CanonicalExpr{<:ODEJacobianCall}) = (
    only(_ode_literal_sizes("the initial state", _ode_y0(x))),
    map(a -> _ode_literal_sizes("the trailing argument", a), _ode_variadic(x))...,
)
# The function Stan calls as `jac`: a hand-written one as is, `jacobian(f)` as
# the Jacobian of this call's `f` at this call's sizes.
_ode_jacobian_arg(x::CanonicalExpr{<:ODEJacobianCall}) = begin
    jac = x.args[2]
    J = hasvalue(jac) ? getvalue(jac) : nothing
    if J isa ODEJacobian
        _same_rhs(x.args[1], J.f) || error(
            "`", short_expr(x), "`: `jacobian(g)` in the Jacobian slot must name ",
            "the solver's own right-hand side `f`; it differs here."
        )
        return _function_token(ODEJacobian(J.f, _ode_jacobian_sizes(x)))
    end
    # Stan passes `jac` exactly `f`'s arguments, including the captures of a
    # closure `f` that the call threads after the caller's.
    jac_captures = _closure_captures(jac)
    isempty(jac_captures) || jac_captures == _closure_captures(x.args[1]) || error(
        "`", short_expr(x), "`: a closure Jacobian is called with `f`'s arguments ",
        "only, so it cannot capture values `f` does not capture."
    )
    jac
end

func_name(J::ODEJacobian) = _ode_jacobian_name(join(vcat(func_name(J.f)), "_"), J)
_named_fragment(J::ODEJacobian, names) =
    _ode_jacobian_name(join(vcat(_named_fragment(J.f, names)), "_"), J)
_ode_jacobian_name(base, J::ODEJacobian) = isnothing(J.sizes) ? string(base, "_jacobian") :
    string(base, "_jacobian_", join((join(s, "x") for s in J.sizes if !isempty(s)), "_"))
_named_receiver(J::ODEJacobian, args, names) =
    _ode_jacobian_name(join(vcat(_named_receiver(J.f, args, names)), "_"), J)
_name_family(J::ODEJacobian) = _name_family(J.f)
_collect_name_callables!(acc, J::ODEJacobian) = _collect_name_callables!(acc, J.f)

# The derivation lives in `StanBlocksSymbolicsExt`, which adds the method.
function _symbolic_ode_jacobian end
fundef_by_head(::ODEJacobian, x::CanonicalExpr{ODEJacobian}) = _fundef(x, nothing)
_fundef_by_head(J::ODEJacobian, x::CanonicalExpr{ODEJacobian}, context) = begin
    isnothing(J.sizes) && error("`jacobian(f)` is only meaningful in the Jacobian slot of an ODE solver call.")
    isempty(methods(_symbolic_ode_jacobian)) && error(
        "`jacobian(f)` derives the Jacobian of `", join(vcat(func_name(J.f)), "_"),
        "` with Symbolics.jl: load it (`using Symbolics`) before emitting the program."
    )
    rhs = _fundef(CanonicalExpr(J.f, x.args...), context)
    isnothing(rhs) && error(
        "`jacobian(f)`: `", join(vcat(func_name(J.f)), "_"), "` has no Stan definition ",
        "at these argument types, so there is no body to differentiate."
    )
    _symbolic_ode_jacobian(J, rhs, x, context)
end

# The partial sum as Stan calls it when an argument is a record: every record is passed
# in its components. They no longer show which records they came from, so the function
# carries that (`shape`, an `_arguments_shape`). Otherwise `f(…, (; a, b))` and
# `f(…, (; b, a))` declared it twice with one signature (todo `1n3yi1y`).
struct ReduceSumReconstruct <: Function
    shape::Tuple
end
func_name(::ReduceSumReconstruct) = "reduce_sum_reconstruct"
_call_shape(r::ReduceSumReconstruct, args) = r.shape
# Stan calls it without the function that its definition is collected with, so that call has none.
_can_be_stans(::ReduceSumReconstruct) = false
_reduce_sum_reconstruct(x) = ReduceSumReconstruct(_arguments_shape((x.args[2], x.args[4:end]...)))
function reduce_sum_deconstruct end
_is_tup_arg(arg::StanExpr2{<:types.tup}) = true
_is_tup_arg(_) = false
# The arguments Stan calls the partial sum with: `(x_slice, start, end, args...)`.
_reduce_sum_call_args(x) = (x.args[2], stan_expr(1), stan_expr(1), x.args[4:end]...)
fetch_functions!(x::CanonicalExpr{<:ReduceSumFunction}; info, context=nothing) = begin
    fetch_functions!(CanonicalExpr(x.args[1], _reduce_sum_call_args(x)...); info, context)
    if any(_is_tup_arg, x.args) 
        fetch_functions!(
            CanonicalExpr(_reduce_sum_reconstruct(x), x.args[1], x.args[2], stan_expr(1), stan_expr(1), x.args[4:end]...); info, context
        )
        # Work around https://github.com/stan-dev/math/issues/3041
        fetch_functions!(
            CanonicalExpr(reduce_sum_deconstruct, stan_expr(_reduce_sum_reconstruct(x)), x.args[2], x.args[3], x.args[1], x.args[4:end]...); info, context
        )
    end
end

reduce_sum_args!(x::StanExpr2{<:types.tup}; d) = StanExpr(CanonicalExpr(
    :tuple, [
        reduce_sum_args!(StanExpr(:_, arg_type); d)
        for arg_type in x.type.info.arg_types
    ]...
), type(x))
reduce_sum_args!(x::StanExpr; d) = begin
    name = Symbol("arg", 1+length(d))
    push!(d, name=>anon_expr(name, x))
    d[end][2]
end
reduce_sum_args!(x::Tuple; d) = reduce_sum_args!.(x; d)
# The arguments of the two generated functions, whose own names are `arg1`, `arg2`, ….
_reduce_sum_formals(args, n) = values(_capture_parameters(
    (; (Symbol("arg", i) => a for (i, a) in enumerate(args))...), Expr(:tuple, (Symbol("arg", i) for i in 1:n)...)))
_n_leaves(x::StanExpr2{<:types.tup}) = sum(T -> _n_leaves(StanExpr(:_, T)), type(x).info.arg_types; init=0)
_n_leaves(_) = 1
fundef_by_head(r::ReduceSumReconstruct, x::CanonicalExpr{ReduceSumReconstruct}) = if any(_is_tup_arg, x.args) 
    deconstructed_args = []
    reconstructed_args = reduce_sum_args!(_reduce_sum_formals(x.args, sum(_n_leaves, x.args)); d=deconstructed_args)
    StanFunction3(
        "// Work around https://github.com/stan-dev/math/issues/3041\n", 
        StanType(types.real),
        r,
        (;deconstructed_args...),
        [
            CanonicalExpr(:return, stan_call(reconstructed_args...))
        ]
    )
end

reduce_sum_args2!(x::StanExpr2{<:types.tup}; d) = for (i, arg_type) in enumerate(x.type.info.arg_types)
    reduce_sum_args2!(StanExpr(_tuple_component_access(expr(x), type(x), i), arg_type); d)
end
reduce_sum_args2!(x::StanExpr; d) = push!(d, x)
fundef_by_head(::typeof(reduce_sum_deconstruct), x::CanonicalExpr{typeof(reduce_sum_deconstruct)}) = begin 
    deconstructed_args = []
    original_args = [
        Symbol("arg", i)=>anon_expr(Symbol("arg", i), a)
        for (i, a) in enumerate(_reduce_sum_formals(x.args, length(x.args)))
    ]
    reduce_sum_args2!.(last.(original_args); d=deconstructed_args)
    StanFunction3(
        "// Work around https://github.com/stan-dev/math/issues/3041\n", 
        StanType(types.real),
        reduce_sum_deconstruct,
        (;original_args...),
        [
            CanonicalExpr(:return, stan_call(reduce_sum, deconstructed_args...))
        ]
    )
end
Base.show(io::IO, x::CanonicalExpr{<:ReduceSumFunction}) = if any(_is_tup_arg, x.args)
    # Work around https://github.com/stan-dev/math/issues/3041
    print(io, CanonicalExpr(reduce_sum_deconstruct, stan_expr(_reduce_sum_reconstruct(x)), x.args[2], x.args[3], x.args[1], x.args[4:end]...))
else
    # Phase-2 closure lifting: closures in args (typically the trailing
    # `f, args...` forwarded to the helper) expand to their capture values
    # so Stan's `reduce_sum` receives them as the trailing s1,s2,... args.
    autoprint(io, head(x), "(", Join(
        (_emitted_func_name(io, x.args[1], _reduce_sum_call_args(x)), stan_call_args(x.args[2:end])...), ", "
    ), ")")
end
