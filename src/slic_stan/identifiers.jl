# Stan language keywords, including reserved future syntax and type names.
# https://mc-stan.org/docs/reference-manual/expressions.html#reserved-names
# C++ keywords are legal Stan identifiers and are deliberately absent.
const _STAN_RESERVED_IDENTIFIERS = Set(Symbol.(split("""
    for in while repeat until if then else true false target struct typedef
    export auto extern var static lower upper offset multiplier
    int real complex vector simplex unit_vector sum_to_zero_vector
    sum_to_zero_matrix ordered positive_ordered row_vector matrix
    complex_vector complex_row_vector complex_matrix cholesky_factor_corr
    cholesky_factor_cov corr_matrix cov_matrix column_stochastic_matrix
    row_stochastic_matrix array tuple void
    print reject profile fatal_error jacobian
    functions model data parameters quantities transformed generated
    return break continue
    """)))

# The functions of Stan that StanBlocks has no name of its own for (`_is_builtin_name`): it takes
# Julia's, as `exp`, or doesn't know them. `stanc --dump-stan-math-signatures` lists all of Stan's.
const _STAN_LIBRARY_NAMES = Set(Symbol.(split("""
    abs acos acosh add algebra_solver algebra_solver_newton arg asin asinh atan atanh
    beta_neg_binomial_cdf beta_neg_binomial_lccdf beta_neg_binomial_lcdf
    beta_neg_binomial_lpmf beta_neg_binomial_rng binomial_logit_glm_lpmf block
    categorical_logit_glm_lpmf ceil cholesky_factor_corr_constrain
    cholesky_factor_corr_unconstrain cholesky_factor_cov_constrain
    cholesky_factor_cov_unconstrain choose complex_schur_decompose complex_schur_decompose_t
    complex_schur_decompose_u conj corr_matrix_constrain corr_matrix_jacobian
    corr_matrix_unconstrain cos cosh cov_matrix_constrain cov_matrix_jacobian
    cov_matrix_unconstrain csr_extract csr_extract_u csr_extract_v csr_extract_w
    csr_to_dense_matrix divide e eigendecompose eigendecompose_sym eigenvalues eigenvectors
    elt_divide elt_multiply exp exp2 expm1 falling_factorial fft fft2 floor
    generate_laplace_options get_imag get_real hmm_hidden_state_prob hmm_latent_rng
    hmm_marginal hypergeometric_1F0 hypergeometric_2F1 hypergeometric_3F2 hypergeometric_pFq
    int_step integrate_1d integrate_ode integrate_ode_adams integrate_ode_bdf
    integrate_ode_rk45 inv inv_erfc inv_fft inv_fft2 inv_inc_beta inv_square lambert_wm1
    ldexp lkj_cov_lpdf lmgamma lmultiply log log10 log1m_inv_logit log1p
    log_falling_factorial log_inv_logit_diff log_rising_factorial logical_and logical_eq
    logical_gt logical_gte logical_lt logical_lte logical_negation logical_neq logical_or
    lower_bound_constrain lower_bound_unconstrain lower_upper_bound_constrain
    lower_upper_bound_unconstrain machine_precision map_rect max mdivide_left mdivide_right
    min minus modulus multinomial_logit_lpmf multinomial_logit_rng multiply norm
    offset_multiplier_constrain offset_multiplier_unconstrain one_hot_array
    one_hot_int_array one_hot_row_vector ones_array ones_int_array ones_row_vector
    ones_vector ordered_logistic_glm_lpmf ordered_probit_lpmf ordered_probit_rng pi plus
    polar pow prod proj qr qr_Q qr_R qr_thin qr_thin_Q qr_thin_R rank rising_factorial round
    sin singular_values sinh size sqrt sqrt2 std_normal_log_qf std_normal_qf step
    stochastic_column_constrain stochastic_column_jacobian stochastic_column_unconstrain
    stochastic_row_constrain stochastic_row_jacobian stochastic_row_unconstrain subtract sum
    svd svd_U svd_V tan tanh to_complex trace_dot transpose trunc uniform_simplex
    unit_vector_constrain unit_vector_jacobian unit_vector_unconstrain upper_bound_constrain
    upper_bound_unconstrain wiener_lccdf_unnorm wiener_lcdf_unnorm yule_simon_cdf
    yule_simon_lccdf yule_simon_lcdf yule_simon_lpmf yule_simon_rng zeros_array
    zeros_int_array zeros_row_vector zeros_vector
    """)))

# Escape the escape namespace too: this is injective without a model-wide
# allocation table, so names stay stable when data or other bindings change.
# Logical SLIC names remain in the traced model; only Stan-facing boundaries
# use this spelling. The suffix also makes reserved endings legal.
_stan_identifier(name::Symbol) = begin
    s = string(name)
    if name in _STAN_RESERVED_IDENTIFIERS || startswith(s, "slic_var_") ||
            endswith(s, "__") || endswith(s, "_lupdf") || endswith(s, "_lupmf")
        return Symbol("slic_var_", s, "_v")
    end
    name
end

# Compiler-built tuple projections can use `name.1.2` as their reference.
# Escape its binding once, leaving the positional field access intact.
_stan_reference(name) = name
_stan_reference(name::Symbol) = begin
    parts = split(string(name), '.'; limit=2)
    root = _stan_identifier(Symbol(first(parts)))
    length(parts) == 1 ? root : Symbol(root, ".", last(parts))
end

# A sampling family's functions are its stem plus a suffix: the density `_lpdf` or
# `_lpmf`, the pointwise densities `_lpdfs`/`_lpmfs`, the draw `_rng` and the CDFs.
# `(; stem, suffix, kind)` of such a name, `nothing` for any other.
_companion_parts(name) = begin
    m = match(r"^(.+?)_(?:(lp[dm]f)|(lp[dm]fs)|(rng)|(l?c?cdf))$", string(name))
    m === nothing && return nothing
    i = findfirst(!isnothing, m.captures[2:end])
    (; stem=Symbol(m[1]), suffix=Symbol(m[i + 1]), kind=(:density, :pointwise, :draw, :cdf)[i])
end
_is_density_name(name) = (parts = _companion_parts(name); parts !== nothing && parts.kind === :density)
