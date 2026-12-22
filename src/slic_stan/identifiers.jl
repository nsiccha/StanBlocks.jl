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
