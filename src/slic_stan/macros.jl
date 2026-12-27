"""
    @slic [data] body
    @slic name(args...) = body

Define a probabilistic model using Julia syntax. Bind data with the optional
leading argument or call the resulting model with keyword inputs. A named
definition creates a callable submodel whose positional arguments bind by name.

The defining module is captured automatically via `__module__`, so that `@deffun` functions
defined in the same module (e.g. a package extension) are found during symbol resolution.

A leading string literal inside the `begin ... end` block is captured as the model
docstring and rendered as a `// ...` comment header in the generated Stan code.
A Julia docstring before a named definition, `"doc" @slic f(args...) = body`,
documents that method of `f` instead.
"""
macro slic(model)
    # `@slic f(args...) = body` — a NAMED sub-model function (see `_slic_fn`);
    # everything else is an anonymous `SlicModel` value.
    if Meta.isexpr(model, :(=)) && Meta.isexpr(model.args[1], :call)
        return _slic_fn(_inherit_source_file(model, __source__), __module__)
    end
    expanded = _inherit_source_file(
        lower_string_interp(slic_macroexpand(__module__, model)), __source__)
    doc, stripped = extract_leading_docstring(expanded)
    SlicModel(stripped, Dict{Symbol,Any}(:docstring => doc), __module__)
end
macro slic(data, model)
    mod = @__MODULE__
    expanded = _inherit_source_file(
        lower_string_interp(slic_macroexpand(__module__, model)), __source__)
    doc, stripped = extract_leading_docstring(expanded)
    qmodel = Meta.quot(stripped)
    if isempty(doc)
        esc(:($mod.SlicModel($qmodel, $data, $(__module__))))
    else
        esc(:($mod.SlicModel($qmodel, merge((;docstring=$doc), $data), $(__module__))))
    end
end

# `@slic f(args...) = body` — a NAMED sub-model function (the `@deffun`-analogue for
# models). Each binding owns a distinct callable type and adds a
# call method `(::typeof(f))(args...; kwargs...) = SlicModel(body, data, mod)` that
# binds the POSITIONAL args by name into the sub-model's data. Multiple `@slic f(...)=...`
# definitions add methods → native multiple-dispatch; other inputs still flow in by
# kwarg/scope. Contrast `@slic begin ... end`, which builds an anonymous `SlicModel`
# value. Typed args (`a::vector[n]`) drive native multiple-dispatch: the call-method
# arg gets `a::StanExpr2{<:types.vector, 1}`, so a sibling `@slic f(a::real) = …`
# defines a DISTINCT method. Untyped args match anything (positional-only).
#
# Translate one `@slic f(...)` arg spec → a method-signature fragment, using the
# same `T[dims...]` dispatch key as `@deffun`/`@defsig` (`xsig_valtype`).
_slic_argsig(a::Symbol, fname) = a
_slic_argsig(a::Expr, fname) = begin
    (Meta.isexpr(a, :(::)) && a.args[1] isa Symbol) || error(
        "@slic ", fname, "(...): unsupported argument form `", a, "` — use `name` or `name::type`."
    )
    name, tann = a.args
    _check_type_brackets(tann, name)
    ref = Meta.isexpr(tann, :ref) ? tann : Expr(:ref, tann)   # `real` → `real[]`
    ct = ref.args[1]
    (ct isa Symbol && isdefined(types, ct)) || error(
        "@slic ", fname, "(...): unknown SLIC type `", ct, "` in argument `", a, "`."
    )
    # The shared formal dispatch key: a `matrix[m,n]` argument also admits a
    # constrained square matrix (`xformal_type`), whose value flows into the
    # sub-model verbatim, constraint metadata included. A plain `matrix` value
    # is NOT admitted where a constrained family is declared.
    Expr(:(::), name, xsig_valtype(ref))
end
_slic_fn(model, mod) = begin
    call, body = model.args
    fname = call.args[1]
    fname isa Symbol || error(
        "@slic f(...) = ...: the function name must be a bare Symbol, got `", fname, "`."
    )
    argspecs = call.args[2:end]
    any(a -> Meta.isexpr(a, :parameters), argspecs) && error(
        "@slic ", fname, "(...) = ...: keyword parameters in the signature are not supported — ",
        "declare only the POSITIONAL argument names; other inputs flow in by kwarg or scope."
    )
    argnames = map(argspecs) do a
        a isa Symbol && return a
        (Meta.isexpr(a, :(::)) && a.args[1] isa Symbol) && return a.args[1]
        error("@slic ", fname, "(...): unsupported argument form `", a, "` — use `name` or `name::type`.")
    end
    expanded = lower_string_interp(slic_macroexpand(mod, body; arguments=argspecs))
    doc, stripped = extract_leading_docstring(expanded)
    qbody = Meta.quot(stripped)
    data_pairs = [:($(QuoteNode(nm)) => $nm) for nm in argnames]
    # A spelling is not a function identity: two modules (including fresh
    # workspaces with the same module name) must never share a call method.
    # Reuse the existing binding for subsequent overloads in this namespace.
    ftype = Expr(:curly, SubmodelFn, QuoteNode(fname), QuoteNode(gensym(fname)))
    sigargs = [_slic_argsig(a, fname) for a in argspecs]
    methsig = Expr(:call, Expr(:(::), :(typeof($fname))), Expr(:parameters, :(kwargs...)), sigargs...)
    methbody = :($SlicModel($qbody, merge(Dict{Symbol,Any}(:docstring => $doc, $(data_pairs...)), kwargs), $mod))
    definition = _slic_definition_expr(mod, Expr(:block,
        quote
            if !isdefined($mod, $(QuoteNode(fname)))
                global $fname = $ftype($mod)
            elseif !($fname isa $SubmodelFn{$(QuoteNode(fname))})
                throw(ArgumentError("@slic cannot replace an existing non-submodel binding"))
            elseif $fname.owner !== $mod
                throw(ArgumentError("@slic overloads must be defined in the submodel's owning module"))
            end
        end,
        Expr(:(=), methsig, methbody),
    ))
    # The positional types of the call method, the key a docstring is filed under.
    docsig = Expr(:curly, Tuple, [Meta.isexpr(a, :(::)) ? a.args[2] : Any for a in sigargs]...)
    esc(Expr(:block,
        definition,
        Expr(:macrocall, GlobalRef(Core, Symbol("@__doc__")), nothing, _SLIC_DOC_SLOT_REF),
        :($_slic_doc_method!($mod, $(QuoteNode(fname)), $docsig)),
    ))
end

# `"doc" @slic f(args...) = body` documents that METHOD of `f`, as a docstring
# documents a function method. Julia's `@doc` cannot attach to the
# `slic_eval(...)` call a definition evaluates through, so the expansion also
# carries an `@__doc__` marker on this placeholder binding: when the definition
# is documented, Julia files the docstring there, and `_slic_doc_method!` moves
# it onto `f` under the method's signature. Undocumented, the marker only reads
# the constant. A leading string INSIDE the body stays the model's `// ...`
# Stan comment (`extract_leading_docstring`).
const _SLIC_DOC_SLOT = nothing
const _SLIC_DOC_SLOT_REF = Expr(:., @__MODULE__, QuoteNode(:_SLIC_DOC_SLOT))
_slic_doc_method!(mod::Module, name::Symbol, sig) = begin
    docs = Base.Docs.meta(mod; autoinit=false)
    docs === nothing && return nothing
    slot = pop!(docs, Base.Docs.Binding(@__MODULE__, :_SLIC_DOC_SLOT), nothing)
    slot === nothing && return nothing
    Base.Docs.doc!(mod, Base.Docs.Binding(mod, name), slot.docs[Union{}], sig)
    nothing
end

"""
    @defsig signature

Register type-inference signatures for existing Stan functions. Prefer
`@deffun` when defining a function body. This lower-level registration is
primarily for extending the set of functions the tracer recognizes.
"""
macro defsig(x)
    _slic_definition_expr(__module__, defsig(x; source=__source__))
end

"""
    @deffun function_definition

Define a Stan-compatible function with type inference and Stan code generation.

Parses a Julia-style function definition (with type-annotated arguments and return type),
generates the corresponding Stan function, and registers type-inference signatures so the
transpiler can propagate types through calls to this function. Definitions are Stan-only by
default. Add `@juliacompat` to an eligible bodyful bare-symbol definition to install one
callable Julia method from the original user-facing definition as well. Signature-only/type-
token glue, qualified or pre-existing function extensions, and definitions whose own name is
in the probability/RNG/ODE/`reduce_sum` family (`*_lpdf`, `*_lpmf`, `*_lcdf`, `*_lccdf`,
`*_cdf`, `*_rng`, the elementwise `*_lpdfs`/`*_lpmfs`/… companions, and `ode_*`) remain
Stan-only even when annotated.

The opt-in Julia target is a bounded deterministic compatibility layer: supported
signatures, symbolic dimension checks, typed locals, control flow/mutation, nested
deterministic calls, higher-order arguments, and varargs. In a `@juliacompat` definition,
a direct probability/RNG/ODE/`reduce_sum` primitive call errors at expansion time. Remove
the annotation when the definition is intentionally Stan-only. A probability-family
definition is outside the layer by construction and gets no Julia method.

Write probability calls with commas, e.g. `normal_lpdf(y, mu, s)`. StanBlocks
inserts the `|` in the generated Stan call `normal_lpdf(y | mu, s)`.

For functions ending in `_lpdf`/`_lpmf`/`_lcdf`/`_lccdf`, the return type is automatically
set to `real` and companion `_lpdfs`/`_rng` stubs are generated for use in `generated_quantities`.

UDF bodies must not contain `~` sampling statements or `target +=` increments
— UDFs cannot introduce parameters or directly manipulate the log density.
The macro errors at expansion time if either is found.

Standard Julia macros inside the body are expanded against the calling module
before tracing, so `@views`, `@.`, `@inbounds`, and user-defined macros work
transparently.

# Inlining

Annotating with `@inline` (or giving the function a Julia-convention trailing `!`
in its name) expands each call at its call site.

Inline UDFs do not appear in Stan's `functions {}` block. Multi-statement
bodies, vararg parameters, and higher-order function arguments are all
supported. Locals are renamed per call site, and pre-statements hoist into
the enclosing block.

`@inline` cannot be combined with `@lhs` / `@lpxf`.

"""
macro deffun(x)
    expanded = _inherit_source_file(
        lower_string_interp(slic_macroexpand(__module__, x; definitions=true)), __source__)
    _slic_definition_expr(__module__, deffun(expanded; source=__source__, def_mod=__module__))
end

"""
    @juliacompat definition

Opt an eligible bodyful `@deffun` definition into the bounded deterministic
Julia compatibility target while retaining the same SLIC/Stan lowering.

It may wrap one definition or a `begin ... end` group inside `@deffun`.
Signature-only/type-token glue, qualified or pre-existing function extensions,
and probability/RNG/ODE/`reduce_sum`-family definitions remain Stan-only.
Within a `@juliacompat begin ... end` group, a nested `@stanonly` definition
explicitly opts that member back out.

A container whose sizes the Julia method can know when it compiles is a
StaticArrays `SVector`/`SMatrix` of at most 100 elements: a vector literal of
numbers, and a `rep_vector`, `rep_matrix`, `rep_array`, `to_matrix` or sized
local whose sizes are integer literals, dimensions of static-size arguments,
`rows`/`cols`/`num_elements` of a static value, `+`, `-` or `*` of those, a
local assigned once from one, or what an `int` helper returns from one.
Indexed writes rebuild such a local. A size known only at run time keeps a
dense `Array`.
"""
macro juliacompat(x)
    error("@juliacompat may only appear inside an @deffun block")
end

"""
    @stanonly definition

Explicitly mark a `@deffun` definition as Stan-only. This is the default, so
the annotation is normally optional; it remains useful as documentation and
to opt one member out of a surrounding `@juliacompat begin ... end` group.

It may wrap one definition or a `begin ... end` group inside `@deffun`.
"""
macro stanonly(x)
    error("@stanonly may only appear inside an @deffun block")
end

"""
    @lpxf foo_lpdf
    @lpxf begin foo_lpdf; bar_lpmf end

Register the three SLIC dispatch hooks (`lpxf_expr`, `rng_expr`, `likelihood_expr`)
for one or more user-defined log-probability functions.

The argument(s) must be bare symbols ending in `_lpdf`, `_lpmf`, `_lcdf`, or `_lccdf`.
For each name, it associates the base family with the density, random-number
generator and pointwise log-density companions.

The companion `foo_rng` and `foo_lpdfs` (resp. `_lpmfs`/`_lcdfs`/`_lccdfs`) names
must already exist when the registrations execute. This macro does not parse
function bodies and does not wrap `@deffun`.
"""
macro lpxf(x)
    _slic_definition_expr(__module__, lpxf_register(x; source=__source__))
end

"""
    @lhs foo_lpdf(y::T, args...) = body

Inside a `@deffun` block, opt this method into base-level LHS inference. Without
`@lhs`, only the `_lpdf`-keyed tracetype is registered (so the method dispatches
when called explicitly), but `lhs ~ foo(args...)` cannot trace because the base
`foo` has no tracetype keyed on its argument signature. `@lhs` registers
`tracetype_by_head(::typeof(foo), ::CanonicalExpr{<:typeof(foo), <:Tuple{lhs_type[2:end]...}})` so the
sampling form works.

Compose with `@lpxf` (any order — `@lhs @lpxf …` or `@lpxf @lhs …`) to also
register the dispatch hooks for `foo`/`foo_rng`/`foo_lpdfs`.

Standalone `@lhs` (outside `@deffun`) is not supported and errors immediately.
"""
macro lhs(x)
    error("@lhs may only appear inside a @deffun block")
end

"""
    @stan_assert cond
    @stan_assert cond message

Stan-compatible runtime assertion. Expands to `if !cond; reject(msg); end`,
where Stan's `reject` aborts the current MCMC proposal with the message.
Without an explicit message, a default `"assertion failed: <cond>"` is used.

Use inside `@deffun` bodies (control flow is not allowed in `@slic` model
bodies — wrap the check in a helper if needed at the model level).

"""
macro stan_assert(cond, msg=nothing)
    msg_expr = msg === nothing ? string("assertion failed: ", cond) : msg
    esc(:(if !($cond); reject($msg_expr); end))
end

"""
    @plate for i in 1:N
        x[i] ~ dist(…)          # a model-scope array, one element per cell
        t ~ dist(…)             # a per-cell local (hoisted, hygienic name)
        y[i] ~ dist(x[i], t)    # an observation on data `y`
    end

The annotated independent-cell loop of a `@slic` model body: sugar for the
`plate(...) do … end` primitive (the tracer inlines both; neither is a HOF).
Arrays indexed by the loop variable are model-scope arrays visible after the
loop; bare fresh names are per-iteration locals; writes to names bound outside
the loop are rejected — SB models never mutate. Cells are independent: a read
at any other index than the loop variable's is an error (use `@scan`).
`for i in 1:N, j in 1:M` gives an N-D outer shape; `for di in doses` iterates
the values of a container (a `RaggedVector` group per cell).

Only meaningful inside a `@slic` model body, where it is a reserved form.
"""
macro plate(x)
    error("`@plate` may only appear inside a `@slic` model body, as `@plate for i in 1:N … end`.")
end

"""
    @scan begin
        x[1] ~ dist0(…)                     # setup: the initial state(s)
        for i in 2:T
            x[i] ~ dist(x[i-1], …)          # the recurrence: lag reads `x[i-k]`
        end
    end

The annotated sequential loop of a `@slic` model body (a sampled-states
recurrence; decision `17cilkc`): one block whose trailing `for` is the
recurrence and whose preceding statements are the setup. Arrays indexed by the
loop variable are model-scope arrays; inside the loop they may be read at the
current index or at a fixed lag `x[i - k]` (`k ≥ 1`), never ahead. Every
element is assigned exactly once across setup + loop (the setup fills `x[1:m]`
and the loop starts at `m+1`). A setup fills elements at literal indices
(`x[1] ~ …`), over a slice (`x[1:p] ~ multi_normal(…)`), or with a
`@plate for i in 1:p … x[i] ~ … end` block; bounds are literals or data ints.
Per-iteration locals and observations behave as in `@plate`. Lowers to a plain Stan `for` loop; a prior-only or cross-validated
model re-draws the whole block in `generated quantities` in step order.

Only meaningful inside a `@slic` model body, where it is a reserved form.
"""
macro scan(x)
    error("`@scan` may only appear inside a `@slic` model body, as `@scan begin <setup>; for i in lo:hi … end end`.")
end
