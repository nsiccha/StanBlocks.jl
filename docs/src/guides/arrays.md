# Arrays and loops

Represent vectors, matrices, unequal-length groups and sequential latent states
without writing an unsupported model-level loop.

Continuous elementwise families also accept matrix-shaped parameters and
observations. From v0.2.37, `z ~ normal(M, 1.0)` infers `M`'s matrix shape;
the typed form is `z::matrix[R, C] ~ normal(M, 1.0)`. Every argument must be
a scalar or a matrix of that shape.

## Vectors and matrices

A numeric Julia vector binds as a Stan vector when the family expects real
values; an integer count response retains its integer carrier. Matrix products
use `*`, while `.*`, `./` and `.+` request elementwise arithmetic. From
v0.2.101, `.*`, `./`, `.^`, `.+`, `.-` and dotted calls broadcast a vector, a
row vector and a matrix against one another as Julia does: `v .* transpose(w)`
is the outer product, `X ./ rv` divides every row of `X` by `rv`, and
`fmax.(X, v)` compares every column with `v`. The operators treat a
one-dimensional array as a column too. `vec(M)` flattens a matrix
column-major.

```@example arrays
using StanBlocks
matrix_model = @slic (; X=[1.0 0.2; 1.0 0.5; 1.0 0.9], y=[0.1, 0.4, 0.8]) begin
    beta::vector[2] ~ normal(0, 1)
    mu = X * beta
    y ~ normal(mu, 1)
end
show(stdout, MIME"text/plain"(), [(name=o.name, type=o.type, shape=o.dims) for o in stan_descriptor(matrix_model).outputs]); println()
```

An annotation states the carrier and its shape. It is not a declaration that
can subsequently be filled by arbitrary indexed assignments in the model body.
Use a whole-object expression, a function, or one of the annotated loops below.

## Independent cells

`@plate` declares independent cells conditional on their shared inputs. An
indexed sampling statement introduces one latent value per cell. The collected
array can be used by an observation outside the loop.

```@example arrays
independent = @slic (; y=[0.2, -0.1, 0.4]) begin
    @plate for i in eachindex(y)
        theta[i] ~ normal(0, 1)
    end
    y ~ normal(theta, 1)
end
println(stan_code(independent))
```

Within a cell, an indexed left-hand side is an output available after the
loop. A fresh unindexed probability statement introduces a cell-local
parameter. A fresh unindexed assignment is scratch work, not an output array.
One computed from data alone, an integer index array such as
`sort_indices_asc(x)` included, is filled once in `transformed data` and read
back per cell.
Do not read another cell's output from an independent plate.

Cells can also contain vectors or matrices. Fixed matrix dimensions retain
their matrix carrier inside each cell; varying dimensions use flat storage
with layout metadata. Read the descriptor's `dims` and `segments` when
reconstructing values instead of inferring shapes from generated variable
names. The do-block spelling `plate(...) do ... end` broadcasts a reusable
submodel; [partial pooling](../examples/pooling.md) shows that form.

A submodel that returns a tuple, such as `return (; curve = gain * x, scale)`,
can be bound in a cell and read by field (`cell.curve`). A tuple whose
components have the same size in every cell is collected as an array of
tuples. From v0.2.57 one whose component length differs by cell is a local of
the loop instead, recomputed where it is read and never an output: bind a
field as its own cell value (`curve = cell.curve`) to keep it after the loop.

For several independent axes, use one annotated loop such as
`@plate for j in 1:J, s in 1:S` and index outputs as `x[j, s]`.
From v0.2.62 a `plate(...) do` may also be collected in the cell of a one-axis
plate or annotated loop, directly or inside a called submodel, one level deep:
its cells are stored over one flattened inner index, and a cell that returns
a ragged nested result collects a two-level value, read as `x[e][s]`. From
v0.2.65 a cell's own binding of such a value collects one too, under its own
name: a field of a submodel that returns several of its nested plate's values
(`picked = cell.picked` beside `cell.fitted`). From
v0.2.63 the descriptor reports both levels of such a value's flat storage:
`segments` ends each inner vector and `groups` each outer group, counted in
inner vectors, as a nested-vector input's `groups` does. Likewise, observe shared
data outside a loop or index it by cell, rather than repeating the entire
observation in every cell.

## Unequal-length groups

Nested vectors preserve group boundaries. From v0.2.61 vectors nested three
deep (readings per subject per endpoint) are one two-level ragged value: `x[e]`
is group `e` as a ragged value and `x[e][s]` one vector. For a ragged observation, the
pointwise log likelihood is one aggregate value per group, while predictive
values use flat storage plus group-end metadata.

```@example arrays
ragged = @slic (; y=[[0.2, -0.1], [0.4]]) begin
    mu ~ normal(0, 1)
    y ~ normal(mu, 1)
end
show(stdout, MIME"text/plain"(), [(name=o.name, role=o.generative, groups=o.segments) for o in stan_descriptor(ragged).outputs]); println()
```

Choose integer nested vectors for count families and real nested vectors for
continuous families. A group-level likelihood cannot in general be split into
independent element contributions: a multivariate family may couple the
entries of the group.

A dotted call calls its function once with each group, as Julia does with a vector
of vectors (from v0.2.155). `sum.(y)` is one sum for each group, a vector, where
`sum(y)` adds the groups to each other and needs them to have one length. A
function that returns a vector gives a ragged value: `softmax.(y)`. Beside the
groups, a vector gives one entry to each call and a number goes to all of them.
`EachCol(X)` and `EachRow(X)` have the columns and rows of a matrix as groups.
Vectors of different lengths stop the model, as Julia's `DimensionMismatch` does. So
does a vector with one entry beside a longer one, which Julia would repeat.
The entries of a tuple are groups as well (from v0.2.157): `sum.((v, w))` is
`(sum(v), sum(w))`.

```@example arrays
totals = @slic (; t=[[1.0, 3.0, 4.0], [2.0]], w=[0.5, 1.5], y=[0.1, 0.2]) begin
    a ~ std_normal()
    y ~ normal(a * sum.(t) .+ ((g, x) -> x * maximum(g)).(t, w), 1.0)
end
println(stan_code(totals))
```

A family's own functions take a whole ragged value too, for example inside a
`@deffun` (from v0.2.55). `foo_lpdf(y, args...)` adds the density of every
group, `foo_lpdfs(y, args...)` returns one aggregate density per group, and
`foo_rng(mus, args...)` draws each group of the ragged argument `mus` from the
family's sized `foo_rng(vector[n], ...)`, returning a ragged value with the same
groups. Ragged arguments are taken group by group; scalars and dense values are
shared by every group. A family that defines its own method for a whole ragged
value keeps it.

```@example arrays
const RaggedVector = StanBlocks.RaggedVector
@deffun group_density(y::RaggedVector, mus::RaggedVector, s::real)::real =
    normal_lpdf(y, mus, s)
grouped = @slic (; y=[[0.2, -0.1], [0.4]], mus=[[0.0, 0.1], [0.3]]) begin
    s ~ exponential(1)
    lp = group_density(y, mus, s)
end
println(stan_code(grouped))
```

## Sequential states

`@scan` gives a recurrence an explicit initial state. Its trailing loop may
read earlier elements at fixed lags. The observation below reads the collected
state outside the recurrence.

```@example arrays
series = @slic (; y=[0.2, -0.1, 0.4], T=3) begin
    phi ~ normal(0, 0.5)
    @scan begin
        state[1] ~ normal(0, 1)
        for t in 2:T
            state[t] ~ normal(phi * state[t-1], 1)
        end
    end
    y ~ normal(state, 1)
end
check = stanc_check(stan_code(series))
@assert check.ok check.output
show(stdout, MIME"text/plain"(), [(name=o.name, shape=o.dims) for o in stan_descriptor(series).outputs if o.kind == :parameter]); println()
```

The initial statements and loop must fill every carried element exactly once;
forward reads are not allowed. The initial statements fill elements at literal
indices, over a slice, or with a `@plate for` block, whose bounds are literals
or data ints:

```@example arrays
ar2 = @slic (; y=[0.2, -0.1, 0.4, 0.3], T=4, mu0=[0.0, 0.0], Sigma0=[1.0 0.0; 0.0 1.0]) begin
    phi1 ~ normal(0, 0.5); phi2 ~ normal(0, 0.5)
    @scan begin
        state[1:2] ~ multi_normal(mu0, Sigma0)
        for t in 3:T
            state[t] ~ normal(phi1 * state[t-1] + phi2 * state[t-2], 1)
        end
    end
    y ~ normal(state, 1)
end
seeded = @slic (; y=[0.2, -0.1, 0.4, 0.3], T=4, p=2) begin
    phi ~ normal(0, 0.5)
    @scan begin
        @plate for i in 1:p
            state[i] ~ normal(0, 1)
        end
        for t in (p+1):T
            state[t] ~ normal(phi * state[t-1], 1)
        end
    end
    y ~ normal(state, 1)
end
for m in (ar2, seeded)
    code = stan_code(m)
    compiled = stanc_check(code)
    @assert compiled.ok compiled.output
    foreach(println, filter(l -> occursin(r"state\[1:2\] ~|for ?\(i in 1:p\)", l), split(code, "\n")))
end
```

A slice's draw whose length is the slice's supplies one element per entry; any
other draw is repeated over the slice, one draw per element. Each statement
keeps its own support, so `state[1:p] ~ exponential(1)` bounds only those
elements. When the carried variable is itself observed,
its predictive twin simulates a complete new trajectory, using earlier
simulated values at the lagged positions. To continue the series from its
observed history instead, end the data with `missing` entries. Each missing
entry after the last observed one is drawn from its own step, given the values
before it, and the completed series is an output under the data's own name,
holding the observed values where they are given. A `missing` entry before the
last observed one is imputed as a parameter.

A `@scan` may also sit in the cell of a `@plate for`, at model scope or inside
a called submodel. Each cell's trajectory is a column of the collected storage,
or one segment of flat storage when the scan runs to a per-cell length such as
`T[j]`. When the initial statements and the loop give the carried values
different support, each coordinate keeps its own. Inside a submodel, the
per-cell length and the differing support work from v0.2.90.

A step may itself be a vector: nested-vector data observed as `y[t]`, or, in a
plate cell, three-level data observed as `ys[i][t]`, one vector per step of
each cell (several measures at each time). The predictive twin is laid out like
the data, and the pointwise log likelihood holds one density per step, the
family's density of that step's vector, so a joint family such as
`multi_normal_cholesky` keeps its meaning.

The same holds when the stepped variable is not observed (from v0.2.93): a
latent state whose steps are vectors, or a response left out of the data to
draw from the prior predictive. Each step is drawn or sampled whole, sized like
the arguments of its law. At model scope it is an array of vectors, one per
step; in a plate cell the cells lead. When the vector's length depends on the
cell (`y[i][1] ~ normal(mu .+ shift[i], 1)` with `shift` nested-vector data),
the trajectories are laid out as three-level data is, and the descriptor
reports one segment per step and one group per cell. A response spelled through
the plate index, `y[i][t]`, is the cell's own series `y[t]`.

The [partial-pooling example](../examples/pooling.md) uses independent cells;
[epidemic dynamics](../examples/epidemic.md) uses a deterministic ODE function
when a numerical solver, rather than a latent recurrence, defines the states.
