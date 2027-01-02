# Changelog

All notable changes to StanBlocks.jl are documented here. This project follows
[semantic versioning](https://semver.org/) (pre-1.0: the minor version is the
breaking digit).

## v0.2.182

- **Recheck fits with a vector draw in the inner of two `@plate for` or `@scan` loops, as in `z ~ normal(x[j] * m, 1.0)`
  or `r[j] ~ normal(x[j] * m, 1.0)`.** The vectors are the columns of a matrix, and the model wrote and read
  rows. If the vector is as long as the inner loop has rounds, the model ran: its draws had the two axes swapped, and
  reading the array in another way after the loop, as in `r[:, 1]` or `r[2, 3]`, gave another element, so the
  density was wrong too. With any other length the density was `NaN`. Now `r[j]` is the column `r[:, j]`. A vector
  that is computed there, as in `r[j] = a * x[j] * m`, didn't compile and does now. A single loop,
  `r[:, j]` throughout, and `u ~ sub(…)` with a vector were right before.
- **`lower=`, `upper=`, `offset=` and `multiplier=` of a draw in a nested loop can depend on the inner loop,** as in
  `lower=L[j]` and `lower=M[i, j]`, also in a submodel that the loop calls, for a vector draw, for a value that one of
  the loops computes from data, and where the number of inner rounds differs. The bounds are one array with the shape
  of the draws, filled over both loops. Since v0.2.179 that stopped with a message. Still refused are bounds that
  depend on a parameter, `vcat(…)` with different bounds, and such a bound in a `plate(…) do` inside another loop.
- A bound in a `@scan` that starts after round 1, as in `lower=L[t]` with `for t in 2:n`, stopped at evaluation
  with "must match in size". A bound that reads a value of the round, as in `low = 2.0 * L[t]` and `lower=low + x[t]`,
  didn't compile. Both work now.

## v0.2.181

- **Recheck fits and Julia methods in which a function hands a row `A[i]` of a matrix on to another
  function, or to a closure, that writes into it.** With `put(v, z) = begin v[1] = z; sum(v) end` and
  `f(v) = begin s = put(v, 7.0); s + v[1] end`, the call `f(A[1])` left `A` as it was. What `f` read
  from `v[1]` afterwards was the old value in Stan code and 7 in Julia. Now the write reaches the
  matrix in both, and `f` reads 7, as it already did if `f` writes `v[1] = 7.0` itself. That also goes
  for a row in a tuple or record that the call writes out, as in `f((; a = A[1], b = 2.0))`, for one of
  several arguments `vs...`, and for a default that the call leaves out. So `fill!(A[i])` with
  `fill!(row, z = 1.0)` fills the matrix in Stan code too. To keep the matrix as it is, pass a row of
  its own, as in `f(1.0 * A[1])`.
- A function that gets a row `A[i]` and doesn't write into it has the row from before the call, also if
  it writes into `A` in another way, as `f(v, A) = begin A[1, 1] = 9.0; v[1] end` in `f(A[1], A)`. Where
  that depends on a closure or on a function that the call is given, Stan and Julia code could read
  different numbers. Such a call stops with a message now, unless something does write into the row.
  Pass `1.0 * A[1]` for the row from before the call.
- After a spread argument, as in `f(vs..., A[1], A)` or `f(vs..., same(A[1]), A)`, a function that writes into any
  of its arguments gets the row itself, in Julia and in Stan code.
- **Recheck fits with a comprehension over an array of matrices, as in `[f(M) for M in T]`, in which `f`
  writes into `M` or the element writes into `T`.** In Julia, `M` is a copy from the start of its round. Stan
  code wrote into `T`, or read what the round had already changed. Now a write into `M` stops with a message,
  and `M` keeps its values where the element writes into `T`.
- In Julia, a function that writes into a part of an array that another function gave back, as in
  `put(part(T), 7.0)` with `part(T) = T[1]`, wrote into a copy without a message if the part was a matrix.
  Now it stops, as it already did for the row of a matrix.
- In a function without `@juliacompat` the same rules hold, and so does the one of 0.2.178 for a second
  name of a list. **Recheck fits with `c = b` for a list `b` of vectors in a function without
  `@juliacompat`, if it hands `b` or one of its vectors to an `@inline` function that writes there.** `c`
  has the old values now, as with `@juliacompat`.
- **Use a comparison that a `plate(…) do` inside another plate stores as a condition,** also if a submodel
  returns it, as in `v ~ sub(…); v[j] ? a : b`. Stan refused that with "Condition in ternary expression must
  be type int". Since 0.2.180 this works for a plate that is not nested.
- **Recheck fits with one of the five kinds of model that v0.2.179 lists as still open.** Four stop with a
  message now, and then a value needs another name:
  - a submodel that calls `u ~ sub(…)`, where a loop in `sub` stores `z`, and then draws its own `u_z`, or a
    second declaration `z::…` of a value that the model has;
  - `u_z = …` after `u ~ sub(…)` in a plate cell of a submodel;
  - `u_k ~ …` in a model where `sub` has data `k` of its own, or computes `k` from data. That now also goes for a
    draw in a loop, and for a `k` that `sub` computes in a loop;
  - two calls `r ~ a()` and `r ~ b()` in a submodel that each give back a closure or a `RaggedVector`.

  The fifth works now: after the declaration `y::vector[2]` of data `y`, the draw `y[1:2] ~ …` observes `y`. A
  declaration that the data doesn't fit stops with a message.
- **Recheck fits with a submodel that declares `y::vector[2]` in a statement of its own, if its caller gives it
  `y` or it has data `y`.** The declaration made a new parameter of it, so the value was never read. Now the
  submodel keeps what it was given. That also goes for `tau::vector[2]; tau[1] ~ …; tau[2] ~ …` with a `tau` that
  the caller fixes, and for a default with a type, `sigma::real = 1.0`. A second declaration of a value that the submodel has stops with a message.
- **Recheck fits and Julia results with `a = rep_array(M, 3)` for a matrix `M`.** In Julia, `a` is one array with
  three dimensions now, as a declared `a::matrix[3, k, k]` and Stan's own are. It was a list of three matrices. So
  `length(a)` is the number of all entries in both, and `M` of `f(M) for M in a` is a copy. Code that calls such
  a function from Julia gets that array back. Copies of a vector or a row are a list as before. A function that
  reads a row `T[1, 2]` of such an array has to declare it, as in `f(T::matrix[m, n, k], x) = T[1, 2] * x`. Without
  the type, Julia has a vector there, as it already had for a declared array. Then this product stops, but
  `sum(T[1, 2] .* x')` differs from Stan without a message.
- **Recheck fits with a comprehension that puts a new vector into the list it goes through,** as in
  `[store(a, 2.0 * x) + v[1] for v in a]` with `store(a, v) = begin a[1] = v; 0.0 end`. Stan code read the new
  vector for `v`, and Julia the one from the start of the round. Now both read that one. If the element also
  writes into `v`, the call stops with a message.

## v0.2.180

- **Use a comparison that a plate stores as a condition.** A plate cell can now bind
  `large = xi > 0` and read `large ? a : b`, or use `large` in `if`, `&&`, `||`, as an index
  (`x[large + 1]`) or as an integer argument of a function. The same goes for a comparison
  that StanBlocks computes before a `@scan` in the cell because no step changes it, for one
  that a `@scan` carries, and for the cells of an earlier plate as conditions in a later one.
  Stan refused such programs with "Condition in ternary expression must be type int. Instead
  found type real", and still does for a comparison that a `plate(...) do` inside another plate stores.
- The cells of such a plate are still stored as reals, so `X * large` works as before. Where
  the same plate reads one, the Stan code now has `(large[i] != 0)` in place of `large[i]`.
  Values and densities are the same. If you store fits by the program text, fits of models
  that read a stored comparison in its own plate, as in `large * a`, are sampled again.
- A sub-model that returns a collecting `plate(...) do` result (or cell binding) now compiles when called inside another plate cell that reads it — through `sum(w)`, `w[j]`, an alias `v = w`, an outer observation, or a nested sub-model, for scalar, vector, matrix, and constrained cells. Previously, returning the dense outer-cell view copied the flattened storage's restoration mark onto the caller's binding, which caused `stanc` to reject the program with `Identifier "<storage>" is already in use.` (and indexing a matrix cell via `m = w[j]` inherited the same mark).

## v0.2.179

- The inner of two nested `@plate for` loops can now call a submodel, as in `u ~ sub(; w=x[j], a)`
  or `r[j] ~ sub(; w=x[j], a)`. StanBlocks stopped with an internal error: "expected
  StanBlocks.StanExpr, got a value of type StanBlocks.SlicModel". The same goes for a `@scan` in a
  plate cell, as in `v ~ sub(; prev=h[t-1]); h[t] = v`. The submodel can draw several values,
  observe data, return a record, draw a vector or call a submodel of its own. What it binds is
  stored with an axis for each loop: `z` of `u ~ sub(…)` as `loop_j_u_z[j, i]`, and `z` of
  `r[j] ~ sub(…)` as `r_z[j, i]`. A later loop's own `u` is then stored as `loop_j_u_2`.
- **Recheck fits in which a model has a value `u_z` and calls `u ~ sub(…)`, where `sub` binds a `z` of
  its own.** That `z` is stored as `u_z`, and so both could be one variable, without a message. It got
  both priors, and a data value `u_z` was not read. If `sub` computes its `z` from data and `u_z ~ …`
  comes after the call, the model had no parameter `u_z`. Two calls `u ~ sub(…)` under one name shared
  their draws, if `sub` has no `return`. In a plate cell, a plate `u_z` shared the draws of a
  `z ~ plate(…) do` in `sub`. Apart from the kinds below, these stop with a message now, also if the
  model never reads its data value `u_z`. Rename one of them.
- **Recheck fits in which a plate cell calls a submodel that binds a value `z_w`, or calls one that does,
  and then has a `z ~ plate(…) do` with a cell value `w`.** In the cell both were one variable with
  both priors, and the plate's own storage had none. Now each has its own storage, as it already had outside
  of a plate.
- **Five kinds of model still lose a value without a message. Avoid them:**
  - a submodel that calls `u ~ sub(…)`, where a `@plate for` or a `plate(…) do` in `sub` stores `z`, and then
    draws its own `u_z ~ …`. At the top of a model and after any such loop, that also goes for a second
    declaration, as in `z::vector[2]`;
  - a submodel with a plate cell that calls `u ~ sub(…)`, where `sub` computes `z = …`, and then has `u_z = …`;
  - `u_k ~ …` after `u ~ sub(…)`, where `sub` has data `k` of its own, or computes `k` from data in a loop.
    If the draw is in a loop, as in `@plate for s in 1:2; u_k[s] ~ …; end`, it is enough that `sub` computes
    `k` from data. The model then has no parameter `u_k`;
  - a submodel with two calls under one name, as in `f ~ a()` and then `f ~ b()`, that each give back a
    closure or a `RaggedVector`. The second is ignored;
  - a declaration of data without a draw, as in `y::vector[2]` before `y[1:2] ~ …`. The model then doesn't
    observe `y`. Leave the declaration out.
- If `sub` observes its argument `ys` with held-out groups, and that argument is a part of the data, as in
  `u ~ sub(; ys=y[1:2])`, a value `u_ys` of the model was replaced by that data in predictions: `q = u_ys + 1.0`
  was computed from `y[1:2]`. Now it reads `u_ys`. The density was right.
- **Recheck fits in which a nested loop calls a submodel that has no `return`.** The inner loop can be
  a `@plate for` or a `@scan`, the outer one also a `plate(…) do`. Each round of the inner loop drew
  the values of all its rounds, so that each prior counted once per round. If the observation was as
  long as the inner loop, that gave no message. Two such loops in one cell with the same name, as in
  `e ~ sub(…)` in both, shared one value for all their rounds, without a message too. Two loops that
  are not nested still stop there if the submodels bind the same name: call one `e2`.
- **Recheck fits with three loops inside each other, if the outermost is a `plate(…) do` or is
  around a submodel that has the other two.** The statements of the innermost loop left out the index
  of the middle one: each round of the middle loop drew the values of all its rounds, and so each
  prior counted once per round. A sum over the innermost loop, as in `s[j] = sum(r)`, added up the
  values of all rounds of the middle one too. That stops with a message now. Two `@plate for` loops
  directly inside each other can be one, as in `@plate for i in 1:I, j in 1:J`.
- **Recheck fits with a `plate(…) do` that has no result inside a loop with two axes, as in
  `@plate for i in 1:I, h in 1:H`, or inside a `@scan` that starts after 1.** Each of its rounds drew
  the values of all its rounds, so that each prior counted once per round. That stops with a message
  now. Write it as `@plate for`. If both loops have one axis, it was right and works as before.
- A draw in a nested loop stops with a message if a `lower=`, `upper=`, `offset=` or `multiplier=`
  depends on the index of that loop, as in `z ~ normal(0, 1; lower=L[j])`, or differs between the
  elements of a vector. The values were declared in Stan code and never filled, so that Stan
  rejected every point. `lo = L[j]` in the loop and `lower=lo` work.
- These still stop with a message in a nested loop: a submodel that draws a simplex or a vector
  whose length differs between the cells, and `h[1] ~ sub(…)` or `h[t] ~ sub(…)` for the array of a
  `@scan`.

## v0.2.178

- **Recheck Julia methods of functions that get the same array as two arguments and write into
  it.** With `f(v, u) = begin c = v; u[1] = 7.0; c[1] end`, the call `f(w, w)` gave 7 in Julia,
  where `c` was `w` itself, and the old `w[1]` in Stan code, where `c` is a copy. The Julia
  method copies there now, as Stan does, if the two share memory. That goes for matrices, for
  entries such as `c = b[1]` of a list or an array of vectors, for tuples, for what a loop or a
  comprehension goes through, and where another function does the writing. It also goes for:
  - a function that is an argument and holds the array, as in `f(z -> w, w)` or
    `f(z -> begin w[1] = z; 0.0 end, w)`, also in a record, as in `f((; get = z -> w, b = 1.0), w)`;
  - a closure that writes into a variable around it;
  - a default that gives back another argument, as in `f(v, u = same(v))`;
  - a field of a `@usertype`, as in `p = Box(w, 2.0); w[1] = 7.0; p.c[1]`.
- **Recheck fits and Julia methods in which a function keeps a second name for a list of vectors
  and writes into the list through another argument.** With
  `f(b, u) = begin c = b; u[1] = 7.0; c[1][1] end`, the call `f(b, b[1])` gave 7 in both languages.
  Now `c` has the old value in both, as it already had if the function wrote into `b` itself, and as
  a second name for a vector has. To see the write, read `b` instead of `c`.
- **Recheck fits and Julia methods with a loop over what a function gives back, if the loop
  writes into that array**, as in `for e in f(v); u[2] = 7.0; s += e; end`, where `f(v)` and `u`
  are the same. The loop read the new entries there. It goes through a copy now, in Stan code
  and in Julia. Stan code did that already where a function that the loop calls does the writing.
- **Recheck Julia methods in which a function writes into an array that it gets in a tuple or
  record which the call writes out**, as in `f((; a = w, b = 2.0))` with
  `f(p) = begin p.a[1] = 7.0; … end`. The Julia method wrote into a copy, so `w` stayed as it was,
  and the Stan code didn't compile. Both write into `w` now, as plain Julia does. The other parts,
  as in `(; a = w, b = sum(w))`, have their values from before the call. A variable
  `p = (; a = w, b = 2.0)` still has its own copy of `w`.
- In the body of a function, an inline function or a closure can write into an argument that the
  call computes, as in `f(w, 1.0 * w)`, `f(w, w[1:2])`, `f(w, A[1, :])` or `f((; a = 1.0 * w))`.
  Stan code stopped with an internal error or didn't compile. In a model, in a function with
  keywords and for one of several arguments `vs...` it still stops, with a message.
- **Some writes stop with a message now.** An argument such as `w'`, `to_vector(w)` or
  `c ? w : 2.0 * w` can be the memory of `w` in plain Julia, so a write into it would reach `w`.
  Stan code can't do that, and it didn't compile. The same goes for a function that isn't inline
  and hands its argument to one that writes there. Pass `w` itself, or a value of its own, such
  as `1.0 * w'`.
- **Recheck fits in which a function writes into the vectors of a part `b[1:2]` of a list.** Stan
  code wrote into `b`, and the Julia method into a copy. It stops with a message now. Pass the
  whole list, or vectors of its own, as in `f([1.0 * v for v in b[1:2]])`. A comprehension over
  the part, as in `f(c) = begin e = sum([put(v, 5.0) for v in c]); e + c[1][1] end`, writes into a
  copy in both languages. What `f` reads from `c` afterwards has the new values now in Stan code
  too. It had the old ones there.
- The Julia method stops if a function writes into a row of a matrix that a closure such as
  `i -> A[i]` gives back, because it only has a copy of the row. Pass the row itself, as in
  `put(A[i], z)`.
- **Recheck Julia methods that hand on a vector of fixed length.** If `f([1.0, z])` or `f(w[1:2])`
  handed its argument to another function that writes into it, `f` didn't see the write. It gave
  219 instead of 279 in our test. Stan code was right for the slice.
- Known differences, without a message:
  - With `get(fs, z) = fs.get(z)`, a comprehension over `get(fs, 1.0)` can see its own writes in
    Julia and not in Stan code. That needs a record in which one function holds the array that is
    written, and another one gives back something else that is made of it.
  - A function gets a row `A[i]` of a matrix and hands it on to another function, or to a closure,
    that writes into it. What the first one reads from the row afterwards can differ, and so can
    the matrix. If the call leaves out a default, as `fill!(A[i])` does with
    `fill!(row, z = 1.0)`, the write reaches the matrix in Julia only. Use a vector of its own
    instead, as in `v = to_vector(A[i]); f(v); A[i] = v'`.

## v0.2.177

- **Remove unread lists of vectors from the outputs.** Since 0.2.170, a model with
  `z = 2.0 * rv`, for the groups `rv` of a plate, stored the vectors of `z` even if nothing
  reads `z`. The same goes for `z = both[idx]`, where `both` joins the groups of two plates.
  They were written to every draw as `comprehension_result__lc_<number>`. They are gone, and
  such a program has the same text as before 0.2.170. Densities and all other outputs were
  right.
- If something does read `z`, its vectors are still stored once. That variable is now called
  `copied_comprehension_result__lc_<number>`, and the numbers in other names that StanBlocks
  makes up, such as `ragged_select_index_<number>`, are those from before 0.2.170 again. If
  you store fits by the program text, fits of such models from 0.2.170 or later are sampled
  again.

## v0.2.176

- You can now read a value through a Boolean mask, as in `sum(x[mask])`, in a
  loop inside another loop: a `@plate` or `@scan` in a plate cell, also in a
  submodel that the cell calls. Stan refused such a program with "Identifier
  … not in scope". The same goes for groups that a list selects, as in
  `sum(xs[sel][2])`.
- A binding that is the same in every round, as in `s = sum(x)`, now works in a
  loop inside another loop. StanBlocks stopped with "`tracetype` not defined".
- A loop can read the integer part of a tuple that also holds parameters, as in
  `t = (n, a .* x)` and `t[1]`. Stan refused the program, because the integer
  became a parameter.
- Stan code computes the positions of a mask once before a loop if they are the
  same in every round, and so does it with a sum over them. If the sum depends on
  parameters, it is one more transformed parameter, such as `loop_i__pl_inv1`.
  That was already so for a list of positions.

## v0.2.175

- **Recheck fits that use a column, row or block of a Boolean matrix as an index.** With
  `flags` a Boolean matrix, `x[flags[:, 1]]` read `x[1]` for every `true` and stopped with an
  index error at a `false`. An all-true column therefore gave a wrong value without a message.
  It selects the true positions now, as in Julia, and a mask of the wrong length stops with a
  message, also when you bind new Boolean data. The same goes for Boolean arrays with more
  axes, for the matrices in a list of Boolean matrices, for `reshape` of Boolean data, for
  such a slice that a function gets, and for entries that a plate collects, as in
  `keep[i] = flags[i, 1]`.
- **Recheck fits that use `x[f .* g]` with two Boolean vectors**, or `min.`, `max.` or `abs.`
  of them. The result is a mask in Julia, and Stan code took it as positions.
- **Recheck functions in which a mask becomes integers**, as in `q = f .== 1; q = q .+ 1;
  x[q]`. Stan code still took `q` as a mask. An index means now what the last value means. If
  that depends on a branch, on `c ? f : p`, or on how often a loop runs and where it is left,
  `x[q]` stops with a message. That can stop a function that worked. For positions, start with
  `q = 1 .* f`, and for a mask write `x[q .== 1]`. There is no message if such a `q` goes to
  another function first, or if a new array is made of it, as in `x[max.(q, q)]`.
- `rep_array(flags[1, 1], n)` and `append_array(f, g)` of Booleans are masks too, as in Julia.
- Known differences: a model reads an index as the data that it was built with, so build it
  again to change from integers to Booleans or back. These still give positions in Stan code
  and a mask in Julia: a dotted call with a single Boolean that is data, as in `x[f .* on]`,
  what is made of a written-out Boolean, as in `x[min.(f, true)]` or `x[rep_array(true, 3)]`,
  `÷` of two Booleans, and a Boolean value of a function or variable that is declared as `int`.
- The descriptor gives `:bool` as the type of a Boolean matrix and of its predictive draws, as
  it does for a Boolean vector. `stan_interface` gives `"int"` as the element type of a list
  of Boolean vectors. It said `"real"` since v0.2.168.
- A list of Boolean vectors can be observed, as in `keep ~ bernoulli_logit(a)`. It was refused
  as real since v0.2.168. Now `keep ~ normal(a, 1.0)` is refused, as for a list of integer
  vectors.

## v0.2.174

- **Recheck functions and models that use `length` of a list or an array of vectors.** It is
  the number of vectors now, everywhere, as in Julia. For `b = [2.0 * x for i in 1:3]` with
  two numbers in `x`, Stan code gave 3 and the Julia method 6. For an array that is declared,
  as in `a::vector[3, k]` or `a::row_vector[3, k]`, both gave 6, and both give 3 now. The Julia
  method was wrong for comprehensions and for data with groups of vectors since v0.2.135, and
  `for i in 1:length(x)` over such data could stop with a `BoundsError`. The `length` of an
  array that is declared to hold matrices, as in `a::matrix[3, k, k]`, still counts all numbers.
  Known difference: for `a = rep_array(M, 3)` with a matrix or an array of numbers `M`, the
  Julia method gives 3 now, and Stan code still counts all numbers.
- JAX and C++ code hold an array of vectors as a matrix. So `length` of a value with two or
  more dimensions stops there with a message, unless its type is declared as a matrix or as
  plain numbers, as in `M::matrix[n, k]`. A name that is assigned again without a type does
  not count as declared. Write `num_elements(A)` for all numbers, or the declared size, such
  as `n` for `A::vector[n, k]`. Known gaps for an array of row vectors: `length.(A)`, and a
  function with keywords or with a method for a matrix, still take it for a matrix there.
- `num_elements(a)` still counts all numbers, as in Stan. For vectors of different lengths
  the Julia method multiplied the number of vectors by the length of the first one. It adds
  the lengths now. Stan code stopped with an internal error for a comprehension or for data
  with groups of vectors, and gives that number too.
- A plate can go over a parameter that is an array of vectors, as in `plate(theta)` with
  `theta::vector[N, K]`. Stan refused the size of its variables.

## v0.2.173

- **Ctrl-C during a build no longer blocks later builds.** An interrupt that came
  while StanBlocks took or released a build lock left the lock file behind. Every
  later `stan_instantiate` or `stan_library` of the same account then waited until
  that Julia session ended, without a message. The interrupt now arrives once the
  lock is released. If a session of an older version still holds such a file, end
  the session or delete the file.
- A build that has waited a minute for another one now says so once, with the lock
  file and the process that holds it.

## v0.2.172

- In an `@slic` plate, you can now name a Boolean vector such as
  `m = labels .== id` and use `x[m]` to select the same entries as
  `x[labels .== id]`. Masks may vary in length between cells. They still
  act as 0 and 1 in arithmetic.
- **Recheck fits that used a slice of a Boolean vector or a ragged Boolean
  group as an index.** In `x[flags[idx]]` and `x[groups[g]]`, an all-true
  slice could silently repeat the first entry and a false value could cause
  an index-zero error. These masks now select true positions and must match
  the indexed length. Integer lists still select positions.

## v0.2.171

- **Recheck fits that divide two integers with a dot in `@slic` or
  `@deffun`.** `n ./ k` on two integer numbers silently rounded toward
  zero, so `1 ./ 8` was 0 and `3 ./ 2` was 1. It now gives 0.125 and 1.5,
  as in Julia and as `n / k` already did. `(n .* k) / m` was rounded as
  well. Dividing integer arrays elementwise was already right. `n .* k` is
  now an integer, so you can use it as a size or an index. `n ./ k` is still
  refused there: write `n ÷ k`.

## v0.2.170

- **Recheck functions that store another function's ragged result and then change
  what it was made from.** With `f(v, s) = [s * v for i in 1:2]`,
  `b = f(x, s); s = 5.0; b[1][1]` used the new `s` in Stan code and the old one in
  Julia, without a message. Stan code called `f` again wherever `b` was read. The
  result is now stored once, where it is assigned. A write into it, as in
  `b[1][1] = 7.0`, works too, where Stan refused the program.
- **Recheck models that read a ragged random draw more than once.** After
  `b = f_rng(x)`, where `f_rng` gives back vectors in a comprehension, every read
  of `b` was another draw. It is one draw now.
- **Recheck `c = b` for a comprehension of vectors if one of them is written into.**
  Stan code changed both, and Julia one. The same goes for `c = b[1:2]`,
  `c = 3.0 .* b` and `c = t.a`.
- **Recheck `@inline` functions and closures that write into a list of vectors that
  they were given.** In `b[1][1] + put(b, 7.0)`, where `put(b, z)` sets `b[1][1] = z`,
  Stan code read the first `b[1][1]` after the write. It now reads it before, as Julia
  does. `b[2][k] += f(b[1])` with a variable `k` stored into the wrong vector if `f`
  writes into `b[1]`. If a list gets a new vector, as in `b[1] = v`, while another
  argument still stands for the old one, StanBlocks stops with a message.
- **Recheck `y = x[k]` on data with groups of vectors, if `k` changes later and `y` is
  read after that.** Stan code read the vectors of the new `k`. `y` now keeps the
  vectors of the `k` it was made with, as in Julia.
- An `@inline` function can fill an array with parameters in a loop that also computes
  something from data, as in `l = 3 - i; out[i] = m * v[l]`. Stan refused the program,
  because `l` was in another block.
- **Recheck loops over what an `@inline` function gives back**, as in
  `for v in same(a)`, if the body calls a function that writes into `a`. Julia goes
  through a copy, and Stan code now does too.
- **Recheck closures that are given a comprehension of vectors, or one vector of it.**
  With `h = mk([w for i in 1:2]); w[1] = 7.0; h(1.0)`, Julia sees the write and Stan
  code did not. StanBlocks now stops and asks for `1.0 * w` in the comprehension, which
  is the value from before the write. New vectors, as in `[2.0 * w for i in 1:2]`,
  work as before. With `h = mk(b[1]); b[1] = 3.0 * x; h(1.0)`, Stan code used the new
  vector and Julia the old one. Both now use the old one. `h = mk(b[1:2])` followed
  by a write into `b[1]` stops with a message.
- **Recheck the Julia method of a function that uses a name of Stan's before you
  define your own function of that name.** `square.(v)`, `exp(z)` and `exp.(v)`
  called yours in Julia and Stan's in Stan code. Both now call Stan's, as the
  warning about the order says. Define yours first if you mean it. An `@inline`
  function that calls `square` and also passes it on, as in `apply(square, z)`, now
  passes on yours in Stan code too.
  This also holds for functions that StanBlocks has and doesn't export, such as
  `normal_lcdf_stable(v, 0.0, 1.0)`. In a module without one of that name, the Julia
  method failed with an `UndefVarError`. It works now.
- ReactiveKernels can translate `square.(v)` in a `@juliacompat` body if your own
  `square` only takes vectors. The call means Stan's, and the translation to JAX failed.
- An index into the arguments `args...`, such as `args[3]` or `args[end]`, works in
  Stan code. If the index is not a number that is written out, a message says so.

## v0.2.169

- **Recheck fits that used a Boolean mask on a matrix axis in `@slic`.**
  An all-true mask could silently repeat the first row or column. A false
  entry could cause an index-zero error. `X[keep, :]`, `X[1, keep]` and
  `X[rows_to_keep, cols_to_keep]` now select the true positions on each
  axis. This also applies to comparisons such as `X[id .== 1, 2]`. Each
  mask must match its axis length, including when you bind new data.

## v0.2.168

- **Recheck fits that used a Boolean data vector as an index in `@slic`.**
  With an all-true mask, `x[mask]` silently repeated the first entry. A
  false entry could cause an index-zero error. Boolean data vectors now
  select the true positions, just like `x[mask .== 1]`. A mask needs one
  entry per element or ragged group, even after rebinding. Integer indices
  still select positions and Boolean values still act as 0 and 1 in arithmetic.

## v0.2.167

- **A vector bound that repeats a family's support now works like a
  scalar bound.** You can pass a Julia vector to `restricted` or write the
  vector in the model. When the family arguments are data, a prior draw
  uses the family's vector generator without adding a truncation. When
  an argument is a parameter, `restricted` keeps the vector in the model.

## v0.2.166

- **Recheck models in which a helper writes into a vector after a likelihood has
  read it.** In `fill!(w, x); d ~ normal(sum(w), 1.0); set!(w, m); y ~ normal(w[1], 1.0)`,
  the density of `d` silently used the changed `w` if the write was the last
  statement of an `@inline` helper. This now stops with a message, as it did for
  other helpers. If nothing read `w` after the change, Stan could refuse the
  program. That now works.
- **Recheck functions that give a closure the result of another function and then
  write into the vector.** With `nid(v) = v`, `h = mk(nid(w)); w[1] = 7.0; h(1.0)`
  used the old `w` in Stan code and the new one in Julia, without a message. Both
  now see the write. Where a function gives its argument back only in some cases,
  through a local variable or inside a tuple or array, StanBlocks stops and asks
  for `1.0 * f(w)`, the value from before the write, or `w` itself. The same
  applies to `rep_array(w, 2)` and to a slice `a[1:2]` of an array of vectors, to
  submodel inputs, and to a helper that writes into such a result.
- **Recheck calls that get a closure if a variable which the closure reads changes
  before the result is used.** With `apply(f, v) = f(v)`,
  `h = mk(apply(u -> 2.0 * w, x)); w[1] = 7.0; h(1.0)` used the new `w` in Stan
  code and the old one in Julia. Both now use the old one.

## v0.2.165

- **Recheck results if an inlined helper writes through one argument and
  reads the same vector through another.** This includes comprehensions,
  vectors inside a user type or ragged vector, and static vectors held by
  a returned closure. A computed argument such as `2.0 * w` keeps its value
  from before the call.
- Passing part of an array of vectors shares the vectors. A replacement of
  a whole vector stays local. If one call needs both kinds of write, pass
  the vector to the writer separately.
- A model that saves `b = w`, fills `w` again and then reads `b` now asks
  you to make the order explicit. Use `b = 1.0 * w` for the old value or
  bind `b` after the write for the new one. The same applies to a vector
  in a tuple or a user type. Assignments inside functions still copy.

## v0.2.164

- **A check inside an inlined branch or loop can read a value that changes later.**
  This includes partial sums and array entries. A loop that only runs checks
  can also take its upper bound from a parameter. If a check prevents Stan
  from computing an integer for a plate or a parameter size, StanBlocks now
  explains how to separate the calculation from the check.
- A submodel that writes through `w` in `sub(; w=v, v=3.0)` now updates
  the caller's array even when the submodel has a scalar argument named `v`.
  Previously Stan could reject the assignment because the array was declared
  in an earlier block.

## v0.2.163

- **Regenerate JAX exports that use `end` in a nested `getindex` or `view` call.**
  Older versions could silently use the length of `q` for `end` in
  `w[getindex(q, end - 1)]`, where Julia uses the length of `w`. StanBlocks now
  requires ReactiveKernelsJAX 0.1.20 or newer when installed. That version requires
  ReactiveKernels 0.2.445 or newer. Without JAX the minimum remains 0.2.438.

## v0.2.162

- **A whole entry of an array of simplexes now selects the `simplex` method.**
  With `ps::simplex[2, 3]` and methods of `f` for both a `simplex` and a `vector`,
  `f(ps[1])` silently ran the `vector` method. Recheck models that use such calls,
  including `f.(ps)`, loops, comprehensions and plate results. The same fix applies
  to `ordered` and `positive_ordered` entries. A slice such as `ps[1][1:2]` still
  selects the `vector` method.

## v0.2.161

- **A submodel reads what it was given, also after it has written into an array.** With
  `r ~ sub(; v=w[1], w=w)`, a submodel that calls `set!(w, x)` first and then reads `v` got the new
  `w[1]` in Stan code, without a message. Julia passes the old one. The same went for a closure that
  holds such a value, as `f=mk(w[1])`, for one that the model calls after the submodel, and for one
  written in the submodel, as `h = z -> z + v`. **Check models with a submodel that writes into an
  array it was given: their result can change.** The array itself is still the caller's, also inside
  `RaggedVector(w, ends)`, `reshape(w, 1, 2)` or a type of your own.
- **A submodel that writes into an array can give back a closure.** The Stan code read a variable
  that it didn't declare. A closure made with `mk(w[1])` after the write keeps the new value,
  even if the caller writes into `w` again.
- **A check in a `@plate` cell runs when the cell reaches it.** With an `@inline` function like
  `f(k, x) = begin if k > 1; t = 3.0 * x; check(t); end; 2.0 * x end`, where `check` returns nothing
  and calls `reject`, a cell with `a[i] = f(k, e[i])` left the whole `if` out of the Stan code,
  without a message, since nothing else reads `t`. If only generated quantities read the result, the
  check ran there, where it doesn't stop the density. **Check models with such a check: they can
  reject points now that they accepted before.**
- **A check also stops the density if only its condition depends on a parameter,** as in
  `if x > 5.0; stop(); end`, or if `reject` or `@stan_assert` stands there itself. It ran only in
  generated quantities where nothing else in the branch or loop was read. `print` counts the same way.
- **Such a check can stand in an `if`, a `while` or a loop of an `@inline` function.** Stan refused
  `if k > 1; check(x); end` for a parameter `x`, and StanBlocks refused a loop that only calls
  `check` in a `@plate` cell. A check inside an inlined `elseif` condition now runs when that
  condition is reached.
- **An inlined check or print in a part of `&&`, `||` or `? :` that Julia can skip now gives an
  error.** Stan could run it even when Julia skipped it. Use an `if` statement instead.

## v0.2.160

- **Two methods that differ only in a constrained type both reach Stan code.** Stan's signatures have
  no constrained types: a `simplex` is a `vector` there. With `f(v::vector[n])` and
  `f(v::simplex[n])`, a model that calls both got one Stan function, the one that was called first,
  and all calls ran it, without a message. **Check models that call such methods with both types:
  their result changes.** The same went for `ordered` and `positive_ordered`, for matrix types like
  `cholesky_factor_corr`, for `bool` beside `int` and `circular` beside `real`, for arrays and tuples
  of them, and where a function calls such methods. The second one is now named `f__2` in Stan code. A
  method that takes both types stays one function if its Stan code is the same for both.
- **An entry of an array of simplexes still counts as a `vector` in such a call.** With
  `ps::simplex[2, 3]`, `f(ps[1])` runs the method for a `vector`.
- **One's own method of a function that Stan has can take a constrained type.** With
  `Base.prod(v::simplex[n])`, Stan refused the program, since it has a `prod` of a vector. A call with
  another type, as `prod(o)` of an `ordered`, is still Stan's.
- **Two value families with one label and different bodies stop the model also if one is written for a
  `vector` and the other for a `simplex`.** Called with a `simplex`, both ran the body of the first.
  The same went for two bodies with one text, if a size in it belongs to another argument, as `n` with
  `v::vector[n], w::vector[m]` and `v::vector[m], w::vector[n]`, or if something that they call
  differs: another overload, a companion such as the `lcdf`, a closure or a function of their modules.
- **Two value families with one label stop the model also if their bodies are nearly the same.**
  `-(v[1] - v[2])` beside `-v[1] - v[2]`, a last statement inside a loop beside the same one after
  it, and `1` beside `1.0` were taken as equal, so both families ran the first body, without a
  message. Two equal families from two modules share their functions now if both call a helper that
  has a name of Stan's, such as `square`.
- **A `ValueUDF` can be spliced into the definition of another one**, as in `:(g(v)::real = $f(v))`.
  This stopped with "deepcopy of Modules not supported".
- **Two functions can hand on one closure to an ODE solver.** The closure was written twice, and Stan
  refused the program.

## v0.2.159

- **ReactiveKernels 0.2.438 or later is required** if you load it beside StanBlocks. From 0.1.82 to
  0.2.437, a kernel could read a logical mask as row numbers inside a `plate_cell`, and gave wrong
  values without an error. An environment that pins an older version has to move both together.

## v0.2.158

- **A model can read cells of a ragged value that it keeps in a tuple.** With
  `r = (; q = 2.0 .* t, p = a .* t)` and a parameter `a`, the statements `s = r.p[2]` and
  `s = r.p[idx]` gave Stan code that stanc rejects: "Non-data variables are not allowed in top level
  size declarations". The size read the group ends from the tuple, which depends on `a`. It now
  reads them from the data that the tuple was made from. This also goes for the tuple of a submodel
  or an `@inline` function, a tuple in a tuple, ragged matrices, a column `s = r.p[2]` of
  `p = EachCol(a * X)`, `length(r.p)`, `as_matrix(r.p)` and `softmax.(r.p)` of a ragged `r.p`, and
  an integer `r.n` in a size.
- **A column or row of a matrix view that a function returns can get a name.** With
  `f(a::real, X::matrix[m, n]) = EachCol(a * X)` and a parameter `a`, `v = f(a, X); s = v[2]` failed
  with the same message. Such a read is now `col(f(a, X), 2)` in Stan code, or `row(...)` for
  `EachRow`.
- The length of a vector or matrix that depends on a parameter still can't stand in a size there, in
  a tuple or not. An `@inline` function that makes a tuple from `n` and then assigns `n` a new value
  can't use the old `r.n` in a size either: give the new value another name.

## v0.2.157

- **A dotted call of one's own function over vectors of different lengths stops the model.** The
  generated loop took the length of the first one. With 2 and 3 entries, `f.(v, w)` left the third
  out without a message, where Julia throws a `DimensionMismatch`. The same went for arrays, as in
  `js .* ks`, for rows, for matrices of different shapes with as many entries, and for the log
  density of each observation, as in `normal_lpdfs(y, mu, sigma)`. A vector with one entry beside a
  longer one stops the model too, while Julia repeats the entry. Give a number for that.
- **A dotted call in a `@plate` or `@scan` cell can compute its arguments**, as in
  `f.(groups, exp(a * x[i]))`. With a parameter `a`, the argument was computed in another block than the
  call, and stanc refused the code.
- **A dotted call takes a Cholesky factor.** `f.(L)` with a `cholesky_factor_corr[K]`, or another
  square matrix type, stopped with a `BoundsError` when the model was built.
- **A dotted call goes through the entries of a tuple, as in Julia.** `f.((a, b), s)` is
  `(f(a, s), f(b, s))`. The dot was dropped before, so `f` got the whole tuple. **Check models that
  give a tuple to a function called with a dot: their result changes.** A tuple beside a vector, as
  in `f.(x, t)`, is refused now. To give every call the whole tuple, call `f` in a closure:
  `(x_i -> f(x_i, t)).(x)`.

## v0.2.156

- **`(; r, s) = t` takes the fields of `t` by name in Stan code too.** The emitted code went by
  place, while Julia goes by name. With `t = (; s = m, r = 3.0 * m)`, a `@deffun` function computed
  with `r` and `s` exchanged, without a message, as it did for a record that comes from a function
  or is written on the right side, and in loops, branches and closures. **Check functions, also
  those made with `ValueUDF` or `ValueFamily`, that have a named tuple on the left of `=`, with the
  names in another order than the fields: their values change.** A plain tuple on the right, as in
  `(; r, s) = (a, m)`, has no such fields and now stops with an error, as in Julia.
- **Such a target works in more places.** Fields can be left out, as in `(; r) = t`, and the names can
  be new ones, also in an `@inline` function, in a model and in a `@plate`. All of these stopped with
  an error, and so did the Julia method of a function with a docstring in front of such a target. If
  `t` has no field of that name, the message says which fields it has. In a model,
  `(; r, s) = f(a)` also defines a variable `r__record` with the whole result, which appears among the
  model's outputs.

## v0.2.155

- **A dotted call goes through the groups of a ragged value, as in Julia.** For a list of vectors
  `rv`, `sum.(rv)` is now the sum of each vector, a `vector` with one number for each. The dot was
  dropped before, so a model used `sum(rv)`, which adds the vectors to each other. **Check models
  that call a function with a dot on a list of vectors or matrices, `EachCol(X)` or `EachRow(X)`:
  their result changes.** With as many vectors as entries in each, `sum.(rv)` and `mean.(rv)` gave a
  wrong density without a message. `length.(rv)` was the number of vectors instead of the length of
  each, and a closure such as `(g -> g[1]).(rv)` got the whole list. Other functions, as in
  `maximum.(rv)` or `sum.(EachCol(X))`, were refused and work now.
- Such a call takes any function: one that returns a number gives a `vector` or an integer array,
  and one that returns a vector, as in `softmax.(rv)`, a ragged value. In `f.(rv, x, s)` the vector
  `x` has one entry for each group, and the number `s` goes to every call. To give `f` the whole
  `rv`, call it in a closure: `(x_i -> f(rv, x_i)).(x)`. Lists of different lengths stop the model,
  where Julia throws a `DimensionMismatch`.
- `sum.(v)`, `mean.(v)`, `prod.(v)`, `maximum.(v)` and `minimum.(v)` over a plain vector give its
  entries, as in Julia. Stan has no sum of one number, so the Stan compiler rejected the program.

## v0.2.154

- **A local variable of an `@inline` function no longer keeps the bound of its first value.** In
  `s = tau; s = m`, with a positive parameter `tau` and any real `m`, Stan code declared
  `real<lower=0> s`, and Stan checks that where the block ends. It rejected every draw with a
  negative `m`, so the posterior had no mass there, without a message. **Check models that call an
  `@inline` function which assigns such a variable again: their posterior changes.** The same went
  for `s += m`, for an assignment in a branch or a loop, for a vector with a bound, a `simplex`, an
  `ordered` vector, a matrix type like `cholesky_factor_corr` or a tuple with one of them, and for
  another variable that got the changed value, also in the model. Such a local is now always declared
  without a bound or a constrained type, also where it is assigned once or has a declared type, as in
  `s::simplex[n] = p`, and `stan_descriptor` reports it that way. Parameters and the variables that
  a model itself binds keep theirs.
- **The result of a `@deffun` function no longer gets a bound that only one of its values has.**
  `h(tau, m) = begin if m > 0.0; s = tau; else; s = m; end; s end`, without `::real`, made a model
  declare `real<lower=0> x = h(tau, m)`, with the same missing draws. So did
  `if m < 0.0; return m; end; tau`, a variable that is assigned again, and `(s, r) = (m, m)`. A
  function that returns an integer in one place and a real in another now has a `real` result,
  whichever comes last: `if m < 0.0; return m; end; 0` gave an `int` function, which stanc refuses.
- **A variable's present value decides which method it gets.** After `s = p; s = 2.0 * p` with a
  `simplex` `p`, `f(s)` ran the method for a `simplex`, and now runs the one for a vector. If there
  is none, the call stops with a message. A loop that changes `s` this way uses the same method in
  every round, the first one included. An array that is declared as `s::simplex[n]` and then filled
  entry by entry counts as a `simplex` until `s` as a whole gets another value.
- A `@deffun` function can copy an argument with a constrained type. `s = p`, with a `simplex` `p`,
  gave `simplex[n] s = p;`, which is no valid Stan code inside a function. The same went for
  `s::simplex[n] = p`, and for a local that a branch or a `while` loop of an `@inline` function
  starts with a bounded value.
- The branches of an `if` in a `@deffun` function can bind a variable to a `simplex` and an `ordered`
  vector, or to a `cholesky_factor_corr` and a matrix, and a branch can read it back. These stopped
  with a message about types or shapes that differ.

## v0.2.153

- **A closure that another function made keeps the value it was given.** With
  `mk(z) = v -> v * z`, the statements `h = mk(s); s = 3.0; h(x)` used the new `s` in Stan code,
  without a message, while Julia uses the one that `mk` got. **Check functions that make closures
  this way and change the value afterwards: their result changes.** The same went for `mk(w[1])`
  before a write into `w`, and for `mk(s)(p(5.0))`, where the closure `p` assigns `s`. This concerns
  `@deffun` functions, also `@inline` ones that a model calls. A model's own statements can't do
  it, since a model can't assign a variable twice. A closure that is written in place,
  `h = v -> v * s`, reads the new `s`, as in Julia, and one that was given an array `w` sees what is
  written into `w` later, also through `to_vector(w)`, `w'`, `c ? w : v` or a tuple.
- Where a name gets a new array, Julia has two arrays: the new one, and the one that such a closure
  holds. Stan code can't always keep them apart, for example where a loop both writes into the array
  and gives its name a new one, or where a branch may do that and a later statement writes into it.
  A call of the closure then stops with a message that says to give the new one another name. The
  same goes for a closure that a branch or a loop makes, if what it was given changes in there and
  the closure is called after it.
- **A closure can call one that is bound after it again.** The Julia method of a function with
  `o = v -> h(v); h = mk(s); o(x)` stopped with ``UndefVarError: `h` not defined`` in 0.2.151.
- On Julia 1.12 and later, a module can export a name of Stan's before it defines a function of that
  name: `export square` above `@deffun square(…) = …` stopped with ``UndefVarError: `square` not
  defined`` since 0.2.149.
- A model can call an `@inline` function with a branch that computes a variable nothing reads.
  `if c; e = 1.0; else; n = 0; end` stopped with ``KeyError: key :n__il_1 not found``.

## v0.2.152

- A model can again have both a missing ragged observation and an array that an `@inline` function
  fills. Since 0.2.146 `stan_model` stopped with
  `no method matching distribution_blocks(…_unbound_ragged_twin…)`.
- **A ragged observation whose law is a computed ragged value no longer reads a changed array's
  last value.** In `y ~ normal(0.0, s)`, where `s` comes from an `@inline` function that returns a
  `RaggedVector` computed from `w[1]`, a later change of `w[1]` also changed `s`, without a message.
  Such a model now stops, as it did for `y ~ normal(mu, w[1])`: "`w` changes after `y ~ …` has read
  it". Give the changed value another name.

## v0.2.151

- **`(f ∘ g)(v)` calls both functions in Stan code.** `(sin ∘ exp)(v)` became `v` there, without a
  message, while Julia gave `sin(exp(v))`. The same went for a composition that has a name, as
  `h = sin ∘ exp`. **Check models that call a composition: their density changes.** ReactiveKernels
  can translate such functions now. A composition with a name takes as many arguments as its calls
  have, and one that is passed on takes one. Otherwise write a closure, `(a, b) -> f(g(a, b))`.
  Calling any other computed value, such as `(2.0 * x)(v)`, now stops with a message, and so does
  calling a function that `c ? f : g` chooses: write `c ? f(v) : g(v)`. `(begin f end)(v)` calls `f`.
- **More functions that write into an argument give Stan's value in their Julia method.** These
  forms still differed in 0.2.150, without a message:
  - `two(w, f(g(w)))`, where `f` and `g` are passed functions that give back their argument itself,
  - a comprehension that writes into the vector it goes through, also with `enumerate`,
  - `p(to_vector(w))`, where the closure `p` writes into `w`,
  - a closure made by another function, as `p = make(w)`, that writes into `w` or gives it back,
    also after several calls, `make(w)(1.0)(2.0)`, or through a function that calls it, `ap(p, 1.0)`,
  - an `@inline` function that gets a method in a later `@deffun` block than its caller, if that
    method writes into its argument or gives it back.

  The entry for 0.2.150 also named `x = keep(x)`. That form gave Stan's value there already.
- `a[1][2]` of an array `a::vector[2, 2, k]`, given to a function that writes into it, is changed
  in Stan code too, as `a[1, 2]` was. Stan code wrote into a copy there.
- Two forms can't give Stan's value in Julia, and now say so. A matrix row that one function gives
  back and another one writes into stops with an `ArgumentError`. If an ordinary function gets a
  method that writes into its argument after it had only methods that don't, a warning says to
  define that method first.
- A closure as a default, as in `f(v, g = q -> square(q))`, calls the same `square` in Julia as in
  Stan code. The Julia method called your own `square` if you defined it after `f`, and
  failed if you had none.
- A closure that writes into its argument and is called where it is written no longer stops the
  definition with a syntax error.

## v0.2.150

- **The Julia method of a `@deffun` function no longer changes its caller's vector** where it copies
  an argument and hands the copy to a function that writes into it. After `w = x`, an `@inline`
  function, a closure or a function `f!` that writes into `w` also wrote into `x`, without a
  message, so the function gave another value than Stan: 55 instead of 51 in one example. The same
  went for an entry (`a[1] = x`, then `a[1]` given to such a function), a field of a named tuple,
  a loop variable (`for v in a`) and an argument that gets a value (`x = to_vector(x)`, then
  `x` given to such a function). In `even(N, N')`, where `even` writes into its first argument, the
  second one changed as well. Stan code was right. **Check results that a Julia method of such a function
  gave.** A function that only reads its arguments gets no copy, so it is as fast as before.
  A few rare forms still differ from Stan, without a message: `x = keep(x)` where the `@inline`
  function `keep` writes into its argument, a write into a matrix row or a captured vector that a
  function gave back, `p(to_vector(w))` where the closure `p` writes into `w`, a writing method that
  is added after its caller, `a[1][2]` of an array `a::vector[2, 2, k]`, and a comprehension that
  writes into the vector it goes through.
  Three of these differences are new. In `two(w, f(g(w)))`, where `two` writes into its first argument
  and `f` and `g` are passed functions that give back their argument itself, the second argument is now
  a copy. In Stan code it is `w`, which `two` has changed. The other two are new for static arrays only:
  `a[1][2]` for an `SVector` or `MVector`, and for an `SVector` a comprehension over `enumerate(w)` that
  writes into `w`.
- `w = [x[1], x[2]]` and a matrix row, `N[1]` or `a[1][2]`, can go to a function that writes into
  them, also with static arrays. The write was lost, or stopped with an `ArgumentError`.
- In the Julia method of a function with a variable number of arguments and a keyword, such as
  `f(h, vs...; e = 2.0)`, `g(vs...)` passes these arguments on one by one, as in Stan. They
  were passed on as one tuple.

## v0.2.149

- **A function that you define under the name of a Stan function, such as `square`, is the one that
  your `@deffun` and `@slic` code calls**, as in Julia. Stan's was called before, or stanc refused
  the program: after `square(v::vector[k])::vector[k] = begin 3.0 * v end`, `square(x)` was Stan's
  square, without a message. **Check models with such a function: their density can change.**
  - Stan's function is still called where yours doesn't take the arguments: `square(2.0)` is 4 in
    this example. A call in another module, and one that StanBlocks writes itself, mean Stan's.
  - A function or a model that is defined before yours keeps calling Stan's. Define yours first. A
    warning says so, but not for a function that arrives with `using`. If such a function only hands
    `square` on, as in `jmap(square, x)`, that is yours, as in Julia. Its Julia method also calls
    yours in `square.(x)` and in a default such as `g = v -> square(v)`, as before.
  - `square.(x)` and a function in the same `@deffun` block mean yours too. So does `h = square`,
    also as the default of an argument, and `h` is only yours then: `h(2.0)` stops with a message,
    as in Julia.
  - A variable or an argument that holds a function, as after `square = v -> v + 1.0`, hides
    yours. One that holds a number does not: `sd = sd(x)` works.
  - To the right of `~`, the name of a distribution stays the distribution: with a function
    `gamma` of your own, `s ~ gamma(2.0, 1.0)` is Stan's, also if you define `gamma_lpdf`.
  - If your `@juliacompat` function takes a vector and gets an array of numbers, or the other way
    round, the model stops with a message: Julia would call yours, and Stan code Stan's.
  - A function of a package under such a name counts as yours after `using ThePackage`. The model
    stops with a message if two packages export the name, as Julia does.
  - The same holds for functions that only StanBlocks has, such as `truncated_normal_lpdf`.
  - In the Stan program, your function gets a name of its own, such as `square__2`, where the name
    is taken.
- **An array in a plate gets the right number of entries in each round, or the model stops with a
  message.** After `n = more(ns[i], u[i])` with an `@inline` function that changes its count, as in
  `n = k; if x < 2.0; n += 1; end`, `@plate for j in 1:n; g[j] = …; end` gave `g` the first count, and
  each round wrote into the entries of the next one, without a message. Compute such a count in a
  function without `@inline`. **Check models that take the length of a nested plate from an
  `@inline` function: their density can be wrong.**
- **A sub-model whose input reads its own parameter has each prior once.** In
  `m ~ sub(a; k = m_z + 1.0)`, where `sub` declares `z`, the prior of `m_z` was counted twice,
  without a message. **Check models with such an input: their density was wrong.** It was right if
  another statement worked out the input before.
- **`b = 2.0 * v` stops with a message if the count that gave `v` its size has changed since.** The
  program stopped when it was built. A call without a value, as in `check(w[1])`, works before a
  change of `w` that depends on a parameter; stanc refused it.

## v0.2.148

- A ragged plate can now size a generated response using `length(shifted)`
  when `shifted = xs[i] .+ b` and `b` is a parameter. Each group uses the
  length of its input `xs[i]`. A length that depends on the value of `b`
  still raises an error.

## v0.2.147

- `stan_descriptor` now evaluates `size(x)` as Stan does, including after
  rebinding data. It counts the outer entries of an array, all elements of a
  vector or matrix, or 1 for a scalar. Previously `vector[size(x)]`
  could fail because Julia returned a tuple.

## v0.2.146

- **An `@inline` function in a model reads its variables where it does in Julia.** With data `d` and
  a parameter `z`, `for i in 1:2; t += s; s += d; end; t += z` added the last `s` twice, without a
  message: 4 instead of 2.5 in one example. **Check models that call an `@inline` function with a
  loop: their density can change.** `e = 2.0 * s; s = s + z` works too, and so does
  `for i in 1:n` with a count `n` that depends on a parameter. stanc refused both.
  - The same holds for an array of the model that such a function writes into. In
    `e = w[1] * z; w[1] = w[1] + d; e`, `e` read the new `w[1]`, also where another call writes it.
    `w[1] += d` works on such an array, and so does `n += 1; w[n] = d` with a count `n`.
  - In a loop of the model, a value computed from such an array is no longer moved before the loop:
    in `@plate for i in 1:3; set!(w, u[i]); h[i] = w[1] * m; end`, every `h[i]` read the `w` from
    before the first round. The function can have any name, and a closure or a submodel can call it.
    In `e = w[1] * m; set!(w, u[i]); h[i] = e`, each `e` reads the `w` from the round before.
  - Where such a function changes a count, `length(u[1:n])` now goes with it. An array keeps the size
    it was declared with, so a model stops with a message if Stan code would declare it later.
  - Some of these functions need a value in two blocks of the Stan program at once, for example one
    that data and a held-out observation both read. Such a function stops with a message that names
    the variable. The same goes for a distribution that reads an array before its last change:
    `y ~ normal(sum(w), 1.0)` and then a call that writes into `w`, or
    `y[i] ~ normal(add!(w, d, z), 1.0)` in a loop, where every `y[i]` got the last value. Store it
    first: `e[i] = add!(w, d, z); y[i] ~ normal(e[i], 1.0)`.
- **Stan code checks a size that is also an argument**, as in `f(s::vector[n], n::int)` or with a
  default `n = 3`. It took any `n` without a message, where the Julia method stops. A program
  that passed a wrong size now stops with a message that names the argument and both sizes. The
  sizes of an `@inline` function aren't checked.
- **In the Julia method, a column goes to the method that Stan takes**, also when one of the methods
  is for a `row_vector`. With `h(r::row_vector[n])` beside `h(v::anything[n])`, `h(x)` with a column
  `x` called the first one, without a message. A call from plain Julia with an ordinary vector still
  finds the method for a `row_vector`.
- **A call from plain Julia gives an argument that is left out the value it has in Stan.** For
  `f(M::matrix[m, n], r = M[2])`, `f(M)` read one number of the matrix instead of its second row,
  without a message.
- **`stan_descriptor`: `X[1]` of a data matrix in a bound or a size is the first row**, as in Stan.
  It was one number, so `constraint_values` gave a wrong bound, without a message.
- `r[1:n]`, `r[idx]` and `r[:]` of a `row_vector` work in Stan code and give a `row_vector`.
- A function can have the name of a word of the Stan language, such as `parameters` or `data`. It
  gets another name in the Stan program. stanc refused the program before.
- **ReactiveKernels: `2.0 * x`, `x / 2.0`, `-x`, `M * x` and a call of your own function that gives
  an array work in C++ in a function with keyword arguments**, also as the default of an argument.
  They stopped with "tuples containing arrays require reference-preserving storage".
- **Julia 1.14: StanBlocks can write models with real numbers.** `stan_code` stopped with a
  `MethodError` on the prerelease. Functions on static arrays that call each other allocate no
  memory there again.

## v0.2.145

- **A closure that assigns a variable of the function around it changes that variable in Stan
  code too**, as in Julia. In `s = 1.0; g = i -> begin s = i; s end; e = g(5.0)`, Stan gave the
  closure a variable of its own, so `s` was still 1 afterwards, without a message. **Check
  functions with such a closure: their density can change.**
  - Stan can't do this for a closure that is passed to a function that isn't `@inline`, called as
    `g.(x)` or given to a solver. This stops with a message that names the variable, also where
    the closure updates it (`s += z`) or writes into it (`w[1] = z`). A closure in an `@slic` body
    can't assign a variable of the model either, since that gets its value only once.
  - A name that the function assigns only after the closure, as in
    `g = v -> begin out = 2.0 * v; out end; out = g(x)`, is one variable from then on.
  - A loop or a comprehension goes on through the old array, where a function or closure called in
    it gives the variable a new one. A range such as `1:g(1.0)` is evaluated once.
  - A closure or an `@inline` function that assigns one of its own arguments, as in `v += 2.0`,
    no longer changes the caller's variable.
  - A body with a `begin` block inside a `begin` block works like one without. Where nobody read
    the value of such a call, its statements were left out, without a message. A call that ends
    with an assignment, a loop or an `if` statement can't be an argument and stops with a message.
- **A `return` before the end of a closure or an `@inline` function stops with a message.** In
  `if v > 1.0; return 2.0 * v; end`, it left the function that made the call in Stan code, without
  a message: 10 instead of 11 in one example. Give a variable its value in the `if` statement, and
  write that variable as the last line. Where the call is all that a function returns, as in
  `f(v) = g(v)`, such a `return` works as before.
- **Stan code evaluates an expression from left to right where a call changes a variable**, as
  Julia does. `s + g(5.0)` read the `s` that `g` had already changed. This includes keyword
  arguments, an argument that a closure or `@inline` function reads after such a call, and the
  arguments beside a default that makes such a call, as in `f(g, v, e = g(1.0)) = …`.
  - Such a call in `&&`, `||` or `a ? b : c` stops with a message: write an `if` statement instead.
  - Stan has only one array for each variable. Where a call or the body of a loop can both write
    into an array and put a new one in its place, as in `w[1] = i; w = 2.0 * w`, code that reads
    the old one after that stops with a message. Give the new array another name. The code works
    where the new array comes first in any case, as in `w = 2.0 * w; w[1] = i`, but not where it
    comes in an `if` statement or a loop.
  - The same holds for an argument: `g(w)` stops where `g` writes into its argument, itself or
    through a closure or a function `f!`, and something in it puts a new array in the place of `w`.
- **`w[i] = g(9.0)`, where `g` assigns `i`, writes to the new `i` in the Julia method too.** That
  is what plain Julia and Stan code do. `a[i][j] = g(9.0)`, `a[i][j] += g(9.0)` and `a[i] .= g(9.0)`
  read `i` and `j` in the order of plain Julia, in both.
- A function can write into its argument after a statement that assigns it, as in
  `p = 0.5 * p; p[2] = q`. From then on it is the function's own variable. Stan code stopped with
  a message. It still does where the assignment is in a loop or an `if` statement.
- **A new definition of a `@deffun @juliacompat` function of a precompiled package replaces its
  Julia method.** It changed only the Stan code, without a message. A function that only has
  methods written in plain Julia keeps them. The method of another package also stays where yours
  has the same signature in Julia but other types in Stan, such as `vector` and `any_vector`. A
  package that defines a function of another package anew with the same types can't be
  precompiled, as in plain Julia.
- **A loop over a static vector (StaticArrays) sees what its body writes into the vector**, as
  with an ordinary vector: `for e in v; v[2] = 9.0; … end` gave 7 instead of 14 in one example.
- **If the body puts a new vector in the place of the entry that a loop goes through, the loop goes
  on through the old one in Stan code**, as in Julia: `for m in a[1]; a[1] = 3.0 * x; … end` gave
  19 instead of 7 in one example. If the body can also write into the old one, the loop stops with
  a message, unless the indices tell that it is another entry, as `a[i]` beside `a[i - 1]`.
- **A loop over a field of a named tuple sees what its body writes into it**, in the Julia method
  and in Stan code: `for e in p.a; p.a[2] = 0.0; … end` gave 7 instead of 5 in one example. So does
  a loop over an entry of a tuple (`p[1]`), or over `p.a[1]` where `p.a` is an array of vectors.
- **A tuple made from its own old fields has the right values in Stan code.** In
  `p = (; a = 3.0 * x, b = 0.25 * p.a)`, Stan computed `b` from the new `a`, without a message, and
  `p = (; a = p.b, b = p.a)` gave both fields the old `b`. **Check functions with such a tuple: their
  density can change.**
- **`for m in M` goes through all numbers of a matrix in Stan code**, column by column as in Julia,
  and `[f(m) for m in M]` has the shape of `M`. Both stopped with an index error. A computed
  matrix, as in `for m in x * x'`, is computed once. In a comprehension with two variables, the
  first one now changes fastest, as in Julia.
- **An array of row vectors from a function without a declared result keeps its rows in the Julia
  method.** `sum(h(x)[2] .* x')` gave 147 instead of 63 in one example, without a message, and
  `h(x)[2] * x` stopped with a `MethodError`.
- **ReactiveKernels: a row that a function without declared types gives stays a row.**
  `sum(h(M[1]) .* M[2])` gave 42 instead of 22 in NumPy code, without a message. Some functions
  of this kind stopped with "Tuple field type cannot be Union{}".
- **ReactiveKernels: a loop over the entry `a[1]` of an array of vectors sees what its body writes
  into `a`**: 10 instead of 3 in one example.
- An argument written as `(a, b)`, as in `f((a, b)) = …`, stops with a message that says what to
  write instead. It was a `MethodError` of an internal function.

## v0.2.144

- **Partial indexing in translated `@juliacompat` functions keeps every remaining
  dimension**, even for an array with more than four dimensions and no declared
  rank. For example, on a five-dimensional array, `a[i, j, k, l]` reads or writes
  the whole slice `a[i, j, k, l, :]`, as in the Julia method. ReactiveKernels
  previously received too few indices or a refusal. Regenerate translated code
  to pick up the fix.

## v0.2.143

- **Every nonempty directory on `PATH` now counts toward the compiled library's
  cache key.** StanBlocks used to skip directories containing only commands such
  as `rg` or `rm`. Two copies of `rg` used by `make/local` could produce different
  compiler flags and still select the same library. Sessions that differ only by
  missing or empty directories with absolute paths still share a build.
  **Each Stan program will compile once more** to avoid reusing an incorrect library.

## v0.2.142

- **`break` in a loop with several variables leaves the whole loop in Stan code too**, as in
  Julia. In `for j in 1:2, i in 1:3 … break … end` it left only the loop over `i`: 9 instead of 3
  in one example, without a message. If the body also wrote into the array that such a loop
  goes through, the Julia method did the same. **Check functions with such a `break`: their
  value can change.** Loops written inside each other stay as they are.
- **Each round of such a loop starts with new values of its variables**, also where the body
  assigns one, as in `for e in x, i in 1:2; …; e = 0.0; end`. Stan kept the assigned value for the
  rest of the inner loop, or stanc refused the code.
- **What a loop goes through is evaluated once in Stan code**, as in Julia, where the body changes
  it: `for e in v; v = 2.0 * v; … end`, `for e in f(y); y[1] = 9.0; … end` or
  `for i in 1:n; n = 1; … end`. It was evaluated again in every round: 21 instead of 7 in one
  example, without a message.
  A write by index into the array itself is still seen by later rounds, as in Julia, also in a
  loop over the entry `a[1]` of an array of vectors. Every other expression gives a value in
  both versions: in `for e in to_vector(v); v[2] = 9.0; … end`, and over `v'` or `a[1:2]`, the
  Julia method no longer sees such a write.
- **A loop or comprehension that goes through a random draw draws once.** In
  `[e - e for e in f_rng(x)]`, Stan code drew again each time that `e` was read.
- **`f.(r)` and `jbroadcasted(f, r, …)` go through all entries of a row vector in Stan code.**
  With a function of your own, they took the first entry only: 9 instead of 24 in one example,
  without a message. Built-in functions such as `exp.(r)` were right.
- **A call that leaves out a default takes the method that Julia takes.** With
  `f(a::row_vector[n])` beside `f(a::any_vector[n], b = 2.0)`, Stan code always took the method
  with the default, without a message. Now the more special method counts, and of two methods
  with the same arguments the later one. **Check functions that have such a pair.**

## v0.2.141

- **The default of an argument no longer reads the variables of the caller in Stan code.** With
  `f(s::vector[n]; y = 2.0 * sum(s))::real = begin y + sum(s) end`, a call `f(x)` from a function
  with a variable `s` computed `y` from that `s`: 63 instead of 9, without a message. If the
  caller had no `s`, it stopped. The same happened to every other name in a default, also to a
  positional one that reads an omitted argument before it (`f(s, a = sum(s), b = 10.0 * a)`).
  **Check models that call such functions: their density can change.**
  - A default now reads the arguments before it, keywords included, and their sizes:
    `f(x::vector[n]; total = sum(x), mean = total / n)`. The Julia method knows the sizes too.
    It stopped, or read a constant `n` of the module.
  - Every other name is looked up in the module that defines the function. A name that isn't
    there stops with a message, and so does a number of the module, as in a body.
- **A name in an `@inline` function that its module defines is that of the module**, also where the
  caller has a variable of that name. A function that relied on the variable has to take it as an
  argument now. An example is `x * beta`, because `beta` is also a function of Stan.
- **A closure in a default or in an `@inline` function can read the arguments of that function**,
  as in `f(s, h = z -> z * sum(s))`. stanc refused the code. A name in it that the module defines
  is that of the module, and no longer that of the function that receives the closure. And a
  closure can call a function such as `sum` where the caller has a variable of that name.
- **An argument that is a random draw is drawn once**, as in Julia. If an `@inline` function or a
  default read `u` twice, `f(normal_rng(0, 1))` drew twice. A call of an `_rng` function with
  keywords is a generated quantity now, like one without.
- **An `@inline` function with several statements works in the condition of a `while` loop.** The
  statements ran once before the loop instead of before each round, so the loop could run for
  ever or not at all.
- **Defaults of positional arguments and keyword arguments work together in Stan code**:
  `f(s, a = 1.0; b = 2.0)` stopped, or took a `b` of the caller.
- **A loop variable in a `@deffun` body is a new variable in Stan code too**, as in Julia.
  `e = 5.0; for e in x …; end` overwrote the outer `e`, or stanc refused the code. This holds for
  comprehensions as well.
- **A `@deffun` function can have the name of a piece of Julia's syntax**: `kw`, `call`, `ref`,
  `block`, `vect` and others. Calls of them stopped, and `vect(x)` came out as `[x]'` without a
  message.

## v0.2.140

- **A row vector stays one in the Julia method of a `@juliacompat` function** where it
  passes through a function without a declared result, comes out of an array of row vectors
  that a function returned, or is a row of a declared array of matrices with two array dimensions.
  It became a plain vector: `sum(h(M[1]) .* M[2])` gave 42 instead of 22 for
  `M = [1 2; 3 4]` and `h(r) = begin 2.0 * r end`, and `h(M[1]) * x` stopped. If you call
  such a function yourself, you still get plain vectors. Four limits:
  - Declare an array of matrices that a function returned (`A::matrix[2, k, k] = f(x)`)
    before you read a row of one.
  - A row of a `real[m, n]` array that a function without a declared result gives counts as a
    row vector in Julia. If you pass it to a function with several methods, one of them for
    `real[n]`, declare it first (`b::real[n] = g(a)`). Otherwise another method can be used, or
    the call stops.
  - A method written in plain Julia, without `@deffun`, is not used by other `@juliacompat`
    functions where the `@deffun` one it replaces or refines can take or return a row.
  - A function written in plain Julia gets such a row as a `transpose`, as it got `M[1]` before.
- **A row vector goes to the method that Stan takes.** The Julia method took it for a
  matrix. With `f(x::matrix[m, n])::real = begin sum(x) end` beside `f(x::row_vector[n])::real
  = begin 2.0 * sum(x) end` or an `f(x)` without a declared argument, `f(M[2])` gave 7
  instead of 14. The same holds for a call that leaves out an argument with a default. Two
  calls can give another value than before:
  - A plain vector passed beside a row counts as a column, and no longer goes to a method for
    two row vectors if another one takes a column. If it is a row, declare the argument that
    holds it as `row_vector[n]`, or use `to_row_vector`.
  - Where one method takes a matrix and another a `vector[n]` or `real[n]`, a row goes to the
    second one. Stan refuses such a call.
- **A row vector passed to an `any_vector[n]` or `anything[n]` argument stays a row in the Julia
  method**, as in Stan. A call with a row of a matrix stopped, and a keyword argument got a
  plain vector where the row came from another function: `sum(x .* s)` gave 10 instead of 18.
- **A default that reads another argument follows the rules of the body in the Julia method.**
  Plain Julia evaluated it: `f(x::vector[n]; a = exp(x))` stopped, and `r = M[2]` gave one number
  of `M` instead of its second row. Other defaults change with it, to what they are in a body:
  `P = inv(M)` and `P::Matrix{Float64} = inv(M)` invert each entry and not the matrix, a list
  (`v = [x[1], 2.0]`) is a static vector, and an assignment inside a default copies. An index
  beyond the rows of a matrix can stop, as in `a::Float64 = 2.0 * M[3]`. Two kinds of defaults
  are still plain Julia:
  - The default of a positional argument that you leave out in a call of your own.
  - A default that a body refuses, that defines a named function or has a `do` block, or whose
    value would not have the Julia type of its argument (`a::Float64 = M[1]`). A row is a plain
    vector in these, also one that you pass yourself. The last kind can be evaluated twice.
- **ReactiveKernels refuses defaults like `v = 2.0 * x` or `v = g(x)` in C++**, which it
  translated before, where `v` is an array. It refuses the same line in the body of a function
  with keywords. `v = 2.0 .* x` translates, and JAX takes all of them.
- **The argument of a closure is its own in the Julia method**, also when the function has an
  argument of the same name. `g = x -> x[2] * v; g(M)` in a function of `x::vector[k]` read
  one number of `M` instead of its second row.
- **`.+=`, `.*=` and the other dotted updates change no other local in the Julia method.**
  After `q = r`, `r .+= 1.0` changed `q` as well, and after `out = x`, `out .+= 1.0` changed the
  caller's array.
- **StanBlocks is tested with ReactiveKernels 0.2.341.** Versions 0.2.316 to 0.2.340 refuse a
  `@juliacompat` function that branches on the type of what a function it is given returns;
  use 0.2.341 or newer for those. The lowest supported version stays 0.2.291.

## v0.2.139

- **A loop over an array of vectors goes through its vectors in Stan.** `for v in out`,
  `enumerate(out)`, `zip(out, …)` and `[v[1] for v in out]` ran to the count of all numbers in
  `out`, and the model stopped with "index out of range". The same holds for arrays of row
  vectors and of matrices.
- **A loop over an array of matrices goes through its matrices in Julia.** It went through
  the single numbers, without a message: `for M in out` over two 2 × 2 matrices had 8 rounds.
  A loop over a `vector[m, n, k]` goes through its `m` entries, not through the `m * n` vectors.
- **A loop that writes into the array it goes through gives Stan's value in Julia.** Each round
  has a copy of its vector. In `for e in a; a[2, 1] = 9.0; s += e[1]; end`, the write changed
  `e` as well. So did a write into `e` itself in `for (i, e) in enumerate(a)`, in `zip` and in
  `for e in a, i in 1:n`, which changed `a`. The same holds for the NumPy code that prepares
  data for ReactiveKernels.
- **ReactiveKernels translations refuse a loop over an array of matrices.** The NumPy code
  counted its numbers. The message says what to write instead.

## v0.2.138

- **An assignment copies in the ReactiveKernels translation of `@juliacompat` functions,
  as it does in Stan.** After `e = v`, a write to `e[1]` changed `v[1]` in JAX as well,
  without a message, and so did a write to `v[1]` for `e[1]`. The same happened with
  `r = v'`, with an array stored in a tuple or in `[v, w]`, with one read from a tuple, and
  with a value a loop carries over (`old = new`).
- **Bodies that were refused because of it can be translated now**, such as
  `e = x; e[1] = 5.0` with an argument `x`, and `e = c ? v : w; e[1] = 5.0`.
- **ReactiveKernels 0.2.291 or later is required.** Before that version, the NumPy code that
  prepares data did not copy a slice: after `h = y[1:2]`, a write to `y[1]` changed `h[1]`.
- **What a local function hands back is a copy in the Julia version too,** also where it is
  called under a second name or passed to another function. After `g = i -> v; e = g(1)`, a
  write to `e[1]` changed `v[1]`, and Julia gave another number than Stan.

## v0.2.137

- **Loading StanBlocks no longer discards compiled code that asks a function for its
  name.** One method was left out in 0.2.132: `nameof` of the function that a `@deffun`
  with keyword arguments defines its body on. It matched `nameof(f)` in every package where
  Julia knows only that `f` is a function. Generated Stan programs, messages and
  descriptors are unchanged.

## v0.2.136

- **ReactiveKernels translates `@juliacompat` functions that index with fewer or more
  indices than dimensions to the values Stan gives.** `sum(M[2])` of a matrix used one
  number of it in JAX, without a message, and so did `M[1:1]`, `L[end]` and `out[i][j]` of
  `out::vector[n, k]`. Writes such as `L[1] = x'`, `L[1] += x'` and `out[i] = x` stopped with
  an error, and `L[1] .= 1.0` changed one number instead of the row.
- **Row vectors are rows in that translation too**, whether they are read from a matrix,
  declared, or returned by another function. In JAX, `append_row(M[1, :], M[2, :])` gave one
  long vector, `M[1] * x` multiplied `x` by one number of `M`, and `M[1, :] * x` stopped with
  an error.
- **A helper with a `row_vector[k]` argument can be given a row of a matrix there.**
  `h(M[2])` stopped with an error in JAX.
- **`num_elements` can be translated again.** ReactiveKernels refused it since 0.2.135.
- **`r += s` of two row vectors stays a row vector in the Julia method** where one of them
  comes from an `x'`. It became a matrix with one row, so `r * x` gave a vector with one
  entry instead of a number.
- **What the translation cannot tell, it refuses.** JAX holds an array of vectors as a
  matrix, while `A[1]` is a row of one and a vector of the other. Where a function body does
  not show which of the two `A` is, JAX translation stops and says what to write: a local
  with a declared type such as `A::vector[n, k] = f(x)`, or `to_vector(A[i])` in a function
  that does not declare its argument. It also stops at a loop over the entries of such an
  array, at a call that would select a method for matrices, and at a tuple that holds such
  an array and is passed to a function that does not declare its argument.
- **Blocks that declare a variable of the same name have separate variables in JAX**, as in
  Stan. The type declared in one block was applied in the others.
- *Functions with a declared `row_vector` argument or result can no longer be called with
  rows in C++ code from ReactiveKernels, which has no row vectors. It says so.*
- *An array made by `rep_array(x, n)` from a vector `x` still does not work in JAX:
  ReactiveKernels fills it with single numbers. If `n` is the length of `x`, the values are
  wrong without a message.*

## v0.2.135

- **The Julia method of a `@juliacompat` function reads and writes with fewer indices as
  Stan does.** `M[2]` of a matrix is its row 2, and `out[1]` of `real[n, k]` is an array.
  Julia took one index as a linear one and gave a single number, without a message. Stan
  code can use `M[2]` of a matrix now as well.
- **A typed local such as `out::vector[n, k]` holds `n` vectors in the Julia method**, as in
  Stan. It was a matrix, so `out[i] = x` stopped with an error, `out[i]` read one number,
  and the function returned a matrix. *Code that calls such a function from Julia now gets
  a vector of vectors.*
- **Nested writes such as `out[1][2] = v`, `out[1][1:2] .= w` and `out .= 0.0` work for
  arrays of vectors**, also where the entries have a known size or are part of a nested
  array. Some stopped with an error, and `out[1][2, 1] = v` changed another entry.
- **`M[1, idx]` with an array of indices is a row, also where `M` is a local without a
  declared type** whose value is seen to be a matrix, such as `2.0 * A`.
  `append_row(M[1, idx], M[2, idx])` gave one long vector.
- **After `M = f(x)`, the Julia method does not know whether `M` is a matrix or a `real`
  array.** `M[1, idx]` is an array then, and `M[1]` is a row. Declare the type of `M` for the
  other one.
- **`x'` is a row in the Julia method, and so is what is computed from it**, such as
  `exp(x')` or `x' * M + r + a`. These were matrices with one row, and a sum of three
  terms stopped with an error where one of them was a number. *A function that declares a
  `row_vector` result always gives Julia code a plain vector now, also for `x'`; without a
  declared result type, such a row stays an adjoint.*
- **`num_elements` and `length` of an array of vectors count the entries of its vectors**,
  as in Stan, and `dims` gives the length of these vectors as well. Stan code can use
  `num_elements` and `length` of such an array in a larger expression now.
- **Assigning a vector of another length to an entry of an array of vectors stops with an
  error**, as in Stan. An entry of length 0 can still get any length.
- **`(; a, b) = p` copies in the Julia method where the function writes into `a` or `b`**, as
  `(a, b) = p` does. A write changed the caller's `p`. The same holds for `a = p.a` of a
  struct, and for writes such as `q.a[1] = 0.0` after `q = (; a=x)`.
- **A function bound by a tuple or a loop, as in `(g, s) = (y -> 2y, 1.0)`, is the one that
  `g(x)` calls.** The Julia method looked for a `g` in the module instead. After
  `(m, sd) = p`, `sd(x)` is therefore no longer the built-in function, as after `sd = 2.0`.

## v0.2.134

- **A compiled Stan program is found again when `PATH` differs only in folders that hold
  nothing a build could run.** The key of a compiled program held the whole text, so a
  session with a folder of its own in `PATH` compiled every program once more. Folders that
  are missing or empty no longer count, nor do those that hold only an `rm` or the helpers
  some coding agents put there. *Every key changes with this version, so each program is
  compiled one more time.*
- **The number of parallel jobs, `-j4` in `MAKEFLAGS` or `make_args`, no longer counts.**
- **A setting too long to be a file name, such as a long `LDFLAGS`, no longer stops a build.**
- **Further settings that can change a build are part of the key:** variables that start
  with `CXXFLAGS_`, `CPPFLAGS_`, `LDFLAGS_`, `LDLIBS_` or `OPENCL`, the library paths of Stan
  Math such as `EIGEN` and `BOOST`, the search lists of the compiler such as `CPATH`,
  `GNUMAKEFLAGS`, `MAKEFILES`, `BS_ROOT`, and the file that `BASH_ENV` names. A change in
  one of them could reuse a program built without it.
- **`stick_simplex_include` never leaves a moment without its file.** On Julia 1.10 and 1.11
  it removed the old file before the new one was in place. A folder at that path was
  deleted with its contents; now the call stops with an error.
- **More tuple assignments whose order decides the result are refused in `@juliacompat`
  functions**, as in Stan: `(v[i], v[j]) = …` and `(k[1], v[k[1]]) = …`. The entry for
  0.2.133 said so already, but only names were checked, not indexed places.
- **The PosteriorDB dashboard shows a failed check as FAIL.** It showed "-", as if the check
  had not run, because each request forgot the failures of the one before. A recheck of the
  failed ones now finds them, and goes on after one that fails again. *The results are
  stored in another place, so every check shows as not run once after the update.*

## v0.2.133

- **`stan_execute(d, :predict; draws)` returns a matrix whenever `draws` is a matrix or a
  list of draws**, and so does `:pointwise_loglik`. For a matrix with one column, or a list
  with one draw, it returned a vector. One parameter vector still gives a vector. *Code that
  passes one column and expects a vector needs `vec`.*
- **`seed` can hold one seed per draw** in `stan_execute`. Each draw then has a random
  generator of its own, as if it were predicted by itself.
- **New: `stan_constrain_draws(target, draws; seed)`** returns the names and the values of
  all parameters, transformed parameters and generated quantities, one row per draw.
- **New: `stan_unc_names(model; order=:values)`** lists the unconstrained names in the order
  of the values. BridgeStan's order, still the default, differs from it for arrays of
  vectors or matrices and for arrays with several indices.
- **New: `stan_data_json(data; prepared)`** writes a dictionary of data, infinite values
  included. `prepared=true` is for data that `StanBlocks.prepare_for_stan` returned.
- **Several indices reach into an array of vectors in `@juliacompat` functions**, as in
  Stan: `out[i, j]` is `out[i][j]`, and `out[i, j, k]` of an array of matrices is
  `out[i][j, k]`.
  - The read `out[i, 1]` gave the whole vector `out[i]` without a message, because Julia
    allows trailing ones. So `x .* out[i, 1]` multiplied by a vector instead of a number.
  - The write `out[i, j] = v` stopped with a `MethodError`. It now works, also with ranges,
    with `+=` and the other updates, and with `.=` into one entry.
- **More assignments in `@juliacompat` functions copy, as in Stan.** Before, a later write
  to one entry, `out[1][1] = 0.0`, also changed another entry or the array it came from:
  - after `out .= w` for two arrays of vectors,
  - after `out[1:2] = rep_array(2.0 * x, 2)`, and for a `rep_array(2.0 * x, n)` that
    another function returns in a tuple,
  - in `apply!!` with a result array to reuse, where `out = rep_array(x, n)` with a vector
    changed the caller's `x`,
  - after `(out[1], s) = (x, 1.0)`, which also changed the caller's `x`.
- **A row of a declared matrix can be updated in `@juliacompat` functions.**
  `M[1, :] += M[2, :]` stopped with a `DimensionMismatch`.
- **A size assigned in a tuple inside a tuple counts in `@juliacompat` functions.** After
  `n = 2; ((n, s), c) = ((3, 1.0), 2.0)`, `rep_vector(s, n)` still had 2 entries, not 3.
- **Refused: a tuple assignment in a `@juliacompat` function that assigns a name twice, or
  also reads it on the left**, such as `(v[i], i) = (x[i], i + 1)`. Assign the parts one at
  a time. The Stan compiler refuses these too, so only the Julia version could run before.
- **A closure can read a vector that `let` takes from a tuple and `.=` fills**, as in
  `let (a, s) = (rep_vector(0.0, 2), 1.0)`. That stopped with an error.

## v0.2.132

- **Loading StanBlocks no longer discards other packages' compiled code.** It defined
  `Base.show` for its Stan types and `==` for three function-like types. Both match calls
  in every package, so Julia threw away the compiled code of any package loaded before
  StanBlocks that prints a type or compares functions, and compiled it again on next use.
  Generated Stan programs and StanBlocks' own error messages are unchanged. Text that Julia
  writes itself (the REPL, stack traces, a `MethodError`) now names a Stan type like any
  other Julia type: `StanBlocks.types.vector`, not `vector`.

## v0.2.131

Eight faults that gave a wrong density, simulation or size without a message.

- **`truncated` far out in the upper tail.** The mass between the bounds was the
  difference of two CDFs that both round to one, so the log density was `+Inf`: for
  `gamma(2, 1)` between 45 and 60, and for a lower bound alone with `neg_binomial`,
  `neg_binomial_2` and `binomial`. It is now computed from survival probabilities there.
  Where floating point holds no mass at all, the density is rejected, as the draw already
  was.
- **Log CDFs of nine families for `truncated` and censoring.** Those of `neg_binomial`,
  `neg_binomial_2`, `binomial`, `beta`, `beta_proportion`, `cauchy`, `logistic`, `gumbel`
  and `frechet` are computed for each tail by itself. For the first five, Stan's
  gradients were NaN or wrong for large shapes, also where most of the probability is, as
  with `truncated(neg_binomial_2, 300, 1e5; lower=300)`.
- **`truncated_normal` beyond its limits** uses the accurate normal tails. Its gradient was
  off by 2 in 100,000 at ten standard deviations.
- **An observed `@scan` replays a dotted read of the series.** With `tanh.(y[t-1])`,
  `y_gen` was drawn from the observed past instead of the simulated one.
- **A dotted random draw is a draw.** `normal_rng.(mu, s)` could be fixed once per run,
  shared by all cells of a plate, or read by a likelihood. It now follows the rules of
  `normal_rng(mu, s)`.
- **`stan_descriptor` follows a size that an inlined helper accumulates**, with an updating
  operator (`n += k[i]`) or by rebinding (`n = n + k[i]`) in a loop. It reported the size
  that the starting value gives.
- **A `@juliacompat` local is a copy.** After `out = x`, writing `out[1] = 0.0` changed the
  caller's array in Julia, where Stan copies. The same holds for `out[t] = state` in an
  array of vectors, for the parts of a tuple or a record, and for a write to one entry,
  `out[1][1] = 0.0`. The copy is made only if the two share memory and one of them is
  written.
- **`Base.merge` sees documented statements.** Fixing `"doc" theta ~ normal(mu, tau)` to a
  value kept its prior as a likelihood term, and a documented assignment stopped with an
  internal error. A replacement without a docstring keeps the original one.
- **A partly missing outcome needs independent entries.** It is split into its observed and
  its missing entries, which was refused for a fixed list of families only. Now every
  built-in family that couples its entries is refused, `dirichlet` included, and so is a
  user's family without a density of one entry. Define `fam_lpdf(y::real, …)` if the
  entries are independent.

## v0.2.130

- **The JAX translations of Stan's builtins load with ReactiveKernelsJAX**, the package
  ReactiveKernels has had for JAX since 0.2.286. To translate a helper that calls
  `log_sum_exp`, `lgamma`, `digamma`, `trigamma`, `lchoose`, `modified_bessel_first_kind`
  or `matrix_exp`, add the package to the environment and load it with
  `using ReactiveKernelsJAX` before `jax_source`. The source of `@juliacompat` functions
  still loads with ReactiveKernels alone, from the same versions as before, so C++ and
  FlatPPL need nothing new.

## v0.2.129

- **Dotted calls, `jmap` and `simple_reduce_sum` use a module's own function where the
  built-in of its name does not fit**, as direct calls, `reduce_sum` and the solvers do
  since 0.2.128. With an own `weighted`, `weighted.(y, b)` failed with an internal error.

## v0.2.128

- **A module's own function is used in more places where the built-in of its name does
  not fit.** With an own `weighted`, `weighted(y, b)` failed with an error about the
  likelihood combinator, and `reduce_sum(weighted, …)` emitted a program stanc rejects.
  Direct calls, and functions passed to `reduce_sum`, the ODE solvers and the algebraic
  solvers, now follow the rule other calls have. `weighted(normal(mu, s), w)` is still the
  combinator, and a call that fits neither names both.

## v0.2.127

- **A type with two pairs of brackets is refused**, naming the spelling to use:
  `vector[n][m]` is `vector[m, n]`, `m` vectors of length `n`. The last pair used to
  replace the first without an error, so `z::vector[n][m]` declared `vector[m] z`.
  This covers the arguments, result and locals of a `@deffun`, the arguments of
  `@slic f(...)` and declarations in a model.
- **`reduce_sum` accepts records that agree in their components.** Calling one partial
  sum with `(; a, b)` and `(; b, a)`, or two methods with `(; a, b), c` and
  `a, (; b, c)`, declared the generated `reduce_sum_reconstruct_…` twice, which stanc
  rejects. The second is now called `reduce_sum_reconstruct__2_…`. Models without such a
  clash are unchanged.

## v0.2.126

- **An integer power is a real**, as Stan's `^` is, with the value Julia gives.
  `h = k^2` declares a `real`; it declared an `int`, which stanc rejects. A size,
  index, range bound, integer local or `::int` result made from it is refused at
  trace time, naming `k * k`.
- **`k % m` on integers** compiles to Stan's `%`, which keeps the dividend's sign
  as Julia's does.
- **`z .= s` with a scalar `s` fills a vector, matrix or array**, as in Julia. It
  assigned the scalar to the container, which stanc rejects.
- **`plate(1:n) do i` and `plate(eachindex(x)) do i`** bind the cell index, like
  `@plate for i in 1:n`. The range may stand beside other iterables of its length.
- **A `return` of a call that matches no method of a `@deffun`** is refused at
  trace time, naming the call. It was emitted, and stanc reported the function as
  undeclared.

## v0.2.125

- **Methods that differ only in a record can be called in one model.** Stan does
  not see a record's field names, and sees a one-component record as its
  component. So `f(x::ntup)` and `f(x::vector)`, or one method called with
  `(; a)` and `(; b)`, were declared twice with one signature, which stanc
  rejects. The second one collected is now called `f__2`, with its companions
  (`f__2_lpdf`, `f__2_rng`). Models without such a clash are unchanged.
- **`reduce_sum` calls the right function** when two modules define a partial sum
  with the same name. It used the first module's name for both.

## v0.2.124

- **`/` on a negated integer, `abs(k)`, `prod(v)` or `segment(v, i, n)[j]` divides
  as in Julia.** With `k = 3`, `-k / 2` gave `-1` instead of `-1.5`, without a
  warning: these integers were typed `real`, so v0.2.35's promotion skipped them
  and Stan truncated. They are typed `int` now, so `h = -k` declares an `int`, and
  a `@deffun` local that starts as `-k` can no longer take a real value (start it
  from `-1.0 * k`).
- **A real range bound, index, size or `::int` result fails at trace time.**
  `for j in 1:(n / m)`, `x[n / m]`, `x[1:(n / m)]`, a `@deffun` local
  `z::vector[n / m]`, `rep_vector(v, n / m)` and `return n / m` from an `::int`
  function reached stanc, which refused the generated program. The error now names
  the expression and `÷`, as v0.2.35 already did for declared parameter sizes and
  `int` locals.

## v0.2.123

- **A record with one component compiles.** `NamedTuple` data with one field, a
  one-element `Tuple` and a one-column table were declared `tuple(vector[n]) df;`.
  Stan has no tuple of one, so stanc rejected the program. Stan now sees the
  component itself, in the declaration and in the JSON data, and the model still
  reads `df.age` or `t[1]`. The same holds for one-component `@deffun` arguments
  and return values, locals and plate cells. `stan_interface` marks such an
  input with the new `"encoding": "field"`.
- **A helper can size a local from a one-field `@usertype`.** The local was
  declared `vector[dims(x.1)[1]]`, which reads a field Stan does not have.

## v0.2.122

- **Data and variables may be called `y_n` beside a vector `y`.** StanBlocks
  declares the length of `y` as `y_n` (and the sizes of a matrix `x` as `x_m`
  and `x_n`). Trials `y_n` beside successes `y` were refused as two bindings of
  one data variable, and a parameter or local called `y_n` gave a program stanc
  rejects. The generated size is now `y_n_1` when the model binds or writes
  `y_n` itself. Models without such a name are unchanged.
- **A scalar `y_n` you bind stays yours when it equals `length(y)`.** The two
  shared one variable, so rebinding `y` on a traced model silently replaced your
  `y_n`, even one given in the same call. It is now a required input of its own.
  Code that relied on `y_n` following `y` has to rebind both.

## v0.2.121

- **A bound given as a keyword keeps its parameter in the model.** In
  `y ~ normal(mu, 1; lower=a)`, a parameter `a` that only the bound reads
  moved to generated quantities while the model block still read it, so stanc
  rejected the program. `truncated(normal(mu, 1), a, Inf)` was already right.
- **A size inferred from a forwarded one-dimensional token is valid Stan.** A
  vararg function that passes `int[n]` on (`f(args...) = g(args...)`) declared
  its locals with the size `args1.1`; Stan passes such a token as a plain
  `int`, and the size now reads that.
- **`f(; x)` keeps its keyword in an `@inline` body and a `laplace_marginal`
  block.** Replacing the argument or latent `x` replaced the keyword's name too.
- **A `laplace_marginal` block can read its latent in a dotted call.**
  `y ~ gamma(exp.(X * u), 2.0)` failed with "Could not find u", because generated
  quantities did not put the latent in place of `u` there.

## v0.2.120

- **Observed `@scan` recurrences can start with a slice or a setup plate.**
  For a series of length `T`, a joint `y[1:p] ~ multi_normal(mu, S)` contributes
  one setup log density and `T-p` conditional log densities. Independent
  observations keep one entry per step. The likelihood uses the observed
  history. The full `y_gen` trajectory uses its own earlier draws. The same
  rules apply per column or ragged group inside a plate.
- **A scan inside a plate accepts both setup forms for latent states.**
  Each setup fills its subject's storage directly, before the recurrence.
  The setup plate adds no extra dimension to the state.

## v0.2.119

- **A `@scan` setup can fill a slice or run a `@plate for`.** Before the
  recurrence, `x[1:p] ~ multi_normal(mu, Sigma)` or
  `x[1:p] ~ normal(0, s0)` fills the first `p` steps in one statement, and
  `@plate for i in 1:p … x[i] ~ … end` fills them cell by cell, with `=` fills
  and locals as in any plate. Both emit that statement or loop before the
  recurrence's loop. A bound is a literal or a data int. Coverage, the loop's
  start (now also when it is a data-int expression such as `p + 1`) and lags
  are checked as for literal setups. Each setup statement keeps its own
  support (`x[1:p] ~ exponential(1)` before an unbounded recurrence). A
  slice's draw whose leading axis has the slice's length supplies one step per
  entry; any other draw is one step, repeated over the slice. Previously only
  literal-index setups (`x[1] ~ …`) were accepted. An observed array that the
  scan reads back, and a scan nested in another loop, still take literal-index
  setups; their refusals now say so.
- **Gathering whole matrices by an int array has a type.** `L[idx]` on an array
  of matrices, such as a plate's collected `cholesky_factor_corr` cells, is an
  `array[N] <cell type>` for `N` indices, as in Stan. This works for a bound
  value, a plate positional (`plate(L[idx]; …)`), a gather of a gather
  (`L[idx[g]]`) and a range (`L[1:2]`). Previously each form failed with
  "tracetype not defined".
- **A `@deffun` result counted off a parameter argument is sized by data.**
  When a function's result size counts an argument's elements or rows or
  columns (a value comprehension `[f(xi) for xi in x]` or over
  `EachCol(X)`, `rep_vector(0, length(x))`), the caller now declares the
  result with the argument's declared sizes (`K` for a `vector[K]` parameter,
  `K * J` for the elements of a `matrix[K, J]`). Previously it declared
  `num_elements(theta)` or `cols(A)`, which Stan rejects in
  `transformed parameters`. A data argument's result is spelled the same way
  (`x_n` rather than `num_elements(x)`).

## v0.2.118

- **A `@juliacompat` result can fill a caller's array.** A method whose result
  is a local bound once, at the top of its body, by `rep_vector`, `rep_array`
  or `rep_matrix` of a number, and returned as that local, now also has a
  `MutatingFunctions.apply!!(cache, f, args...)` method. That method runs the
  same body with the fill writing into `cache` rather than a new array. A
  caller that owns storage across calls, such as ReactiveKernels' non-allocating
  preparation of a recipe whose operation is the method, uses it to reuse one
  array instead of allocating on each call. The values match the ordinary
  call, including the fill value in every entry the body leaves untouched. The
  method fills `cache` only when it has the result's element type, dimensions
  and size and shares no memory with an argument. Otherwise it returns the
  ordinary result. A size known when the method compiles still gives a static
  array. Calling the method itself still returns a new array. StanBlocks now
  depends on MutatingFunctions.jl.

## v0.2.117

- **`return_type_of` sees new definitions as soon as `slic_eval` returns.**
  The publishing function and tasks started earlier can query the result type
  and shape immediately. Previously a query could fail to infer the type or
  report that a declared keyword was unknown.

## v0.2.116

- **Dirichlet stick breaking now takes linear work per simplex.** The log
  transform and density each sum the concentrations from right to left once.
  An array with a shared concentration vector reuses those sums across its
  elements. `stick_simplex_stan()` and `stick_simplex_include()` include the
  same helper definitions as generated models. The stick coordinates, scales
  and Jacobian are unchanged.

## v0.2.115

- **A name bound to a function is that function.** `h = square` at model scope
  or in a `@deffun` body now makes `h` call `square`: directly (`h(x)`), passed
  on (`apply1(h, x)`) and captured by a closure (`v -> a * h(v)`).
  Previously the binding took the path of a Stan value, which lost the function
  and declared a variable Stan cannot hold, so each form failed to transpile
  (`non-boolean (Missing) used in boolean context`, or "`tracetype` not defined
  for (::vector)::anything!"). It now binds the function the way a closure
  binding (`f = v -> …`) already did, and emits no Stan statement. Binding the
  name to another function later is refused with an error that names it.
- **A `@deffun` local may bind an `if` expression.** `m = if a < b; a; else b
  end`, with `elseif` branches, statements before a branch's value, nested `if`s
  and typed bindings (`p::real = if …`), binds the value of the branch that
  runs, as in Julia. Stan has no `if` expression, so the compiler assigns `m` at
  the end of every branch and declares it before the `if`. Previously the
  form failed with "tracetype not defined for m = if(...)". An `if` without an
  `else`, an empty branch or a branch ending in a loop has no value and is
  refused when the `@deffun` is defined. The ternary `cond ? a : b` is
  unchanged.

## v0.2.114

- **Julia `matrix_exp` preserves slow decay alongside much faster rates.**
  In `@deffun @juliacompat` helpers, scaling a matrix with widely separated
  rates could make a decaying component appear constant. Dense and static
  matrices now keep small changes separate from the identity during squaring.

## v0.2.113

- **A submodel's own `maybecv` data is declared under its call's left-hand
  side.** `sub = @slic (; z = maybecv(:z, zdat)) begin … end` embedded as
  `s ~ sub(; mu)` failed in `backward!` with `KeyError: key :z not found`:
  `maybecv` returns a `StanExpr`, and a submodel treated every `StanExpr` as a
  keyword expression passed in by its caller, so its own marked data was never
  declared. It is now declared as `s_z`, like the submodel's plain data,
  with its likelihood moved to the `s_z_likelihood` / `s_z_gen` twins and no
  `:fit` operation. Two instances declare `a_z` and `b_z`. A caller's own
  `maybecv` data passed as a keyword (`s ~ sub(; mu, z)`) keeps its name
  (todo `05jxwk8`).
- **Reading the left-hand side of a submodel call with no `return` names the
  cause.** `hh ~ sub()` binds nothing when `sub` has no `return`
  (stanblocks-use §3, Form B), and reading `hh` said only `Could not find hh in
  model, builtin, Main or Main!`. It now names the call, the submodel, a bare
  final value that is not a return, and the fix (`return <value>`, or the
  flattened name `hh_<name>`). Flattened names and an unread left-hand side
  are unchanged (todo `12ehr96`).
- **A bound vector observation's predictive twin names a missing sized RNG
  overload.** For `y ~ foo(mu)` with a vector `y`, `y_gen` draws
  `foo_rng(vector[n], mu)`. Without an overload for that call, emission failed
  with the internal `tracetype not defined for y_gen::anything = …`. The error
  now names the call it built, the `@deffun foo_rng(vector[n], …)::vector[n]`
  overload to add, and the bare token slot (`vector[n]`, not
  `name::vector[n]`), as the re-draw and ragged paths already did (todo
  `0nhfoxq`).
- **Probability calls use commas in StanBlocks.** Writing
  `normal_lpdf(y | mu, s)` in a `@deffun` or `@slic` body now reports the
  corrected call `normal_lpdf(y, mu, s)` before Stan code generation.
  StanBlocks supplies the `|` in the generated Stan (todo `1s0hp4w`).

## v0.2.112

- Model producers can declare dependencies between data columns with
  `SlicModel(body, data, mod; derived = (; z_x = :x))`. Rebinding `x` alone
  now errors because it would leave `z_x` stale, even if the program also
  reads `x` for a row count. Supply the recomputed columns together with
  their source, or replace a derived column on its own. Declarations survive
  `Base.merge`, tracing and subsequent rebinds.
- Rebinding an unread name now raises an error when tracing a `SlicModel`
  or immediately on a traced `StanModel`. This includes data keywords to
  `stan_execute(d, :instantiate; …)`. Construction data may still contain
  unused names. Late binding, submodel inputs and partly missing series
  used by observed scans retain their existing behavior.

## v0.2.111

- **Row vectors keep Stan's orientation in `@juliacompat` methods and in
  `stan_descriptor`** (todo `1xk2in0`). A Julia vector has no orientation, so
  inside a `@juliacompat` method's Julia body `A[i, :]`, `row(A, i)`,
  `to_row_vector(x)` and `row_vector` arguments used to act as columns:
  - `append_row(A[1, :], A[2, :])` concatenated them;
  - `rep_matrix(r, k)` repeated columns;
  - `A[1, :] * theta`, `v * r` and `r * B` raised errors;
  - `cols(r)` returned 1 and `X .+ r` added `r` down the columns;
  - the `rows_`/`columns_` dot products of vectors and of row vectors had no
    Julia method.

  These are now held as rows (the `transpose` of their entries) in the body,
  and so are `rep_row_vector`, typed `row_vector` locals, `columns_*` results
  and another helper's declared `row_vector` result. Julia's `*`, `vcat`,
  `hcat`, `repeat` and broadcasting then give Stan's results. Outer products
  still work, because there is no general `Vector * Vector = dot` rule.

  Callers still receive row results as plain vectors, and arguments are left
  unmodified. ReactiveKernels' recorded source keeps plain vectors.

  `stan_descriptor` now evaluates every traced `row_vector` expression as a
  row, not only `rep_matrix`'s argument as in 0.2.103. Bounds and sizes
  computed from `X[1, :] * w`, `cols(X[1, :])`, `append_row` of rows,
  `rows_dot_product` of rows or an outer product now match the compiled
  program, and they evaluate in Julia rather than natively.

  Known gaps: a helper without a declared `row_vector` result hands a calling
  helper a plain vector, and arrays of row vectors are not held as rows.

## v0.2.110

- **`stan_descriptor` and `StanModel` display omit `:fit` whenever any input or
  observation carries `maybecv`.** `maybecv` builds a program for population /
  leave-group-out prediction or scoring given an earlier fit's draws, never for
  fitting (snag `stanblocks-use-3-5eb79cd7`, design decision `0ixbb9d`).
  Previously, `_derive_operations` checked only whether at least one parameter
  and one unmarked likelihood reached `model`, so a multi-response model with
  one response marked `maybecv(:z, z)` or `maybecv(:z)` and another bound still
  advertised `:fit`. Every `maybecv`-marked program now omits `:fit` — across
  valued top-level, plate-cell, submodel, and values-free marks, including
  after re-binding — and `stan_operation(d, :fit)` / `stan_execute(d, :fit)`
  fail closed with a message pointing to response omission. Emitted Stan
  (`stan_code`), `:transpile`, `:instantiate`, `:predict`, and
  `:pointwise_loglik` are unchanged.

## v0.2.109

- **Unary `-` and `+` trace for matrices.** `N = -(a * A)`, `+(a * A)`, dotted
  `.-(a * A)` / `.+(a * A)`, and the same forms inside `@plate for` / `plate`
  cells and `@deffun` helpers now transpile to `matrix[m, n]` (snag
  `unary-minus-of-a-dd8ffd08`). The one-argument arithmetic signatures in
  `src/slic_stan/builtin.jl` covered `real`, `vector` and `row_vector`, but not
  `matrix`, so unary negation or plus of a matrix failed at trace time with
  `tracetype not defined for (-::matrix)!`. Constrained square matrices
  (`cov_matrix`, `corr_matrix`, `cholesky_factor_cov`, `cholesky_factor_corr`)
  and stochastic matrices (`row_stochastic_matrix`, `column_stochastic_matrix`)
  also trace through the same `(matrix[m,n],) => matrix[m,n]` row to an
  unconstrained `matrix`, matching Stan's native unary operators.

## v0.2.108

- **A closure may capture a variable whose name the function it is passed to
  also uses.** The captures of a closure become parameters of the Stan function
  that receives it, and they kept the model's names there. A captured `a` passed
  to `f(g, a::real, x)`, a captured `n` passed to `f(g, x::vector[n])`, or one
  named like a local, a loop variable or a called function gave a duplicate
  parameter or a redeclared variable: `stan_code` succeeded and stanc refused
  the program (snag `closure-capture-cc03b368`). Such a capture now gets another
  name in that function (`a_1`), at every function the closure is handed on to,
  and in the functions of dotted calls, `reduce_sum`, value families and
  `sequential_marginalize`. Every other capture keeps its name, and a variable
  that several closures capture is still one parameter.

  The same change makes these programs correct:
  - Two variables that share a name, such as a model's `s` and a submodel's
    `s`, captured by two closures of one call, are two parameters. They were
    merged into one.
  - A closure written in a submodel may capture the submodel's variables.
  - A closure may capture another closure, also as a solver's right-hand side,
    and a function may pass on a closure that calls the one it received.
  - A captured `w::vector[n]` keeps its own length in a function with an `n` of
    its own. A local that held `g(x)` was declared with the function's `n`, so
    Stan stopped with a size mismatch when the two differed.
  - A typed local such as `out::vector[n] = g(x)` accepts a result sized by a
    capture. Stan compares the two lengths when it runs. Before, the program was
    refused unless both sizes happened to have the same name.

## v0.2.107

- **`stanc_check` works before anything was built on a host.** BridgeStan's
  sources are installed on first use, and they do not contain `stanc`: make
  downloads it for the first model build. `stanc_check` did neither, so until
  a model had been built it failed with "BridgeStan not loaded and STANC_PATH
  not set". It now installs the sources and makes `stanc` as the first build
  does, under the same locks. `STANC_PATH`, then `BRIDGESTAN`, still come
  first. If the BridgeStan tree has no `stanc` and may not be written, the
  error names the tree and both variables.
- **`stanc_check` waits for the compiler's output.** It read the output
  without waiting for its copy, so a compiler that exits at once could be
  reported with an empty `output`.

## v0.2.106

- **An integer array may share one scalar `ordered_logistic` predictor.**
  `y ~ ordered_logistic(0, c)` with `y::int[n]`, an intercept-only ordinal
  model, or `ordered_logistic(eta, c)` with a scalar `eta`, now compiles. It
  failed to transpile (`tracetype not defined for y_gen …
  ordered_logistic_rng(::array[] tokenof, ::int, ::vector)`). Stan takes a
  scalar predictor only beside a scalar outcome, so the density, the pointwise
  `y_likelihood` (one entry per observation) and the sized draw each gain an
  overload that repeats the predictor over the observations. The same overloads
  serve a ragged observation, `weighted(ordered_logistic, w, eta, c)` and a
  prior-only `z::int[n] ~ ordered_logistic(eta, c)`. Programs with a vector
  predictor or a scalar outcome are unchanged (snag
  `transpiling-a-br-4ceb7247`).

## v0.2.105

- **A keyword of an `@deffun` may hold a function beside other keywords.**
  `two_kw(x; f = v -> s * v, a = 2.0)` and an omitted default such as
  `default_kw(x::vector[n]; f = same, a::real = 1.0)` now transpile, as they did
  when the function was the only keyword, and a helper can tell the two apart
  with `::typeof(same)`. Before, the closure stopped with `MethodError:
  kwcall(…, ::typeof(fetch_data!), …) is ambiguous`, and the default with
  `tracetype not defined for (::real)::anything` (snag
  `function-valued-3d11a3cb`). A closure that one helper hands another by
  keyword works too; that failed even as the single keyword.
  - **Each keyword is a parameter of the emitted function.** Several keywords
    travelled as one Stan tuple, which cannot hold a function; now
    `kwcall_f(tuple(real, real) kw, vector x)` is `kwcall2_f(real a, real b,
    vector x)`, in declaration order. The number keeps methods with different
    keyword counts apart. Programs whose functions have at most one keyword are
    unchanged.
  - **Annotations apply however many keywords there are.** The tuple dropped
    them: the `m` of `b::vector[m]` was unbound in the body, and `a::real` took
    a vector, which is now refused as it is for a single keyword or a positional
    argument. Likewise a body that writes into a keyword (`w[1] = 0.0`) is
    refused, naming the local copy to make; rebinding one (`a = a + 1.0`) works.
  - **`stan_descriptor` resolves a size computed by such a helper.** It stopped
    with "`a` is neither a data input nor a transformed-data value".

## v0.2.104

- **StanBlocks accepts ReactiveKernels 0.2.** The `[compat]` bound of the
  ReactiveKernels weak dependency is now `"0.1.175, 0.2"`, so an environment
  that holds StanBlocks with ReactiveKernels 0.2.0 resolves. The floor is
  unchanged. Before, every environment that also loaded ReactiveKernels 0.2
  was refused at resolve time (snag `stanblocks-compa-46d04775`). The
  ReactiveKernels extension itself is unchanged; its integration tests now
  run on ReactiveKernels 0.2.0: `test/reactivekernels/Project.toml` pins
  `751c3041`, OutputSignatures 0.1.9 and Treebars 0.1.16, which
  ReactiveKernels 0.2 now depends on, and declares SpecialFunctions, which
  the gamma-family item imports. That item now passes the Bessel order of
  its JAX check as an integer, as the kernel's `n::Int` declares; the
  kernels ReactiveKernels 0.2 emits check it.

## v0.2.103

- **`stan_descriptor` preserves row orientation when evaluating broadcasts.**
  Bounds and dimensions derived from `X .+ to_row_vector(w)` or `X .+ X[1, :]`
  now use the value for each column. Previously, a square matrix could silently
  give the wrong bound and unconstrained draw length, and a rectangular matrix
  could raise a dimension error. This also covers explicit `rep_matrix` calls
  with row vectors. The emitted Stan program is unchanged.

## v0.2.102

- **`stan_descriptor` resolves a size that contains a value conditional.** A
  data-only size with a ternary `cond ? a : b`, or with `a && b` / `a || b`,
  now has `dims` (and `constraint_values` for such a bound), as any other
  data-only size has. Examples are a `@deffun` result declared
  `vector[D > 0 ? D : A + B - 1]` and a model-scope `n = K > 0 ? K : N` that
  sizes a parameter. The descriptor evaluates these operators lazily, as
  Stan does: only the operands Stan evaluates run, so a branch that is not
  selected, such as `ks[1]` of an empty `ks`, is never read. Before, the
  descriptor stopped with `cannot evaluate ragged plate layout function
  'ternary'`, although the emitted program compiled and ran (snag
  `stan-descriptor-031aa848`).

## v0.2.101

- **Vectors, row vectors and matrices broadcast against one another as in
  Julia.** `.*`, `./`, `.^`, `.+` and `.-` between a `vector[m]` (a column), a
  `row_vector[n]` (a row) and a `matrix[m, n]` repeat each operand along its
  singleton axis to the common `matrix[m, n]`, in either operand order:
  `X .* v` scales every column of `X` by `v`, `X ./ rv` divides every row by
  `rv`, and `v .* transpose(w)` is the outer product. The repeated operand is
  written out with `rep_matrix` (`X .* rep_matrix(v, n)`), and `v .* rv` emits
  Stan's own outer product `v * rv`. A dotted call over such arguments expands
  the same way (`fmax.(X, v)` emits `fmax(X, rep_matrix(v, n))`). Before, each
  stopped at trace time with `tracetype not defined for (::vector .* ::row_vector)::anything!`,
  and a dotted call was refused (snag `slic-outer-produ-79489225`, todo `18g5sfz`).
  - **A scalar array is a column.** Beside a row vector or a matrix, an
    `array[] real` or `array[] int` operand of these operators now expands
    the same way after `to_vector`. Before, `ks .* rv` and `ks .+ rv` paired
    the entries one by one into a vector, a different result from Julia's
    matrix. A dotted comparison or `.÷` there is refused at trace time
    instead of being paired, and so is a scalar array beside a row vector or
    matrix in a dotted call: convert it with `to_vector` first.
  - **`.+` and `.-` trace as plain `+` and `-`**, so the undotted `X + v`
    expands too, as SLIC's `+` already broadcasts a scalar over a container.
- **`vec` flattens a matrix.** `vec(M)` emits Stan's `to_vector(M)`, which
  reads a matrix column-major as Julia's `vec` does, and `vec` of a vector or
  a row vector is a `vector`. It used to stop at trace time with
  `tracetype not defined for vec(::matrix)::anything!`.

## v0.2.100

- **A value conditional is an expression in a `@slic` model body.** The
  ternary `cond ? a : b` and the short-circuit `a && b` / `a || b` work
  wherever a value does: at model scope, in a plate cell and in a `@scan`
  step. They emit Stan's own operators, as they already did in a `@deffun`
  body, so only the selected operand is evaluated and differentiated, and the
  result type is the join of the branches. A choice that reads only data is
  computed in `transformed data`. Before, a model body refused them as control
  flow, so a scan step's scalar choice (`asked = stock[t-1] > 1.0 ? need[t] :
  0.5 * need[t]`) had no spelling inside the scan (snag
  `scan-step-local-f116f0d2`).
  - **Still refused.** Statement control flow (`if`/`elseif`, `for`, `while`,
    comprehensions) is refused as before, and the `if` message now names the
    value form. An operand that samples, assigns or returns
    (`c ? (z ~ normal(0, 1)) : 0.0`) is refused: a conditional chooses a
    value, never whether a statement runs. A lag read in either branch of a
    scan step still counts toward the scan's lag bounds, so a ternary cannot
    stand in for the scan's setup.

## v0.2.99

- **`stan_interface` writes `stanblocks-interface/2`: current output shapes
  come from BridgeStan's output metadata.** A service that runs the emitted
  program on the data of each request could not rebuild a `matrix[N, 0]`
  output: it has no coordinates, and the interface's `"dims"` are the shapes
  for the data bound at export. Version 2 names, under `"runtime_metadata"`,
  the capability a consumer reads current shapes from: the output metadata of
  the model instance BridgeStan built for that data (`StanModel.output_metadata()`
  in Python, `bs_output_metadata` / `bs_free_output_metadata` in C, format
  `bridgestan-output-metadata/1`), added in BridgeStan 2.9.1 of the
  `nsiccha/bridgestan` dogfood line (`d77bc8a`). That metadata keeps every axis,
  sizes computed in transformed data included, and lists the interface's outputs
  in the same order under the same names. `"dims"`, `"segments"`, `"groups"`,
  `"unconstrained"` and evaluated constraints keep their meaning: the export
  binding's values. An output's `"fields"` now nest as deep as the tuple (a
  record inside a record, an array of records), each component with its label,
  position `"key"`, type, size, `dims` and own `"fields"`; before, only the first
  level was written. `"source_sha256"`, the SHA-256 of `stan_code(model)`, lets a
  consumer outside Julia check that an interface belongs to the program file it
  compiles; `"program_id"` remains the descriptor `id`. A consumer must refuse a
  library or Python package without the capability rather than fall back to
  `"dims"`. The test environment takes BridgeStan.jl from that dogfood commit,
  which contains the v0.2.97 pin `361a8f9`. New items check, against libraries
  the tests build, that the metadata of each bound instance matches the
  interface and the rebound descriptor (todo `079r6ex`, design decision
  `13a06mp`).

## v0.2.98

- **A deterministic `@scan` whose steps read a parameter compiles.** A carried
  array filled with `=` (`x[1] = d[1]`, then `x[t] = x[t - 1] * (1 - p) + d[t]`)
  is a transformed parameter as soon as any step reads a parameter, also when
  its seed reads data alone; a scan over data alone is still computed once in
  transformed data. Before, a data seed put the whole scan, its declaration and
  every fill, in transformed data, where the parameter is out of scope, and
  stanc refused the program (`Identifier ... not in scope`). This held at model
  scope and in `plate(...) do` and `@plate for` cells, for scalar and vector
  steps. The forward pass qualified the array across all its fills; the
  backward pass then rebound it to the lag read `x[t - 1]`, traced between the
  data seed and the parameter step. A fill target now keeps the qualifier its
  fills give it, as a rebound inline local already did (snag
  `deterministic-sc-bcbb5d7f`).
- **Every read of a carried array inside its `@scan` takes the qualifier of all
  its fills.** The array is one Stan variable, but a lag read used to take the
  qualifier of the fills traced before it, which is the seed's. So a step-local
  that reads only a lag and data (`r = 0.5 * x[t - 1] + d[t]`) was stored once in
  transformed data, where `x` is out of scope. So was an array filled from
  another one's lag (`u[t] = v[t - 1] + d[t]`). Discovery now traces the body
  again until no carried array's qualifier rises (a scan whose seeds already
  carry it, such as any stochastic one, is traced once, as before), and the
  scratch is a loop local of the block that needs it. Activity analysis also
  reaches a fill that a recurrence reads before the statement that fills it:
  `u[t] = v[t - 1]` ahead of `v[t] = v[t - 1] * p` used to move `v` to
  generated quantities and leave `u` reading it out of scope.
- **Julia's `min(a, b)` / `max(a, b)` of two scalars emit Stan's `fmin` /
  `fmax` when either is real.** Stan's `min` / `max` take two integers only, so
  `min(d[t], a)` with a real operand was refused by stanc ("Ill-typed arguments
  supplied to function min: (real, real)"). Two integers keep `min` / `max`.
  Like C's, `fmin` / `fmax` return the other operand for a NaN, where Julia
  returns NaN.

## v0.2.97

- **The `stan_instantiate` target answers `-Inf` where Stan's own samplers
  reject a proposal.** `instantiate` / `stan_instantiate`, and the descriptor
  operations `:instantiate` and `:fit`, return a `StanBlocks.StanTarget`. It
  keeps `target.model` (the `BridgeStan.StanModel`) and the `LogDensityProblems`
  interface of the `StanLogDensityProblems.StanProblem` they returned before.
  - **What changed.** An evaluation that raises a `std::domain_error` (a failed
    argument check, or `reject()`, including `@stan_assert` and StanBlocks'
    own guards) answers `-Inf` with a `NaN`-filled gradient and Hessian, in
    both `nan_on_error` modes, because Stan's samplers treat it as a rejected
    proposal.
  - **The case that prompted it.** A positive parameter whose unconstrained
    value makes `exp` overflow to `Inf`, as at a sampler's far leapfrog point,
    used to answer `NaN`, which a sampler counts as a bug in the target. With a
    Gamma prior `gamma_lpdf` raised there; with an exponential or lognormal
    prior the likelihood's location check did.
  - **What did not change.** Any other failure (an index out of range, a size
    mismatch) answers `NaN` under the default `nan_on_error=true` and is thrown
    with `nan_on_error=false`, as before. Values, gradients and Hessians at
    points Stan evaluates are unchanged, bit for bit.
  - **Breaking.** With `nan_on_error=false` a rejection used to be thrown;
    BridgeStan called on `target.model` still raises it. The first rejection a
    target meets is logged at info level with Stan's message, later ones at
    debug level.
  - **Requirement.** Telling a rejection apart needs BridgeStan.jl from
    BridgeStan's dogfood line (`nsiccha/bridgestan`, branch `dogfood`, at the
    commit `test/Project.toml` pins or later), which raises it as
    `BridgeStan.StanDomainError`. With another BridgeStan.jl every failure
    follows `nan_on_error` as before. The test environment and CI take
    BridgeStan.jl from that line (snag `gamma-prior-targ-e39e35b8`).

## v0.2.96

- **`return_type_of` types keyword calls.** `return_type_of(f, args...; kwargs...)`
  types `f(args...; kwargs...)` as a SLIC call site does. An omitted keyword
  takes its declared default. A keyword the function does not declare, or a
  required one left out, is refused with the call site's own message, never
  dropped. Before, a keyword call had no method (`MethodError`), and even a
  keyword `@deffun` queried with its defaults was refused as `could not infer`.
  That is because a keyword `@deffun` registers an `@inline` shim, and the query
  took only non-inline callables. A plain `@inline` `@deffun` is now queryable
  too. An integer argument or keyword that sizes the result now gives the size
  its value: `f(x::real; k::int)::vector[k]` queried with `k=4` is `vector[4]`,
  where a positional `k` used to print as the placeholder `vector[arg2]`. The
  in-body token takes keywords as well, as in
  `out::return_type_of(f, x[1]; by=2.0)[n]` (snag `return-type-of-c-58a2f9e9`).

## v0.2.95

- **Descriptors resolve literal vector constraints supplied by a family.**
  Numeric vectors, their adjoint/transpose wrappers, and numeric vector
  expressions supplied through `autokwargs` or `ValueFamily` support now retain
  their data qualifier when converted into Stan literals. `stan_descriptor`
  reports their per-coordinate `constraint_values`, including infinite bounds,
  instead of rejecting an undefined qualifier. The same correction applies to
  vector offsets and multipliers. Emitted Stan is unchanged; bounds that read
  parameters still report `nothing` (snag `read-brm-descrip-3c2967c1`).

## v0.2.94

- **`restricted` takes a value family.** `x ~ restricted(fam(args…); lower=lo)`
  and the token form `restricted(fam, args…; lower=lo)`, with `fam` a
  `ValueFamily`, now emit what the same bodies emit through `@deffun`:
  `real<lower=lo> x;` and `x ~ fam(args…);`, the family's plain kernel with no
  CDF companion. Before, the value family was refused with `restricted: the
  family slot takes a function family` (snag `restricted-over-6703b50a`), so a
  scalar prior whose law integer data chooses had no spelling with a bound that
  the same data choose (`lower=x_lower`, `0` for a lognormal branch and `-Inf`
  for a normal one). The bounds meet the family's `support=` as a builtin's
  bounds meet its implied support. As for a function family, a re-draw (a
  prior-only program with a constant normaliser, or a held-out re-draw) is the
  truncated draw and needs the family's `lccdf=`/`lcdf=` companion.
- **A bound on a value family's call truncates it.** `y ~ fam(args…; lower=lo)`
  with `fam` a `ValueFamily` is the `truncated` law, as for a function family
  (stanblocks-use §8.1), on a parameter or an observation. It was a v1 boundary
  that failed with `reached a Julia-value position`.
- **Fixed: a `restricted` prior over a custom family without CDF companions
  failed in a prior-only program whose normaliser moves with a parameter**
  (`a ~ normal(0, 1); x ~ restricted(fam(m); lower=a)` with no `y`), with
  `requires companion fam_lcdf`. Such a prior stays a sampled parameter and is
  never drawn, but the draw it would have had was traced anyway. Function
  families and value families alike. A kept prior's program (a moving
  `restricted` bound, a non-exchangeable `ordered` prior) no longer carries the
  draw's helper functions that no statement calls (`lower_conditioning_normal_rng`
  and its tail helpers, `normal_ordered_rng`); its other blocks are unchanged.

## v0.2.93

- **A `@scan` that is not observed may have vector steps.** The prior-predictive
  twin of an observed vector-step scan (the response left out of the data), and
  a latent state whose steps are vectors, failed to transpile with ``tracetype`
  not defined for ::matrix[::int]::anything`` (snag
  `observed-scan-wi-fdb54a0b`): each step was stored as a column of a matrix
  that the recurrence read back one index at a time. Each step is now one whole
  vector, sized like its law's arguments: `array[T] vector[K]` at model scope,
  with the plate's axes leading in a dense plate cell. When the vector's length
  depends on the cell (`y[i][1] ~ normal(mu .+ shift[i], 1)`, `shift`
  nested-vector data), each step is a span of flat memory laid out as
  three-level data is, and the descriptor reports it with one segment per step
  and one group per cell, as for the observed twin's `y_gen`. Draws and latent
  densities match a reference computation.
- **Fixed: a response spelled through the plate index inside a nested `@scan`
  (`y[i][t] ~ …` with `y` absent from the data) was refused with `@scan:
  unsupported statement LHS (y[i])[t]`.** It is the cell's own series, exactly
  as `y[t] ~ …` is, so the omitted twin of an observed `ys[i][t]` scan
  transpiles from the same source. Scalar steps included.
- A plate cell that is an array of vectors whose sizes depend on the cell is
  stored this way only as a nested `@scan`'s steps; any other such cell is
  refused with a message instead of emitting a declaration that names the cell
  index outside its loop.

## v0.2.92

- **Fixed: a loop over the groups of ragged data that observes the same entry
  of every group had no usable pointwise likelihood** (snag
  `pointwise-likeli-481f9d83`). With three-level data (`y[i][1] ~ normal(mu .+
  s[i], 1)`, `y::Vector{Vector{Vector{Float64}}}`), `y_likelihood` held one slot
  per inner vector, so every entry no cell observes read `NaN`; with
  nested-vector data (`y[i][1] ~ normal(mu, 1)`, `y::Vector{Vector{Float64}}`)
  there was no `y_likelihood` at all. Now `y_likelihood` holds one log density
  per observed entry: for each group, one for each entry the model observes of
  it, in the data's order (`y[i][1]` and `y[i][2]` give two per group), a vector
  entry's margins summed by its family's `_lpdf`. The model density and `y_gen`
  are unchanged, and the descriptor's `segments` and `groups` still describe the
  data. A base also observed any other way, as the seed and steps of an
  observed `@scan` are, keeps the layout it had.
- `@plate for i in eachindex(y)` accepts the observation `y[i][1] ~ …` of an
  entry of a group; it used to be refused as `unsupported statement LHS
  (y[i])[1]`. The do-form (`plate(y) do yi; yi[1] ~ …`) already accepted it and
  emits the same program. `y[i][1] = …` is refused as a write to the data.

## v0.2.91

- **An observed `@scan` may read back steps that are vectors.** In a plate
  cell, three-level data (`ys::Vector{Vector{Vector{Float64}}}`, one vector per
  step of each cell) observed as `ys[i][1] ~ …; for t in 2:T; ys[i][t] ~
  normal(mu .+ rho .* ys[i][t-1], 1); end` was refused with `@scan: unsupported
  statement LHS (ys[i])[t]` (snag `observed-scan-wi-31b56d0f`). It now emits
  each step's density in `model`, a whole simulated trajectory `ys_gen` laid out
  like the data, and `ys_likelihood` with one density per step, the family's
  `_lpdf` of the step's vector, so a joint family (`multi_normal_cholesky`)
  works too. The container clause (`@plate for y in ys`), the do-form
  (`plate(ys) do y`) and a called submodel's keyword (`obs = ys[p]`) emit the
  same program. The descriptor reports `ys_gen` and `ys_likelihood` with the
  data's `segments` and `groups`.
- **Fixed: an observed `@scan` over nested-vector data read back one vector per
  step at model scope (`y[t]`, `y::Vector{Vector{Float64}}`) had no predictive
  twin or pointwise likelihood.** It now has both, as above, and a scan that
  runs over fewer or more steps than `y` has vectors is refused, naming both
  counts.
- **Fixed: a called submodel that reads back a three-level group it observes
  (`obs = ys[p]`) drew `ys_gen` one step ahead from the observed past.** It now
  draws the whole trajectory, as the inline scan does.
- A series whose steps are vectors and that holds `missing` entries is refused
  with a message; completing missing entries still needs scalar steps.

## v0.2.90

- **New: a `@plate for` whose cell holds a `@scan`, inside a called submodel,
  compiles as it does at model scope.** When the scan's initial statements and
  its loop give the carried array different support (`h[1] ~ exponential(1.)`
  then `h[t] ~ normal(h[t-1], 1.)`), the submodel used to refuse with
  `Per-coordinate support of hh_h … inside a called @slic submodel is not
  supported yet`. It now declares `matrix<lower=hh_h__lower>[3, S] hh_h`, with
  the bound filled in `transformed data` over the submodel's names
  (`hh_h__lower[1, hh_j] = 0.0`). Bounds may read the caller's data passed by
  keyword (`lower=L[j]`, `upper=U[t]`), and several loop axes, a scan length
  given as a keyword and the `plate(...) do` form work too. The same refusal
  covered a submodel loop cell with a `vcat(...)` prior
  (`tau ~ vcat(normal(0, 1), exponential(1))`) or slice statements
  (`tau[2] ~ exponential(1)`), and both now compile as at model scope. A bound
  that reads a value the loop binds per cell (`c = L[j] * 2; … lower=c`,
  v0.2.89) works inside a submodel as well: the bound is filled from the loop's
  storage under the call's prefix (`hh_h__lower[1, hh_j] = hh_loop_j_c[hh_j]`).
- **Fixed: a scan running to a per-cell length (`for t in 2:T[j]`) in such a
  loop inside a called submodel.** It failed with
  `AssertionError: qual(lhs) == :data` even when every step shared one support.
  The trajectories are now the loop's flat storage, as at model scope, with a
  per-element bound when the supports differ.

## v0.2.89

- **A nested `@scan`'s per-coordinate bound may read a value its loop binds per
  cell.** Inside `@plate for j in 1:S` (or `plate(...) do j`, or several axes),
  `c = L[j] * 2` followed by a `@scan` whose setup is
  `h[1] ~ normal(0., 1.; lower=c)` was refused with a request to write
  `lower=L[j] * 2` in the bound itself. The bound now reads the loop's own
  storage of the value: `h__lower[1, j] = loop_j_c[j]` in `transformed data`,
  after the loop stores `loop_j_c`. This works for fixed and varying-length
  cells (`for t in 2:T[j]`). The value must still be data. A bound that depends
  on a parameter is refused as before.

## v0.2.88

- **Fixed: a `@scan` nested in another `@scan`'s recurrence.** It failed with
  ``Sampling statement `__loopprobe_1 ~ ...` has LHS bound to a
  parameter-qualified value``. The inner scan's arrays and stored locals are now
  collected over the steps the outer recurrence runs (`for s in 2:S` gives
  `matrix[3, S - 1] h`), and their indices compose into one Stan variable
  (`h[t, s - 1] ~ …`). The inner recurrence may read the outer array at a lag
  (`z[s - 1]`), and the outer step may read the inner result (`h[3]`).
- **Fixed: a `@plate for` in a `@scan`, and a called submodel's `@scan` per step
  of a `@scan`.** The first failed inside the tracer; the second emitted
  `h[:, (s - 1)][t] = …`, which stanc rejects. Both now compose their indices
  with the outer step (`w[k, s - 1]`, `h[t, s - 1]`).
- Annotated loops nested three levels deep (a `@plate for` holding a `@scan`
  holding a `@scan`, three `@plate for` levels) are refused by name. They failed
  inside the tracer or emitted mis-indexed Stan.

## v0.2.87

- **Fixed: an `elseif` condition that is a bare name, a literal or a call to an
  `@inline` helper.** In a `@deffun` body, `elseif flag` with a Bool local `flag`
  bound before the chain, a bare argument, or `elseif true` failed to transpile
  with `if/elseif rendering: expected one expression in an elseif condition, got
  0`. They now emit `else if(flag)`. An `elseif` whose condition called a
  multi-statement `@inline` helper failed the same way (`got 2`). The helper's
  body now runs in the `else` branch, before an ordinary `if`, so it runs only
  once every earlier condition failed, as in Julia. Both work in Stan functions
  and in helpers inlined at model scope or in plate cells.

## v0.2.86

- **Fixed: a function whose name starts like a later or earlier `~` name.** With
  `effect ~ plate(…)`, or `effect ~ component(xs)` whose argument is computed in
  between, 0.2.83 rejected a model that used a function such as `effect_shift`,
  or the builtin family `beta_binomial` beside a plate `beta`. It reported
  `Could not find plate` or `Could not find xs`. Functions now keep their names,
  and looking ahead for a parameter no longer fails on a head it cannot resolve.
- Reading a plate that collects no result names that reason again. A plate's
  collected result can be read before the plate with or without a declared type;
  0.2.83 accepted only the typed form.
- A statement that reads its own unbound name, such as `y ~ normal(y, 1.0)` or an
  undeclared `y ~ censored(normal(mu, 1.0); lower=y)`, reports `Could not find y`
  again instead of a dependency cycle.

## v0.2.85

- **New: ragged comprehensions in `@deffun` bodies.** A comprehension whose
  element is a vector builds a `RaggedVector`, as Julia's builds a vector of
  vectors: `[[f(i, j) for j in 1:m[i]] for i in 1:n]`, `[2v for v in g]` over a
  `RaggedVector`, `EachRow(X)`, `enumerate` and `zip` sources. A chained
  comprehension `[f(i, j) for i in 1:n for j in 1:m[i]]` (any depth) builds the
  flattened vector. Both work in inlined and ordinary helpers, at model scope
  and in plate cells; an ordinary helper may return the result. Integer
  elements keep integer memory. A vector element over several generators, a
  chain over a multi-dimensional outer generator, a matrix element, and an
  element length computed by reassignment are refused with the supported
  spelling. These forms were previously refused.

## v0.2.84

- **Fixed: a parameter named like its distribution family.** `beta ~ beta(2, 2)`,
  `beta ~ beta(2, 2; lower=0.0, upper=1.0)` and
  `beta ~ restricted(beta, 2, 2; lower=0.0, upper=1.0)` transpile again; 0.2.83
  rejected them as a dependency cycle. A call head and the family slot of
  `truncated`/`censored`/`restricted`/`weighted` name a callee, so they never
  demand a later `~` statement, and a data input, local or parameter of the same
  name no longer shadows the function or family there (stanc accepts a variable
  named like a function). A family slot naming only a value is still refused by
  the HOF's own check, as before; calling a value with no function of its name
  reports that the value cannot be called (snag `parameter-named-c73ee917`).

## v0.2.83

- **New: sampled parameters are visible before their declaring statement.** A model
  can read a later submodel's flattened parameter, including when the
  calculation feeds back into that submodel through a keyword. The compiler
  resolves each parameter and its prerequisites once, preserving dependency
  order for fitting, prior prediction and population replay. Computed values
  still require declaration before use, and cyclic declaration/prior
  dependencies are rejected (snag `slic-statement-c-e15bc0bd`).

## v0.2.82

- Return a structured parse diagnostic when Julia's `Meta.ParseError` has no
  parser details, including errors about extra input after an expression.
  Preserve the caller's source label and error message, with unknown line and
  column, instead of throwing while reporting the original error.

## v0.2.81

- Restore native Stan `target +=` emission for circular parameters. Compiler
  density increments remain distinct from user bindings named `target`, which
  retain collision-safe escaping alongside other reserved names.

## v0.2.80

- Serialize Boolean data as integer `0`/`1`, matching its Stan integer type.
  Scalars, dense arrays of any rank, bit arrays, views, ragged carriers,
  tuple fields, table columns and rebound data share the conversion. Stan's
  JSON reader previously rejected their `true`/`false` tokens. Ordinary
  integer and floating-point vectors retain their existing no-copy path.

## v0.2.79

- Use LogExpFunctions for the Julia implementations of `log_inv_logit`,
  `log1p_exp` and `log1m_exp`, including container calls. This corrects the
  Enzyme derivatives of `log_inv_logit` and `log1p_exp` at negative zero to
  `0.5`; Stan emission retains its builtin names.

## v0.2.78

- Keep descriptor metadata evaluation inside the SLIC definition read boundary,
  so older tasks can evaluate bounds from newly published Julia-backed helpers.
- Support OrderedCollections 2 and PosteriorDB 0.7. Declare InteractiveUtils in
  the isolated test environment used by the existing helper inference checks.
- Refresh the optional ReactiveKernels integration and documentation sources.
  Documentation uses the current VitePress template and its paired Node/npm
  provider, preserving Stan highlighting and scientific figures.
- Adopt the current PrecompileTools fork with Julia 1.10 support in maintained
  app, docs and test environments. Keep an explicit Julia 1.10 CI lane and cache
  compiled models in the directory the compiler actually uses.
- Run CI for updated and reopened pull requests, using each runner's native
  Julia architecture, including Apple Silicon macOS runners.
- Prepare dependency-update automation for all maintained environments on
  `devibe`, with its registration on the GitHub default branch.

## v0.2.77

- Escape reserved Stan variable names deterministically, including flattened
  submodel bindings, function locals and arguments, and names that would collide
  with an escaped name. Data rebinding and descriptor operations keep SLIC names;
  descriptor inputs and outputs expose `stan_name`. `stan_data_json`,
  `stan_unc_names` and `stan_interface` use emitted names, and interface rows
  include `slic_name` for the original binding.

## v0.2.76

- **Fix: a wrong density from a `while` loop that holds an `if`, in a plate
  cell (v0.2.75).** An `@deffun @inline` helper whose `while` body held an `if`
  transpiled in a plate cell since v0.2.75, but its loop ran in transformed
  parameters only: where the cell's `~` read the helper's result, the model
  block's copy of the cell declared the accumulator again with its first value
  and the likelihood read that. No error was raised and stanc accepted the
  program. The cell now copies the whole loop into each block that reads its
  result, and a loop or `if` it cannot copy whole is refused when transpiling.
- **Fix: an inlined helper may branch with `if` at model scope.** An `@deffun
  @inline` helper whose body has an `if` statement failed to transpile when
  inlined at model scope, in a plate cell or in a called sub-model:
  "distribution_blocks not defined for non-void StanExpr at statement position:
  if(…)". The `if` is now emitted whole in the block of the locals its branches
  update, and those locals depend on its conditions: `k = 0.0; if b > 0; k =
  1.0; end` makes `k` parameter-dependent. A `while` loop may `break` or
  `continue` there. Two shapes are refused with their remedy: a name first
  bound inside a branch and read after the `if` (bind it before the `if`), and
  a `for` loop that leaves early (write it with `while`). Both work in a helper
  without `@inline`.
- **Fix: `continue` and `while true` in a `@deffun` body.** `continue` threw a
  `BoundsError` while the function was printed, and `while true` emitted
  `while(true)`, which stanc refuses. A boolean literal is now written `1` or
  `0`, since Stan has none.
- **Fix: `beta(a, b)` in an expression is Stan's beta function.** `beta` named
  only the distribution, so `beta(1 / p, q)` in a helper or at model scope
  failed with "`tracetype` not defined for beta(::real, ::real)::anything"
  (snag `deffun-stanonly-4ebe77d7`). `theta ~ beta(a, b)` is unchanged.
- **Fix: showing a model whose source holds a module.** Showing a `SlicModel`
  as text, Markdown or HTML threw "deepcopy of Modules not supported" when its
  source expression held a module object (snag `slicmodel-text-p-819e963e`).

## v0.2.75

- **Fix: an inlined helper may loop with `while` at model scope.** An
  `@deffun @inline` helper whose body has a `while` loop failed to transpile
  when inlined at model scope, in a plate cell or in a called sub-model:
  "distribution_blocks not defined for non-void StanExpr at statement position:
  while(…)". The same helper as a Stan function always worked. The loop is now
  emitted once, whole, in the block of the locals it writes: transformed data,
  transformed parameters, or generated quantities when no likelihood reads
  them. Those locals depend on the loop's condition too, so `acc = 0.0; while
  acc < b; acc += 1.0; end` makes `acc` parameter-dependent. Stan allows no
  integer at the top of transformed parameters: a loop with an integer counter
  bound outside it (`i = 1; while i <= n; …; i += 1; end`) runs in the model
  block, together with everything that reads its locals, and again in generated
  quantities. The density equals the Stan-function helper's. An `if` statement
  in an inlined helper still fails at model scope (todo `0lwjxrc`).
- **Fix: an inlined helper's real accumulator may read its integer
  accumulator.** Since v0.2.73, `acc = 0.0; k = 0; for i in 1:n; k += 1; acc +=
  k * x[i] * b; end` emitted Stan that stanc refused ("Cannot assign to global
  variable … declared previously in transformed parameters block"): the update
  ran in the model block, where the integer `k` lives, while `acc` was declared
  in transformed parameters. A rebound local now follows every update that
  computes it, also through a fresh binding in the loop body (`w = k * 2.0; acc
  += w * …`).

## v0.2.74

- **Circular parameters:** `theta::circular ~ von_mises(mu, kappa)` and
  `theta::circular[n] ~ uniform(-pi, pi)` declare angles on `[-pi, pi]`.
  Fitted angles use two auxiliary coordinates with length concentrated near
  one and expose `atan2` as the transformed parameter. Their angular density
  is the written prior; the radial law adds only a constant to its marginal.
  A built-in real-line family other than von Mises is truncated to
  `[-pi, pi]`, normaliser included when it depends on a parameter. Prior-only
  von Mises and built-in-family angles draw directly in generated quantities.
  Scalar and one-dimensional arrays work at model/submodel scope; circular
  plate/scan cells are not supported. Ordinary unannotated real declarations
  keep their existing interval transforms.

## v0.2.73

- **Fix: an inlined helper may rebind its own locals at model scope.** An
  `@deffun @inline` helper whose body updates one of its locals, `acc += x[i] *
  b` or `acc = acc + …` in a loop (also `-=`, `*=`, `/=` and `.=`), failed to
  transpile when inlined at model scope, in a plate cell or in a called
  sub-model: "distribution_blocks not defined for non-void StanExpr" for a
  compound update, `name ∉ keys(info)` for a plain rebind. The same helper as a
  Stan function always worked. Such a local now lives in the block its latest
  inputs need (transformed data, transformed parameters, or generated
  quantities when no likelihood reads it), with its binding, every update and
  the loops around them in that one block, and a binding made fresh inside a
  helper loop is loop scratch. The density equals the Stan-function helper's.
  A `while` loop in an inlined helper still fails at model scope (todo
  `13n9w1n`).

## v0.2.72

- **Fix: a sub-model called through a `GlobalRef` head embeds like its name.**
  `mu ~ GlobalRef(Mod, :sub)(; X = Xdat)`, the head a producer writes for a
  sub-model the model's own module cannot see (one living in a package
  extension, say), traced the sub-model's body before its keywords bound its
  data inputs, so the first data reference failed with `Could not find X in
  model, builtin, … or Main!`. The same held for the `GlobalRef(mod, :sub)` that
  macro hygiene writes for a name the model's module binds. Such a head now
  resolves to the `SlicModel` or `@slic` sub-model function it names and embeds
  it as the bare name and the spliced value do: the Stan program is identical,
  and the body still prints the qualified name (`Mod.sub(; X = Xdat)`) rather
  than `SlicModel(untraced; …)`. A `GlobalRef` head naming anything else
  forwards as before (snag `globalref-submod-4e508e79`).

## v0.2.71

- **Fix: a scalar `binomial_logit` observation gets its predictive draw.** Stan
  Math has no `binomial_logit_rng` in any signature, so the draw of a scalar
  observation, `y[i] ~ binomial_logit(n[i], eta)` in a plate cell or a scalar
  `y ~ binomial_logit(n, eta)` at model scope, was emitted as a call stanc
  rejects (`Function "binomial_logit_rng" is not implemented for distribution
  "binomial_logit"`) or failed to trace. `binomial_logit_rng(N, eta)` is now
  defined for an `int` or `array[] int` trial count with a `real` or `vector`
  log odds, as `binomial_rng(N, inv_logit(eta))`, the lowering a vector
  observation's draw already had. Before, the `array[] int` and `vector` form
  was declared as a native Stan function, so a direct call of it failed in
  stanc, and a `vector` trial count was declared too, which Stan's binomial
  does not accept; that declaration is gone (snag `sbbrmi-on-a-brm-234397df`).

## v0.2.70

- **New: a series an observed `@scan` reads back may hold `missing` entries.**
  Bind the data with `missing` where there are no values (`y = [0.3, 0.1,
  missing, missing]`, or nested vectors `ys = [[0.3, missing], [missing]]` in a
  plate cell, its container clause, a `plate(ys) do y` cell parameter, or a
  called submodel's `obs = ys[p]` keyword); the model body is unchanged. The
  observed entries keep their conditional densities, so every parameter stays a
  parameter and a fit's draws feed the program's `:predict`. Each missing entry
  after a series' last observed one is drawn in generated quantities from its
  own step, its lags reading the observed values or the earlier draws: the
  forecast that continues the series from where it is. A series with no observed
  entry is drawn whole from the setup law. A missing entry before the last
  observed one is imputed as a parameter (`y_mis`) whose prior is its step, as
  the imputation of a partly missing `y ~ dist(…)` treats a missing outcome a
  likelihood reads; its law must cover the whole real line. The names follow
  that imputation's: the completed series is
  the output `y` (`ys` flat with the data's segments, descriptor role
  `:completed`), the observed values are the data `y_obs` (with the position
  codes `y_ii`), and the observed steps' log densities are `y_obs_likelihood`.
  `y_gen` is still the whole trajectory from the setup law. After the model-body
  statement holding the scan, `y` is the completed series. Refused, each with a
  message naming the series: a read of the series' values outside its scan, a
  series no scan or `~` observes, integer values, an imputed entry under a
  bounded, censored, weighted or discrete law, and a carried array filled from
  the series. Re-binding a traced model (`m(; y = new)`) re-splits the series.
  Before, nested vectors with `missing` failed in `stan_type`, and a vector
  failed with `Partly-missing vector(s) y never appear as the LHS of a ~
  statement` (snag `bind-an-observed-62bb34a3`). Data whose element type admits
  `missing` but holds none are ordinary data.

## v0.2.69

- **Fix: an inlined helper's locals and a comprehension's result inside a plate
  cell are loop scratch, not parameters.** A plate traces its cell twice, a
  discovery probe and then the trace that emits the loop, and an `@deffun
  @inline` helper's locals and a comprehension's result carry a per-trace id in
  their names, so the two traces named them differently. The probe's names were
  promoted to per-cell storage the emitted loop never filled: a parameter
  nothing reads (`matrix[…] comprehension_result__lc_<id>` for a helper
  returning `[v + b for v in x]`, `matrix[…] t__il_<id>` for a vector local), or
  an `array[…] int` parameter that stanc refuses (a helper's size binding, `n` of
  `x::vector[n]`, read by a loop range or a two-axis comprehension). A
  likelihood that read such a local directly referenced a name declared only in
  another block's copy of the loop. Each is now a local of the loop body,
  recomputed in every block copy (transformed parameters, model, generated
  quantities) whose statements read it, as an annotated loop's `tmp = …` scratch
  is: the program has the unconstrained coordinates, density and gradient it has
  with the helper as a Stan function. This holds in a do-form plate, `@plate for`,
  `@scan`, a plate nested in a loop's cell and a sub-model called in a cell. Also
  fixed outside plates: a comprehension inlined into a called sub-model no longer
  fails with `Cannot assign to a slice/element of parameter …` (snag
  `inline-comprehen-20e73a74`).

## v0.2.68

- **New: a values-free `maybecv` forecast of a series an observed `@scan`
  observes.** Binding the series to `maybecv(:y)` (or `maybecv(:ys)` for
  nested-vector groups) now forecasts it in every place an observed scan can
  read it. That covers model scope, a called submodel's keyword
  (`node ~ f(; obs = y)`), an inline scan over a `plate` cell's do-block
  parameter, and a plate cell passing that parameter to a called scan submodel
  (`plate(ys, mus) do y, m; node ~ f(; obs = y, mu = m, n = length(m), …)`).
  The forecast draws the whole trajectory in generated quantities. Its first
  step comes from the scan's own start, its lags read the draws, and
  everything the observations read stays a parameter, so a fit's draws feed
  it. The draw is named after the fit program's twin (`y_gen`, `ys_gen` with
  the plate's segments). Given the same parameters and seed it equals that
  twin. There is no `y` input, no `y_likelihood` and no `:fit`. A called
  submodel's keyword bound to a values-free name passes no value, so the
  callee's own array of that name is the draw. Before, the plate refused the
  cell, because its do-block parameter was not observed whole (`y ~ …`), and a
  model-scope keyword failed with "has no values to read". The cell's count
  and the series' length come from another input. A length read off the
  series, in the cell or in the submodel, is refused and the message names the
  keyword. A slice of the parameter outside a scan stays refused (snag
  `values-free-fore-ae8fef99`).

## v0.2.67

- **New: `stan_unc_names(model)` names a program's unconstrained coordinates
  without compiling it.** It returns the names BridgeStan's `param_unc_names`
  lists for the bound data, in its order and spelling, from the traced model
  or its descriptor: each parameter's unconstrained size per declared type
  (`simplex[K]` `K - 1`, `cholesky_factor_corr[K]` and `corr_matrix[K]`
  `K(K - 1)/2`, `cholesky_factor_cov[K]` and `cov_matrix[K]` `K(K + 1)/2`,
  `row_stochastic_matrix[N, M]` `N × (M - 1)`, `column_stochastic_matrix[N, M]`
  `(N - 1) × M`, any other container its own shape), named `name.i.j…` first
  index fastest over its array axes and those. A Julia consumer of a fit's
  unconstrained draws (a coordinate transport, a precompile workload) can now
  name them before or without a BridgeStan build. `stan_interface` carries the
  same list as `"unconstrained"`. A program without parameters gives no names,
  where BridgeStan lists `[""]` (snag `build-brm-s-coor-a2964345`).

## v0.2.66

- **Fix: a `maybecv` mark holds out an observation of a sub-model keyword
  bound to a plate cell.** A sub-model called in a plate cell with the cell as
  a keyword (`value ~ member(; ys = rows, m = m)` in `plate(ys) do rows`, or
  `member(; ys = ys[e])` in `@plate for e`) may observe that keyword through
  its own plate or annotated loop, or directly. When a marked input reaches
  the observation's location, the observation now leaves the model block and
  its `ys_gen` / `ys_likelihood` twins read the re-drawn values, while every
  untainted parameter (a scale, the sub-model's own per-cell parameters) stays
  a parameter, as for the same observation written at model scope. Before, the
  held-out observation re-typed the keyword by minting a model-scope binding
  that the enclosing plate then stored per cell: a plate in the sub-model
  failed with "Sampling statement `read ~ ...` has LHS bound to a
  parameter-qualified value", an annotated loop with "Could not find …_s in
  model", and a sub-model observing its keyword directly transpiled as a prior
  draw (the scale and the per-cell parameters re-drawn, the observation
  replaced by a fresh draw, no `ys_likelihood`). Unmarked programs are
  unchanged (snag `transpile-a-nest-9789d814`).

## v0.2.65

- **Fix: every field a nested plate's submodel returns collects.** A submodel
  called in a plate cell whose own plate is nested there may return several of
  that plate's values, a cell binding beside the result
  (`return (; picked = loc_picked, fitted = loc)`). Each `=` binding of a field
  in the calling cell (`picked = c.picked`) now collects as a two-level value
  under its own name (`locations_picked`), with the same `segments` and
  `groups` as the collected result, and reads as a `NestedRaggedVector` after
  the loop. Before, the submodel's cell binding still named the nested loop's
  last cell, and the plate failed with "inferred cell size references local
  `…plate_i__pl_…`, which cannot be expressed outside this cell"; a result read
  from a field (`c.fitted`) was filled from the whole tuple, which stanc
  rejected. A plate cell may also end in a `begin … end` block, which ends in
  that block's last line.

## v0.2.64

- **Fix: an annotated loop nested in another one compiles again.** v0.2.62
  stored any one-axis plate traced inside another loop's cell over a flattened
  inner index, including an annotated `@plate for i` nested in `@plate for j`,
  which keeps its own composed-index nesting (`t[i, j]`). Such a model failed
  with "Plate-generated indexed sampling of `loop_i_t_2[…]` requires the plate
  emitter to register its outer declaration first". Only a `plate(...) do` nested
  in a cell takes the flattened layout now; a nested annotated loop is stored
  with its composed indices again, as on v0.2.61.

## v0.2.63

- **The descriptor reports both levels of a two-level ragged output.**
  `ModelOutput` gains `groups`: for the flat storage of a plate nested in a
  plate cell (its stored results and bindings, also inside a called sub-model),
  for an outer plate result that collects it, and for the twins of a
  `NestedRaggedVector` observation, `segments` still ends each innermost vector
  and `groups` ends each outer group, counted in innermost vectors, as a nested
  input's `fields.groups` does. It is `nothing` for every other output, and a
  rebound model reports rebound values. Before, a plate of subject plates
  reported only the subject ends, so designs that differ only in how many
  subjects each outer group holds had identical descriptors and a consumer
  could not select an outer group's values. `stan_interface` publishes it as
  `"groups"` (snag `read-the-endpoin-b2c91a4c`).

## v0.2.62

- **A collecting plate may be nested in a plate cell, directly or inside a
  called sub-model.** `out ~ plate(ys) do y; inner ~ plate(y) do yi; … end;
  inner; end`, the same inner plate in a `@plate for` cell, and a sub-model
  holding a plate called in a plate cell (`locations ~ plate(readings, indices)
  do y, at; fitted ~ component(; y, at, signal); fitted; end`) were refused
  ("collecting a `plate(...) do` result inside another compiler-owned loop";
  "ragged vector cells inside a called @slic submodel that is itself called
  inside a plate"), or, for a sub-model's dense plate, failed internally. The
  nested plate now stores its cells over the flattened inner index
  `k = ragged_start(<ns>__pl_nend, e) + s - 1` (outer cell `e`, inner cell `s`):
  one collection of `sum(<ns>__pl_n)` cells, with each outer cell's count and
  the cumulative ends in transformed data, declared before the outer loop. A
  dense cell is `vector[K]` (or `matrix[J, K]`), a cell whose length varies is
  flat memory with its lengths and ends over `k`. Seen from outer cell `e`, the
  nested result is its slice of that storage; a ragged one is group `e` of a
  `NestedRaggedVector`, and an outer cell returning it collects as a two-level
  value: one flat vector named after the outer result, read as a
  `NestedRaggedVector` after the loop (`locations[e][s]`). The program has the
  density of the same model written flat, or as one sub-model call per group at
  model scope. Observations inside the nested plate get their predictive twins:
  a ragged group of three-level data its `<obs>_gen` and one
  `<obs>_likelihood` entry per innermost vector, one element of ragged data its
  `<obs>_gen`; the descriptor reports `segments` for every flattened carrier
  and for the two-level result (the ends of every innermost vector). Still
  refused: a third level of nesting, a nested cell of varying-size int or
  matrix type, and a sub-model's ragged plate called in a multi-axis plate or a
  `@scan` (snag `emit-stan-code-f-2c7ed92c`, follow-up F2).

## v0.2.61

- **Vector data nested three deep is a vector of RaggedVectors.** Data such as
  readings per subject per endpoint, `Vector{Vector{Vector{<:Real}}}` (real or
  integer), was refused at ingest: "Do not know how to handle
  `stan_type(x, …)`". It now ingests as a `NestedRaggedVector`, one data tuple
  `tuple(vector, array[] int, array[] int)` holding every innermost vector in
  `mem`, their inclusive ends in `ends`, and each outer group's last vector in
  `groups` (`to_ragged` gives the encoding; integer memory stays integer).
  `x[e]` is outer group `e` as a `RaggedVector` wherever the model reads it (the
  model body, a submodel keyword such as `f1 ~ component(; y = x[1], …)`, a
  `@deffun` argument), `x[e][s]` one vector, `length(x)` the outer count,
  `length(x[e])` the group's count, and `x[idx]` selects outer groups. A plate
  positional over `x` gives each cell its group's RaggedVector, and positional
  lengths are checked in outer groups. Reads of one group go to the outer
  tables, so a cell copies no shifted ends. The descriptor reports the input's
  `mem`, `ends` and `groups`. Not yet: a whole group observed as one
  (`x[e] ~ normal(…)`, or a RaggedVector plate cell `y ~ normal(…)`), predictive
  twins for observations of nested groups, and a collecting plate nested in a
  plate cell (snag `emit-stan-code-f-2c7ed92c`, follow-up F1).

## v0.2.60

- **A called `@slic` submodel may hold a plate whose cells vary in length.**
  A submodel such as `loc ~ plate(y, at, signal) do ys, picks, xs; fitted =
  shift .+ xs[picks]; ys ~ normal(fitted, 1); fitted; end` over ragged `y`/`at`
  was refused when called (`fitted ~ readout(; y = y1, at = at1, signal)`):
  "ragged vector cells inside a called @slic submodel are not supported yet".
  Each call now declares the plate's flat memory and its transformed-data
  length and end tables at model scope under the call's names (`f1_loc`,
  `f1_loc__pl_len`, `f1_loc__pl_end`, …) and fills them over the call's own loop
  index, so two calls of one submodel read shared model-scope values (a
  trajectory plate) and keep separate results. A sampled cell of a size read off
  the cell index (`plate(; outer = length(K)) do g; z::vector[K[g]] ~
  std_normal(); z; end`) works the same way. The program equals the one with
  each call's plate written out at model scope, apart from loop-index names; the
  descriptor reports the same outputs and `segments`. Still refused: integer and
  matrix cells whose size varies, inside a submodel, and any such submodel
  called inside a plate cell or an annotated loop, now naming that case (snag
  `emit-stan-code-f-2c7ed92c`).

## v0.2.59

- **A simplex whose Dirichlet concentration depends on parameters is sampled in
  a log-space stick-breaking frame.** Stan holds a `simplex` in linear space: at
  concentrations near 1e-3 its weights fall below about e^-1000, round to 0, and
  `dirichlet` answers `+Inf` with a non-finite gradient, which samplers report as
  divergences; a sampled concentration also rescales the coordinates it governs,
  a funnel no linear metric fits. `p::simplex[K] ~ dirichlet(a)` (and the bare
  `p ~ dirichlet(a)`, an array `p::simplex[N, K]`, or a simplex plate cell) whose
  `a` reads a parameter now emits a `p_free` parameter of `K - 1` coordinates,
  transformed parameters `p_log = dirichlet_stick_log_simplex(p_free, a)` and
  `p = exp(p_log)`, and `target += dirichlet_stick_lpdf(p_free | a)` in the model
  block. Stick `k` is `V_k ~ Beta(a_k, b_k)`, written in a fully non-centred
  coordinate, `logit V_k = log σ(s_k)/a_k − log σ(−s_k)/b_k` (decision
  `1r1i2of`). Its density is computed per stick
  without forming the weights and stays exact at any concentration. The model is
  unchanged: `p` keeps its values and output column, and prior-only programs and
  re-draws are as before. The model-block term includes the frame's Jacobian, so
  a `jacobian = false` evaluation includes it as well (the density of `p` alone
  is unbounded near zero weights for a concentration below 1). A data
  concentration keeps Stan's simplex; `dirichlet(a; frame = :native)` keeps it for
  a sampled one (the choice for a large concentration the data pin tightly,
  where a non-centred stick can couple to it) and `frame = :stick` takes the
  stick frame for a data one.
  Callers that pass a constrained `p` by name (an init, `param_unconstrain`) pass
  `p_free` instead (snag `hierarchical-spa-1a7808bd`, decision `18ro7g0`).
- **Hand-written Stan programs can include the same functions.**
  `StanBlocks.stick_simplex_stan()` returns their definitions and
  `StanBlocks.stick_simplex_include()` writes them to `stick_simplex.stan` for
  `#include` inside a `functions` block.

## v0.2.58

- **Concatenating many columns takes time and Stan source proportional to
  their number.** `hcat`, `append_col` and `append_row` of three or more
  operands (and Julia's `[a b c]`) now emit a balanced tree of Stan's binary
  `append_col` / `append_row` in place of the call. Before, each arity was a
  generated overload that peeled off one operand, so 48 columns emitted 48
  `hcat` overloads (55 KB of Stan, about a minute to generate) and copied the
  growing matrix once per column at run time. Now the same design matrix is
  5.6 KB, generated in 0.14 s, with 47 native calls nested 6 deep. A run of
  scalars in `append_col` / `append_row` becomes one literal (`[1.0, 2.0]'`),
  since Stan cannot join two scalars. The accepted operand shapes, their order,
  the result type and the error for an unsupported shape are unchanged, and so
  is a one- or two-operand `hcat` (snag `generate-stan-wi-ade7712e`).

## v0.2.57

- **A plate cell reads a submodel's tuple whose component length differs by
  cell.** A called `@slic` submodel returning, say, `(; curve = gain * x,
  scale)` over a per-cell `x` was refused in both `@plate for` and
  `plate(...) do` ("tuple cell … has a component whose size varies by cell"),
  because a Stan `array[…] tuple(…)` has one size per component. Such a tuple is
  now a Stan local inside each block's loop that reads it, declared with that
  cell's sizes, and `cell.curve` reads its field; the submodel's parameters stay
  stored per cell as before, and the tuple itself is not an output. A field
  bound as its own cell value (`curve = cell.curve`) is still stored. A plate
  whose result is such a tuple still has no collected form and is refused with
  that spelling (snag `a-plate-cell-bin-0b519903`, decision `1u3kvwv`).

## v0.2.56

- **The tape-memory stopgap is gone; BridgeStan's own call replaces it.**
  `StanBlocks.release_tape_memory` and `StanBlocks.reuse_tape_memory` (v0.2.54)
  are removed, and libraries no longer link `src/slic_stan/tape_memory.cpp`,
  which read Stan Math's private arena bookkeeping from outside. The release now
  lives where the memory does: Stan Math's dogfood line has
  `stan::math::release_memory()`, and BridgeStan's dogfood line
  (`nsiccha/bridgestan`, branch `dogfood`) exposes it as `bs_release_memory` and
  `BridgeStan.release_memory(model)`, which runs on every Julia thread. For a
  problem from `stan_instantiate`, call `BridgeStan.release_memory(problem.model)`.
  StanBlocks builds with whichever BridgeStan.jl the environment has, so the call
  needs BridgeStan.jl from that line: a `[sources]` entry with `subdir = "julia"`
  on Julia 1.11 and later; on Julia 1.10, which ignores
  `[sources]`, `Pkg.add(url=…, subdir="julia", rev=…)`. Its default source home
  is then the dogfood source, so no `BRIDGESTAN` is needed. StanBlocks' own test
  environment and CI take it from there (`test/ci_instantiate.jl`). The
  artifact key no longer covers the removed file, so every library compiles once
  more on first use after upgrading (snag `stan-tape-memory-288a1422`, decision
  `1f3gj3e`).

## v0.2.55

- **A family's own functions take a whole ragged value and apply the family
  group by group.** `y ~ foo(args…)` over a nested vector already lowered one
  group at a time, but calling one of the family's functions directly on the
  whole value, typically inside a `@deffun`, failed: `normal_lpdf(ys, mu, s)`
  traced with no Stan definition behind it and was refused as
  `normal_RaggedVector_lpdf`, and at the top level it typed as `anything`. Now
  `foo_lpdf(ys, args…)` (or `_lpmf`) adds the density of every group,
  `foo_lpdfs(ys, args…)` returns one aggregate density per group (the grain of
  a ragged observation's `<obs>_likelihood`), and `foo_rng(args…)` with a ragged
  argument draws each group from the family's sized
  `foo_rng(vector[n], args…)` and returns a ragged value with that argument's
  groups. Ragged arguments are taken group by group; scalar and dense ones are
  shared. Builtin families, custom `@deffun` families, discrete families over
  integer groups and distribution combinators such as `weighted` all work. A
  family that defines its own method for a whole ragged value keeps it, so a
  program that compiled before compiles as before (decision `11dxlp0`).

## v0.2.54

- **A library's reverse-mode tape memory can be handed back:
  `StanBlocks.release_tape_memory(model)`.** Stan Math records a gradient on
  the evaluating thread's arena and keeps the arena's memory for as long as
  the thread lives: `recover_memory` rewinds it after each gradient and keeps
  every block. Each compiled library has its own copy of Stan Math, so a
  long-lived process sampling on many threads held one arena per thread and
  library, about twice the largest gradient each thread had evaluated there,
  and destroying the model, Julia's collector and `malloc_trim` returned none
  of it. BridgeStan has no call for it. Every library StanBlocks builds
  (`stan_instantiate`, `stan_library`) now links a small C++ file,
  `src/slic_stan/tape_memory.cpp`, compiled with the model's own flags.
  `release_tape_memory` runs its release on every Julia thread: it tells the
  kernel that the pages of the arena's blocks and of the tape's pointer lists
  hold nothing (`MADV_DONTNEED` on Linux, `MADV_FREE_REUSABLE` on macOS),
  frees nothing and changes no Stan code, skips a thread whose tape is in use,
  and then asks glibc to trim what the gradients freed. The next gradient
  writes into the same blocks and evaluates exactly as before. It returns a
  task whose result counts the threads released, busy and unused.
  `StanBlocks.reuse_tape_memory(model)` tells macOS, before a thread's next
  gradient, that the memory is in use again, so the process is charged for
  it; elsewhere it does nothing. The file's source is part of every artifact's
  identity, so every library compiles once more on first use after upgrading
  (snag `stan-tape-memory-288a1422`).

## v0.2.53

- **A data-only `array[] int` in a plate cell is stored once in transformed
  data.** An index array computed from the cell's data, such as a permutation
  `perm = sort_indices_asc(x)` or `idx = findall(c .== 1)`, used to be inlined
  into its uses. That reached only a binding written at the cell's top level.
  Inside a called `@slic` sub-model the binding was left as a loop local of the
  transformed-data loop, and stanc refused the transformed-parameters loop that
  read it (`Identifier "z_p_perm" not in scope`). Such a binding, at the top
  level or inside a sub-model, is now stored like a data-only vector cell: an
  `array[N, K] int` for fixed-width cells (extra plate axes lead), or flat
  `array[] int` memory with `__pl_len`/`__pl_end` for a per-cell length. It is
  filled once in `transformed data` and read back per cell, so the index is no
  longer recomputed on every log-density evaluation. A pure alias such as
  `c = cs[i]` computes nothing and stays inline. An int array that reads a
  parameter, the boolean-mask sugar `y[c .== 1]`, and a per-cell length under
  several plate axes or in a plate inside a called sub-model keep the inline
  form. Transformed data is not an output, so draws and the descriptor are
  unchanged (snag `use-a-native-sli-0c201703`).

## v0.2.52

- **A `@juliacompat` local rebound in a branch or a loop keeps one type.**
  Since v0.2.49 a literal size makes a container static whatever the arguments
  are, while a value computed from a dense argument stays dense. A local given
  both, such as `P = rep_matrix(0., 3, 3)` followed by
  `if dt > 0; P = matrix_exp(A * dt); end`, therefore inferred
  `Union{Matrix, SMatrix}` when `A` was a `Matrix`. A local rebound inside an
  `if` branch or a loop body (`P = …` or an update such as `P *= A`) now takes
  the kind, static or dense, of the value it replaces, so the paths infer one
  type: here an `SMatrix{3,3}` for a dense `A` as for a static one. This
  matches Stan, whose declared local has one type. A dense value converted to
  a static one must have its size, and one of another size raises a
  `DimensionMismatch` naming the local, as Stan's assignment to a sized local
  does. A static value of another size, a value replacing an empty local, a
  straight-line rebinding and the source recorded for ReactiveKernels are
  unchanged (todo `1i3c11o`).

## v0.2.51

- **ODE solvers take an analytic Jacobian UDF, and `jacobian(f)` derives
  one.** The `dde-solver` line of `nsiccha/math` and `nsiccha/stanc3` adds an
  overload of every ODE solver with a second function `jac` right after `f`:
  `jac` takes `f`'s arguments and returns the N×(N+P) matrix
  `[df/dy | df/dargs]`, and the solver computes sensitivities from it instead
  of nesting autodiff through `f`. `ode_rk45`, `ode_bdf`, `ode_ckrk`,
  `ode_adams` and their `_tol` forms now accept such a `jac` (a `@deffun` or a
  closure) and emit Stan's call, and `ode_jacobian_error(f, jac, t, y,
  args...)` checks one against autodiff. In the Jacobian slot,
  `jacobian(f)` names the Jacobian of `f` itself, which StanBlocks derives
  with Symbolics.jl when it emits the program (`using Symbolics` loads the
  new `StanBlocksSymbolicsExt`). `f`'s traced definition is evaluated on one
  symbolic variable per state and per real scalar of the trailing arguments,
  at the sizes of the call, which must therefore be literals. Stan builtins
  with a DiffRules rule (`inv_logit`, `log1p_exp`, `log1m_exp`, `lgamma`,
  `erf`, …) stay calls to those builtins, and shared subexpressions become
  locals. The generated function is named after `f` and those sizes
  (`f_jacobian_3`). Stock stanc 2.39 rejects the overloads, so programs that
  use them need the `dde-solver` toolchain; programs that do not are
  unchanged (todo `0bkkkf2`, decision `1hhvapq`).

## v0.2.50

- **`@juliacompat` slices with compile-time bounds are static.** A slice read
  `x[a:b]` or `G[a:b, c:d]` built a dense `Array` on every call even when its
  bounds were constants, so a helper that took the 3x3 block `G[1:3, 1:3]` of a
  static generator, or `x[1:n]` with `n` a dimension of a static argument,
  allocated on every step. A range index whose bounds are sizes the method can
  know when it compiles (the sizes v0.2.49 makes static, and `end` or `begin`
  along a static axis) is now StaticArrays' `SUnitRange`, and the slice is an
  `SVector`/`SMatrix` of at most 100 elements, of a static or a dense value
  alike; `head`, `tail` and `segment` with such sizes are static too. A local
  reassigned from such a slice therefore keeps one concrete type. Run-time
  bounds and larger slices stay dense, and writes into a slice and the source
  the ReactiveKernels extension hands to JAX are unchanged. A synthetic
  four-state walk reading a literal 3x3 block every step and a 3-element
  slice every read infers `Float64` and allocates nothing (snag
  `juliacompat-stat-75c9ba31`).

## v0.2.49

- **`@juliacompat` helpers with compile-time sizes run on StaticArrays.** A
  Julia method allocated a dense `Array` for every container and checked every
  dimension at run time, even where each size was a constant: a 3x3 generator
  of vector literals, a `rep_matrix(0., 3, 3)` filled by index, a
  `rep_vector(0., 12)` of constants. A container whose sizes the method can
  know when it compiles is now a StaticArrays `SVector`/`SMatrix` (at most 100
  elements), and its dimension checks fold away. Such a size is an integer
  literal, a dimension of a static-size argument, `rows`/`cols`/`num_elements`
  of a static value, `+`, `-` or `*` of those, a local assigned once from one,
  or what an `int` helper returns from one (`n_states(::typeof(system))::int =
  3` sizes `rep_vector(0., n_states(system))`). Vector literals of numbers are
  static vectors; `rep_vector`, `rep_matrix`, `rep_array`, `to_matrix` and
  sized locals take static sizes; `append_row`, `append_col`, `to_row_vector`,
  `matrix_exp`, `matrix_power` and arithmetic keep them. An indexed write,
  `.=` or updating write (`P[i, j] += x`) to a local rebinds it, so a static
  local is rebuilt without allocating and a dense one is still written in
  place. Sizes known only at run time keep dense arrays, and so does the source
  the ReactiveKernels extension hands to JAX. StaticArrays is a new dependency.
- **A `@juliacompat` method specializes on its untyped arguments and vararg
  tail.** Julia compiled a helper that only passed on a function argument or
  a vararg tail once, for `::Function` or `Vararg{Float64}`. A system tag passed
  through an event walk (`walk(system, data, theta...)` calling
  `generator(system, theta...)`) then dispatched every call at run time and
  boxed every result. Each untyped positional argument now has its own static
  parameter and a vararg tail is `Vararg{Any,N}`, which Julia always
  specializes; dispatch is unchanged.
  A synthetic three-state propagator walk went from 32 allocations (3.3 KiB)
  and 738 ns to none and 70 ns per value, and from 89 allocations and 6.05 µs
  to 10 and 592 ns per Enzyme gradient (snag `juliacompat-fixe-b2a30659`).

## v0.2.48

- **`row_stochastic_matrix` and `column_stochastic_matrix` declarations.** A
  typed declaration of either Stan 2.36 type (`G::row_stochastic_matrix[K, L]
  ~ …`, each row a simplex; `column_stochastic_matrix`, each column a simplex)
  failed at trace time with the bare `TypeError: in <:, expected Type, got a
  value of type Symbol`. Both now declare natively with their two sizes, and a
  Stan function takes either as a plain `matrix`, so matrix builtins and
  `@deffun` arguments accept them. `~ dirichlet(alpha)` on one samples a
  dirichlet per row (column) with the shared concentration `alpha`; in a
  prior-only program it is re-drawn in generated quantities, row (column) by
  row, as a plain `matrix`. Any other prior keeps the matrix a sampled
  parameter, since no other family draws a stochastic matrix. A plate cell collects as
  `array[outer...] row_stochastic_matrix[K, L]`. A bound every element meets
  (`beta`) is dropped and any other refused, as for `simplex`; an array of them
  outside a plate, a cell-varying plate size and a size per group are refused
  naming the supported form.
- **An unknown declaration type names the declarable types.** Any unregistered
  center in a typed declaration (`G::sum_to_zero_matrix[K, K] ~ …`) failed with
  the same bare `TypeError`; it now names the type and lists the ones a typed
  declaration accepts.

## v0.2.47

- **`lgamma`, `digamma`, `trigamma`, `lchoose` and `modified_bessel_first_kind`
  in a `@juliacompat` helper reach JAX.** `jax_source` of a kernel calling one
  of them failed with `JAXEmissionError`, because each Julia twin branches
  (SpecialFunctions' `logabsgamma`, the pole guards, Stan Math's
  `binomial_coefficient_log`, the Bessel domain guards). The ReactiveKernels
  extension now translates each as Stan's rule over ReactiveKernels' own
  translation of the SpecialFunctions function, for scalar calls and when the
  helper is broadcast: `lgamma` is `log|gamma(x)|`, `+Inf` at the poles and
  both infinities; `digamma` is NaN and `trigamma` `+Inf` at zero, the
  negative integers and `-Inf`, with a zero derivative there; `lchoose`
  follows Stan Math branch for branch, with its domain errors as runtime
  checks of the JAX module; `modified_bessel_first_kind` is NaN at either
  infinity for orders 0 and 1 and raises where the Julia twin raises (a NaN
  argument, either infinity for other orders, overflow). Values match the
  Julia twins, poles and non-finite arguments included, in JAX and in host
  data preparation. `bessel_first_kind`, `bessel_second_kind` and
  `modified_bessel_second_kind` remain without a JAX translation (JAX has no
  accurate Bessel J, Y or K); `jax_source` now names that boundary instead of
  reporting a branch. Emitted Stan, the Julia values and native evaluation are
  unchanged; the four Bessel twins are now named functions
  (`_julia_bessel_first_kind`, …) that the `jcall` methods call.

## v0.2.46

- **Dotted calls are elementwise over a `matrix` and a `row_vector`.**
  `exp.(M)` with `M` a `matrix` stopped at trace time with `dotted call
  `exp.(...)` over `matrix` is not supported` and named the undotted `exp(M)`
  as the fix, yet plain Julia reads `exp(M)` as the matrix exponential, so a
  model body that also runs as Julia had no elementwise spelling. A dotted call
  to a Stan builtin that applies elementwise (`exp`, `log`, `log1p`,
  `inv_logit`, `fmax`, `fma`, … — the builtins Stan vectorises) over `vector`,
  `row_vector` or `matrix` arguments, mixed with scalars, now emits Stan's
  vectorized call (`exp.(M)` becomes `exp(M)`; `exp.(v)` over a `vector`
  becomes `exp(v)` instead of a generated loop function). Any other function (a
  `@deffun`, a closure, `log_sum_exp`) runs the element loop: over a `matrix`
  the arguments are flattened column-major and the result is folded back
  (`to_matrix`, or `array[m, n] int` for an int element); over a `row_vector`
  the result stays a `row_vector`. Arguments of different containers
  (`f.(M, v)`, which Julia would expand) and nested or multi-dimensional arrays
  are still refused at trace time.

## v0.2.45

- **`log_sum_exp` in a `@juliacompat` helper reaches JAX.** `jax_source` of a
  kernel that calls such a helper failed with `JAXEmissionError: the function
  _julia_log_sum_exp has loops or branches`, because the Julia twin spells
  Stan's special cases as early returns. The ReactiveKernels extension now
  translates `log_sum_exp` of two scalars, also elementwise over two
  containers and when the helper is broadcast, as ReactiveKernels' tie-exact
  `logaddexp`, and `log_sum_exp` of an array as its `logsumexp`, which
  excludes a ragged row's padding. Values match the Julia twin, including
  `-Inf`, `+Inf`, NaN and empty arguments, and the derivative at a tie is 1/2
  per argument. Emitted Stan and the Julia methods are unchanged.

## v0.2.44

- **`@deffun` docstrings may interpolate argument names again.** A docstring
  such as `"Applies `$op` to `a` and `b`"` failed to transpile in v0.2.43 with
  `UndefVarError: op not defined`, because argument and dimension names had
  become private locals. The docstring now reads the traced arguments as it
  did in v0.2.42, function-valued arguments included, and the generated
  Stan comment is unchanged from v0.2.42.

## v0.2.43

- **`@deffun` arguments may take any name again.** An argument named like a
  Base function (`values`, `collect`, `vcat`, `merge`, `pairs`) or like a
  local of the generated tracing code (`info`, `context`) failed to transpile
  since v0.2.37, with `objects of type StanExpr… are not callable`. Argument
  and signature-dimension names, including `@defsig` dimensions, now bind to
  private locals, and the generated code calls Base functions by value, so a
  module that defines its own `values`, `merge` or `size` keeps working too.
  `@juliacompat` methods accept an argument named `size`. Emitted Stan is
  unchanged.

## v0.2.42

- **Builtin implementations explain themselves in generated Stan.** Comments
  above StanBlocks-defined functions describe their probabilities, numerical
  methods, shapes and boundary behavior. This includes distribution wrappers,
  stable tail calculations, predictive draws and ragged-container helpers;
  their executable Stan code is unchanged.

## v0.2.41

- **Generated Julia helpers can supply source to ReactiveKernels.** Loading
  ReactiveKernels 0.1.175 or newer activates an optional extension that exposes
  complete named positional `@deffun @juliacompat` bodies to `jax_source`.
  Loops, branches and dimension guards can translate on device and in host
  `prepare_data`, within ReactiveKernels' supported source subset. The source
  follows method dispatch, survives downstream precompilation and is ignored
  after the recorded Julia method is replaced. Ordinary dense `matrix_exp`
  calls use the JAX/SciPy matrix exponential; padded ragged matrices are refused.

## v0.2.40

- **Descriptors evaluate native-only data computations.** Data-only bounds,
  sizes and ragged layouts can use Stan-only helpers, including algebraic
  solvers, in `stan_descriptor` and `compile_slic_bundle`. Available Julia
  implementations retain their direct path; unsupported expressions are batched
  into a cached BridgeStan projection of the required data dependencies.
  Descriptor construction can therefore compile a native artifact. Rebinding
  uses current data, parameter-dependent bounds remain `nothing`, and numerical
  errors propagate without switching implementations.

## v0.2.39

- **Inline helpers retain their defining module.** A cross-module
  `@deffun @inline` call resolves sibling helpers and omitted keyword defaults
  where it was defined, including inside another UDF or submodel. Explicit
  arguments and later caller statements keep the caller's scope. This fixes
  silently wrong densities when the two modules define the same helper name.
- **Ragged composition errors identify dense totals.** Top-level ragged
  `multinomial` and `dirichlet_multinomial` calls with an array of totals now
  explain that each group needs a scalar total and show explicit `@plate for`
  indexing. They no longer claim that the existing predictive RNG is missing.
- **Statement flattening avoids repeated copies.** Model composition, loop
  statement groups, draw-read diagnostics, literal slice coordinates and the
  builtin-name list use append buffers instead of concatenation folds. Large
  blocks retain their statement order without quadratic copying.

## v0.2.38

- Add `solve_newton`, `solve_powell` and their `_tol` variants in `@slic` and
  `@deffun` bodies, using Stan's native algebraic solvers and implicit
  gradients. Residuals may be named functions or closures capturing parameters.
- Preserve one tracing context when collecting function definitions, so
  solver closures inside helpers and in the model get distinct generated names.

## v0.2.37

Three tracing fixes, clearer plate diagnostics, and regression coverage for an
already-working flat-vector cell.

- **Submodels can observe their own bound data.** A call `s ~ sub()` registers
  its observation as `s_obs`, so backward analysis, predictive outputs and
  missing-value imputation can find it. Inputs read by outer plate cells stay
  shared data of their original shape; conflicting bindings still fail.
- **Untyped elementwise samples infer matrix arguments' shape.**
  `z ~ normal(M, 1.0)` with a matrix `M` now declares a matrix `z`, including
  prior-only draws, parameter-valued arguments and plate cells. The same rule
  covers the continuous elementwise families with matrix companions.
- **Plain-matrix LKJ-Cholesky observations have a sized predictive draw.**
  `Omega ~ lkj_corr_cholesky(eta)` now emits its matrix twin; typed Cholesky
  observations and the correlation-matrix LKJ family remain supported.
- **Unsupported repeated observations and nested collecting plates name the
  limitation.** Repeating a whole data binding in a loop needs distinct
  per-cell predictive storage. Collecting a do-plate inside another loop
  names the multiple-axis `@plate for` form instead of an apparent name clash.
- **Flat-vector plate cells are covered by regressions.** The original
  `tau::vector[K] ~ flat(; lower=0.0)` example already compiles on v0.2.36;
  the new coverage checks its support, lack of a density statement, and slice
  priors.

## v0.2.36

Three distribution-companion fixes for models that failed during tracing.

- **Observed `std_normal()` has pointwise log likelihoods.** Vector and matrix
  observations now get a `y_likelihood` with their own shape.
- **Student-t predictive draws accept a vector scale beside scalar degrees of
  freedom and location.** The shared three-argument RNG signatures and sized
  companions also accept row vectors, for `student_t`, `skew_normal`,
  `exp_mod_normal`, `skew_double_exponential` and `pareto_type_2`.
- **Two-argument predictive RNGs accept either vector orientation.** Models
  such as `y ~ normal(M[1, :], exp(M[2, :]))` now draw their predictive twin.
  The shared signatures cover mixed column/row arguments and a row beside a
  scalar across the continuous two-argument families.

## v0.2.35

Seven fixes for valid SLIC that emitted Stan which stanc rejects, and one
change of meaning the user chose.

- **`/` on two integers divides as in Julia** (decision `12ehvh9`). `k / 2` is
  `1.5` for `k = 3`, emitted `(k * 1.0) / 2`, in the Stan program and the
  `@juliacompat` method alike; it used to be Stan's truncating `1`, even under
  a declared `::real` result. Integer division is `÷` (Stan's `%/%`). Where an
  integer is needed from `/` (a size, an `int` local, `m /= 2`), the program
  fails at trace time naming `÷`. `stan_descriptor` reports `lower = k / 2`
  as `3.5`.
- **A rebound `@deffun` argument reads a local copy.** `mg = mg ./ s` in a
  body emitted an assignment to a function argument, which Stan forbids; in
  Julia it rebinds a local, which the emitted Stan now does too. A write into
  an argument (`v[1] = …`, `v .= …`) or a rebound loop variable is refused
  when the Stan function is built; the Julia method keeps Julia's behavior.
- **A `simplex` or matrix center declares no bound.** `p::simplex[3] ~
  beta(1, 1)` emitted the syntax error `simplex<lower=0, upper=1>[3] p;`. A
  bound every element already meets is dropped; any other is refused, naming
  the fix.
- **An array of constrained vectors under an elementwise family is the plate
  of its vectors.** `c::ordered[2, 3] ~ normal(0, 1)` emitted `c ~ normal(…)`
  on an `array[] vector`, and its prior-only program failed to trace.
- **A matrix LHS refuses a joint vector family.** `z::matrix[D, K] ~
  multi_normal(…)` is refused, naming `z::vector[K, D]` and the plate spelling.
- **A matrix-row observation draws its twin as a transposed vector**, where it
  called an undeclared `<family>_row_vector_rng`.
- **A function argument's Stan suffix no longer ends a specialised name**:
  `y ~ hop(base_lpdf, mu)` called `hop_base_lpdf(mu)`, which stanc reads as a
  density name; it is `hop_base_lpdf_arg` now.
- **`sum`, `prod`, `mean`, `max` and `min` of a 2-D integer array** reduce
  every element (`sum(to_array_1d(D))`), where stanc rejected `sum(D)`.

## v0.2.34

Ten fixes for models that transpiled cleanly but meant something other than
what their source says.

- **A keyword nothing reads is refused, not dropped.** A sampling family
  (built-in, `@lpxf` or `ValueFamily`) takes only `lower`/`upper`,
  `offset`/`multiplier` and the shape keywords `type`/`n`/`m`/`o`/`size`, so
  `y ~ normal(mu, s; uper = hi)` no longer emits `y ~ normal(mu, s);` without
  its truncation. Any other call that becomes a plain Stan call refuses every
  keyword: `sum(v; dims=1)` used to emit `sum(v)`, and an `@deffun` declared
  without keywords dropped one. Keywords still reach every consumer that reads
  them: a distribution's bounds and shape, an `@deffun`'s declared keywords, a
  sub-model's inputs and `plate`'s.
- **A typed sampling statement on bound data observes it.** `sigma::real ~
  exponential(1.0)` with `sigma` bound used to overwrite the data with a fresh
  parameter and draw it from its prior. It now observes the data, as `sigma ~
  exponential(1.0)` does, declared with the named type: `real<lower=0.0>
  sigma`, `cholesky_factor_corr[K] Omega`. Stan checks the data against that
  type on load, and a type that cannot hold the data's shape is refused.
- **`maybecv` taints a prior through a keyword bound.** `x ~ normal(0, 1;
  lower = a + s)` with `s` marked now re-draws `x` in generated quantities,
  as `truncated(normal(0, 1); lower = a + s)` always did. The keyword
  spelling, `restricted(…)`, a typed declaration and a plate cell used to
  keep `x` fitted.
- **A cv-tainted plate cell keeps its hyperparameter fitted.** Only the cell
  is re-drawn. An untainted `s` that only the cell prior `c ~ normal(0, s)`
  reads used to be re-drawn from its own prior, while the flat spelling kept
  it fitted.
- **A varying-length plate cell keeps a bound that depends on the cell.**
  `zz::vector[K[g]] ~ normal(0, 1; lower = L[g])` declares the bound on the
  cell's flat memory, where the sampler used to explore outside it.
- **A plate cell that indexes a matrix cell is typed by the value it reads.**
  In `@plate for`, `mu[g] = p[g][:, 1]` is a vector cell. It used to be
  declared with `p`'s whole matrix type. A row read, `p[g][2, :]`, is refused
  by name, as a plate cell does not hold a `row_vector` yet.
- **A ragged ordered prior from a bounded family is refused.**
  `c::ordered[Ks] ~ exponential(1.0)` was truncated by rejection; it now names
  `positive_ordered[Ks]`.
- **The normal tail masses have a finite gradient at an infinite bound.**
  `interval_censored(normal, -Inf, hi, mu, s)` had the right value and a NaN
  gradient. The stable normal log-CDF/CCDF now answer `±Inf` first, as the
  Student-t, skew-normal and exp-mod-normal ones already did.
- **`@juliacompat` `append_row` of two row vectors is a matrix**, as in
  Stan. The Julia method used to return a vector of twice the length.

## v0.2.33

- **A Julia function spelled as a Stan builtin keeps Stan's name.**
  StanBlocks prints `length` as Stan's `num_elements`, `abs2` as `square`,
  and `minimum`/`maximum` as `min`/`max`. When a program also used the Stan
  builtin directly (`num_elements`, `square`), the cross-module callable
  naming of v0.2.23 treated `Base` as a second module defining that name and
  renamed it, so the program called `num_elements__2(n)`, which Stan does
  not define. stanc rejected it with "A returning function was expected but
  an undeclared identifier \"num_elements__2\" was supplied". A plate over
  `eachindex(n)` whose cell reshapes ragged data hit this. Such a function now
  keeps the builtin's name, as a natively declared function always did.
  Same-name functions from two user modules are still told apart
  (`shared__2_lpdf`).

## v0.2.32

- **Loading a package with many `@deffun` functions is no longer quadratic.**
  Each `@deffun`/`@defsig` definition registers its tracing rules on tables
  keyed by the function first, so loading a package image that defines N
  functions now costs time linear in N. The rules used to share one method
  table entry list, and every rule a package image added was type-intersected
  with all the rules already there: a downstream module with 250 `@deffun`
  functions spent 15 of its 19 s `using` time on that. Emitted Stan is
  unchanged. Internal: rules for a call node are written on
  `tracetype_by_head` / `_tracetype_by_head` / `fundef_by_head` /
  `_fundef_by_head` / `inline_body_by_head`, whose first argument is the
  call's head; the public functions keep one bridge each.

## v0.2.31

- **Plate cells collect tuples.** A called sub-model that returns a named
  or positional tuple can be bound inside a plate cell and read by field
  (`cell ~ sub(…); y[i] ~ normal(cell.lo, 1)`), as at model scope. The cell
  binding is collected as `array[outer...] tuple(…)` and the field read lowers
  to `cell[i].1`; a do-form plate whose cell returns a tuple collects it the
  same way. The binding used to be collected as a `vector` of reals, and the
  field read failed with "Trying to access property `lo` of object of type
  without named properties (real)". A tuple component whose size varies by
  cell is refused, and so is a field read of a whole array of tuples
  (`ks.lo`; read `ks[i].lo`).

## v0.2.30

- **A support bound built with `stan_call` keeps its qualifier.** A custom
  family's `autokwargs` may compute a bound from the family's arguments,
  `(; lower=stan_call(-, x.args[1], 1.0), …)`. A number passed to
  `stan_call` is now a data literal, as in a model body (an `Irrational` such
  as `pi` becomes its `Float64` value; it used to fail to convert).
  `stan_descriptor` used to refuse such a bound with "has qualifier
  `undefined`", because a float literal carried no qualifier; it now reports
  `nothing` for a bound that reads a parameter and evaluates one that reads
  only data. The emitted Stan is unchanged.

## v0.2.29

- **Plate side outputs retain their collection shape inside submodels.**
  After a `plate` finishes, its fresh bindings resolve to their whole
  collections in the enclosing submodel. Returning a vector-valued side
  output through `EachCol`, including through aliases and nested submodels,
  preserves the matrix with one column per cell instead of retaining a
  single cell's vector type.

## v0.2.28

- **The descriptor evaluates size loops that fill several tables.** A
  `@plate for` loop may size its cells by an earlier plate's varying-size
  matrix cells (`q[g] = f(p[g])` with `q__pl_len[g] = p__pl_rows[g]`).
  `stan_descriptor` now runs a transformed-data loop that fills several
  arrays (a matrix cell's `f__pl_rows`, `f__pl_cols` and `f__pl_len`, with
  every sibling cell's lengths) once, and binds every array it fills. It used
  to stop with "a statement that writes it also writes …". The emitted Stan is
  unchanged.

## v0.2.27

- **Scalar predictive RNGs accept type tokens.** Custom distributions may
  provide `foo_rng(real, args...)::real` or `foo_rng(int, args...)::int`.
  Automatic predictions and scalar `predictive` calls prefer an existing
  typed tokenless overload, then select the scalar-token overload. This also
  applies to value families, distribution combinators, and `family_support`;
  errors in matching RNG bodies remain visible, and sized-container dispatch
  is unchanged.

## v0.2.26

- **Matrix views pass through ordinary helpers.** `EachCol` and `EachRow`
  retain their indexing and length semantics when passed to or returned from
  non-inline `@deffun` functions. One-field usertypes use their field's Stan
  representation in signatures, declarations and field access, preserving
  nominal helper dispatch without an invalid singleton tuple.

## v0.2.25

- **Plate renaming preserves keyword names.** Submodel calls such as
  `sub(; x=x)` and `sub(; x)` retain the input label when a plate parameter
  or cell-local value is renamed. The same rule preserves distribution-bound
  keywords and named-tuple field labels.

## v0.2.24

- **Omitted responses retain self-bound censoring syntax.** A declared response
  in `y ~ censored(normal(mu, sigma); lower=y)` (or `upper=y`) can be omitted
  without reading its missing value. Only self endpoints disappear from the
  predictive law; independent thresholds still clamp. Scalar, dense and ragged
  shapes, weighted calls, plate cells and values-free forecasts preserve one
  draw and its `y_gen` alias. Observed responses retain their censoring evidence,
  and actual censored latent priors remain refused.
- **Broadcasted RNG helpers keep consistent names.** Module-aware emission
  preserves the RNG suffix at both calls and definitions, including predictive
  censoring with vector thresholds.

## v0.2.23

- **Inspect family support before generating a model.** `family_support(f,
  :(mu::real), ...)` reports probability kind, observation type and shape,
  and intrinsic bounds from SLIC's typed registrations. Symbolic bounds remain
  symbolic; unresolved signatures raise an error instead of being classified
  as unconstrained scalar laws.
- **Same-named ordinary functions from distinct modules retain their identity
  in Stan.** Colliding families receive consistent names across sampling,
  density and RNG calls, function-token specializations and model descriptors.
  Unambiguous names keep their existing spelling.

## v0.2.22

- **Integer-order Bessel functions work in `@juliacompat` helpers.**
  `bessel_first_kind`, `bessel_second_kind`, `modified_bessel_first_kind`
  and `modified_bessel_second_kind` now have scalar Julia methods backed by
  SpecialFunctions. The existing elementwise container forms use these methods
  too, without requiring callers to define the Stan names in their own module.
  The first-kind functions reject NaN; the second-kind functions reject zero
  and negative arguments, propagate NaN and return zero at positive infinity,
  as Stan does.

## v0.2.21

- **An omitted observation keeps its upper-only interval statement.**
  `y ~ interval_censored(normal(mu, sigma); upper=hi)` now works when `y`
  is declared as an observation and omitted from the data for prediction.
  It draws from the base family, with no interval likelihood, and `y_gen`
  aliases that draw. Retained bounds and family arguments supply scalar,
  dense or ragged shapes, including empty groups. No dummy lower endpoint
  is needed. Binding `y` still contributes the interval mass `(y, hi]`;
  using an interval observation as an actual latent prior remains refused.

## v0.2.20

- **`local` declares a plate-cell binding that shadows an outer name.** In a
  `plate(…) do` cell, `local x ~ …`, `local x = …`, `local x::T ~ …`,
  `local x::T = …` and `local x::T` declare a cell binding even when `x` is
  already bound outside the cell (a data input, a model-scope value, or a
  keyword a sub-model's caller passes). The binding shadows the outer `x` in
  the whole cell, as `local` does in a Julia closure, and emits exactly the
  program it emits when no outer `x` exists. So a per-cell
  `local Omega::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)` is not
  affected by a data field named `Omega`. A bare per-iteration binding of an
  annotated `@plate for` / `@scan` body takes `local` the same way. A read of
  the name before (or inside) its `local` statement is refused, and so is
  `local` at model scope.
- **An unmarked cell binding of an outer name is refused with the remedies.**
  The message offers three fixes: index it to observe per cell, declare it
  `local`, or rename. Such a binding used to crash transpilation at model
  scope with an internal error (`Compiler-owned loop body statement … tried
  to emit into declarative block parameters`, `non-indexed
  generated-quantities sample`, `name ∉ keys(info)`). Inside a called
  sub-model it silently took the caller's keyword in place of the cell's
  binding: a cell `sigma = 1.0` used the caller's `sigma`, and a cell
  `sigma ~ …` observed it once per cell. That case is now refused too; a
  shared default belongs at sub-model scope.

## v0.2.19

- **`/=` in `@deffun` bodies.** An updating division lowers to Stan's `/=`, as
  `+=`, `-=` and `*=` already did: an indexed element (`x[j] /= factor[j]`), a
  whole vector or matrix (`x /= 2.0`), a scalar local and a matrix element
  (`B[1, 1] /= s`). It used to stop tracing with `Could not find /= in model,
  builtin, … or Main!`, so a back-substitution written with `/=` could not be
  called from a model, nor from a family's `_rng` in a prior-only model. A
  `@juliacompat` method runs Julia's own `/=`.
- **An updating assignment of a bare local refuses a result size routed
  through that local.** `m += 1`, `m /= 2` and `v .= …` reassign the local,
  exactly as `m = m + 1` does, so a `@deffun` whose inferred result size reads
  it is refused by name, with the same message. Previously the size was
  substituted from the local's first definition: `m = n; m += 1;
  rep_vector(0.0, m)` declared the caller's result `vector[n]` for an
  `n + 1`-element value, which stanc accepts and Stan rejects at run time. An
  indexed update (`x[i] += …`) leaves the definition in place, as an indexed
  `=` does.

## v0.2.18

- **`segment(v, i, n)` has a `@juliacompat` Julia method.** A shared
  deterministic helper that slices with Stan's `segment` now evaluates in
  Julia, as `v[i:i + n - 1]`, on a vector, a row vector (an adjoint `v'` stays
  one) or an array of any element type, and Enzyme differentiates it. It keeps
  Stan Math's range check: `i` must be an index of `v` even when `n == 0`, and
  so must `i + n - 1` when `n > 0`; otherwise it raises `BoundsError`. Before,
  the helper's Julia method raised `UndefVarError: segment not defined`, while
  its emitted Stan was unaffected.

## v0.2.17

- **The stable exponentially modified normal and skew-normal builtins return
  a limit, never NaN, at an infinite or overflowing standardized residual**, as
  an extreme sampler proposal produces. `exp_mod_normal_lpdf_standardized(Inf,
  log_sigma, log_lambda)` is `-Inf`; it was `NaN` once `exp(log_sigma +
  log_lambda)` underflowed to 0 (log λσ below about -745), and so was
  `exp_mod_normal_lpdf_stable` at `y = Inf` with λσ underflowing. An infinite
  center makes `exp_mod_normal_interval_lprob_standardized` and
  `skew_normal_interval_lprob_standardized` `-Inf` (an empty interval);
  `skew_normal_lpdf_stable` at an infinite `y` with `alpha = 0` is `-Inf`; an
  interval whose two ends lie past Float64 on one side of the law has log mass
  `-Inf` in every family's `interval_censored`; and the skew-normal log CDF and
  CCDF, and the exponentially modified normal log CDF, give their limits where
  the normal log CDF or CCDF of the residual is `-Inf` (past about 1.3e154).
- **Where λσ underflows (log λσ < -709), the exponentially modified normal log
  CDF and CCDF, and the interval masses taken from them, keep their value**:
  log F(u) = log Φ(u) + log(1 - e^-D) with log D = log λσ + log S'(u),
  S(c) = log Φ(c) + c²/2, which is F = λσ(uΦ(u) + φ(u)) to first order. Before,
  D was formed from λσ = 0, so log F was `-Inf` and an interval mass `NaN`.
  For log λσ > 709 and u ≥ λσ/2, log F is log Φ(u); past u = λσ it threw a
  `log1p` domain error.

## v0.2.16

- **Stable skew-normal and exponentially modified normal CDFs, and interval
  log masses, in Stan and in Julia.** New scalar builtins for any `@deffun` or
  `@slic` body, each with a `@juliacompat` Julia method that Enzyme
  differentiates:
  - `skew_normal_lcdf_stable` / `skew_normal_lccdf_stable(y, xi, omega, alpha)`
    and `exp_mod_normal_lcdf_stable` / `exp_mod_normal_lccdf_stable(y, mu,
    sigma, lambda)`, accurate relative to their own size in both tails (a
    value near 0, `log(1 - p)` for a tail mass `p`, carries `p`'s relative
    error, about `1e-16·|log p|`);
  - `skew_normal_interval_lprob(lo, hi, xi, omega, alpha)` and
    `exp_mod_normal_interval_lprob(lo, hi, mu, sigma, lambda)`, log P(lo < Y ≤
    hi), exact also for an interval far narrower than the scale;
  - `skew_normal_interval_lprob_standardized(center, log_half_width, alpha)`
    and `exp_mod_normal_interval_lprob_standardized(center, log_half_width,
    log_sigma, log_lambda)`, the interval of the standardized variable, finite
    where σ, λσ or the half-width leave Float64.

  `censored`, `truncated` and `interval_censored` of `skew_normal` and
  `exp_mod_normal` now use them instead of Stan Math's `skew_normal_lcdf` /
  `exp_mod_normal_lcdf`, which were wrong in ordinary regimes: Stan Math 5.3.0's
  `exp_mod_normal_lcdf(0.5 | 0, 1, 10)` is -0.369 (log Φ(0.5)) against a true
  -0.423 and NaN past λσ ≈ 37.7, and `skew_normal_lcdf(-3 | 0, 1, 5)` is -41.4
  against -125.2. `skew_normal_lpdf_stable` gains a Julia method.
- **`interval_censored` takes its mass on the side of the median holding less
  of it**, for every family: log(S(lo) - S(hi)) above the median, where
  log(F(hi) - F(lo)) rounded both terms to 0 (`interval_censored(normal, 40,
  41, 0, 1)` was -Inf). An infinite end is answered without evaluating the
  family there.

## v0.2.15

- **A vector of integer matrices keeps integer values.** A
  `Vector{<:AbstractMatrix{<:Integer}}` data kwarg is still a `RaggedMatrix`,
  but its values are now `array[X_mem_n] int` (a `Bool` matrix is stored as
  `Int`), and `X[g]` is an `array[rows[g], cols[g]] int`, as a dense
  `Matrix{<:Integer}` is `array[m, n] int` and a ragged `Vector{Vector{Int}}`
  keeps integer values. A group can therefore index a shared state or be passed
  to a `@deffun` taking `int[R, K]`, in the model body, a plate cell, as a plate
  positional, a group selection and a `@deffun` `RaggedMatrix` argument. Before,
  the values were stored as real, so `X[g]` was a `matrix` and a call such as
  `f(X[g])` with `f(ix::int[R, K])` failed with "`tracetype` not defined for
  f(::matrix)::anything". A model that used an integer `X[g]` in real matrix arithmetic
  (`X[g] * beta`) must now pass real matrices (`float.(X)`), as for a dense
  `Matrix{Int}`.
- **`reshape(v, m, k)` takes an integer array** and returns an
  `array[m, k] int`, filled column-major as in Julia (Stan's `to_matrix` would
  make it real, and Stan has no integer reshape). Stan rejects a length other
  than `m * k` at run time.

## v0.2.14

- **Lower-truncated LogNormal moments and a stable LogNormal survival.** New
  scalar builtins for any `@deffun` or `@slic` body:
  `lognormal_truncated_mean(mu, sigma, lower)` and
  `lognormal_truncated_variance(mu, sigma, lower)` are the normalized mean and
  variance of `X | X ≥ lower`, `X ~ LogNormal(mu, sigma)`, and
  `lognormal_truncated_moments(mu, sigma, lower)` returns both as a
  `vector[2]`. A `lower ≤ 0` truncates nothing and gives the plain LogNormal
  moments. `lognormal_lccdf_stable(y, mu, sigma)` /
  `lognormal_lcdf_stable(y, mu, sigma)` are `log P(X ≥ y)` / `log P(X ≤ y)`
  through the stable normal pair. With `x = (log lower - mu)/sigma` and `F` the
  reciprocal Mills ratio, the mean is `lower·F(x)/F(x - sigma)` and the
  variance over the squared mean is `F(x - σ)²/(F(x)F(x - 2σ)) - 1`. Neither
  difference is formed by subtraction: in the lower tail Laplace's continued
  fraction for `F` runs in divided-difference arithmetic at the three nodes;
  otherwise a Taylor series about the midpoint (narrow scales) or a direct
  difference (wide scales) is used. Against an 80-digit reference the relative
  error is below `8e-14` for `sigma` from `1e-9` to `20` and bounds from far
  below the distribution to `x = 1e6`, where the textbook `Φ` ratio underflows
  past `x ≈ 38` and the `E[X²] - E²` form loses `~1/σ²` of its precision.
  Stan's reverse-mode gradients in location, log scale and log bound match a
  256-bit reference within `1.3e-12`, also at `sigma = 1e-6`. The `lognormal`
  family's `censored`, `truncated` and `interval_censored` tail masses now take
  the stable pair, as `normal` and `student_t` do: Stan's own
  `lognormal_lccdf` returns `-Inf` with a `NaN` gradient past `~38σ`. A direct
  `lognormal_lcdf(...)` / `lognormal_lccdf(...)` call and `y ~ lognormal(...)`
  emit Stan's kernels as before.
- **`normal_lcdf_stable` / `normal_lccdf_stable` stay accurate relative to
  their size near 0.** On the side holding more than half the mass they now
  take `log1m` of the small complement instead of `log(erfc(·)) - log(2)`,
  which was only absolutely accurate there: a mass within `1e-16` of 1 gave
  exactly `0`, so `log1m_exp` of it was `-Inf`. Values elsewhere are unchanged.

## v0.2.13

- **`exp_mod_normal` from a standardized residual and log scale.**
  `exp_mod_normal_lpdf_standardized(u, log_sigma, log_lambda)` is
  `exp_mod_normal_lpdf_stable(y, mu, sigma, lambda)` at `u = (y - mu)/sigma`,
  `log_sigma = log(sigma)` and `log_lambda = log(lambda)`, for a scale or `λσ`
  that does not fit in a Float64, such as a noise scale proportional to an
  amplitude carried as a logarithm. Forming `sigma = exp(1000)` first made
  `exp_mod_normal_lpdf_stable` `NaN`. For `log(λσ) > 20` and `u < λσ/2` the new
  builtin is the Mills-ratio form `-log σ - log(2π)/2 - u²/2 - log1p(-u/(λσ))`,
  whose omitted terms are below `1.7e-17`; otherwise it evaluates the scaled
  form `exp_mod_normal_lpdf_stable` evaluates, which the two now share. From
  ordinary scales to `σ = e^1000`, values are within `1.3e-16` and gradients
  within `1.3e-15` relative of a 256-bit reference, and the emitted Stan
  matches the same reference through BridgeStan.
- **Julia methods for the stable normal and exponentially modified normal
  helpers.** `normal_lcdf_stable`, `normal_lccdf_stable`,
  `std_normal_lcdf_tail`, `std_normal_scaled_lcdf_tail`,
  `exp_mod_normal_lpdf_stable` and `exp_mod_normal_lpdf_standardized` are now
  `@juliacompat`. Each is an ordinary Julia function that computes what the
  emitted Stan computes and that Mooncake differentiates, and a `@juliacompat`
  body can call it. `erfc` has a Julia method too.
  `std_normal_scaled_lcdf` stays Stan-only, because a name ending in `_lcdf`
  has no Julia method.
- `exp_mod_normal_lpdf_stable` on its exponential side (`y - μ ≥ λσ²`) now
  forms `λ(μ - y) + λ²σ²/2` as `λσ(λσ/2 - u)`, which cannot give `Inf - Inf`;
  values agree with the old form to rounding. Its emitted Stan calls the shared
  `exp_mod_normal_standardized_core`. The emitted Stan of the `normal` family's
  censored and truncated tail masses is byte-identical.

## v0.2.12

- **Stan's `hypot` is a builtin.** `hypot(x, y)`, `sqrt(x^2 + y^2)` computed
  without forming either square, traces in a `@slic` or `@deffun` body in the
  forms `fmax` takes: two ints or reals, a scalar with a vector, row vector,
  matrix or real array, or two containers of one kind. A body holding Julia's
  `Base.hypot` value (a producer's spliced callable) traces the same way. It
  used to fail with `tracetype not defined for s = hypot(::real, ::vector)::anything!`,
  which left `sqrt(square(sigma) + square(extra))`, infinite once `sigma`
  passes `1.34e154`, or a hand-rescaled form.
  A `@juliacompat` helper gets `Base.hypot`, the same IEEE function as Stan
  Math's `std::hypot`.

## v0.2.11

- **Student-t censoring has a finite gradient where the limit equals the
  location.** Stan Math 5.3.0 and 5.4.0 `student_t_lcdf` / `student_t_lccdf`
  work with `q = ν/t²`, `t = (y-μ)/σ`; at `t = 0` their Jacobian is `0·∞/0`, so
  every partial is `NaN` there although the value `log(1/2)` is right. A
  `censored` Student-t observation whose limit equals its location therefore
  had a `NaN` gradient. The same kernels also lose the tail mass (errors up to
  `4e-5` at `|t| = 1e6`, and `-Inf` once it underflows).
  `censored`, `truncated` and `interval_censored(student_t, …)` now take their
  tail masses from the new scalar builtins
  `student_t_lcdf_stable(y, nu, mu, sigma)` /
  `student_t_lccdf_stable(y, nu, mu, sigma)`, as the `normal` family takes
  `normal_lcdf_stable` / `normal_lccdf_stable`, and `truncated_student_t` uses
  them for its LOQ tails. For `ν ≤ 30` and `t` from 0 to `±1e6`, value and
  gradient match a 256-bit reference within `6e-13`; a tail whose mass is below
  a double's range, where the native kernels return `-Inf`, keeps a finite
  value and gradient to the same accuracy. A direct `student_t_lcdf(...)` / `student_t_lccdf(...)` call,
  and `y ~ student_t(...)`, emit Stan's own kernels as before.

## v0.2.10

- **Non-finite real data reaches BridgeStan.** A data value holding `-Inf`,
  `Inf` or `NaN`, such as an observation-shaped `censored` bound for a row with
  no bound on one side, made `stan_instantiate` and `stan_data_json` raise
  JSON.jl's `-Inf not allowed to be written in JSON spec` before Stan saw the
  data. The data file now writes these values as the bare tokens `Infinity`,
  `-Infinity` and `NaN`, which Stan's JSON reader takes, so the model receives
  the exact values. Finite data is written as before. StanBlocks now requires
  JSON.jl 1 (`JSON = "1"`), whose writer has this option. JSON.jl 0.21 wrote
  such values as `null`, which Stan rejects.

## v0.2.9

- **Stable `exp_mod_normal` and `skew_normal` densities in deep tails.**
  `exp_mod_normal_lpdf_stable(y, mu, sigma, lambda)` and
  `skew_normal_lpdf_stable(y, xi, omega, alpha)` are scalar builtins for any
  `@deffun` or `@slic` body. They evaluate the same normalized laws as Stan's
  `exp_mod_normal_lpdf` / `skew_normal_lpdf`, through the stable normal
  log-CDF of `normal_lcdf_stable`. Stan Math 5.3.0 and 5.4.0 take
  `log(erfc(r))` directly in both kernels, so past `r ≈ 26.5` they return
  `-Inf` with a `NaN` or `-Inf` gradient, also inside a `log_mix` whose other
  term is finite. Left of its mode the exponentially modified normal is
  evaluated in the scaled form
  `log λ - ((y-μ)/σ)²/2 + [log Φ(z) + z²/2]`, `z = (y-μ)/σ - λσ`, so a large
  `λσ` does not cancel two large terms. The new builtin
  `std_normal_scaled_lcdf(z)` is that bracket, `log Φ(z) + z²/2`.
  `y ~ exp_mod_normal(...)` and `y ~ skew_normal(...)` still emit Stan's own
  kernels.

## v0.2.8

- **`dirichlet_multinomial` family with an explicit total.**
  `y ~ dirichlet_multinomial(alpha, N)` observes one count vector, and
  `Y ~ dirichlet_multinomial(alpha, row_N)` one per row of an integer matrix
  with a shared `alpha`. Inside `@plate for k in 1:G`, `ys[k] ~
  dirichlet_multinomial(alpha_k, ns[k])` observes ragged groups of unequal
  length. Each composition gets one pointwise log-likelihood, Stan's
  normalised `dirichlet_multinomial_lpmf`, and a predictive draw of the
  same total; without an observation the composition is drawn. As for
  `multinomial`, `N` is required because Stan's draw needs it, and a supplied
  `N` that is not `sum(y)` is rejected. `alpha` must be strictly positive. The
  family previously failed with `Could not find dirichlet_multinomial`.

## v0.2.7

- **`restricted(...)` bounds a prior with Stan's plain kernel.**
  `x ~ restricted(normal, mu, s; lower=lo, upper=hi)`, or the call form
  `restricted(normal(mu, s); lower=lo)`, emits `real<lower=lo, upper=hi> x;`
  and `x ~ normal(mu, s);`, as a hand-written Stan model without `T[,]` does,
  whatever the bounds and arguments read. `truncated(...)` and a family's
  `lower=`/`upper=` keep the normalised law, which divides by the mass inside
  the bounds. A bounded prior whose bound or arguments are parameters
  previously had only that normalised spelling. `restricted` takes no CDF
  companion, works in plate cells, `@plate for` bodies, `vcat` blocks and
  slice statements, and is a prior only: on an observation it is an error.
  Held out given a fit, it is re-drawn from its truncated law given the fitted
  arguments; a prior-only program draws it only when the mass inside its
  bounds is a constant, and otherwise keeps it, and what its bounds and
  arguments read, a sampled parameter.
- **A `flat` declaration bounded by a parameter declares its support.**
  `x ~ flat(; lower=a)` with `a` a parameter failed at transpile with
  `built-in family flat has no Stan flat_lccdf companion`; it now emits
  `real<lower=a> x;` with no statement.

## v0.2.6

- **A `truncated` draw succeeds whatever mass its range holds.** A predictive
  or prior draw through `truncated(...)` (or a family's `lower=`/`upper=`)
  still redraws the base family until a draw lands inside the bounds, but after
  100 misses it now inverts the base CDF on the range: an integer draw is the
  exact quantile, a real one is bisected to float resolution inside the
  family's support. It used to redraw up to 100000 times and then fail with
  `truncated: rejection sampler exceeded 100000 draws`, so a range holding less
  than about 1e-5 of the base law's mass (a count class far above the drawn
  mean, `normal(0, 1)` beyond 6σ) could not be drawn. Draws from
  `neg_binomial`, `neg_binomial_2` and `binomial` read the upper tail through
  the incomplete-beta symmetry, since Stan Math's CCDFs of these families are
  `-Inf` below about 1e-16 of mass. A range whose mass is not representable in
  floating point rejects with a message saying so. Seeded draws from a range
  holding less than about 5% of the mass can differ from earlier versions.

## v0.2.5

- **Stan's `lchoose` is a builtin.** `lchoose(n, k)`, the log of the binomial
  coefficient, traces in a `@slic` or `@deffun` body, in the forms `lbeta`
  takes: two ints or reals, a scalar with a vector, row vector, matrix or real
  array, or two containers of one kind. It used to fail with `Could not find
  lchoose in model, builtin, … or Main!`. A `@juliacompat` helper gets its Julia
  method too, with Stan Math's values, domain error and NaN rule.

## v0.2.4

- **A custom family's sized draw types an untyped observation.** For a family
  whose draw is a whole vector or matrix and whose only predictive companion is
  the sized-token form (`foo_rng(vector[n], mu::vector[n], …)::vector[n]`), an
  untyped `y ~ foo(mu, …)` is now a `vector[n]` whenever the family's other
  arguments carry `n`, with no `@lhs` on the density. This is the shape of a
  forecast's values-free `maybecv(:y)` observation (per cell in a `plate` or
  `@plate for`), of the response a prior program omits, and of a latent
  parameter of the family. Such a `y` used to be a scalar: its re-draw asked
  for a scalar `foo_rng`, and a vector function of the draw failed to type. A
  size that only the token carries still leaves `y` a scalar, and that error
  now says how to give it a shape.

## v0.2.3

- **A sub-model's own data is scoped to its call, like its parameters.** Data
  a sub-model binds itself — a value fixed with `Base.merge(sub, (; k = v))`,
  bound with `sub(; k = v)` before the call, or given to `@slic (; k = v)` — is
  now declared under the receiving LHS (`hx_k` for `hx ~ sub(…)`; nested calls
  compose, `o_w_k`). It used to be declared as plain `k`, so two calls binding
  different values shared one data variable and silently read the first value
  (two HSGP terms fixed to length scales 0.3 and 0.9 both used 0.3). Data the
  caller passes by keyword (`sub(; k = caller_k)`) keeps the caller's name. The
  data names a program declares for such a sub-model change accordingly, in the
  Stan code, `stan_data`, the descriptor's inputs and re-binding
  (`stan_model(m)(; hx_k = …)`). Two bindings that still declare one data name
  with different values are refused, naming both values.

## v0.2.2

- **A RaggedVector selects groups and sums them as Julia does.** `rv[idx]`
  with an integer array, a range or a comparison mask is the groups `idx` as a
  RaggedVector, for ragged data, a plate result, an arithmetic result and a
  `@deffun` argument (a `RaggedMatrix` selects matrices the same way); it used
  to fail to trace. `sum(rv)` is `rv[1] + rv[2] + …` (groups of equal length,
  checked by Stan) and `mean(rv)` is `sum(rv) / length(rv)`; both used to
  transpile to an undeclared `sum_RaggedVector` / `mean_RaggedVector` that
  stanc rejected. `sum(rv.mem)` is the total of every entry. `sd(rv)`, which
  emitted an undeclared `sd_RaggedVector` the same way, is refused when the
  program is built, naming `sd(rv[g])` and `sd(rv.mem)`.
- **A computed `@plate for` / `@scan` local is a loop local, not an output.**
  A bare `tmp = …` (or `tmp::T = …`, or an `=` binding of a `laplace_marginal`
  do block) in an annotated loop body that reads a parameter is now a Stan local
  declared inside the loop of each block that reads it, as the annotated-loop
  scoping decision specified, instead of a per-cell `transformed parameters` /
  `generated quantities` array. Its `loop_<i>_<name>` output, and for a ragged
  or varying-size value its `__pl_len`/`__pl_end` sizing data, are gone from
  the draws and the descriptor; write `tmp[i] = …` to keep a value. A local
  computed from data alone stays in `transformed data`; `~` locals, indexed
  arrays and every `plate(...) do` cell binding are stored as before. A typed
  `=` local now also works inside a nested annotated loop.
- **Arrays of rank three or more are data.** A real `Array{<:Real,N}` data
  kwarg with `N ≥ 3` is declared as an array of matrices over its last two
  dimensions (`array[A_d1] matrix[A_d2, A_d3] A;`) and an integer one as
  `array[A_d1, A_d2, A_d3] int A;`, with the sizes `A_d1`, … added as data.
  `A[i, j, k]` reads the same element as in Julia, and `A[i]` is the `i`th
  matrix. It used to fail with "Do not know how to handle `stan_type(A, …)`".
- **A vector of matrices is ragged matrix data.** A `Vector{<:AbstractMatrix{<:Real}}`
  data kwarg (one design matrix per group, say) ingests as a `RaggedMatrix`,
  as a vector of vectors ingests as a `RaggedVector`: `X[g]` is the `g`th matrix
  and `length(X)` the number of matrices, in the model body, in a plate cell, as
  a plate positional, and passed to a submodel or a `@deffun`. Stan receives one
  tuple of the column-major values, ends, rows and columns. It used to fail with
  "Do not know how to handle `stan_type(X, …)`".
- **Tuple inputs and outputs in the model descriptor.** `ModelInput` and
  `ModelOutput` gain a trailing `fields`: for a Stan tuple entry (a ragged
  vector, a table, `NamedTuple` or `Tuple` data, a record a `@deffun` returns)
  one row per component in tuple order with its `type`, `size`, nested
  `fields` and `value` (inputs) or `dims` (outputs); `(;)` otherwise. Component
  sizes such as a ragged `y`'s `y_mem_n`/`y_ends_n` or a table's `df_nrow` are
  now `derived`, so `required_inputs` no longer asks for them. Code that
  constructs these structs positionally must pass the new field.
- **`NamedTuple`/`Tuple` data with a ragged field encodes.** Its value now holds
  the field's ingested `(mem, ends)` form, as a top-level ragged input does;
  before, `prepare_for_stan` failed on the raw vector of vectors.

## v0.2.1 — additive transpiler features since v0.2.0

**Non-breaking** — additive to the `v0.2.0` transpiler API.

- **Observation / likelihood submodels — `data ~ submodel(...)`.** A submodel
  can now be embedded with observed data on the LHS: it `return`s its single
  internal sampling statement (the *observation slot*) that the outer data binds
  to, so the submodel emits its own `obs ~ family(...)` likelihood and carries
  its own observation-model parameters. Each observation stream becomes one
  removable line (`some_data ~ some_stream(; state...)`) with no `Base.merge`.
  The existing kwarg form (`nominal ~ submodel(; data, ...)`) is unchanged, and
  the resulting log-density is byte-identical to the hand-written `Base.merge`
  composition.
- **Collected-type `plate` LHS — `rv::matrix[K,N] ~ plate(...)`.** A `plate`
  result may be declared with its collected type; the per-cell result form is
  now rejected with a clear error. A typed-LHS `~` distribution additionally
  checks support agreement and errors on a mismatch.
- **Location-first sized-token `_rng` overloads.** Generated-quantities `_rng`
  overloads for the location-first 3-arg families (`skew_normal`,
  `exp_mod_normal`, `skew_double_exponential`, `pareto_type_2`, and `student_t`)
  now accept a vector leading location, fixing GQ draws for regression-style
  likelihoods such as `y ~ skew_double_exponential(mu_vec, sigma_vec, tau)`.
- **Prior-only programs lower to `generated quantities`.** A likelihood-free
  (`data`-less) `@slic` program now lowers every parameter, plate and fill to a
  `fixed_param` generated-quantities draw instead of running NUTS over the
  prior. `ordered` / `positive_ordered` priors deliberately stay sampled (no
  family `_rng` yields a sorted vector), and an improper `flat()` prior that
  would be re-drawn now errors clearly at trace time.
- **Explicit-`N` `multinomial` family.** A native `multinomial` family taking an
  explicit trial count `N`, composable with custom count-composition densities.
- **Complete `multi_normal_cholesky` likelihood triad.** Density, pointwise
  log-likelihood (`_lpdfs`), and `_rng` for `multi_normal_cholesky`.
- **`to_int` real→int conversion primitive.** Stan's `to_int` is registered as a
  native builtin (scalar `(real,) => int`, array `(real[n],) => int[n]`). Because
  StanBlocks places deterministic functions of data in `transformed data` (where
  the argument is data-qualified), a data-side `to_int(round(x))` satisfies
  Stan's data-qualifier contract with no annotation.
- **`csr_matrix_times_vector` sparse-CSR product.**
  `csr_matrix_times_vector(m, n, w, v, u, b) :: vector[m]` — the load-bearing
  sparse `A*b` primitive for compressed-row processes (e.g. spline `Rt`).
- **`row_vector` arithmetic + `append_col`.** The vector/matrix operator family
  is mirrored onto `row_vector` (unary minus, scalar scaling, `±` same-shape,
  `row_vector * matrix`), and `append_col` gains the column-wise
  `row_vector ++ row_vector => row_vector` concatenation plus scalar
  prepend/append forms.
- **Tuple `p[i]` element access.** Indexing a positional tuple returned by a
  `@deffun` with `p[i]` now agrees with `getfield`: it emits `p.N` and resolves
  the element type from the tuple (previously it emitted an invalid bracket and
  typed the element `anything`).
- **int/real 2-D array row-slice `y[i, :]`.** Row-slicing an `int[m,n]` /
  `real[m,n]` array is now typed (mirroring the existing `matrix` rows), so an
  int-array row-slice assignment inside a custom `_rng` transpiles; the
  `tracetype`-error formatter was hardened alongside.
- **Clearer `@deffun` errors for dimensionless container args.** A bare,
  dimensionless container argument (`I::matrix`, `w::vector`) in a `@deffun`
  signature is now rejected at signature parse with a message naming the
  argument and the required `matrix[m, n]` / `vector[n]` form, instead of
  surfacing later as an opaque `::anything` tracetype error.

## v0.2.0 — StanBlocks is now a Julia→Stan transpiler

**Breaking.** StanBlocks has been rebuilt around a single purpose: a Julia
frontend that transpiles one model definition to Stan source and, via
BridgeStan, to a differentiable log-density. The previous, `Distributions`-based
collection of Julia log-density implementations of `posteriordb` models (the
`v0.1.x` line) has been **removed**. Code that relied on the old
Julia-implementation API will not work on `v0.2.0`; pin `StanBlocks = "0.1"` to
stay on the previous package.

The transpiler surface (see the
[README](README.md) and the
[feature atlas](https://nsiccha.github.io/StanBlocks.jl/dev/feature-atlas)):

- **Activity analysis & inference** — automatic block placement; inferred types,
  shapes, and constraints for model bodies and user-defined functions.
- **Composition** — anonymous and named typed-positional sub-models, post-hoc
  `Base.merge` variants, and first-class cross-validation (`cv`) with correct
  density-taint handling.
- **Structured data & `plate`** — ragged data, ragged constrained parameters,
  `EachCol` / `EachRow` views, and compiler-owned independent-cell `plate` loops
  (scalar, fixed-vector, selected ragged/constrained cells).
- **Functions** — defaults, keyword arguments, varargs, higher-order functions,
  Julia-style multiple dispatch, automatic shape extraction, `@deffun`,
  `@inline` UDFs with caller-scope mutation, `@stan_assert`, `return_type_of`,
  and `@juliacompat` / `@stanonly`.
- **Closures** — lifted into generated Stan functions with captured data and
  parameters as explicit trailing arguments; likelihood activity follows the
  captures (ODE-friendly).
- **Distributions** — author-your-own triad (`_lpdf` / `_lpdfs` / `_rng`,
  `@lhs` / `@lpxf`); `weighted`, `truncated`, `censored`, `interval_censored`;
  fused GLM families.
- **Scientific computing** — ODE solvers, Torsten-style pharmacometrics
  signatures, Gaussian-process helpers, and `reduce_sum`.
- **Generated quantities** — automatic pointwise log-likelihood and predictive
  draws; automatic imputation of partly-missing continuous outcomes.
- **Reflection & ergonomics** — executable model descriptors, user-defined types
  (`@usertype`), transparent expansion of user Julia macros inside model bodies,
  and approximate Blue-style formatting.

The dependency set changed accordingly: `BridgeStan`, `StanLogDensityProblems`,
`Tables`, `JSON`, and `LogDensityProblems` are now the runtime deps; `PosteriorDB`
is a weak dependency (the `PosteriorDBExt` extension).

## v0.1.0 – v0.1.5

The original `Distributions`-based Julia log-density implementations of
`posteriordb` models, with the Stan transpiler present only as experimental
extensions. See the git history for details.
