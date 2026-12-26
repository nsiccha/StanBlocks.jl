"""
A loop in the emitted Stan does what Julia's does, round by round.

`for i in a, j in b` is one loop in Julia: `break` leaves all of it, and each round binds
both variables anew. The emitted Stan has a loop for each, so `break` left the inner one
only (todo 12ur3y7).

Julia evaluates what a loop goes through once, before the loop. The emitted Stan reads an
entry of it in every round, so it saw what the body had changed (todo 1s4msap).

The write into a static vector gives the variable a new value, so a loop over a static vector
that writes into it went on through the old one in Julia (todo 05f4x2r).

`f.(r)` and `jbroadcasted(f, r)` went through the first entry of a row vector only, because
they took its length from the first dimension (todo 0p3gu8j).
"""
@testmodule LoopRounds begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    using StanBlocks.StaticArrays: SVector
    const X = [1.0, 2.0, 4.0]
    @deffun @juliacompat begin
        lr_pair(x::vector[k]) = begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; a end
        lr_same(x) = begin x end
        @inline lr_same_inline(x) = begin x end
        lr_table(x::vector[k]) = begin M::matrix[2, k]; M[1] = x'; M[2] = 2.0 * x'; M end
        lr_mats(x::vector[k]) = begin a::matrix[2, k, k]; a[1] = x * x'; a[2] = 2.0 * x * x'; a end
    end
    # Each body with its value for `X`. `a` holds `x` and `2x`, or `x * x'` and `2 * x * x'`.
    const JOINT = (
        ranges = (3.0, :(for j in 1:2, i in 1:3; s += j * x[i]; if i > 1; break; end; end)),
        and = (3.0, :(for j in 1:2, i in 1:3; s += j * x[i]; i > 1 && break; end)),
        otherwise = (12.0, :(for j in 1:2, i in 1:3; if i == 1; s += x[i]; elseif i == 2; s += 10.0; else; s += 1.0; break; end; end)),
        three = (7.0, :(for h in 1:2, j in 1:2, i in 1:3; s += h * j * x[i]; if i + j > 3; break; end; end)),
        dependent = (7.0, :(for j in 1:3, i in 1:j; s += j * x[i]; if i > 1; break; end; end)),
        entries = (3.0, :(a::vector[2, k] = lr_pair(x); for e in a, i in 1:3; s += e[i]; if i > 1; break; end; end)),
        numbered = (3.0, :(for (j, e) in enumerate(x), i in 1:3; s += j * e * x[i]; if i > 1; break; end; end)),
        same_name = (3.0, :(for i in 1:2, i in 1:3; s += x[i]; if i > 1; break; end; end)),
        in_a_loop = (209.0, :(for h in 1:2; for j in 1:2, i in 1:3; s += h * j * x[i]; if i > 1; break; end; end; s += 100.0; end)),
        in_a_while = (9.0, :(h = 0; while h < 2; h += 1; for j in 1:2, i in 1:3; s += h * j * x[i]; if i > 1; break; end; end; end)),
        in_a_joint = (6.0, :(for h in 1:2, g in 1:2; for j in 1:2, i in 1:3; s += j * x[i]; if i > 1; break; end; end; if h + g > 2; break; end; end)),
        one_after_another = (10.0, :(for j in 1:2, i in 1:3; s += j * x[i]; if i > 1; break; end; end; for j in 1:2, i in 1:3; s += j * x[i]; if i > 2; break; end; end)),
        # A `break` that leaves a loop inside, and `continue`, stay as they are.
        inner_only = (33.0, :(for j in 1:2, i in 1:3; for l in 1:3; if l > i; break; end; s += j * x[l]; end; end)),
        continued = (15.0, :(for j in 1:2, i in 1:3; if i == 2; continue; end; s += j * x[i]; end)),
        nested = (9.0, :(for j in 1:2; for i in 1:3; s += j * x[i]; if i > 1; break; end; end; end)),
        # The body assigns a variable of the loop, or writes into it.
        assigned = (21.0, :(for j in 1:2, i in 1:3; s += j * x[i]; j = 5; end)),
        assigned_number = (21.0, :(for e in x, i in 1:2; s += e * i; e = 0.0; end)),
        assigned_dependent = (28.0, :(for j in 1:3, i in 1:j; s += j * x[i]; j = 1; end)),
        assigned_break = (20.0, :(for j in 1:3, i in 1:2; s += j * x[i]; j = 5; s += j; if s > 14.0; break; end; end)),
        written_break = (12.0, :(a::vector[2, k] = lr_pair(x); for e in a, i in 1:3; s += e[i]; e[3] = 7.0; if s > 11.0; break; end; end)),
        written_last = (26.0, :(a::vector[2, k] = lr_pair(x); for i in 1:3, e in a; s += e[i]; e[i] = 7.0; s += e[i]; if i > 1; break; end; end)),
        assigned_parts = (21.0, :(w = 0.0; for e in x, i in 1:2; s += e * i; (e, w) = (0.0, 1.0); end)),
        # A variable outside the loop with the name of one of its variables stays as it is.
        outer_assigned = (31.0, :(j = 10.0; for j in 1:2, i in 1:3; s += j * x[i]; j = 5; end; s += j)),
        outer_written = (15.0, :(a::vector[2, k] = lr_pair(x); e = 1.0 * x; for e in a, i in 1:3; s += e[i]; e[3] = 7.0; if s > 11.0; break; end; end; s += e[1] + e[2])),
        outer_loop = (63.0, :(for j in 1:2; for j in 1:2, i in 1:3; s += j * x[i]; j = 5; end; s += 7.0 * j; end)),
        outer_size = (24.0, :(for k in 1:2, i in 1:3; s += k * x[i]; k = 5; end; s += k)),
        outer_argument = (28.0, :(for x in 1:2, i in 1:3; s += x * i; x = 5; end; s += sum(x) + 3.0)),
    )
    const SOURCES = (
        assigned = (3.0, :(a::vector[2, k] = lr_pair(x); for e in a; a = lr_pair(2.0 * x); s += e[1]; end)),
        assigned_matrices = (3.0, :(a::matrix[2, k, k] = lr_mats(x); for e in a; a = lr_mats(2.0 * x); s += e[1, 1]; end)),
        assigned_vector = (7.0, :(v = 1.0 * x; for e in v; v = 2.0 * v; s += e; end)),
        updated = (7.0, :(v = 1.0 * x; for e in v; v += x; s += e; end)),
        assigned_parts = (10.0, :(v = 1.0 * x; w = 0.0; for e in v; (v, w) = (2.0 * v, 1.0); s += e + w; end)),
        slice = (3.0, :(a::vector[2, k] = lr_pair(x); for v in a[1:2]; a[2] = 5.0 * x; s += v[1]; end)),
        slice_of_numbers = (7.0, :(v = 1.0 * x; for e in v[1:3]; v[2] = 9.0; s += e; end)),
        slice_of_matrices = (3.0, :(a::matrix[2, k, k] = lr_mats(x); for e in a[1:2]; a[2, 1, 1] = 9.0; s += e[1, 1]; end)),
        row = (7.0, :(M = x * x'; for m in M[1]; M[1, 2] = 9.0; s += m; end)),
        call = (3.0, :(y = 1.0 * x; for v in lr_pair(y); y[1] = 9.0; s += v[1]; end)),
        end_of_range = (7.0, :(n = 3; for i in 1:n; n = 1; s += x[i]; end)),
        computed_end = (3.0, :(n = 1; for i in 1:(n + 1); n = 2; s += x[i]; end)),
        numbered = (17.0, :(v = 1.0 * x; for (i, e) in enumerate(v); v = 2.0 * v; s += i * e; end)),
        zipped = (42.0, :(v = 1.0 * x; for (d, e) in zip(x, 2.0 * v); v[3] = 0.0; s += d * e; end)),
        inner = (15.0, :(v = 1.0 * x; for i in 1:2, e in i * v; v[3] = 1.0; s += e; end)),
        inner_break = (7.0, :(v = 1.0 * x; for i in 1:2, e in i * v; v[3] = 1.0; s += e; if s > 5.0; break; end; end)),
        in_a_loop = (258.0, :(v = 1.0 * x; for e in 2.0 * v; for d in 3.0 * v; v[1] = 0.0; s += d * e; end; end)),
        # The result of a function is a value, also where it is the array itself in Julia.
        converted = (7.0, :(v = 1.0 * x; for e in to_vector(v); v[2] = 9.0; s += e; end)),
        returned = (7.0, :(v = 1.0 * x; for e in lr_same(v); v[2] = 9.0; s += e; end)),
        # Julia sees what is written into an array by index.
        written_entry = (14.0, :(a::vector[2, k] = lr_pair(x); for m in a[1]; a[1, 2] = 9.0; s += m; end)),
        written_vector = (14.0, :(v = 1.0 * x; for e in v; v[2] = 9.0; s += e; end)),
        written_numbered = (31.0, :(v = 1.0 * x; for (i, e) in enumerate(v); v[2] = 9.0; s += i * e; end)),
        written_zipped = (35.0, :(v = 1.0 * x; for (d, e) in zip(x, v); v[2] = 9.0; s += d * e; end)),
        written_both = (23.0, :(v = 1.0 * x; w = 1.0 * x; for (d, e) in zip(v, w); v[2] = 9.0; w[3] = 1.0; s += d * e; end)),
        written_first = (28.0, :(v = 1.0 * x; for e in v, j in 1:2; v[2] = 9.0; s += e; end)),
        written_inner = (28.0, :(v = 1.0 * x; for j in 1:2, e in v; v[2] = 9.0 * j; s += e; end; s -= 9.0)),
        written_later = (84.0, :(v = 1.0 * x; for e in v; v[1] = 9.0; for d in v; v[2] = 1.0; s += d * e; end; end)),
        written_by_name = (14.0, :(a::vector[2, k] = lr_pair(x); j = 1; for e in a[j]; a[1, 2] = 9.0; s += e; end)),
        # A row of a matrix is a copy, also in an array of matrices.
        written_numbers = (7.0, :(a::real[2, k] = rep_array(0.0, 2, k); for i in 1:3; a[1, i] = x[i]; end; for m in a[1]; a[1, 2] = 9.0; s += m; end)),
        written_index = (7.0, :(a::vector[2, k] = lr_pair(x); idx::int[2]; idx[1] = 1; idx[2] = 2; for m in a[idx[1]]; idx[1] = 2; s += m; end)),
        written_index_and_entry = (14.0, :(a::vector[2, k] = lr_pair(x); idx::int[2]; idx[1] = 1; idx[2] = 2; for m in a[idx[1]]; idx[1] = 2; a[1, 2] = 9.0; s += m; end)),
        assigned_index = (14.0, :(a::vector[2, k] = lr_pair(x); j = 1; for m in a[j]; j = 2; a[1, 2] = 9.0; s += m; end)),
        written_in_steps = (3.0, :(a::vector[2, k] = lr_pair(x); for v in a[1:2]; a[2][1] = 9.0; s += v[1]; end)),
        read_in_steps = (28.0, :(a::vector[2, k] = lr_pair(x); for e in 2.0 * a[2]; a[2][2] = 0.0; s += e; end)),
        converted_entry = (7.0, :(a::vector[2, k] = lr_pair(x); for m in to_vector(a[1]); a[1, 2] = 9.0; s += m; end)),
        written_end = (3.0, :(n::int[2]; n[1] = 3; n[2] = 1; for i in 1:n[1]; n[1] = 5; s += 1.0; end)),
        written_slice = (3.0, :(a::vector[2, k] = lr_pair(x); for v in a[1:2]; a[2, 1] = 9.0; s += v[1]; end)),
        written_row = (7.0, :(v = 1.0 * x; for e in v'; v[2] = 9.0; s += e; end)),
        written_choice = (7.0, :(v = 1.0 * x; for e in (s < 1.0 ? v : x); v[2] = 9.0; s += e; end)),
        inlined = (7.0, :(v = 1.0 * x; for e in lr_same_inline(v); v[2] = 9.0; s += e; end)),
        called = (7.0, :(v = 1.0 * x; for e in to_vector(v); lr_first!(v); s += e; end)),
        # The variable is a copy of the entry, so it can be assigned as a part of a tuple.
        assigned_in_tuple = (14.0, :(w = 0.0; for e in x; (e, w) = (2.0 * e, 1.0); s += e; end)),
        written_part = (5.0, :(a::matrix[2, k, k] = lr_mats(x); for m in a[1, 1]; a[1, 1, 2] = 1.0; s += m; end; s -= 2.0)),
        written = (10.0, :(a::vector[2, k] = lr_pair(x); for e in a; a[2, 1] = 9.0; s += e[1]; end)),
        # A new vector in the place of the entry is another one: the loop goes on through the old one.
        stored_entry = (7.0, :(a::vector[2, k] = lr_pair(x); for m in a[1]; a[1] = 3.0 * x; s += m; end)),
        stored_by_name = (7.0, :(a::vector[2, k] = lr_pair(x); j = 1; for m in a[j]; a[1] = 3.0 * x; s += m; end)),
        stored_update = (7.0, :(a::vector[2, k] = lr_pair(x); for m in a[1]; a[1] += x; s += m; end)),
        stored_numbered = (17.0, :(a::vector[2, k] = lr_pair(x); for (i, m) in enumerate(a[1]); a[1] = 3.0 * x; s += i * m; end)),
        stored_matrix = (49.0, :(a::matrix[2, k, k] = lr_mats(x); for m in a[1]; a[1] = 3.0 * x * x'; s += m; end)),
        filled_entry = (19.0, :(a::vector[2, k] = lr_pair(x); for m in a[1]; a[1] .= 3.0 * x; s += m; end)),
        stored_other = (14.0, :(a::vector[2, k] = lr_pair(x); for m in a[1]; a[2] = 3.0 * x; a[1, 2] = 9.0; s += m; end)),
        stored_later = (6.0, :(a::vector[2, k] = lr_pair(x); for e in a; a[2] = 5.0 * x; s += e[1]; end)),
        # The index tells that the body stores and writes another entry.
        stored_before = (7.0, :(a::vector[2, k] = lr_pair(x); i = 2; for m in a[i - 1]; a[i] = m * x; a[i, 1] = 2.0; s += m; end)),
        stored_after = (14.0, :(a::vector[2, k] = lr_pair(x); for i in 1:1, m in a[i + 1]; a[i] = m * x; a[i, 1] = 2.0; s += m; end)),
        # A loop over a matrix goes through its numbers, column by column.
        numbers = (112.0, :(M = lr_table(x); for m in M; s = 2.0 * s + m; end)),
        numbers_computed = (49.0, :(for m in x * x'; s += m; end)),
        numbers_computed_numbered = (329.0, :(for (i, m) in enumerate(x * x'); s += i * m; end)),
        numbers_computed_collected = (98.0, :(s += sum([2.0 * m for m in x * x']))),
        numbers_transposed = (95.0, :(M = lr_table(x); i = 0; for m in (M')'; i += 1; s += i * m; end)),
        numbers_written = (28.0, :(M = lr_table(x); for m in M; M[1, 3] = 11.0; s += m; end)),
        numbers_numbered = (95.0, :(M = lr_table(x); for (i, m) in enumerate(M); s += i * m; end)),
        numbers_zipped = (57.0, :(M = lr_table(x); v = append_row(x, x); for (d, m) in zip(v, M); s += d * m; end)),
        numbers_joint = (19.0, :(M = lr_table(x); for m in M, i in 1:2; s += i * m; if s > 17.0; break; end; end)),
        numbers_entry = (112.0, :(a::matrix[2, 2, k]; a[1] = lr_table(x); a[2] = 2.0 * a[1]; for m in a[1]; s = 2.0 * s + m; end)),
        numbers_entry_written = (21.0, :(a::matrix[2, 2, k]; a[1] = lr_table(x); a[2] = 2.0 * a[1]; for m in a[1]; a[1, 2, 3] = 9.0; s += m; end)),
        numbers_of_array = (112.0, :(a::real[2, k]; for i in 1:2, j in 1:3; a[i, j] = i * x[j]; end; for m in a; s = 2.0 * s + m; end)),
        numbers_of_integers = (37.0, :(a::int[2, 2]; a[1, 1] = 1; a[2, 1] = 3; a[1, 2] = 5; a[2, 2] = 7; for m in a; s = 2.0 * s + m; end)),
        numbers_table = (1704.0, :(M = lr_table(x); t = [2.0 * m for m in M]; s = 100.0 * t[2, 3] + 10.0 * t[1, 2] + t[1, 3] + 2.0 * t[2, 2] + 20.0 * rows(t))),
        numbers_table_numbered = (42.0, :(M = lr_table(x); t = [i + m for (i, m) in enumerate(M)]; s = sum(t))),
        numbers_table_position = (354.0, :(M = lr_table(x); t = [1.0 * i for (i, m) in enumerate(M)]; s = 100.0 * t[1, 2] + 10.0 * t[1, 3] + 2.0 * t[2, 1])),
        table_in_order = (123456.0, :(n = 0.0; next = z -> (n += 1.0; n); t = [next(i) for i in 1:2, j in 1:3]; for j in 1:3, i in 1:2; s = 10.0 * s + t[i, j]; end)),
        size_only = (14.0, :(v = 1.0 * x; for i in 1:num_elements(v); v[i] = 2.0 * v[i]; s += v[i]; end)),
    )
    # `r` is the row `[3, 4, 5]`, and a row times the column `x` is their outer product.
    const ROWS = (
        dotted = (105.0, :(s = sum(lr_one.(r) .* x))),
        dotted_twice = (126.0, :(s = sum(lr_one.(lr_one.(r)) .* x))),
        dotted_rows = (182.0, :(s = sum(lr_product.(r, M[1]) .* x))),
        dotted_number = (168.0, :(s = sum(lr_product.(r, 2.0) .* x))),
        number_first = (168.0, :(s = sum(lr_product.(2.0, r) .* x))),
        dotted_column = (84.0, :(s = sum(lr_product.(r, x)))),
        closure = (105.0, :(s = sum((z -> z + 1.0).(r) .* x))),
        integers = (2.0, :(s = 1.0 * sum(lr_large.(r)))),
        element_loop = (62.0, :(s = sum(jbroadcasted(lr_product, r, 2.0) .* x))),
        row_and_column = (99.0, :(s = sum(jbroadcasted(lr_product, r, x) .* x))),
        column_and_row = (99.0, :(s = sum(jbroadcasted(lr_product, x, r) .* x))),
        mapped = (38.0, :(s = sum(jmap(lr_one, r) .* x))),
    )
    @deffun @juliacompat begin
        lr_one(z::real)::real = begin z + 1.0 end
        lr_product(z::real, y::real)::real = begin z * y end
        lr_large(z::real)::int = begin z > 3.5 ? 1 : 0 end
    end
    # A function `f!` has no Julia method of its own.
    lr_first!(v::AbstractVector) = (v[3] = 0.0; v)
    for (kind, cases) in ((:joint, JOINT), (:source, SOURCES), (:row, ROWS)), (name, (_, loop)) in pairs(cases)
        rows = kind === :row ? Any[:(M = rep_matrix(1.0, 3, 3)), :(for i in 1:3, j in 1:3; M[i, j] = 2.0 * (i - 1) + j; end), :(r = M[2])] : Any[]
        body = Expr(:block, rows..., :(s = 0.0), (Meta.isexpr(loop, :block) ? loop.args : [loop])..., :s)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:lr_, kind, :_, name))(x::vector[k])::real = $body))
    end
    @deffun begin
        @inline lr_inlined(x::vector[k]) = begin v = 1.0 * x; s = 0.0; for e in 2.0 * v; v = 0.0 * v; s += e; end; s end
        # Each entry is the same draw.
        lr_draw_rng(x::vector[k])::real = begin s = 0.0; for e in rep_vector(normal_rng(x[1], 1.0), 3); s = s == 0.0 ? e : s == e ? e : 1000.0; end; s end
        lr_collected_rng(x::vector[k])::real = begin d = [1.0 * e for e in rep_vector(normal_rng(x[1], 1.0), 3)]; d[3] - d[1] end
        lr_squared_rng(x::vector[k])::real = begin d = [e - e for e in rep_vector(normal_rng(x[1], 1.0), 3)]; sum(d) end
        lr_numbered_rng(x::vector[k])::real = begin d = [e + i for (i, e) in enumerate(rep_vector(normal_rng(x[1], 1.0), 3))]; d[3] - d[1] end
        lr_table_rng(x::vector[k])::real = begin d = [e + i for i in 1:2, e in rep_vector(normal_rng(x[1], 1.0), 3)]; d[2, 3] - d[1, 1] end
        lr_zipped_rng(x::vector[k])::real = begin s = 0.0; for (d, e) in zip(x, rep_vector(normal_rng(x[1], 1.0), 3)); s = s == 0.0 ? e : s == e ? e : 1000.0; end; s end
        # As many rounds as one draw says.
        lr_count_rng(x::vector[k])::real = begin n = 0; for i in 1:poisson_rng(x[3]); n += 1; end; m = num_elements([1.0 * i for i in 1:(poisson_rng(x[3]) + 1)]); n < 100 && m > 0 ? 0.0 : 1.0 end
        lr_default(x::vector[k]; y = begin t = 0.0; for j in 1:2, i in 1:3; t += j * x[i]; if i > 1; break; end; end; t end)::real = begin y end
        lr_uses_default(x::vector[k])::real = begin lr_default(x) end
        lr_default_source(x::vector[k], y = begin v = 1.0 * x; t = 0.0; for e in v; v = 2.0 * v; t += e; end; t end)::real = begin y end
        lr_written_by_call(x::vector[k])::real = begin v = 1.0 * x; s = 0.0; for e in 2.0 * v; lr_first!(v); s += e; end; s end
        lr_first!(v::vector[k]) = begin v[3] = 0.0; end
        lr_last_variable(x::vector[k])::real = begin s = 0.0; for j in 1:2, i in 1:3; i = 1; s += j * x[i]; end; s end
        lr_ordinary(x::vector[k])::real = begin s = 0.0; for j in 1:2, e in x; s += j * e; end; for e in 2.0 * x; s += e; end; s end
    end
    # The generated quantities `v_i`, one for each call.
    values_of(calls) = begin
        model = Core.eval(@__MODULE__, :(@slic (; K=3, obs=0.2) begin
            x::vector[K] ~ normal(0.0, 1.0)
            obs ~ normal(x[1], 1.0)
            $([:($(Symbol(:v_, i)) = $c) for (i, c) in enumerate(calls)]...)
        end))
        p = Base.invokelatest(() -> instantiate(stan_model(model)))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(calls)]
    end
end

@testitem "slic: a loop with several variables is one loop for break and assignments" tags=[:slic, :bridgestan, :regression] setup=[LoopRounds] begin
    L = LoopRounds
    calls = [:($(Symbol(:lr_joint_, name))(x)) for name in keys(L.JOINT)]
    @testset "$name" for (name, (want, _), stan) in zip(keys(L.JOINT), L.JOINT, L.values_of(calls))
        @test getproperty(L, Symbol(:lr_joint_, name))(L.X) ≈ want
        @test getproperty(L, Symbol(:lr_joint_, name))(L.SVector(L.X...)) ≈ want
        @test stan ≈ want
    end
    @test_throws "the loop body assigns its loop variable `i`" L.values_of([:(lr_last_variable(x))])
end

@testitem "slic: a loop evaluates what it goes through once" tags=[:slic, :bridgestan, :regression] setup=[LoopRounds] begin
    using StanBlocks
    L = LoopRounds
    calls = [:($(Symbol(:lr_source_, name))(x)) for name in keys(L.SOURCES)]
    @testset "$name" for (name, (want, _), stan) in zip(keys(L.SOURCES), L.SOURCES, L.values_of(calls))
        @test getproperty(L, Symbol(:lr_source_, name))(L.X) ≈ want
        # `lr_first!` of a static vector is an error in Julia.
        name === :called || @test getproperty(L, Symbol(:lr_source_, name))(L.SVector(L.X...)) ≈ want
        @test stan ≈ want
    end
    @test L.values_of([:(lr_inlined(x)), :(lr_uses_default(x)), :(lr_default_source(x)), :(lr_written_by_call(x)), :(lr_count_rng(x))]) ≈ [14.0, 3.0, 7.0, 14.0, 0.0]
    # Both a new vector in the place of the entry and a write into it: no variable stands for that.
    Core.eval(L, :(@deffun @juliacompat lr_mixed(x::vector[k])::real = begin a::vector[2, k] = lr_pair(x); s = 0.0; for m in a[1]; a[1, 2] = 9.0; a[1] = 3.0 * x; s += m; end; s end))
    @test L.lr_mixed(L.X) ≈ 14.0
    @test_throws "Give the loop a variable of its own" L.lr_mixed(L.SVector(L.X...))
    @test_throws "`a` is read before a call or in a loop" L.values_of([:(lr_mixed(x))])
    # A computed matrix is computed once, before the loop.
    Core.eval(L, :(@deffun lr_product(x::vector[k])::real = begin s = 0.0; for m in x * x'; s += m; end; s end))
    product = Core.eval(L, :(@slic (; K=3, obs=0.2) begin x::vector[K] ~ normal(0.0, 1.0); obs ~ normal(x[1], 1.0); v = lr_product(x) end))
    @test count("(x * (x'))", stan_code(product)) == 1
    draws = L.values_of([:(lr_draw_rng(x)), :(lr_zipped_rng(x)), :(lr_collected_rng(x)), :(lr_squared_rng(x)), :(lr_numbered_rng(x)), :(lr_table_rng(x))])
    @test draws[1] < 100.0
    @test draws[2] < 100.0
    @test draws[3:6] ≈ [0.0, 0.0, 2.0, 1.0]
    # A comprehension with a matrix and another generator would have three dimensions.
    Core.eval(L, :(@deffun lr_three_dimensions(x::vector[k])::real = begin t = [m * i for m in lr_table(x), i in 1:2]; t[1, 1] end))
    @test_throws "Go through its rows and columns instead" L.values_of([:(lr_three_dimensions(x))])
    # Where nothing changes, no variable is added.
    model = Core.eval(L, :(@slic (; K=3, obs=0.2) begin x::vector[K] ~ normal(0.0, 1.0); obs ~ normal(lr_ordinary(x), 1.0) end))
    code = Base.invokelatest(StanBlocks.stan.stan_code, L.stan_model(model))
    @test !occursin("__loop", code)
end

@testitem "slic: an element loop goes through all entries of a row" tags=[:slic, :bridgestan, :regression] setup=[LoopRounds] begin
    L = LoopRounds
    calls = [:($(Symbol(:lr_row_, name))(x)) for name in keys(L.ROWS)]
    @testset "$name" for (name, (want, _), stan) in zip(keys(L.ROWS), L.ROWS, L.values_of(calls))
        @test getproperty(L, Symbol(:lr_row_, name))(L.X) ≈ want
        @test getproperty(L, Symbol(:lr_row_, name))(L.SVector(L.X...)) ≈ want
        @test stan ≈ want
    end
end
