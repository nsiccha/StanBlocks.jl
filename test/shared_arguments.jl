"""
A function can get the same array as two arguments. A second name for it (`c = v`) is a copy in Stan
code, and in Julia it had what the function wrote through the other argument. Such a function gave two
different results without a message. A computed argument (`1.0 * w`) that a function writes into
stopped with an internal error.
"""
@testmodule SharedArguments begin
    using StanBlocks
    import StanBlocks.stan: stan_code, @usertype
    using StanBlocks.StaticArrays: SVector
    @usertype struct SABox
        c::vector
        s::real
    end
    @deffun @juliacompat begin
        @inline sa_put(v, z) = begin v[1] = z; sum(v) end
        @inline sa_same(v) = begin v end
        @inline sa_same_deep(v) = begin a = v; a end
        @inline sa_first(b, z) = begin b[1][1] = z; 0.0 end
        @inline sa_new(b, v) = begin b[1] = v; 0.0 end
        # `v` and `u` can be the same array, and `c` keeps the values from before the write.
        @inline sa_direct(v, u) = begin c = v; u[1] = 7.0; c[1] + u[1] end
        @inline sa_called(v, u) = begin c = v; e = sa_put(u, 7.0); c[1] + e end
        @inline sa_through(v, u) = begin sa_direct(v, u) end
        @inline sa_returned(v, u) = begin c = sa_same(v); u[1] = 7.0; c[1] end
        @inline sa_returned_deep(v, u) = begin c = sa_same_deep(v); u[1] = 7.0; c[1] end
        @inline sa_chain(v, u) = begin c = v; d = c; u[1] = 7.0; d[1] end
        @inline sa_loop(v, u) = begin c = v; for i in 1:2; u[i] = 7.0 * i; end; c[2] end
        @inline sa_round(v, u) = begin s = 0.0; for i in 1:2; c = v; u[1] = 7.0 * i; s += c[1]; end; s end
        @inline sa_branch(v, u) = begin c = v; if v[2] > 0.0; u[1] = 7.0; end; c[1] end
        @inline sa_whole(v, u) = begin c = v; u .= 7.0; c[1] end
        @inline sa_matrix(a, b) = begin c = a; b[1, 1] = 7.0; c[1, 1] end
        @inline sa_closure(v, u) = begin c = v; f = z -> z * c[1]; u[1] = 7.0; f(1.0) end
        @inline sa_in_closure(v, u) = begin f = z -> begin c = v; u[1] = z; c[1] end; f(7.0) end
        @inline sa_by_closure(v, u) = begin f = q -> begin c = v; q[1] = 7.0; c[1] end; f(u) end
        @inline sa_entry(b, d, v) = begin c = b[1]; e = sa_first(d, 7.0); c[1] + e end
        @inline sa_part(b, d, v) = begin c = b[1:2]; e = sa_new(d, v); c[1][1] + e end
        # `c` gets more than one value, and one of them is `v`.
        @inline sa_branches(v, u) = begin if v[2] > 0.0; c = v; else; c = u; end; u[1] = 7.0; c[1] end
        @inline sa_maybe(v, u) = begin c = 1.0 * v; if v[2] > 0.0; c = v; end; u[1] = 7.0; c[1] end
        @inline sa_next_round(v, u) = begin c = 1.0 * v; s = 0.0; for j in 1:2; u[1] = 5.0 * j; s += c[1]; c = v; end; s end
        @inline sa_earlier_round(v, u) = begin
            s = 0.0; c = 1.0 * v
            for j in 1:2; if j > 1; u[1] = 9.0; s += c[1]; end; c = 1.0 * v; c = v; end
            s
        end
        # Neighbouring entries, in either direction.
        @inline sa_next(v, u) = begin c = v; for i in 1:1; u[i+1] = 5.0 * c[i]; end; c[2] + u[2] end
        @inline sa_previous(v, u) = begin c = v; s = 0.0; for i in 1:2; u[i] = 5.0 * i; s += c[max(i - 1, 1)]; end; s end
        @inline sa_each(v, u) = begin c = v; sum([c[i] + sa_put(u, 1.0 * i) for i in 1:2]) end
        # Other forms of a second name.
        @inline sa_vector(v, u) = begin c = to_vector(v); u[1] = 7.0; c[1] end
        @inline sa_row(v, u) = begin c = v'; u[1] = 7.0; c[1] end
        @inline sa_pair(v, u) = begin t = (v, 2.0); u[1] = 7.0; t[1][1] end
        @inline sa_named(v, u) = begin t = (; a = v, b = 2.0); u[1] = 7.0; t.a[1] end
        @inline sa_repeated(v, u) = begin c = rep_array(v, 2); u[1] = 7.0; c[2][1] end
        @inline sa_stored(v, u) = begin c = rep_array(0.0 * v, 2); c[1] = v; u[1] = 7.0; c[1][1] end
        @inline sa_vectors(v, u) = begin c = [v for i in 1:2]; u[1] = 7.0; c[2][1] end
        @inline sa_over(b, d) = begin s = 0.0; for w in b; d[1][1] = 7.0; s += w[1]; end; s end
        @inline sa_makes(s) = begin q -> s * q[1] end
        @inline sa_made(v, u) = begin g = sa_makes(2.0); c = v; s = g(c); u[1] = 7.0; c[1] + g(c) + s end
        # Writes into a row, a field and a matrix of an array, which are places in the array itself.
        @inline sa_fill(row, z) = begin for j in 1:2; row[j] = z * j; end; 0.0 end
        @inline sa_deeper(row, z) = begin sa_fill(row, z) end
        @inline sa_row_default(v, u = v) = begin u[1] = 5.0; s = sa_put(v, 7.0); s + 100.0 * v[1] end
        @inline sa_kept(v) = begin s = sa_put(v, 7.0); s + 100.0 * v[1] end
        @inline sa_kept_closure(v) = begin s = sa_call(q -> sa_put(v, q), 7.0); s + 100.0 * v[1] end
        @inline sa_fill_all!(row, z = 1.0) = begin for j in 1:2; row[j] = z; end; 0.0 end
        @inline sa_second_then(v, s) = begin v[2] = s; v[1] + s end
        @inline sa_over_row(v) = begin s = 0.0; for e in v; s += e + 0.0 * sa_second(v, 7.0); end; s end
        @inline sa_reads_row(v, A) = begin s = v[1]; A[1, 1] = 9.0; s + v[1] end
        @inline sa_writer(v) = begin z -> begin e = v[1]; s = sa_put(v, z); e + 0.0 * s end end
        @inline sa_second_set(v) = begin v[2] = 7.0; 0.0 end
        @inline sa_second_read(v) = begin v[2] end
        @inline sa_beside!(w, u, A) = begin w[1] = 5.0; A[1, 1] = 9.0; u[1] end
        @inline sa_then_asks(v, A, f) = begin A[1, 1] = 9.0; s = v[1]; e = f(v); s + e end
        @inline sa_inner_then_asks(v, A, f) = begin s = sa_over_matrix(v, A); e = f(v); s + e end
        @inline sa_over_matrix(v, A) = begin A[1, 1] = 9.0; v[1] end
        @inline sa_part_row(m, a) = begin m[1, 1] = 5.0; sa_over_part(m[2], a) end
        @inline sa_over_part(v, a) = begin a[1, 2, 1] = 9.0; v[1] end
        @inline sa_row_of(M, i) = begin M[i] end
        @inline sa_total(f, v) = begin sum([f(e) for e in v]) end
        @inline sa_asker(v, f) = begin z -> begin v[1] + f(v) + z end end
        @inline sa_total_default(v, f = q -> q * q) = begin sum([f(e) for e in v]) end
        @inline sa_total_here(A) = begin sa_total(q -> q * q, sa_row_of(A, 2)) end
        @inline sa_in_closure(A) = begin g = z -> z * sa_over_matrix(A[1], A); g(1.0) end
        @inline sa_default_row(M, u = M[1]) = begin M[1, 1] = 9.0; u[1] end
        sa_plain_default(v::row_vector[n], s::real, z::real = 1.0)::real = begin v[1] + s * z end
        @inline sa_maker(t) = begin (; put = (v, z) -> begin v[1] = z; sum(v) end, get = (v, z) -> begin sum(v) + z * t end) end
        @inline sa_entry_first(T, z) = begin T[1, 1, 1] = z; 0.0 end
        @inline sa_third(a, b, v, M) = begin M[1, 1] = 9.0; v[1] + 0.0 * a * b end
        @inline sa_spread(A, vs...) = begin sa_third(vs..., A[1], A) end
        @inline sa_spread_call(A, vs...) = begin sa_third(vs..., sa_same(A[1]), A) end
        @inline sa_scaler(t) = begin (; get = v -> t * sum(v), put = v -> begin v[1] = 7.0; 0.0 end) end
        @inline sa_apply(f, v) = begin f(v) end
        @inline sa_record_of(v) = begin (; r = v, k = 2.0) end
        @inline sa_spread_field(A, vs...) = begin sa_third(vs..., sa_record_of(A[1]).r, A) end
        @inline sa_store(a, v) = begin a[1] = v; 0.0 end
        @inline sa_store_part(a, v) = begin a[1, 1] = v; 0.0 end
        @inline sa_over_entry(M, a) = begin a[1, 1, 1] = 9.0; M[1, 1] end
        @inline sa_list_in_closure(b, w) = begin p = u -> begin c = b; e = sa_put(u, 7.0); e + 10.0 * c[1][1] + 100.0 * b[1][1] end; p(w) end
        @inline sa_lists_in_closure(b, d) = begin p = z -> begin c = b; e = sa_call(q -> sa_put(d[1], q), z); e + 10.0 * c[1][1] + 100.0 * b[1][1] end; p(7.0) end
        @inline sa_each_field(p) = begin s = 0.0; for (i, e) in enumerate(p.c); p.c[2] = 7.0; s += e; end; s end
        @inline sa_put_field_all(p) = begin e = sum([sa_put(v, 5.0) for v in p.c]); e + 100.0 * p.c[1][1] end
        @inline sa_put_all(c) = begin e = sum([sa_put(v, 5.0) for v in c]); e + 100.0 * c[1][1] end
        # `g` and `fs` hold the array, and give it back or write into it.
        @inline sa_gives(g, u) = begin c = g(1.0); u[1] = 7.0; c[1] end
        @inline sa_gives_entry(g, d) = begin c = g(1); d[1][1] = 7.0; c[1] end
        @inline sa_gives_field(fs, u) = begin c = fs.get(1.0); u[1] = 7.0; c[1] end
        @inline sa_gives_twice(g) = begin c = g(1.0); c[1] = 7.0; s = g(1.0); s[1] + c[1] end
        @inline sa_call(g, z) = begin g(z) end
        @inline sa_writes_deep(g, v) = begin c = v; e = sa_call(g, 7.0); c[1] + e end
        @inline sa_writes_field(fs, v) = begin c = v; e = fs.put(7.0); c[1] + e end
        @inline sa_writes_part(fs, v) = begin c = v; e = fs[1](7.0); c[1] + e end
        @inline sa_writes_renamed(g, v) = begin h = g; c = v; e = h(7.0); c[1] + e end
        @inline sa_writes_wrapped(g, v) = begin h = z -> g(z); sa_writes_deep(h, v) end
        # What a comprehension or a loop goes through is a copy, but `v`, `b[1]` and what stands for them are read anew.
        @inline sa_second(u, z) = begin u[2] = z; 0.0 end
        @inline sa_each_flat(v, u) = begin sum([e + sa_second(u, 7.0) for e in to_vector(v)]) end
        @inline sa_each_part(b, d) = begin sum([e[1] + sa_second(d[2], 7.0) + 0.0 * d[2][2] for e in b[1:2]]) end
        @inline sa_each_same(v, u) = begin sum([e + sa_second(u, 7.0) for e in sa_same(v)]) end
        @inline sa_each_entry(b, d) = begin sum([e + sa_second(d[1], 7.0) for e in b[1]]) end
        @inline sa_each_own_entry(b) = begin sum([e + sa_second(b[1], 7.0) for e in b[1]]) end
        @inline sa_loop_flat(v, u) = begin s = 0.0; for e in to_vector(v); u[2] = 7.0; s += e + 0.0 * sa_later(v); end; s end
        @inline sa_later(v) = begin v[1] end
        @inline sa_loop_same(v, u) = begin s = 0.0; for e in sa_same(v); u[2] = 7.0; s += e; end; s end
        @inline sa_loop_given(g, u) = begin s = 0.0; for e in g(1.0); u[2] = 7.0; s += e; end; s end
        @inline sa_loop_entries(b, d) = begin s = 0.0; for e in sa_same(b); d[2][1] = 7.0; s += e[1]; end; s end
        # `for e in b[1]` reads the entry itself, whatever else is written.
        @inline sa_loop_entry(b, u) = begin s = 0.0; for e in b[1]; u[2] = 7.0; s += e; end; s end
        @inline sa_loop_entry_by(g, b) = begin s = 0.0; for e in b[1]; s += e + g(7.0); end; s end
        # A function writes into what `g` holds and gives back.
        @inline sa_puts_given(g) = begin e = sa_put(g(1.0), 7.0); e end
        @inline sa_puts_named(g, v) = begin h = g; c = v; e = sa_put(h(1.0), 7.0); e + 10.0 * c[1] + 100.0 * v[1] end
        @inline sa_puts_field(fs) = begin e = sa_put(fs.get(1.0), 7.0); e end
        @inline sa_each_given(g, u) = begin sum([e + sa_second(u, 7.0) for e in g(1.0)]) end
        # `e` is read after the write.
        @inline sa_each_after(g, v) = begin sum([g(7.0) + e for e in v]) end
        @inline sa_puts_beside(g, v) = begin e = sa_put(g(1.0), 7.0); 0.0 * e + v[1] end
        # `fs.get` decides here, and not the other functions of `fs`.
        @inline sa_each_record(fs, u) = begin sum([e + sa_second(u, 7.0) for e in fs.get(1.0)]) end
        # `b[1:2][1]` is a value, as `b[1:2]` is.
        @inline sa_loop_part_entry(b, u) = begin s = 0.0; for e in b[1:2][1]; u[2] = 7.0; s += e; end; s end
        # An argument beside others that can hold functions, such as a tuple, or none at all.
        @inline sa_times(a, t) = begin a[1] * t[1] end
        @inline sa_beside_tuple(a, t) = begin c = a; c[1] + sa_times(a, t) end
        @inline sa_head(a, rest...) = begin a[1] end
        @inline sa_beside_rest(a, rest...) = begin c = cumulative_sum(a); c[2] + sa_head(a, rest...) end
        # `c` is a second name for a list, and the write goes to one of its vectors.
        @inline sa_list_entry(b, u) = begin c = b; e = sa_put(u, 7.0); c[1][1] + 0.0 * e end
        @inline sa_list_field(b, t) = begin c = b; e = sa_put(t.a, 7.0); c[1][1] + 0.0 * e end
        @inline sa_list_by(g, b) = begin c = b; e = g(7.0); c[1][1] + e end
        @inline sa_list_puts(g, b) = begin c = b; e = sa_puts_given(g); c[1][1] + 0.0 * e end
        @inline sa_list_unnamed(b, d) = begin c = b; e = sa_call(z -> begin d[1][1] = z; 0.0 end, 7.0); c[1][1] + e end
        # A closure can call one that a record holds, or itself.
        @inline sa_parts(fs, v) = begin (g, k) = fs; c = v; e = g(7.0); c[1] + k * e end
        @inline sa_chosen(fs, v, i) = begin c = v; e = fs[i](7.0); c[1] + e end
        @inline sa_dotted(b, d) = begin c = sa_same.(b); d[1][1] = 7.0; c[1][1] end
        # In Julia `c` is a view of `v`. For an array of fixed length its copy has another type.
        @inline sa_flat(A, B) = begin c = to_vector(A); B[1, 1] = 7.0; c[1] end
        @inline sa_column(v, u) = begin c = to_matrix(v, 2, 1); u[1] = 7.0; c[1, 1] end
        # A part of a computed argument that another function writes into.
        @inline sa_field(t) = begin e = sa_put(t.a, 7.0); e + 10.0 * t.a[1] end
        @inline sa_position(t) = begin e = sa_put(t[1], 7.0); e + 10.0 * t[1][1] end
        @inline sa_first_row(A) = begin e = sa_put(A[1], 7.0); e + 10.0 * A[1, 1] end
        @inline sa_several(vs...) = begin e = sa_put(vs[1], 7.0); e + 10.0 * vs[1][1] end
        @inline sa_by_name(; v) = begin e = sa_put(v, 7.0); e + 10.0 * v[1] end
        @inline sa_down(t) = begin sa_field(t) + t.a[1] end
        # The same with a copy that is written out.
        @inline sa_direct_apart(v, u) = begin c = 1.0 * v; u[1] = 7.0; c[1] + u[1] end
        @inline sa_entry_apart(b, d, v) = begin c = 1.0 * b[1]; e = sa_first(d, 7.0); c[1] + e end
        @inline sa_part_apart(b, d, v) = begin c = [1.0 * w for w in b[1:2]]; e = sa_new(d, v); c[1][1] + e end
        # These are the same in both.
        @inline sa_slice(v, u) = begin c = v[1:1]; u[1] = 7.0; c[1] end
        @inline sa_written(v, u) = begin c = v; c[2] = 5.0; u[1] = 7.0; c[1] end
        @inline sa_before(v, u) = begin u[1] = 7.0; c = v; c[1] end
        @inline sa_last(v, u) = begin c = v; s = c[1]; u[1] = 7.0; s + u[2] end
        @inline sa_other_entry(v, u) = begin c = v; u[2] = 7.0; c[1] end
        @inline sa_rebound(v, u) = begin c = v; u = 3.0 * u; c[1] + u[1] end
        @inline sa_unwritten(v, u) = begin c = v; c[1] + u[2] end
        @inline sa_entry_new(b, d, v) = begin c = b[1]; e = sa_new(d, v); c[1] + e end
        @inline sa_name_new(b, d, v) = begin c = b; e = sa_new(d, v); c[1][1] + e end
        @inline sa_unread(v, u) = begin s = 0.0; for j in 1:2; c = v; if v[2] > 0.0; u[1] = 6.5; end; s += v[1]; end; s end
        @inline sa_round_first(v, u) = begin s = 0.0; for j in 1:2; e = sa_put(u, 1.0 * j); c = v; s += c[1]; end; s end
        @inline sa_anew(v, u) = begin c = v; s = c[1]; c = 1.0 * v; u[1] = 7.0; s + c[1] end
        @inline sa_anew_later(v, u) = begin c = v; s = c[1]; u[1] = 7.0; c = 2.0 * v; s + c[1] end
        # Of two bindings in a statement, only one that is a second name of what is written counts.
        @inline sa_other_branch(v, u, z) = begin if z[2] > 0.0; c = z; else; c = u; end; u[1] = 7.0; c[1] end
        @inline sa_write_first(v, u) = begin
            s = 0.0
            if v[2] > 0.0; s += sa_put(u, 4.0); c = v; if v[1] < 0.0; c = 2.0 * v; end; s += c[1]; end
            s
        end
        @inline sa_put_first(p, q) = begin q[1] = 7.0; p[1] end
        @inline sa_result_argument(v, u) = begin sa_put_first(sa_same_deep(v), u) end
        @inline sa_by_given(g, v) = begin c = v; e = g(7.0); c[1] + e end
        # A function that writes into what it was given and reads it afterwards.
        @inline sa_two(v, z) = begin e = sa_put(v, z); e + 10.0 * v[1] + 100.0 * v[2] end
        @inline sa_corner(A, z) = begin A[1, 1] = z; sum(A) end
        @inline sa_corner_twice(A, z) = begin e = sa_corner(A, z); e + A[1, 1] end
        # A record or tuple that the call writes out holds the variables themselves.
        @inline sa_put_field(p, z) = begin e = sa_put(p.a, z); e end
        @inline sa_field_then(p, z) = begin e = sa_put(p.a, z); e + p.b[1] end
        @inline sa_first_then(p, z) = begin e = sa_put(p[1], z); e + p[2] end
        @inline sa_put_record(v, u) = begin c = v; e = sa_put_field((; a = u, b = 2.0), 7.0); c[1] + e end
        @inline sa_field_direct(p, z) = begin p.a[1] = z; p.b end
        @inline sa_record(v) = begin (; a = v, b = 2.0) end
        @inline sa_by_default(v, z, u = sa_same(v)) = begin e = sa_put(u, z); e end
        @inline sa_record_default(v, z, p = (; a = v, b = 2.0)) = begin e = sa_put(p.a, z); e end
        @inline sa_put_box(b, z) = begin e = sa_put(b.c, z); e end
        @inline sa_called_field(fs, v) = begin e = fs.put(7.0); v[1] + e end
        @inline sa_list_given(g, b) = begin c = b; e = sa_put(g(1.0), 7.0); c[1][1] + e end
        @inline sa_list_through(fs, b) = begin h = z -> fs.get(z); sa_list_given(h, b) end
        @inline sa_field_called(fs, u) = begin h = fs.get; c = h(1.0); u[1] = 7.0; c[1] end
        @inline sa_captured(v, z) = begin g = q -> q * v[1]; v[1] = z; g(1.0) + 10.0 * v[1] + 100.0 * v[2] end
    end
    const LIST = :(b = [2.0 * x for i in 1:2])
    # Each program gets `x = [1.0, 2.0]`, and gives this value.
    const PROGRAMS = (; (Symbol(f) => (:(begin w = 1.0 * x; $f(w, w) end), value) for (f, value) in (:sa_direct => 8.0, :sa_called => 10.0,
            :sa_through => 8.0, :sa_returned => 1.0, :sa_returned_deep => 1.0, :sa_chain => 1.0, :sa_loop => 2.0, :sa_round => 8.0,
            :sa_branch => 1.0, :sa_whole => 1.0, :sa_closure => 1.0, :sa_in_closure => 1.0, :sa_by_closure => 1.0, :sa_branches => 1.0,
            :sa_maybe => 1.0, :sa_next_round => 6.0, :sa_earlier_round => 1.0, :sa_next => 7.0, :sa_previous => 2.0, :sa_each => 10.0,
            :sa_vector => 1.0, :sa_row => 1.0, :sa_pair => 1.0, :sa_named => 1.0, :sa_repeated => 1.0, :sa_stored => 1.0, :sa_vectors => 1.0,
            :sa_made => 5.0))...,
        matrix=(:(begin A = x * x'; sa_matrix(A, A) end), 1.0),
        flat=(:(begin A = x * x'; sa_flat(A, A) end), 1.0),
        column=(:(begin w = 1.0 * x; sa_column(w, w) end), 1.0),
        gives=(:(begin w = 1.0 * x; sa_gives(z -> w, w) end), 1.0),
        gives_entry=(:(begin a = rep_array(x, 2); sa_gives_entry(i -> a[i], a) end), 1.0),
        gives_field=(:(begin w = 1.0 * x; sa_gives_field((; get = z -> w, b = 1.0), w) end), 1.0),
        gives_twice=(:(begin w = 1.0 * x; sa_gives_twice(z -> w) end), 8.0),
        gives_closure=(:(begin w = 1.0 * x; f = (g, u) -> begin c = g(1.0); u[1] = 7.0; c[1] end; f(z -> w, w) end), 1.0),
        writes_deep=(:(begin w = 1.0 * x; sa_writes_deep(z -> begin w[1] = z; 0.0 end, w) end), 1.0),
        writes_field=(:(begin w = 1.0 * x; sa_writes_field((; put = z -> begin w[1] = z; 0.0 end, b = 1.0), w) end), 1.0),
        writes_part=(:(begin w = 1.0 * x; sa_writes_part((z -> begin w[1] = z; 0.0 end, 2.0), w) end), 1.0),
        writes_renamed=(:(begin w = 1.0 * x; sa_writes_renamed(z -> begin w[1] = z; 0.0 end, w) end), 1.0),
        writes_wrapped=(:(begin w = 1.0 * x; sa_writes_wrapped(z -> begin w[1] = z; 0.0 end, w) end), 1.0),
        # A closure that writes into a variable around it, which its argument can be.
        around=(:(begin w = 1.0 * x; f = u -> begin c = u; w[1] = 7.0; c[1] end; f(w) end), 1.0),
        around_both=(:(begin w = 1.0 * x; f = m -> begin old = m; w[1] = old[1] + 1.0; w[2] = old[1]; 0.0 end; e = f(w); e + w[2] end), 1.0),
        around_loop=(:(begin a = rep_array(x, 2); f = q -> begin s = 0.0; for e in q; a[1][1] = 7.0; s += e[1]; end; s end; f(a) end), 2.0),
        around_called=(:(begin w = 1.0 * x; g = () -> begin w[1] = 7.0; 0.0 end; f = u -> begin c = u; e = g(); c[1] + e end; f(w) end), 1.0),
        around_inner=(:(begin w = 1.0 * x; y = 2.0 * x; f = u -> begin c = u; g = z -> begin w[1] = z; c[1] end; g(7.0) end; f(w) + 100.0 * f(y) end), 201.0),
        each_flat=(:(begin w = 1.0 * x; sa_each_flat(w, w) end), 3.0),
        each_part=(:(begin b = rep_array(x, 3); sa_each_part(b, b) end), 2.0),
        each_same=(:(begin w = 1.0 * x; sa_each_same(w, w) end), 8.0),
        each_entry=(:(begin b = rep_array(x, 2); sa_each_entry(b, b) end), 8.0),
        each_own_entry=(:(begin b = rep_array(x, 2); sa_each_own_entry(b) end), 8.0),
        loop_flat=(:(begin w = 1.0 * x; sa_loop_flat(w, w) end), 3.0),
        loop_same=(:(begin w = 1.0 * x; sa_loop_same(w, w) end), 3.0),
        loop_given=(:(begin w = 1.0 * x; sa_loop_given(z -> w, w) end), 3.0),
        loop_entries=(:(begin b = rep_array(x, 2); sa_loop_entries(b, b) end), 2.0),
        loop_closure=(:(begin w = 1.0 * x; f = z -> w; s = 0.0; for e in f(1.0); w[2] = 7.0; s += e; end; s end), 3.0),
        loop_entry=(:(begin b = rep_array(x, 2); sa_loop_entry(b, b[1]) end), 8.0),
        loop_entry_by=(:(begin a = rep_array(x, 2); sa_loop_entry_by(z -> begin a[1][2] = z; 0.0 end, a) end), 8.0),
        puts_given=(:(begin w = 1.0 * x; c = w; e = sa_puts_given(z -> w); e + 10.0 * w[1] + 100.0 * c[1] end), 179.0),
        puts_local=(:(begin w = 1.0 * x; f = z -> w; c = w; e = sa_puts_given(f); e + 10.0 * w[1] + 100.0 * c[1] end), 179.0),
        puts_named=(:(begin w = 1.0 * x; sa_puts_named(z -> w, w) end), 719.0),
        puts_field=(:(begin w = 1.0 * x; c = w; e = sa_puts_field((; get = z -> w, k = z -> z)); e + 10.0 * w[1] + 100.0 * c[1] end), 179.0),
        each_given=(:(begin w = 1.0 * x; sa_each_given(z -> w, w) end), 8.0),
        each_after=(:(begin w = 1.0 * x; sa_each_after(z -> begin w[1] = z; 0.0 end, w) end), 9.0),
        each_closure=(:(begin w = 1.0 * x; f = u -> begin s = sum([sa_put(w, 7.0) + e for e in u]); s end; f(w) end), 27.0),
        beside_tuple=(:(begin sa_beside_tuple(x, (2.0, 3.0)) end), 3.0),
        beside_rest=(:(begin sa_beside_rest(x) end), 4.0),
        list_entry=(:(begin $LIST; sa_list_entry(b, b[1]) end), 2.0),
        list_field=(:(begin $LIST; sa_list_field(b, (; a = b[1], k = 2.0)) end), 2.0),
        list_by=(:(begin $LIST; sa_list_by(z -> begin b[1][1] = z; 0.0 end, b) end), 2.0),
        puts_beside=(:(begin w = 1.0 * x; sa_puts_beside(z -> w, to_vector(w)) end), 1.0),
        each_record=(:(begin w = 1.0 * x; sa_each_record((; get = z -> to_vector(w), k = z -> w), w) end), 3.0),
        loop_part_entry=(:(begin b = rep_array(x, 3); sa_loop_part_entry(b, b[1]) end), 3.0),
        list_puts=(:(begin $LIST; sa_list_puts(z -> b[1], b) end), 2.0),
        list_unnamed=(:(begin $LIST; sa_list_unnamed(b, b) end), 2.0),
        list_deep=(:(begin $LIST; into = (q, z) -> begin q[1][1] = z; 0.0 end; h = z -> into(b, z); sa_list_by(h, b) end), 2.0),
        # A closure that is written out in a call.
        unnamed=(:(begin w = 1.0 * x; f = u -> begin c = u; e = sa_call(z -> begin w[1] = z; 0.0 end, 7.0); c[1] + e end; f(w) end), 1.0),
        unnamed_puts=(:(begin w = 1.0 * x; f = u -> begin c = u; e = sa_puts_given(z -> w); c[1] + 0.0 * e end; f(w) end), 1.0),
        each_unnamed=(:(begin w = 1.0 * x; s = sum([sa_call(z -> begin w[1] = z; 0.0 end, 7.0) + e for e in w]); s end), 9.0),
        each_puts=(:(begin w = 1.0 * x; s = sum([0.0 * sa_puts_given(z -> w) + e for e in w]); s end), 9.0),
        deeper=(:(begin w = 1.0 * x; f = z -> sa_call(q -> begin w[1] = q; 0.0 end, z); sa_writes_deep(f, w) end), 1.0),
        deeper_puts=(:(begin w = 1.0 * x; f = z -> 0.0 * sa_puts_given(q -> w); sa_writes_deep(f, w) end), 1.0),
        dotted=(:(begin b = rep_array(x, 2); sa_dotted(b, b) end), 1.0),
        lambda_twice=(:(begin w = 1.0 * x; f = (v, u) -> begin c = v; u[1] = 7.0; c[1] end; f(w, w) end), 1.0),
        array_entry=(:(begin a = rep_array(x, 2); sa_direct(a[1], a[1]) end), 8.0),
        entry=(:(begin $LIST; sa_entry(b, b, 3.0 * x) end), 2.0),
        part=(:(begin $LIST; sa_part(b, b, 3.0 * x) end), 2.0),
        over_array=(:(begin a = rep_array(x, 2); sa_over(a, a) end), 2.0),
        over_list=(:(begin $LIST; sa_over(b, b) end), 4.0),
        # Two entries of one array.
        pairs=(:(begin a = [i * x for i in 1:3]; s = 0.0; for i in 1:2; for j in i+1:3; s += sa_direct(a[i], a[j]); end; end; s end), 30.0),
        rows=(:(begin A = 0.0 * (x * x'); s = 0.0; for i in 1:2; s += sa_fill(A[i], x[i]); end; s + sum(A) end), 9.0),
        # A function that hands a row of a matrix on to one that writes there has the row itself, as that one has.
        rows_deeper=(:(begin A = 0.0 * (x * x'); s = 0.0; for i in 1:2; s += sa_deeper(A[i], x[i]); end; s + sum(A) end), 9.0),
        row_kept=(:(begin A = x * x'; e = sa_kept(A[1]); e + 1000.0 * A[1][1] end), 7709.0),
        row_kept_closure=(:(begin A = x * x'; e = sa_kept_closure(A[1]); e + 1000.0 * A[1][1] end), 7709.0),
        row_omitted=(:(begin A = 0.0 * (x * x'); s = 0.0; for i in 1:2; s += sa_fill_all!(A[i]); end; s + sum(A) end), 4.0),
        row_twice=(:(begin A = x * x'; e = sa_called(A[1], A[1]); e + 1000.0 * A[1][1] end), 7010.0),
        row_before=(:(begin A = x * x'; e = sa_second_then(A[1], sa_put(A[1], 7.0)); e + 1000.0 * A[1][1] + 10000.0 * A[1][2] end), 97016.0),
        row_in_tuple=(:(begin A = x * x'; e = sa_first_then((A[1], A[1][1]), 7.0); e + 1000.0 * A[1][1] end), 7010.0),
        row_of_several=(:(begin A = x * x'; e = sa_several(A[1], x); e + 1000.0 * A[1][1] end), 7079.0),
        row_looped=(:(begin A = x * x'; e = sa_over_row(A[1]); e + 1000.0 * A[1][2] end), 7008.0),
        row_held=(:(begin A = x * x'; g = sa_writer(A[1]); a = g(7.0); b = g(8.0); a + 10.0 * b + 1000.0 * A[1][1] end), 8071.0),
        row_varargs=(:(begin A = x * x'; g = (vs...) -> begin s = sa_put(vs[1], 7.0); s + 100.0 * vs[1][1] end; e = g(A[1], x); e + 1000.0 * A[1][1] end), 7709.0),
        # A function that it is given writes there, before or after it reads the row.
        row_asks=(:(begin A = x * x'; e = sa_then_asks(A[1], A, sa_second_set); e + 1000.0 * A[1][1] + 10000.0 * A[1][2] end), 79009.0),
        row_asks_later=(:(begin A = x * x'; e = sa_inner_then_asks(A[1], A, sa_second_set); e + 1000.0 * A[1][1] + 10000.0 * A[1][2] end), 79009.0),
        # Any other function has the row from before the call.
        row_read=(:(begin A = x * x'; e = sa_reads_row(A[1], A); e + 1000.0 * A[1][1] end), 9002.0),
        row_read_bang=(:(begin A = x * x'; w = 1.0 * x; e = sa_beside!(w, A[1], A); e + 1000.0 * A[1][1] end), 9001.0),
        row_read_first=(:(begin A = x * x'; g = (v, M) -> begin s = v[1]; M[1, 1] = 9.0; s end; e = g(A[1], A); e + 1000.0 * A[1][1] end), 9001.0),
        row_read_only=(:(begin A = x * x'; sa_total(q -> q * q, sa_row_of(A, 2)) end), 20.0),
        row_read_default=(:(begin A = x * x'; sa_total_default(sa_row_of(A, 2)) end), 20.0),
        row_read_here=(:(begin A = x * x'; sa_total_here(A) end), 20.0),
        row_read_closure=(:(begin A = x * x'; e = sa_in_closure(A); e + 1000.0 * A[1][1] end), 9001.0),
        row_as_default=(:(begin A = x * x'; e = sa_default_row(A); e + 1000.0 * A[1][1] end), 9001.0),
        row_read_variable=(:(begin sa_over_matrix = 2.0; A = x * x'; e = sa_in_closure(A); e + sa_over_matrix + 1000.0 * A[1][1] end), 9003.0),
        row_read_plain=(:(begin A = x * x'; e = sa_plain_default(A[1], sa_put(A[1], 7.0)); e + 1000.0 * A[1][1] end), 7010.0),
        row_made=(:(begin A = x * x'; e = sa_maker(2.0).put(A[1], 7.0); e + 1000.0 * A[1][1] end), 7009.0),
        row_made_read=(:(begin A = x * x'; sa_maker(2.0).get(sa_row_of(A, 2), 7.0) end), 20.0),
        # After `vs...`, Julia doesn't know the place of the row, so the function gets the row itself.
        row_after_spread=(:(begin A = x * x'; e = sa_spread(A, 1.0, 2.0); e + 1000.0 * A[1][1] end), 9009.0),
        row_call_after_spread=(:(begin A = x * x'; e = sa_spread_call(A, 1.0, 2.0); e + 1000.0 * A[1][1] end), 9009.0),
        row_field_after_spread=(:(begin A = x * x'; e = sa_spread_field(A, 1.0, 2.0); e + 1000.0 * A[1][1] end), 9009.0),
        # Of a function that a record gives, only the call tells whether it writes.
        row_read_field=(:(begin A = x * x'; g = sa_scaler(2.0).get; sa_apply(g, sa_row_of(A, 2)) end), 12.0),
        # Each round has the vector from its start, also if the element gives the array another one.
        vector_rounds=(:(begin a::vector[2, k]; a[1] = x; a[2] = x; sum([sa_store(a, 2.0 * x) + v[1] for v in a]) end), 2.0),
        # Copies of a matrix are one array of numbers, as a declared one is.
        part_rounds=(:(begin a::vector[2, 2, k]; for i in 1:2; for j in 1:2; a[i, j] = x; end; end; sum([sa_store_part(a, 2.0 * x) + S[1][1] for S in a]) end), 2.0),
        matrix_rounds_repeated=(:(begin a = rep_array(x * x', 2); sum([sa_entry_first(a, 7.0) + M[1, 1] for M in a]) end), 2.0),
        matrix_entry_repeated=(:(begin a = rep_array(x * x', 2); e = sa_over_entry(a[1], a); e + 1000.0 * a[1][1, 1] end), 9001.0),
        # The matrix `M` is a copy from the start of its round.
        matrix_rounds=(:(begin T::matrix[2, k, k]; for i in 1:2; T[i] = x * x'; end; sum([sa_entry_first(T, 7.0) + M[1, 1] for M in T]) end), 2.0),
        # `m` is the place `a[1]`, and `m[2]` is a row of its own for the next function.
        row_of_part=(:(begin a::real[2, 2, k]; for i in 1:2; for j in 1:2; for l in 1:k; a[i, j, l] = x[l]; end; end; end; e = sa_part_row(a[1], a);
            e + 1000.0 * a[1, 2, 1] + 100000.0 * a[1, 1, 1] end), 509001.0),
        # The same where a default that the call replaces is another name for the row.
        row_default=(:(begin A = x * x'; w = 1.0 * x; e = sa_row_default(A[1], w); e + 1000.0 * A[1][1] end), 7709.0),
        # A comprehension goes through a copy of a part.
        # `c` has its own vectors in a closure too, where `u` and `d` are other names for those of `b`.
        closure_entry=(:(begin $LIST; sa_list_in_closure(b, b[1]) end), 731.0),
        closure_list=(:(begin $LIST; sa_lists_in_closure(b, b) end), 731.0),
        # `p.c` is the array itself.
        each_field=(:(begin w = 1.0 * x; sa_each_field((; c = w, k = 2.0)) end), 8.0),
        part_numbered=(:(begin a = rep_array(x, 2); e = sum([sa_put(v, 5.0) * i for (i, v) in enumerate(a[1:2])]); e + 100.0 * a[1][1] end), 121.0),
        part_given=(:(begin a = rep_array(x, 2); sa_put_all(a[1:2]) + 1000.0 * a[1][1] end), 1514.0),
        part_field=(:(begin a = rep_array(x, 2); sa_put_field_all((; c = a[1:2], k = 2.0)) + 1000.0 * a[1][1] end), 1514.0),
        part_given_list=(:(begin $LIST; sa_put_all(b[1:2]) + 1000.0 * b[1][1] end), 2518.0),
        row_closure=(:(begin A = x * x'; f = v -> begin v[1] = 7.0; sum(v) end; f(A[2]) + 100.0 * A[2, 1] end), 711.0),
        row_field=(:(begin t = (; A = x * x', b = 2.0); e = sa_put(t.A[2], 7.0); e + 100.0 * t.A[2, 1] end), 711.0),
        array_matrix=(:(begin a = rep_array(x * x', 2); e = sa_corner(a[1], 7.0); e + 100.0 * a[1][1, 1] end), 715.0),
        # `(2.0 * w)'` is an array of its own, `sa_same_deep(w)` is no copy in Julia, and `g` holds `w`.
        transposed=(:(begin w = 1.0 * x; sa_two((2.0 * w)', 7.0) + 0.5 * w[1] end), 481.5),
        transposed_literal=(:(begin sa_two([1.0, x[2]]', 7.0) end), 279.0),
        result_argument=(:(begin w = 1.0 * x; sa_result_argument(w, w) end), 1.0),
        by_given=(:(begin w = 1.0 * x; sa_by_given(z -> begin w[1] = z; 0.0 end, w) + 100.0 * w[1] end), 701.0),
        field=(:(begin w = 1.0 * x; sa_field((; a = 1.0 * w, b = 2.0)) + 100.0 * w[1] end), 179.0),
        position=(:(begin w = 1.0 * x; sa_position((1.0 * w, 2.0)) + 100.0 * w[1] end), 179.0),
        first_row=(:(begin w = 1.0 * x; sa_first_row(w * w') + 100.0 * w[1] end), 179.0),
        several=(:(begin w = 1.0 * x; sa_several(1.0 * w) + 100.0 * w[1] end), 179.0),
        down=(:(begin w = 1.0 * x; sa_down((; a = 1.0 * w, b = 2.0)) + 100.0 * w[1] end), 186.0),
        handed=(:(begin w = 1.0 * x; f = (g, v) -> begin e = g(v); e + 10.0 * v[1] end; f(q -> begin q[1] = 7.0; 1.0 end, 1.0 * w) + 100.0 * w[1] end), 171.0),
        apart=(:(begin w = 1.0 * x; sa_direct_apart(w, w) end), 8.0),
        apart_given=(:(begin w = 1.0 * x; sa_called(w, 1.0 * w) + 10.0 * w[1] end), 20.0),
        apart_entry=(:(begin $LIST; sa_entry_apart(b, b, 3.0 * x) end), 2.0),
        apart_part=(:(begin $LIST; sa_part_apart(b, b, 3.0 * x) end), 2.0),
        slice=(:(begin w = 1.0 * x; sa_slice(w, w) end), 1.0),
        written=(:(begin w = 1.0 * x; sa_written(w, w) end), 1.0),
        before=(:(begin w = 1.0 * x; sa_before(w, w) end), 7.0),
        last=(:(begin w = 1.0 * x; sa_last(w, w) end), 3.0),
        other_entry=(:(begin w = 1.0 * x; sa_other_entry(w, w) end), 1.0),
        rebound=(:(begin w = 1.0 * x; sa_rebound(w, w) end), 4.0),
        unwritten=(:(begin w = 1.0 * x; sa_unwritten(w, w) end), 3.0),
        unread=(:(begin w = 1.0 * x; sa_unread(w, w) end), 13.0),
        round_first=(:(begin w = 1.0 * x; sa_round_first(w, w) end), 3.0),
        anew=(:(begin w = 1.0 * x; sa_anew(w, w) end), 2.0),
        anew_later=(:(begin w = 1.0 * x; sa_anew_later(w, w) end), 15.0),
        other_branch=(:(begin w = 1.0 * x; z = 2.0 * x; sa_other_branch(w, w, z) end), 2.0),
        write_first=(:(begin w = 1.0 * x; sa_write_first(w, w) end), 10.0),
        two_vectors=(:(begin w = 1.0 * x; z = 2.0 * x; sa_direct(w, z) + sa_called(z, w) end), 24.0),
        two_entries=(:(begin a = rep_array(x, 2); sa_direct(a[1], a[2]) end), 8.0),
        own_closure=(:(begin w = 1.0 * x; f = u -> begin c = w; u[1] = 7.0; c[1] end; f(w) end), 1.0),
        entry_new=(:(begin $LIST; sa_entry_new(b, b, 3.0 * x) end), 2.0),
        name_new=(:(begin $LIST; sa_name_new(b, b, 3.0 * x) end), 2.0),
        computed=(:(begin w = 1.0 * x; sa_put(2.0 * w, 7.0) + 10.0 * w[1] end), 21.0),
        computed_twice=(:(begin w = 1.0 * x; sa_two(2.0 * w, 7.0) + 0.5 * w[1] end), 481.5),
        computed_slice=(:(begin w = 1.0 * x; sa_two(w[1:2], 7.0) + 0.5 * w[1] end), 279.5),
        computed_matrix=(:(begin w = 1.0 * x; sa_corner_twice(w * w', 7.0) end), 22.0),
        computed_row=(:(begin A = x * x'; sa_put(A[1, :], 7.0) + 10.0 * A[1, 1] end), 19.0),
        computed_dots=(:(begin w = 1.0 * x; sa_two(2.0 .* w .+ 1.0, 7.0) end), 582.0),
        literal=(:(begin sa_two([1.0, x[2]], 7.0) end), 279.0),
        literal_closure=(:(begin f = v -> begin e = sa_put(v, 7.0); e + 10.0 * v[1] + 100.0 * v[2] end; f([1.0, x[2]]) end), 279.0),
        closures=(:(begin f = v -> begin g = q -> q * v[1]; v[1] = 7.0; g(9.0) + 8.0 * v[1] + 80.0 * v[2] end; f([1.0, x[2]]) end), 279.0),
        record=(:(begin w = 1.0 * x; c = w; e = sa_put_field((; a = w, b = 2.0), 7.0); c[1] + e + 10.0 * w[1] end), 80.0),
        record_twice=(:(begin w = 1.0 * x; sa_put_record(w, w) end), 10.0),
        record_entry=(:(begin a = rep_array(x, 2); c = a[1]; e = sa_put_field((; a = a[1], b = 2.0), 7.0); c[1] + e + 10.0 * a[1][1] end), 80.0),
        # The same for a row in a record.
        record_row=(:(begin A = x * x'; e = sa_put_field((; a = A[1], b = 2.0), 7.0); e + 10.0 * A[1, 1] end), 79.0),
        record_computed=(:(begin w = 1.0 * x; sa_field_then((; a = w, b = 2.0 * w), 7.0) end), 11.0),
        tuple_computed=(:(begin w = 1.0 * x; sa_first_then((w, sum(w)), 7.0) end), 12.0),
        record_number=(:(begin w = 1.0 * x; sa_field_direct((; a = w, b = sum(w)), 7.0) end), 3.0),
        # What a function gives back, and a default, can be the variable or hold it.
        record_made=(:(begin w = 1.0 * x; e = sa_put_field(sa_record(w), 7.0); e + 10.0 * w[1] end), 79.0),
        by_default=(:(begin w = 1.0 * x; c = w; e = sa_by_default(w, 7.0); c[1] + e end), 10.0),
        record_default=(:(begin w = 1.0 * x; c = w; e = sa_record_default(w, 7.0); c[1] + e end), 10.0),
        box=(:(begin w = 1.0 * x; c = w; e = sa_put_box(SABox(w, 2.0), 7.0); c[1] + e end), 10.0),
        box_named=(:(begin w = 1.0 * x; p = SABox(w, 2.0); w[1] = 7.0; p.c[1] + 10.0 * w[1] end), 71.0),
        field_writes=(:(begin w = 1.0 * x; sa_called_field((; put = z -> begin w[1] = z; 0.0 end, k = 1.0), to_vector(w)) end), 1.0),
        # A body that writes into the row of a matrix itself writes into the matrix.
        record_place=(:(begin A = x * x'; e = sa_field_direct((; a = A[1], b = 2.0), 7.0); e + 10.0 * A[1, 1] end), 72.0),
        tuple_part=(:(begin w::vector[k] = 1.0 * x; c = w; e = sa_put(sa_record(w).a, 7.0); c[1] + e end), 10.0),
        record_list=(:(begin $LIST; sa_list_through((; get = z -> b[1], k = 1.0), b) end), 13.0),
        record_function=(:(begin w = 1.0 * x; sa_field_called((; get = z -> w, b = 1.0), w) end), 1.0),
        lambda=(:(begin w = 1.0 * x; f = v -> begin v[1] = 7.0; sum(v) end; f(2.0 * w) + 10.0 * w[1] end), 21.0))
    for (name, (body, _)) in pairs(PROGRAMS); @eval @deffun @juliacompat $(Symbol(:f_, name))(x::vector[k])::real = $body; end
    julia(name) = getglobal(@__MODULE__, name)
    # A model with one generated quantity for each function.
    model(names) = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        obs ~ normal(x[1], 1.0)
        $((:($(Symbol(:v_, n)) = $n(x)) for n in names)...)
    end))
end
@testitem "slic: functions that write into their arguments give the same in Stan and in Julia" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[SharedArguments] begin
    using StanBlocks
    using .SharedArguments: PROGRAMS, SVector, model, julia
    x = [1.0, 2.0]
    names = map(n -> Symbol(:f_, n), collect(keys(PROGRAMS)))
    drawn = stan_constrain_draws(stan_instantiate(model(names)), x; seed=1)
    stan = Dict(zip(drawn.names, only(eachrow(drawn.values))))
    @testset "$name" for (name, (_, value)) in pairs(PROGRAMS)
        @test julia(Symbol(:f_, name))(copy(x)) ≈ value
        @test julia(Symbol(:f_, name))(SVector(1.0, 2.0)) ≈ value
        @test stan["v_f_$name"] ≈ value
    end
end
@testitem "slic: a function writes into a row of a matrix in the same way without @juliacompat" tags=[:slic, :bridgestan, :regression] setup=[SharedArguments] begin
    using StanBlocks
    using .SharedArguments: model
    Core.eval(SharedArguments, :(@deffun begin
        @inline so_put(v, z) = begin v[1] = z; sum(v) end
        @inline so_kept(v) = begin s = so_put(v, 7.0); s + 100.0 * v[1] end
        f_so_kept(x::vector[k])::real = begin A = x * x'; e = so_kept(A[1]); e + 1000.0 * A[1][1] end
    end))
    drawn = stan_constrain_draws(stan_instantiate(model([:f_so_kept])), [1.0, 2.0]; seed=1)
    @test only(drawn.values[:, findfirst(==("v_f_so_kept"), drawn.names)]) ≈ 7709.0
end
@testitem "slic: a row that is read after another write stops where a given function decides whether it is a copy" tags=[:slic, :juliacompat, :regression] setup=[SharedArguments] begin
    using StanBlocks
    using .SharedArguments: model, julia
    Core.eval(SharedArguments, :(@deffun @juliacompat begin
        @inline sr_part(fs, A) = begin fs.get(A[1], A) end
        @inline sr_apart(fs, A) = begin g = fs.get; g(A[1], A) end
        f_rounds(x::vector[k])::real = begin T::matrix[2, k, k]; for i in 1:2; T[i] = x * x'; end; sum([sr_put_entry(M, 7.0) for M in T]) end
        f_closure(x::vector[k])::real = begin A = x * x'; g = (v, M) -> begin M[1, 1] = 9.0; v[1] end; g(A[1], A) end
        f_given(x::vector[k])::real = begin A = x * x'; sa_then_asks(A[1], A, sa_second_read) end
        f_part(x::vector[k])::real = begin A = x * x'; sr_part((; put = sa_second_then, get = sa_over_matrix), A) end
        f_apart(x::vector[k])::real = begin A = x * x'; sr_apart((; put = sa_second_then, get = sa_over_matrix), A) end
        f_held(x::vector[k])::real = begin A = x * x'; g = sa_asker(A[1], sa_second_read); A[1, 1] = 9.0; g(1.0) end
        f_held_before(x::vector[k])::real = begin A = x * x'; g = sa_asker(A[1], sa_second_read); e = g(1.0); A[1, 1] = 9.0; e + 10.0 * A[1][1] end
        @inline sr_put_entry(M, z) = begin M[2, 1] = z; 0.0 end
        f_matrix_lost(x::vector[k])::real = begin T::matrix[2, k, k]; for i in 1:2; T[i] = x * x'; end; e = sr_put_entry(sa_row_of(T, 1), 7.0); e + T[1][2, 1] end
    end))
    message(f) = try stan_code(model([f])); "" catch e; sprint(showerror, e) end
    for f in (:f_closure, :f_given, :f_part, :f_apart, :f_held)
        @test occursin("gets the row `", message(f)) && occursin("Give it `1.0 * ", message(f))
    end
    @test occursin("is a copy in Julia here", message(:f_rounds))
    @test message(:f_held_before) == ""
    @test Base.invokelatest(julia(:f_held_before), [1.0, 2.0]) == 94.0
    # The Julia method has only a copy of the matrix that `sa_row_of` gives back.
    @test_throws "`sa_row_of` gives back a part of an array here" Base.invokelatest(julia(:f_matrix_lost), [1.0, 2.0])
end
@testitem "slic: a function that is defined later writes into a row, or into an argument of a function `f!`" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[SharedArguments] begin
    using StanBlocks
    using .SharedArguments: model, julia
    for block in (:(begin
            @inline sl_hands(v) = begin sl_later(v, 7.0) end
            @inline sl_hands!(v) = begin sl_later(v, 7.0) end
            @inline sl_reads!(v, A) = begin A[1, 1] = 9.0; v[1] end
            @inline sl_calls(A) = begin e = sl_reads!(A[1], A); e + 100.0 * A[1][1] end
        end), :(begin
            @inline sl_reads!(v) = begin v[1] = 7.0; 0.0 end
            f_later_method(x::vector[k])::real = begin A = x * x'; sl_calls(A) end
            @inline sl_later(v, z) = begin v[1] = z; sum(v) end
            @inline sl_beside(v, u) = begin c = v; e = sl_hands!(u); c[1] + e end
            f_later_row(x::vector[k])::real = begin A = x * x'; g = q -> sl_hands(q); s = g(A[1]); s + 100.0 * A[1][1] end
            f_later_bang(x::vector[k])::real = begin A = x * x'; s = sl_hands!(A[1]); s + 100.0 * A[1][1] end
            f_later_beside(x::vector[k])::real = begin w = 1.0 * x; sl_beside(w, w) + 100.0 * w[1] end
        end))
        Core.eval(SharedArguments, :(@deffun @juliacompat $block))
    end
    names = [:f_later_row, :f_later_bang, :f_later_beside, :f_later_method]
    drawn = stan_constrain_draws(stan_instantiate(model(names)), [1.0, 2.0]; seed=1)
    @testset "$f" for (f, value) in zip(names, (709.0, 709.0, 710.0, 909.0))
        @test Base.invokelatest(julia(f), [1.0, 2.0]) ≈ value
        @test only(drawn.values[:, findfirst(==("v_$f"), drawn.names)]) ≈ value
    end
end
@testitem "slic: a Stan function that hands its argument to a function that writes there is refused" tags=[:slic, :juliacompat, :regression] setup=[SharedArguments] begin
    using StanBlocks
    using .SharedArguments: model, julia
    # Stan takes no write into an argument, and gave that error for code that nobody wrote.
    # A function with keywords has a Stan function of its own, with `@inline` too.
    Core.eval(SharedArguments, quote
        @deffun @juliacompat begin
            sa_plain(v::vector[n])::real = begin e = sa_put(v, 7.0); e + 10.0 * v[1] end
            sa_plain_copy(v::vector[n])::real = begin c = 1.0 * v; e = sa_put(c, 7.0); e + 10.0 * v[1] end
            f_by_name(x::vector[k])::real = begin w = 1.0 * x; sa_by_name(; v = 1.0 * w) + 100.0 * w[1] end
            f_plain(x::vector[k])::real = begin w = 1.0 * x; sa_plain(w) end
            f_plain_copy(x::vector[k])::real = begin w = 1.0 * x; sa_plain_copy(w) end
            f_transposed(x::vector[k])::real = begin w = 1.0 * x; sa_put(w', 7.0) end
            f_as_vector(x::vector[k])::real = begin w = 1.0 * x; sa_put(to_vector(w), 7.0) end
            f_either(x::vector[k])::real = begin w = 1.0 * x; sa_put(w[1] > 0.0 ? w : 2.0 * w, 7.0) + w[1] end
            f_vectors(x::vector[k])::real = begin w = 1.0 * x; sa_first(rep_array(w, 2), 7.0) + w[1] end
            f_vectors_apart(x::vector[k])::real = begin w = 1.0 * x; b = [1.0 * v for v in rep_array(w, 2)]; e = sa_first(b, 7.0); e + b[1][1] + b[2][1] + 100.0 * w[1] end
            f_writer(y) = begin z -> begin y[1] = z; 0.0 end end
            sa_plain_put(v::vector[n], z::real)::real = begin sa_put(1.0 * v, z) end
            f_list_part(x::vector[k])::real = begin b = [2.0 * x for i in 1:3]; e = sa_first(b[1:2], 7.0); b[1][1] + e end
        end
    end)
    message(f) = try stan_code(model([f])); "" catch e; sprint(showerror, e) end
    @test occursin("@deffun (sa_by_name): the body writes into its argument `v`", message(:f_by_name))
    @test occursin("@deffun (sa_plain): the body writes into its argument `v`", message(:f_plain))
    # `w'` is the memory of `w` in Julia, and Stan has no such second name.
    @test occursin(r"A function writes into its argument `\(?w[^`]*'", message(:f_transposed))
    @test occursin("A function writes into its argument `to_vector(", message(:f_as_vector))
    @test occursin(r"A function writes into its argument `[^`]*\?[^`]*:", message(:f_either))
    # A part of a list has the same vectors.
    @test occursin("A function writes into its argument `b`, which is given a part of a list", message(:f_list_part))
    @test occursin("or `[1.0 * v for v in …]` for a value of its own", message(:f_vectors))
    @test StanBlocks.stanc_check(stan_code(model([:f_vectors_apart]))).ok
    @test Base.invokelatest(julia(:f_vectors_apart), [1.0, 2.0]) == 108.0
    # An array that a given function doesn't hold is not copied.
    copied(f, g, v) = (f(g, v); @allocated f(g, v))
    long = ones(1000)
    @test Base.invokelatest(copied, julia(:sa_writes_deep), Base.invokelatest(julia(:f_writer), [2.0, 3.0]), long) < 1000
    @test Base.invokelatest(copied, julia(:sa_writes_deep), Base.invokelatest(julia(:f_writer), long), long) > 8000
    # In a model, a call from a function without `@inline` works.
    in_model(f) = Core.eval(SharedArguments, :(@slic (; K=2, obs=0.2) begin x::vector[K] ~ normal(0.0, 1.0); obs ~ normal(x[1], 1.0); y = $f(2.0 * x, 7.0) end))
    refused = try stan_code(in_model(:sa_put)); "" catch e; sprint(showerror, e) end
    @test occursin("Call it in a function without `@inline`", refused) && !occursin("__il", first(split(refused, "Stacktrace")))
    @test StanBlocks.stanc_check(stan_code(in_model(:sa_plain_put))).ok
    @test StanBlocks.stanc_check(stan_code(model([:f_plain_copy]))).ok
    @test Base.invokelatest(julia(:f_plain_copy), [1.0, 2.0]) == 19.0
end
@testitem "@juliacompat: a function can hand on an array of fixed length to one that writes into it" tags=[:slic, :juliacompat, :regression] setup=[SharedArguments] begin
    using .SharedArguments: sa_two, sa_captured, SVector, julia
    # The write of `sa_put` was lost, and `sa_two` gave 219.
    @test sa_two(SVector(1.0, 2.0), 7.0) == 279.0
    @test sa_captured(SVector(1.0, 2.0), 7.0) == 277.0
    # A default that is another argument doesn't turn that one into an `MVector` if nothing writes into it.
    Core.eval(SharedArguments, :(@deffun @juliacompat begin
        @inline sa_half(v) = begin 0.5 * v end
        @inline sa_total(v) = begin sum(v) end
        @inline sa_scaled(v, s) = begin v / s end
        j_default(v::vector[n], u::vector[n] = v)::vector[n] = begin sa_half(u) end
        j_default_number(v::vector[n], s::real = sa_total(v))::vector[n] = begin sa_scaled(v, s) end
        @inline sa_default_written(v, z, u = v) = begin e = sa_put(u, z); e + 10.0 * v[1] end
        j_default_written(x::vector[n])::real = begin sa_default_written(1.0 * x, 7.0) end
    end))
    @test Base.invokelatest(julia(:j_default), SVector(1.0, 2.0)) === SVector(0.5, 1.0)
    @test Base.invokelatest(julia(:j_default_number), SVector(1.0, 3.0)) === SVector(0.25, 0.75)
    @test Base.invokelatest(julia(:j_default_written), SVector(1.0, 2.0)) == 79.0
    # Stan code stops for these. In Julia, `c` had the 7.0 that the function wrote.
    Core.eval(SharedArguments, :(@deffun @juliacompat begin
        j_record(x::vector[k])::real = begin w = 1.0 * x; fs = (; put = z -> begin w[1] = z; 0.0 end, k = 1.0); h = z -> fs.put(z); sa_writes_deep(h, w) end
        j_parts(x::vector[k])::real = begin w = 1.0 * x; sa_parts((z -> begin w[1] = z; 0.0 end, 2.0), w) end
        j_chosen(x::vector[k])::real = begin w = 1.0 * x; sa_chosen([z -> begin w[1] = z; 0.0 end, z -> 0.0 * z], w, 1) end
        # `f` holds itself, so the search for what it holds has to stop where it has been.
        j_itself(x::vector[k])::real = begin w = 1.0 * x; f = z -> begin if z > 1.0; f(z - 1.0) else; w[1] = z; 0.0 end end; sa_writes_deep(f, 3.0 * w) + w[1] end
        j_record_itself(x::vector[k])::real = begin w = 1.0 * x; fs = (; put = z -> begin if z > 1.0; fs.put(z - 1.0) else; w[1] = z; 0.0 end end); sa_writes_field(fs, 3.0 * w) + w[1] end
        # `f` doesn't read `w`, so it doesn't hold it either, and the type of `w` is known.
        j_apart(x::vector[k])::real = begin w = 1.0 * x; f = u -> begin c = cumulative_sum(u); c[1] end; s = 0.0; for i in 1:2; w[i] = 2.0 * w[i]; s += w[i]; end; s + f(x) end
    end))
    for (name, value) in (:j_record => 1.0, :j_parts => 1.0, :j_chosen => 1.0, :j_itself => 4.0, :j_record_itself => 4.0, :j_apart => 7.0), x in ([1.0, 2.0], SVector(1.0, 2.0))
        @test Base.invokelatest(julia(name), x) == value
    end
    @test Base.invokelatest(x -> Base.return_types(julia(:j_apart), Tuple{typeof(x)}), [1.0, 2.0]) == [Float64]
    # A closure in a closure reads what the outer one writes. That stopped with an error.
    @test julia(:f_closures)([1.0, 2.0]) == 279.0
    v = [1.0, 2.0]
    @test sa_two(v, 7.0) == 279.0
    @test v == [7.0, 2.0]
    @test @inferred(julia(:f_literal)([1.0, 2.0])) == 279.0
end
