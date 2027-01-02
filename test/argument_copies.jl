"""
An assignment copies in Stan and in StanBlocks. The Julia method of a `@deffun` function left the
copy out where only a function that it called wrote into the array, so the caller's vector changed
too (todo 1n39cpj).
"""
@testmodule ArgumentCopies begin
    using StanBlocks
    import StanBlocks.stan: @deffun, @usertype, RaggedVector
    import BridgeStan
    using StanBlocks.StaticArrays: SVector, MVector
    @usertype struct AcBox
        c::vector
        s::real
    end
    const X = [1.0, 2.0]
    @deffun @juliacompat begin
        @inline ac_put(v, z) = begin v[1] = z; sum(v) end
        @inline ac_outer(v, z) = begin e = ac_put(v, z); e end
        @inline ac_keep(v) = begin v[1] = 5.0; v end
        @inline ac_put_list(b, z) = begin b[1][1] = z; sum(b[1]) end
        @inline ac_new_list(b, v) = begin b[1] = v; 0.0 end
        # `c = b` is a copy where the body writes into the list, also through another argument, as for a vector.
        @inline ac_list_beside(b, u) = begin c = b; e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_part_beside(b, u) = begin c = b[1:2]; e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_kept_beside(b, u) = begin c = b; h = ac_keeper(c); e = ac_put(u, 7.0); h(1.0)[1][1] end
        @inline ac_list_put_second(b) = begin c = b; e = ac_put(c[1], 7.0); b[1][1] + 10.0 * c[1][1] end
        @inline ac_list_read_beside(b, u) = begin c = b; s = sum(to_vector(c[1])); e = ac_put(u, 7.0); c[1][1] + e + 0.0 * s end
        @inline ac_list_put_each(b) = begin c = b; e = sum([ac_put(v, 5.0) for v in c]); b[1][1] + 10.0 * c[1][1] end
        @inline ac_list_put_first(b) = begin c = b; e = ac_put(ac_first(c), 7.0); b[1][1] + 10.0 * c[1][1] end
        @inline ac_list_put_given(b, f) = begin c = b; e = f(c[1], 7.0); b[1][1] + 10.0 * c[1][1] end
        @inline ac_list_either(b, d, z) = begin if z > 0.0; c = b; s = c[1][1]; else; c = d; e = ac_put(d[1], 7.0); s = c[1][1]; end; s end
        @inline ac_list_field(v) = begin t = ([2.0 * v for i in 1:2], 1.0); c = t[1]; t = ([3.0 * v for i in 1:2], 1.0); c[1][1] end
        @inline ac_list_part_new(b, d, v) = begin c = b[1:2]; d[1] = v; c[1][1] end
        @inline ac_list_read_by(f, b, u) = begin c = b; s = f(c[1]); e = ac_put(u, 7.0); c[1][1] + e + 0.0 * s end
        @inline ac_list_closure(b, u) = begin p = z -> begin c = b; e = ac_put(u, z); c[1][1] + e end; p(7.0) end
        @inline ac_list_chosen(b, d, u, z) = begin if z > 0.0; c = b; e = ac_put(u, 7.0); s = c[1][1] + e; else; c = d; s = c[1][1]; end; s end
        @inline ac_list_part_local(b, u) = begin c = b[1:2]; r = 2.0 * u; r[1] = 0.0; e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_closure_given(b) = begin p = v -> begin c = b; e = ac_put(v, 7.0); c[1][1] + e end; p(b[1]) end
        @inline ac_list_closure_called(b) = begin p = v -> begin c = ac_same(b); e = ac_put(v, 7.0); c[1][1] + e end; p(b[1]) end
        @inline ac_list_closure_by(f, b) = begin p = v -> begin c = b; e = f(v, 7.0); c[1][1] + e end; p(b[1]) end
        @inline ac_list_closure_twice(b, d) = begin p = z -> begin c = d; b[2][1] = z; 10.0 * c[1][1] + c[2][1] end; p(6.5) end
        @inline ac_list_closure_new(b, d, v) = begin p = z -> begin c = ac_same(b); d[1] = z * v; c[1][1] end; p(4.0) end
        @inline ac_list_put_and_new(b, u, d, v) = begin c = b; b[1][1] = 8.0; e = ac_new_list(d, 5.0 * v); c[1][1] + u[1] end
        @inline ac_list_called(b, u) = begin c = ac_same(b); e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_scaled_beside(b, u) = begin c = 3.0 .* b; e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_part_other(b, d, u, v) = begin c = b[1:2]; d[1] = v; e = ac_put(u, 7.0); c[1][1] + e end
        @inline ac_list_twice(b, d, u, z) = begin if z > 0.0; r = b; c = r; e = ac_put(u, 7.0); s = c[1][1] + e; else; r = d; s = r[1][1]; end; s end
        @inline ac_list_two_names(v) = begin b = [2.0 * v for i in 1:2]; c = b; d = c; c[1][1] = 7.0; 10.0 * d[1][1] + c[1][1] end
        @inline ac_beside_list(v, u) = begin b = [v for i in 1:2]; h = ac_keeper(b); e = ac_put(u, 7.0); h(1.0)[1][1] end
        @inline ac_named_list(v) = begin w = 1.0 * v; b = [w for i in 1:2]; h = ac_keeper(b); w[1] = 7.0; h(1.0)[1][1] end
        @inline ac_two(a, b) = begin a[1] = 5.0; b[1] end
        @inline ac_corner(m, z) = begin m[1, 1] = z; z end
        ac_store!(v, z) = begin v[1] = z; z end
        @inline ac_make(z) = begin v -> begin v[1] = z; z end end
        # The Julia method handed `vs` on as one more tuple.
        @inline ac_tail(h, vs...; e = h(1.0)) = begin e + sum(+(vs...)) end
        @inline ac_calls(h, v) = begin h(1.0) + sum(v) end
        # They write into an entry, or store a vector in an array.
        @inline ac_entry(a, z) = begin a[1][1] = z; z end
        @inline ac_through(a, z) = begin ac_put(a[1], z) end
        @inline ac_set(a, v) = begin a[1] = v; v[1] end
        # An argument that is assigned as well is a variable of its own in Stan code.
        @inline ac_assigned(v, z) = begin if z > 100.0; v = 2.0 * v; end; v[1] = z; sum(v) end
        @inline ac_give(f, v) = begin f(v, 5.0) end
        # The mean of a matrix and another one, which can be its own transpose.
        @inline ac_even(m, t) = begin m[1, 2] = 0.5 * (m[1, 2] + t[1, 2]); m[2, 1] = 0.5 * (m[2, 1] + t[2, 1]); m[2, 1] end
        ac_apply(f, x::vector[k])::real = begin w = 1.0 * x; e = f(w, 5.0); x[1] + 10.0 * w[1] + 100.0 * e end
        ac_reads(v::vector[k], z::real)::real = begin sum(v) + z end
    end
    # They give back their argument itself, or an entry of it, and `ac_vec` a value.
    @deffun @juliacompat begin
        @inline ac_same(v) = begin v end
        @inline ac_first(a) = begin a[1] end
        @inline ac_vec(v) = begin to_vector(v) end
        ac_fill!(v, z) = begin v[1] = z; v end
        ac_double!(v) = begin v .= 2.0 * v; v end
        # Its closure calls a function of an earlier block.
        @inline ac_maker(z) = begin v -> begin ac_put(v, z) end end
        ac_reader(t) = begin v -> begin ac_same(t) * sum(v) end end
        # A default, a field and a variable from outside are given back too.
        @inline ac_default(v, u = v) = begin u end
        @inline ac_field(q) = begin q.a end
        @inline ac_captured(v) = begin p = u -> begin v end; p(1.0) end
        # Only the method with two arguments gives one back.
        @inline ac_methods(v) = begin to_vector(v) end
        @inline ac_methods(v, z) = begin v end
        ac_plain(v::vector[n])::vector[n] = begin v end
        # Stan has these as functions. Each gives back its argument itself.
        ac_plain_row(v::vector[n])::row_vector[n] = begin v' end
        ac_plain_nested(v::vector[n])::vector[n] = begin ac_plain(v) end
        ac_plain_pair(v::vector[n]) = begin (v, 2.0) end
        ac_plain_apply(f, v) = begin f(v) end
        ac_plain_two(a, b) = begin a end
        ac_plain_all(vs...) = begin ac_plain_two(vs...) end
        # And these a new array.
        ac_plain_new(v::vector[n])::vector[n] = begin 2.0 * v end
        ac_plain_written(v::vector[n])::vector[n] = begin u = v; u[2] = 9.0; u end
        ac_plain_typed_written(v::vector[n])::vector[n] = begin u::vector[n] = v; u[2] = 9.0; u end
        ac_plain_filled(v::vector[n])::vector[n] = begin u = 0.0 * v; u[1:n] = v; u end
        ac_plain_rebound(v::vector[n])::vector[n] = begin u = v; u = 2.0 * u; u end
        ac_plain_new_rounds(v::vector[n], i::int)::vector[n] = begin i > 0 ? ac_plain_new_rounds(v, i - 1) : 2.0 * v end
        # Only a value or a statement of the function tells here.
        ac_plain_chosen(v::vector[n], c::real)::vector[n] = begin c > 0.0 ? v : 2.0 * v end
        ac_plain_branch(v::vector[n], c::real)::vector[n] = begin if c > 0.0; return v; end; return 2.0 * v end
        ac_plain_local(v::vector[n])::vector[n] = begin u = v; u end
        ac_plain_rounds(v::vector[n], i::int)::vector[n] = begin i > 0 ? ac_plain_rounds(v, i - 1) : v end
        ac_plain_first(a) = begin a[1] end
        ac_plain_field(v::vector[n])::vector[n] = begin ac_plain_pair(v)[1] end
        ac_plain_typed(v::vector[n])::vector[n] = begin u::vector[n] = v; u end
        ac_plain_stored(v::vector[n])::vector[2, n] = begin a::vector[2, n]; a[1] = v; a[2] = 2.0 * v; a end
        ac_plain_passed(v::vector[n], m::int)::vector[n] = begin b = 2.0 * v; c = 3.0 * v; d = 4.0 * v; for i in 1:m; d = c; c = b; b = v; end; d end
        @inline ac_local(v) = begin u = v; u end
        @inline ac_local_written(v) = begin u = v; u[2] = 9.0; u end
        @inline ac_local_rebound(v) = begin u = v; u = 2.0 * u; u end
        @inline ac_local_maybe(v, c) = begin u = v; if c > 5.0; u = 2.0 * v; end; u end
        @inline ac_local_first(a) = begin u = a[1]; u end
        @inline ac_local_keeper(v) = begin u = v; z -> begin u end end
        @inline ac_local_pair(v) = begin u = (v, 1.0); u[1] end
        @inline ac_local_called(v) = begin u = v; ac_plain_local(u) end
        @inline ac_local_nested(v) = begin u = v; g = z -> begin u end; y -> begin g(y) end end
        @inline ac_local_beside(v) = begin u = v; (z -> begin u end, 1.0) end
        # Julia copies at `u = v` here, as one of the two is written into.
        @inline ac_local_state(v) = begin u = v; z -> begin u[1] = z; sum(u) end end
        @inline ac_local_before(v, z) = begin u = v; v[1] = z; u end
        # Here `b` or `a` is written into, which can be the array of `v` under another name.
        @inline ac_local_two(v, b) = begin u = v; b[1] = 0.0; u end
        @inline ac_local_picked(v, a) = begin u = v; a[2] = 2.0 * v; u end
        ac_plain_through(v::vector[n])::vector[n] = begin ac_plain_apply(z -> begin v end, 1.0) end
        @inline ac_local_through(v) = begin u = v; ac_plain_apply(z -> begin u end, v) end
        ac_plain_repeated(v::vector[n]) = begin rep_array(v, 2) end
        # Can give back `y0`, but never `p`.
        ac_plain_steps(y0::vector[n], p::vector[m], steps::int)::vector[n] = begin y = y0; for i in 1:steps; y = y + 0.1 * p[1] * y; end; y end
        ac_plain_last(a, b, c) = begin y = c; if y[1] > 9.0; y = 2.0 * y; end; y end
        ac_plain_third(args...) = begin ac_plain_last(args...) end
        @inline ac_local_then_first(a) = begin u = a; u[1] end
        @inline ac_local_first_keeper(a) = begin u = a; z -> begin u[1] end end
        # In Julia, a comprehension of vectors has the vectors themselves.
        @inline ac_entries(v) = begin [v for i in 1:2] end
        @inline ac_entries_local(v) = begin u = v; [u for i in 1:2] end
        @inline ac_entries_keeper(v) = begin u = v; vs = [u for i in 1:2]; z -> begin vs end end
        @inline ac_pick(b) = begin u = b[1]; u end
        @inline ac_second(b) = begin c = b; c[1][1] = 7.0; b[1][1] end
        ac_plain_entries(v::vector[n]) = begin [v for i in 1:2] end
        # New vectors, which Stan code has as a `RaggedVector` that the function gives back.
        ac_plain_scaled(v::vector[n], s::real) = begin [s * v for i in 1:2] end
        ac_plain_starts(v::vector[n], m::int) = begin [v[1:m] for i in 1:2] end
        @inline ac_local_scaled(v) = begin b = ac_plain_scaled(v, 2.0); b end
        @inline ac_curried(a) = begin d -> begin v -> begin v[1] = a * d; a end end end
        # What `f` gives back, only its type tells.
        @inline ac_beside(f, w) = begin ac_two(w, f(w)) end
        # Here two functions must both give it back.
        @inline ac_beside_both(f, g, w) = begin ac_two(w, f(g(w))) end
        @inline ac_same_maker(z) = begin v -> begin v end end
        @inline ac_vec_maker(z) = begin v -> begin to_vector(v) end end
        @inline ac_calling(f) = begin v -> begin f(v) end end
        @inline ac_call(f, v) = begin f(v) end
        @inline ac_last(v, z) = begin v[2] = z; z end
        @inline ac_sub(c) = begin ac_put(c[2], 5.0) end
        @inline ac_replace(c) = begin c[2] = 3.0 * c[2]; sum(c[2]) end
        @inline ac_mixed(c, v) = begin c[2] = v; c[1][1] = 3.0; sum(c[2]) end
        @inline ac_duo(v, w) = begin sum([ac_last(w, 5.0 * i) * u for (i, u) in enumerate(v)]) end
        @inline ac_box(b, w, z) = begin w[1] = z; b.c[1] * b.s end
        # These closures hold an argument of the function that makes them.
        @inline ac_keeper(v) = begin z -> begin v end end
        @inline ac_vec_keeper(v) = begin z -> begin to_vector(v) end end
        @inline ac_writer(v) = begin u -> begin v[1] = 5.0; u[1] end end
        # And these after more than one call.
        @inline ac_keeper_of_keeper(v) = begin z -> begin (y -> begin v end) end end
        @inline ac_keeper_later(z) = begin v -> begin (y -> begin v end) end end
        @inline ac_pick(f, m, r) = begin ac_put(f(m, r), 5.0) end
        @inline ac_call_call(f, v) = begin ac_call(f, v) end
        @inline ac_same_call(f, v) = begin ac_same(f(v)) end
        # A function that calls its own other method, and two that call each other.
        @inline ac_forward(v, z::int) = begin ac_forward(v, 1.0 * z) end
        @inline ac_forward(v, z::real) = begin v * z end
        @inline ac_forward_put(v, z::int) = begin ac_forward_put(v, 1.0 * z) end
        @inline ac_forward_put(v, z::real) = begin v[1] = z; z end
        @inline ac_ring_a(v, z) = begin ac_ring_b(v, z) end
        @inline ac_ring_b(v, z::int) = begin ac_ring_a(v, 1.0 * z) end
        @inline ac_ring_b(v, z::real) = begin v * z end
        # Closures that hold a value they were given.
        @inline ac_times(z) = begin v -> begin v * z end end
        @inline ac_times_later(z) = begin a -> begin (b -> begin a * b * z end) end end
        @inline ac_times_via(z) = begin g = ac_times(z); g end
        @inline ac_times_early(z) = begin o = v -> begin h(v) end; h = ac_times(z); o end
        @inline ac_add_after(z, p) = begin v -> begin p(v) + 10.0 * z end end
        @inline ac_plus(a, b) = begin v -> begin a + 10.0 * b + v end end
        @inline ac_sums(a, b) = begin z -> begin sum(a) + 10.0 * sum(b) + z end end
        @inline ac_sum_times(v) = begin z -> begin sum(v) * z end end
        @inline ac_put_sum(v) = begin z -> begin v[1] = z; sum(v) end end
        @inline ac_two_of(q) = begin z -> begin q.a[1] + 10.0 * q.b[1] end end
        @inline ac_both(f, g) = begin e = g(5.0); f(1.0) + 10.0 * e end
        @inline ac_both_of(t) = begin e = t.g(5.0); t.f(1.0) + 10.0 * e end
        @inline ac_first_of(q) = begin z -> begin q.a[1] * q.b * z end end
        # `h` is a number here.
        ac_counts(v::real)::real = begin h = v; for i in 1:3; h = h + 1.0 * i; end; h end
        @inline ac_counts_in(v) = begin h = v; h = h + 1.0; h end
        # Only the method with two arguments writes.
        @inline ac_one_or_two(r) = begin 3.0 * sum(r) end
        @inline ac_one_or_two(v, z) = begin v[1] = z; sum(v) end
        @inline ac_row_of(m) = begin 2.0 * m[1] end
        @inline ac_row(m, i) = begin m[i] end
    end
    # These call functions that are defined after them.
    @deffun @juliacompat begin
        @inline ac_early(v, z) = begin ac_early_put(v, z) end
        @inline ac_early_bang(m) = begin ac_early_store!(m[1], 50.0) end
        @inline ac_early_beside(w) = begin ac_two(w, ac_early_plain(w)) end
    end
    @deffun @juliacompat begin
        @inline ac_early_put(v, z) = begin v[1] = z; sum(v) end
        ac_early_store!(v, z) = begin ac_put(v, z) end
        ac_early_plain(v::vector[n])::vector[n] = begin v end
    end
    @deffun @juliacompat @inline ac_early_maker(z) = begin v -> begin ac_early(v, z) end end
    # A second method in a later block leaves the first as it is.
    @deffun @juliacompat @inline ac_later(v, z) = begin v[1] = z; z end
    @deffun @juliacompat @inline ac_later(v, z, u) = begin u[1] = z; z end
    # The method that writes is defined after the caller.
    @deffun @juliacompat begin
        @inline ac_added(m::matrix[a, b], z) = begin z end
        @inline ac_adds(v, z) = begin ac_added(v, z) end
        @inline ac_adder(z) = begin v -> begin ac_added(v, z) end end
        @inline ac_added_same(m::matrix[a, b]) = begin 2.0 * m[1, 1] end
        @inline ac_adds_same(v) = begin ac_two(v, ac_added_same(v)) end
    end
    @deffun @juliacompat begin
        @inline ac_added(v::vector[n], z) = begin v[1] = z; z end
        @inline ac_added_same(v::vector[n]) = begin v end
    end
    # `x = [1, 2]`. Without the copy, `x[1]` was 5 afterwards.
    const CASES = (
        inline = (51.0, :(begin w = x; e = ac_put(w, 5.0); x[1] + 10.0 * w[1] end)),
        inline_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_put(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        nested = (51.0, :(begin w = x; e = ac_outer(w, 5.0); x[1] + 10.0 * w[1] end)),
        bang = (51.0, :(begin w = x; e = ac_store!(w, 5.0); x[1] + 10.0 * w[1] end)),
        bang_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_store!(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        closure = (51.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; e = p(w, 5.0); x[1] + 10.0 * w[1] end)),
        closure_entry = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; p = (v, z) -> begin v[1] = z; z end; e = p(a[1], 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        closure_around = (51.0, :(begin w = x; p = z -> begin w[1] = z; z end; e = p(5.0); x[1] + 10.0 * w[1] end)),
        closure_field = (151.0, :(begin q = (; a = x, b = x); p = (v, z) -> begin v[1] = z; z end; e = p(q.a, 5.0); x[1] + 10.0 * q.a[1] + 100.0 * q.b[1] end)),
        closure_second = (51.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; r = p; e = r(w, 5.0); x[1] + 10.0 * w[1] end)),
        made_at_once = (51.0, :(begin w = x; e = ac_make(5.0)(w); x[1] + 10.0 * w[1] end)),
        # Each `v` is the entry itself.
        comprehension = (1415.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = sum([ac_put(v, 5.0) for v in a]); a[1][1] + 10.0 * x[1] + 100.0 * e end)),
        part = (51.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; b = a[1:2]; e = ac_put(b[1], 5.0); a[1][1] + 10.0 * b[1][1] end)),
        in_round = (35.0, :(begin s = 0.0; for i in 1:2; u = x; e = ac_put(u, 5.0 * i); s += u[1] + 10.0 * x[1]; end; s end)),
        old_in_round = (156.0, :(begin w = 1.0 * x; s = 0.0; for i in 1:2; u = w; e = ac_put(w, 5.0 * i); s += u[1] + 10.0 * w[1]; end; s end)),
        closure_in_round = (135.0, :(begin w = x; p = (v, z) -> begin v[1] = z; z end; s = 0.0; for i in 1:2; u = w; e = p(u, 5.0 * i); s += u[1] + 10.0 * w[1]; end; s + 100.0 * x[1] end)),
        in_branch = (51.0, :(begin w = x; if x[1] > 0.0; e = ac_put(w, 5.0); end; x[1] + 10.0 * w[1] end)),
        from_branch = (51.0, :(begin w = 2.0 * x; if x[1] > 0.0; w = x; end; e = ac_put(w, 5.0); x[1] + 10.0 * w[1] end)),
        in_sum = (16.0, :(begin w = x; w[1] + ac_store!(w, 5.0) + 10.0 * x[1] end)),
        given_back = (9251.0, :(begin w = x; u = ac_keep(w); u[2] = 9.0; x[1] + 10.0 * w[1] + 100.0 * w[2] + 1000.0 * u[2] end)),
        # Both arguments are one array here, as in Julia.
        same_twice = (15.0, :(begin w = x; e = ac_two(w, w); e + 10.0 * x[1] end)),
        beside = (51.0, :(begin w = x; e = ac_two(w, x); e + 10.0 * w[1] end)),
        matrix = (51.0, :(begin M = x * x'; N = M; e = ac_corner(N, 5.0); M[1, 1] + 10.0 * N[1, 1] end)),
        # The Julia method holds such a vector as a static one, which a function can write into too.
        literal = (55.0, :(begin w = [x[1], x[2]]; e = ac_put(w, 5.0); w[1] + 10.0 * (e - 2.0) end)),
        literal_bang = (55.0, :(begin w = [x[1], x[2]]; e = ac_store!(w, 5.0); w[1] + 10.0 * e end)),
        tail = (8.0, :(begin ac_tail(z -> 2.0 * z, x, x) end)),
        tail_given = (11.0, :(begin ac_tail(z -> 2.0 * z, x, x; e = 5.0) end)),
        called = (5.0, :(begin ac_calls(z -> 2.0 * z, x) end)),
        entry_inside = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_entry(a, 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        entry_through = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_through(a, 5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        entry_closure = (151.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; p = z -> begin a[1][1] = z; z end; e = p(5.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        stored_inside = (772.0, :(begin a::vector[2, k]; a[2] = x; w = 1.0 * x; e = ac_set(a, w); w[1] = 77.0; a[1][1] + 10.0 * w[1] + e end)),
        stored_closure = (772.0, :(begin a::vector[2, k]; a[2] = x; w = 1.0 * x; p = v -> begin a[1] = v; v[1] end; e = p(w); w[1] = 77.0; a[1][1] + 10.0 * w[1] + e end)),
        assigned_inside = (18.0, :(begin w = x; e = ac_assigned(w, 5.0); x[1] + 10.0 * w[1] + e end)),
        assigned_closure = (18.0, :(begin w = x; p = (v, z) -> begin if z > 100.0; v = 2.0 * v; end; v[1] = z; sum(v) end; e = p(w, 5.0); x[1] + 10.0 * w[1] + e end)),
        assigned_passed = (18.0, :(begin w = x; e = ac_give(ac_assigned, w); x[1] + 10.0 * w[1] + e end)),
        # The function's own argument.
        own_same = (75.0, :(begin x = to_vector(x); e = ac_put(x, 5.0); x[1] + 10.0 * e end)),
        own_choice = (75.0, :(begin x = x[1] > 0.0 ? x : 2.0 * x; e = ac_put(x, 5.0); x[1] + 10.0 * e end)),
        own_given = (75.0, :(begin x = x; e = ac_put(x, 5.0); x[1] + 10.0 * e end)),
        own_updated = (95.0, :(begin x *= 2.0; e = ac_put(x, 5.0); x[1] + 10.0 * e end)),
        later_method = (51.0, :(begin w = x; e = ac_later(w, 5.0); x[1] + 10.0 * w[1] end)),
        later_second = (51.0, :(begin w = x; u = x; e = ac_later(x, 5.0, w); u[1] + 10.0 * w[1] end)),
        row_place = (62.0, :(begin M = x * x'; N = M; e = ac_put(N[1], 50.0); N[1, 1] + 10.0 * M[1, 1] + N[1, 2] end)),
        # Stan writes into a row that is given to the function itself, not to one that passes it on.
        row_in_entry = (70.0, :(begin M = x * x'; a::matrix[2, k, k]; a[1] = M; a[2] = M; e = ac_put(a[1][2], 50.0); a[1][2, 1] + 10.0 * a[2][2, 1] end)),
        row_passed = (63.0, :(begin M = x * x'; N = M; e = ac_outer(N[1], 50.0); N[1, 1] + 10.0 * M[1, 1] + e end)),
        row_given = (71.0, :(begin N = x * x'; e = ac_give(ac_put, N[1]); N[1, 1] + 10.0 * e end)),
        row_maker = (53.0, :(begin N = x * x'; p = ac_maker(50.0); e = p(N[1]); N[1, 1] + e end)),
        row_curried = (53.0, :(begin N = x * x'; h = a -> begin d -> begin v -> begin ac_put(v, a * d) end end end; e = h(50.0)(1.0)(N[1]); N[1, 1] + e end)),
        row_closure = (100.0, :(begin N = x * x'; p = (v, z) -> begin v[1] = z; z end; e = p(N[1], 50.0); N[1, 1] + e end)),
        # `a[1][2]` is the entry `a[1, 2]`, also for a function that passes it on.
        entry_in_steps = (171.0, :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; e = ac_outer(a[1][2], 7.0); x[1] + 10.0 * a[1, 2][1] + 100.0 * a[2, 1][1] end)),
        entry_at_once = (171.0, :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; e = ac_outer(a[1, 2], 7.0); x[1] + 10.0 * a[1, 2][1] + 100.0 * a[2, 1][1] end)),
        # A partial index shares its vectors, but has its own slots for them.
        partial_write = (57.0, :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; e = ac_sub(a[1]); e + 10.0 * a[1][2][1] end)),
        partial_simplex = (2.0, :(begin a::simplex[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x / sum(x); end; e = ac_through(a[1], 0.2); 10.0 * a[1][1][1] end)),
        partial_replace = (19.0, :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; e = ac_replace(a[1]); e + 10.0 * a[1][2][1] end)),
        partial_pass = (31.0, :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; e = ac_set(a[1], 3.0 * x); a[1][1][1] + 10.0 * e end)),
        same_box = (7.0, :(begin w = 1.0 * x; ac_box(AcBox(w, w[1]), w, 7.0) end)),
        computed_box = (2.0, :(begin w = 1.0 * x; ac_box(AcBox(2.0 * w, w[1]), w, 7.0) end)),
        # A call that gives back its argument stands for it.
        same_bang = (20.0, :(begin w = x; ac_double!(ac_fill!(w, 3.0)); sum(w) + 10.0 * x[1] end)),
        same_inline = (71.0, :(begin w = x; e = ac_put(ac_same(w), 7.0); x[1] + 10.0 * w[1] end)),
        same_closure = (71.0, :(begin w = x; p = v -> begin v end; e = ac_put(p(w), 7.0); x[1] + 10.0 * w[1] end)),
        same_outer = (71.0, :(begin w = x; p = z -> begin w end; e = ac_put(p(1.0), 7.0); x[1] + 10.0 * w[1] end)),
        same_entry = (171.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_put(ac_first(a), 7.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        same_beside = (5.0, :(begin w = x; ac_two(w, ac_same(w)) end)),
        value_beside = (1.0, :(begin w = x; ac_two(w, ac_vec(w)) end)),
        same_index = (171.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = ac_put(ac_same(a)[1], 7.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        same_field = (71.0, :(begin w = x; q = (; a = w, z = 1.0); e = ac_put(ac_same(q).a, 7.0); x[1] + 10.0 * q.a[1] end)),
        same_field_inside = (71.0, :(begin w = x; q = (; a = w, z = 1.0); e = ac_put(ac_field(q), 7.0); x[1] + 10.0 * q.a[1] end)),
        same_comprehension = (771.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = sum([ac_put(v, 7.0) for v in ac_same(a)]); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        same_default = (71.0, :(begin w = x; e = ac_put(ac_default(w), 7.0); x[1] + 10.0 * w[1] end)),
        same_captured = (71.0, :(begin w = x; e = ac_put(ac_captured(w), 7.0); x[1] + 10.0 * w[1] end)),
        # What an unknown function gives back beside the array that is written.
        unknown_same = (5.0, :(begin w = x; ac_beside(ac_same, w) end)),
        unknown_same_closure = (5.0, :(begin w = x; ac_beside(v -> begin v end, w) end)),
        unknown_value = (1.0, :(begin w = x; ac_beside(ac_plain, w) end)),
        unknown_value_closure = (1.0, :(begin w = x; ac_beside(v -> begin to_vector(v) end, w) end)),
        unknown_method = (1.0, :(begin w = x; ac_beside(ac_methods, w) end)),
        both_same = (5.0, :(begin w = x; ac_beside_both(ac_same, ac_same, w) end)),
        both_first_value = (1.0, :(begin w = x; ac_beside_both(ac_vec, ac_same, w) end)),
        both_second_value = (1.0, :(begin w = x; ac_beside_both(ac_same, ac_vec, w) end)),
        both_made = (5.0, :(begin w = x; ac_two(w, ac_same_maker(1.0)(ac_same_maker(2.0)(w))) end)),
        both_made_value = (1.0, :(begin w = x; ac_two(w, ac_same_maker(1.0)(ac_vec_maker(2.0)(w))) end)),
        calling_same = (5.0, :(begin w = x; ac_two(w, ac_calling(ac_same)(w)) end)),
        calling_value = (1.0, :(begin w = x; ac_two(w, ac_calling(ac_vec)(w)) end)),
        call_made = (5.0, :(begin w = x; ac_two(w, ac_call(ac_same_maker(1.0), w)) end)),
        call_made_value = (1.0, :(begin w = x; ac_two(w, ac_call(ac_vec_maker(1.0), w)) end)),
        method_value = (1.0, :(begin w = x; ac_two(w, ac_methods(w)) end)),
        later_put = (501.0, :(begin w = x; p = ac_early_maker(50.0); e = p(w); x[1] + 10.0 * w[1] end)),
        later_bang = (53.0, :(begin N = x * x'; e = ac_early_bang(N); N[1, 1] + e end)),
        later_value = (1.0, :(begin w = x; ac_early_beside(w) end)),
        row_curried_writes = (100.0, :(begin N = x * x'; e = ac_curried(50.0)(1.0)(N[1]); N[1, 1] + e end)),
        later_added = (51.0, :(begin w = x; e = ac_adds(w, 5.0); x[1] + 10.0 * w[1] end)),
        later_added_made = (51.0, :(begin w = x; e = ac_adder(5.0)(w); x[1] + 10.0 * w[1] end)),
        later_added_same = (5.0, :(begin w = x; ac_adds_same(w) end)),
        # The closure writes into the array that its argument is computed from.
        outside_computed = (1.0, :(begin w = x; p = u -> begin w[1] = 5.0; u[1] end; p(to_vector(w)) end)),
        outside_itself = (5.0, :(begin w = x; p = u -> begin w[1] = 5.0; u[1] end; p(w) end)),
        outside_handed = (1.0, :(begin w = x; p = u -> begin e = ac_put(w, 5.0); u[1] end; p(to_vector(w)) end)),
        outside_passed = (1.0, :(begin w = x; p = u -> begin w[1] = 5.0; u[1] end; ac_call(p, to_vector(w)) end)),
        outside_made = (1.0, :(begin w = x; p = ac_writer(w); p(to_vector(w)) end)),
        outside_at_once = (1.0, :(begin w = x; (u -> begin w[1] = 5.0; u[1] end)(to_vector(w)) end)),
        # What a made closure gives back can be an array from outside.
        held = (71.0, :(begin w = x; p = ac_keeper(w); e = ac_put(p(1.0), 7.0); x[1] + 10.0 * w[1] end)),
        held_at_once = (71.0, :(begin w = x; e = ac_put(ac_keeper(w)(1.0), 7.0); x[1] + 10.0 * w[1] end)),
        held_entry = (171.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; p = ac_keeper(a[1]); e = ac_put(p(1.0), 7.0); x[1] + 10.0 * a[1][1] + 100.0 * a[2][1] end)),
        held_beside = (5.0, :(begin w = x; p = ac_keeper(w); ac_two(w, p(1.0)) end)),
        held_value = (1.0, :(begin w = x; p = ac_vec_keeper(w); ac_two(w, p(1.0)) end)),
        held_two_calls = (5.0, :(begin w = x; ac_two(w, ac_keeper_of_keeper(w)(1.0)(2.0)) end)),
        held_two_calls_named = (5.0, :(begin w = x; p = ac_keeper_of_keeper(w); q = p(1.0); ac_two(w, q(2.0)) end)),
        held_second_call = (5.0, :(begin w = x; ac_two(w, ac_keeper_later(1.0)(w)(2.0)) end)),
        held_outside = (5.0, :(begin w = x; h = a -> begin (y -> begin w end) end; ac_two(w, h(1.0)(2.0)) end)),
        held_outside_value = (1.0, :(begin w = x; h = a -> begin (y -> begin to_vector(w) end) end; ac_two(w, h(1.0)(2.0)) end)),
        held_passed = (71.0, :(begin w = x; p = ac_keeper(w); e = ac_put(ac_call(p, 1.0), 7.0); x[1] + 10.0 * w[1] end)),
        held_passed_on = (5.0, :(begin w = x; p = z -> begin w end; ac_two(w, ac_call_call(p, 1.0)) end)),
        held_same = (5.0, :(begin w = x; p = z -> begin w end; ac_two(w, ac_same_call(p, 1.0)) end)),
        # Names that the code uses itself for such functions.
        named_through = (5.0, :(begin through = x; p = z -> begin through end; ac_two(through, p(1.0)) end)),
        forward = (2.0, :(begin w = x; ac_two(w, ac_forward(w, 2)) end)),
        forward_put = (571.0, :(begin w = x; e = ac_forward_put(w, 5); x[1] + 10.0 * (w[1] + 2.0) + 100.0 * e end)),
        ring = (2.0, :(begin w = x; ac_two(w, ac_ring_a(w, 2)) end)),
        computed_row = (18.0, :(ac_one_or_two(ac_row_of(x * x')))),
        # What a closure was given stays as it was, whatever the statements after it change.
        given_number = (32.0, :(begin s = 2.0; h = ac_times(s); s = 3.0; h(x[1]) + 10.0 * s end)),
        given_sum = (3.0, :(begin s = 2.0; h = ac_times(s + 1.0); s = 5.0; h(x[1]) end)),
        given_vector = (6.0, :(begin w = 2.0 * x; h = ac_times(w); w = 3.0 * x; sum(h(1.0)) end)),
        given_entry = (2.0, :(begin w = 2.0 * x; h = ac_times(w[1]); w[1] = 30.0; h(1.0) end)),
        given_entry_put = (2.0, :(begin w = 2.0 * x; h = ac_times(w[1]); e = ac_put(w, 30.0); h(1.0) end)),
        given_index = (2.0, :(begin w = 2.0 * x; i = 1; h = ac_times(w[i]); i = 2; h(1.0) end)),
        given_curried = (12.0, :(begin s = 2.0; h = ac_times_later(s)(3.0); s = 5.0; h(x[2]) end)),
        given_via = (2.0, :(begin s = 2.0; h = ac_times_via(s); s = 3.0; h(1.0) end)),
        given_loop = (72.0, :(begin s = 2.0; h = ac_times(s); for i in 1:2; s = s + 2.5; end; h(1.0) + 10.0 * s end)),
        given_in_loop = (5.0, :(begin s = 1.0; e = 0.0; for i in 1:2; h = ac_times(s); s = s + 1.0; e = e + h(x[i]); end; e end)),
        given_branch = (22.0, :(begin s = 2.0; h = ac_times(s); if x[1] > 5.0; s = 3.0; end; h(1.0) + 10.0 * s end)),
        given_itself = (8.0, :(begin s = 2.0; h = ac_times(s); s = h(s); s = h(s); s end)),
        given_twice = (32.0, :(begin s = 2.0; h = ac_times(s); s = 3.0; g = ac_times(s); s = 4.0; h(1.0) + 10.0 * g(1.0) end)),
        given_around = (25.0, :(begin s = 2.0; h = ac_times(s); o = v -> begin h(v) + s end; s = 3.0; o(1.0) + 10.0 * h(1.0) end)),
        given_by_closure = (52.0, :(begin s = 2.0; h = ac_times(s); p = z -> begin s = z; z end; e = p(5.0); h(1.0) + 10.0 * s end)),
        given_called = (10.0, :(begin s = 2.0; p = z -> begin s = z; z end; ac_times(s)(p(5.0)) end)),
        given_dotted = (30.0, :(begin s = 2.0; p = z -> begin s = z; z end; sum(ac_times(s).(x .* p(5.0))) end)),
        given_as_argument = (52.0, :(begin s = 2.0; p = z -> begin s = z; z end; ac_both(ac_times(s), p) end)),
        given_in_tuple = (52.0, :(begin s = 2.0; p = z -> begin s = z; z end; ac_both_of((; f=ac_times(s), g=p)) end)),
        given_in_block = (32.0, :(begin s = 2.0; h = ac_times(s); begin n = 2; s = 3.0; end; h(1.0) + 10.0 * s end)),
        given_same_name = (381.0, :(begin h = ac_times(x[1]); e = ac_counts(x[2]); u = ac_counts_in(x[2]); h(1.0) + 10.0 * e + 100.0 * u end)),
        given_two_blocks = (32.0, :(begin s = 2.0; begin begin h = ac_times(s); s = 3.0; end; end; h(1.0) + 10.0 * s end)),
        given_to_earlier = (32.0, :(begin s = 2.0; o = v -> begin h(v) end; h = ac_times(s); s = 3.0; o(1.0) + 10.0 * s end)),
        given_to_two_earlier = (32.0, :(begin s = 2.0; p = v -> begin o(v) end; o = v -> begin h(v) end; h = ac_times(s); s = 3.0; p(1.0) + 10.0 * s end)),
        given_chosen = (2.0, :(begin i = 0; s = 2.0; h = ac_times(i > 0 ? x[i] : s); s = 3.0; i = 1; h(1.0) end)),
        given_field = (5.0, :(begin a = 1.0 * x; b = 2.0; h = ac_first_of((; a=a, b=b)); a = 7.0 * x; b = 3.0; h(1.0) + b end)),
        given_beside_array = (2.0, :(begin s = 2.0; w = 1.0 * x; h = ac_keeper(x[1] > 5.0 ? w : s * w); s = 9.0; w[1] = 7.0; h(1.0)[1] end)),
        # The name can stand for another closure after the branch or the loop.
        given_again_branch = (37.0, :(begin s = 2.0; e = 0.0; if x[1] > 0.0; h = ac_times(s); e = h(1.0); s = 3.0; end; h = ac_times(5.0); e + h(1.0) + 10.0 * s end)),
        given_again_loop = (92.0, :(begin s = 2.0; e = 0.0; for i in 1:2; h = ac_times(s); e = e + h(1.0); s = s + 1.0; end; for i in 1:2; h = ac_times(3.0 * s); e = e + h(1.0); s = s + 1.0; end; e + 10.0 * s end)),
        # `a[5]` doesn't exist.
        given_guarded = (3.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; w = 3.0 * x; i = 5; h = ac_keeper(i <= 2 ? a[i] : w); a[1] = 5.0 * x; h(1.0)[1] end)),
        # The closure is called through one that was written before it.
        given_to_earlier_loop = (44.0, :(begin s = 2.0; e = 0.0; o = v -> begin h(v) end; h = ac_times(s); for i in 1:2; e = e + o(1.0); s = s + 1.0; end; e + 10.0 * s end)),
        given_to_earlier_branch = (32.0, :(begin s = 2.0; e = 0.0; o = v -> begin h(v) end; h = ac_times(s); if x[1] > 0.0; s = 3.0; e = o(1.0); end; e + 10.0 * s end)),
        given_to_earlier_call = (57.0, :(begin s = 2.0; o = v -> begin h(v) end; h = ac_times(s); p = z -> begin s = z; z end; e = p(5.0) + o(1.0); e + 10.0 * s end)),
        given_to_named = (32.0, :(begin s = 2.0; o = v -> begin h(v) end; q = o; h = ac_times(s); s = 3.0; q(1.0) + 10.0 * s end)),
        given_to_returned = (32.0, :(begin s = 2.0; h = ac_times_early(s); s = 3.0; h(1.0) + 10.0 * s end)),
        # The value changes in a call, and in a round of a loop before the closure is called.
        given_in_condition = (23.0, :(begin s = 2.0; e = 0.0; h = ac_times(s); while h(1.0) + e < 5.0; s = s + 1.0; e = e + 1.0; end; e + 10.0 * h(1.0) end)),
        given_in_rounds = (538.0, :(begin s = 2.0; e = 0.0; n = 0; h = ac_times(s); p = z -> begin s = s + z; s end; while n < 3; n = n + 1; e = e + h(1.0) + p(1.0); end; e + 10.0 * h(1.0) + 100.0 * s end)),
        given_in_elements = (765.0, :(begin s = 2.0; h = ac_times(s); p = z -> begin s = s + z; s end; v = [h(1.0) + p(1.0) for i in 1:3]; v[1] + 10.0 * v[2] + 100.0 * v[3] end)),
        given_elseif = (4220.0, :(begin s = 2.0; e = 0.0; h = ac_times(s); if x[1] > 5.0; s = 3.0; e = h(1.0); elseif x[2] > 1.0; s = 4.0; e = 10.0 * h(1.0); else; e = h(3.0); end; e + 100.0 * h(1.0) + 1000.0 * s end)),
        given_else_call = (2203.0, :(begin s = 2.0; e = 0.0; h = ac_times(s); p = z -> begin s = z; z end; if x[1] > 5.0; e = p(7.0) + h(1.0); else; e = h(1.5); end; e + 100.0 * h(1.0) + 1000.0 * s end)),
        given_elseif_call = (622.0, :(begin s = 2.0; h = ac_times(s); p = z -> begin s = z; z end; e = 0.0; if x[1] > 5.0; e = 1.0; elseif p(6.0) > 1.0; e = h(1.0); end; e + 10.0 * h(1.0) + 100.0 * s end)),
        given_elseif_else = (622.0, :(begin s = 2.0; h = ac_times(s); p = z -> begin s = z; z end; e = 0.0; if x[1] > 5.0; e = 1.0; elseif p(6.0) > 7.0; e = 3.0; else; e = h(1.0); end; e + 10.0 * h(1.0) + 100.0 * s end)),
        # Another closure changes the value and calls the closure that was given it.
        given_then_changed = (52.0, :(begin s = 2.0; h = ac_times(s); g = v -> begin s = v; h(1.0) + 10.0 * s end; g(5.0) end)),
        given_then_changed_call = (525.0, :(begin s = 2.0; h = ac_times(s); p = z -> begin s = z; z end; g = v -> begin p(v) + 10.0 * h(1.0) end; g(5.0) + 100.0 * s end)),
        given_then_changed_early = (502.0, :(begin s = 2.0; o = v -> begin h(v) end; h = ac_times(s); p = z -> begin s = z; o(1.0) end; p(5.0) + 100.0 * s end)),
        given_then_changed_branch = (104.0, :(begin s = 2.0; h = ac_times(s); g = v -> begin if v > 1.0; s = v; end; h(1.0) + 10.0 * s end; g(5.0) + g(0.5) end)),
        given_then_changed_loop = (124.0, :(begin s = 2.0; h = ac_times(s); g = v -> begin e = 0.0; for i in 1:2; s = s + v; e = e + h(1.0); end; e + 10.0 * s end; g(5.0) end)),
        given_then_changed_array = (51.0, :(begin w = 1.0 * x; h = ac_times(w[1]); g = v -> begin w = v * x; h(1.0) + 10.0 * w[1] end; g(5.0) end)),
        # The closure's own call changes it.
        given_and_changing = (2725.0, :(begin s = 2.0; p = z -> begin s = z; z end; g = ac_add_after(s, p); g(5.0) + 100.0 * g(7.0) end)),
        # The two sides have different sizes, and `w[5:2]` doesn't exist.
        given_side_sizes = (6.0, :(begin w = 1.0 * x; u = 2.0 * x; h = ac_sum_times(x[1] > 5.0 ? w[1:1] : u); w = 4.0 * x; h(1.0) end)),
        given_side_range = (6.0, :(begin w = 1.0 * x; u = 2.0 * x; i = 5; h = ac_sum_times(i <= 2 ? w[i:2] : u); w = 4.0 * x; h(1.0) end)),
        # A write into another entry changes nothing.
        given_other_entry = (1.0, :(begin w = 1.0 * x; if x[1] > 0.0; h = ac_times(w[1]); w[2] = 9.0; end; h(1.0) end)),
        given_other_slice = (10.0, :(begin w = 1.0 * x; if x[1] > 0.0; h = ac_sum_times(w[1:1]); w[2] = 9.0; end; h(1.0) + w[2] end)),
        given_slice = (12.0, :(begin w = 1.0 * x; h = ac_sum_times(w[1:2]); w[2] = 9.0; h(1.0) + w[2] end)),
        given_slice_entry = (11.0, :(begin w = 1.0 * x; h = ac_times(w[1:2][2]); w[2] = 9.0; h(1.0) + w[2] end)),
        given_slice_moved = (18.0, :(begin w = 1.0 * x; i = 1; h = ac_sum_times(w[i:i]); i = 2; w[i - 1] = 8.0; h(1.0) + w[1] + 9.0 end)),
        given_side_values = (6.0, :(begin w = 1.0 * x; h = ac_sum_times(x[1] > 5.0 ? w[1:1] : 2.0 * w); w = 4.0 * x; h(1.0) end)),
        given_side_nested = (6.0, :(begin w = 1.0 * x; h = ac_sum_times(x[1] > 5.0 ? w[1:1] : x[2] > 5.0 ? w[2:1] : 2.0 * w); w = 4.0 * x; h(1.0) end)),
        # The same side or entry under two conditions, and a range that is empty.
        given_twice_entry = (21.0, :(begin w = 1.0 * x; j = 1; h = ac_plus(x[1] > 5.0 ? w[j + 1] : 1.0, x[1] > 0.0 ? w[j + 1] : 1.0); j = 0; w = 4.0 * x; h(0.0) end)),
        given_twice_slice = (16.0, :(begin w = 1.0 * x; u = 2.0 * x; h = ac_plus(sum(x[1] > 5.0 ? w[1:1] : u), sum(x[1] > 0.0 ? w[1:1] : u)); w = 4.0 * x; h(0.0) end)),
        given_empty = (5.0, :(begin w = 1.0 * x; i = 3; h = ac_sum_times(w[i:(i - 2)]); w = 5.0 * x; h(1.0) + w[1] end)),
        # The closure holds the array `w` itself, so a write into it counts.
        shared_plain = (7.0, :(begin w = x; h = ac_keeper(w); w[1] = 7.0; h(1.0)[1] end)),
        shared_fresh = (7.0, :(begin w = 1.0 * x; h = ac_keeper(w); w[1] = 7.0; h(1.0)[1] end)),
        shared_vector = (7.0, :(begin w = 1.0 * x; h = ac_keeper(to_vector(w)); w[1] = 7.0; h(1.0)[1] end)),
        # The same through a function that gives it back.
        shared_function = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain(w)); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_row = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_row(w)); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_nested = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_nested(ac_plain(w))'); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_pair = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_pair(w)); w[1] = 7.0; h(1.0)[1][1] end)),
        shared_function_apply = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(v -> begin v end, w)); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_named = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(ac_plain, w)); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_all = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_all(w, x)); w[1] = 7.0; h(1.0)[1] end)),
        shared_function_rounds = (15.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain(w)); e = 0.0; for i in 1:2; w[1] = 5.0 * i; e = e + h(1.0)[1]; end; e end)),
        shared_function_then_new = (7.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain(w)); w[1] = 7.0; w = 3.0 * x; h(1.0)[1] end)),
        shared_function_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain(w)); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        # These give back a new array, or a part of one.
        own_function = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_new(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_apply = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(v -> begin 2.0 * v end, w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_named = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(ac_plain_new, w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_captured = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(u -> begin 2.0 * w end, x)); w[1] = 7.0; h(1.0)[1] end)),
        own_captured_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_apply(u -> begin w end, x)); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_function_typed_written = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_typed_written(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_filled = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_filled(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_slice = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_local(w)[1:2]); w[1] = 7.0; h(1.0)[1] end)),
        # Only an argument that the function can give back matters.
        own_steps_other = (1.0 * 1.2^3, :(begin w = 1.0 * x; p = 2.0 * x; h = ac_keeper(ac_plain_steps(w, p, 3)); p[1] = 7.0; h(1.0)[1] end)),
        own_third_other = (3.0, :(begin w = 1.0 * x; b = 2.0 * x; c = 3.0 * x; h = ac_keeper(ac_plain_third(w, b, c)); w[1] = 7.0; h(1.0)[1] end)),
        own_entries_new = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper([1.0 * a[i] for i in 1:2]); a[1][1] = 7.0; h(1.0)[1][1] end)),
        own_repeated_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(rep_array(w, 2)); w = 3.0 * x; w[1] = 7.0; h(1.0)[1][1] end)),
        own_repeated_new = (2.0, :(begin w = 1.0 * x; h = ac_keeper(rep_array(2.0 * w, 2)); w[1] = 7.0; h(1.0)[1][1] end)),
        # A slice of an array of vectors has the same vectors, but not a new one in the place of an old one.
        own_slice_not_new = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper(a[1:2]); a[1] = 3.0 * x; h(1.0)[1][1] end)),
        own_slice_other = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper(a[1:1]); a[2][1] = 7.0; h(1.0)[1][1] end)),
        own_slice_before = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = 0.0; for i in 2:2; h = ac_keeper(a[1:i-1]); a[i] = 2.0 * x; e = e + h(1.0)[1][1]; end; e end)),
        own_chosen_not_new_side = (1.0, :(begin w = 1.0 * x; h = ac_keeper(x[1] > 0.0 ? ac_plain_local(w) : 2.0 * x); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_field_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_pair(w)[1]); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_function_written = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_written(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_rebound = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_rebound(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_rounds = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_new_rounds(w, 2)); w[1] = 7.0; h(1.0)[1] end)),
        own_function_part = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain(w[1:2])); w[1] = 7.0; h(1.0)[1] end)),
        own_chosen = (1.0, :(begin w = 1.0 * x; h = ac_keeper(1.0 * ac_plain_chosen(w, 1.0)); w[1] = 7.0; h(1.0)[1] end)),
        own_chosen_beside = (1.0, :(begin w = 1.0 * x; u = 1.0 * x; h = ac_keeper(ac_plain_chosen(w, u[1])); u[1] = 3.0; h(1.0)[1] end)),
        own_chosen_not_new = (1.0, :(begin w = 1.0 * x; u = 1.0 * x; h = ac_keeper(ac_plain_chosen(w, u[1])); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_local_written = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_local_written(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_local_rebound = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_local_rebound(w)); w[1] = 7.0; h(1.0)[1] end)),
        own_local_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_local(w)); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_local_other = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper(ac_local_first(a)); a[2][1] = 7.0; h(1.0)[1] end)),
        own_local_then_other = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper(ac_local_then_first(a)); a[2][1] = 7.0; h(1.0)[1] end)),
        own_local_state = (7.0, :(begin w = 1.0 * x; h = ac_local_state(w); h(5.0) end)),
        own_local_called_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(ac_local_called(w)); w = 3.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        own_local_assigned = (1.0, :(begin w = 1.0 * x; b = ac_local(w); w[1] = 7.0; b[1] end)),
        # A comprehension of new vectors, and one whose vector `w` or `a[1]` gets a new one in its place.
        own_comprehension_new = (2.0, :(begin w = 1.0 * x; h = ac_keeper([2.0 * w for i in 1:2]); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper([w for i in 1:2]); w = 3.0 * x; w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_entry_not_new = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper([a[i] for i in 1:2]); a[1] = 3.0 * x; h(1.0)[1][1] end)),
        own_comprehension_other = (1.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper([a[1] for i in 1:2]); a[2][1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_read = (1.0, :(begin w = 1.0 * x; h = ac_keeper([w for i in 1:2]); e = h(1.0)[1][1]; w[1] = 7.0; e end)),
        own_comprehension_numbers = (1.0, :(begin w = 1.0 * x; h = ac_keeper([w[i] for i in 1:2]); w[1] = 7.0; h(1.0)[1] end)),
        own_comprehension_flat = (1.0, :(begin w = 1.0 * x; h = ac_keeper([y for i in 1:2 for y in w]); w[1] = 7.0; h(1.0)[1] end)),
        own_comprehension_slice = (1.0, :(begin w = 1.0 * x; h = ac_keeper([w[1:2] for i in 1:2]); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_assigned = (1.0, :(begin w = 1.0 * x; b = ac_plain_entries(w); h = ac_keeper(b); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_function = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_entries(2.0 * w)); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_result = (2.0, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_scaled(w, 2.0)); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_own = (72.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); g = ac_keeper(b[2]); b[1][1] = 7.0; 10.0 * h(1.0)[1] + g(1.0)[1] end)),
        own_comprehension_own_whole = (7.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b); b[1][1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_put = (11.0, :(begin w = 1.0 * x; b = ac_entries(w); e = ac_put(b[1], 7.0); w[1] + 10.0 * b[2][1] end)),
        # Such a result of a function is computed once, before what it was made from changes.
        ragged_written = (2.0, :(begin w = 1.0 * x; b = ac_plain_scaled(w, 2.0); w[1] = 7.0; b[1][1] end)),
        ragged_new = (2.0, :(begin w = 1.0 * x; b = ac_plain_scaled(w, 2.0); w = 3.0 * x; b[1][1] end)),
        ragged_itself = (1.0, :(begin w = 1.0 * x; b = ac_plain_entries(w); w[1] = 7.0; b[1][1] end)),
        ragged_number = (1.0, :(begin s = 1.0; b = ac_plain_scaled(x, s); s = 5.0; b[1][1] end)),
        ragged_number_branch = (1.0, :(begin s = 1.0; b = ac_plain_scaled(x, s); if x[1] > 0.0; s = 5.0; end; b[1][1] end)),
        ragged_rounds = (6.0, :(begin e = 0.0; s = 1.0; for i in 1:2; b = ac_plain_scaled(x, s); s = 5.0; e = e + b[1][1]; end; e end)),
        ragged_put = (2.0, :(begin w = 1.0 * x; b = ac_plain_scaled(w, 2.0); e = ac_put(w, 7.0); b[1][1] end)),
        ragged_count = (1.0, :(begin m = 2; b = ac_plain_starts(x, m); m = 5; c = b[1]; c[1] end)),
        ragged_read = (22.0, :(begin w = 1.0 * x; b = ac_plain_scaled(w, 2.0); w[1] = 7.0; e = 0.0; for v in b; e = e + v[1]; end; c = [3.0 * v for v in b]; e + sum(sum(b)) + c[1][1] end)),
        ragged_inline = (2.0, :(begin w = 1.0 * x; b = ac_local_scaled(w); w[1] = 7.0; b[1][1] end)),
        # It can be written into, and `c = b` copies then.
        ragged_entry = (97.0, :(begin b = ac_plain_scaled(x, 2.0); b[1][1] = 7.0; b[2] = 9.0 * x; b[1][1] + 10.0 * b[2][1] end)),
        ragged_entry_put = (7.0, :(begin b = ac_plain_scaled(x, 2.0); e = ac_put(b[1], 7.0); b[1][1] end)),
        ragged_entry_rounds = (15.0, :(begin b = ac_plain_scaled(x, 2.0); e = 0.0; for i in 1:2; b[i][1] = 5.0 * i; e = e + b[i][1]; end; e end)),
        ragged_second = (72.0, :(begin b = ac_plain_scaled(x, 2.0); c = b; b[1][1] = 7.0; 10.0 * b[1][1] + c[1][1] end)),
        comprehension_second = (72.0, :(begin b = [2.0 * x for i in 1:2]; c = b; b[1][1] = 7.0; 10.0 * b[1][1] + c[1][1] end)),
        comprehension_second_other = (72.0, :(begin b = [2.0 * x for i in 1:2]; c = b; c[1][1] = 7.0; b[1][1] + 10.0 * c[1][1] end)),
        # Stan takes no write into `b` whose index reads `b`.
        index_of_itself = (5.0, :(begin b::int[2]; b[1] = 2; b[2] = 1; b[b[1]] = 5; 1.0 * b[2] end)),
        # Its vectors are entries of their own, like `a[1]`: a write into one is seen, and a new one in its place is not.
        own_comprehension_replaced = (2.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); b[1] = 3.0 * x; h(1.0)[1] end)),
        own_comprehension_replaced_written = (2.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); b[1] = 3.0 * x; b[1][1] = 7.0; h(1.0)[1] end)),
        own_comprehension_other_replaced = (7.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); b[2] = 3.0 * x; b[1][1] = 7.0; h(1.0)[1] end)),
        own_comprehension_other_put = (2.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[2]); e = ac_put(b[1], 7.0); h(1.0)[1] end)),
        own_comprehension_same_put = (7.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); e = ac_put(b[1], 7.0); h(1.0)[1] end)),
        own_comprehension_index = (7.0, :(begin b = [2.0 * x for i in 1:2]; i = 1; h = ac_keeper(b[i]); i = 2; b[1][1] = 7.0; h(1.0)[1] end)),
        own_comprehension_named = (1.0, :(begin w = 1.0 * x; b = [w for i in 1:2]; h = ac_keeper(b); w[1] = 7.0; h(1.0)[1][1] end)),
        own_comprehension_named_inline = (1.0, :(begin w = 1.0 * x; b = ac_entries(w); h = ac_keeper(b); w[1] = 7.0; h(1.0)[1][1] end)),
        own_ragged_entry = (7.0, :(begin b = ac_plain_scaled(x, 2.0); h = ac_keeper(b[1]); b[1][1] = 7.0; h(1.0)[1] end)),
        own_ragged_entry_replaced = (2.0, :(begin b = ac_plain_scaled(x, 2.0); h = ac_keeper(b[1]); b[1] = 3.0 * x; h(1.0)[1] end)),
        own_ragged_entry_other = (2.0, :(begin b = ac_plain_scaled(x, 2.0); h = ac_keeper(b[1]); b[2][1] = 7.0; h(1.0)[1] end)),
        own_ragged_whole = (7.0, :(begin b = ac_plain_scaled(x, 2.0); h = ac_keeper(b); b[1][1] = 7.0; h(1.0)[1][1] end)),
        # Part of a list, what is computed from it, and the field of a tuple are lists of their own under a new name.
        ragged_second_part = (2.0, :(begin b = ac_plain_scaled(x, 2.0); c = b[1:2]; b[1][1] = 7.0; c[1][1] end)),
        ragged_second_computed = (6.0, :(begin b = ac_plain_scaled(x, 2.0); c = 3.0 .* b; b[1][1] = 7.0; c[1][1] end)),
        ragged_second_number = (2.0, :(begin s = 1.0; b = [2.0 * x for i in 1:2]; c = s .* b; s = 5.0; c[1][1] end)),
        ragged_second_field = (2.0, :(begin t = ([2.0 * x for i in 1:2], 1.0); c = t[1]; c[1][1] = 7.0; t[1][1][1] end)),
        ragged_second_field_put = (2.0, :(begin t = ([2.0 * x for i in 1:2], 1.0); c = t[1]; e = ac_put(t[1][1], 7.0); c[1][1] end)),
        ragged_second_third = (27.0, :(begin b = [2.0 * x for i in 1:2]; c = b; d = c; c[1][1] = 7.0; 10.0 * d[1][1] + c[1][1] end)),
        ragged_second_argument = (2.0, :(begin ac_second([2.0 * x for i in 1:2]) end)),
        ragged_updated = (9.0, :(begin b = ac_plain_scaled(x, 2.0); b[1][1] += 7.0; b[1][1] end)),
        ragged_updated_dotted = (9.0, :(begin b = ac_plain_scaled(x, 2.0); b[1] .= 9.0 * x; b[1][1] end)),
        # A loop reads each vector when its round begins, and an argument or a captured name can stand for the list.
        list_loop = (9.0, :(begin b = [2.0 * x for i in 1:2]; e = 0.0; for v in b; b[2][1] = 7.0; e += v[1]; end; e end)),
        list_loop_numbered = (16.0, :(begin b = [2.0 * x for i in 1:2]; e = 0.0; for (i, v) in enumerate(b); b[2][1] = 7.0; e += i * v[1]; end; e end)),
        list_in_tuple = (7.0, :(begin b = [2.0 * x for i in 1:2]; t = (b, ac_put(b[1], 7.0)); t[1][1][1] end)),
        list_comprehension = (185.0, :(begin b = [2.0 * x for i in 1:2]; e = sum([ac_put(v, 5.0) for v in b]); b[1][1] + 10.0 * e end)),
        list_argument = (13.0, :(begin b = [2.0 * x for i in 1:2]; b[1][1] + ac_put_list(b, 7.0) end)),
        list_argument_new = (2.0, :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper(b[1]); e = ac_new_list(b, 3.0 * x); h(1.0)[1] end)),
        list_captured = (2.0, :(begin b = [2.0 * x for i in 1:2]; p = z -> begin b[1][1] = z; 0.0 end; b[1][1] + p(7.0) end)),
        list_updated_index = (13.0, :(begin b = [2.0 * x for i in 1:2]; k = 1; b[2][k] += ac_put(b[1], 7.0); b[2][1] end)),
        list_updated_index_stored = (13.0, :(begin b = ac_plain_scaled(x, 2.0); k = 1; b[2][k] += ac_put(b[1], 7.0); b[2][1] end)),
        list_beside = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_beside(b, b[1]) end)),
        list_beside_stored = (13.0, :(begin b = ac_plain_scaled(x, 2.0); ac_list_beside(b, b[1]) end)),
        list_beside_before = (15.0, :(begin b = [2.0 * x for i in 1:2]; b[1][1] + ac_list_beside(b, b[1]) end)),
        list_beside_before_stored = (15.0, :(begin b = ac_plain_scaled(x, 2.0); b[1][1] + ac_list_beside(b, b[1]) end)),
        list_part_beside = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_part_beside(b, b[1]) end)),
        list_kept_beside = (2.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_kept_beside(b, b[1]) end)),
        list_put_second = (72.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_put_second(b) end)),
        list_read_beside = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_read_beside(b, b[1]) end)),
        list_put_each = (52.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_put_each(b) end)),
        list_put_first = (72.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_put_first(b) end)),
        list_put_given = (72.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_put_given(b, (v, z) -> begin v[1] = z; z end) end)),
        list_put_given_through = (72.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_put_given(b, (v, z) -> begin ac_put(v, z) end) end)),
        list_read_by = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_read_by(sum, b, b[1]) end)),
        list_closure = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure(b, b[1]) end)),
        list_chosen = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_chosen(b, b, b[1], 1.0) end)),
        list_part_local = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_part_local(b, b[1]) end)),
        list_closure_given = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure_given(b) end)),
        list_closure_called = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure_called(b) end)),
        list_closure_by = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure_by(ac_put, b) end)),
        list_closure_twice = (22.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure_twice(b, b) end)),
        list_closure_new = (2.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_closure_new(b, b, x) end)),
        list_closure_here = (13.0, :(begin b = [2.0 * x for i in 1:2]; p = v -> begin c = b; e = ac_put(v, 7.0); c[1][1] + e end; p(b[1]) end)),
        list_closure_later = (13.0, :(begin p = v -> begin c = b; e = ac_put(v, 7.0); c[1][1] + e end; b = [2.0 * x for i in 1:2]; p(b[1]) end)),
        list_closure_outside = (209.0, :(begin b = [2.0 * x for i in 1:2]; p = z -> begin c = b; s = c[1][1]; s end; e = p(1.0); b[1][1] = 7.0; 100.0 * e + 1.0 * p(1.0) + 2.0 end)),
        list_called = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_called(b, b[1]) end)),
        list_scaled_beside = (17.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_scaled_beside(b, b[1]) end)),
        list_part_other = (13.0, :(begin b = [2.0 * x for i in 1:2]; d = [3.0 * x for i in 1:2]; ac_list_part_other(b, d, b[1], 3.0 * x) end)),
        list_twice = (13.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_twice(b, b, b[1], 1.0) end)),
        list_two_names = (27.0, :(begin ac_list_two_names(x) end)),
        list_either = (3.0, :(begin ac_list_either([2.0 * x for i in 1:2], [3.0 * x for i in 1:2], -1.0) end)),
        list_field_new = (2.0, :(begin ac_list_field(x) end)),
        list_part_new = (2.0, :(begin b = [2.0 * x for i in 1:2]; ac_list_part_new(b, b, 3.0 * x) end)),
        # A list that a branch makes can be read after it.
        list_branch = (2.0, :(begin if x[1] > 0.0; b = ac_plain_scaled(x, 2.0); end; b[1][1] end)),
        list_branches = (3.0, :(begin if x[1] < 0.0; b = ac_plain_scaled(x, 2.0); else; b = ac_plain_scaled(x, 3.0); end; b[1][1] end)),
        list_count_branch = (2.0, :(begin m = 1; if x[1] > 0.0; b = ac_plain_starts(x, m); end; m = 2; c = 2.0 .* b; c[1][1] end)),
        # The entries of such a loop are the array's own.
        array_loop_entry = (10.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = 0.0; for v in ac_same(a); e += ac_two(v, v); end; e end)),
        array_loop_kept = (14.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = 0.0; for v in ac_same(a); h = ac_keeper(v); q = ac_put(v, 7.0); e += h(1.0)[1]; end; e end)),
        # What a function gives back is copied for the loop, if a call in the body writes into it.
        list_loop_called = (4.0, :(begin b = [2.0 * x for i in 1:2]; e = 0.0; for v in ac_same(b); e += v[1]; q = ac_put(b[2], 7.0); end; e end)),
        list_loop_put = (9.0, :(begin b = [2.0 * x for i in 1:2]; e = 0.0; for v in b; e += v[1]; q = ac_put(b[2], 7.0); end; e end)),
        array_loop_called = (4.0, :(begin a::vector[2, k]; a[1] = 2.0 * x; a[2] = 2.0 * x; e = 0.0; for v in ac_same(a); e += v[1]; q = ac_put(a[2], 7.0); end; e end)),
        list_count_scaled = (2.0, :(begin m = 1; b = ac_plain_starts(x, m); m = 2; c = 2.0 .* b; c[1][1] end)),
        list_count_tuple = (1.0, :(begin m = 1; b = ac_plain_starts(x, m); m = 2; t = (b, 1.0); t[1][1][1] end)),
        list_count = (1.0, :(begin m = 1; b = ac_plain_starts(x, m); m = 2; c = b; c[1][1] end)),
        list_count_below = (2.0, :(begin m = 2; b = ac_plain_starts(x, m); m = 0; c = b; b[1][2] = 7.0; c[1][2] end)),
        list_named_inline = (1.0, :(begin ac_named_list(x) end)),
        index_of_itself_updated = (6.0, :(begin b::int[2]; b[1] = 2; b[2] = 1; b[b[1]] += 5; 1.0 * b[2] end)),
        shared_row = (7.0, :(begin w = 1.0 * x; h = ac_keeper(w'); w[1] = 7.0; h(1.0)[1] end)),
        shared_chosen = (7.0, :(begin w = 1.0 * x; h = ac_keeper(x[1] > 0.0 ? w : 2.0 * x); w[1] = 7.0; h(1.0)[1] end)),
        shared_in_tuple = (14.0, :(begin w = 1.0 * x; h = ac_first_of((; a=w, b=2.0)); w[1] = 7.0; h(1.0) end)),
        shared_vector_in_tuple = (14.0, :(begin w = 1.0 * x; h = ac_first_of((; a=to_vector(w), b=2.0)); w[1] = 7.0; h(1.0) end)),
        shared_row_in_tuple = (14.0, :(begin w = 1.0 * x; s = 2.0; h = ac_first_of((; a=w', b=s)); w[1] = 7.0; s = 5.0; h(1.0) end)),
        # What decides, or the other array, changes, and the closure holds `w` all the same.
        shared_condition = (7.0, :(begin s = 2.0; w = 1.0 * x; h = ac_keeper(s > 0.0 ? w : 2.0 * x); s = -1.0; w[1] = 7.0; h(1.0)[1] end)),
        shared_other = (7.0, :(begin w = 1.0 * x; u = 2.0 * x; h = ac_keeper(x[1] > 0.0 ? w : u); u = 9.0 * x; w[1] = 7.0; h(1.0)[1] end)),
        # The other side has no value then.
        shared_only_side = (7.0, :(begin i = 0; w = 1.0 * x; h = ac_keeper(i < 1 ? w : x[i] * w); i = 1; w[1] = 7.0; h(1.0)[1] end)),
        shared_nested_side = (7.0, :(begin s = 2.0; w = 1.0 * x; u = 2.0 * x; h = ac_keeper(s > 0.0 ? (s > 1.0 ? w : u) : u); s = -1.0; w[1] = 7.0; h(1.0)[1] end)),
        # The two parts and the other closure still hold the same array.
        shared_side_and_part = (977.0, :(begin w = 1.0 * x; u = 2.0 * x; h = ac_two_of((; a=x[1] > 0.0 ? w : u, b=w)); g = ac_put_sum(w); w = 3.0 * x; e = g(7.0); h(1.0) + 100.0 * e end)),
        shared_in_block = (46.0, :(begin w = 1.0 * x; e = 0.0; h = ac_put_sum(w); begin e = h(5.0); w = 3.0 * x; end; h(7.0) + 10.0 * w[1] + e end)),
        shared_entry = (50.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; h = ac_keeper(to_vector(a[1])); a[2] = 5.0 * x; a[1][1] = 50.0; h(1.0)[1] end)),
        shared_entry_index = (50.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; i = 1; h = ac_keeper(to_vector(a[i])); i = 2; a[1][1] = 50.0; h(1.0)[1] end)),
        # Only the name goes to a new array.
        shared_not_new = (1.0, :(begin w = 1.0 * x; h = ac_keeper(to_vector(w)); w = 7.0 * x; h(1.0)[1] end)),
        # A closure that is written in place reads the variable itself, also through another one.
        read_later = (3.0, :(begin s = 2.0; h = v -> begin v * s end; s = 3.0; h(1.0) end)),
        read_later_inside = (9.0, :(begin s = 2.0; o = a -> begin (b -> begin a * b * s end) end; h = o(3.0); s = 3.0; h(1.0) end)),
        read_and_given = (23.0, :(begin s = 2.0; o = a -> begin (b -> begin 10.0 * a * b + s end) end; h = o(s); s = 3.0; h(1.0) end)),
        # A row that is given back as it is, beside a matrix.
        row_itself = (50.0, :(begin M = x * x'; r = x'; e = ac_pick((m, s) -> begin s end, M, r); 10.0 * r[1] end)),
        # The second argument is computed from the first, before the function writes.
        transposed = (4.0, :(begin N = x * x'; N[1, 2] = 6.0; ac_even(N, N') end)),
        converted = (1.0, :(begin w = x; ac_two(w, to_vector(w)) end)),
        chosen = (1.0, :(begin w = x; ac_two(w, x[1] > 0.0 ? w : x) end)),
        comprehension_part = (141.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; e = sum([ac_put(v, 5.0) for v in a[1:2]]); a[1][1] + 10.0 * e end)),
        # In a comprehension, `u` stands for `w[i]` and is read after the write, as `w[i]` is.
        comprehension_number = (301.0, :(begin w = x; e = sum([ac_last(w, 5.0 * i) * u for (i, u) in enumerate(w)]); x[1] + 10.0 * (e - 75.0) end)),
        comprehension_twice = (105.0, :(begin w = x; ac_duo(w, w) end)),
        comprehension_separate = (50.0, :(begin w = x; ac_duo(2.0 * w, w) end)),
        comprehension_index = (301.0, :(begin w = x; e = sum([ac_last(w, 5.0 * i) * w[i] for i in 1:2]); x[1] + 10.0 * (e - 75.0) end)),
        comprehension_before = (551.0, :(begin w = x; e = sum([u * ac_last(w, 5.0 * i) for (i, u) in enumerate(w)]); x[1] + 10.0 * e end)),
        comprehension_single = (127.0, :(begin w = x; sum([ac_last(w, 5.0 + u) * u for u in w]) + 0.0 * x[1] end)),
        comprehension_given = (301.0, :(begin w = x; e = sum([ac_last(w, 5.0 * i) * u for (i, u) in enumerate(ac_same(w))]); x[1] + 10.0 * (e - 75.0) end)),
        comprehension_value = (251.0, :(begin w = x; e = sum([ac_last(w, 5.0 * i) * u for (i, u) in enumerate(ac_vec(w))]); x[1] + 10.0 * e end)),
        comprehension_closure = (301.0, :(begin w = x; p = z -> begin w[2] = z; z end; e = sum([p(5.0 * i) * u for (i, u) in enumerate(w)]); x[1] + 10.0 * (e - 75.0) end)),
        passed = (751.0, :(ac_apply(ac_put, x))), passed_reads = (811.0, :(ac_apply(ac_reads, x))),
        given = (751.0, :(begin w = x; e = ac_give(ac_put, w); x[1] + 10.0 * w[1] + 100.0 * e end)),
        given_closure = (551.0, :(begin w = x; e = ac_give((v, z) -> begin v[1] = z; z end, w); x[1] + 10.0 * w[1] + 100.0 * e end)),
        literal_closure = (55.0, :(begin w = [x[1], x[2]]; p = (v, z) -> begin v[1] = z; z end; e = p(w, 5.0); w[1] + 10.0 * e end)),
    )
    for (name, (_, call)) in pairs(CASES)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:ac_call_, name))(x::vector[k])::real = begin $call end))
    end
end

@testitem "@juliacompat: a function that writes into a copy leaves the caller's array alone" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[ArgumentCopies, DeffunDraws] begin
    A = ArgumentCopies
    calls = [:($(Symbol(:ac_call_, name))(x)) for name in keys(A.CASES)]
    @testset "$name" for (name, (want, _), stan) in zip(keys(A.CASES), A.CASES, DeffunDraws.ordered(A, A.X, calls))
        f, x = getproperty(A, Symbol(:ac_call_, name)), copy(A.X)
        @test f(x) ≈ want
        @test x == A.X
        @test f(A.SVector(A.X...)) ≈ want
        v = A.MVector(A.X...)
        @test f(v) ≈ want
        @test v == A.X
        @test stan ≈ want
    end
end

@testitem "slic: a model distinguishes a vector given to an inline call from a copy" tags=[:slic, :bridgestan, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    Core.eval(A, :(@deffun begin
        @inline ac_start!(w, d) = begin w[1] = d; w[2] = 2.0 * d; w end
        @inline ac_change!(w, z) = begin w[1] = z; w end
        @inline ac_group(b, w, z) = begin w[1] = z; sum(b[1]) * z end
        @inline ac_scaled_read(w, b, z) = begin c = w[1] .* b; w[1] = w[1] + z; sum(c[1]) end
        @inline ac_second_list(v, s) = begin b = [s * v for i in 1:2]; c = b; c[1][1] = 7.0; c[1][1] + b[1][1] end
        # The write is the last statement of these.
        @inline ac_fill!(w, d) = begin for i in 1:2; w[i] = i * d; end; end
        @inline ac_fill_slice!(w, d) = begin w[1:2] = [d, 2.0 * d]; end
        @inline ac_set!(w, z) = begin w[1] = z; end
        @inline ac_set_rounds!(w, z) = begin for i in 1:2; w[i] = z; end; end
        @inline ac_set_rest!(w) = begin for i in 1:2; w[i + 1] = 0.5 * w[i]; end; end
    end))
    Core.eval(A, :(ac_sub_reads = @slic begin ac_set!(w, z); r = v[1] * z; return r end))
    Core.eval(A, :(ac_sub_scaled = @slic begin e = ac_scaled_read(q, RaggedVector(v, ends), d); return e end))
    model(body...; data=(; d=0.25, y=0.2)) = Core.eval(A, :(@slic $data begin
        m ~ std_normal()
        w::vector[2]
        ac_start!(w, d)
        $(body...)
    end))
    code(body...) = A.stan_code(model(body...))
    for (source, read) in ((:w, :(b[1])), (:((; c=w, s=d)), :(b.c[1])), (:(AcBox(w, d)), :(b.c[1])))
        @test_throws "holds a copy of `w`" code(:(b = $source), :(ac_change!(w, m)), :(y ~ normal($read * m, 1.0)))
    end
    # Reading an unrelated field or reading before the write needs no change.
    @test !isempty(code(:(b = AcBox(w, d)), :(ac_change!(w, m)), :(y ~ normal(b.s * m, 1.0))))
    @test !isempty(code(:(b = w), :(r = b[1] * m), :(ac_change!(w, m)), :(y ~ normal(r, 1.0))))
    # Stan code makes all changes of `w` before the model block.
    start(fill!, body...) = Core.eval(A, :(@slic (; d=0.25, o=0.1, y=0.2) begin
        m ~ std_normal()
        w::vector[2]
        $fill!(w, d)
        $(body...)
    end))
    fills, sets = (:ac_start!, :ac_fill!, :ac_fill_slice!), (:ac_change!, :ac_set!, :ac_set_rounds!)
    for fill! in fills, set! in sets
        @test_throws "`w` changes after `o ~ …` has read it" A.stan_code(
            start(fill!, :(o ~ normal(sum(w) * m, 1.0)), :($set!(w, m)), :(y ~ normal(w[1] * m, 1.0))))
    end
    # A loop that writes other entries is no change of what was read.
    rest(j) = Core.eval(A, :(@slic (; o=0.1, y=0.2) begin
        m ~ std_normal()
        w::vector[3]
        ac_set!(w, m)
        o ~ normal(w[$j], 1.0)
        ac_set_rest!(w)
        y ~ normal(w[3], 1.0)
    end))
    @test A.StanBlocks.stan.stanc_check(String(A.stan_code(rest(1)))).ok
    @test_throws "`w` changes after `o ~ …` has read it" A.stan_code(rest(2))
    m, d = 1.5, 0.25
    ragged = (; d, y=0.2, ends=[1, 2])
    lists = (; d, y=0.2, v=[1.0, 2.0, 3.0], ends=[2, 3])
    # Nothing reads `w` after the last change.
    unread = (
        [:(s = sum(w) * m)] => (:(y ~ normal(s, 1.0)), 3d),
        [:(h = ac_keeper(1.0 * w))] => (:(y ~ normal(h(1.0)[2] * m, 1.0)), 2d),
        [:(r ~ ac_sub_reads(; v=1.0 * w, w=w, z=m))] => (:(y ~ normal(r, 1.0)), d))
    for (i, (before, (last, slope))) in enumerate(unread), fill! in fills, set! in sets
        spec = start(fill!, before..., :($set!(w, m)), last)
        @test A.StanBlocks.stan.stanc_check(String(A.stan_code(spec))).ok
        (fill!, set!) === (:ac_fill!, :ac_set!) || i == 1 && (fill!, set!) === (:ac_fill_slice!, :ac_set_rounds!) || continue
        p = A.stan_instantiate(spec)
        lp, grad = A.BridgeStan.log_density_gradient(p.model, [m]; propto=true)
        @test lp ≈ -0.5 * (m^2 + (0.2 - m * slope)^2)
        @test only(grad) ≈ -m + (0.2 - m * slope) * slope
    end
    for (spec, mean, slope) in (
            (model(:(b = 1.0 * w), :(ac_change!(w, m)), :(y ~ normal(b[1] * m, 1.0))), d * m, d),
            (model(:(ac_change!(w, m)), :(b = w), :(y ~ normal(b[1] * m, 1.0))), m * m, 2m),
            (model(:(y ~ normal(ac_box(AcBox(w, w[1]), w, m), 1.0))), m * d, d),
            (model(:(y ~ normal(ac_group(RaggedVector(w, ends), w, m), 1.0)); data=ragged), m * m, 2m),
            # A scaled list keeps its values, and a second name for a list is a copy.
            (model(:(e = ac_scaled_read(w, RaggedVector(v, ends), d)), :(y ~ normal(m * e, 1.0)); data=lists), 3d * m, 3d),
            (model(:(c = w[1] .* RaggedVector(v, ends)), :(ac_change!(w, m)), :(y ~ normal(m * sum(c[1]), 1.0)); data=lists), 3d * m, 3d),
            (model(:(r ~ ac_sub_scaled(; q=w, v, ends, d)), :(y ~ normal(m * r, 1.0)); data=lists), 3d * m, 3d),
            (model(:(y ~ normal(ac_second_list(v, m), 1.0)); data=lists), 7.0 + m, 1.0),
            (model(:(y ~ normal(m * ac_second_list(v, 2.0), 1.0)); data=lists), 9m, 9.0),
            (model(:(y ~ normal(ac_group(RaggedVector(2.0 * w, ends), w, m), 1.0)); data=ragged), 2d * m, 2d))
        p = A.stan_instantiate(spec)
        lp, grad = A.BridgeStan.log_density_gradient(p.model, [m]; propto=true)
        @test lp ≈ -0.5 * (m^2 + (0.2 - mean)^2)
        @test only(grad) ≈ -m + (0.2 - mean) * slope
    end
end

@testitem "slic: a closure's value gets a copy in Stan code only where it changes afterwards" tags=[:slic, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    code(name, body) = begin
        Core.eval(A, :(@deffun $name(x::vector[k])::real = begin $body end))
        A.stan_code(Core.eval(A, :(@slic (; y=1.0) begin x::vector[2] ~ normal(0.0, 1.0); y ~ normal($name(x), 1.0) end)))
    end
    copies(name, body) = occursin("source__il", code(name, body))
    @test_throws "Pass the individual vector" code(:ac_write_and_replace,
        :(begin a::vector[2, 2, k]; for i in 1:2, j in 1:2; a[i, j] = x; end; ac_mixed(a[1], x) end))
    @test copies(:ac_copy_later, :(begin s = 2.0; h = ac_times(s); s = 3.0; h(x[1]) end))
    # Nothing calls `h` after the change, or nothing changes.
    @test !copies(:ac_copy_called, :(begin s = 2.0; h = ac_times(s); e = h(x[1]); s = 3.0; e + s end))
    @test !copies(:ac_copy_itself, :(begin s = 2.0; h = ac_times(s); s = h(s); s end))
    @test !copies(:ac_copy_round, :(begin e = 0.0; for i in 1:k; h = ac_times(x[i]); e = e + h(2.0); end; e end))
    # A write into an array reaches the closure, as in Julia.
    @test !copies(:ac_copy_shared, :(begin w = 1.0 * x; h = ac_keeper(w); w[1] = 7.0; h(1.0)[1] end))
    # Stan code has one `w`, and Julia the old and the new one.
    @test_throws "can both write into the array and put a new one in its place" code(:ac_copy_both,
        :(begin w = 1.0 * x; h = ac_keeper(w); e = 0.0; for i in 1:2; w[1] = 5.0 * i; e = e + h(1.0)[1]; w = 2.0 * x; end; e end))
    @test_throws "can both write into the array and put a new one in its place" code(:ac_copy_both_vector,
        :(begin w = 1.0 * x; h = ac_keeper(to_vector(w)); for i in 1:2; w[1] = 5.0 * i; w = 2.0 * x; end; h(1.0)[1] end))
    # The memory of a comprehension has no name that the user knows.
    @test_throws "A vector of a comprehension is read before a call or in a loop that can both write into the array" code(:ac_copy_both_list,
        :(begin b = [2.0 * x for i in 1:2]; ac_list_put_and_new(b, b[1], b, x) end))
    # The write is in a function, and only the new array is seen by its name.
    @test_throws "`w` can get a new array and is written into afterwards" code(:ac_copy_both_called,
        :(begin w = 1.0 * x; h = ac_keeper(w); e = 0.0; for i in 1:2; e += ac_put(w, 5.0) + h(1.0)[1]; w = 2.0 * x; end; e end))
    # A variable of the branch or the loop would hold the value.
    for (name, body) in (:ac_copy_branch => :(begin s = 2.0; if x[1] > 0.0; h = ac_times(s); s = 3.0; end; h(1.0) + s end),
            :ac_copy_inner => :(begin s = 2.0; e = 0.0; for i in 1:3; if i > 0; begin h = ac_times(s); s = s + 1.0; end; end; e = e + h(1.0); end; e + s end))
        @test_throws "`h` is called after the branch or the loop that makes it" code(name, body)
    end
    # The branch may have put a new array there, and then the write doesn't reach the closure.
    @test_throws "`w` can get a new array and is written into afterwards" code(:ac_copy_either,
        :(begin w = 1.0 * x; h = ac_keeper(w); if x[1] > 5.0; w = 3.0 * x; end; w[1] = 7.0; h(1.0)[1] end))
    @test_throws "`w` can get a new array and is written into afterwards" code(:ac_copy_either_inside,
        :(begin w = 1.0 * x; h = ac_keeper(w); if x[1] > 5.0; w = 3.0 * x; end; w[1] = 7.0; ac_both(v -> begin h(v)[1] end, v -> begin v end) end))
    # The argument of the call changes the array.
    @test_throws "can both write into the array and put a new one in its place" code(:ac_copy_both_argument,
        :(begin w = 1.0 * x; h = ac_sum_times(w); p = z -> begin w[1] = z; w = 2.0 * x; z end; h(p(5.0)) + w[1] end))
    @test_throws "can both write into the array and put a new one in its place" code(:ac_copy_both_sides,
        :(begin w = 1.0 * x; h = ac_sum_times(x[1] > 0.0 ? w : w); p = z -> begin w[1] = z; w = 2.0 * x; z end; h(p(5.0)) + w[1] end))
    # An ODE solver gives new vectors, and `ode_rk45` has no Julia method to compare with.
    Core.eval(A, :(@deffun ac_plain_decay(t::real, y::vector[n], k::real)::vector[n] = begin -k * y end))
    @test copies(:ac_copy_solution, :(begin w = 1.0 * x; ts = rep_array(1.0, 1)
        h = ac_keeper(ode_rk45(ac_plain_decay, w, 0.0, ts, 0.5)[1]); w[1] = 7.0; h(1.0)[1] end))
    @test !copies(:ac_copy_other, :(begin w = 1.0 * x; h = ac_times(w[1]); w[2] = 9.0; h(1.0) + w[2] end))
    # The same, but nothing calls the closure.
    @test !copies(:ac_copy_neither, :(begin w = 1.0 * x; h = ac_keeper(w); if x[1] > 5.0; w = 3.0 * x; end; w[1] = 7.0; w[2] end))
    @test !copies(:ac_copy_neither_loop, :(begin w = 1.0 * x; h = ac_keeper(w); o = v -> begin h(v) end; for i in 1:2; w[1] = 5.0 * i; w = 2.0 * x; end; w[1] end))
    # Nothing calls the closures after it here, although `t` and `e` were computed with them.
    @test !copies(:ac_copy_ended, :(begin s = 2.0; t = 1.0; e = 0.0; if x[1] > 0.0; h = ac_times(s); g = v -> begin h(v) + 1.0 end; t = h(2.0); e = g(t); s = 3.0; end; e + t + s end))
    @test_throws "changes an argument that stands for `w`" code(:ac_copy_maybe,
        :(begin w = 1.0 * x; h = ac_writer(w); if x[1] > 5.0; w = 3.0 * x; end; e = h(x); w[1] + e end))
    # Julia passes on the array itself, and Stan code can't tell whether these functions do.
    for (i, call) in enumerate((:(ac_plain_chosen(w, 1.0)), :(ac_plain_branch(w, 1.0)), :(ac_plain_local(w)), :(ac_plain_rounds(w, 2)),
            :(ac_plain_first((w, 1.0))),
            :(ac_plain_pair(w)[1]), :(ac_plain_field(w)), :(ac_plain_typed(w)), :(ac_plain_passed(w, 3)), :(x[1] > 0.0 ? ac_plain_local(w) : 2.0 * x),
            :(ac_local_pair(w)), :(ac_local_called(w)), :(ac_plain_apply(u -> begin w end, x)), :(ac_plain_through(w)), :(ac_local_through(w)),
            :(rep_array(w, 2)[1]), :(ac_plain_repeated(w)[1]), :(ac_plain_steps(w, x, 0)), :(ac_plain_third(x, x, w)),
            :(ac_local(w)), :(ac_same(ac_local(w))), :(ac_local_maybe(w, 1.0)), :((ac_local(w), 1.0)[1])))
        given = :(begin w = 1.0 * x; h = ac_keeper($call); w[1] = 7.0; h(1.0)[1] end)
        @test_throws "The function can give back `w` itself" code(Symbol(:ac_copy_unsure_, i), given)
        # Nothing calls the closure after the write.
        @test !isempty(code(Symbol(:ac_copy_unread_, i), :(begin w = 1.0 * x; h = ac_keeper($call); e = h(1.0)[1]; w[1] = 7.0; e + w[2] end)))
    end
    for (i, made) in enumerate((:(ac_local_keeper(w)), :(ac_local_nested(w)), :(ac_local_beside(w)[1]), :(ac_keeper(ac_plain_stored(w)[1]))))
        @test_throws "The function can give back `w` itself" code(Symbol(:ac_copy_local_keeper_, i),
            :(begin w = 1.0 * x; h = $made; w[1] = 7.0; h(1.0)[1] end))
    end
    # What is held because `u` changes can still be `w`.
    @test_throws "The function can give back `w` itself" code(:ac_copy_unsure_beside,
        :(begin w = 1.0 * x; u = 1.0 * x; h = ac_keeper(ac_plain_chosen(w, u[1])); u[1] = 3.0; w[1] = 7.0; h(1.0)[1] end))
    # What was held because `w` may get a new array can still be the old one.
    @test_throws "The function can give back `w` itself" code(:ac_copy_unsure_side, :(begin w = 1.0 * x
        h = ac_keeper(x[1] > 0.0 ? ac_plain_local(w) : 2.0 * x); if x[1] > 5.0; w = 3.0 * x; end; w[1] = 7.0; h(1.0)[1] end))
    @test_throws "The function can give back `v` itself" code(:ac_copy_unsure_name,
        :(begin v = 1.0 * x; h = ac_keeper(ac_plain_apply(u -> begin v end, x)); v[1] = 7.0; h(1.0)[1] end))
    @test_throws "The function can give back `w` itself" code(:ac_copy_unsure_inside,
        :(begin w = 1.0 * x; g = y -> begin w end; h = ac_keeper(ac_plain_apply(z -> begin g(z) end, x)); w[1] = 7.0; h(1.0)[1] end))
    @test_throws "The function can give back `w` itself" code(:ac_copy_unsure_two,
        :(begin w = 1.0 * x; h = ac_keeper(ac_local_two(w, w)); w[2] = 7.0; h(1.0)[2] end))
    for (i, made) in enumerate((:(ac_keeper(ac_local_picked(a[1], a))), :(ac_keeper(a[1:2][1])), :(ac_keeper(ac_plain_first(a))), :(ac_keeper(ac_local_first(a))), :(ac_keeper(ac_local_then_first(a))), :(ac_local_first_keeper(a))))
        @test_throws "The function can give back `a` itself" code(Symbol(:ac_copy_unsure_entry_, i),
            :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = $made; a[1][1] = 7.0; h(1.0)[1] end))
    end
    # A comprehension has the vectors themselves.
    for (i, given) in enumerate((:([w for i in 1:2]), :(ac_entries(w)), :(ac_entries_local(w)), :([i > 1 ? w : 2.0 * w for i in 1:2]), :([ac_same(w) for i in 1:2]),
            :([ac_local(w) for i in 1:2]), :([ac_plain(w) for i in 1:2]), :((ac_entries(w), 1.0)[1]), :([v for v in ac_entries(w)])))
        @test_throws "The comprehension has `w` itself" code(Symbol(:ac_copy_comprehension_, i),
            :(begin w = 1.0 * x; h = ac_keeper($given); w[1] = 7.0; h(1.0)[2][1] end))
    end
    @test_throws "The comprehension has `w` itself" code(:ac_copy_comprehension_one, :(begin w = 1.0 * x; h = ac_keeper(ac_entries(w)[1]); w[1] = 7.0; h(1.0)[1] end))
    @test_throws "The comprehension has `w` itself" code(:ac_copy_comprehension_keeper, :(begin w = 1.0 * x; h = ac_entries_keeper(w); w[1] = 7.0; h(1.0)[1][1] end))
    @test_throws "The function can give back `w` itself" code(:ac_copy_comprehension_plain, :(begin w = 1.0 * x; h = ac_keeper(ac_plain_entries(w)); w[1] = 7.0; h(1.0)[1][1] end))
    for (i, given) in enumerate((:([a[i] for i in 1:2]), :([v for v in a])))
        @test_throws "The comprehension has `a` itself" code(Symbol(:ac_copy_comprehension_entry_, i),
            :(begin a::vector[2, k]; a[1] = x; a[2] = x; h = ac_keeper($given); a[1] = 3.0 * x; a[2][1] = 7.0; h(1.0)[2][1] end))
    end
    # A new list has the vectors of the old one, and so does the vector that a function gives back.
    for (i, given) in enumerate((:([v for v in b]), :(ac_pick(b))))
        @test_throws "vectors of a comprehension, and one of them is written into" code(Symbol(:ac_copy_comprehension_own_, i),
            :(begin b = [2.0 * x for i in 1:2]; h = ac_keeper($given); b[1][1] = 7.0; sum(h(1.0)[1]) end))
    end
    # The vectors of a comprehension can belong to the function around the body that made it.
    Core.eval(A, :(@deffun @inline ac_beside_twice(v) = begin w = 1.0 * v; ac_beside_list(w, w) end))
    @test_throws "The comprehension has `w` itself" code(:ac_copy_beside_twice, :(begin ac_beside_twice(x) end))
    # `b[1:2]` has the same vectors too, and Stan code copies their numbers.
    for (i, list) in enumerate((:([2.0 * x for i in 1:2]), :(ac_plain_scaled(x, 2.0))))
        @test_throws "and one of them is written into before it reads them" code(Symbol(:ac_copy_list_part_, i),
            :(begin b = $list; h = ac_keeper(b[1:2]); b[1][1] = 7.0; h(1.0)[1][1] end))
    end
    @test_throws "writes into the result of a function, which can be `w` itself" code(:ac_copy_result_written,
        :(begin w = 1.0 * x; e = ac_put(ac_local(w), 7.0); w[1] + e end))
end

@testitem "slic: a closure keeps the value it was given where a model calls the function" tags=[:slic, :bridgestan, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    # In a model, `t` can be data first and a parameter afterwards, or the other way around.
    bodies = (
        plain = :(begin t = z; h = ac_times(t); t = u; h(1.0) + 10.0 * t end),
        unused = :(begin t = z; h = ac_times(t); t = u; h(1.0) + 0.0 * u end),
        loop = :(begin t = z; h = ac_times(t); for i in 1:2; b = t * 0.5; t = b + u; end; h(1.0) + 10.0 * t end),
        branch = :(begin t = z; h = ac_times(t); if u > -100.0; b = t + u; t = b * h(1.0); end; h(1.0) + 10.0 * t end),
        block = :(begin t = z; h = ac_times(t); begin n = 2; t = u; end; h(1.0) * n + t end),
        changed_inside = :(begin t = z; h = ac_times(t); g = v -> begin t = v * u; h(1.0) + 10.0 * t end; g(2.0) end),
        # The sides have different sizes, and a parameter can choose one.
        sides = :(begin w::vector[2]; w[1] = z; w[2] = u; h = ac_sum_times(u > 0.0 ? w[1:1] : 2.0 * w); w = 3.0 * w; h(1.0) + w[1] end),
        sides_twice = :(begin w::vector[2]; w[1] = z; w[2] = u; h = ac_sums(u > 0.0 ? w[1:1] : 2.0 * w, z > 0.0 ? w[1:1] : 2.0 * w); w = 3.0 * w; h(1.0) + w[1] end),
        # The array that the closure holds gets a new value after the name has a new array.
        writes = :(begin w::vector[2]; w[1] = z; w[2] = u; h = ac_put_sum(w); e = h(5.0); w = 2.0 * w; e + h(7.0) + w[2] end),
        # `i` changes after `v` got its size from it.
        length_in_loop = :(begin w::vector[2]; w[1] = z; w[2] = u; i = 1; e = 0.0; for n in 1:2; v = w[1:i]; i = 2; h = ac_sum_times(w[1:length(v)]); w = 2.0 * w; e = e + h(1.0); end; e end),
        # `h` can't be called after the loop, and a later statement changes what a part of it was given.
        made_in_loop = :(begin w::vector[2]; w[1] = z; w[2] = u; b = 2.0 * w; e = 0.0; if u > 5.0; e = 1.0; else; n = 0; while n < 2; n = n + 1; h = ac_sum_times(w[1] > 0.1 ? b[1:1] : 2.0 * w); e = e + h(1.0); w = 0.5 * w; end; end; b = 3.0 * b; e + b[1] + w[1] end),
    )
    draw = [0.3, -0.4]
    @testset "$name, $order" for (name, body) in pairs(bodies), order in ((:(x[1]), :d), (:d, :(x[2])))
        f = Symbol(:ac_model_, name)
        Core.eval(A, :(@deffun @juliacompat @inline $f(z, u) = $body))
        model = Core.eval(A, :(@slic (; d=1.5, y=0.2) begin x::vector[2] ~ normal(0.0, 1.0); y ~ normal($f($(order...)), 1.0) end))
        p = A.stan_instantiate(model)
        value(a) = a === :d ? 1.5 : draw[a.args[2]]
        want = -0.5 * sum(abs2, draw) - 0.5 * abs2(0.2 - Base.invokelatest(getproperty(A, f), map(value, order)...))
        @test A.BridgeStan.log_density(p.model, draw; propto=true) ≈ want
    end
    # Stan takes only data in the size of what the closure holds.
    Core.eval(A, :(@deffun @inline ac_model_size(z, u) = begin j = 1; w = [1.0, 2.0, 3.0] * z; h = ac_sum_times(w[j:3]); if u > 0.0; j = 2; end; h(1.0) + j end))
    @test_throws "`j` is in the size of `source`" A.stan_code(Core.eval(A, :(@slic (; d=1.5, y=0.2) begin x ~ normal(0.0, 1.0); y ~ normal(ac_model_size(d, x), 1.0) end)))
end

@testitem "slic: closures that are made by functions don't slow down the translation" tags=[:slic, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    Core.eval(A, :(@deffun @inline ac_level_0(z) = begin z + 1.0 end))
    for d in 1:10
        inner = Symbol(:ac_level_, d - 1)
        Core.eval(A, :(@deffun @inline $(Symbol(:ac_level_, d))(z) = begin t = z; h = ac_times(t); t = $inner(t); h(1.0) + t end))
    end
    work(statements) = begin
        code() = A.stan_code(
            Core.eval(A, :(@slic (; y=1.0) begin x ~ normal(0.0, 1.0); $(statements...); y ~ normal(x, 1.0) end)))
        code()
        @allocated code()
    end
    # Each level once more for each level around it would be 32 times the work.
    @test work([:(a = ac_level_10(x))]) < 6 * work([:(a = ac_level_5(x))])
    # A loop that calls the closure and changes its value, around another such loop.
    Core.eval(A, :(@deffun @inline ac_rounds_0(z) = begin 1.0 * z end))
    for d in 1:8
        inner = Symbol(:ac_rounds_, d - 1)
        Core.eval(A, :(@deffun @inline $(Symbol(:ac_rounds_, d))(z) = begin t = 1.0 * z; h = ac_times(t); for i in 1:2; t = $inner(t) + h(1.0); end; t + h(2.0) end))
    end
    for d in (4, 8)
        Core.eval(A, :(@deffun $(Symbol(:ac_rounds_of_, d))(z::real)::real = begin $(Symbol(:ac_rounds_, d))(z) end))
    end
    @test work([:(a = ac_rounds_of_8(x))]) < 6 * work([:(a = ac_rounds_of_4(x))])
    calls(n) = [:($(Symbol(:a, i)) = ac_times_via(x)($(1.0 * i))) for i in 1:n]
    @test work(calls(80)) < 8 * work(calls(20))
    # Many closures in one loop, each called through another closure.
    for n in (15, 60)
        body = [s for i in 1:n for s in (:($(Symbol(:h, i)) = ac_times(t)), :(e = e + ac_both(v -> begin $(Symbol(:h, i))(v) end, v -> begin v end)), :(t = t + 1.0))]
        Core.eval(A, :(@deffun $(Symbol(:ac_many_, n))(z::real)::real = begin t = z; e = 0.0; for i in 1:2; $(body...); end; e end))
    end
    @test work([:(a = ac_many_60(x))]) < 8 * work([:(a = ac_many_15(x))])
end

@testitem "@juliacompat: a loop over an argument's entries leaves them alone" tags=[:slic, :juliacompat, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    Core.eval(A, :(@deffun @juliacompat ac_over(a) = begin s = 0.0; for v in a; s += ac_put(v, 5.0); end; s end))
    Core.eval(A, :(@deffun @juliacompat ac_over_two(a) = begin s = 0.0; for (i, v) in enumerate(a); s += i * ac_put(v, 5.0); end; s end))
    entries = [[1.0, 2.0], [3.0, 4.0]]
    @test Base.invokelatest(A.ac_over, entries) == 16.0
    @test Base.invokelatest(A.ac_over_two, entries) == 25.0
    @test entries == [[1.0, 2.0], [3.0, 4.0]]
end

@testitem "@juliacompat: a computed index separates loop entries only while it stays fixed" tags=[:slic, :juliacompat, :regression] begin
    using StanBlocks
    using StanBlocks.StaticArrays: SVector
    @deffun @juliacompat begin
        ac_moving_index(x::vector[k])::real = begin
            a::vector[2, k]; a[1] = x; a[2] = 2.0 * x
            idx::int[2]; idx[1] = 1; idx[2] = 2
            s = 0.0
            for m in a[idx[1]]
                idx[1] = 2
                a[idx[1] - (2 - 1)] = 3.0 * x
                s += m
            end
            s
        end
        ac_fixed_index(x::vector[k])::real = begin
            a::vector[2, k]; a[1] = x; a[2] = 2.0 * x
            idx::int[2]; idx[1] = 2; idx[2] = 1
            s = 0.0
            for m in a[idx[1]]
                a[idx[1] - 1] = 3.0 * x
                a[idx[1], 2] = 9.0
                s += m
            end
            s
        end
    end
    for x in ([1.0, 2.0, 4.0], SVector(1.0, 2.0, 4.0))
        # Replacing the whole vector leaves the loop on the original one.
        @test ac_moving_index(x) == 7.0
        # Replacing another vector leaves the write into the loop's vector visible.
        @test ac_fixed_index(x) == 19.0
    end
end

@testitem "@juliacompat: only a function that writes gets a copy" tags=[:slic, :juliacompat, :regression] setup=[ArgumentCopies] begin
    using StanBlocks.StaticArrays
    A = ArgumentCopies
    Core.eval(A, :(@deffun @juliacompat begin
        ac_total(f, a) = begin s = 0.0; for i in eachindex(a); w = a[i]; s += f(w, 0.0); end; s end
        # The function is in a variable, or another one made it.
        ac_total_held(f, a) = begin g = f; s = 0.0; for i in eachindex(a); w = a[i]; s += g(w, 0.0); end; s end
        ac_scaled(t) = begin v -> begin t * sum(v) end end
        ac_total_made(t, a) = begin g = ac_scaled(t); s = 0.0; for i in eachindex(a); w = a[i]; s += g(w); end; s end
        # Closures that give something back or write, and call one another.
        ac_total_entry(a, j) = begin f = v -> begin v[j] end; g = v -> begin f(v) end; s = 0.0; for i in eachindex(a); s += g(a[i]); end; s end
        ac_total_writes(x, t) = begin w = 1.0 * x; f = v -> begin v[1] = t; t end; g = v -> begin f(v) end; s = 0.0; for i in 1:1000; s += g(w); end; s end
        ac_total_earlier(t, a) = begin g = ac_reader(t); s = 0.0; for i in eachindex(a); w = a[i]; s += g(w); end; s end
        ac_steps(f, u0::vector[n])::vector[n] = begin g = f; u = u0; for i in 1:2; u = u + g(u); end; u end
        ac_fresh(x::vector[n])::real = begin x = 2.0 * x; x[1] = 0.0; sum(x) end
        @inline ac_type(v) = begin v end
        ac_kept(x::vector[k])::vector[k] = begin w = x; ac_type(w) end
        ac_written(x::vector[k])::vector[k] = begin w = x; e = ac_put(w, 5.0); w end
    end))
    entries = [rand(200) for _ in 1:50]
    total(f) = (Base.invokelatest(A.ac_total, f, entries); @allocated Base.invokelatest(A.ac_total, f, entries))
    @test total(A.ac_reads) < 1000
    @test total(A.ac_put) > 50 * 200 * 8
    allocated(f, args...) = (Base.invokelatest(f, args...); @allocated Base.invokelatest(f, args...))
    @test allocated(A.ac_total_held, A.ac_reads, entries) < 1000
    @test allocated(A.ac_total_held, A.ac_put, entries) > 50 * 200 * 8
    @test allocated(A.ac_total_made, 0.5, entries) < 1000
    @test allocated(A.ac_total_earlier, 0.5, entries) < 1000
    @test allocated(A.ac_total_entry, entries, 2) < 1000
    @test allocated(A.ac_total_writes, rand(3), 0.5) < 1000
    # `2.0 * x` is new, so nothing else can hold it.
    @test allocated(A.ac_fresh, rand(10_000)) < 1.5 * 10_000 * 8
    # A copy would be an `MVector`, which this function doesn't take.
    @test Base.invokelatest(A.ac_steps, (u::SVector{2,Float64}) -> -0.5 * u, SVector(1.0, 2.0)) === SVector(0.25, 0.5)
    # The kind of vector and of number stays.
    for x in (SVector(1.0, 2.0), MVector(1.0, 2.0), BigFloat[1.0, 2.0], SVector(big"1.0", big"2.0"), Float32[1.0, 2.0])
        @test Base.invokelatest(A.ac_kept, x) == [1.0, 2.0]
        @test eltype(Base.invokelatest(A.ac_written, x)) == eltype(x)
        @test Base.invokelatest(A.ac_written, x) == [5.0, 2.0]
        @test x == [1.0, 2.0]
    end
end

@testitem "@juliacompat: a write that the Julia method can't make is refused, or warned about" tags=[:slic, :juliacompat, :regression] setup=[ArgumentCopies] begin
    A = ArgumentCopies
    Core.eval(A, :(@deffun @juliacompat begin
        ac_row_lost(M::matrix[m, n])::real = begin N = M; e = ac_put(ac_row(N, 2), 5.0); N[2, 1] end
        ac_row_kept(M::matrix[m, n])::real = begin N = M; e = ac_put(ac_same(N[2]), 5.0); N[2, 1] end
        ac_row_read(M::matrix[m, n])::real = begin sum(ac_row(M, 2)) end
        ac_ordinary(m::matrix[a, b], z::real)::real = begin z end
    end))
    M = [1.0 2.0; 3.0 4.0]
    @test_throws "`ac_row` gives back a row of a matrix here" Base.invokelatest(A.ac_row_lost, M)
    @test Base.invokelatest(A.ac_row_kept, M) == 5.0
    @test Base.invokelatest(A.ac_row_read, M) == 7.0
    @test M == [1.0 2.0; 3.0 4.0]
    # Its callers from before know only that it writes nothing.
    @test_logs (:warn, r"`ac_ordinary` gets a method here that writes into its argument") Core.eval(A, :(@deffun @juliacompat @inline ac_ordinary(v::vector[n], z) = begin v[1] = z; z end))
    @test_logs Core.eval(A, :(@deffun @juliacompat @inline ac_ordinary(v::vector[n], z, u) = begin v[1] = z; u end))
end

@testitem "slic: a solver's closure, a keyword and a changed index keep the values of the function" tags=[:slic, :juliacompat, :bridgestan, :regression] setup=[DeffunDraws] begin
    using StanBlocks
    @deffun @juliacompat begin
        # `y` has the vectors of the first group, also after `k` changed.
        @inline ac_group_first(x) = begin k = 1; y = x[k]; k = 2; y[1][1] end
        @inline ac_group_both(x) = begin k = 1; y = x[k]; k = 2; sum(y[1]) + 10.0 * y[2][1] end
        # Statements that read a parameter are in another block than those that read only data.
        @inline ac_group_loop(x, m) = begin s = 0.0; for i in 1:2; y = x[i]; s = s + m * sum(y[1]); end; s end
        @inline ac_group_while(x, m) = begin s = 0.0; k = 1; while k < 2; y = x[k]; k = k + 1; s = s + m * sum(y[1]); end; s end
        @inline ac_group_chosen(x, m) = begin k = 1; if m > 0.0; k = 2; end; y = x[k]; k = 1; m * y[1][1] end
        @inline ac_group_scaled(x) = begin k = 1; z = 2.0 .* x[k]; k = 2; sum(z[1]) + 10.0 * z[2][1] end
        ac_group_scaled_called(x) = begin k = 1; z = 2.0 .* x[k]; k = 2; sum(z[1]) + 10.0 * z[2][1] end
        # An index that gets one value needs no variable of its own, which other blocks or branches can't read.
        @inline ac_group_scaled_loop(x, m) = begin s = 0.0; for i in 1:2; z = 2.0 .* x[i]; s = s + m * sum(z[1]); end; s end
        @inline ac_group_filled(x, m) = begin out::vector[2]; k = 2; for i in 1:2; y = x[k]; z = 2.0 .* x[i]; out[i] = m * (y[i][1] + z[1][1]); end; sum(out) end
        ac_group_guarded(x, g::int) = begin k = 1 * g; if k > 2; reject("no such group"); else; y = x[k]; end; sum(y[1]) end
        @inline ac_group_closure(x) = begin k = 1; h = z -> begin k = 2; z end; y = x[k]; e = h(1.0); sum(y[1]) + 0.0 * e end
        @inline ac_group_named(x) = begin p = (; k=1, n=3); (; k, n) = p; y = x[k]; k = 2; sum(y[1]) + n end
        @inline ac_group_updated(x) = begin k = 1; y = x[k]; k += 1; sum(y[1]) end
        ac_group_field(x) = begin p::int[2]; p[1] = 1; p[2] = 2; t = (; g=p, n=1); y = x[t.g[1]]; t.g[1] = 2; sum(y[1]) end
        # Each loop has an index of its own, and what it computes from that belongs to the block that needs it.
        @inline ac_group_two_loops(x, m) = begin out::vector[2]; s = 0.0; for i in 1:2; y = x[i]; out[i] = m * sum(y[1]); end; for i in 1:2; s = s + m * i; end; sum(out) + s end
        @inline ac_fill_reversed(v, m) = begin out::vector[2]; for i in 1:2; l = 3 - i; out[i] = m * v[l]; end; sum(out) + 10.0 * out[1] end
        @inline ac_group_fill(x, m, g) = begin out::vector[2]; k = 1; if g > 0; k = 2; end; for i in 1:2; y = x[k]; out[i] = m * y[i][1]; end; sum(out) end
        ac_group_called(x) = begin k = 1; y = x[k]; k = 2; sum(y[1]) + 10.0 * y[2][1] end
        ac_part_new(v::vector[n])::real = begin b = [i * v for i in 1:3]; k = 2; c = b[1:k]; k = 3; b[1][1] = 7.0; s = 0.0; for u in c; s = s + u[1]; end; s end
    end
    @deffun begin
        # The function writes into `w`, and the solver's function returns what an `if` gives.
        ac_solved(y0::vector[n], ts::real[m], k::vector[p])::real = begin
            w = 1.0 * k
            w[1] = 2.0
            rhs = (t, u) -> begin r = if t > 0.5; w[1]; else; w[2]; end; -r * u end
            ode_rk45(rhs, y0, 0.0, ts)[1][1]
        end
        ac_group_declared(x)::real = begin k::int; h = z -> begin k = z; 1.0 * z end; e = h(1); y = x[k]; e = e + h(2); y[1][1] + 0.0 * e end
        ac_solved_with(f, y0::vector[n], ts::real[m], k::vector[p])::real = begin
            s = f(k)
            rhs = (t, u) -> begin r = k[1]; -r * u end
            s * ode_rk45(rhs, y0, 0.0, ts)[1][1]
        end
        @inline ac_keyword(v; by) = begin v[1] + by[1] end
        @inline ac_by_keyword(v, w) = begin s = ac_keyword(v; by=w); p = z -> begin k = w[1]; k * z end; s + p(2.0) end
        @inline ac_by_short(v, by) = begin s = ac_keyword(v; by); p = z -> begin k = by[1]; k * z end; s + p(2.0) end
        ac_keyword_call(x::vector[n])::real = begin ac_by_keyword(x, 2.0 * x) end
        ac_short_call(x::vector[n])::real = begin ac_by_short(x, 2.0 * x) end
    end
    groups = [[[1.0, 5.0], [2.0]], [[3.0], [4.0], [6.0]]]
    model = @slic (; K=2, obs=0.2, groups=groups, start=[1.0], rates=[9.0, 1.0]) begin
        x::vector[K] ~ normal(0.0, 1.0)
        obs ~ normal(ac_group_loop(groups, x[2]) + ac_group_while(groups, x[2]) + ac_group_chosen(groups, x[2]) + x[1] * ac_group_both(groups), 1.0)
        v_first = 0.0 * x[1] + ac_group_first(groups)
        v_both = 0.0 * x[1] + ac_group_both(groups)
        v_loop = ac_group_loop(groups, x[2])
        v_while = ac_group_while(groups, x[2])
        v_chosen = ac_group_chosen(groups, x[2])
        v_scaled = 0.0 * x[1] + ac_group_scaled(groups)
        v_scaled_called = 0.0 * x[1] + ac_group_scaled_called(groups)
        v_scaled_loop = ac_group_scaled_loop(groups, x[2])
        v_filled = ac_group_filled(groups, x[2])
        v_guarded = 0.0 * x[1] + ac_group_guarded(groups, 2)
        v_closure = 0.0 * x[1] + ac_group_closure(groups)
        v_named = 0.0 * x[1] + ac_group_named(groups)
        v_updated = 0.0 * x[1] + ac_group_updated(groups)
        v_field = 0.0 * x[1] + ac_group_field(groups)
        v_two_loops = ac_group_two_loops(groups, x[2])
        v_reversed = ac_fill_reversed(rates, x[2])
        v_fill = ac_group_fill(groups, x[2], 1)
        v_declared = 0.0 * x[1] + ac_group_declared(groups)
        v_called = 0.0 * x[1] + ac_group_called(groups)
        v_part = ac_part_new(x)
        v_solved = 0.0 * x[1] + ac_solved(start, to_array_1d([1.0]), rates)
        v_with = ac_solved_with(v -> x[2] * sum(v), start, to_array_1d([1.0]), rates)
        v_keyword = ac_keyword_call(x)
        v_short = ac_short_call(x)
    end
    draw = DeffunDraws.draw(model, [1.0, 2.0])
    @test draw["v_first"] == ac_group_first(groups) == 1.0
    @test draw["v_both"] == ac_group_both(groups) == 26.0
    @test draw["v_loop"] == ac_group_loop(groups, 2.0) == 18.0
    @test draw["v_while"] == ac_group_while(groups, 2.0) == 12.0
    @test draw["v_chosen"] == ac_group_chosen(groups, 2.0) == 6.0
    @test draw["v_scaled"] == ac_group_scaled(groups) == 52.0
    @test draw["v_scaled_called"] == ac_group_scaled_called(groups) == 52.0
    @test draw["v_scaled_loop"] == ac_group_scaled_loop(groups, 2.0) == 36.0
    @test draw["v_filled"] == ac_group_filled(groups, 2.0) == 30.0
    @test draw["v_guarded"] == ac_group_guarded(groups, 2) == 3.0
    @test draw["v_closure"] == ac_group_closure(groups) == 6.0
    @test draw["v_named"] == ac_group_named(groups) == 9.0
    @test draw["v_updated"] == ac_group_updated(groups) == 6.0
    # The Julia method can't write into the array in a named tuple.
    @test draw["v_field"] == 6.0
    @test draw["v_two_loops"] == ac_group_two_loops(groups, 2.0) == 24.0
    @test draw["v_reversed"] == ac_fill_reversed([9.0, 1.0], 2.0) == 40.0
    @test draw["v_fill"] == ac_group_fill(groups, 2.0, 1) == 14.0
    @test draw["v_declared"] == 1.0
    @test draw["v_called"] == ac_group_called(groups) == 26.0
    @test draw["v_part"] == ac_part_new([1.0, 2.0]) == 3.0
    @test draw["v_solved"] ≈ exp(-1.5) rtol=1e-3
    @test draw["v_with"] ≈ 20 * exp(-9.0) rtol=1e-2
    @test draw["v_keyword"] == draw["v_short"] == 7.0
    # The solver's function gets what it reads, and nothing of `f`.
    @test occursin("ode_rk45(closure_", stan_code(model)) && occursin(r"vector closure_\d+\(\s*real t,\s*vector u,\s*vector k\s*\)", stan_code(model))
end
