"""
Closures and `@inline` functions assign variables in the emitted Stan as in Julia.

A closure that assigns a name of the function around it changes that variable. Stan gave the
closure a variable of its own (todo 14esqx0). An argument that a closure or an `@inline`
function assigns is its own variable from then on. Stan changed the caller's with `v += 2.0`.

Julia evaluates an expression from left to right. The statements of a closure or an `@inline`
function stand before the whole expression in Stan, so `s + g(5.0)` read the `s` that `g` had
changed.

What a call changes shows only where it is traced, so an argument, a keyword or the source of a
loop or comprehension is held after that (the second reading of 0.2.143).
"""
@testmodule ClosureScope begin
    using StanBlocks
    import StanBlocks.stan: @deffun, instantiate, stan_model
    import BridgeStan
    const X = [1.0, 2.0]
    @deffun @juliacompat begin
        cs_twice(f, a::real)::real = begin f(a) + f(a) end
        @inline cs_assigns(v) = begin v = 2.0 * v; sum(v) end
        @inline cs_updates(v) = begin v += 2.0; v end
        @inline cs_writes(v) = begin v[1] = 5.0; sum(v) end
        @inline cs_keyword(x; c = 1.0) = begin c += x; c end
        cs_after(a::real; c = 1.0)::real = begin a + 100.0 * c end
        cs_keywords(; b = 1.0, c = 1.0)::real = begin b + 100.0 * c end
        @inline cs_apply(h, v) = begin e = h(5.0); e + 100.0 * v end
        cs_store!(a, v) = begin a[1] = v; 0.0 end
        cs_clear!(w) = begin w[2] = 0.0; 0.0 end
        @inline cs_put!(v, z) = begin v[1] = z; z end
        @inline cs_default(h, v, e = h(1.0)) = begin e + sum(v) end
        @inline cs_after!(h, v) = begin e = h(1.0); v = 2.0 * v; e + sum(v) end
        @inline cs_default_written(h, v, e = h(1.0)) = begin v[1] = e; sum(v) end
        @inline cs_outer(x) = begin s = 1.0; g = i -> begin s = i; s end; g(x) + 10.0 * s end
        # The closure stands before the function assigns its argument.
        cs_reads_later(v::vector[n])::real = begin g = i -> i * sum(v); v = 2.0 * v; g(1.0) end
        @inline cs_reads_later_inlined(v) = begin g = i -> i * sum(v); v = 2.0 * v; g(1.0) end
        cs_writes_first(v::vector[n])::real = begin g = i -> begin v[1] = i; 1.0 end; e = g(3.0); v = 2.0 * v; e + sum(v) end
        # The closure writes into the argument once that is the function's own.
        cs_writes_later(v::vector[n])::real = begin g = i -> begin v[1] = i; sum(v) end; v = 1.0 * v; g(3.0) end
        cs_writes_later_indirect(v::vector[n])::real = begin g = i -> begin v[1] = i; sum(v) end; h = i -> g(i); v = 1.0 * v; h(3.0) end
        cs_writes_first_indirect(v::vector[n])::real = begin g = i -> begin v[1] = i; 1.0 end; h = i -> g(i); e = h(3.0); v = 2.0 * v; e + sum(v) end
        # From its assignment on, the argument is the function's own variable.
        cs_own_argument(p::vector[n])::real = begin r = p[1]; p = 0.5 * p; p[2] = 5.0; r + 10.0 * sum(p) end
        cs_same_name(u::vector[n])::vector[n] = begin w = 1.0 * u; w[1] = 2.0; w = 2.0 * w; w end
        cs_applies(f, v::real)::real = f(v)
        @inline cs_middle(v) = begin if v > 9.0; return 1.0; end; w = 3.0 * v; return cs_returns(w) end
        @inline cs_returns_default(v, c = 2.0) = begin if v > 1.0; return c * v; end; 3.0 end
        @inline cs_returns(v) = begin if v > 1.0; return 2.0 * v; end; 3.0 end
        # The variable starts as a number that no parameter changes.
        @inline cs_from_number(z) = begin s = 0.0; h = i -> begin s = 2.0 * i; s end; b = h(z); 3.0 * b end
        @inline cs_two_closures(z) = begin s = 0.0; f = i -> s * i; g = i -> begin s = i; s end; a = g(z); b = f(2.0); a + 10.0 * b end
    end
    # What the function gives in Julia, and its body.
    const CASES = (
        # The closure assigns a variable of the function around it.
        number = (55.0, :(begin s = 1.0; g = i -> begin s = i; s end; e = g(5.0); 10.0 * e + s end)),
        vector = (220.0, :(begin w = 1.0 * x; v = 2.0 * x; g = i -> begin w = v; w end; e = g(1); 10.0 * e[1] + 100.0 * w[1] end)),
        argument = (22.0, :(begin g = i -> begin x = 2.0 * x; x[1] end; e = g(1); 10.0 * e + x[1] end)),
        size_name = (87.0, :(begin g = i -> begin k = 7; k + i end; e = g(1); 10.0 * e + k end)),
        updated = (66.0, :(begin s = 1.0; g = i -> begin s += i; s end; e = g(5.0); 10.0 * e + s end)),
        entry = (55.0, :(begin v = 1.0 * x; g = i -> begin v[1] = i; i end; e = g(5.0); 10.0 * e + v[1] end)),
        in_loop = (105.0, :(begin w = 1.0; g = i -> begin t = 0.0; for j in 1:2; w = i; t += w; end; t end; e = g(5.0); 10.0 * e + w end)),
        in_branch = (55.0, :(begin s = 1.0; g = i -> begin if i > 1.0; s = i; end; s end; e = g(5.0); 10.0 * e + s end)),
        in_closure = (160.0, :(begin s = 1.0; g = i -> begin h = j -> begin s = 2.0 * j; j end; h(i) + s end; e = g(5.0); 10.0 * e + s end)),
        of_closure = (151.0, :(begin s = 1.0; g = i -> begin m = 1.0; h = j -> begin m = 2.0 * j; j end; h(i) + m end; e = g(5.0); 10.0 * e + s end)),
        called_in_loop = (71.0, :(begin s = 0.0; g = i -> begin s = 2.0 * s + i; i end; t = 0.0; for i in 1:3; t += g(1.0 * i); end; 10.0 * t + s end)),
        in_comprehension = (121.0, :(begin s = 0.0; g = i -> begin s = 2.0 * s + i; s end; r = [g(1.0 * i) for i in 1:3]; 10.0 * r[3] + s end)),
        inlined = (55.0, :(begin cs_outer(5.0) end)),
        # A loop goes through what the variable held before it, and through what is written into it.
        loop_source = (3.0, :(begin w = 1.0 * x; v = 9.0 * x; g = i -> begin w = v; i end; s = 0.0; for e in w; s += e + g(0.0); end; s end)),
        loop_updated = (3.0, :(begin w = 1.0 * x; g = i -> begin w += 8.0 * x; i end; s = 0.0; for e in to_vector(w); s += e + g(0.0); end; s end)),
        loop_entry = (10.0, :(begin w = 1.0 * x; g = i -> begin w[2] = 9.0; i end; s = 0.0; for e in w; s += e + g(0.0); end; s end)),
        loop_end = (2.0, :(begin n = 2; g = i -> begin n = 5; i end; s = 0.0; for i in 1:n; s += 1.0 + g(0.0); end; s end)),
        typed = (220.0, :(begin w = 1.0 * x; v = 2.0 * x; g = i -> begin w::vector[k] = v; w end; e = g(1); 10.0 * e[1] + 100.0 * w[1] end)),
        # What stands before the call has the value from before it.
        read_before = (76.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = s + g(5.0); 10.0 * e + s end)),
        read_after = (126.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = g(5.0) + s; 10.0 * e + s end)),
        called_twice = (192.0, :(begin s = 1.0; g = i -> begin s += i; s end; e = g(5.0) + g(6.0); 10.0 * e + s end)),
        nested_calls = (72.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = fmax(s, fmin(g(5.0), g(6.0))); 10.0 * e + s end)),
        sum_before = (85.0, :(begin w = 1.0 * x; g = v -> begin w[1] = v; v end; e = sum(w) + g(5.0); 10.0 * e + w[1] end)),
        # An array that the closure writes into is the same array for who read its name before.
        array_argument = (55.0, :(begin w = 1.0 * x; g = v -> begin w[1] = 5.0; v[1] end; e = g(w); 10.0 * e + w[1] end)),
        number_argument = (43.0, :(begin s = 1.0; g = i -> begin s = i + 2.0; i + s end; e = g(s); 10.0 * e + s end)),
        sum_argument = (35.0, :(begin w = 1.0 * x; g = v -> begin w[1] = 5.0; v end; e = g(sum(w)); 10.0 * e + w[1] end)),
        update = (6.0, :(begin s = 1.0; g = i -> begin s = i; s end; s += g(5.0); s end)),
        update_times = (24.0, :(begin s = 3.0; g = i -> begin s += i; s end; s *= g(5.0); s end)),
        update_entry = (62.0, :(begin w = 1.0 * x; g = i -> begin w[1] = i; i end; w[1] += g(5.0); 10.0 * w[1] + w[2] end)),
        update_other = (47.0, :(begin w = 1.0 * x; g = i -> begin w[1] = i; i end; w[2] -= g(5.0); 10.0 * w[1] + w[2] end)),
        tuple_value = (616.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; p = (s, g(5.0)); 10.0 * p[1] + 100.0 * p[2] + s end)),
        list_value = (12622.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; p = [s, g(5.0), g(6.0)]; 10.0 * p[1] + 100.0 * p[2] + 1000.0 * p[3] + s end)),
        condition = (106.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; if s < g(5.0); s += 100.0; end; s end)),
        first_condition = (66.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = g(5.0) > 5.0 ? s : 2.0; 10.0 * e + s end)),
        inline_call = (87.0, :(begin y = 1.0 * x; e = y[1] + cs_writes(y); 10.0 * e + sum(y) end)),
        # These are variables of the closure.
        own_name = (101.0, :(begin s = 1.0; g = i -> begin t = 2.0 * i; t end; e = g(5.0); 10.0 * e + s end)),
        loop_name = (103.0, :(begin s = 0.0; for j in 1:2; t = 1.0 * j; s += t; end; g = i -> begin t = 2.0 * i; t end; s + 10.0 * g(5.0) end)),
        siblings = (32.0, :(begin g = i -> begin t = 2.0 * i; t end; h = i -> begin t = 3.0 * i; t end; g(1.0) + 10.0 * h(1.0) end)),
        # The argument is a variable of the closure or of the `@inline` function.
        own_vector = (63.0, :(begin y = 1.0 * x; g = v -> begin v = 2.0 * v; sum(v) end; e = g(y); 10.0 * e + sum(y) end)),
        own_number = (53.0, :(begin y = 3.0; g = v -> begin v += 2.0; v end; e = g(y); 10.0 * e + y end)),
        own_literal = (103.0, :(begin i = 3.0; g = i -> begin i = 2.0 * i; i end; e = g(5.0); 10.0 * e + i end)),
        inline_assigned = (63.0, :(begin y = 1.0 * x; e = cs_assigns(y); 10.0 * e + sum(y) end)),
        inline_updated = (53.0, :(begin y = 3.0; e = cs_updates(y); 10.0 * e + y end)),
        inline_keyword = (57.0, :(begin y = 2.0; e = cs_keyword(3.0; c = y); 10.0 * e + y + 5.0 end)),
        # What a call inside the body changes is read before it, and a passed variable of the caller too.
        nested_argument = (105.0, :(begin s = 1.0; h = i -> begin s = i; s end; g = (v, i) -> begin e = h(i); e + 100.0 * v end; g(s, 5.0) end)),
        nested_inline = (105.0, :(begin s = 1.0; h = i -> begin s = i; s end; cs_apply(h, s) end)),
        nested_entry = (105.0, :(begin w = 1.0 * x; h = i -> begin w[1] = i; i end; g = (v, i) -> begin e = h(i); e + 100.0 * v end; g(w[1], 5.0) end)),
        nested_array = (505.0, :(begin w = 1.0 * x; h = i -> begin w[1] = i; i end; g = (v, i) -> begin e = h(i); e + 100.0 * v[1] end; g(w, 5.0) end)),
        keyword_after = (502.0, :(begin s = 1.0; g = i -> begin s = i; s end; cs_after(2.0 * s; c = g(5.0)) end)),
        keywords = (502.0, :(begin s = 1.0; g = i -> begin s = i; s end; cs_keywords(; b = 2.0 * s, c = g(5.0)) end)),
        keyword_name = (505.0, :(begin s = 1.0; g = i -> begin s = i; s end; cs_after(s; c = g(5.0)) end)),
        keyword_names = (501.0, :(begin s = 1.0; g = i -> begin s = i; s end; cs_keywords(; b = s, c = g(5.0)) end)),
        keyword_last = (202.0, :(begin s = 1.0; g = i -> begin s = i; s end; cs_after(g(2.0); c = s) end)),
        named_tuple = (105.0, :(begin s = 1.0; g = i -> begin s = i; s end; t = (; a = s, b = g(5.0)); 100.0 * t.a + t.b end)),
        entry_argument = (5.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; g = i -> begin a[1] = 3.0 * x; x end; sum(a[1] .* g(1.0)) end)),
        # A closure that the loop doesn't call, one that another closure calls, and one that is passed.
        loop_uncalled = (10.0, :(begin s = 0.0; w = 1.0 * x; g = i -> begin w = 3.0 * x; i end; for e in w; w[2] = 9.0; s += e; end; s + 0.0 * g(1.0) end)),
        loop_indirect = (3.0, :(begin s = 0.0; w = 1.0 * x; g = i -> begin w = 3.0 * x; i end; h = i -> g(i); for e in w; s += e + h(0.0); end; s end)),
        loop_passed = (3.0, :(begin s = 0.0; w = 1.0 * x; g = i -> begin w = 3.0 * x; i end; for e in w; s += e + 0.0 * cs_apply(g, 1.0); end; s end)),
        loop_nested = (315.0, :(begin s = 0.0; w = 1.0 * x; g = i -> begin w = 2.0 * w; i end; for e in w; for d in w; s += d + g(0.0); end; s += 100.0 * e; end; s end)),
        loop_ranges = (806.0, :(begin s = 0.0; n = 2; g = i -> begin n += 1; i end; for i in 1:n, j in 1:n; s += 1.0 + g(0.0); end; s + 100.0 * n end)),
        loop_replaced = (3.0, :(begin s = 0.0; a::vector[2, k]; a[1] = x; a[2] = x; g = i -> begin a[1] = 3.0 * x; i end; for m in a[1]; s += m + g(0.0); end; s end)),
        loop_stored = (3.0, :(begin s = 0.0; a::vector[2, k]; a[1] = x; a[2] = x; for m in a[1]; s += m; s += cs_store!(a, 3.0 * x); end; s end)),
        comprehension = (3.0, :(begin w = 1.0 * x; g = i -> begin w = 9.0 * x; i end; r = [e + g(0.0) for e in w]; sum(r) end)),
        comprehension_updated = (3.0, :(begin w = 1.0 * x; g = i -> begin w += 8.0 * x; i end; r = [e + g(0.0) for (i, e) in enumerate(w)]; sum(r) end)),
        comprehension_range = (8.0, :(begin n = 2; g = i -> begin n = 5; i end; r = [g(1.0 * i) for i in 1:n]; sum(r) + n end)),
        comprehension_written = (10.0, :(begin w = 1.0 * x; g = i -> begin w[2] = 9.0; i end; r = [e + g(0.0) for e in w]; sum(r) end)),
        comprehension_pair = (9.0, :(begin w = 1.0 * x; g = i -> begin w = 9.0 * x; i end; r = [e * d + g(0.0) for e in w, d in w]; sum(r) end)),
        # The closure writes into its argument before it assigns it.
        written_first = (1407.0, :(begin w = 1.0 * x; g = v -> begin v[1] = 5.0; v = 2.0 * v; sum(v) end; e = g(w); 100.0 * e + sum(w) end)),
        # A name that the function assigns after the closure.
        later = (110.0, :(begin v = 1.0 * x; g = i -> begin w = v; w end; w = 2.0 * x; e = g(1); 10.0 * e[1] + 100.0 * w[1] end)),
        later_result = (6.0, :(begin g = v -> begin out = 2.0 * v; out end; out = g(x); sum(out) end)),
        later_twice = (12.0, :(begin g = v -> begin out = 2.0 * v; out end; out = g(x); out = g(out); sum(out) end)),
        later_first = (603.0, :(begin g = v -> begin out = 2.0 * v; sum(out) end; e = g(x); out = 1.0 * x; 100.0 * e + sum(out) end)),
        later_captured = (1012.0, :(begin g = v -> begin t = 2.0 * v; t + 1.0 end; h = v -> g(v) + 1.0; t = 3.0; e = h(5.0); e + 100.0 * t end)),
        later_passed = (111.0, :(begin g = v -> begin t = 2.0 * v; t + 1.0 end; t = cs_apply(g, 1.0); t end)),
        # A choice whose call changes only its own variables.
        choice_own = (12.0, :(begin g = v -> begin w = 1.0 * v; e = cs_writes(w); e + w[1] end; x[1] > 0.0 ? g(x) : 2.0 end)),
        # The value is evaluated before the index.
        index_after = (291.0, :(begin w = 1.0 * x; i = 1; g = z -> begin i = 2; z end; w[i] = g(9.0); w[1] + 10.0 * w[2] + 100.0 * i end)),
        index_updated = (301.0, :(begin w = 1.0 * x; i = 1; g = z -> begin i = 2; z end; w[i] += g(9.0); w[1] + 10.0 * w[2] + 100.0 * i end)),
        index_inner = (1003.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; i = 1; g = z -> begin i = 2; z end; a[i][i] = g(9.0); sum(a[1]) + 100.0 * sum(a[2]) end)),
        # An index and an entry that the value changes: the order is that of plain Julia.
        index_new = (109.0, :(begin w = 1.0 * x; g = z -> begin w = 5.0 * x; z end; w[1] = g(9.0); w[1] + 10.0 * w[2] end)),
        index_computed = (91003.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; i = 0; g = z -> begin i = 1; z end; a[i + 1][i + 1] = g(9.0); sum(a[1]) + 100.0 * sum(a[2]) + 10000.0 * a[2][2] end)),
        index_entry_new = (100319.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; g = z -> begin a[1] = 5.0 * x; z end; a[1][1] = g(9.0); sum(a[1]) + 100.0 * sum(a[2]) + 10000.0 * a[1][2] end)),
        index_matrix = (291.0, :(begin M = x * x'; i = 1; g = z -> begin i = 2; z end; M[i, i] = g(9.0); M[1, 1] + 10.0 * M[2, 2] + 100.0 * M[1, 2] end)),
        updated_new = (110.0, :(begin w = 1.0 * x; g = z -> begin w = 5.0 * x; z end; w[1] += g(9.0); w[1] + 10.0 * w[2] end)),
        updated_computed = (30.0, :(begin w = 1.0 * x; i = 0; g = z -> begin i = 1; z end; w[i + 1] += g(9.0); w[1] + 10.0 * w[2] end)),
        updated_inner = (100311.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; i = 1; g = z -> begin i = 2; z end; a[i][i] += g(9.0); sum(a[1]) + 100.0 * sum(a[2]) + 10000.0 * a[1][2] end)),
        updated_inner_computed = (20312.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; i = 0; g = z -> begin i = 1; z end; a[i + 1][i + 1] += g(9.0); sum(a[1]) + 100.0 * sum(a[2]) + 10000.0 * a[1][2] end)),
        updated_matrix = (301.0, :(begin M = x * x'; i = 1; g = z -> begin i = 2; z end; M[i, i] += g(9.0); M[1, 1] + 10.0 * M[2, 2] + 100.0 * M[1, 2] end)),
        argument_later = (6.0, :(begin cs_reads_later(x) end)),
        argument_later_inlined = (6.0, :(begin cs_reads_later_inlined(x) end)),
        argument_later_closure = (4.0, :(begin h = v -> begin g = i -> i * v; v = 2.0 * v; g(1.0) end; h(x[2]) end)),
        argument_own = (56.0, :(begin cs_own_argument(x) end)),
        argument_written_later = (5.0, :(begin cs_writes_later(x) end)),
        argument_written_indirect = (5.0, :(begin cs_writes_later_indirect(x) end)),
        # A variable beside a keyword is read after that, also where a closure captured it.
        keyword_captured = (505.0, :(begin s = 1.0; g = i -> begin s = i; s end; h = z -> cs_after(s; c = g(z)); h(5.0) end)),
        two_closures = (242.0, :(begin s = 0.0; f = i -> s * i; g = i -> begin s = i; s end; a = g(x[2]); b = f(2.0); a + 10.0 * b + 100.0 * s end)),
        later_inner = (453.0, :(begin g = v -> begin h = z -> begin t = 2.0 * z; t end; h(v) + 1.0 end; a = g(1.0); t = 5.0; b = g(2.0); a + 10.0 * b + 100.0 * t end)),
        # Only the index changes, so the entry is still the array's own.
        entry_index = (270.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 3.0 * x; j = 1; g = i -> begin a[1][1] = 50.0; j = 2; i * x end; dot_product(a[j], g(5.0)) end)),
        entry_dotted = (618.0, :(begin i = 1; a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; g = z -> begin i = 2; z end; a[i] .= g(9.0); sum(a[1]) + 100.0 * sum(a[2]) end)),
        loop_index = (101.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; s = 0.0; i = 1; g = z -> begin i = 2; z end; for e in a[i]; s += g(e); a[1][2] = 100.0; end; s end)),
        # The closure gives the entry beside the loop's one a new vector.
        loop_beside = (15.0, :(begin a::vector[3, k]; a[1] = x; a[2] = 2.0 * x; a[3] = 3.0 * x; s = 0.0; g = i -> begin a[i] = 9.0 * x; 1.0 end; for i in 2:3; for e in a[i]; s += e * g(i - 1); a[i][2] = 5.0; end; end; s end)),
        # What a write reaches after the variable or the entry has a new array is the new one.
        written_new = (13.0, :(begin w = 1.0 * x; g = i -> begin w = 2.0 * w; w[1] = i; w end; dot_product(w, g(5.0)) end)),
        written_new_entry = (13.0, :(begin a::vector[2, k]; a[1] = x; a[2] = x; g = i -> begin a[1] = 2.0 * a[1]; a[1][1] = i; a[1] end; dot_product(a[1], g(5.0)) end)),
        loop_new_written = (12.0, :(begin w = 1.0 * x; s = 0.0; for e in w; s += e; w = 3.0 * w; w[2] = 0.0; end; s + sum(w) end)),
        # A loop over what a closure gives back.
        loop_result = (3.0, :(begin w = 1.0 * x; g = z -> w; s = 0.0; for e in g(1.0); s += e; w = 3.0 * w; end; s end)),
        loop_result_new = (30.0, :(begin w = 1.0 * x; g = z -> begin w = 2.0 * w; w end; s = 0.0; for e in g(1.0); s += e + sum(w); w = 3.0 * w; end; s end)),
        loop_result_zip = (5.0, :(begin w = 1.0 * x; g = z -> w; s = 0.0; for (d, e) in zip(x, g(1.0)); s += d * e; w = 3.0 * w; end; s end)),
        loop_result_range = (3.0, :(begin n = 2; g = z -> n; s = 0.0; for i in 1:g(1.0); s += i; n = 5; end; s end)),
        loop_result_sum = (6.0, :(begin n = 2; g = z -> n + 1; s = 0.0; for i in 1:g(1.0); s += i; n = 5; end; s end)),
        loop_result_index = (3.0, :(begin m::int[2]; m[1] = 2; m[2] = 3; g = z -> m[1]; s = 0.0; for i in 1:g(1.0); s += i; m[1] = 5; end; s end)),
        # Only what is written before the new array reaches the old one, whichever call writes it.
        order_two_calls = (15.0, :(begin w = 1.0 * x; v = i -> begin w = 2.0 * w; i end; h = i -> begin w[1] = i; i end; dot_product(w, (v(1.0) + h(2.0)) * x) end)),
        order_nested = (70.0, :(begin w = 1.0 * x; h = i -> begin w[1] = i; i end; g = z -> begin w = 2.0 * w; e = h(z); e + sum(w) end; dot_product(w, g(5.0) * x) end)),
        order_updated = (13.0, :(begin w = 1.0 * x; g = i -> begin w += x; w[1] = i; w end; dot_product(w, g(5.0)) end)),
        order_declared = (20.0, :(begin w = 1.0 * x; g = v -> begin w::vector[k]; w[1] = v; w[2] = v; sum(w) end; dot_product(w, g(2.0) * x) end)),
        order_branches = (17.0, :(begin w = 1.0 * x; g = i -> begin if i > 1.0; w = 3.0 * w; w[1] = i; else; w = 5.0 * w; w[2] = i; end; w end; dot_product(w, g(5.0)) end)),
        loop_updated_written = (3.0, :(begin w = 1.0 * x; s = 0.0; for e in w; s += e; w += x; w[1] = 0.0; end; s end)),
        unread = (9.0, :(begin w = 1.0 * x; g = (v, z) -> begin w[1] = z; w = 2.0 * w; sum(w) end; g(w, 2.5) end)),
        read_only_before = (3.0, :(begin w = 1.0 * x; g = v -> begin e = sum(v); w[1] = e; w = 2.0 * w; e end; g(w) end)),
        # `(; w, b) = …` assigns both. A write into a field reaches who reads it later.
        named_target = (25.0, :(begin w = 1.0 * x; b = 0.0; g = i -> begin (; w, b) = (; w = 2.0 * w, b = i); b end; dot_product(w, g(5.0) * x) end)),
        named_target_loop = (3.0, :(begin w = 1.0 * x; b = 0.0; s = 0.0; for e in w; s += e; (; w, b) = (; w = 3.0 * w, b = 1.0); end; s end)),
        field_written = (55.0, :(begin p = (; a = 1.0 * x, b = 2.0); g = i -> begin p.a[2] = i; i end; dot_product(p.a, g(5.0) * x) end)),
        field_beside = (25.0, :(begin p = (; a = 1.0 * x, b = 3.0 * x); g = i -> begin p.b[1] = i; i end; dot_product(p.a, g(5.0) * x) end)),
        field_new = (25.0, :(begin p = (; a = 1.0 * x, b = 2.0); g = i -> begin p = (; a = 3.0 * x, b = i); i end; dot_product(p.a, g(5.0) * x) end)),
        field_place = (55.0, :(begin p = (1.0 * x, 2.0 * x); g = i -> begin p[1][2] = i; i end; dot_product(p[1], g(5.0) * x) end)),
        field_loop = (1.0, :(begin p = (; a = 1.0 * x, b = 2.0); s = 0.0; for e in p.a; s += e; p.a[2] = 0.0; end; s end)),
        field_entry_loop = (1.0, :(begin a::vector[2, k]; a[1] = 1.0 * x; a[2] = 2.0 * x; p = (; a = a, b = 2.0); s = 0.0; for e in p.a[1]; s += e; p.a[1][2] = 0.0; end; s end)),
        tuple_loop = (1.0, :(begin p = (1.0 * x, 2.0 * x); s = 0.0; for e in p[1]; s += e; p[1][2] = 0.0; end; s end)),
        # A default that the call leaves out comes after what it gives.
        default_after = (4.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; cs_default(h, w) end)),
        default_written = (3.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; cs_default_written(h, w) end)),
        # The closure puts a new array in the place of `w` in any case, and nobody else has the old one.
        argument_replaced = (5.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; cs_put!(w, h(3.0)) + w[1] end)),
        # A closure in the function that doesn't read the argument, or calls its own parameter so.
        argument_beside_closure = (5.0, :(begin w = 1.0 * x; g = v -> begin q = z -> 2.0 * z; s = q(1.0) + sum(v); w[1] = s; w = 2.0 * w; s end; g(w) end)),
        argument_named_twice = (7.0, :(begin w = 1.0 * x; g = v -> begin h = v -> begin v[1] = 0.0; sum(v) end; w = 2.0 * w; h(w) + sum(v) end; g(w) end)),
        argument_handed = (19.0, :(begin w = 1.0 * x; g = v -> begin e = cs_put!(v, 5.0); e + sum(v) end; g(w) + sum(w) end)),
        # Stan computes the second part of a tuple after it has assigned the first.
        tuple_own_field = (0.75, :(begin p = (; a = 1.0 * x, b = 2.0 * x); p = (; a = 3.0 * x, b = 0.25 * p.a); sum(p.b) end)),
        tuple_swapped = (36.0, :(begin p = (; a = 1.0 * x, b = 2.0 * x); p = (; a = p.b, b = p.a); sum(p.a) + 10.0 * sum(p.b) end)),
        tuple_own_place = (12.0, :(begin p = (x[1], x[2]); p = (p[2], p[1]); p[1] + 10.0 * p[2] end)),
        # A closure that the loop's body calls gives the array another value.
        loop_closure_new = (5.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; s = 0.0; for e in w; s += e + h(1.0); w[2] = 0.0; end; s end)),
        loop_closure_indirect = (5.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; v = z -> h(z); s = 0.0; for e in w; s += e + v(1.0); w[2] = 0.0; end; s end)),
        # What a call gives back is no statement in the closure that doesn't use it.
        value_unused = (6.0, :(begin w = 1.0 * x; put = z -> begin w[1] = z; z end; g = z -> begin put(z); z end; g(3.0) + w[1] end)),
        # `p` writes into the old `a`, and `q` into the new one, whose entry `p` has as `u`.
        old_and_new = (4.0, :(begin a::vector[2, k]; b::vector[2, k]; a[1] = 1.0 * x; a[2] = 2.0 * x; b[1] = 3.0 * x; b[2] = 4.0 * x; h = z -> begin a = b; z end; q = z -> begin a[1][2] = 0.0; z end; p = (v, z, u) -> begin v[1] = 5.0 * x; e = q(1.0); e + sum(u) end; p(a, h(1.0), a[1]) end)),
        # A block inside a block, also where nobody reads the value of the closure.
        nested_block = (9.0, :(begin w = 1.0 * x; put = z -> begin begin w[1] = z; end; begin z end end; g = z -> 4.0; g(put(5.0)) + w[1] end)),
        # A `return` before the end is right where the caller returns the value of the call.
        return_of_call = (10.0, :(begin w = 1.0 * x; return cs_returns(4.0 + w[1]) end)),
        return_through_call = (30.0, :(begin w = 1.0 * x; return cs_middle(4.0 + w[1]) end)),
        return_through_default = (10.0, :(cs_returns_default(4.0 + x[1]))),
        return_in_argument = (7.0, :(begin put = z -> begin if z > 1.0; return 2.0 * z; end; 3.0 end; cs_applies(put, 3.0) + x[1] end)),
        # What a function calls its own has nothing to do with the caller's variable.
        same_name = (12.0, :(begin w = 1.0 * x; dot_product(w, cs_same_name(w)) end)),
    )
    # Stan stops with a message that names the variable. Julia changes it.
    const REFUSED = (
        passed = ("A closure assigns `s`", 85.0, :(begin s = 1.0; r = cs_twice(z -> begin s = s + z; s end, 2.0); 10.0 * r + s end)),
        dotted = ("A closure assigns `s`", 6.0, :(begin s = 0.0; r = (z -> begin s = s + z; z end).(x); s + sum(r) end)),
        changed_entry = ("A closure assigns `w`", 110.0, :(begin w = 1.0 * x; r = cs_twice(z -> begin w[1] = z; z end, 5.0); 10.0 * r + w[1] + 5.0 end)),
        changed_number = ("A closure assigns `s`", 145.0, :(begin s = 1.0; r = cs_twice(z -> begin s += z; 2.0 * z end, 3.0); 10.0 * r + s + 18.0 end)),
        read_first = ("It has no value yet where the closure reads it", 8.0, :(begin g = v -> begin if v > 1.0; t = v; end; t end; e = g(3.0); t = 5.0; e + t end)),
        choice = ("A call in `&&`, `||` or `a ? b : c` changes `s`", 21.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = x[1] > 5.0 ? g(5.0) : 2.0; 10.0 * e + s end)),
        and = ("A call in `&&`, `||` or `a ? b : c` changes `s`", 21.0, :(begin s = 1.0; g = i -> begin s = s + i; s end; e = (x[1] > 5.0 && g(5.0) > 0.0) ? 1.0 : 2.0; 10.0 * e + s end)),
        # A write into the old array, and then a new one in its place.
        written_and_new = ("`w` is read before a call", 58.0, :(begin w = 1.0 * x; g = i -> begin w[1] = i; w = 2.0 * w; w end; dot_product(w, g(5.0)) end)),
        loop_both = ("`a` is read before a call or in a loop", 20.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; s = 0.0; g = z -> begin a[1] = 9.0 * x; z end; for e in a[1]; s += e; a[1][2] = 9.0; s += g(e); end; s end)),
        loop_own_both = ("`w` is read before a call or in a loop", 10.0, :(begin w = 1.0 * x; s = 0.0; for e in w; s += e; w[2] = 0.0; w = 3.0 * w; end; s + sum(w) end)),
        target_new = ("An assignment writes into `w`", 6.0, :(begin w = 1.0 * x; g = z -> begin w = 2.0 * w; z end; w .= g(9.0); sum(w) end)),
        loop_closure_both = ("`w` is read before a call or in a loop", 2.0, :(begin w = 1.0 * x; g = z -> begin w[2] = 0.0; z end; s = 0.0; for e in w; s += g(e) + 0.5; w = 3.0 * w; end; s end)),
        loop_function_both = ("`w` is read before a call or in a loop", 1.0, :(begin w = 1.0 * x; s = 0.0; for e in w; s += e; t = cs_clear!(w); w = 3.0 * w; end; s end)),
        loop_branch_both = ("`w` is read before a call or in a loop", 1.0, :(begin w = 1.0 * x; s = 0.0; for e in w; s += e; if s > 5.0; w = 3.0 * w; end; w[2] = 0.0; end; s end)),
        argument_written = ("the body writes into its argument `v`", 11.0, :(begin w = 1.0 * x; cs_writes_first(w) end)),
        argument_written_indirect_first = ("the body writes into its argument `v`", 11.0, :(begin w = 1.0 * x; cs_writes_first_indirect(w) end)),
        # A condition or a comprehension may not run, so the write can reach the old array.
        loop_elseif = ("`w` is read before a call or in a loop", 1.0, :(begin w = 1.0 * x; v = z -> begin w = 3.0 * w; z end; s = 0.0; t = 0.0; for e in w; s += e; if s < 1.5; t = 1.0; elseif v(1.0) > 0.0; t = 2.0; end; w[2] = 0.0; end; s end)),
        loop_comprehension = ("`w` is read before a call or in a loop", 1.0, :(begin w = 1.0 * x; n = 0; v = z -> begin w = 3.0 * w; z end; s = 0.0; for e in w; s += e + sum([v(1.0 * i) for i in 1:n]); w[2] = 0.0; end; s end)),
        index_own = ("`a` is read before a call or in a loop", 9.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; g = z -> begin j = 1; a[j] = 3.0 * x; j = 2; a[j][1] = 5.0; z end; dot_product(a[2], g(1.0) * x) - 4.0 end)),
        # The array that an argument stands for gets another one in its place.
        argument_written_new = ("writes into its argument `v`", 7.0, :(begin w = 1.0 * x; g = v -> begin v[1] = 5.0; w = 2.0 * w; sum(v) end; g(w) end)),
        argument_new_written = ("writes into its argument `v`", 7.0, :(begin w = 1.0 * x; g = v -> begin w = 2.0 * w; v[1] = 5.0; sum(v) end; g(w) end)),
        argument_handed_new = ("writes into its argument `v`", 12.0, :(begin w = 1.0 * x; g = v -> begin w = 2.0 * w; e = cs_put!(v, 5.0); e + sum(v) end; g(w) end)),
        argument_called_new = ("writes into its argument `v`", 13.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; g = v -> begin e = h(1.0); f = cs_put!(v, 5.0); e + f + sum(v) end; g(w) end)),
        argument_assigned_new = ("assigns its argument `v`", 7.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; cs_after!(h, w) end)),
        argument_closure_new = ("writes into its argument `v`", 7.0, :(begin w = 1.0 * x; g = v -> begin h = z -> begin v[1] = z; z end; w = 2.0 * w; h(5.0); 1.0 end; g(w) + sum(w) end)),
        # It does so only in an `if` statement, so the write can reach the array that `w` still has.
        argument_maybe_new = ("can put a new one in the place of `w`", 6.0, :(begin w = 1.0 * x; h = z -> begin if z > 5.0; w = 2.0 * w; end; z end; cs_put!(w, h(3.0)) + w[1] end)),
        # Somebody read the old array before the function writes into it.
        argument_read_before = ("`w` is read before a call", 11.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; dot_product(w, cs_put!(w, h(1.0)) * [3.0, 4.0]) end)),
        argument_read_in_loop = ("`w` is read before a call or in a loop", 5.0, :(begin w = 1.0 * x; h = z -> begin w = 2.0 * w; z end; s = 0.0; for e in w; s += e + cs_put!(w, h(1.0)); end; s end)),
        argument_entry_maybe_new = ("can put a new one in the place of `a`", 6.0, :(begin a::vector[2, k]; a[1] = x; a[2] = 2.0 * x; h = z -> begin if z > 5.0; a[1] = 2.0 * x; end; z end; p = (v, z) -> begin v[1] = z; z end; p(a[1], h(3.0)) + a[1][1] end)),
        return_in_branch = ("`return` stands before the end of a closure", 11.0, :(begin put = z -> begin if z > 1.0; return 2.0 * z; end; 3.0 end; put(5.0) + x[1] end)),
        return_in_inline = ("`return` stands before the end of the @inline function `cs_returns`", 11.0, :(cs_returns(5.0) + x[1])),
        statement_ignored = ("an argument that has no value in Stan code", 9.0, :(begin w = 1.0 * x; put = z -> begin w[1] = z end; g = z -> 4.0; g(put(5.0)) + w[1] end)),
        branch_ignored = ("an argument that has no value in Stan code", 9.0, :(begin w = 1.0 * x; put = z -> begin if z > 1.0; w[1] = z; z; else; 0.0; end end; g = z -> 4.0; g(put(5.0)) + w[1] end)),
        loop_variable = ("assigns its loop variable `e`", 20.0, :(begin s = 0.0; for e in x; g = i -> begin e = i; i end; r = g(5.0); s += e + r; end; s end)),
    )
    for (name, case) in (pairs(CASES)..., pairs(REFUSED)...)
        Core.eval(@__MODULE__, :(@deffun @juliacompat $(Symbol(:cs_call_, name))(x::vector[k])::real = $(last(case))))
    end
    # In a submodel, `v_i ~ inner(…)`, the same calls are the statements of another scope.
    const INNER = @slic begin return cs_outer(q) + 100.0 * cs_two_closures(q) end
    model_of(calls) = Core.eval(@__MODULE__, :(@slic (; K=2, obs=0.2) begin
        x::vector[K] ~ normal(0.0, 1.0)
        obs ~ normal(x[1], 1.0)
        $([c.args[1] === :INNER ? :($(Symbol(:v_, i)) ~ $c) : :($(Symbol(:v_, i)) = $c) for (i, c) in enumerate(calls)]...)
    end))
    # The generated quantities `v_i`, one for each call.
    values_of(calls) = begin
        p = Base.invokelatest(() -> instantiate(stan_model(model_of(calls))))
        names = BridgeStan.param_names(p.model; include_tp=true, include_gq=true)
        draw = BridgeStan.param_constrain(p.model, X; include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(p.model, 1))
        [only(draw[names .== "v_$i"]) for i in eachindex(calls)]
    end
end

@testitem "slic: a closure assigns the variables that it assigns in Julia" tags=[:slic, :deffun, :bridgestan, :regression] setup=[ClosureScope] begin
    using StanBlocks
    C = ClosureScope
    calls = [:($(Symbol(:cs_call_, name))(x)) for name in keys(C.CASES)]
    @testset "$name" for (name, (want, _), stan) in zip(keys(C.CASES), C.CASES, C.values_of(calls))
        @test getproperty(C, Symbol(:cs_call_, name))(copy(C.X)) ≈ want
        @test stan ≈ want
    end
    @testset "$name" for (name, (message, want, _)) in pairs(C.REFUSED)
        @test getproperty(C, Symbol(:cs_call_, name))(copy(C.X)) ≈ want
        @test_throws message stan_code(C.model_of([:($(Symbol(:cs_call_, name))(x))]))
    end
end

@testitem "slic: a closure keeps what its argument was, also through a view of it" tags=[:slic, :deffun, :bridgestan, :regression] setup=[ClosureScope] begin
    using StanBlocks
    import StanBlocks.stan: @deffun
    C = ClosureScope
    # A view of a matrix, and a function `f!` that assigns its argument, are Stan's alone.
    Core.eval(C, :(@deffun begin
        @inline cs_renew!(v) = begin v = 2.0 * v; 1.0 end
        cs_view(x::vector[k])::real = begin M = x * x'; g = v -> begin c = EachCol(v); M = 2.0 * M; sum(c[2]) end; g(M) end
        cs_view_given(x::vector[k])::real = begin M = x * x'; g = c -> begin M = 2.0 * M; sum(c[2]) end; g(EachCol(M)) end
        cs_view_loop(x::vector[k])::real = begin M = x * x'; s = 0.0; for c in EachCol(M); s += sum(c); M = 2.0 * M; end; s end
        cs_renews(x::vector[k])::real = begin w = 1.0 * x; g = v -> begin e = cs_renew!(v); e + sum(v) end; g(w) + 10.0 * sum(w) end
        cs_renews_entry(x::vector[k])::real = begin a::vector[2, k]; a[1] = x; a[2] = 3.0 * x; g = v -> begin e = cs_renew!(v); e + sum(v) end; g(a[1]) + 10.0 * sum(a[1]) end
    end))
    @test C.values_of([:($f(x)) for f in (:cs_view, :cs_view_given, :cs_view_loop, :cs_renews, :cs_renews_entry)]) ≈ [6.0, 6.0, 9.0, 67.0, 67.0]
end

@testitem "slic: an @inline function whose closure assigns its variable works in a model" tags=[:slic, :deffun, :bridgestan] setup=[ClosureScope] begin
    using StanBlocks
    C = ClosureScope
    @test C.values_of([:(cs_outer(x[2])), :(cs_from_number(x[2])), :(cs_two_closures(x[2])), :(INNER(; q = x[2]))]) ≈ [22.0, 12.0, 42.0, 4222.0]
    @test C.cs_outer(2.0) ≈ 22.0
    @test C.cs_from_number(2.0) ≈ 12.0
    @test C.cs_two_closures(2.0) ≈ 42.0
end

@testitem "slic: a closure in a model can't assign a variable of the model" tags=[:slic, :stanc, :regression] setup=[ClosureScope, StanBlocksTestSetup] begin
    using StanBlocks
    using .StanBlocksTestSetup: stanc_compiles
    using .ClosureScope: cs_apply
    assigns = @slic (; y = 0.2) begin
        x ~ normal(0.0, 1.0)
        s = 1.0 * x
        h = i -> begin s = i; s end
        e = h(5.0)
        y ~ normal(e + s, 1.0)
    end
    @test_throws "A variable of a model gets its value only once" stan_code(assigns)
    # Names of the closure's own, one of which the model assigns only after the call.
    own = @slic (; y = 0.2) begin
        x ~ normal(0.0, 1.0)
        h = i -> begin q = 2.0 * i; q + 1.0 end
        q = h(x)
        y ~ normal(q, 1.0)
    end
    @test stanc_compiles(own)
    # What a plate's block assigns belongs to the cell.
    cells = @slic (; y = [0.1, 0.2]) begin
        mu ~ normal(0.0, 1.0)
        th ~ plate(; outer = (2,)) do i
            w = mu + 1.0
            m = cs_apply(z -> begin u = z * w; u end, mu)
            th ~ normal(m, 1.0)
            th
        end
        u = 3.0 * mu
        y ~ normal(th + u, 1.0)
    end
    @test stanc_compiles(cells)
end
