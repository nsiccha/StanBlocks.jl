"""
The descriptor and a single compiled program must agree when a transformed-data
broadcast controls both a parameter bound and the number of free coordinates.
Unequal weights expose an axis swap even on a square matrix.
"""
@testsnippet RowBroadcastModel begin
    function row_broadcast_model()
        stan_model(@slic (; X = [1.0 2.0; 3.0 4.0], w = [10.0, 20.0],
                v = [10.0, 20.0], pick = 1, y = 0.25) begin
            A = X .+ to_row_vector(w)
            r = to_row_vector(w)
            B = X .+ rep_matrix(r, 2)
            C = X .+ X[1, :]
            D = X .+ transpose(w)
            E = X .+ v
            lo = pick == 1 ? A[1, 2] : pick == 2 ? B[1, 2] : pick == 3 ? C[1, 2] :
                pick == 4 ? D[1, 2] : E[1, 2]
            n = lo > 15.0 ? 3 : 1
            u::vector[n] ~ std_normal()
            s ~ flat(; lower = lo)
            y ~ normal(s + sum(u), 1.0)
        end)
    end

    function each_row_broadcast(check, m)
        check(m, 22.0)
        for (X, w) in (([1.0 2.0; 3.0 4.0], [10.0, 20.0]),
                       ([1.0 2.0; 3.0 4.0], [20.0, 10.0]),
                       ([1.0 9.0 3.0; 4.0 5.0 6.0], [10.0, 20.0, 30.0]))
            v = [10.0, 20.0]
            row = X[1, 2] + w[2]
            bounds = (row, row, 2 * X[1, 2], row, X[1, 2] + v[1])
            for (pick, lower) in enumerate(bounds)
                check(m(; X, w, v, pick), lower)
            end
        end
    end
end

@testsnippet RowDescriptorChecks begin
    row_lower(d) = only(o for o in d.outputs if o.name === :s).constraint_values.lower

    function check_row_descriptor(each_binding, make_model)
        # A regular file cannot hold a compiled artifact. Exercise Julia evaluation.
        withenv("STANBLOCKS_BUILD_DIR" => @__FILE__) do
            each_binding(make_model()) do bound, lower
                d = stan_descriptor(bound)
                interface = stan_interface(d)
                n = lower > 15.0 ? 3 : 1
                @test row_lower(d) == lower
                @test only(o for o in d.outputs if o.name === :u).dims == (n,)
                @test only(o for o in interface["outputs"] if o["name"] == "u")["dims"] == [n]
                @test stan_unc_names(d) == interface["unconstrained"] == [["u.$i" for i in 1:n]; "s"]
            end
        end
    end

    function check_native_rows(each_binding, make_model, compare)
        m = make_model()
        source = stan_code(m)
        lib = stan_library(source)
        each_binding(m) do bound, lower
            @test stan_code(bound) == source
            native = BridgeStan.StanModel(lib, stan_data_json(bound); warn = false)
            d = stan_descriptor(bound)
            @test stan_unc_names(d) == BridgeStan.param_unc_names(native)
            # Stan maps the final unconstrained zero to lower + exp(0).
            draw = BridgeStan.param_constrain(native, zeros(BridgeStan.param_unc_num(native)))
            @test compare(row_lower(d), last(draw) - 1)
            @test compare(last(draw) - 1, lower)
        end
    end
end

@testitem "slic: row broadcasts determine rebound bounds and draw sizes" tags=[:slic, :descriptor, :interface, :regression] setup=[StanBlocksImports, RowBroadcastModel, RowDescriptorChecks] begin
    check_row_descriptor(each_row_broadcast, row_broadcast_model)
end

@testitem "slic: row broadcast metadata agrees with BridgeStan after rebinding" tags=[:slic, :descriptor, :interface, :bridgestan] setup=[StanBlocksImports, RowBroadcastModel, RowDescriptorChecks] begin
    check_native_rows(each_row_broadcast, row_broadcast_model, ==)
end
