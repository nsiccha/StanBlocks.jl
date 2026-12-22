"""
`stanblocks-interface/2` (todo `079r6ex`, design decision `13a06mp`): a
consumer that serves other data than the binding an interface was exported
with reads each output's current shape from BridgeStan's output metadata of the
model instance bound to that data. The interface names that requirement, keeps
its integer `dims` as the export binding's snapshot, identifies its program file
portably, and labels tuple components as deep as they nest; the metadata
supplies the physical shapes by position.
"""

# A consumer that knows only a version-2 interface and the output metadata of
# one bound model instance (the `bridgestan-output-metadata/1` envelope). It
# reads each output's current shape and refuses whatever does not match; it
# never falls back to the interface's export-time `dims`.
@testsnippet OutputMetadataConsumer begin
    struct OutputMetadataError <: Exception
        msg::String
    end
    Base.showerror(io::IO, e::OutputMetadataError) = print(io, "OutputMetadataError: ", e.msg)
    metadata_fail(parts...) = throw(OutputMetadataError(string(parts...)))

    # `name => (; dims, fields)` for every output, `fields` one such shape per
    # tuple component, in tuple order. `metadata === nothing`: the runtime had
    # no capability to query.
    function current_shapes(iface, metadata)
        req = iface["runtime_metadata"]
        metadata === nothing && metadata_fail(
            "the runtime offers no ", req["provider"], " output metadata (",
            join(req["c_symbols"], ", "), "; ", req["provider"], " ", req["since"], ")")
        get(metadata, "format", nothing) == req["format"] || metadata_fail(
            "output metadata format ", repr(get(metadata, "format", nothing)), ", the interface requires ",
            repr(req["format"]))
        outputs, rows = iface["outputs"], metadata["outputs"]
        length(rows) == length(outputs) || metadata_fail(
            "the metadata lists ", length(rows), " outputs, the interface ", length(outputs))
        shapes = Dict{String,Any}()
        for (o, r) in zip(outputs, rows)
            (r["name"], r["block"]) == (o["name"], o["block"]) || metadata_fail(
                "metadata output ", r["name"], " (", r["block"], ") where the interface has ",
                o["name"], " (", o["block"], ")")
            shapes[o["name"]] = entry_shape(o["name"], o, r["type"])
        end
        shapes
    end
    function entry_shape(path, entry, node)
        length(entry["fields"]) == 1 && return single_shape(path, entry, node)
        dims = Int[]
        node = value_axes!(dims, path, node)
        length(dims) == length(entry["dims"]) || metadata_fail(
            path, ": the metadata type has ", length(dims), " axes, the interface entry ",
            length(entry["dims"]))
        fields = entry["fields"]
        if node["name"] == "tuple"
            types = node["element_types"]
            (node["num_elements"] == length(types) == length(fields)) || metadata_fail(
                path, ": a tuple of ", length(types), " components, the interface labels ",
                length(fields))
            for (k, f) in enumerate(fields)
                f["key"] == string(k) || metadata_fail(path, ": field ", f["name"], " has key ", f["key"], " at position ", k)
            end
            return (; dims, fields=[entry_shape(string(path, ".", f["name"]), f, t) for (f, t) in zip(fields, types)])
        end
        isempty(fields) || metadata_fail(path, ": the interface labels tuple fields, the metadata type is ", node["name"])
        (; dims, fields=Any[])
    end
    # Stan has no tuple of one component: after the record's own array axes the
    # metadata type is the component's.
    function single_shape(path, entry, node)
        dims = Int[]
        for _ in entry["dims"]
            node["name"] == "array" || metadata_fail(path, ": expected an array axis, the metadata type is ", node["name"])
            push!(dims, metadata_size(path, node, "length"))
            node = node["element_type"]
        end
        f = only(entry["fields"])
        (; dims, fields=[entry_shape(string(path, ".", f["name"]), f, node)])
    end
    # The value's axes, outermost first, down to a scalar or a tuple.
    function value_axes!(dims, path, node)
        name = node["name"]
        if name == "array"
            push!(dims, metadata_size(path, node, "length"))
            value_axes!(dims, path, node["element_type"])
        elseif name in ("vector", "complex_vector")
            push!(dims, metadata_size(path, node, "length"))
            node
        elseif name in ("matrix", "complex_matrix")
            push!(dims, metadata_size(path, node, "rows"), metadata_size(path, node, "cols"))
            node
        elseif name in ("int", "real", "complex", "tuple")
            node
        else
            metadata_fail(path, ": unsupported metadata type ", repr(name))
        end
    end
    metadata_size(path, node, key) = begin
        v = get(node, key, nothing)
        (v isa Integer && v >= 0) || metadata_fail(path, ": ", node["name"], " ", key, " is ", repr(v))
        Int(v)
    end
    # The interface's own `dims`/`fields` in the same form, to compare with.
    interface_shape(entry) = (; dims=Int.(entry["dims"]), fields=Any[interface_shape(f) for f in entry["fields"]])
    interface_shapes(iface) = Dict{String,Any}(o["name"] => interface_shape(o) for o in iface["outputs"])
    # A matrix value as the JSON a service returns: a list of rows.
    matrix_rows(values, dims) = [collect(row) for row in eachrow(reshape(values, dims...))]
end

# BridgeStan.jl's `output_metadata` (2.9.2) queries an instance and frees the
# result; for a library built without the capability it throws, naming the
# missing C functions (BridgeStan.jl's own tests cover that refusal).
@testsnippet NativeOutputMetadata begin
    using Libdl: Libdl
    native_output_metadata(model) = StanBlocks.JSON.parse(BridgeStan.output_metadata(model))
    # Whether a library exports every C function the interface requires.
    exports_runtime_metadata(lib, iface) =
        all(s -> Libdl.dlsym(lib, Symbol(s); throw_error = false) !== nothing, iface["runtime_metadata"]["c_symbols"])
end

@testitem "slic: stan_interface/2 names its runtime shape metadata and nests tuple fields" tags=[:slic, :descriptor, :interface, :regression] setup=[StanBlocksImports, OutputMetadataConsumer] begin
    @deffun om_record(a::real, g::matrix[n, k], v::vector[m]) = (; grid = g, inner = (; v = v, s = a))
    m = @slic (; x = [0.1, 0.2]) begin
        mu ~ normal(0, 1)
        grid = rep_matrix(mu, length(x), 0)
        rec = om_record(mu, grid, x)
    end
    plain(x) = StanBlocks.JSON.parse(StanBlocks.JSON.json(x))
    iface = plain(stan_interface(m))
    @test iface["format"] == "stanblocks-interface/2"
    @test iface["runtime_metadata"] == Dict(
        "provider" => "bridgestan", "format" => "bridgestan-output-metadata/1",
        "c_symbols" => ["bs_output_metadata", "bs_free_output_metadata"],
        "python_method" => "output_metadata", "since" => "2.9.1")
    @test iface["program_id"] == stan_descriptor(m).id
    @test iface["source_sha256"] == bytes2hex(StanBlocks.SHA.sha256(stan_code(m)))

    # A record inside a record: every level carries its labels and positions.
    outputs = Dict(o["name"] => o for o in iface["outputs"])
    # Nothing observes `mu`, so it is drawn in generated quantities too.
    @test [(o["name"], o["block"]) for o in iface["outputs"]] ==
        [("mu", "generated_quantities"), ("grid", "generated_quantities"), ("rec", "generated_quantities")]
    rec = outputs["rec"]
    @test rec["type"] == "ntup" && rec["dims"] == []
    @test [(f["key"], f["name"], f["type"], f["dims"]) for f in rec["fields"]] ==
        [("1", "grid", "matrix", [2, 0]), ("2", "inner", "ntup", [])]
    @test rec["fields"][2]["fields"] == [
        Dict("key" => "1", "name" => "v", "type" => "vector", "size" => ["x_n"], "dims" => [2], "fields" => []),
        Dict("key" => "2", "name" => "s", "type" => "real", "size" => [], "dims" => [], "fields" => [])]

    # Rebinding keeps the program and its identity; the integer dims are the
    # snapshot of whichever binding wrote the interface.
    rebound = StanBlocks.stan_model(m)(; x = [0.1, 0.2, 0.3])
    riface = plain(stan_interface(rebound))
    @test (riface["program_id"], riface["source_sha256"]) == (iface["program_id"], iface["source_sha256"])
    @test outputs["grid"]["dims"] == [2, 0]
    @test only(o for o in riface["outputs"] if o["name"] == "grid")["dims"] == [3, 0]

    # The metadata BridgeStan returns for an instance bound to x of length 3
    # (`bridgestan-output-metadata/1`, docs/output-metadata.rst of BridgeStan's
    # dogfood line): the export interface plus it give the rebound shapes.
    metadata() = Dict{String,Any}("format" => "bridgestan-output-metadata/1", "outputs" => Any[
        Dict{String,Any}("name" => "mu", "block" => "generated_quantities", "type" => Dict{String,Any}("name" => "real")),
        Dict{String,Any}("name" => "grid", "block" => "generated_quantities",
            "type" => Dict{String,Any}("name" => "matrix", "rows" => 3, "cols" => 0)),
        Dict{String,Any}("name" => "rec", "block" => "generated_quantities", "type" => Dict{String,Any}(
            "name" => "tuple", "num_elements" => 2, "element_types" => Any[
                Dict{String,Any}("name" => "matrix", "rows" => 3, "cols" => 0),
                Dict{String,Any}("name" => "tuple", "num_elements" => 2, "element_types" => Any[
                    Dict{String,Any}("name" => "vector", "length" => 3),
                    Dict{String,Any}("name" => "real")])])),
    ])
    shapes = current_shapes(iface, metadata())
    @test shapes == interface_shapes(riface)
    @test shapes != interface_shapes(iface)
    @test shapes["grid"].dims == [3, 0] && shapes["rec"].fields[1].dims == [3, 0]
    # A service's value for one draw: three empty rows, although the draw has
    # no `grid` coordinate at all.
    @test matrix_rows(Float64[], shapes["grid"].dims) == [Float64[], Float64[], Float64[]]
    @test matrix_rows(Float64[], outputs["grid"]["dims"]) == [Float64[], Float64[]]

    # Whatever does not match is refused by name, never replaced by `dims`.
    refused(f) = begin
        md = metadata()
        f(md)
        try
            current_shapes(iface, md)
            "accepted"
        catch e
            e isa OutputMetadataError || rethrow()
            e.msg
        end
    end
    missing_capability = @test_throws OutputMetadataError current_shapes(iface, nothing)
    @test occursin("bs_output_metadata, bs_free_output_metadata; bridgestan 2.9.1", missing_capability.value.msg)
    @test occursin("requires \"bridgestan-output-metadata/1\"", refused(md -> md["format"] = "bridgestan-output-metadata/2"))
    @test occursin("lists 2 outputs, the interface 3", refused(md -> pop!(md["outputs"])))
    @test occursin("where the interface has grid", refused(md -> md["outputs"][2]["name"] = "grid2"))
    @test occursin("(transformed_parameters) where", refused(md -> md["outputs"][2]["block"] = "transformed_parameters"))
    @test occursin("rec: a tuple of 3 components, the interface labels 2", refused(md -> begin
        t = md["outputs"][3]["type"]; push!(t["element_types"], Dict{String,Any}("name" => "real")); t["num_elements"] = 3
    end))
    @test occursin("rec.inner.v: the metadata type has 0 axes, the interface entry 1",
        refused(md -> md["outputs"][3]["type"]["element_types"][2]["element_types"][1] = Dict{String,Any}("name" => "real")))
    @test occursin("grid: matrix rows is -1", refused(md -> md["outputs"][2]["type"]["rows"] = -1))
    @test occursin("grid: matrix cols is nothing", refused(md -> delete!(md["outputs"][2]["type"], "cols")))
    @test occursin("grid: matrix rows is \"3\"", refused(md -> md["outputs"][2]["type"]["rows"] = "3"))
    @test occursin("unsupported metadata type \"sparse_matrix\"", refused(md -> md["outputs"][2]["type"]["name"] = "sparse_matrix"))
    @test occursin("rec: the interface labels tuple fields, the metadata type is real",
        refused(md -> md["outputs"][3]["type"] = Dict{String,Any}("name" => "real")))
end

"""
The metadata of instances of one compiled program, each bound to other data,
matches the version-2 interface exported for the first binding: the same
outputs, names, blocks and tuple structure, with each instance's own current
shapes. Those equal the shapes of the descriptor rebound to that data, also
where the interface's export `dims` differ and where no expanded name exists.
"""
@testitem "native: BridgeStan output metadata of each bound instance matches stan_interface/2" tags=[:slic, :descriptor, :interface, :bridgestan] setup=[StanBlocksImports, OutputMetadataConsumer, NativeOutputMetadata] begin
    @deffun om_native_record(a::real, g::matrix[n, k], v::vector[m]) = (; grid = g, inner = (; v = v, s = a))
    @deffun om_native_single(v::vector[m]) = (; v = v)
    m = @slic (; x = [0.1, 0.2], labels = [1, 3, 2], y = [0.1, -0.2, 0.3], K = 3) begin
        J = maximum(labels)
        mu ~ normal(0, 1)
        L::cholesky_factor_corr[K] ~ lkj_corr_cholesky(2.0)
        z::vector[J] ~ normal(0, 1)
        grid = rep_matrix(mu, length(x), 0)
        wide = rep_matrix(mu, length(x), K)
        rec = om_native_record(mu, grid, x)
        single = om_native_single(rep_vector(mu, length(x)))
        singles ~ plate(x) do xi
            c = om_native_single(rep_vector(mu + xi, K))
            c
        end
        cells ~ plate(x) do xi
            c = om_native_record(mu + xi, rep_matrix(xi, 2, 0), rep_vector(xi, K))
            c
        end
        labels ~ poisson(exp(mu) .+ z[labels])
        y ~ multi_normal_cholesky(rep_vector(mu, K), L)
    end
    sm = StanBlocks.stan_model(m)
    # N = 3, and a transformed-data size J = 4 from inputs of unchanged length;
    # N = 0: every per-x output has an empty outer axis.
    bindings = (m, sm(; x = [0.1, 0.2, 0.3], labels = [1, 4, 2]), sm(; x = Float64[], labels = [2, 1, 2]))
    plain(x) = StanBlocks.JSON.parse(StanBlocks.JSON.json(x))
    iface = plain(stan_interface(m))
    @test all(plain(stan_interface(b))["source_sha256"] == iface["source_sha256"] for b in bindings)

    library = stan_library(stan_code(m))
    # Bound together, queried after all exist.
    instances = [BridgeStan.StanModel(library, stan_data_json(b); warn = false) for b in bindings]
    metadata = [native_output_metadata(i) for i in instances]
    shapes = [current_shapes(iface, md) for md in metadata]
    for (b, s) in zip(bindings, shapes)
        @test s == interface_shapes(plain(stan_interface(b)))
    end
    @test [s["grid"].dims for s in shapes] == [[2, 0], [3, 0], [0, 0]]
    @test [length(matrix_rows(Float64[], s["grid"].dims)) for s in shapes] == [2, 3, 0]
    names = [BridgeStan.param_names(i; include_tp = true, include_gq = true) for i in instances]
    @test all(n -> !any(startswith("grid."), n), names)
    @test [s["z"].dims for s in shapes] == [[3], [4], [2]]
    @test shapes[3]["wide"].dims == [0, 3]
    @test [s["rec"].fields[1].dims for s in shapes] == [[2, 0], [3, 0], [0, 0]]
    @test [s["single"].fields for s in shapes] == [[(; dims = [n], fields = Any[])] for n in (2, 3, 0)]
    @test [s["singles"].dims for s in shapes] == [[2], [3], [0]]
    @test all(s["singles"].fields == [(; dims = [3], fields = Any[])] for s in shapes)
    @test [s["cells"].dims for s in shapes] == [[2], [3], [0]]
    @test all(s["cells"].fields == [(; dims = [2, 0], fields = Any[]),
        (; dims = Int[], fields = Any[(; dims = [3], fields = Any[]), (; dims = Int[], fields = Any[])])] for s in shapes)
    @test all(s["L"].dims == [3, 3] && s["mu"].dims == Int[] for s in shapes)
    # Each instance keeps its own shapes.
    @test current_shapes(iface, native_output_metadata(instances[1])) == shapes[1]

    # The built library provides what `runtime_metadata` names; a library
    # without it is told apart.
    @test exports_runtime_metadata(Libdl.dlopen(library), iface)
    @test !exports_runtime_metadata(Libdl.dlopen(Base.libm_name), iface)
end
