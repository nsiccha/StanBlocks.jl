infers(p; re=true) = try
    stan_model(p)
    return true
catch e
    re && rethrow()
    return false
end
full_cqual_eq(p; kwargs...) = begin
    rv = true
    for (key, value) in pairs(stan_model(p).vars)
        rvalue = get(kwargs, key, :missing)
        if cqual(value) !== rvalue
            @error "cqual($key) == $(cqual(value)) != $rvalue"
            rv = false
        end
    end 
    rv || @info map(cqual, (;pairs(stan_model(p).vars)...))
    return rv
end

"""
    transpiles(model; re=true) -> Bool

Return `true` if `model` (a [`SlicModel`](@ref StanBlocks.SlicModel) or
[`StanModel`](@ref StanBlocks.StanModel)) successfully transpiles to Stan
source via [`stan_code`](@ref StanBlocks.stan_code), `false` otherwise.

This is the fast smoke-test for a model — it exercises the full SLIC
tracing pipeline but stops short of invoking `stanc` / BridgeStan.

Set `re=false` to swallow the transpilation error and just return `false`
(useful for batch regression dashboards); the default `re=true` rethrows
so failures surface with their normal [`StanBlocksError`](@ref
StanBlocks.StanBlocksError) trace.
"""
transpiles(p; re=true) = try
    stan_code(p)
    return true
catch e
    re && rethrow()
    return false
end

"""
    compiles(model; re=true) -> Bool

Return `true` if `model` (a [`SlicModel`](@ref StanBlocks.SlicModel) or
[`StanModel`](@ref StanBlocks.StanModel)) successfully transpiles **and**
compiles via BridgeStan (i.e. [`stan_instantiate`](@ref
StanBlocks.stan_instantiate) succeeds), `false` otherwise.

Strictly stronger than [`transpiles`](@ref StanBlocks.transpiles): a
model that transpiles can still fail to compile if `stanc` rejects the
generated Stan or the C++ build fails.

Set `re=false` to swallow the error and just return `false`; the default
`re=true` rethrows.
"""
compiles(p; re=true) = try
    instantiate(p)
    return true
catch e
    re && rethrow()
    return false
end

# Locate the `stanc` binary: `$STANC_PATH`, else the one in the BridgeStan tree
# builds use. Where no build has run yet, install that tree and make its `stanc`
# as the first build would. An existing binary needs neither, nor their locks.
function _stanc_bin()
    haskey(ENV, "STANC_PATH") && return ENV["STANC_PATH"]
    home = BridgeStan.get_bridgestan_path(; download=false)
    if !isempty(home)
        stanc = _toolchain_stanc(home)
        Sys.isexecutable(stanc) && return stanc
    end
    _ensure_toolchain_stanc(_bridgestan_build_home())
end

"""
    stanc_check(stan_code::AbstractString; warn_pedantic=true) -> (ok::Bool, output::String)

Run the `stanc` compiler on `stan_code` (written to a temporary file) and
return whether it accepted the code plus any compiler output (warnings,
errors).

The compiler is `\$STANC_PATH` if set, else `bin/stanc` in BridgeStan's source
directory: `\$BRIDGESTAN` if set, else BridgeStan's default one under
`~/.bridgestan`. On first use on a host this installs what is missing of the
default directory and its `stanc`, as [`stan_instantiate`](@ref
StanBlocks.stan_instantiate) does, which needs network access once.
"""
function stanc_check(stan_code::AbstractString; warn_pedantic::Bool=true)
    stanc = _stanc_bin()
    flags = warn_pedantic ? `--warn-pedantic` : ``
    # stanc writes the generated `<name>.hpp` beside its input, so compile inside
    # a private temporary directory: `mktempdir` removes the source and the C++
    # output together, also when stanc fails or throws.
    mktempdir() do dir
        stanfile = joinpath(dir, "model.stan")
        write(stanfile, stan_code)
        # stanc writes its messages straight into the file, complete once it
        # exits. `success` does not await the task that fills an IOBuffer.
        log = joinpath(dir, "stanc.log")
        ok = open(log, "w") do io
            success(pipeline(`$stanc $flags $stanfile`; stderr=io, stdout=io))
        end
        (ok=ok, output=read(log, String))
    end
end