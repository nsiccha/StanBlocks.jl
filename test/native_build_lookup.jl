using TestItemRunner

@testitem "artifact lookup: byte hashing preserves existing keys" tags=[:slic, :regression] begin
    using StanBlocks
    # Include UTF-8 and JSON escapes: the bytes, not the serialization, change.
    context = (; make_args=["STAN_THREADS=true"], home="toolchain/λ")
    for code in ("", "// λ\nmodel { print(\"quoted\\text\"); }", repeat("// model\n", 8192))
        filename = "probe.stan"
        directory = StanBlocks._default_build_dir()
        json = StanBlocks.JSON.json((; source=code, context, filename, directory))
        key = bytes2hex(StanBlocks.SHA.sha256(json))
        @test StanBlocks._default_build_path(code, context; filename) ==
            joinpath(directory, key, "probe_" * key * ".stan")
    end
end

@testitem "artifact lookup: file digest reuse notices edits, replacement and disappearance" tags=[:slic, :regression] begin
    using StanBlocks
    digest(path) = StanBlocks._build_file_digest(path)
    expected(text) = bytes2hex(StanBlocks.SHA.sha256(Vector{UInt8}(text)))
    mktempdir() do dir
        path = joinpath(dir, "compiler")
        @test digest(path) === nothing
        write(path, "first")
        @test digest(path) == expected("first")
        @test digest(path) == expected("first")
        # Same-size in-place edit; size alone cannot validate a cache hit.
        sleep(0.02)
        write(path, "other")
        @test digest(path) == expected("other")
        replacement = joinpath(dir, "replacement")
        write(replacement, "third")
        mv(replacement, path; force=true)
        @test digest(path) == expected("third")
        rm(path)
        @test digest(path) === nothing
        mkdir(path)
        @test digest(path) === nothing
        rm(path)
        write(path, "again")
        @test digest(path) == expected("again")
        @test all(==(expected("again")), fetch.([Threads.@spawn digest(path) for _ in 1:16]))
        if !Sys.iswindows()
            link = joinpath(dir, "selected")
            symlink(path, link)
            @test digest(link) == expected("again")
            write(replacement, "newer")
            rm(link)
            symlink(replacement, link)
            @test digest(link) == expected("newer")
        end
    end
end

@testitem "artifact lookup: a cached toolchain digest still changes the artifact key" tags=[:slic, :regression] begin
    using StanBlocks
    mktempdir() do home
        code = "parameters { real x; } model { x ~ normal(0, 1); }"
        args = ["STAN_THREADS=true"]
        # An explicit compiler path is tracked separately and could mask a missing default.
        key() = withenv("STANC" => nothing, "STANC_PATH" => nothing) do
            StanBlocks._default_build_path(code, StanBlocks._native_build_context(home, args))
        end
        stanc = joinpath("bin", Sys.iswindows() ? "stanc.exe" : "stanc")
        @test relpath(StanBlocks._toolchain_stanc(home), home) == stanc
        before = key()
        @test key() == before
        for name in ("Makefile", joinpath("make", "local"), stanc)
            path = joinpath(home, name)
            mkpath(dirname(path))
            write(path, "first")
            created = key()
            @test created != before
            @test key() == created
            sleep(0.02)
            write(path, "other")
            edited = key()
            @test edited != created
            @test key() == edited
            rm(path)
            @test key() == before
        end
    end
end
