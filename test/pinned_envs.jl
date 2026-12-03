using TestItems

@testitem "Pinned environment checks cover runtime-selected manifests" begin
    using TOML

    checker = Module(:PinnedEnvCheck)
    Base.include(checker, joinpath(@__DIR__, "..", "deploy", "check_pinned_envs.jl"))
    mktempdir() do root
        run(`git -C $root init --quiet`)
        mkpath(joinpath(root, "docs"))
        package_uuid = "314b91ce-d45f-4052-873c-6566a65dc6df"
        dep_uuid = "70b7632b-cffa-4e16-bd09-e400bae1146b"
        write(joinpath(root, "Project.toml"), """
        name = "FixturePackage"
        uuid = "$package_uuid"
        [deps]
        FixtureDependency = "$dep_uuid"
        """)
        write(joinpath(root, "docs", "Project.toml"), """
        [deps]
        FixturePackage = "$package_uuid"
        """)
        manifest = Dict(
            "manifest_format" => "2.0",
            "deps" => Dict(
                "FixturePackage" => [Dict("uuid" => package_uuid, "path" => "..",
                                           "deps" => ["FixtureDependency"])],
                "FixtureDependency" => [Dict("uuid" => dep_uuid)],
            ),
        )
        save(name) = open(io -> TOML.print(io, manifest), joinpath(root, "docs", name), "w")
        save("Manifest.toml")
        manifest["manifest_format"] = "2.1"
        save("Manifest-v1.13.toml")
        save("JuliaManifest-v1.13.toml")
        write(joinpath(root, "docs", "Manifest-backup.toml"), "not a manifest")
        run(`git -C $root add Project.toml docs`)
        @test checker.tracked_manifests(root) == [
            "docs/JuliaManifest-v1.13.toml", "docs/Manifest-v1.13.toml", "docs/Manifest.toml",
        ]
        @test isnothing(checker.check(root))

        # A stale runtime lock must fail even while the fallback is correct.
        empty!(manifest["deps"]["FixturePackage"][1]["deps"])
        save("Manifest-v1.13.toml")
        problems = String[]
        checker.check_manifest(root, "docs/Manifest-v1.13.toml", problems)
        @test any(p -> occursin("FixtureDependency", p), problems)
        @test_throws ErrorException checker.check(root)

        # Unsupported formats must not silently pass as empty environments.
        manifest["manifest_format"] = "3.0"
        save("Manifest-v1.13.toml")
        @test_throws ErrorException checker.check_manifest(root, "docs/Manifest-v1.13.toml", String[])
    end
end
