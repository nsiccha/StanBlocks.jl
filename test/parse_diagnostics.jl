@testitem "slic: parse diagnostics handle missing details" tags=[:slic, :regression] begin
    # The single-expression parser reports extra input without a JuliaSyntax
    # record. Callers can also construct the same public exception directly.
    extra_input = try
        Meta.parse("x = 1\ny = 2")
    catch err
        err
    end
    @test extra_input isa Meta.ParseError
    errors = [Meta.ParseError("custom parse failure"), extra_input]

    # Julia 1.13 also takes this path for a trailing comment. Other supported
    # Julia versions accept it; this test does not require that parser defect.
    trailing_comment = try
        Meta.parse("f(x) = x\n# trailing comment")
    catch err
        err
    end
    if trailing_comment isa Meta.ParseError
        push!(errors, trailing_comment)
    else
        @test trailing_comment == Meta.parse("f(x) = x")
    end

    for err in errors
        @test err.detail === nothing
        parsed = diagnostic(err)
        @test parsed isa StanBlocksDiagnostic
        @test parsed.source_part === nothing
        @test parsed.line === nothing
        @test parsed.column === nothing
        @test parsed.code == :slic_parse_error
        @test occursin(err.msg, parsed.message)

        for offset in (-1, 0, 3)
            labeled = diagnostic(err; source_part=:editor, line_offset=offset)
            @test labeled.source_part == "editor"
            @test labeled.line === nothing
            @test labeled.column === nothing
            @test labeled.code == :slic_parse_error
            @test labeled.message == parsed.message
        end
    end
end
