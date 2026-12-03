# Command-line test selection for `test/runtests.jl`: parse the selectors,
# decide whether one test item is selected, and say what is wrong with a
# selection that would test nothing. SelectiveTests owns exact item keys;
# no StanBlocks import is needed to exercise this adapter on synthetic items.
#
# Selectors (each may be repeated; `--x value` works as well as `--x=value`):
#
# - `--file=<substring>`: the item's path contains it (case-insensitive).
# - `--name=<substring>`: the item's name contains it (case-insensitive).
# - `--tag=<tag>`: the item has this tag (a leading `:` is accepted).
# - `--skip-tag=<tag>`: the item does not have this tag.
# - `--htmxo-test=<file>::<name>`: exactly these items (a union when repeated).
# - `--list`: print the selected items instead of running them.
#
# Repeated `--file` or `--name` values are ALTERNATIVES: `--file=a --file=b`
# selects the items of both files. Repeated `--tag` values must ALL be present,
# so `--tag=slic --tag=stanc` narrows, and the optional suites' runners rely on
# that to add their own `--tag` to the caller's. Different selectors combine
# with AND.
#
# A selection that selects no item, or any `--file`, `--name` or `--tag` value
# that matches no item at all, is refused before any item runs (snag
# `run-several-stan-d6eb9521`: repeated `--file` values used to be ANDed, so a
# five-file regression run tested nothing and exited 0 with `None`).
module StanBlocksTestSelectors

using SelectiveTests

export parse_test_args, item_matches, SelectionTally, record!, selection_problems, selector_text

function option_value(args, i, name)
    i < length(args) || error("Missing value for $name")
    return args[i + 1], i + 1
end

function parse_test_args(args)
    names = String[]
    tags = Symbol[]
    skip_tags = Symbol[]
    files = String[]
    exact_args = String[]
    list = false

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--list"
            list = true
        elseif startswith(arg, "--name=")
            push!(names, split(arg, "="; limit=2)[2])
        elseif arg == "--name"
            value, i = option_value(args, i, arg)
            push!(names, value)
        elseif startswith(arg, "--tag=")
            push!(tags, Symbol(lstrip(split(arg, "="; limit=2)[2], ':')))
        elseif arg == "--tag"
            value, i = option_value(args, i, arg)
            push!(tags, Symbol(lstrip(value, ':')))
        # `--tag` is an AND-SELECTION, so it cannot express "everything except
        # X". CI needs exactly that: most of the suite is transpile-only and
        # runs anywhere, while `:bridgestan` / `:stanc` items need a Stan
        # toolchain the runner does not have. `--skip-tag` is the complement,
        # and like `--tag` it accepts a leading colon.
        elseif startswith(arg, "--skip-tag=")
            push!(skip_tags, Symbol(lstrip(split(arg, "="; limit=2)[2], ':')))
        elseif arg == "--skip-tag"
            value, i = option_value(args, i, arg)
            push!(skip_tags, Symbol(lstrip(value, ':')))
        elseif startswith(arg, "--file=")
            push!(files, replace(split(arg, "="; limit=2)[2], '\\' => '/'))
        elseif arg == "--file"
            value, i = option_value(args, i, arg)
            push!(files, replace(value, '\\' => '/'))
        elseif startswith(arg, "--htmxo-test=")
            push!(exact_args, arg)
        elseif arg == "--htmxo-test"
            value, i = option_value(args, i, arg)
            append!(exact_args, [arg, value])
        else
            error("Unknown test selector: $arg")
        end
        i += 1
    end

    exact_keys = parse_item_keys(exact_args; flag="--htmxo-test")
    return (; names, tags, skip_tags, files, exact_keys, list)
end

contains_ci(haystack, needle) = occursin(lowercase(needle), lowercase(haystack))

"""
    item_matches(selection, path, name, tags)

Whether the test item at `path` (relative to the package root, `/`-separated)
called `name` with `tags` is selected by `selection`, ignoring exact keys and the optional
suites' environment gates (`SelectionTally` combines those).
"""
function item_matches(selection, path, name, tags)
    return (isempty(selection.files) || any(file -> contains_ci(path, file), selection.files)) &&
           (isempty(selection.names) || any(n -> contains_ci(name, n), selection.names)) &&
           all(tag -> tag in tags, selection.tags) &&
           !any(tag -> tag in tags, selection.skip_tags)
end

"""
    SelectionTally(selection)

Counts, over every discovered test item, how many items each `--file`,
`--name` and `--tag` value matches on its own, how many items the whole
selection selects, and how many selected items an environment gate dropped.
"""
struct SelectionTally{F}
    file_hits::Vector{Int}
    name_hits::Vector{Int}
    tag_hits::Vector{Int}
    gated::Dict{String,String}
    exact::ExactSelection{F}
end

function SelectionTally(selection; root=dirname(@__DIR__))
    file_hits = zeros(Int, length(selection.files))
    name_hits = zeros(Int, length(selection.names))
    tag_hits = zeros(Int, length(selection.tags))
    gated = Dict{String,String}()
    function local_filter(item)
        path = replace(relpath(isabspath(item.filename) ? item.filename :
                               joinpath(root, item.filename), root), '\\' => '/')
        for (i, file) in enumerate(selection.files)
            contains_ci(path, file) && (file_hits[i] += 1)
        end
        for (i, name) in enumerate(selection.names)
            contains_ci(item.name, name) && (name_hits[i] += 1)
        end
        for (i, tag) in enumerate(selection.tags)
            tag in item.tags && (tag_hits[i] += 1)
        end
        item_matches(selection, path, item.name, item.tags) || return false
        if !isnothing(item.gate)
            gated[item_key(item; root)] = item.gate
            return false
        end
        return true
    end
    exact = ExactSelection(selection.exact_keys; root, filter=local_filter)
    return SelectionTally(file_hits, name_hits, tag_hits, gated, exact)
end

"""
    record!(tally, path, name, tags; gate=nothing)

Record one discovered item through SelectiveTests and the local filters.
`gate` names the environment variable excluding it, or is `nothing`.
"""
record!(tally::SelectionTally, path, name, tags; gate=nothing) =
    tally.exact((; filename=path, name, tags, gate))

"""
    selector_text(selection)

The selection as command-line selectors, `--list` left out.
"""
function selector_text(selection)
    parts = String[]
    append!(parts, "--file=" .* selection.files)
    append!(parts, "--name=" .* selection.names)
    append!(parts, "--tag=" .* string.(selection.tags))
    append!(parts, "--skip-tag=" .* string.(selection.skip_tags))
    append!(parts, "--htmxo-test=" .* selection.exact_keys)
    return isempty(parts) ? "(no selectors)" : join(parts, " ")
end

"""
    selection_problems(selection, tally)

Why the selection tested by `tally` is refused, one line per reason: each
`--file`, `--name` or `--tag` value that matches no discovered item, and a
selection that selects no item. Empty when the selection is fine.
"""
function selection_problems(selection, tally::SelectionTally)
    problems = String[]
    for (file, hits) in zip(selection.files, tally.file_hits)
        hits == 0 && push!(problems, "`--file=$file` matches no test file.")
    end
    for (name, hits) in zip(selection.names, tally.name_hits)
        hits == 0 && push!(problems, "`--name=$name` matches no test item's name.")
    end
    for (tag, hits) in zip(selection.tags, tally.tag_hits)
        hits == 0 && push!(problems, "`--tag=$tag`: no test item has this tag.")
    end
    try
        validate_selection(tally.exact; require_selected=true)
    catch err
        err isa ArgumentError || rethrow()
        push!(problems, sprint(showerror, err))
    end
    if isempty(tally.exact.selected)
        line = "The selection `$(selector_text(selection))` selects no test item."
        gate_counts = Dict{String,Int}()
        for (key, gate) in tally.gated
            isempty(tally.exact.requested) || key in tally.exact.requested || continue
            gate_counts[gate] = get(gate_counts, gate, 0) + 1
        end
        for (gate, count) in sort!(collect(gate_counts))
            line *= " It matches $count item(s) that run only when $gate=true."
        end
        push!(problems, line)
    end
    return problems
end

end
