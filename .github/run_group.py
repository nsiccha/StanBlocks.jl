"""Run the measured files of a numbered CI group in parallel, checking every file."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


# Only list files without timing-sensitive tests.
BATCHES = [
    # Group 1, balanced by file time in jobs 162639676087 and 162732492555, then
    # tested together in 162821177475.
    [
        "deterministic_scans.jl",
        "function_compositions.jl",
        "inline_model_blocks.jl",
        "missing_outcome_families.jl",
        "ode_jacobian.jl",
        "plate_ragged_bounds.jl",
        "sum_to_zero.jl",
    ],
    [
        "closure_programs.jl",
        "cv_plate_hyperparameters.jl",
        "deffun_own_names.jl",
        "elementwise_containers.jl",
        "nested_do_plate.jl",
        "parse_diagnostics.jl",
        "stick_simplex.jl",
        "updating_assignment.jl",
    ],
    [
        "algebra_solvers.jl",
        "binomial_logit_scalar_rng.jl",
        "kwarg_truncation.jl",
        "lognormal_truncated.jl",
        "ragged_dense_totals.jl",
        "rebind_guard.jl",
        "row_vector_shapes.jl",
        "skew_emg_cdf.jl",
    ],
    # Group 2, balanced by file time in job 163298679086. The first file takes more
    # than an hour, as Julia compiles the translation of each of its programs.
    ["argument_copies.jl"],
    [
        "boolean_data.jl",
        "deffun_rebound_args.jl",
        "function_keywords.jl",
        "laplace.jl",
        "loop_locals.jl",
        "missing_scans.jl",
        "nested_plates.jl",
        "ragged_entry_observations.jl",
        "record_methods.jl",
        "values_free_scans.jl",
    ],
    [
        "closure_scope.jl",
        "cv_submodel_keyword_cells.jl",
        "dirichlet_multinomial.jl",
        "emg_log_scale.jl",
        "inline_rebound_locals.jl",
        "omitted_censoring.jl",
        "plate_ragged_submodels.jl",
        "skew_tails.jl",
        "stochastic_matrices.jl",
    ],
]


def selections(args):
    # The workflow owns the selection. Adding or removing a file can shift
    # every numbered group. Keep unfamiliar files apart from all other work.
    if not args or len(set(args)) != len(args):
        raise ValueError(f"Empty or repeated test selection: {args}")
    remaining = set(args)
    batches = []
    for files in BATCHES:
        batch = [f"--file=test/{name}" for name in files]
        active = [arg for arg in batch if arg in remaining]
        if active:
            batches.append(active)
            remaining.difference_update(active)
    return batches, [arg for arg in args if arg in remaining]


def only_optional(arg):
    # `test/<tag>/runtests.jl` runs the items with that tag in an environment of
    # its own. This suite skips them, so a file without other items has no row.
    optional = {path.parent.name for path in Path("test").glob("*/runtests.jl")}
    items = re.findall(r"^@testitem .*$", Path(arg.removeprefix("--file=")).read_text(), re.M)
    tags = [re.search(r"\btags=\[([^\]]*)\]", item) for item in items]
    return bool(items) and all(
        found and optional & set(re.findall(r":(\w+)", found[1])) for found in tags)


def file_results(log, args):
    # Single-process Julia Test writes blank columns for files with no broken
    # tests. A successful worker may have no Broken column at all.
    header, = re.findall(r"^Test Summary:\s*\|([^\n]+)$", log, re.M)
    if header.split() not in (["Pass", "Total", "Time"], ["Pass", "Broken", "Total", "Time"]):
        raise ValueError(header)
    rows = {}
    # A file is a row below `test`. If it is the only one, its row is `test/name`.
    for name, cells in re.findall(r"^  (?:test/|  )(\S+\.jl) +\|([^\n]+)$", log, re.M):
        counts = list(map(int, cells.split()[:-1]))
        passed, *broken, total = counts
        if name in rows or len(broken) > 1 or passed <= 0 or passed + sum(broken) != total:
            raise ValueError((name, cells))
        rows[name] = [passed, sum(broken)]
    expected = {Path(arg).name for arg in args}
    unexplained = {name for name in expected ^ rows.keys()
                   if name in rows or not only_optional(f"--file=test/{name}")}
    if unexplained:
        raise ValueError(f"Unexpected or missing test files: {unexplained}")
    return rows


def run_worker(files):
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as tmp:
        env = dict(os.environ, STANBLOCKS_BUILD_DIR=str(Path(tmp) / "models"), TMPDIR=tmp)
        log = Path(tmp) / "tests.log"
        with log.open("wb") as stream:
            result = subprocess.run(
                ["julia", "--project=test", "test/runtests.jl", *files],
                stdout=stream, stderr=subprocess.STDOUT, env=env)
        return result, log.read_text(errors="replace")


def check_workers(batches):
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(run_worker, batches))
    for files, (_, log) in zip(batches, results, strict=True):
        print(f"::group::{' '.join(files)}")
        print(log)
        print("::endgroup::")
    for files, (result, log) in zip(batches, results, strict=True):
        result.check_returncode()
        file_results(log, files)


if __name__ == "__main__":
    batches, serial = selections(sys.argv[1:])
    if batches:
        check_workers(batches)
    if serial:
        check_workers([serial])
