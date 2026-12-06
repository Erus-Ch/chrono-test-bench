"""Start the workbench, generate an example, or solve a saved project."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
import time

from .batch import DEFAULT_GRID, MESH, STEP, BatchRunner, beam_example, create_study, make_study, values_from_text
from .project import MODES, available_cpus, default_project, export_csv, load_project, save_project, save_results
from .program_example import cycle_example


def run_project(args):
    from .solver import engine_version, solve_project

    files = [args.project, args.output] + ([args.csv] if args.csv else [])
    if len({path.resolve() for path in files}) != len(files):
        raise ValueError("The project, results and CSV paths must be different.")
    results = solve_project(load_project(args.project))
    save_results(args.output, results)
    if args.csv:
        export_csv(args.csv, results)
    print(f"{results.status} · PyChrono {engine_version()} · {len(results.rows)} frames · {args.output}")
    return 0


def run_study(args):
    directory = args.output
    if args.command != "resume":
        project = load_project(args.project) if args.project else beam_example()
        count = int(project["solver"]["cpu_threads"])
        budget = args.cpu_budget if args.cpu_budget is not None else count
        if budget > available_cpus() or count > available_cpus():
            raise ValueError(f"This computer has {available_cpus()} logical CPUs available.")
        convergence = args.command == "converge"
        if convergence:
            axes = {MESH: values_from_text(args.mesh), STEP: values_from_text(args.dt_ms)}
        else:
            axes = {}
            for specification in args.param:
                key, separator, values = specification.partition("=")
                if not separator or key in axes:
                    raise ValueError("Use --param section.field=value,value and name each parameter once.")
                axes[key] = values_from_text(values)
        create_study(directory, make_study(project, axes, budget, convergence))
    runner = BatchRunner(directory, retry=args.command == "resume")
    try:
        while not runner.done:
            if runner.tick():
                print("  ".join(f"{state}: {sum(c['state'] == state for c in runner.study['cases'])}"
                                for state in ("Queued", "Running", "Completed", "Warning", "Failed", "Cancelled")),
                      flush=True)
            if not runner.done:
                time.sleep(.15)
        print(f"Study results: {directory}")
        return int(any(case["state"] != "Completed" for case in runner.study["cases"]))
    except KeyboardInterrupt:
        return 130
    finally:
        runner.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chrono-test-bench", description=__doc__)
    try:
        current_version = version("chrono-test-bench")
    except PackageNotFoundError:
        current_version = "source checkout"
    parser.add_argument("--version", action="version", version=f"%(prog)s {current_version}")
    subparsers = parser.add_subparsers(dest="command")
    gui = subparsers.add_parser("gui", help="Open the native window")
    gui.add_argument("path", type=Path, nargs="?", help="Project or results file")
    example = subparsers.add_parser("example", help="Write a generic demonstration project")
    example.add_argument("mode", choices=(*MODES, "cycle"))
    example.add_argument("output", type=Path)
    run = subparsers.add_parser("run", help="Solve a project without a display")
    run.add_argument("project", type=Path)
    run.add_argument("--output", required=True, type=Path, help="Results file (.npz)")
    run.add_argument("--csv", type=Path, help="Optional response table (.csv)")
    sweep = subparsers.add_parser("sweep", help="Run a Cartesian parameter sweep")
    sweep.add_argument("project", type=Path)
    sweep.add_argument("--param", required=True, action="append", help="section.field=value,value")
    converge = subparsers.add_parser("converge", help="Run a mesh and time-step convergence study")
    converge.add_argument("project", type=Path, nargs="?", help="Defaults to the generic cantilever")
    converge.add_argument("--mesh", default=",".join(map(str, DEFAULT_GRID[MESH])), help="Element counts")
    converge.add_argument("--dt-ms", default=",".join(map(str, DEFAULT_GRID[STEP])), help="Steps in milliseconds")
    for command in (sweep, converge):
        command.add_argument("--output", required=True, type=Path, help="New or empty study directory")
        command.add_argument("--cpu-budget", type=int, help="Total logical CPU allocation")
    resume = subparsers.add_parser("resume", help="Resume a study and retry failed or cancelled cases")
    resume.add_argument("output", type=Path, help="Existing study directory")
    args = parser.parse_args(argv)

    try:
        if args.command == "example":
            project = cycle_example() if args.mode == "cycle" else default_project(args.mode)
            save_project(args.output, project)
            return 0
        if args.command == "run":
            return run_project(args)
        if args.command in ("sweep", "converge", "resume"):
            return run_study(args)
        import tkinter
        from .workbench import main as launch
        try:
            launch(getattr(args, "path", None))
        except tkinter.TclError as error:
            raise RuntimeError(f"Could not open a desktop window: {error}") from error
        return 0
    except ImportError as error:
        print(f"{error}. Activate the Conda environment described in the README.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
    return 1
