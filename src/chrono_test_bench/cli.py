"""Start the workbench, generate an example, or solve a saved project."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from .project import MODES, Results, default_project, export_csv, load_project, save_project, save_results


def run_project(args):
    import numpy as np
    from .solver import Simulation, engine_version

    files = [args.project, args.output] + ([args.csv] if args.csv else [])
    if len({path.resolve() for path in files}) != len(files):
        raise ValueError("The project, results and CSV paths must be different.")
    simulation = Simulation(load_project(args.project))
    rows, poses = [], []

    def record(row, pose):
        rows.append(row)
        poses.append(pose)

    status = simulation.run(record)
    results = Results(simulation.project, np.asarray(rows), np.asarray(poses), status)
    save_results(args.output, results)
    if args.csv:
        export_csv(args.csv, results)
    print(f"{status} · PyChrono {engine_version()} · {len(rows)} frames · {args.output}")
    return 0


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
    example.add_argument("mode", choices=MODES)
    example.add_argument("output", type=Path)
    run = subparsers.add_parser("run", help="Solve a project without a display")
    run.add_argument("project", type=Path)
    run.add_argument("--output", required=True, type=Path, help="Results file (.npz)")
    run.add_argument("--csv", type=Path, help="Optional response table (.csv)")
    args = parser.parse_args(argv)

    try:
        if args.command == "example":
            save_project(args.output, default_project(args.mode))
            return 0
        if args.command == "run":
            return run_project(args)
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
