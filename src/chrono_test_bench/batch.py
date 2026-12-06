"""Run and persist Cartesian parameter studies, and compare refined cases."""
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from .project import COLUMNS, METRICS, atomic_write, available_cpus, default_project, save_project, save_results, validate_project

FORMAT = "chrono-test-bench-study/1"
MANIFEST = "study.json"
AXES = {
    "test.target": "Load target",
    "test.preload_N": "Concurrent axial force (N)",
    "beam.length_mm": "Beam length (mm)",
    "beam.width_mm": "Beam width (mm)",
    "beam.height_mm": "Beam thickness (mm)",
    "beam.young_MPa": "Young's modulus (MPa)",
    "beam.density": "Density (kg/m³)",
    "beam.elements": "Mesh elements",
    "solver.dt_ms": "Time step (ms)",
}
MESH, STEP = "beam.elements", "solver.dt_ms"
DEFAULT_GRID = {MESH: [10, 20, 40], STEP: [1.0, 0.5, 0.25]}
STATES = ("Queued", "Running", "Completed", "Warning", "Failed", "Cancelled")
HAS_RESULTS = ("Completed", "Warning")
MAX_CASES = 120


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def beam_example(cpu_threads=1):
    project = default_project("bend", cpu_threads)
    project["test"].update(control="force", target=.5)
    return project


def values_from_text(text):
    return [float(part) for part in text.replace("，", ",").replace(",", " ").split()]


def case_project(study, case):
    project = deepcopy(study["project"])
    for key, value in case["values"].items():
        section, field = key.split(".")
        project[section][field] = value
    return project


def make_study(project, axes, cpu_budget, convergence=False):
    project = validate_project(deepcopy(project))
    if type(cpu_budget) is not int or not project["solver"]["cpu_threads"] <= cpu_budget <= 1024:
        raise ValueError("The CPU budget must cover at least one case.")
    if not isinstance(axes, dict) or not 1 <= len(axes) <= 2 or not all(key in AXES for key in axes):
        raise ValueError("Select one or two distinct sweep parameters.")
    if "program" in project and {"test.target", "test.preload_N"} & axes.keys():
        raise ValueError("Load programs define their targets and forces in the step table.")
    normalized = {}
    for key, values in axes.items():
        if (not isinstance(values, list) or not values
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{AXES[key]} requires a nonempty list of distinct numbers.")
        normalized[key] = values.copy()
    if convergence:
        if set(axes) != {MESH, STEP} or any(len(group) < 2 for group in normalized.values()):
            raise ValueError("Convergence requires two or more mesh sizes and two or more time steps.")
        normalized = {MESH: sorted(normalized[MESH]), STEP: sorted(normalized[STEP], reverse=True)}
    if math.prod(map(len, normalized.values())) > MAX_CASES:
        raise ValueError(f"A study supports up to {MAX_CASES} cases.")
    study = {"format": FORMAT, "kind": "convergence" if convergence else "sweep", "project": project,
             "axes": normalized, "cpu_budget": cpu_budget, "cases": [], "created_utc": utc()}
    for index, values in enumerate(product(*normalized.values()), start=1):
        case = {"id": f"case-{index:03}", "values": dict(zip(normalized, values)), "state": "Queued"}
        try:
            validate_project(case_project(study, case))
        except ValueError as error:
            raise ValueError(f"{case['id']} ({case_label(study, case)}): {error}") from error
        study["cases"].append(case)
    return study


def case_label(study, case):
    values = case["values"]
    if study["kind"] == "convergence":
        return f"{values[MESH]:g} el · {values[STEP]:g} ms"
    return " · ".join(f"{AXES[key]} {value:g}" for key, value in values.items())


def write_json(path, data):
    atomic_write(path, lambda stream: json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False))


def load_study(path):
    path = Path(path)
    if path.is_dir():
        path = path / MANIFEST
    summary = json.loads(path.read_text(encoding="utf-8"))
    try:
        if summary["format"] != FORMAT or summary["kind"] not in ("sweep", "convergence"):
            raise ValueError("Unsupported study format.")
        planned = make_study(summary["project"], summary["axes"], summary["cpu_budget"],
                             summary["kind"] == "convergence")["cases"]
        cases = summary["cases"]
        if (len(cases) != len(planned)
                or any(case["id"] != expected["id"] or case["values"] != expected["values"]
                       or case["state"] not in STATES for case, expected in zip(cases, planned))):
            raise ValueError("Study cases do not match the parameter grid.")
    except (KeyError, TypeError) as error:
        raise ValueError("The study file is incomplete.") from error
    return summary


def result_path(directory, case):
    return Path(directory) / case["id"] / "results.npz"


def case_results(rows):
    return {
        COLUMNS[column]: {"final": float(rows[-1, column]),
                          "peak": float(np.max(np.abs(rows[:, column])))}
        for column in METRICS
    }


def metric_value(case, column, statistic):
    if case["state"] != "Completed":
        return None
    return case.get("metrics", {}).get(COLUMNS[column], {}).get(statistic)


def convergence_reference(study):
    if study["kind"] != "convergence":
        return None
    return study["cases"][-1]  # Ordered by increasing elements, decreasing step size.


def compare_values(value, reference, signed=False):
    if value is None or reference is None:
        return None, None
    difference = value - reference
    if not signed:
        difference = abs(difference)
    return difference, 100 * (difference / abs(reference)) if reference != 0 else None


def convergence_rows(study, column, statistic):
    if study["kind"] != "convergence":
        return []
    meshes, steps = study["axes"][MESH], study["axes"][STEP]
    by_resolution = {(case["values"][MESH], case["values"][STEP]): case for case in study["cases"]}
    ref = convergence_reference(study)
    reference = metric_value(ref, column, statistic)
    rows = []
    for i, mesh in enumerate(meshes):
        for j, step in enumerate(steps):
            case = by_resolution[mesh, step]
            value = metric_value(case, column, statistic)
            next_mesh = by_resolution[meshes[i+1], step] if i+1 < len(meshes) else None
            next_step = by_resolution[mesh, steps[j+1]] if j+1 < len(steps) else None
            mesh_value = metric_value(next_mesh, column, statistic) if next_mesh else None
            step_value = metric_value(next_step, column, statistic) if next_step else None
            rows.append((case, value, ref, compare_values(value, reference),
                         next_mesh, compare_values(value, mesh_value),
                         next_step, compare_values(value, step_value)))
    return rows


def export_study(directory, study):
    def summary_csv(stream):
        writer = csv.writer(stream)
        metrics = [COLUMNS[column] for column in METRICS]
        writer.writerow(["case", *study["axes"], "state", "solver_status", "wall_s", "engine", "issue",
                         *[f"{field}_{part}" for field in metrics for part in ("final", "peak_abs")]])
        for case in study["cases"]:
            values = case.get("metrics", {})
            writer.writerow([case["id"], *case["values"].values(), case["state"],
                             case.get("solver_status"), case.get("wall_s"), case.get("engine"), case.get("error"),
                             *[values.get(field, {}).get(part) for field in metrics for part in ("final", "peak")]])

    atomic_write(Path(directory)/"summary.csv", summary_csv)
    if study["kind"] != "convergence":
        return

    def convergence_csv(stream):
        writer = csv.writer(stream)
        writer.writerow(["case", "elements", "dt_ms", "state", "metric", "units", "statistic", "value",
                         "reference_case", "reference_abs_diff", "reference_pct",
                         "finer_mesh_case", "mesh_abs_diff", "mesh_pct",
                         "smaller_step_case", "time_abs_diff", "time_pct"])
        for column, (_, units) in METRICS.items():
            for part in ("final", "peak"):
                for case, value, ref, ref_diff, mesh, mesh_diff, step, step_diff in convergence_rows(study, column, part):
                    writer.writerow([case["id"], case["values"][MESH], case["values"][STEP], case["state"],
                                     COLUMNS[column], units, "peak_abs" if part == "peak" else part, value,
                                     ref["id"], *ref_diff, mesh["id"] if mesh else None, *mesh_diff,
                                     step["id"] if step else None, *step_diff])

    atomic_write(Path(directory)/"convergence.csv", convergence_csv)


def create_study(directory, study):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Choose a new or empty study directory.")
    write_json(directory/MANIFEST, study)
    export_study(directory, study)


class BatchRunner:
    """Drive supervised solver subprocesses without blocking the GUI event loop."""

    def __init__(self, directory, retry=False):
        import fcntl

        self.directory = Path(directory).resolve()
        self.active = {}
        self.stopping = False
        self.lock = (self.directory/".run.lock").open("a")
        try:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("This study is running in another process.") from error
            self.study = load_study(self.directory)
            budget = self.study["cpu_budget"]
            if budget > available_cpus():
                raise ValueError(f"The saved CPU budget ({budget}) exceeds this computer's {available_cpus()} CPUs.")
            self.threads = int(self.study["project"]["solver"]["cpu_threads"])
            self.workers = budget // self.threads
            for case in self.study["cases"]:
                # The OS lock proves that no old workers are still using this directory.
                if case["state"] == "Running" or retry and case["state"] in ("Failed", "Cancelled", "Warning"):
                    values, identifier = case["values"], case["id"]
                    case.clear()
                    case.update(id=identifier, values=values, state="Queued")
            self.persist()
        except Exception:
            self.lock.close()
            raise

    def persist(self):
        write_json(self.directory/MANIFEST, self.study)
        export_study(self.directory, self.study)

    def launch(self, case):
        folder = self.directory/case["id"]
        folder.mkdir(exist_ok=True)
        # Remove outputs owned by this application from a previous attempt.
        for filename in ("results.npz", "metrics.json"):
            (folder/filename).unlink(missing_ok=True)
        save_project(folder/"project.chrono.json", case_project(self.study, case))
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(self.threads), OMP_THREAD_LIMIT=str(self.threads),
                   OPENBLAS_NUM_THREADS="1", CHRONO_UI_LANGUAGE="en")
        with (folder/"solver.log").open("wb") as log:
            proc = subprocess.Popen([sys.executable, "-B", "-m", "chrono_test_bench.batch", str(folder)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(self.lock.fileno(),))
        self.active[case["id"]] = proc, time.monotonic()
        case.update(state="Running", started_utc=utc())

    def collect(self, case, code, start):
        folder = self.directory/case["id"]
        case.update(wall_s=time.monotonic()-start)
        if code == 0:
            try:
                metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
                if not (folder/"results.npz").is_file():
                    raise ValueError("The result file is missing.")
                case.update(metrics)
                case["state"] = "Completed" if case["solver_status"] == "Completed" else "Warning"
                return
            except (OSError, ValueError, KeyError) as error:
                case.update(state="Failed", error=str(error))
        else:
            try:
                with (folder/"solver.log").open("rb") as log:
                    log.seek(max(0, log.seek(0, os.SEEK_END)-8192))
                    lines = log.read().decode("utf-8", errors="replace").strip().splitlines()
            except OSError:
                lines = []
            case.update(state="Failed", error=lines[-1] if lines else f"Solver exited with status {code}.")

    def tick(self):
        """Return whether any case changed since the last poll."""
        changed = False
        for case in self.study["cases"]:
            if case["id"] in self.active:
                proc, start = self.active[case["id"]]
                code = proc.poll()
                if code is not None:
                    self.collect(case, code, start)
                    del self.active[case["id"]]
                    changed = True
        for case in self.study["cases"]:
            if len(self.active) >= self.workers:
                break
            if case["state"] == "Queued" and not self.stopping:
                try:
                    self.launch(case)
                except (OSError, ValueError) as error:
                    case.update(state="Failed", error=str(error))
                changed = True
        if changed:
            self.persist()
        return changed

    @property
    def done(self):
        return not self.active and not any(case["state"] == "Queued" for case in self.study["cases"])

    def stop_after_active(self):
        self.cancel_queued()
        self.persist()

    def cancel_queued(self):
        self.stopping = True
        for case in self.study["cases"]:
            if case["state"] == "Queued":
                case["state"] = "Cancelled"

    def close(self):
        try:
            if not self.done:
                self.cancel_queued()
                for proc, _ in self.active.values():
                    proc.terminate()
                for case in self.study["cases"]:
                    if case["id"] in self.active:
                        proc, _ = self.active[case["id"]]
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        case.update(state="Cancelled", error="Stopped before the result was committed.")
                self.active.clear()
                self.persist()
        finally:
            self.lock.close()


def run_case(folder):
    from .project import load_project
    from .solver import engine_version, solve_project

    folder = Path(folder)
    result = solve_project(load_project(folder/"project.chrono.json"))
    save_results(folder/"results.npz", result)
    write_json(folder/"metrics.json", {"solver_status": result.status, "engine": engine_version(),
                                      "metrics": case_results(result.rows)})
    print(result.status, flush=True)


if __name__ == "__main__":
    run_case(sys.argv[1])
