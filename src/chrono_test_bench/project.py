"""Project files and numerical data shared by the desktop and the solver."""
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import csv
import json
import math
import os
import tempfile

import numpy as np

from .i18n import tr
from .program import program_schedule, result_stage

FORMAT = "chrono-workbench/1"
LEGACY_RESULT_FORMAT = "chrono-workbench-results/1"
RESULT_FORMAT = "chrono-workbench-results/2"
MODES = {"stretch": 'Tension', "twist": 'Torsion', "bend": 'Bending'}
CONTROLS = {"stretch": {"displacement": ('Axial displacement', "mm"), "force": ('Axial force', "N")},
            "twist": {"angle": ('End rotation', "°"), "moment": ('Torque', "N·m")},
            "bend": {"angle": ('End rotation', "°"), "force": ('Transverse force', "N"),
                     "moment": ('Bending moment', "N·m")}}
AXES = {name: sign * np.eye(3)[axis] for axis, letter in enumerate("XYZ")
        for name, sign in ((f"+{letter}", 1), (f"−{letter}", -1))}
LEGACY_COLUMNS = ("time_s", "command", "axial_mm", "transverse_mm",
                  "angle_deg", "drive_force_N", "drive_moment_Nm", "contacts")
COLUMNS = (*LEGACY_COLUMNS, "root_axial_N", "root_transverse_N", "root_moment_Nm")
METRICS = {2: ("Axial displacement", "mm"), 3: ("Transverse displacement", "mm"),
           4: ("End rotation", "°"), 5: ("Drive force", "N"), 6: ("Drive moment", "N·m"),
           8: ("Root axial reaction", "N"), 9: ("Root transverse reaction", "N"),
           10: ("Root reaction moment", "N·m")}
COMMAND_UNITS = {"angle": "deg", "displacement": "mm", "force": "N", "moment": "Nm"}


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def default_project(mode="bend", cpu_threads=1):
    return {
        "format": FORMAT, "name": tr('Rectangular cantilever'), "kind": "beam",
        "beam": {"length_mm": 300.0, "width_mm": 12.0, "height_mm": 8.0,
                 "elements": 20, "young_MPa": 2400.0, "poisson": 0.35,
                 "density": 1180.0, "damping_s": 0.002},
        "test": default_test(mode),
        "solver": {"dt_ms": 0.5, "ramp_s": 0.8, "hold_s": 0.4,
                   "samples_hz": 50.0, "gravity": False,
                   "gravity_axis": "−Z", "gravity_ms2": 9.80665,
                   "integrator": "implicit_euler", "iterations": 120, "cpu_threads": cpu_threads},
    }


def default_test(mode):
    control, target = {"stretch": ("displacement", 0.6),
                       "twist": ("angle", 24.0), "bend": ("angle", 25.0)}[mode]
    return {"mode": mode, "control": control, "target": target,
            "bend_plane": "XZ", "axial": "fixed", "preload_N": 0.0}


def run_duration(project):
    if "program" in project:
        return program_schedule(project["program"])[-1].end
    return project["solver"]["ramp_s"] + project["solver"]["hold_s"]


def atomic_write(path, write, binary=False):
    path = Path(path)
    mode = "wb" if binary else "w"
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, mode, **options) as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def number(owner, key, minimum, maximum, integer=False):
    value = owner[key]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not minimum <= value <= maximum or (integer and value != int(value))):
        raise ValueError(tr('{0} must be {1} between {2} and {3}.').format(key, tr('an integer') if integer else tr('a number'), minimum, maximum))


def enum(owner, key, options):
    if owner[key] not in options:
        raise ValueError(tr('Invalid option for {0}.').format(key))


def validate_drive(test):
    enum(test, "mode", MODES)
    enum(test, "control", CONTROLS[test["mode"]])
    enum(test, "bend_plane", ("XZ", "XY"))
    enum(test, "axial", ("fixed", "force"))
    number(test, "preload_N", 0, 1e7)
    limit = 3600 if test["control"] == "angle" else 1e8
    number(test, "target", -limit, limit)


def validate_program(program, dt, span_mm):
    steps = program["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 200:
        raise ValueError(tr("Enter between 1 and 200 program steps."))
    for index, step in enumerate(steps, 1):
        try:
            if not isinstance(step["name"], str) or not step["name"].strip() or len(step["name"]) > 80:
                raise ValueError(tr("Enter a step name of 1 to 80 characters."))
            enum(step, "transition", ("ramp", "hold"))
            number(step, "duration_s", dt, 3600)
            if step["transition"] == "ramp":
                validate_drive(step)
                if index == 1 and step["control"] == "displacement" and step["target"] <= -span_mm:
                    raise ValueError(tr("The displacement target moves the loaded end past the fixed end."))
            elif index == 1:
                raise ValueError(tr("The first step must be a ramp."))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(tr("Step {0} · {1}").format(index, error)) from error
    if "repeat" in program:
        repeat = program["repeat"]
        number(repeat, "first", 1, len(steps), integer=True)
        number(repeat, "last", repeat["first"], len(steps), integer=True)
        number(repeat, "count", 2, 1000, integer=True)
        if steps[int(repeat["first"])-1]["transition"] != "ramp":
            raise ValueError(tr("A repeat block must start with a ramp."))
        visits = len(steps) + (repeat["count"]-1) * (repeat["last"]-repeat["first"]+1)
        if visits > 5000:
            raise ValueError(tr("More than 5,000 scheduled steps. Reduce the number of repeats."))
    return program_schedule(program)


def validate_project(project):
    try:
        if project.get("format") != FORMAT:
            raise ValueError(tr('Unrecognized project format. Select a .chrono.json file saved by this workbench.'))
        if not isinstance(project["name"], str) or not project["name"].strip():
            raise ValueError(tr('Project name is required.'))
        enum(project, "kind", ("beam",))
        test, solver = project["test"], project["solver"]
        solver.setdefault("cpu_threads", 1)
        number(solver, "cpu_threads", 1, 1024, integer=True)
        validate_drive(test)
        if not isinstance(solver["gravity"], bool):
            raise ValueError(tr('Gravity must be enabled or disabled.'))
        enum(solver, "gravity_axis", AXES)
        integrators = ("implicit_euler", "hht")
        enum(solver, "integrator", integrators)
        for key, low, high in (("dt_ms", 0.001, 100), ("ramp_s", 0.00001, 3600),
                               ("hold_s", 0, 3600), ("samples_hz", 1, 200),
                               ("gravity_ms2", 0, 1000), ("iterations", 10, 2000)):
            number(solver, key, low, high, key == "iterations")
        beam = project["beam"]
        for key, low, high in (("length_mm", .01, 1e6), ("width_mm", .001, 1e5),
                               ("height_mm", .001, 1e5), ("elements", 2, 150),
                               ("young_MPa", .001, 1e7), ("poisson", -.95, .499),
                               ("density", .01, 1e6), ("damping_s", 0, 10)):
            number(beam, key, low, high, key == "elements")
        span_mm = beam["length_mm"]
        count = int(beam["elements"]) + 1
        dt = solver["dt_ms"] / 1000
        if "program" in project:
            stages = validate_program(project["program"], dt, span_mm)
            steps = sum(math.ceil((stage.end-stage.start)/dt-1e-10) for stage in stages)
            frames = 1 + len(stages) + stages[-1].end * solver["samples_hz"]
        else:
            duration = run_duration(project)
            steps, frames = duration/dt, 2 + duration * solver["samples_hz"]
            if dt > solver["ramp_s"]:
                raise ValueError(tr('Time step cannot exceed the ramp duration.'))
            if test["control"] == "displacement" and test["target"] <= -span_mm:
                raise ValueError(tr('The displacement target moves the loaded end past the fixed end.'))
        if steps > 5_000_000:
            raise ValueError(tr('More than 5 million integration steps. Shorten the test or increase the time step.'))
        if frames > 24_000:
            raise ValueError(tr('More than 24,000 result frames. Reduce the sample rate or shorten the test.'))
        if frames * count > 1_000_000:
            raise ValueError(tr('More than one million poses. Reduce the result sample rate.'))
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(tr('A required project field is missing or invalid ({0}).').format(error)) from error
    return project


def load_project(path):
    return validate_project(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def save_project(path, project):
    validate_project(project)
    atomic_write(path, lambda stream: json.dump(project, stream, indent=2,
                                                ensure_ascii=False, allow_nan=False))


def quat_rotate(q, vectors):
    t = 2 * np.cross(q[..., 1:], vectors)
    return vectors + q[..., :1] * t + np.cross(q[..., 1:], t)


def initial_pose(project):
    beam = project["beam"]
    pose = np.zeros((int(beam["elements"]) + 1, 7))
    pose[:, 0] = np.linspace(0, beam["length_mm"] / 1000, len(pose))
    pose[:, 3] = 1
    return pose


@dataclass
class Results:
    project: dict
    rows: np.ndarray
    poses: np.ndarray
    status: str = 'Completed'
    stages: list[dict] = field(default_factory=list)

    def validate(self):
        validate_project(self.project)
        count = len(initial_pose(self.project))
        if (self.rows.ndim != 2 or self.rows.shape[1] not in (len(LEGACY_COLUMNS), len(COLUMNS))
                or self.poses.shape != (len(self.rows), count, 7) or not len(self.rows)
                or not np.isfinite(self.rows).all() or not np.isfinite(self.poses).all()
                or self.rows[0, 0] < 0 or (np.diff(self.rows[:, 0]) <= 0).any()
                or not np.allclose(np.linalg.norm(self.poses[..., 3:], axis=-1), 1, atol=2e-4)):
            raise ValueError(tr('Invalid result times, samples or specimen poses.'))
        if "program" in self.project:
            plan = program_schedule(self.project["program"])
            if not isinstance(self.stages, list) or len(self.stages) > len(plan):
                raise ValueError(tr("Invalid load-program stages in result file."))
            for event, stage in zip(self.stages, plan):
                expected = dict(time_s=stage.start, step=stage.number, phase=stage.step["name"],
                                cycle=stage.cycle, cycles=stage.cycles, mode=stage.drive["mode"],
                                control=stage.drive["control"])
                if (not isinstance(event, dict) or any(event.get(key) != value for key, value in expected.items())
                        or not isinstance(event.get("span_mm"), (int, float))
                        or not math.isfinite(event["span_mm"]) or stage.start > self.rows[-1, 0]+1e-10):
                    raise ValueError(tr("Invalid load-program stages in result file."))
        return self


def save_results(path, results):
    results.validate()
    project = json.dumps(results.project, ensure_ascii=False, allow_nan=False)
    result_format = RESULT_FORMAT if results.rows.shape[1] == len(COLUMNS) else LEGACY_RESULT_FORMAT
    atomic_write(path, lambda stream: np.savez_compressed(
        stream, format=result_format, project=project, status=results.status,
        samples=results.rows, poses=results.poses,
        stages=json.dumps(results.stages, allow_nan=False)), binary=True)


def read_results(path, include_poses=True):
    try:
        with Path(path).open("rb") as stream:
            with ZipFile(stream) as archive:
                # One million poses take 56 MB in float64. Leave room for telemetry and metadata.
                if sum(item.file_size for item in archive.infolist()) > 80_000_000:
                    raise ValueError(tr('The result file exceeds the 80 MB uncompressed limit.'))
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                if not {"format", "project", "samples", "poses", "status"} <= set(data.files):
                    raise ValueError(tr('Select a results NPZ exported by the workbench.'))
                result_format = str(data["format"])
                if result_format not in (LEGACY_RESULT_FORMAT, RESULT_FORMAT):
                    raise ValueError(tr('Unsupported result file version.'))
                project = validate_project(json.loads(str(data["project"])))
                rows = data["samples"]
                columns = COLUMNS if result_format == RESULT_FORMAT else LEGACY_COLUMNS
                if (rows.ndim != 2 or rows.shape[1] != len(columns) or not len(rows)
                        or rows.dtype.kind not in "fiu" or not np.isfinite(rows).all()
                        or rows[0, 0] < 0 or (np.diff(rows[:, 0]) <= 0).any()):
                    raise ValueError(tr('Invalid result times, samples or specimen poses.'))
                if not include_poses:
                    return project, rows
                stages = json.loads(str(data["stages"])) if "stages" in data.files else []
                result = Results(project, rows, data["poses"], str(data["status"]), stages)
    except (BadZipFile, EOFError) as error:
        raise ValueError(tr('The result file is incomplete or damaged.')) from error
    return result.validate()


def load_results(path):
    return read_results(path)


def export_csv(path, results):
    results.validate()
    unit = COMMAND_UNITS[results.project["test"]["control"]]
    fields = COLUMNS[:results.rows.shape[1]]
    columns = tuple("command_"+unit if key == "command" else key for key in fields)

    def write_csv(stream):
        writer = csv.writer(stream)
        if "program" not in results.project:
            writer.writerow(columns)
            writer.writerows(results.rows)
            return
        fields_stage = ("step", "cycle", "phase", "mode", "control")
        writer.writerow((*fields, *fields_stage, "command_unit"))
        for row in results.rows:
            stage = result_stage(results.stages, row[0])
            if stage:
                writer.writerow((*row, *(stage[key] for key in fields_stage), COMMAND_UNITS[stage["control"]]))
            else:
                writer.writerow((*row, *("" for _ in range(len(fields_stage)+1))))

    atomic_write(path, write_csv)
