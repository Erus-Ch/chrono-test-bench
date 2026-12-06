"""PyChrono dynamics worker and newline-delimited progress protocol."""
import copy
import json
import math
import os
import sys
import threading
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pychrono as ch

from .i18n import tr
from .project import AXES, Results, available_cpus, initial_pose, validate_project

V = ch.ChVector3d


def engine_version():
    try:
        return version("pychrono")
    except PackageNotFoundError:
        for record in (Path(sys.prefix) / "conda-meta").glob("pychrono-*.json"):
            try:
                metadata = json.loads(record.read_text(encoding="utf-8"))
                if metadata.get("name") == "pychrono":
                    return metadata["version"]
            except (AttributeError, KeyError, OSError, ValueError):
                continue
        return tr('Connected')


def unit(vector):
    return vector / np.linalg.norm(vector)


def array(vector):
    return np.array((vector.x, vector.y, vector.z))


def pose(node):
    p, q = node.GetPos(), node.GetRot()
    return (p.x, p.y, p.z, q.e0, q.e1, q.e2, q.e3)


def align_z(axis):
    z = np.array((0., 0., 1.))
    direction = np.cross(z, axis)
    norm = np.linalg.norm(direction)
    rotation = ch.ChQuaterniond()
    if norm > 1e-10:
        rotation.SetFromAngleAxis(math.atan2(norm, axis[2]), V(*(direction / norm)))
    elif axis[2] < 0:
        rotation.SetFromAngleX(math.pi)
    return rotation


class Simulation:
    def __init__(self, project):
        self.project = validate_project(copy.deepcopy(project))
        self.test = self.project["test"]
        self.settings = self.project["solver"]
        threads = int(self.settings["cpu_threads"])
        if threads > available_cpus():
            raise ValueError(tr('This computer allows {0} CPU threads. Adjust CPU threads in Settings.')
                             .format(available_cpus()))
        self.start = initial_pose(project)
        self.axis = unit(self.start[-1, :3] - self.start[0, :3])
        ref = np.eye(3)[2 if self.test["bend_plane"] == "XZ" else 1]
        if abs(self.axis @ ref) > .99:
            ref = np.eye(3)[np.argmin(np.abs(self.axis))]
        self.transverse = unit(ref - (self.axis @ ref) * self.axis)
        self.bend_axis = np.cross(self.axis, self.transverse)
        self.direction = self.bend_axis if self.test["mode"] == "bend" else self.axis
        self.force_direction = self.transverse if self.test["mode"] == "bend" else self.axis
        self.motor = None
        self.command = ch.ChFunctionPoly345(self.to_si(self.test["target"]), self.settings["ramp_s"])
        self.setup_beam()
        self.system.SetNumThreads(threads, threads, threads)
        if self.settings["integrator"] == "hht":
            self.system.SetTimestepperType(ch.ChTimestepper.Type_HHT)
        else:
            self.system.SetTimestepperType(ch.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
        self.gravity = (AXES[self.settings["gravity_axis"]] * self.settings["gravity_ms2"]
                        if self.settings["gravity"] else np.zeros(3))
        self.system.SetGravitationalAcceleration(V(0, 0, 0))
        self.make_fixture()
        self.initial_rotation = ch.ChQuaterniond(*self.start[-1, 3:])
        self.system.Setup()

    def to_si(self, value):
        if self.test["control"] == "angle":
            return math.radians(value)
        if self.test["control"] == "displacement":
            return value / 1000
        return value

    def from_si(self, value):
        return value / self.to_si(1)

    def setup_beam(self):
        from pychrono import fea

        beam = self.project["beam"]
        self.system = ch.ChSystemSMC()
        self.system.SetSolver(ch.ChSolverSparseLU())
        self.mesh = fea.ChMesh()
        section = fea.ChBeamSectionEulerAdvanced()
        section.SetAsRectangularSection(beam["width_mm"]/1000, beam["height_mm"]/1000)
        section.SetYoungModulus(beam["young_MPa"]*1e6)
        section.SetShearModulusFromPoisson(beam["poisson"])
        section.SetDensity(beam["density"])
        section.SetRayleighDampingBeta(beam["damping_s"])
        builder = fea.ChBuilderBeamEuler()
        builder.BuildBeam(self.mesh, section, int(beam["elements"]),
                          V(0, 0, 0), V(beam["length_mm"]/1000, 0, 0), V(0, 1, 0))
        self.nodes = list(builder.GetLastBeamNodes())
        self.mesh.SetAutomaticGravity(self.settings["gravity"])
        self.system.Add(self.mesh)
        self.base = ch.ChBody()
        self.base.SetFixed(True)
        self.system.AddBody(self.base)
        self.clamp = ch.ChLinkMateFix()
        self.clamp.Initialize(self.nodes[0], self.base, ch.ChFramed(self.nodes[0].GetPos()))
        self.system.AddLink(self.clamp)
        self.tip = ch.ChBody()
        # A lightweight end fixture transfers wrench and motion to the end node.
        end_mass = beam["density"] * beam["length_mm"] * beam["width_mm"] * beam["height_mm"]
        end_mass *= 1e-9 / (100 * beam["elements"])
        self.tip.SetMass(end_mass)
        self.tip.SetInertiaXX(V(*([max(1e-15, end_mass * 1e-4)] * 3)))
        self.tip.SetPos(V(*self.start[-1, :3]))
        self.system.AddBody(self.tip)
        self.coupling = ch.ChLinkMateFix()
        self.coupling.Initialize(self.nodes[-1], self.tip, ch.ChFramed(self.tip.GetPos()))
        self.system.AddLink(self.coupling)
        self.accumulators = [(self.tip, self.tip.AddAccumulator())]

    def make_fixture(self):
        mode, control = self.test["mode"], self.test["control"]
        fixed_axial = self.test["axial"] == "fixed"
        frame = ch.ChFramed(self.tip.GetPos(), align_z(self.direction))
        if control == "displacement":
            self.motor = ch.ChLinkMotorLinearPosition()
            self.motor.Initialize(self.tip, self.base, frame)
            self.motor.SetGuideConstraint(True, True, True, True, True)
        elif control == "angle":
            self.motor = ch.ChLinkMotorRotationAngle()
            self.motor.Initialize(self.tip, self.base, frame)
            guided = mode == "twist"
            self.motor.SetSpindleConstraint(guided, guided, guided and fixed_axial, True, True)
        elif mode != "bend":
            is_stretch = mode == "stretch"
            self.guide = ch.ChLinkMateGeneric(True, True, not is_stretch and fixed_axial,
                                            True, True, is_stretch)
            self.guide.Initialize(self.tip, self.base, frame)
            self.system.AddLink(self.guide)
        if self.motor is not None:
            self.motor.SetMotorFunction(self.command)
            self.system.AddLink(self.motor)

    def sample(self, time):
        states = np.asarray([pose(node) for node in self.nodes])
        shift = states[-1, :3] - self.start[-1, :3]
        move, angle, force, moment = self.command.GetVal(time), 0., 0., 0.
        rotation = self.tip.GetRot() * self.initial_rotation.GetConjugate()
        signed = array(rotation.GetVector()) @ self.direction
        if self.test["mode"] != "stretch":
            angle = math.degrees(2*math.atan2(signed, rotation.e0))
            angle = (angle + 180) % 360 - 180
        control = self.test["control"]
        if control == "displacement":
            force = self.motor.GetMotorForce()
        elif control == "angle":
            angle = math.degrees(self.motor.GetMotorAngle())
            moment = self.motor.GetMotorTorque()
        elif control == "force":
            force = move
        else:
            moment = move
        reaction = self.clamp.GetReaction1()
        clamp_rotation = self.clamp.GetFrame1Abs().GetRot()
        root_force = array(clamp_rotation.Rotate(reaction.force))
        root_moment = array(clamp_rotation.Rotate(reaction.torque))
        row = [time, self.from_si(move), 1000 * (shift @ self.axis),
               1000 * (shift @ self.transverse), angle, force, moment,
               0, root_force @ self.axis, root_force @ self.transverse, root_moment @ self.direction]
        if not np.isfinite(states).all() or not np.isfinite(row).all():
            raise RuntimeError(tr('The solution became nonfinite at t = {0:.5f} s.').format(time))
        return row, states

    def run(self, emit, checkpoint=lambda: True):
        dt = self.settings["dt_ms"]/1000
        duration = self.settings["ramp_s"] + self.settings["hold_s"]
        hz = self.settings["samples_hz"]
        direction, load_mode = self.force_direction, self.test["control"]
        is_force, is_moment = load_mode == "force", load_mode == "moment"
        use_preload = (self.test["mode"] == "bend" or
                       (self.test["mode"] == "twist" and self.test["axial"] == "force"))
        fraction = ch.ChFunctionPoly345(1., self.settings["ramp_s"])
        last_sample, next_sample = 0., 1/hz
        zero = self.sample(0.)
        emit(*zero)
        steps = math.ceil(duration / dt - 1e-10)
        for index in range(1, steps + 1):
            if not checkpoint():
                time = self.system.GetChTime()
                if time > last_sample + 1e-12:
                    snapshot = self.sample(time)
                    emit(*snapshot)
                return 'Stopped'
            previous_time = self.system.GetChTime()
            time = min(index * dt, duration)
            load_fraction = fraction.GetVal(time)
            self.system.SetGravitationalAcceleration(V(*(load_fraction * self.gravity)))
            commanded = self.command.GetVal(time)
            for body, accumulator in self.accumulators:
                body.EmptyAccumulator(accumulator)
                force = np.zeros(3)
                if body is self.tip:
                    if use_preload:
                        force += self.axis * self.test["preload_N"] * load_fraction
                    if is_force:
                        force += commanded * direction
                    if is_moment:
                        body.AccumulateTorque(accumulator, V(*(commanded * self.direction)), False)
                body.AccumulateForce(accumulator, V(*force), body.GetPos(), False)
            step_ok = self.system.DoStepDynamics(time-previous_time)
            if step_ok is not None and not step_ok:
                raise RuntimeError(tr('Chrono integration failed at t = {0:.5f} s.').format(time))
            sample_due = time + 1e-12 >= next_sample or index == steps
            if sample_due:
                snapshot = self.sample(time)
                emit(*snapshot)
                last_sample = time
                next_sample = (math.floor(time*hz + 1e-10) + 1)/hz
        row, _ = snapshot
        if load_mode in ("angle", "displacement"):
            measured = row[4 if load_mode == "angle" else 2]
            tolerance = (0.25 if load_mode == "angle" else 0.02) + .02*abs(row[1])
            if abs(measured-row[1]) > tolerance:
                return tr('Completed with tracking error: {0:.4g}').format(abs(measured - row[1]))
        return 'Completed'


def solve_project(project):
    simulation = Simulation(project)
    rows, poses = [], []

    def record(row, pose):
        rows.append(row)
        poses.append(pose)

    status = simulation.run(record)
    return Results(simulation.project, np.asarray(rows), np.asarray(poses), status)


def worker():
    def send(event, **values):
        print(json.dumps({"event": event, **values}, separators=(",", ":"), allow_nan=False), flush=True)

    try:
        commands = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
        project = json.loads(commands.readline())
        pause = threading.Event()
        pause.set()
        stopped = threading.Event()

        def controls():
            for line in commands:
                command = line.strip()
                if command == b"stop":
                    stopped.set()
                if command == b"pause":
                    pause.clear()
                else:
                    pause.set()
            stopped.set()
            pause.set()

        threading.Thread(target=controls, daemon=True).start()

        def checkpoint():
            pause.wait()
            return not stopped.is_set()

        sim = Simulation(project)
        send("ready", version=engine_version(), threads=sim.system.GetNumThreadsChrono())
        status = sim.run(lambda row, states: send("sample", row=row, pose=states.tolist()), checkpoint)
        send("finished", status=status)
        return 0
    except Exception as error:
        send("error", message=str(error))
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(worker())
