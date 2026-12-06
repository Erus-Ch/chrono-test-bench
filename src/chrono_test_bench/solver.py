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
from .program import program_schedule
from .project import AXES, Results, available_cpus, initial_pose, run_duration, validate_project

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
        self.program = program_schedule(project["program"]) if "program" in project else []
        self.active_stage = None
        self.motor = self.guide = None
        self.set_directions()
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
        self.initial_rotation = ch.ChQuaterniond(*self.start[-1, 3:])
        if self.program:
            self.begin_stage(self.program[0])
        else:
            self.make_fixture()
            self.system.Setup()

    def set_directions(self):
        ref = np.eye(3)[2 if self.test["bend_plane"] == "XZ" else 1]
        if abs(self.axis @ ref) > .99:
            ref = np.eye(3)[np.argmin(np.abs(self.axis))]
        self.transverse = unit(ref - (self.axis @ ref) * self.axis)
        self.bend_axis = np.cross(self.axis, self.transverse)
        self.direction = self.bend_axis if self.test["mode"] == "bend" else self.axis
        self.force_direction = self.transverse if self.test["mode"] == "bend" else self.axis

    @staticmethod
    def fixture_key(drive):
        mode = drive["mode"]
        return (mode, drive["control"], drive["axial"] if mode == "twist" else None,
                drive["bend_plane"] if mode == "bend" else None)

    @staticmethod
    def independent_force(drive):
        if drive["mode"] == "bend" or drive["mode"] == "twist" and drive["axial"] == "force":
            return drive["preload_N"]
        return 0.

    def begin_stage(self, stage):
        previous = self.active_stage
        self.active_stage = stage
        continuous = previous is not None and self.fixture_key(previous.drive) == self.fixture_key(stage.drive)
        prior_command = self.command.GetVal(stage.start) if continuous else 0.
        prior_axial = self.stage_axial_target if continuous else 0.
        self.test = stage.drive
        self.set_directions()
        target = self.to_si(self.test["target"])
        duration = stage.end-stage.start
        if self.test["control"] == "displacement":
            if not continuous:
                self.displacement_span = self.current_span()
            if target <= -self.displacement_span:
                message = tr("The displacement target moves the loaded end past the fixed end.")
                raise ValueError(tr("Step {0} · {1}").format(stage.number, message))
        self.stage_axial_target = self.independent_force(self.test)
        self.stage_axial_start = prior_axial
        if stage.step["transition"] == "hold":
            self.command = ch.ChFunctionConst(target)
            self.stage_axial_ramp = ch.ChFunctionConst(0.)
        else:
            sequence = ch.ChFunctionSequence()
            if stage.start:
                sequence.InsertFunct(ch.ChFunctionConst(prior_command), stage.start)
            sequence.InsertFunct(ch.ChFunctionPoly345(target-prior_command, duration), duration, 1., True)
            sequence.InsertFunct(ch.ChFunctionConst(target), self.settings["dt_ms"]/1000)
            self.command = sequence
            self.stage_axial_ramp = ch.ChFunctionPoly345(self.stage_axial_target-prior_axial, duration)
        if not continuous:
            for link in (self.motor, self.guide):
                if link is not None:
                    self.system.RemoveLink(link)
            self.motor = self.guide = None
            self.initial_rotation = ch.ChQuaterniond(*pose(self.tip)[3:])
            self.make_fixture()
            self.system.Setup()
        elif self.motor is not None:
            self.motor.SetMotorFunction(self.command)

    def current_span(self):
        return float((array(self.tip.GetPos())-array(self.base.GetPos())) @ self.axis)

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
        # Keep the owner of the indexed SWIG node handles for the simulation's lifetime.
        # Indexing avoids the C++ iterator's exhaustion exception on Apple Silicon.
        self.beam_nodes = fea.vector_ChNodeFEAxyzrot(builder.GetLastBeamNodes())
        self.nodes = [self.beam_nodes[index] for index in range(len(self.beam_nodes))]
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

    def step_times(self, dt, duration):
        start = 0.
        boundaries = ((stage, stage.end) for stage in self.program) if self.program else ((None, duration),)
        for stage, end in boundaries:
            count = math.ceil((end-start)/dt-1e-10)
            for i in range(1, count+1):
                yield stage, end if i == count else start+i*dt
            start = end

    def run(self, emit, checkpoint=lambda: True, on_stage=None):
        def stage_event(stage):
            if on_stage is not None:
                on_stage(dict(time_s=stage.start, phase=stage.step["name"], span_mm=self.current_span()*1000,
                              step=stage.number, cycle=stage.cycle, cycles=stage.cycles,
                              mode=stage.drive["mode"], control=stage.drive["control"]))

        dt = self.settings["dt_ms"]/1000
        duration = run_duration(self.project)
        hz = self.settings["samples_hz"]
        ramp = self.program[0].end if self.program else self.settings["ramp_s"]
        fraction = ch.ChFunctionPoly345(1., ramp)
        last_sample, next_sample = 0., 1/hz
        snapshot = self.sample(0.)
        emit(*snapshot)
        if self.active_stage:
            stage_event(self.active_stage)
        for stage, time in self.step_times(dt, duration):
            previous_time = self.system.GetChTime()
            if not checkpoint():
                if previous_time > last_sample + 1e-12:
                    emit(*self.sample(previous_time))
                return 'Stopped'
            if stage and stage is not self.active_stage:
                self.begin_stage(stage)
                stage_event(stage)
            load_fraction = fraction.GetVal(time)
            self.system.SetGravitationalAcceleration(V(*(load_fraction*self.gravity)))
            commanded = self.command.GetVal(time)
            load_mode = self.test["control"]
            if stage:
                axial = self.stage_axial_start + self.stage_axial_ramp.GetVal(time-stage.start)
            else:
                axial = self.independent_force(self.test)*load_fraction
            force = axial*self.axis
            if load_mode == "force":
                force += commanded*self.force_direction
            for body, accumulator in self.accumulators:
                body.EmptyAccumulator(accumulator)
                if load_mode == "moment":
                    body.AccumulateTorque(accumulator, V(*(commanded*self.direction)), False)
                body.AccumulateForce(accumulator, V(*force), body.GetPos(), False)
            step_ok = self.system.DoStepDynamics(time-previous_time)
            if step_ok is not None and not step_ok:
                raise RuntimeError(tr('Chrono integration failed at t = {0:.5f} s.').format(time))
            sample_due = time+1e-12 >= next_sample or time == duration or stage and time == stage.end
            if sample_due:
                snapshot = self.sample(time)
                emit(*snapshot)
                last_sample = time
                next_sample = (math.floor(time*hz + 1e-10) + 1)/hz
        row, _ = snapshot
        if load_mode in ("angle", "displacement"):
            measured = row[4] if load_mode == "angle" else self.from_si(self.motor.GetMotorPos())
            tolerance = (0.25 if load_mode == "angle" else 0.02) + .02*abs(row[1])
            if abs(measured-row[1]) > tolerance:
                return tr('Completed with tracking error: {0:.4g}').format(abs(measured - row[1]))
        return 'Completed'


def solve_project(project):
    simulation = Simulation(project)
    rows, poses, stages = [], [], []

    def record(row, pose):
        rows.append(row)
        poses.append(pose)

    status = simulation.run(record, on_stage=stages.append)
    return Results(simulation.project, np.asarray(rows), np.asarray(poses), status, stages)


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
        status = sim.run(lambda row, states: send("sample", row=row, pose=states.tolist()),
                         checkpoint, lambda stage: send("stage", **stage))
        send("finished", status=status)
        return 0
    except Exception as error:
        send("error", message=str(error))
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(worker())
