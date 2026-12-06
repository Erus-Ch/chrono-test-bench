"""Editable load steps and their execution schedule."""
from bisect import bisect_left
from dataclasses import dataclass
import math

from .i18n import tr


@dataclass(frozen=True)
class Stage:
    number: int
    cycle: int
    cycles: int
    start: float
    end: float
    step: dict
    drive: dict


def make_program(project):
    test, solver = project["test"], project["solver"]
    steps = []

    def ramp(name, duration, mode, control, target, axial="fixed", force=0., plane="XZ"):
        steps.append(dict(name=tr(name), transition="ramp", duration_s=duration,
                          mode=mode, control=control, target=target,
                          axial=axial, preload_N=force, bend_plane=plane))

    def hold(name, duration):
        if duration > 0:
            steps.append(dict(name=tr(name), transition="hold", duration_s=duration))

    ramp("Loading ramp", solver["ramp_s"], test["mode"], test["control"],
         test["target"], test["axial"], test["preload_N"], test["bend_plane"])
    hold("Hold", solver["hold_s"])
    return {"steps": steps}


def program_schedule(program):
    steps = program["steps"]
    repeat = program.get("repeat")
    first, last, count = (tuple(int(repeat[key]) for key in ("first", "last", "count"))
                          if repeat else (len(steps)+1, len(steps), 1))
    visits = [(i, 1, 1) for i in range(1, first)]
    visits.extend((i, cycle, count) for cycle in range(1, count+1)
                  for i in range(first, last+1))
    visits.extend((i, 1, 1) for i in range(last+1, len(steps)+1))
    stages = []
    start = 0.
    for i, cycle, cycles in visits:
        step = steps[i-1]
        if step["transition"] == "ramp":
            drive = step
        end = math.fsum((start, step["duration_s"]))
        stages.append(Stage(i, cycle, cycles, start, end, step, drive))
        start = end
    return stages


def result_stage(stages, time):
    if stages:
        # A shared boundary frame was taken under the preceding fixture.
        index = bisect_left(stages, time - 1e-10, key=lambda event: event["time_s"])
        return stages[max(0, index-1)]
    return None
