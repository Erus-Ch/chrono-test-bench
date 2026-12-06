"""Generic beam program used by the desktop and command line."""
from .i18n import tr
from .program import make_program
from .project import default_project


def cycle_example(cpu_threads=1):
    project = default_project("twist", cpu_threads=cpu_threads)
    project["name"] = tr("Rectangular beam · Cyclic torsion")
    project["test"]["target"] = 8.
    project["solver"].update(ramp_s=.25, hold_s=.10)
    positive, dwell = make_program(project)["steps"]
    positive["name"] = tr("Forward torsion")
    tension = dict(positive, name=tr("Axial displacement"), mode="stretch",
                   control="displacement", target=.15)
    negative = dict(positive, name=tr("Reverse torsion"), target=-8.)
    zero = dict(positive, name=tr("Return to zero"), target=0.)
    project["program"] = {"steps": [tension, positive, dwell, negative, zero],
                          "repeat": {"first": 2, "last": 5, "count": 3}}
    return project
