import importlib.util
import math
import unittest

import numpy as np

from chrono_test_bench.project import default_project

HAS_CHRONO = importlib.util.find_spec("pychrono") is not None


@unittest.skipUnless(HAS_CHRONO, "PyChrono is installed separately")
class SolverTests(unittest.TestCase):
    def solve(self, mode, **settings):
        from chrono_test_bench.solver import Simulation

        project = default_project(mode)
        project["test"].update(settings)
        rows = []
        status = Simulation(project).run(lambda row, _: rows.append(row))
        self.assertEqual(status, "Completed")
        return np.asarray(rows)

    def test_axial_stiffness(self):
        response = self.solve("stretch")
        self.assertAlmostEqual(response[-1, 2], 0.6, places=6)
        expected = 2.4e9 * .012 * .008 * .0006 / .3
        self.assertAlmostEqual(response[-1, 5], expected, places=5)

    def test_prescribed_torsion(self):
        response = self.solve("twist", target=12)
        self.assertAlmostEqual(response[-1, 4], 12.0, places=5)
        self.assertGreater(response[-1, 6], 0)

    def test_pure_bending(self):
        response = self.solve("bend", control="moment", target=.6)
        second_moment = .012 * .008**3 / 12
        angle = math.degrees(.6 * .3 / (2.4e9 * second_moment))
        self.assertAlmostEqual(response[-1, 4], angle, delta=.02)

    def test_bending_reaction_at_clamp(self):
        response = self.solve("bend", control="force", target=.5)
        self.assertAlmostEqual(response[-1, 5], +.5, places=6)
        self.assertAlmostEqual(response[-1, 9], -.5, places=6)
        self.assertAlmostEqual(response[-1, 10], -.15, delta=2e-5)

    def test_noncommensurate_sampling_does_not_drift(self):
        from chrono_test_bench.solver import Simulation

        project = default_project("stretch")
        project["solver"].update(dt_ms=2., ramp_s=.10, hold_s=.055, samples_hz=43.)
        samples = []
        Simulation(project).run(lambda row, _: samples.append(row[0]))
        expected = np.arange(1, 7)/43
        self.assertEqual(len(samples), len(expected)+2)
        self.assertTrue(np.all(np.asarray(samples[1:-1])-expected <= .002 + 1e-12))
        self.assertAlmostEqual(samples[-1], .155)


if __name__ == "__main__":
    unittest.main()
