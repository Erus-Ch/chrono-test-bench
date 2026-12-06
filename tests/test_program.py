import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chrono_test_bench.program import program_schedule
from chrono_test_bench.program_example import cycle_example
from chrono_test_bench.project import export_csv, load_results, save_results, validate_project

try:
    from chrono_test_bench.solver import solve_project
except ImportError:
    solve_project = None


class ProgramTests(unittest.TestCase):
    def test_repeat_order_and_validation(self):
        project = validate_project(cycle_example())
        visits = program_schedule(project["program"])
        self.assertEqual([stage.number for stage in visits], [1] + [2, 3, 4, 5]*3)
        self.assertEqual([stage.cycle for stage in visits], [1] + [1]*4 + [2]*4 + [3]*4)
        project["program"]["repeat"]["first"] = 3
        with self.assertRaisesRegex(ValueError, "must start with a ramp"):
            validate_project(project)

    @unittest.skipUnless(solve_project, "PyChrono is required")
    def test_mixed_command_cycles_and_export(self):
        project = cycle_example()
        project["beam"]["elements"] = 5
        project["solver"]["dt_ms"] = .75
        result = solve_project(project)
        self.assertEqual(result.status, "Completed")
        visits = program_schedule(project["program"])
        for stage in visits:
            index = int(np.argmin(abs(result.rows[:, 0]-stage.end)))
            row = result.rows[index]
            self.assertAlmostEqual(row[0], stage.end, places=10)
            self.assertAlmostEqual(row[1], stage.drive["target"], places=9)
            self.assertAlmostEqual(row[2], .15, delta=.005)
        self.assertAlmostEqual(result.rows[-1, 4], 0., delta=.05)
        with tempfile.TemporaryDirectory() as directory:
            npz = Path(directory)/"cycle.npz"
            csv_file = Path(directory)/"cycle.csv"
            save_results(npz, result)
            loaded = load_results(npz)
            self.assertEqual(result.stages, loaded.stages)
            export_csv(csv_file, loaded)
            with csv_file.open(newline="") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual({row["command_unit"] for row in records}, {"deg", "mm"})
            self.assertEqual({row["cycle"] for row in records}, {"1", "2", "3"})
