import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from chrono_test_bench.project import (COLUMNS, Results, default_project, export_csv, initial_pose,
                                       load_project, load_results, save_project, save_results,
                                       validate_project)


class ProjectTests(unittest.TestCase):
    def test_project_round_trip_and_old_cpu_default(self):
        project = default_project("stretch", cpu_threads=4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "project.chrono.json"
            save_project(path, project)
            self.assertEqual(load_project(path), project)
        del project["solver"]["cpu_threads"]
        self.assertEqual(validate_project(project)["solver"]["cpu_threads"], 1)

    def test_invalid_cpu_and_time_settings(self):
        project = default_project()
        project["solver"]["cpu_threads"] = 1.5
        with self.assertRaisesRegex(ValueError, "cpu_threads"):
            validate_project(project)
        project["solver"].update(cpu_threads=1, dt_ms=100, ramp_s=.05)
        with self.assertRaisesRegex(ValueError, "Time step"):
            validate_project(project)

    def test_results_round_trip_and_csv_units(self):
        project = default_project("bend")
        rows = np.zeros((2, len(COLUMNS)))
        rows[1, :2] = (0.1, 2.5)
        poses = np.stack([initial_pose(project)] * len(rows))
        results = Results(project, rows, poses)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            results_path, csv_path = folder / "response.npz", folder / "response.csv"
            save_results(results_path, results)
            export_csv(csv_path, results)
            recovered = load_results(results_path)
            self.assertEqual(recovered.project, project)
            np.testing.assert_array_equal(recovered.rows, rows)
            np.testing.assert_array_equal(recovered.poses, poses)
            with csv_path.open(newline="") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(table[-1]["command_deg"], "2.5")
            broken = folder / "broken.npz"
            broken.write_bytes(results_path.read_bytes()[:64])
            with self.assertRaisesRegex(ValueError, "damaged"):
                load_results(broken)

    def test_installed_module_generates_examples(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.chrono.json"
            subprocess.run([sys.executable, "-m", "chrono_test_bench", "example",
                            "twist", str(path)], cwd=directory, check=True)
            self.assertEqual(load_project(path)["test"]["mode"], "twist")


if __name__ == "__main__":
    unittest.main()
