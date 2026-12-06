import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from chrono_test_bench.batch import (DEFAULT_GRID, MESH, STEP, BatchRunner, beam_example, case_project,
                                     compare_values, convergence_reference, convergence_rows, create_study,
                                     load_study, make_study, values_from_text)


class BatchTests(unittest.TestCase):
    def test_cross_product_and_validation(self):
        study = make_study(beam_example(), DEFAULT_GRID, 1, convergence=True)
        self.assertEqual(len(study["cases"]), 9)
        self.assertEqual(convergence_reference(study)["values"], {MESH: 40, STEP: .25})
        self.assertEqual(case_project(study, study["cases"][0])["solver"]["dt_ms"], 1)
        self.assertEqual(study["project"]["beam"]["elements"], 20)
        self.assertEqual(values_from_text("1, 0.5， 0.25"), [1, .5, .25])
        with self.assertRaisesRegex(ValueError, "distinct"):
            make_study(beam_example(), {"test.target": [1, 1]}, 1)
        with self.assertRaisesRegex(ValueError, "case-002"):
            make_study(beam_example(), {MESH: [10, 2.5]}, 1)
        with self.assertRaisesRegex(ValueError, "budget"):
            make_study(beam_example(cpu_threads=2), DEFAULT_GRID, 1, convergence=True)

    def test_isolated_mesh_and_step_references(self):
        study = make_study(beam_example(), DEFAULT_GRID, 1, convergence=True)
        for case in study["cases"]:
            mesh, step = case["values"][MESH], case["values"][STEP]
            case.update(state="Completed", metrics={"transverse_mm": {"final": 3+1/mesh+step/10}})
        first = convergence_rows(study, 3, "final")[0]
        self.assertEqual(first[2]["values"], {MESH: 40, STEP: .25})
        self.assertEqual(first[4]["values"], {MESH: 20, STEP: 1})
        self.assertEqual(first[6]["values"], {MESH: 10, STEP: .5})
        self.assertAlmostEqual(first[5][0], .05)
        self.assertAlmostEqual(first[7][0], .05)
        study["cases"][-1]["state"] = "Warning"
        self.assertEqual(convergence_rows(study, 3, "final")[0][3], (None, None))
        self.assertEqual(compare_values(2, 0), (2, None))

    def test_manifest_retry_and_case_failure(self):
        study = make_study(beam_example(), {"test.target": [.3, .5]}, 1)
        study["cases"][0].update(state="Completed", wall_s=1)
        study["cases"][1].update(state="Failed", error="initial failure")
        with TemporaryDirectory() as directory:
            create_study(directory, study)
            runner = BatchRunner(directory, retry=True)
            try:
                with self.assertRaisesRegex(ValueError, "another process"):
                    BatchRunner(directory)
                self.assertEqual([case["state"] for case in runner.study["cases"]], ["Completed", "Queued"])
                with patch.object(runner, "launch", side_effect=OSError("staged failure")):
                    self.assertTrue(runner.tick())
                self.assertTrue(runner.done)
                self.assertEqual(load_study(directory)["cases"][1]["error"], "staged failure")
                with (Path(directory)/"summary.csv").open(newline="") as stream:
                    self.assertEqual([row["state"] for row in csv.DictReader(stream)], ["Completed", "Failed"])
            finally:
                runner.close()
