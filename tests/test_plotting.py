import unittest

import numpy as np

from chrono_test_bench.plotting import AxisView, prepare_curve


class PlotTests(unittest.TestCase):
    def test_manual_limits_keep_display_units(self):
        self.assertEqual(AxisView().limits, None)
        self.assertEqual(AxisView("linear", (-3, 7)).limits, (-3, 7))
        self.assertEqual(AxisView("log", (.01, 100)).limits, (.01, 100))
        for bounds in ((1, 1), (3, 2), (np.nan, 10), (-10, np.inf)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                AxisView("linear", bounds)
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            AxisView("log", (0, 10))

    def test_log_axis_masks_nonpositive_samples_without_joining_gaps(self):
        x = np.array([0., 1., 2., 3., 4.])
        y = np.array([1., 2., -3., 4., 0.])
        px, py, hidden = prepare_curve(x, y, ("log", "log"))
        np.testing.assert_equal(px, [np.nan, 1., np.nan, 3., np.nan])
        np.testing.assert_equal(py, [np.nan, 2., np.nan, 4., np.nan])
        self.assertEqual(hidden, 3)
        np.testing.assert_array_equal(y, [1., 2., -3., 4., 0.])

    def test_signed_data_stays_signed_on_linear_axes(self):
        x, y, hidden = prepare_curve([0., 1., 2.], [-3., 0., 7.], ("linear", "linear"))
        np.testing.assert_equal(x, [0., 1., 2.])
        np.testing.assert_equal(y, [-3., 0., 7.])
        self.assertEqual(hidden, 0)
