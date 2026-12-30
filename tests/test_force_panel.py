import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from orbit.force_panel import (
    DT, EVAL_SEED, RADII, TANGENTIAL_SPEED, fit_response, make_force_panel,
    radial_difference,
)


class ForcePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = make_force_panel(n=3)

    def test_counterfactual_pairs(self):
        p = self.p
        self.assertEqual(p.x.shape, (72, 2, 32, 2))
        self.assertEqual(p.x.dtype, np.float32)
        np.testing.assert_array_equal(p.x[:, 0, -2:], p.x[:, 1, -2:])
        self.assertTrue(np.all(np.linalg.norm(p.x[:, 0, 0] - p.x[:, 1, 0], axis=1) > 0))
        for i in range(3):
            for d in (-1, 1):
                m = (p.base == i) & (p.direction == d)
                np.testing.assert_array_equal(p.radius[m], np.repeat(RADII, 2))
                np.testing.assert_array_equal(p.branch[m], np.tile([0, 1], len(RADII)))
                histories = p.x[m, :, :-1]
                self.assertTrue(np.all(histories == histories[0]))
        self.assertTrue(np.all((p.speed >= 1.05) & (p.speed <= 1.10)))
        self.assertLess(p.actual[p.branch == 0].max(), 37.)
        self.assertGreater(p.actual[p.branch == 1].min(), 143.)

    def test_hooke_solution_and_refined_newton(self):
        p = self.p
        point, q = p.x[:, 0, -2:].astype(float).transpose(1, 0, 2)
        # Exact solution of x'' = -x, sampled at dt.
        np.testing.assert_allclose(p.y[:, 1], 2 * np.cos(DT) * q - point,
                                   rtol=0, atol=2e-7)
        tangential = (point[:, 0] * q[:, 1] - point[:, 1] * q[:, 0]) / np.sin(DT)
        np.testing.assert_allclose(tangential, TANGENTIAL_SPEED * p.direction * (1-2*p.branch),
                                   rtol=0, atol=1e-6)
        fine = make_force_panel(n=3, substeps=32)
        np.testing.assert_allclose(fine.y, p.y, atol=1e-8, rtol=0)
        d = radial_difference(p, p.y)
        self.assertTrue(np.all(d[p.radius < 1] < 0))
        self.assertTrue(np.all(d[p.radius > 1] > 0))
        np.testing.assert_allclose(d[::2], d[1::2], rtol=0, atol=1e-10)

    def test_disjoint_calibration_grid(self):
        p = self.p
        grid = (.90, .94, .98, 1.02, 1.06, 1.10)
        cal = make_force_panel(n=3, seed=EVAL_SEED + 1, radii=grid)
        np.testing.assert_array_equal(np.unique(cal.radius), grid)
        self.assertFalse(np.intersect1d(cal.radius, p.radius).size)
        self.assertFalse(np.intersect1d(cal.speed, p.speed).size)
        a = {tuple(row) for row in cal.x[:, 0, -2]}
        b = {tuple(row) for row in p.x[:, 0, -2]}
        self.assertTrue(a.isdisjoint(b))
        np.testing.assert_array_equal(p.x, make_force_panel(n=3).x)

    def test_filters_and_leakage_fail_closed(self):
        p = self.p
        with self.assertRaises(ValueError):
            make_force_panel(n=0)
        with self.assertRaises(ValueError):
            make_force_panel(n=1, radii=(.88, .88, 1.12))
        with patch("orbit.force_panel._allowed", side_effect=lambda r, v, law: law == 1):
            with self.assertRaisesRegex(ValueError, "full-360"):
                make_force_panel(n=1)
        for time in (-1, -2, -4):
            x = p.x.copy()
            x[0, 0, time, 1] += .02
            with self.assertRaises(ValueError):
                replace(p, x=x).check()

    def test_fit_distinguishes_constant_bias_from_physical_response(self):
        p = self.p
        truth = radial_difference(p, p.y)
        oracle = fit_response(truth, truth)
        self.assertEqual(oracle, dict(alpha=0., beta=1., mae=0., r2=1., sign_accuracy=1.))
        blind = radial_difference(p, p.y * 0)
        result = fit_response(truth, blind)
        self.assertEqual(result["beta"], 0.)
        self.assertEqual(result["sign_accuracy"], 0.)
        self.assertEqual(result["r2"], 0.)
        self.assertAlmostEqual(result["mae"], np.mean(np.abs(truth)))
        pred = np.zeros_like(p.y)
        pred[:, 1] = -.01 * p.radial * DT**2
        offset = fit_response(truth, radial_difference(p, pred))
        self.assertAlmostEqual(offset["alpha"], .01)
        self.assertEqual(offset["beta"], 0.)
        self.assertEqual(offset["sign_accuracy"], .5)
        affine = fit_response(truth, .4*truth + .02)
        self.assertAlmostEqual(affine["alpha"], .02)
        self.assertAlmostEqual(affine["beta"], .4)
        self.assertAlmostEqual(affine["r2"], 1.)
        swap = fit_response(truth, radial_difference(p, p.y[:, ::-1]))
        self.assertAlmostEqual(swap["beta"], -1.)
        self.assertEqual(swap["sign_accuracy"], 0.)

    def test_invalid_metric_inputs(self):
        for x, y in (([1., 2.], [1.]), ([0., 0.], [1., 2.]), ([0., 1.], [np.nan, 1.])):
            with self.assertRaises(ValueError):
                fit_response(x, y)
        with self.assertRaises(ValueError):
            radial_difference(self.p, self.p.y[:, 0])


if __name__ == "__main__":
    unittest.main()
