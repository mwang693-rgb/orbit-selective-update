import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from orbit.a2_data import build_training_data
from orbit.experiment import make_panel, scores
from orbit.model import RoPEMechanisticGPT, load_weights
from orbit.train import train, masked_loss, save_atomic


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = make_panel(n=3)

    def test_anchor_and_symmetry(self):
        p = self.p
        self.assertEqual(p.x.shape, (72, 2, 32, 2))
        np.testing.assert_allclose(p.y[0], [[1.12560634, .33901390],
                                            [1.11577017, .33724618]], atol=1e-8)
        np.testing.assert_allclose(p.y[1], p.y[0] * [1, -1], atol=1e-10)
        self.assertLess(np.max(abs(p.actual[0] - 30)), .5)
        self.assertAlmostEqual(np.linalg.norm(p.y[1, 0] - p.y[1, 1]), .009993756, 8)
        # The frame at t=30 is P, t=31 is the first post-kick position.
        np.testing.assert_array_equal(p.x[:, 0, 30:], p.x[:, 1, 30:])
        np.testing.assert_array_equal(p.x[::2, :, :31], p.x[1::2, :, :31])
        self.assertTrue((np.linalg.norm(p.x[:, 0, :30] - p.x[:, 1, :30], axis=(1, 2)) > 0).all())

    def test_refine_integrator(self):
        refined = make_panel(n=3, substeps=32)
        np.testing.assert_allclose(refined.y, self.p.y, rtol=0, atol=1e-8)

    def test_oracles(self):
        p = self.p
        true = scores(p, p.y)
        self.assertTrue(np.all(true["correct_order"] == 1))
        np.testing.assert_allclose(true["gain"], 1)
        np.testing.assert_allclose(true["gap_error"], 0)
        blind = scores(p, np.repeat(p.y.mean(1, keepdims=True), 2, axis=1))
        np.testing.assert_allclose(blind["gain"], 0)
        np.testing.assert_allclose(blind["relative_error"], 1)
        np.testing.assert_allclose(blind["position_error"], blind["gap_true"]/2)
        np.testing.assert_allclose(scores(p, p.y[:, ::-1])["gain"], -1)
        np.testing.assert_allclose(scores(p, p.old)["ghost_pull"], 1)

    def test_law_collapse_only_on_large_turns(self):
        p = self.p
        pred = p.y.copy()
        pred[1::2] = pred[1::2].mean(axis=1, keepdims=True)
        m = scores(p, pred)
        np.testing.assert_allclose(m["gain"][::2], 1)
        np.testing.assert_allclose(m["gain"][1::2], 0)
        np.testing.assert_allclose(m["midpoint_error"], 0, atol=1e-12)

    def test_data_masks(self):
        for profile in ("smooth", "mixed_late", "pk005", "pk002", "pk025"):
            x, k = build_training_data(profile, 42, 32)
            self.assertEqual(x.shape, (32, 65, 2))
            self.assertTrue(np.isfinite(x).all())
            self.assertFalse((k[:, :-1] & k[:, 1:]).any())
            self.assertEqual(k.any(), profile != "smooth")
            if profile == "mixed_late":
                self.assertFalse(k[:16].any() or k[:, :26].any())
                self.assertTrue((k.sum(1) <= 1).all())


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mask_hides_kick_but_supervises_next(self):
        pred = torch.zeros(1, 32, 2)
        y = torch.zeros_like(pred)
        k = torch.zeros(1, 32, dtype=torch.bool)
        k[0, 30] = True
        y[0, 30] = 1000
        self.assertEqual(masked_loss(pred, y, k), 0)
        y[0, 31] = 1
        self.assertAlmostEqual(masked_loss(pred, y, k).item(), 1/30, 6)

    def test_restart_and_external_weights(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = dict(profile="smooth", seed=1, device=torch.device("cpu"), steps=3,
                        batch_size=4, trajectories=8, save_every=2)
            baseline, _ = train(directory=root / "baseline", **args)

            def stop_after_save(state, path):
                save_atomic(state, path)
                raise InterruptedError

            with patch("orbit.train.save_atomic", side_effect=stop_after_save):
                with self.assertRaises(InterruptedError):
                    train(directory=root / "resume", **args)
            resumed, _ = train(directory=root / "resume", **args)
            other = RoPEMechanisticGPT()
            load_weights(other, root / "resume" / "last.pt")
            for k, v in baseline.state_dict().items():
                self.assertTrue(torch.equal(v, resumed.state_dict()[k]))
                self.assertTrue(torch.equal(v, other.state_dict()[k]))

    def test_causal_attention(self):
        m = RoPEMechanisticGPT().eval()
        x = torch.randn(1, 32, 2)
        with torch.no_grad():
            before = m(x)
            x[:, -1] += 1
            after = m(x)
        self.assertTrue(torch.equal(before[:, :-1], after[:, :-1]))


if __name__ == "__main__":
    unittest.main()
