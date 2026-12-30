from types import SimpleNamespace
import unittest

import numpy as np
import torch

from orbit.decoding import extract, probe_scores
from orbit.model import RoPEMechanisticGPT


def fixture(offset, n=8):
    """A full grid of prefixes. The law signal reverses between P and Q."""
    base, direction, ri, branch = np.indices((n, 2, 2, 2)).reshape(4, -1)
    x = np.zeros((len(base), 2, 32, 2), dtype=np.float32)
    x[:, :, -2, 0] = (base + offset)[:, None]
    x[:, :, -1, 1] = branch[:, None]
    panel = SimpleNamespace(x=x, base=base, direction=1 - 2*direction,
                            radius=.94 + .12*ri, branch=branch)
    h = np.zeros((len(base), 2, 2, 2, 3))
    h[:, :, 0, 0, 0] = [-1, 1]
    h[:, :, 0, 1, 0] = [1, -1]
    return panel, h


class DecodingTests(unittest.TestCase):
    def test_captures_post_block_states_without_altering_model(self):
        torch.set_num_threads(2)
        model = RoPEMechanisticGPT().train()
        x = np.random.default_rng(3).normal(size=(4, 2, 32, 2)).astype(np.float32)
        x[:, 1, :-1] = x[:, 0, :-1]
        pred, states = extract(model, x, "cpu", batch_size=3)
        self.assertTrue(model.training)
        self.assertFalse(any(b._forward_hooks for b in model.blocks))
        self.assertEqual(states.shape, (4, 2, 4, 2, 64))
        with torch.no_grad():
            h = model.input_emb(torch.from_numpy(x.reshape(-1, 32, 2)))
            for index, block in enumerate(model.blocks):
                h = block(h)
                expected = h[:, -2:].numpy().reshape(4, 2, 2, 64)
                np.testing.assert_allclose(states[:, :, index], expected, atol=2e-6, rtol=1e-5)
            expected = model.head(model.ln_f(h))[:, -1].numpy().reshape(4, 2, 2)
        np.testing.assert_allclose(pred, expected, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(states[:, 0, :, 0], states[:, 1, :, 0], atol=2e-6, rtol=1e-5)

    def test_refit_and_transfer_differ_and_p_is_deduplicated(self):
        a, ha = fixture(0)
        b, hb = fixture(20, 4)
        rows = probe_scores(a, ha, b, hb)
        self.assertEqual(rows, probe_scores(a, ha, b, hb))
        self.assertEqual(len(rows), 14)
        for row in rows:
            if row["layer"] == 2:
                # Every representation in this layer is identical.
                for k in ("accuracy", "control_accuracy", "pair_rank", "control_pair_rank"):
                    self.assertEqual(row[k], .5)
                continue
            stage = row["stage"]
            expected = 0. if stage == "P_to_Q" else 1.
            self.assertEqual(row["accuracy"], expected)
            self.assertEqual(row["pair_rank"], expected)
            self.assertEqual(row["cal_pairs"], 64 if stage == "Q" else 16)
            self.assertEqual(row["test_pairs"], 8 if stage == "P" else
                             (32 if row["branch"] == -1 else 16))
            if stage == "P":
                self.assertEqual(row["branch"], -1)
        self.assertAlmostEqual(rows[0]["control_accuracy"], rows[1]["control_accuracy"])

    def test_no_test_refit_and_balanced_branches(self):
        a, ha = fixture(0)
        b, hb = fixture(20)
        hb[b.branch == 1, :, 0, 1] *= -1
        rows = probe_scores(a, ha, b, hb)
        by_branch = {r["branch"]: r["accuracy"] for r in rows
                     if r["layer"] == 1 and r["stage"] == "Q"}
        self.assertEqual(by_branch, {-1: .5, 0: 1., 1: 0.})

    def test_reject_leakage_and_unbalanced_panel(self):
        a, ha = fixture(0)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            probe_scores(a, ha, a, ha)
        b, hb = fixture(20)
        b.branch[:] = 0
        with self.assertRaisesRegex(ValueError, "trajectory, branch"):
            probe_scores(a, ha, b, hb)


class InitializationTests(unittest.TestCase):
    def test_init_scores_match_seed_and_leave_rng_untouched(self):
        from orbit.decoding import init_scores
        from orbit.force_panel import make_force_panel

        torch.set_num_threads(2)
        cal = make_force_panel(3, seed=11)
        test = make_force_panel(4, seed=21)
        before = torch.get_rng_state().clone()
        rows = init_scores(cal, test, 42, "cpu")
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual(rows, init_scores(cal, test, 42, "cpu"))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = RoPEMechanisticGPT().eval()
            _, ca = extract(model, cal.x, "cpu")
            _, te = extract(model, test.x, "cpu")
        self.assertEqual(rows, probe_scores(cal, ca, test, te))
        self.assertNotEqual(rows, init_scores(cal, test, 43, "cpu"))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))


if __name__ == "__main__":
    unittest.main()
