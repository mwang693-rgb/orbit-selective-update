from pathlib import Path
import tempfile
import unittest

import torch

from orbit.checkpoints import discover
from orbit.model import RoPEMechanisticGPT


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.weights = RoPEMechanisticGPT().state_dict()

    def save(self, name, state):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
        return path

    def native(self, seed, step=7500, steps=7500):
        cfg = dict(profile="smooth", seed=seed, steps=steps, batch_size=256,
                   trajectories=14000, context=32, lr=0.003)
        return dict(model=self.weights, config=cfg, step=step, optimizer={}, schedule={})

    def test_complete_native_only(self):
        correct = self.save("full/smooth_s42/last.pt", self.native(42))
        for folder in ("smoke", "preflight", "dev1", "ab"):
            self.save(f"{folder}/smooth_s43/last.pt", self.native(43))
        self.save("other/smooth_s44/last.pt", self.native(44, step=7000))
        self.save("pilot/smooth_s45/last.pt", self.native(45, step=3, steps=3))
        self.save("extra/smooth_s46/last.pt", self.weights)
        with self.assertWarnsRegex(UserWarning, "incomplete"):
            found = discover(self.root, ["smooth"], list(range(42, 47)))
        self.assertEqual(found, {("smooth", 42): correct})

    def test_original_names_and_duplicate_copy(self):
        path = self.save("seed42/bert_pk0.02.pt", self.weights)
        self.save("pk002_s42.pth", {"model_state_dict": self.weights})
        other = self.save("bert_mixed_late_seed43.pt", RoPEMechanisticGPT().state_dict())
        self.save("var_newton/smooth_s42.pt", self.weights)
        self.save("bert_pk0.00.pt", self.weights)  # missing seed
        self.save("A1/smooth_s42.pt", self.weights)
        self.save("seed42/bert_pk0.25.pt", self.weights)  # not requested
        rng = torch.get_rng_state()
        result = discover(self.root, ["pk002", "smooth", "mixed_late"], [42, 43])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(set(result), {("pk002", 42), ("mixed_late", 43)})
        self.assertIn(result["pk002", 42], [path, self.root / "pk002_s42.pth"])
        self.assertEqual(result["mixed_late", 43], other)

    def test_manifest_paths_and_label_checks(self):
        name = self.save("custom/weights.pth", self.native(42))
        csv = self.root / "my_runs.csv"
        csv.write_text("profile,seed,path\nsmooth,42,custom/weights.pth\n", encoding="utf8")
        found = discover(self.root / "unused", ["smooth"], [42], csv)
        self.assertEqual(found, {("smooth", 42): name})
        csv.write_text(f"profile,seed,path\nsmooth,43,{name}\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "seed conflicts"):
            discover(self.root, ["smooth"], [43], csv)
        csv.write_text(f"profile,seed,path\npk005,42,{name}\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "profile conflicts"):
            discover(self.root, ["pk005"], [42], csv)
        csv.write_text("profile,seed,path\nsmooth,42,custom/weights.pth\n", encoding="utf8")
        self.save("custom/weights.pth", self.native(42, step=1000))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            discover(self.root, ["smooth"], [42], csv)
        self.save("smooth_s43.pt", self.weights)
        csv.write_text("profile,seed,path\nsmooth,42,smooth_s43.pt\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "file name conflicts"):
            discover(self.root, ["smooth"], [42], csv)

    def test_different_models_same_label(self):
        self.save("pilot/smooth_s42/last.pt", self.native(42))
        self.save("smooth_s42.pt", RoPEMechanisticGPT().state_dict())
        with self.assertRaisesRegex(ValueError, "Conflicting weights"):
            discover(self.root, ["smooth"], [42])

    def test_identical_parameters_under_different_labels(self):
        self.save("smooth_s42.pt", self.weights)
        self.save("pk005_s43.pth", {"state_dict": self.weights})
        with self.assertRaisesRegex(ValueError, "Same model weights"):
            discover(self.root, ["smooth", "pk005"], [42, 43])

    def test_bad_parameters(self):
        self.save("smooth_s42.pt", {"model": {"x": torch.ones(1)}})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            discover(self.root, ["smooth"], [42])
        self.weights["head.bias"][0] = float("nan")
        self.save("smooth_s42.pt", self.weights)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            discover(self.root, ["smooth"], [42])


if __name__ == "__main__":
    unittest.main()
