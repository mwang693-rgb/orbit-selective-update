"""Experiment 1. Run from this directory with 'python run.py' on a CUDA node."""

import argparse
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from orbit.experiment import make_panel, EVAL_SEED, ANGLES
from orbit.model import RoPEMechanisticGPT, load_weights
from orbit.train import train, file_hash
from orbit.report import evaluate, contrasts, bundle

PROFILES = ("mixed_late", "smooth", "pk005", "pk002", "pk025")
ROOT = Path(__file__).resolve().parent
DEFAULT = PROFILES[:3]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("pilot", "full", "smoke"), default="pilot",
                   help="pilot = seed 42, full = seeds 42-46, smoke = tiny CPU check")
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=None)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), help="Default CUDA except for smoke")
    p.add_argument("--checkpoint", type=Path, help="Evaluate an existing A2 state_dict only")
    p.add_argument("--out", type=Path, help="Output folder (default results/<mode>)")
    a = p.parse_args()
    if a.checkpoint:
        if a.seeds or a.profiles or a.mode != "pilot":
            p.error("--checkpoint runs just that model; omit --mode, --seeds and --profiles")
        if not a.checkpoint.is_file():
            p.error("checkpoint not found")
        a.mode = "eval"
    a.device = a.device or ("cpu" if a.mode == "smoke" else "cuda")
    a.out = a.out or Path("results") / a.mode
    if a.checkpoint and a.out == Path("results/eval"):
        a.out /= file_hash(a.checkpoint)[:12]
    a.seeds = a.seeds or (list(range(42, 47)) if a.mode == "full" else [42])
    a.profiles = a.profiles or DEFAULT
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.profiles)) != len(a.profiles):
        p.error("Specify each seed and profile only once.")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("No CUDA device available. Use a GPU node and CUDA-enabled PyTorch. "
                "To test the pipeline on CPU: python run.py --mode smoke")
    return a


@torch.inference_mode()
def predict(model, panel, device):
    flat = torch.from_numpy(panel.x.reshape(-1, 32, 2))
    model.eval()
    raw = torch.cat([model(batch.to(device))[:, -1].cpu() for batch in flat.split(256)])
    return raw.numpy().reshape(panel.y.shape)


def main():
    a = parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        sys.exit("Launch one process per output directory. Do not use torchrun.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(a.device)
    smoke = a.mode == "smoke"
    n = 4 if smoke else 128
    src = [Path(__file__), *sorted((ROOT / "orbit").glob("*.py"))]
    meta = dict(mode=a.mode, device=a.device, python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if a.device == "cuda" else None,
                evaluation_seed=EVAL_SEED, bases=n, nominal_small_angles=ANGLES,
                law_order=["Newton", "Hooke"], code={p.name: file_hash(p) for p in src})
    print("Experiment 1 |", a.mode, "|", meta["gpu"] or "CPU", "|", a.out, flush=True)
    panel = make_panel(n=n)
    print(f"Verified {len(panel.x)} matched pairs; exact shared P,Q and mirrored targets.", flush=True)
    if smoke:
        print("SMOKE ONLY. These scores do not test the hypothesis.", flush=True)
    jobs = [(p, seed) for seed in a.seeds for p in a.profiles]
    if a.checkpoint:
        jobs = [("external", None)]
    completed = []
    for profile, seed in jobs:
        if a.checkpoint:
            digest = file_hash(a.checkpoint)
            name = "eval_" + digest[:12]
            folder = a.out / name
            model = RoPEMechanisticGPT()
            load_weights(model, a.checkpoint)
            model.to(device)
            stats = {"source": "user supplied weights", "sha256": digest}
        else:
            name = f"{profile}_s{seed}"
            folder = a.out / name
            options = dict(steps=3, trajectories=32, batch_size=8, save_every=2) if smoke else {}
            model, stats = train(profile, seed, device, folder, **options)
            stats["checkpoint_sha256"] = file_hash(folder / "last.pt")
        pred = predict(model, panel, device)
        rows = evaluate(panel, pred, folder, dict(meta, profile=profile, seed=seed, training=stats))
        summary = contrasts(name, rows)
        completed.append((folder, summary))
        for r in summary:
            print("{run} {side}: gain30={gain30:.3f}, gain150={gain150:.3f}, "
                  "drop={gain_drop:.3f}, rel_error150={rel_error150:.3f}".format(**r), flush=True)
        zip_path = bundle(a.out, completed, a.mode)
        print(f"[{len(completed)}/{len(jobs)}] Saved {folder}", flush=True)
    print(f"DONE ({a.mode}). Results: {zip_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
