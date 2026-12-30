"""Run the paired force-response (A) and representation (B) evaluations."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

# Small probe solves should not compete with all available CPU workers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from orbit.ab_report import FILES, PROFILE_ORDER, bundle, evaluate_checkpoint
from orbit.checkpoints import discover
from orbit.decoding import init_scores
from orbit.force_panel import EVAL_SEED, RADII, make_force_panel
from orbit.model import RoPEMechanisticGPT, load_weights
from orbit.train import file_hash, train


ROOT = Path(__file__).resolve().parent
CAL_RADII = (.90, .94, .98, 1.02, 1.06, 1.10)
CAL_SEED = 20261224


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("full", "pilot", "smoke"), default="full",
                   help="full = all 25 A2 models, pilot = seed 42, smoke = 3-step CPU test")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--weights", type=Path, help="Search for A2 checkpoints under this directory")
    source.add_argument("--manifest", type=Path, help="Explicit CSV with profile,seed,path")
    p.add_argument("--train-missing", action="store_true",
                   help="Opt in to full A2 training for missing jobs (7,500 steps each)")
    p.add_argument("--profiles", nargs="+", choices=PROFILE_ORDER)
    p.add_argument("--seeds", nargs="+", type=int, choices=range(42, 47))
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path)
    p.add_argument("--refresh", action="store_true", help="Re-evaluate even if outputs match")
    a = p.parse_args(argv)
    tiny = a.mode == 'smoke'
    if tiny and any((a.weights, a.manifest, a.train_missing, a.seeds, a.profiles)):
        p.error('smoke is a separate two-model CPU test. Omit weight and training options.')
    if a.mode == 'pilot' and a.seeds:
        p.error('pilot uses seed 42. To select other seeds, omit --mode pilot.')
    a.weights = a.weights or ROOT / 'results'
    a.profiles = a.profiles or (PROFILE_ORDER[:2] if tiny else PROFILE_ORDER)
    a.seeds = a.seeds or ([42] if a.mode != 'full' else list(range(42, 47)))
    if len(set(a.profiles)) != len(a.profiles) or len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds and profiles must be unique.')
    a.device = a.device or ('cpu' if tiny or not torch.cuda.is_available() else 'cuda')
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Use --device cpu for checkpoint evaluation.')
    a.out = a.out or ROOT / 'results' / ('ab' if a.mode == 'full' else 'ab_' + a.mode)
    return a


def cached(folder, meta):
    if not all((folder / f).is_file() for f in FILES):
        return None
    try:
        info = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        if all(info.get(k) == v for k, v in meta.items()):
            return json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    except (ValueError, OSError):
        pass
    return None


def main(argv=None):
    a = parse_args(argv)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        sys.exit("Run a single process per output directory. Do not use torchrun.")
    device = torch.device(a.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tiny = a.mode == 'smoke'
    jobs = [(p, s) for s in a.seeds for p in a.profiles]
    paths = {} if tiny else discover(a.weights, a.profiles, a.seeds, a.manifest)
    missing = [f'{p}_s{s}' for p, s in jobs if (p, s) not in paths]
    if missing and not (tiny or a.train_missing):
        sys.exit(f'Found {len(paths)}/{len(jobs)} A2 checkpoints. Missing: ' + ', '.join(missing)
                 + '\nNo training started. Set --weights /path/to/A2 or --manifest weights.csv. '
                   'Select a subset with --profiles and --seeds. To train missing models explicitly, '
                   'add --train-missing (7,500 steps each). See EXPERIMENT_AB.md.')
    if not tiny and missing and a.device == 'cpu' and '--device' not in sys.argv and argv is None:
        sys.exit('Full training needs a GPU, or pass --device cpu explicitly to opt into slow CPU training.')
    print(f'A+B | {a.mode} | {device} | {len(paths)}/{len(jobs)} supplied models | {a.out}', flush=True)
    if tiny:
        print("SMOKE ONLY. No scientific conclusions.", flush=True)
    n, k, draws = (4, 4, 2) if tiny else (128, 64, 8)
    cal = make_force_panel(k, CAL_SEED, radii=CAL_RADII)
    panel = make_force_panel(n, EVAL_SEED)
    print(f'Checked {len(cal.x)} calibration + {len(panel.x)} evaluation pairs.', flush=True)
    code = [Path(__file__), *sorted((ROOT / 'orbit').glob('*.py'))]
    common = dict(mode=a.mode, device=str(device), python=platform.python_version(),
                  torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  calibration_seed=CAL_SEED, test_seed=EVAL_SEED, cal_bases=k, test_bases=n,
                  draws=draws, random_patch_seed=3103, radii=list(RADII), cal_radii=list(CAL_RADII),
                  code={f.name: file_hash(f) for f in code})
    completed, reference = [], {}
    for profile, seed in jobs:
        label = f'{profile}_s{seed}'
        folder = a.out / label
        path = paths.get((profile, seed))
        source = 'checkpoint'
        if path is None:
            checkpoint_dir = (a.out / 'smoke_models' if tiny else ROOT / 'results' / 'a2_rebuilt') / label
            opts = dict(steps=3, batch_size=8, trajectories=32, save_every=2) if tiny else {}
            train(profile, seed, device, checkpoint_dir, **opts)
            path = checkpoint_dir / 'last.pt'
            source = 'smoke' if tiny else 'rebuilt'
        elif path.parent.parent == ROOT / 'results' / 'a2_rebuilt':
            source = 'rebuilt'
        meta = dict(common, profile=profile, seed=seed, source=source,
                    checkpoint_sha256=file_hash(path))
        summary = None if a.refresh else cached(folder, meta)
        if summary is None:
            if seed not in reference:
                reference[seed] = init_scores(cal, panel, seed, device)
            model = RoPEMechanisticGPT()
            load_weights(model, path)
            print(f'Evaluating {label} ({source}) ...', flush=True)
            summary = evaluate_checkpoint(model.to(device).eval(), panel, cal, device,
                                          folder, meta, reference[seed], draws)
        else:
            print(f'Reusing completed {label}', flush=True)
        completed.append((folder, summary))
        path_zip = bundle(a.out, completed, a.mode, len(jobs))
        print(f"[{len(completed)}/{len(jobs)}] {label} | beta={summary['beta']:.4f} | "
              f"Q probe={summary['Q_accuracy']:.3f} | init={summary['Q_init_accuracy']:.3f}",
              flush=True)
    print(f'DONE ({a.mode}). Return only: {path_zip.resolve()}', flush=True)


if __name__ == '__main__':
    main()
