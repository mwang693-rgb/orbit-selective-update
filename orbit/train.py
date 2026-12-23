"""A2 training budget with local, atomic restart checkpoints."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from .a2_data import build_training_data
from .model import RoPEMechanisticGPT


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def masked_loss(pred, target, kicks):
    # Ignore the first output (one position gives no velocity).
    # kicks[:,t] masks t -> t+1. The following transition stays supervised.
    valid = (~kicks[:, 1:]).unsqueeze(-1).float()
    return (((pred[:, 1:] - target[:, 1:]) ** 2) * valid).sum() / (valid.sum() * 2 + 1e-8)


def train(profile, seed, device, directory, *, steps=7500, batch_size=256,
          trajectories=14000, save_every=500):
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "last.pt"
    signature = dict(profile=profile, seed=seed, steps=steps, batch_size=batch_size,
                     trajectories=trajectories, lr=0.003, context=32,
                     source={f: file_hash(Path(__file__).with_name(f + ".py"))
                             for f in ("model", "train", "physics", "a2_data")})
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RoPEMechanisticGPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)
    start = 0
    if cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        if state["config"] != signature:
            raise ValueError(f"{cache} has a different config or code. Choose another --out.")
        model.load_state_dict(state["model"], strict=True)
        start = state["step"]
        print(f"Found {cache} at step {start}/{steps}", flush=True)
        if start == steps:
            return model.eval(), state["stats"]
        if state["device"] != device.type:
            raise ValueError("For mid-run resume use the original device type or a new --out")
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"], device)

    print(f"Preparing {trajectories} training orbits on CPU ({profile}, seed {seed})...", flush=True)
    pos, mask = build_training_data(profile, seed, trajectories)
    stats = dict(config=signature, n_kicks=int(mask.sum()),
                 trajectories_with_kick=int(mask.any(axis=1).sum()))
    print(f"Orbits containing a kick: {stats['trajectories_with_kick']}/{trajectories}", flush=True)
    x = torch.as_tensor(pos, device=device)
    k = torch.as_tensor(mask, device=device)
    offsets = torch.arange(33, device=device)
    t0 = time.monotonic()
    model.train()
    for step in range(start + 1, steps + 1):
        idx = torch.randint(0, x.shape[0], (batch_size,), device=device)
        t = torch.randint(0, x.shape[1] - 32, (batch_size,), device=device)
        time_idx = t[:, None] + offsets[None, :]
        batch = x[idx[:, None], time_idx]
        kicks = k[idx[:, None], time_idx[:, :-1]]
        pred = model(batch[:, :-1])
        loss = masked_loss(pred, batch[:, 1:], kicks)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        writing = step % save_every == 0 or step == steps
        if step == start + 1 or step % 250 == 0 or writing:
            value = float(loss.detach())
            if not np.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at step {step}")
            elapsed = time.monotonic() - t0
            print(f"{profile} {seed} | {step}/{steps} | loss {value:.6g} | {elapsed:.1f}s", flush=True)
        if writing:
            stats["last_loss"] = value
            save_atomic(dict(config=signature, device=device.type, model=model.state_dict(),
                             optimizer=opt.state_dict(), schedule=schedule.state_dict(),
                             step=step, stats=stats, cpu_rng=torch.get_rng_state(),
                             gpu_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                        cache)
    return model.eval(), stats
