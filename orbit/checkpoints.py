"""Find completed A2 checkpoints without retraining or guessing ambiguous labels."""

from collections.abc import Mapping
import csv
import hashlib
from pathlib import Path
import re
import warnings

import torch

from .model import RoPEMechanisticGPT, load_weights


_ALIASES = {
    "smooth": "smooth", "pk000": "smooth", "pk0.00": "smooth",
    "pk002": "pk002", "pk0.02": "pk002",
    "pk005": "pk005", "pk0.05": "pk005",
    "pk025": "pk025", "pk0.25": "pk025",
    "mixed_late": "mixed_late",
}
_SKIP = re.compile(r"^(?:smoke|preflight|dev|ab|eval)(?:\d|[_-]|$)", re.I)
_OTHER_TASK = re.compile(r"(?:^|[_-])(?:a1|var|variable|varnewton)(?:[_-]|$)", re.I)
_SEED = r"(?:seed|s)[_-]?(\d+)"
_BUDGET = dict(steps=7500, batch_size=256, trajectories=14000, context=32, lr=0.003)


def _profile(name):
    key = re.sub(r"^(?:a2[_-])?(?:bert[_-])?", "", name.lower())
    return _ALIASES.get(key)


def _job(path):
    """Accept an exact label plus one seed, joined or in adjacent directories."""
    name = path.parent.name if path.stem.lower() == "last" else path.stem
    parent = path.parent.parent.name if path.stem.lower() == "last" else path.parent.name
    for label in (name, f"{parent}_{name}"):
        match = re.fullmatch(r"(.+)[_-]" + _SEED, label, re.I)
        if match:
            tag, seed = match.groups()
        else:
            match = re.fullmatch(_SEED + r"[_-](.+)", label, re.I)
            if not match:
                continue
            seed, tag = match.groups()
        profile = _profile(tag)
        if profile:
            return profile, int(seed)
    return None


def _scan(root):
    root = root.expanduser().resolve()
    if not root.exists():
        return
    if not root.is_dir():
        raise ValueError(f"Expected a checkpoint directory: {root}")
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".pt", ".pth") or not path.is_file():
            continue
        parts = path.relative_to(root).parts[:-1]
        if any(_SKIP.match(p) or p.startswith(".") for p in parts):
            continue
        if any(_OTHER_TASK.search(p) for p in (root.name, *parts, path.stem)):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        key = _job(path)
        if key:
            yield key, path


def _manifest(path):
    """Explicit rows override directory lookup and may use custom file names."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"profile", "seed", "path"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV columns profile,seed,path")
        for line, row in enumerate(reader, 2):
            profile = _profile((row["profile"] or "").strip())
            seed = (row["seed"] or "").strip()
            name = (row["path"] or "").strip()
            if profile is None or not seed.isdecimal() or not name:
                raise ValueError(f"{path}:{line}: invalid profile, seed or path")
            yield (profile, int(seed)), (path.parent / Path(name).expanduser()).resolve()


def _fingerprint(path, key, model, explicit):
    """Validate run.py metadata and hash actual model values across wrappers."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint for {key} not found: {path}")
    if explicit and (_job(path) not in (None, key) or _OTHER_TASK.search(path.stem)):
        raise ValueError(f"{path}: file name conflicts with manifest job {key}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Cannot safely load {path}: {exc}") from exc
    if not isinstance(state, Mapping):
        raise ValueError(f"{path}: expected a state dictionary")
    cfg = state.get("config", {})
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{path}: expected checkpoint config to be a mapping")
    for source in (cfg, state):
        if "profile" in source and _profile(str(source["profile"])) != key[0]:
            raise ValueError(f"{path}: checkpoint profile conflicts with {key}")
        if "seed" in source and str(source["seed"]) != str(key[1]):
            raise ValueError(f"{path}: checkpoint seed conflicts with {key}")
        if any(_OTHER_TASK.search(str(source.get(k, ""))) for k in ("mode", "task", "dataset")):
            raise ValueError(f"{path}: expected a two-law A2 checkpoint")
    # A run.py restart file must explicitly certify both budget and final step.
    native = ("optimizer" in state and "schedule" in state)
    restart = native or (path.stem.lower() == "last" and not explicit)
    missing = restart and ("step" not in state or not {"profile", "seed", *_BUDGET}.issubset(cfg))
    wrong_budget = any(k in src and src[k] != v for src in (cfg, state)
                       for k, v in _BUDGET.items())
    if missing or wrong_budget or state.get("step", 7500) != 7500:
        message = f"{path}: incomplete or nonstandard A2 training budget (expected 7,500 steps)"
        if explicit:
            raise ValueError(message)
        warnings.warn("Skipping " + message, stacklevel=3)
        return None
    try:
        load_weights(model, path)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"{path}: incompatible A2 model: {exc}") from exc
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{path}: checkpoint contains non-finite parameters")
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.digest()


def discover(root: Path, profiles: list[str], seeds: list[int],
             manifest: Path | None = None) -> dict[tuple[str, int], Path]:
    """Return only requested, available jobs. Missing jobs remain explicit to the caller.

    A bare state_dict cannot prove its training provenance. Only supply trusted A2
    weights whose file names or manifest correctly identify their training runs.
    """
    candidates = _manifest(Path(manifest)) if manifest is not None else _scan(Path(root))
    found, hashes, owners = {}, {}, {}
    with torch.random.fork_rng(devices=[]):
        model = RoPEMechanisticGPT()
    for key, path in candidates:
        if key[0] not in profiles or key[1] not in seeds:
            continue
        digest = _fingerprint(path, key, model, manifest is not None)
        if digest is None:
            continue
        if key in found and hashes[key] != digest:
            raise ValueError(f"Conflicting weights for {key}: {found[key]} and {path}. "
                             "Use a CSV manifest to select one.")
        if digest in owners and owners[digest] != key:
            raise ValueError(f"Same model weights for {owners[digest]} and {key}: "
                             f"{found[owners[digest]]} and {path}")
        found.setdefault(key, path)
        hashes[key], owners[digest] = digest, key
    return found
