"""Frozen law readouts before (P) and after (Q) observing the new position."""

import numpy as np
import torch


RIDGE = 1e-3
N_CONTROLS = 20


@torch.inference_mode()
def extract(model, x, device, batch_size=256):
    """Return last prediction and post-block P,Q states [pair, law, layer, 2, width]."""
    if x.ndim != 4 or x.shape[1:] != (2, 32, 2) or not len(x) or batch_size < 1:
        raise ValueError("Expected nonempty paired inputs [M, 2, 32, 2] and positive batch size")
    inputs = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).reshape(-1, 32, 2)
    predictions, states, captured = [], [], []

    def capture(_module, _args, output):
        captured.append(output[:, -2:].clone())

    training = model.training
    handles = []
    try:
        model.eval()
        for block in model.blocks:
            handles.append(block.register_forward_hook(capture))
        for batch in inputs.split(batch_size):
            captured.clear()
            prediction = model(batch.to(device))
            predictions.append(prediction[:, -1].cpu())
            states.append(torch.stack(captured, dim=1).cpu())
    finally:
        for handle in handles:
            handle.remove()
        model.train(training)
    pred = torch.cat(predictions).numpy().reshape(len(x), 2, 2)
    hidden = torch.cat(states).numpy().reshape(len(x), 2, len(model.blocks), 2, -1)
    return pred, hidden


def _groups(panel, hidden):
    """One P per trajectory. Q has a balanced branch × radius grid per trajectory."""
    m = len(panel.x)
    if (hidden.ndim != 5 or hidden.shape[:2] != (m, 2) or hidden.shape[3] != 2
            or not m or not np.isfinite(hidden).all()):
        raise ValueError("Expected finite paired post-block states [M, 2, L, 2, D]")
    if not np.array_equal(panel.x[:, 0, -2:], panel.x[:, 1, -2:]):
        raise ValueError("P and Q must match between laws")
    keys = np.column_stack((panel.base, panel.direction))
    _, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    if not np.array_equal(panel.x[:, :, :-1], panel.x[first[group], :, :-1]):
        raise ValueError("A trajectory's prefix changed across queries")
    grid = np.column_stack((group, panel.branch, panel.radius))
    if (set(panel.branch) != {0, 1} or len(np.unique(grid, axis=0)) != m
            or len(first) * 2 * len(np.unique(panel.radius)) != m):
        raise ValueError("Expected one example per trajectory, branch and radius")
    return first, group


def _fit(features, swaps):
    """Solve true and shuffled probes jointly, using calibration statistics only.

    Newton and Hooke are coded -1 and +1. Each pair sums to zero, so centering
    X also takes care of an unpenalized intercept. Ridge penalizes mean loss.
    """
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-8)
    x = (x - mean) / scale
    y = np.stack((-swaps, swaps), axis=1).reshape(len(x), -1)
    gram = x.T @ x / len(x) + RIDGE * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x.T @ y / len(x))
    return mean, scale, weights


def _score(features, fit):
    mean, scale, weights = fit
    scores = ((features - mean) / scale) @ weights
    # Each trajectory gives one sample per class. Ties earn half a point.
    margins = scores * np.array([-1., 1.])[None, :, None]
    accuracy = .5 + .5 * np.sign(margins).mean(axis=(0, 1))
    pair_rank = .5 + .5 * np.sign(scores[:, 1] - scores[:, 0]).mean(axis=0)
    return dict(accuracy=float(accuracy[0]), pair_rank=float(pair_rank[0]),
                control_accuracy=float(accuracy[1:].mean()),
                control_pair_rank=float(pair_rank[1:].mean()))


def probe_scores(cal_panel, cal_hidden, test_panel, test_hidden, seed=20261225):
    """Decode each layer with independent P and Q probes and frozen P-to-Q transfer.

    Each null probe swaps calibration labels independently per base/direction,
    consistently across all its forks and layers. Test labels stay fixed.
    Branch -1 pools all queries. P is counted once per base/direction.
    """
    cal_p, cal_group = _groups(cal_panel, cal_hidden)
    test_p, _ = _groups(test_panel, test_hidden)
    if cal_hidden.shape[2:] != test_hidden.shape[2:]:
        raise ValueError("Calibration and evaluation need the same layer and width layout")
    cal_positions = set(map(tuple, cal_panel.x[cal_p, 0, -2]))
    if cal_positions.intersection(map(tuple, test_panel.x[test_p, 0, -2])):
        raise ValueError("Overlapping P orientations. Use independent calibration and test panels")

    rng = np.random.default_rng(seed)
    swaps = np.ones((len(cal_p), 1 + N_CONTROLS))
    swaps[:, 1:] = rng.choice([-1., 1.], (len(cal_p), N_CONTROLS))
    rows = []
    for layer in range(cal_hidden.shape[2]):
        p_fit = _fit(cal_hidden[cal_p, :, layer, 0], swaps)
        q_fit = _fit(cal_hidden[:, :, layer, 1], swaps[cal_group])
        rows.append(dict(layer=layer + 1, stage="P", branch=-1,
                         cal_pairs=len(cal_p), test_pairs=len(test_p),
                         **_score(test_hidden[test_p, :, layer, 0], p_fit)))
        for stage, fit, count in (("Q", q_fit, len(cal_group)), ("P_to_Q", p_fit, len(cal_p))):
            for branch in (-1, 0, 1):
                keep = (test_panel.branch == branch) if branch != -1 else slice(None)
                features = test_hidden[keep, :, layer, 1]
                rows.append(dict(layer=layer + 1, stage=stage, branch=branch,
                                 cal_pairs=count, test_pairs=len(features),
                                 **_score(features, fit)))
    return rows


def init_scores(cal_panel, test_panel, seed, device):
    """Decode an untrained A2 with the same CPU initialization as the training run."""
    from .model import RoPEMechanisticGPT

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RoPEMechanisticGPT().to(device).eval()
        _, cal_hidden = extract(model, cal_panel.x, device)
        _, test_hidden = extract(model, test_panel.x, device)
        return probe_scores(cal_panel, cal_hidden, test_panel, test_hidden)
